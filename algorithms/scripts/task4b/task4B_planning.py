#!/usr/bin/env python3


'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script should be used to implement Task 4B of StrataCobot (SC) Theme (eYRC 2026-27).
*
*  This software is made available on an "AS IS WHERE IS BASIS".
*  Licensee/end user indemnifies and will keep e-Yantra indemnified from
*  any and all claim(s) that emanate from the use of the Software or
*  breach of the terms of this agreement.
*
*****************************************************************************************
'''

# Team ID:          1619
# Author List:      Sajan C B, Jagadeshwar D, Ganesh J
# Filename:         task4B_planning.py
# Functions:
#                   normalize_angle, yaw_from_quaternion, octile_distance, compute_clearance, main
# Nodes:            Publishing Topics  - [ /ebot_path, /ebot_at_arm ]
#                   Subscribing Topics - [ /map, /odom, /package_taken, /scan ]
#                   Service Clients    - [ /spawn_ore_package ]


################### IMPORT MODULES #######################

import heapq
import math
import sys

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.qos import QoSProfile, QoSHistoryPolicy, QoSReliabilityPolicy, QoSDurabilityPolicy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Int32
from std_srvs.srv import Trigger

# scipy gives an exact, fast distance transform; compute_clearance() falls back to numpy
# when it is not installed.
try:
    from scipy.ndimage import distance_transform_edt
except ImportError:
    distance_transform_edt = None


##################### TASK CONSTANTS #######################

# The map is published ONCE, as the world loads, and held for late subscribers.
map_topic = '/map'

# The follower reads the path from here, with the same held-message QoS.
path_topic = '/ebot_path'

odom_topic = '/odom'
spawn_service = '/spawn_ore_package'

# Every pose in the path, and the path itself, is in this frame.
map_frame = 'map'

# The three points of the lap: (x, y) in metres and yaw in radians, in the map frame.
# Each leg must end within 0.15 rad of its path's LAST pose, so the yaw used is the one
# publish_path() gives that pose (0 at home, 0 or 3.14 elsewhere), not the one here.
home_pose = (0.0, 0.0, 0.0)
ore_drop_pose = (6.0, 1.9, 0.0)

# Stop pose beside the arm for the handover: about 0.6 m in front of the arm base (map
# (-0.597, 1.865)), inside its reach and in view of the mast camera.
arm_pose = (0.0, 1.9, 0.0)

# The lap, as (start, end) of each leg, in the order they are driven: two packages, each
# requested at the ore drop pose and handed over beside the arm, then home.
steps = [
    (home_pose, ore_drop_pose),     # leg 1: then request package 1
    (ore_drop_pose, arm_pose),      # leg 2: then announce package 1 on /ebot_at_arm
    (arm_pose, ore_drop_pose),      # leg 3: only once package 1 is taken; then request package 2
    (ore_drop_pose, arm_pose),      # leg 4: then announce package 2
    (arm_pose, home_pose),          # home: only once package 2 is taken
]

# Handover with the arm. Both are latched (TRANSIENT_LOCAL), so a node that starts late
# still gets the last value.
ebot_at_arm_topic = '/ebot_at_arm'      # Int32 published here: the package parked beside the arm, 0 when away
package_taken_topic = '/package_taken'  # Int32 from task4B_manipulation: packages lifted off the deck so far

# Planner tuning.
# Radius of the circle enclosing the chassis collision box (0.62 m x 0.49 m): the
# benchmark's eBot. The wheels sit inside the box.
ROBOT_RADIUS_M = 0.40

# Room the path must ALWAYS leave round a rock, on top of ROBOT_RADIUS_M (and on top of
# TAUT_RADIUS_M for tightened paths). In Task 4B the rocks may stand away from where /map
# shows them, so the planner first asks for 0.10 m; later entries are fallbacks tried only
# if no path exists with the earlier ones.
HARD_MARGINS_M = [0.10, 0.05, 0.0]

# Room the path PREFERS to leave. Passing closer costs extra in the search, so the path
# only squeezes in where a gap forces it. The trade from the task page: more room is
# safer but makes the path (and EP) worse.
SOFT_MARGIN_M = 0.15
SOFT_COST_WEIGHT = 1.0

# The search runs on a grid this coarse; the final rock check uses the full map. A coarser
# grid rounds clearances down further and can close real gaps, costing path length. The
# numpy fallback is too slow at the fine setting, so it uses the coarse one.
PLAN_RESOLUTION_M = 0.01
PLAN_RESOLUTION_FALLBACK_M = 0.025

# A shortcut may pass this much closer to a rock than the A* cells it replaces (never
# inside the hard margin). Without it, grid rounding leaves staircases in tight gaps.
SHORTCUT_TOLERANCE_M = 0.03

# A start or end pose may sit closer to a rock than the inflation allows. Cells within
# this distance of such a pose are opened up, provided they keep this much clearance.
ENDPOINT_FREE_RADIUS_M = 0.70
ENDPOINT_MIN_CLEARANCE_M = 0.25
# That only holds for the fixed stop poses (home, ore drop, arm), which sit by the walls.
# A replan starts wherever the eBot was stopped, usually by a rock right in front of it,
# and opening up the cells there would send it straight back into that rock. So near
# such a start a cell must keep the clearance the eBot already has there (less this
# slack), up to the full tightened radius: the path can only lead away from the rock.
STOP_POSE_MATCH_M = 0.15
REPLAN_START_SLACK_M = 0.02

# Path tightening, for the path-length marks. The benchmark path is the shortest one the
# circle round the chassis (radius 0.395 m) can take, pulled taut against the rocks. So
# each step tries several A* routes, pulls each taut at TAUT_RADIUS_M on the full map, and
# keeps the shortest. Set TAUT_RADIUS_M to None to publish the plain A* path instead.
TAUT_RADIUS_M = 0.39
ROUTE_VARIANTS = [(0.40, 1.0), (0.38, 0.0), (0.36, 0.0)]  # (A* robot radius, soft cost weight), tried in order
TAUT_ITERATIONS = 60              # tightening passes over the corners (stops early once settled)
TAUT_SAMPLE_M = 0.0025            # clearance is checked this often along each leg
CUT_MIN_SAVING_M = 0.0005         # a corner is only cut if that shortens the route by this much

# Rocks seen by the lidar. /map may not show the rocks where they are, so every scan's
# hits are added to the planning map. A hit is placed in the map frame from the /odom
# pose; a cell of SCAN_CELL_M counts as rock once SCAN_MIN_HITS hits have landed in it,
# which keeps single noisy beams (std ~4 cm) out. Hits near the arm are ignored, as its
# links pass through the scan plane while it works.
scan_topic = '/scan'
LIDAR_OFFSET_X_M = 0.2555         # lidar ahead of the base centre (from the URDF)
LIDAR_YAW_RAD = 0.0068
SCAN_CELL_M = 0.02
SCAN_MIN_HITS = 3
# Range noise scatters hits round each rock, and over minutes those strays add up until a
# gap closes. So every beam also counts the cells it passes through as seen free, and a
# cell is a rock only if it is hit in at least SCAN_HIT_RATIO of the beams that reach it.
SCAN_HIT_RATIO = 0.35
SCAN_FREE_STOP_M = 0.06           # a beam counts cells as free up to this short of its hit
SCAN_MAX_RANGE_M = 4.0            # farther hits are left out: heading noise grows with range
SCAN_MAX_TURN_RPS = 0.3           # scans taken while turning faster are left out
ARM_BASE_XY = (-0.597, 1.865)     # arm base in the map frame
ARM_IGNORE_RADIUS_M = 1.10
SCANS_BEFORE_FIRST_PLAN = 20      # scans gathered at home before leg 1 is planned
# Round the lap's stop poses the eBot parks next to fixed structures that /map already
# holds (the excavator claw is ~0.37 m from the ore drop pose). Noisy hits there could wall
# a pose in, so lidar rock is not added within this distance of them.
STOP_POSE_CLEAR_RADIUS_M = 0.70

# A rock the lidar had not seen can still stop the eBot (the follower slows to a stop
# rather than hit anything). Stopped this long away from the step's end, the step is
# planned again from where the eBot stands, round what the lidar now sees.
BLOCKED_TIME_S = 3.0
BLOCKED_SPEED_MPS = 0.02
REPLAN_INTERVAL_S = 6.0

# Spacing of the published poses. Straight legs are split so the path stays dense for
# the follower and for RViz.
PATH_SPACING_M = 0.20

# Arrival check: when the follower has finished a step, as the task judges it.
POSITION_TOLERANCE_M = 0.30
YAW_TOLERANCE_RAD = 0.15
MAX_STILL_LINEAR_MPS = 0.02
MAX_STILL_ANGULAR_RPS = 0.02
STARTED_MOVING_MPS = 0.05         # speed that shows the follower has set off on a step
# /odom speeds carry noise (std ~0.02 m/s, peaks 0.07 m/s, with the base standing still),
# as large as the still limits above, so the speeds are smoothed before they are compared.
SPEED_FILTER_TIME_S = 0.5         # time constant of the speed smoothing
SETTLE_TIME_S = 1.0               # how long the base must stand still before a step counts
SPAWN_RETRY_S = 1.0
MAX_SPAWN_ATTEMPTS = 10           # then carry on: a missing package costs only its own marks


##################### CLASS DEFINITION #######################

class team_logger:
    '''
    ___CLASS___

    Description:    Class which wraps a ROS 2 logger so that every message starts with
                    the team tag [eYRC-1619].
    '''

    PREFIX = '[eYRC-1619]'

    def __init__(self, logger):
        '''
        Description:    Initialization of class team_logger

        Args:
            logger          (RcutilsLogger):    the node's own logger

        Returns:
        '''
        self._logger = logger

    def debug(self, msg, **kwargs):
        '''
        Description:    Logs msg at DEBUG level with the team tag.

        Args:
            msg             (str):              message to log

        Returns:
        '''
        return self._logger.debug(f'{self.PREFIX} {msg}', **kwargs)

    def info(self, msg, **kwargs):
        '''
        Description:    Logs msg at INFO level with the team tag.

        Args:
            msg             (str):              message to log

        Returns:
        '''
        return self._logger.info(f'{self.PREFIX} {msg}', **kwargs)

    def warning(self, msg, **kwargs):
        '''
        Description:    Logs msg at WARN level with the team tag.

        Args:
            msg             (str):              message to log

        Returns:
        '''
        return self._logger.warning(f'{self.PREFIX} {msg}', **kwargs)

    warn = warning

    def error(self, msg, **kwargs):
        '''
        Description:    Logs msg at ERROR level with the team tag.

        Args:
            msg             (str):              message to log

        Returns:
        '''
        return self._logger.error(f'{self.PREFIX} {msg}', **kwargs)

    def fatal(self, msg, **kwargs):
        '''
        Description:    Logs msg at FATAL level with the team tag.

        Args:
            msg             (str):              message to log

        Returns:
        '''
        return self._logger.fatal(f'{self.PREFIX} {msg}', **kwargs)


class ebot_planner(Node):
    '''
    ___CLASS___

    Description:    Class which reads the map, plans a path for each leg of the eBot's
                    lap, publishes it on /ebot_path, requests an ore package at the ore
                    drop pose (after legs 1 and 3), and hands each package to the arm at
                    the end of legs 2 and 4 before driving home.
    '''

    def get_logger(self):
        '''
        Description:    Returns the node's logger, wrapped so every message carries the
                        team tag [eYRC-1619].

        Args:

        Returns:
            logger          (team_logger):      the tagged logger
        '''
        return team_logger(super().get_logger())

    def __init__(self):
        '''
        Description:    Initialization of class ebot_planner

        Args:

        Returns:
        '''

        # use_sim_time is set here, not on the command line, so this node runs on the
        # simulation clock however it is started.
        super().__init__(                                                               # registering node
            'ebot_planner_node',
            parameter_overrides=[rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, True)])

        # A held message: kept by the publisher and handed to anyone who subscribes later.
        latched = QoSProfile(
            depth=1,
            history=QoSHistoryPolicy.KEEP_LAST,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)

        ############ Topic SUBSCRIPTIONS ############

        self.map_sub = self.create_subscription(OccupancyGrid, map_topic, self.mapcb, latched)
        self.odom_sub = self.create_subscription(Odometry, odom_topic, self.odomcb, 10)
        self.package_taken_sub = self.create_subscription(Int32, package_taken_topic, self.packagetakencb, latched)
        self.scan_sub = self.create_subscription(LaserScan, scan_topic, self.scancb, qos_profile_sensor_data)

        ############ Topic PUBLISHERS ############

        self.path_pub = self.create_publisher(Path, path_topic, latched)                # the follower drives what is published here
        self.at_arm_pub = self.create_publisher(Int32, ebot_at_arm_topic, latched)       # tells perception and the arm the eBot is parked

        ############ Service CLIENTS ############

        self.spawn_client = self.create_client(Trigger, spawn_service)                  # drops the ore package onto the eBot

        ############ Constructor VARIABLES/OBJECTS ############

        plan_rate = 0.1                                                                 # rate of time to run one planning cycle (seconds)
        self.timer = self.create_timer(plan_rate, self.process_planning)                # calls process_planning() every 'plan_rate' seconds

        self.grid = None                # map info, kept for world <-> cell conversion (from mapcb())
        self.occupied = None            # full-resolution bool grid [row, col], True on a rock
        self.clearance = None           # planning grid: metres from cell centre to the nearest rock
        self.plan_res = None            # planning grid resolution (metres per cell)
        self.fine_clearance = None      # full-resolution clearance to the nearest rock edge (scipy only)
        self.odom = None                # (x, y, yaw, |linear speed|, |angular speed|) (from odomcb())
        self.smooth_speeds = None       # (linear, angular) speeds after smoothing (from odomcb())
        self.last_odom_time = None      # stamp of the previous /odom message, seconds
        self.step = 0                   # which step of the lap is next (index into 'steps')

        self.path_sent = False          # the current step's path has been published
        self.started_moving = False     # the base has set off on the current step
        self.settled_since = None       # sim time the base came to rest on the step's end pose
        self.steps = list(steps)        # the legs still to drive; cut short if package 2 is refused
        self.spawn_pending = False      # an ore package request is awaiting its reply
        self.packages_granted = 0       # packages dropped onto the deck so far
        self.parked_package = 0         # the package last announced on /ebot_at_arm
        self.last_spawn_t = -math.inf   # sim time of the last ore package request
        self.spawn_attempts = 0         # ore package requests sent so far
        self.finished = False           # every leg is done
        self.last_fail_log = -math.inf  # sim time "no path found" was last logged
        self.leg_end_yaw = 0.0          # yaw of the last pose of the published path (from publish_path())
        self.packages_taken = 0         # packages the arm has lifted off the deck (from packagetakencb())
        self.map_occupied = None        # rocks as /map shows them (from mapcb())
        self.scan_hits = None           # lidar hits per SCAN_CELL_M cell (from scancb())
        self.scan_free = None           # beams that passed through each SCAN_CELL_M cell (from scancb())
        self.scans_used = 0             # scans added to scan_hits so far
        self.taut_radius = TAUT_RADIUS_M  # clearance the tightened path keeps (set per margin in plan_path())
        self.start_min_clearance = ENDPOINT_MIN_CLEARANCE_M  # clearance needed near the start (set in plan_path())
        self.stopped_since = None       # sim time the eBot stopped short of the step's end
        self.last_replan_t = -math.inf  # sim time of the last replan round a blocking rock

        self.get_logger().info('Task 4B planner ready; waiting for /map and /odom.')

    def mapcb(self, data):
        '''
        Description:    Callback function for the map topic. Stores the occupancy grid and
                        builds the coarse planning grid with its clearance map, once.

        Args:
            data            (OccupancyGrid):    The arena, one value per cell

        Returns:
        '''
        map_info = data.info
        cell_values = np.asarray(data.data, dtype=np.int16).reshape(map_info.height, map_info.width)
        self.map_occupied = cell_values != 0                                            # free is 0; treat anything else as a rock
        scan_shape = (int(math.ceil(map_info.height * map_info.resolution / SCAN_CELL_M)),
                      int(math.ceil(map_info.width * map_info.resolution / SCAN_CELL_M)))
        self.scan_hits = np.zeros(scan_shape, dtype=np.uint32)
        self.scan_free = np.zeros(scan_shape, dtype=np.uint32)
        self.grid = map_info
        self.build_grids(self.map_occupied)
        self.get_logger().info(
            f'Map received: {map_info.width} x {map_info.height} cells at {map_info.resolution:.3f} m, '
            f'origin=({map_info.origin.position.x:.2f}, {map_info.origin.position.y:.2f}), '
            f'{int(self.map_occupied.sum())} occupied; planning on {self.clearance.shape[1]} x '
            f'{self.clearance.shape[0]} cells at {self.plan_res:.3f} m.')

    def build_grids(self, occupied):
        '''
        Description:    Builds the coarse planning grid and the clearance maps from a rock grid.

        Args:
            occupied        (ndarray):          full-resolution bool grid [row, col], True on a rock

        Returns:
        '''
        resolution = self.grid.resolution
        self.occupied = occupied

        # The arena map is fine (5 mm); searching it cell by cell is needlessly slow.
        # Each coarse cell keeps the WORST clearance of the fine cells inside it.
        plan_resolution = PLAN_RESOLUTION_M if distance_transform_edt is not None else PLAN_RESOLUTION_FALLBACK_M
        coarse_factor = max(1, int(round(plan_resolution / resolution)))
        self.plan_res = resolution * coarse_factor
        cap_m = ROBOT_RADIUS_M + SOFT_MARGIN_M + 0.5                                    # clearances beyond this never matter
        height, width = self.occupied.shape
        padded_height = -(-height // coarse_factor) * coarse_factor
        padded_width = -(-width // coarse_factor) * coarse_factor
        coarse_shape = (padded_height // coarse_factor, coarse_factor,
                        padded_width // coarse_factor, coarse_factor)

        # Clearance is made centre-to-nearest-rock-EDGE by subtracting half a cell
        # diagonal, so a circle that clears it cannot graze a rock cell.
        if distance_transform_edt is not None:
            fine_clearance = (compute_clearance(self.occupied, resolution, cap_m)
                              - resolution * math.sqrt(0.5))
            padded_clearance = np.full((padded_height, padded_width), cap_m)
            padded_clearance[:height, :width] = fine_clearance
            self.fine_clearance = fine_clearance
            self.clearance = padded_clearance.reshape(coarse_shape).min(axis=(1, 3))
        else:
            padded_occupied = np.zeros((padded_height, padded_width), dtype=bool)
            padded_occupied[:height, :width] = self.occupied
            coarse_occupied = padded_occupied.reshape(coarse_shape).any(axis=(1, 3))
            self.clearance = (compute_clearance(coarse_occupied, self.plan_res, cap_m)
                              - self.plan_res * math.sqrt(0.5))

    def scancb(self, data):
        '''
        Description:    Callback function for the lidar. Adds the scan's hits, placed in the
                        map frame from the current /odom pose, to the lidar hit counts, and
                        the cells its beams passed through to the free counts.

        Args:
            data            (LaserScan):        One sweep of the lidar

        Returns:
        '''
        if self.scan_hits is None or self.odom is None:
            return
        x, y, yaw, _, angular_speed = self.odom
        if angular_speed > SCAN_MAX_TURN_RPS:
            return

        ranges = np.asarray(data.ranges, dtype=float)
        angles = data.angle_min + data.angle_increment * np.arange(len(ranges)) + LIDAR_YAW_RAD
        valid = (np.isfinite(ranges) & (ranges > data.range_min)
                 & (ranges < min(data.range_max * 0.98, SCAN_MAX_RANGE_M)))
        if not valid.any():
            return
        lidar_x = x + LIDAR_OFFSET_X_M * math.cos(yaw)
        lidar_y = y + LIDAR_OFFSET_X_M * math.sin(yaw)
        hit_x = lidar_x + ranges[valid] * np.cos(yaw + angles[valid])
        hit_y = lidar_y + ranges[valid] * np.sin(yaw + angles[valid])

        keep = np.hypot(hit_x - ARM_BASE_XY[0], hit_y - ARM_BASE_XY[1]) > ARM_IGNORE_RADIUS_M
        cols = np.floor((hit_x[keep] - self.grid.origin.position.x) / SCAN_CELL_M).astype(int)
        rows = np.floor((hit_y[keep] - self.grid.origin.position.y) / SCAN_CELL_M).astype(int)
        inside = (rows >= 0) & (cols >= 0) & (rows < self.scan_hits.shape[0]) & (cols < self.scan_hits.shape[1])
        np.add.at(self.scan_hits, (rows[inside], cols[inside]), 1)

        # Cells each beam passed through before its hit, sampled every SCAN_CELL_M
        steps = np.arange(SCAN_CELL_M, SCAN_MAX_RANGE_M, SCAN_CELL_M)
        reach = steps[None, :] < (ranges[valid] - SCAN_FREE_STOP_M)[:, None]
        beam, step = np.nonzero(reach)
        beam_angle = yaw + angles[valid][beam]
        free_x = lidar_x + steps[step] * np.cos(beam_angle)
        free_y = lidar_y + steps[step] * np.sin(beam_angle)
        cols = np.floor((free_x - self.grid.origin.position.x) / SCAN_CELL_M).astype(int)
        rows = np.floor((free_y - self.grid.origin.position.y) / SCAN_CELL_M).astype(int)
        inside = (rows >= 0) & (cols >= 0) & (rows < self.scan_free.shape[0]) & (cols < self.scan_free.shape[1])
        flat = np.unique(rows[inside] * self.scan_free.shape[1] + cols[inside])
        self.scan_free.flat[flat] += 1
        self.scans_used += 1

    def add_seen_rocks(self):
        '''
        Description:    Rebuilds the planning grids from /map plus every rock cell the lidar
                        has confirmed, so the next plan goes round the rocks as they stand.

        Args:
        Returns:
        '''
        seen = ((self.scan_hits >= SCAN_MIN_HITS)
                & (self.scan_hits >= SCAN_HIT_RATIO * (self.scan_hits + self.scan_free)))
        factor = SCAN_CELL_M / self.grid.resolution
        rows = np.minimum((np.arange(self.map_occupied.shape[0]) / factor).astype(int), seen.shape[0] - 1)
        cols = np.minimum((np.arange(self.map_occupied.shape[1]) / factor).astype(int), seen.shape[1] - 1)
        seen_fine = seen[np.ix_(rows, cols)]
        cell_x = self.grid.origin.position.x + (np.arange(self.map_occupied.shape[1]) + 0.5) * self.grid.resolution
        cell_y = self.grid.origin.position.y + (np.arange(self.map_occupied.shape[0]) + 0.5) * self.grid.resolution
        for pose in (home_pose, ore_drop_pose, arm_pose):
            near_x = np.abs(cell_x - pose[0]) <= STOP_POSE_CLEAR_RADIUS_M
            near_y = np.abs(cell_y - pose[1]) <= STOP_POSE_CLEAR_RADIUS_M
            if near_x.any() and near_y.any():
                block = np.ix_(near_y, near_x)
                distance = np.hypot(cell_x[near_x][None, :] - pose[0], cell_y[near_y][:, None] - pose[1])
                seen_fine[block] &= distance > STOP_POSE_CLEAR_RADIUS_M
        added = seen_fine & ~self.map_occupied
        self.build_grids(self.map_occupied | seen_fine)
        self.get_logger().info(
            f'Lidar: {self.scans_used} scans, {int(added.sum() * self.grid.resolution ** 2 * 1e4)} cm2 '
            f'of rock not on /map added to the planning map.')

    def odomcb(self, data):
        '''
        Description:    Callback function for the odometry topic. Stores the position,
                        heading and speed of the base.

        Args:
            data            (Odometry):         Pose and velocity of the base

        Returns:
        '''
        position = data.pose.pose.position
        twist = data.twist.twist
        stamp = data.header.stamp.sec + data.header.stamp.nanosec * 1e-9

        # Exponential smoothing of the signed speeds: the noise averages out, a real
        # movement still shows within about SPEED_FILTER_TIME_S
        if self.smooth_speeds is None or self.last_odom_time is None or stamp <= self.last_odom_time:
            self.smooth_speeds = (twist.linear.x, twist.angular.z)
        else:
            weight = min(1.0, (stamp - self.last_odom_time) / SPEED_FILTER_TIME_S)
            self.smooth_speeds = (self.smooth_speeds[0] + weight * (twist.linear.x - self.smooth_speeds[0]),
                                  self.smooth_speeds[1] + weight * (twist.angular.z - self.smooth_speeds[1]))
        self.last_odom_time = stamp
        self.odom = (position.x, position.y, yaw_from_quaternion(data.pose.pose.orientation),
                     abs(self.smooth_speeds[0]), abs(self.smooth_speeds[1]))

    def packagetakencb(self, data):
        '''
        Description:    Callback function for /package_taken. Once the arm has lifted the
                        parked package off the deck, the eBot may leave the arm.

        Args:
            data            (Int32):            number of packages lifted off the deck so far

        Returns:
        '''
        if data.data > self.packages_taken:
            self.packages_taken = data.data
            self.get_logger().info(f'Package {data.data} taken by the arm: eBot free to leave.')

    def world_to_cell(self, x, y, resolution, grid_shape):
        '''
        Description:    Converts map coordinates to a cell of a grid that shares the map's
                        origin.

        Args:
            x               (float):            x in the map frame, metres
            y               (float):            y in the map frame, metres
            resolution      (float):            metres per cell of the grid
            grid_shape      (tuple):            (rows, cols) of the grid

        Returns:
            cell            (tuple):            (row, col), or None if outside the grid
        '''
        col = int(math.floor((x - self.grid.origin.position.x) / resolution))
        row = int(math.floor((y - self.grid.origin.position.y) / resolution))
        if 0 <= row < grid_shape[0] and 0 <= col < grid_shape[1]:
            return row, col
        return None

    def plan_cell(self, x, y):
        '''
        Description:    Converts map coordinates to a planning-grid cell.

        Args:
            x               (float):            x in the map frame, metres
            y               (float):            y in the map frame, metres

        Returns:
            cell            (tuple):            (row, col), or None if outside the map
        '''
        cell = self.world_to_cell(x, y, self.plan_res, self.clearance.shape)

        # The planning grid is padded up to whole coarse cells; that padding is not map.
        if cell is None or self.world_to_cell(x, y, self.grid.resolution, self.occupied.shape) is None:
            return None
        return cell

    def cell_to_world(self, row, col):
        '''
        Description:    Converts a planning-grid cell to the map coordinates of its centre.

        Args:
            row             (int):              row of the planning grid
            col             (int):              column of the planning grid

        Returns:
            point           (tuple):            (x, y) in the map frame, metres
        '''
        return (self.grid.origin.position.x + (col + 0.5) * self.plan_res,
                self.grid.origin.position.y + (row + 0.5) * self.plan_res)

    def segment_clearance(self, seg_start, seg_end, clearance=None):
        '''
        Description:    Finds the lowest clearance along a straight segment.

        Args:
            seg_start       (tuple):            (x, y) where the segment begins
            seg_end         (tuple):            (x, y) where the segment ends
            clearance       (ndarray):          planning-grid clearance to read (default: self.clearance)

        Returns:
            lowest          (float):            lowest clearance in metres, or -1 if the segment leaves the map
        '''
        if clearance is None:
            clearance = self.clearance
        length = math.hypot(seg_end[0] - seg_start[0], seg_end[1] - seg_start[1])
        num_samples = max(1, int(math.ceil(length / (self.plan_res * 0.5))))
        lowest = math.inf
        for sample in range(num_samples + 1):
            fraction = sample / num_samples
            cell = self.plan_cell(seg_start[0] + (seg_end[0] - seg_start[0]) * fraction,
                                  seg_start[1] + (seg_end[1] - seg_start[1]) * fraction)
            if cell is None:
                return -1.0
            lowest = min(lowest, clearance[cell])
        return lowest

    def segment_hits_rock(self, seg_start, seg_end):
        '''
        Description:    Checks a straight segment against the full-resolution map.

        Args:
            seg_start       (tuple):            (x, y) where the segment begins
            seg_end         (tuple):            (x, y) where the segment ends

        Returns:
            hits            (bool):             True if it crosses an occupied cell or leaves the map
        '''
        resolution = self.grid.resolution
        length = math.hypot(seg_end[0] - seg_start[0], seg_end[1] - seg_start[1])
        num_samples = max(1, int(math.ceil(length / (resolution * 0.5))))
        for sample in range(num_samples + 1):
            fraction = sample / num_samples
            cell = self.world_to_cell(seg_start[0] + (seg_end[0] - seg_start[0]) * fraction,
                                      seg_start[1] + (seg_end[1] - seg_start[1]) * fraction,
                                      resolution, self.occupied.shape)
            if cell is None or self.occupied[cell]:
                return True
        return False

    def build_blocked(self, hard_radius, start_cell, end_cell):
        '''
        Description:    Builds the costmap: cells the eBot centre may not enter, with the
                        start and end poses kept reachable.

        Args:
            hard_radius     (float):            closest the eBot centre may come to a rock, metres
            start_cell      (tuple):            (row, col) of the step's start pose
            end_cell        (tuple):            (row, col) of the step's end pose

        Returns:
            blocked         (ndarray):          bool planning grid, True where the centre may not go
            effective       (ndarray):          clearance used for shortcutting: opened-up cells near
                                                the endpoints count as fully clear, so a pose wedged
                                                next to a rock does not lower the bar elsewhere
        '''
        blocked = self.clearance < hard_radius
        effective = self.clearance.copy()
        row_index, col_index = np.indices(blocked.shape)
        free_radius_cells = ENDPOINT_FREE_RADIUS_M / self.plan_res

        # Open up the area round each endpoint, as long as it keeps a minimum clearance.
        for (row, col), min_clearance in ((start_cell, self.start_min_clearance),
                                          (end_cell, ENDPOINT_MIN_CLEARANCE_M)):
            near_endpoint = (row_index - row) ** 2 + (col_index - col) ** 2 <= free_radius_cells ** 2
            opened = near_endpoint & (self.clearance >= min_clearance)
            blocked[opened] = False
            effective[opened] = math.inf
            blocked[row, col] = False
            effective[row, col] = math.inf
        return blocked, effective

    def astar(self, blocked, start_cell, end_cell, hard_radius, soft_radius, soft_weight):
        '''
        Description:    8-connected A* over the planning grid. Steps through cells closer
                        to a rock than 'soft_radius' cost extra, so the path keeps its
                        distance wherever a detour is cheap.

        Args:
            blocked         (ndarray):          bool planning grid, True where the centre may not go
            start_cell      (tuple):            (row, col) to search from
            end_cell        (tuple):            (row, col) to search to
            hard_radius     (float):            closest the eBot centre may come to a rock, metres
            soft_radius     (float):            clearance below which cells cost extra, metres
            soft_weight     (float):            extra cost at the hard radius (0 for none)

        Returns:
            cells           (list):             [(row, col), ...] from start to end, or None if unreachable
        '''
        height, width = blocked.shape
        free_cells = (~blocked).ravel().tolist()

        # Extra cost per cell: 0 at the soft radius or beyond, 'soft_weight' at the hard radius.
        intrusion = np.clip((soft_radius - self.clearance) / (soft_radius - hard_radius + 1e-9), 0.0, 1.0)
        penalty = (1.0 + soft_weight * intrusion ** 2).ravel().tolist()

        # Cells are handled as flat indices (row * width + col): faster than tuples.
        start_index = start_cell[0] * width + start_cell[1]
        goal_index = end_cell[0] * width + end_cell[1]
        goal_row, goal_col = end_cell
        sqrt2 = math.sqrt(2.0)
        moves = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                 (-1, -1, sqrt2), (-1, 1, sqrt2), (1, -1, sqrt2), (1, 1, sqrt2)]    # (row step, col step, length)

        g_cost = {start_index: 0.0}                                                     # cheapest known cost to each cell
        parent = {start_index: None}                                                    # cell each one was reached from
        open_heap = [(octile_distance(start_cell[0] - goal_row, start_cell[1] - goal_col), 0.0, start_index)]
        closed = set()

        while open_heap:
            _, cost_so_far, index = heapq.heappop(open_heap)
            if index in closed:
                continue

            # Goal reached: walk the parents back to the start.
            if index == goal_index:
                cells = []
                while index is not None:
                    cells.append((index // width, index % width))
                    index = parent[index]
                return cells[::-1]

            closed.add(index)
            row, col = divmod(index, width)
            for row_step, col_step, step_length in moves:
                next_row, next_col = row + row_step, col + col_step
                if not (0 <= next_row < height and 0 <= next_col < width):
                    continue
                next_index = next_row * width + next_col
                if not free_cells[next_index] or next_index in closed:
                    continue

                # A diagonal step may not squeeze between two blocked cells.
                if row_step and col_step and not (free_cells[row * width + next_col]
                                                  and free_cells[next_row * width + col]):
                    continue

                next_cost = cost_so_far + step_length * penalty[next_index]
                if next_cost < g_cost.get(next_index, math.inf):
                    g_cost[next_index] = next_cost
                    parent[next_index] = index
                    estimate = next_cost + octile_distance(next_row - goal_row, next_col - goal_col)
                    heapq.heappush(open_heap, (estimate, next_cost, next_index))
        return None

    def shortcut(self, points, clearances, effective, hard_radius, soft_radius):
        '''
        Description:    Drops every point that a straight segment can skip, so the jagged
                        grid path becomes a few straight legs. A shortcut must keep the
                        soft clearance, or about as much as the A* path it replaces had,
                        so it never pulls the path closer to a rock than A* chose to go.

        Args:
            points          (list):             [(x, y), ...] of the A* path, cell by cell
            clearances      (list):             effective clearance of each of those points
            effective       (ndarray):          clearance grid from build_blocked()
            hard_radius     (float):            closest the eBot centre may come to a rock, metres
            soft_radius     (float):            clearance a shortcut keeps where it can, metres

        Returns:
            corners         (list):             [(x, y), ...] the points that are kept
        '''
        corners = [points[0]]
        anchor = 0
        while anchor < len(points) - 1:

            # Extend the leg from 'anchor' as far as it stays clear enough.
            farthest = anchor + 1
            astar_floor = min(clearances[anchor], clearances[farthest])
            while farthest + 1 < len(points):
                astar_floor = min(astar_floor, clearances[farthest + 1])
                required_clearance = max(hard_radius, min(soft_radius, astar_floor) - SHORTCUT_TOLERANCE_M)
                if self.segment_clearance(points[anchor], points[farthest + 1], effective) < required_clearance:
                    break
                farthest += 1
            corners.append(points[farthest])
            anchor = farthest
        return corners

    def route_corners(self, start, end, start_cell, end_cell, hard_radius, soft_radius, soft_weight):
        '''
        Description:    One A* route from 'start' to 'end', shortcut to straight legs.

        Args:
            start           (tuple):            (x, y, yaw) where the step begins
            end             (tuple):            (x, y, yaw) where the step ends
            start_cell      (tuple):            planning cell of 'start'
            end_cell        (tuple):            planning cell of 'end'
            hard_radius     (float):            closest the eBot centre may come to a rock, metres
            soft_radius     (float):            clearance below which A* cells cost extra, metres
            soft_weight     (float):            extra A* cost at the hard radius

        Returns:
            corners         (list):             [(x, y), ...] corners of the route, or None if there is none
        '''
        blocked, effective = self.build_blocked(hard_radius, start_cell, end_cell)
        cells = self.astar(blocked, start_cell, end_cell, hard_radius, soft_radius, soft_weight)
        if cells is None:
            return None

        # Cells to points, with the endpoints exactly on the step's poses, then shortcut.
        points = [self.cell_to_world(row, col) for row, col in cells]
        points[0] = (start[0], start[1])
        points[-1] = (end[0], end[1])
        clearances = [float(effective[cell]) for cell in cells]
        corners = self.shortcut(points, clearances, effective, hard_radius, soft_radius)

        # Final check against the full map: never return a route through a rock.
        if any(self.segment_hits_rock(leg_start, leg_end) for leg_start, leg_end in zip(corners, corners[1:])):
            return None
        return corners

    def taut_leg_clear(self, leg_start, leg_end, start, end):
        '''
        Description:    Checks a leg against the full-resolution clearance map: TAUT_RADIUS_M
                        everywhere, relaxed to ENDPOINT_MIN_CLEARANCE_M near the step's poses.

        Args:
            leg_start       (tuple):            (x, y) where the leg begins
            leg_end         (tuple):            (x, y) where the leg ends
            start           (tuple):            (x, y, yaw) where the step begins
            end             (tuple):            (x, y, yaw) where the step ends

        Returns:
            clear           (bool):             True if the whole leg keeps the clearance it needs
        '''
        length = math.hypot(leg_end[0] - leg_start[0], leg_end[1] - leg_start[1])
        fractions = np.linspace(0.0, 1.0, max(2, int(math.ceil(length / TAUT_SAMPLE_M)) + 1))
        sample_x = leg_start[0] + (leg_end[0] - leg_start[0]) * fractions
        sample_y = leg_start[1] + (leg_end[1] - leg_start[1]) * fractions
        cols = np.floor((sample_x - self.grid.origin.position.x) / self.grid.resolution).astype(int)
        rows = np.floor((sample_y - self.grid.origin.position.y) / self.grid.resolution).astype(int)
        height, width = self.fine_clearance.shape
        if rows.min() < 0 or cols.min() < 0 or rows.max() >= height or cols.max() >= width:
            return False

        near_start = np.hypot(sample_x - start[0], sample_y - start[1]) <= ENDPOINT_FREE_RADIUS_M
        near_end = np.hypot(sample_x - end[0], sample_y - end[1]) <= ENDPOINT_FREE_RADIUS_M
        required = np.where(near_end, ENDPOINT_MIN_CLEARANCE_M, self.taut_radius)
        required = np.where(near_start, min(self.start_min_clearance, self.taut_radius), required)
        return bool(np.all(self.fine_clearance[rows, cols] >= required))

    def tighten(self, corners, start, end, cut_corners):
        '''
        Description:    Pulls a route taut like a string: drops every corner a straight leg
                        can skip, slides the rest toward the line between their neighbours
                        for as long as both legs stay clear, and cuts across corners so the
                        route can bend round a curved rock instead of one sharp corner.

        Args:
            corners         (list):             [(x, y), ...] corners of the route
            start           (tuple):            (x, y, yaw) where the step begins
            end             (tuple):            (x, y, yaw) where the step ends
            cut_corners     (bool):             also cut across corners (run this after a pass without)

        Returns:
            corners         (list):             [(x, y), ...] corners of the tightened route
        '''
        corners = list(corners)
        for _ in range(TAUT_ITERATIONS):
            moved = False
            index = 1
            while index < len(corners) - 1:
                before, corner, after = corners[index - 1], corners[index], corners[index + 1]
                if self.taut_leg_clear(before, after, start, end):
                    corners.pop(index)
                    moved = True
                    continue

                # Binary search for the furthest slide toward the neighbours' midpoint.
                midpoint = ((before[0] + after[0]) / 2.0, (before[1] + after[1]) / 2.0)
                low, high = 0.0, 1.0
                for _ in range(12):
                    fraction = (low + high) / 2.0
                    candidate = (corner[0] + (midpoint[0] - corner[0]) * fraction,
                                 corner[1] + (midpoint[1] - corner[1]) * fraction)
                    if (self.taut_leg_clear(before, candidate, start, end)
                            and self.taut_leg_clear(candidate, after, start, end)):
                        low = fraction
                    else:
                        high = fraction
                if low * math.hypot(midpoint[0] - corner[0], midpoint[1] - corner[1]) > 1e-4:
                    corner = (corner[0] + (midpoint[0] - corner[0]) * low,
                              corner[1] + (midpoint[1] - corner[1]) * low)
                    corners[index] = corner
                    moved = True

                # Cut the corner: replace it with one point on each leg, as far back as the
                # cut between them stays clear. Kept only if it saves a measurable length.
                cut = self.corner_cut(before, corner, after, start, end) if cut_corners else None
                if cut is not None:
                    corners[index:index + 1] = list(cut)
                    moved = True
                    index += 1
                index += 1
            if not moved:
                break
        return corners

    def corner_cut(self, before, corner, after, start, end):
        '''
        Description:    Finds the deepest clear cut across a corner, between one point on
                        each of its legs at the same distance back from the corner.

        Args:
            before          (tuple):            (x, y) of the previous corner
            corner          (tuple):            (x, y) of the corner to cut
            after           (tuple):            (x, y) of the next corner
            start           (tuple):            (x, y, yaw) where the step begins
            end             (tuple):            (x, y, yaw) where the step ends

        Returns:
            cut             (tuple):            the two new points, or None if no cut saves at least CUT_MIN_SAVING_M
        '''
        back_length = math.hypot(before[0] - corner[0], before[1] - corner[1])
        ahead_length = math.hypot(after[0] - corner[0], after[1] - corner[1])
        reach = 0.5 * min(back_length, ahead_length)                                    # leave room for the neighbours' own cuts
        if reach < 1e-3:
            return None

        def cut_points(distance):
            '''
            Description:    The two ends of a cut 'distance' back from the corner along each leg.

            Args:
                distance        (float):            how far back from the corner, metres

            Returns:
                cut             (tuple):            ((x, y) on the leg before, (x, y) on the leg after)
            '''
            return ((corner[0] + (before[0] - corner[0]) * distance / back_length,
                     corner[1] + (before[1] - corner[1]) * distance / back_length),
                    (corner[0] + (after[0] - corner[0]) * distance / ahead_length,
                     corner[1] + (after[1] - corner[1]) * distance / ahead_length))

        # Binary search for the deepest clear cut. All three new legs are checked: the
        # leftover pieces of the old legs are sampled at different points than before.
        low, high = 0.0, reach
        for _ in range(12):
            distance = (low + high) / 2.0
            cut_start, cut_end = cut_points(distance)
            if (self.taut_leg_clear(cut_start, cut_end, start, end)
                    and self.taut_leg_clear(before, cut_start, start, end)
                    and self.taut_leg_clear(cut_end, after, start, end)):
                low = distance
            else:
                high = distance
        if low <= 0.0:
            return None
        cut_start, cut_end = cut_points(low)
        saving = 2.0 * low - math.hypot(cut_end[0] - cut_start[0], cut_end[1] - cut_start[1])
        return (cut_start, cut_end) if saving >= CUT_MIN_SAVING_M else None

    def plan_path(self, start, end):
        '''
        Description:    Plans a path from 'start' to 'end' that stays clear of every rock.

        Args:
            start           (tuple):            (x, y, yaw) where the step begins, in the map frame
            end             (tuple):            (x, y, yaw) where the step ends, in the map frame

        Returns:
            points          (list):             [(x, y), ...] from 'start' to 'end', or None if no path was found
        '''
        start_cell = self.plan_cell(start[0], start[1])
        end_cell = self.plan_cell(end[0], end[1])
        if start_cell is None or end_cell is None:
            self.get_logger().error('Start or end pose lies outside the map.')
            return None

        at_stop_pose = any(math.hypot(start[0] - pose[0], start[1] - pose[1]) <= STOP_POSE_MATCH_M
                           for pose in (home_pose, ore_drop_pose, arm_pose))
        if at_stop_pose:
            self.start_min_clearance = ENDPOINT_MIN_CLEARANCE_M
        else:
            start_clearance = float(self.clearance[start_cell]) - REPLAN_START_SLACK_M
            self.start_min_clearance = max(ENDPOINT_MIN_CLEARANCE_M, min(TAUT_RADIUS_M, start_clearance))

        # Tightened routes: the shortest that keeps TAUT_RADIUS_M plus the hard margin
        # everywhere wins. A smaller margin is tried only if no route keeps the larger one.
        for hard_margin in HARD_MARGINS_M if TAUT_RADIUS_M is not None and self.fine_clearance is not None else []:
            self.taut_radius = TAUT_RADIUS_M + hard_margin
            best_corners, best_length = None, math.inf
            for robot_radius, soft_weight in ROUTE_VARIANTS:
                robot_radius += hard_margin
                route = self.route_corners(start, end, start_cell, end_cell,
                                           robot_radius, robot_radius + SOFT_MARGIN_M, soft_weight)
                if route is None:
                    continue

                # Tightening settles into different shapes depending on the order of moves,
                # so try both: slide fully and then cut corners, or cut corners from the start.
                slid_then_cut = self.tighten(self.tighten(route, start, end, cut_corners=False),
                                             start, end, cut_corners=True)
                cut_throughout = self.tighten(route, start, end, cut_corners=True)
                for corners in (slid_then_cut, cut_throughout):
                    legs = list(zip(corners, corners[1:]))
                    if not all(self.taut_leg_clear(leg_start, leg_end, start, end) for leg_start, leg_end in legs):
                        continue
                    length = sum(math.hypot(leg_end[0] - leg_start[0], leg_end[1] - leg_start[1])
                                 for leg_start, leg_end in legs)
                    if length < best_length:
                        best_corners, best_length = corners, length
            if best_corners is not None:
                self.get_logger().info(
                    f'Planned {len(best_corners)} corners, {best_length:.2f} m, pulled taut at '
                    f'{self.taut_radius:.3f} m from the rocks (eBot radius {ROBOT_RADIUS_M:.2f} m).')
                return self.densify(best_corners)
            self.get_logger().warning(f'No tightened route keeps a {hard_margin:.2f} m margin.')
        if TAUT_RADIUS_M is not None:
            self.get_logger().warning('No tightened route kept its clearance; using the plain A* path.')

        # Plain A* path, relaxing the hard margin only if no path exists.
        for hard_margin in HARD_MARGINS_M:
            hard_radius = ROBOT_RADIUS_M + hard_margin
            corners = self.route_corners(start, end, start_cell, end_cell, hard_radius,
                                         ROBOT_RADIUS_M + SOFT_MARGIN_M, SOFT_COST_WEIGHT)
            if corners is None:
                self.get_logger().warning(f'No path with hard margin {hard_margin:.2f} m; relaxing.')
                continue
            legs = list(zip(corners, corners[1:]))
            length = sum(math.hypot(leg_end[0] - leg_start[0], leg_end[1] - leg_start[1])
                         for leg_start, leg_end in legs)
            tightest = min(self.segment_clearance(leg_start, leg_end) for leg_start, leg_end in legs)
            self.get_logger().info(
                f'Planned {len(corners)} corners, {length:.2f} m, '
                f'closest rock {tightest:.2f} m from the centre (eBot radius {ROBOT_RADIUS_M:.2f} m).')
            return self.densify(corners)
        return None

    def densify(self, points):
        '''
        Description:    Splits each straight leg into poses about PATH_SPACING_M apart.

        Args:
            points          (list):             [(x, y), ...] corners of the path

        Returns:
            dense           (list):             [(x, y), ...] the same path, evenly filled in
        '''
        dense = [points[0]]
        for leg_start, leg_end in zip(points, points[1:]):
            leg_length = math.hypot(leg_end[0] - leg_start[0], leg_end[1] - leg_start[1])
            num_pieces = max(1, int(math.ceil(leg_length / PATH_SPACING_M)))
            for piece in range(1, num_pieces + 1):
                fraction = piece / num_pieces
                dense.append((leg_start[0] + (leg_end[0] - leg_start[0]) * fraction,
                              leg_start[1] + (leg_end[1] - leg_start[1]) * fraction))
        dense[-1] = points[-1]
        return dense

    def endpoint_yaw(self, pose, heading):
        '''
        Description:    Picks the yaw for a path's first or last pose. Home must face 0;
                        the ore drop and arm poses take whichever of 0 / pi is closer to
                        'heading'.

        Args:
            pose            (tuple):            (x, y, yaw) of the step's start or end
            heading         (float):            direction the eBot faces or travels there, radians

        Returns:
            yaw             (float):            yaw for the pose, radians
        '''
        if pose == home_pose:
            return 0.0
        return 0.0 if abs(normalize_angle(heading)) <= math.pi / 2.0 else math.pi

    def publish_path(self, points, start, end):
        '''
        Description:    Publishes 'points' on /ebot_path as a nav_msgs/Path.

        Args:
            points          (list):             [(x, y), ...] as returned by plan_path()
            start           (tuple):            (x, y, yaw) where the step begins
            end             (tuple):            (x, y, yaw) where the step ends

        Returns:
        '''
        path = Path()
        path.header.frame_id = map_frame
        path.header.stamp = self.get_clock().now().to_msg()

        first_yaw = self.endpoint_yaw(start, self.odom[2])
        last_heading = math.atan2(points[-1][1] - points[-2][1], points[-1][0] - points[-2][0])
        last_yaw = self.endpoint_yaw(end, last_heading)
        self.leg_end_yaw = last_yaw

        for index, (x, y) in enumerate(points):

            # Endpoints take the step's yaw; the poses in between face along the path.
            if index == 0:
                yaw = first_yaw
            elif index == len(points) - 1:
                yaw = last_yaw
            else:
                next_x, next_y = points[index + 1]
                yaw = math.atan2(next_y - y, next_x - x)
            pose = PoseStamped()
            pose.header.frame_id = map_frame
            pose.header.stamp = path.header.stamp
            pose.pose.position.x = float(x)
            pose.pose.position.y = float(y)
            pose.pose.orientation.z = math.sin(yaw / 2.0)
            pose.pose.orientation.w = math.cos(yaw / 2.0)
            path.poses.append(pose)

        self.path_pub.publish(path)

    def request_ore_package(self):
        '''
        Description:    Calls /spawn_ore_package once the eBot stands still on the ore drop
                        pose, without blocking; the reply arrives in spawn_done_cb().

        Args:
        Returns:
        '''
        now = self.sim_time_s()
        if now - self.last_spawn_t < SPAWN_RETRY_S:
            return
        self.last_spawn_t = now
        if not self.spawn_client.service_is_ready():
            self.get_logger().warning('Waiting for /spawn_ore_package service...')
            return
        self.spawn_pending = True
        self.spawn_attempts += 1
        future = self.spawn_client.call_async(Trigger.Request())
        future.add_done_callback(self.spawn_done_cb)
        self.get_logger().info('At the ore drop pose and still; requesting the ore package.')

    def spawn_done_cb(self, future):
        '''
        Description:    Callback for the /spawn_ore_package reply.

        Args:
            future          (Future):           the finished service call

        Returns:
        '''
        self.spawn_pending = False

        # A failed call is logged and retried, never allowed to kill the node.
        try:
            response = future.result()
        except Exception as error:
            self.get_logger().error(f'Ore package request failed: {error}')
            return
        self.get_logger().info(
            f'Ore package reply: success={response.success}, message="{response.message}"')
        if response.success:
            self.packages_granted += 1

    def sim_time_s(self):
        '''
        Description:    Current simulation time.

        Args:
        Returns:
            now             (float):            seconds on the node's clock
        '''
        return self.get_clock().now().nanoseconds * 1e-9

    def at_pose_and_still(self, pose, exact_yaw=None):
        '''
        Description:    Checks /odom against the arrival tolerances of a pose.

        Args:
            pose            (tuple):            (x, y, yaw) to check against
            exact_yaw       (float):            yaw that must be matched, e.g. the leg's last path pose (None: 0 or 3.14)

        Returns:
            arrived         (bool):             True when within tolerance and not moving
        '''
        x, y, yaw, linear_speed, angular_speed = self.odom
        if math.hypot(pose[0] - x, pose[1] - y) > POSITION_TOLERANCE_M:
            return False
        if exact_yaw is not None:
            valid_yaws = [exact_yaw]
        else:
            valid_yaws = [0.0] if pose == home_pose else [0.0, math.pi]
        if min(abs(normalize_angle(yaw - valid_yaw)) for valid_yaw in valid_yaws) > YAW_TOLERANCE_RAD:
            return False
        return linear_speed <= MAX_STILL_LINEAR_MPS and angular_speed <= MAX_STILL_ANGULAR_RPS

    def plan_with_fallback(self, start, end):
        '''
        Description:    Plans on /map plus the lidar rocks; if that leaves no way through,
                        plans again on /map alone, so a wrong lidar reading can never strand
                        the eBot (replan_if_blocked() still guards the drive).

        Args:
            start           (tuple):            (x, y, yaw) where the path begins
            end             (tuple):            (x, y, yaw) where the path ends

        Returns:
            points          (list):             [(x, y), ...] from 'start' to 'end', or None if no path was found
        '''
        self.add_seen_rocks()
        points = self.plan_path(start, end)
        if points is not None:
            return points
        self.get_logger().warning('No path round the lidar rocks; planning on /map alone.')
        self.build_grids(self.map_occupied)
        return self.plan_path(start, end)

    def replan_if_blocked(self, end):
        '''
        Description:    Plans the step again from where the eBot stands if it has been
                        stopped for BLOCKED_TIME_S away from the step's end: something the
                        lidar sees is in the way.

        Args:
            end             (tuple):            (x, y, yaw) where the step ends

        Returns:
        '''
        x, y, yaw, linear_speed, angular_speed = self.odom
        now = self.sim_time_s()
        near_end = math.hypot(end[0] - x, end[1] - y) <= POSITION_TOLERANCE_M
        if near_end or linear_speed > BLOCKED_SPEED_MPS or angular_speed > BLOCKED_SPEED_MPS:
            self.stopped_since = None
            return
        if self.stopped_since is None:
            self.stopped_since = now
            return
        if now - self.stopped_since < BLOCKED_TIME_S or now - self.last_replan_t < REPLAN_INTERVAL_S:
            return

        self.last_replan_t = now
        self.stopped_since = None
        self.get_logger().warning(
            f'Step {self.step + 1}: stopped at ({x:.2f}, {y:.2f}) for {BLOCKED_TIME_S:.0f} s; '
            'planning again round what the lidar sees.')
        here = (x, y, yaw)
        points = self.plan_with_fallback(here, end)
        if points is None:
            self.get_logger().error(f'Step {self.step + 1}: no way round from here; will retry.')
            return
        self.publish_path(points, here, end)
        self.get_logger().info(f'Step {self.step + 1} path re-published: {len(points)} poses from ({x:.2f}, {y:.2f}).')

    def next_step(self):
        '''
        Description:    Moves on to the next step of the lap, or finishes after the last.

        Args:
        Returns:
        '''
        self.step += 1
        self.path_sent = False
        self.started_moving = False
        self.settled_since = None
        if self.step >= len(self.steps):
            self.finished = True
            self.get_logger().info('Task 4B eBot complete: home reached.')

    def process_planning(self):
        '''
        Description:    Timer function used to plan, publish and request, step by step.

        Args:
        Returns:
        '''
        # An uncaught exception kills the node, so every cycle is guarded.
        try:
            self.planning_cycle()
        except Exception as error:
            self.get_logger().error(f'Planning cycle failed: {error}')

    def planning_cycle(self):
        '''
        Description:    One planning cycle: publish the leg's path while the eBot stands
                        at its start, then wait for the follower to finish it, request a
                        package at the ore drop pose, announce it on /ebot_at_arm beside the
                        arm, and hold the eBot there until the arm has taken it.

        Args:
        Returns:
        '''
        if self.grid is None or self.odom is None or self.finished:
            return

        start, end = self.steps[self.step]

        # Plan and publish once, while the eBot stands still at the step's start. A leg
        # from the arm also waits: the eBot stays put until the package is off its deck.
        if not self.path_sent:
            if start == arm_pose and self.packages_taken < self.parked_package:
                return
            if not self.at_pose_and_still(start):
                return
            if self.step == 0 and self.scans_used < SCANS_BEFORE_FIRST_PLAN:
                return
            points = self.plan_with_fallback(start, end)
            if points is None:
                now = self.sim_time_s()
                if now - self.last_fail_log > 5.0:
                    self.get_logger().error(f'Step {self.step + 1}: no path found; retrying.')
                    self.last_fail_log = now
                return
            self.publish_path(points, start, end)
            if start == arm_pose:
                self.at_arm_pub.publish(Int32(data=0))
            self.path_sent = True
            self.started_moving = False
            self.settled_since = None
            self.stopped_since = None
            self.get_logger().info(
                f'Step {self.step + 1} path published: {len(points)} poses, '
                f'({start[0]}, {start[1]}) -> ({end[0]}, {end[1]}).')
            return

        # Don't mistake standing at the start for arriving: wait until it has moved.
        if self.odom[3] > STARTED_MOVING_MPS:
            self.started_moving = True
        if not self.started_moving:
            return

        self.replan_if_blocked(end)

        # The step is done once the base has stood still on the end pose for SETTLE_TIME_S,
        # at the yaw of the path's last pose.
        if not self.at_pose_and_still(end, self.leg_end_yaw):
            self.settled_since = None
            return
        if self.settled_since is None:
            self.settled_since = self.sim_time_s()
            return
        if self.sim_time_s() - self.settled_since < SETTLE_TIME_S:
            return

        # At the ore drop pose: request the next package before leaving.
        if end == ore_drop_pose and self.packages_granted < self.parked_package + 1:
            if self.spawn_attempts >= MAX_SPAWN_ATTEMPTS and not self.spawn_pending:
                self.give_up_package()
            elif not self.spawn_pending:
                self.request_ore_package()
            return

        # Parked beside the arm with a package: hand it over.
        if end == arm_pose:
            self.parked_package = self.packages_granted
            self.at_arm_pub.publish(Int32(data=self.parked_package))
            self.get_logger().info(
                f'Parked beside the arm: published package {self.parked_package} on /ebot_at_arm, '
                'waiting for /package_taken.')
        self.spawn_attempts = 0
        self.next_step()

    def give_up_package(self):
        '''
        Description:    Handles a package that was never granted. Without the first there is
                        nothing to hand over; without the second the eBot drives home from the
                        ore drop pose.

        Args:
        Returns:
        '''
        if self.parked_package == 0:
            self.get_logger().error('Ore package not granted; continuing without it.')
            self.packages_granted = 1
            return
        self.get_logger().error('Second ore package not granted; driving home.')
        self.steps = self.steps[:self.step + 1] + [(ore_drop_pose, home_pose)]
        self.spawn_attempts = 0
        self.next_step()


##################### FUNCTION DEFINITION #######################

def normalize_angle(angle):
    '''
    Description:    Wraps an angle into [-pi, pi].

    Args:
        angle           (float):            angle in radians

    Returns:
        wrapped         (float):            the same direction, in [-pi, pi]
    '''
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_from_quaternion(orientation):
    '''
    Description:    Extracts the yaw (rotation about z) from a quaternion.

    Args:
        orientation     (Quaternion):       orientation to convert

    Returns:
        yaw             (float):            yaw in radians
    '''
    return math.atan2(2.0 * (orientation.w * orientation.z + orientation.x * orientation.y),
                      1.0 - 2.0 * (orientation.y * orientation.y + orientation.z * orientation.z))


def octile_distance(row_gap, col_gap):
    '''
    Description:    Shortest 8-connected grid distance between two cells: the A* heuristic.

    Args:
        row_gap         (int):              difference in rows between the two cells
        col_gap         (int):              difference in columns between the two cells

    Returns:
        distance        (float):            distance in cells
    '''
    row_gap, col_gap = abs(row_gap), abs(col_gap)
    return (row_gap + col_gap) + (math.sqrt(2.0) - 2.0) * min(row_gap, col_gap)


def compute_clearance(occupied, resolution, cap_m):
    '''
    Description:    Distance from every cell to the nearest occupied cell.

    Args:
        occupied        (ndarray):          bool grid, True where a rock is
        resolution      (float):            metres per cell
        cap_m           (float):            distances above this are reported as cap_m (numpy fallback)

    Returns:
        clearance       (ndarray):          float grid of clearances in metres, same shape as 'occupied'
    '''
    if not occupied.any():
        return np.full(occupied.shape, cap_m)

    if distance_transform_edt is not None:
        return distance_transform_edt(~occupied) * resolution

    # Without scipy: stamp disc offsets nearest-first, keeping the smallest distance per cell.
    height, width = occupied.shape
    clearance = np.full((height, width), cap_m)
    radius_cells = int(math.ceil(cap_m / resolution))
    offsets = sorted(
        ((row_offset, col_offset)
         for row_offset in range(-radius_cells, radius_cells + 1)
         for col_offset in range(-radius_cells, radius_cells + 1)
         if row_offset * row_offset + col_offset * col_offset <= radius_cells * radius_cells),
        key=lambda offset: offset[0] * offset[0] + offset[1] * offset[1])
    for row_offset, col_offset in offsets:
        distance_m = math.hypot(row_offset, col_offset) * resolution

        # Cells (row, col) whose neighbour (row + row_offset, col + col_offset) is occupied.
        neighbour_occupied = occupied[max(row_offset, 0):height + min(row_offset, 0),
                                      max(col_offset, 0):width + min(col_offset, 0)]
        clearance_view = clearance[max(-row_offset, 0):height + min(-row_offset, 0),
                                   max(-col_offset, 0):width + min(-col_offset, 0)]
        np.minimum(clearance_view, np.where(neighbour_occupied, distance_m, cap_m), out=clearance_view)
    return clearance


def main():
    '''
    Description:    Main function which creates a ROS node and spins around for the
                    ebot_planner class to perform its task

    Args:

    Returns:
    '''

    rclpy.init(args=sys.argv)                                           # initialisation

    ebot_planner_class = ebot_planner()                                 # creating a new object for class 'ebot_planner'

    try:
        rclpy.spin(ebot_planner_class)                                  # spinning on the object to make it alive in ROS 2 DDS
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        # Ctrl-C can shut ROS down mid-spin; only an error while ROS still runs is real
        if rclpy.ok():
            raise
    finally:
        ebot_planner_class.destroy_node()                               # destroy node after spin ends
        if rclpy.ok():
            rclpy.shutdown()                                            # shutdown process


if __name__ == '__main__':

    main()
