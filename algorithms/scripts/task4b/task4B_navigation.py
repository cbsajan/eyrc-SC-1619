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
# Filename:         task4B_navigation.py
# Functions:
#                   clamp, normalize_angle, turn_rate, yaw_from_quaternion, main
# Nodes:            Publishing Topics  - [ /cmd_vel ]
#                   Subscribing Topics - [ /ebot_path, /odom, /map, /scan ]


################### IMPORT MODULES #######################

import math
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy, qos_profile_sensor_data
from nav_msgs.msg import Path, Odometry, OccupancyGrid
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist

# Clearance along the path needs a distance transform of the map; without scipy the
# follower skips slowing for tight stretches and keeps the lidar speed limit.
try:
    from scipy.ndimage import distance_transform_edt
except ImportError:
    distance_transform_edt = None


##################### TASK CONSTANTS #######################

# The planner publishes each step's path here ONCE and holds it for late subscribers.
path_topic = '/ebot_path'

odom_topic = '/odom'
cmd_topic = '/cmd_vel'
map_topic = '/map'
scan_topic = '/scan'

# The follower steers only along the path; it never uses /scan to dodge rocks. The path
# itself has to clear them. /map and /scan only ever LOWER the forward speed.

# Path following.
CONTROL_PERIOD_S = 0.05
LOOKAHEAD_M = 0.32                # steer toward a path point at least this far ahead
WAYPOINT_REACHED_M = 0.12
GOAL_YAW_TOLERANCE_RAD = 0.10
STILL_LINEAR_MPS = 0.025
STILL_ANGULAR_RPS = 0.025
SETTLE_TIME_S = 0.8               # how long the base must stand still to finish a path
# /odom speeds carry noise (std ~0.02 m/s, peaks 0.07 m/s, with the base standing still),
# as large as the still limits above, so the speeds are smoothed before they are compared.
SPEED_FILTER_TIME_S = 0.5         # time constant of the speed smoothing
MAX_LINEAR_MPS = 0.38           # time counts more than path length (/cmd_vel limit 0.5)
MIN_LINEAR_MPS = 0.06
MAX_ANGULAR_RPS = 0.85          # rad/s (limit 1.0)
ROTATE_IN_PLACE_RAD = 0.65        # turn on the spot when the target is further off than this

# Final alignment. Once within FINAL_POSITION_M the position is latched as reached: the
# base turns to the final yaw, then corrects any remaining error by driving straight
# forward or back along that yaw. Turning on the spot shifts this base several cm, so
# steering back at the point after the turn would loop forever; the point is only
# re-approached if the base somehow ends up past FINAL_RELEASE_M.
FINAL_POSITION_M = 0.10
FINAL_PASSED_M = 0.20             # also latch once the goal is no longer ahead, within this
FINAL_RELEASE_M = 0.27
ALONG_TOLERANCE_M = 0.05          # forward/back error accepted after the final turn

# Below this turn rate the skid-steer base stalls and only judders.
MIN_TURN_RPS = 0.18
MAX_FINAL_TURN_RPS = 0.60

# Slowing where the path is tight. The clearance of the path just behind and ahead of
# the steering target (centre to nearest rock) sets the speed and lookahead: a crawl and
# a short lookahead at TIGHT_CLEARANCE_M or less, full values at OPEN_CLEARANCE_M or more.
# Slower and shorter-sighted means less drift off the path, so the eBot can pass rocks
# with less margin. The planner keeps a margin on top of the 0.39 m taut radius where it
# can (0.10 m, else 0.05 m), so a path with the full margin runs at full speed and only
# the margin-free fallback slows. The 0.40 m robot radius is the corner circle: driving
# straight, even 0.40 m of clearance leaves ~0.15 m beside the chassis, so the slow band
# keeps a brisk pace and the lidar strip ahead does the close-range braking.
TIGHT_CLEARANCE_M = 0.40
OPEN_CLEARANCE_M = 0.46
TIGHT_LINEAR_MPS = 0.24         # m/s at TIGHT_CLEARANCE_M or less
TIGHT_LOOKAHEAD_M = 0.22
CLEARANCE_POINTS_BEHIND = 3       # route points (about 0.2 m apart) checked behind the target
CLEARANCE_POINTS_AHEAD = 3        # and ahead of it

# Lidar speed limit while following the path (not in the final approach): anything inside
# a chassis-wide strip straight ahead slows the eBot, down to a stop SCAN_STOP_GAP_M from
# the front bumper. Turning is never limited.
LIDAR_OFFSET_X_M = 0.2555         # lidar ahead of the base centre (from the URDF)
LIDAR_YAW_RAD = 0.0068
CHASSIS_HALF_LENGTH_M = 0.31
CHASSIS_HALF_WIDTH_M = 0.245
SCAN_SIDE_MARGIN_M = 0.05         # strip is this much wider than the chassis on each side
SCAN_STOP_GAP_M = 0.08
SCAN_FREE_GAP_M = 0.45            # no limit beyond this gap
SCAN_TIMEOUT_S = 0.5              # ignore a scan older than this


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


class Task4BNavigation(Node):
    '''
    ___CLASS___

    Description:    Follows each path on /ebot_path with a pure-pursuit controller,
                    then settles at the final pose with an acceptable yaw.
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
        Description:    Sets up the ROS 2 node, subscriptions, publisher, state, and timer.

        Args:

        Returns:
        '''

        super().__init__('ebot_nav_node')                                               # registering node

        # A held message: the path is kept by the planner and handed over on subscribing.
        latched_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        ############ Topic SUBSCRIPTIONS ############

        self.path_sub = self.create_subscription(Path, path_topic, self.path_callback, latched_qos)
        self.odom_sub = self.create_subscription(Odometry, odom_topic, self.odom_callback, 10)
        self.map_sub = self.create_subscription(OccupancyGrid, map_topic, self.map_callback, latched_qos)
        self.scan_sub = self.create_subscription(LaserScan, scan_topic, self.scan_callback, qos_profile_sensor_data)

        ############ Topic PUBLISHERS ############

        self.cmd_pub = self.create_publisher(Twist, cmd_topic, 10)                     # drives the base

        ############ Constructor VARIABLES/OBJECTS ############

        self.route = []                 # [(x, y), ...] of the active path (from path_callback())
        self.path_frame = 'map'         # frame the active path is in
        self.path_signature = None      # first, middle and last points, to spot a repeated path
        self.goal_yaw = 0.0             # yaw of the active path's last pose
        self.odom_msg = None            # latest odometry (from odom_callback())
        self.smooth_speeds = None       # (linear, angular) speeds after smoothing (from odom_callback())
        self.last_odom_time = None      # stamp of the previous /odom message, seconds
        self.progress_index = 0         # index of the route point being steered toward
        self.active = False             # a path is being followed
        self.settled_since = None       # time the base came to rest on the final pose
        self.final_alignment = False    # close to the goal: driving the final approach
        self.position_reached = False   # final position latched as reached
        self.last_log = 0.0             # time of the last progress log line
        self.map_info = None            # map geometry (from map_callback())
        self.map_clearance = None       # metres from each map cell to the nearest rock edge
        self.route_clearance = []       # lowest clearance of each route segment (point i to i+1)
        self.lookahead = LOOKAHEAD_M    # lookahead in use this cycle
        self.scan_gap = math.inf        # gap from the front bumper to the nearest thing ahead
        self.scan_time = -math.inf      # time the last scan arrived
        self.timer = self.create_timer(CONTROL_PERIOD_S, self.control_cycle)            # calls control_cycle() every CONTROL_PERIOD_S
        self.get_logger().info('Task 4B follower ready; waiting for /ebot_path.')

    def path_callback(self, msg):
        '''
        Description:    Callback function for the path topic. Starts following a new path.

        Args:
            msg             (Path):             the path to follow, in the map frame

        Returns:
        '''
        if not msg.poses:
            self.get_logger().warning('Received empty /ebot_path; ignoring.')
            return

        # Identify the path by its first, middle and last points, which works for any
        # length; a repeat of the active path is ignored.
        middle = len(msg.poses) // 2
        signature = tuple(
            (round(pose_stamped.pose.position.x, 3), round(pose_stamped.pose.position.y, 3))
            for pose_stamped in (msg.poses[0], msg.poses[middle], msg.poses[-1])
        )
        if signature == self.path_signature:
            return

        self.route = [
            (float(pose_stamped.pose.position.x), float(pose_stamped.pose.position.y))
            for pose_stamped in msg.poses
        ]
        self.path_frame = msg.header.frame_id or 'map'
        self.goal_yaw = yaw_from_quaternion(msg.poses[-1].pose.orientation)
        self.path_signature = signature
        self.progress_index = 0
        self.active = True
        self.settled_since = None
        self.final_alignment = False
        self.position_reached = False
        self.route_clearance = self._route_clearance()
        self.get_logger().info(
            f'New path received: {len(self.route)} points, frame={self.path_frame}, '
            f'start={self.route[0]}, goal={self.route[-1]}, '
            f'goal_yaw={math.degrees(self.goal_yaw):.1f} deg.')

    def odom_callback(self, msg):
        '''
        Description:    Callback function for the odometry topic. Stores the latest pose
                        and velocity of the base.

        Args:
            msg             (Odometry):         pose and velocity of the base

        Returns:
        '''
        twist = msg.twist.twist
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

        # Exponential smoothing of the signed speeds: the noise averages out, a real
        # movement still shows within about SPEED_FILTER_TIME_S
        if self.smooth_speeds is None or self.last_odom_time is None or stamp <= self.last_odom_time:
            self.smooth_speeds = (twist.linear.x, twist.angular.z)
        else:
            weight = min(1.0, (stamp - self.last_odom_time) / SPEED_FILTER_TIME_S)
            self.smooth_speeds = (self.smooth_speeds[0] + weight * (twist.linear.x - self.smooth_speeds[0]),
                                  self.smooth_speeds[1] + weight * (twist.angular.z - self.smooth_speeds[1]))
        self.last_odom_time = stamp
        self.odom_msg = msg

    def map_callback(self, msg):
        '''
        Description:    Callback function for the map topic. Builds the clearance map used
                        to slow down on tight stretches of the path.

        Args:
            msg             (OccupancyGrid):    the arena, one value per cell

        Returns:
        '''
        if distance_transform_edt is None:
            self.get_logger().warning('scipy not found: not slowing for tight stretches.')
            return
        resolution = msg.info.resolution
        occupied = np.asarray(msg.data, dtype=np.int16).reshape(msg.info.height, msg.info.width) != 0

        # Centre-to-edge distance: half a cell diagonal less than centre-to-centre.
        self.map_clearance = distance_transform_edt(~occupied) * resolution - resolution * math.sqrt(0.5)
        self.map_info = msg.info
        self.route_clearance = self._route_clearance()
        self.get_logger().info('Map received: slowing where the path passes close to a rock.')

    def scan_callback(self, msg):
        '''
        Description:    Finds the gap between the front bumper and the nearest lidar
                        return inside a chassis-wide strip ahead.

        Args:
            msg             (LaserScan):        one sweep of the front lidar

        Returns:
        '''
        ranges = np.asarray(msg.ranges, dtype=float)
        angles = msg.angle_min + np.arange(len(ranges)) * msg.angle_increment + LIDAR_YAW_RAD
        valid = np.isfinite(ranges) & (ranges >= msg.range_min) & (ranges <= msg.range_max)

        # Returns in the base frame; keep those in the strip the chassis will sweep.
        ahead_x = LIDAR_OFFSET_X_M + ranges[valid] * np.cos(angles[valid])
        side_y = ranges[valid] * np.sin(angles[valid])
        in_strip = (np.abs(side_y) <= CHASSIS_HALF_WIDTH_M + SCAN_SIDE_MARGIN_M) & (ahead_x > CHASSIS_HALF_LENGTH_M)
        self.scan_gap = float(np.min(ahead_x[in_strip]) - CHASSIS_HALF_LENGTH_M) if in_strip.any() else math.inf
        self.scan_time = time.monotonic()

    def _clearance_at(self, x, y):
        '''
        Description:    Looks up the map clearance at a point.

        Args:
            x               (float):            x in the map frame, metres
            y               (float):            y in the map frame, metres

        Returns:
            clearance       (float):            metres to the nearest rock edge (0 off the map)
        '''
        col = int((x - self.map_info.origin.position.x) / self.map_info.resolution)
        row = int((y - self.map_info.origin.position.y) / self.map_info.resolution)
        if 0 <= row < self.map_info.height and 0 <= col < self.map_info.width:
            return float(self.map_clearance[row, col])
        return 0.0

    def _route_clearance(self):
        '''
        Description:    Finds the lowest clearance along each segment of the active route.

        Args:
        Returns:
            clearances      (list):             one value per segment, or [] without a map or route
        '''
        if self.map_clearance is None or len(self.route) < 2:
            return []
        clearances = []
        for (start_x, start_y), (end_x, end_y) in zip(self.route, self.route[1:]):
            num_samples = max(1, int(math.hypot(end_x - start_x, end_y - start_y) / 0.05))
            clearances.append(min(
                self._clearance_at(start_x + (end_x - start_x) * sample / num_samples,
                                   start_y + (end_y - start_y) * sample / num_samples)
                for sample in range(num_samples + 1)))
        return clearances

    def _scan_speed_limit(self):
        '''
        Description:    Calculates the forward speed allowed by the latest lidar scan.

        Args:
        Returns:
            limit           (float):            highest forward speed, m/s
        '''
        if time.monotonic() - self.scan_time > SCAN_TIMEOUT_S:
            return MAX_LINEAR_MPS
        fraction = clamp((self.scan_gap - SCAN_STOP_GAP_M) / (SCAN_FREE_GAP_M - SCAN_STOP_GAP_M), 0.0, 1.0)
        return fraction * MAX_LINEAR_MPS

    def _speed_limit(self):
        '''
        Description:    Calculates the forward speed limit and lookahead for this cycle,
                        based on path clearance and the latest lidar scan.

        Args:
        Returns:
            limit           (float):            highest forward speed, m/s
            lookahead       (float):            lookahead distance to use, metres
        '''
        limit, lookahead = MAX_LINEAR_MPS, LOOKAHEAD_M
        if self.route_clearance:
            first = max(0, self.progress_index - CLEARANCE_POINTS_BEHIND)
            last = min(len(self.route_clearance), self.progress_index + CLEARANCE_POINTS_AHEAD)
            tightest = min(self.route_clearance[first:last], default=OPEN_CLEARANCE_M)
            fraction = clamp((tightest - TIGHT_CLEARANCE_M) / (OPEN_CLEARANCE_M - TIGHT_CLEARANCE_M), 0.0, 1.0)
            limit = TIGHT_LINEAR_MPS + fraction * (MAX_LINEAR_MPS - TIGHT_LINEAR_MPS)
            lookahead = TIGHT_LOOKAHEAD_M + fraction * (LOOKAHEAD_M - TIGHT_LOOKAHEAD_M)
        return min(limit, self._scan_speed_limit()), lookahead

    def _stop(self):
        '''
        Description:    Publishes a zero velocity command to stop the base.

        Args:
        Returns:
        '''
        self.cmd_pub.publish(Twist())

    def _state(self):
        '''
        Description:    Reads the base pose and speed from the latest odometry message.

        Args:
        Returns:
            state           (tuple):            (x, y, yaw, |linear speed|, |angular speed|), or None before any odometry
        '''
        if self.odom_msg is None:
            return None
        pose = self.odom_msg.pose.pose
        return (
            pose.position.x,
            pose.position.y,
            yaw_from_quaternion(pose.orientation),
            abs(self.smooth_speeds[0]),
            abs(self.smooth_speeds[1]),
        )

    def _advance_progress(self, x, y):
        '''
        Description:    Moves the steering target forward as the base follows the route.

        Args:
            x               (float):            base x in the map frame, metres
            y               (float):            base y in the map frame, metres

        Returns:
        '''
        # Progress is monotonic; never go backwards along the path.
        while self.progress_index < len(self.route) - 1:
            waypoint_x, waypoint_y = self.route[self.progress_index]
            if math.hypot(waypoint_x - x, waypoint_y - y) <= WAYPOINT_REACHED_M:
                self.progress_index += 1
            else:
                break

        # Advance toward a point at least self.lookahead ahead of the robot.
        while self.progress_index < len(self.route) - 1:
            target_x, target_y = self.route[self.progress_index]
            if math.hypot(target_x - x, target_y - y) < self.lookahead:
                self.progress_index += 1
            else:
                break

    def control_cycle(self):
        '''
        Description:    Follows the active path and settles safely at its final pose.

        Args:
        Returns:
        '''
        state = self._state()

        if state is None or not self.route or not self.active:
            self._stop()
            return

        x, y, yaw, measured_linear, measured_angular = state

        goal_x, goal_y = self.route[-1]
        goal_distance = math.hypot(goal_x - x, goal_y - y)

        if goal_distance <= 0.25:
            self.final_alignment = True

        if self.final_alignment:
            velocity_cmd = Twist()

            # Each leg must end at the yaw of its path's last pose (planner chooses it).
            yaw_error = normalize_angle(self.goal_yaw - yaw)

            # Error to the goal measured along the eBot's heading: positive is ahead.
            along_error = (goal_x - x) * math.cos(yaw) + (goal_y - y) * math.sin(yaw)

            # Latch when close, or when the base has drawn level with the goal: steering
            # at a point only centimetres away swings the bearing wildly, and the forward/
            # back correction after the turn fixes what is left.
            if goal_distance <= FINAL_POSITION_M or (goal_distance <= FINAL_PASSED_M and along_error <= 0.0):
                self.position_reached = True
            elif goal_distance > FINAL_RELEASE_M:
                self.position_reached = False

            # First creep onto the position, then turn to the yaw, then square up
            # forward/back along it, then wait to settle.
            if not self.position_reached:
                bearing = math.atan2(goal_y - y, goal_x - x)
                bearing_error = normalize_angle(bearing - yaw)

                if abs(bearing_error) > 0.35:
                    velocity_cmd.linear.x = 0.0
                    velocity_cmd.angular.z = turn_rate(bearing_error, 1.0)
                else:
                    velocity_cmd.linear.x = clamp(0.5 * goal_distance, 0.04, 0.08)
                    velocity_cmd.angular.z = clamp(0.8 * bearing_error, -0.20, 0.20)

                self.settled_since = None

            elif abs(yaw_error) > GOAL_YAW_TOLERANCE_RAD:
                velocity_cmd.linear.x = 0.0
                velocity_cmd.angular.z = turn_rate(yaw_error, 0.8)
                self.settled_since = None

            elif abs(along_error) > ALONG_TOLERANCE_M:
                speed = clamp(0.5 * abs(along_error), 0.03, 0.06)
                velocity_cmd.linear.x = math.copysign(speed, along_error)
                velocity_cmd.angular.z = clamp(0.8 * yaw_error, -0.10, 0.10)
                self.settled_since = None

            else:
                velocity_cmd.linear.x = 0.0
                velocity_cmd.angular.z = 0.0

                is_stationary = (
                    abs(measured_linear) <= STILL_LINEAR_MPS
                    and abs(measured_angular) <= STILL_ANGULAR_RPS
                )

                if is_stationary:
                    if self.settled_since is None:
                        self.settled_since = time.monotonic()
                else:
                    self.settled_since = None

                if (
                    self.settled_since is not None
                    and time.monotonic() - self.settled_since >= SETTLE_TIME_S
                ):
                    self.cmd_pub.publish(Twist())
                    self.active = False
                    self.get_logger().info(
                        f'Goal reached and settled: '
                        f'pose=({x:.3f},{y:.3f}), '
                        f'yaw={math.degrees(yaw):.1f}deg, '
                        f'distance={goal_distance:.3f}m'
                    )
                    return

            # No lidar limit here: the final creep is already slow, and the ore drop and
            # arm poses sit right next to the arena wall, which would stop it short.
            self.cmd_pub.publish(velocity_cmd)
            self._log(x, y, yaw, goal_x, goal_y, yaw_error, velocity_cmd, 'FINAL')
            return

        # Normal waypoint tracking.
        speed_limit, self.lookahead = self._speed_limit()
        self._advance_progress(x, y)

        target_x, target_y = self.route[self.progress_index]
        target_distance = math.hypot(target_x - x, target_y - y)

        # Never steer at a point the base is already sitting on.
        while (
            target_distance < 0.04
            and self.progress_index < len(self.route) - 1
        ):
            self.progress_index += 1
            target_x, target_y = self.route[self.progress_index]
            target_distance = math.hypot(target_x - x, target_y - y)

        bearing = math.atan2(target_y - y, target_x - x)
        heading_error = normalize_angle(bearing - yaw)

        velocity_cmd = Twist()

        # Turn on the spot when the target is well off the nose; otherwise drive an arc,
        # slowing as the heading error grows.
        if abs(heading_error) > ROTATE_IN_PLACE_RAD:
            velocity_cmd.linear.x = 0.0
            velocity_cmd.angular.z = clamp(1.35 * heading_error, -MAX_ANGULAR_RPS, MAX_ANGULAR_RPS)
        else:
            speed_scale = max(0.35, math.cos(heading_error))
            velocity_cmd.linear.x = min(clamp(
                MAX_LINEAR_MPS * speed_scale, MIN_LINEAR_MPS, MAX_LINEAR_MPS), speed_limit)
            velocity_cmd.angular.z = clamp(1.8 * heading_error, -MAX_ANGULAR_RPS, MAX_ANGULAR_RPS)

        self.cmd_pub.publish(velocity_cmd)
        self._log(
            x, y, yaw, target_x, target_y, heading_error, velocity_cmd,
            f'wp={self.progress_index + 1}/{len(self.route)}'
        )

    def _log(self, x, y, yaw, target_x, target_y, heading_error, velocity_cmd, label):
        '''
        Description:    Logs the follower's progress at most once per second.

        Args:
            x               (float):            base x, metres
            y               (float):            base y, metres
            yaw             (float):            base yaw, radians
            target_x        (float):            x of the point being steered toward, metres
            target_y        (float):            y of the point being steered toward, metres
            heading_error   (float):            heading or yaw error being corrected, radians
            velocity_cmd    (Twist):            command just published
            label           (str):              phase shown at the start of the line

        Returns:
        '''
        now = time.monotonic()
        if now - self.last_log < 1.0:
            return
        self.last_log = now
        self.get_logger().info(
            f'{label}: pose=({x:.2f},{y:.2f}) yaw={math.degrees(yaw):.1f}deg '
            f'target=({target_x:.2f},{target_y:.2f}) heading_error={math.degrees(heading_error):.1f}deg '
            f'cmd=({velocity_cmd.linear.x:.2f},{velocity_cmd.angular.z:.2f})')


##################### FUNCTION DEFINITION #######################

def clamp(value, low, high):
    '''
    Description:    Limits a value to a range.

    Args:
        value           (float):            value to limit
        low             (float):            lowest allowed value
        high            (float):            highest allowed value

    Returns:
        clamped         (float):            'value' limited to [low, high]
    '''
    return max(low, min(high, value))


def normalize_angle(angle):
    '''
    Description:    Wraps an angle into [-pi, pi].

    Args:
        angle           (float):            angle in radians

    Returns:
        wrapped         (float):            the same direction, in [-pi, pi]
    '''
    return math.atan2(math.sin(angle), math.cos(angle))


def turn_rate(error, gain):
    '''
    Description:    Proportional turn command, kept above the rate at which the base stalls.

    Args:
        error           (float):            angle still to turn, radians
        gain            (float):            turn rate per radian of error

    Returns:
        rate            (float):            angular velocity command, rad/s, signed like 'error'
    '''
    rate = clamp(abs(error) * gain, MIN_TURN_RPS, MAX_FINAL_TURN_RPS)
    return math.copysign(rate, error)


def yaw_from_quaternion(orientation):
    '''
    Description:    Extracts the yaw (rotation about z) from a quaternion.

    Args:
        orientation     (Quaternion):       orientation to convert

    Returns:
        yaw             (float):            yaw in radians
    '''
    siny = 2.0 * (orientation.w * orientation.z + orientation.x * orientation.y)
    cosy = 1.0 - 2.0 * (orientation.y * orientation.y + orientation.z * orientation.z)
    return math.atan2(siny, cosy)


def main(args=None):
    '''
    Description:    Initializes ROS 2 and runs the Task 4B navigation node.

    Args:
        args            (list):             Optional argument list passed to rclpy.init.

    Returns:
    '''

    rclpy.init(args=args)                                               # initialisation
    node = Task4BNavigation()                                           # creating a new object for class 'Task4BNavigation'
    try:
        rclpy.spin(node)                                                # spinning on the object to make it alive in ROS 2 DDS
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        # Ctrl-C can shut ROS down mid-spin; only an error while ROS still runs is real
        if rclpy.ok():
            raise
    finally:

        # Leave the base stopped, whatever ended the spin.
        try:
            node._stop()
        except Exception:
            pass
        node.destroy_node()                                             # destroy node after spin ends
        if rclpy.ok():
            rclpy.shutdown()                                            # shutdown process


if __name__ == '__main__':

    main()
