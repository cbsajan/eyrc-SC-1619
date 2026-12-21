#!/usr/bin/env python3


'''
*****************************************************************************************
*
*               ===============================================
*                       StrataCobot (SC) Theme (eYRC 2026-27)
*               ===============================================
*
*  This script should be used to implement Task 1C of StrataCobot (SC) Theme (eYRC 2026-27).
*
*  This software is made available on an "AS IS WHERE IS BASIS".
*  Licensee/end user indemnifies and will keep e-Yantra indemnified from
*  any and all claim(s) that emanate from the use of the Software or
*  breach of the terms of this agreement.
*
*****************************************************************************************
'''

# Team ID:          [ Team-ID ]
# Author List:      [ Names of team members worked on this file separated by Comma: Name1, Name2, ... ]
# Filename:         path_follower.py
# Functions:        wrap_angle, clamp, quat_to_yaw, rotate_xy,
#                   world_to_cell, map_clear,
#                   closest_point_on_segment, get_lookahead_point,
#                   vfh_heading, publish_stop, pathcb, odomcb,
#                   scancb, mapcb, process_navigation, main
# Nodes:            Add your publishing and subscribing node
#                   Publishing Topics  - [ /cmd_vel ]
#                   Subscribing Topics - [ /ebot_path, /odom, /scan, /map ]


################### IMPORT MODULES #######################

import rclpy
import sys
import math

from rclpy.node import Node
from rclpy.qos import (
    QoSProfile,
    ReliabilityPolicy,
    DurabilityPolicy,
    qos_profile_sensor_data,
)

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, Path, OccupancyGrid
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener


##################### TASK CONSTANTS #######################

path_topic = '/ebot_path'
odom_topic = '/odom'
scan_topic = '/scan'
map_topic = '/map'
cmd_topic = '/cmd_vel'

# What /cmd_vel accepts. Do not rely on the base to clip a command because clipping
# one component changes the curvature actually driven by the skid-steer base.
max_linear_mps = 0.5
max_angular_rps = 1.0


##################### CONTROLLER CONSTANTS #######################

# Pure-pursuit side
lookahead_dist = 0.80
desired_linear_vel = 0.38
regulated_linear_scaling_min_radius = 0.90
regulated_linear_scaling_min_speed = 0.12

# Waypoint side
waypoint_tolerance = 0.24
last_waypoint_tolerance = 0.24
waypoint_slowdown_distance = 0.90
waypoint_capture_speed = 0.10

# VFH side
vfh_sector_deg = 5.0
vfh_threshold = 0.28
vfh_active_window = 2.50
vfh_robot_width = 0.49
vfh_clearance = 0.10
vfh_min_angle_deg = -82.5
vfh_max_angle_deg = 82.5

# eBot body / control safety
robot_half_width = vfh_robot_width * 0.5
front_obstacle_distance = 1.05
hard_obstacle_distance = 0.48
avoid_turn_gain = 1.65
path_turn_gain = 1.65

# Obstacle-avoidance hysteresis and command smoothing
avoid_release_distance = 1.30
avoid_min_hold_time = 0.65
avoid_heading_hold_gain = 0.70
max_angular_step = 0.12

# Map checking
map_occupied_threshold = 50
map_check_distance = 1.25
map_check_step = 0.10


##################### CLASS DEFINITION #######################

class ebot_nav(Node):
    '''
    Class which drives the eBot along the route published on /ebot_path.

    The controller uses pure pursuit while the route is clear. When a rock blocks
    the forward route, a VFH-style local heading is selected from /scan, with /map
    used to reject candidate headings that enter occupied cells.
    '''

    def __init__(self):
        '''
        Description:    Initialization of class ebot_nav
        '''

        super().__init__(
            'ebot_nav_node',
            parameter_overrides=[rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, True)])

        ############ Topic SUBSCRIPTIONS ############

        # /ebot_path and /map are published once and held for late subscribers.
        # Their subscriptions therefore use TRANSIENT_LOCAL durability.
        latched_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        self.path_sub = self.create_subscription(
            Path, path_topic, self.pathcb, latched_qos)
        self.map_sub = self.create_subscription(
            OccupancyGrid, map_topic, self.mapcb, latched_qos)
        self.odom_sub = self.create_subscription(
            Odometry, odom_topic, self.odomcb, 10)
        self.scan_sub = self.create_subscription(
            LaserScan, scan_topic, self.scancb, qos_profile_sensor_data)

        ############ Topic PUBLISHERS ############

        self.cmd_pub = self.create_publisher(Twist, cmd_topic, 10)

        ############ Constructor VARIABLES/OBJECTS ############

        control_rate = 0.05
        self.timer = self.create_timer(control_rate, self.process_navigation)

        self.route = None
        self.route_received = False
        self.map_data = None
        self.odom = None
        self.scan = None
        self.scan_points = []
        self.base_frame = 'base_link'

        # Waypoints are consumed strictly in order.
        self.current_waypoint = 0
        self.finished = False
        self.last_log_waypoint = -1

        # Used only to avoid filling the console while TF is unavailable at startup.
        self.tf_warning_counter = 0
        self.control_error_counter = 0
        self.last_status_log_time = 0.0
        self.first_command_logged = False

        # Keep a chosen obstacle side for a short time. Re-selecting left/right every
        # control cycle is what makes a skid-steer rover shake in front of a rock.
        self.avoidance_active = False
        self.avoidance_side = 0
        self.avoidance_heading = 0.0
        self.avoidance_started = 0.0
        self.last_angular_command = 0.0

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        ############ ADD YOUR CODE HERE ############

        # No hard-coded route points are used. All route geometry comes from /ebot_path.
        # The map is also read from /map so obstacle decisions can be checked against
        # the published occupancy grid.

        ############################################


    ##################### HELPER FUNCTIONS #######################

    @staticmethod
    def clamp(value, lower, upper):
        '''Clamp value to [lower, upper].'''
        return max(lower, min(upper, value))

    @staticmethod
    def wrap_angle(angle):
        '''Wrap an angle into [-pi, pi].'''
        return math.atan2(math.sin(angle), math.cos(angle))

    @staticmethod
    def quat_to_yaw(q):
        '''Return planar yaw from a quaternion.'''
        return math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )

    @staticmethod
    def rotate_xy(x_value, y_value, q):
        '''Rotate a 3-D point (with z=0) by quaternion q and return x,y.'''
        # Quaternion-vector multiplication q * p * q^-1, expanded for z=0.
        tx = 2.0 * (q.y * 0.0 - q.z * y_value)
        ty = 2.0 * (q.z * x_value - q.x * 0.0)
        tz = 2.0 * (q.x * y_value - q.y * x_value)

        rx = x_value + q.w * tx + (q.y * tz - q.z * ty)
        ry = y_value + q.w * ty + (q.z * tx - q.x * tz)
        return rx, ry

    def world_to_cell(self, wx, wy):
        '''Convert a map-frame point to occupancy-grid cell coordinates.'''
        if self.map_data is None:
            return None

        info = self.map_data.info
        if info.resolution <= 0.0 or info.width <= 0 or info.height <= 0:
            return None

        origin = info.origin.position
        origin_yaw = self.quat_to_yaw(info.origin.orientation)

        dx = wx - origin.x
        dy = wy - origin.y

        # Inverse rotation from map/world coordinates into the grid's local frame.
        cos_yaw = math.cos(origin_yaw)
        sin_yaw = math.sin(origin_yaw)
        gx = (dx * cos_yaw + dy * sin_yaw) / info.resolution
        gy = (-dx * sin_yaw + dy * cos_yaw) / info.resolution

        cx = int(math.floor(gx))
        cy = int(math.floor(gy))

        if cx < 0 or cy < 0 or cx >= info.width or cy >= info.height:
            return None

        return cx, cy

    def map_value(self, wx, wy):
        '''Return the occupancy value at a world point.'''
        cell = self.world_to_cell(wx, wy)
        if cell is None:
            return None

        cx, cy = cell
        index = cy * self.map_data.info.width + cx
        if index < 0 or index >= len(self.map_data.data):
            return None

        return self.map_data.data[index]

    def map_clear(self, local_angle, max_distance=map_check_distance):
        '''Check a candidate local heading against the occupancy grid.'''
        if self.map_data is None or self.odom is None:
            return True

        x = self.odom[0]
        y = self.odom[1]
        yaw = self.odom[2]

        cos_yaw = math.cos(yaw)
        sin_yaw = math.sin(yaw)

        # Check the centre line and both sides of the robot footprint.
        lateral_samples = (-robot_half_width - 0.04, 0.0, robot_half_width + 0.04)
        distance = 0.20

        while distance <= max_distance:
            local_x = distance * math.cos(local_angle)
            local_y = distance * math.sin(local_angle)

            for lateral in lateral_samples:
                sample_x = local_x - lateral * math.sin(local_angle)
                sample_y = local_y + lateral * math.cos(local_angle)

                wx = x + cos_yaw * sample_x - sin_yaw * sample_y
                wy = y + sin_yaw * sample_x + cos_yaw * sample_y

                value = self.map_value(wx, wy)

                # Unknown cells are not treated as a hard obstacle. Some arena maps
                # contain unknown space around the known play area. Actual occupied
                # cells are what matter for the static-rock check.
                if value is not None and value >= map_occupied_threshold:
                    return False

            distance += map_check_step

        return True

    @staticmethod
    def closest_point_on_segment(px, py, ax, ay, bx, by):
        '''Return projection of p onto segment ab and its segment fraction.'''
        dx = bx - ax
        dy = by - ay
        length_sq = dx * dx + dy * dy

        if length_sq <= 1e-12:
            return ax, ay, 0.0

        t = ((px - ax) * dx + (py - ay) * dy) / length_sq
        t = max(0.0, min(1.0, t))
        return ax + t * dx, ay + t * dy, t

    def get_lookahead_point(self):
        '''
        Return a point ahead on the current route segment without looking past the
        next graded waypoint. This prevents pure pursuit from cutting across a
        waypoint that has not yet been scored.
        '''
        if self.route is None or len(self.route) == 0:
            return None

        if self.current_waypoint >= len(self.route) - 1:
            return self.route[-1]

        ax, ay = self.route[self.current_waypoint]
        bx, by = self.route[self.current_waypoint + 1]
        segment_dx = bx - ax
        segment_dy = by - ay
        segment_length = math.hypot(segment_dx, segment_dy)

        if segment_length < 1e-6:
            return bx, by

        x, y, _ = self.odom
        projection = ((x - ax) * segment_dx + (y - ay) * segment_dy) / (segment_length ** 2)
        projection = self.clamp(projection, 0.0, 1.0)

        along_segment = projection * segment_length + lookahead_dist
        along_segment = min(along_segment, segment_length)

        fraction = along_segment / segment_length
        return ax + fraction * segment_dx, ay + fraction * segment_dy

    def path_heading_to_waypoint(self):
        '''Return a direct heading to the current waypoint.'''
        tx, ty = self.route[self.current_waypoint]
        x, y, yaw = self.odom
        return self.wrap_angle(math.atan2(ty - y, tx - x) - yaw)

    def vfh_heading(self, desired_heading, preferred_side=0):
        '''
        Build a small VFH-style histogram from the 180-degree scan and return a
        free heading closest to the desired route direction.
        '''
        if not self.scan_points:
            return None, float('inf')

        sector_width = math.radians(vfh_sector_deg)
        sector_count = int(round(math.radians(180.0) / sector_width))

        density_sum = [0.0] * sector_count
        beam_count = [0] * sector_count
        min_range = [vfh_active_window] * sector_count

        for angle, distance in self.scan_points:
            if angle < -math.pi / 2.0 or angle > math.pi / 2.0:
                continue
            if distance <= 0.0 or distance > vfh_active_window:
                continue

            sector_float = (angle + math.pi / 2.0) / sector_width
            sector = int(sector_float)
            if sector < 0 or sector >= sector_count:
                continue

            density_sum[sector] += max(0.0, 1.0 - distance / vfh_active_window)
            beam_count[sector] += 1
            min_range[sector] = min(min_range[sector], distance)

        density = [0.0] * sector_count
        blocked = [False] * sector_count

        for i in range(sector_count):
            if beam_count[i] > 0:
                density[i] = density_sum[i] / float(beam_count[i])
            blocked[i] = density[i] >= vfh_threshold

        valleys = []
        start = None

        for i in range(sector_count + 1):
            free_sector = i < sector_count and not blocked[i]

            if free_sector and start is None:
                start = i
            elif not free_sector and start is not None:
                end = i - 1
                valleys.append((start, end))
                start = None

        candidates = []

        for start_index, end_index in valleys:
            centre_index = 0.5 * (start_index + end_index)
            centre_angle = -math.pi / 2.0 + (centre_index + 0.5) * sector_width
            valley_width = (end_index - start_index + 1) * sector_width

            if centre_angle < math.radians(vfh_min_angle_deg):
                continue
            if centre_angle > math.radians(vfh_max_angle_deg):
                continue

            # The free run must be wide enough for the full rover width plus margin.
            left_edge_distance = min_range[start_index - 1] if start_index > 0 else vfh_active_window
            right_edge_distance = min_range[end_index + 1] if end_index + 1 < sector_count else vfh_active_window
            edge_distance = min(left_edge_distance, right_edge_distance)

            chord_width = 2.0 * edge_distance * math.sin(0.5 * valley_width)
            required_width = vfh_robot_width + vfh_clearance

            if chord_width < required_width:
                continue

            if not self.map_clear(centre_angle):
                continue

            heading_error = abs(self.wrap_angle(centre_angle - desired_heading))
            clearance_penalty = self.clamp(
                (vfh_active_window - edge_distance) / vfh_active_window,
                0.0,
                1.0,
            )
            forward_penalty = 0.25 * abs(centre_angle)

            # Once avoidance has started, prefer the already chosen side. This is
            # hysteresis: the controller can still change sides if that side disappears,
            # but small scan fluctuations no longer make it alternate left and right.
            side_penalty = 0.0
            if preferred_side != 0 and centre_angle * preferred_side < 0.0:
                side_penalty = 1.8

            score = (
                2.4 * heading_error
                + 0.7 * clearance_penalty
                + forward_penalty
                + side_penalty
            )
            candidates.append((score, centre_angle, edge_distance))

        if not candidates:
            return None, float('inf')

        candidates.sort(key=lambda item: item[0])
        _, chosen_angle, chosen_clearance = candidates[0]
        return chosen_angle, chosen_clearance

    def front_range(self):
        '''Return the nearest valid obstacle distance in a narrow front cone.'''
        nearest = float('inf')

        for angle, distance in self.scan_points:
            if abs(angle) <= math.radians(25.0):
                nearest = min(nearest, distance)

        return nearest

    def side_space(self, lower_deg, upper_deg):
        '''Return average valid lidar range in an angular interval.'''
        values = []
        lower = math.radians(lower_deg)
        upper = math.radians(upper_deg)

        for angle, distance in self.scan_points:
            if lower <= angle <= upper:
                values.append(min(distance, vfh_active_window))

        if not values:
            return 0.0
        return sum(values) / float(len(values))

    def publish_stop(self):
        '''Publish an explicit zero command.'''
        command = Twist()
        command.linear.x = 0.0
        command.angular.z = 0.0
        self.cmd_pub.publish(command)


    def _log_readiness(self):
        '''Log missing inputs periodically so startup stalls are visible.'''
        now = self.get_clock().now().nanoseconds * 1e-9
        if now - self.last_status_log_time < 2.0:
            return

        self.last_status_log_time = now
        path_state = 'OK' if self.route is not None else 'MISSING'
        odom_state = 'OK' if self.odom is not None else 'MISSING'
        scan_state = 'OK' if self.scan is not None else 'MISSING'
        scan_points_state = 'OK' if self.scan_points else 'NO_VALID_POINTS'
        map_state = 'OK' if self.map_data is not None else 'MISSING'

        self.get_logger().info(
            f'Ready: path={path_state}, odom={odom_state}, scan={scan_state}, '
            f'scan_points={scan_points_state}, map={map_state}, '
            f'waypoint={self.current_waypoint + 1}/10')



    def pathcb(self, data):
        '''
        Description:    Callback function for the route topic.
                        Use this function to receive the waypoints the eBot has to drive.
        '''

        ############ ADD YOUR CODE HERE ############

        if self.route_received:
            return

        if data is None or len(data.poses) != 10:
            self.get_logger().warning(
                f'Ignoring /ebot_path message with {len(data.poses) if data is not None else 0} poses')
            return

        self.route = []
        for pose_stamped in data.poses:
            position = pose_stamped.pose.position
            self.route.append((float(position.x), float(position.y)))

        self.route_received = True
        self.current_waypoint = 0

        self.get_logger().info(
            f'Received route: {len(self.route)} waypoints, frame={data.header.frame_id}')

        ############################################


    def mapcb(self, data):
        '''Callback function for the occupancy-grid map topic.'''

        ############ ADD YOUR CODE HERE ############

        if data is None:
            return

        # The arena map is published once. Keeping the latest copy is harmless if the
        # simulator republishes it.
        self.map_data = data

        ############################################


    def odomcb(self, data):
        '''
        Description:    Callback function for the odometry topic.
                        Use this function to receive where the base currently is.
        '''

        ############ ADD YOUR CODE HERE ############

        try:
            position = data.pose.pose.position
            orientation = data.pose.pose.orientation
            yaw = self.quat_to_yaw(orientation)

            self.odom = (float(position.x), float(position.y), float(yaw))
            if data.child_frame_id:
                self.base_frame = data.child_frame_id

        except Exception:
            self.control_error_counter += 1

        ############################################


    def scancb(self, data):
        '''
        Description:    Callback function for the lidar topic.
                        Store scan points in the eBot base frame using TF.
        '''

        self.scan = data
        points = []
        valid_raw_points = []

        try:
            for index, distance in enumerate(data.ranges):
                if not math.isfinite(distance):
                    continue
                if distance < data.range_min or distance > data.range_max:
                    continue

                angle = data.angle_min + index * data.angle_increment
                valid_raw_points.append((angle, distance))

            source_frame = data.header.frame_id.strip()
            target_frame = self.base_frame or 'base_link'

            if not source_frame or source_frame == target_frame:
                self.scan_points = valid_raw_points
                return

            # Use the scan timestamp so TF matches the pose of the lidar sweep.
            scan_time = rclpy.time.Time.from_msg(data.header.stamp)
            try:
                transform = self.tf_buffer.lookup_transform(
                    target_frame,
                    source_frame,
                    scan_time)
            except Exception:
                # Some eBot setups expose base_link more readily than base_footprint.
                if target_frame != 'base_link':
                    transform = self.tf_buffer.lookup_transform(
                        'base_link',
                        source_frame,
                        scan_time)
                    target_frame = 'base_link'
                else:
                    raise

            translation = transform.transform.translation
            rotation = transform.transform.rotation

            for angle, distance in valid_raw_points:
                sensor_x = distance * math.cos(angle)
                sensor_y = distance * math.sin(angle)

                rotated_x, rotated_y = self.rotate_xy(
                    sensor_x, sensor_y, rotation)
                base_x = translation.x + rotated_x
                base_y = translation.y + rotated_y

                base_distance = math.hypot(base_x, base_y)
                base_angle = math.atan2(base_y, base_x)
                points.append((base_angle, base_distance))

            self.scan_points = points
            self.tf_warning_counter = 0

        except Exception:
            # Keep using the lidar rather than freezing the rover if TF is briefly
            # unavailable. This fallback prevents obstacle avoidance from going blind.
            self.scan_points = valid_raw_points
            self.tf_warning_counter += 1
            if self.tf_warning_counter % 20 == 1:
                self.get_logger().warning(
                    f'Could not transform /scan from {data.header.frame_id} to '
                    f'{self.base_frame}; using raw lidar frame temporarily')


    def process_navigation(self):
        '''
        Description:    Timer function used to drive the eBot along the route.
        '''

        ############ ADD YOUR CODE HERE ############

        try:
            if self.finished:
                self.publish_stop()
                return

            # Route and odometry are mandatory for motion.
            # Scan/map are optional inputs during startup; once available they are
            # incorporated into obstacle avoidance and static-map checking.
            if self.route is None or self.odom is None:
                self.publish_stop()
                self._log_readiness()
                return

            if len(self.route) != 10:
                self.publish_stop()
                return

            x, y, yaw = self.odom

            if self.current_waypoint >= len(self.route):
                self.finished = True
                self.publish_stop()
                return

            # First, score the current waypoint and advance only in route order.
            tx, ty = self.route[self.current_waypoint]
            waypoint_distance = math.hypot(tx - x, ty - y)

            tolerance = last_waypoint_tolerance if self.current_waypoint == len(self.route) - 1 else waypoint_tolerance

            if waypoint_distance <= tolerance:
                if self.current_waypoint != self.last_log_waypoint:
                    self.get_logger().info(
                        f'Waypoint {self.current_waypoint + 1}/10 reached '
                        f'at {waypoint_distance:.2f} m')
                    self.last_log_waypoint = self.current_waypoint

                if self.current_waypoint == len(self.route) - 1:
                    self.finished = True
                    self.publish_stop()
                    self.get_logger().info('Route complete. eBot stopped at waypoint 10.')
                    return

                self.current_waypoint += 1
                tx, ty = self.route[self.current_waypoint]
                waypoint_distance = math.hypot(tx - x, ty - y)

            # Near every graded waypoint, stop using the forward lookahead and
            # point directly at the waypoint. Farther away, use pure pursuit on the
            # current segment, but never look beyond the next graded waypoint.
            if waypoint_distance <= waypoint_slowdown_distance:
                target_x, target_y = tx, ty
            else:
                target_x, target_y = self.get_lookahead_point()
                if target_x is None:
                    target_x, target_y = tx, ty

            target_dx = target_x - x
            target_dy = target_y - y
            target_distance = math.hypot(target_dx, target_dy)

            if target_distance < 1e-6:
                self.publish_stop()
                return

            # Pure-pursuit geometry: transform the lookahead point into the robot frame.
            local_x = math.cos(yaw) * target_dx + math.sin(yaw) * target_dy
            local_y = -math.sin(yaw) * target_dx + math.cos(yaw) * target_dy
            alpha = math.atan2(local_y, local_x)

            curvature = 2.0 * math.sin(alpha) / max(target_distance, 1e-6)
            radius = float('inf') if abs(curvature) < 1e-6 else 1.0 / abs(curvature)

            linear_speed = desired_linear_vel
            if radius < regulated_linear_scaling_min_radius:
                linear_speed *= radius / regulated_linear_scaling_min_radius
                linear_speed = max(linear_speed, regulated_linear_scaling_min_speed)

            # Slow while pointing away from the target. The stronger the heading error,
            # the less forward motion is allowed, leaving angular velocity to do the work.
            heading_error = alpha
            heading_factor = max(0.0, math.cos(heading_error))
            linear_speed *= heading_factor

            pure_pursuit_angular = linear_speed * curvature
            desired_heading = self.wrap_angle(
                math.atan2(target_dy, target_dx) - yaw)

            # Use /scan to decide when a local avoidance heading is needed.
            nearest_front = self.front_range() if self.scan_points else float('inf')
            now = self.get_clock().now().nanoseconds * 1e-9

            # Start an avoidance manoeuvre once a rock enters the forward safety zone.
            if (not self.avoidance_active and
                    nearest_front < front_obstacle_distance and
                    self.scan_points):
                avoid_heading, avoid_clearance = self.vfh_heading(desired_heading)

                if avoid_heading is not None:
                    self.avoidance_active = True
                    self.avoidance_side = 1 if avoid_heading >= 0.0 else -1
                    self.avoidance_heading = avoid_heading
                    self.avoidance_started = now
                else:
                    # No usable valley: rotate toward the side with more space.
                    left_space = self.side_space(20, 80)
                    right_space = self.side_space(-80, -20)
                    self.avoidance_active = True
                    self.avoidance_side = 1 if left_space >= right_space else -1
                    self.avoidance_heading = math.radians(45.0) * self.avoidance_side
                    self.avoidance_started = now

            # Release avoidance only after the obstacle is comfortably behind the rover
            # and the robot has held its chosen side for a minimum time.
            if self.avoidance_active:
                held_long_enough = (now - self.avoidance_started) >= avoid_min_hold_time
                path_visible_again = nearest_front >= avoid_release_distance
                route_heading_recovered = abs(desired_heading) < math.radians(35.0)

                if held_long_enough and path_visible_again and route_heading_recovered:
                    self.avoidance_active = False
                    self.avoidance_side = 0
                    self.avoidance_heading = 0.0

            command_heading = desired_heading
            avoidance_active = self.avoidance_active

            if avoidance_active:
                avoid_heading, avoid_clearance = self.vfh_heading(
                    desired_heading, self.avoidance_side) if self.scan_points else (None, float('inf'))

                if avoid_heading is not None:
                    # Keep the selected side, while allowing the exact free heading to
                    # move gradually as the rover passes the rock.
                    if avoid_heading * self.avoidance_side >= 0.0:
                        self.avoidance_heading = (
                            avoid_heading * (1.0 - avoid_heading_hold_gain)
                            + self.avoidance_heading * avoid_heading_hold_gain
                        )
                    else:
                        # The preferred side has disappeared. Only then allow a switch.
                        self.avoidance_side = 1 if avoid_heading >= 0.0 else -1
                        self.avoidance_heading = avoid_heading
                else:
                    # If the selected side closes, try the other side.
                    other_side = -self.avoidance_side
                    alt_heading, alt_clearance = self.vfh_heading(
                        desired_heading, other_side) if self.scan_points else (None, float('inf'))
                    if alt_heading is not None:
                        self.avoidance_side = other_side
                        self.avoidance_heading = alt_heading
                        avoid_clearance = alt_clearance
                    else:
                        avoid_clearance = float('inf')

                # Blend back to the route gradually as the front opens.
                blend_back = self.clamp(
                    (nearest_front - hard_obstacle_distance) /
                    max(avoid_release_distance - hard_obstacle_distance, 0.01),
                    0.0,
                    1.0,
                )
                command_heading = self.wrap_angle(
                    self.avoidance_heading * (1.0 - 0.55 * blend_back)
                    + desired_heading * (0.55 * blend_back)
                )

                if nearest_front <= hard_obstacle_distance:
                    linear_speed = 0.0
                else:
                    obstacle_speed_scale = self.clamp(
                        (nearest_front - hard_obstacle_distance) /
                        (front_obstacle_distance - hard_obstacle_distance),
                        0.22,
                        1.0,
                    )
                    linear_speed *= obstacle_speed_scale

                if abs(command_heading) > math.radians(55.0):
                    linear_speed = min(linear_speed, 0.10)

                angular = avoid_turn_gain * command_heading

                if avoid_clearance == float('inf') and nearest_front > hard_obstacle_distance:
                    linear_speed = 0.0
            else:
                # Normal route following.
                angular = pure_pursuit_angular

                # If pure pursuit requests too much turn rate, use the heading controller
                # instead of sending an obviously clipped curvature command.
                if abs(angular) > 0.90:
                    angular = path_turn_gain * desired_heading
                    linear_speed = min(linear_speed, 0.16)

            # Use /map as a final forward safety check even when scan avoidance is inactive.
            if linear_speed > 0.0 and not self.map_clear(command_heading, max_distance=0.75):
                if avoidance_active:
                    linear_speed = 0.0
                else:
                    # The static map says the current commanded corridor is occupied.
                    # Turn toward whichever side currently has more lidar room.
                    left_space = self.side_space(20, 80)
                    right_space = self.side_space(-80, -20)

                    if left_space <= 0.0 and right_space <= 0.0:
                        angular = 0.55 if desired_heading >= 0.0 else -0.55
                    else:
                        angular = 0.55 if left_space >= right_space else -0.55
                    linear_speed = 0.0

            # Slow down for every graded waypoint, not only the final one.
            # The scoring band is 0.30 m, so the controller deliberately aims
            # deeper inside it before advancing to the next waypoint.
            if waypoint_distance < waypoint_slowdown_distance:
                approach_ratio = self.clamp(
                    (waypoint_distance - waypoint_tolerance) /
                    max(waypoint_slowdown_distance - waypoint_tolerance, 0.01),
                    0.0,
                    1.0,
                )
                approach_speed = waypoint_capture_speed + (desired_linear_vel - waypoint_capture_speed) * approach_ratio
                linear_speed = min(linear_speed, approach_speed)

            if waypoint_distance < 0.40:
                linear_speed = min(linear_speed, 0.09)

            # A last direct-distance guard keeps the rover from sailing past the final point.
            if self.current_waypoint == len(self.route) - 1 and waypoint_distance < 0.55:
                linear_speed = min(linear_speed, 0.12)

            # Keep commands inside the physical task limits.
            linear_speed = self.clamp(linear_speed, 0.0, max_linear_mps)
            angular = self.clamp(angular, -max_angular_rps, max_angular_rps)

            # Rate-limit steering changes. This removes left-right chatter caused by
            # tiny lidar fluctuations around two nearly equal VFH valleys.
            delta_angular = angular - self.last_angular_command
            if delta_angular > max_angular_step:
                angular = self.last_angular_command + max_angular_step
            elif delta_angular < -max_angular_step:
                angular = self.last_angular_command - max_angular_step

            if abs(angular) < 0.035:
                angular = 0.0

            self.last_angular_command = angular

            command = Twist()
            command.linear.x = linear_speed
            command.angular.z = angular
            self.cmd_pub.publish(command)

            if not self.first_command_logged:
                self.first_command_logged = True
                self.get_logger().info(
                    f'First command: vx={linear_speed:.2f} m/s, wz={angular:.2f} rad/s')

        except Exception as error:
            # Never let a navigation exception kill the node while the rover is moving.
            self.control_error_counter += 1
            self.publish_stop()

            if self.control_error_counter % 20 == 1:
                self.get_logger().error(f'Navigation cycle protected: {error}')

        ############################################


##################### FUNCTION DEFINITION #######################

def main():
    '''
    Description:    Main function which creates a ROS node and spins around for the
                    ebot_nav class to perform its task
    '''

    rclpy.init(args=sys.argv)

    ebot_nav_class = ebot_nav()
    ebot_nav_class.get_logger().info('Node created: eBot navigation process')

    try:
        rclpy.spin(ebot_nav_class)
    except KeyboardInterrupt:
        pass
    finally:
        ebot_nav_class.publish_stop()
        ebot_nav_class.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':

    main()
