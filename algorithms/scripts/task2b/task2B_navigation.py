#!/usr/bin/env python3

'''
*****************************************************************************************
*
*               ===============================================
*                       StrataCobot (SC) Theme (eYRC 2026-27)
*               ===============================================
*
*  This script implements Task 2B Navigation Node of StrataCobot (SC) Theme (eYRC 2026-27).
*
*  Adapted directly from the Task 1C path_follower.py. All controller constants,
*  VFH logic, and Pure Pursuit geometry are preserved exactly. The only Task 2B
*  specific change is that the planner now re-publishes /ebot_path for each step,
*  so this node resets and re-follows the new path each time it arrives.
*
*  Topics used:
*    Subscribing : /ebot_path (nav_msgs/msg/Path)       TRANSIENT_LOCAL
*                  /odom      (nav_msgs/msg/Odometry)
*                  /scan      (sensor_msgs/msg/LaserScan)
*                  /map       (nav_msgs/msg/OccupancyGrid) TRANSIENT_LOCAL
*    Publishing  : /cmd_vel   (geometry_msgs/msg/Twist)
*
*****************************************************************************************
'''

# Team ID:
# Author List:
# Filename:     task2B_navigation.py
# Adapted from: path_follower.py (Task 1C)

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
map_topic  = '/map'
cmd_topic  = '/cmd_vel'

max_linear_mps  = 0.5
max_angular_rps = 1.0


##################### CONTROLLER CONSTANTS #######################
# All values preserved from Task 1C path_follower.py

# Pure-pursuit side
lookahead_dist                      = 0.80
desired_linear_vel                  = 0.38
regulated_linear_scaling_min_radius = 0.90
regulated_linear_scaling_min_speed  = 0.12

# Waypoint side
waypoint_tolerance          = 0.24
last_waypoint_tolerance     = 0.24
waypoint_slowdown_distance  = 0.90
waypoint_capture_speed      = 0.10

# VFH side
vfh_sector_deg    = 5.0
vfh_threshold     = 0.28
vfh_active_window = 2.50
vfh_robot_width   = 0.49
vfh_clearance     = 0.10
vfh_min_angle_deg = -82.5
vfh_max_angle_deg =  82.5

# eBot body / control safety
robot_half_width        = vfh_robot_width * 0.5
front_obstacle_distance = 1.05
hard_obstacle_distance  = 0.48
avoid_turn_gain         = 1.65
path_turn_gain          = 1.65

# Obstacle-avoidance hysteresis and command smoothing
avoid_release_distance  = 1.30
avoid_min_hold_time     = 0.65
avoid_heading_hold_gain = 0.70
max_angular_step        = 0.12

# Map checking
map_occupied_threshold = 50
map_check_distance     = 1.25
map_check_step         = 0.10


##################### CLASS DEFINITION #######################

class ebot_nav(Node):
    '''
    Navigation node for Task 2B.

    Identical to the Task 1C ebot_nav class with one extension:
    the /ebot_path subscription is NOT guarded with route_received=True,
    so when the planner publishes a new path for step 2, this node resets
    and follows it automatically.
    '''

    def __init__(self):
        super().__init__(
            'ebot_nav_node',
            parameter_overrides=[rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, True)])

        # ── QoS ────────────────────────────────────────────────────────────────
        latched_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        # ── Subscriptions ───────────────────────────────────────────────────────
        self.path_sub = self.create_subscription(
            Path, path_topic, self.pathcb, latched_qos)
        self.map_sub = self.create_subscription(
            OccupancyGrid, map_topic, self.mapcb, latched_qos)
        self.odom_sub = self.create_subscription(
            Odometry, odom_topic, self.odomcb, 10)
        self.scan_sub = self.create_subscription(
            LaserScan, scan_topic, self.scancb, qos_profile_sensor_data)

        # ── Publishers ──────────────────────────────────────────────────────────
        self.cmd_pub = self.create_publisher(Twist, cmd_topic, 10)

        # ── State ───────────────────────────────────────────────────────────────
        control_rate = 0.05
        self.timer = self.create_timer(control_rate, self.process_navigation)

        self.route          = None
        self.map_data       = None
        self.odom           = None
        self.scan           = None
        self.scan_points    = []
        self.base_frame     = 'base_link'

        self.current_waypoint   = 0
        self.finished           = False
        self.last_log_waypoint  = -1

        self.tf_warning_counter    = 0
        self.control_error_counter = 0
        self.last_status_log_time  = 0.0
        self.first_command_logged  = False

        self.avoidance_active   = False
        self.avoidance_side     = 0
        self.avoidance_heading  = 0.0
        self.avoidance_started  = 0.0
        self.last_angular_command = 0.0

        # Step tracking — when the planner publishes path 2, reset navigation.
        self.path_version = 0   # incremented on each new path received

        self.tf_buffer   = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

    # ──────────────────────────────────────────────────────────────────────────
    # Helpers  (all from Task 1C, unchanged)
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def clamp(value, lower, upper):
        return max(lower, min(upper, value))

    @staticmethod
    def wrap_angle(angle):
        return math.atan2(math.sin(angle), math.cos(angle))

    @staticmethod
    def quat_to_yaw(q):
        return math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )

    @staticmethod
    def rotate_xy(x_value, y_value, q):
        tx = 2.0 * (q.y * 0.0   - q.z * y_value)
        ty = 2.0 * (q.z * x_value - q.x * 0.0)
        tz = 2.0 * (q.x * y_value - q.y * x_value)
        rx = x_value + q.w * tx + (q.y * tz - q.z * ty)
        ry = y_value + q.w * ty + (q.z * tx - q.x * tz)
        return rx, ry

    def world_to_cell(self, wx, wy):
        if self.map_data is None:
            return None
        info   = self.map_data.info
        if info.resolution <= 0.0 or info.width <= 0 or info.height <= 0:
            return None
        origin     = info.origin.position
        origin_yaw = self.quat_to_yaw(info.origin.orientation)
        dx = wx - origin.x
        dy = wy - origin.y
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
        cell = self.world_to_cell(wx, wy)
        if cell is None:
            return None
        cx, cy = cell
        index = cy * self.map_data.info.width + cx
        if index < 0 or index >= len(self.map_data.data):
            return None
        return self.map_data.data[index]

    def map_clear(self, local_angle, max_distance=map_check_distance):
        if self.map_data is None or self.odom is None:
            return True
        x, y, yaw = self.odom
        cos_yaw = math.cos(yaw)
        sin_yaw = math.sin(yaw)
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
                if value is not None and value >= map_occupied_threshold:
                    return False
            distance += map_check_step
        return True

    @staticmethod
    def closest_point_on_segment(px, py, ax, ay, bx, by):
        dx = bx - ax
        dy = by - ay
        length_sq = dx * dx + dy * dy
        if length_sq <= 1e-12:
            return ax, ay, 0.0
        t = ((px - ax) * dx + (py - ay) * dy) / length_sq
        t = max(0.0, min(1.0, t))
        return ax + t * dx, ay + t * dy, t

    def get_lookahead_point(self):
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
        tx, ty = self.route[self.current_waypoint]
        x, y, yaw = self.odom
        return self.wrap_angle(math.atan2(ty - y, tx - x) - yaw)

    def vfh_heading(self, desired_heading, preferred_side=0):
        if not self.scan_points:
            return None, float('inf')
        sector_width  = math.radians(vfh_sector_deg)
        sector_count  = int(round(math.radians(180.0) / sector_width))
        density_sum   = [0.0] * sector_count
        beam_count    = [0]   * sector_count
        min_range     = [vfh_active_window] * sector_count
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
            beam_count[sector]  += 1
            min_range[sector]    = min(min_range[sector], distance)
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
            left_edge_distance  = min_range[start_index - 1] if start_index > 0               else vfh_active_window
            right_edge_distance = min_range[end_index   + 1] if end_index + 1 < sector_count  else vfh_active_window
            edge_distance  = min(left_edge_distance, right_edge_distance)
            chord_width    = 2.0 * edge_distance * math.sin(0.5 * valley_width)
            required_width = vfh_robot_width + vfh_clearance
            if chord_width < required_width:
                continue
            if not self.map_clear(centre_angle):
                continue
            heading_error     = abs(self.wrap_angle(centre_angle - desired_heading))
            clearance_penalty = self.clamp(
                (vfh_active_window - edge_distance) / vfh_active_window, 0.0, 1.0)
            forward_penalty   = 0.25 * abs(centre_angle)
            side_penalty      = 0.0
            if preferred_side != 0 and centre_angle * preferred_side < 0.0:
                side_penalty = 1.8
            score = (2.4 * heading_error + 0.7 * clearance_penalty
                     + forward_penalty + side_penalty)
            candidates.append((score, centre_angle, edge_distance))
        if not candidates:
            return None, float('inf')
        candidates.sort(key=lambda item: item[0])
        _, chosen_angle, chosen_clearance = candidates[0]
        return chosen_angle, chosen_clearance

    def front_range(self):
        nearest = float('inf')
        for angle, distance in self.scan_points:
            if abs(angle) <= math.radians(25.0):
                nearest = min(nearest, distance)
        return nearest

    def side_space(self, lower_deg, upper_deg):
        values = []
        lower  = math.radians(lower_deg)
        upper  = math.radians(upper_deg)
        for angle, distance in self.scan_points:
            if lower <= angle <= upper:
                values.append(min(distance, vfh_active_window))
        if not values:
            return 0.0
        return sum(values) / float(len(values))

    def publish_stop(self):
        command = Twist()
        command.linear.x  = 0.0
        command.angular.z = 0.0
        self.cmd_pub.publish(command)

    def _log_readiness(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        if now - self.last_status_log_time < 2.0:
            return
        self.last_status_log_time = now
        self.get_logger().info(
            f'Ready: path={"OK" if self.route is not None else "MISSING"}, '
            f'odom={"OK" if self.odom  is not None else "MISSING"}, '
            f'scan={"OK" if self.scan  is not None else "MISSING"}, '
            f'map={"OK"  if self.map_data is not None else "MISSING"}, '
            f'waypoint={self.current_waypoint + 1}/10')

    # ──────────────────────────────────────────────────────────────────────────
    # Callbacks
    # ──────────────────────────────────────────────────────────────────────────

    def pathcb(self, data):
        '''
        Receive a new path from the planner.

        Task 2B difference from Task 1C:
          The guard "if self.route_received: return" is removed.
          When the planner publishes a second path (step 2), the navigation node
          resets and re-follows it — without restarting the process.
        '''
        if data is None or len(data.poses) != 10:
            self.get_logger().warning(
                f'Ignoring /ebot_path with {len(data.poses) if data else 0} poses '
                f'(expected 10).')
            return

        new_route = []
        for pose_stamped in data.poses:
            p = pose_stamped.pose.position
            new_route.append((float(p.x), float(p.y)))

        # Only reset if the path actually changed (avoids a spurious reset if the
        # TRANSIENT_LOCAL subscriber delivers the same message twice on reconnect).
        if new_route == self.route:
            return

        self.route            = new_route
        self.current_waypoint = 0
        self.finished         = False
        self.last_log_waypoint = -1
        self.path_version     += 1

        # Reset avoidance state so a new path starts clean.
        self.avoidance_active   = False
        self.avoidance_side     = 0
        self.avoidance_heading  = 0.0
        self.last_angular_command = 0.0
        self.first_command_logged = False

        self.get_logger().info(
            f'New path received (version {self.path_version}): '
            f'{len(self.route)} waypoints, frame={data.header.frame_id}')

    def mapcb(self, data):
        if data is None:
            return
        self.map_data = data

    def odomcb(self, data):
        try:
            position    = data.pose.pose.position
            orientation = data.pose.pose.orientation
            yaw         = self.quat_to_yaw(orientation)
            self.odom   = (float(position.x), float(position.y), float(yaw))
            if data.child_frame_id:
                self.base_frame = data.child_frame_id
        except Exception:
            self.control_error_counter += 1

    def scancb(self, data):
        self.scan  = data
        points     = []
        valid_raw  = []
        try:
            for index, distance in enumerate(data.ranges):
                if not math.isfinite(distance):
                    continue
                if distance < data.range_min or distance > data.range_max:
                    continue
                angle = data.angle_min + index * data.angle_increment
                valid_raw.append((angle, distance))

            source_frame = data.header.frame_id.strip()
            target_frame = self.base_frame or 'base_link'

            if not source_frame or source_frame == target_frame:
                self.scan_points = valid_raw
                return

            scan_time = rclpy.time.Time.from_msg(data.header.stamp)
            try:
                transform = self.tf_buffer.lookup_transform(
                    target_frame, source_frame, scan_time)
            except Exception:
                if target_frame != 'base_link':
                    transform = self.tf_buffer.lookup_transform(
                        'base_link', source_frame, scan_time)
                    target_frame = 'base_link'
                else:
                    raise

            translation = transform.transform.translation
            rotation    = transform.transform.rotation

            for angle, distance in valid_raw:
                sensor_x  = distance * math.cos(angle)
                sensor_y  = distance * math.sin(angle)
                rotated_x, rotated_y = self.rotate_xy(sensor_x, sensor_y, rotation)
                base_x    = translation.x + rotated_x
                base_y    = translation.y + rotated_y
                points.append((math.atan2(base_y, base_x), math.hypot(base_x, base_y)))

            self.scan_points        = points
            self.tf_warning_counter = 0

        except Exception:
            self.scan_points = valid_raw
            self.tf_warning_counter += 1
            if self.tf_warning_counter % 20 == 1:
                self.get_logger().warning(
                    f'TF unavailable for /scan frame {data.header.frame_id}; '
                    'using raw lidar frame temporarily.')

    # ──────────────────────────────────────────────────────────────────────────
    # Main control loop  (identical to Task 1C process_navigation)
    # ──────────────────────────────────────────────────────────────────────────

    def process_navigation(self):
        try:
            if self.finished:
                self.publish_stop()
                return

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

            tx, ty          = self.route[self.current_waypoint]
            waypoint_distance = math.hypot(tx - x, ty - y)
            tolerance = (last_waypoint_tolerance
                         if self.current_waypoint == len(self.route) - 1
                         else waypoint_tolerance)

            if waypoint_distance <= tolerance:
                if self.current_waypoint != self.last_log_waypoint:
                    self.get_logger().info(
                        f'Waypoint {self.current_waypoint + 1}/10 reached '
                        f'at {waypoint_distance:.2f} m (path v{self.path_version})')
                    self.last_log_waypoint = self.current_waypoint

                if self.current_waypoint == len(self.route) - 1:
                    self.finished = True
                    self.publish_stop()
                    self.get_logger().info(
                        f'Path v{self.path_version} complete. eBot stopped at waypoint 10.')
                    return

                self.current_waypoint += 1
                tx, ty = self.route[self.current_waypoint]
                waypoint_distance = math.hypot(tx - x, ty - y)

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

            local_x   = math.cos(yaw) * target_dx + math.sin(yaw) * target_dy
            local_y   = -math.sin(yaw) * target_dx + math.cos(yaw) * target_dy
            alpha     = math.atan2(local_y, local_x)
            curvature = 2.0 * math.sin(alpha) / max(target_distance, 1e-6)
            radius    = float('inf') if abs(curvature) < 1e-6 else 1.0 / abs(curvature)

            linear_speed = desired_linear_vel
            if radius < regulated_linear_scaling_min_radius:
                linear_speed *= radius / regulated_linear_scaling_min_radius
                linear_speed  = max(linear_speed, regulated_linear_scaling_min_speed)

            heading_error    = alpha
            heading_factor   = max(0.0, math.cos(heading_error))
            linear_speed    *= heading_factor

            pure_pursuit_angular = linear_speed * curvature
            desired_heading = self.wrap_angle(
                math.atan2(target_dy, target_dx) - yaw)

            nearest_front = self.front_range() if self.scan_points else float('inf')
            now = self.get_clock().now().nanoseconds * 1e-9

            if (not self.avoidance_active and
                    nearest_front < front_obstacle_distance and
                    self.scan_points):
                avoid_heading, avoid_clearance = self.vfh_heading(desired_heading)
                if avoid_heading is not None:
                    self.avoidance_active   = True
                    self.avoidance_side     = 1 if avoid_heading >= 0.0 else -1
                    self.avoidance_heading  = avoid_heading
                    self.avoidance_started  = now
                else:
                    left_space  = self.side_space(20, 80)
                    right_space = self.side_space(-80, -20)
                    self.avoidance_active   = True
                    self.avoidance_side     = 1 if left_space >= right_space else -1
                    self.avoidance_heading  = math.radians(45.0) * self.avoidance_side
                    self.avoidance_started  = now

            if self.avoidance_active:
                held_long_enough        = (now - self.avoidance_started) >= avoid_min_hold_time
                path_visible_again      = nearest_front >= avoid_release_distance
                route_heading_recovered = abs(desired_heading) < math.radians(35.0)
                if held_long_enough and path_visible_again and route_heading_recovered:
                    self.avoidance_active  = False
                    self.avoidance_side    = 0
                    self.avoidance_heading = 0.0

            command_heading  = desired_heading
            avoidance_active = self.avoidance_active

            if avoidance_active:
                avoid_heading, avoid_clearance = (
                    self.vfh_heading(desired_heading, self.avoidance_side)
                    if self.scan_points else (None, float('inf')))

                if avoid_heading is not None:
                    if avoid_heading * self.avoidance_side >= 0.0:
                        self.avoidance_heading = (
                            avoid_heading * (1.0 - avoid_heading_hold_gain)
                            + self.avoidance_heading * avoid_heading_hold_gain)
                    else:
                        self.avoidance_side    = 1 if avoid_heading >= 0.0 else -1
                        self.avoidance_heading = avoid_heading
                else:
                    other_side = -self.avoidance_side
                    alt_heading, alt_clearance = (
                        self.vfh_heading(desired_heading, other_side)
                        if self.scan_points else (None, float('inf')))
                    if alt_heading is not None:
                        self.avoidance_side    = other_side
                        self.avoidance_heading = alt_heading
                        avoid_clearance        = alt_clearance
                    else:
                        avoid_clearance = float('inf')

                blend_back = self.clamp(
                    (nearest_front - hard_obstacle_distance) /
                    max(avoid_release_distance - hard_obstacle_distance, 0.01),
                    0.0, 1.0)
                command_heading = self.wrap_angle(
                    self.avoidance_heading * (1.0 - 0.55 * blend_back)
                    + desired_heading * (0.55 * blend_back))

                if nearest_front <= hard_obstacle_distance:
                    linear_speed = 0.0
                else:
                    obstacle_speed_scale = self.clamp(
                        (nearest_front - hard_obstacle_distance) /
                        (front_obstacle_distance - hard_obstacle_distance),
                        0.22, 1.0)
                    linear_speed *= obstacle_speed_scale

                if abs(command_heading) > math.radians(55.0):
                    linear_speed = min(linear_speed, 0.10)

                angular = avoid_turn_gain * command_heading

                if avoid_clearance == float('inf') and nearest_front > hard_obstacle_distance:
                    linear_speed = 0.0
            else:
                angular = pure_pursuit_angular
                if abs(angular) > 0.90:
                    angular      = path_turn_gain * desired_heading
                    linear_speed = min(linear_speed, 0.16)

            if linear_speed > 0.0 and not self.map_clear(command_heading, max_distance=0.75):
                if avoidance_active:
                    linear_speed = 0.0
                else:
                    left_space  = self.side_space(20, 80)
                    right_space = self.side_space(-80, -20)
                    if left_space <= 0.0 and right_space <= 0.0:
                        angular = 0.55 if desired_heading >= 0.0 else -0.55
                    else:
                        angular = 0.55 if left_space >= right_space else -0.55
                    linear_speed = 0.0

            if waypoint_distance < waypoint_slowdown_distance:
                approach_ratio = self.clamp(
                    (waypoint_distance - waypoint_tolerance) /
                    max(waypoint_slowdown_distance - waypoint_tolerance, 0.01),
                    0.0, 1.0)
                approach_speed = (waypoint_capture_speed
                                  + (desired_linear_vel - waypoint_capture_speed) * approach_ratio)
                linear_speed = min(linear_speed, approach_speed)

            if waypoint_distance < 0.40:
                linear_speed = min(linear_speed, 0.09)

            if self.current_waypoint == len(self.route) - 1 and waypoint_distance < 0.55:
                linear_speed = min(linear_speed, 0.12)

            linear_speed = self.clamp(linear_speed, 0.0, max_linear_mps)
            angular      = self.clamp(angular, -max_angular_rps, max_angular_rps)

            delta_angular = angular - self.last_angular_command
            if delta_angular > max_angular_step:
                angular = self.last_angular_command + max_angular_step
            elif delta_angular < -max_angular_step:
                angular = self.last_angular_command - max_angular_step

            if abs(angular) < 0.035:
                angular = 0.0

            self.last_angular_command = angular

            command = Twist()
            command.linear.x  = linear_speed
            command.angular.z = angular
            self.cmd_pub.publish(command)

            if not self.first_command_logged:
                self.first_command_logged = True
                self.get_logger().info(
                    f'First command (path v{self.path_version}): '
                    f'vx={linear_speed:.2f} m/s, wz={angular:.2f} rad/s')

        except Exception as error:
            self.control_error_counter += 1
            self.publish_stop()
            if self.control_error_counter % 20 == 1:
                self.get_logger().error(f'Navigation cycle protected: {error}')


##################### MAIN #######################

def main():
    rclpy.init(args=sys.argv)
    node = ebot_nav()
    node.get_logger().info('Task 2B Navigation node started.')
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.publish_stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()