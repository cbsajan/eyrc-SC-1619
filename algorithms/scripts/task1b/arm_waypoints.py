#!/usr/bin/env python3


'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script should be used to implement Task 1B of StrataCobot (SC) Theme (eYRC 2026-27).
*
*  This software is made available on an "AS IS WHERE IS BASIS".
*  Licensee/end user indemnifies and will keep e-Yantra indemnified from
*  any and all claim(s) that emanate from the use of the Software or
*  breach of the terms of this agreement.
*
*****************************************************************************************
'''

# Team ID:          [ Team-ID ]
# Author List:		[ Names of team members worked on this file separated by Comma: Name1, Name2, ... ]
# Filename:		    task1b_boilerplate.py
# Functions:
#			        tcpposecb, jointstatecb, armstatuscb, switch_controller,
#                   publish_zero_twist, publish_zero_joint,
#                   publish_joint_velocity, publish_unfold_velocity,
#                   joints_at_unfold_target, vector_scale,
#                   candidate_allowed, begin_singularity_recovery,
#                   choose_next_recovery_candidate, recovery_step,
#                   move_to_current_waypoint, process_waypoints,
#                   shutdown_commands
# Nodes:
#			        Publishing Topics  - [ /delta_twist_cmds, /delta_joint_cmds ]
#                   Subscribing Topics - [ /tcp_pose_raw, /joint_states, /arm_status ]


################### IMPORT MODULES #######################

import rclpy
import sys
import math

from rclpy.node import Node
from rclpy.parameter import Parameter
from control_msgs.msg import JointJog
from controller_manager_msgs.srv import SwitchController
from geometry_msgs.msg import PoseStamped, TwistStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Int32


##################### TASK CONSTANTS #######################

# Tool positions in base_link, in metres, in the order they must be reached.
waypoints = [
    (-0.4085, -0.5379, 0.1967),   # 1 (ORE LOCATION)
    (-0.8000, -0.0005, 0.3967),   # 2 (forget this)
    (-0.7430,  0.5280, 0.1967),   # 3 (vanadinite Container)
    (-0.4097,  0.5280, 0.1967),   # 4 (malachite)
    (-0.0763,  0.5280, 0.1967),   # 5 (azurite)
]

# The two command interfaces. Only one is active at a time.
servo_ns = '/ur_arm_controller'
twist_controller = 'delta_twist_controller'
joint_controller = 'delta_joint_controller'

# The frame used for twist commands.
base_frame = 'base_link'

# JointJog velocities are matched to these names, in this order.
joint_names = [
    'shoulder_pan_joint',
    'shoulder_lift_joint',
    'elbow_joint',
    'wrist_1_joint',
    'wrist_2_joint',
    'wrist_3_joint',
]

# Servo command limits.
cap_linear_mps = 0.15
cap_angular_rps = 0.35
cap_joint_rps = 0.35

# Dead-man timeout.
command_timeout_s = 0.15


##################### ADDITIONAL TASK CONSTANTS #######################

# Motion speeds and timing.
cartesian_speed = 0.018
cartesian_slow_speed = 0.008
joint_speed = 0.06

position_tolerance = 0.025
waypoint_hold_time = 2.0

control_period = 0.05
status_stale_timeout = 0.25


# Initial unfolding pose.
unfold_target = [
    0.00,
    -1.20,
    -1.60,
    -1.90,
    1.5708,
    1.5708,
]

unfold_tolerance = 0.035
unfold_stable_time = 0.50


# Singularity recovery search.
recovery_candidates = [
    (2, +1.0),   # elbow +
    (2, -1.0),   # elbow -
    (3, +1.0),   # wrist_1 +
    (3, -1.0),   # wrist_1 -
    (1, +1.0),   # shoulder_lift +
    (1, -1.0),   # shoulder_lift -
    (4, +1.0),   # wrist_2 +
    (4, -1.0),   # wrist_2 -
    (0, +1.0),   # shoulder_pan +
    (0, -1.0),   # shoulder_pan -
    (5, +1.0),   # wrist_3 +
    (5, -1.0),   # wrist_3 -
]

recovery_pulse_time = 0.30
recovery_settle_time = 0.10
recovery_hold_zero_time = 0.15


# Elbow soft limits.
elbow_soft_min = math.radians(-145.0)
elbow_soft_max = math.radians(145.0)


# Joint soft limits used during recovery.
soft_limits = [
    (math.radians(-350.0), math.radians(350.0)),  # shoulder_pan
    (math.radians(-350.0), math.radians(350.0)),  # shoulder_lift
    (elbow_soft_min, elbow_soft_max),              # elbow
    (math.radians(-350.0), math.radians(350.0)),  # wrist_1
    (math.radians(-350.0), math.radians(350.0)),  # wrist_2
    (math.radians(-350.0), math.radians(350.0)),  # wrist_3
]


##################### CLASS DEFINITION #######################

class arm_waypoints(Node):
    '''
    ___CLASS___

    Description:    Class which serves the purpose to drive the UR7e's tool through the
                    given waypoints using the arm's velocity command interfaces.
    '''

    def __init__(self):
        '''
        Description:    Initialization of class arm_waypoints.
        '''

        super().__init__(
            'arm_waypoints_node',
            parameter_overrides=[
                Parameter(
                    'use_sim_time',
                    Parameter.Type.BOOL,
                    True
                )
            ]
        )

        ############ Topic PUBLISHERS ############

        self.twist_pub = self.create_publisher(
            TwistStamped,
            '/delta_twist_cmds',
            10
        )

        self.joint_pub = self.create_publisher(
            JointJog,
            '/delta_joint_cmds',
            10
        )

        ############ Topic SUBSCRIPTIONS ############

        self.tcp_sub = self.create_subscription(
            PoseStamped,
            '/tcp_pose_raw',
            self.tcpposecb,
            20
        )

        self.joint_sub = self.create_subscription(
            JointState,
            '/joint_states',
            self.jointstatecb,
            50
        )

        self.status_sub = self.create_subscription(
            Int32,
            '/arm_status',
            self.armstatuscb,
            20
        )

        ############ Constructor VARIABLES/OBJECTS ############

        self.switch_cli = self.create_client(
            SwitchController,
            f'{servo_ns}/switch_controller'
        )

        self.timer = self.create_timer(
            control_period,
            self.process_waypoints
        )

        self.tcp_pose = None
        self.joint_angles = None
        self.arm_status = None
        self.last_status_time = None

        self.active_controller = None
        self.switch_future = None

        self.state = 'UNFOLD'

        self.waypoint_index = 0
        self.waypoint_hold_start = None

        self.unfold_stable_start = None

        self.recovery_candidate_index = 0
        self.recovery_phase = None
        self.recovery_phase_start = None
        self.recovery_joint_index = None
        self.recovery_direction = None

        self.slow_mode_until = 0.0

        self.last_distance_log = 0.0
        self.last_recovery_log = 0.0

        self.finished_logged = False


    ##################### TIME / UTILITY #######################

    def now(self):
        '''
        Description:    Returns the current ROS time in seconds.
        '''

        return self.get_clock().now().nanoseconds / 1e9


    ##################### CALLBACK FUNCTIONS #######################

    def tcpposecb(self, data):
        '''
        Description:    Callback function for the tool pose topic.
                        Stores the current TCP pose.

        Args:
            data (PoseStamped):    Pose of the tool.

        Returns:
        '''

        self.tcp_pose = data.pose


    def jointstatecb(self, data):
        '''
        Description:    Callback function for the joint states topic.
                        Stores joint angles matched by joint name.

        Args:
            data (JointState):    Joint feedback published by the arm.

        Returns:
        '''

        try:

            name_to_index = {
                name: i
                for i, name in enumerate(data.name)
            }

            self.joint_angles = [
                data.position[name_to_index[joint]]
                for joint in joint_names
            ]

        except (KeyError, IndexError):

            self.joint_angles = None


    def armstatuscb(self, data):
        '''
        Description:    Callback function for the arm status topic.
                        Handles warning and critical states.

        Args:
            data (Int32):    Arm state code.

        Returns:
        '''

        old = self.arm_status

        self.arm_status = data.data
        self.last_status_time = self.now()

        if old == self.arm_status:
            return

        if self.arm_status == 0:

            self.get_logger().info(
                'Arm status: 0 - healthy'
            )

        elif self.arm_status == 11:

            self.get_logger().warn(
                'WARNING_SINGULARITY - stopping Cartesian motion '
                'and entering joint-space escape.'
            )

            if self.state == 'CARTESIAN':

                self.begin_singularity_recovery()

        elif self.arm_status == 14:

            self.get_logger().warn(
                'WARNING_INPUT_REJECTED (14) - '
                'command was rejected by a velocity cap.'
            )

        elif self.arm_status == 10:

            self.get_logger().warn(
                'WARNING_JOINT_LIMIT'
            )

        elif self.arm_status == 12:

            self.get_logger().warn(
                'WARNING_COLLISION'
            )

        elif self.arm_status == 13:

            self.get_logger().warn(
                'WARNING_OVERLOAD'
            )

        elif self.arm_status in (20, 21, 22, 23):

            self.get_logger().error(
                f'CRITICAL arm status: {self.arm_status}. '
                'All commanded motion will be stopped.'
            )

        elif self.arm_status in (90, 91, 92, 93):

            self.get_logger().error(
                f'Arm fault status: {self.arm_status}. '
                'All commanded motion will be stopped.'
            )


    ##################### CONTROLLER SWITCHING #######################

    def switch_controller(self, controller):
        '''
        Description:    Makes one of the arm's command interfaces active.

        Args:
            controller (str):    Either twist or joint.

        Returns:
            success (bool):      Whether the controller was activated.
        '''

        if controller == 'twist':

            activate = twist_controller
            deactivate = joint_controller

        elif controller == 'joint':

            activate = joint_controller
            deactivate = twist_controller

        else:

            return None

        if not self.switch_cli.service_is_ready():

            return None

        req = SwitchController.Request()

        req.activate_controllers = [activate]
        req.deactivate_controllers = [deactivate]

        req.strictness = SwitchController.Request.STRICT

        return self.switch_cli.call_async(req)


    def ensure_controller(self, wanted):
        '''
        Description:    Activates the requested controller if needed.

        Returns:
            True  -> requested controller is active.
            False -> switch is pending or failed.
        '''

        if wanted == 'twist':

            wanted_name = twist_controller

        else:

            wanted_name = joint_controller

        if self.active_controller == wanted_name:

            return True

        if self.switch_future is None:

            if not self.switch_cli.service_is_ready():

                return False

            self.get_logger().info(
                f'Switching active input controller to {wanted_name}...'
            )

            self.switch_future = self.switch_controller(wanted)

            return False

        if not self.switch_future.done():

            return False

        try:

            result = self.switch_future.result()

        except Exception as exc:

            self.get_logger().error(
                f'Controller switch exception: {exc}'
            )

            self.switch_future = None

            return False

        self.switch_future = None

        if not result.ok:

            self.get_logger().error(
                f'Controller switch to {wanted_name} was rejected.'
            )

            return False

        self.active_controller = wanted_name

        self.get_logger().info(
            f'Active input controller: {wanted_name}'
        )

        return True


    ##################### COMMAND PUBLISHERS #######################

    def publish_zero_twist(self):

        msg = TwistStamped()

        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = base_frame

        msg.twist.linear.x = 0.0
        msg.twist.linear.y = 0.0
        msg.twist.linear.z = 0.0

        msg.twist.angular.x = 0.0
        msg.twist.angular.y = 0.0
        msg.twist.angular.z = 0.0

        self.twist_pub.publish(msg)


    def publish_zero_joint(self):

        msg = JointJog()

        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = base_frame

        msg.joint_names = list(joint_names)

        msg.velocities = [0.0] * 6
        msg.displacements = []

        msg.duration = 0.10

        self.joint_pub.publish(msg)


    def publish_joint_velocity(self, velocities):

        msg = JointJog()

        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = base_frame

        msg.joint_names = list(joint_names)

        safe = [
            max(
                -cap_joint_rps,
                min(cap_joint_rps, float(v))
            )
            for v in velocities
        ]

        msg.velocities = safe
        msg.displacements = []

        msg.duration = 0.10

        self.joint_pub.publish(msg)


    def publish_unfold_velocity(self):

        if self.joint_angles is None:

            return

        velocities = []

        for current, target in zip(
            self.joint_angles,
            unfold_target
        ):

            error = target - current

            v = 0.65 * error

            v = max(
                -joint_speed,
                min(joint_speed, v)
            )

            velocities.append(v)

        self.publish_joint_velocity(velocities)


    ##################### JOINT / VECTOR HELPERS #######################

    def joints_at_unfold_target(self):

        if self.joint_angles is None:

            return False

        return all(
            abs(target - current) <= unfold_tolerance
            for current, target in zip(
                unfold_target,
                self.joint_angles
            )
        )


    @staticmethod
    def vector_scale(x, y, z, maximum):

        magnitude = math.sqrt(
            x * x +
            y * y +
            z * z
        )

        if magnitude < 1e-12 or magnitude <= maximum:

            return x, y, z

        scale = maximum / magnitude

        return (
            x * scale,
            y * scale,
            z * scale
        )


    def candidate_allowed(self, joint_index, direction):
        '''
        Description:    Prevents recovery motion toward a soft limit.
        '''

        if self.joint_angles is None:

            return False

        current = self.joint_angles[joint_index]

        low, high = soft_limits[joint_index]

        probe = current + direction * 0.05

        return low < probe < high


    ##################### SINGULARITY RECOVERY #######################

    def begin_singularity_recovery(self):

        if self.state == 'SINGULARITY_RECOVERY':

            return

        self.publish_zero_twist()

        self.state = 'SINGULARITY_RECOVERY'

        self.recovery_candidate_index = 0

        self.recovery_phase = 'SWITCH_TO_JOINT'

        self.recovery_phase_start = self.now()

        self.recovery_joint_index = None
        self.recovery_direction = None

        self.get_logger().warn(
            'Entering adaptive singularity recovery.'
        )


    def choose_next_recovery_candidate(self):
        '''
        Description:    Selects the next recovery joint direction.
        '''

        while (
            self.recovery_candidate_index
            < len(recovery_candidates)
        ):

            joint_index, direction = recovery_candidates[
                self.recovery_candidate_index
            ]

            self.recovery_candidate_index += 1

            if self.candidate_allowed(
                joint_index,
                direction
            ):

                self.recovery_joint_index = joint_index
                self.recovery_direction = direction

                return True

        return False


    def recovery_step(self):
        '''
        Description:    Runs the singularity recovery state machine.
        '''

        if self.arm_status in (
            20, 21, 22, 23,
            90, 91, 92, 93
        ):

            self.publish_zero_joint()
            self.publish_zero_twist()

            return

        if self.recovery_phase == 'SWITCH_TO_JOINT':

            self.publish_zero_twist()

            if not self.ensure_controller('joint'):

                return

            self.recovery_phase = 'SELECT_CANDIDATE'
            self.recovery_phase_start = self.now()

            return

        if self.recovery_phase == 'SELECT_CANDIDATE':

            if self.arm_status == 0:

                self.recovery_phase = 'SWITCH_BACK_TO_TWIST'

                self.recovery_phase_start = self.now()

                return

            if not self.choose_next_recovery_candidate():

                self.get_logger().error(
                    'Adaptive singularity search exhausted without '
                    'finding an immediate escape direction.'
                )

                self.publish_zero_joint()

                self.state = 'WAIT_FOR_SAFE_STATUS'

                return

            self.recovery_phase = 'PULSE'
            self.recovery_phase_start = self.now()

            joint_name = joint_names[
                self.recovery_joint_index
            ]

            self.get_logger().warn(
                f'Singularity escape trial: '
                f'{joint_name} direction '
                f'{"+" if self.recovery_direction > 0 else "-"}'
            )

            return

        if self.recovery_phase == 'PULSE':

            elapsed = (
                self.now()
                - self.recovery_phase_start
            )

            if self.arm_status == 0:

                self.recovery_phase = 'SWITCH_BACK_TO_TWIST'

                self.recovery_phase_start = self.now()

                self.publish_zero_joint()

                return

            if elapsed < recovery_pulse_time:

                velocities = [0.0] * 6

                velocities[
                    self.recovery_joint_index
                ] = (
                    self.recovery_direction
                    * joint_speed
                )

                self.publish_joint_velocity(
                    velocities
                )

                return

            self.publish_zero_joint()

            self.recovery_phase = 'SETTLE'
            self.recovery_phase_start = self.now()

            return

        if self.recovery_phase == 'SETTLE':

            self.publish_zero_joint()

            elapsed = (
                self.now()
                - self.recovery_phase_start
            )

            if self.arm_status == 0:

                self.recovery_phase = 'SWITCH_BACK_TO_TWIST'

                self.recovery_phase_start = self.now()

                return

            if elapsed >= recovery_settle_time:

                self.recovery_phase = 'SELECT_CANDIDATE'

                self.recovery_phase_start = self.now()

            return

        if self.recovery_phase == 'SWITCH_BACK_TO_TWIST':

            self.publish_zero_joint()

            if not self.ensure_controller('twist'):

                return

            self.slow_mode_until = (
                self.now() + 1.5
            )

            self.state = 'CARTESIAN'

            self.recovery_phase = None
            self.recovery_phase_start = None

            self.get_logger().info(
                'Singularity cleared. Resuming Cartesian movement '
                'at reduced speed.'
            )

            return


    ##################### WAYPOINT MOTION #######################

    def move_to_current_waypoint(self):

        if self.waypoint_index >= len(waypoints):

            self.state = 'FINISHED'

            return

        if self.tcp_pose is None:

            return

        target = waypoints[
            self.waypoint_index
        ]

        px = self.tcp_pose.position.x
        py = self.tcp_pose.position.y
        pz = self.tcp_pose.position.z

        dx = target[0] - px
        dy = target[1] - py
        dz = target[2] - pz

        distance = math.sqrt(
            dx * dx +
            dy * dy +
            dz * dz
        )

        now = self.now()

        if (
            now - self.last_distance_log
            >= 1.0
        ):

            self.last_distance_log = now

            self.get_logger().info(
                f'Waypoint {self.waypoint_index + 1}: '
                f'distance = {distance:.4f} m, '
                f'TCP = ({px:.3f}, {py:.3f}, {pz:.3f}), '
                f'status = {self.arm_status}'
            )

        if distance <= position_tolerance:

            self.publish_zero_twist()

            if self.waypoint_hold_start is None:

                self.waypoint_hold_start = now

                self.get_logger().info(
                    f'Waypoint {self.waypoint_index + 1} reached '
                    f'within {distance:.3f} m. '
                    f'Holding for {waypoint_hold_time:.1f} s.'
                )

                return

            if (
                now - self.waypoint_hold_start
                < waypoint_hold_time
            ):

                return

            self.get_logger().info(
                f'Waypoint {self.waypoint_index + 1} hold complete.'
            )

            self.waypoint_index += 1

            self.waypoint_hold_start = None

            if self.waypoint_index >= len(waypoints):

                self.state = 'FINISHED'

                return

            self.get_logger().info(
                f'Proceeding to waypoint '
                f'{self.waypoint_index + 1}.'
            )

            return

        self.waypoint_hold_start = None

        kp = 0.12

        vx = kp * dx
        vy = kp * dy
        vz = kp * dz

        speed_limit = cartesian_speed

        if now < self.slow_mode_until:

            speed_limit = cartesian_slow_speed

        slow_radius = 0.15

        if distance < slow_radius:

            scale = max(
                0.20,
                distance / slow_radius
            )

            vx *= scale
            vy *= scale
            vz *= scale

        vx, vy, vz = self.vector_scale(
            vx,
            vy,
            vz,
            speed_limit
        )

        msg = TwistStamped()

        msg.header.stamp = (
            self.get_clock().now().to_msg()
        )

        msg.header.frame_id = base_frame

        msg.twist.linear.x = vx
        msg.twist.linear.y = vy
        msg.twist.linear.z = vz

        msg.twist.angular.x = 0.0
        msg.twist.angular.y = 0.0
        msg.twist.angular.z = 0.0

        self.twist_pub.publish(msg)


    ##################### MAIN CONTROL STATE MACHINE #######################

    def process_waypoints(self):
        '''
        Description:    Timer function used to drive the tool through the waypoints.
        '''

        if (
            self.tcp_pose is None
            or self.joint_angles is None
            or self.arm_status is None
        ):

            return

        if (
            self.last_status_time is not None
            and (
                self.now()
                - self.last_status_time
                > status_stale_timeout
            )
        ):

            self.publish_zero_twist()
            self.publish_zero_joint()

            self.get_logger().warn(
                'Arm status is stale. Motion command suppressed.'
            )

            return

        if self.arm_status in (
            20, 21, 22, 23,
            90, 91, 92, 93
        ):

            self.publish_zero_twist()
            self.publish_zero_joint()

            if self.state != 'WAIT_FOR_SAFE_STATUS':

                self.state = 'WAIT_FOR_SAFE_STATUS'

                self.get_logger().error(
                    f'Critical/fault status {self.arm_status}. '
                    'Waiting for safe status; no automatic unlock.'
                )

            return

        if (
            self.arm_status == 11
            and self.state == 'CARTESIAN'
        ):

            self.begin_singularity_recovery()

        if self.state == 'WAIT_FOR_SAFE_STATUS':

            self.publish_zero_twist()
            self.publish_zero_joint()

            if self.arm_status == 0:

                self.get_logger().info(
                    'Arm status returned to 0. Restarting from '
                    'joint-space unfolding for safety.'
                )

                self.active_controller = None
                self.switch_future = None

                self.state = 'UNFOLD'

                self.unfold_stable_start = None

            return

        if self.state == 'UNFOLD':

            self.publish_zero_twist()

            if not self.ensure_controller('joint'):

                return

            if not self.joints_at_unfold_target():

                self.unfold_stable_start = None

                self.publish_unfold_velocity()

                return

            self.publish_zero_joint()

            now = self.now()

            if self.unfold_stable_start is None:

                self.unfold_stable_start = now

                self.get_logger().info(
                    'Initial joint-space unfolding complete. '
                    'Stabilizing...'
                )

                return

            if (
                now - self.unfold_stable_start
                < unfold_stable_time
            ):

                return

            self.unfold_stable_start = None

            self.active_controller = None

            self.state = 'SWITCH_TO_CARTESIAN'

            self.get_logger().info(
                'Arm unfolded. Preparing Cartesian waypoint control.'
            )

            return

        if self.state == 'SWITCH_TO_CARTESIAN':

            self.publish_zero_joint()

            if not self.ensure_controller('twist'):

                return

            self.state = 'CARTESIAN'

            self.get_logger().info(
                'delta_twist_controller active. '
                'Starting waypoint 1.'
            )

            return

        if self.state == 'SINGULARITY_RECOVERY':

            self.recovery_step()

            return

        if self.state == 'CARTESIAN':

            if not self.ensure_controller('twist'):

                self.publish_zero_twist()

                return

            if self.arm_status in (
                10, 12, 13, 14
            ):

                self.publish_zero_twist()

                if self.arm_status == 14:

                    self.get_logger().warn(
                        'Status 14 active. Suppressing motion until '
                        'the rejected-input condition clears.'
                    )

                return

            self.move_to_current_waypoint()

            return

        if self.state == 'FINISHED':

            self.publish_zero_twist()

            if not self.finished_logged:

                self.finished_logged = True

                self.get_logger().info(
                    'All five waypoints completed successfully.'
                )

            return


    ##################### SHUTDOWN #######################

    def shutdown_commands(self):

        self.publish_zero_twist()
        self.publish_zero_joint()


    def destroy_node(self):

        try:

            self.shutdown_commands()

        except Exception:

            pass

        super().destroy_node()


##################### FUNCTION DEFINITION #######################

def main():
    '''
    Description:    Main function which creates a ROS node and spins around for the
                    arm_waypoints class to perform its task.
    '''

    rclpy.init(args=sys.argv)

    arm_waypoints_class = arm_waypoints()

    try:

        rclpy.spin(arm_waypoints_class)

    except KeyboardInterrupt:

        pass

    finally:

        arm_waypoints_class.shutdown_commands()

        arm_waypoints_class.destroy_node()

        rclpy.shutdown()


if __name__ == '__main__':

    main()
