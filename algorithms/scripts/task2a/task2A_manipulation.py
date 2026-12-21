#!/usr/bin/env python3
"""
File Name: task2A_manipulation.py

Purpose:
    Implements the Task 2A ore-manipulation sequence for the UR7e arm.

Team ID: 
Author List: 

Description:
    Uses ROS 2 topics and services to manage ore pickup,
    transport, drop sequences, and singularity recovery.
    Implements a proportional Cartesian velocity controller
    (delta_twist_controller) and a joint velocity controller
    (delta_joint_controller) for the UR7e arm.

    State machine states:
        UNFOLD               – drive joints to safe home pose
        SWITCH_TO_CARTESIAN  – activate twist controller
        IDLE                 – wait for the next queued ore
        PICK                 – execute pick sub-sequence
        DROP                 – execute drop sub-sequence
        SINGULARITY_RECOVERY – escape a singularity configuration
        WAIT_FOR_SAFE_STATUS – hold until arm status clears
        FINISHED             – all ores deposited; run complete
"""

# Team ID:     1619
# Author List: Sajan C B, Jagadeshwar D, Ganesh J
# Filename:    task2A_manipulation.py


################### IMPORT MODULES #######################

import rclpy
import sys
import math
import json

from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, DurabilityPolicy
from control_msgs.msg import JointJog
from controller_manager_msgs.srv import SwitchController
from geometry_msgs.msg import PoseStamped, TwistStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Int32, Float32, String
from std_srvs.srv import SetBool


##################### TASK CONSTANTS #######################

# ── Controller / frame names ──────────────────────────────────────────────────
servo_ns         = '/ur_arm_controller'
twist_controller = 'delta_twist_controller'
joint_controller = 'delta_joint_controller'
base_frame       = 'base_link'

joint_names = [
    'shoulder_pan_joint',
    'shoulder_lift_joint',
    'elbow_joint',
    'wrist_1_joint',
    'wrist_2_joint',
    'wrist_3_joint',
]

# ── Joint / Cartesian speeds ───────────────────────────────────────────────────
cap_joint_rps = 0.50

joint_speed          = 0.05   # rad/s for unfold and recovery pulses
cartesian_speed      = 0.13   # m/s hard ceiling for normal travel
cartesian_slow_speed = 0.06   # m/s for container approach
cartesian_pick_speed = 0.025  # m/s for final descent / drop

# ── Position tolerances ────────────────────────────────────────────────────────
position_tolerance = 0.035   # m – normal travel (3.5 cm)
pick_tolerance     = 0.010   # m – pickup (1 cm)
PICK_Z_TOL         = 0.010   # m – vertical pickup tolerance

# ── Magnet / force ─────────────────────────────────────────────────────────────
MAGNET_HOLD_FORCE_N = 1.47   # N – ore mass ≈ 0.15 kg

# ── Control loop ──────────────────────────────────────────────────────────────
control_period       = 0.05   # s → 20 Hz
status_stale_timeout = 0.25   # s

# ── Unfolding ─────────────────────────────────────────────────────────────────
unfold_target      = [0.00, -1.20, -1.60, -1.90, 1.5708, 1.5708]
unfold_tolerance   = 0.035   # rad
unfold_stable_time = 0.50    # s

# ── Singularity recovery ──────────────────────────────────────────────────────
recovery_candidates = [
    (2, +1.0), (2, -1.0),
    (3, +1.0), (3, -1.0),
    (1, +1.0), (1, -1.0),
    (4, +1.0), (4, -1.0),
    (0, +1.0), (0, -1.0),
    (5, +1.0), (5, -1.0),
]
recovery_pulse_time  = 0.30  # s
recovery_settle_time = 0.10  # s

elbow_soft_min = math.radians(-145.0)
elbow_soft_max = math.radians( 145.0)
soft_limits = [
    (math.radians(-350.0), math.radians(350.0)),
    (math.radians(-350.0), math.radians(350.0)),
    (elbow_soft_min,        elbow_soft_max),
    (math.radians(-350.0), math.radians(350.0)),
    (math.radians(-350.0), math.radians(350.0)),
    (math.radians(-350.0), math.radians(350.0)),
]

# ── Pick / carry geometry ─────────────────────────────────────────────────────
# PICK_DESCENT_OFFSET: negative = below ore top-face Z.
# Presses the magnet disc fully onto the ore face.
PICK_DESCENT_OFFSET = -0.012  # m
CARRY_HEIGHT_Z      =  0.42   # m – safe travel height in base_link

# ── Drop geometry ─────────────────────────────────────────────────────────────
# Measured container top-face z = 0.1967 m.
CONTAINER_DROP_Z = 0.1967    # m

MAGNET_SETTLE_S  = 0.8       # s – wait after magnet on/off before moving

# ── Ore totals and layout ─────────────────────────────────────────────────────
TOTAL_ORES       = 4
ORE_SLOT_SPACING = 0.1       # m – spacing between same-container slots

# ── Container positions in base_link ─────────────────────────────────────────
#   Container 3 – vanadinite : (-0.7430,  0.5280, 0.1967)
#   Container 4 – malachite  : (-0.4097,  0.5280, 0.1967)
#   Container 5 – azurite    : (-0.0763,  0.5280, 0.1967)
CONTAINER_XY = {
    'vanadinite_ore': (-0.7430, 0.5280),
    'malachite_ore':  (-0.4097, 0.5280),
    'azurite_ore':    (-0.0763, 0.5280),
}


##################### NODE CLASS #######################

class Task2AManipulation(Node):
    """
    Purpose:
        Manage the UR7e robotic arm for eYRC StrataCobot Task 2A.

    Description:
        Processes detected ore information and executes the existing
        pickup, transport, drop, and recovery state machine.
        Each ore is picked from the conveyor with the electromagnet
        and deposited in the matching cargo-rover container.

    Attributes:
        state (str):
            Current top-level state-machine state.
        current_ore (dict | None):
            Ore entry being processed, or None when idle.
        pick_state (str | None):
            Active pick sub-state (HOVER_PICK / MAGNET_ON /
            DESCEND / LIFT), or None.
        drop_state (str | None):
            Active drop sub-state (HOVER_DROP / DESCEND_DROP /
            MAGNET_OFF / RETREAT), or None.
        _ores_picked (int):
            Running count of successfully lifted ores.
        _ores_deposited (int):
            Running count of completed drop sequences.
        _recovery_count (int):
            Total singularity-recovery attempts in this run.
        _in_recovery (bool):
            True while a recovery attempt is in progress,
            preventing double-counting.
        _op_start_t (float | None):
            Timestamp (seconds) when the current ore operation began.
        _pick_start_t (float | None):
            Timestamp when the current pick sub-sequence began.
        _drop_start_t (float | None):
            Timestamp when the current drop sub-sequence began.
        _prev_state (str | None):
            Previous top-level state; used to log transitions once.
        _stale_logged (bool):
            True while a stale-status warning is active, preventing
            repeat messages until the status becomes fresh again.

    Methods:
        control_loop:   Periodic 20 Hz state-machine dispatcher.
        _s_unfold:      Drive joints to safe home pose.
        _s_switch_to_cartesian: Activate twist controller.
        _s_idle:        Select the next ore and begin PICK.
        _s_pick:        Pick sub-state machine.
        _s_drop:        Drop sub-state machine.
        recovery_step:  Singularity recovery sub-state machine.
        _s_wait_safe:   Hold until arm status clears.
        _s_finished:    Log run completion.
    """

    def __init__(self) -> None:
        """
        Purpose:
            Initialise the Task2AManipulation node, create all
            ROS 2 publishers, subscribers, service clients, and the
            20 Hz control timer.

        Args:
            None

        Returns:
            None

        Notes:
            All runtime counters and timestamps start at zero / None
            and reset if the node process is restarted.
            Sets use_sim_time=True so the node clock follows the
            simulation.
        """
        super().__init__(
            'task2a_manipulation',
            parameter_overrides=[
                Parameter('use_sim_time', Parameter.Type.BOOL, True)
            ],
        )
        self.active_controller = joint_controller  # sim always boots with joint active

        # ── Publishers ────────────────────────────────────────────────
        self.twist_pub  = self.create_publisher(TwistStamped, '/delta_twist_cmds', 10)
        self.joint_pub  = self.create_publisher(JointJog,     '/delta_joint_cmds', 10)
        self.picked_pub = self.create_publisher(String,       '/picked_ores',      10)

        # ── Subscriptions ─────────────────────────────────────────────
        self.create_subscription(PoseStamped, '/tcp_pose_raw',   self.tcpposecb,    20)
        self.create_subscription(JointState,  '/joint_states',   self.jointstatecb, 50)
        self.create_subscription(Int32,       '/arm_status',     self.armstatuscb,  20)
        self.create_subscription(
            Float32,
            '/ur7e/end_effector/force_magnitude',
            self.forcecb,
            20,
        )

        latch_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, '/detected_ores', self.orelistcb, latch_qos)

        # ── Service clients ───────────────────────────────────────────
        self.switch_cli = self.create_client(
            SwitchController, f'{servo_ns}/switch_controller'
        )
        self.magnet_cli = self.create_client(SetBool, '/magnet')

        # ── Sensor state ──────────────────────────────────────────────
        self.tcp_pose      = None
        self.joint_angles  = None
        self.arm_status    = None
        self.last_status_t = None
        self.force_mag     = 0.0

        # ── Controller switching ──────────────────────────────────────
        self.active_controller = None
        self.switch_future     = None

        # ── Ore queue ─────────────────────────────────────────────────
        self.ore_queue:         list = []
        self.processed_frames:  set  = set()
        self.all_detected:      bool = False

        # ── Current ore being processed ───────────────────────────────
        self.current_ore = None

        # ── Pick / drop sub-state ─────────────────────────────────────
        self.pick_state          = None
        self.drop_state          = None
        self.drop_waypoints      = []
        self.drop_waypoint_index = 0

        # Target tolerance for current move_toward call
        self.target_tol = position_tolerance

        # ── Magnet ────────────────────────────────────────────────────
        self.magnet_future       = None
        self.magnet_settle_start = None

        # ── Top-level state machine ────────────────────────────────────
        self.state = 'UNFOLD'

        # ── Singularity-recovery internals ────────────────────────────
        self.recovery_candidate_index = 0
        self.recovery_phase           = None
        self.recovery_phase_start     = None
        self.recovery_joint_index     = None
        self.recovery_direction       = None
        self.slow_mode_until          = 0.0

        # ── Misc ──────────────────────────────────────────────────────
        self.unfold_stable_start = None
        self.last_dist_log       = 0.0
        self.finished_logged     = False

        # ── Resume checkpoint ─────────────────────────────────────────
        self.resume_state      = None
        self.resume_pick_state = None
        self.resume_drop_state = None

        # ── Feature 1: State transition tracker ───────────────────────
        # Stores the previous top-level state so transitions are logged
        # exactly once per change, not on every timer iteration.
        self._prev_state: str | None = None

        # ── Feature 2: Ore progress counters ──────────────────────────
        # Incremented only at verified completion points.
        self._ores_picked:    int = 0
        self._ores_deposited: int = 0

        # Guard flags preventing double-counting after recovery.
        self._pick_counted:    bool = False
        self._deposit_counted: bool = False

        # ── Feature 3: Singularity recovery attempt counter ───────────
        # _in_recovery prevents incrementing on every timer tick while
        # already inside the same recovery attempt.
        self._recovery_count: int  = 0
        self._in_recovery:    bool = False

        # ── Feature 4: Operation duration tracking ────────────────────
        # All timestamps are in seconds (float).
        self._op_start_t:   float | None = None  # start of full ore operation
        self._pick_start_t: float | None = None  # start of pick sub-sequence
        self._drop_start_t: float | None = None  # start of drop sub-sequence

        # ── Stale-status dedup (Feature 3 / logging standard) ─────────
        # Prevents repeating the stale-status warning every 20 Hz tick.
        self._stale_logged: bool = False

        # ── Control timer ─────────────────────────────────────────────
        self.create_timer(control_period, self.control_loop)

        self._log_info('Task 2A manipulation node started.')
        self._log_transition('UNFOLD')   # log initial state

    # ──────────────────────────────────────────────────────────────────
    # Logging helpers  (Feature 1 / Logging Standards)
    # ──────────────────────────────────────────────────────────────────

    _PREFIX = '[eYRC-1619]'

    def _log_info(self, msg: str) -> None:
        """
        Purpose:
            Emit a team-prefixed INFO-level log message.

        Args:
            msg (str): The message body.

        Returns:
            None
        """
        self.get_logger().info(f'{self._PREFIX} [INFO] {msg}')

    def _log_warn(self, msg: str) -> None:
        """
        Purpose:
            Emit a team-prefixed WARNING-level log message.

        Args:
            msg (str): The message body.

        Returns:
            None
        """
        self.get_logger().warn(f'{self._PREFIX} [WARNING] {msg}')

    def _log_error(self, msg: str) -> None:
        """
        Purpose:
            Emit a team-prefixed ERROR-level log message.

        Args:
            msg (str): The message body.

        Returns:
            None
        """
        self.get_logger().error(f'{self._PREFIX} [ERROR] {msg}')

    def _log_success(self, msg: str) -> None:
        """
        Purpose:
            Emit a team-prefixed SUCCESS-level log message using INFO
            severity so it appears in the standard ROS 2 log stream.

        Args:
            msg (str): The message body.

        Returns:
            None
        """
        self.get_logger().info(f'{self._PREFIX} [SUCCESS] {msg}')

    def _log_recovery(self, msg: str) -> None:
        """
        Purpose:
            Emit a team-prefixed RECOVERY-level log message using WARN
            severity to highlight singularity events.

        Args:
            msg (str): The message body.

        Returns:
            None
        """
        self.get_logger().warn(f'{self._PREFIX} [RECOVERY] {msg}')

    # ──────────────────────────────────────────────────────────────────
    # Feature 1: State transition tracker
    # ──────────────────────────────────────────────────────────────────

    def _log_transition(self, new_state: str) -> None:
        """
        Purpose:
            Log a top-level state transition exactly once per change.
            Does nothing if the state has not changed since the last
            call.

        Args:
            new_state (str): The state the machine is entering.

        Returns:
            None

        Notes:
            Called from every point where self.state is assigned a new
            value, ensuring the log appears at the moment of the
            transition rather than on every timer tick.
        """
        if new_state == self._prev_state:
            return
        if self._prev_state is None:
            self._log_info(f'Initial state: {new_state}')
        else:
            self._log_info(
                f'State transition: {self._prev_state} -> {new_state}'
            )
        self._prev_state = new_state

    def _set_state(self, new_state: str) -> None:
        """
        Purpose:
            Assign a new top-level state and log the transition.

        Args:
            new_state (str): Target state name.

        Returns:
            None

        Notes:
            Use this wrapper instead of assigning self.state directly
            so transitions are always captured by _log_transition.
        """
        self.state = new_state
        self._log_transition(new_state)

    # ──────────────────────────────────────────────────────────────────
    # Sensor callbacks
    # ──────────────────────────────────────────────────────────────────

    def tcpposecb(self, msg: PoseStamped) -> None:
        """
        Purpose:
            Store the latest TCP pose from the servo driver.

        Args:
            msg (PoseStamped): TCP pose in base_link.

        Returns:
            None
        """
        self.tcp_pose = msg.pose

    def jointstatecb(self, msg: JointState) -> None:
        """
        Purpose:
            Extract and store the current joint angles for the six
            UR7e joints in the order defined by joint_names.

        Args:
            msg (JointState): Full robot joint-state message.

        Returns:
            None

        Notes:
            Sets self.joint_angles to None if any expected joint is
            missing from the message.
        """
        try:
            idx = {n: i for i, n in enumerate(msg.name)}
            self.joint_angles = [msg.position[idx[j]] for j in joint_names]
        except (KeyError, IndexError):
            self.joint_angles = None

    def armstatuscb(self, msg: Int32) -> None:
        """
        Purpose:
            React to arm-status changes published by the servo driver.
            Triggers singularity recovery on status 11 and logs
            critical / fault codes.

        Args:
            msg (Int32): Arm status code.
                0        – healthy
                11       – singularity warning
                20–23    – critical fault
                90–93    – driver fault

        Returns:
            None

        Notes:
            Only logs the status when it changes value; avoids
            flooding the log with repeated identical codes.
            Singularity recovery is triggered only when the arm is
            in PICK, DROP, or SWITCH_TO_CARTESIAN.
        """
        old = self.arm_status
        self.arm_status    = msg.data
        self.last_status_t = self.now()
        if old == self.arm_status:
            return
        if self.arm_status == 0:
            self._log_info('Arm: healthy (0)')
        elif self.arm_status == 11:
            self._log_warn('Arm: singularity warning (11)')
            if self.state in ('PICK', 'DROP', 'SWITCH_TO_CARTESIAN'):
                self.begin_singularity_recovery()
        elif self.arm_status in (20, 21, 22, 23):
            self._log_error(f'Arm: CRITICAL ({self.arm_status})')
        elif self.arm_status in (90, 91, 92, 93):
            self._log_error(f'Arm: FAULT ({self.arm_status})')

    def forcecb(self, msg: Float32) -> None:
        """
        Purpose:
            Store the latest end-effector force magnitude.

        Args:
            msg (Float32): Force magnitude in Newtons.

        Returns:
            None
        """
        self.force_mag = float(msg.data)

    def orelistcb(self, msg: String) -> None:
        """
        Purpose:
            Parse the JSON ore list from the perception node.
            Add any new, unprocessed ores to the queue.
            Set all_detected once TOTAL_ORES are confirmed.

        Args:
            msg (String): JSON-encoded list of ore dicts, each with
                keys: frame, type, x, y, z.

        Returns:
            None

        Notes:
            Ignores ores already in the queue or processed_frames set.
            Does not change state; the IDLE handler reads the queue.
        """
        try:
            ores = json.loads(msg.data)
        except json.JSONDecodeError:
            return

        changed = False
        for ore in ores:
            frame = ore.get('frame', '')
            if not frame:
                continue
            if frame in self.processed_frames:
                continue
            if any(o['frame'] == frame for o in self.ore_queue):
                continue
            if not all(k in ore for k in ('type', 'x', 'y', 'z')):
                continue
            self.ore_queue.append(ore)
            self._log_info(
                f'Queued: {frame}  '
                f'({ore["x"]:.3f}, {ore["y"]:.3f}, {ore["z"]:.3f})'
            )
            changed = True

        if changed:
            total_known = len(self.ore_queue) + len(self.processed_frames)
            self._log_info(
                f'Ore queue: {len(self.ore_queue)} pending, '
                f'{len(self.processed_frames)} done, '
                f'{total_known}/{TOTAL_ORES} total known.'
            )

        if not self.all_detected:
            total_known = len(self.ore_queue) + len(self.processed_frames)
            if total_known >= TOTAL_ORES:
                self.all_detected = True
                self._log_info(
                    f'All {TOTAL_ORES} ores confirmed. '
                    'Arm will start picking.'
                )

    # ──────────────────────────────────────────────────────────────────
    # Utility
    # ──────────────────────────────────────────────────────────────────

    def now(self) -> float:
        """
        Purpose:
            Return the current node time in seconds.

        Args:
            None

        Returns:
            float: Current time in seconds from the node clock.
        """
        return self.get_clock().now().nanoseconds / 1e9

    def tcp_pos(self) -> tuple:
        """
        Purpose:
            Return the current TCP position as (x, y, z).

        Args:
            None

        Returns:
            tuple: (x, y, z) floats if tcp_pose is available,
                   else (None, None, None).
        """
        if self.tcp_pose is None:
            return None, None, None
        return (
            self.tcp_pose.position.x,
            self.tcp_pose.position.y,
            self.tcp_pose.position.z,
        )

    # ──────────────────────────────────────────────────────────────────
    # Publisher helpers
    # ──────────────────────────────────────────────────────────────────

    def publish_zero_twist(self) -> None:
        """
        Purpose:
            Publish a zero TwistStamped to stop Cartesian motion.
            Only sends if the twist controller is currently active.

        Args:
            None

        Returns:
            None
        """
        if self.active_controller != twist_controller:
            return
        msg = TwistStamped()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = base_frame
        self.twist_pub.publish(msg)

    def publish_zero_joint(self) -> None:
        """
        Purpose:
            Publish zero joint velocities to stop joint motion.
            Only sends if the joint controller is currently active.

        Args:
            None

        Returns:
            None
        """
        if self.active_controller != joint_controller:
            return
        msg = JointJog()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = base_frame
        msg.joint_names     = list(joint_names)
        msg.velocities      = [0.0] * 6
        msg.displacements   = []
        self.joint_pub.publish(msg)

    def publish_joint_velocity(self, velocities: list) -> None:
        """
        Purpose:
            Publish a joint-velocity command, clamped to
            ±cap_joint_rps for all joints.

        Args:
            velocities (list): Six joint velocities in rad/s.

        Returns:
            None
        """
        msg = JointJog()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = base_frame
        msg.joint_names     = list(joint_names)
        msg.velocities = [
            max(-cap_joint_rps, min(cap_joint_rps, float(v)))
            for v in velocities
        ]
        msg.displacements = []
        self.joint_pub.publish(msg)

    def publish_unfold_velocity(self) -> None:
        """
        Purpose:
            Drive all joints toward unfold_target at joint_speed.

        Args:
            None

        Returns:
            None

        Notes:
            Requires self.joint_angles to be populated.
        """
        if self.joint_angles is None:
            return
        velocities = [
            max(-joint_speed, min(joint_speed, 1.5 * (t - c)))
            for c, t in zip(self.joint_angles, unfold_target)
        ]
        self.publish_joint_velocity(velocities)

    # ──────────────────────────────────────────────────────────────────
    # Controller switching
    # ──────────────────────────────────────────────────────────────────

    def _do_switch(self, which: str):
        """
        Purpose:
            Issue an async SwitchController service call.

        Args:
            which (str): 'twist' or 'joint' – the controller to
                activate. The other is deactivated.

        Returns:
            Future | None: Async future, or None if the service is
                not ready.
        """
        if which == 'twist':
            act, deact = twist_controller, joint_controller
        else:
            act, deact = joint_controller, twist_controller
        if not self.switch_cli.service_is_ready():
            return None
        req = SwitchController.Request()
        req.activate_controllers   = [act]
        req.deactivate_controllers = [deact]
        req.strictness = SwitchController.Request.STRICT
        return self.switch_cli.call_async(req)

    def ensure_controller(self, wanted: str) -> bool:
        """
        Purpose:
            Make sure the requested controller is active, issuing a
            switch if needed and polling the future on subsequent
            calls.

        Args:
            wanted (str): 'twist' or 'joint'.

        Returns:
            bool: True if the requested controller is now active,
                  False while a switch is in progress or pending.

        Notes:
            Logs switch initiation, success, and failure.
            Sets self.active_controller on success.
        """
        wanted_name = twist_controller if wanted == 'twist' else joint_controller

        if self.active_controller == wanted_name:
            return True

        if self.switch_future is None:
            if not self.switch_cli.service_is_ready():
                return False
            self._log_info(f'Switching → {wanted_name}')
            self.switch_future = self._do_switch(wanted)
            return False
        if not self.switch_future.done():
            return False
        try:
            res = self.switch_future.result()
        except Exception as e:
            self._log_error(f'Switch exception: {e}')
            self.switch_future = None
            return False
        self.switch_future = None
        if not res.ok:
            self._log_error(f'Switch to {wanted_name} rejected.')
            return False
        self.active_controller = wanted_name
        self._log_info(f'Active: {wanted_name}')
        return True

    # ──────────────────────────────────────────────────────────────────
    # Joint helpers
    # ──────────────────────────────────────────────────────────────────

    def joints_at_unfold_target(self) -> bool:
        """
        Purpose:
            Check whether all joints are within unfold_tolerance of
            unfold_target.

        Args:
            None

        Returns:
            bool: True if all joints are within tolerance.
        """
        if self.joint_angles is None:
            return False
        return all(
            abs(t - c) <= unfold_tolerance
            for c, t in zip(self.joint_angles, unfold_target)
        )

    @staticmethod
    def vector_scale(x: float, y: float, z: float, maximum: float) -> tuple:
        """
        Purpose:
            Scale a 3-D vector so its magnitude does not exceed
            maximum. Returns the vector unchanged if it is already
            within the limit.

        Args:
            x (float): X component.
            y (float): Y component.
            z (float): Z component.
            maximum (float): Magnitude ceiling.

        Returns:
            tuple: (x, y, z) scaled to at most maximum magnitude.
        """
        mag = math.sqrt(x*x + y*y + z*z)
        if mag < 1e-12 or mag <= maximum:
            return x, y, z
        s = maximum / mag
        return x*s, y*s, z*s

    def candidate_allowed(self, ji: int, direction: float) -> bool:
        """
        Purpose:
            Check whether nudging joint ji by a small step in the
            given direction stays within its soft limits.

        Args:
            ji (int): Joint index (0–5).
            direction (float): +1.0 or -1.0.

        Returns:
            bool: True if the nudge is within soft limits.
        """
        if self.joint_angles is None:
            return False
        cur    = self.joint_angles[ji]
        lo, hi = soft_limits[ji]
        return lo < (cur + direction * 0.05) < hi

    # ──────────────────────────────────────────────────────────────────
    # Singularity recovery (Feature 3 integrated)
    # ──────────────────────────────────────────────────────────────────

    def begin_singularity_recovery(self) -> None:
        """
        Purpose:
            Enter SINGULARITY_RECOVERY state and start the recovery
            sub-state machine. Increments the attempt counter exactly
            once per new recovery episode.

        Args:
            None

        Returns:
            None

        Notes:
            Guards against re-entry: does nothing if already in
            SINGULARITY_RECOVERY.
            Saves a resume checkpoint so work can continue after
            recovery.
        """
        if self.state == 'SINGULARITY_RECOVERY':
            return
        self.publish_zero_twist()
        self._save_resume_checkpoint()

        # Feature 3: count each new recovery attempt exactly once
        if not self._in_recovery:
            self._recovery_count += 1
            self._in_recovery = True
            reason = (
                f'arm_status={self.arm_status}, '
                f'state={self.state}'
            )
            self._log_recovery(
                f'Recovery attempt #{self._recovery_count} starting. '
                f'Reason: {reason}'
            )

        self.state                    = 'SINGULARITY_RECOVERY'
        self._prev_state              = 'SINGULARITY_RECOVERY'  # skip dup log
        self.recovery_candidate_index = 0
        self.recovery_phase           = 'SWITCH_TO_JOINT'
        self.recovery_phase_start     = self.now()
        self.recovery_joint_index     = None
        self.recovery_direction       = None

    def choose_next_recovery_candidate(self) -> bool:
        """
        Purpose:
            Select the next joint candidate from recovery_candidates
            that satisfies soft-limit constraints.

        Args:
            None

        Returns:
            bool: True if a valid candidate was found and stored in
                  self.recovery_joint_index / self.recovery_direction.
                  False if all candidates are exhausted.
        """
        while self.recovery_candidate_index < len(recovery_candidates):
            ji, d = recovery_candidates[self.recovery_candidate_index]
            self.recovery_candidate_index += 1
            if self.candidate_allowed(ji, d):
                self.recovery_joint_index = ji
                self.recovery_direction   = d
                return True
        return False

    def _resume_after_recovery(self) -> None:
        """
        Purpose:
            Restore operation state after successful singularity
            recovery and transition back to UNFOLD.

        Args:
            None

        Returns:
            None

        Notes:
            Feature 3: logs whether recovery succeeded.
            Clears _in_recovery so the next singularity event gets
            its own counter increment.
            If recovery was in DROP, restarts from HOVER_DROP (safer
            than resuming mid-descend).
            If recovery was in PICK, restarts from HOVER_PICK.
        """
        # Feature 3: log recovery success
        self._log_success(
            f'Recovery attempt #{self._recovery_count} succeeded.'
        )
        self._in_recovery = False

        self.slow_mode_until = self.now() + 1.5

        self.recovery_phase       = None
        self.recovery_phase_start = None
        self.active_controller    = None
        self.switch_future        = None
        self.unfold_stable_start  = None

        if self.resume_state == 'DROP':
            self.drop_state          = 'HOVER_DROP'
            self.pick_state          = None
            self.drop_waypoints      = []
            self.drop_waypoint_index = 0
            self._log_info(
                f'Recovery: will resume DROP for '
                f'{self.current_ore["frame"] if self.current_ore else "?"} '
                f'after UNFOLD.'
            )
        elif self.resume_state == 'PICK':
            self.pick_state = 'HOVER_PICK'
            self.drop_state = None
            self._log_info(
                f'Recovery: will resume PICK for '
                f'{self.current_ore["frame"] if self.current_ore else "?"} '
                f'after UNFOLD.'
            )
        else:
            self._log_info(
                'Recovery: no active ore, resuming IDLE after UNFOLD.'
            )

        self._set_state('UNFOLD')
        self._log_info('Singularity cleared → UNFOLD → resume job.')

    def _save_resume_checkpoint(self) -> None:
        """
        Purpose:
            Snapshot the current work state so singularity recovery
            can resume at the correct point.

        Args:
            None

        Returns:
            None

        Notes:
            Clears checkpoint fields when no ore is active.
        """
        if self.current_ore is None:
            self.resume_state      = None
            self.resume_pick_state = None
            self.resume_drop_state = None
            return
        self.resume_state      = 'DROP' if self.drop_state else 'PICK'
        self.resume_pick_state = self.pick_state
        self.resume_drop_state = self.drop_state
        self._log_info(
            f'Checkpoint saved: ore={self.current_ore["frame"]} '
            f'pick={self.resume_pick_state} drop={self.resume_drop_state}'
        )

    def recovery_step(self) -> None:
        """
        Purpose:
            Execute one iteration of the singularity-recovery
            sub-state machine.

        Args:
            None

        Returns:
            None

        Notes:
            States: SWITCH_TO_JOINT → SELECT_CANDIDATE → PULSE →
                    SETTLE → SWITCH_BACK_TO_TWIST.
            Preserves original candidate order, pulse durations,
            settle timing, and resume behaviour.
            On candidate exhaustion, transitions to
            WAIT_FOR_SAFE_STATUS and logs a Feature 3 failure message.
        """
        if self.arm_status in (20, 21, 22, 23, 90, 91, 92, 93):
            self.publish_zero_joint()
            self.publish_zero_twist()
            return

        p = self.recovery_phase

        if p == 'SWITCH_TO_JOINT':
            self.publish_zero_twist()
            if not self.ensure_controller('joint'):
                return
            self.recovery_phase       = 'SELECT_CANDIDATE'
            self.recovery_phase_start = self.now()
            return

        if p == 'SELECT_CANDIDATE':
            if self.arm_status == 0:
                self.recovery_phase       = 'SWITCH_BACK_TO_TWIST'
                self.recovery_phase_start = self.now()
                return
            if not self.choose_next_recovery_candidate():
                # Feature 3: log recovery failure
                self._log_error(
                    f'Recovery attempt #{self._recovery_count} failed: '
                    'singularity search exhausted.'
                )
                self._in_recovery = False
                self.publish_zero_joint()
                self._set_state('WAIT_FOR_SAFE_STATUS')
                return
            self.recovery_phase       = 'PULSE'
            self.recovery_phase_start = self.now()
            return

        if p == 'PULSE':
            if self.arm_status == 0:
                self.publish_zero_joint()
                self.recovery_phase       = 'SWITCH_BACK_TO_TWIST'
                self.recovery_phase_start = self.now()
                return
            if self.now() - self.recovery_phase_start < recovery_pulse_time:
                v = [0.0] * 6
                v[self.recovery_joint_index] = (
                    self.recovery_direction * joint_speed
                )
                self.publish_joint_velocity(v)
                return
            self.publish_zero_joint()
            self.recovery_phase       = 'SETTLE'
            self.recovery_phase_start = self.now()
            return

        if p == 'SETTLE':
            self.publish_zero_joint()
            if self.arm_status == 0:
                self.recovery_phase       = 'SWITCH_BACK_TO_TWIST'
                self.recovery_phase_start = self.now()
                return
            if self.now() - self.recovery_phase_start >= recovery_settle_time:
                self.recovery_phase       = 'SELECT_CANDIDATE'
                self.recovery_phase_start = self.now()
            return

        if p == 'SWITCH_BACK_TO_TWIST':
            self.publish_zero_joint()
            if not self.ensure_controller('twist'):
                return
            self._resume_after_recovery()
            return

    # ──────────────────────────────────────────────────────────────────
    # Cartesian move helper
    # ──────────────────────────────────────────────────────────────────

    def move_toward(
        self,
        tx: float,
        ty: float,
        tz: float,
        speed: float | None = None,
    ) -> bool:
        """
        Purpose:
            Publish a proportional Cartesian velocity command toward
            (tx, ty, tz) and return True when the target is reached.

        Args:
            tx (float): Target X in base_link (metres).
            ty (float): Target Y in base_link (metres).
            tz (float): Target Z in base_link (metres).
            speed (float | None): Speed ceiling in m/s. Defaults to
                cartesian_speed if None.

        Returns:
            bool: True when the TCP is within self.target_tol of the
                  target. False while still moving.

        Notes:
            Applies slow_mode_until to cap speed after recovery.
            Proportional slow-down starts at 6 cm from the target.
            Distance is logged at most once per second to avoid
            flooding the log.
        """
        px, py, pz = self.tcp_pos()
        if px is None:
            return False

        dx = tx - px
        dy = ty - py
        dz = tz - pz
        dist = math.sqrt(dx*dx + dy*dy + dz*dz)

        if dist <= self.target_tol:
            self.publish_zero_twist()
            return True

        if speed is None:
            speed = cartesian_speed
        if self.now() < self.slow_mode_until:
            speed = min(speed, cartesian_slow_speed)

        speed = min(speed, 0.13)   # hard ceiling 13 cm/s

        kp = 0.35
        vx, vy, vz = kp*dx, kp*dy, kp*dz

        slow_r = 0.06
        if dist < slow_r:
            s = max(0.50, dist / slow_r)
            vx *= s
            vy *= s
            vz *= s

        vx, vy, vz = self.vector_scale(vx, vy, vz, speed)

        msg = TwistStamped()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = base_frame
        msg.twist.linear.x  = vx
        msg.twist.linear.y  = vy
        msg.twist.linear.z  = vz
        self.twist_pub.publish(msg)

        now = self.now()
        if now - self.last_dist_log >= 1.0:
            self.last_dist_log = now
            self._log_info(
                f'→ ({tx:.3f},{ty:.3f},{tz:.3f}) '
                f'dist={dist:.4f} m  '
                f'TCP=({px:.3f},{py:.3f},{pz:.3f})'
            )
        return False

    # ──────────────────────────────────────────────────────────────────
    # Magnet helpers
    # ──────────────────────────────────────────────────────────────────

    def call_magnet(self, on: bool) -> None:
        """
        Purpose:
            Issue an async request to the /magnet service to switch
            the electromagnet on or off. Starts the settle timer.

        Args:
            on (bool): True to energise the magnet, False to release.

        Returns:
            None

        Notes:
            Logs a warning if the service is not ready.
            Use magnet_settled() to check when the settle period
            has elapsed.
        """
        if not self.magnet_cli.service_is_ready():
            self._log_warn('/magnet not ready')
            return
        req      = SetBool.Request()
        req.data = on
        self.magnet_future       = self.magnet_cli.call_async(req)
        self.magnet_settle_start = self.now()
        self._log_info(f'Magnet → {"ON" if on else "OFF"}')

    def magnet_settled(self) -> bool:
        """
        Purpose:
            Return True once MAGNET_SETTLE_S seconds have elapsed
            since the last magnet command.

        Args:
            None

        Returns:
            bool: True if the settle period is complete or no command
                  has been issued yet.
        """
        if self.magnet_settle_start is None:
            return True
        return self.now() - self.magnet_settle_start >= MAGNET_SETTLE_S

    # ──────────────────────────────────────────────────────────────────
    # Main control loop (20 Hz)
    # ──────────────────────────────────────────────────────────────────

    def control_loop(self) -> None:
        """
        Purpose:
            Execute the periodic manipulation control loop.

        Args:
            None

        Returns:
            None

        Notes:
            Dispatches the active state-machine operation.
            Called periodically by the ROS 2 timer at 20 Hz
            (control_period = 0.05 s).
            Guards against missing sensor data, stale arm status,
            and critical / fault arm status codes before dispatch.
        """
        # Guard: wait for essential sensor data
        if None in (self.tcp_pose, self.joint_angles, self.arm_status):
            return

        # Guard: stale arm status
        if (
            self.last_status_t is not None
            and self.now() - self.last_status_t > status_stale_timeout
        ):
            self.publish_zero_twist()
            self.publish_zero_joint()
            # Log once; suppress until status becomes fresh again
            if not self._stale_logged:
                self._log_warn(
                    'Arm status is stale. Waiting for fresh status.'
                )
                self._stale_logged = True
            return

        # Status is fresh; reset stale flag so a future stale event is logged
        if self._stale_logged:
            self._stale_logged = False

        # Guard: critical / fault
        if self.arm_status in (20, 21, 22, 23, 90, 91, 92, 93):
            self.publish_zero_twist()
            self.publish_zero_joint()
            if self.state != 'WAIT_FOR_SAFE_STATUS':
                self._set_state('WAIT_FOR_SAFE_STATUS')
                self._log_error(
                    f'Critical status {self.arm_status}. Halted.'
                )
            return

        # Log state transition if state was changed outside _set_state
        self._log_transition(self.state)

        # Dispatch
        {
            'UNFOLD':               self._s_unfold,
            'SWITCH_TO_CARTESIAN':  self._s_switch_to_cartesian,
            'IDLE':                 self._s_idle,
            'PICK':                 self._s_pick,
            'DROP':                 self._s_drop,
            'SINGULARITY_RECOVERY': self.recovery_step,
            'WAIT_FOR_SAFE_STATUS': self._s_wait_safe,
            'FINISHED':             self._s_finished,
        }.get(self.state, lambda: None)()

    # ──────────────────────────────────────────────────────────────────
    # State handlers
    # ──────────────────────────────────────────────────────────────────

    def _s_unfold(self) -> None:
        """
        Purpose:
            Drive all joints to unfold_target using joint velocity
            control, then hold stable for unfold_stable_time before
            transitioning to SWITCH_TO_CARTESIAN.

        Args:
            None

        Returns:
            None

        Notes:
            Publishes a zero twist if the twist controller happens to
            be active (clears residual motion from recovery).
            Resets unfold_stable_start whenever the arm drifts outside
            tolerance.
        """
        if self.active_controller == twist_controller:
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
            self._log_info('Unfolding done. Stabilising…')
            return
        if now - self.unfold_stable_start < unfold_stable_time:
            return

        self.unfold_stable_start = None
        self.active_controller   = None
        self._set_state('SWITCH_TO_CARTESIAN')

    def _s_switch_to_cartesian(self) -> None:
        """
        Purpose:
            Activate the twist controller, then resume the next
            appropriate state (PICK, DROP, or IDLE).

        Args:
            None

        Returns:
            None

        Notes:
            Does not publish zero joint commands here; ensure_controller
            handles the switch without causing controller-mismatch
            warning spam.
        """
        if not self.ensure_controller('twist'):
            return
        if self.current_ore is not None:
            if self.drop_state is not None:
                self._set_state('DROP')
            else:
                self._set_state('PICK')
        else:
            self._set_state('IDLE')
        self._log_info(f'Cartesian ready. Resuming {self.state}.')

    def _s_idle(self) -> None:
        """
        Purpose:
            Wait for the ore queue to be populated, then select the
            next ore and begin the PICK sequence.

        Args:
            None

        Returns:
            None

        Notes:
            Transitions to FINISHED only after all expected ores have
            been detected and the current_ore is None (i.e. the last
            drop completed).
            Feature 4: records the operation start time for the new
            ore.
        """
        self.publish_zero_twist()

        if not self.ore_queue:
            if self.all_detected and not self.current_ore:
                self._set_state('FINISHED')
            return

        self.current_ore         = self.ore_queue.pop(0)
        self.pick_state          = 'HOVER_PICK'
        self.drop_state          = None
        self.target_tol          = position_tolerance
        self._pick_counted       = False
        self._deposit_counted    = False

        # Feature 4: record operation start timestamp
        self._op_start_t   = self.now()
        self._pick_start_t = self.now()
        self._drop_start_t = None

        self._set_state('PICK')
        self._log_info(
            f'Picking: {self.current_ore["frame"]} '
            f'@ ({self.current_ore["x"]:.3f}, '
            f'{self.current_ore["y"]:.3f}, '
            f'{self.current_ore["z"]:.3f})'
        )

    # ── PICK state machine ────────────────────────────────────────────

    def _get_drop_target(self) -> tuple:
        """
        Purpose:
            Return the (x, y, z) drop position for the current ore,
            accounting for ore type and slot spacing.

        Args:
            None

        Returns:
            tuple: (drop_x, drop_y, drop_z) in base_link metres.

        Notes:
            Vanadinite uses a fixed adjusted X to stay on its side of
            the container divider.
            Other ore types are offset along Y by ORE_SLOT_SPACING
            multiplied by (instance_number - 1).
        """
        frame = self.current_ore['frame']
        ore_type, instance_text = frame.rsplit('_', 1)
        instance_number = int(instance_text)

        base_x, base_y = CONTAINER_XY[ore_type]

        if ore_type == 'vanadinite_ore':
            base_x   = -0.620
            offset_y = 0.0
        else:
            offset_y = (instance_number - 1) * ORE_SLOT_SPACING

        return base_x, base_y + offset_y, CONTAINER_DROP_Z

    def _build_drop_waypoints(self, drop_x: float, drop_y: float) -> list:
        """
        Purpose:
            Build the list of intermediate carry-height waypoints the
            arm must pass through before descending into the container.

        Args:
            drop_x (float): Final drop X in base_link.
            drop_y (float): Final drop Y in base_link.

        Returns:
            list: List of (x, y, z) waypoint tuples at CARRY_HEIGHT_Z.

        Notes:
            Vanadinite uses an arc path to avoid obstructions.
            All other ore types travel directly to the container XY.
        """
        frame = self.current_ore['frame']

        if frame.startswith('vanadinite_ore_'):
            return [
                (-0.35, 0.15, CARRY_HEIGHT_Z),
                (-0.55, 0.35, CARRY_HEIGHT_Z),
                (drop_x, drop_y, CARRY_HEIGHT_Z),
            ]

        return [(drop_x, drop_y, CARRY_HEIGHT_Z)]

    def _s_pick(self) -> None:
        """
        Purpose:
            Execute the pick sub-state machine:
            HOVER_PICK → MAGNET_ON → DESCEND → LIFT.

        Args:
            None

        Returns:
            None

        Notes:
            Feature 2: increments _ores_picked and logs pickup
                progress only after the LIFT completes (verified
                pickup).
            Feature 4: logs pickup duration at LIFT completion.
            Feature 5: logs [SUCCESS] Pickup completed only after
                the full lift sequence finishes.
            Guards against double-counting after recovery using
            _pick_counted.
        """
        if not self.ensure_controller('twist'):
            self.publish_zero_twist()
            return
        if self.arm_status in (10, 12, 13, 14):
            self.publish_zero_twist()
            return

        ore = self.current_ore
        ox, oy, oz = ore['x'], ore['y'], ore['z']

        # ── HOVER_PICK ─────────────────────────────────────────────────
        if self.pick_state == 'HOVER_PICK':
            hover_z = oz + 0.12
            self.target_tol = position_tolerance

            if self.move_toward(ox, oy, hover_z):
                self.call_magnet(True)
                self.pick_state = 'MAGNET_ON'
                self._save_resume_checkpoint()
                self._log_info(
                    'Hover reached. Magnet ON before descent.'
                )
            return

        # ── MAGNET_ON ──────────────────────────────────────────────────
        if self.pick_state == 'MAGNET_ON':
            self.publish_zero_twist()

            if self.magnet_future is not None:
                if not self.magnet_future.done():
                    return
                try:
                    result = self.magnet_future.result()
                    if not result.success:
                        self._log_error(
                            'Magnet activation failed. Pickup halted.'
                        )
                        self.magnet_future = None
                        return
                except Exception as e:
                    self._log_error(f'Magnet service error: {e}')
                    self.magnet_future = None
                    return
                self.magnet_future = None

            if not self.magnet_settled():
                return

            self.pick_state = 'DESCEND'
            self._save_resume_checkpoint()
            self._log_info('Magnet activated. Descending toward ore.')
            return

        # ── DESCEND ────────────────────────────────────────────────────
        if self.pick_state == 'DESCEND':
            pick_z = oz + PICK_DESCENT_OFFSET
            self.target_tol = pick_tolerance

            _, _, pz = self.tcp_pos()
            if pz is None:
                return

            if self.force_mag >= MAGNET_HOLD_FORCE_N:
                self.publish_zero_twist()
                self._log_info(
                    f'Ore attraction confirmed: {self.force_mag:.3f} N. '
                    'Proceeding to lift.'
                )
                self.pick_state = 'LIFT'
                self._save_resume_checkpoint()
                return

            z_error = abs(pz - pick_z)
            if z_error <= PICK_Z_TOL:
                self.publish_zero_twist()
                self._log_warn(
                    f'Pickup height reached, but force is only '
                    f'{self.force_mag:.3f} N '
                    f'(need >= {MAGNET_HOLD_FORCE_N:.2f} N). '
                    'Waiting for attraction.'
                )
                return

            self.move_toward(ox, oy, pick_z, speed=cartesian_pick_speed)
            return

        # ── LIFT ───────────────────────────────────────────────────────
        if self.pick_state == 'LIFT':
            self.target_tol = position_tolerance
            px, py, _ = self.tcp_pos()
            if px is None:
                return
            if self.move_toward(px, py, CARRY_HEIGHT_Z):
                # Notify perception node
                m      = String()
                m.data = ore['frame']
                self.picked_pub.publish(m)
                self.processed_frames.add(ore['frame'])

                # Feature 2: count pickup progress (guard against double-count)
                if not self._pick_counted:
                    self._ores_picked += 1
                    self._pick_counted = True
                    self._log_info(
                        f'Pickup progress: '
                        f'{self._ores_picked}/{TOTAL_ORES}'
                    )

                # Feature 4: log pickup duration
                if self._pick_start_t is not None:
                    pick_dur = self.now() - self._pick_start_t
                    self._log_info(
                        f'Pickup duration: {pick_dur:.2f} seconds'
                    )
                    self._pick_start_t = None

                # Feature 4: record drop start time
                self._drop_start_t = self.now()

                # Feature 5: verified pickup completion message
                self._log_success(
                    f'Pickup completed: {ore["frame"]}'
                )

                self.pick_state = None
                self.drop_state = 'HOVER_DROP'
                self._save_resume_checkpoint()
                self._set_state('DROP')
                self._log_info(
                    f'Lifted. Moving to {ore["type"]} container.'
                )
            return

    # ── DROP state machine ────────────────────────────────────────────

    def _s_drop(self) -> None:
        """
        Purpose:
            Execute the drop sub-state machine:
            HOVER_DROP → DESCEND_DROP → MAGNET_OFF → RETREAT.

        Args:
            None

        Returns:
            None

        Notes:
            Feature 2: increments _ores_deposited and logs deposit
                progress only after RETREAT completes (full drop
                sequence done).
            Feature 4: logs drop duration and total ore-operation
                duration after RETREAT completes.
            Feature 5: logs [SUCCESS] Drop sequence completed only
                after the retreat finishes.
            Skipped / failed drops do not increment the deposit
            counter.
            Guards against double-counting after recovery using
            _deposit_counted.
        """
        drop_x, drop_y, drop_z = self._get_drop_target()

        if not self.ensure_controller('twist'):
            self.publish_zero_twist()
            return
        if self.arm_status in (10, 12, 13, 14):
            self.publish_zero_twist()
            return

        ore_type = self.current_ore['type']

        if ore_type not in CONTAINER_XY:
            self._log_error(
                f'No container XY defined for type: {ore_type}'
            )
            self._finish_ore(skipped=True)
            return

        # ── HOVER_DROP ─────────────────────────────────────────────────
        if self.drop_state == 'HOVER_DROP':
            if not self.drop_waypoints:
                self.drop_waypoints      = self._build_drop_waypoints(
                    drop_x, drop_y
                )
                self.drop_waypoint_index = 0

            self.target_tol = position_tolerance
            wx, wy, wz = self.drop_waypoints[self.drop_waypoint_index]

            if self.move_toward(wx, wy, wz, speed=cartesian_slow_speed):
                self.drop_waypoint_index += 1
                if self.drop_waypoint_index >= len(self.drop_waypoints):
                    self.drop_waypoints      = []
                    self.drop_waypoint_index = 0
                    self.drop_state          = 'DESCEND_DROP'
                    self._log_info(
                        f'{self.current_ore["frame"]}: '
                        'Container hover reached → descending.'
                    )
            return

        # ── DESCEND_DROP ───────────────────────────────────────────────
        if self.drop_state == 'DESCEND_DROP':
            self.target_tol = pick_tolerance
            self.move_toward(drop_x, drop_y, drop_z, speed=cartesian_pick_speed)

            _, _, pz = self.tcp_pos()
            if pz is not None and abs(pz - drop_z) <= PICK_Z_TOL:
                self.call_magnet(False)
                self.drop_state = 'MAGNET_OFF'
                self._log_info(
                    f'Inside container (TCP z={pz:.3f}) → magnet OFF.'
                )
            return

        # ── MAGNET_OFF ─────────────────────────────────────────────────
        if self.drop_state == 'MAGNET_OFF':
            self.publish_zero_twist()
            if not self.magnet_settled():
                return
            self.drop_state = 'RETREAT'
            self._log_info('Released → retreating.')
            return

        # ── RETREAT ────────────────────────────────────────────────────
        if self.drop_state == 'RETREAT':
            self.target_tol = position_tolerance
            px, py, _ = self.tcp_pos()
            if px is None:
                return

            if self.move_toward(px, py, CARRY_HEIGHT_Z):
                # Feature 2: count deposit progress (guard against double-count)
                if not self._deposit_counted:
                    self._ores_deposited += 1
                    self._deposit_counted = True
                    self._log_info(
                        f'Deposit progress: '
                        f'{self._ores_deposited}/{TOTAL_ORES}'
                    )

                # Feature 4: log drop duration and total operation duration
                if self._drop_start_t is not None:
                    drop_dur = self.now() - self._drop_start_t
                    self._log_info(
                        f'Drop duration: {drop_dur:.2f} seconds'
                    )
                    self._drop_start_t = None

                if self._op_start_t is not None:
                    total_dur = self.now() - self._op_start_t
                    self._log_info(
                        f'Total ore operation: {total_dur:.2f} seconds'
                    )
                    self._op_start_t = None

                # Feature 5: verified drop-sequence completion message
                self._log_success(
                    f'Drop sequence completed: {self.current_ore["frame"]}'
                )

                self._finish_ore()
            return

    # ──────────────────────────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────────────────────────

    def _finish_ore(self, skipped: bool = False) -> None:
        """
        Purpose:
            Reset all per-ore state after a drop sequence (or a
            skipped operation) and return to IDLE.

        Args:
            skipped (bool): True if the drop was skipped (e.g. no
                container defined). Deposit counter is NOT incremented
                for skipped operations.

        Returns:
            None

        Notes:
            Clears the resume checkpoint, per-ore counters, and
            timestamps.  Does not change _ores_picked or
            _ores_deposited (those are managed by the caller for the
            normal path, and intentionally not incremented for skips).
        """
        if skipped:
            self._log_warn(
                f'Drop skipped for {self.current_ore["frame"] if self.current_ore else "?"}'
                ' – deposit counter not incremented.'
            )

        self.current_ore          = None
        self.pick_state           = None
        self.drop_state           = None
        self.resume_state         = None
        self.resume_pick_state    = None
        self.resume_drop_state    = None
        self.target_tol           = position_tolerance
        self._pick_counted        = False
        self._deposit_counted     = False
        self._op_start_t          = None
        self._pick_start_t        = None
        self._drop_start_t        = None
        self.publish_zero_twist()
        self.active_controller    = None
        self.switch_future        = None
        self.unfold_stable_start  = None
        remaining = len(self.ore_queue)
        self._log_info(
            f'Ore done. {remaining} remaining in queue. '
            'Moving directly to next ore.'
        )
        self._set_state('IDLE')

    def _s_wait_safe(self) -> None:
        """
        Purpose:
            Hold all motion until arm_status returns to 0, then
            restart from UNFOLD.

        Args:
            None

        Returns:
            None

        Notes:
            Called when a critical or fault status is detected, or
            when singularity recovery exhausts all candidates.
        """
        self.publish_zero_twist()
        self.publish_zero_joint()
        if self.arm_status == 0:
            self._log_info('Arm safe → restarting from UNFOLD.')
            self.active_controller   = None
            self.switch_future       = None
            self.unfold_stable_start = None
            self._set_state('UNFOLD')

    def _s_finished(self) -> None:
        """
        Purpose:
            Log run completion exactly once and publish zero twist
            to hold the arm still.

        Args:
            None

        Returns:
            None
        """
        self.publish_zero_twist()
        if not self.finished_logged:
            self.finished_logged = True
            self._log_success(
                f'All {TOTAL_ORES} ores sorted. Run complete. '
                f'Picked: {self._ores_picked}/{TOTAL_ORES}, '
                f'Deposited: {self._ores_deposited}/{TOTAL_ORES}.'
            )

    # ──────────────────────────────────────────────────────────────────
    # Shutdown
    # ──────────────────────────────────────────────────────────────────

    def shutdown_commands(self) -> None:
        """
        Purpose:
            Publish zero commands to both controllers on shutdown.

        Args:
            None

        Returns:
            None
        """
        self.publish_zero_twist()
        self.publish_zero_joint()

    def destroy_node(self) -> None:
        """
        Purpose:
            Safely stop the arm before destroying the node.

        Args:
            None

        Returns:
            None
        """
        try:
            self.shutdown_commands()
        except Exception:
            pass
        super().destroy_node()


##################### MAIN #######################

def main(args=None) -> None:
    """
    Purpose:
        Entry point: initialise rclpy, spin the manipulation node,
        and clean up on exit.

    Args:
        args: Optional argument list (defaults to sys.argv).

    Returns:
        None
    """
    rclpy.init(args=sys.argv if args is None else args)
    node = Task2AManipulation()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown_commands()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
