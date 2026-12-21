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
# Filename:         task4B_manipulation.py
# Functions:
#                   main
# Nodes:            Publishing Topics  - [ /delta_twist_cmds, /delta_joint_cmds, /picked_ores, /package_taken ]
#                   Subscribing Topics - [ /tcp_pose_raw, /joint_states, /arm_status,
#                                          /ur7e/end_effector/force_magnitude, /detected_ores, /ebot_at_arm,
#                                          /ebot_path, /odom ]
#                   Service Clients    - [ /ur_arm_controller/switch_controller, /magnet, /magnet_status ]


################### IMPORT MODULES #######################

import rclpy
import sys
import math
import json

from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, DurabilityPolicy
from control_msgs.msg import JointJog
from controller_manager_msgs.srv import SwitchController
from geometry_msgs.msg import PoseStamped, TwistStamped
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import JointState
from std_msgs.msg import Int32, Float32, String
from std_srvs.srv import SetBool, Trigger


##################### TASK CONSTANTS #######################

############ Controller / frame names ############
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

############ Joint / Cartesian speeds ############
cap_joint_rps = 0.50

# Task 3 arm limits: tool 0.25 m/s, each joint 0.60 rad/s. Commands stay
# 10-15 % below them so the controller never has to scale them down.
joint_speed          = 0.08   # rad/s for recovery pulses
unfold_joint_speed   = 0.40   # rad/s for the unfold (limit 0.60)
cartesian_speed      = 0.24   # m/s hard ceiling for normal travel (limit 0.25)
cartesian_slow_speed = 0.22   # m/s for container approach
cartesian_pick_speed = 0.025  # m/s for final descent / drop

# Motion profile for move_toward(): ramp up at CARTESIAN_ACCEL, brake as
# sqrt(2 x CARTESIAN_DECEL x distance), and pass in-between waypoints without braking.
CARTESIAN_CEILING_MPS  = 0.24   # m/s - tool limit is 0.25
CARTESIAN_ACCEL        = 0.40   # m/s^2 - speed ramp-up
CARTESIAN_DECEL        = 0.30   # m/s^2 - braking into the final target; harder braking above an item
                                 #   reads on the force sensor like a touchdown
MIN_APPROACH_SPEED_MPS = 0.01   # m/s - floor so the last millimetres never stall
WAYPOINT_PASS_TOL_M    = 0.08   # m - in-between waypoints count as passed this close

# Joint-speed headroom: sideways speed v at radius r needs the base joint at v / r,
# so the command is capped to keep the base joint under BASE_JOINT_MAX_RPS, and
# eased off further whenever a measured joint speed passes JOINT_BUSY_FRACTION.
JOINT_LIMIT_RPS     = 0.60
BASE_JOINT_MAX_RPS  = 0.56
JOINT_BUSY_FRACTION = 0.85    # ease off above this share of the joint limit
JOINT_HEADROOM_MIN  = 0.60    # never ease off below this share of the commanded speed
JOINT_EASY_FRACTION = 0.80    # recover below this share; a sweep keeps the base joint at
                              # ~0.7-0.8 of its limit, so the bar must sit above that

# Tool levelling: the 81 mm magnet disc must sit parallel to the item's face, or it
# touches down on one edge and does not capture. Every move also turns the tool
# axis back to straight down; a target only counts once the tilt is under LEVEL_TOL_DEG.
LEVEL_GAIN      = 1.5    # rad/s per rad of tilt
LEVEL_MAX_RPS   = 0.30   # rad/s - tool rotation limit is 0.60
LEVEL_TOL_DEG   = 1.0    # deg

# Wrist 3 centring: the magnet disc is round, so the tool yaw is free. Turning it to
# keep wrist 3 near WRIST3_HOME stops wrist 3 winding up with the base joint.
WRIST3_HOME     = 1.5708  # rad - the unfold value
WRIST3_GAIN     = 1.0     # rad/s per rad off home
WRIST3_MAX_RPS  = 0.30    # rad/s - joint limit is 0.60

############ Position tolerances ############
position_tolerance = 0.035   # m - normal travel (3.5 cm)
pick_tolerance     = 0.010   # m - pickup (1 cm)
PICK_Z_TOL         = 0.010   # m - vertical pickup tolerance

############ Magnet / force ############
############ Control loop ############
control_period       = 0.05   # s (20 Hz)
status_stale_timeout = 0.25   # s

############ Unfolding ############
unfold_target      = [0.00, -1.20, -1.60, -1.90, 1.5708, 1.5708]
unfold_tolerance   = 0.035   # rad
unfold_stable_time = 0.50    # s

############ Singularity recovery ############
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

############ Pick / carry geometry ############
# The 81 mm magnet disc captures only when it sits fully inside the item's face
# (about 10 mm of xy error on an ore), so the TCP is aligned to PICK_XY_TOL_M first.
# The tool rides a 10 mm spring, so force at depth means pressing, not holding: the
# hold is judged by the item's weight at carry height.
PICK_XY_TOL_M       = 0.003   # m - alignment over the item before descending
PICK_DESCENT_OFFSET = -0.006  # m - press into the face (spring travel is 10 mm)
CONTACT_FORCE_N     = 1.0     # N - spring force that means the face has touched down
CONTACT_ZONE_M      = 0.015   # m - contact only counts this close above the face
CAPTURE_DWELL_S     = 0.3     # s - pause at depth so the magnet can take hold
CONTACT_FORCE_ZONE_M = 0.010  # m - force counts as contact only this close (braking reads ~1.4 N)
DESCENT_FAST_MPS    = 0.10   # m/s - hover down to the creep zone, braking into it
CREEP_SPEED_MPS     = 0.008  # m/s - the last CONTACT_ZONE_M; a hard touchdown bounces off
CARRY_HEIGHT_Z      =  0.42   # m - safe travel height in base_link

############ Drop geometry ############
# Ores are released well above the container rims (z ~ -0.03) and floors (z ~ -0.17).
CONTAINER_DROP_Z = 0.2467    # m - release height

MAGNET_SETTLE_S  = 0.4       # s - wait after magnet on/off before moving

############ Ore totals and layout ############
TOTAL_ORES       = 6
ORE_SLOT_SPACING = 0.1       # m - spacing between same-container slots

############ Container positions in base_link ############
#   Container 3 - vanadinite : (-0.7430,  0.5280, 0.1967)
#   Container 4 - malachite  : (-0.4097,  0.5280, 0.1967)
#   Container 5 - azurite    : (-0.0763,  0.5280, 0.1967)
CONTAINER_XY = {
    'vanadinite_ore': (-0.7430, 0.5280),
    'malachite_ore':  (-0.4097, 0.5280),
    'azurite_ore':    (-0.0763, 0.5280),
}

############ Ore package ############
PACKAGE_FRAME          = 'ore_package'     # package transforms are ore_package_1 and ore_package_2
# An item never moves this far between two detections, and nothing the arm can reach lies
# beyond MAX_REACH_M: such a reading is a false detection, and is ignored.
MAX_ITEM_SHIFT_M       = 0.04    # m
# With the tool hovering low over an item it hides part of the item from the camera, and
# the detected centre slides (17 mm seen in practice, past what the magnet tolerates).
# Position updates are ignored while the TCP is this close above the item.
OCCLUDE_XY_M           = 0.12    # m
OCCLUDE_Z_M            = 0.20    # m above the item's top face
MAX_REACH_M            = 1.00    # m - horizontal, from the base axis
TOTAL_PACKAGES         = 2                 # task4B_planning fetches both
PACKAGE_TAKEN_TOPIC    = '/package_taken'   # latched Int32 to task4B_planning: packages lifted so far
PACKAGE_HOVER_ABOVE_Z  = 0.05    # m - hover above the package top face
ORE_HOVER_ABOVE_Z      = 0.05    # m - hover above an ore, clear of its neighbours

# The eBot waits beside the arm until the package is taken, and then has more driving
# to do (the second package, or home), so each package goes before any remaining ore.
PACKAGE_WAIT_S         = 8.0     # s
# While the eBot parks, an ore approach holds at its hover (out to the side, clear
# of the camera's view of the deck) until the package is confirmed, then gives way.
PACKAGE_VIEW_POSE      = (-0.25, 0.55, 0.25)  # no ore queued: low and out wide on the container side
EBOT_AT_ARM_TOPIC      = '/ebot_at_arm'   # latched Int32 from task4B_planning: package parked, 0 when away
# After the first handover the eBot still drives three legs (back for package 2, to the
# arm, home), so every second it waits beside the arm delays the run. So while it drives
# leg 2 toward the arm, the arm watches it (/ebot_path and /odom) and, once it is due
# within EBOT_HOLD_ETA_S, starts no new ore: the next pick holds at its hover until the
# package is confirmed. If the eBot is held up, its ETA grows and the arm carries on; no
# hold lasts longer than EBOT_HOLD_MAX_S. The second package only gates a short drive
# home, so the arm never idles for it: it keeps sorting and takes the package after the
# ore in hand.
EBOT_PATH_TOPIC        = '/ebot_path'
EBOT_ODOM_TOPIC        = '/odom'
ARM_STOP_XY            = (0.0, 1.9)  # map frame: where legs 2 and 4 end, beside the arm
EBOT_HOLD_ETA_S        = 20.0    # s - about one ore's pick and drop
EBOT_HOLD_MAX_S        = 40.0    # s
EBOT_MIN_APPROACH_MPS  = 0.10    # m/s - slower approach rates count as this (ETA bound)
EBOT_RATE_WINDOW_S     = 5.0     # s - approach rate measured over this window
# The arm is then the slower of the two, so it only gives way to the package when that
# costs it nothing: with more than one ore still to sort, an ore approach that has got
# within NEAR_ORE_M of its ore is finished (picked and placed) before the package.
NEAR_ORE_M             = 0.25    # m - horizontal distance from the TCP to the ore
PACKAGE_DESCENT_OFFSET = -0.006  # m - press into the top face, like PICK_DESCENT_OFFSET

# Hold check: once the item hangs free at carry height, the force sensor reads its
# weight (ore ~1.47 N, package ~2.94 N). A reading at depth may only be pressing.
ORE_WEIGHT_N     = 1.47
PACKAGE_WEIGHT_N = 2.94

PICK_CONFIRM_CYCLES  = 3     # consecutive 20 Hz cycles holding the weight at carry height
PICK_VERIFY_FACTOR   = 0.6   # hold check at carry height (x the item's weight); empty reads ~0
HOLD_SETTLE_S        = 1.0   # s - the force reading lags: wait this long for it before failing
HOLD_MAX_FACTOR      = 1.6   # a hold reads at most this x the weight; above is a spike

# The hold is confirmed while the item rises, once it is LIFT_CLEAR_M above the
# pick height, and the arm carries straight on into the drop. The magnet is switched
# on within MAGNET_EARLY_ON_M of the hover point, so it has settled on arrival.
LIFT_CLEAR_M      = 0.12   # m - above the pick height before the hold may be confirmed

# Far-out lifts: rising straight up far from the base stretches the arm into a
# singularity, so once the item clears its neighbours the lift also pulls in to REACH_SAFE_M.
REACH_SAFE_M         = 0.75   # m - horizontal reach the lift pulls in to
LIFT_PULL_IN_AFTER_M = 0.10   # m - item bottom ~2.4 cm above the neighbouring ore tops
MAGNET_EARLY_ON_M = 0.15   # m - from the hover point, where the magnet is switched on

# Crusher hopper in base_link (from its collision mesh): rim z ~ 0.21, opening
# x ~ -1.19 .. -0.71, y ~ -0.27 .. 0.27. The package is released over the middle
# of the opening, about 4 cm above the rim.
CRUSHER_HOPPER_XY = (-0.83, 0.0)   # package spans x -0.92 .. -0.74, inside the rim at -0.71
CRUSHER_HOPPER_Z  = 0.33     # m - release height for the tool, above the rim

# Rising straight up from the hopper nearly fully stretches the arm, so the
# package retreat also pulls in to this fraction of its radius.
PACKAGE_RETREAT_PULL_IN = 0.7

############ Transfer waypoints round the base ############
# A straight line close to the base axis is a singularity, and long sweeps wind
# the base joint. So a move that turns more than TRANSFER_STEP_DEG round the base,
# or passes closer than BASE_CLEARANCE_M to its axis, goes via waypoints every
# TRANSFER_STEP_DEG on a circle BASE_DETOUR_RADIUS_M out, at carry height.
BASE_PAN_SAFE_RAD    = 5.0     # ~286 deg; the base joint limit is 360 deg
BASE_PAN_SOFT_RAD    = math.pi # past this the base joint is winding up: each extra radian
BASE_PAN_PENALTY     = 1.0     #   costs this many radians of sweep when choosing a direction
BASE_CLEARANCE_M     = 0.30
BASE_DETOUR_RADIUS_M = 0.42    # chords between 80 deg waypoints stay 0.32 m from the axis
TRANSFER_STEP_DEG    = 80.0


##################### CLASS DEFINITION #######################

class Task4BManipulation(Node):
    '''
    ___CLASS___

    Description:    Class which drives the UR7e arm: sorts the six ores from the conveyor
                    into their containers, and lifts each of the two ore packages off the
                    eBot's deck into the ore crusher. Commands go to the Cartesian twist controller
                    (delta_twist_controller), or the joint controller while unfolding and
                    recovering.

                    State machine states:
                        UNFOLD               - drive the joints to the safe home pose
                        SWITCH_TO_CARTESIAN  - activate the twist controller
                        IDLE                 - choose the next job (package first)
                        PICK                 - hover, magnet on, descend, lift and check the hold
                        DROP                 - carry round the base, release, retreat
                        SINGULARITY_RECOVERY - escape a singularity configuration
                        WAIT_FOR_SAFE_STATUS - hold until the arm status clears
                        FINISHED             - all ores and both packages deposited

                    Each package is taken as soon as perception confirms it, after the
                    current ore. Once it is lifted and the hold is confirmed by weight,
                    /package_taken (latched Int32, packages lifted so far) frees the eBot
                    to fetch the second package, or to drive home, while the arm sorts.
    '''

    def __init__(self) -> None:
        '''
        Description:    Initialise the Task4BManipulation node, create all
                        ROS 2 publishers, subscribers, service clients, and the
                        20 Hz control timer.

                        All runtime counters and timestamps start at zero / None
                        and reset if the node process is restarted.
                        Sets use_sim_time=True so the node clock follows the
                        simulation.

        Args:

        Returns:
        '''
        super().__init__(
            'task4b_manipulation',
            parameter_overrides=[
                Parameter('use_sim_time', Parameter.Type.BOOL, True)
            ],
        )
        self.active_controller = joint_controller  # sim always boots with joint active

        ############ Publishers ############
        self.twist_pub  = self.create_publisher(TwistStamped, '/delta_twist_cmds', 10)
        self.joint_pub  = self.create_publisher(JointJog,     '/delta_joint_cmds', 10)
        self.picked_pub = self.create_publisher(String,       '/picked_ores',      10)
        latch_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.package_taken_pub = self.create_publisher(Int32, PACKAGE_TAKEN_TOPIC, latch_qos)

        ############ Subscriptions ############
        self.create_subscription(PoseStamped, '/tcp_pose_raw',   self.tcpposecb,    20)
        self.create_subscription(JointState,  '/joint_states',   self.jointstatecb, 50)
        self.create_subscription(Int32,       '/arm_status',     self.armstatuscb,  20)
        self.create_subscription(
            Float32,
            '/ur7e/end_effector/force_magnitude',
            self.forcecb,
            20,
        )

        self.create_subscription(String, '/detected_ores', self.orelistcb, latch_qos)
        self.create_subscription(Int32, EBOT_AT_ARM_TOPIC, self.ebotatarmcb, latch_qos)
        self.create_subscription(Path, EBOT_PATH_TOPIC, self.ebotpathcb, latch_qos)
        self.create_subscription(Odometry, EBOT_ODOM_TOPIC, self.ebotodomcb, 10)

        ############ Service clients ############
        self.switch_cli = self.create_client(
            SwitchController, f'{servo_ns}/switch_controller'
        )
        self.magnet_cli = self.create_client(SetBool, '/magnet')
        self.magnet_status_cli = self.create_client(Trigger, '/magnet_status')   # coil readback: message 'on' / 'off'

        ############ Sensor state ############
        self.tcp_pose      = None
        self.joint_angles  = None
        self.arm_status    = None
        self.last_status_t = None
        self.force_mag     = 0.0

        ############ Controller switching ############
        self.active_controller = None
        self.switch_future     = None

        ############ Ore queue ############
        self.ore_queue:         list = []
        self.processed_frames:  set  = set()
        self.all_detected:      bool = False

        ############ Current ore being processed ############
        self.current_ore = None

        ############ Ore package ############
        self.package_job       = None    # confirmed package entry waiting to be picked
        self.packages_done     = 0       # packages dropped in the crusher
        self.parked_package    = 0       # package parked beside the arm (/ebot_at_arm), 0 when away
        self.ebot_parked_t     = None    # time that package was announced
        self.leg2_path         = None    # [(x, y), ...] of the eBot's path to the arm, else None
        self.ebot_remaining    = []      # [(time, metres of leg 2 still to drive), ...] recent
        self.ebot_hold_since   = None    # time the arm began holding for the arriving eBot
        self.packages_picked   = 0       # packages lifted off the deck
        self._depth_wait_start = None    # time the pick touched down (capture dwell)
        self._magnet_reset_done = False  # magnet switched off once at start-up
        self._hold_cycles      = 0       # consecutive carry-height cycles holding the item's weight
        self._hold_wait_start  = None    # time the carry-height reading started waiting to rise

        ############ Pick / drop sub-state ############
        self.pick_state          = None
        self.drop_state          = None
        self.drop_waypoints      = []
        self.drop_waypoint_index = 0
        self.pick_detour         = 'unchecked'   # transfer waypoints for the pick approach (list once checked)
        self._pick_magnet_on = False
        self.retreat_target      = None          # (x, y) the package retreat rises to
        self.cmd_speed           = 0.0           # Cartesian speed commanded last cycle (m/s)
        self.joint_headroom      = 1.0           # speed factor eased off when a joint nears its limit
        self._pick_magnet_on     = False         # magnet already switched on during this approach
        self._coil_check_future  = None          # pending /magnet_status query before descending

        # Target tolerance for current move_toward call
        self.target_tol = position_tolerance

        ############ Magnet ############
        self.magnet_future       = None
        self.magnet_settle_start = None

        ############ Top-level state machine ############
        self.state = 'UNFOLD'

        ############ Singularity-recovery internals ############
        self.recovery_candidate_index = 0
        self.recovery_phase           = None
        self.recovery_phase_start     = None
        self.recovery_joint_index     = None
        self.recovery_direction       = None
        self.slow_mode_until          = 0.0

        ############ Misc ############
        self.unfold_stable_start = None
        self.last_dist_log       = 0.0
        self.finished_logged     = False

        ############ Resume checkpoint ############
        self.resume_state      = None
        self.resume_pick_state = None
        self.resume_drop_state = None

        ############ State transition tracker (logs each change once) ############
        self._prev_state: str | None = None

        ############ Progress counters ############
        self._ores_picked:    int = 0
        self._ores_deposited: int = 0

        # Guard flags preventing double-counting after recovery.
        self._pick_counted:    bool = False
        self._deposit_counted: bool = False

        ############ Recovery attempt counter (_in_recovery: count each attempt once) ############
        self._recovery_count: int  = 0
        self._in_recovery:    bool = False

        ############ Operation timing (s) ############
        self._op_start_t:   float | None = None  # start of full ore operation
        self._pick_start_t: float | None = None  # start of pick sub-sequence
        self._drop_start_t: float | None = None  # start of drop sub-sequence

        ############ Stale-status warning (logged once) ############
        self._stale_logged: bool = False

        ############ Control timer ############
        self.create_timer(control_period, self.control_loop)

        self._log_info('Task 4B manipulation node started.')
        self._log_transition('UNFOLD')

    ############ Logging helpers ############
    _PREFIX = '[eYRC-1619]'

    def _log_info(self, msg: str) -> None:
        '''
        Description:    Emit a team-prefixed INFO-level log message.

        Args:
            msg             (str):              The message body.

        Returns:
        '''
        self.get_logger().info(f'{self._PREFIX} [INFO] {msg}')

    def _log_warn(self, msg: str) -> None:
        '''
        Description:    Emit a team-prefixed WARNING-level log message.

        Args:
            msg             (str):              The message body.

        Returns:
        '''
        self.get_logger().warn(f'{self._PREFIX} [WARNING] {msg}')

    def _log_error(self, msg: str) -> None:
        '''
        Description:    Emit a team-prefixed ERROR-level log message.

        Args:
            msg             (str):              The message body.

        Returns:
        '''
        self.get_logger().error(f'{self._PREFIX} [ERROR] {msg}')

    def _log_success(self, msg: str) -> None:
        '''
        Description:    Emit a team-prefixed SUCCESS-level log message using INFO
                        severity so it appears in the standard ROS 2 log stream.

        Args:
            msg             (str):              The message body.

        Returns:
        '''
        self.get_logger().info(f'{self._PREFIX} [SUCCESS] {msg}')

    def _log_recovery(self, msg: str) -> None:
        '''
        Description:    Emit a team-prefixed RECOVERY-level log message using WARN
                        severity to highlight singularity events.

        Args:
            msg             (str):              The message body.

        Returns:
        '''
        self.get_logger().warn(f'{self._PREFIX} [RECOVERY] {msg}')

    ############ State transition tracker ############
    def _log_transition(self, new_state: str) -> None:
        '''
        Description:    Log a top-level state transition exactly once per change.
                        Does nothing if the state has not changed since the last
                        call.

                        Called from every point where self.state is assigned a new
                        value, ensuring the log appears at the moment of the
                        transition rather than on every timer tick.

        Args:
            new_state       (str):              The state the machine is entering.

        Returns:
        '''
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
        '''
        Description:    Assign a new top-level state and log the transition.

                        Use this wrapper instead of assigning self.state directly
                        so transitions are always captured by _log_transition.

        Args:
            new_state       (str):              Target state name.

        Returns:
        '''
        self.state = new_state
        self._log_transition(new_state)

    ############ Sensor callbacks ############
    def tcpposecb(self, msg: PoseStamped) -> None:
        '''
        Description:    Store the latest TCP pose from the servo driver.

        Args:
            msg             (PoseStamped):      TCP pose in base_link.

        Returns:
        '''
        self.tcp_pose = msg.pose

    def jointstatecb(self, msg: JointState) -> None:
        '''
        Description:    Extract and store the current joint angles for the six
                        UR7e joints in the order defined by joint_names.

                        Sets self.joint_angles to None if any expected joint is
                        missing from the message.

        Args:
            msg             (JointState):       Full robot joint-state message.

        Returns:
        '''
        try:
            idx = {n: i for i, n in enumerate(msg.name)}
            self.joint_angles = [msg.position[idx[j]] for j in joint_names]
        except (KeyError, IndexError):
            self.joint_angles = None
            return

        # Ease the Cartesian speed off while a joint runs close to its limit
        try:
            busiest = max(abs(msg.velocity[idx[j]]) for j in joint_names) / JOINT_LIMIT_RPS
        except (KeyError, IndexError, ValueError):
            return
        if busiest > JOINT_BUSY_FRACTION:
            self.joint_headroom = max(JOINT_HEADROOM_MIN, self.joint_headroom * 0.95)
        elif busiest < JOINT_EASY_FRACTION:
            self.joint_headroom = min(1.0, self.joint_headroom * 1.02)

    def armstatuscb(self, msg: Int32) -> None:
        '''
        Description:    React to arm-status changes published by the servo driver.
                        Triggers singularity recovery on status 11 and logs
                        critical / fault codes.

                        Only logs the status when it changes value; avoids
                        flooding the log with repeated identical codes.
                        Singularity recovery is triggered only when the arm is
                        in PICK, DROP, or SWITCH_TO_CARTESIAN.

        Args:
            msg             (Int32):            Arm status code.
                                                0        - healthy
                                                11       - singularity warning
                                                20-23    - critical fault
                                                90-93    - driver fault

        Returns:
        '''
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
        '''
        Description:    Store the latest end-effector force magnitude.

        Args:
            msg             (Float32):          Force magnitude in Newtons.

        Returns:
        '''
        self.force_mag = float(msg.data)

    def orelistcb(self, msg: String) -> None:
        '''
        Description:    Parse the JSON ore list from the perception node.
                        Add any new, unprocessed ores to the queue.
                        Set all_detected once TOTAL_ORES are confirmed.

                        Ignores ores already in the queue or processed_frames set.
                        Does not change state; the IDLE handler reads the queue.

        Args:
            msg             (String):           JSON-encoded list of ore dicts, each with
                                                keys: frame, type, x, y, z.

        Returns:
        '''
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
            if not all(k in ore for k in ('type', 'x', 'y', 'z')):
                continue
            if math.hypot(ore['x'], ore['y']) > MAX_REACH_M:
                continue

            # Take position updates: an item can be nudged, and the magnet disc only
            # tolerates ~10 mm. Queued items update any time; the item being picked until touch-down.
            queued = next((o for o in self.ore_queue if o['frame'] == frame), None)
            if queued is not None:
                self._update_position(queued, ore)
                continue
            if self.current_ore is not None and self.current_ore['frame'] == frame:
                if self.pick_state in ('HOVER_PICK', 'MAGNET_ON') and not self._tool_over(self.current_ore):
                    self._update_position(self.current_ore, ore)
                continue
            # A package is its own job, not one of the TOTAL_ORES
            if frame.startswith(PACKAGE_FRAME):
                if self.package_job is not None and self.package_job['frame'] == frame:
                    self._update_position(self.package_job, ore)
                elif self.package_job is None:
                    self.package_job = ore
                    self._log_info(
                        f'{frame} confirmed on the eBot deck '
                        f'({ore["x"]:.3f}, {ore["y"]:.3f}, {ore["z"]:.3f}). '
                        'It goes next.'
                    )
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

    def _waiting_for_package(self) -> bool:
        '''
        Description:    True while the arm should hold for the package rather than start
                        an ore: the eBot is parked (until perception confirms the package
                        or PACKAGE_WAIT_S runs out), or it is due within EBOT_HOLD_ETA_S.

        Args:

        Returns:
            result          (bool):             whether the arm should hold for the package.
        '''
        if self.package_job is not None or self.packages_picked >= TOTAL_PACKAGES:
            return False
        if self.ebot_parked_t is not None:
            return (self.packages_picked < self.parked_package
                    and self.now() - self.ebot_parked_t < PACKAGE_WAIT_S)
        return self._ebot_arriving()

    def _ebot_arriving(self) -> bool:
        '''
        Description:    True while the eBot, driving to the arm with the first package, is
                        due beside it within EBOT_HOLD_ETA_S, for at most EBOT_HOLD_MAX_S in all.

        Args:

        Returns:
            result          (bool):             whether the eBot is about to arrive.
        '''
        if self.leg2_path is None or len(self.ebot_remaining) < 2 or self.packages_picked >= 1:
            self.ebot_hold_since = None
            return False
        now, remaining = self.ebot_remaining[-1]
        then, earlier = self.ebot_remaining[0]
        rate = (earlier - remaining) / (now - then) if now > then else 0.0
        eta = remaining / max(rate, EBOT_MIN_APPROACH_MPS)
        if eta > EBOT_HOLD_ETA_S:
            self.ebot_hold_since = None
            return False
        if self.ebot_hold_since is None:
            self.ebot_hold_since = now
            self._log_info(f'eBot due in ~{eta:.0f} s: no new ore, holding for the package.')
        return now - self.ebot_hold_since < EBOT_HOLD_MAX_S

    def ebotpathcb(self, msg: Path) -> None:
        '''
        Description:    Keeps the eBot's path when it is a drive to the arm (leg 2 or 4).

        Args:
            msg             (Path):             path published by task4B_planning

        Returns:
        '''
        points = [(pose.pose.position.x, pose.pose.position.y) for pose in msg.poses]
        if points and math.dist(points[-1], ARM_STOP_XY) < 0.3:
            self.leg2_path = points
        else:
            self.leg2_path = None
        self.ebot_remaining = []

    def ebotodomcb(self, msg: Odometry) -> None:
        '''
        Description:    Records how much of its drive to the arm the eBot still has to go.

        Args:
            msg             (Odometry):         the eBot's pose

        Returns:
        '''
        if self.leg2_path is None or self.ebot_parked_t is not None:
            return
        here = (msg.pose.pose.position.x, msg.pose.pose.position.y)
        points = self.leg2_path
        nearest = min(range(len(points)), key=lambda i: math.dist(here, points[i]))
        remaining = math.dist(here, points[nearest]) + sum(
            math.dist(points[i], points[i + 1]) for i in range(nearest, len(points) - 1))
        now = self.now()
        self.ebot_remaining.append((now, remaining))
        while len(self.ebot_remaining) > 2 and now - self.ebot_remaining[0][0] > EBOT_RATE_WINDOW_S:
            self.ebot_remaining.pop(0)

    def ebotatarmcb(self, msg: Int32) -> None:
        '''
        Description:    Note when the eBot has parked beside the arm with a package, so the
                        arm can hold for it instead of starting an ore, and when it leaves.

        Args:
            msg             (Int32):            the parked package's number, 0 once the eBot leaves.

        Returns:
        '''
        if msg.data == self.parked_package:
            return
        self.parked_package = msg.data
        if msg.data > 0:
            self.ebot_parked_t = self.now()
            self._log_info(f'eBot parked beside the arm with package {msg.data}.')
        else:
            self.ebot_parked_t = None
            self.ebot_remaining = []

    def _update_position(self, item: dict, latest: dict) -> None:
        '''
        Description:    Move an item's target to perception's latest position
                        when it has shifted by more than 2 mm, but not by a
                        jump no real item makes (MAX_ITEM_SHIFT_M).

        Args:
            item            (dict):             Queued or current item (frame, type, x, y, z).
            latest          (dict):             The same item from the latest /detected_ores.

        Returns:
        '''
        shift = math.dist((item['x'], item['y'], item['z']),
                          (latest['x'], latest['y'], latest['z']))
        if shift > MAX_ITEM_SHIFT_M:
            self._log_warn(f'{item["frame"]}: ignored a {shift * 1000:.0f} mm jump (false detection).')
            return
        if shift > 0.002:
            item['x'], item['y'], item['z'] = latest['x'], latest['y'], latest['z']
            self._log_info(
                f'{item["frame"]} moved {shift * 1000:.0f} mm: now '
                f'({item["x"]:.3f}, {item["y"]:.3f}, {item["z"]:.3f}).'
            )

    def _tool_over(self, item: dict) -> bool:
        '''
        Description:    True while the TCP hovers low over the item, where it hides part of
                        the item from the camera (OCCLUDE_XY_M, OCCLUDE_Z_M).

        Args:
            item            (dict):             Item being picked (frame, type, x, y, z).

        Returns:
            result          (bool):             True if the tool is over the item.
        '''
        tx, ty, tz = self.tcp_pos()
        if tx is None:
            return False
        return (math.hypot(tx - item['x'], ty - item['y']) < OCCLUDE_XY_M
                and tz - item['z'] < OCCLUDE_Z_M)

    ############ Utility ############
    def now(self) -> float:
        '''
        Description:    Return the current node time in seconds.

        Args:

        Returns:
            result          (float):            Current time in seconds from the node clock.
        '''
        return self.get_clock().now().nanoseconds / 1e9

    def tcp_pos(self) -> tuple:
        '''
        Description:    Return the current TCP position as (x, y, z).

        Args:

        Returns:
            result          (tuple):            (x, y, z) floats if tcp_pose is available,
                                                else (None, None, None).
        '''
        if self.tcp_pose is None:
            return None, None, None
        return (
            self.tcp_pose.position.x,
            self.tcp_pose.position.y,
            self.tcp_pose.position.z,
        )

    def tool_axis(self) -> tuple:
        '''
        Description:    The tool's axis (z of the TCP frame) in base_link.

        Args:

        Returns:
            result          (tuple):            (x, y, z) unit vector, or None before the first pose.
        '''
        if self.tcp_pose is None:
            return None
        q = self.tcp_pose.orientation
        return (2.0 * (q.x * q.z + q.w * q.y),
                2.0 * (q.y * q.z - q.w * q.x),
                1.0 - 2.0 * (q.x * q.x + q.y * q.y))

    def tool_tilt_deg(self) -> float:
        '''
        Description:    Angle between the tool axis and straight down.

        Args:

        Returns:
            result          (float):            tilt in degrees (0 when unknown).
        '''
        axis = self.tool_axis()
        if axis is None:
            return 0.0
        return math.degrees(math.acos(max(-1.0, min(1.0, -axis[2]))))

    def level_rates(self) -> tuple:
        '''
        Description:    Angular velocity that turns the tool axis back to
                        straight down (rotation axis = tool axis x down), capped at
                        LEVEL_MAX_RPS, plus a turn about the vertical that keeps
                        wrist 3 near WRIST3_HOME (a vertical turn of +w moves wrist 3
                        by -w while the tool points down).

        Args:

        Returns:
            result          (tuple):            (wx, wy, wz) in rad/s, base_link.
        '''
        axis = self.tool_axis()
        if axis is None:
            return 0.0, 0.0, 0.0

        rate_z = 0.0
        if self.joint_angles is not None:
            off_home = self.joint_angles[5] - WRIST3_HOME
            rate_z = max(-WRIST3_MAX_RPS, min(WRIST3_MAX_RPS, WRIST3_GAIN * off_home))

        turn_x, turn_y = -axis[1], axis[0]          # tool axis x (0, 0, -1)
        sin_tilt = math.hypot(turn_x, turn_y)
        if sin_tilt < 1e-6:
            return 0.0, 0.0, rate_z
        tilt = math.atan2(sin_tilt, -axis[2])
        rate = min(LEVEL_MAX_RPS, LEVEL_GAIN * tilt)
        return turn_x / sin_tilt * rate, turn_y / sin_tilt * rate, rate_z

    ############ Publisher helpers ############
    def publish_zero_twist(self) -> None:
        '''
        Description:    Publish a zero TwistStamped to stop Cartesian motion.
                        Only sends if the twist controller is currently active.

        Args:

        Returns:
        '''
        if self.active_controller != twist_controller:
            return
        msg = TwistStamped()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = base_frame
        self.twist_pub.publish(msg)
        self.cmd_speed = 0.0

    def publish_zero_joint(self) -> None:
        '''
        Description:    Publish zero joint velocities to stop joint motion.
                        Only sends if the joint controller is currently active.

        Args:

        Returns:
        '''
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
        '''
        Description:    Publish a joint-velocity command, clamped to
                        +/-cap_joint_rps for all joints.

        Args:
            velocities      (list):             Six joint velocities in rad/s.

        Returns:
        '''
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
        '''
        Description:    Drive all joints toward unfold_target at unfold_joint_speed.

                        Requires self.joint_angles to be populated.

        Args:

        Returns:
        '''
        if self.joint_angles is None:
            return
        velocities = [
            max(-unfold_joint_speed, min(unfold_joint_speed, 1.5 * (t - c)))
            for c, t in zip(self.joint_angles, unfold_target)
        ]
        self.publish_joint_velocity(velocities)

    ############ Controller switching ############
    def _do_switch(self, which: str):
        '''
        Description:    Issue an async SwitchController service call.

        Args:
            which           (str):              'twist' or 'joint' - the controller to
                                                activate. The other is deactivated.

        Returns:
            result          (Future | None):    Async future, or None if the service is
                                                not ready.
        '''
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
        '''
        Description:    Make sure the requested controller is active, issuing a
                        switch if needed and polling the future on subsequent
                        calls.

                        Logs switch initiation, success, and failure.
                        Sets self.active_controller on success.

        Args:
            wanted          (str):              'twist' or 'joint'.

        Returns:
            result          (bool):             True if the requested controller is now active,
                                                False while a switch is in progress or pending.
        '''
        wanted_name = twist_controller if wanted == 'twist' else joint_controller

        if self.active_controller == wanted_name:
            return True

        if self.switch_future is None:
            if not self.switch_cli.service_is_ready():
                return False
            self._log_info(f'Switching -> {wanted_name}')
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

    ############ Joint helpers ############
    def joints_at_unfold_target(self) -> bool:
        '''
        Description:    Check whether all joints are within unfold_tolerance of
                        unfold_target.

        Args:

        Returns:
            result          (bool):             True if all joints are within tolerance.
        '''
        if self.joint_angles is None:
            return False
        return all(
            abs(t - c) <= unfold_tolerance
            for c, t in zip(self.joint_angles, unfold_target)
        )

    @staticmethod
    def vector_scale(x: float, y: float, z: float, maximum: float) -> tuple:
        '''
        Description:    Scale a 3-D vector so its magnitude does not exceed
                        maximum. Returns the vector unchanged if it is already
                        within the limit.

        Args:
            x               (float):            X component.
            y               (float):            Y component.
            z               (float):            Z component.
            maximum         (float):            Magnitude ceiling.

        Returns:
            result          (tuple):            (x, y, z) scaled to at most maximum magnitude.
        '''
        mag = math.sqrt(x*x + y*y + z*z)
        if mag < 1e-12 or mag <= maximum:
            return x, y, z
        s = maximum / mag
        return x*s, y*s, z*s

    def candidate_allowed(self, ji: int, direction: float) -> bool:
        '''
        Description:    Check whether nudging joint ji by a small step in the
                        given direction stays within its soft limits.

        Args:
            ji              (int):              Joint index (0-5).
            direction       (float):            +1.0 or -1.0.

        Returns:
            result          (bool):             True if the nudge is within soft limits.
        '''
        if self.joint_angles is None:
            return False
        cur    = self.joint_angles[ji]
        lo, hi = soft_limits[ji]
        return lo < (cur + direction * 0.05) < hi

    ############ Singularity recovery ############
    def begin_singularity_recovery(self) -> None:
        '''
        Description:    Enter SINGULARITY_RECOVERY state and start the recovery
                        sub-state machine. Increments the attempt counter exactly
                        once per new recovery episode.

                        Guards against re-entry: does nothing if already in
                        SINGULARITY_RECOVERY.
                        Saves a resume checkpoint so work can continue after
                        recovery.

        Args:

        Returns:
        '''
        if self.state == 'SINGULARITY_RECOVERY':
            return
        self.publish_zero_twist()
        self._save_resume_checkpoint()

        # Count each new recovery attempt exactly once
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
        self._prev_state              = 'SINGULARITY_RECOVERY'
        self.recovery_candidate_index = 0
        self.recovery_phase           = 'SWITCH_TO_JOINT'
        self.recovery_phase_start     = self.now()
        self.recovery_joint_index     = None
        self.recovery_direction       = None

    def choose_next_recovery_candidate(self) -> bool:
        '''
        Description:    Select the next joint candidate from recovery_candidates
                        that satisfies soft-limit constraints.

        Args:

        Returns:
            result          (bool):             True if a valid candidate was found and stored in
                                                self.recovery_joint_index / self.recovery_direction.
                                                False if all candidates are exhausted.
        '''
        while self.recovery_candidate_index < len(recovery_candidates):
            ji, d = recovery_candidates[self.recovery_candidate_index]
            self.recovery_candidate_index += 1
            if self.candidate_allowed(ji, d):
                self.recovery_joint_index = ji
                self.recovery_direction   = d
                return True
        return False

    def _resume_after_recovery(self) -> None:
        '''
        Description:    Restore operation state after successful singularity
                        recovery and transition back to UNFOLD.

                        Logs whether recovery succeeded.
                        Clears _in_recovery so the next singularity event gets
                        its own counter increment.
                        If recovery was in DROP, restarts from HOVER_DROP (safer
                        than resuming mid-descend).
                        If recovery was in PICK, restarts from HOVER_PICK.

        Args:

        Returns:
        '''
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

        if self.resume_state == 'DROP' and self.resume_drop_state in ('MAGNET_OFF', 'RETREAT'):
            # Already released, so only the retreat is left
            self.drop_state          = 'RETREAT'
            self.pick_state          = None
            self.drop_waypoints      = []
            self.drop_waypoint_index = 0
            self._log_info(
                f'Recovery: {self.current_ore["frame"] if self.current_ore else "?"} '
                'was already released; finishing with the retreat after UNFOLD.'
            )
        elif self.resume_state == 'DROP':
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
            self.pick_detour = 'unchecked'
            self._pick_magnet_on = False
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
        self._log_info('Singularity cleared -> UNFOLD -> resume job.')

    def _save_resume_checkpoint(self) -> None:
        '''
        Description:    Snapshot the current work state so singularity recovery
                        can resume at the correct point.

                        Clears checkpoint fields when no ore is active.

        Args:

        Returns:
        '''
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
        '''
        Description:    Execute one iteration of the singularity-recovery
                        sub-state machine.

                        States: SWITCH_TO_JOINT -> SELECT_CANDIDATE -> PULSE ->
                                SETTLE -> SWITCH_BACK_TO_TWIST.
                        Preserves original candidate order, pulse durations,
                        settle timing, and resume behaviour.
                        On candidate exhaustion, transitions to
                        WAIT_FOR_SAFE_STATUS and logs a failure message.

        Args:

        Returns:
        '''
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

    ############ Cartesian move helper ############
    def move_toward(
        self,
        tx: float,
        ty: float,
        tz: float,
        speed: float | None = None,
        pass_through: bool = False,
    ) -> bool:
        '''
        Description:    Publish a Cartesian velocity command toward (tx, ty, tz)
                        and return True when the target is reached. The
                        speed ramps up and brakes smoothly (see CARTESIAN_ACCEL).

                        Applies slow_mode_until to cap speed after recovery.
                        Proportional slow-down starts at 6 cm from the target.
                        Distance is logged at most once per second to avoid
                        flooding the log.

        Args:
            tx              (float):            Target X in base_link (metres).
            ty              (float):            Target Y in base_link (metres).
            tz              (float):            Target Z in base_link (metres).
            speed           (float | None):     Speed ceiling in m/s. Defaults to
                                                cartesian_speed if None.
            pass_through    (bool):             An in-between waypoint: no braking,
                                                and the motion is not stopped on arrival.

        Returns:
            result          (bool):             True when the TCP is within self.target_tol of the
                                                target. False while still moving.
        '''
        px, py, pz = self.tcp_pos()
        if px is None:
            return False

        dx = tx - px
        dy = ty - py
        dz = tz - pz
        dist = math.sqrt(dx*dx + dy*dy + dz*dz)

        if dist <= self.target_tol:
            if pass_through:
                return True
            # A target only counts once the tool is level
            if self.tool_tilt_deg() > LEVEL_TOL_DEG:
                msg = TwistStamped()
                msg.header.stamp    = self.get_clock().now().to_msg()
                msg.header.frame_id = base_frame
                (msg.twist.angular.x, msg.twist.angular.y,
                 msg.twist.angular.z) = self.level_rates()
                self.twist_pub.publish(msg)
                self.cmd_speed = 0.0
                return False
            self.publish_zero_twist()
            return True

        if speed is None:
            speed = cartesian_speed
        if self.now() < self.slow_mode_until:
            speed = min(speed, cartesian_slow_speed)
        speed = min(speed, CARTESIAN_CEILING_MPS)

        # Brake into a final target so the speed reaches ~0 at it; ramp up,
        # never jump, when the wanted speed is higher than last cycle's.
        if pass_through:
            wanted = speed
        else:
            stopping = max(0.0, dist - 0.5 * self.target_tol)
            wanted = min(speed, max(MIN_APPROACH_SPEED_MPS,
                                    math.sqrt(2.0 * CARTESIAN_DECEL * stopping)))
        if wanted > self.cmd_speed:
            self.cmd_speed = min(wanted, self.cmd_speed + CARTESIAN_ACCEL * control_period)
        else:
            self.cmd_speed = wanted

        vx = dx / dist * self.cmd_speed
        vy = dy / dist * self.cmd_speed
        vz = dz / dist * self.cmd_speed

        # Keep the base joint under BASE_JOINT_MAX_RPS (sideways speed / radius) and
        # apply the measured joint-speed headroom
        radius = math.hypot(px, py)
        scale = self.joint_headroom
        if radius > 0.05:
            base_rate = abs(px * vy - py * vx) / (radius * radius)
            if base_rate * scale > BASE_JOINT_MAX_RPS:
                scale = BASE_JOINT_MAX_RPS / base_rate
        vx, vy, vz = vx * scale, vy * scale, vz * scale

        msg = TwistStamped()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = base_frame
        msg.twist.linear.x  = vx
        msg.twist.linear.y  = vy
        msg.twist.linear.z  = vz
        (msg.twist.angular.x, msg.twist.angular.y,
         msg.twist.angular.z) = self.level_rates()          # keep the tool level
        self.twist_pub.publish(msg)

        now = self.now()
        if now - self.last_dist_log >= 1.0:
            self.last_dist_log = now
            self._log_info(
                f'-> ({tx:.3f},{ty:.3f},{tz:.3f}) '
                f'dist={dist:.4f} m  '
                f'TCP=({px:.3f},{py:.3f},{pz:.3f})'
            )
        return False

    ############ Magnet helpers ############
    def call_magnet(self, on: bool) -> None:
        '''
        Description:    Issue an async request to the /magnet service to switch
                        the electromagnet on or off. Starts the settle timer.

                        Logs a warning if the service is not ready.
                        Use magnet_settled() to check when the settle period
                        has elapsed.

        Args:
            on              (bool):             True to energise the magnet, False to release.

        Returns:
        '''
        if not self.magnet_cli.service_is_ready():
            self._log_warn('/magnet not ready')
            return
        req      = SetBool.Request()
        req.data = on
        self.magnet_future       = self.magnet_cli.call_async(req)
        self.magnet_settle_start = self.now()
        self._log_info(f'Magnet -> {"ON" if on else "OFF"}')

    def magnet_settled(self) -> bool:
        '''
        Description:    Return True once MAGNET_SETTLE_S seconds have elapsed
                        since the last magnet command.

        Args:

        Returns:
            result          (bool):             True if the settle period is complete or no command
                                                has been issued yet.
        '''
        if self.magnet_settle_start is None:
            return True
        return self.now() - self.magnet_settle_start >= MAGNET_SETTLE_S

    ############ Main control loop (20 Hz) ############
    def control_loop(self) -> None:
        '''
        Description:    Execute the periodic manipulation control loop.

                        Dispatches the active state-machine operation.
                        Called periodically by the ROS 2 timer at 20 Hz
                        (control_period = 0.05 s).
                        Guards against missing sensor data, stale arm status,
                        and critical / fault arm status codes before dispatch.

        Args:

        Returns:
        '''
        # Wait for the sensor data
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

        # Status is fresh again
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

    ############ State handlers ############
    def _s_unfold(self) -> None:
        '''
        Description:    Drive all joints to unfold_target using joint velocity
                        control, then hold stable for unfold_stable_time before
                        transitioning to SWITCH_TO_CARTESIAN.

                        Publishes a zero twist if the twist controller happens to
                        be active (clears residual motion from recovery).
                        Resets unfold_stable_start whenever the arm drifts outside
                        tolerance.

        Args:

        Returns:
        '''
        if self.active_controller == twist_controller:
            self.publish_zero_twist()

        # Start from a released magnet, whatever a previous run left
        if not self._magnet_reset_done and self.magnet_cli.service_is_ready():
            self.call_magnet(False)
            self._magnet_reset_done = True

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
            self._log_info('Unfolding done. Stabilising...')
            return
        if now - self.unfold_stable_start < unfold_stable_time:
            return

        self.unfold_stable_start = None
        self.active_controller   = None
        self._set_state('SWITCH_TO_CARTESIAN')

    def _s_switch_to_cartesian(self) -> None:
        '''
        Description:    Activate the twist controller, then resume the next
                        appropriate state (PICK, DROP, or IDLE).

                        Does not publish zero joint commands here; ensure_controller
                        handles the switch without causing controller-mismatch
                        warning spam.

        Args:

        Returns:
        '''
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
        '''
        Description:    Wait for the ore queue to be populated, then select the
                        next ore and begin the PICK sequence.

                        Transitions to FINISHED only after all expected ores have
                        been detected and the current_ore is None (i.e. the last
                        drop completed).
                        Records the operation start time for the new
                        ore.

        Args:

        Returns:
        '''
        # The eBot is parked but the package not yet confirmed: with no ore queued, wait
        # out of the camera's view (an ore pick instead holds at its hover)
        if self._waiting_for_package() and not self.ore_queue:
            self.target_tol = position_tolerance
            self.move_toward(*PACKAGE_VIEW_POSE)
            return

        # A package goes before the remaining ores, so the eBot can drive on (for the
        # second package, or home) while the arm carries on sorting.
        if self.package_job is not None:
            self.current_ore = self.package_job
            self.package_job = None
            self._depth_wait_start = None
        elif not self.ore_queue:
            self.publish_zero_twist()           # nothing to do: hold still
            if self.all_detected and not self.current_ore and self.packages_done >= TOTAL_PACKAGES:
                self._set_state('FINISHED')
            return
        else:
            self.current_ore = self.ore_queue.pop(0)
            if self.current_ore['frame'] in self.processed_frames:
                self._log_warn(f'{self.current_ore["frame"]} already done; skipping.')
                self.current_ore = None
                self.publish_zero_twist()
                return
        self.pick_state          = 'HOVER_PICK'
        self.pick_detour = 'unchecked'
        self._pick_magnet_on = False
        self.drop_state          = None
        self.target_tol          = position_tolerance
        self._pick_counted       = False
        self._deposit_counted    = False

        # Record the operation start time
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

    ############ PICK state machine ############
    def _get_drop_target(self) -> tuple:
        '''
        Description:    Return the (x, y, z) drop position for the current ore,
                        accounting for ore type and slot spacing.

                        Vanadinite uses a fixed adjusted X to stay on its side of
                        the container divider.
                        Other ore types are offset along Y by ORE_SLOT_SPACING
                        multiplied by (instance_number - 1).

        Args:

        Returns:
            result          (tuple):            (drop_x, drop_y, drop_z) in base_link metres.
        '''
        frame = self.current_ore['frame']

        # The package goes in the crusher hopper
        if frame.startswith(PACKAGE_FRAME):
            return CRUSHER_HOPPER_XY[0], CRUSHER_HOPPER_XY[1], CRUSHER_HOPPER_Z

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
        '''
        Description:    Build the list of intermediate carry-height waypoints the
                        arm must pass through before descending into the container.

                        Vanadinite uses an arc path to avoid obstructions.
                        All other ore types travel directly to the container XY.

        Args:
            drop_x          (float):            Final drop X in base_link.
            drop_y          (float):            Final drop Y in base_link.

        Returns:
            result          (list):             List of (x, y, z) waypoint tuples at CARRY_HEIGHT_Z.
        '''
        frame = self.current_ore['frame']

        # Straight to the release point at release height (less stretch than arriving
        # high); _transfer_waypoints() adds the route round the base
        if frame.startswith(PACKAGE_FRAME):
            return [(drop_x, drop_y, CRUSHER_HOPPER_Z)]

        if frame.startswith('vanadinite_ore_'):
            return [
                (-0.35, 0.15, CARRY_HEIGHT_Z),
                (-0.55, 0.35, CARRY_HEIGHT_Z),
                (drop_x, drop_y, CARRY_HEIGHT_Z),
            ]

        return [(drop_x, drop_y, CARRY_HEIGHT_Z)]

    def _s_pick(self) -> None:
        '''
        Description:    Execute the pick sub-state machine:
                        HOVER_PICK -> MAGNET_ON -> DESCEND -> LIFT.

                        The pickup is counted, timed and logged only once the hold is
                        confirmed during the LIFT; _pick_counted stops it being counted
                        twice after a recovery.

        Args:

        Returns:
        '''
        if not self.ensure_controller('twist'):
            self.publish_zero_twist()
            return
        if self.arm_status == 12 and self.pick_state in ('DESCEND', 'LIFT'):
            # A collision while pressed onto an item: back away upwards rather than freeze
            msg = TwistStamped()
            msg.header.stamp    = self.get_clock().now().to_msg()
            msg.header.frame_id = base_frame
            msg.twist.linear.z  = 0.03
            self.twist_pub.publish(msg)
            self._depth_wait_start = None
            self.pick_state = 'LIFT'
            return
        if self.arm_status in (10, 12, 13, 14):
            self.publish_zero_twist()
            return

        ore = self.current_ore
        ox, oy, oz = ore['x'], ore['y'], ore['z']
        is_package = ore['frame'].startswith(PACKAGE_FRAME)

        ############ HOVER_PICK ############
        if self.pick_state == 'HOVER_PICK':
            hover_z = oz + (PACKAGE_HOVER_ABOVE_Z if is_package else ORE_HOVER_ABOVE_Z)

            # Once the package is confirmed, an ore approach not yet descending gives way and
            # goes back to the front of the queue. Until then it holds at the hover (see below).
            # With more than one ore still to sort, an approach already near its ore is
            # finished first instead: turning back would only add to the arm's time.
            tx, ty, tz = self.tcp_pos()
            ores_left = TOTAL_ORES - self._ores_deposited
            near_ore = (self.pick_detour != 'unchecked' and not self.pick_detour and tx is not None
                        and math.hypot(tx - ox, ty - oy) < NEAR_ORE_M)
            finish_this_ore = not is_package and ores_left > 1 and near_ore
            waiting_for_package = not is_package and not finish_this_ore and self._waiting_for_package()
            if not is_package and self.package_job is not None and not finish_this_ore:
                self._log_info(f'eBot parked: {ore["frame"]} waits, package first.')
                self.ore_queue.insert(0, self.current_ore)
                self.current_ore       = None
                self.pick_state        = None
                self._pick_magnet_on   = False
                self._set_state('IDLE')
                return
            self.target_tol = position_tolerance

            # Long moves go round the base first, clear of its axis
            if self.pick_detour == 'unchecked':
                self.pick_detour = self._transfer_waypoints(ox, oy)
            if self.pick_detour:
                self.target_tol = WAYPOINT_PASS_TOL_M
                if self.move_toward(*self.pick_detour[0], pass_through=True):
                    self.pick_detour.pop(0)
                return

            # Switch the magnet on during the final approach, so it has settled on
            # arrival (it only grabs what comes into its short range)
            tx, ty, tz = self.tcp_pos()
            if (not self._pick_magnet_on and not waiting_for_package and tx is not None
                    and math.dist((tx, ty, tz), (ox, oy, hover_z)) < MAGNET_EARLY_ON_M):
                self.call_magnet(True)
                self._pick_magnet_on = True

            # Align within PICK_XY_TOL_M: the magnet disc must land inside the face
            self.target_tol = PICK_XY_TOL_M
            if self.move_toward(ox, oy, hover_z):
                # Out to the side here, clear of the camera's view of the deck:
                # hold until the package shows or PACKAGE_WAIT_S runs out
                if waiting_for_package:
                    return
                if not self._pick_magnet_on:
                    self.call_magnet(True)
                self._pick_magnet_on = False
                self.pick_state = 'MAGNET_ON'
                self._save_resume_checkpoint()
                self._log_info(
                    'Hover reached. Magnet ON before descent.'
                )
            return

        ############ MAGNET_ON ############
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

            # Confirm the coil is really on before descending: /magnet_status reports it in
            # 'message' ('on' / 'off'); 'success' only says the query worked.
            if self.magnet_status_cli.service_is_ready():
                if self._coil_check_future is None:
                    self._coil_check_future = self.magnet_status_cli.call_async(Trigger.Request())
                    return
                if not self._coil_check_future.done():
                    return
                try:
                    coil = self._coil_check_future.result().message.strip().lower()
                except Exception:
                    coil = ''
                self._coil_check_future = None
                if coil != 'on':
                    self._log_warn(f'Magnet coil reads "{coil}", not on. Switching it on again.')
                    self.call_magnet(True)
                    return

            self.pick_state = 'DESCEND'
            self._save_resume_checkpoint()
            self._log_info('Magnet on (coil confirmed). Descending toward ore.')
            return

        ############ DESCEND ############
        # Straight down at the aligned xy until the face is pressed PICK_DESCENT_OFFSET in,
        # or the spring shows contact; then dwell and lift. Whether it took is decided by
        # the weight at carry height (LIFT).
        if self.pick_state == 'DESCEND':
            pick_z = oz + (PACKAGE_DESCENT_OFFSET if is_package else PICK_DESCENT_OFFSET)
            _, _, pz = self.tcp_pos()
            if pz is None:
                return

            # Latched: once touched down, never descend again in this attempt. The tool
            # bounces on its spring, and descending again would press past its travel.
            touched = (self._depth_wait_start is not None
                       or pz <= pick_z + 0.002
                       or (self.force_mag >= CONTACT_FORCE_N and pz <= oz + CONTACT_FORCE_ZONE_M))
            if touched:
                self.publish_zero_twist()
                if self._depth_wait_start is None:
                    self._depth_wait_start = self.now()
                    self._log_info(
                        f'Touched down on {ore["frame"]} (TCP z={pz:.3f}, '
                        f'spring {self.force_mag:.2f} N). Lifting after {CAPTURE_DWELL_S:.1f} s.'
                    )
                elif self.now() - self._depth_wait_start >= CAPTURE_DWELL_S:
                    self._depth_wait_start = None
                    self.pick_state = 'LIFT'
                    self._save_resume_checkpoint()
                return

            # Down quickly to just above the face (braking to a stop there), then
            # creep the last centimetres so the face touches down softly
            creep_from_z = oz + CONTACT_ZONE_M
            if pz > creep_from_z + 0.002:
                self.target_tol = 0.002
                self.move_toward(ox, oy, creep_from_z, speed=DESCENT_FAST_MPS)
            else:
                self.target_tol = 0.001
                self.move_toward(ox, oy, pick_z, speed=CREEP_SPEED_MPS)
            return

        ############ LIFT ############
        if self.pick_state == 'LIFT':
            self.target_tol = position_tolerance
            px, py, pz = self.tcp_pos()
            if px is None:
                return

            # Once clear, the item hangs free, so the force reads its weight only if the
            # magnet holds it. Confirmed while rising, the arm carries straight on.
            weight = PACKAGE_WEIGHT_N if is_package else ORE_WEIGHT_N
            verify_level = PICK_VERIFY_FACTOR * weight
            confirmed_rising = False
            holding = verify_level <= self.force_mag <= HOLD_MAX_FACTOR * weight
            if pz >= oz + LIFT_CLEAR_M:
                self._hold_cycles = self._hold_cycles + 1 if holding else 0
                confirmed_rising = self._hold_cycles >= PICK_CONFIRM_CYCLES

            # Far out, rise slowly, then fold in while rising (see REACH_SAFE_M)
            lift_x, lift_y, lift_speed = px, py, None
            reach = math.hypot(px, py)
            if reach > REACH_SAFE_M:
                if pz >= oz + LIFT_PULL_IN_AFTER_M:
                    lift_x, lift_y = px * REACH_SAFE_M / reach, py * REACH_SAFE_M / reach
                else:
                    lift_speed = cartesian_slow_speed

            if confirmed_rising or self.move_toward(lift_x, lift_y, CARRY_HEIGHT_Z, speed=lift_speed):
                if confirmed_rising:
                    self._hold_cycles = PICK_CONFIRM_CYCLES
                elif not holding:
                    # The reading lags the lift: give it HOLD_SETTLE_S to settle
                    self._hold_cycles = 0
                    if self._hold_wait_start is None:
                        self._hold_wait_start = self.now()
                    if self.now() - self._hold_wait_start < HOLD_SETTLE_S:
                        self.publish_zero_twist()
                        return
                    self._hold_wait_start = None
                    self._log_warn(
                        f'{ore["frame"]} NOT held at carry height: '
                        f'{self.force_mag:.3f} N, expected ~{weight:.2f} N '
                        f'({verify_level:.2f} .. {HOLD_MAX_FACTOR * weight:.2f} N). Re-trying the pick.'
                    )
                    self.call_magnet(False)      # re-energised at hover, from off
                    self.pick_state        = 'HOVER_PICK'
                    self.pick_detour       = 'unchecked'
                    self._pick_magnet_on = False
                    self._depth_wait_start = None
                    self._hold_cycles      = 0
                    return
                self._hold_cycles += 1
                if self._hold_cycles < PICK_CONFIRM_CYCLES:
                    return
                self._hold_cycles = 0
                self._hold_wait_start = None
                self._log_info(
                    f'{ore["frame"]} held: {self.force_mag:.3f} N '
                    f'(weight ~{weight:.2f} N).'
                )

                if is_package:
                    self.packages_picked += 1
                    self.package_taken_pub.publish(Int32(data=self.packages_picked))
                    self._log_success(
                        f'{ore["frame"]} lifted off the deck: published /package_taken '
                        f'= {self.packages_picked}.')

                m      = String()
                m.data = ore['frame']
                self.picked_pub.publish(m)
                self.processed_frames.add(ore['frame'])

                # Count pickup progress (guarded against double counting)
                if not self._pick_counted and not is_package:
                    self._ores_picked += 1
                    self._pick_counted = True
                    self._log_info(
                        f'Pickup progress: '
                        f'{self._ores_picked}/{TOTAL_ORES}'
                    )

                if self._pick_start_t is not None:
                    pick_dur = self.now() - self._pick_start_t
                    self._log_info(
                        f'Pickup duration: {pick_dur:.2f} seconds'
                    )
                    self._pick_start_t = None

                # Record the drop start time
                self._drop_start_t = self.now()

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

    def _transfer_waypoints(self, target_x: float, target_y: float) -> list:
        '''
        Description:    Waypoints that take a long move from the current TCP
                        to a target round the base, clear of the base axis. Takes the
                        short way, unless that would wind the base joint toward its
                        360 deg limit; near 180 deg it turns whichever way unwinds it.

        Args:
            target_x        (float):            Target x in base_link.
            target_y        (float):            Target y in base_link.

        Returns:
            result          (list):             (x, y, z) waypoints at carry height, empty when the
                                                straight move is fine.
        '''
        start_x, start_y, _ = self.tcp_pos()
        if start_x is None:
            return []

        # Closest approach of the straight line to the base axis (x = y = 0)
        dx, dy = target_x - start_x, target_y - start_y
        length_sq = dx * dx + dy * dy
        fraction = 0.0 if length_sq < 1e-9 else max(0.0, min(1.0, -(start_x * dx + start_y * dy) / length_sq))
        closest = math.hypot(start_x + fraction * dx, start_y + fraction * dy)

        # The short way round: wrist 3 is kept centred (level_rates), so the base joint
        # may cross 180 deg without winding the wrist
        start_angle = math.atan2(start_y, start_x)
        raw_sweep = math.atan2(target_y, target_x) - start_angle
        sweep = math.atan2(math.sin(raw_sweep), math.cos(raw_sweep))

        # Choose the direction round the base: each way costs its sweep, plus a penalty
        # for leaving the base joint past BASE_PAN_SOFT_RAD, so the joint is kept from
        # winding up and never needs a long unwind later (e.g. just as the package
        # arrives). The base joint stops at +/-360 deg: past BASE_PAN_SAFE_RAD is never allowed.
        if self.joint_angles is not None:
            pan = self.joint_angles[0]
            other = sweep - math.copysign(2.0 * math.pi, sweep)

            def cost(turn):
                '''
                Description:    Cost of turning the base by 'turn': its size, plus the
                                penalty for winding the base joint past BASE_PAN_SOFT_RAD.

                Args:
                    turn            (float):            signed turn round the base, radians

                Returns:
                    cost            (float):            radians of sweep it is worth, inf past the limit
                '''
                pan_after = abs(pan + turn)
                if pan_after > BASE_PAN_SAFE_RAD:
                    return math.inf
                return abs(turn) + BASE_PAN_PENALTY * max(0.0, pan_after - BASE_PAN_SOFT_RAD)

            if cost(other) < cost(sweep):
                if abs(pan + sweep) > BASE_PAN_SAFE_RAD:
                    self._log_info(
                        f'Base joint at {math.degrees(pan):+.0f} deg: '
                        f'going the other way round to unwind it.'
                    )
                sweep = other
        step = math.radians(TRANSFER_STEP_DEG)
        if abs(sweep) <= step and closest >= BASE_CLEARANCE_M:
            return []

        pieces = max(2, int(math.ceil(abs(sweep) / step)))
        waypoints = [
            (BASE_DETOUR_RADIUS_M * math.cos(start_angle + sweep * k / pieces),
             BASE_DETOUR_RADIUS_M * math.sin(start_angle + sweep * k / pieces),
             CARRY_HEIGHT_Z)
            for k in range(1, pieces)
        ]
        self._log_info(
            f'Long move ({math.degrees(sweep):+.0f} deg round the base, line '
            f'{closest:.2f} m from the axis): via {len(waypoints)} waypoint(s) round the base.'
        )
        return waypoints

    ############ DROP state machine ############
    def _s_drop(self) -> None:
        '''
        Description:    Execute the drop sub-state machine:
                        HOVER_DROP -> DESCEND_DROP -> MAGNET_OFF -> RETREAT.

                        The deposit is counted, timed and logged only once the RETREAT
                        completes; _deposit_counted stops it being counted twice after
                        a recovery.

        Args:

        Returns:
        '''
        drop_x, drop_y, drop_z = self._get_drop_target()

        if not self.ensure_controller('twist'):
            self.publish_zero_twist()
            return
        if self.arm_status in (10, 12, 13, 14):
            self.publish_zero_twist()
            return

        ore_type = self.current_ore['type']

        if ore_type not in CONTAINER_XY and ore_type != PACKAGE_FRAME:
            self._log_error(
                f'No container XY defined for type: {ore_type}'
            )
            self._finish_ore(skipped=True)
            return

        ############ HOVER_DROP ############
        if self.drop_state == 'HOVER_DROP':
            if not self.drop_waypoints:
                self.drop_waypoints      = self._build_drop_waypoints(
                    drop_x, drop_y
                )
                self.drop_waypoint_index = 0

                # Long moves go round the base first, clear of its axis
                first_x, first_y, _ = self.drop_waypoints[0]
                self.drop_waypoints[0:0] = self._transfer_waypoints(first_x, first_y)

            wx, wy, wz = self.drop_waypoints[self.drop_waypoint_index]

            # In-between waypoints are passed at normal speed; the final approach to the
            # hopper brakes in at the slow speed.
            is_package = self.current_ore['frame'].startswith(PACKAGE_FRAME)
            last_waypoint = self.drop_waypoint_index == len(self.drop_waypoints) - 1
            # Over a container (rim ~28 cm below the release point) there is
            # nothing to hit, so the hover is passed through into the descent
            if last_waypoint and not is_package:
                last_waypoint = False
            if last_waypoint:
                self.target_tol = position_tolerance
                carry_speed = cartesian_slow_speed
            else:
                self.target_tol = WAYPOINT_PASS_TOL_M
                carry_speed = cartesian_speed

            if self.move_toward(wx, wy, wz, speed=carry_speed, pass_through=not last_waypoint):
                self.drop_waypoint_index += 1
                if self.drop_waypoint_index >= len(self.drop_waypoints):
                    self.drop_waypoints      = []
                    self.drop_waypoint_index = 0
                    self.drop_state          = 'DESCEND_DROP'
                    self._log_info(
                        f'{self.current_ore["frame"]}: '
                        'Container hover reached -> descending.'
                    )
            return

        ############ DESCEND_DROP ############
        if self.drop_state == 'DESCEND_DROP':
            # Open air above the container or hopper: descend at the approach speed and
            # brake into the release point
            self.target_tol = pick_tolerance
            self.move_toward(drop_x, drop_y, drop_z, speed=cartesian_slow_speed)

            _, _, pz = self.tcp_pos()
            if pz is not None and abs(pz - drop_z) <= PICK_Z_TOL:
                self.call_magnet(False)
                self.drop_state = 'MAGNET_OFF'
                self._log_info(
                    f'Inside container (TCP z={pz:.3f}) -> magnet OFF.'
                )
            return

        ############ MAGNET_OFF ############
        if self.drop_state == 'MAGNET_OFF':
            self.publish_zero_twist()
            self._save_resume_checkpoint()          # released; a recovery now only retreats
            if not self.magnet_settled():
                return
            self.drop_state = 'RETREAT'
            self._log_info('Released -> retreating.')
            return

        ############ RETREAT ############
        if self.drop_state == 'RETREAT':
            self.target_tol = position_tolerance
            px, py, _ = self.tcp_pos()
            if px is None:
                return

            # From the hopper, rise and pull in (fixed target, set once)
            if self.current_ore['frame'].startswith(PACKAGE_FRAME):
                if self.retreat_target is None:
                    pull = PACKAGE_RETREAT_PULL_IN if math.hypot(px, py) > 0.7 else 1.0
                    self.retreat_target = (px * pull, py * pull)
                px, py = self.retreat_target

            # Rise without braking and carry straight on into the next job
            if self.move_toward(px, py, CARRY_HEIGHT_Z, pass_through=True):
                # The package is done once it is in the crusher
                if self.current_ore['frame'].startswith(PACKAGE_FRAME):
                    self.packages_done += 1
                    self._deposit_counted = True
                    self._log_success(f'{self.current_ore["frame"]} dropped in the ore crusher.')

                # Count deposit progress (guarded against double counting)
                if not self._deposit_counted:
                    self._ores_deposited += 1
                    self._deposit_counted = True
                    self._log_info(
                        f'Deposit progress: '
                        f'{self._ores_deposited}/{TOTAL_ORES}'
                    )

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

                self._log_success(
                    f'Drop sequence completed: {self.current_ore["frame"]}'
                )

                self._finish_ore()
            return

    ############ Helpers ############
    def _finish_ore(self, skipped: bool = False) -> None:
        '''
        Description:    Reset all per-ore state after a drop sequence (or a
                        skipped operation) and return to IDLE.

                        Clears the resume checkpoint, per-ore counters, and
                        timestamps.  Does not change _ores_picked or
                        _ores_deposited (those are managed by the caller for the
                        normal path, and intentionally not incremented for skips).

        Args:
            skipped         (bool):             True if the drop was skipped (e.g. no
                                                container defined). Deposit counter is NOT incremented
                                                for skipped operations.

        Returns:
        '''
        if skipped:
            self._log_warn(
                f'Drop skipped for {self.current_ore["frame"] if self.current_ore else "?"}'
                ' - deposit counter not incremented.'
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
        # Keep moving with the twist controller active, so the next job starts without
        # a stop or a controller switch
        self.unfold_stable_start  = None
        remaining = len(self.ore_queue)
        self._log_info(
            f'Ore done. {remaining} remaining in queue. '
            'Moving directly to next ore.'
        )
        self._set_state('IDLE')

    def _s_wait_safe(self) -> None:
        '''
        Description:    Hold all motion until arm_status returns to 0, then
                        restart from UNFOLD.

                        Called when a critical or fault status is detected, or
                        when singularity recovery exhausts all candidates.

        Args:

        Returns:
        '''
        self.publish_zero_twist()
        self.publish_zero_joint()
        if self.arm_status == 0:
            self._log_info('Arm safe -> restarting from UNFOLD.')
            self.active_controller   = None
            self.switch_future       = None
            self.unfold_stable_start = None
            self._set_state('UNFOLD')

    def _s_finished(self) -> None:
        '''
        Description:    Log run completion exactly once and publish zero twist
                        to hold the arm still.

        Args:

        Returns:
        '''
        self.publish_zero_twist()
        if not self.finished_logged:
            self.finished_logged = True
            self._log_success(
                f'All {TOTAL_ORES} ores sorted and both packages crushed. Run complete. '
                f'Picked: {self._ores_picked}/{TOTAL_ORES}, '
                f'Deposited: {self._ores_deposited}/{TOTAL_ORES}.'
            )

    ############ Shutdown ############
    def shutdown_commands(self) -> None:
        '''
        Description:    Publish zero commands to both controllers on shutdown.

        Args:

        Returns:
        '''
        self.publish_zero_twist()
        self.publish_zero_joint()

    def destroy_node(self) -> None:
        '''
        Description:    Safely stop the arm before destroying the node.

        Args:

        Returns:
        '''
        try:
            self.shutdown_commands()
        except Exception:
            pass
        super().destroy_node()


##################### FUNCTION DEFINITION #######################

def main(args=None) -> None:
    '''
    Description:    Entry point: initialise rclpy, spin the manipulation node,
                    and clean up on exit.

    Args:
        args            (list):             Optional argument list (defaults to sys.argv).

    Returns:
    '''
    rclpy.init(args=sys.argv if args is None else args)
    node = Task4BManipulation()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        # Ctrl-C can shut ROS down mid-spin; only an error while ROS still runs is real
        if rclpy.ok():
            raise
    finally:
        # Ctrl-C may already have shut ROS down; then the arm controller holds on its own
        if rclpy.ok():
            node.shutdown_commands()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
