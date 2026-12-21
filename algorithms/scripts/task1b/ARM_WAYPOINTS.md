# Arm Waypoints Controller

## Purpose

`arm_waypoints.py` drives the UR7e tool through the five Cartesian positions in
`waypoints`. It uses end-effector velocity commands on `/delta_twist_cmds`, not
position commands. Each waypoint is held for two seconds before moving on.

## Data flow

### Inputs

- `/tcp_pose_raw` (`geometry_msgs/msg/PoseStamped`): current TCP pose in `base_link`.
- `/joint_states` (`sensor_msgs/msg/JointState`): joint feedback. The callback looks
  up joints by name because message order is not guaranteed.
- `/arm_status` (`std_msgs/msg/Int32`): fast safety state.

### Output

- `/delta_twist_cmds` (`geometry_msgs/msg/TwistStamped`): TCP linear velocity in
  `base_link`. Angular velocity is intentionally zero for the conservative first pass.

The node publishes from a 20 Hz timer. This is required because the controller stops
after approximately 0.15 seconds without a command.

## Control cycle

1. Wait until TCP pose, joint state, and arm status have arrived.
2. Hold with a zero twist for critical status codes `20-23`.
3. Allow warning codes `10-14` to continue; these are recoverable advisory states.
4. Switch to `delta_twist_controller` once and wait for the service result.
5. Compute Cartesian error:

   `error = waypoint - current_tcp_position`

6. Compute proportional translation velocity using `Kp = 0.03`.
7. Scale the complete velocity vector to the conservative limit of
   `cap_linear_mps / 15.0`, currently `0.01 m/s`.
8. Publish the command with zero angular velocity.
9. When within `0.01 m`, hold for two seconds and advance to the next waypoint.

After the final waypoint, the node continues publishing a zero twist so the command
stream remains live.

## Safety status codes

- `0`: normal operation.
- `10-14`: warnings; motion may continue if the command moves away from the cause.
- `20-23`: critical states; motion is held and the run normally needs recovery or a
  simulator restart.
- `90-93`: infrastructure faults; diagnose the underlying ROS/controller problem.

In particular, status `11` means `WARNING_SINGULARITY`; it is not a protective stop.
Stopping on every nonzero status would incorrectly freeze the arm at a recoverable
warning.

## Run procedure

Start the simulator first and wait for the UR controller to report that it is ready.
Then use a second terminal:

```bash
cd /opt/ros2_ws
source install/setup.bash
ros2 topic echo /arm_status_detail --once
ros2 run algorithms arm_waypoints.py
```

Useful checks:

```bash
ros2 topic info /delta_twist_cmds
ros2 topic echo /delta_twist_cmds --once
ros2 topic echo /arm_status_detail --once
```

Expected healthy values include `code: '0'`, `command_stream: live`, and
`input_rejects: '0'`.

## Tuning notes

Increase speed gradually. The controller caps the magnitude of the full linear vector,
not each component independently. Keep angular velocity at zero until the translation
path is stable. If the arm reaches a critical singularity, stop the node, restart the
simulator/controller, and begin from an unfolded joint configuration.
