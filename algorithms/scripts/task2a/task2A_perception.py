#!/usr/bin/env python3
"""
File Name: task2A_perception.py

Purpose:
    Implements the Task 2A ore-perception pipeline for the UR7e
    workcell.  Detects coloured ore top-faces in the RGB-D camera
    stream, de-projects their 2-D centroids to 3-D base_link
    coordinates, applies a stability filter, broadcasts per-ore TF
    transforms, and publishes a confirmed JSON ore list for the
    manipulation node.

Team ID: 
Author List: 

Description:
    Key rules this node follows:
      • Exactly 4 ores are on the conveyor each run.
      • At most 2 ores share the same type (azurite / malachite /
        vanadinite).
      • Ore transform names follow Task 1A convention: <type>_<id>
        where <id> counts from 1 within each type.
      • Transforms are broadcast continuously while the ore is on the
        conveyor and in camera view.
      • Once the arm picks an ore the manipulation node publishes its
        frame name on /picked_ores; this node then stops broadcasting
        that TF.
      • /detected_ores (transient-local String/JSON) is republished
        whenever the stable-position set changes, so the manipulation
        node always has fresh data even if it subscribes late.

    Stable-position logic:
      Each detected (frame, 3-D position) pair is accumulated in a
      running buffer.  Once STABLE_FRAMES consecutive frames agree
      within STABLE_THRESHOLD metres the ore is "confirmed" and
      included in /detected_ores.  This prevents the arm from acting
      on a noisy first reading.
"""

# Team ID:     1619
# Author List: Sajan C B, Jagadeshwar D, Ganesh J
# Filename:    task2A_perception.py


################### IMPORT MODULES #######################

import math
import json

import cv2
import numpy as np
import rclpy
import tf2_ros

from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped, TransformStamped
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_geometry_msgs import do_transform_point


##################### TASK CONSTANTS #######################

ore_types = [
    'azurite_ore',
    'malachite_ore',
    'vanadinite_ore',
]

color_topic       = '/camera/camera/color/image_raw'
depth_topic       = '/camera/camera/aligned_depth_to_color/image_raw'
camera_info_topic = '/camera/camera/color/camera_info'
base_frame        = 'base_link'

ORE_LIST_TOPIC = '/detected_ores'
PICKED_TOPIC   = '/picked_ores'

TOTAL_ORES   = 4   # always exactly 4 ores per run
MAX_PER_TYPE = 2   # at most 2 of the same kind

# Stability: an ore is "confirmed" once its 3-D position varies by
# less than STABLE_THRESHOLD across STABLE_FRAMES consecutive detections.
STABLE_FRAMES    = 8
STABLE_THRESHOLD = 0.015   # metres


##################### HSV THRESHOLDS #######################

azurite_lower = np.array([103,  60,  60], dtype=np.uint8)
azurite_upper = np.array([137, 255, 255], dtype=np.uint8)

malachite_lower = np.array([ 61, 146, 235], dtype=np.uint8)
malachite_upper = np.array([ 84, 255, 255], dtype=np.uint8)

vanadinite_lower_1 = np.array([160, 233, 169], dtype=np.uint8)
vanadinite_upper_1 = np.array([179, 255, 255], dtype=np.uint8)

vanadinite_lower_2 = np.array([  0, 233, 169], dtype=np.uint8)
vanadinite_upper_2 = np.array([ 31, 255, 255], dtype=np.uint8)


##################### DETECTION FUNCTION #######################

def detect_ores(image):
    """
    Purpose:
        Detect coloured ore top-faces in a BGR image using HSV
        colour thresholding and contour analysis.

    Args:
        image (np.ndarray | None): BGR image from the colour camera.

    Returns:
        tuple: Three parallel lists:
            center_ore_list (list of (int, int)):
                Pixel centroids (cx, cy) of each detected ore.
            ore_type_list (list of str):
                Ore type string corresponding to each centroid.
            bbox_list (list of (int, int, int, int)):
                Bounding rectangles (x, y, w, h) for each ore.

    Notes:
        Returns three empty lists if image is None.
        Ignores contours smaller than 150 px² and contours that
        touch within 2 pixels of the image border.
        Enforces MAX_PER_TYPE detections per ore type.
    """
    center_ore_list = []
    ore_type_list   = []
    bbox_list       = []

    if image is None:
        return center_ore_list, ore_type_list, bbox_list

    hsv    = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    kernel = np.ones((5, 5), np.uint8)

    for ore_name in ore_types:

        if ore_name == 'azurite_ore':
            mask = cv2.inRange(hsv, azurite_lower, azurite_upper)

        elif ore_name == 'malachite_ore':
            mask = cv2.inRange(hsv, malachite_lower, malachite_upper)

        else:
            mask = cv2.bitwise_or(
                cv2.inRange(hsv, vanadinite_lower_1, vanadinite_upper_1),
                cv2.inRange(hsv, vanadinite_lower_2, vanadinite_upper_2),
            )

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        contours = sorted(contours, key=cv2.contourArea, reverse=True)

        detected_count = 0

        for contour in contours:

            if cv2.contourArea(contour) < 150:
                continue

            x, y, w, h = cv2.boundingRect(contour)

            # Ignore detections that touch the image border
            if (
                x <= 2
                or y <= 2
                or x + w >= image.shape[1] - 2
                or y + h >= image.shape[0] - 2
            ):
                continue

            if detected_count >= MAX_PER_TYPE:
                break

            M = cv2.moments(contour)
            if M['m00'] == 0:
                continue

            cx = int(M['m10'] / M['m00'])
            cy = int(M['m01'] / M['m00'])

            center_ore_list.append((cx, cy))
            ore_type_list.append(ore_name)
            bbox_list.append((x, y, w, h))
            detected_count += 1

    return center_ore_list, ore_type_list, bbox_list


##################### NODE CLASS #######################

class Task2APerception(Node):
    """
    Purpose:
        Detect ores in the RGB-D camera stream, maintain a stability
        filter, broadcast per-ore TF transforms, and publish a
        confirmed JSON ore list for the manipulation node.

    Description:
        Runs a 10 Hz processing timer that calls detect_ores on the
        latest colour frame, de-projects detected centroids to
        base_link using the aligned depth image and camera intrinsics,
        applies a STABLE_FRAMES / STABLE_THRESHOLD stability check,
        and publishes /detected_ores whenever the confirmed set
        changes.

        Listens on /picked_ores and removes any acknowledged frame
        from the confirmed set and TF broadcast loop.

    Attributes:
        cv_image (np.ndarray | None):
            Latest BGR colour frame.
        depth_image (np.ndarray | None):
            Latest aligned depth frame in metres (float32).
        cam_info (CameraInfo | None):
            Latest camera intrinsics message.
        fx, fy, cx_cam, cy_cam (float | None):
            Unpacked intrinsic focal lengths and principal point.
        last_seen_positions (dict):
            Pixel-space nearest-neighbour map used for per-frame ID
            assignment across processing cycles.
            Structure: { ore_name: { ore_id(int): (cx_px, cy_px) } }
        _obs (dict):
            Per-frame rolling buffer of 3-D observations.
            Structure: { frame_name: list of (x, y, z) }
        _confirmed (dict):
            Stable confirmed ore positions.
            Structure: { frame_name:
                { 'type': str, 'x': float, 'y': float, 'z': float } }
        _picked (set):
            Frame names already acknowledged as picked by the
            manipulation node; their TFs are no longer broadcast.

    Methods:
        colorimagecb:   Store the latest colour frame.
        depthimagecb:   Store the latest depth frame in metres.
        caminfocb:      Unpack and store camera intrinsics.
        pickedcb:       Remove a picked frame from the confirmed set.
        process_image:  Main 10 Hz detection and TF broadcast loop.
        _publish_ore_list: Serialise and publish the confirmed ore list.
    """

    def __init__(self) -> None:
        """
        Purpose:
            Initialise the Task2APerception node, create all
            ROS 2 subscribers, publishers, and the 10 Hz processing
            timer.

        Args:
            None

        Returns:
            None
        """
        super().__init__('task2a_perception')

        # ── Subscriptions ──────────────────────────────────────────────
        self.create_subscription(
            Image, color_topic, self.colorimagecb, 10
        )
        self.create_subscription(
            Image, depth_topic, self.depthimagecb, 10
        )
        self.create_subscription(
            CameraInfo, camera_info_topic, self.caminfocb, 10
        )

        latch_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)

        self.create_subscription(String, PICKED_TOPIC, self.pickedcb, 10)

        # ── Publisher: ore list (transient-local so late subs get it) ──
        self.ore_list_pub = self.create_publisher(
            String, ORE_LIST_TOPIC, latch_qos
        )

        # ── TF ─────────────────────────────────────────────────────────
        self.tf_buffer   = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.tf_br       = tf2_ros.TransformBroadcaster(self)

        # ── Image state ────────────────────────────────────────────────
        self.bridge      = CvBridge()
        self.cv_image    = None
        self.depth_image = None
        self.cam_info    = None
        self.fx          = None
        self.fy          = None
        self.cx_cam      = None
        self.cy_cam      = None

        # ── Per-frame ID tracking (pixel-space nearest-neighbour) ──────
        # { ore_name: { ore_id(int): (cx_px, cy_px) } }
        self.last_seen_positions = {name: {} for name in ore_types}

        # ── Stability buffers ──────────────────────────────────────────
        # { frame_name: list of (x, y, z) observations }
        self._obs: dict = {}

        # ── Confirmed stable positions ─────────────────────────────────
        # { frame_name: {'type': str, 'x': float, 'y': float, 'z': float} }
        self._confirmed: dict = {}

        # ── Picked frames (stop broadcasting these) ────────────────────
        self._picked: set = set()

        # ── Processing timer (10 Hz) ───────────────────────────────────
        self.create_timer(0.1, self.process_image)

        self._log_info(
            f'Task 2A perception node started. '
            f'Waiting for {TOTAL_ORES} ore detections…'
        )

    # ──────────────────────────────────────────────────────────────────
    # Logging helpers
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
            Emit a team-prefixed SUCCESS-level log message using
            INFO severity.

        Args:
            msg (str): The message body.

        Returns:
            None
        """
        self.get_logger().info(f'{self._PREFIX} [SUCCESS] {msg}')

    # ──────────────────────────────────────────────────────────────────
    # Image / info callbacks
    # ──────────────────────────────────────────────────────────────────

    def colorimagecb(self, msg: Image) -> None:
        """
        Purpose:
            Convert and store the latest colour image from the
            RealSense camera.

        Args:
            msg (Image): ROS 2 colour image message (BGR8).

        Returns:
            None
        """
        try:
            self.cv_image = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception as e:
            self._log_error(f'Colour CB: {e}')

    def depthimagecb(self, msg: Image) -> None:
        """
        Purpose:
            Convert and store the latest aligned depth image,
            normalising uint16 millimetre values to float32 metres.

        Args:
            msg (Image): ROS 2 depth image message (aligned to colour).

        Returns:
            None
        """
        try:
            d = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
            self.depth_image = (
                d.astype(np.float32) / 1000.0
                if d.dtype == np.uint16
                else d.astype(np.float32)
            )
        except Exception as e:
            self._log_error(f'Depth CB: {e}')

    def caminfocb(self, msg: CameraInfo) -> None:
        """
        Purpose:
            Unpack and cache the camera intrinsic parameters needed
            for pixel-to-3D de-projection.

        Args:
            msg (CameraInfo): ROS 2 camera-info message.

        Returns:
            None

        Notes:
            Extracts fx, fy, cx, cy from the 3×3 K matrix stored
            as a flat array in msg.k.
        """
        self.cam_info = msg
        self.fx       = float(msg.k[0])
        self.fy       = float(msg.k[4])
        self.cx_cam   = float(msg.k[2])
        self.cy_cam   = float(msg.k[5])

    def pickedcb(self, msg: String) -> None:
        """
        Purpose:
            Remove a frame the manipulation node has successfully
            picked from the confirmed set and observation buffer,
            then republish the updated ore list.

        Args:
            msg (String): Frame name string from /picked_ores.

        Returns:
            None

        Notes:
            Idempotent: repeated calls for the same frame are ignored.
        """
        frame = msg.data.strip()
        if frame and frame not in self._picked:
            self._picked.add(frame)
            if frame in self._confirmed:
                del self._confirmed[frame]
            if frame in self._obs:
                del self._obs[frame]
            self._publish_ore_list()
            self._log_info(f'Perception: {frame} removed (picked).')

    # ──────────────────────────────────────────────────────────────────
    # Main processing timer (10 Hz)
    # ──────────────────────────────────────────────────────────────────

    def process_image(self) -> None:
        """
        Purpose:
            Run one detection cycle: detect ores in the colour frame,
            de-project centroids to base_link, update the stability
            filter, broadcast TF transforms, and annotate the display.

        Args:
            None

        Returns:
            None

        Notes:
            Returns early if any required data (colour image, depth
            image, camera intrinsics) is not yet available.
            Per-frame ID assignment uses pixel-space nearest-neighbour
            matching and resets each cycle.
            The stability check requires STABLE_FRAMES consecutive
            observations within STABLE_THRESHOLD metres before an ore
            is added to _confirmed and /detected_ores.
            TF transforms are broadcast every cycle regardless of
            stability, as required for CD marking.
        """
        if (
            self.cv_image is None
            or self.depth_image is None
            or self.cam_info is None
            or self.fx is None
            or self.fy is None
        ):
            return

        centers, types, bboxes = detect_ores(self.cv_image)
        display = self.cv_image.copy()

        # Per-frame ID assignment resets each processing cycle
        assigned_ids = {name: set() for name in ore_types}

        for (cx, cy), ore_name, (bx, by, bw, bh) in zip(
            centers, types, bboxes
        ):
            # ── Depth patch ────────────────────────────────────────────
            ps = 5
            y1 = max(0, cy - ps)
            y2 = min(self.depth_image.shape[0], cy + ps + 1)
            x1 = max(0, cx - ps)
            x2 = min(self.depth_image.shape[1], cx + ps + 1)
            patch = self.depth_image[y1:y2, x1:x2]
            valid = patch[
                np.isfinite(patch) & (patch > 0.05) & (patch < 5.0)
            ]

            if valid.size == 0:
                continue

            depth_z = float(np.median(valid))

            # ── Deproject pixel → base_link ────────────────────────────
            px_cam = (float(cx) - self.cx_cam) * depth_z / self.fx
            py_cam = (float(cy) - self.cy_cam) * depth_z / self.fy

            optical = self.cam_info.header.frame_id
            pt_cam  = PointStamped()
            pt_cam.header.stamp    = self.get_clock().now().to_msg()
            pt_cam.header.frame_id = optical
            pt_cam.point.x = float(px_cam)
            pt_cam.point.y = float(py_cam)
            pt_cam.point.z = float(depth_z)

            try:
                tf = self.tf_buffer.lookup_transform(
                    base_frame, optical, rclpy.time.Time()
                )
                pt_base = do_transform_point(pt_cam, tf)
            except Exception as e:
                self._log_warn(f'TF lookup failed: {e}')
                continue

            # ── Assign stable ID within this ore type ──────────────────
            existing  = self.last_seen_positions[ore_name]
            best_id   = None
            best_dist = float('inf')

            for oid, prev in existing.items():
                if oid in assigned_ids[ore_name]:
                    continue
                d = (cx - prev[0])**2 + (cy - prev[1])**2
                if d < best_dist:
                    best_dist = d
                    best_id   = oid

            if best_id is None:
                best_id = 1
                while best_id in existing:
                    best_id += 1
                if best_id > MAX_PER_TYPE:
                    continue

            assigned_ids[ore_name].add(best_id)
            self.last_seen_positions[ore_name][best_id] = (cx, cy)

            frame_name = f'{ore_name}_{best_id}'

            if frame_name in self._picked:
                continue

            # ── Stability accumulator ──────────────────────────────────
            obs_xyz = (
                pt_base.point.x,
                pt_base.point.y,
                pt_base.point.z,
            )

            if frame_name not in self._obs:
                self._obs[frame_name] = []

            buf = self._obs[frame_name]
            buf.append(obs_xyz)

            # Cap buffer length to avoid unbounded growth
            max_buf = STABLE_FRAMES * 3
            if len(buf) > max_buf:
                buf = buf[-max_buf:]
                self._obs[frame_name] = buf

            # Check stability over the last STABLE_FRAMES readings
            if len(buf) >= STABLE_FRAMES:
                recent = np.array(buf[-STABLE_FRAMES:])   # shape (N, 3)
                spread = np.max(recent, axis=0) - np.min(recent, axis=0)
                stable = bool(np.all(spread < STABLE_THRESHOLD))

                if stable:
                    avg_x, avg_y, avg_z = recent.mean(axis=0)

                    prev_conf = self._confirmed.get(frame_name)
                    self._confirmed[frame_name] = {
                        'type': ore_name,
                        'x': float(avg_x),
                        'y': float(avg_y),
                        'z': float(avg_z),
                    }

                    if prev_conf is None:
                        self._log_success(
                            f'[CONFIRMED] {frame_name}: '
                            f'({avg_x:.3f}, {avg_y:.3f}, {avg_z:.3f})'
                        )
                        self._publish_ore_list()
                    else:
                        delta = math.sqrt(
                            (avg_x - prev_conf['x'])**2
                            + (avg_y - prev_conf['y'])**2
                            + (avg_z - prev_conf['z'])**2
                        )
                        if delta > 0.005:
                            self._publish_ore_list()

            # ── Broadcast TF (every cycle, required for CD marks) ──────
            ts = TransformStamped()
            ts.header.stamp             = self.get_clock().now().to_msg()
            ts.header.frame_id          = base_frame
            ts.child_frame_id           = frame_name
            ts.transform.translation.x  = float(pt_base.point.x)
            ts.transform.translation.y  = float(pt_base.point.y)
            ts.transform.translation.z  = float(pt_base.point.z)
            ts.transform.rotation.w     = 1.0
            self.tf_br.sendTransform(ts)

            # ── Annotate display image ─────────────────────────────────
            cv2.rectangle(
                display, (bx, by), (bx + bw, by + bh), (0, 255, 0), 3
            )
            cv2.circle(display, (cx, cy), 5, (0, 0, 255), -1)

            # Green label if confirmed, yellow if still accumulating
            confirmed  = frame_name in self._confirmed
            label_col  = (0, 255, 0) if confirmed else (0, 255, 255)
            suffix     = '' if confirmed else ' ?'
            cv2.putText(
                display,
                f'{frame_name}{suffix}',
                (bx, max(25, by - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, label_col, 2,
                cv2.LINE_AA,
            )

        cv2.imshow('Ore Detection', display)
        cv2.waitKey(1)

    # ──────────────────────────────────────────────────────────────────
    # Ore-list publisher
    # ──────────────────────────────────────────────────────────────────

    def _publish_ore_list(self) -> None:
        """
        Purpose:
            Serialise the current confirmed ore set to JSON and
            publish it on /detected_ores.

        Args:
            None

        Returns:
            None

        Notes:
            Published format:
            [
              { "frame": "azurite_ore_1",
                "type":  "azurite_ore",
                "x": 0.123, "y": -0.456, "z": 0.789 },
              ...
            ]
            The topic uses a transient-local QoS so late subscribers
            receive the most recent message on connection.
        """
        ore_list = [
            {
                'frame': frame,
                'type':  info['type'],
                'x':     round(info['x'], 4),
                'y':     round(info['y'], 4),
                'z':     round(info['z'], 4),
            }
            for frame, info in self._confirmed.items()
        ]

        # # Testing: process the first vanadinite ore first (MUST LINE)
        # ore_list.sort(
        #     key=lambda ore: (
        #         0 if ore['frame'].startswith('vanadinite_ore_') else 1,
        #         ore['frame']
        #     )
        # )

        msg      = String()
        msg.data = json.dumps(ore_list)
        self.ore_list_pub.publish(msg)

        self._log_info(
            f'/detected_ores published: '
            f'{[o["frame"] for o in ore_list]}'
        )


##################### MAIN #######################

def main(args=None) -> None:
    """
    Purpose:
        Entry point: initialise rclpy, spin the perception node,
        and clean up on exit.

    Args:
        args: Optional argument list passed to rclpy.init.

    Returns:
        None
    """
    rclpy.init(args=args)
    node = Task2APerception()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
