#!/usr/bin/env python3


'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script should be used to implement Task 3B of StrataCobot (SC) Theme (eYRC 2026-27).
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
# Filename:         task3B_perception.py
# Functions:
#                   detect_ores, detect_package, in_deck_zone, main
# Nodes:            Publishing Topics  - [ /detected_ores, /tf ]
#                   Subscribing Topics - [ /camera/camera/color/image_raw,
#                                          /camera/camera/aligned_depth_to_color/image_raw,
#                                          /camera/camera/color/camera_info, /picked_ores, /ebot_at_arm ]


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
from rclpy.executors import ExternalShutdownException
from rclpy.qos import QoSProfile, DurabilityPolicy
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Bool, String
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
STABLE_THRESHOLD = 0.015   # m


##################### HSV THRESHOLDS #######################

azurite_lower = np.array([103,  60,  60], dtype=np.uint8)
azurite_upper = np.array([137, 255, 255], dtype=np.uint8)

malachite_lower = np.array([ 61, 146, 235], dtype=np.uint8)
malachite_upper = np.array([ 84, 255, 255], dtype=np.uint8)

vanadinite_lower_1 = np.array([160, 233, 169], dtype=np.uint8)
vanadinite_upper_1 = np.array([179, 255, 255], dtype=np.uint8)

vanadinite_lower_2 = np.array([  0, 233, 169], dtype=np.uint8)
vanadinite_upper_2 = np.array([ 31, 255, 255], dtype=np.uint8)

# ── Ore package ───────────────────────────────────────────────────────────────
# Dark magenta with black straps.
package_lower = np.array([120,  30,  20], dtype=np.uint8)
package_upper = np.array([179, 255, 255], dtype=np.uint8)
PACKAGE_MIN_AREA_PX = 80
PACKAGE_MAX_AREA_PX = 6000

PACKAGE_FRAME     = 'ore_package'      # transform name the task asks for
EBOT_AT_ARM_TOPIC = '/ebot_at_arm'     # latched Bool from task3B_planning

# Where the package on the eBot's top deck can be, in base_link (x, y, z) metres,
# with the eBot stopped at (0.0, 1.9) in the map: the package top face is at about
# (0.64, 0.08, 0.26), and the box allows for the 0.3 m stop tolerance. Conveyor
# ores sit at z ≈ -0.065, well below it.
DECK_ZONE_MIN = (0.25, -0.45, 0.10)
DECK_ZONE_MAX = (1.00,  0.45, 0.45)


##################### FUNCTION DEFINITION #######################

def detect_ores(image):
    '''
    Description:    Detect coloured ore top-faces in a BGR image using HSV
                    colour thresholding and contour analysis.

                    Returns three empty lists if image is None.
                    Ignores contours smaller than 150 px² and contours that
                    touch within 2 pixels of the image border.
                    Enforces MAX_PER_TYPE detections per ore type.

    Args:
        image           (np.ndarray | None): BGR image from the colour camera.

    Returns:
        result          (tuple):            Three parallel lists:
                                            center_ore_list (list of (int, int)):
                                            Pixel centroids (cx, cy) of each detected ore.
                                            ore_type_list (list of str):
                                            Ore type string corresponding to each centroid.
                                            bbox_list (list of (int, int, int, int)):
                                            Bounding rectangles (x, y, w, h) for each ore.
    '''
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


def detect_package(image):
    '''
    Description:    Detect the ore package in a BGR image using the package HSV
                    range.

    Args:
        image           (np.ndarray | None): BGR image from the colour camera.

    Returns:
        result          (tuple):            (centroid, bbox) of the largest candidate inside the
                                            area limits and clear of the image border, or (None, None).
    '''
    if image is None:
        return None, None

    hsv    = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    kernel = np.ones((5, 5), np.uint8)

    mask = cv2.inRange(hsv, package_lower, package_upper)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < PACKAGE_MIN_AREA_PX or area > PACKAGE_MAX_AREA_PX:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        if (
            x <= 2
            or y <= 2
            or x + w >= image.shape[1] - 2
            or y + h >= image.shape[0] - 2
        ):
            continue

        M = cv2.moments(contour)
        if M['m00'] == 0:
            continue

        return (int(M['m10'] / M['m00']), int(M['m01'] / M['m00'])), (x, y, w, h)

    return None, None


def in_deck_zone(position):
    '''
    Description:    Check whether a base_link point lies where the parked eBot's
                    top deck can be.

    Args:
        position        (tuple):            (x, y, z) in base_link, metres.

    Returns:
        result          (bool):             True inside DECK_ZONE_MIN .. DECK_ZONE_MAX.
    '''
    return all(
        low <= value <= high
        for value, low, high in zip(position, DECK_ZONE_MIN, DECK_ZONE_MAX)
    )


##################### CLASS DEFINITION #######################

class Task3BPerception(Node):
    '''
    ___CLASS___

    Description:    Class which finds the ores on the conveyor and the ore package on the
                    eBot's deck in the RGB-D camera stream. Each detection is de-projected
                    to base_link, must stay within STABLE_THRESHOLD over STABLE_FRAMES
                    frames before it is confirmed, is broadcast as a TF (<type>_<id>, or
                    ore_package) and is listed on /detected_ores (latched JSON String).

                    The package is looked for only once the eBot is parked beside the arm
                    (/ebot_at_arm), and only inside the deck zone, so the package is never
                    taken for an ore or the reverse. Frames listed on /picked_ores are no
                    longer broadcast.
    '''

    def __init__(self) -> None:
        '''
        Description:    Initialise the Task3BPerception node, create all
                        ROS 2 subscribers, publishers, and the 10 Hz processing
                        timer.

        Args:

        Returns:
        '''
        super().__init__('task3b_perception')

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

        # The eBot is parked beside the arm with the package
        self.create_subscription(Bool, EBOT_AT_ARM_TOPIC, self.ebotatarmcb, latch_qos)
        self.ebot_at_arm = False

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
            f'Task 3B perception node started. '
            f'Waiting for {TOTAL_ORES} ore detections…'
        )

    # ── Logging helpers ───────────────────────────────────────────────────────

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
        Description:    Emit a team-prefixed SUCCESS-level log message using
                        INFO severity.

        Args:
            msg             (str):              The message body.

        Returns:
        '''
        self.get_logger().info(f'{self._PREFIX} [SUCCESS] {msg}')

    # ── Image / info callbacks ────────────────────────────────────────────────

    def colorimagecb(self, msg: Image) -> None:
        '''
        Description:    Convert and store the latest colour image from the
                        RealSense camera.

        Args:
            msg             (Image):            ROS 2 colour image message (BGR8).

        Returns:
        '''
        try:
            self.cv_image = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception as e:
            self._log_error(f'Colour CB: {e}')

    def depthimagecb(self, msg: Image) -> None:
        '''
        Description:    Convert and store the latest aligned depth image,
                        normalising uint16 millimetre values to float32 metres.

        Args:
            msg             (Image):            ROS 2 depth image message (aligned to colour).

        Returns:
        '''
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
        '''
        Description:    Unpack and cache the camera intrinsic parameters needed
                        for pixel-to-3D de-projection.

                        Extracts fx, fy, cx, cy from the 3×3 K matrix stored
                        as a flat array in msg.k.

        Args:
            msg             (CameraInfo):       ROS 2 camera-info message.

        Returns:
        '''
        self.cam_info = msg
        self.fx       = float(msg.k[0])
        self.fy       = float(msg.k[4])
        self.cx_cam   = float(msg.k[2])
        self.cy_cam   = float(msg.k[5])

    def pickedcb(self, msg: String) -> None:
        '''
        Description:    Remove a frame the manipulation node has successfully
                        picked from the confirmed set and observation buffer,
                        then republish the updated ore list.

                        Idempotent: repeated calls for the same frame are ignored.

        Args:
            msg             (String):           Frame name string from /picked_ores.

        Returns:
        '''
        frame = msg.data.strip()
        if frame and frame not in self._picked:
            self._picked.add(frame)
            if frame in self._confirmed:
                del self._confirmed[frame]
            if frame in self._obs:
                del self._obs[frame]
            self._publish_ore_list()
            self._log_info(f'Perception: {frame} removed (picked).')

    def ebotatarmcb(self, msg: Bool) -> None:
        '''
        Description:    Notes that the eBot is parked beside the arm with the
                        package, so the package search can start.

        Args:
            msg             (Bool):             True once task3B_planning has parked the eBot.

        Returns:
        '''
        if msg.data and not self.ebot_at_arm:
            self.ebot_at_arm = True
            self._log_info('eBot parked beside the arm: looking for the ore package.')

    def _pixel_to_base(self, cx: int, cy: int):
        '''
        Description:    De-project a pixel to base_link using the median depth around
                        it, exactly as the ore pipeline does.

        Args:
            cx              (int):              Pixel column.
            cy              (int):              Pixel row.

        Returns:
            result          (tuple | None):     (x, y, z) in base_link, or None without valid
                                                depth or transform.
        '''
        ps = 5
        patch = self.depth_image[
            max(0, cy - ps):min(self.depth_image.shape[0], cy + ps + 1),
            max(0, cx - ps):min(self.depth_image.shape[1], cx + ps + 1),
        ]
        valid = patch[np.isfinite(patch) & (patch > 0.05) & (patch < 5.0)]
        if valid.size == 0:
            return None
        depth_z = float(np.median(valid))

        pt_cam = PointStamped()
        pt_cam.header.stamp    = self.get_clock().now().to_msg()
        pt_cam.header.frame_id = self.cam_info.header.frame_id
        pt_cam.point.x = float((float(cx) - self.cx_cam) * depth_z / self.fx)
        pt_cam.point.y = float((float(cy) - self.cy_cam) * depth_z / self.fy)
        pt_cam.point.z = float(depth_z)
        try:
            tf = self.tf_buffer.lookup_transform(
                base_frame, pt_cam.header.frame_id, rclpy.time.Time()
            )
        except Exception as e:
            self._log_warn(f'TF lookup failed: {e}')
            return None
        pt_base = do_transform_point(pt_cam, tf)
        return (pt_base.point.x, pt_base.point.y, pt_base.point.z)

    def _process_package(self, display) -> None:
        '''
        Description:    Detects the ore package on the parked eBot's deck,
                        confirm it with the same stability filter as the ores,
                        broadcast the ore_package transform and add it to
                        /detected_ores.

        Args:
            display         (np.ndarray):       Debug image to annotate.

        Returns:
        '''
        if not self.ebot_at_arm or PACKAGE_FRAME in self._picked:
            return

        centroid, bbox = detect_package(self.cv_image)
        if centroid is None:
            return
        position = self._pixel_to_base(*centroid)
        if position is None or not in_deck_zone(position):
            return

        # Same stability filter as the ores
        buf = self._obs.setdefault(PACKAGE_FRAME, [])
        buf.append(position)
        if len(buf) > STABLE_FRAMES * 3:
            del buf[:-STABLE_FRAMES * 3]
        if len(buf) >= STABLE_FRAMES:
            recent = np.array(buf[-STABLE_FRAMES:])
            if np.all(np.max(recent, axis=0) - np.min(recent, axis=0) < STABLE_THRESHOLD):
                avg_x, avg_y, avg_z = recent.mean(axis=0)
                first = PACKAGE_FRAME not in self._confirmed
                self._confirmed[PACKAGE_FRAME] = {
                    'type': PACKAGE_FRAME,
                    'x': float(avg_x), 'y': float(avg_y), 'z': float(avg_z),
                }
                if first:
                    self._log_success(
                        f'[CONFIRMED] {PACKAGE_FRAME}: '
                        f'({avg_x:.3f}, {avg_y:.3f}, {avg_z:.3f})'
                    )
                    self._publish_ore_list()

        # Broadcast every cycle while it is on the parked eBot (CD marks)
        ts = TransformStamped()
        ts.header.stamp            = self.get_clock().now().to_msg()
        ts.header.frame_id         = base_frame
        ts.child_frame_id          = PACKAGE_FRAME
        ts.transform.translation.x = float(position[0])
        ts.transform.translation.y = float(position[1])
        ts.transform.translation.z = float(position[2])
        ts.transform.rotation.w    = 1.0
        self.tf_br.sendTransform(ts)

        bx, by, bw, bh = bbox
        confirmed = PACKAGE_FRAME in self._confirmed
        cv2.rectangle(display, (bx, by), (bx + bw, by + bh), (255, 0, 255), 3)
        cv2.putText(
            display,
            PACKAGE_FRAME if confirmed else f'{PACKAGE_FRAME} ?',
            (bx, max(25, by - 10)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55,
            (255, 0, 255) if confirmed else (0, 255, 255), 2, cv2.LINE_AA,
        )

    # ── Main processing timer (10 Hz) ─────────────────────────────────────────

    def process_image(self) -> None:
        '''
        Description:    Run one detection cycle: detect ores in the colour frame,
                        de-project centroids to base_link, update the stability
                        filter, broadcast TF transforms, and annotate the display.

                        Returns early if any required data (colour image, depth
                        image, camera intrinsics) is not yet available.
                        Per-frame ID assignment uses pixel-space nearest-neighbour
                        matching and resets each cycle.
                        The stability check requires STABLE_FRAMES consecutive
                        observations within STABLE_THRESHOLD metres before an ore
                        is added to _confirmed and /detected_ores.
                        TF transforms are broadcast every cycle regardless of
                        stability, as required for CD marking.

        Args:

        Returns:
        '''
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

            # Nothing on the eBot's deck is a conveyor ore
            if in_deck_zone((pt_base.point.x, pt_base.point.y, pt_base.point.z)):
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

        self._process_package(display)

        cv2.imshow('Ore Detection', display)
        cv2.waitKey(1)

    # ── Ore-list publisher ────────────────────────────────────────────────────

    def _publish_ore_list(self) -> None:
        '''
        Description:    Serialise the current confirmed ore set to JSON and
                        publish it on /detected_ores.

                        Published format:
                        [
                          { "frame": "azurite_ore_1",
                            "type":  "azurite_ore",
                            "x": 0.123, "y": -0.456, "z": 0.789 },
                          ...
                        ]
                        The topic uses a transient-local QoS so late subscribers
                        receive the most recent message on connection.

        Args:

        Returns:
        '''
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

        msg      = String()
        msg.data = json.dumps(ore_list)
        self.ore_list_pub.publish(msg)

        self._log_info(
            f'/detected_ores published: '
            f'{[o["frame"] for o in ore_list]}'
        )


##################### FUNCTION DEFINITION #######################

def main(args=None) -> None:
    '''
    Description:    Entry point: initialise rclpy, spin the perception node,
                    and clean up on exit.

    Args:
        args            (list):             Optional argument list passed to rclpy.init.

    Returns:
    '''
    rclpy.init(args=args)
    node = Task3BPerception()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        # Ctrl-C can shut ROS down mid-spin; only an error while ROS still runs is real
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
