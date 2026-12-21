#!/usr/bin/env python3


'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script should be used to implement Task 4A of StrataCobot (SC) Theme (eYRC 2026-27).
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
# Filename:         task4A_perception.py
# Functions:
#                   build_mask, detect_faces, dark_surround, face_point, main
# Nodes:            Publishing Topics  - [ /tf, /task4a/debug_image, /task4a/debug_mask ]
#                   Subscribing Topics - [ /camera/camera/color/image_raw,
#                                          /camera/camera/aligned_depth_to_color/image_raw,
#                                          /camera/camera/color/camera_info, /tf_static ]


################### IMPORT MODULES #######################

import cv2
import numpy as np
import rclpy
import tf2_ros

from cv_bridge import CvBridge
from geometry_msgs.msg import TransformStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image


##################### TASK CONSTANTS #######################

ORE_TYPES = ['azurite_ore', 'malachite_ore', 'vanadinite_ore']
MAX_PER_TYPE = 2

COLOR_TOPIC       = '/camera/camera/color/image_raw'
DEPTH_TOPIC       = '/camera/camera/aligned_depth_to_color/image_raw'
CAMERA_INFO_TOPIC = '/camera/camera/color/camera_info'
DEBUG_IMAGE_TOPIC = '/task4a/debug_image'
DEBUG_MASK_TOPIC  = '/task4a/debug_mask'
BASE_FRAME        = 'base_link'

PROCESS_PERIOD_S = 0.1    # detection rate
PUBLISH_PERIOD_S = 0.05   # transform rate, independent of detection

# HSV ranges, OpenCV scale (H 0-179). Room light spreads each colour, so the ranges are
# wide in S and V and kept apart in H. Each can be overridden at run time with a ROS
# parameter of the same name, e.g. -p azurite_hsv:="[95,90,40,130,255,255]".
DEFAULT_HSV = {
    'azurite_hsv':      [95, 90, 40, 130, 255, 255],
    'malachite_hsv':    [40, 70, 40, 90, 255, 255],
    'vanadinite_hsv':   [0, 110, 80, 22, 255, 255],
    'vanadinite_hsv_2': [170, 110, 80, 179, 255, 255],   # orange wraps past red
}

# A coloured face is a small, compact patch of known real size.
MIN_AREA_PX     = 60
MIN_FACE_AREA_M2 = 0.0004   # 2 cm × 2 cm
MAX_FACE_AREA_M2 = 0.0150   # ~12 cm × 12 cm
MIN_SOLIDITY    = 0.75
MAX_ASPECT      = 3.0
BORDER_PX       = 3

# Each ore is a black block, so the thin ring just outside a real face is mostly dark;
# orange ground, tape or a cable seen through a gap is not. 'surround_max_v' (a ROS
# parameter) is the darkest V that still counts as the block; raise it if the room light
# makes the black blocks read grey.
SURROUND_RING_PX      = 4
SURROUND_MAX_V        = 90
SURROUND_DARK_FRACTION = 0.5

# Depth: real depth is worst at the face edges, so only the eroded interior is used.
DEPTH_MIN_M     = 0.10
DEPTH_MAX_M     = 3.00
INTERIOR_ERODE_PX = 3
MIN_DEPTH_PIXELS  = 8

# Tracking in base_link: a detection joins the nearest track of its type within
# TRACK_GATE_M; the estimate is the per-axis median of the last TRACK_WINDOW points.
TRACK_GATE_M    = 0.05
TRACK_WINDOW    = 40
SETTLE_COUNT    = 10       # observations before a track is published
STALE_UNSETTLED_S = 3.0    # an unsettled track not seen for this long is dropped


##################### FUNCTION DEFINITION #######################

def build_mask(hsv, ranges):
    '''
    Description:    Threshold an HSV image with one or more ranges and clean the result.

    Args:
        hsv             (np.ndarray):       HSV image.
        ranges          (list):             [h_lo, s_lo, v_lo, h_hi, s_hi, v_hi] lists.

    Returns:
        mask            (np.ndarray):       Binary mask, 255 where the colour matches.
    '''
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for rng in ranges:
        lower = np.array(rng[:3], np.uint8)
        upper = np.array(rng[3:], np.uint8)
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lower, upper))
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def detect_faces(mask, image_shape):
    '''
    Description:    Find compact colour patches in a mask that could be an ore's face.

    Args:
        mask            (np.ndarray):       Binary colour mask.
        image_shape     (tuple):            Shape of the colour image.

    Returns:
        faces           (list):             (contour, bbox) for each candidate, largest first.
    '''
    height, width = image_shape[:2]
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    faces = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        area = cv2.contourArea(contour)
        if area < MIN_AREA_PX:
            break
        x, y, w, h = cv2.boundingRect(contour)
        if (x <= BORDER_PX or y <= BORDER_PX
                or x + w >= width - BORDER_PX or y + h >= height - BORDER_PX):
            continue
        hull_area = cv2.contourArea(cv2.convexHull(contour))
        if hull_area <= 0 or area / hull_area < MIN_SOLIDITY:
            continue
        if max(w, h) / max(1, min(w, h)) > MAX_ASPECT:
            continue
        faces.append((contour, (x, y, w, h)))
    return faces


def dark_surround(contour, value, max_v):
    '''
    Description:    Check that a face sits on a black block: most of the thin ring of pixels
                    just outside it must be darker than max_v.

    Args:
        contour         (np.ndarray):       Face contour in pixels.
        value           (np.ndarray):       V channel of the HSV image.
        max_v           (int):              Brightest V that still counts as dark.

    Returns:
        result          (bool):             True if the ring is mostly dark.
    '''
    face = np.zeros(value.shape, np.uint8)
    cv2.drawContours(face, [contour], -1, 255, cv2.FILLED)
    size = 2 * SURROUND_RING_PX + 1
    ring = cv2.dilate(face, np.ones((size, size), np.uint8)) & ~face
    ring_values = value[ring > 0]
    if ring_values.size == 0:
        return False
    return np.count_nonzero(ring_values < max_v) >= SURROUND_DARK_FRACTION * ring_values.size


def face_point(contour, depth, intrinsics):
    '''
    Description:    Deproject the interior of a face to camera coordinates and take the
                    median point, which ignores the noisy edges and stray depth pixels.

    Args:
        contour         (np.ndarray):       Face contour in pixels.
        depth           (np.ndarray):       Aligned depth image in metres.
        intrinsics      (tuple):            (fx, fy, cx, cy).

    Returns:
        result          (tuple | None):     ((x, y, z) in the optical frame, face area in m²),
                                            or None without enough valid depth.
    '''
    fx, fy, cx, cy = intrinsics
    face = np.zeros(depth.shape[:2], np.uint8)
    cv2.drawContours(face, [contour], -1, 255, cv2.FILLED)
    interior = cv2.erode(face, np.ones((3, 3), np.uint8), iterations=INTERIOR_ERODE_PX)
    if cv2.countNonZero(interior) < MIN_DEPTH_PIXELS:
        interior = face

    rows, cols = np.nonzero(interior)
    z = depth[rows, cols]
    valid = np.isfinite(z) & (z > DEPTH_MIN_M) & (z < DEPTH_MAX_M)
    if np.count_nonzero(valid) < MIN_DEPTH_PIXELS:
        return None
    rows, cols, z = rows[valid], cols[valid], z[valid]

    # Drop depth outliers (edge bleed, reflections) before taking the point
    z_med = np.median(z)
    keep = np.abs(z - z_med) < 0.02
    if np.count_nonzero(keep) >= MIN_DEPTH_PIXELS:
        rows, cols, z = rows[keep], cols[keep], z[keep]

    x = (cols - cx) * z / fx
    y = (rows - cy) * z / fy
    point = (float(np.median(x)), float(np.median(y)), float(np.median(z)))
    area_m2 = cv2.contourArea(contour) * (point[2] / fx) * (point[2] / fy)
    return point, area_m2


##################### CLASS DEFINITION #######################

class Track:
    '''
    ___CLASS___

    Description:    One physical ore followed over frames in base_link.
    '''

    def __init__(self, ore_type, point, stamp):
        '''
        Description:    Start a track from its first observation.

        Args:
            ore_type        (str):              Ore type name.
            point           (np.ndarray):       First (x, y, z) in base_link.
            stamp           (float):            Time of the observation, seconds.

        Returns:
        '''
        self.ore_type = ore_type
        self.points = [point]
        self.count = 1
        self.last_seen = stamp

    def estimate(self):
        '''
        Description:    Per-axis median of the recent observations.

        Args:

        Returns:
            result          (np.ndarray):       (x, y, z) in base_link.
        '''
        return np.median(np.array(self.points), axis=0)

    def add(self, point, stamp):
        '''
        Description:    Add an observation, keeping only the last TRACK_WINDOW.

        Args:
            point           (np.ndarray):       (x, y, z) in base_link.
            stamp           (float):            Time of the observation, seconds.

        Returns:
        '''
        self.points.append(point)
        if len(self.points) > TRACK_WINDOW:
            del self.points[0]
        self.count += 1
        self.last_seen = stamp

    @property
    def settled(self):
        '''
        Description:    Whether the track has enough observations to be published.

        Args:

        Returns:
            result          (bool):             True after SETTLE_COUNT observations.
        '''
        return self.count >= SETTLE_COUNT


class Task4APerception(Node):
    '''
    ___CLASS___

    Description:    Finds the six ores on the real arena in the RealSense stream, follows
                    each one over frames in base_link, and keeps broadcasting a settled
                    position of each ore's top face as <type>_<n>. Of the two ores of one
                    type, _1 is the one with the larger base_link y.
    '''

    _PREFIX = '[eYRC-1619]'

    def __init__(self) -> None:
        '''
        Description:    Create the subscriptions, publishers, parameters and timers.

        Args:

        Returns:
        '''
        super().__init__('task4a_perception')

        for name, value in DEFAULT_HSV.items():
            self.declare_parameter(name, value)
        self.declare_parameter('surround_max_v', SURROUND_MAX_V)
        self.declare_parameter('show_window', False)

        self.create_subscription(Image, COLOR_TOPIC, self.colorimagecb, qos_profile_sensor_data)
        self.create_subscription(Image, DEPTH_TOPIC, self.depthimagecb, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, CAMERA_INFO_TOPIC, self.caminfocb,
                                 qos_profile_sensor_data)
        self.debug_pub = self.create_publisher(Image, DEBUG_IMAGE_TOPIC, 1)
        self.mask_pub = self.create_publisher(Image, DEBUG_MASK_TOPIC, 1)

        self.bridge = CvBridge()
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.tf_br = tf2_ros.TransformBroadcaster(self)

        self.cv_image = None
        self.depth_image = None
        self.intrinsics = None
        self.optical_frame = None
        self.tracks = {name: [] for name in ORE_TYPES}
        self.published = {}
        self.reported = set()

        self.create_timer(PROCESS_PERIOD_S, self.process_image)
        self.create_timer(PUBLISH_PERIOD_S, self.publish_transforms)
        self._log_info('Task 4A perception started.')

    def _log_info(self, msg: str) -> None:
        '''
        Description:    Log at INFO with the team prefix.

        Args:
            msg             (str):              The message body.

        Returns:
        '''
        self.get_logger().info(f'{self._PREFIX} {msg}')

    def _log_warn(self, msg: str) -> None:
        '''
        Description:    Log at WARN with the team prefix, at most every 5 s.

        Args:
            msg             (str):              The message body.

        Returns:
        '''
        self.get_logger().warn(f'{self._PREFIX} {msg}', throttle_duration_sec=5.0)

    # ── Camera callbacks ──────────────────────────────────────────────────────

    def colorimagecb(self, msg: Image) -> None:
        '''
        Description:    Store the latest colour image as BGR.

        Args:
            msg             (Image):            Colour image.

        Returns:
        '''
        try:
            self.cv_image = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
            self.optical_frame = msg.header.frame_id or self.optical_frame
        except Exception as e:
            self._log_warn(f'Colour image: {e}')

    def depthimagecb(self, msg: Image) -> None:
        '''
        Description:    Store the latest aligned depth image in metres (the RealSense
                        sends 16-bit millimetres, the simulation 32-bit metres).

        Args:
            msg             (Image):            Aligned depth image.

        Returns:
        '''
        try:
            depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
            if depth.dtype == np.uint16:
                self.depth_image = depth.astype(np.float32) / 1000.0
            else:
                self.depth_image = depth.astype(np.float32)
        except Exception as e:
            self._log_warn(f'Depth image: {e}')

    def caminfocb(self, msg: CameraInfo) -> None:
        '''
        Description:    Store the real camera's intrinsics.

        Args:
            msg             (CameraInfo):       Camera calibration.

        Returns:
        '''
        self.intrinsics = (float(msg.k[0]), float(msg.k[4]), float(msg.k[2]), float(msg.k[5]))
        if not self.optical_frame:
            self.optical_frame = msg.header.frame_id

    # ── Detection ─────────────────────────────────────────────────────────────

    def _ranges(self, ore_type):
        '''
        Description:    HSV ranges of one ore type, from the parameters.

        Args:
            ore_type        (str):              Ore type name.

        Returns:
            result          (list):             HSV range lists.
        '''
        key = ore_type.replace('_ore', '_hsv')
        ranges = [list(self.get_parameter(key).value)]
        if ore_type == 'vanadinite_ore':
            ranges.append(list(self.get_parameter('vanadinite_hsv_2').value))
        return ranges

    def process_image(self) -> None:
        '''
        Description:    One detection cycle: threshold each colour, deproject each face
                        to base_link and feed it to the tracks.

        Args:

        Returns:
        '''
        if self.cv_image is None or self.depth_image is None or self.intrinsics is None:
            return
        image, depth = self.cv_image, self.depth_image
        if image.shape[:2] != depth.shape[:2]:
            self._log_warn('Colour and depth sizes differ; waiting for aligned depth.')
            return
        try:
            to_base = self.tf_buffer.lookup_transform(
                BASE_FRAME, self.optical_frame, rclpy.time.Time())
        except Exception as e:
            self._log_warn(f'No transform {BASE_FRAME} <- {self.optical_frame}: {e}')
            return
        rotation, translation = self._matrix(to_base)

        now = self.get_clock().now().nanoseconds * 1e-9
        hsv = cv2.cvtColor(cv2.GaussianBlur(image, (5, 5), 0), cv2.COLOR_BGR2HSV)
        display = image.copy()
        all_masks = np.zeros(image.shape[:2], np.uint8)
        surround_max_v = int(self.get_parameter('surround_max_v').value)

        for ore_type in ORE_TYPES:
            mask = build_mask(hsv, self._ranges(ore_type))
            all_masks = cv2.bitwise_or(all_masks, mask)
            for contour, (x, y, w, h) in detect_faces(mask, image.shape):
                if not dark_surround(contour, hsv[:, :, 2], surround_max_v):
                    continue
                result = face_point(contour, depth, self.intrinsics)
                if result is None:
                    continue
                point_cam, area_m2 = result
                if not MIN_FACE_AREA_M2 <= area_m2 <= MAX_FACE_AREA_M2:
                    continue
                point = rotation @ np.array(point_cam) + translation
                self._update_tracks(ore_type, point, now)
                cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)

        self._prune(now)
        self._assign_names()
        self._draw(display)
        self._publish_debug(display, all_masks)

    @staticmethod
    def _matrix(transform):
        '''
        Description:    Rotation matrix and translation of a TransformStamped.

        Args:
            transform       (TransformStamped): Transform to convert.

        Returns:
            result          (tuple):            (3×3 rotation, 3-vector translation).
        '''
        q = transform.transform.rotation
        t = transform.transform.translation
        x, y, z, w = q.x, q.y, q.z, q.w
        rotation = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ])
        return rotation, np.array([t.x, t.y, t.z])

    def _update_tracks(self, ore_type, point, now):
        '''
        Description:    Add a detection to the nearest track of its type, or start one.

        Args:
            ore_type        (str):              Ore type name.
            point           (np.ndarray):       (x, y, z) in base_link.
            now             (float):            Current time, seconds.

        Returns:
        '''
        best, best_dist = None, TRACK_GATE_M
        for track in self.tracks[ore_type]:
            dist = float(np.linalg.norm(track.estimate() - point))
            if dist < best_dist:
                best, best_dist = track, dist
        if best is None:
            self.tracks[ore_type].append(Track(ore_type, point, now))
        else:
            best.add(point, now)

    def _prune(self, now):
        '''
        Description:    Drop unsettled tracks that stopped being seen (glints, passing
                        hands). Settled tracks stay, so an ore hidden for a moment keeps
                        its transform.

        Args:
            now             (float):            Current time, seconds.

        Returns:
        '''
        for ore_type in ORE_TYPES:
            self.tracks[ore_type] = [
                t for t in self.tracks[ore_type]
                if t.settled or now - t.last_seen < STALE_UNSETTLED_S
            ]

    def _assign_names(self):
        '''
        Description:    Name the two best-supported settled tracks of each type, _1 being
                        the one with the larger y in base_link.

        Args:

        Returns:
        '''
        published = {}
        for ore_type in ORE_TYPES:
            settled = [t for t in self.tracks[ore_type] if t.settled]
            best = sorted(settled, key=lambda t: t.count, reverse=True)[:MAX_PER_TYPE]
            best.sort(key=lambda t: t.estimate()[1], reverse=True)
            for index, track in enumerate(best, start=1):
                name = f'{ore_type}_{index}'
                published[name] = track.estimate()
                if name not in self.reported:
                    self.reported.add(name)
                    x, y, z = published[name]
                    self._log_info(f'Settled {name}: ({x:.3f}, {y:.3f}, {z:.3f})')
        self.published = published

    # ── Output ────────────────────────────────────────────────────────────────

    def publish_transforms(self) -> None:
        '''
        Description:    Broadcast every settled ore, all the time the node runs.

        Args:

        Returns:
        '''
        stamp = self.get_clock().now().to_msg()
        messages = []
        for name, (x, y, z) in self.published.items():
            ts = TransformStamped()
            ts.header.stamp = stamp
            ts.header.frame_id = BASE_FRAME
            ts.child_frame_id = name
            ts.transform.translation.x = float(x)
            ts.transform.translation.y = float(y)
            ts.transform.translation.z = float(z)
            ts.transform.rotation.w = 1.0
            messages.append(ts)
        if messages:
            self.tf_br.sendTransform(messages)

    def _draw(self, display):
        '''
        Description:    Label each published ore on the debug image.

        Args:
            display         (np.ndarray):       Image to draw on.

        Returns:
        '''
        if self.intrinsics is None:
            return
        try:
            to_cam = self.tf_buffer.lookup_transform(
                self.optical_frame, BASE_FRAME, rclpy.time.Time())
        except Exception:
            return
        rotation, translation = self._matrix(to_cam)
        fx, fy, cx, cy = self.intrinsics
        for name, point in self.published.items():
            x, y, z = rotation @ point + translation
            if z <= 0:
                continue
            u, v = int(fx * x / z + cx), int(fy * y / z + cy)
            cv2.circle(display, (u, v), 5, (0, 0, 255), -1)
            cv2.putText(display, name, (u + 6, v - 6), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 255, 255), 2, cv2.LINE_AA)

    def _publish_debug(self, display, mask):
        '''
        Description:    Publish the annotated image and the combined colour mask (viewable
                        in RViz or rqt_image_view), and show a window if asked to.

        Args:
            display         (np.ndarray):       Annotated colour image.
            mask            (np.ndarray):       Combined colour mask.

        Returns:
        '''
        self.debug_pub.publish(self.bridge.cv2_to_imgmsg(display, 'bgr8'))
        self.mask_pub.publish(self.bridge.cv2_to_imgmsg(mask, 'mono8'))
        if self.get_parameter('show_window').value:
            cv2.imshow('Task 4A', display)
            cv2.waitKey(1)


##################### FUNCTION DEFINITION #######################

def main(args=None) -> None:
    '''
    Description:    Entry point: initialise rclpy, spin the perception node, and clean up.

    Args:
        args            (list):             Optional argument list passed to rclpy.init.

    Returns:
    '''
    rclpy.init(args=args)
    node = Task4APerception()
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
