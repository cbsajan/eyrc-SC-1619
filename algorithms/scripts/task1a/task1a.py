#!/usr/bin/env python3


'''
*****************************************************************************************
*
*                       ===============================================
*                              StrataCobot (SC) Theme (eYRC 2026-27)
*                       ===============================================
*
*  This script should be used to implement Task 1A of StrataCobot (SC) Theme (eYRC 2026-27).
*
*  This software is made available on an "AS IS WHERE IS BASIS".
*  Licensee/end user indemnifies and will keep e-Yantra indemnified from
*  any and all claim(s) that emanate from the use of the Software or
*  breach of the terms of this agreement.
*
*****************************************************************************************
'''

# Team ID:          1619
# Author List:      Sajan
# Filename:         ore_detector.py
# Functions:
#                   detect_ores, main
# Nodes:            Publishing Topics  - [ TF: <ore_type>_<id> ]
#                   Subscribing Topics - [ /camera/camera/color/image_raw,
#                                          /camera/camera/aligned_depth_to_color/image_raw,
#                                          /camera/camera/color/camera_info ]


################### IMPORT MODULES #######################

import rclpy
import sys
import cv2
import tf2_ros
import numpy as np

from rclpy.node import Node
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped, TransformStamped
from sensor_msgs.msg import CameraInfo, Image
from tf2_geometry_msgs import do_transform_point


##################### TASK CONSTANTS #######################

ore_types = [
    'azurite_ore',
    'malachite_ore',
    'vanadinite_ore'
]

color_topic = '/camera/camera/color/image_raw'
depth_topic = '/camera/camera/aligned_depth_to_color/image_raw'
camera_info_topic = '/camera/camera/color/camera_info'

base_frame = 'base_link'


##################### HSV THRESHOLDS #######################

azurite_lower = np.array([103, 60, 60], dtype=np.uint8)
azurite_upper = np.array([137, 255, 255], dtype=np.uint8)

malachite_lower = np.array([61, 146, 235], dtype=np.uint8)
malachite_upper = np.array([84, 255, 255], dtype=np.uint8)

vanadinite_lower_1 = np.array([160, 233, 169], dtype=np.uint8)
vanadinite_upper_1 = np.array([179, 255, 255], dtype=np.uint8)

vanadinite_lower_2 = np.array([0, 233, 169], dtype=np.uint8)
vanadinite_upper_2 = np.array([31, 255, 255], dtype=np.uint8)


##################### FUNCTION DEFINITIONS #######################

def detect_ores(image):
    '''
    Description:    Function to detect the coloured top faces of ores in a colour
                    image and return their centre pixels, types and bounding boxes.

    Args:

        image           (Image):    Input colour image frame received from the camera topic

    Returns:

        center_ore_list (list):     Centre pixel coordinates of every detected ore
        ore_type_list   (list):     Type of every detected ore
        bbox_list       (list):     Bounding box of every detected ore
    '''

    ############ Function VARIABLES ############

    center_ore_list = []
    ore_type_list = []
    bbox_list = []

    # Return empty detection lists when no valid image is available.
    if image is None:
        return center_ore_list, ore_type_list, bbox_list

    # Convert the input BGR image to HSV so that ore colours can be separated
    # using hue, saturation and brightness ranges.
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Use a small kernel to remove isolated pixels and close small gaps in
    # the detected ore regions.
    kernel = np.ones((5, 5), np.uint8)

    for ore_name in ore_types:

        ################ DETECT ORE COLOUR ################

        if ore_name == 'azurite_ore':
            mask = cv2.inRange(
                hsv,
                azurite_lower,
                azurite_upper
            )

        elif ore_name == 'malachite_ore':
            mask = cv2.inRange(
                hsv,
                malachite_lower,
                malachite_upper
            )

        else:
            # Vanadinite crosses the HSV hue boundary, so two masks are
            # combined to cover both sides of the hue range.
            mask1 = cv2.inRange(
                hsv,
                vanadinite_lower_1,
                vanadinite_upper_1
            )

            mask2 = cv2.inRange(
                hsv,
                vanadinite_lower_2,
                vanadinite_upper_2
            )

            mask = cv2.bitwise_or(mask1, mask2)

        ################ MORPHOLOGY ################

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            kernel
        )

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            kernel
        )

        ################ CONTOURS ################

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        contours = sorted(
            contours,
            key=cv2.contourArea,
            reverse=True
        )

        detected_count = 0

        for contour in contours:

            area = cv2.contourArea(contour)

            # Ignore small regions that are unlikely to represent an ore.
            if area < 150:
                continue

            ################ BOUNDING BOX ################

            x, y, width, height = cv2.boundingRect(contour)

            # Ignore detections touching the image boundary because only
            # partially visible regions should not be treated as complete ores.
            if (
                x <= 2
                or y <= 2
                or x + width >= image.shape[1] - 2
                or y + height >= image.shape[0] - 2
            ):
                continue

            # There are only two ores of each type in the task.
            if detected_count >= 2:
                break

            ################ CENTROID ################

            moments = cv2.moments(contour)

            if moments['m00'] == 0:
                continue

            center_x = int(
                moments['m10'] / moments['m00']
            )

            center_y = int(
                moments['m01'] / moments['m00']
            )

            ################ SAVE DETECTION ################

            center_ore_list.append(
                (center_x, center_y)
            )

            ore_type_list.append(ore_name)

            bbox_list.append(
                (x, y, width, height)
            )

            detected_count += 1

    return (
        center_ore_list,
        ore_type_list,
        bbox_list
    )


##################### CLASS DEFINITION #######################

class OreTF(Node):
    '''
    ___CLASS___

    Description:    Class which detects the ores in the cell, estimates their
                    three-dimensional positions and broadcasts a transform
                    for each detected ore.
    '''

    def __init__(self):
        '''
        Description:    Initialization of class OreTF
        '''

        super().__init__('ore_tf_publisher')

        ############ Topic SUBSCRIPTIONS ############

        self.color_cam_sub = self.create_subscription(
            Image,
            color_topic,
            self.colorimagecb,
            10
        )

        self.depth_cam_sub = self.create_subscription(
            Image,
            depth_topic,
            self.depthimagecb,
            10
        )

        self.cam_info_sub = self.create_subscription(
            CameraInfo,
            camera_info_topic,
            self.caminfocb,
            10
        )

        ############ Constructor VARIABLES/OBJECTS ############

        self.bridge = CvBridge()

        self.tf_buffer = tf2_ros.Buffer()

        self.listener = tf2_ros.TransformListener(
            self.tf_buffer,
            self
        )

        self.br = tf2_ros.TransformBroadcaster(self)

        ############ IMAGE VARIABLES ############

        self.cv_image = None
        self.depth_image = None
        self.cam_info = None

        self.fx = None
        self.fy = None
        self.cx = None
        self.cy = None

        ############ ID TRACKING ############

        # Store the most recently observed pixel position for each named ore.
        # This allows the same ore ID to be maintained across image frames.
        self.last_seen_positions = {
            ore_name: {}
            for ore_name in ore_types
        }

        ############ TIMER ############

        # Process the latest camera data repeatedly so that every ore transform
        # is broadcast continuously.
        self.timer = self.create_timer(
            0.1,
            self.process_image
        )

        ############ OUTPUT VARIABLES ############

        self.output_filename = 'ore_detection.png'

        self.get_logger().info(
            'Ore TF publisher started'
        )

    def depthimagecb(self, data):
        '''
        Description:    Callback function for the aligned depth camera topic.
                        Converts the received depth image to a CV2 image and
                        stores it in the node.

        Args:

            data            (Image):    Input depth image frame received from the
                                        aligned depth camera topic

        Returns:
        '''

        try:

            # Convert the ROS depth image without changing its original depth
            # representation.
            depth = self.bridge.imgmsg_to_cv2(
                data,
                desired_encoding='passthrough'
            )

            # Convert millimetres to metres when the camera publishes 16-bit
            # unsigned depth values.
            if depth.dtype == np.uint16:
                depth = depth.astype(
                    np.float32
                ) / 1000.0

            else:
                depth = depth.astype(
                    np.float32
                )

            self.depth_image = depth

        except Exception as error:

            self.get_logger().error(
                f'Depth conversion failed: {error}'
            )

    def colorimagecb(self, data):
        '''
        Description:    Callback function for the colour camera raw topic.
                        Converts the received image to BGR format and stores it.

        Args:

            data            (Image):    Input coloured raw image frame received
                                        from the image_raw camera topic

        Returns:
        '''

        try:

            # Convert the ROS colour image to the BGR format expected by OpenCV.
            self.cv_image = self.bridge.imgmsg_to_cv2(
                data,
                desired_encoding='bgr8'
            )

        except Exception as error:

            self.get_logger().error(
                f'Colour conversion failed: {error}'
            )

    def caminfocb(self, data):
        '''
        Description:    Callback function for the camera info topic. Stores the
                        camera calibration parameters required for deprojection.

        Args:

            data            (CameraInfo):    Camera calibration published by the camera

        Returns:
        '''

        self.cam_info = data

        # Read the focal lengths and principal point directly from the camera
        # calibration matrix instead of hard-coding camera parameters.
        self.fx = float(data.k[0])
        self.fy = float(data.k[4])
        self.cx = float(data.k[2])
        self.cy = float(data.k[5])

    def process_image(self):
        '''
        Description:    Timer function used to detect the ores, estimate their
                        three-dimensional positions and broadcast their transforms.

        Args:

        Returns:
        '''

        ############ CHECK DATA ############

        # Wait until colour image, depth image and camera calibration data
        # have all been received before processing a frame.
        if self.cv_image is None:
            return

        if self.depth_image is None:
            return

        if self.cam_info is None:
            return

        if self.fx is None or self.fy is None:
            return

        ############ DETECT ORES ############

        (
            center_ore_list,
            ore_type_list,
            bbox_list
        ) = detect_ores(self.cv_image)

        if len(center_ore_list) == 0:
            return

        ############ DISPLAY IMAGE ############

        display_image = self.cv_image.copy()

        ############ TRACKING ############

        # Keep track of IDs already assigned during this frame so that one
        # previously tracked ore cannot be assigned to two detections.
        assigned_ids = {
            ore_name: set()
            for ore_name in ore_types
        }

        ############ PROCESS EACH ORE ############

        for (
            (center_x, center_y),
            ore_name,
            bbox
        ) in zip(
            center_ore_list,
            ore_type_list,
            bbox_list
        ):

            x, y, width, height = bbox

            ############ DEPTH PATCH ############

            # Use a small neighbourhood around the centre pixel to obtain a
            # more stable depth measurement.
            patch_size = 5

            y1 = max(
                0,
                center_y - patch_size
            )

            y2 = min(
                self.depth_image.shape[0],
                center_y + patch_size + 1
            )

            x1 = max(
                0,
                center_x - patch_size
            )

            x2 = min(
                self.depth_image.shape[1],
                center_x + patch_size + 1
            )

            patch = self.depth_image[
                y1:y2,
                x1:x2
            ]

            ############ VALID DEPTH ############

            # Remove invalid, zero and unrealistic depth readings before
            # calculating the representative depth.
            valid_depth = patch[
                np.isfinite(patch)
                & (patch > 0.05)
                & (patch < 5.0)
            ]

            if valid_depth.size == 0:

                self.get_logger().warn(
                    f'No valid depth for {ore_name}'
                )

                continue

            ############ ROBUST DEPTH ############

            # The median reduces the effect of noisy depth pixels inside
            # the small measurement window.
            depth_z = float(
                np.median(valid_depth)
            )

            ############ PIXEL TO CAMERA ############

            # Deproject the image centre pixel and its depth into the camera
            # optical coordinate frame using the pinhole camera model.
            point_x = (
                (float(center_x) - self.cx)
                * depth_z
                / self.fx
            )

            point_y = (
                (float(center_y) - self.cy)
                * depth_z
                / self.fy
            )

            point_z = depth_z

            ############ POINT STAMPED ############

            optical_frame = self.cam_info.header.frame_id

            point_in_camera = PointStamped()

            point_in_camera.header.stamp = (
                self.get_clock().now().to_msg()
            )

            point_in_camera.header.frame_id = optical_frame

            point_in_camera.point.x = float(point_x)
            point_in_camera.point.y = float(point_y)
            point_in_camera.point.z = float(point_z)

            ############ CAMERA TO BASE ############

            try:

                # Transform the deprojected camera point into the required
                # base_link coordinate frame.
                transform = self.tf_buffer.lookup_transform(
                    base_frame,
                    optical_frame,
                    rclpy.time.Time()
                )

                point_in_base = do_transform_point(
                    point_in_camera,
                    transform
                )

            except Exception as error:

                self.get_logger().warn(
                    f'TF lookup failed: {error}'
                )

                continue

            ############ ID ASSIGNMENT ############

            existing_positions = self.last_seen_positions[
                ore_name
            ]

            best_id = None
            best_distance = float('inf')

            # Match the current detection to the nearest previously tracked
            # ore of the same type using pixel distance.
            for ore_id, previous_center in existing_positions.items():

                if ore_id in assigned_ids[ore_name]:
                    continue

                difference_x = (
                    center_x
                    - previous_center[0]
                )

                difference_y = (
                    center_y
                    - previous_center[1]
                )

                distance = (
                    difference_x * difference_x
                    + difference_y * difference_y
                )

                if distance < best_distance:

                    best_distance = distance
                    best_id = ore_id

            ############ NEW ID ############

            if best_id is None:

                best_id = 1

                while best_id in existing_positions:
                    best_id += 1

                # Only IDs 1 and 2 are valid because there are two ores of
                # each type in the task.
                if best_id > 2:
                    continue

            ############ SAVE TRACK ############

            assigned_ids[
                ore_name
            ].add(best_id)

            self.last_seen_positions[
                ore_name
            ][best_id] = (
                center_x,
                center_y
            )

            ############ TRANSFORM NAME ############

            child_frame = (
                f'{ore_name}_{best_id}'
            )

            ############ CREATE TRANSFORM ############

            transform_message = TransformStamped()

            transform_message.header.stamp = (
                self.get_clock().now().to_msg()
            )

            transform_message.header.frame_id = base_frame

            transform_message.child_frame_id = child_frame

            ############ POSITION ############

            # The task requires the measured position of the ore top face,
            # so the transformed camera position is used directly.
            transform_message.transform.translation.x = float(
                point_in_base.point.x
            )

            transform_message.transform.translation.y = float(
                point_in_base.point.y
            )

            transform_message.transform.translation.z = float(
                point_in_base.point.z
            )

            ############ ROTATION ############

            # Use an identity quaternion because only the ore translation
            # is required by the task.
            transform_message.transform.rotation.x = 0.0
            transform_message.transform.rotation.y = 0.0
            transform_message.transform.rotation.z = 0.0
            transform_message.transform.rotation.w = 1.0

            ############ PUBLISH TRANSFORM ############

            # Broadcast every detected ore on every processing cycle.
            self.br.sendTransform(
                transform_message
            )

            ############ DRAW BOUNDING BOX ############

            cv2.rectangle(
                display_image,
                (x, y),
                (
                    x + width,
                    y + height
                ),
                (0, 255, 0),
                3
            )

            ############ DRAW CENTRE ############

            cv2.circle(
                display_image,
                (center_x, center_y),
                5,
                (0, 0, 255),
                -1
            )

            ############ DRAW NAME ############

            label = (
                f'{ore_name}_{best_id}'
            )

            text_y = max(
                25,
                y - 10
            )

            cv2.putText(
                display_image,
                label,
                (x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
                cv2.LINE_AA
            )

            ############ LOG POSITION ############

            self.get_logger().info(
                f'{child_frame}: '
                f'x={point_in_base.point.x:.3f}, '
                f'y={point_in_base.point.y:.3f}, '
                f'z={point_in_base.point.z:.3f}'
            )

        ############ SAVE ANNOTATED FRAME ############

        cv2.imwrite(
            self.output_filename,
            display_image
        )

        ############ SHOW FRAME ############

        cv2.imshow(
            'Ore Detection',
            display_image
        )

        cv2.waitKey(1)


##################### FUNCTION DEFINITION #######################

def main(args=None):
    '''
    Description:    Main function which creates a ROS node and spins around for
                    the OreTF class to perform its task.

    Args:

        args            (list):      Command-line arguments passed to ROS 2

    Returns:
    '''

    rclpy.init(
        args=args
    )

    node = OreTF()

    try:

        # Keep the node active so that callbacks and the processing timer
        # continue to execute through ROS 2 DDS.
        rclpy.spin(node)

    except KeyboardInterrupt:

        pass

    finally:

        node.destroy_node()

        rclpy.shutdown()

        cv2.destroyAllWindows()


if __name__ == '__main__':

    main()
