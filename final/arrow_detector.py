
#!/usr/bin/env python3

# Logan Purkiss and Mopel Kitele

# Receive compressed camera images from the TurtleBot.
# Perform ResNet18 inference upon receiving a classification request.
# Return an integer corresponding to the detected sign.

import os
import time
import numpy as np
import cv2
import rclpy

from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from final.srv import DetectArrow

from rclpy.qos import (
    QoSProfile,
    QoSDurabilityPolicy,
    QoSReliabilityPolicy,
    QoSHistoryPolicy
)


class ArrowDetector(Node):

    def __init__(self):

        # Initialize the ROS2 node.
        super().__init__('arrow_detector')

        # Initialize the latest camera frame and reception timestamp.
        self.current_frame = None
        self.frame_timestamp = None

        # Declare the maximum acceptable camera frame age in seconds.
        self.declare_parameter('max_frame_age', 1.0)

        # Retrieve the maximum frame age parameter.
        self.max_frame_age = float(
            self.get_parameter('max_frame_age').value
        )

        # Initialize ResNet18 once during node startup.
        self.model = initialize_model()

        # Configure QoS for low-latency camera image acquisition.
        image_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=1
        )

        # Subscribe to compressed images transmitted by the TurtleBot.
        self.image_subscriber = self.create_subscription(
            CompressedImage,
            '/image_raw/compressed',
            self.image_callback,
            image_qos
        )

        # Create the custom sign classification service.
        self.image_service = self.create_service(
            DetectArrow,
            '/detect_arrow',
            self.image_service_callback
        )

        # Confirm successful node and model initialization.
        self.get_logger().info(
            "ArrowDetector node has been started."
        )

    def image_callback(self, msg):

        # Convert the compressed image message into a NumPy array.
        np_arr = np.frombuffer(msg.data, np.uint8)

        # Decode the compressed image into a BGR image.
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        # Discard images that could not be decoded.
        if frame is None:
            return

        # Store the latest successfully decoded camera frame.
        self.current_frame = frame

        # Record the local reception time of the camera frame.
        self.frame_timestamp = time.monotonic()

    # Sign classification and corresponding navigation actions:
    # -1 = unsuccessful inference (Retry classification)
    #  0 = empty wall (Search for a valid sign)
    #  1 = left arrow (Turn left 90 degrees)
    #  2 = right arrow (Turn right 90 degrees)
    #  3 = do not enter (Turn 180 degrees)
    #  4 = stop sign (Turn 180 degrees)
    #  5 = goal sign (Terminate navigation)

    def image_service_callback(self, request, response):

        # Default to an unsuccessful classification response.
        response.class_id = -1
        response.success = False

        # Ensure that a camera image has been received.
        if self.current_frame is None:

            # Report that no camera image is available.
            self.get_logger().warn("No image received yet.")

            # Return the unsuccessful classification response.
            return response

        # Calculate the elapsed time since the latest image arrived.
        frame_age = time.monotonic() - self.frame_timestamp

        # Reject stale images to prevent outdated navigation decisions.
        if frame_age > self.max_frame_age:

            # Report the age of the stale camera frame.
            self.get_logger().warn(
                f"Camera frame is stale: {frame_age:.2f} seconds."
            )

            # Return the unsuccessful classification response.
            return response

        try:

            # Perform inference using the model loaded during startup.
            prediction = predict(self.model, self.current_frame)

            # Verify that the prediction belongs to a valid class.
            if not 0 <= prediction <= 5:

                # Report the invalid classification.
                self.get_logger().error(
                    f"Invalid prediction: {prediction}"
                )

                # Return the unsuccessful classification response.
                return response

            # Populate the response with the predicted class.
            response.class_id = int(prediction)

            # Indicate that inference completed successfully.
            response.success = True

            # Log the detected sign for navigation debugging.
            self.get_logger().info(
                f"Detected sign: {response.class_id}"
            )

        except Exception as error:

            # Report inference failures without terminating the node.
            self.get_logger().error(
                f"ResNet18 inference failed: {error}"
            )

        # Return the classification result to the navigation controller.
        return response


# ----------------------------------------------------------------------
# ResNet18 Model Initialization
# ----------------------------------------------------------------------

def initialize_model(model_path=None):
    """
    Initialize and return the trained model.

    Args:
        model_path: Path to the pretrained ONNX model file.

    Returns:
        model: The initialized neural network.
    """

    # Resolve the default model path relative to this Python script.
    if model_path is None:
        model_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            'signs_resnet18.onnx'
        )

    # Load the pretrained ResNet18 ONNX model.
    model = cv2.dnn.readNetFromONNX(model_path)

    # Return the initialized neural network.
    return model


# ----------------------------------------------------------------------
# ResNet18 Image Classification
# ----------------------------------------------------------------------

def predict(model, image):
    """
    Perform inference on a single image.

    Args:
        model: Model returned by initialize_model().
        image: Input image represented as a NumPy array.

    Returns:
        int: Predicted class label.
    """

    # Define the ImageNet normalization mean.
    mean = np.array([0.485, 0.456, 0.406], np.float32)

    # Define the ImageNet normalization standard deviation.
    std = np.array([0.229, 0.224, 0.225], np.float32)

    # Define the ResNet18 input image dimensions.
    W, H = 224, 168

    # Resize the image and convert it from BGR to RGB.
    img = cv2.cvtColor(
        cv2.resize(
            image,
            (W, H),
            interpolation=cv2.INTER_AREA
        ),
        cv2.COLOR_BGR2RGB
    )

    # Normalize the image and convert it from HWC to NCHW format.
    blob = (
        (img.astype(np.float32) / 255.0 - mean) / std
    ).transpose(2, 0, 1)[None]

    # Provide the preprocessed tensor to the neural network.
    model.setInput(blob)

    # Perform inference and select the class with the highest score.
    prediction = int(np.argmax(model.forward()))

    # Return the predicted integer classification.
    return prediction


# ----------------------------------------------------------------------
# ROS2 Node Execution
# ----------------------------------------------------------------------

def main(args=None):

    # Initialize the ROS2 communication infrastructure.
    rclpy.init(args=args)

    # Initialize the arrow detector reference.
    arrow_detector = None

    try:

        # Create the arrow detector and initialize ResNet18.
        arrow_detector = ArrowDetector()

        # Process incoming camera messages and service requests.
        rclpy.spin(arrow_detector)

    except KeyboardInterrupt:

        # Allow graceful termination using Ctrl+C.
        pass

    finally:

        # Destroy the node if initialization was successful.
        if arrow_detector is not None:
            arrow_detector.destroy_node()

        # Shut down the ROS2 communication infrastructure.
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':

    # Execute the main function.
    main()
