#!/usr/bin/env python3

# Take in camera data
# If told to process image, then process image using resnet model and return a number 0-5 corresponding to which thing you saw.

# Logan Purkiss and Mopel Kitele
import os
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from cv_bridge import CvBridge
from sensor_msgs.msg import CompressedImage
from interfaces.srv import ClassifyArrow
from rclpy.qos import (
QoSProfile,
QoSDurabilityPolicy,
QoSReliabilityPolicy,
QoSHistoryPolicy
)
from ament_index_python.packages import get_package_share_directory

class ArrowDetector(Node):

    def __init__(self):
        super().__init__('arrow_detector')

        self._bridge = CvBridge()

        model_path = os.path.join(
            get_package_share_directory('final_computer'),
            'model',
            'signs_resnet18.onnx'
        )

        self.model = initialize_model(model_path)  # Initialize the model once during node initialization

        image_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=1
        )

        # Create a subscriber for the image topic
        self.image_subscriber = self.create_subscription(
            CompressedImage,
            '/image_raw/compressed',
            self.image_callback,
            image_qos
        )

        # Create a service for the number corresponding to the detected object
        self.image_service = self.create_service(
            ClassifyArrow,
            '/classify_arrow',
            self.image_service_callback
        )

        self.get_logger().info("ArrowDetector node has been started.")

    def image_callback(self, msg):
        # Convert the compressed image message to a numpy array
        np_arr = np.frombuffer(msg.data, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None:
            return

        self.current_frame = frame

        # Display image feed
        img = CvBridge().compressed_imgmsg_to_cv2(msg, "bgr8")
        cv2.imshow("camera feed", img)
		# Cause a slight delay so image is displayed
        self._user_input=cv2.waitKey(50) #Use OpenCV keystroke grabber for delay.


    # If the service is called, process the current frame and return a number corresponding to the detected object
    # 1 = left arrow (Turn left 90)
    # 2 = right arrow (Turn right 90)
    # 3 = u turn arrow (Turn left 180)
    # 4 = stop sign (Stop)
    # 5 = goal sign (End)
    # 0 = nothing detected (Rerun? or do something idk)
    def image_service_callback(self, request, response):
        if not hasattr(self, 'current_frame'):
            self.get_logger().warn("No image received yet.")
            response.number = 0
            return response

        # Process the current frame using the model
        model = self.model  # Use the initialized model
        prediction = predict(model, self.current_frame)

        # Return the prediction as an int
        response.number = int(prediction)
        predicted_class = {
            0: "Nothing detected",
            1: "Left arrow",
            2: "Right arrow",
            3: "U-turn arrow",
            4: "Stop sign",
            5: "Goal sign"
        }.get(prediction, "Unknown class")
        self.get_logger().info(f"Predicted class: {predicted_class}")
        return response

#----------------------------------------------------------------------------------------------------------------------------------------------

# initialize the model and return it
def initialize_model(model_path=None):
    """
    Initialize and return your trained model.
    You MUST modify this function to load and/or construct your model.
    DO NOT change the function name or its input/output.
    
    Args:
        model_path: The path to your pretrained model file (if one is needed).
    Returns:
        model: Your trained model.
    """

    if model_path is None:
        model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'signs_resnet18.onnx')

    model = cv2.dnn.readNetFromONNX(model_path)

    return model

# Run model on a single image and return the predicted class label    
def predict(model, image):
    """
    Run inference on a single image using your model.
    You MUST modify this function to perform prediction.
    DO NOT change the function signature.
    
    Args:
        model: The model object returned by initialize_model().
        image: The input image (as a NumPy array) to classify.
    
    Returns:
        int: The predicted class label.
    """

    mean = np.array([0.485, 0.456, 0.406], np.float32) # ImageNet normalization mean
    std = np.array([0.229, 0.224, 0.225], np.float32) # ImageNet normalization std
    W, H = 224, 168 # Width and Height of the input images for resnet18
    img = cv2.cvtColor(cv2.resize(image, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) # Resize Image and put in RGB
    blob = ((img.astype(np.float32) / 255.0 - mean) / std).transpose(2, 0, 1)[None] # Transform the data to what Resnet18 wants
    model.setInput(blob)
    prediction = int(np.argmax(model.forward()))
    return prediction

def main(args=None):
    rclpy.init(args=args)
    arrow_detector = ArrowDetector()
    try:
        rclpy.spin(arrow_detector)
    except KeyboardInterrupt:
        pass
    finally:
        arrow_detector.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()