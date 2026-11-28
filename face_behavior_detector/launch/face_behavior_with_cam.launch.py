from launch import LaunchDescription
from launch_ros.actions import Node
import os
def generate_launch_description():
    model = os.path.expanduser("~/models/face_landmarker.task")
    return LaunchDescription([
        Node(
            package="usb_cam",
            executable="usb_cam_node_exe",
            name="usb_cam",
            output="screen",
            parameters=[{
                "video_device": "/dev/video0",
                "image_width": 640,
                "image_height": 480,
                "pixel_format": "mjpeg2rgb",
                "framerate": 30.0,
            }],
        ),
        Node(
            package="face_behavior_detector",
            executable="face_behavior_node",
            name="face_behavior_node",
            output="screen",
            parameters=[{
                "model_path": model,
                "brow_alert": 0.5,
                "enable_csv": True,
            }],
        ),
    ])
