from launch import LaunchDescription
from launch_ros.actions import Node
import os
def generate_launch_description():
    model = os.path.expanduser("~/models/face_landmarker.task")
    return LaunchDescription([
        Node(
            package="face_behavior_detector",
            executable="face_behavior_node",
            name="face_behavior_node",
            output="screen",
            parameters=[{
                "model_path": model,
                "brow_alert": 0.5,
                "enable_csv": True,
                "trend_short_s": 30.0,
                "trend_mid_s": 180.0,
                "trend_long_s": 900.0,
            }],
        ),
    ])
