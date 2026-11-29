from launch import LaunchDescription
from launch_ros.actions import Node
import os

def generate_launch_description():
    model = os.path.expanduser("~/models/face_landmarker.task")
    return LaunchDescription([
        # 1. 启动摄像头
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
        # 2. 启动面部分析节点更新renew
        Node(
            package="face_behavior_detector",
            executable="face_behavior_node_renew",
            name="face_behavior_node_renew",
            output="screen",
            parameters=[{
                "model_path": model,
                "brow_alert": 0.5,
                "enable_csv": True,
            }],
        ),
        # 3. 启动 rqt_image_view 看图工具
        Node(
            package="rqt_image_view",
            executable="rqt_image_view",
            name="rqt_image_view",
            output="screen",
            # 传入命令行参数，让它自动订阅并显示 /face_behavior_image 话题
            arguments=["/face_behavior_image"],
        ),
    ])
