from launch import LaunchDescription
from launch_ros.actions import Node
import os
def generate_launch_description():
    # 获取模型路径
    model_path = os.path.expanduser("~/models/face_landmarker.task")
    
    return LaunchDescription([
        # 1. 摄像头 (开启 640x480 保证书本清晰度)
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
        # 2. 面部情绪节点
        Node(
            package="face_behavior_detector",
            executable="face_behavior_node",
            name="face_behavior_node",
            output="screen",
            parameters=[{
                "model_path": model_path,
                "enable_csv": True
            }],
        ),
        # 3. 视线追踪节点
        Node(
            package="gaze_attention",
            executable="gaze_attention_node",
            name="gaze_attention_node",
            output="screen",
            parameters=[{
                "model_path": model_path,
            }],
        ),
        # 4. TTS 语音合成节点
        Node(
            package="face_behavior_detector",
            executable="piper_tts_node",
            name="piper_tts_node",
            output="screen",
        ),
        # 5. 画面拼接节点
        Node(
            package="face_behavior_detector",
            executable="stitch_node",
            name="stitch_node",
            output="screen",
        ),
        # 6. rqt_image_view 看图工具，自动订阅拼接后的话题
        Node(
            package="rqt_image_view",
            executable="rqt_image_view",
            name="rqt_image_view",
            output="screen",
            arguments=["/combined_image"],
        ),
    ])
