from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import LogInfo
import os


def generate_launch_description():
    dashscope_key = os.environ.get("DASHSCOPE_API_KEY", "")
    deepseek_key = os.environ.get("DEEPSEEK_API_KEY", "")

    log_msgs = []
    if not dashscope_key:
        log_msgs.append(LogInfo(msg="⚠️ 警告: 未检测到 DASHSCOPE_API_KEY，视觉解析将无法工作！"))
    else:
        log_msgs.append(LogInfo(msg="✅ 成功检测到 DASHSCOPE_API_KEY"))

    if deepseek_key:
        dialog_key = deepseek_key
        dialog_base_url = "https://api.deepseek.com"
        # deepseek-chat 已弃用，改用 deepseek-v4-flash
        dialog_model = "deepseek-v4-flash"
        log_msgs.append(LogInfo(msg="✅ 对话模型: DeepSeek (deepseek-v4-flash)"))
    elif dashscope_key:
        dialog_key = dashscope_key
        dialog_base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        dialog_model = "qwen-turbo"
        log_msgs.append(LogInfo(msg="⚠️ 未检测到 DEEPSEEK_API_KEY，对话 fallback 到通义千问 (qwen-turbo)"))
    else:
        dialog_key = ""
        dialog_base_url = "https://api.deepseek.com"
        dialog_model = "deepseek-v4-flash"
        log_msgs.append(LogInfo(msg="❌ 未检测到任何对话 API Key，语音问答将不可用！"))

    return LaunchDescription([
        *log_msgs,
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
                "framerate": 15.0,
                "auto_exposure": 1,
                "exposure_time_absolute": 150,
            }],
        ),
        Node(
            package="face_behavior_detector",
            executable="book_reader_agent",
            name="book_reader_agent",
            output="screen",
            parameters=[{
                "api_key": dashscope_key,
                "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
                # 关键修正：qwen-vl-max -> qwen3-vl-plus
                "model": "qwen3-vl-plus",
                "stagnation_time_s": 30.0,
                "page_turn_diff_threshold": 8.0,
            }],
        ),
        Node(
            package="face_behavior_detector",
            executable="book_dialog_node",
            name="book_dialog_node",
            output="screen",
            parameters=[{
                "api_key": dialog_key,
                "base_url": dialog_base_url,
                "model": dialog_model,
                "mic_device": 0,
            }],
        ),
        Node(
            package="face_behavior_detector",
            executable="piper_tts_node",
            name="piper_tts_node",
            output="screen",
        ),
        Node(
            package="rqt_image_view",
            executable="rqt_image_view",
            name="rqt_view_raw",
            output="screen",
            arguments=["/image_raw"],
        ),
        Node(
            package="rqt_image_view",
            executable="rqt_image_view",
            name="rqt_view_book",
            output="screen",
            arguments=["/book_reader_image"],
        ),
    ])
