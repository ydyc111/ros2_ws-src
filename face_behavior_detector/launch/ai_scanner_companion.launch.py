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

    # ---------- 笔记57：扫描仪参数（与 test_scanner_camera.py 滑块一一对应） ----------
    # ⚠️ 下面这组数字是我的桌面环境（白页面 + 黑色鼠标垫 + 3500K 台灯）实测值。
    #    请换成你自己拖滑块停下的位置，不要直接照抄。
    scanner_params = {
        # ---- 模型 / 触发 ----
        "api_key": dashscope_key,
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen3-vl-plus",
        "stagnation_time_s": 30.0,          # 保持笔记56的 30s，与对话节点节奏一致
        "page_turn_diff_threshold": 8.0,    # 保持笔记56的 8.0，翻页灵敏度不变

        # ---- 扫描仪算法（笔记57新增） ----
        "canny_low": 60,                    # 滑块 canny_low
        "canny_high": 180,                  # 滑块 canny_high
        "approx_ratio": 0.02,               # 四边形拟合系数
        "min_area_ratio": 0.18,             # 轮廓最小面积占比（0.15 偶尔吃桌垫边缘）
        "proc_width": 640,                  # 摄像头 640 宽输出，此值=不降采样，正好
        "block_size": 25,                   # 滑块 blockSize（内部自动取奇数）
        "threshold_c": 13,                  # 滑块 C
        "corners_cache_ttl": 1.5,           # 角点缓存 TTL，防手抖画面横跳
    }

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
        # ================================================================
        # 笔记57：视觉解析节点
        #   原 book_reader_agent  →  book_scanner_agent
        #   执行的是"扫描仪流水线"：透视矫正 + 自适应二值化后再喂给 VLM
        #   输出主题 /book_reader_image 与 /ros_piper/speak 保持不变，
        #   TTS 和对话节点完全不用改。
        # ================================================================
        Node(
            package="face_behavior_detector",
            executable="book_scanner_agent",   # ← 笔记57 的新可执行名
            name="book_scanner_agent",         # ← 节点名同步改
            output="screen",
            parameters=[scanner_params],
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
