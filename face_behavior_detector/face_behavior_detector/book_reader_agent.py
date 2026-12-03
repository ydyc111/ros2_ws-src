#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""book_reader_agent.py -- 书本停滞检测与多模态解析（模型名已更新）"""

import os
import json
import time
import base64
import threading
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge
from openai import OpenAI
from PIL import Image as PILImage, ImageDraw, ImageFont


class BookReaderAgent(Node):
    def __init__(self):
        super().__init__("book_reader_agent")

        self.declare_parameter("api_key", os.environ.get("DASHSCOPE_API_KEY", ""))
        self.declare_parameter("base_url", "https://dashscope.aliyuncs.com/compatible-mode/v1")
        # 关键修正：qwen-vl-max 已不可用，改用 qwen3-vl-plus
        self.declare_parameter("model", "qwen3-vl-plus")
        self.declare_parameter("stagnation_time_s", 30.0)
        self.declare_parameter("page_turn_diff_threshold", 8.0)

        self.api_key = self.get_parameter("api_key").value
        self.base_url = self.get_parameter("base_url").value
        self.model = self.get_parameter("model").value
        self.stagnation_time = float(self.get_parameter("stagnation_time_s").value)
        self.page_turn_diff_threshold = float(self.get_parameter("page_turn_diff_threshold").value)

        self.client = None
        if self.api_key:
            try:
                self.client = OpenAI(
                    api_key=self.api_key,
                    base_url=self.base_url,
                    timeout=30.0,
                    max_retries=1,
                )
                self.get_logger().info(f"✅ VLM 客户端就绪: {self.base_url} / {self.model}")
            except Exception as e:
                self.get_logger().error(f"❌ VLM 客户端初始化失败: {e}")
        else:
            self.get_logger().error("❌ 未设置 DASHSCOPE_API_KEY，视觉解析将不可用！")

        self.bridge = CvBridge()
        self.latest_frame = None
        self.analyze_frame = None

        self.is_processing = False
        self.last_center_roi = None
        self.static_start_time = time.time()
        self.has_analyzed_current_page = False
        self.latest_reply_text = "等待解析书本...\n(请将书本居中放置)"

        self.font_path = "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"
        if not os.path.exists(self.font_path):
            self.font_path = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"

        self.create_subscription(Image, "/image_raw", self.cb_image, 10)
        self.pub_tts = self.create_publisher(String, "/ros_piper/speak", 10)
        self.pub_context = self.create_publisher(String, "/book_context", 10)
        self.pub_book_img = self.create_publisher(Image, "/book_reader_image", 10)

        self.create_timer(1.0, self.check_stagnation)
        self.get_logger().info(
            f"📖 视觉解析节点就绪（stagnation={self.stagnation_time}s, "
            f"diff_threshold={self.page_turn_diff_threshold}）..."
        )

    def cb_image(self, msg: Image):
        self.latest_frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

    def check_stagnation(self):
        if self.is_processing or self.latest_frame is None:
            return

        now = time.time()
        h, w = self.latest_frame.shape[:2]
        cy1, cy2 = int(h * 0.3), int(h * 0.7)
        cx1, cx2 = int(w * 0.3), int(w * 0.7)
        center_roi = cv2.cvtColor(self.latest_frame[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2GRAY)
        center_roi = cv2.GaussianBlur(center_roi, (21, 21), 0)

        if self.last_center_roi is None:
            self.last_center_roi = center_roi
            self.static_start_time = now
            return

        diff = cv2.absdiff(self.last_center_roi, center_roi)
        diff_score = float(np.mean(diff))

        # 每帧更新基准帧，确保是真正的“相邻帧差”
        self.last_center_roi = center_roi

        self.get_logger().info(f"画面变化帧差: {diff_score:.2f}", throttle_duration_sec=5.0)

        if diff_score > self.page_turn_diff_threshold:
            self.get_logger().info(f"📄 检测到翻页 (帧差:{diff_score:.1f})，重置计时。")
            self.static_start_time = now
            self.has_analyzed_current_page = False
            self.latest_reply_text = "检测到翻页，正在重新等待..."
        else:
            stagnant_duration = now - self.static_start_time
            if stagnant_duration > self.stagnation_time and not self.has_analyzed_current_page:
                self.get_logger().info(f"⏳ 画面停滞 {stagnant_duration:.1f} 秒，触发解析！")
                self.has_analyzed_current_page = True
                self.is_processing = True
                self.latest_reply_text = "正在请求大模型解析..."
                self.analyze_frame = self.latest_frame.copy()
                threading.Thread(target=self._async_analyze, daemon=True).start()

    def _async_analyze(self):
        try:
            if self.client is None:
                self.latest_reply_text = "未配置 DASHSCOPE_API_KEY，无法解析。"
                self.get_logger().error("❌ VLM 客户端未初始化，跳过解析。")
                return

            display_img = self.analyze_frame if self.analyze_frame is not None else self.latest_frame
            if display_img is None:
                self.latest_reply_text = "没有可用画面。"
                return

            h, w = display_img.shape[:2]
            new_w = 1024
            new_h = int(new_w * h / w)
            resized = cv2.resize(display_img, (new_w, new_h))
            _, buffer = cv2.imencode('.jpg', resized, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            img_b64 = base64.b64encode(buffer).decode('utf-8')

            prompt = (
                "请仔细看这张图片里的书页内容。\n"
                "【任务】\n"
                "1. 概括这一页的核心知识点（不超过 40 字）。\n"
                "2. 用一句话询问我有没有哪里不懂的。\n"
                "语气像耐心的辅导老师，直接连贯输出，不要分点。"
            )
            self.get_logger().info("🚀 正在请求多模态大模型解析...")

            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}}
                    ]
                }],
                max_tokens=200,
                temperature=0.7
            )
            reply = (resp.choices[0].message.content or "").strip()

            if reply:
                self.get_logger().info(f"🤖 伴读助手: {reply}")
                self.latest_reply_text = reply
                self.pub_tts.publish(String(data=reply))
                self.pub_context.publish(String(data=json.dumps({"book_summary": reply}, ensure_ascii=False)))
            else:
                self.latest_reply_text = "大模型没有返回内容。"

        except Exception as e:
            self.get_logger().error(f"❌ 解析失败: {e}")
            self.latest_reply_text = f"大模型请求失败: {str(e)[:60]}"
            self.pub_tts.publish(String(data="老师这边网络开小差了，请稍后再试。"))
        finally:
            self.is_processing = False
            self.analyze_frame = None

    def run(self):
        while rclpy.ok():
            if self.latest_frame is not None:
                display_img = self.latest_frame.copy()
                h, w = display_img.shape[:2]

                pil_img = PILImage.fromarray(cv2.cvtColor(display_img, cv2.COLOR_BGR2RGB))
                draw = ImageDraw.Draw(pil_img)
                draw.rectangle([(0, 0), (w, 140)], fill=(0, 0, 0))

                try:
                    font = ImageFont.truetype(self.font_path, 32)
                except Exception:
                    font = ImageFont.load_default()

                text = self.latest_reply_text
                lines = []
                max_chars = 20
                while text:
                    lines.append(text[:max_chars])
                    text = text[max_chars:]
                lines = lines[:3]

                for i, line in enumerate(lines):
                    draw.text((15, 15 + i * 40), line, font=font, fill=(0, 255, 255))

                final_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                self.pub_book_img.publish(self.bridge.cv2_to_imgmsg(final_img, encoding="bgr8"))

            time.sleep(0.1)


def main(args=None):
    rclpy.init(args=args)
    node = BookReaderAgent()
    threading.Thread(target=node.run, daemon=True).start()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
