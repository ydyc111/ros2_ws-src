#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""book_scanner_agent.py -- 笔记57：扫描仪级透视矫正与去阴影伴读节点

与 test_scanner_camera.py 算法完全一致，参数已全部暴露为 ROS 参数。
调参流程：先在 test_scanner_camera.py 拖滑块找到最佳值 → 抄进 launch 文件。
"""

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


class BookScannerAgent(Node):
    def __init__(self):
        super().__init__("book_scanner_agent")

        # ---------------- 模型 / 触发参数 ----------------
        self.declare_parameter("api_key", os.environ.get("DASHSCOPE_API_KEY", ""))
        self.declare_parameter("base_url", "https://dashscope.aliyuncs.com/compatible-mode/v1")
        self.declare_parameter("model", "qwen3-vl-plus")
        self.declare_parameter("stagnation_time_s", 10.0)
        self.declare_parameter("page_turn_diff_threshold", 20.0)

        # ---------------- 扫描仪算法参数（与测试脚本滑块一一对应） ----------------
        self.declare_parameter("canny_low", 60) 
        self.declare_parameter("canny_high", 180) 
        self.declare_parameter("approx_ratio", 0.02)
        self.declare_parameter("min_area_ratio", 0.18)
        self.declare_parameter("proc_width", 640)
        self.declare_parameter("block_size", 25) 
        self.declare_parameter("threshold_c", 13) 
        self.declare_parameter("corners_cache_ttl", 1.5)

        self.api_key = self.get_parameter("api_key").value
        self.base_url = self.get_parameter("base_url").value
        self.model = self.get_parameter("model").value
        self.stagnation_time = float(self.get_parameter("stagnation_time_s").value)
        self.page_turn_diff_threshold = float(self.get_parameter("page_turn_diff_threshold").value)

        self.canny_low = int(self.get_parameter("canny_low").value)
        self.canny_high = int(self.get_parameter("canny_high").value)
        self.approx_ratio = float(self.get_parameter("approx_ratio").value)
        self.min_area_ratio = float(self.get_parameter("min_area_ratio").value)
        self.proc_width = int(self.get_parameter("proc_width").value)
        self.block_size = int(self.get_parameter("block_size").value) | 1   # 强制奇数
        self.threshold_c = int(self.get_parameter("threshold_c").value)
        self.corners_cache_ttl = float(self.get_parameter("corners_cache_ttl").value)

        self.client = None
        if self.api_key:
            self.client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=30.0)

        self.bridge = CvBridge()
        self.latest_frame = None
        self.analyze_frame = None
        self.latest_scanned_img = None      # 屏幕右侧的黑白扫描图

        # 角点缓存：单帧检测失败时用最近一次成功角点，避免画面闪回原图
        self._cache_corners = None
        self._cache_time = 0.0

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
            f"🔍 扫描仪节点就绪 | 停滞 {self.stagnation_time}s 触发 | "
            f"canny=({self.canny_low},{self.canny_high}) "
            f"blk={self.block_size} C={self.threshold_c} "
            f"minArea={self.min_area_ratio} procW={self.proc_width}"
        )

    # ------------------------------------------------------------------
    # 图像回调 & 停滞检测（逻辑不变）
    # ------------------------------------------------------------------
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
        self.last_center_roi = center_roi

        if diff_score > self.page_turn_diff_threshold:
            self.get_logger().info(f"📄 检测到翻页或晃动 (帧差:{diff_score:.1f})，重置计时。")
            self.static_start_time = now
            self.has_analyzed_current_page = False
            self.latest_reply_text = "检测到翻页，正在重新等待..."
            self.latest_scanned_img = None
            self._cache_corners = None      # 翻页后旧角点必然失效，清缓存
        else:
            stagnant_duration = now - self.static_start_time
            if stagnant_duration > self.stagnation_time and not self.has_analyzed_current_page:
                self.get_logger().info(f"⏳ 画面停滞 {stagnant_duration:.1f} 秒，触发解析！")
                self.has_analyzed_current_page = True
                self.is_processing = True
                self.latest_reply_text = "正在进行透视变换..."
                self.analyze_frame = self.latest_frame.copy()
                threading.Thread(target=self._async_analyze, daemon=True).start()

    # ------------------------------------------------------------------
    # 扫描仪算法（与 test_scanner_camera.py 对齐）
    # ------------------------------------------------------------------
    @staticmethod
    def _order_points(pts):
        """排序为：左上、右上、右下、左下"""
        rect = np.zeros((4, 2), dtype="float32")
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]
        d = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(d)]
        rect[3] = pts[np.argmax(d)]
        return rect

    def _find_book_corners(self, image):
        """在降采样图上找四角，返回原图坐标系下的 4x2 角点；找不到返回 None"""
        h, w = image.shape[:2]
        scale = min(1.0, float(self.proc_width) / w)
        if scale < 1.0:
            small = cv2.resize(image, (int(w * scale), int(h * scale)),
                               interpolation=cv2.INTER_AREA)
        else:
            small = image

        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edged = cv2.Canny(blurred, self.canny_low, self.canny_high)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        closed = cv2.erode(cv2.dilate(edged, kernel, iterations=2), kernel, iterations=1)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)

        min_area = small.shape[0] * small.shape[1] * self.min_area_ratio
        for c in contours:
            if cv2.contourArea(c) < min_area:
                break
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, self.approx_ratio * peri, True)
            if len(approx) == 4:
                return approx.reshape(4, 2).astype("float32") / scale
        return None

    def _warp_page(self, image, corners):
        rect = self._order_points(corners)
        tl, tr, br, bl = rect
        max_w = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
        max_h = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
        if max_w < 20 or max_h < 20:
            return None
        dst = np.array([[0, 0],
                        [max_w - 1, 0],
                        [max_w - 1, max_h - 1],
                        [0, max_h - 1]], dtype="float32")
        M = cv2.getPerspectiveTransform(rect, dst)
        return cv2.warpPerspective(image, M, (max_w, max_h))

    def _binarize(self, warped):
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        return cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            self.block_size, self.threshold_c,
        )

    def extract_book_page(self, image, use_cache=True):
        """返回 (拉平彩色图 or None, 二值图 or None, 是否用了缓存角点)"""
        corners = self._find_book_corners(image)
        used_cache = False

        if corners is not None:
            self._cache_corners = corners
            self._cache_time = time.time()
        elif (use_cache
              and self._cache_corners is not None
              and (time.time() - self._cache_time) < self.corners_cache_ttl):
            corners = self._cache_corners
            used_cache = True
            self.get_logger().debug("♻️ 使用缓存角点（本帧检测失败）")

        if corners is None:
            self.get_logger().warn("⚠️ 未找到四边形书页，且无有效缓存，使用原图兜底")
            return None, None, False

        warped = self._warp_page(image, corners)
        if warped is None:
            self.get_logger().warn("⚠️ 角点过近导致变换区域过小，使用原图兜底")
            return None, None, False

        scanned_bw = self._binarize(warped)
        self.get_logger().info("✅ 成功提取书页并完成透视变换！" + (" (缓存角点)" if used_cache else ""))
        return warped, scanned_bw, used_cache

    # ------------------------------------------------------------------
    # 异步解析（发给 VLM 的一定是彩色拉平图）
    # ------------------------------------------------------------------
    def _async_analyze(self):
        try:
            if self.client is None:
                self.latest_reply_text = "未配置 API Key"
                return

            warped_color, scanned_bw, _ = self.extract_book_page(self.analyze_frame)
            self.latest_scanned_img = scanned_bw

            send_img = warped_color if warped_color is not None else self.analyze_frame

            h, w = send_img.shape[:2]
            new_w = 1024
            new_h = int(new_w * h / w)
            resized = cv2.resize(send_img, (new_w, new_h))
            _, buffer = cv2.imencode('.jpg', resized, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            img_b64 = base64.b64encode(buffer).decode('utf-8')

            prompt = (
                "请仔细看这张图片里的书页内容。\n"
                "1. 概括这一页的核心知识点（不超过 40 字）。\n"
                "2. 用一句话询问我有没有哪里不懂的。\n"
                "语气像耐心的辅导老师，直接连贯输出，不要分点。"
            )
            self.latest_reply_text = "正在请求多模态大模型解析..."
            self.get_logger().info("🚀 正在请求多模态大模型解析...")

            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}}
                ]}],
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
        finally:
            self.is_processing = False
            self.analyze_frame = None

    # ------------------------------------------------------------------
    # 显示循环：左原图 + 右扫描图，顶部叠加回复
    # ------------------------------------------------------------------
    def run(self):
        while rclpy.ok():
            if self.latest_frame is not None:
                display_img = self.latest_frame.copy()
                h, w = display_img.shape[:2]

                if self.latest_scanned_img is not None:
                    scanned_h, scanned_w = self.latest_scanned_img.shape[:2]
                    target_w = int(scanned_w * (h / scanned_h))
                    scanned_resized = cv2.resize(self.latest_scanned_img, (target_w, h))
                    scanned_bgr = cv2.cvtColor(scanned_resized, cv2.COLOR_GRAY2BGR)
                    final_show = np.hstack((display_img, scanned_bgr))
                else:
                    final_show = display_img

                show_h, show_w = final_show.shape[:2]
                pil_img = PILImage.fromarray(cv2.cvtColor(final_show, cv2.COLOR_BGR2RGB))
                draw = ImageDraw.Draw(pil_img)
                draw.rectangle([(0, 0), (show_w, 140)], fill=(0, 0, 0))

                try:
                    font = ImageFont.truetype(self.font_path, 32)
                except Exception:
                    font = ImageFont.load_default()

                text = self.latest_reply_text
                lines = [text[i:i+30] for i in range(0, len(text), 30)][:3]
                for i, line in enumerate(lines):
                    draw.text((15, 15 + i * 40), line, font=font, fill=(0, 255, 255))

                final_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                self.pub_book_img.publish(self.bridge.cv2_to_imgmsg(final_img, encoding="bgr8"))

            time.sleep(0.1)


def main(args=None):
    rclpy.init(args=args)
    node = BookScannerAgent()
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
