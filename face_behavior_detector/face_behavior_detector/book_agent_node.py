#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""book_agent_node.py -- 智能伴读大脑（事件驱动版）
核心逻辑：
1. 默认每 60 秒兜底分析一次。
2. 视线聚焦（Focus）超过 1.5 秒，瞬间触发分析。
3. 画面剧烈变化（翻页），瞬间触发分析。
4. 如果画面未变且视线未聚焦，跳过，拒绝浪费 API Token。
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

class BookAgentNode(Node):
    def __init__(self):
        super().__init__("book_agent_node")
        
        # 参数配置：这里必须换成支持 VL 的模型和对应的 base_url
        self.declare_parameter("api_key", os.environ.get("DASHSCOPE_API_KEY", os.environ.get("DEEPSEEK_API_KEY", ""))) 
        self.declare_parameter("base_url", "https://api.deepseek.com") 
        self.declare_parameter("model", "deepseek-flash") 
        self.declare_parameter("interval_s", 60.0) # 兜底强制分析间隔（秒），调大防止刷钱
        
        self.api_key = self.get_parameter("api_key").value
        self.client = OpenAI(
            api_key=self.api_key, 
            base_url=self.get_parameter("base_url").value,
            timeout=20.0, max_retries=1
        )
        self.model = self.get_parameter("model").value
        self.interval = self.get_parameter("interval_s").value

        self.bridge = CvBridge()
        self.latest_frame = None
        self.latest_visual = None
        self.latest_gaze = None
        
        # 核心控制变量
        self.is_processing = False
        self.last_hist = None       # 用于记录上一帧的直方图（防重复分析）
        self.last_focus_time = 0.0  # 用于记录视线聚焦的起始时间
        self.last_analyze_time = time.time() # 记录上次成功分析的时间
        
        # 订阅与发布
        self.create_subscription(Image, "/image_raw", self.cb_image, 10)
        self.create_subscription(String, "/face_behavior_state", self.cb_visual, 10)
        self.create_subscription(String, "/gaze_attention_state", self.cb_gaze, 10)
        self.pub_result = self.create_publisher(String, "/book_analysis_result", 10)
        self.pub_tts = self.create_publisher(String, "/ros_piper/speak", 10)

        # 定时器（仅做兜底刷新，主逻辑在 trigger_analysis 中）
        self.create_timer(1.0, self.trigger_analysis)
        self.get_logger().info(f"📖 智能伴读大脑就绪（事件驱动版）...")

    def cb_image(self, msg: Image):
        self.latest_frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

    def cb_visual(self, msg: String):
        try: self.latest_visual = json.loads(msg.data)
        except: pass

    def cb_gaze(self, msg: String):
        try: self.latest_gaze = json.loads(msg.data)
        except: pass

    def correct_page(self, img):
        """利用 OpenCV 寻找最大四边形并做透视变换拉直书本（带 Fallback 兜底）"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 30, 100) 
        
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
        
        for c in contours:
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)
            area = cv2.contourArea(c)
            
            if len(approx) == 4 and area > (img.shape[0] * img.shape[1] * 0.15):
                pts = approx.reshape(4, 2).astype(np.float32)
                s = pts.sum(axis=1)
                rect = np.zeros((4, 2), dtype=np.float32)
                rect[0] = pts[np.argmin(s)]
                rect[2] = pts[np.argmax(s)]
                diff = np.diff(pts, axis=1)
                rect[1] = pts[np.argmin(diff)]
                rect[3] = pts[np.argmax(diff)]
                
                (tl, tr, br, bl) = rect
                width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
                height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
                dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
                M = cv2.getPerspectiveTransform(rect, dst)
                warped = cv2.warpPerspective(img, M, (width, height))
                return warped
                
        # Fallback：中心裁剪
        h, w = img.shape[:2]
        return img[int(h*0.1):int(h*0.9), int(w*0.1):int(w*0.9)]

    def trigger_analysis(self):
        """核心调度逻辑：事件驱动 + 兜底"""
        if self.is_processing or self.latest_frame is None:
            return

        now = time.time()
        trigger_type = None

        # ================= 1. 视线触发逻辑 =================
        gaze_status = "Unknown"
        if self.latest_gaze:
            gaze_status = self.latest_gaze.get("status", "Unknown")

        if gaze_status == "Focus":
            if self.last_focus_time == 0:
                self.last_focus_time = now # 视线刚回到书本，开始计时
            elif now - self.last_focus_time > 1.5:
                # 盯着看了超过 1.5 秒，触发
                trigger_type = "👀 视线聚焦"
        else:
            self.last_focus_time = 0 # 没聚焦，重置计时

        # ================= 2. 翻页检测逻辑 (防重复/极速响应) =================
        gray = cv2.cvtColor(self.latest_frame, cv2.COLOR_BGR2GRAY)
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)

        if self.last_hist is not None:
            similarity = cv2.compareHist(self.last_hist, hist, cv2.HISTCMP_CORREL)
            if similarity < 0.80: # 画面发生较大变化（比如翻页）
                trigger_type = f"📄 画面变化 (相似度:{similarity:.2f})"
        
        # ================= 3. 兜底强制触发 =================
        if not trigger_type and (now - self.last_analyze_time > self.interval):
            trigger_type = "⏰ 兜底定时触发"

        # ================= 4. 执行分析 =================
        if trigger_type:
            self.get_logger().info(f"⚡ 触发分析：{trigger_type}")
            self.last_focus_time = 0
            self.last_analyze_time = now
            self.last_hist = hist # 更新直方图基准
            
            self.is_processing = True
            threading.Thread(target=self._async_analyze, daemon=True).start()

    def _async_analyze(self):
        try:
            # 1. 图像预处理（透视矫正 / 中心裁剪兜底）
            corrected = self.correct_page(self.latest_frame)
            
            # 2. 压缩图像（极大减小上传带宽和时间）
            h, w = corrected.shape[:2]
            new_w = 800
            new_h = int(new_w * h / w)
            resized = cv2.resize(corrected, (new_w, new_h))
            
            _, buffer = cv2.imencode('.jpg', resized, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            img_b64 = base64.b64encode(buffer).decode('utf-8')

            # 3. 提取人员状态上下文
            fatigue = 0.0
            if self.latest_visual:
                fatigue = self.latest_visual.get("psych_state", {}).get("fatigue", 0.0)

            # 4. 构建 Prompt
            prompt = (
                f"我正在学习。请看这张俯拍的书页照片。\n"
                f"【当前状态】我的疲劳度是：{fatigue:.2f}。\n"
                f"【任务】\n"
                f"1. 识别并概括这一页的核心知识点（不超过 50 字）。\n"
                f"2. 结合我的状态给出建议（如果极度疲劳，请提醒我休息；如果专注，请鼓励我）。\n"
                f"直接用一段连贯的话回答，不要分点。"
            )

            self.get_logger().info("🚀 正在请求大模型分析书页...")
            
            resp = self.client.chat.completions.create(
                model=self.model, 
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}}
                        ]
                    }
                ],
                max_tokens=150,
                temperature=0.7
            )
            
            reply = resp.choices[0].message.content.strip()
            
            # 【新增】如果大模型返回空字符串，就不发语音
            if not reply:
                self.get_logger().warn("大模型返回了空内容，跳过语音播报。")
                return

            self.get_logger().info(f"🤖 伴读反馈: {reply}")
            
            self.pub_result.publish(String(data=reply))
            self.pub_tts.publish(String(data=reply)) # 推给 TTS 播报
            
        except Exception as e:
            self.get_logger().error(f"❌ 分析失败: {e}")
            self.pub_tts.publish(String(data="哎呀，网络出小差了，稍后再试吧。"))
        finally:
            self.is_processing = False

def main(args=None):
    rclpy.init(args=args)
    node = BookAgentNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
