#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""book_reader_agent.py -- 书本停滞检测与多模态解析"""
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
class BookReaderAgent(Node):
    def __init__(self):
        super().__init__("book_reader_agent")
        
        # 参数配置
        self.declare_parameter("api_key", os.environ.get("DASHSCOPE_API_KEY", os.environ.get("DEEPSEEK_API_KEY", ""))) 
        self.declare_parameter("base_url", "https://dashscope.aliyuncs.com/compatible-mode/v1") 
        self.declare_parameter("model", "qwen-vl-max") 
        
        # 【核心参数】书本停滞多少秒后触发大模型解析
        self.declare_parameter("stagnation_time_s", 30.0) 
        
        self.api_key = self.get_parameter("api_key").value
        self.client = OpenAI(
            api_key=self.api_key, 
            base_url=self.get_parameter("base_url").value,
            timeout=20.0, max_retries=1
        )
        self.model = self.get_parameter("model").value
        self.stagnation_time = self.get_parameter("stagnation_time_s").value
        self.bridge = CvBridge()
        self.latest_frame = None
        
        # 状态控制变量
        self.is_processing = False
        self.last_hist = None       
        self.static_start_time = 0.0 # 画面开始静止的时间戳
        self.has_analyzed_current_page = False # 当前页是否已经解析过
        
        # 订阅与发布
        self.create_subscription(Image, "/image_raw", self.cb_image, 10)
        self.pub_tts = self.create_publisher(String, "/ros_piper/speak", 10)
        
        # 【新增】发布书本上下文，供语音对话节点使用
        self.pub_context = self.create_publisher(String, "/book_context", 10)
        # 1秒执行一次画面变化检测
        self.create_timer(1.0, self.check_stagnation)
        self.get_logger().info("📖 书本停滞检测节点就绪（不盯人，只盯书）...")
    def cb_image(self, msg: Image):
        self.latest_frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
    def correct_page(self, img):
        """OpenCV 寻找最大四边形并透视拉直"""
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
                return cv2.warpPerspective(img, M, (width, height))
                
        # Fallback：中心裁剪
        h, w = img.shape[:2]
        return img[int(h*0.1):int(h*0.9), int(w*0.1):int(w*0.9)]
    def check_stagnation(self):
        """检测画面是否停滞（没翻页）"""
        if self.is_processing or self.latest_frame is None:
            return
        now = time.time()
        
        # 1. 计算直方图相似度
        gray = cv2.cvtColor(self.latest_frame, cv2.COLOR_BGR2GRAY)
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
        if self.last_hist is None:
            self.last_hist = hist
            self.static_start_time = now
            return
        similarity = cv2.compareHist(self.last_hist, hist, cv2.HISTCMP_CORREL)
        
        # 2. 判定逻辑：相似度低于 0.80 视为翻页了
        if similarity < 0.80:
            self.get_logger().info(f"📄 检测到翻页 (相似度:{similarity:.2f})，重置计时器。")
            self.last_hist = hist
            self.static_start_time = now
            self.has_analyzed_current_page = False # 翻页后，重置解析标记
            
        # 3. 画面一直没动
        else:
            stagnant_duration = now - self.static_start_time
            
            # 如果停滞超过了设定时间，且当前页还没解析过
            if stagnant_duration > self.stagnation_time and not self.has_analyzed_current_page:
                self.get_logger().info(f"⏳ 画面停滞 {stagnant_duration:.1f} 秒，触发大模型解析！")
                self.has_analyzed_current_page = True # 避免重复刷钱
                self.is_processing = True
                
                # 开启异步线程处理，防止阻塞相机
                threading.Thread(target=self._async_analyze, daemon=True).start()
    def _async_analyze(self):
        try:
            # 1. 图像矫正与压缩
            corrected = self.correct_page(self.latest_frame)
            h, w = corrected.shape[:2]
            new_w = 800
            new_h = int(new_w * h / w)
            resized = cv2.resize(corrected, (new_w, new_h))
            _, buffer = cv2.imencode('.jpg', resized, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            img_b64 = base64.b64encode(buffer).decode('utf-8')
            # 2. 构建 VLM Prompt：总结 + 主动发问
            prompt = (
                f"这是一页我正在阅读的书本照片。我可能遇到了难点，卡在这一页很久了。\n"
                f"【任务】\n"
                f"1. 识别并概括这一页的核心知识点（不超过 50 字）。\n"
                f"2. 请主动用一句话询问我，这一部分有没有哪里不懂的，需不需要我为你解释。\n"
                f"直接把两段内容连贯地说出来，语气像一个耐心的辅导老师，不要分点。"
            )
            self.get_logger().info("🚀 正在请求多模态大模型解析书页...")
            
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
            
            reply = resp.choices[0].message.content.strip()
            
            if reply:
                self.get_logger().info(f"🤖 伴读助手: {reply}")
                # 推给 TTS 播报
                self.pub_tts.publish(String(data=reply))
                
                # 【关键】将解析出的书本内容，存入上下文话题，供多轮对话节点使用
                context_data = {"book_summary": reply, "timestamp": time.time()}
                self.pub_context.publish(String(data=json.dumps(context_data, ensure_ascii=False)))
        except Exception as e:
            self.get_logger().error(f"❌ 解析失败: {e}")
        finally:
            self.is_processing = False
def main(args=None):
    rclpy.init(args=args)
    node = BookReaderAgent()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
if __name__ == "__main__":
    main()
