#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""voice_control_router_node.py -- 支持中文数字解析"""
import json
import time
import re
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, String

class VoiceControlRouterNode(Node):
    def __init__(self):
        super().__init__("voice_control_router_node")
        self.create_subscription(String, "/asr_text", self.cb_asr, 10)
        self.pub_cmd = self.create_publisher(String, "/arm_command", 10)
        self.pub_vlm_trigger = self.create_publisher(Bool, "/vlm_trigger", 10)
        self.pub_vlm_target = self.create_publisher(String, "/vlm_target", 10)
        self.pub_tts = self.create_publisher(String, "/ros_piper/speak", 10)
        
        self.last_cmd_time = {}
        self.get_logger().info("🎯 智能语音指令路由就绪（支持中文数字）")

    def extract_degree(self, text):
        """提取阿拉伯数字或中文数字"""
        # 1. 优先找阿拉伯数字
        match = re.search(r'(\d+)', text)
        if match:
            return int(match.group(1))
            
        # 2. 找中文数字
        cn_nums = {"一":1, "二":2, "三":3, "四":4, "五":5, "六":6, "七":7, "八":8, "九":9, "十":10}
        
        # 匹配 "十五"、"二十五" 这种带十的
        if "十" in text:
            m = re.search(r'([一二三四五六七八九])?十([一二三四五六七八九])?', text)
            if m:
                tens = cn_nums[m.group(1)] if m.group(1) else 1
                units = cn_nums[m.group(2)] if m.group(2) else 0
                return tens * 10 + units
                
        # 匹配 "五"、"八" 这种单字
        for char in text:
            if char in cn_nums:
                return cn_nums[char]
                
        # 没找到数字，默认转 10 度
        return 10 

    def cb_asr(self, msg: String):
        try:
            payload = json.loads(msg.data)
            text = (payload.get("corrected") or payload.get("text") or "").strip()
        except: return
        if not text: return

        # 解析角度
        degree = self.extract_degree(text)
        now = time.time()

        # 1. 停止/保持
        if text in ["停", "急停", "别动", "保持", "保持姿态", "松开", "取消"]:
            self.pub_cmd.publish(String(data="hold"))
            self.pub_tts.publish(String(data="好的，保持不动。"))
            return
            
        # 2. 回零/复位（跳过防抖）
        home_words = ["回零", "复位", "回家", "回到原位", "初始", "观察", "原点", "回来"]
        if any(w in text for w in home_words):
            self.pub_cmd.publish(String(data="home"))
            self.pub_tts.publish(String(data="好的，回到观察姿态。"))
            return

        # 3. 转向与升降
        if "向左" in text or "左转" in text:
            if now - self.last_cmd_time.get('left', 0) < 3.0: return
            self.last_cmd_time['left'] = now
            self.pub_cmd.publish(String(data=f"left_{degree}"))
            self.pub_tts.publish(String(data=f"好的，向左转{degree}度。"))
            return
        if "向右" in text or "右转" in text:
            if now - self.last_cmd_time.get('right', 0) < 3.0: return
            self.last_cmd_time['right'] = now
            self.pub_cmd.publish(String(data=f"right_{degree}"))
            self.pub_tts.publish(String(data=f"好的，向右转{degree}度。"))
            return
        if "向上" in text or "抬高" in text:
            if now - self.last_cmd_time.get('up', 0) < 3.0: return
            self.last_cmd_time['up'] = now
            self.pub_cmd.publish(String(data=f"up_{degree}"))
            self.pub_tts.publish(String(data=f"好的，抬高{degree}度。"))
            return
        if "向下" in text or "降低" in text:
            if now - self.last_cmd_time.get('down', 0) < 3.0: return
            self.last_cmd_time['down'] = now
            self.pub_cmd.publish(String(data=f"down_{degree}"))
            self.pub_tts.publish(String(data=f"好的，向下{degree}度。"))
            return

        # 4. 找东西
        if any(w in text for w in ["找", "看", "在哪"]):
            if now - self.last_cmd_time.get('find', 0) < 3.0: return
            self.last_cmd_time['find'] = now
            target = text.replace("帮我", "").replace("找一下", "").replace("找", "").replace("看", "").replace("在哪", "").strip()
            if not target: target = "小方块"
            self.pub_tts.publish(String(data=f"好的，我找找{target}。"))
            self.pub_vlm_target.publish(String(data=target))
            time.sleep(0.1)
            self.pub_vlm_trigger.publish(Bool(data=True))
            return

        # 5. 抓取
        if any(w in text for w in ["抓", "拿", "取", "捡"]):
            if now - self.last_cmd_time.get('grab', 0) < 3.0: return
            self.last_cmd_time['grab'] = now
            self.pub_cmd.publish(String(data="grab"))
            self.pub_tts.publish(String(data="好的，准备抓取。"))
            return

def main(args=None):
    rclpy.init(args=args)
    node = VoiceControlRouterNode()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
