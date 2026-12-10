#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""voice_intent_router_node.py -- 语音意图路由，/asr_text -> /vla_trigger + /vla_command
三类意图：
  - 急停: 命中 SAFETY_WORDS，发 /vla_command=stop，/vla_trigger=False
  - 回零: 文本含 "回零/复位/回家/回去"，发 /vla_command=home，/vla_trigger=False
  - 抓取: 文本含 "抓/拿/取/捡/要/这个/那个/它"，发 /vla_command=grab，/vla_trigger=True
  - 其他: 不触发，VLA 保持静默，让 robot_brain_robust_node 照常处理对话
⚠️ SAFETY_WORDS 必须与 voice_robust_asr_node.py / robot_brain_robust_node.py 同步。
"""
import json
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, String
SAFETY_WORDS = {
    "停", "急停", "松开", "别动", "取消", "暂停", "暂停一下", "等一下",
}
HOME_WORDS = ("回零", "复位", "回家", "回去", "回到原位")
GRAB_WORDS = ("抓", "拿", "取", "捡", "要", "这个", "那个", "它", "帮我")
class VoiceIntentRouterNode(Node):
    def __init__(self):
        super().__init__("voice_intent_router_node")
        self.create_subscription(String, "/asr_text", self.cb_asr, 10)
        self.pub_trigger = self.create_publisher(Bool, "/vla_trigger", 10)
        self.pub_command = self.create_publisher(String, "/vla_command", 10)
        self.pub_tts = self.create_publisher(String, "/ros_piper/speak", 10)
        self.get_logger().info("🎯 语音意图路由就绪 | 抓取词 %d 个 | 急停词 %d 个"
                               % (len(GRAB_WORDS), len(SAFETY_WORDS)))
    def cb_asr(self, msg: String):
        try:
            payload = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        text = (payload.get("corrected") or payload.get("text") or "").strip()
        if not text:
            return
        if text in SAFETY_WORDS:
            self.get_logger().info(f"🛑 急停: {text}")
            self.pub_trigger.publish(Bool(data=False))
            self.pub_command.publish(String(data="stop"))
            self.pub_tts.publish(String(data="好的，停下。"))
            return
        if any(w in text for w in HOME_WORDS):
            self.get_logger().info(f"🏠 回零: {text}")
            self.pub_trigger.publish(Bool(data=False))
            self.pub_command.publish(String(data="home"))
            self.pub_tts.publish(String(data="回到观察姿态。"))
            return
        if any(w in text for w in GRAB_WORDS):
            self.get_logger().info(f"🤖 触发抓取: {text}")
            self.pub_command.publish(String(data="grab"))
            self.pub_trigger.publish(Bool(data=True))
            self.pub_tts.publish(String(data="好的，我看看能不能抓住。"))
            return
        # 其他指令交给笔记 58 的大脑处理，VLA 不参与
        self.get_logger().debug(f"非动作指令，跳过: {text}")
def main(args=None):
    rclpy.init(args=args)
    node = VoiceIntentRouterNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
if __name__ == "__main__":
    main()
