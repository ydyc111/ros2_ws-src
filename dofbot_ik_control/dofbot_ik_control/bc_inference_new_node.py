#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bc_inference_node.py -- VLA + 状态机 + 语音触发（笔记 59 融合版）
与笔记 50 的关系：
  - VLA 模型加载、平滑、三轴微量补偿、DIR 配置、安全限幅 完全保留
  - 新增 /vla_trigger 订阅：只在 armed=True 时跑状态机
  - 新增 /vla_command 订阅：stop 硬急停、home 回零
  - 新增 /ros_piper/speak 发布：抓取结果反馈
"""
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String
from cv_bridge import CvBridge
import cv2
import numpy as np
import onnxruntime as ort
import time
from Arm_Lib import Arm_Device
class BCInferenceNode(Node):
    def __init__(self):
        super().__init__('bc_inference_node')
        self.bridge = CvBridge()
        model_path = '/home/smp/models/robot_bc.onnx'
        self.session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        self.arm = Arm_Device()
        time.sleep(0.5)
        self.OBSERVE_ANGLES = [90, 91, 15, 0, 90, 30]
        self.get_logger().info("归位到观察姿态...")
        for i in range(6):
            self.arm.Arm_serial_servo_write(i + 1, self.OBSERVE_ANGLES[i], 500)
            time.sleep(0.15)
        time.sleep(1.5)
        self.last_angles = list(self.OBSERVE_ANGLES)
        self.last_time = time.time()
        # ---- 语音触发状态 ----
        self.armed = False            # 是否允许状态机运行
        self.state = 'IDLE'           # IDLE / APPROACH / FORCE_DOWN / GRAB / RETREAT
        self.state_timer = 0.0
        self.approach_start_time = 0.0
        # =====================================================
        # ★ 方向配置：按你的 DOFBOT 舵机方向调整（笔记 50 三轴版默认值）
        # =====================================================
        self.DIR_S2 = -1   # 大臂下压
        self.DIR_S3 = -1   # 3 号小臂：向低角度倾斜（下探）
        self.DIR_S4 = 1    # 4 号腕部：向大角度倾斜（前探）
        self.create_subscription(Image, '/image_raw', self.img_cb, 10)
        self.create_subscription(Bool, '/vla_trigger', self.cb_trigger, 10)
        self.create_subscription(String, '/vla_command', self.cb_command, 10)
        self.pub_tts = self.create_publisher(String, '/ros_piper/speak', 10)
        self.get_logger().info('=== VLA + 语音触发版启动 ===')
        self.get_logger().info(
            f'方向配置 DIR_S2={self.DIR_S2} DIR_S3={self.DIR_S3} DIR_S4={self.DIR_S4}')
    # ------------------------------------------------------------------
    def cb_trigger(self, msg: Bool):
        if msg.data and not self.armed:
            self.armed = True
            self.state = 'APPROACH'
            self.approach_start_time = 0.0
            self.get_logger().info('▶️ 收到语音触发，进入 APPROACH')
        elif not msg.data:
            self.armed = False
            if self.state != 'IDLE':
                self.state = 'IDLE'
                self.get_logger().info('⏸️ 解除武装，回 IDLE')
    def cb_command(self, msg: String):
        cmd = msg.data.strip()
        if cmd == 'stop':
            self.get_logger().info('🛑 硬急停：保持当前姿态')
            self.armed = False
            self.state = 'IDLE'
            # 不下发任何新指令，机械臂停在原地
        elif cmd == 'home':
            self.get_logger().info('🏠 回零')
            self.armed = False
            self.state = 'IDLE'
            self._send(self.OBSERVE_ANGLES, 500)
            self.last_angles = list(self.OBSERVE_ANGLES)
        # grab 由 /vla_trigger=True 承载，不重复处理
    # ------------------------------------------------------------------
    def _send(self, angles, duration=150):
        try:
            for i in range(6):
                self.arm.Arm_serial_servo_write(i + 1, int(angles[i]), duration)
                time.sleep(0.015)
        except Exception as e:
            self.get_logger().warn(f'I2C 通信异常: {e}', throttle_duration_sec=2.0)
    # ------------------------------------------------------------------
    def img_cb(self, msg):
        # IDLE 时不推理、不动，只保留画面时间戳
        if not self.armed:
            self.last_time = time.time()
            return
        now = time.time()
        if now - self.last_time < 0.2:      # 5Hz
            return
        self.last_time = now
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception:
            return
        # 预处理（与笔记 50 完全一致）
        img_resized = cv2.resize(frame, (224, 224))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img = img_rgb.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img = (img - mean) / std
        img = img.transpose(2, 0, 1)
        img = np.expand_dims(img, axis=0)
        img = img.astype(np.float32)
        try:
            cv2.imshow("Model View", img_resized)
            cv2.waitKey(1)
        except Exception:
            pass
        try:
            outputs = self.session.run(None, {self.input_name: img})[0][0]
            pred_angles = outputs * 180.0
        except Exception as e:
            self.get_logger().error(f'推理失败: {e}')
            return
        # 平滑（笔记 50 原样保留：4 度限幅、0.8/0.2 EMA）
        smooth_angles = []
        for i in range(6):
            target = pred_angles[i]
            if abs(target - self.last_angles[i]) > 4.0:
                target = self.last_angles[i] + 4.0 * np.sign(target - self.last_angles[i])
            final_val = int(0.8 * self.last_angles[i] + 0.2 * target)
            final_val = max(0, min(180, final_val))
            smooth_angles.append(final_val)
        # ================= 状态机（笔记 50 三轴补偿版） =================
        if self.state == 'APPROACH':
            self.last_angles = smooth_angles
            if self.approach_start_time == 0.0:
                self.approach_start_time = now
            if smooth_angles[1] < 85 or (now - self.approach_start_time > 3.0):
                self.state = 'FORCE_DOWN'
                self.state_timer = now
                self.get_logger().info('🚀 视觉定位完成，三轴微量补偿下探')
        elif self.state == 'FORCE_DOWN':
            self.last_angles[1] += 1 * self.DIR_S2
            self.last_angles[2] += 1 * self.DIR_S3
            self.last_angles[3] += 1 * self.DIR_S4
            self.last_angles[1] = max(40, min(120, self.last_angles[1]))
            self.last_angles[2] = max(15, min(90, self.last_angles[2]))
            self.last_angles[3] = max(0, min(180, self.last_angles[3]))
            smooth_angles = list(self.last_angles)
            if now - self.state_timer > 1.0:
                self.state = 'GRAB'
                self.state_timer = now
                smooth_angles[5] = 165
                self.get_logger().info('🤏 下探到位，闭合夹爪')
        elif self.state == 'GRAB':
            smooth_angles = list(self.last_angles)
            smooth_angles[5] = 165
            if now - self.state_timer > 1.0:
                self.state = 'RETREAT'
                self.get_logger().info('⬆️ 抬起大臂')
                self.pub_tts.publish(String(data="抓到了，我抬起来看看。"))
        elif self.state == 'RETREAT':
            smooth_angles = list(self.last_angles)
            smooth_angles[5] = 165
            self.last_angles[1] -= 4 * self.DIR_S2
            self.last_angles[2] -= 4 * self.DIR_S3
            self.last_angles[3] -= 2 * self.DIR_S4
            smooth_angles[1] = self.last_angles[1]
            smooth_angles[2] = self.last_angles[2]
            smooth_angles[3] = self.last_angles[3]
            done = ((self.DIR_S2 == -1 and smooth_angles[1] >= 90)
                    or (self.DIR_S2 == 1 and smooth_angles[1] <= 90))
            if done:
                self.state = 'IDLE'
                self.armed = False
                self.last_angles = list(self.OBSERVE_ANGLES)
                self.get_logger().info('🔄 复位，等待下一次语音触发')
                self.pub_tts.publish(String(data="这一轮抓取完成了。"))
        else:
            # IDLE 分支：不推理、不动作，只做一次静默
            return
        self._send(smooth_angles, duration=150)
        self.get_logger().info(f'状态: {self.state} | 动作: {smooth_angles}')
def main(args=None):
    rclpy.init(args=args)
    node = BCInferenceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        cv2.destroyAllWindows()
        rclpy.shutdown()
if __name__ == '__main__':
    main()
