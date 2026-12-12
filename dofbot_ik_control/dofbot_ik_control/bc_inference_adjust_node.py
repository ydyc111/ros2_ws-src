#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bc_inference_adjust_node.py -- 全能状态机（极度暴力下探版）"""
import json, time, rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String
from cv_bridge import CvBridge
import cv2, numpy as np, onnxruntime as ort
from Arm_Lib import Arm_Device

class BCInferenceAdjustNode(Node):
    def __init__(self):
        super().__init__('bc_inference_adjust_node')
        self.bridge = CvBridge()
        model_path = '/home/smp/models/robot_bc.onnx'
        self.session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name

        self.arm = Arm_Device()
        time.sleep(0.5)
        self.OBSERVE_ANGLES = [90, 91, 15, 0, 90, 30]
        for i in range(6):
            self.arm.Arm_serial_servo_write(i + 1, self.OBSERVE_ANGLES[i], 500)
            time.sleep(0.15)
        time.sleep(1.5)
        
        self.last_angles = list(self.OBSERVE_ANGLES)
        self.last_time = time.time()
        self.armed = False            
        self.state = 'IDLE'           
        self.state_timer = 0.0
        self.target_bbox = None       

        self.DIR_S2 = -1   
        self.DIR_S3 = -1   
        self.DIR_S4 = 1    

        self.create_subscription(Image, '/image_raw', self.img_cb, 10)
        self.create_subscription(String, '/arm_command', self.cb_command, 10)
        self.create_subscription(String, '/target_bbox', self.cb_target_bbox, 10)
        self.pub_tts = self.create_publisher(String, '/ros_piper/speak', 10)
        self.get_logger().info('=== 全能语音控制状态机启动（极度下探版） ===')

    def cb_command(self, msg: String):
        cmd = msg.data.strip()
        parts = cmd.split('_')
        base_cmd = parts[0]
        degree = int(parts[1]) if len(parts) > 1 else 10

        if base_cmd == 'left':
            self.armed = False; self.state = 'IDLE'
            self.last_angles[0] = max(0, self.last_angles[0] - degree)
            self._send(self.last_angles)
        elif base_cmd == 'right':
            self.armed = False; self.state = 'IDLE'
            self.last_angles[0] = min(180, self.last_angles[0] + degree)
            self._send(self.last_angles)
        elif base_cmd == 'up':
            self.armed = False; self.state = 'IDLE'
            self.last_angles[1] = min(120, self.last_angles[1] + degree)
            self._send(self.last_angles)
        elif base_cmd == 'down':
            self.armed = False; self.state = 'IDLE'
            self.last_angles[1] = max(30, self.last_angles[1] - degree)
            self._send(self.last_angles)
        elif base_cmd == 'hold':
            self.armed = False; self.state = 'IDLE'
        elif base_cmd == 'home':
            self.armed = False; self.state = 'IDLE'
            self._send(self.OBSERVE_ANGLES, 500)
            self.last_angles = list(self.OBSERVE_ANGLES)
        elif base_cmd == 'grab':
            self.armed = True; self.state = 'TRACKING'
            self.target_bbox = None 
            self.state_timer = time.time()

    def cb_target_bbox(self, msg: String):
        try:
            self.target_bbox = json.loads(msg.data)
            self.armed = True
            self.state = 'TRACKING'
            self.state_timer = time.time()
        except Exception: pass

    def _send(self, angles, duration=150):
        try:
            for i in range(6):
                self.arm.Arm_serial_servo_write(i + 1, int(angles[i]), duration)
        except Exception: pass

    def img_cb(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception: return

        display_img = frame.copy()
        h, w = display_img.shape[:2]
        cv2.putText(display_img, f"State: {self.state}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow("VLA Control View", display_img)
        cv2.waitKey(1)

        if not self.armed:
            self.last_time = time.time()
            return

        now = time.time()
        if now - self.last_time < 0.2: return
        self.last_time = now

        # ================= VLA 视觉追踪 =================
        if self.state == 'TRACKING':
            prompted_frame = frame.copy()
            if self.target_bbox:
                x1, y1, x2, y2 = self.target_bbox
                px1, py1 = int(x1 * w), int(y1 * h)
                px2, py2 = int(x2 * w), int(y2 * h)
                cv2.rectangle(prompted_frame, (px1, py1), (px2, py2), (0, 0, 255), 3)

            img_resized = cv2.resize(prompted_frame, (224, 224))
            img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
            img = img_rgb.astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            img = (img - mean) / std
            img = img.transpose(2, 0, 1)
            img = np.expand_dims(img, axis=0).astype(np.float32)
            
            try:
                outputs = self.session.run(None, {self.input_name: img})[0][0]
                pred_angles = outputs * 180.0
            except Exception: return

            smooth_angles = []
            for i in range(6):
                target = pred_angles[i]
                if abs(target - self.last_angles[i]) > 4.0:
                    target = self.last_angles[i] + 4.0 * np.sign(target - self.last_angles[i])
                final_val = int(0.8 * self.last_angles[i] + 0.2 * target)
                smooth_angles.append(max(0, min(180, final_val)))

            # VLA 对准 1.5 秒后，立即切入暴力下探
            if now - self.state_timer > 1.5:
                self.state = 'FORCE_DOWN'
                self.state_timer = now
                smooth_angles = list(self.last_angles)
            self._send(smooth_angles, duration=150)

        # ================= 极度暴力下探 =================
        elif self.state == 'FORCE_DOWN':
            # ★ 每次大步下压：大臂 6 度，小臂 6 度，腕部 3 度
            self.last_angles[1] += 6 * self.DIR_S2
            self.last_angles[2] += 6 * self.DIR_S3
            self.last_angles[3] += 3 * self.DIR_S4
            
            self.last_angles[1] = max(30, min(120, self.last_angles[1]))
            self.last_angles[2] = max(15, min(90, self.last_angles[2]))
            self.last_angles[3] = max(0, min(180, self.last_angles[3]))
            smooth_angles = list(self.last_angles)
            
            # ★ 触发条件：时间超过 3.5 秒，或者大臂已经降到了 55 度以下（快戳到桌子了）
            if (now - self.state_timer > 3.5) or (smooth_angles[1] <= 55):
                self.state = 'GRAB'
                self.state_timer = now
                smooth_angles[5] = 165
                self.get_logger().info('🤏 深度已到底部，猛烈闭合夹爪！')
            self._send(smooth_angles, duration=150)

        elif self.state == 'GRAB':
            smooth_angles = list(self.last_angles)
            smooth_angles[5] = 165
            if now - self.state_timer > 1.0:
                self.state = 'RETREAT'
                self.pub_tts.publish(String(data="抓到了，我抬起来看看。"))
            self._send(smooth_angles, duration=150)
        
        elif self.state == 'RETREAT':
            smooth_angles = list(self.last_angles)
            smooth_angles[5] = 165
            self.last_angles[1] -= 4 * self.DIR_S2
            self.last_angles[2] -= 4 * self.DIR_S3
            self.last_angles[3] -= 2 * self.DIR_S4
            smooth_angles[1] = self.last_angles[1]
            smooth_angles[2] = self.last_angles[2]
            smooth_angles[3] = self.last_angles[3]
            self._send(smooth_angles, duration=150)
            
            done = ((self.DIR_S2 == -1 and smooth_angles[1] >= 90) or (self.DIR_S2 == 1 and smooth_angles[1] <= 90))
            if done:
                self.state = 'IDLE'
                self.armed = False
                self.last_angles = list(self.OBSERVE_ANGLES)
                self.pub_tts.publish(String(data="这一轮抓取完成了。"))

def main(args=None):
    rclpy.init(args=args)
    node = BCInferenceAdjustNode()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        node.destroy_node()
        cv2.destroyAllWindows()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
