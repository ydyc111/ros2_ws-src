#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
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
            self.arm.Arm_serial_servo_write(i+1, self.OBSERVE_ANGLES[i], 500)
            time.sleep(0.15)
        time.sleep(1.5)
        
        self.last_angles = list(self.OBSERVE_ANGLES)
        self.last_time = time.time()
        
        self.state = 'APPROACH' 
        self.state_timer = 0.0
        self.approach_start_time = 0.0
        
        # =====================================================
        # ★ 方向配置：完全按照你的要求
        # =====================================================
        self.DIR_S2 = -1  # 大臂下压
        self.DIR_S3 = -1  # 3号小臂：向低角度倾斜（下探）
        self.DIR_S4 = 1   # 4号腕部：向大角度倾斜（前探）
        
        self.sub_img = self.create_subscription(Image, '/image_raw', self.img_cb, 10)
        self.get_logger().info('=== VLA 三轴微量补偿版启动 ===')

    def img_cb(self, msg):
        now = time.time()
        if now - self.last_time < 0.2:
            return
        self.last_time = now

        try:
            frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception:
            return
        
        # 预处理
        img_resized = cv2.resize(frame, (224, 224))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img = img_rgb.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img = (img - mean) / std
        img = img.transpose(2, 0, 1)
        img = np.expand_dims(img, axis=0)
        img = img.astype(np.float32)
        
        cv2.imshow("Model View", img_resized)
        cv2.waitKey(1)
        
        # 推理
        try:
            outputs = self.session.run(None, {self.input_name: img})[0][0]
            pred_angles = outputs * 180.0
        except Exception as e:
            self.get_logger().error(f"推理失败: {e}")
            return
        
        # 平滑
        smooth_angles = []
        for i in range(6):
            target = pred_angles[i]
            if abs(target - self.last_angles[i]) > 4.0:
                target = self.last_angles[i] + 4.0 * np.sign(target - self.last_angles[i])
            final_val = int(0.8 * self.last_angles[i] + 0.2 * target)
            final_val = max(0, min(180, final_val))
            smooth_angles.append(final_val)

        # ================= 状态机逻辑 =================
        if self.state == 'APPROACH':
            self.last_angles = smooth_angles
            if self.approach_start_time == 0.0:
                self.approach_start_time = now
                
            if smooth_angles[1] < 85 or (now - self.approach_start_time > 3.0):
                self.state = 'FORCE_DOWN'
                self.state_timer = now
                self.get_logger().info('🚀 视觉定位完成，开启 2/3/4 三轴微量补偿！')

        elif self.state == 'FORCE_DOWN':
            # ★ 核心修改：微小步长（每次1度），量一定要少
            self.last_angles[1] += 1 * self.DIR_S2  # 大臂微降
            self.last_angles[2] += 1 * self.DIR_S3  # 小臂低角度
            self.last_angles[3] += 1 * self.DIR_S4  # 4号大角度前探
            
            # 安全限幅
            self.last_angles[1] = max(40, min(120, self.last_angles[1]))
            self.last_angles[2] = max(15, min(90, self.last_angles[2]))
            self.last_angles[3] = max(0, min(180, self.last_angles[3]))
            
            smooth_angles = list(self.last_angles)
            
            # 下探持续 1.0 秒（约变化 5 度）后抓取
            if now - self.state_timer > 1.0:
                self.state = 'GRAB'
                self.state_timer = now
                smooth_angles[5] = 165  # 闭合夹爪
                self.get_logger().info('🤏 微量补偿完成，死死闭合夹爪！')

        elif self.state == 'GRAB':
            smooth_angles = list(self.last_angles)
            smooth_angles[5] = 165
            if now - self.state_timer > 1.0: 
                self.state = 'RETREAT'
                self.get_logger().info('⬆️ 夹紧完毕，强行抬起大臂！')
        
        elif self.state == 'RETREAT':
            smooth_angles = list(self.last_angles)
            smooth_angles[5] = 165
            
            # 抬臂复位（反向回退）
            self.last_angles[1] -= 4 * self.DIR_S2
            self.last_angles[2] -= 4 * self.DIR_S3
            self.last_angles[3] -= 2 * self.DIR_S4
            
            smooth_angles[1] = self.last_angles[1]
            smooth_angles[2] = self.last_angles[2]
            smooth_angles[3] = self.last_angles[3]
            
            if (self.DIR_S2 == -1 and smooth_angles[1] >= 90) or (self.DIR_S2 == 1 and smooth_angles[1] <= 90):
                self.state = 'APPROACH'
                self.approach_start_time = now
                self.last_angles = list(self.OBSERVE_ANGLES)
                self.get_logger().info('🔄 复位，准备下一次')

        # 下发指令
        try:
            for i in range(6):
                self.arm.Arm_serial_servo_write(i+1, smooth_angles[i], 150)
                time.sleep(0.015)
        except Exception:
            pass
            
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
