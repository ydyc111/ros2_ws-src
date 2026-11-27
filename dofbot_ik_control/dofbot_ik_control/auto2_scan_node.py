#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray
import time
import random
import threading
from Arm_Lib import Arm_Device

class Auto2ScanNode(Node):
    def __init__(self):
        super().__init__('auto2_scan_node')

        self.s1_limits = (40.0, 140.0)
        self.s3_limits = (15.0, 50.0)
        
        # 扫描阶段参数
        self.SCAN_SPEED = 2.5     
        self.SCAN_DELAY = 0.1
        
        # 追踪阶段参数
        self.MIN_CONF = 0.35
        self.CENTER_ERR_X = 100.0  # ★ 放大死区，只要在中间 ±100 像素就直接锁
        self.CENTER_ERR_Y = 100.0
        
        self.cur_s1, self.cur_s2, self.cur_s3 = 90.0, 91.0, 15.0
        self.cur_s4, self.cur_s5 = 0.0, 90.0

        self.state = 'SCANNING' 
        self.target_s1 = self.cur_s1
        self.target_s3 = self.cur_s3
        
        self.hit_count = 0
        self.REQUIRED_HITS = 2
        self.last_msg_time = 0.0
        
        # 步进抓拍参数
        self.last_step_time = 0.0
        self.STEP_COOLDOWN = 0.6 # 每次微调后强制等 0.6 秒
        
        self.lock = threading.Lock()
        self.arm = Arm_Device()
        time.sleep(0.5)
        self.arm.Arm_serial_servo_write(6, 30, 500)

        self.sub_target = self.create_subscription(Float32MultiArray, '/custom_target', self.vision_cb, 10)
        self.get_logger().info('=== 修正方向+大死区锁定版启动 ===')
        threading.Thread(target=self.scan_loop, daemon=True).start()

    def pick_random_target(self):
        self.target_s1 = random.uniform(*self.s1_limits)
        self.target_s3 = random.uniform(*self.s3_limits)

    def vision_cb(self, msg):
        if len(msg.data) < 4: return
        cx, cy, w_px, h_px, conf = msg.data
        now = time.time()

        if conf < self.MIN_CONF: return

        with self.lock:
            self.last_msg_time = now
            
            if self.state == 'SCANNING':
                self.state = 'TRACKING'
                self.hit_count = 0
                self.last_step_time = now
                self.get_logger().info(f'👀 连续搜寻命中，刹车确认 (cx={cx:.0f})')
                return

            if self.state == 'TRACKING':
                err_x = cx - 320.0
                err_y = cy - 240.0
                
                # 如果落入 ±100 的大死区，开始计数
                if abs(err_x) < self.CENTER_ERR_X and abs(err_y) < self.CENTER_ERR_Y:
                    self.hit_count += 1
                    self.get_logger().info(f'✅ 稳定居中 {self.hit_count}/{self.REQUIRED_HITS} (conf={conf:.2f})')
                    if self.hit_count >= self.REQUIRED_HITS:
                        self.state = 'LOCKED'
                        self.get_logger().info('========================================')
                        self.get_logger().info('🔒 目标确认无误，死死锁定！')
                        self.get_logger().info('========================================')
                else:
                    if now - self.last_step_time > self.STEP_COOLDOWN:
                        self.hit_count = 0 
                        
                        # ★ 修正方向：去掉负号，目标在左边就向左转
                        d_s1 = max(-1.2, min(1.2, err_x * 0.02))
                        # Y轴：如果发现上下也是反的，请把这里的 -err_y 改成 err_y
                        d_s3 = max(-0.8, min(0.8, -err_y * 0.01)) 
                        
                        self.cur_s1 = max(0.0, min(180.0, self.cur_s1 + d_s1))
                        self.cur_s3 = max(10.0, min(90.0, self.cur_s3 + d_s3))
                        
                        self.target_s1 = self.cur_s1
                        self.target_s3 = self.cur_s3
                        self.last_step_time = now
                        
                        self.get_logger().info(f'👣 步进微调，等待画面清晰... 误差({err_x:.0f})')

    def scan_loop(self):
        self.pick_random_target()

        while rclpy.ok():
            with self.lock:
                state = self.state

            if state == 'SCANNING':
                with self.lock:
                    if abs(self.cur_s1 - self.target_s1) < self.SCAN_SPEED and abs(self.cur_s3 - self.target_s3) < self.SCAN_SPEED:
                        self.pick_random_target()
                    
                    if self.cur_s1 < self.target_s1: self.cur_s1 = min(self.target_s1, self.cur_s1 + self.SCAN_SPEED)
                    else: self.cur_s1 = max(self.target_s1, self.cur_s1 - self.SCAN_SPEED)
                    
                    if self.cur_s3 < self.target_s3: self.cur_s3 = min(self.target_s3, self.cur_s3 + self.SCAN_SPEED)
                    else: self.cur_s3 = max(self.target_s3, self.cur_s3 - self.SCAN_SPEED)

                    snap = [self.cur_s1, self.cur_s2, self.cur_s3, self.cur_s4, self.cur_s5]

                for i, ang in enumerate(snap):
                    self.arm.Arm_serial_servo_write(i + 1, int(ang), 150)
                time.sleep(self.SCAN_DELAY)

            elif state == 'TRACKING':
                with self.lock:
                    now = time.time()
                    if now - self.last_msg_time > 3.0:
                        self.get_logger().warn('⏱ 跟踪丢失，恢复搜寻')
                        self.state = 'SCANNING'
                        self.hit_count = 0
                        self.pick_random_target()
                        continue
                    
                    snap = [self.cur_s1, self.cur_s2, self.cur_s3, self.cur_s4, self.cur_s5]

                for i, ang in enumerate(snap):
                    self.arm.Arm_serial_servo_write(i + 1, int(ang), 100)
                time.sleep(0.05)

            elif state == 'LOCKED':
                time.sleep(0.5)

def main(args=None):
    rclpy.init(args=args)
    node = Auto2ScanNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
