#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray
import time, threading
from Arm_Lib import Arm_Device

class AutoScanNode(Node):
    def __init__(self):
        super().__init__('auto_scan_node')
        
        # ================= 核心扫视参数 =================
        # 1号 底座：左右大范围搜索
        self.s1_min, self.s1_max, self.s1_step = 30.0, 150.0, 2.0
        # 2号 大臂：控制整体高度（75~91度）
        self.s2_min, self.s2_max, self.s2_step = 75.0, 91.0, 1.0
        # 3号 小臂：控制俯仰幅度（15~50度）
        self.s3_min, self.s3_max, self.s3_step = 15.0, 50.0, 2.0
        # 4号 腕转：小幅摆动，增加画面动态
        self.s4_min, self.s4_max, self.s4_step = -5.0, 5.0, 1.0
        # 5号 腕俯：镜头上下抬头低头（70~110度）
        self.s5_min, self.s5_max, self.s5_step = 70.0, 110.0, 2.0
        
        self.SCAN_DELAY = 0.08  # 扫视延迟，越小越快
        
        # 初始状态
        self.cur_s1, self.cur_s2, self.cur_s3 = 90.0, 91.0, 15.0
        self.cur_s4, self.cur_s5 = 0.0, 90.0
        
        self.state = 'SCANNING'
        
        self.arm = Arm_Device()
        time.sleep(0.5)
        
        # 夹爪保持张开
        self.arm.Arm_serial_servo_write(6, 30, 500)
        
        self.sub_target = self.create_subscription(Float32MultiArray, '/custom_target', self.vision_cb, 10)
        
        self.get_logger().info('=== 全方位立体扫视启动 (1/2/3/4/5号全联动) ===')
        threading.Thread(target=self.scan_loop, daemon=True).start()

    def vision_cb(self, msg):
        if self.state != 'SCANNING': return
        if len(msg.data) < 4: return
        
        cx, cy, w_px, h_px, conf = msg.data
        if w_px < 30 or conf < 0.5: return 
        
        # ★ 锁定目标！
        self.state = 'LOCKED'
        self.get_logger().info(f'🎯 发现目标！(画面坐标: {cx:.0f}, {cy:.0f})')
        self.get_logger().info(f'🔒 锁定关节角度: 1号:{self.cur_s1:.0f}°, 2号:{self.cur_s2:.0f}°, 3号:{self.cur_s3:.0f}°, 4号:{self.cur_s4:.0f}°, 5号:{self.cur_s5:.0f}°')
        
        # 稍微停顿一下，不再更新扫视

    def scan_loop(self):
        # 记录各个关节的运动方向（1向右，-1向左）
        dir_s1, dir_s2, dir_s3, dir_s4, dir_s5 = 1, 1, 1, 1, 1
        
        while rclpy.ok():
            if self.state == 'SCANNING':
                # --- 1. 1号底座左右扫动 ---
                self.cur_s1 += dir_s1 * self.s1_step
                if self.cur_s1 >= self.s1_max: self.cur_s1 = self.s1_max; dir_s1 = -1
                elif self.cur_s1 <= self.s1_min: self.cur_s1 = self.s1_min; dir_s1 = 1

                # --- 2. 2号大臂小幅俯仰 ---
                self.cur_s2 += dir_s2 * self.s2_step
                if self.cur_s2 >= self.s2_max: self.cur_s2 = self.s2_max; dir_s2 = -1
                elif self.cur_s2 <= self.s2_min: self.cur_s2 = self.s2_min; dir_s2 = 1

                # --- 3. 3号小臂大范围扫动 ---
                self.cur_s3 += dir_s3 * self.s3_step
                if self.cur_s3 >= self.s3_max: self.cur_s3 = self.s3_max; dir_s3 = -1
                elif self.cur_s3 <= self.s3_min: self.cur_s3 = self.s3_min; dir_s3 = 1
                
                # --- 4. 4号腕转轻微摆动 ---
                self.cur_s4 += dir_s4 * self.s4_step
                if self.cur_s4 >= self.s4_max: self.cur_s4 = self.s4_max; dir_s4 = -1
                elif self.cur_s4 <= self.s4_min: self.cur_s4 = self.s4_min; dir_s4 = 1

                # --- 5. 5号腕部俯仰 ---
                self.cur_s5 += dir_s5 * self.s5_step
                if self.cur_s5 >= self.s5_max: self.cur_s5 = self.s5_max; dir_s5 = -1
                elif self.cur_s5 <= self.s5_min: self.cur_s5 = self.s5_min; dir_s5 = 1

                # 下发指令
                self.arm.Arm_serial_servo_write(1, int(self.cur_s1), 150)
                self.arm.Arm_serial_servo_write(2, int(self.cur_s2), 150)
                self.arm.Arm_serial_servo_write(3, int(self.cur_s3), 150)
                self.arm.Arm_serial_servo_write(4, int(self.cur_s4), 150)
                self.arm.Arm_serial_servo_write(5, int(self.cur_s5), 150)
                
                time.sleep(self.SCAN_DELAY)
                
            else:
                time.sleep(0.5)

def main(args=None):
    rclpy.init(args=args)
    node = AutoScanNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
