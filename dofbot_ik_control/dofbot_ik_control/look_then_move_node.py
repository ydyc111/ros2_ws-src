#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray, String
import time, math, threading
from Arm_Lib import Arm_Device

class LookThenMoveNode(Node):
    def __init__(self):
        super().__init__('look_then_move_node')
        
        # ================= 相机参数 =================
        self.cx_cam = 311.15    
        self.cy_cam = 250.89    
        self.cam_height = 0.165 
        self.fx = 498.65        
        self.fy = 500.33        
        
        # 调试偏移量
        self.X_offset = 0.0   
        self.Y_offset = 0.15  

        # ================= 核心标定参数 =================
        # 初始观察姿态
        self.OBSERVE_ANGLES = [90.0, 91.0, 15.0, 0.0, 90.0, 30.0] 
        
        # ★★★ 你实测的抓取黄金姿态 ★★★
        self.GRAB_ANGLES = [90.0, 80.0, 0.0, 5.0, 90.0, 30.0] 

        self.arm = Arm_Device()
        time.sleep(0.5)
        
        self.state = 'OBSERVE'
        self.target_x = 0.0
        self.target_y = 0.0
        self.vision_ready = False
        
        self.sub_target = self.create_subscription(Float32MultiArray, '/custom_target', self.vision_cb, 10)
        self.sub_trigger = self.create_subscription(String, '/start_grab', self.trigger_cb, 10)
        
        self.get_logger().info('=== 黄金姿态盲抓版 已启动 ===')
        self.reset_to_observe()

    def reset_to_observe(self):
        self.get_logger().info('-> 进入观察姿态，等待视觉锁定...')
        self.vision_ready = False
        for i in range(6):
            self.arm.Arm_serial_servo_write(i+1, int(self.OBSERVE_ANGLES[i]), 500)
        time.sleep(1.5)

    def vision_cb(self, msg):
        if self.state != 'OBSERVE': return
        if len(msg.data) < 4: return
        
        cx, cy, w_px, h_px, conf = msg.data
        if w_px < 15: return
        
        # 计算目标物理坐标
        X_cam = (cx - self.cx_cam) * self.cam_height / self.fx
        Y_cam = (cy - self.cy_cam) * self.cam_height / self.fy
        
        self.target_x = X_cam + self.X_offset
        self.target_y = -Y_cam + self.Y_offset  
        
        # 强制安全距离，防止目标太近
        if self.target_y < 0.15: 
            self.target_y = 0.20
            
        self.vision_ready = True
        self.get_logger().info(f'视觉锁定目标: X={self.target_x:.2f}m, Y={self.target_y:.2f}m', throttle_duration_sec=1.0)

    def trigger_cb(self, msg):
        if msg.data == 'GO' and self.state == 'OBSERVE':
            if not self.vision_ready:
                self.get_logger().error('❌ 视觉未锁定目标！')
                return
            self.get_logger().info('>>> 收到 GO 指令，启动黄金姿态盲抓!')
            self.state = 'APPROACH'
            threading.Thread(target=self.execute_grab).start()

    def execute_grab(self):
        # 1. 计算底座应该转多少度（对准目标）
        s1_aim = 90.0 + math.degrees(math.atan2(self.target_x, self.target_y))
        s1_aim = max(0.0, min(180.0, s1_aim))
        
        # 2. 组装目标姿态（使用你实测的黄金角度）
        target_grab = list(self.GRAB_ANGLES)
        target_grab[0] = s1_aim  # 底座根据视觉动态旋转
        target_grab[5] = 30.0    # 保持张开
        
        self.get_logger().info(f'--- 步骤 1：底座对准 {s1_aim:.0f}°，并下探到黄金抓取姿态 ---')
        for i, ang in enumerate(target_grab):
            # 动作时间改为 1000ms，让下探更平滑
            self.arm.Arm_serial_servo_write(i+1, int(ang), 1000)
        
        # 等待机械臂完全到位
        time.sleep(1.8)
        
        # 3. 闭合夹爪
        self.get_logger().info('--- 步骤 2：闭合夹爪！ ---')
        self.arm.Arm_serial_servo_write(6, 150, 500)
        time.sleep(0.8)
        
        # 4. 提起（把大臂角度减小 20 度，抬头）
        self.get_logger().info('--- 步骤 3：抬起大臂！ ---')
        lift_angle = max(45, int(target_grab[1] - 20))
        self.arm.Arm_serial_servo_write(2, lift_angle, 800)
        time.sleep(1.5)

        self.get_logger().info('>>> 抓取完成，恢复观察姿态。')
        self.state = 'OBSERVE'
        self.reset_to_observe()

def main(args=None):
    rclpy.init(args=args)
    node = LookThenMoveNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
