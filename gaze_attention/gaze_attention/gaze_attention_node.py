#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import json
import time
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ---------------- 算法常量 ----------------
MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0), (0.0, -63.6, -12.5), (-43.3, 32.7, -26.0),
    (43.3, 32.7, -26.0), (-28.9, -28.9, -24.1), (28.9, -28.9, -24.1)
], dtype=np.float64)
LANDMARK_IDS = [1, 152, 33, 263, 61, 291]

class EMAFilter:
    def __init__(self, alpha=0.25):
        self.alpha = alpha
        self.vals = {}
    def update(self, key, val):
        if key not in self.vals: self.vals[key] = val
        else: self.vals[key] = self.alpha * val + (1 - self.alpha) * self.vals[key]
        return self.vals[key]

class GazeStateMachine:
    def __init__(self):
        self.state = "Focus"
        self.counter = 0
    def update(self, pitch, yaw, dx, dy, p_thr_down, p_thr_up, y_thr, i_thr):
        if pitch > p_thr_down: inst = "Head_Down"
        elif pitch < p_thr_up: inst = "Head_Up"
        elif abs(yaw) > y_thr: inst = "Looking_Away"
        elif abs(dx) > i_thr or abs(dy) > i_thr: inst = "Eyes_Distracted"
        else: inst = "Focus"
        
        if inst != self.state:
            self.counter += 1
            if self.counter >= 5:
                self.state = inst
                self.counter = 0
        else: 
            self.counter = 0
        return self.state

class GazeAttentionNode(Node):
    def __init__(self):
        super().__init__("gaze_attention_node")
        
        # 参数声明
        self.declare_parameter("model_path", os.path.expanduser("~/models/face_landmarker.task"))
        self.declare_parameter("yaw_thr", 20.0)
        self.declare_parameter("pitch_down_thr", 20.0)
        self.declare_parameter("pitch_up_thr", -15.0)
        self.declare_parameter("iris_thr", 0.35)
        
        self.model_path = self.get_parameter("model_path").value
        self.yaw_thr = self.get_parameter("yaw_thr").value
        self.pitch_down_thr = self.get_parameter("pitch_down_thr").value
        self.pitch_up_thr = self.get_parameter("pitch_up_thr").value
        self.iris_thr = self.get_parameter("iris_thr").value
        
        # 初始化 MediaPipe
        if not os.path.exists(self.model_path):
            self.get_logger().error(f"模型不存在: {self.model_path}")
            raise FileNotFoundError(self.model_path)
        
        base_options = mp_python.BaseOptions(model_asset_path=self.model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options, running_mode=vision.RunningMode.VIDEO, num_faces=1
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)
        
        # 初始化滤波器与状态机
        self.ema_p = EMAFilter(0.25)
        self.ema_y = EMAFilter(0.25)
        self.ema_dx = EMAFilter(0.25)
        self.ema_dy = EMAFilter(0.25)
        self.sm = GazeStateMachine()
        
        self.bridge = CvBridge()
        self.ts_ms = 0
        self.t0 = time.time()
        self.last_print = 0.0
        
        # 发布者与订阅者
        self.pub_state = self.create_publisher(String, "/gaze_attention_state", 10)
        self.pub_img = self.create_publisher(Image, "/gaze_attention_image", 10)
        self.pub_tts = self.create_publisher(String, "/ros_piper/speak", 10)
        
        self.create_subscription(Image, "/image_raw", self.cb, 10)
        
        # 【新增】订阅面部情绪节点，获取疲劳度（用于判断眨眼/闭眼）
        self.latest_visual = None
        self.create_subscription(String, "/face_behavior_state", self.cb_visual, 10)
        
        # 【新增】防误报和持续走神计时器
        self.is_distracted = False
        self.distraction_start_time = 0.0
        self.last_warn_time = 0.0
        
        self.get_logger().info("视线追踪与注意力报警节点已启动...")

    def cb_visual(self, msg: String):
        """接收面部情绪节点的疲劳度数据"""
        try:
            self.latest_visual = json.loads(msg.data)
        except:
            pass

    def get_head_pose(self, landmarks, w, h):
        image_points = np.array([(landmarks[i].x * w, landmarks[i].y * h) for i in LANDMARK_IDS], dtype=np.float64)
        cam_mat = np.array([[w, 0, w/2], [0, w, h/2], [0, 0, 1]], dtype=np.float64)
        dist = np.zeros((4, 1))
        success, rvec, tvec = cv2.solvePnP(MODEL_POINTS, image_points, cam_mat, dist, flags=cv2.SOLVEPNP_SQPNP)
        if not success: 
            return None, None
        
        rmat, _ = cv2.Rodrigues(rvec)
        # 关键修复：改用 RQDecomp3x3，比 decomposeProjectionMatrix 更稳定
        euler, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
        pitch, yaw = euler[0], euler[1]
        
        # 关键修复：强制角度规范化，防止跨越 180 度时发生翻转跳跃
        if pitch > 90: pitch -= 180
        elif pitch < -90: pitch += 180
        
        if yaw > 90: yaw -= 180
        elif yaw < -90: yaw += 180
        
        return (pitch, yaw), (image_points, rvec, tvec, cam_mat, dist)

    def get_iris_offset(self, landmarks, w, h):
        def calc(inner, outer, iris, top, bot):
            p_in, p_out = np.array([landmarks[inner].x*w, landmarks[inner].y*h]), np.array([landmarks[outer].x*w, landmarks[outer].y*h])
            p_iris = np.array([landmarks[iris].x*w, landmarks[iris].y*h])
            p_top, p_bot = np.array([landmarks[top].x*w, landmarks[top].y*h]), np.array([landmarks[bot].x*w, landmarks[bot].y*h])
            ew, eh = np.linalg.norm(p_in - p_out), np.linalg.norm(p_top - p_bot)
            center = (p_in + p_out) / 2.0
            return (p_iris[0]-center[0])/(ew/2+1e-6), (p_iris[1]-center[1])/(eh/2+1e-6)
        l_dx, l_dy = calc(133, 33, 468, 159, 145)
        r_dx, r_dy = calc(362, 263, 473, 386, 374)
        return (l_dx + r_dx)/2.0, (l_dy + r_dy)/2.0

    def cb(self, msg: Image):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        h, w = frame.shape[:2]
        # 降采样提升性能
        small = cv2.resize(frame, (320, int(320*h/w)))
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        
        self.ts_ms += 33
        res = self.landmarker.detect_for_video(mp_img, self.ts_ms)
        t = time.time() - self.t0
        
        # 默认 payload
        payload = {"stamp": round(t, 2), "status": "Unknown", "pitch": 0.0, "yaw": 0.0, "iris_dx": 0.0, "iris_dy": 0.0}
        
        if res.face_landmarks:
            lm = res.face_landmarks[0]
            angles, pnp_data = self.get_head_pose(lm, w, h)
            if angles:
                pitch = self.ema_p.update("p", angles[0])
                yaw = self.ema_y.update("y", angles[1])
                
                if abs(yaw) < self.yaw_thr and abs(pitch) < self.pitch_down_thr:
                    r_dx, r_dy = self.get_iris_offset(lm, w, h)
                    dx = self.ema_dx.update("dx", r_dx)
                    dy = self.ema_dy.update("dy", r_dy)
                else:
                    dx, dy = 0.0, 0.0
                
                status = self.sm.update(pitch, yaw, dx, dy, self.pitch_down_thr, self.pitch_up_thr, self.yaw_thr, self.iris_thr)
                payload.update({"status": status, "pitch": round(pitch,1), "yaw": round(yaw,1), "iris_dx": round(dx,2), "iris_dy": round(dy,2)})
                
                # 可视化
                color = (0, 255, 0) if status == "Focus" else ((0, 255, 255) if "Away" in status or "Distracted" in status else (0, 0, 255))
                cv2.putText(frame, f"Gaze: {status}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                cv2.putText(frame, f"P: {pitch:.1f} Y: {yaw:.1f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
                
                if pnp_data:
                    _, rvec, tvec, cam_mat, dist = pnp_data
                    axis = np.float32([[30,0,0], [0,30,0], [0,0,30]]).reshape(-1,3)
                    imgpts, _ = cv2.projectPoints(axis, rvec, tvec, cam_mat, dist)
                    nose = tuple(map(int, pnp_data[0][0]))
                    cv2.line(frame, nose, tuple(map(int, imgpts[2][0])), (255, 0, 0), 2)

        # ================= 优化版：状态融合与持续走神报警 =================
        current_status = payload["status"]
        
        # 读取面部疲劳度 (如果没收到消息则默认为0)
        fatigue = 0.0
        if self.latest_visual:
            fatigue = self.latest_visual.get("psych_state", {}).get("fatigue", 0.0)

        # 判断是否走神：视线偏移 或 极度疲劳（眨眼慢/闭眼）
        is_bad_vision = current_status in ["Looking_Away", "Eyes_Distracted", "Head_Down", "Head_Up"]
        is_fatigued = fatigue > 0.75 
        
        is_currently_distracted = is_bad_vision or is_fatigued

        current_time = time.time()

        if is_currently_distracted:
            if not self.is_distracted:
                self.is_distracted = True
                self.distraction_start_time = current_time
            else:
                duration = current_time - self.distraction_start_time
                
                # 连续走神超过 3 秒，且距离上次报警超过 15 秒，才发声！
                if duration > 3.0 and (current_time - self.last_warn_time > 15.0):
                    # 根据不同原因，发出不同警告
                    if is_fatigued:
                        warn_text = "检测到严重疲劳，请休息一下吧！"
                    elif current_status == "Head_Down":
                        warn_text = "别低头玩手机了，请抬头保持专注！"
                    else:
                        warn_text = "请保持专注力，不要东张西望！"
                        
                    self.pub_tts.publish(String(data=warn_text))
                    self.last_warn_time = current_time
                    self.get_logger().warn(f"⚠️ 持续异常 {duration:.1f} 秒 ({current_status} / 疲劳:{fatigue:.2f})，已警告！")
        else:
            # 状态恢复正常
            self.is_distracted = False
            self.distraction_start_time = 0.0
        # ==================================================================

        # 全局只发布一次状态！
        self.pub_state.publish(String(data=json.dumps(payload, ensure_ascii=False)))
        self.pub_img.publish(self.bridge.cv2_to_imgmsg(frame, encoding="bgr8"))
        
        if t - self.last_print >= 1.0:
            self.last_print = t
            self.get_logger().info(f"[{t:.1f}s] Gaze: {payload['status']:<15} | 疲劳:{fatigue:.2f} | P:{payload['pitch']:+.1f} Y:{payload['yaw']:+.1f}")

    def destroy_node(self):
        self.landmarker.close()
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    node = GazeAttentionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
