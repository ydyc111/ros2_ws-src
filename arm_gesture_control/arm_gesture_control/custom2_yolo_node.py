#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray
from cv_bridge import CvBridge
import cv2
import numpy as np
import onnxruntime as ort
import time

class CustomYoloNode(Node):
    def __init__(self):
        super().__init__('custom2_yolo_node')
        self.bridge = CvBridge()

        self.MIN_CONF = 0.35   
        self.MAX_W = 250       
        self.MAX_H = 350       
        self.MIN_ASPECT = 1.0  
        self.MAX_ASPECT = 3.5  
        
        self.COLOR_LOWER = np.array([5, 40, 40])
        self.COLOR_UPPER = np.array([35, 255, 255])
        self.MIN_COLOR_RATIO = 0.05 
        
        # ★ 防跳变记忆
        self.last_cx = None
        self.last_cy = None
        self.last_seen_time = 0.0
        self.MAX_JUMP = 100 # 像素跳变阈值
        
        model_path = '/home/smp/models/best.onnx'
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(model_path, sess_options, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name

        self.sub_img = self.create_subscription(Image, '/image_raw', self.image_callback, 10)
        self.pub_target = self.create_publisher(Float32MultiArray, '/custom_target', 10)
        self.pub_dbg_img = self.create_publisher(Image, '/custom_dbg_image', 10)

    def image_callback(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception:
            return

        orig_h, orig_w = frame.shape[:2]
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (640, 640))
        img_input = img_resized.transpose(2, 0, 1)[np.newaxis].astype(np.float32) / 255.0

        outputs = self.session.run(None, {self.input_name: img_input})[0]
        preds = np.squeeze(outputs).T
        scores = np.max(preds[:, 4:], axis=1)
        
        valid_mask = scores > self.MIN_CONF
        boxes_640 = preds[valid_mask, :4]
        scores_valid = scores[valid_mask]

        candidates = []
        
        if len(boxes_640) > 0:
            scale_x = orig_w / 640.0
            scale_y = orig_h / 640.0
            
            for i in range(len(boxes_640)):
                cx, cy, w, h = boxes_640[i]
                conf = float(scores_valid[i])
                
                real_cx, real_cy = cx * scale_x, cy * scale_y
                real_w, real_h = w * scale_x, h * scale_y
                ar = real_h / real_w if real_w > 0 else 0
                
                x1 = int(max(0, real_cx - real_w/2))
                y1 = int(max(0, real_cy - real_h/2))
                x2 = int(min(orig_w, real_cx + real_w/2))
                y2 = int(min(orig_h, real_cy + real_h/2))
                
                if (real_w > self.MAX_W or real_h > self.MAX_H or 
                    not (self.MIN_ASPECT < ar < self.MAX_ASPECT)):
                    continue
                    
                roi = frame[y1:y2, x1:x2]
                if roi.size > 0:
                    hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                    color_mask = cv2.inRange(hsv_roi, self.COLOR_LOWER, self.COLOR_UPPER)
                    color_ratio = np.sum(color_mask > 0) / color_mask.size
                    if color_ratio < self.MIN_COLOR_RATIO:
                        continue
                
                candidates.append({
                    'cx': real_cx, 'cy': real_cy, 'conf': conf,
                    'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2
                })

        best_target = None
        now = time.time()

        if len(candidates) > 0:
            if self.last_cx is not None and (now - self.last_seen_time < 1.5):
                best_dist = 1e18
                for c in candidates:
                    dist = abs(c['cx'] - self.last_cx) + abs(c['cy'] - self.last_cy)
                    if dist < best_dist:
                        best_dist = dist
                        best_target = c
            else:
                best_target = max(candidates, key=lambda c: c['conf'])

            if best_target is not None and self.last_cx is not None and (now - self.last_seen_time < 1.0):
                jump = abs(best_target['cx'] - self.last_cx) + abs(best_target['cy'] - self.last_cy)
                if jump > self.MAX_JUMP:
                    best_target = None # 丢弃跳变目标

        if best_target is not None:
            self.last_cx = best_target['cx']
            self.last_cy = best_target['cy']
            self.last_seen_time = now

            tmsg = Float32MultiArray()
            tmsg.data = [
                float(best_target['cx']), float(best_target['cy']),
                float(best_target['x2'] - best_target['x1']), float(best_target['y2'] - best_target['y1']),
                float(best_target['conf'])
            ]
            self.pub_target.publish(tmsg)

            cv2.rectangle(frame, (best_target['x1'], best_target['y1']), 
                          (best_target['x2'], best_target['y2']), (0, 255, 0), 2)
            cv2.circle(frame, (int(best_target['cx']), int(best_target['cy'])), 5, (0, 0, 255), -1)
            
            cv2.putText(frame, f"Gourd: {best_target['conf']:.2f}", 
                        (best_target['x1'], best_target['y1'] - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            self.get_logger().info(f"🎯 发送目标 cx={best_target['cx']:.0f}, conf={best_target['conf']:.2f}", throttle_duration_sec=0.5)
        else:
            if now - self.last_seen_time > 1.0:
                self.last_cx = None

        out_msg = self.bridge.cv2_to_imgmsg(frame, 'bgr8')
        out_msg.header = msg.header
        self.pub_dbg_img.publish(out_msg)

def main(args=None):
    rclpy.init(args=args)
    node = CustomYoloNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
