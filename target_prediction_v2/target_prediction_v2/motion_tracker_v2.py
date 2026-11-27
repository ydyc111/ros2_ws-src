#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import PointStamped
from cv_bridge import CvBridge
import cv2
import numpy as np
import onnxruntime as ort


class MotionTrackerV2(Node):
    def __init__(self):
        super().__init__('motion_tracker_v2')
        self.bridge = CvBridge()

        self.model_path = self.declare_parameter(
            'model_path', '/home/smp/models/yolov8n.onnx').value
        self.target_class_id = int(self.declare_parameter(
            'target_class_id', -1).value)
        self.conf_threshold = float(self.declare_parameter(
            'conf_threshold', 0.35).value)
        self.detect_interval = int(self.declare_parameter(
            'detect_interval', 6).value)
        self.tracker_type = self.declare_parameter(
            'tracker_type', 'CSRT').value
        self.lost_limit = int(self.declare_parameter(
            'lost_limit', 5).value)

        self.session = ort.InferenceSession(self.model_path, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape
        self.in_h = self.input_shape[2]
        self.in_w = self.input_shape[3]
        self.get_logger().info(f'模型输入尺寸: {self.in_w}x{self.in_h}')

        self.tracker = None
        self.frame_count = 0
        self.lost_count = 0

        self.sub_img = self.create_subscription(
            Image, '/image_raw', self.image_callback, 10)
        self.pub_track = self.create_publisher(
            PointStamped, '/target_track_v2', 10)

        self.get_logger().info('=== motion_tracker_v2 启动 ===')

    def _create_tracker(self):
        if self.tracker_type.upper() == 'KCF':
            if hasattr(cv2, 'TrackerKCF_create'):
                return cv2.TrackerKCF_create()
            return cv2.legacy.TrackerKCF_create()
        if self.tracker_type.upper() == 'MOSSE':
            if hasattr(cv2, 'TrackerMOSSE_create'):
                return cv2.TrackerMOSSE_create()
            return cv2.legacy.TrackerMOSSE_create()
        if hasattr(cv2, 'TrackerCSRT_create'):
            return cv2.TrackerCSRT_create()
        return cv2.legacy.TrackerCSRT_create()

    def _yolo_detect(self, frame):
        h, w = frame.shape[:2]
        
        # 预处理
        img = cv2.resize(frame, (self.in_w, self.in_h))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = img.transpose(2, 0, 1)
        img = np.expand_dims(img, axis=0)

        # 推理
        outputs = self.session.run(None, {self.input_name: img})[0]
        
        # 解析输出
        out = outputs[0] if outputs.ndim == 3 else outputs
        if out.shape[0] == 84:
            out = out.T

        boxes = out[:, :4]
        if self.target_class_id >= 0:
            scores = out[:, 4 + self.target_class_id]
        else:
            scores = out[:, 4:].max(axis=1)

        idx = int(np.argmax(scores))
        score = float(scores[idx])
        if score < self.conf_threshold:
            return None, 0.0

        cx_n, cy_n, bw_n, bh_n = boxes[idx]
        
        # ★ 核心修复：YOLOv8 输出的是相对于模型输入尺寸(in_w, in_h)的绝对像素值
        # 需要将其按比例映射回原图尺寸(w, h)
        scale_x = w / self.in_w
        scale_y = h / self.in_h

        cx = float(cx_n) * scale_x
        cy = float(cy_n) * scale_y
        bw = float(bw_n) * scale_x
        bh = float(bh_n) * scale_y

        x = int(cx - bw / 2)
        y = int(cy - bh / 2)
        bw = int(bw)
        bh = int(bh)

        # ★ 增加严格的边界保护，防止负数或超大数值导致跟踪器内存崩溃
        x = max(0, x)
        y = max(0, y)
        bw = max(10, min(w - x, bw))
        bh = max(10, min(h - y, bh))

        return (x, y, bw, bh), score

    def image_callback(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception as e:
            self.get_logger().error(f'cv_bridge error: {e}')
            return

        self.frame_count += 1
        cx = cy = None
        score = 0.0

        need_detect = (self.tracker is None or
                       self.frame_count % self.detect_interval == 0)
        if need_detect:
            bbox, score = self._yolo_detect(frame)
            if bbox is not None:
                try:
                    self.tracker = self._create_tracker()
                    self.tracker.init(frame, bbox)
                    cx = bbox[0] + bbox[2] / 2.0
                    cy = bbox[1] + bbox[3] / 2.0
                    self.lost_count = 0
                except Exception as e:
                    self.get_logger().warn(f'tracker init failed: {e}')
                    self.tracker = None
        else:
            try:
                ok, bbox = self.tracker.update(frame)
            except Exception:
                ok, bbox = False, None
            if ok:
                cx = bbox[0] + bbox[2] / 2.0
                cy = bbox[1] + bbox[3] / 2.0
                self.lost_count = 0
            else:
                self.lost_count += 1
                if self.lost_count >= self.lost_limit:
                    self.tracker = None

        if cx is None or cy is None:
            return

        out = PointStamped()
        out.header = msg.header
        out.point.x = float(cx)
        out.point.y = float(cy)
        out.point.z = float(score)
        self.pub_track.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = MotionTrackerV2()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
