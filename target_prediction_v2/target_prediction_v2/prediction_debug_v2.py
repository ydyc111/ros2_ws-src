#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import PointStamped
from std_msgs.msg import String, Float32MultiArray
from cv_bridge import CvBridge
import cv2
from collections import deque
class PredictionDebugV2(Node):
    def __init__(self):
        super().__init__('prediction_debug_v2')
        self.bridge = CvBridge()
        self.track = None
        self.pred = None
        self.state = 'UNKNOWN'
        self.traj = []
        self.history = deque(maxlen=120)
        self.sub_img = self.create_subscription(
            Image, '/image_raw', self.image_cb, 10)
        self.sub_track = self.create_subscription(
            PointStamped, '/target_track_v2', self.track_cb, 10)
        self.sub_pred = self.create_subscription(
            PointStamped, '/target_predicted_v2', self.pred_cb, 10)
        self.sub_state = self.create_subscription(
            String, '/motion_state_v2', self.state_cb, 10)
        self.sub_traj = self.create_subscription(
            Float32MultiArray, '/predicted_trajectory_v2', self.traj_cb, 10)
        self.pub_img = self.create_publisher(
            Image, '/prediction_debug_image', 10)
        self.get_logger().info('=== prediction_debug_v2 启动 ===')
    def track_cb(self, msg):
        self.track = (msg.point.x, msg.point.y)
        self.history.append(self.track)
    def pred_cb(self, msg):
        self.pred = (msg.point.x, msg.point.y)
    def state_cb(self, msg):
        self.state = msg.data
    def traj_cb(self, msg):
        data = list(msg.data)
        pts = []
        for i in range(0, len(data) - 2, 3):
            pts.append((data[i + 1], data[i + 2]))
        self.traj = pts
    def image_cb(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception:
            return
        # 历史轨迹
        for i in range(1, len(self.history)):
            p1 = (int(self.history[i - 1][0]), int(self.history[i - 1][1]))
            p2 = (int(self.history[i][0]), int(self.history[i][1]))
            cv2.line(frame, p1, p2, (0, 255, 255), 2)
        if self.track is not None:
            p = (int(self.track[0]), int(self.track[1]))
            cv2.circle(frame, p, 6, (0, 255, 0), -1)
            cv2.putText(frame, 'TRACK', (p[0] + 8, p[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        if self.pred is not None:
            p = (int(self.pred[0]), int(self.pred[1]))
            cv2.circle(frame, p, 6, (0, 0, 255), -1)
            cv2.putText(frame, 'PRED', (p[0] + 8, p[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        for i, p in enumerate(self.traj):
            pt = (int(p[0]), int(p[1]))
            cv2.circle(frame, pt, 3, (255, 0, 0), -1)
            if i > 0:
                prev = (int(self.traj[i - 1][0]), int(self.traj[i - 1][1]))
                cv2.line(frame, prev, pt, (255, 0, 0), 1)
        cv2.putText(frame, f'STATE: {self.state}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        out = self.bridge.cv2_to_imgmsg(frame, 'bgr8')
        out.header = msg.header
        self.pub_img.publish(out)
def main(args=None):
    rclpy.init(args=args)
    node = PredictionDebugV2()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
if __name__ == '__main__':
    main()
