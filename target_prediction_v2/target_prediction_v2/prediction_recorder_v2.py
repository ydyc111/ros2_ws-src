#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PointStamped
from std_msgs.msg import String
import csv
import os
from datetime import datetime

class PredictionRecorderV2(Node):
    def __init__(self):
        super().__init__('prediction_recorder_v2')

        out_dir = self.declare_parameter('output_dir', '/home/smp/prediction_logs').value
        os.makedirs(out_dir, exist_ok=True)
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.track_path = os.path.join(out_dir, f'tracks_{stamp}.csv')
        self.pred_path = os.path.join(out_dir, f'preds_{stamp}.csv')

        self.track_f = open(self.track_path, 'w', newline='')
        self.pred_f = open(self.pred_path, 'w', newline='')
        self.track_w = csv.writer(self.track_f)
        self.pred_w = csv.writer(self.pred_f)
        self.track_w.writerow(['t', 'x', 'y', 'score'])
        self.pred_w.writerow(['t_capture', 'x_pred', 'y_pred', 'T_lead', 'state'])

        self.last_state = 'UNKNOWN'

        self.sub_track = self.create_subscription(PointStamped, '/target_track_v2', self.track_cb, 10)
        self.sub_pred = self.create_subscription(PointStamped, '/target_predicted_v2', self.pred_cb, 10)
        self.sub_state = self.create_subscription(String, '/motion_state_v2', self.state_cb, 10)

        self.get_logger().info(f'记录中:\n  轨迹: {self.track_path}\n  预测: {self.pred_path}')

    def _t(self, stamp):
        return stamp.sec + stamp.nanosec * 1e-9

    def track_cb(self, msg):
        t = self._t(msg.header.stamp)
        self.track_w.writerow([t, msg.point.x, msg.point.y, msg.point.z])
        self.track_f.flush()

    def state_cb(self, msg):
        self.last_state = msg.data

    def pred_cb(self, msg):
        t = self._t(msg.header.stamp)
        self.pred_w.writerow([t, msg.point.x, msg.point.y, msg.point.z, self.last_state])
        self.pred_f.flush()

    def destroy_node(self):
        try:
            self.track_f.close()
            self.pred_f.close()
        except Exception:
            pass
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    node = PredictionRecorderV2()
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
