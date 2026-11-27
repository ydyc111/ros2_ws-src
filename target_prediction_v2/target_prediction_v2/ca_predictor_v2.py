#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PointStamped
from std_msgs.msg import String, Float32MultiArray
import numpy as np
import math


class CAPredictorV2(Node):
    def __init__(self):
        super().__init__('ca_predictor_v2')

        self.T_LEAD = float(self.declare_parameter('T_LEAD', 1.0).value)
        self.Q_BASE = float(self.declare_parameter('Q_BASE', 80.0).value)
        self.R_BASE = float(self.declare_parameter('R_BASE', 12.0).value)
        self.STATIC_SPEED_TH = float(self.declare_parameter('STATIC_SPEED_TH', 5.0).value)
        self.ACC_TH = float(self.declare_parameter('ACC_TH', 120.0).value)
        self.TURN_ANGLE_TH = float(self.declare_parameter('TURN_ANGLE_TH', 8.0).value)

        self.H = np.zeros((2, 6))
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0

        self.x = None
        self.P = None
        self.last_t = None
        self.last_v = None

        self.sub = self.create_subscription(PointStamped, '/target_track_v2', self.track_callback, 10)
        self.pub_pred = self.create_publisher(PointStamped, '/target_predicted_v2', 10)
        self.pub_traj = self.create_publisher(Float32MultiArray, '/predicted_trajectory_v2', 10)
        self.pub_state = self.create_publisher(String, '/motion_state_v2', 10)

        self.get_logger().info(f'=== ca_predictor_v2 启动 | T_LEAD={self.T_LEAD}s ===')

    def _reset(self, z, t):
        self.x = np.zeros(6)
        self.x[0], self.x[1] = z
        self.P = np.eye(6) * 800.0
        self.last_t = t
        self.last_v = None

    def _classify_state(self, vx, vy, ax, ay):
        speed = math.hypot(vx, vy)
        acc = math.hypot(ax, ay)
        if speed < self.STATIC_SPEED_TH: return 'STATIC'
        if acc > self.ACC_TH: return 'ACCELERATING'
        if self.last_v is not None:
            lvx, lvy = self.last_v
            n1 = math.hypot(vx, vy)
            n2 = math.hypot(lvx, lvy)
            if n1 > 1e-6 and n2 > 1e-6:
                cosang = (vx * lvx + vy * lvy) / (n1 * n2)
                cosang = max(-1.0, min(1.0, cosang))
                ang = math.degrees(math.acos(cosang))
                if ang > self.TURN_ANGLE_TH: return 'TURNING'
        return 'CONSTANT'

    def track_callback(self, msg):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        z = np.array([msg.point.x, msg.point.y], dtype=np.float64)

        if self.x is None:
            self._reset(z, t)
            return

        dt = t - self.last_t
        if dt <= 0.0 or dt > 0.8:
            self._reset(z, t)
            return

        F = np.eye(6)
        F[0, 2] = dt; F[0, 4] = 0.5 * dt * dt
        F[1, 3] = dt; F[1, 5] = 0.5 * dt * dt
        F[2, 4] = dt; F[3, 5] = dt

        Q = np.eye(6) * self.Q_BASE
        R = np.eye(2) * self.R_BASE

        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ self.H) @ self.P

        self.last_t = t

        vx, vy = self.x[2], self.x[3]
        ax, ay = self.x[4], self.x[5]
        state = self._classify_state(vx, vy, ax, ay)
        self.pub_state.publish(String(data=state))
        self.last_v = (vx, vy)

        dt_p = self.T_LEAD
        xp = self.x[0] + vx * dt_p + 0.5 * ax * dt_p * dt_p
        yp = self.x[1] + vy * dt_p + 0.5 * ay * dt_p * dt_p

        out = PointStamped()
        out.header = msg.header
        out.point.x = float(xp)
        out.point.y = float(yp)
        out.point.z = float(self.T_LEAD)
        self.pub_pred.publish(out)

        horizons = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
        data = []
        for h in horizons:
            xh = self.x[0] + vx * h + 0.5 * ax * h * h
            yh = self.x[1] + vy * h + 0.5 * ay * h * h
            data.extend([float(h), float(xh), float(yh)])
        self.pub_traj.publish(Float32MultiArray(data=data))

def main(args=None):
    rclpy.init(args=args)
    node = CAPredictorV2()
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
