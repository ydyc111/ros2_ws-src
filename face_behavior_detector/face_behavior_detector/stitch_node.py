#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np

class StitchNode(Node):
    def __init__(self):
        super().__init__('stitch_node')
        self.bridge = CvBridge()
        self.img1 = None
        self.img2 = None
        
        # 订阅表情图和视线图
        self.sub1 = self.create_subscription(Image, '/face_behavior_image', self.cb1, 10)
        self.sub2 = self.create_subscription(Image, '/gaze_attention_image', self.cb2, 10)
        # 发布拼接后的图
        self.pub = self.create_publisher(Image, '/combined_image', 10)
        
        # 30帧拼接一次
        self.create_timer(0.033, self.process)
        self.get_logger().info("画面拼接节点已启动，发布 /combined_image")

    def cb1(self, msg): self.img1 = self.bridge.imgmsg_to_cv2(msg, "bgr8")
    def cb2(self, msg): self.img2 = self.bridge.imgmsg_to_cv2(msg, "bgr8")

    def process(self):
        if self.img1 is not None and self.img2 is not None:
            h = min(self.img1.shape[0], self.img2.shape[0])
            img1 = cv2.resize(self.img1, (int(self.img1.shape[1]*h/self.img1.shape[0]), h))
            img2 = cv2.resize(self.img2, (int(self.img2.shape[1]*h/self.img2.shape[0]), h))
            combined = np.hstack((img1, img2))
            self.pub.publish(self.bridge.cv2_to_imgmsg(combined, "bgr8"))

def main(args=None):
    rclpy.init(args=args)
    node = StitchNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
