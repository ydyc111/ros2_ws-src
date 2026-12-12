#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vlm_grounding_node.py -- 触发式、支持任意目标词、异步防卡死"""
import json, time, os, warnings, rclpy, threading
from rclpy.node import Node
from std_msgs.msg import String, Bool
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import numpy as np, cv2, onnxruntime as ort
from transformers import AutoProcessor

warnings.filterwarnings("ignore", category=UserWarning, module="transformers")

class VlmGroundingNode(Node):
    def __init__(self):
        super().__init__("vlm_grounding_node")
        self.bridge = CvBridge()
        self.latest_frame = None
        self.is_inferencing = False
        self.target_name = "小方块" # 默认值

        self.create_subscription(Bool, "/vlm_trigger", self.cb_trigger, 10)
        self.create_subscription(String, "/vlm_target", self.cb_target, 10) # 接收目标名
        self.create_subscription(Image, "/image_raw", self.cb_image, 10)
        self.pub_target = self.create_publisher(String, "/target_bbox", 10)
        self.pub_tts = self.create_publisher(String, "/ros_piper/speak", 10)

        model_dir = os.path.expanduser("~/models/grounding-dino-tiny")
        model_path = os.path.join(model_dir, "model.onnx")
        self.processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
        
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(model_path, sess_options=opts, providers=['CPUExecutionProvider'])
        self.model_inputs = {i.name: i.shape for i in self.session.get_inputs()}
        self.get_logger().info("✅ VLM 模型加载完毕")

    def cb_image(self, msg: Image):
        try:
            self.latest_frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            cv2.imshow("VLM View", self.latest_frame)
            cv2.waitKey(1)
        except Exception: pass

    def cb_target(self, msg: String):
        self.target_name = msg.data.strip()

    def cb_trigger(self, msg: Bool):
        if msg.data and self.latest_frame is not None and not self.is_inferencing:
            self.is_inferencing = True
            threading.Thread(target=self._async_infer, args=(self.latest_frame.copy(), self.target_name), daemon=True).start()

    def _async_infer(self, frame, object_name):
        self.get_logger().info(f"🎯 VLM 开始寻找: '{object_name}' ...")
        start_t = time.time()
        bbox = self._infer(frame, object_name)
        infer_t = time.time() - start_t
        
        if bbox is None:
            self.pub_tts.publish(String(data=f"抱歉，我没看到{object_name}。"))
            self.is_inferencing = False
            return

        self.get_logger().info(f"✅ 找到目标! 耗时 {infer_t:.1f}s")
        self.pub_tts.publish(String(data="找到了，准备抓取。"))
        
        display_img = frame.copy()
        h, w = display_img.shape[:2]
        x1, y1, x2, y2 = int(bbox[0]*w), int(bbox[1]*h), int(bbox[2]*w), int(bbox[3]*h)
        cv2.rectangle(display_img, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.imshow("VLM View", display_img)
        cv2.waitKey(1)

        self.pub_target.publish(String(data=json.dumps(bbox)))
        self.is_inferencing = False

    def _infer(self, cv2_img, text_prompt):
        small_img = cv2.resize(cv2_img, (320, 320))
        rgb = cv2.cvtColor(small_img, cv2.COLOR_BGR2RGB)
        prompt = text_prompt.lower() + "."
        inputs = self.processor(images=rgb, text=prompt, return_tensors="np")
        
        onnx_inputs = {}
        pv = inputs["pixel_values"]
        target_shape = self.model_inputs["pixel_values"]
        target_h, target_w = target_shape[2], target_shape[3]
        
        if pv.shape[2] != target_h or pv.shape[3] != target_w:
            resized_pv = np.zeros((1, 3, target_h, target_w), dtype=np.float32)
            for c in range(3):
                resized_pv[0, c] = cv2.resize(pv[0, c], (target_w, target_h))
            pv = resized_pv
        onnx_inputs["pixel_values"] = pv
        
        if "pixel_mask" in self.model_inputs:
            onnx_inputs["pixel_mask"] = np.ones((1, target_h, target_w), dtype=np.int64)
        onnx_inputs["input_ids"] = inputs["input_ids"].astype(np.int64)
        if "attention_mask" in self.model_inputs:
            onnx_inputs["attention_mask"] = inputs["attention_mask"].astype(np.int64)
        if "token_type_ids" in self.model_inputs:
            onnx_inputs["token_type_ids"] = inputs["token_type_ids"].astype(np.int64)

        try:
            outputs = self.session.run(None, onnx_inputs)
        except Exception as e:
            return None
            
        logits, pred_boxes = outputs[0], outputs[1]
        probs = 1 / (1 + np.exp(-logits))
        scores = probs.max(axis=-1)[0]
        best_idx = np.argmax(scores)
        
        if scores[best_idx] < 0.35: return None
        cx, cy, bw, bh = pred_boxes[0][best_idx]
        if cy < 0.15 or cy > 0.85: return None
        if (bw * bh) < 0.03: return None
            
        return [float(cx - bw / 2), float(cy - bh / 2), float(cx + bw / 2), float(cy + bh / 2)]

def main(args=None):
    rclpy.init(args=args)
    node = VlmGroundingNode()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        node.destroy_node()
        cv2.destroyAllWindows()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
