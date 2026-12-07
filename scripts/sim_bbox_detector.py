#!/usr/bin/env python3
"""Synthetic YOLO for the Gazebo simulator.

    /sim/camera/boxes (vision_msgs/Detection2DArray, Gazebo boundingbox_camera)
        -> /yolo/detections (usv_interfaces/ZbboxArray, same as yolo_tensorrt_node)

The Gazebo boxes are exact and occlusion aware (waves and other buoys hide
targets). The buoys carry a label = SARASOTA YOLO class + 1, so the output uses
the same class ids as the real model and lidar_bbox_range_node maps them with
map_yolo_label as usual.

This node makes the boxes behave like a real detector:
  - small (far) targets are missed more: logistic on the box height in pixels
  - targets cut by the image edge are missed more
  - even near targets are missed sometimes (p_detect_max)
  - corners jitter in proportion to the box size
  - classes get confused (confusion parameter, "from:to:prob")
  - false positives appear on the water (glare, wakes, debris)
  - latency: set it to camera latency + inference, since the real YOLO sees
    the frame after the USB delay. Stamp taken at output like the real node
  - the frame that sim_sensor_degrader made (/sim/camera/quality): motion blur,
    bad exposure and glare lower the detection chance, a water drop on the
    lens hides what is behind it
  - lens distortion: the Gazebo boxes are for an ideal pinhole, so the box
    edges go through the same lens model as the degraded image

Use detector:=yolo in sim_vision.launch.py to run the real TensorRT model on
the rendered images instead.
"""

import math
import uuid
from collections import deque

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import Float32MultiArray
from vision_msgs.msg import Detection2DArray

from usv_interfaces.msg import Zbbox, ZbboxArray


class SimBboxDetector(Node):
    def __init__(self):
        super().__init__("sim_bbox_detector")
        p = lambda name, default: self.declare_parameter(name, default).value
        in_topic = p("in_topic", "/sim/camera/boxes")
        out_topic = p("output_topic", "/yolo/detections")
        self.label_offset = p("label_offset", 1)      # gz label = class + 1 (0 is background)
        self.num_classes = p("num_classes", 20)
        self.img_w = p("image_width", 1280)
        self.img_h = p("image_height", 720)
        self.min_box_px = p("min_box_px", 4.0)
        self.h50 = p("detect_h50_px", 12.0)           # box height with 50 % detection
        self.h_slope = p("detect_slope_px", 3.0)
        self.p_max = p("p_detect_max", 0.97)
        self.edge_factor = p("edge_detect_factor", 0.6)
        self.jitter_frac = p("jitter_frac", 0.05)
        self.jitter_px = p("jitter_px", 1.0)
        self.fp_rate = p("false_positives_per_frame", 0.05)
        self.fp_classes = list(p("false_positive_classes", [5, 3, 7, 0]))
        self.threshold = p("threshold", 0.2)
        self.latency = p("latency_ms", 40.0) / 1000.0
        self.latency_jitter = p("latency_jitter_ms", 10.0) / 1000.0
        self.confusion = {}
        for item in p("confusion", ["0:1:0.05", "1:0:0.05"]):
            if item.count(":") != 2:
                continue  # ["none"] = no confusion (ROS cannot type an empty list)
            a, b, prob = item.split(":")
            self.confusion.setdefault(int(a), []).append((int(b), float(prob)))
        self.rng = np.random.default_rng(int(p("seed", 0)) or None)
        # degraded-frame coupling (1 = no effect at that level)
        self.blur_tol = p("blur_tolerance", 0.5)            # blur = this x box width halves p
        self.exposure_tol = p("exposure_tolerance", 0.6)    # |log gain| scale
        self.drop_factor = p("lens_drop_detect_factor", 0.3)
        self.quality = None
        self.dist = np.array(list(p("distortion", [0.0, 0.0, 0.0, 0.0, 0.0])), np.float64)
        self.K = None
        self.create_subscription(Float32MultiArray, p("quality_topic", "/sim/camera/quality"),
                                 lambda m: setattr(self, "quality", list(m.data)), 5)
        self.create_subscription(CameraInfo, p("camera_info_topic", "/sim/camera/camera_info"),
                                 self.on_info, 5)

        self.queue = deque()
        self.create_subscription(Detection2DArray, in_topic, self.on_boxes, 10)
        self.pub = self.create_publisher(ZbboxArray, out_topic, 10)
        self.create_timer(0.005, self.release)
        self.get_logger().info(
            f"sim_bbox_detector: {in_topic} -> {out_topic}, h50 {self.h50} px, "
            f"p_max {self.p_max}, FP/frame {self.fp_rate}, latency {self.latency*1e3:.0f} ms")

    def on_info(self, msg: CameraInfo):
        self.K = np.array(msg.k, np.float64).reshape(3, 3)

    def distort_box(self, x0, y0, x1, y1):
        """Box of the pinhole render -> box in the distorted image (edges sampled)."""
        if not np.any(self.dist) or self.K is None:
            return x0, y0, x1, y1
        s = np.linspace(0.0, 1.0, 9)
        u = np.concatenate([x0 + (x1 - x0) * s, x0 + (x1 - x0) * s, np.full(9, x0), np.full(9, x1)])
        v = np.concatenate([np.full(9, y0), np.full(9, y1), y0 + (y1 - y0) * s, y0 + (y1 - y0) * s])
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        x, y = (u - cx) / fx, (v - cy) / fy
        k1, k2, p1, p2, k3 = self.dist
        r2 = x * x + y * y
        rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
        xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        ud, vd = xd * fx + cx, yd * fy + cy
        return ud.min(), vd.min(), ud.max(), vd.max()

    def frame_factor(self, x0, y0, x1, y1):
        """How much the degraded frame lowers the detection chance of this box."""
        q = self.quality
        if not q:
            return 1.0
        _, blur_px, log_gain, glare, n_drops = q[:5]
        w = max(x1 - x0, 1.0)
        f = 1.0 / (1.0 + (blur_px / (self.blur_tol * w)) ** 2) if self.blur_tol > 0 else 1.0
        if self.exposure_tol > 0:
            f *= math.exp(-(log_gain / self.exposure_tol) ** 2)
        f *= 1.0 - glare
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        for i in range(int(n_drops)):
            dx_, dy_, r = q[5 + 3 * i:8 + 3 * i]
            if math.hypot(cx - dx_, cy - dy_) < r:
                f *= self.drop_factor
                break
        return f

    def p_detect(self, x0, y0, x1, y1):
        h = y1 - y0
        if h < self.min_box_px or (x1 - x0) < self.min_box_px:
            return 0.0
        p = self.p_max / (1.0 + math.exp(-(h - self.h50) / self.h_slope))
        if x0 <= 1 or y0 <= 1 or x1 >= self.img_w - 2 or y1 >= self.img_h - 2:
            p *= self.edge_factor
        return p * self.frame_factor(x0, y0, x1, y1)

    def confuse(self, cls):
        r = self.rng.random()
        for other, prob in self.confusion.get(cls, []):
            if r < prob:
                return other
            r -= prob
        return cls

    def make_box(self, x0, y0, x1, y1, cls, score):
        b = Zbbox()
        b.x0 = int(np.clip(x0, 0, self.img_w - 1))
        b.y0 = int(np.clip(y0, 0, self.img_h - 1))
        b.x1 = int(np.clip(x1, 0, self.img_w - 1))
        b.y1 = int(np.clip(y1, 0, self.img_h - 1))
        b.label = int(cls)
        b.prob = float(score)
        b.uuid = uuid.uuid4().hex  # the real node also gives a fresh id per box (no tracking)
        return b

    def on_boxes(self, msg: Detection2DArray):
        out = ZbboxArray()
        for det in msg.detections:
            if not det.results:
                continue
            cls = int(det.results[0].hypothesis.class_id) - self.label_offset
            if not 0 <= cls < self.num_classes:
                continue  # water (64), hull, anything that is not a YOLO class
            cx, cy = det.bbox.center.position.x, det.bbox.center.position.y
            w, h = det.bbox.size_x, det.bbox.size_y
            x0, y0, x1, y1 = self.distort_box(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
            p = self.p_detect(x0, y0, x1, y1)
            if self.rng.random() >= p:
                continue
            sx = self.jitter_frac * w + self.jitter_px
            sy = self.jitter_frac * h + self.jitter_px
            x0, x1 = x0 + sx * self.rng.standard_normal(), x1 + sx * self.rng.standard_normal()
            y0, y1 = y0 + sy * self.rng.standard_normal(), y1 + sy * self.rng.standard_normal()
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            score = float(np.clip(0.35 + 0.6 * p + 0.08 * self.rng.standard_normal(), 0.0, 0.99))
            if score < self.threshold:
                continue
            out.boxes.append(self.make_box(x0, y0, x1, y1, self.confuse(cls), score))

        # false positives on the water band (below the horizon)
        for _ in range(self.rng.poisson(self.fp_rate) if self.fp_rate > 0 else 0):
            bw = self.rng.uniform(8, 50)
            bh = bw * self.rng.uniform(0.6, 2.0)
            x0 = self.rng.uniform(0, self.img_w - bw)
            y0 = self.rng.uniform(self.img_h * 0.45, self.img_h - bh)
            score = self.rng.uniform(self.threshold, 0.5)
            out.boxes.append(self.make_box(x0, y0, x0 + bw, y0 + bh,
                                           self.rng.choice(self.fp_classes), score))

        t = self.get_clock().now().nanoseconds * 1e-9
        self.queue.append((t + max(0.0, self.latency + self.latency_jitter * self.rng.standard_normal()), out))

    def release(self):
        t = self.get_clock().now().nanoseconds * 1e-9
        while self.queue and self.queue[0][0] <= t:
            _, out = self.queue.popleft()
            out.header.stamp = self.get_clock().now().to_msg()
            self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = SimBboxDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
