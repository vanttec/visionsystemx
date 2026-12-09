#!/usr/bin/env python3
"""Camera and YOLO latency test. Run on the Jetson with a monitor attached,
while vision.launch.py runs. Point the camera at the clock window.

    python3 latency_clock_test.py [out_dir] [seconds]

Saves every 15th camera frame as <receive time>_<stamp>.jpg, so the clock
digits in the image (capture time) can be compared with the receive time.
Also writes the receive time of every image and every /yolo/detections
message to arrivals.csv.
"""
import os
import sys
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from usv_interfaces.msg import ZbboxArray


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/latency_test")
    dur = float(sys.argv[2]) if len(sys.argv) > 2 else 60.0
    os.makedirs(out, exist_ok=True)
    rclpy.init()
    n = Node("latency_clock_test")
    count, log = [0], open(os.path.join(out, "arrivals.csv"), "w")
    log.write("topic,receive_time,stamp\n")

    def on_img(m):
        t = time.time()
        s = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        log.write(f"image,{t:.6f},{s:.6f}\n")
        count[0] += 1
        if count[0] % 15 == 0:
            img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, :m.width * 3]
            img = img.reshape(m.height, m.width, 3)
            if m.encoding == "rgb8":
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            cv2.imwrite(os.path.join(out, f"{t:.3f}_{s:.3f}.jpg"), img)

    def on_det(m):
        s = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        log.write(f"yolo,{time.time():.6f},{s:.6f}\n")

    n.create_subscription(Image, "/bebblebrox/video", on_img, 10)
    n.create_subscription(ZbboxArray, "/yolo/detections", on_det, 10)
    cv2.namedWindow("clock", cv2.WINDOW_NORMAL)
    cv2.setWindowProperty("clock", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    t0 = time.time()
    while time.time() - t0 < dur:
        rclpy.spin_once(n, timeout_sec=0.0)
        img = np.full((360, 1280, 3), 255, np.uint8)
        cv2.putText(img, f"{time.time() % 1000:07.3f}", (40, 260),
                    cv2.FONT_HERSHEY_SIMPLEX, 7, (0, 0, 0), 18)
        cv2.imshow("clock", img)
        cv2.waitKey(1)
    log.close()
    print(f"saved {count[0] // 15} frames and arrivals.csv in {out}")


if __name__ == "__main__":
    main()
