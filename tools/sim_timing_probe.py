#!/usr/bin/env python3
"""Measure the simulator delays that lidar_bbox_range timing depends on.

Runs on the Gazebo clock (use_sim_time), so every delay is in world time:
arrival here minus the Gazebo stamp, per stream. It also finds the lag of
/usv/state/pose behind the true Gazebo pose. Run while the boat moves:

    python3 sim_timing_probe.py [seconds of sim time]
"""
import sys

import numpy as np
import rclpy
from geometry_msgs.msg import Pose2D
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import Image, PointCloud2
from vision_msgs.msg import Detection2DArray

rclpy.init()
n = Node("sim_timing_probe", parameter_overrides=[Parameter("use_sim_time", value=True)])
now = lambda: n.get_clock().now().nanoseconds * 1e-9
d = {k: [] for k in ("boxes", "image", "cloud", "odom")}
odom, pose = [], []


def rec(k):
    def cb(m):
        st = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        d[k].append(now() - st)
        if k == "odom":
            p = m.pose.pose.position
            odom.append((st, p.x, p.y))
    return cb


n.create_subscription(Detection2DArray, "/sim/camera/boxes", rec("boxes"), 10)
n.create_subscription(Image, "/sim/camera/image_raw", rec("image"), 5)
n.create_subscription(PointCloud2, "/sim/lidar/points", rec("cloud"), 5)
n.create_subscription(Odometry, "/gz/odometry", rec("odom"), 50)
n.create_subscription(Pose2D, "/usv/state/pose", lambda m: pose.append((now(), m.x, m.y)), 50)
while now() == 0.0:
    rclpy.spin_once(n, timeout_sec=0.1)
t0 = now()
while now() - t0 < float(sys.argv[1] if len(sys.argv) > 1 else 20):
    rclpy.spin_once(n, timeout_sec=0.05)
for k, v in d.items():
    if v:
        v = np.array(v)
        print(f"{k:6s} n {len(v):4d} arrival - Gazebo stamp: median {np.median(v)*1e3:6.1f} ms, "
              f"p5 {np.percentile(v, 5)*1e3:6.1f}, p95 {np.percentile(v, 95)*1e3:6.1f}")
o, p = np.array(odom), np.array(pose)
best = None
for lag in np.arange(0.0, 0.4, 0.005):
    ex = np.interp(p[:, 0] - lag, o[:, 0], o[:, 2]) - p[:, 1]   # north
    ey = np.interp(p[:, 0] - lag, o[:, 0], o[:, 1]) - p[:, 2]   # east
    sc = np.std(ex) + np.std(ey)
    if best is None or sc < best[1]:
        best = (lag, sc)
print(f"/usv/state/pose lags the Gazebo pose by {best[0]*1e3:.0f} ms (fit residual {best[1]:.3f} m)")
