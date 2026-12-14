#!/usr/bin/env python3
"""Test driver for vision_course.sdf: no mission stack needed.

Steers vtec_s4 with the Gazebo odometry (/gz/odometry, true pose) so the
vision results do not depend on control. Modes:
  lap   through the gate centers of vision_course.sdf (about 80 s at 1 m/s)
  spin  turn in place in front of gate 1 (fast turns: tests timing)
  both  spin, then lap

    python3 sim_lap_autopilot.py both [thrust]
"""
import math
import sys
import time

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Float64

# A waypoint counts as reached 2 m before it. Gate 2 gets a lead-in point and a
# point past the gate, so the boat crosses it straight: with (20, 1.6) alone the
# boat turned early and dragged gate2_green along the whole lap.
WPS = [(8, 0), (14, -1.5), (17, 1.6), (23.5, 1.6), (28, -1.0), (35, -1.0), (45, 0.5), (55, 0.0), (62, 0)]


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "lap"
    base = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
    rclpy.init()
    n = Node("sim_lap_autopilot")
    boat = [None]

    def on_odom(m):
        o = m.pose.pose.orientation
        boat[0] = (m.pose.pose.position.x, m.pose.pose.position.y,
                   math.atan2(2 * (o.w * o.z + o.x * o.y), 1 - 2 * (o.y * o.y + o.z * o.z)))
    n.create_subscription(Odometry, "/gz/odometry", on_odom, 10)
    left = n.create_publisher(Float64, "/usv/left_thruster", 10)
    right = n.create_publisher(Float64, "/usv/right_thruster", 10)

    def cmd(lv, rv):
        left.publish(Float64(data=float(lv)))
        right.publish(Float64(data=float(rv)))

    t0, last = time.time(), 0.0
    while boat[0] is None and time.time() - t0 < 20:
        rclpy.spin_once(n, timeout_sec=0.1)

    if mode in ("spin", "both"):
        # two full turns each way, about 30 deg/s
        for sign in (1, -1):
            turned, prev = 0.0, boat[0][2]
            while abs(turned) < 4 * math.pi and time.time() - t0 < 120:
                rclpy.spin_once(n, timeout_sec=0.05)
                yaw = boat[0][2]
                turned += math.atan2(math.sin(yaw - prev), math.cos(yaw - prev))
                prev = yaw
                cmd(-sign * base, sign * base)
            print(f"spin {'left' if sign > 0 else 'right'} done at t={time.time() - t0:.0f} s", flush=True)
        cmd(0, 0)

    if mode in ("lap", "both"):
        i = 0
        while i < len(WPS) and time.time() - t0 < 300:
            rclpy.spin_once(n, timeout_sec=0.05)
            x, y, yaw = boat[0]
            tx, ty = WPS[i]
            if math.hypot(tx - x, ty - y) < 2.0:
                i += 1
                continue
            err = math.atan2(ty - y, tx - x) - yaw
            err = math.atan2(math.sin(err), math.cos(err))
            d = max(-base, min(base, 60.0 * err))
            cmd(base - d, base + d)
            if time.time() - last > 10:
                last = time.time()
                print(f"t={time.time() - t0:5.1f} pos=({x:5.1f},{y:5.1f}) wp{i}", flush=True)
    for _ in range(10):
        cmd(0, 0)
        time.sleep(0.05)
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
