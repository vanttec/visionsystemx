#!/usr/bin/env python3
"""Pull the timing and INS fields that the sim realism profiles need out of a
rosbag2 into one .npz (no images, no clouds). Run in vanttec-dev with the
workspace sourced (sbg_driver and usv_interfaces messages).

    python3 bag_extract.py <bag_dir> <out.npz>

Every array row starts with the bag receive time t [s]; header stamps are
kept where they exist, so latency = t - stamp.
"""
import sys
from collections import defaultdict

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


def stamp(h):
    return h.stamp.sec + h.stamp.nanosec * 1e-9


ROWS = {
    "/sbg/ekf_nav": lambda m: [stamp(m.header), m.latitude, m.longitude, m.altitude,
                               m.velocity.x, m.velocity.y, m.velocity.z,
                               m.position_accuracy.x, m.position_accuracy.y, m.position_accuracy.z,
                               m.status.solution_mode],
    "/sbg/ekf_euler": lambda m: [stamp(m.header), m.angle.x, m.angle.y, m.angle.z,
                                 m.accuracy.x, m.accuracy.y, m.accuracy.z],
    "/sbg/gps_hdt": lambda m: [stamp(m.header), m.true_heading, m.true_heading_acc, m.status],
    "/usv/state/pose": lambda m: [m.x, m.y, m.theta],
    "/usv/state/velocity": lambda m: [m.x, m.y, m.z],
    "/imu/data": lambda m: [stamp(m.header), m.angular_velocity.x, m.angular_velocity.y,
                            m.angular_velocity.z],
    "/bebblebrox/video": lambda m: [stamp(m.header), m.width, m.height],
    "/bebblebrox/video/compressed": lambda m: [stamp(m.header), len(m.data)],
    "/image_raw/compressed": lambda m: [stamp(m.header), len(m.data)],
    "/velodyne_points": lambda m: [stamp(m.header), m.width * m.height],
    "/yolo/detections": lambda m: [stamp(m.header), len(m.boxes)],
    "/bebblebrox/objects/yolo": lambda m: [len([o for o in m.obj_list if o.type != "ignore"]),
                                           len([o for o in m.obj_list if o.uuid])],
}


def main(bag, out):
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag, storage_id="sqlite3"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    reader.set_filter(rosbag2_py.StorageFilter(topics=[t for t in ROWS if t in types]))
    cls = {t: get_message(types[t]) for t in ROWS if t in types}
    rows = defaultdict(list)
    boxes = []  # yolo boxes: t, stamp, label, prob, x0, y0, x1, y1
    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        m = deserialize_message(data, cls[topic])
        t = t_ns * 1e-9
        rows[topic].append([t] + ROWS[topic](m))
        if topic == "/yolo/detections":
            for b in m.boxes:
                boxes.append([t, stamp(m.header), b.label, b.prob, b.x0, b.y0, b.x1, b.y1])
    arrays = {k.strip("/").replace("/", "__"): np.array(v, dtype=np.float64) for k, v in rows.items()}
    arrays["yolo_boxes"] = np.array(boxes, dtype=np.float64)
    np.savez(out, **arrays)
    for k, v in arrays.items():
        print(f"{k:32s} {v.shape}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
