#!/usr/bin/env python3
"""Check the LiDAR scan motion compensation of lidar_bbox_range on a real bag.

A real bag has no ground truth, but buoys do not move. So every detection of
one buoy must land on the same world point. This script ranges each recorded
YOLO box twice, with the old merge and with compensate_scan, places it in the
world with the boat pose (like global_obstacle_register), groups the
detections per buoy and compares the spread. A smaller spread is better.
It also aligns each pair of consecutive scans taken in a turn, which tests
the compensation without any buoy.

It uses the header stamps, not the bag receive times. A recorder that falls
behind (raw images) delays topics by seconds and then drops data, so receive
times are wrong after each stall. /usv/state/pose has no header, so the pose
is rebuilt from /sbg/ekf_nav and /sbg/ekf_euler (same values: pose theta =
SBG NED yaw, pose x, y = north, east plus a fixed offset).
Cloud stamp = capture (velodyne driver). Detection stamp = YOLO output time,
which is when lidar_bbox_range gets the boxes on the boat.

Run in vanttec-dev with the workspace sourced:
    python3 bag_compensation_check.py <bag_dir> [fusion.yaml]
"""
import os
import sys
import numpy as np
import yaml
import cv2
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "scripts"))
from lidar_bbox_range_node import compensate_scan, pointcloud2_to_xyz  # noqa: E402

TOPICS = ["/velodyne_points", "/yolo/detections", "/sbg/ekf_nav", "/sbg/ekf_euler"]


def stamp(h):
    return h.stamp.sec + h.stamp.nanosec * 1e-9


def read_bag(bag):
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag, storage_id="sqlite3"),
           rosbag2_py.ConverterOptions("cdr", "cdr"))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    r.set_filter(rosbag2_py.StorageFilter(topics=TOPICS))
    cls = {t: get_message(types[t]) for t in TOPICS}
    clouds, dets, nav, yaw = [], [], [], []
    while r.has_next():
        topic, data, t_ns = r.read_next()
        m = deserialize_message(data, cls[topic])
        if topic == "/velodyne_points":
            xyz = pointcloud2_to_xyz(m)
            xyz = xyz[xyz[:, 0] > 0.3]          # camera looks forward
            clouds.append((stamp(m.header), xyz))
        elif topic == "/yolo/detections":
            if m.boxes:
                dets.append((stamp(m.header), [(b.label, b.x0, b.y0, b.x1, b.y1) for b in m.boxes]))
        elif topic == "/sbg/ekf_nav":
            nav.append((stamp(m.header), m.latitude, m.longitude))
        else:
            yaw.append((stamp(m.header), m.angle.z))
    clouds.sort(key=lambda c: c[0])
    nav, yaw = np.array(sorted(nav)), np.array(sorted(yaw))
    lat0, lon0, R = np.radians(nav[0, 1]), np.radians(nav[0, 2]), 6378137.0
    north = (np.radians(nav[:, 1]) - lat0) * R
    east = (np.radians(nav[:, 2]) - lon0) * R * np.cos(lat0)
    # euler at ~10 Hz: drop nav samples with no yaw within 0.15 s on both sides
    i = np.clip(np.searchsorted(yaw[:, 0], nav[:, 0]), 1, len(yaw) - 1)
    ok = (nav[:, 0] - yaw[i - 1, 0] < 0.15) & (yaw[i, 0] - nav[:, 0] < 0.15)
    theta = np.interp(nav[:, 0], yaw[:, 0], np.unwrap(yaw[:, 1]))
    poses = np.stack([nav[:, 0], north, east, theta], axis=1)[ok]
    return clouds, dets, poses


def pose_at(poses, t, max_gap=0.1):
    i = np.searchsorted(poses[:, 0], t)
    if i == 0 or i >= len(poses) or poses[i, 0] - poses[i - 1, 0] > max_gap:
        return None
    a, b = poses[i - 1], poses[i]
    w = (t - a[0]) / (b[0] - a[0])
    dth = np.arctan2(np.sin(b[3] - a[3]), np.cos(b[3] - a[3]))
    return (a[1] + w * (b[1] - a[1]), a[2] + w * (b[2] - a[2]), a[3] + w * dth)


def main(bag, cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    T = np.array(cfg["extrinsic_matrix"], dtype=np.float64)
    K = np.array(cfg["camera"]["camera_matrix"], dtype=np.float64).reshape(3, 3)
    D = np.array(cfg["camera"]["dist_coeffs"], dtype=np.float64)
    lid, bb = cfg["lidar"], cfg["bbox"]
    n_acc, timeout = int(lid["accumulation_scans"]), float(lid["cloud_timeout"])
    erosion, mad_scale, min_hits = float(bb["erosion_ratio"]), float(bb["mad_scale"]), int(lid["min_hits"])
    fx, cx = K[0, 0], K[0, 2]
    # LATENCY=<s> overrides timing.detection_latency_s, to sweep it on a bag.
    det_latency = float(os.environ.get("LATENCY", cfg.get("timing", {}).get("detection_latency_s", 0.0)))
    print(f"detection latency {det_latency:.3f} s")

    clouds, dets, poses = read_bag(bag)
    ct = np.array([c[0] for c in clouds])
    print(f"{len(clouds)} clouds, {len(dets)} detection messages, {len(poses)} poses")

    def project(xyz):
        xc = (np.hstack([xyz, np.ones((len(xyz), 1))]) @ T.T)[:, :3]
        xc = xc[(xc[:, 2] >= lid["min_range"]) & (xc[:, 2] <= lid["max_range"])]
        uv, _ = cv2.projectPoints(xc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D)
        return uv.reshape(-1, 2), xc[:, 2]

    def rng(uv, z, x0, y0, x1, y1):
        dx, dy = (x1 - x0) * erosion / 2, (y1 - y0) * erosion / 2
        zs = z[(uv[:, 0] >= x0 + dx) & (uv[:, 0] <= x1 - dx) & (uv[:, 1] >= y0 + dy) & (uv[:, 1] <= y1 - dy)]
        if len(zs) < min_hits:
            return None
        med = np.median(zs)
        zs = zs[np.abs(zs - med) <= mad_scale * (np.median(np.abs(zs - med)) + 1e-6)]
        return float(np.median(zs)) if len(zs) >= min_hits else None

    rows = []  # t, label, yaw_rate, speed, then (wx, wy) old, (wx, wy) new
    for td, boxes in dets:
        k = np.searchsorted(ct, td, side="right")
        idx = [i for i in range(max(0, k - n_acc), k)]
        if not idx or td - ct[idx[-1]] > timeout:
            continue
        # The box shows the image capture, det_latency before its stamp (same as the node).
        ref = pose_at(poses, td - det_latency)
        if ref is None:
            continue
        scan_poses = [pose_at(poses, ct[i]) for i in idx]
        if any(p is None for p in scan_poses):
            continue
        old = project(np.concatenate([clouds[i][1] for i in idx]).astype(np.float64))
        new = project(np.concatenate([compensate_scan(clouds[i][1].astype(np.float64), p, ref)
                                      for i, p in zip(idx, scan_poses)]))
        p0, p1 = pose_at(poses, td - 0.25), pose_at(poses, td + 0.25)
        if p0 is None or p1 is None:
            continue
        yaw_rate = np.degrees(np.arctan2(np.sin(p1[2] - p0[2]), np.cos(p1[2] - p0[2]))) / 0.5
        speed = np.hypot(p1[0] - p0[0], p1[1] - p0[1]) / 0.5
        for label, x0, y0, x1, y1 in boxes:
            out = []
            for uv, z in (old, new):
                r = rng(uv, z, x0, y0, x1, y1)
                if r is None:
                    out += [np.nan, np.nan]
                    continue
                fwd, right = r, ((x0 + x1) / 2 - cx) * r / fx
                th = ref[2]   # local_to_global of global_obstacle_register
                out += [ref[0] + fwd * np.cos(th) - right * np.sin(th),
                        ref[1] + fwd * np.sin(th) + right * np.cos(th)]
            rows.append([td, label, yaw_rate, speed, r if r else np.nan] + out)
    a = np.array(rows)
    print(f"{len(a)} boxes; ranged old {np.isfinite(a[:, 5]).sum()}, new {np.isfinite(a[:, 7]).sum()}")
    if os.environ.get("DEBUG"):
        for row in a:
            print("  t %.1f label %d yaw_rate %+6.1f speed %.2f range %s old %s new %s" % (
                row[0] % 1000, row[1], row[2], row[3], np.round(row[4], 2), np.round(row[5:7], 2), np.round(row[7:9], 2)))

    # group per buoy: greedy clusters (2 m) on the old positions, same label
    both = np.isfinite(a[:, 5]) & np.isfinite(a[:, 7])
    a = a[both]
    lab = -np.ones(len(a), int)
    centers = []
    for i in range(len(a)):
        for c, (cl, cxy) in enumerate(centers):
            if cl == a[i, 1] and np.hypot(*(a[i, 5:7] - cxy)) < 2.0:
                lab[i] = c
                break
        else:
            centers.append((a[i, 1], a[i, 5:7].copy()))
            lab[i] = len(centers) - 1
    print(f"\n{'buoy':>4} {'n':>4} {'label':>5} {'range':>6} {'spread old':>10} {'spread new':>10}  (m, RMS distance to the group mean)")
    tot = {"old": [], "new": []}
    turn = {"old": [], "new": []}
    for c in range(len(centers)):
        m = lab == c
        if m.sum() < 4:
            continue
        res = {}
        for name, s in (("old", slice(5, 7)), ("new", slice(7, 9))):
            d = np.hypot(*(a[m, s] - a[m, s].mean(axis=0)).T)
            res[name] = np.sqrt(np.mean(d ** 2))
            tot[name] += list(d)
            turn[name] += list(d[np.abs(a[m, 2]) > 10])
        print(f"{c:4d} {m.sum():4d} {int(a[m, 1][0]):5d} {np.nanmedian(a[m, 4]):6.1f} {res['old']:10.2f} {res['new']:10.2f}")
    for name in ("old", "new"):
        d = np.array(tot[name])
        tr = np.array(turn[name])
        print(f"{name}: RMS spread {np.sqrt(np.mean(d**2)):.2f} m, p95 {np.percentile(d, 95):.2f} m"
              f" | while turning > 10 deg/s ({len(tr)} boxes): RMS {np.sqrt(np.mean(tr**2)) if len(tr) else float('nan'):.2f} m")
    print(f"boat during detections: speed median {np.median(a[:, 3]):.2f} m/s, "
          f"|yaw rate| median {np.median(np.abs(a[:, 2])):.1f} deg/s, p90 {np.percentile(np.abs(a[:, 2]), 90):.1f}")
    scan_pair_check(clouds, poses)


def scan_pair_check(clouds, poses, min_dyaw_deg=2.0, res=0.1, half=25.0):
    """Align scan j to the next scan i with the pose, and without it. The error
    is the median distance from each point of j to the nearest point of i in
    the horizontal plane (distance map, res m cells, 2 to half m from the
    LiDAR). Only pairs 0.1 s apart where the boat turned at least min_dyaw_deg."""
    n = int(2 * half / res)

    def ring(a):
        r = np.hypot(a[:, 0], a[:, 1])
        return a[(r > 2) & (r < half - 1)]

    def err(a, dm):
        ij = ((ring(a)[:, :2] + half) / res).astype(int)
        return float(np.median(dm[ij[:, 0], ij[:, 1]]))

    flip = lambda p: (p[0], p[1], -p[2])
    rows = []
    for i in range(1, len(clouds)):
        (tj, a), (ti, b) = clouds[i - 1], clouds[i]
        if ti - tj > 0.15:
            continue
        pi, pj = pose_at(poses, ti), pose_at(poses, tj)
        if pi is None or pj is None:
            continue
        dyaw = np.degrees(np.arctan2(np.sin(pi[2] - pj[2]), np.cos(pi[2] - pj[2])))
        if abs(dyaw) < min_dyaw_deg:
            continue
        g = np.full((n, n), 255, np.uint8)
        ij = ((ring(b.astype(np.float64))[:, :2] + half) / res).astype(int)
        g[ij[:, 0], ij[:, 1]] = 0
        dm = cv2.distanceTransform(g, cv2.DIST_L2, 5) * res
        a = a.astype(np.float64)
        rows.append((dyaw, err(a, dm), err(compensate_scan(a, pj, pi), dm),
                     err(compensate_scan(a, flip(pj), flip(pi)), dm)))
    r = np.array(rows)
    print(f"\nscan pairs 0.1 s apart while turning >= {min_dyaw_deg} deg: {len(r)}, "
          f"|dyaw| median {np.median(np.abs(r[:, 0])):.1f} deg, max {np.abs(r[:, 0]).max():.1f}")
    print("median alignment error: none %.3f m, compensated %.3f m, yaw sign flipped %.3f m" % tuple(np.median(r[:, 1:], axis=0)))
    print("compensated better in %d, worse in %d, equal in %d pairs" % (
        (r[:, 2] < r[:, 1]).sum(), (r[:, 2] > r[:, 1]).sum(), (r[:, 2] == r[:, 1]).sum()))


if __name__ == "__main__":
    here = os.path.dirname(os.path.realpath(__file__))
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "..", "config", "fusion.yaml"))
