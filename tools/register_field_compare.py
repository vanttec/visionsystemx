#!/usr/bin/env python3
"""Compare the old and the new obstacle register on a bag recorded on the boat.

There is no ground truth on the water, so this tool counts what you can check
against the buoys that you put in the water: how many obstacles each register
shows, and how many pairs of shown obstacles are closer than a buoy spacing
(probable duplicates of one buoy).

It runs both registers offline on the same /bebblebrox/objects/yolo stream,
placed with /usv/state/pose, as global_obstacle_register_node does:

- old: the register before 13 December 2026. A detection within 1 m of an
  obstacle replaces its position, else it starts a new obstacle.
- new: a mirror of global_obstacle_register_node (static_landmark.h): static
  Kalman filter per buoy, Mahalanobis gate, and the confirmation rule (2 hits
  within 0.5 s, tentative lifetime 1.0 s).

    python3 tools/register_field_compare.py <bag_dir> [--buoys N] [--png map.png]

Run it in vanttec-dev with the workspace sourced. --buoys is the number of
buoys in the water. --png saves a map of the detections and of both registers.
"""
import argparse
import math

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

# Same values as global_obstacle_register_node.
NOISE = dict(floor=0.3, rng=0.02, brg=0.015, q=1.0, pmax=0.16, chi2=9.21)
CONFIRM_HITS, CONFIRM_WINDOW, TENTATIVE_LIFE = 2, 0.5, 1.0
LIFETIME = 30.0
OLD_SEPARATION = 1.0
DUP_DIST = 1.5   # [m] two shown obstacles closer than this are probably one buoy


def read_bag(path):
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=path, storage_id=""),
           rosbag2_py.ConverterOptions("cdr", "cdr"))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    want = {"/usv/state/pose", "/bebblebrox/objects/yolo"}
    r.set_filter(rosbag2_py.StorageFilter(topics=[t for t in want if t in types]))
    while r.has_next():
        topic, data, t = r.read_next()
        yield topic, deserialize_message(data, get_message(types[topic])), t * 1e-9


def meas_cov(lx, ly, theta):
    """Long along the ray, narrow across it (static_landmark.h measurement_cov)."""
    r = math.hypot(lx, ly)
    s_al = NOISE["floor"] + NOISE["rng"] * r
    s_cr = math.hypot(NOISE["floor"], NOISE["brg"] * r)
    a = theta + (math.atan2(ly, lx) if r > 1e-6 else 0.0)
    c, s = math.cos(a), math.sin(a)
    rot = np.array([[c, -s], [s, c]])
    return rot @ np.diag([s_al ** 2, s_cr ** 2]) @ rot.T


class OldRegister:
    def __init__(self):
        self.obs, self.created = [], 0

    def shown(self):
        return self.obs

    def frame(self, now, dets):
        self.obs = [o for o in self.obs if now - o["last"] <= LIFETIME]
        for z, _ in dets:
            hit = next((o for o in self.obs if np.linalg.norm(z - o["x"]) < OLD_SEPARATION), None)
            if hit is None:
                self.obs.append(dict(x=z.copy(), last=now))
                self.created += 1
            else:
                hit["x"], hit["last"] = z.copy(), now


class NewRegister:
    def __init__(self):
        self.obs, self.created, self.confirmed = [], 0, 0

    def shown(self):
        return [o for o in self.obs if o["conf"]]

    def frame(self, now, dets):
        self.obs = [o for o in self.obs if now - o["last"] <= LIFETIME
                    and (o["conf"] or now - o["first"] <= TENTATIVE_LIFE)]
        for o in self.obs:
            dt = now - o["stamp"]
            if dt > 0:
                w, V = np.linalg.eigh(o["P"] + NOISE["q"] * dt * np.eye(2))
                o["P"] = V @ np.diag(np.minimum(w, NOISE["pmax"])) @ V.T
            o["stamp"] = now
        n_old = len(self.obs)

        def nearest(lo, hi, z, R):
            best, bj = NOISE["chi2"], -1
            for j in range(lo, hi):
                y = z - self.obs[j]["x"]
                d2 = float(y @ np.linalg.solve(self.obs[j]["P"] + R, y))
                if d2 < best:
                    best, bj = d2, j
            return bj

        # every detection is matched against the state at the start of the frame
        match = [nearest(0, n_old, z, R) for z, R in dets]
        for (z, R), j in zip(dets, match):
            if j < 0:
                j = nearest(n_old, len(self.obs), z, R)   # new this frame
            if j < 0:
                self.obs.append(dict(x=z.copy(), P=R.copy(), last=now, stamp=now,
                                     first=now, hits=[now], conf=False))
                self.created += 1
                continue
            o = self.obs[j]
            K = o["P"] @ np.linalg.inv(o["P"] + R)
            o["x"] = o["x"] + K @ (z - o["x"])
            o["P"] = (np.eye(2) - K) @ o["P"]
            o["P"] = 0.5 * (o["P"] + o["P"].T)
            o["last"] = now
            if not o["conf"]:
                o["hits"] = [t for t in o["hits"] if now - t <= CONFIRM_WINDOW] + [now]
                if len(o["hits"]) >= CONFIRM_HITS:
                    o["conf"] = True
                    self.confirmed += 1


def close_pairs(obs):
    xs = [o["x"] for o in obs]
    return sum(1 for i in range(len(xs)) for j in range(i + 1, len(xs))
               if np.linalg.norm(xs[i] - xs[j]) < DUP_DIST)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bag")
    ap.add_argument("--buoys", type=int, default=None, help="number of buoys in the water")
    ap.add_argument("--png", default=None, help="save a map to this file")
    a = ap.parse_args()

    regs = {"old": OldRegister(), "new": NewRegister()}
    stats = {k: dict(max_shown=0, max_pairs=0, ever=0) for k in regs}
    pose, frames, ndet = None, 0, 0
    det_xy = []
    for topic, m, t in read_bag(a.bag):
        if topic == "/usv/state/pose":
            pose = m
            continue
        if pose is None:
            continue
        c, s = math.cos(pose.theta), math.sin(pose.theta)
        dets = []
        for o in m.obj_list:
            if o.color < 0 or o.type == "ignore":
                continue
            z = np.array([pose.x + o.x * c - o.y * s, pose.y + o.x * s + o.y * c])
            dets.append((z, meas_cov(o.x, o.y, pose.theta)))
            det_xy.append(z)
        if not dets:
            continue
        frames += 1
        ndet += len(dets)
        for k, reg in regs.items():
            reg.frame(t, dets)
            shown = reg.shown()
            st = stats[k]
            st["max_shown"] = max(st["max_shown"], len(shown))
            st["max_pairs"] = max(st["max_pairs"], close_pairs(shown))

    print(f"{frames} frames with detections, {ndet} detections")
    if a.buoys:
        print(f"buoys in the water: {a.buoys}")
    for k, reg in regs.items():
        st = stats[k]
        ever = reg.confirmed if k == "new" else reg.created
        extra = f", extra {ever - a.buoys:+d}" if a.buoys else ""
        print(f"{k}: obstacles ever shown {ever}{extra} | most shown at once {st['max_shown']}"
              f" | most pairs closer than {DUP_DIST} m at once {st['max_pairs']}"
              + (f" | created {reg.created} (tentative ones dropped: {reg.created - reg.confirmed})"
                 if k == "new" else ""))

    if a.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        d = np.array(det_xy)
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.scatter(d[:, 1], d[:, 0], s=2, c="0.75", label="detections")
        for k, mk, col in (("old", "x", "tab:red"), ("new", "o", "tab:blue")):
            xs = np.array([o["x"] for o in regs[k].shown()]) if regs[k].shown() else np.zeros((0, 2))
            if mk == "x":
                ax.scatter(xs[:, 1], xs[:, 0], marker=mk, s=60, c=col, label=f"{k} register at the end ({len(xs)})")
            else:
                ax.scatter(xs[:, 1], xs[:, 0], marker=mk, s=60, facecolors="none", edgecolors=col,
                           label=f"{k} register at the end ({len(xs)})")
        ax.set_xlabel("east [m]")
        ax.set_ylabel("north [m]")
        ax.set_aspect("equal")
        ax.legend()
        fig.savefig(a.png, dpi=120, bbox_inches="tight")
        print(f"map saved to {a.png}")


if __name__ == "__main__":
    main()
