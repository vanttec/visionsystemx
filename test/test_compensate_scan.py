"""Self-check for compensate_scan (LiDAR scan motion compensation).
Run: python3 test/test_compensate_scan.py (needs the ROS env for the imports)."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from lidar_bbox_range_node import PoseHistory, boat_to_boat, compensate_scan  # noqa: E402

buoy = np.array([[10.0, 2.0, 0.0]])  # 10 m ahead, 2 m to the left

# boat moved 1 m forward heading north: buoy is 1 m closer
out = compensate_scan(buoy, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
assert np.allclose(out, [[9.0, 2.0, 0.0]]), out

# same motion heading east (theta = 90 deg NED): world move is along +y east
out = compensate_scan(buoy, (0.0, 0.0, math.pi / 2), (0.0, 1.0, math.pi / 2))
assert np.allclose(out, [[9.0, 2.0, 0.0]]), out

# boat turned 90 deg to starboard in place: a buoy dead ahead is now on the left
out = compensate_scan(np.array([[10.0, 0.0, 0.0]]), (0.0, 0.0, 0.0), (0.0, 0.0, math.pi / 2))
assert np.allclose(out, [[0.0, 10.0, 0.0]], atol=1e-9), out

# no motion: unchanged
assert np.allclose(compensate_scan(buoy, (3.0, 4.0, 1.0), (3.0, 4.0, 1.0)), buoy)

# per-point poses (sweep de-skew): two copies of one buoy fired 0.1 s apart while
# the boat turns 20 deg/s land on the same point once each uses its own pose
w = math.radians(20.0)
truth = np.array([10.0, 0.0])                      # buoy 10 m ahead at the end pose
pts = []
for dt in (-0.1, 0.0):                             # firing time relative to the end
    th = w * dt                                    # heading then (end heading 0)
    f, r = boat_to_boat(truth[0], truth[1], (0.0, 0.0, 0.0), (0.0, 0.0, th))
    pts.append([f, -r, 0.0])
pts = np.array(pts)
poses = (np.zeros(2), np.zeros(2), np.array([w * -0.1, 0.0]))
out = compensate_scan(pts, poses, (0.0, 0.0, 0.0))
assert np.allclose(out[:, :2], [[10.0, 0.0], [10.0, 0.0]], atol=1e-9), out

# boat_to_boat round trip
f, r = boat_to_boat(5.0, -2.0, (1.0, 2.0, 0.3), (4.0, -1.0, -1.2))
assert np.allclose(boat_to_boat(f, r, (4.0, -1.0, -1.2), (1.0, 2.0, 0.3)), (5.0, -2.0))

# pose history: interpolation across the +-pi wrap, window limits
h = PoseHistory(keep_s=3.0, max_extrapolate_s=0.05)
h.add(0.0, 0.0, 0.0, math.radians(179.0))
h.add(0.1, 1.0, 0.0, math.radians(-179.0))
x, y, th = h.at(0.05)
assert abs(x - 0.5) < 1e-9 and abs(math.remainder(th - math.pi, 2 * math.pi)) < 1e-9
assert h.at(-0.01) is None and h.at(0.2) is None and h.at(0.14) is not None
# clamp: a time outside the window uses the nearest end, never None
assert abs(h.at(5.0, clamp=True)[0] - 1.0) < 1e-9 and abs(h.at(-5.0, clamp=True)[0]) < 1e-9
print("compensate_scan: all checks passed")
