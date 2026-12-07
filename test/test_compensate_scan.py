"""Self-check for compensate_scan (LiDAR scan motion compensation).
Run: python3 test/test_compensate_scan.py (needs the ROS env for the imports)."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from lidar_bbox_range_node import compensate_scan  # noqa: E402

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
print("compensate_scan: all checks passed")
