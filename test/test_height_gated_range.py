"""Self-check for height_gated_range (LiDAR range checked against the object height).
Run: python3 test/test_height_gated_range.py (needs the ROS env for the imports)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from lidar_bbox_range_node import height_gated_range, median_mad  # noqa: E402

rng = np.random.default_rng(0)
FY = 931.9
BAND = (0.6, 1.6)


def obj(r, n):
    return list(r + rng.normal(0.0, 0.05, n))


def box_h(r, height):
    return height * FY / r          # pixel height of an object of this height at range r


def run(zs, r_true, height, reject=False, h_known=True):
    return height_gated_range(zs, 3, 2.0, 1.0, box_h(r_true, height), FY,
                              height if h_known else None, BAND, reject)


# one object: same result as the old median
zs = obj(10.0, 20)
assert abs(run(zs, 10.0, 1.09)[0] - median_mad(zs, 3, 2.0)[0]) < 1e-9

# simulator, 14 Dec 2026: markers in a line at 13.3, 19.3 and 27.3 m in one box.
# The old median gave 19.3 m (the marker behind).
zs = obj(13.3, 5) + obj(19.3, 6) + obj(27.3, 4)
assert abs(median_mad(zs, 3, 2.0)[0] - 19.3) < 0.2
assert abs(run(zs, 13.3, 1.09)[0] - 13.3) < 0.1

# same count on 2 buoys: the old median fell between them (17 m ghost)
zs = obj(14.0, 6) + obj(20.0, 6)
assert abs(run(zs, 14.0, 0.40)[0] - 14.0) < 0.1

# buoys_turn bag: about 8 points of clutter at 2.3 m in front of a green marker
# at 6.6 m (59 points). The nearest group would give a height of 0.25 m; the
# band rejects it and the marker range is kept.
zs = obj(2.3, 8) + obj(6.6, 59)
assert abs(run(zs, 6.6, 0.77)[0] - 6.6) < 0.1

# box cut by a wave to 85 % of its height, buoy behind at 1.5 times the range:
# the right group is still closer to the known height.
zs = obj(12.0, 10) + obj(18.0, 10)
r, _ = height_gated_range(zs, 3, 2.0, 1.0, 0.85 * box_h(12.0, 1.09), FY, 1.09, BAND, False)
assert abs(r - 12.0) < 0.1, r
# Known limit: cut to 70 %, the buoy behind (ratio 1.05) beats the right one (0.70).
r, _ = height_gated_range(zs, 3, 2.0, 1.0, 0.70 * box_h(12.0, 1.09), FY, 1.09, BAND, False)
assert abs(r - 18.0) < 0.1, r

# buoys_turn bag: clutter at 0.77 of the marker height in front of the marker.
# Inside the band, but the marker itself is closer to the known height.
zs = obj(5.0, 6) + obj(6.5, 60)
assert abs(run(zs, 6.5, 0.77)[0] - 6.5) < 0.1

# no group fits: old median (reject=False) or no range (reject=True)
zs = obj(30.0, 10)                               # box says 10 m, LiDAR says 30 m
assert abs(run(zs, 10.0, 1.09)[0] - 30.0) < 0.1
assert run(zs, 10.0, 1.09, reject=True)[0] is None

# class without a known height: old median
zs = obj(13.3, 5) + obj(19.3, 6)
assert run(zs, 13.3, 0.6, h_known=False)[0] == median_mad(zs, 3, 2.0)[0]

# too few points
assert run([10.0, 10.1], 10.0, 1.09)[0] is None

print("test_height_gated_range: all checks passed")
