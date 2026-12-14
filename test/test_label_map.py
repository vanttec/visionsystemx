"""Self-check: map_yolo_label gives each YOLO class the color and type of its name.
Run: python3 test/test_label_map.py (needs the ROS env for the imports)."""
import os
import sys

import yaml

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "scripts"))
from lidar_bbox_range_node import map_yolo_label  # noqa: E402

COLOR = {"red": 0, "green": 1, "blue": 2, "yellow": 3, "black": 4}
cfg = yaml.safe_load(open(os.path.join(here, "..", "config", "yolo_models.yaml")))
names = cfg["yolo"]["ros__parameters"]["class_names"]

for label, name in enumerate(names):
    color, otype = map_yolo_label(label)
    word = name.split("_")[0]
    if word in COLOR:
        assert color == COLOR[word], f"class {label} {name}: color {color}, expected {COLOR[word]}"
    if name.endswith("_pole") or name.endswith("_marker"):
        assert otype == "marker", f"class {label} {name}: type {otype}"
    if name.endswith("_buoy"):
        assert otype == "round", f"class {label} {name}: type {otype}"

# the 2 classes that were swapped until 14 Dec 2026
assert map_yolo_label(names.index("green_pole")) == (1, "marker")
assert map_yolo_label(names.index("red_pole")) == (0, "marker")
print(f"test_label_map: {len(names)} classes checked, all passed")
