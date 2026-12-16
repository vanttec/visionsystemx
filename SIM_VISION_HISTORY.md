# Vision simulator: results and history

This file keeps the dated results and the changes that `SIM_VISION.md` used to hold. The numbers describe the code of their date. For how to run the simulator today, read `SIM_VISION.md`.

## Results on vision_course.sdf (26 November 2026)

Each run drove one lap (about 80 s at 1 m/s) with a test autopilot that steers from the Gazebo pose. The error is the register map error over the whole run.

| Run | Mean error | p95 error | Buoys mapped / seen | False ids | Max duplicates |
|---|---|---|---|---|---|
| Boat still, `ideal`, INS noise off | 0.10 m | 0.18 m | 5 / 6 | 0 | 0 |
| Moving, `ideal`, INS noise off | 0.50 m | 1.19 m | 11 / 12 | 5 | 4 |
| Moving, `ideal`, INS noise on | 0.64 m | 1.36 m | 12 / 12 | 25 | 7 |
| Moving, `real` | 0.45 m | 0.87 m | 12 / 12 | 5 | 2 |
| Moving, `harsh` | 0.67 m | 1.35 m | 11 / 12 | 6 | 2 |
| Moving, `real`, `detector:=yolo` (SARASOTA) | 0.68 m | 1.06 m | 9 / 10 | 2 | 3 |
| Moving, `ideal`, INS noise off, scan motion compensation | 0.28 m | 0.63 m | 13 / 14 | 4 | 2 |

Only the last row has the LiDAR scan motion compensation. The other rows ran before it.

The INS noise is random in each run, so runs with INS noise vary by about 0.2 m. These points follow from the runs:

- With the boat still and no added errors, buoys land within 0.1 m. The frames and the geometry are right.
- Before the `boat` section of `fusion_sim.yaml`, every buoy landed 0.65 m short along the heading: 0.55 m camera offset plus 0.15 m buoy radius. The real `fusion.yaml` still has `camera_position: [0.0, 0.0]`. Measure the camera position from the SBG on the boat.
- While the boat moves, detections landed about 0.3 m too far forward. `lidar_bbox_range` merged the last 3 scans (0.3 s) as they were, so older points gave longer ranges. The node now moves each scan to the current boat pose from `/usv/state/pose` before it merges them. In one lap each, with ideal vision and no INS noise, the forward bias went from 0.32 m to 0.17 m, the mean detection error from 0.40 m to 0.22 m, and the p95 error from 0.79 m to 0.49 m. 34 % more detections got a range. If no fresh pose arrives, the node merges the scans as before.
- The INS position drift (0.5 to 1.2 m in a lap) made the old register add a second copy of a buoy when the drift passed `min_obstacle_separation` (1 m). The static Kalman register below replaces that parameter.
- At more than about 20 m, the 16 LiDAR rings often put fewer than `min_hits` points on a 1 m marker. These buoys show "no LiDAR" in the debug image and do not enter the map.

## Static Kalman register: tuning and results (13 to 15 December 2026)

The first version used a low process noise (0.01 m²/s) and allowed one detection per obstacle per frame. It made 3 times more false obstacles than the old register. One buoy often gives two detections in one frame, and the one-per-frame rule turned the second detection into a new obstacle. The parameters above come from an offline replay of two recorded laps (`real` and `harsh`).

Live laps on `vision_course.sdf`, new and old register on the same detections:

| Profile | Register | Mean error | p95 error | False ids | Max duplicates |
|---|---|---|---|---|---|
| `real` | old | 0.57 m | 1.34 m | 21 | 4 |
| `real` | Kalman | 0.50 m | 1.16 m | 11 | 2 |
| `harsh` | old | 0.55 m | 1.22 m | 16 | 3 |
| `harsh` | Kalman | 0.53 m | 1.17 m | 11 | 1 |

Both registers mapped 13 of the 14 buoys that the camera saw in each lap. Neither mapped `blue_1`.

### Confirmation rule results

Live laps, confirmation on, against the old register on the same detections:

| Profile | Register | Mean error | p95 error | False ids | Max duplicates | Buoys mapped |
|---|---|---|---|---|---|---|
| `real` | old | 0.46 m | 1.06 m | 11 | 3 | 13 of 14 |
| `real` | Kalman + confirmation | 0.39 m | 0.93 m | 1 | 0 | 13 of 14 |
| `harsh` | old | 0.58 m | 1.26 m | 17 | 4 | 13 of 14 |
| `harsh` | Kalman + confirmation | 0.54 m | 1.17 m | 11 | 2 | 12 of 14 |

A new buoy appears on the map 0.24 s after its first detection on average, and 1.0 s at most (32 buoys). In the `harsh` lap the detector saw `red_round_1` once in the whole lap, so the rule did not publish it. One detection cannot be told apart from a false positive. Most of the remaining `harsh` false ids are real buoys placed more than 1.5 m off, not false positives: stricter rules did not remove them in the replay, and they lost real buoys.

### Test lap fixes (14 December 2026)

Two problems in the test setup affected every lap result above, for the old and the new register alike:

- `blue_1` never reached the map because it sank. The `round_buoy_blue` model in `vanttec_usv_gz` had no hydrodynamics plugin, so it fell without end (z = -1433 m after 60 s). The fix copies the plugin block from the other round buoys.
- The test autopilot dragged `gate2_green` along the whole lap (45 m). A waypoint counts as reached 2 m before it, so the boat turned before gate 2 and caught the buoy. The buoy then sat 0.6 to 0.9 m in front of the camera and blocked about a third of the image. `tools/sim_lap_autopilot.py` now has a lead-in point at (17, 1.6) and a point past the gate at (23.5, 1.6).

Live laps after both fixes, same detections for both registers:

| Profile | Register | Mean error | p95 error | False ids | Max duplicates | Buoys mapped |
|---|---|---|---|---|---|---|
| `real` | old | 0.58 m | 1.30 m | 7 | 5 | 14 of 14 |
| `real` | Kalman + confirmation | 0.50 m | 1.18 m | 2 | 1 | 14 of 14 |
| `harsh` | old | 0.55 m | 1.22 m | 7 | 3 | 13 of 14 |
| `harsh` | Kalman + confirmation | 0.44 m | 0.96 m | 1 | 0 | 13 of 14 |

In the `harsh` lap the detector drew no box on `blue_1`, although the buoy floats and is in view at about 18 m. The `harsh` profile lowers the detection chance of small targets under glare and blur, so this miss is expected. At the end of each lap, every obstacle of the new register is within 1.5 m of a real buoy. The old register keeps 6 (`real`) and 4 (`harsh`) entries away from all buoys.

### Laps on vanttec_usv_gz develop (14 December 2026)

These laps used the merged `develop` branch of `vanttec_usv_gz`, the rebuilt `usv-gz` image, and `ins_noise:=true`. Both registers ran side by side on the same detections.

| Lap | Register | Mapped | False ids | Max dup | Error mean | Error p95 | INS drift |
|---|---|---|---|---|---|---|---|
| `real` 1 | new | 14 / 14 | 3 | 0 | 0.42 m | 0.95 m | 0.50 m |
| `real` 1 | old | 14 / 14 | 9 | 5 | 0.49 m | 1.10 m | 0.47 m |
| `real` 2 | new | 14 / 14 | 8 | 0 | 0.52 m | 1.19 m | 0.25 m |
| `real` 2 | old | 14 / 14 | 13 | 5 | 0.59 m | 1.32 m | 0.23 m |
| `harsh` | new | 13 / 14 | 7 | 1 | 0.61 m | 1.33 m | 0.30 m |
| `harsh` | old | 13 / 14 | 16 | 5 | 0.67 m | 1.38 m | 0.29 m |

The new register had fewer false ids, fewer duplicates and a lower error in each lap. In `harsh`, the detector did not box `blue_1`, as before.

Three earlier laps on the same day gave about the same false ids for both registers (10 against 9, 7 against 13, 7 against 4). The evaluator caused most of them:

- `sim_vision_eval` places the true buoys with the offset between the true boat pose (Gazebo) and the believed pose. A blocking Gazebo service call (GUI markers in a headless run, model tree reload) held the Gazebo pose callback for up to a second. The offset then jumped 1.0 to 1.3 m for 0.3 s, and every obstacle on the map became false at once. The held poses arrive all at once afterwards, so their arrival time looks fresh. The evaluator now skips the offset update when the Gazebo stamp of the boat pose differs from the sim clock by more than 0.25 s. With this check the largest offset step in a lap is 0.33 m.
- The `map` to `world` transform went out as `world` to `world`, because two transforms shared one header object. RViz could then not place the `map` markers in the stack frame.

The false ids that stay are in front of the register, so both registers get them. The bearing of the detection matches a real buoy, but the LiDAR range is wrong, always too far: `black_1` at 10.3 m was ranged at 31.1 m. When buoys stand in a line, one box holds points of 2 or 3 buoys. The median of all points then falls on the buoy behind, or between two buoys (17 m between buoys at 14 m and 20 m).

With the stamp check and the color fix, 3 more laps gave these false ids: new register 6, 1 and 1, old register 12, 9 and 6. These laps also ran the height check that was removed later (see below). In each lap one false id of the new register sits near north 1.8 m, east 40 m, about 3.3 m from `blue_1`. The next section explains it.

### LiDAR range against the buoy height (tried, removed 15 December 2026)

A range check against the known buoy height was merged on 14 December 2026 and removed on 15 December 2026. The node uses the median range again. The evidence did not justify the extra code and the per-buoy heights:

- It changed only 53 of 3540 boxes on the `buoys_turn` bag, and the buoy heights came from that same bag.
- In 3 sim laps, false ids of the new register went from 3, 8 and 7 to 2, 3 and 1. Laps with the same code already vary that much.
- The wrong ranges come mostly from boxes that lag the buoy. The fix belongs in the detection delay.

Taking the nearest group of points in the box is also wrong on the boat. On the `buoys_turn` bag, 45 % of the red marker boxes hold about 8 points at 1.4 to 7 m in front of the buoy (about 59 points), at buoy height. They are not water returns.

### The false obstacle near blue_1 (15 December 2026)

The false obstacle near north 1.8 m, east 40 m is a LiDAR range error. In a lap on 15 December 2026 (median range, after the height check was removed), it came from boxes on `obstacle_yellow_2`, a small round buoy 12.4 m away, ranged at 24 to 25 m. At 12 m the VLP-16 beams are about 0.4 m apart, so they almost miss a buoy that small. The points in its box come from `blue_1` behind it, and the median falls on `blue_1`. Two such detections in a row confirm an obstacle, and it stays for up to 30 s (`tracking_lifetime`). The same happens on the boat with any detector, because the cause is the LiDAR, not the boxes.

A stricter confirmation rule was tested and not used. The recorded detections of 13 laps were replayed through the register with 3 detections in 0.5 s instead of 2:

| Rule | False ids, 13 laps | Real buoys missed (laps `harsh`) | `buoys_turn` bag, most shown at once |
|---|---|---|---|
| 2 detections (current) | 39 | 0 | 17 |
| 3 detections | 29 | 4 | 12 |

A missed buoy is worse than an extra obstacle 3 m from a real one, so `confirm_hits` stays at 2.

## Register on the buoys_turn bag (8 December 2026)

On the `buoys_turn` bag (8 December 2026) the camera video shows 2 buoys: a green marker in open water and a red marker at the tip of the pier. The red marker left the water at about 300 s. From 224 s to 284 s the boat pushed against the green marker. The bag was played into the real C++ nodes (the new one from develop, the old one built from before 13 December 2026), and the tool gave the same counts within one obstacle:

| Register | Obstacles ever shown | Most shown at once | Of those, more than 3 m from both buoys | Most pairs closer than 1.5 m |
|---|---|---|---|---|
| new | 82 | 17 | 13 | 4 |
| old | 203 | 44 | 35 | 25 |

The new register shows about 2.6 times fewer wrong obstacles, but both are far from the 2 real buoys. The main error on the boat is in the detections, not in the register. In the video the YOLO boxes often sit next to the buoy, as if they lag the image, and the LiDAR then ranges the water or the shore. Detections closer than 6 m still spread 2 to 3 m.

### Red and green markers were swapped (fixed 14 December 2026)

`map_yolo_label` in `lidar_bbox_range_node.py` gave class 4 (`green_pole`) the red color and class 6 (`red_pole`) the green color, since 26 September 2026. `beeblebrox.cpp` and `config/yolo_models.yaml` have the right order. The `buoys_turn` video shows it: class 4 boxes are on the green marker. The simulator had the same swap in the labels of `marker_buoy_port` (red) and `marker_buoy_starboard` (green), so the simulator did not show the problem. Both are fixed. `test/test_label_map.py` checks the map against the class names. Bags recorded before the fix carry swapped marker colors in `/bebblebrox/objects/yolo` and `/obj_list_global`.

## Check on a real bag (7 December 2026)

`tools/bag_compensation_check.py` runs the scan motion compensation on a real bag. It needs no ground truth. It has two tests:

- Scan pairs: it aligns each LiDAR scan to the next one while the boat turns, with the pose and without it.
- Buoys: it ranges each recorded YOLO box with and without compensation, places it in the world, and measures how much the detections of one buoy spread.

Run it in `vanttec-dev` with the workspace sourced:

```
python3 tools/bag_compensation_check.py /vanttec/usv/rosbags/sistema_completo/rosbag2_2026_11_13-21_35_31
```

Results on the bag of 13 November 2026:

- Scan pairs: compensation aligned the scans better in 79 of 94 pairs and worse in 2. The median error went from 0.14 m to 0.10 m (0.10 m is the grid size of the test). With the yaw sign flipped, the error is 0.28 m. The math and the axes are right on the real boat.
- Buoys: the test is not conclusive. The boat moved at 0.06 m/s while it saw buoys, and only 41 boxes were usable. The spread was 0.27 m without and 0.28 m with compensation.
- In the one fast turn (20 deg/s, at 447 s), compensation lost the range of 3 boxes that the old merge ranged, one of them 5 m off. See the known limits.

That bag has one problem for any timing work:

- The recorder fell behind (raw images) and lost 218 s of the 316 s of SBG data. Topics arrive up to 10 s late. Use the header stamps, never the bag receive times.

## Results with the timing fixes (7 December 2026)

Each run used the `real` profile with INS noise off. The boat first turned in place for two full turns each way at about 30 deg/s, then drove one lap. "Before" is the node of the table above, with scan compensation but on the wall clock. "After" is the same run on the Gazebo clock, with de-skew and the image-time alignment.

| Value | Before | After |
|---|---|---|
| Detection error, mean / p95 | 0.25 / 0.77 m | 0.15 / 0.50 m |
| Forward bias | +0.12 m | +0.01 m |
| Detection error while turning, mean / p95 | 0.49 / 1.22 m | 0.18 / 0.42 m |
| Map error, mean | 0.58 m | 0.34 m |
| False ids | 35 | 12 |
| Max duplicates | 9 | 3 |

The 0.17 m forward bias of the earlier runs came from the wall clock: Gazebo ran slower than real time, so the stamps and the poses did not match. On the Gazebo clock, an `ideal` lap has a forward bias of 0.00 m and a mean detection error of 0.13 m.
