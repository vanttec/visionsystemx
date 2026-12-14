# Vision in the Gazebo simulator

This guide runs the boat vision stack on the Gazebo simulator (repository `vanttec_usv_gz`). Mission and planner tests then get detections that behave like the real ones. You can also see in Gazebo and in RViz where each detection lands in the world, next to the real buoy.

## What is real and what is simulated

From `/bebblebrox/video` and `/velodyne_points` on, the stack is the boat code: `lidar_bbox_range_node.py`, `global_obstacle_register_node`, `usv_localization` and the missions. Only the sensors and, optionally, the detector are simulated.

| Stage | In the simulator |
|---|---|
| Camera | Gazebo camera like the C920 (1280x720, 30 Hz, same field of view), pixel noise |
| LiDAR | Gazebo LiDAR like the VLP-16 (16 rings, 0.2 deg steps, 100 m, 1.5 cm noise), same mount offset to the camera |
| Sensor problems | `sim_sensor_degrader.py` |
| Detector | `sim_bbox_detector.py` (Gazebo ground-truth boxes plus a detector error model), or the real TensorRT YOLO on the rendered image |
| INS | `quat_conversion_node` in the Gazebo container: NED attitude like the SBG, GNSS at 25 Hz. With `ins_noise:=true`, slowly drifting position and heading errors |
| Ranging, map, missions | Real code |

## Problems the simulation includes

Gazebo gives wave motion: the boat pitches and rolls, and the buoys bob and drift. Waves and other buoys hide targets. The low sun is in front of the boat.

`sim_sensor_degrader.py` adds these camera problems:

- Auto-exposure drift.
- Motion blur from the boat rotation during the exposure.
- Sun glitter on the water and veiling glare.
- Water drops on the lens (harsh profile only).
- Lens distortion with the calibrated C920 coefficients (`real` and `harsh`). The degraded image and its `camera_info` carry the same plumb_bob model.
- MJPEG compression, like the C920 stream.
- USB latency with jitter, and dropped frames.

It adds these LiDAR problems:

- Fewer returns at long range.
- Spray and wave clutter near the hull.
- A small LiDAR-camera mount misalignment, like a calibration error.
- The 100 ms sweep of a VLP-16. Gazebo gives an instant scan, so the node bends it with the boat motion during the sweep and writes the per-point `time` field like the Velodyne driver. The sweep seam sits at -7 deg, inside the camera view, as on the boat.

`sim_bbox_detector.py` misses small targets (a logistic curve on the box height in pixels) and targets cut by the image edge. It also misses near targets sometimes, moves the box corners, confuses classes, adds false positives on the water, and adds inference latency. The degrader publishes what it did to each frame on `/sim/camera/quality`. The detector uses it: motion blur, bad exposure and glare lower the detection chance, and a target behind a water drop is mostly missed. The box edges go through the same lens model as the image.

If you start Gazebo with `ins_noise:=true`, `quat_conversion_node` adds a GNSS position error and a heading bias that wander slowly (first-order Gauss-Markov), like a real INS. The toggle is off by default, so control tests on the same simulator keep the old small white noise (`variance_x` 0.0028 m²). You can switch it while Gazebo runs:

```
ros2 param set /quat_conversion_node ins_noise true
```

If you set it to `false`, the drift goes back to zero at once.

The profiles in `config/sim_realism_<profile>.yaml` hold all values:

- `ideal`: no added problems. Use it to make sure that the pipeline itself places buoys right.
- `real`: a normal day with the real hardware. Tune it with what you measure on the boat.
- `harsh`: a bad day. The missions must still work here.

## Run it

You need the `usv-gz` image and the `vanttec-dev` container, both on the host network with `ROS_DOMAIN_ID=46`.

1. Build the workspace in `vanttec-dev`:

   ```
   cd /vanttec/usv/vanttec_usv && colcon build --packages-select visionsystemx --symlink-install
   ```

2. On the host, start the Gazebo container from the `develop` branch of `vanttec_usv_gz`. The script mounts `image_vols/sim_ws` as `/root/sim_ws` and sets `GZ_PARTITION=vanttec`. If the host has no NVIDIA GPU, use `./start_container.sh`:

   ```
   cd vanttec_usv_gz && git submodule update --init --recursive && ./nvidia_start_container.sh
   ```

3. In the Gazebo container, build the workspace. Do this the first time and after each change in `sim_ws`:

   ```
   cd /root/sim_ws && colcon build && source install/setup.bash
   ```

4. In the Gazebo container, start the vision course with the vision bridge and the INS drift:

   ```
   ros2 launch usv_description gazebo_launch.py world:=vision_course.sdf bridge:=bridge_vision_config.yaml ins_noise:=true
   ```

   For a run without a window, use `headless_gazebo_launch.py` with the same arguments. Without `bridge:=bridge_vision_config.yaml`, the camera and LiDAR do not reach `/sim/*` and the vision stack gets no data.

5. In `vanttec-dev`, start the vision stack:

   ```
   ros2 launch visionsystemx sim_vision.launch.py realism:=real
   ```

6. Start your mission as on the boat. The mission reads `/obj_list` and `/obj_list_global`.

Launch arguments of `sim_vision.launch.py`:

| Argument | Values | Default |
|---|---|---|
| `realism` | `ideal`, `real`, `harsh` | `real` |
| `detector` | `synthetic`, `yolo` | `synthetic` |
| `engine_path` | TensorRT engine built for this GPU | `/vanttec/usv/yoloModels/SARASOTA_5060.engine` |
| `localization`, `register`, `rviz` | `true`, `false` | `true` |
| `gz_partition` | same value as `GZ_PARTITION` in the Gazebo container | `vanttec` |
| `use_sim_time` | `true`, `false` | `true` |

If you set `detector:=yolo`, the real model runs on the rendered image. The Gazebo buoys are plain colored shapes, so a model trained on real photos can miss them. Use `synthetic` for mission tests, and `yolo` to see how the model reacts to the render.

## Timing

Gazebo on this machine runs at 0.35 to 1.0 times real time. On the wall clock, the sensor stamps and the arrival times then disagree by a changing amount. Every sim node therefore runs on the Gazebo clock: the vision bridge in `vanttec_usv_gz` (`config/bridge_vision_config.yaml`) carries `/clock`, and `sim_vision.launch.py` sets `use_sim_time` for all nodes. Your mission nodes must also run with `use_sim_time:=true`.

`tools/sim_timing_probe.py` prints, for each stream, the arrival time minus the Gazebo capture stamp. On the vision course, boxes arrive 34 ms after capture, images 22 ms, clouds 12 ms, and the pose lags Gazebo by 10 ms.

`lidar_bbox_range_node.py` handles the timing like this:

1. It keeps 3 s of boat poses from `/usv/state/pose`.
2. It gives each LiDAR point its own time: the cloud stamp plus the point `time` field. It moves each point from the pose at that time (de-skew).
3. It finds the image capture time as the box arrival minus `detection_latency_s`. It moves all points to the boat pose at that time, and ranges the box there.
4. It moves the result to the boat pose of now, so the register gets the object where it is now.

Set these values in the `timing:` section of `config/fusion.yaml` for the boat, and in the profiles for the simulator:

| Parameter | Meaning | Boat | Simulator |
|---|---|---|---|
| `detection_latency_s` | Image capture to box arrival (camera, USB and YOLO) | 0.0, not measured | detector latency + 0.02 s |
| `lidar_latency_s` | Cloud arrival minus capture, used only if the cloud stamp is off by more than 1 s | 0.0 | 0.0 |
| `deskew` | Use the per-point `time` field | `true` | `true` |

## See where the detections land

In RViz (fixed frame `map`, the Gazebo world frame):

- Transparent cylinders with names: the true buoys.
- Small spheres: each ranged detection of the last 2 s, before the register.
- Large spheres with text: the register map, with the error to the nearest true buoy. The text is `FALSE` when no true buoy is within 1.5 m. An orange line joins each map entry to its true buoy.
- White arrow: the true boat. Orange arrow: the boat pose the stack believes.
- Blue wedge: the camera field of view.
- Image panel: the camera with the LiDAR points and the boxes with their range (`/bebblebrox/debug/frustum`).

In the Gazebo window, `sim_vision_eval.py` draws the same detections (small spheres), the map (large spheres) and the error lines. The error text shows only in RViz, because Gazebo does not render the text markers. The simulated camera does not see these markers. If Gazebo runs without its window, only RViz shows them. The first markers show about 10 s after the stack starts, because the first request between the containers is slow.

`sim_vision_eval.py` writes a summary every 5 s to the log and to `/sim_vision/stats`:

```
NOW map 7: matched 5 (err mean 0.45, max 0.74 m), dup 1, false 1 | RUN mapped 12/12 seen, err mean 0.66 p95 1.32 max 1.49 m, false ids 19, max dup 9, never mapped none | pose drift 0.86 m | DET n 1225 err mean 0.13 p95 0.41 fwd bias +0.05 right bias +0.02 m | DET turning n 274 err mean 0.26 ...
```

`NOW` is the current register map. `RUN` covers the whole run: the register forgets an obstacle that it did not see for 30 s (`tracking_lifetime`). The error is measured in the frame that the boat believes. The planner meets this error when it steers toward that obstacle. `DET` is the error of each ranged detection before the register, along the heading (`fwd`) and across it (`right`). `DET turning` keeps only detections made while the boat turned faster than 10 deg/s.

Buoys inside another model, such as the challenge models of `rb25.sdf`, also count. The node reads the model tree from Gazebo and composes the nested poses.

## Frames

The stack works in `world`: NED from the first GPS fix. Gazebo works in ENU. `sim_vision_eval.py` estimates the offset between the two from the boat and publishes TF `map` to `world`, and `world` to `base_link`.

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

## Static Kalman register (13 December 2026)

`global_obstacle_register_node` keeps one 2D Kalman filter per obstacle, with no velocity. The math is in `usv_missions/src/static_landmark.h`, with unit tests in `usv_missions/test/test_static_landmark.cpp`. A detection joins the nearest obstacle when its Mahalanobis distance is below `gate_chi2` (9.21, 99 % for 2 dimensions). The Mahalanobis distance measures the gap in units of the combined error ellipse. The ellipse grows with range: long along the ray (`sigma_range_per_m`) and narrow across it (`sigma_bearing`). The node now publishes `v_x` and `v_y` as 0, because the buoys do not move.

The detection errors change slowly in time, from INS drift and from range errors that change as the boat approaches. A filter that averages many frames falls behind these errors and then starts duplicate obstacles. So `process_noise` is high (1.0 m²/s) and the filter follows a few frames. `max_variance` (0.16 m², sigma 0.4 m) caps the uncertainty, so a buoy out of view does not get a gate wide enough to take its neighbor.

The first version used a low process noise (0.01 m²/s) and allowed one detection per obstacle per frame. It made 3 times more false obstacles than the old register. One buoy often gives two detections in one frame, and the one-per-frame rule turned the second detection into a new obstacle. The parameters above come from an offline replay of two recorded laps (`real` and `harsh`).

Live laps on `vision_course.sdf`, new and old register on the same detections:

| Profile | Register | Mean error | p95 error | False ids | Max duplicates |
|---|---|---|---|---|---|
| `real` | old | 0.57 m | 1.34 m | 21 | 4 |
| `real` | Kalman | 0.50 m | 1.16 m | 11 | 2 |
| `harsh` | old | 0.55 m | 1.22 m | 16 | 3 |
| `harsh` | Kalman | 0.53 m | 1.17 m | 11 | 1 |

Both registers mapped 13 of the 14 buoys that the camera saw in each lap. Neither mapped `blue_1`.

### Confirmation rule

The register publishes an obstacle only after `confirm_hits` detections (2) within `confirm_window` (0.5 s). This is the "min hits" rule of the SORT tracker. Most detector false positives last one frame, so they never reach `/obj_list_global` or `/obj_list`. A tentative obstacle that does not confirm within `tentative_lifetime` (1.0 s) is dropped. Set `confirm_hits` to 1 to turn the rule off.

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

The false ids that stayed came from before the register, so both registers got them. The bearing of the detection matches a real buoy, but the LiDAR range is wrong, always too far: `black_1` at 10.3 m was ranged at 31.1 m. When buoys stand in a line, one box holds points of 2 or 3 buoys. The median of all points then falls on the buoy behind, or between two buoys (17 m between buoys at 14 m and 20 m).

With the stamp check, the height check below, and the color fix, 3 more laps gave these false ids: new register 6, 1 and 1, old register 12, 9 and 6. In each lap one false id of the new register sits near north 1.8 m, east 40 m, about 3.3 m from `blue_1`. Its cause is not known yet.

### LiDAR range checked against the buoy height (14 December 2026)

`lidar_bbox_range_node` now checks each range against the known height of the buoy class. A buoy at range r with a box of h pixels has a visible height of r × h / fy. The node splits the LiDAR points of the box into groups at gaps of more than 1 m (`cluster_gap`). Of the groups that give a height inside 0.6 to 1.6 times the known height (`height_band`), it takes the one closest to the known height. If no group fits, it keeps the old median. A class without a known height also keeps the median. The heights are in `bbox.object_height_m` of each `fusion*.yaml`:

| Config | Heights | Source |
|---|---|---|
| `fusion_sim.yaml` | marker 1.09 m, round 0.40 m, red round 0.19 m | Gazebo boxes with one group of points, 14 December 2026 |
| `fusion.yaml`, `fusion_bag.yaml` | green marker 0.90 m, red marker 0.77 m | `buoys_turn` bag, 2307 and 516 boxes where all methods agree |

Round buoys on the boat have no height yet (only 16 good boxes), so they keep the median. On the next bag, take range × box height / fy on round buoy boxes with one group of points, and add the median to `fusion.yaml`.

A first try took the nearest group of points. It removed the ghosts in the simulator, but it was wrong on the boat. In the `buoys_turn` bag, 45 % of the red marker boxes hold about 8 points at 1.4 to 7 m in front of the buoy (about 59 points), at buoy height. They are not water returns. The nearest group gave a marker height of 0.25 m instead of 0.77 m.

Results with the height check:

| Data | Median | Height check |
|---|---|---|
| `buoys_turn` bag, green markers where the methods disagree (34 boxes) | height 2.15 m (the buoy behind) | 0.95 m (known 0.90 m) |
| `buoys_turn` bag, red markers where the methods disagree (19 boxes) | 0.63 m | 0.81 m (known 0.77 m) |
| `buoys_turn` bag, boxes changed | | 53 of 3540 |
| Sim laps `real` 1, `real` 2, `harsh`: false ids of the new register | 3, 8, 7 | 2, 3, 1 |
| Same laps: error mean | 0.42, 0.52, 0.61 m | 0.45, 0.43, 0.41 m |

Known limit: if a wave or the image edge cuts the box to about 70 % of the buoy, and a second buoy stands about 1.5 times farther in the same box, the buoy behind fits the height better. `test/test_height_gated_range.py` shows this case.

## Field test of the register

`tools/register_field_compare.py` runs the old and the new register offline on a bag from the boat, on the same detections. There is no ground truth on the water, so it counts what you can check: obstacles shown, and pairs of shown obstacles closer than 1.5 m (probably one buoy shown twice).

1. Put a known number of buoys in the water and write the number down.
2. Record the detections and the pose while the boat drives past the buoys and turns near them:

   ```
   ros2 bag record -o register_test /bebblebrox/objects/yolo /usv/state/pose /obj_list_global /sbg/ekf_nav
   ```

3. Make sure that YOLO runs at its normal rate. The new register shows a buoy only after 2 detections within 0.5 s. In the 13 November bag the recorder lost most detections (91 in 316 s), and the new register showed 2 obstacles.
4. In `vanttec-dev`, with the workspace sourced, compare the registers:

   ```
   python3 tools/register_field_compare.py <bag> --buoys <number> --png map.png
   ```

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

That bag has two problems for any timing work:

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

## Pose without a stamp

`/usv/state/pose` (Pose2D) has no header stamp. The tools rebuild it from `/sbg/ekf_nav` and `/sbg/ekf_euler`: pose theta is the SBG NED yaw, and x, y are north and east plus a fixed offset.

## Measure the profile on the boat

`tools/bag_extract.py` writes the INS, camera, LiDAR and YOLO timing fields of a bag to a `.npz` file. These values come from the bag of 13 November 2026:

| Value | Measured | Used in the simulator |
|---|---|---|
| SBG position accuracy (1 sigma, EKF estimate) | 0.42 m north and east | 0.29 m north, 0.28 m east (`drift_variance_x` 0.084, `drift_variance_y` 0.080, measured at the dock on 8 December 2026) |
| SBG yaw accuracy (1 sigma, EKF estimate, no dual-antenna heading) | 0.44 deg | 0.44 deg (`heading_noise_std_deg`) |
| Smallest YOLO box (170 boxes, SARASOTA) | 15 px tall, 5th percentile 29 px | `detect_h50_px` 18 in `real` |
| Position error drift time (`drift_tau`) | 8.4 s north, 9.8 s east (dock, 8 December 2026) | 9 s |
| Heading error drift time (`heading_noise_tau`) | not measured, the boat swung on its lines | 30 s |
| Camera latency, frame drops, YOLO miss rate | not measured, the bag lost data | 90 ms, 2 %, curve |

To measure the rest, record a new bag on the boat:

1. Tie the boat at the dock with the INS on and a GNSS fix.
2. Record without raw images, so the recorder does not fall behind:

   ```
   ros2 bag record -o calib_profile /sbg/ekf_nav /sbg/ekf_euler /sbg/ekf_quat /sbg/gps_pos /imu/data /usv/state/pose /velodyne_points /bebblebrox/video/compressed /bebblebrox/video/camera_info /yolo/detections /bebblebrox/objects/yolo
   ```

3. Keep the boat still for 10 minutes. This gives `drift_tau` and `heading_noise_tau`.
4. Drive past a line of buoys at 1 m/s, then turn in place near them. This gives the buoy test of `bag_compensation_check.py`.
5. Make sure that the bag lost no data. Run `bag_extract.py` and check that `/sbg/ekf_nav` has no stamp gaps over 0.1 s.

The camera latency needs a separate test. Point the camera at a screen that shows the Jetson clock, and compare the clock in the image with the image stamp.

## Known limits

- The numbers in `sim_realism_real.yaml` and the heading drift time (`heading_noise_tau`) are estimates. Measure them on the boat (see above) and update them.
- On the boat, `detection_latency_s` is 0.0 until you measure it. Until then the boat code aligns the LiDAR to the box arrival time, which is the old behavior. Use the screen-clock test above, then add the YOLO inference time.
- In `synthetic` mode the detector errors follow the degraded frame through `/sim/camera/quality`, but only through a model. Only `detector:=yolo` sees the real pixels.
- Gazebo does not render text markers. The error text shows only in RViz.
