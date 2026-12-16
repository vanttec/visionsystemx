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
| `engine_path` | TensorRT engine built for this GPU | `/vanttec/usv/yoloModels/SARASOTA_5060.engine` (the old 2026 model; the boat runs CORE, YOLO26s) |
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
| `detection_latency_s` | Image capture to box arrival (camera, USB and YOLO) | 0.0 since the YOLO queue fix of 15 December 2026. Use 0.3 for bags recorded before it. See the comment in `fusion.yaml` | detector latency + 0.02 s |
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

## Static Kalman register

`global_obstacle_register_node` keeps one 2D Kalman filter per obstacle, with no velocity. The math is in `usv_missions/src/static_landmark.h`, with unit tests in `usv_missions/test/test_static_landmark.cpp`. A detection joins the nearest obstacle when its Mahalanobis distance is below `gate_chi2` (9.21, 99 % for 2 dimensions). The Mahalanobis distance measures the gap in units of the combined error ellipse. The ellipse grows with range: long along the ray (`sigma_range_per_m`) and narrow across it (`sigma_bearing`). The node now publishes `v_x` and `v_y` as 0, because the buoys do not move.

The detection errors change slowly in time, from INS drift and from range errors that change as the boat approaches. A filter that averages many frames falls behind these errors and then starts duplicate obstacles. So `process_noise` is high (1.0 m²/s) and the filter follows a few frames. `max_variance` (0.16 m², sigma 0.4 m) caps the uncertainty, so a buoy out of view does not get a gate wide enough to take its neighbor.

### Confirmation rule

The register publishes an obstacle only after `confirm_hits` detections (2) within `confirm_window` (0.5 s). This is the "min hits" rule of the SORT tracker. Most detector false positives last one frame, so they never reach `/obj_list_global` or `/obj_list`. A tentative obstacle that does not confirm within `tentative_lifetime` (1.0 s) is dropped. Set `confirm_hits` to 1 to turn the rule off.

## Field test of the register

`tools/register_field_compare.py` runs the old and the new register offline on a bag from the boat, on the same detections. There is no ground truth on the water, so it counts what you can check: obstacles shown, and pairs of shown obstacles closer than 1.5 m (probably one buoy shown twice).

1. Put a known number of buoys in the water and write the number down.
2. Record the detections and the pose while the boat drives past the buoys and turns near them:

   ```
   ros2 bag record -o register_test /bebblebrox/objects/yolo /usv/state/pose /obj_list_global /sbg/ekf_nav
   ```

3. Make sure that YOLO runs at its normal rate. The new register shows a buoy only after 2 detections within 0.5 s.
4. In `vanttec-dev`, with the workspace sourced, compare the registers:

   ```
   python3 tools/register_field_compare.py <bag> --buoys <number> --png map.png
   ```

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
| Camera latency, frame drops, YOLO miss rate | not measured on the 13 November bag. `tools/latency_clock_test.py` measures the camera and YOLO latency on the Jetson | 90 ms, 2 %, curve |

## Known limits

- The numbers in `sim_realism_real.yaml` and the heading drift time (`heading_noise_tau`) are estimates. Measure them on the boat (see above) and update them.
- The boat value of `detection_latency_s` (0.0) comes from a Jetson replay. Nobody confirmed it on a new boat bag.
- At more than about 20 m, the 16 LiDAR rings often put fewer than `min_hits` points on a 1 m marker. These buoys show "no LiDAR" in the debug image and do not enter the map.
- In `synthetic` mode the detector errors follow the degraded frame through `/sim/camera/quality`, but only through a model. Only `detector:=yolo` sees the real pixels.
- Gazebo does not render text markers. The error text shows only in RViz.

Dated results, tests of ideas that were not kept, and fixed bugs are in `SIM_VISION_HISTORY.md`.
