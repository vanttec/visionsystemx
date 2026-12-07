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
| INS | `quat_conversion_node` in the Gazebo container: NED attitude like the SBG, 50 Hz, slowly drifting position and heading errors |
| Ranging, map, missions | Real code |

## Problems the simulation includes

Gazebo gives wave motion: the boat pitches and rolls, and the buoys bob and drift. Waves and other buoys hide targets. The low sun is in front of the boat.

`sim_sensor_degrader.py` adds these camera problems:

- Auto-exposure drift.
- Motion blur from the boat rotation during the exposure.
- Sun glitter on the water and veiling glare.
- Water drops on the lens (harsh profile only).
- MJPEG compression, like the C920 stream.
- USB latency with jitter, and dropped frames.

It adds these LiDAR problems:

- Fewer returns at long range.
- Spray and wave clutter near the hull.
- A small LiDAR-camera mount misalignment, like a calibration error.

`sim_bbox_detector.py` misses small targets (a logistic curve on the box height in pixels) and targets cut by the image edge. It also misses near targets sometimes, moves the box corners, confuses classes, adds false positives on the water, and adds inference latency.

`quat_conversion_node` adds a GNSS position error and a heading bias that wander slowly (first-order Gauss-Markov), like a real INS.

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

2. On the host, start the Gazebo container. The script mounts the models from the host and sets `GZ_PARTITION=vanttec`:

   ```
   cd vanttec_usv_gz && ./start_container.sh
   ```

3. In the Gazebo container, start the vision course:

   ```
   ros2 launch usv_description gazebo_launch.py world:=vision_course.sdf
   ```

4. In `vanttec-dev`, start the vision stack:

   ```
   ros2 launch visionsystemx sim_vision.launch.py realism:=real
   ```

5. Start your mission as on the boat. The mission reads `/obj_list` and `/obj_list_global`.

Launch arguments of `sim_vision.launch.py`:

| Argument | Values | Default |
|---|---|---|
| `realism` | `ideal`, `real`, `harsh` | `real` |
| `detector` | `synthetic`, `yolo` | `synthetic` |
| `engine_path` | TensorRT engine built for this GPU | `/vanttec/usv/yoloModels/SARASOTA_5060.engine` |
| `localization`, `register`, `rviz` | `true`, `false` | `true` |
| `gz_partition` | same value as `GZ_PARTITION` in the Gazebo container | `vanttec` |

If you set `detector:=yolo`, the real model runs on the rendered image. The Gazebo buoys are plain colored shapes, so a model trained on real photos can miss them. Use `synthetic` for mission tests, and `yolo` to see how the model reacts to the render.

## See where the detections land

In RViz (fixed frame `map`, the Gazebo world frame):

- Transparent cylinders with names: the true buoys.
- Small spheres: each ranged detection of the last 2 s, before the register.
- Large spheres with text: the register map, with the error to the nearest true buoy. The text is `FALSE` when no true buoy is within 1.5 m. An orange line joins each map entry to its true buoy.
- White arrow: the true boat. Orange arrow: the boat pose the stack believes.
- Blue wedge: the camera field of view.
- Image panel: the camera with the LiDAR points and the boxes with their range (`/bebblebrox/debug/frustum`).

In the Gazebo window, `sim_vision_eval.py` draws the same detections, the map with its error text, and the error lines. The simulated camera does not see these markers. If Gazebo runs without its window, only RViz shows them.

`sim_vision_eval.py` writes a summary every 5 s to the log and to `/sim_vision/stats`:

```
NOW map 7: matched 5 (err mean 0.45, max 0.74 m), dup 1, false 1 | RUN mapped 12/12 seen, err mean 0.66 p95 1.32 max 1.49 m, false ids 19, max dup 9, never mapped none | pose drift 0.86 m
```

`NOW` is the current register map. `RUN` covers the whole run: the register forgets an obstacle that it did not see for 30 s (`tracking_lifetime`). The error is measured in the frame that the boat believes. The planner meets this error when it steers toward that obstacle.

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
- The INS position drift (0.5 to 1.2 m in a lap) makes the register add a second copy of a buoy when the drift passes `min_obstacle_separation` (1 m).
- At more than about 20 m, the 16 LiDAR rings often put fewer than `min_hits` points on a 1 m marker. These buoys show "no LiDAR" in the debug image and do not enter the map.

## Known limits

- Buoys nested inside another model (the challenge models of `rb25.sdf`) have no ground truth. Give each buoy its own `<include>` with a name, as in `vision_course.sdf`.
- About 0.17 m of forward bias remains while moving. A likely cause is that the node times each scan by its arrival, not by its capture, so the scan is older than the pose used to move it.
- The LiDAR scan is instant in Gazebo. A real VLP-16 sweep takes 100 ms, so a fast turn bends the real cloud.
- No lens distortion: the sim camera publishes zero distortion, and the boxes come from an ideal pinhole.
- In `synthetic` mode the detector errors do not depend on the actual degraded frame. The profile ties the two together on average.
- The numbers in `sim_realism_real.yaml` and the INS noise are estimates. Measure them on the boat and update them.
