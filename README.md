# visionsystemx

Vision stack of the VantTec USV. It detects buoys with YOLO on TensorRT, gives each box a range from the VLP-16 LiDAR, and publishes the objects for the obstacle register.

## Pipeline on the boat

1. `usb_cam` (Logitech C920) publishes `/bebblebrox/video`. With `use_zed:=true`, the legacy ZED node `beeblebrox` publishes it instead.
2. `yolo` (`src/detectors/yolo_tensorrt/`) runs the TensorRT engine `data/CORE.engine` (YOLO26s, 8 classes) and publishes `/yolo/detections`. The engine path, the threshold and the image queue depth (1 frame) are set in `launch/vision.launch.py`.
3. `lidar_bbox_range_node.py` takes the LiDAR points inside each box, ranges the box, and publishes `/bebblebrox/objects/yolo` (`usv_interfaces/ObjectList`).
4. `global_obstacle_register_node` (package `usv_missions`) builds the map `/obj_list_global` and `/obj_list`.

Start the boat stack with this command:

```
ros2 launch visionsystemx vision.launch.py
```

## Configuration

| File | Content |
|---|---|
| `config/yolo_models.yaml` | Class names of the CORE model. `test/test_label_map.py` checks the label map in `lidar_bbox_range_node.py` against it |
| `config/fusion.yaml` | Camera and LiDAR extrinsics, camera position on the boat, timing |
| `config/fusion_bag.yaml` | Extrinsics of the old ZED2i, for the March 2025 bags |
| `config/fusion_sim.yaml` | Values for the Gazebo simulator |
| `config/sim_realism_<profile>.yaml` | Sensor and detector errors in the simulator |

## Other guides

- Simulator: `SIM_VISION.md`.
- Camera and LiDAR calibration: [VantTec documentation](https://vanttec-documentation.readthedocs.io/en/latest/usv/usv_software/usv_software_perception/usv_software_perception_lidar_camera_calibration.html).

## Tests

```
python3 -m pytest test/
```
