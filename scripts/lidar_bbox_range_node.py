#!/usr/bin/env python3
"""LiDAR-camera frustum association node (ZED replacement, MVP).

Replaces ZED SDK ``ingestCustomBoxObjects + retrieveObjects`` (see
``src/beeblebrox.cpp``) with VLP16 range + monocular bearing:

    ZbboxArray (/yolo/detections, /shapes/detections)
  + PointCloud2 (/velodyne_points)
  + CameraInfo  (/bebblebrox/video/camera_info)
  -> ObjectList (/bebblebrox/objects/yolo, /bebblebrox/objects/shapes)

Per bbox: project cached LiDAR points into the image, keep hits inside the
eroded bbox, take median forward range, reject outliers with MAD, convert
``(u, z)`` to ``x_fwd = z``, ``y_right = (u - cx) * z / fx`` — the same
``LEFT_HANDED_Z_UP`` convention beeblebrox uses today, so missions and
``obstacle_publisher`` need no changes.

Output contract (matches ``objs2markers``): ``ObjectList`` padded to
``pad_to`` entries; invalid objects use ``color=-1, type="ignore", x=y=0``.
``uuid`` from the input bbox is preserved for ByteTrack continuity.
``v_x/v_y`` are 0.0 in the MVP (velocity comes from tracking downstream).

Calibration (intrinsics + ``extrinsic_matrix`` in ``config/fusion.yaml``):
redo it whenever the camera or the LiDAR moves on the mount. Procedure and
troubleshooting:
https://vanttec-documentation.readthedocs.io/en/latest/usv/usv_software/usv_software_perception/usv_software_perception_lidar_camera_calibration.html
"""

import os
from collections import deque

import cv2
import numpy as np
import yaml
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSPresetProfiles, QoSProfile, QoSHistoryPolicy

from geometry_msgs.msg import Pose2D
from sensor_msgs.msg import Image, PointCloud2, CameraInfo

from usv_interfaces.msg import ZbboxArray, ObjectList, Object

from ament_index_python import get_package_share_directory


# --- label maps (must match beeblebrox.cpp map_yolo_label/map_shapes_label,
# extended with SARASOTA shapes classes from NAMES in
# src/detectors/yolo_tensorrt/yolo_tensorrt_node.cpp; "cross" -> "plus"
# to match the shapes type vocabulary) ---
def map_yolo_label(label: int):
    mapping = {
        # Same order as class_names in config/yolo_models.yaml (CORE model).
        # 4 green_pole -> green (1), 6 red_pole -> red (0). Before 14 Dec 2026
        # these two were swapped (test/test_label_map.py checks this now).
        0: (4, "round"), 1: (2, "round"), 2: (4, "marker"), 3: (1, "round"),
        4: (1, "marker"), 5: (0, "round"), 6: (0, "marker"), 7: (3, "round"),
        8: (2, "square"), 9: (2, "triangle"),
        10: (1, "circle"), 11: (1, "plus"),
        12: (1, "square"), 13: (1, "triangle"),
        14: (0, "circle"), 15: (0, "plus"),
        16: (0, "square"), 17: (0, "triangle"),
        18: (2, "circle"), 19: (2, "plus"),
    }
    return mapping.get(label, (-1, "ignore"))


def map_shapes_label(label: int):
    # Empirically identified from rb26 bags (rosbags/sistema_completo/shape_samples/ crops):
    #   0 = black buoy, 2 = red buoy, 3 = red marker (post, majority 5/8),
    #   4 = green marker (post), 5 = yellow buoy, 17 = red triangle.
    # The legacy beeblebrox table (blue circle/duck/...) contradicts these
    # observations and is NOT used. Unobserved labels -> ignore (safe:
    # ranging still works, only color/type is withheld).
    mapping = {
        0: (4, "round"),
        2: (0, "round"),
        3: (0, "marker"),
        4: (1, "marker"),
        5: (3, "round"),
        17: (0, "triangle"),
    }
    return mapping.get(label, (-1, "ignore"))


def load_fusion_config(name: str = "fusion.yaml") -> dict:
    path = os.path.join(
        get_package_share_directory("visionsystemx"), "config", name
    )
    with open(path, "r") as f:
        return yaml.safe_load(f)


def pointcloud2_to_xyz(cloud_msg: PointCloud2) -> np.ndarray:
    """Fast x/y/z extraction, NaN/Inf rows dropped. Returns (N,3) float32."""
    if cloud_msg.height == 0 or cloud_msg.width == 0:
        return np.zeros((0, 3), dtype=np.float32)
    names = [f.name for f in cloud_msg.fields]
    if not all(k in names for k in ("x", "y", "z")):
        return np.zeros((0, 3), dtype=np.float32)
    x_off = next(f.offset for f in cloud_msg.fields if f.name == "x")
    y_off = next(f.offset for f in cloud_msg.fields if f.name == "y")
    z_off = next(f.offset for f in cloud_msg.fields if f.name == "z")
    step = cloud_msg.point_step
    n = cloud_msg.width * cloud_msg.height
    buf = np.frombuffer(cloud_msg.data, dtype=np.uint8)
    try:
        pts = np.lib.stride_tricks.as_strided(
            buf, shape=(n, step), strides=(step, 1)
        )
    except ValueError:
        return np.zeros((0, 3), dtype=np.float32)
    x = pts[:, x_off:x_off + 4].copy().view(dtype=np.float32).reshape(-1)
    y = pts[:, y_off:y_off + 4].copy().view(dtype=np.float32).reshape(-1)
    z = pts[:, z_off:z_off + 4].copy().view(dtype=np.float32).reshape(-1)
    xyz = np.stack([x, y, z], axis=1)
    valid = np.isfinite(xyz).all(axis=1)
    return xyz[valid].astype(np.float32)


def pointcloud2_to_xyz_time(cloud_msg: PointCloud2):
    """Like pointcloud2_to_xyz, plus the per-point "time" field of the VLP-16
    driver (seconds relative to the stamp, -0.1..0: the stamp is the end of
    the sweep). Returns (xyz (N,3) float32, t (N,) float32 or None)."""
    names = {f.name: f for f in cloud_msg.fields}
    if "time" not in names or names["time"].datatype != 7:  # 7 = FLOAT32
        return pointcloud2_to_xyz(cloud_msg), None
    n = cloud_msg.width * cloud_msg.height
    step = cloud_msg.point_step
    raw = np.frombuffer(cloud_msg.data, dtype=np.uint8).reshape(n, step)
    col = lambda k: raw[:, names[k].offset:names[k].offset + 4].copy().view(np.float32).reshape(-1)
    xyz = np.stack([col("x"), col("y"), col("z")], axis=1)
    t = col("time")
    valid = np.isfinite(xyz).all(axis=1) & np.isfinite(t)
    return xyz[valid], t[valid]


class PoseHistory:
    """Recent /usv/state/pose samples by arrival time, interpolated at any
    time inside the window (Pose2D has no stamp; the INS pose arrives within
    a few ms)."""

    def __init__(self, keep_s=3.0, max_extrapolate_s=0.06):
        self.keep_s, self.max_ext = keep_s, max_extrapolate_s
        self.buf = deque()
        self._arr = None

    def add(self, t, x, y, theta):
        self.buf.append((t, x, y, theta))
        while self.buf and t - self.buf[0][0] > self.keep_s:
            self.buf.popleft()
        self._arr = None

    def latest(self):
        return self.buf[-1] if self.buf else None

    def at(self, t, clamp=False):
        """Pose (x, y, theta) at time t (scalar or array), or None when t is
        before the window or newer than the last sample + max_extrapolate_s.
        clamp=True never returns None for a time outside the window: it uses
        the nearest end of the window instead."""
        if len(self.buf) < 2:
            return None
        if self._arr is None:
            a = np.array(self.buf, dtype=np.float64)
            a[:, 3] = np.unwrap(a[:, 3])
            self._arr = a
        a = self._arr
        tt = np.asarray(t, dtype=np.float64)
        if clamp:
            tt = np.clip(tt, a[0, 0], a[-1, 0])
        elif tt.min() < a[0, 0] or tt.max() > a[-1, 0] + self.max_ext:
            return None
        return tuple(np.interp(tt, a[:, 0], a[:, k]) for k in (1, 2, 3))


def median_mad(zs, min_hits, mad_scale):
    """Median range of the points after a MAD outlier filter (the old method)."""
    zs = np.asarray(zs, dtype=float)
    if zs.shape[0] < min_hits:
        return None, int(zs.shape[0])
    med = float(np.median(zs))
    mad = float(np.median(np.abs(zs - med)) + 1e-6)
    zs = zs[np.abs(zs - med) <= mad_scale * mad]
    if zs.shape[0] < min_hits:
        return None, int(zs.shape[0])
    return float(np.median(zs)), int(zs.shape[0])


def height_gated_range(zs, min_hits, mad_scale, gap, box_h_px, fy, height_m, band, reject):
    """Range of the object that the box shows, checked against its known height.

    A box often holds points of more than one thing: the buoy, a buoy behind it
    when buoys stand in a line, or clutter close to the boat. The median of all
    points can then land on the wrong one, or between two of them. A buoy class
    has a known height, so the right range r gives r * box_h_px / fy close to it.

    Split the sorted ranges where neighbors are more than `gap` apart. Of the
    groups with `min_hits` points whose implied height is inside
    band = (low, high) times `height_m`, take the one whose implied height is
    closest to `height_m` (on a log scale). Clutter close to the boat gives a
    height that is too small, and a buoy behind gives one that is too big.
    If no group fits, return the median (reject=False) or no range
    (reject=True). Without a known height, return the median.
    """
    old = median_mad(zs, min_hits, mad_scale)
    if old[0] is None or not height_m or box_h_px <= 0 or fy <= 0:
        return old
    zs = np.sort(np.asarray(zs, dtype=float))
    best = None
    for g in np.split(zs, np.flatnonzero(np.diff(zs) > gap) + 1):
        if g.shape[0] < min_hits:
            continue
        r = float(np.median(g))
        ratio = r * box_h_px / fy / height_m
        if band[0] <= ratio <= band[1]:
            cost = abs(np.log(ratio))
            if best is None or cost < best[0]:
                best = (cost, r, int(g.shape[0]))
    if best is not None:
        return best[1], best[2]
    return (None, old[1]) if reject else old


def boat_to_boat(fwd, right, pose_from, pose_to):
    """Object (x forward, y right) seen from the boat at pose_from, expressed
    from the boat at pose_to. Same NED convention as local_to_global."""
    xf, yf, tf = pose_from
    xt, yt, tt = pose_to
    dx = xf - xt + fwd * np.cos(tf) - right * np.sin(tf)
    dy = yf - yt + fwd * np.sin(tf) + right * np.cos(tf)
    return dx * np.cos(tt) + dy * np.sin(tt), -dx * np.sin(tt) + dy * np.cos(tt)


def compensate_scan(xyz, pose_scan, pose_ref):
    """Move a LiDAR scan taken at pose_scan into the LiDAR frame at pose_ref.

    Poses are (x north, y east, theta NED yaw) like /usv/state/pose. Points are
    (x forward, y left, z up). pose_scan may hold one array per point (each
    point at its own firing time: sweep de-skew). A static buoy then has the same coordinates in
    every buffered scan, so merging scans while the boat moves does not stretch
    the range. shortcut: assumes the LiDAR axes match the boat and ignores the
    LiDAR-to-INS lever arm (a few cm in a turn); add it if turns show a bias.
    """
    fwd, right = boat_to_boat(xyz[:, 0], -xyz[:, 1], pose_scan, pose_ref)
    out = xyz.copy()
    out[:, 0] = fwd
    out[:, 1] = -right
    return out


class LidarBboxRangeNode(Node):
    def __init__(self):
        super().__init__("lidar_bbox_range_node")
        self.declare_parameter("config_file", "fusion.yaml")
        cfg = load_fusion_config(str(self.get_parameter("config_file").value))

        lidar_cfg = cfg.get("lidar", {})
        cam_cfg = cfg.get("camera", {})
        topics = cfg.get("topics", {})
        bbox_cfg = cfg.get("bbox", {})
        boat_cfg = cfg.get("boat", {})
        self.T_lidar_to_cam = np.array(cfg["extrinsic_matrix"], dtype=np.float64)

        self.lidar_topic = self.declare_parameter(
            "lidar_topic", lidar_cfg.get("lidar_topic", "/velodyne_points")).value
        self.camera_info_topic = self.declare_parameter(
            "camera_info_topic",
            cam_cfg.get("camera_info_topic", "/bebblebrox/video/camera_info")).value
        self.image_topic = self.declare_parameter(
            "image_topic", cam_cfg.get("image_topic", "/bebblebrox/video")).value
        self.yolo_sub_topic = self.declare_parameter(
            "yolo_sub_topic", topics.get("yolo_sub_topic", "/yolo/detections")).value
        self.shapes_sub_topic = self.declare_parameter(
            "shapes_sub_topic", topics.get("shapes_sub_topic", "/shapes/detections")).value
        self.objects_yolo_topic = self.declare_parameter(
            "objects_yolo_topic",
            topics.get("objects_yolo_topic", "/bebblebrox/objects/yolo")).value
        self.objects_shapes_topic = self.declare_parameter(
            "objects_shapes_topic",
            topics.get("objects_shapes_topic", "/bebblebrox/objects/shapes")).value
        self.debug_topic = self.declare_parameter(
            "debug_topic", cam_cfg.get("debug_topic", "/bebblebrox/debug/frustum")).value

        self.min_range = float(self.declare_parameter(
            "min_range", float(lidar_cfg.get("min_range", 0.5))).value)
        self.max_range = float(self.declare_parameter(
            "max_range", float(lidar_cfg.get("max_range", 60.0))).value)
        self.min_hits = int(self.declare_parameter(
            "min_hits", int(lidar_cfg.get("min_hits", 3))).value)
        self.cloud_timeout = float(self.declare_parameter(
            "cloud_timeout", float(lidar_cfg.get("cloud_timeout", 1.0))).value)
        self.accum_scans = int(self.declare_parameter(
            "accumulation_scans", int(lidar_cfg.get("accumulation_scans", 3))).value)
        self.erosion = float(self.declare_parameter(
            "erosion_ratio", float(bbox_cfg.get("erosion_ratio", 0.10))).value)
        self.pad_to = int(self.declare_parameter(
            "pad_to", int(bbox_cfg.get("pad_to", 10))).value)
        self.mad_scale = float(self.declare_parameter(
            "mad_scale", float(bbox_cfg.get("mad_scale", 2.0))).value)
        # Range check with the known object height (see height_gated_range).
        # object_height_m: visible height above the water per "type" or "type/color".
        # Empty: the old median for every box.
        self.object_height = {str(k): float(v) for k, v in
                              (bbox_cfg.get("object_height_m") or {}).items()}
        band = bbox_cfg.get("height_band", [0.6, 1.6])
        self.height_band = (float(band[0]), float(band[1]))
        self.cluster_gap = float(bbox_cfg.get("cluster_gap", 1.0))
        self.height_reject = bool(bbox_cfg.get("height_reject", False))
        self.use_camera_info = bool(self.declare_parameter(
            "use_camera_info", bool(cam_cfg.get("use_camera_info", True))).value)
        self.enable_debug = bool(self.declare_parameter("enable_debug", True).value)
        # Output is relative to the boat reference point (the INS), not to the camera:
        # camera position on the boat [x forward, y right] in m, and the distance from
        # the LiDAR hit (front face) to the buoy center. Both 0 = old behavior.
        cam_pos = self.declare_parameter(
            "camera_position", [float(v) for v in boat_cfg.get("camera_position", [0.0, 0.0])]).value
        self.cam_x, self.cam_y = float(cam_pos[0]), float(cam_pos[1])
        self.surface_to_center = float(self.declare_parameter(
            "surface_to_center_m", float(boat_cfg.get("surface_to_center_m", 0.0))).value)

        k = np.array(cam_cfg.get("camera_matrix",
                                 [700.0, 0.0, 640.0, 0.0, 700.0, 360.0, 0.0, 0.0, 1.0]),
                      dtype=np.float64).reshape(3, 3)
        d = np.array(cam_cfg.get("dist_coeffs", [0.0, 0.0, 0.0, 0.0, 0.0]),
                      dtype=np.float64)
        self.yaml_K, self.yaml_D = k, d
        self.K, self.D = k.copy(), d.copy()
        self.img_w = int(cam_cfg.get("image_width", 1280))
        self.img_h = int(cam_cfg.get("image_height", 720))
        self.got_camera_info = False

        # (xyz, per-point time or None, capture end time [s, node clock])
        self.cloud_buf: deque = deque(maxlen=max(1, self.accum_scans))
        # Boat pose history: every buffered scan (and every point, with the
        # VLP-16 time field) is moved to the boat pose at image capture. Without
        # poses the scans are merged as they are (old behavior).
        self.pose_topic = self.declare_parameter("pose_topic", "/usv/state/pose").value
        self.poses = PoseHistory()
        timing_cfg = cfg.get("timing", {})
        # Scan capture time: the cloud stamp when it is on this node's clock
        # (VLP-16 driver on the same computer), else arrival - lidar_latency_s.
        self.lidar_latency = float(self.declare_parameter(
            "lidar_latency_s", float(timing_cfg.get("lidar_latency_s", 0.0))).value)
        # Image capture to box arrival here (camera USB + YOLO). The YOLO node
        # stamps its output time, so the image time is arrival - this.
        self.det_latency = float(self.declare_parameter(
            "detection_latency_s", float(timing_cfg.get("detection_latency_s", 0.0))).value)
        self.deskew = bool(self.declare_parameter(
            "deskew", bool(timing_cfg.get("deskew", True))).value)
        self.cloud_time = None
        self._logged_first_cloud = False
        self.latest_image = None

        qos = QoSPresetProfiles.SYSTEM_DEFAULT.value
        # NOTE: lidar/image use explicit KeepLast(10): SYSTEM_DEFAULT did not
        # match the ros_gz_bridge publisher QoS in testing (cloud never cached).
        sensor_qos = QoSProfile(depth=10, history=QoSHistoryPolicy.KEEP_LAST)
        self.create_subscription(PointCloud2, self.lidar_topic,
                                 self._on_cloud, sensor_qos)
        self.create_subscription(Pose2D, self.pose_topic, self._on_pose, 10)
        self.create_subscription(CameraInfo, self.camera_info_topic,
                                 self._on_camera_info, sensor_qos)
        if self.enable_debug:
            self.create_subscription(Image, self.image_topic,
                                     self._on_image, sensor_qos)
        self.create_subscription(ZbboxArray, self.yolo_sub_topic,
                                 lambda m: self._on_dets(m, "yolo"), qos)
        self.create_subscription(ZbboxArray, self.shapes_sub_topic,
                                 lambda m: self._on_dets(m, "shapes"), qos)

        self.yolo_pub = self.create_publisher(ObjectList, self.objects_yolo_topic, 10)
        self.shapes_pub = self.create_publisher(ObjectList, self.objects_shapes_topic, 10)
        self.debug_pub = self.create_publisher(Image, self.debug_topic, 1)

        self.get_logger().info(
            f"lidar_bbox_range: lidar={self.lidar_topic} caminfo={self.camera_info_topic} "
            f"yolo {self.yolo_sub_topic}->{self.objects_yolo_topic}, "
            f"shapes {self.shapes_sub_topic}->{self.objects_shapes_topic}")

    # --- subscribers ---
    def _on_cloud(self, msg: PointCloud2):
        xyz, t_rel = pointcloud2_to_xyz_time(msg)
        if xyz.shape[0] == 0:
            return
        # Freshness uses the arrival time (a bag or a sim clock gives stamps
        # far from this node's clock). The capture time for motion
        # compensation uses the stamp when it is on this clock.
        now = self.get_clock().now()
        now_s = now.nanoseconds * 1e-9
        stamp_s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        t_end = stamp_s if abs(now_s - stamp_s) < 1.0 else now_s - self.lidar_latency
        self.cloud_buf.append((xyz, t_rel if self.deskew else None, t_end))
        self.cloud_time = now.to_msg()
        if not self._logged_first_cloud:
            self._logged_first_cloud = True
            self.get_logger().info(
                f"first lidar cloud cached: {xyz.shape[0]} pts "
                f"(buffered scans: {len(self.cloud_buf)})")

    def _on_pose(self, msg: Pose2D):
        self.poses.add(self.get_clock().now().nanoseconds * 1e-9, msg.x, msg.y, msg.theta)

    def _on_camera_info(self, msg: CameraInfo):
        if self.use_camera_info:
            self.K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
            self.D = np.array(msg.d, dtype=np.float64) if len(msg.d) else np.zeros(5)
            self.img_w, self.img_h = int(msg.width), int(msg.height)
            self.got_camera_info = True

    def _on_image(self, msg: Image):
        # plain NumPy instead of cv_bridge: Humble cv_bridge segfaults with NumPy 2
        if msg.encoding not in ("rgb8", "bgr8"):
            return
        img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step // 3, 3)[:, :msg.width]
        self.latest_image = img[..., ::-1].copy() if msg.encoding == "rgb8" else img.copy()

    # --- core ---
    def _project_cached(self, ref):
        """Transform + project buffered clouds into the camera at boat pose ref
        (None: merge the scans as they are). Returns (uv (M,2), z_cam (M,))."""
        if not self.cloud_buf:
            return None, None
        scans = []
        for xyz, t_rel, t_end in self.cloud_buf:
            if ref is None:
                scans.append(xyz)
                continue
            t = t_end if t_rel is None else t_end + t_rel.astype(np.float64)
            # Clamp, never drop: if the LiDAR clock is off from this computer,
            # the scan is still used (less compensated) instead of lost.
            pose = self.poses.at(t, clamp=True)
            if pose is None:
                scans.append(xyz)
            else:
                scans.append(compensate_scan(xyz.astype(np.float64), pose, ref))
        if not scans:
            return None, None
        xyz_lidar = np.concatenate(scans, axis=0).astype(np.float64)
        n = xyz_lidar.shape[0]
        homo = np.hstack([xyz_lidar, np.ones((n, 1))])
        xyz_cam = (homo @ self.T_lidar_to_cam.T)[:, :3]
        front = xyz_cam[:, 2] > 0.05
        xyz_cam = xyz_cam[front]
        if xyz_cam.shape[0] == 0:
            return None, None
        in_range = (xyz_cam[:, 2] >= self.min_range) & (xyz_cam[:, 2] <= self.max_range)
        xyz_cam = xyz_cam[in_range]
        if xyz_cam.shape[0] == 0:
            return None, None
        rvec = np.zeros((3, 1), dtype=np.float64)
        tvec = np.zeros((3, 1), dtype=np.float64)
        uv, _ = cv2.projectPoints(xyz_cam.reshape(-1, 1, 3), rvec, tvec, self.K, self.D)
        return uv.reshape(-1, 2), xyz_cam[:, 2]

    @staticmethod
    def _erode(x0, y0, x1, y1, ratio):
        w, h = x1 - x0, y1 - y0
        dx, dy = w * ratio / 2.0, h * ratio / 2.0
        return x0 + dx, y0 + dy, x1 - dx, y1 - dy

    def _height_for(self, otype, color):
        return self.object_height.get(f"{otype}/{color}", self.object_height.get(otype))

    def _range_for_bbox(self, uv, z_cam, x0, y0, x1, y1, height_m=None):
        x0e, y0e, x1e, y1e = self._erode(x0, y0, x1, y1, self.erosion)
        if x1e <= x0e or y1e <= y0e:
            return None, 0
        inside = (uv[:, 0] >= x0e) & (uv[:, 0] <= x1e) & (uv[:, 1] >= y0e) & (uv[:, 1] <= y1e)
        return height_gated_range(
            z_cam[inside], self.min_hits, self.mad_scale, self.cluster_gap,
            y1 - y0, float(self.K[1, 1]), height_m, self.height_band, self.height_reject)

    def _ignores_for(self, msg: ZbboxArray) -> ObjectList:
        """Per-box ignore entries preserving uuids (used when ranging
        is impossible: no/stale cloud, projection failure)."""
        dets = ObjectList()
        for box in msg.boxes:
            obj = Object()
            obj.color = -1
            obj.type = "ignore"
            obj.uuid = box.uuid
            obj.x, obj.y, obj.v_x, obj.v_y = 0.0, 0.0, 0.0, 0.0
            dets.obj_list.append(obj)
        return dets

    def _on_dets(self, msg: ZbboxArray, kind: str):
        mapper = map_yolo_label if kind == "yolo" else map_shapes_label
        pub = self.yolo_pub if kind == "yolo" else self.shapes_pub

        if self.cloud_time is None:
            self.get_logger().debug(f"[{kind}] no lidar cloud yet")
            self._publish_padded(pub, self._ignores_for(msg))
            return
        now = self.get_clock().now()
        age = (now - rclpy.time.Time.from_msg(self.cloud_time)).nanoseconds * 1e-9
        if age > self.cloud_timeout:
            self.get_logger().debug(f"[{kind}] stale cloud ({age:.2f}s)")
            self._publish_padded(pub, self._ignores_for(msg))
            return

        # Range in the boat frame at image capture (the box shows that moment),
        # then express the object from the boat now: global_obstacle_register
        # places it with the current pose.
        now_s = now.nanoseconds * 1e-9
        ref = self.poses.at(now_s - self.det_latency)
        cur = self.poses.at(now_s)
        if ref is None or cur is None:
            ref = cur = None
        else:
            ref, cur = tuple(map(float, ref)), tuple(map(float, cur))
        proj = self._project_cached(ref)
        if proj[0] is None:
            self.get_logger().debug(f"[{kind}] projection empty (no front points)")
            self._publish_padded(pub, self._ignores_for(msg))
            return
        uv, z_cam = proj
        dets = ObjectList()
        fx, cx = float(self.K[0, 0]), float(self.K[0, 2])
        dbg_hits = []

        for box in msg.boxes:
            color, otype = mapper(int(box.label))
            obj = Object()
            obj.color = int(color)
            obj.type = otype
            obj.uuid = box.uuid
            obj.confidence = float(box.prob)
            obj.v_x, obj.v_y = 0.0, 0.0
            z_med, nhits = self._range_for_bbox(
                uv, z_cam, box.x0, box.y0, box.x1, box.y1, self._height_for(otype, color))
            dbg_hits.append((nhits, z_med, otype))
            self.get_logger().debug(
                f"[{kind}] box {box.x0},{box.y0},{box.x1},{box.y1} "
                f"uuid={box.uuid} hits={nhits} nproj={len(z_cam)}")
            if z_med is None:
                obj.x, obj.y = 0.0, 0.0
                obj.type = "ignore"
                obj.color = -1
            else:
                u_c = (box.x0 + box.x1) / 2.0
                z_c = z_med + self.surface_to_center   # front face -> center, along the ray
                fwd = z_c + self.cam_x                                 # forward
                right = (u_c - cx) * z_c / fx + self.cam_y             # right
                if ref is not None:
                    fwd, right = boat_to_boat(fwd, right, ref, cur)
                obj.x, obj.y = float(fwd), float(right)
                if not (np.isfinite(obj.x) and np.isfinite(obj.y)):
                    obj.x, obj.y = 0.0, 0.0
                    obj.type = "ignore"
                    obj.color = -1
            dets.obj_list.append(obj)

        self._publish_padded(pub, dets)
        if self.enable_debug:
            self._publish_debug(msg, dbg_hits, uv, z_cam)

    def _publish_padded(self, pub, dets: ObjectList):
        while len(dets.obj_list) < self.pad_to:
            pad = Object()
            pad.color = -1
            pad.x, pad.y, pad.v_x, pad.v_y = 0.0, 0.0, 0.0, 0.0
            pad.type = "ignore"
            pad.uuid = ""
            dets.obj_list.append(pad)
        pub.publish(dets)

    def _publish_debug(self, msg: ZbboxArray, hits, uv, z_cam):
        # nobody watching (e.g. the Jetson in a run): skip all the drawing
        if self.latest_image is None or self.debug_pub.get_subscription_count() == 0:
            return
        img = self.latest_image.copy()
        h, w = img.shape[:2]
        # LiDAR points on the image, colored by distance (near red, far blue)
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        z = np.clip(z_cam[ok] / 30.0, 0.0, 1.0)
        colors = cv2.applyColorMap((255 * (1.0 - z)).astype(np.uint8).reshape(-1, 1),
                                   cv2.COLORMAP_JET).reshape(-1, 3)
        u, v = uv[ok, 0].astype(int), uv[ok, 1].astype(int)
        for dy in (-1, 0, 1):  # 3x3 px dots, vectorized: no per-point Python loop
            for dx in (-1, 0, 1):
                img[np.clip(v + dy, 0, h - 1), np.clip(u + dx, 0, w - 1)] = colors
        for box, (nh, z_med, otype) in zip(msg.boxes, hits):
            color = (0, 255, 0) if z_med is not None else (0, 0, 255)
            text = f"{otype} {z_med:.1f} m" if z_med is not None else f"{otype} no LiDAR"
            cv2.rectangle(img, (box.x0, box.y0), (box.x1, box.y1), color, 2)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            y = max(th + 6, box.y0)
            cv2.rectangle(img, (box.x0, y - th - 6), (box.x0 + tw + 6, y), color, -1)
            cv2.putText(img, text, (box.x0 + 3, y - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        out = Image()
        out.header.stamp = self.get_clock().now().to_msg()
        out.height, out.width = h, w
        out.encoding, out.step = "bgr8", w * 3
        out.data = img.tobytes()
        self.debug_pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = LidarBboxRangeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
