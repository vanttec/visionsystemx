#!/usr/bin/env python3
"""Adds real-world sensor problems to the Gazebo camera and LiDAR.

    /sim/camera/image_raw + /sim/camera/camera_info + /imu/data
        -> /bebblebrox/video + /bebblebrox/video/camera_info   (like usb_cam on the C920)
    /sim/lidar/points
        -> /velodyne_points                                      (like the VLP16 driver)

Gazebo already gives pixel noise, LiDAR range noise, wave motion and occlusion.
This node adds what Gazebo does not:

camera: lens distortion, auto-exposure drift, motion blur from the boat
        rotation during the exposure, sun glare over the water, water drops on
        the lens, MJPEG compression, USB latency and dropped frames.
lidar:  the 100 ms VLP-16 sweep (each point is measured from where the boat
        was when it fired, with the driver's per-point "time" field), fewer
        returns with range (dark or wet targets), spray and wave clutter near
        the hull, and a small LiDAR-camera mount misalignment (calibration
        error).

Run it on the Gazebo clock (use_sim_time, sim_vision.launch.py does): the
delays are then in world time at any real-time factor. The cloud keeps the
Gazebo stamp (capture time), like the VLP-16 driver stamps its sweep. /sim/camera/quality tells
sim_bbox_detector how hard each frame is (blur, exposure, glare, lens drops).

Each value is a ROS parameter. config/sim_realism_<profile>.yaml holds the
ideal / real / harsh profiles. The output topics have the same names and
encodings as on the boat, so the vision stack runs unchanged.

No cv_bridge on purpose: Humble cv_bridge segfaults with NumPy 2.
"""

import math
from collections import deque

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSHistoryPolicy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, Image, Imu, PointCloud2, PointField
from std_msgs.msg import Float32MultiArray


def image_to_rgb(msg: Image) -> np.ndarray:
    ch = 4 if msg.encoding in ("rgba8", "bgra8") else 3
    img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step // ch, ch)[:, :msg.width]
    if msg.encoding.startswith("bgr"):
        img = img[..., 2::-1]
    return np.ascontiguousarray(img[..., :3])


def rgb_to_image(img: np.ndarray, header) -> Image:
    out = Image()
    out.header = header
    out.height, out.width = img.shape[:2]
    out.encoding = "rgb8"
    out.step = out.width * 3
    out.data = img.tobytes()
    return out


def cloud_xyz(msg: PointCloud2) -> np.ndarray:
    off = {f.name: f.offset for f in msg.fields}
    n = msg.width * msg.height
    raw = np.frombuffer(msg.data, np.uint8).reshape(n, msg.point_step)
    xyz = np.stack([raw[:, off[k]:off[k] + 4].copy().view(np.float32).ravel() for k in "xyz"], 1)
    return xyz[np.isfinite(xyz).all(1)]


def xyz_cloud(xyz: np.ndarray, header, t_rel=None) -> PointCloud2:
    """x, y, z float32, plus the VLP-16 driver "time" field when t_rel is given."""
    out = PointCloud2()
    out.header = header
    out.height, out.width = 1, xyz.shape[0]
    names = "xyz" if t_rel is None else ("x", "y", "z", "time")
    out.fields = [PointField(name=k, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                  for i, k in enumerate(names)]
    cols = [xyz.astype(np.float32)] + ([] if t_rel is None else [t_rel.astype(np.float32)[:, None]])
    data = np.ascontiguousarray(np.hstack(cols))
    out.point_step, out.row_step = 4 * len(names), 4 * len(names) * xyz.shape[0]
    out.is_dense = True
    out.data = data.tobytes()
    return out


def sweep_skew(xyz, yaw_rate, vel, sweep_s, cut_az):
    """Turn an instant Gazebo scan (boat frame at the end of the sweep) into
    what a spinning VLP-16 measures. The sensor spins clockwise from cut_az, so
    a point at azimuth a fires at t = -sweep_s * (1 - ((cut_az - a) mod 2pi) / 2pi)
    before the end. The boat then had yaw -yaw_rate*|t| and position -vel*|t|
    relative to the end pose, and the point is measured in that frame.
    Returns (skewed xyz, t) with t in [-sweep_s, 0] like the driver."""
    az = np.arctan2(xyz[:, 1], xyz[:, 0])
    t = -sweep_s * (1.0 - np.mod(cut_az - az, 2 * np.pi) / (2 * np.pi))
    ang = -yaw_rate * t                      # rotation of the point seen from the earlier frame
    px = xyz[:, 0] - vel[0] * t
    py = xyz[:, 1] - vel[1] * t
    c, s = np.cos(ang), np.sin(ang)
    out = xyz.copy()
    out[:, 0] = c * px - s * py
    out[:, 1] = s * px + c * py
    return out, t


def rot_zyx(yaw, pitch, roll) -> np.ndarray:
    cy, sy, cp, sp, cr, sr = (math.cos(yaw), math.sin(yaw), math.cos(pitch),
                              math.sin(pitch), math.cos(roll), math.sin(roll))
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


class SimSensorDegrader(Node):
    def __init__(self):
        super().__init__("sim_sensor_degrader")
        p = lambda name, default: self.declare_parameter(name, default).value
        self.in_image = p("in_image_topic", "/sim/camera/image_raw")
        self.in_info = p("in_camera_info_topic", "/sim/camera/camera_info")
        self.in_cloud = p("in_lidar_topic", "/sim/lidar/points")
        self.imu_topic = p("imu_topic", "/imu/data")
        self.camera_frame = p("camera_frame", "camera")
        self.lidar_frame = p("lidar_frame", "velodyne")
        # camera
        self.cam_latency = p("camera_latency_ms", 90.0) / 1000.0
        self.cam_jitter = p("camera_latency_jitter_ms", 15.0) / 1000.0
        self.drop_prob = p("frame_drop_prob", 0.02)
        self.exposure_s = p("exposure_time_s", 0.008)
        self.gain_std = p("exposure_gain_std", 0.10)          # log-gain steady-state std
        self.gain_tau = p("exposure_gain_tau_s", 4.0)
        self.glare_max = p("glare_max", 0.10)                # veiling glare, 0..1 toward white
        self.sparkles = p("sun_sparkles_per_frame", 15)
        self.drops = p("lens_drops", 0)
        self.jpeg_q = p("jpeg_quality", 80)                  # 0 = no compression
        # lidar
        self.lidar_dropout = p("lidar_dropout_base", 0.02)
        self.lidar_falloff = p("lidar_dropout_falloff_m", 80.0)
        self.clutter_prob = p("lidar_clutter_prob", 0.0)
        self.clutter_pts = p("lidar_clutter_points", 0)
        self.mount_deg = list(p("lidar_mount_error_deg", [0.2, 0.2, 0.0]))  # yaw, pitch, roll
        self.sweep_s = p("lidar_sweep_s", 0.1)               # 600 rpm; 0 = instant scan
        self.cut_az = math.radians(p("lidar_cut_azimuth_deg", -7.0))  # first firing (real bag)
        self.odom_topic = p("odom_topic", "/gz/odometry")
        # lens: plumb_bob k1, k2, p1, p2, k3 (real C920 calibration in the profiles)
        self.dist = np.array(list(p("distortion", [0.0, 0.0, 0.0, 0.0, 0.0])), np.float64)
        self.R_mount = rot_zyx(*[math.radians(v) for v in self.mount_deg])

        self.rng = np.random.default_rng(int(p("seed", 0)) or None)
        self.log_gain = 0.0
        self.glare = 0.0
        self.last_frame_t = None
        self.ang_vel = np.zeros(3)
        self.fx = 931.88
        self.info = None
        self.queue = deque()           # (release_time_s, image_msg)
        self.drop_mask = None
        self.drop_circles = []         # (x, y, r) px, for sim_bbox_detector
        self.remap = None
        self.body_vel = np.zeros(2)    # forward, left [m/s]

        qos = QoSProfile(depth=5, history=QoSHistoryPolicy.KEEP_LAST)
        self.create_subscription(Image, self.in_image, self.on_image, qos)
        self.create_subscription(CameraInfo, self.in_info, self.on_info, qos)
        self.create_subscription(PointCloud2, self.in_cloud, self.on_cloud, qos)
        self.create_subscription(Imu, self.imu_topic, self.on_imu, 20)
        self.create_subscription(Odometry, self.odom_topic, self.on_odom, 20)
        self.quality_pub = self.create_publisher(
            Float32MultiArray, p("quality_topic", "/sim/camera/quality"), 5)
        self.img_pub = self.create_publisher(Image, p("out_image_topic", "/bebblebrox/video"), 5)
        self.info_pub = self.create_publisher(
            CameraInfo, p("out_camera_info_topic", "/bebblebrox/video/camera_info"), 5)
        self.cloud_pub = self.create_publisher(PointCloud2, p("out_lidar_topic", "/velodyne_points"), 5)
        self.create_timer(0.005, self.release)
        self.get_logger().info(
            f"sim_sensor_degrader: latency {self.cam_latency*1e3:.0f} ms, drops {self.drop_prob:.2f}, "
            f"jpeg {self.jpeg_q}, blur exposure {self.exposure_s*1e3:.0f} ms, "
            f"lidar dropout {self.lidar_dropout:.2f}, mount error {self.mount_deg} deg")

    def now_s(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_imu(self, msg: Imu):
        self.ang_vel = np.array([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z])

    def on_odom(self, msg: Odometry):
        # Gazebo OdometryPublisher: twist in the body frame (FLU)
        self.body_vel = np.array([msg.twist.twist.linear.x, msg.twist.twist.linear.y])

    def on_info(self, msg: CameraInfo):
        if np.any(self.dist):
            msg.distortion_model = "plumb_bob"
            msg.d = [float(v) for v in self.dist]
        self.info = msg
        self.fx = msg.k[0] or self.fx

    def distort(self, img):
        """Render is an ideal pinhole: resample it through the lens model, so a
        pixel (u, v) of the output shows what the real lens puts there."""
        if not np.any(self.dist) or self.info is None:
            return img
        h, w = img.shape[:2]
        if self.remap is None or self.remap[0].shape != (h, w):
            K = np.array(self.info.k, np.float64).reshape(3, 3)
            uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
            pts = np.stack([uu.ravel(), vv.ravel()], 1).reshape(-1, 1, 2)
            und = cv2.undistortPoints(pts, K, self.dist, P=K).reshape(h, w, 2).astype(np.float32)
            self.remap = (und[..., 0], und[..., 1])
        return cv2.remap(img, self.remap[0], self.remap[1], cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)

    # --- camera ---
    def on_image(self, msg: Image):
        if self.rng.random() < self.drop_prob:
            return
        t = self.now_s()
        dt = 0.033 if self.last_frame_t is None else min(t - self.last_frame_t, 1.0)
        self.last_frame_t = t
        img = self.distort(image_to_rgb(msg)).astype(np.float32)

        # auto-exposure drift: Gauss-Markov on log gain
        a = math.exp(-dt / self.gain_tau) if self.gain_tau > 0 else 0.0
        self.log_gain = a * self.log_gain + math.sqrt(1 - a * a) * self.gain_std * self.rng.standard_normal()
        img *= math.exp(self.log_gain)

        # motion blur: image shift during the exposure from the body rates (FLU)
        # yaw (z) moves the image sideways, pitch (y) moves it up and down
        dx = self.ang_vel[2] * self.exposure_s * self.fx
        dy = self.ang_vel[1] * self.exposure_s * self.fx
        length = int(round(math.hypot(dx, dy)))
        blur_px = math.hypot(dx, dy)
        if length >= 2:
            k = np.zeros((length + 1, length + 1), np.float32)
            c = length / 2.0
            ux, uy = dx / math.hypot(dx, dy), dy / math.hypot(dx, dy)
            cv2.line(k, (int(round(c - ux * c)), int(round(c - uy * c))),
                     (int(round(c + ux * c)), int(round(c + uy * c))), 1.0, 1)
            img = cv2.filter2D(img, -1, k / k.sum())

        h, w = img.shape[:2]
        horizon = int(h * 0.45)
        # sun glitter on the water: short bright specks below the horizon
        n = self.rng.poisson(self.sparkles) if self.sparkles > 0 else 0
        if n:
            ys = self.rng.integers(horizon, h, n)
            xs = self.rng.integers(0, w, n)
            for x, y, r in zip(xs, ys, self.rng.integers(1, 4, n)):
                cv2.circle(img, (int(x), int(y)), int(r), (255, 255, 240), -1)
        # veiling glare: slow random lift toward white, lowers contrast
        if self.glare_max > 0:
            self.glare = float(np.clip(self.glare + 0.02 * self.rng.standard_normal(), 0, self.glare_max))
            img = img * (1 - self.glare) + 255 * self.glare

        # water drops on the lens: fixed blurred discs for the whole run
        if self.drops > 0:
            if self.drop_mask is None:
                m = np.zeros((h, w), np.float32)
                for _ in range(int(self.drops)):
                    c = (int(self.rng.integers(0, w)), int(self.rng.integers(0, h)), int(self.rng.integers(15, 60)))
                    cv2.circle(m, c[:2], c[2], 1.0, -1)
                    self.drop_circles.append(c)
                self.drop_mask = cv2.GaussianBlur(m, (31, 31), 0)[..., None]
            img = img * (1 - self.drop_mask) + cv2.GaussianBlur(img, (0, 0), 9) * self.drop_mask

        q = Float32MultiArray()
        q.data = [float(t), float(blur_px), float(self.log_gain), float(self.glare),
                  float(len(self.drop_circles))] + [float(v) for c in self.drop_circles for v in c]
        self.quality_pub.publish(q)

        out = np.clip(img, 0, 255).astype(np.uint8)
        if self.jpeg_q > 0:  # the C920 streams MJPEG; usb_cam decodes it (mjpeg2rgb)
            ok, buf = cv2.imencode(".jpg", out[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(self.jpeg_q)])
            if ok:
                out = cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1]
        img_msg = rgb_to_image(np.ascontiguousarray(out), msg.header)
        img_msg.header.frame_id = self.camera_frame
        delay = max(0.0, self.cam_latency + self.cam_jitter * self.rng.standard_normal())
        self.queue.append((t + delay, img_msg))

    def release(self):
        t = self.now_s()
        while self.queue and self.queue[0][0] <= t:
            _, img_msg = self.queue.popleft()
            # usb_cam stamps on arrival, so the latency is hidden from the stamp too
            img_msg.header.stamp = self.get_clock().now().to_msg()
            self.img_pub.publish(img_msg)
            if self.info is not None:
                self.info.header = img_msg.header
                self.info_pub.publish(self.info)

    # --- lidar ---
    def on_cloud(self, msg: PointCloud2):
        xyz = cloud_xyz(msg)
        t_rel = None
        if self.sweep_s > 0 and xyz.shape[0]:
            xyz, t_rel = sweep_skew(xyz, self.ang_vel[2], self.body_vel, self.sweep_s, self.cut_az)
        if xyz.shape[0]:
            r = np.linalg.norm(xyz, axis=1)
            p_drop = self.lidar_dropout + (r / self.lidar_falloff) ** 2 if self.lidar_falloff > 0 else self.lidar_dropout
            keep = self.rng.random(r.shape[0]) >= p_drop
            xyz = xyz[keep]
            t_rel = None if t_rel is None else t_rel[keep]
        if self.clutter_pts > 0 and self.rng.random() < self.clutter_prob:
            # spray and wave crests: returns 0.6-3 m away, in front, near the water
            n = int(self.clutter_pts)
            rr = self.rng.uniform(0.6, 3.0, n)
            az = self.rng.uniform(-1.0, 1.0, n)
            z = self.rng.uniform(-0.5, 0.0, n)
            xyz = np.vstack([xyz, np.stack([rr * np.cos(az), rr * np.sin(az), z], 1).astype(np.float32)])
            if t_rel is not None:
                t_rel = np.concatenate([t_rel, self.rng.uniform(-self.sweep_s, 0.0, n)])
        xyz = (xyz @ self.R_mount.T).astype(np.float32)
        out = xyz_cloud(xyz, msg.header, t_rel)
        out.header.frame_id = self.lidar_frame
        # keep the Gazebo stamp: the capture time (end of the simulated sweep)
        self.cloud_pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = SimSensorDegrader()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
