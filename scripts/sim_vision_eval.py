#!/usr/bin/env python3
"""Shows where the vision stack places each detection in the world, next to
the real buoy, in RViz and inside the Gazebo window. Prints map errors.

Inputs
  Gazebo /world/<world>/pose/info  ground-truth poses (gz-transport, the ROS
                                   bridge drops the model names)
  /usv/state/pose                  boat pose the stack believes (NED, Pose2D)
  /bebblebrox/objects/yolo         per-frame ranged detections (x fwd, y right)
  /obj_list_global                 global_obstacle_register map (NED)

Frames
  The stack works in "world": NED relative to the first GPS fix. Gazebo works
  in ENU. This node estimates the offset between them from the boat (Gazebo
  pose minus believed pose, smoothed) and broadcasts TF map -> world, where
  map is the Gazebo world frame. Set RViz to the "map" frame to see everything
  as in Gazebo. The offset follows the boat belief, so a map error is the error
  the planner meets when it steers toward that obstacle.

Outputs
  /sim_vision/markers  MarkerArray: true buoys, raw detections, register
                       estimates with error lines, true and believed boat,
                       camera field of view
  /sim_vision/stats    one-line summary (also logged every report_period_s)
  Gazebo GUI markers   same detections and errors drawn in the 3D scene
                       (GUI only: the simulated camera never sees them)
"""

import math
import os
import re
import sys
import threading
import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Point, Pose2D, TransformStamped
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros import TransformBroadcaster

from usv_interfaces.msg import ObjectList

# Object.color -> RGB
COLORS = {0: (1.0, 0.1, 0.1), 1: (0.1, 0.9, 0.1), 2: (0.2, 0.3, 1.0), 3: (1.0, 0.9, 0.1),
          4: (0.15, 0.15, 0.15), 6: (1.0, 1.0, 1.0)}
NAME_COLOR = {"red": 0, "green": 1, "blue": 2, "yellow": 3, "black": 4, "white": 6}


def name_color(name):
    for k, v in NAME_COLOR.items():
        if k in name:
            return v
    return 6


def quat_yaw(x, y, z, w):
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw)


def quat_rotate(q, v):
    w, x, y, z = quat_mul(quat_mul(q, (0.0, *v)), (q[0], -q[1], -q[2], -q[3]))
    return (x, y, z)


class SimVisionEval(Node):
    def __init__(self):
        super().__init__("sim_vision_eval")
        p = lambda name, default: self.declare_parameter(name, default).value
        self.world = p("gz_world", "waves")
        self.boat = p("boat_model", "vtec_s4")
        self.gt_regex = re.compile(p("gt_name_regex", r"(red|green|yellow|black|blue|gate|buoy|marker|obstacle)"))
        self.match_radius = p("match_radius_m", 1.5)
        self.hfov = p("camera_hfov_rad", 1.2036)
        self.view_range = p("view_range_m", 35.0)
        self.report_period = p("report_period_s", 5.0)
        self.use_gz_markers = p("gazebo_markers", True)

        self.lock = threading.Lock()
        self.gt = {}                # name -> (x, y, z) Gazebo ENU
        self.boat_gt = None         # (x, y, yaw_enu)
        self.boat_gt_t = None       # Gazebo sim time [s] of the last pose of the boat
        self.pose = None            # Pose2D, NED
        self.offset = None          # Gazebo position of the NED origin (x, y), smoothed
        self.offset0 = None
        self.register = []          # Object list in NED
        self.recent_dets = []       # (t, x_ned, y_ned, color)
        self.seen = set()           # GT names that were once in the camera view
        self.det_id = 0
        # whole-run statistics: the register forgets what it has not seen for
        # tracking_lifetime, so the current map alone hides earlier errors
        self.ever_mapped = set()
        self.run_errs = []
        self.det_errs = []          # per ranged detection: (fwd err, right err, |yaw rate| deg/s)
        self.yaw_rate = 0.0         # believed pose, deg/s, smoothed
        self.last_pose_t = None
        self.false_uuids = set()
        self.max_dup = 0

        self.marker_pub = self.create_publisher(MarkerArray, "/sim_vision/markers", 10)
        self.stats_pub = self.create_publisher(String, "/sim_vision/stats", 10)
        self.tf = TransformBroadcaster(self)
        self.create_subscription(Pose2D, "/usv/state/pose", self.on_pose, 10)
        self.create_subscription(ObjectList, p("detections_topic", "/bebblebrox/objects/yolo"), self.on_dets, 10)
        self.create_subscription(ObjectList, "/obj_list_global", self.on_register, 10)

        self.gz = None
        # Gazebo model tree from /world/<w>/scene/info: nested models (buoys inside
        # a challenge model) get poses relative to their parent in pose/info
        self.tree = None              # (parent id by model id, name by id, scene pose by id)
        self.tree_retry = 0.0
        self.gz_fail_until = 0.0
        self.gz_busy = threading.Event()
        self.gz_markers_ok = False   # one Gazebo marker request in flight at a time
        # scripts/gz.py is installed next to this file and would shadow the gz package
        here = os.path.dirname(os.path.realpath(__file__))
        sys.path[:] = [d for d in sys.path if os.path.realpath(d or ".") != here]
        try:
            from gz.transport13 import Node as GzNode
            from gz.msgs10.pose_v_pb2 import Pose_V
            self.gz = GzNode()
            topic = f"/world/{self.world}/pose/info"
            if not self.gz.subscribe(Pose_V, topic, self.on_gz_poses):
                self.get_logger().error(f"cannot subscribe to Gazebo {topic}")
        except ImportError as e:
            self.get_logger().error(f"gz-transport Python bindings missing ({e}): no ground truth")

        self.create_timer(0.1, self.publish_tf_locked)
        self.create_timer(0.5, self.on_timer)
        self.create_timer(self.report_period, self.report)
        self.get_logger().info(
            f"sim_vision_eval: Gazebo world '{self.world}', boat '{self.boat}', "
            f"GZ_PARTITION={os.environ.get('GZ_PARTITION', '(unset)')}")

    # --- inputs ---
    def load_tree(self):
        """Read the model tree once (thread). Retried from on_timer until it works."""
        try:
            from gz.msgs10.empty_pb2 import Empty
            from gz.msgs10.scene_pb2 import Scene
            ok, sc = self.gz.request(f"/world/{self.world}/scene/info", Empty(), Empty, Scene, 3000)
            if not ok:
                return
            parent, names, poses = {}, {}, {}

            def walk(m, par):
                names[m.id] = m.name
                poses[m.id] = m.pose
                if par is not None:
                    parent[m.id] = par
                for c in m.model:
                    walk(c, m.id)
            for m in sc.model:
                walk(m, None)
            # buoys: matching names, minus a matching model that holds buoys (the challenge)
            holders = {parent[c] for c in parent if self.gt_regex.search(names[c])}
            self.gt_ids = {i for i, n in names.items() if self.gt_regex.search(n) and i not in holders}
            self.tree = (parent, names, poses)
            self.get_logger().info(f"Gazebo model tree: {len(names)} models, {len(parent)} nested")
        finally:
            self.tree_retry = time.time() + 10.0

    def on_gz_poses(self, msg):
        gt = {}
        boat = None
        if self.tree is None:
            # no tree yet: top-level models only (pose/info gives them in the world frame)
            for ps in msg.pose:
                if ps.name == self.boat:
                    o = ps.orientation
                    boat = (ps.position.x, ps.position.y, quat_yaw(o.x, o.y, o.z, o.w))
                elif self.gt_regex.search(ps.name):
                    gt[ps.name] = (ps.position.x, ps.position.y, ps.position.z)
        else:
            parent, names, scene_poses = self.tree
            local = {ps.id: ps for ps in msg.pose}
            cache = {}

            def world(i):
                # pose of model i in the world: parent world pose composed with its local pose
                if i in cache:
                    return cache[i]
                ps = local.get(i, scene_poses.get(i))   # static children: pose from the scene
                p = (ps.position.x, ps.position.y, ps.position.z)
                q = (ps.orientation.w, ps.orientation.x, ps.orientation.y, ps.orientation.z)
                if i in parent:
                    pp, pq = world(parent[i])
                    r = quat_rotate(pq, p)
                    p = (pp[0] + r[0], pp[1] + r[1], pp[2] + r[2])
                    q = quat_mul(pq, q)
                cache[i] = (p, q)
                return cache[i]
            for i, name in names.items():
                if name == self.boat:
                    p, q = world(i)
                    boat = (p[0], p[1], quat_yaw(q[1], q[2], q[3], q[0]))
                elif i in self.gt_ids:
                    gt[name] = world(i)[0]
        with self.lock:
            self.gt = gt
            if boat:
                self.boat_gt = boat
                st = msg.header.stamp
                self.boat_gt_t = st.sec + st.nsec * 1e-9 if msg.HasField("header") else None

    def on_pose(self, msg: Pose2D):
        with self.lock:
            t = self.get_clock().now().nanoseconds * 1e-9   # sim time with use_sim_time
            if self.pose is not None and self.last_pose_t is not None and t - self.last_pose_t > 1e-3:
                d = math.atan2(math.sin(msg.theta - self.pose.theta), math.cos(msg.theta - self.pose.theta))
                self.yaw_rate += 0.2 * (math.degrees(d) / (t - self.last_pose_t) - self.yaw_rate)
            self.last_pose_t = t
            self.pose = msg
            if self.boat_gt is None:
                return
            # A blocking Gazebo service call (GUI markers, model tree) can hold the
            # Gazebo pose callback for a second, and the held poses then arrive
            # all at once. The true pose is then older than the believed pose, and
            # true minus believed jumps by the boat speed times the delay. The INS
            # error itself changes slowly, so skip the sample. Compare the Gazebo
            # stamp with the sim clock: the arrival time is not enough.
            now_sim = self.get_clock().now().nanoseconds * 1e-9
            if self.boat_gt_t is None or abs(now_sim - self.boat_gt_t) > 0.25:
                return
            # NED (x north, y east) -> ENU (x east, y north)
            sample = (self.boat_gt[0] - msg.y, self.boat_gt[1] - msg.x)
            if self.offset is None:
                self.offset = sample
                self.offset0 = sample
            else:
                a = 0.2
                self.offset = (self.offset[0] + a * (sample[0] - self.offset[0]),
                               self.offset[1] + a * (sample[1] - self.offset[1]))

    def on_dets(self, msg: ObjectList):
        with self.lock:
            if self.pose is None:
                return
            c, s = math.cos(self.pose.theta), math.sin(self.pose.theta)
            now = time.time()
            for o in msg.obj_list:
                if o.color < 0 or o.type == "ignore":
                    continue
                # same transform as global_obstacle_register local_to_global
                x = self.pose.x + o.x * c - o.y * s
                y = self.pose.y + o.x * s + o.y * c
                self.recent_dets.append((now, x, y, o.color))
                # error of this detection against the nearest true buoy, in the boat frame
                if self.offset is not None and self.gt:
                    gx, gy = min((self.gz_to_ned(v[0], v[1]) for v in self.gt.values()),
                                 key=lambda g: math.hypot(g[0] - x, g[1] - y))
                    ex, ey = x - gx, y - gy
                    if math.hypot(ex, ey) <= self.match_radius:
                        self.det_errs.append((ex * c + ey * s, -ex * s + ey * c, abs(self.yaw_rate)))
            self.recent_dets = [d for d in self.recent_dets if now - d[0] < 2.0]

    def on_register(self, msg: ObjectList):
        with self.lock:
            self.register = [o for o in msg.obj_list if o.color >= 0 and o.type != "ignore"]

    # --- frames ---
    def ned_to_gz(self, x, y):
        return self.offset[0] + y, self.offset[1] + x

    def gz_to_ned(self, x, y):
        return y - self.offset[1], x - self.offset[0]

    # --- matching ---
    def match(self):
        """Register obstacle -> (gt name, error) or (None, None)."""
        out = []
        gt_ned = {n: self.gz_to_ned(v[0], v[1]) for n, v in self.gt.items()}
        for o in self.register:
            best, best_d = None, float("inf")
            for n, (x, y) in gt_ned.items():
                d = math.hypot(o.x - x, o.y - y)
                if d < best_d:
                    best, best_d = n, d
            out.append((o, best, best_d) if best_d <= self.match_radius else (o, None, best_d))
        return out, gt_ned

    def update_seen(self):
        bx, by, yaw = self.boat_gt
        for n, (x, y, _) in self.gt.items():
            dx, dy = x - bx, y - by
            r = math.hypot(dx, dy)
            ang = math.atan2(dy, dx) - yaw
            ang = math.atan2(math.sin(ang), math.cos(ang))
            if r <= self.view_range and abs(ang) <= self.hfov / 2:
                self.seen.add(n)

    # --- outputs ---
    def on_timer(self):
        with self.lock:
            if self.offset is None or self.boat_gt is None:
                return
            self.update_seen()
            if self.tree is None and self.gz is not None and time.time() > self.tree_retry:
                self.tree_retry = time.time() + 60.0   # load_tree sets 10 s when it ends
                threading.Thread(target=self.load_tree, daemon=True).start()
            matches, gt_ned = self.match()
            matched = [n for _, n, _ in matches if n]
            self.ever_mapped.update(matched)
            self.seen.update(matched)   # mapped beyond view_range or hfov still counts as seen
            self.run_errs.extend(d for _, n, d in matches if n)
            del self.run_errs[:-50000]
            self.false_uuids.update(o.uuid for o, n, _ in matches if n is None)
            self.max_dup = max(self.max_dup, len(matched) - len(set(matched)))
            self.publish_rviz(matches)
            if self.use_gz_markers and self.gz is not None:
                self.publish_gz(matches)

    def publish_tf_locked(self):
        with self.lock:
            if self.offset is not None:
                self.publish_tf()

    def publish_tf(self):
        # map (Gazebo ENU) -> world (stack NED): translation = NED origin, rotation swaps axes
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = "map"
        t.child_frame_id = "world"
        t.transform.translation.x, t.transform.translation.y = self.offset
        t.transform.rotation.x = t.transform.rotation.y = math.sqrt(0.5)
        t.transform.rotation.z = t.transform.rotation.w = 0.0
        tfs = [t]
        if self.pose is not None:
            # world (NED) -> base_link (FRD) from the believed pose, to draw the LiDAR cloud
            b = TransformStamped()
            b.header.stamp = t.header.stamp     # not b.header = t.header: that shares one object
            b.header.frame_id, b.child_frame_id = "world", "base_link"
            b.transform.translation.x, b.transform.translation.y = self.pose.x, self.pose.y
            b.transform.rotation.z = math.sin(self.pose.theta / 2)
            b.transform.rotation.w = math.cos(self.pose.theta / 2)
            tfs.append(b)
        self.tf.sendTransform(tfs)

    def mk(self, ns, mid, mtype, frame, rgb, a=1.0):
        m = Marker()
        m.header.frame_id = frame
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns, m.id, m.type, m.action = ns, mid, mtype, Marker.ADD
        m.color.r, m.color.g, m.color.b = rgb
        m.color.a = a
        m.pose.orientation.w = 1.0
        m.lifetime.sec = 1
        return m

    def publish_rviz(self, matches):
        arr = MarkerArray()
        for i, (n, (x, y, _)) in enumerate(sorted(self.gt.items())):
            pole = "gate" in n or "marker" in n
            m = self.mk("ground_truth", i, Marker.CYLINDER, "map", COLORS[name_color(n)], 0.35)
            m.pose.position.x, m.pose.position.y = x, y
            m.pose.position.z = 0.5 if pole else 0.2
            m.scale.x = m.scale.y = 0.3
            m.scale.z = 1.0 if pole else 0.4
            arr.markers.append(m)
            t = self.mk("ground_truth_name", i, Marker.TEXT_VIEW_FACING, "map", (1.0, 1.0, 1.0), 0.8)
            t.pose.position.x, t.pose.position.y, t.pose.position.z = x, y, 1.4
            t.scale.z = 0.35
            t.text = n
            arr.markers.append(t)
        # raw detections (each frame, before the register) in the stack frame
        pts = self.mk("raw_detections", 0, Marker.SPHERE_LIST, "world", (1.0, 1.0, 1.0), 0.9)
        pts.scale.x = pts.scale.y = pts.scale.z = 0.2
        for _, x, y, col in self.recent_dets:
            pts.points.append(Point(x=x, y=y, z=-0.3))
            r, g, b = COLORS.get(col, (1.0, 1.0, 1.0))
            pts.colors.append(type(pts.color)(r=r, g=g, b=b, a=0.9))
        arr.markers.append(pts)
        # register estimates vs truth
        lines = self.mk("map_error", 0, Marker.LINE_LIST, "world", (1.0, 0.5, 0.0), 1.0)
        lines.scale.x = 0.05
        for i, (o, n, d) in enumerate(matches):
            s = self.mk("register", i, Marker.SPHERE, "world", COLORS.get(o.color, (1.0, 1.0, 1.0)), 0.9)
            s.pose.position.x, s.pose.position.y, s.pose.position.z = o.x, o.y, -0.6
            s.scale.x = s.scale.y = s.scale.z = 0.4
            arr.markers.append(s)
            t = self.mk("register_error", i, Marker.TEXT_VIEW_FACING, "world", (1.0, 0.6, 0.2), 1.0)
            t.pose.position.x, t.pose.position.y, t.pose.position.z = o.x, o.y, -1.1
            t.scale.z = 0.3
            if n is None:
                t.text = f"{o.uuid} FALSE (+{d:.1f} m)"
            else:
                gx, gy = self.gz_to_ned(*self.gt[n][:2])
                lines.points += [Point(x=o.x, y=o.y, z=-0.6), Point(x=gx, y=gy, z=-0.6)]
                t.text = f"{o.uuid} {d:.2f} m"
            arr.markers.append(t)
        arr.markers.append(lines)
        # true boat (map) and believed boat (world)
        bx, by, yaw = self.boat_gt
        a = self.mk("boat_true", 0, Marker.ARROW, "map", (1.0, 1.0, 1.0), 0.9)
        a.points = [Point(x=bx, y=by, z=0.5), Point(x=bx + 1.5 * math.cos(yaw), y=by + 1.5 * math.sin(yaw), z=0.5)]
        a.scale.x, a.scale.y, a.scale.z = 0.15, 0.3, 0.3
        arr.markers.append(a)
        if self.pose is not None:
            px, py, th = self.pose.x, self.pose.y, self.pose.theta
            a = self.mk("boat_believed", 0, Marker.ARROW, "world", (1.0, 0.5, 0.0), 0.9)
            a.points = [Point(x=px, y=py, z=-0.5), Point(x=px + 1.5 * math.cos(th), y=py + 1.5 * math.sin(th), z=-0.5)]
            a.scale.x, a.scale.y, a.scale.z = 0.15, 0.3, 0.3
            arr.markers.append(a)
            fov = self.mk("camera_fov", 0, Marker.LINE_STRIP, "world", (0.3, 0.8, 1.0), 0.6)
            fov.scale.x = 0.04
            for ang in (th - self.hfov / 2, None, th + self.hfov / 2):
                if ang is None:
                    fov.points.append(Point(x=px, y=py, z=-0.3))
                else:
                    fov.points.append(Point(x=px + self.view_range * math.cos(ang),
                                            y=py + self.view_range * math.sin(ang), z=-0.3))
            fov.points.insert(0, fov.points[-1])  # close the wedge through the far ends
            arr.markers.append(fov)
        self.marker_pub.publish(arr)

    def publish_gz(self, matches):
        if time.time() < self.gz_fail_until or self.gz_busy.is_set():
            return
        from gz.msgs10.marker_pb2 import Marker as GzMarker
        from gz.msgs10.marker_v_pb2 import Marker_V
        from gz.msgs10.boolean_pb2 import Boolean
        mv = Marker_V()

        def gzm(ns, mid, mtype, rgb, a, life_ms):
            # add() returns the element inside mv. append(m) would store a copy,
            # and the pose and scale set after it would never reach Gazebo.
            # Ids start at 1: Gazebo gives id 0 a new random id at each call.
            m = mv.marker.add()
            m.ns, m.id, m.action, m.type = ns, mid + 1, GzMarker.ADD_MODIFY, mtype
            m.visibility = GzMarker.GUI
            m.lifetime.sec, m.lifetime.nsec = life_ms // 1000, (life_ms % 1000) * 1000000
            for c in (m.material.ambient, m.material.diffuse):
                c.r, c.g, c.b, c.a = rgb[0], rgb[1], rgb[2], a
            m.material.emissive.r, m.material.emissive.g, m.material.emissive.b = [0.5 * v for v in rgb]
            return m

        for _, x, y, col in self.recent_dets[-60:]:
            gx, gy = self.ned_to_gz(x, y)
            m = gzm("vision_raw", self.det_id % 400, GzMarker.SPHERE, COLORS.get(col, (1, 1, 1)), 0.5, 1500)
            self.det_id += 1
            m.pose.position.x, m.pose.position.y, m.pose.position.z = gx, gy, 1.3
            m.scale.x = m.scale.y = m.scale.z = 0.15
        for i, (o, n, d) in enumerate(matches):
            gx, gy = self.ned_to_gz(o.x, o.y)
            m = gzm("vision_map", i, GzMarker.SPHERE, COLORS.get(o.color, (1, 1, 1)), 0.75, 1000)
            m.pose.position.x, m.pose.position.y, m.pose.position.z = gx, gy, 1.6
            m.scale.x = m.scale.y = m.scale.z = 0.35
            t = gzm("vision_map_text", i, GzMarker.TEXT, (1.0, 0.6, 0.2), 1.0, 1000)
            t.pose.position.x, t.pose.position.y, t.pose.position.z = gx, gy, 2.1
            t.scale.x = t.scale.y = t.scale.z = 0.3
            t.text = f"{d:.2f} m" if n else "FALSE"
            if n:
                ln = gzm("vision_map_error", i, GzMarker.LINE_LIST, (1.0, 0.5, 0.0), 1.0, 1000)
                tx, ty, _ = self.gt[n]
                for px, py in ((gx, gy), (tx, ty)):
                    pt = ln.point.add()
                    pt.x, pt.y, pt.z = px, py, 1.6
        self.gz_busy.set()
        threading.Thread(target=self._send_gz, args=(mv, Marker_V, Boolean), daemon=True).start()

    def _send_gz(self, mv, Marker_V, Boolean):
        # Blocking call in its own thread: the first request between containers
        # takes ~0.8 s (service discovery), and a busy GUI answers late. A short
        # timeout in the timer failed every call.
        try:
            ok, _ = self.gz.request("/marker_array", mv, Marker_V, Boolean, 2000)
            if not ok:
                # no Gazebo GUI (headless) or other partition: RViz still works
                self.get_logger().warn("Gazebo GUI marker service not reachable, retry in 10 s",
                                       throttle_duration_sec=30.0)
                self.gz_fail_until = time.time() + 10.0
            elif not self.gz_markers_ok:
                self.gz_markers_ok = True
                self.get_logger().info("drawing detections in the Gazebo window")
        finally:
            self.gz_busy.clear()

    def det_summary(self):
        """Per-detection error before the register: all, and while turning > 10 deg/s."""
        out = ""
        for name, sel in (("DET", lambda r: True), ("DET turning", lambda r: r[2] > 10.0)):
            d = [r for r in self.det_errs if sel(r)]
            if not d:
                continue
            mag = sorted(math.hypot(f, r) for f, r, _ in d)
            out += (f" | {name} n {len(d)} err mean {sum(mag)/len(mag):.2f} p95 {mag[int(0.95*(len(mag)-1))]:.2f}"
                    f" fwd bias {sum(f for f, _, _ in d)/len(d):+.2f} right bias {sum(r for _, r, _ in d)/len(d):+.2f} m")
        return out

    def report(self):
        with self.lock:
            if self.offset is None or self.boat_gt is None:
                self.get_logger().info("waiting for Gazebo poses and /usv/state/pose")
                return
            matches, _ = self.match()
        errs = [d for _, n, d in matches if n]
        matched = {n for _, n, _ in matches if n}
        dup = len(errs) - len(matched)
        false = sum(1 for _, n, _ in matches if n is None)
        drift = math.hypot(self.offset[0] - self.offset0[0], self.offset[1] - self.offset0[1])
        run = sorted(self.run_errs)
        txt = (f"NOW map {len(matches)}: matched {len(matched)}"
               + (f" (err mean {sum(errs)/len(errs):.2f}, max {max(errs):.2f} m)" if errs else "")
               + f", dup {dup}, false {false}"
               + f" | RUN mapped {len(self.ever_mapped)}/{len(self.seen)} seen"
               + (f", err mean {sum(run)/len(run):.2f} p95 {run[int(0.95*(len(run)-1))]:.2f}"
                  f" max {run[-1]:.2f} m" if run else "")
               + f", false ids {len(self.false_uuids)}, max dup {self.max_dup}"
               + f", never mapped {sorted(self.seen - self.ever_mapped) or 'none'}"
               + f" | pose drift {drift:.2f} m"
               + self.det_summary())
        self.get_logger().info(txt)
        self.stats_pub.publish(String(data=txt))


def main(args=None):
    rclpy.init(args=args)
    node = SimVisionEval()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
