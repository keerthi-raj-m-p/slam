"""
ICP SLAM Node
Performs scan-to-scan matching using Iterative Closest Point (ICP)
to estimate robot motion and build a 3D point cloud map.
"""

import math
import numpy as np
from typing import Optional, Tuple

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile
from sensor_msgs.msg import PointCloud2, PointField
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped, TransformStamped, Quaternion
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import Header, ColorRGBA
from tf2_ros import TransformBroadcaster

import struct


def quaternion_from_yaw(yaw: float) -> Quaternion:
    q = Quaternion()
    q.x = 0.0
    q.y = 0.0
    q.z = math.sin(yaw / 2.0)
    q.w = math.cos(yaw / 2.0)
    return q


def yaw_from_quaternion(q: Quaternion) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def pointcloud2_to_numpy(msg: PointCloud2) -> np.ndarray:
    """Extract XYZ from PointCloud2 message."""
    if msg.width == 0:
        return np.zeros((0, 3), dtype=np.float32)

    point_step = msg.point_step
    data = np.frombuffer(msg.data, dtype=np.uint8)
    n_points = msg.width * msg.height

    # Parse x, y, z (first 12 bytes of each point)
    points = np.zeros((n_points, 3), dtype=np.float32)
    raw = data.reshape(n_points, point_step)
    points[:, 0] = np.frombuffer(raw[:, 0:4].tobytes(), dtype=np.float32)
    points[:, 1] = np.frombuffer(raw[:, 4:8].tobytes(), dtype=np.float32)
    points[:, 2] = np.frombuffer(raw[:, 8:12].tobytes(), dtype=np.float32)

    return points


def numpy_to_pointcloud2(points: np.ndarray, stamp, frame_id: str) -> PointCloud2:
    """Convert Nx3 numpy array to PointCloud2."""
    msg = PointCloud2()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height = 1
    msg.width = points.shape[0]
    msg.fields = [
        PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = 12 * msg.width
    msg.is_dense = True
    msg.data = points.astype(np.float32).tobytes()
    return msg


class ICPMatcher:
    """
    Simple point-to-point ICP implementation for 3D scan matching.
    Uses SVD-based alignment with nearest neighbor search.
    """

    def __init__(self, max_iterations: int = 30, tolerance: float = 1e-5,
                 max_correspondence_dist: float = 2.0):
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.max_corr_dist = max_correspondence_dist

    def match(self, source: np.ndarray, target: np.ndarray,
              init_transform: Optional[np.ndarray] = None) -> Tuple[np.ndarray, float]:
        """
        Align source point cloud to target using ICP.

        Args:
            source: Nx3 source points (current scan)
            target: Mx3 target points (previous scan / local map)
            init_transform: 4x4 initial transformation guess

        Returns:
            (4x4 transformation matrix, fitness score)
        """
        if source.shape[0] < 10 or target.shape[0] < 10:
            return np.eye(4), 0.0

        # Downsample for speed
        source_ds = self._voxel_downsample(source, 0.3)
        target_ds = self._voxel_downsample(target, 0.3)

        T = init_transform if init_transform is not None else np.eye(4)
        src = source_ds.copy()

        prev_error = float('inf')

        for iteration in range(self.max_iterations):
            # Apply current transform
            src_h = np.ones((src.shape[0], 4))
            src_h[:, :3] = src
            src_transformed = (T @ src_h.T).T[:, :3]

            # Find correspondences
            correspondences, distances = self._find_correspondences(
                src_transformed, target_ds
            )

            if len(correspondences) < 10:
                break

            # Filter by max correspondence distance
            mask = distances < self.max_corr_dist
            correspondences = correspondences[mask]
            distances = distances[mask]

            if len(correspondences) < 10:
                break

            mean_error = np.mean(distances)

            # Check convergence
            if abs(prev_error - mean_error) < self.tolerance:
                break
            prev_error = mean_error

            # Compute optimal transformation using SVD
            src_pts = src_transformed[correspondences[:, 0]]
            tgt_pts = target_ds[correspondences[:, 1]]

            dT = self._compute_svd_transform(src_pts, tgt_pts)
            T = dT @ T

        # Compute fitness
        src_h = np.ones((source_ds.shape[0], 4))
        src_h[:, :3] = source_ds
        final_pts = (T @ src_h.T).T[:, :3]
        _, final_dists = self._find_correspondences(final_pts, target_ds)
        inlier_mask = final_dists < self.max_corr_dist
        fitness = np.sum(inlier_mask) / max(len(final_dists), 1)

        return T, fitness

    def _find_correspondences(self, source: np.ndarray, target: np.ndarray):
        """Find nearest neighbors (brute-force, vectorized)."""
        chunk_size = 500
        n_src = source.shape[0]
        indices = np.zeros(n_src, dtype=np.int32)
        distances = np.zeros(n_src, dtype=np.float64)

        for i in range(0, n_src, chunk_size):
            end = min(i + chunk_size, n_src)
            chunk = source[i:end]
            diff = chunk[:, np.newaxis, :] - target[np.newaxis, :, :]
            dists = np.sum(diff ** 2, axis=2)
            min_idx = np.argmin(dists, axis=1)
            min_dist = np.sqrt(dists[np.arange(end - i), min_idx])
            indices[i:end] = min_idx
            distances[i:end] = min_dist

        correspondences = np.column_stack([np.arange(n_src), indices])
        return correspondences, distances

    def _compute_svd_transform(self, source: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Compute rigid-body transformation using SVD."""
        centroid_src = np.mean(source, axis=0)
        centroid_tgt = np.mean(target, axis=0)

        src_centered = source - centroid_src
        tgt_centered = target - centroid_tgt

        H = src_centered.T @ tgt_centered
        U, S, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T

        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T

        t = centroid_tgt - R @ centroid_src

        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = t
        return T

    def _voxel_downsample(self, points: np.ndarray, voxel_size: float) -> np.ndarray:
        """Simple voxel grid downsampling."""
        if points.shape[0] == 0:
            return points
        voxel_indices = np.floor(points / voxel_size).astype(np.int32)
        _, unique_idx = np.unique(voxel_indices, axis=0, return_index=True)
        return points[unique_idx]


class SlamNode(Node):
    """
    3D SLAM node using ICP scan matching.
    Maintains a local map and estimated trajectory.
    """

    def __init__(self):
        super().__init__('slam_node')

        # Parameters
        self.declare_parameter('map_voxel_size', 0.2)
        self.declare_parameter('max_map_points', 500000)
        self.declare_parameter('icp_max_iter', 30)
        self.declare_parameter('icp_max_corr_dist', 2.0)
        self.declare_parameter('keyframe_dist', 0.5)
        self.declare_parameter('keyframe_angle', 0.3)

        self.map_voxel_size = self.get_parameter('map_voxel_size').value
        self.max_map_points = self.get_parameter('max_map_points').value
        icp_max_iter = self.get_parameter('icp_max_iter').value
        icp_max_corr = self.get_parameter('icp_max_corr_dist').value
        self.keyframe_dist = self.get_parameter('keyframe_dist').value
        self.keyframe_angle = self.get_parameter('keyframe_angle').value

        # ICP matcher
        self.icp = ICPMatcher(
            max_iterations=icp_max_iter,
            max_correspondence_dist=icp_max_corr
        )

        # State
        self.global_pose = np.eye(4)
        self.local_map = np.zeros((0, 3), dtype=np.float32)
        self.prev_scan = None
        self.keyframe_poses = []
        self.last_keyframe_pose = np.eye(4)
        self.scan_count = 0
        self.initialized = False

        # Odom-based initial guess
        self.last_odom_pose = None
        self.odom_delta = np.eye(4)

        # Subscribers
        qos = QoSProfile(depth=10)
        self.pc_sub = self.create_subscription(
            PointCloud2, '/lidar/points', self.scan_callback, qos
        )
        self.odom_sub = self.create_subscription(
            Odometry, '/odom', self.odom_callback, qos
        )

        # Publishers
        self.map_pub = self.create_publisher(PointCloud2, '/slam/map', qos)
        self.pose_pub = self.create_publisher(PoseStamped, '/slam/pose', qos)
        self.path_pub = self.create_publisher(Path, '/slam/path', qos)
        self.keyframe_pub = self.create_publisher(MarkerArray, '/slam/keyframes', qos)

        # TF
        self.tf_broadcaster = TransformBroadcaster(self)

        # Estimated path
        self.slam_path = Path()
        self.slam_path.header.frame_id = 'map'

        # Publish map periodically
        self.map_timer = self.create_timer(2.0, self.publish_map)

        self.get_logger().info('SLAM Node initialized')

    def odom_callback(self, msg: Odometry):
        """Track odometry for ICP initial guess."""
        pose = msg.pose.pose
        x = pose.position.x
        y = pose.position.y
        z = pose.position.z
        yaw = yaw_from_quaternion(pose.orientation)

        current = np.eye(4)
        current[0, 3] = x
        current[1, 3] = y
        current[2, 3] = z
        cy, sy = math.cos(yaw), math.sin(yaw)
        current[0, 0] = cy
        current[0, 1] = -sy
        current[1, 0] = sy
        current[1, 1] = cy

        if self.last_odom_pose is not None:
            self.odom_delta = np.linalg.inv(self.last_odom_pose) @ current

        self.last_odom_pose = current

    def scan_callback(self, msg: PointCloud2):
        """Process incoming LiDAR scan."""
        points = pointcloud2_to_numpy(msg)
        if points.shape[0] < 50:
            return

        self.scan_count += 1
        stamp = msg.header.stamp

        if not self.initialized:
            self._initialize(points, stamp)
            return

        # Use odometry as initial guess for ICP
        init_guess = self.odom_delta.copy()
        predicted_pose = self.global_pose @ init_guess

        # Match current scan against previous scan
        T_icp, fitness = self.icp.match(points, self.prev_scan, init_guess)

        if fitness < 0.1:
            self.get_logger().warn(f'ICP fitness low ({fitness:.3f}), using odometry')
            self.global_pose = predicted_pose
        else:
            self.global_pose = self.global_pose @ T_icp

        # Add scan to map
        self._add_to_map(points)

        # Publish SLAM pose
        self._publish_pose(stamp)

        # Check keyframe
        self._check_keyframe(stamp)

        # Update previous scan
        self.prev_scan = points.copy()

        # Reset odom delta
        self.odom_delta = np.eye(4)

        if self.scan_count % 10 == 0:
            pos = self.global_pose[:3, 3]
            self.get_logger().info(
                f'SLAM scan #{self.scan_count}: pos=({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}), '
                f'fitness={fitness:.3f}, map_pts={self.local_map.shape[0]}'
            )

    def _initialize(self, points: np.ndarray, stamp):
        """Initialize SLAM with first scan."""
        self.prev_scan = points.copy()
        self._add_to_map(points)
        self.initialized = True
        self.keyframe_poses.append(self.global_pose.copy())
        self._publish_pose(stamp)
        self.get_logger().info(f'SLAM initialized with {points.shape[0]} points')

    def _add_to_map(self, points: np.ndarray):
        """Transform scan to world frame and add to global map."""
        pts_h = np.ones((points.shape[0], 4), dtype=np.float32)
        pts_h[:, :3] = points
        world_pts = (self.global_pose @ pts_h.T).T[:, :3]

        self.local_map = np.vstack([self.local_map, world_pts])

        if self.local_map.shape[0] > self.max_map_points:
            self.local_map = self._voxel_downsample(self.local_map, self.map_voxel_size)

    def _voxel_downsample(self, points: np.ndarray, voxel_size: float) -> np.ndarray:
        if points.shape[0] == 0:
            return points
        voxel_indices = np.floor(points / voxel_size).astype(np.int32)
        _, unique_idx = np.unique(voxel_indices, axis=0, return_index=True)
        return points[unique_idx]

    def _publish_pose(self, stamp):
        """Publish current SLAM pose."""
        pos = self.global_pose[:3, 3]
        yaw = math.atan2(self.global_pose[1, 0], self.global_pose[0, 0])

        pose_msg = PoseStamped()
        pose_msg.header.stamp = stamp
        pose_msg.header.frame_id = 'map'
        pose_msg.pose.position.x = float(pos[0])
        pose_msg.pose.position.y = float(pos[1])
        pose_msg.pose.position.z = float(pos[2])
        pose_msg.pose.orientation = quaternion_from_yaw(yaw)
        self.pose_pub.publish(pose_msg)

        self.slam_path.header.stamp = stamp
        self.slam_path.poses.append(pose_msg)
        self.path_pub.publish(self.slam_path)

        # TF: map -> odom
        tf_msg = TransformStamped()
        tf_msg.header.stamp = stamp
        tf_msg.header.frame_id = 'map'
        tf_msg.child_frame_id = 'odom'
        tf_msg.transform.translation.x = 0.0
        tf_msg.transform.translation.y = 0.0
        tf_msg.transform.translation.z = 0.0
        tf_msg.transform.rotation.w = 1.0
        self.tf_broadcaster.sendTransform(tf_msg)

    def _check_keyframe(self, stamp):
        """Add keyframe if robot moved enough."""
        delta = np.linalg.inv(self.last_keyframe_pose) @ self.global_pose
        dist = np.linalg.norm(delta[:3, 3])
        angle = abs(math.atan2(delta[1, 0], delta[0, 0]))

        if dist > self.keyframe_dist or angle > self.keyframe_angle:
            self.keyframe_poses.append(self.global_pose.copy())
            self.last_keyframe_pose = self.global_pose.copy()
            self._publish_keyframes(stamp)

    def _publish_keyframes(self, stamp):
        """Publish keyframe visualization markers."""
        ma = MarkerArray()
        for i, pose in enumerate(self.keyframe_poses):
            m = Marker()
            m.header.stamp = stamp
            m.header.frame_id = 'map'
            m.ns = 'keyframes'
            m.id = i
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position.x = float(pose[0, 3])
            m.pose.position.y = float(pose[1, 3])
            m.pose.position.z = float(pose[2, 3])
            m.pose.orientation.w = 1.0
            m.scale.x = 0.3
            m.scale.y = 0.3
            m.scale.z = 0.3
            m.color = ColorRGBA(r=0.0, g=1.0, b=0.0, a=0.8)
            ma.markers.append(m)

        self.keyframe_pub.publish(ma)

    def publish_map(self):
        """Periodically publish the accumulated map."""
        if self.local_map.shape[0] == 0:
            return

        stamp = self.get_clock().now().to_msg()
        map_ds = self._voxel_downsample(self.local_map, self.map_voxel_size)
        pc_msg = numpy_to_pointcloud2(map_ds, stamp, 'map')
        self.map_pub.publish(pc_msg)


def main(args=None):
    rclpy.init(args=args)
    node = SlamNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
