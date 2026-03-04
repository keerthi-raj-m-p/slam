"""
LiDAR Simulator Node
Publishes synthetic PointCloud2 data from the procedural 3D world,
simulating a robot moving through the environment with a 3D LiDAR.
Also publishes ground-truth odometry and TF transforms.
"""

import math
import numpy as np
import struct
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from sensor_msgs.msg import PointCloud2, PointField
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import (
    PoseStamped, TransformStamped, Quaternion, Point, Vector3
)
from std_msgs.msg import Header
from tf2_ros import TransformBroadcaster, StaticTransformBroadcaster
from builtin_interfaces.msg import Time as TimeMsg

from lidar_slam_3d.world_model import World


def quaternion_from_yaw(yaw: float) -> Quaternion:
    """Create quaternion from yaw angle."""
    q = Quaternion()
    q.x = 0.0
    q.y = 0.0
    q.z = math.sin(yaw / 2.0)
    q.w = math.cos(yaw / 2.0)
    return q


def points_to_pointcloud2(points: np.ndarray, stamp, frame_id: str) -> PointCloud2:
    """
    Convert Nx4 numpy array (x,y,z,intensity) to PointCloud2.
    """
    msg = PointCloud2()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id

    msg.height = 1
    msg.width = points.shape[0] if len(points) > 0 else 0

    msg.fields = [
        PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(name='intensity', offset=12, datatype=PointField.FLOAT32, count=1),
    ]

    msg.is_bigendian = False
    msg.point_step = 16  # 4 floats * 4 bytes
    msg.row_step = msg.point_step * msg.width
    msg.is_dense = True

    if msg.width > 0:
        msg.data = points.astype(np.float32).tobytes()
    else:
        msg.data = b''

    return msg


class LidarSimulatorNode(Node):
    """Simulates a 3D LiDAR on a robot moving through a synthetic world."""

    def __init__(self):
        super().__init__('lidar_simulator')

        # Parameters
        self.declare_parameter('scan_rate', 5.0)          # Hz
        self.declare_parameter('h_res', 360)               # horizontal rays
        self.declare_parameter('v_res', 16)                # vertical rings
        self.declare_parameter('max_range', 25.0)          # meters
        self.declare_parameter('noise_std', 0.02)          # meters
        self.declare_parameter('robot_speed', 0.5)         # m/s
        self.declare_parameter('lidar_height', 1.0)        # meters above ground
        self.declare_parameter('trajectory_type', 'figure8')  # 'circle', 'figure8', 'square'

        self.scan_rate = self.get_parameter('scan_rate').value
        self.h_res = self.get_parameter('h_res').value
        self.v_res = self.get_parameter('v_res').value
        self.max_range = self.get_parameter('max_range').value
        self.noise_std = self.get_parameter('noise_std').value
        self.robot_speed = self.get_parameter('robot_speed').value
        self.lidar_height = self.get_parameter('lidar_height').value
        self.trajectory_type = self.get_parameter('trajectory_type').value

        # Build the synthetic world
        self.world = World()
        self.get_logger().info('Synthetic 3D world initialized with obstacles')

        # Publishers
        qos = QoSProfile(depth=10)
        self.pc_pub = self.create_publisher(PointCloud2, '/lidar/points', qos)
        self.odom_pub = self.create_publisher(Odometry, '/odom', qos)
        self.gt_path_pub = self.create_publisher(Path, '/ground_truth/path', qos)

        # TF broadcaster
        self.tf_broadcaster = TransformBroadcaster(self)
        self.static_tf_broadcaster = StaticTransformBroadcaster(self)

        # Publish static transform: base_link -> lidar_link
        self._publish_static_tf()

        # State
        self.t = 0.0  # simulation time parameter
        self.gt_path = Path()
        self.gt_path.header.frame_id = 'odom'
        self.scan_count = 0

        # Timer
        period = 1.0 / self.scan_rate
        self.timer = self.create_timer(period, self.timer_callback)

        self.get_logger().info(
            f'LiDAR Simulator started: {self.h_res}x{self.v_res} rays, '
            f'{self.scan_rate}Hz, trajectory={self.trajectory_type}'
        )

    def _publish_static_tf(self):
        """Publish base_link -> lidar_link static transform."""
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = 'base_link'
        t.child_frame_id = 'lidar_link'
        t.transform.translation.x = 0.0
        t.transform.translation.y = 0.0
        t.transform.translation.z = 0.2  # lidar mounted 20cm above base_link
        t.transform.rotation.w = 1.0
        self.static_tf_broadcaster.sendTransform(t)

    def _get_robot_pose(self, t: float):
        """
        Compute robot (x, y, yaw) at trajectory parameter t.
        """
        traj = self.trajectory_type

        if traj == 'circle':
            radius = 6.0
            omega = self.robot_speed / radius
            angle = omega * t
            x = radius * math.cos(angle)
            y = radius * math.sin(angle)
            yaw = angle + math.pi / 2.0  # tangent direction

        elif traj == 'figure8':
            scale = 5.0
            omega = self.robot_speed / scale * 0.3
            angle = omega * t
            x = scale * math.sin(angle)
            y = scale * math.sin(angle) * math.cos(angle)
            # Compute yaw from derivative
            dx = scale * omega * math.cos(angle)
            dy = scale * omega * (math.cos(angle) ** 2 - math.sin(angle) ** 2)
            yaw = math.atan2(dy, dx)

        elif traj == 'square':
            side = 8.0
            perimeter = 4 * side
            speed = self.robot_speed
            dist = (speed * t) % perimeter
            if dist < side:
                x = -side / 2 + dist
                y = -side / 2
                yaw = 0.0
            elif dist < 2 * side:
                x = side / 2
                y = -side / 2 + (dist - side)
                yaw = math.pi / 2
            elif dist < 3 * side:
                x = side / 2 - (dist - 2 * side)
                y = side / 2
                yaw = math.pi
            else:
                x = -side / 2
                y = side / 2 - (dist - 3 * side)
                yaw = -math.pi / 2
        else:
            x = 0.0
            y = 0.0
            yaw = 0.0

        return x, y, yaw

    def timer_callback(self):
        """Generate and publish one LiDAR scan + odometry."""
        now = self.get_clock().now()
        stamp = now.to_msg()

        # Get robot pose
        x, y, yaw = self._get_robot_pose(self.t)
        z = self.lidar_height

        # --- Publish odom -> base_link TF ---
        tf_msg = TransformStamped()
        tf_msg.header.stamp = stamp
        tf_msg.header.frame_id = 'odom'
        tf_msg.child_frame_id = 'base_link'
        tf_msg.transform.translation.x = x
        tf_msg.transform.translation.y = y
        tf_msg.transform.translation.z = z
        tf_msg.transform.rotation = quaternion_from_yaw(yaw)
        self.tf_broadcaster.sendTransform(tf_msg)

        # --- Publish Odometry message ---
        odom_msg = Odometry()
        odom_msg.header.stamp = stamp
        odom_msg.header.frame_id = 'odom'
        odom_msg.child_frame_id = 'base_link'
        odom_msg.pose.pose.position.x = x
        odom_msg.pose.pose.position.y = y
        odom_msg.pose.pose.position.z = z
        odom_msg.pose.pose.orientation = quaternion_from_yaw(yaw)
        odom_msg.twist.twist.linear.x = self.robot_speed
        self.odom_pub.publish(odom_msg)

        # --- Update ground truth path ---
        ps = PoseStamped()
        ps.header.stamp = stamp
        ps.header.frame_id = 'odom'
        ps.pose.position.x = x
        ps.pose.position.y = y
        ps.pose.position.z = z
        ps.pose.orientation = quaternion_from_yaw(yaw)
        self.gt_path.header.stamp = stamp
        self.gt_path.poses.append(ps)
        self.gt_path_pub.publish(self.gt_path)

        # --- Generate LiDAR scan ---
        sensor_pos = [x, y, z + 0.2]  # lidar is 20cm above base_link
        points = self.world.generate_scan(
            sensor_pos, yaw,
            h_res=self.h_res, v_res=self.v_res,
            max_range=self.max_range, noise_std=self.noise_std
        )

        pc_msg = points_to_pointcloud2(points, stamp, 'lidar_link')
        self.pc_pub.publish(pc_msg)

        self.scan_count += 1
        if self.scan_count % 10 == 0:
            self.get_logger().info(
                f'Scan #{self.scan_count}: pos=({x:.2f}, {y:.2f}), '
                f'yaw={math.degrees(yaw):.1f}°, points={points.shape[0]}'
            )

        # Advance time
        self.t += 1.0 / self.scan_rate


def main(args=None):
    rclpy.init(args=args)
    node = LidarSimulatorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
