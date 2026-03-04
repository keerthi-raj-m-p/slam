"""
3D Occupancy Grid Mapper
Converts accumulated point cloud map into a 3D voxel occupancy grid
and publishes it as visualization markers for RViz.
"""

import math
import numpy as np
from collections import defaultdict

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile
from sensor_msgs.msg import PointCloud2, PointField
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import ColorRGBA
from geometry_msgs.msg import Point, Vector3


def pointcloud2_to_numpy(msg: PointCloud2) -> np.ndarray:
    """Extract XYZ from PointCloud2."""
    if msg.width == 0:
        return np.zeros((0, 3), dtype=np.float32)

    point_step = msg.point_step
    data = np.frombuffer(msg.data, dtype=np.uint8)
    n_points = msg.width * msg.height
    points = np.zeros((n_points, 3), dtype=np.float32)
    raw = data.reshape(n_points, point_step)
    points[:, 0] = np.frombuffer(raw[:, 0:4].tobytes(), dtype=np.float32)
    points[:, 1] = np.frombuffer(raw[:, 4:8].tobytes(), dtype=np.float32)
    points[:, 2] = np.frombuffer(raw[:, 8:12].tobytes(), dtype=np.float32)
    return points


class OccupancyGridMapper(Node):
    """
    Subscribes to the SLAM map point cloud and creates a 3D voxel occupancy grid.
    Publishes colored cube markers representing occupied voxels.
    """

    def __init__(self):
        super().__init__('occupancy_grid_mapper')

        # Parameters
        self.declare_parameter('voxel_size', 0.4)
        self.declare_parameter('min_points_per_voxel', 3)
        self.declare_parameter('z_color_min', 0.0)
        self.declare_parameter('z_color_max', 3.0)
        self.declare_parameter('publish_rate', 1.0)

        self.voxel_size = self.get_parameter('voxel_size').value
        self.min_points = self.get_parameter('min_points_per_voxel').value
        self.z_min = self.get_parameter('z_color_min').value
        self.z_max = self.get_parameter('z_color_max').value
        self.publish_rate = self.get_parameter('publish_rate').value

        # Subscribers
        qos = QoSProfile(depth=5)
        self.map_sub = self.create_subscription(
            PointCloud2, '/slam/map', self.map_callback, qos
        )

        # Publishers
        self.voxel_pub = self.create_publisher(
            MarkerArray, '/slam/occupancy_grid', qos
        )

        self.latest_points = None
        self.timer = self.create_timer(1.0 / self.publish_rate, self.publish_grid)

        self.get_logger().info(
            f'Occupancy Grid Mapper: voxel_size={self.voxel_size}m'
        )

    def map_callback(self, msg: PointCloud2):
        """Receive SLAM map point cloud."""
        self.latest_points = pointcloud2_to_numpy(msg)

    def publish_grid(self):
        """Convert point cloud to voxel grid and publish."""
        if self.latest_points is None or self.latest_points.shape[0] == 0:
            return

        points = self.latest_points
        vs = self.voxel_size

        # Quantize to voxels
        voxel_idx = np.floor(points / vs).astype(np.int32)

        # Count points per voxel
        voxel_counts = defaultdict(int)
        voxel_z_sum = defaultdict(float)
        for i in range(voxel_idx.shape[0]):
            key = (int(voxel_idx[i, 0]), int(voxel_idx[i, 1]), int(voxel_idx[i, 2]))
            voxel_counts[key] += 1
            voxel_z_sum[key] += points[i, 2]

        # Build marker array
        ma = MarkerArray()
        stamp = self.get_clock().now().to_msg()

        # Delete old markers
        delete_marker = Marker()
        delete_marker.header.stamp = stamp
        delete_marker.header.frame_id = 'map'
        delete_marker.ns = 'occupancy'
        delete_marker.action = Marker.DELETEALL
        ma.markers.append(delete_marker)

        # Create cube list marker for efficiency
        cube_list = Marker()
        cube_list.header.stamp = stamp
        cube_list.header.frame_id = 'map'
        cube_list.ns = 'occupancy_cubes'
        cube_list.id = 0
        cube_list.type = Marker.CUBE_LIST
        cube_list.action = Marker.ADD
        cube_list.scale.x = vs * 0.9
        cube_list.scale.y = vs * 0.9
        cube_list.scale.z = vs * 0.9
        cube_list.pose.orientation.w = 1.0

        for key, count in voxel_counts.items():
            if count < self.min_points:
                continue

            # Voxel center
            cx = (key[0] + 0.5) * vs
            cy = (key[1] + 0.5) * vs
            cz = (key[2] + 0.5) * vs

            p = Point()
            p.x = cx
            p.y = cy
            p.z = cz
            cube_list.points.append(p)

            # Color by height (rainbow: blue->green->yellow->red)
            avg_z = voxel_z_sum[key] / count
            t = np.clip((avg_z - self.z_min) / max(self.z_max - self.z_min, 0.01), 0, 1)
            color = self._height_color(t)
            cube_list.colors.append(color)

        ma.markers.append(cube_list)
        self.voxel_pub.publish(ma)

        if len(cube_list.points) > 0:
            self.get_logger().debug(f'Published {len(cube_list.points)} voxels')

    def _height_color(self, t: float) -> ColorRGBA:
        """Map normalized height (0-1) to rainbow color."""
        c = ColorRGBA()
        c.a = 0.85

        if t < 0.25:
            # Blue to Cyan
            s = t / 0.25
            c.r = 0.0
            c.g = s
            c.b = 1.0
        elif t < 0.5:
            # Cyan to Green
            s = (t - 0.25) / 0.25
            c.r = 0.0
            c.g = 1.0
            c.b = 1.0 - s
        elif t < 0.75:
            # Green to Yellow
            s = (t - 0.5) / 0.25
            c.r = s
            c.g = 1.0
            c.b = 0.0
        else:
            # Yellow to Red
            s = (t - 0.75) / 0.25
            c.r = 1.0
            c.g = 1.0 - s
            c.b = 0.0

        return c


def main(args=None):
    rclpy.init(args=args)
    node = OccupancyGridMapper()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
