"""
World Visualizer Node
Publishes visualization markers representing the synthetic 3D world
so users can see the ground truth environment in RViz alongside the SLAM map.
"""

import math

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import ColorRGBA
from geometry_msgs.msg import Point, Quaternion

from lidar_slam_3d.world_model import World


class WorldVisualizerNode(Node):
    """Publishes RViz markers for the synthetic world obstacles."""

    def __init__(self):
        super().__init__('world_visualizer')

        qos = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.marker_pub = self.create_publisher(
            MarkerArray, '/world/markers', qos
        )

        self.world = World()

        # Publish once and then periodically to ensure visibility
        self.timer = self.create_timer(5.0, self.publish_markers)
        self.publish_markers()

        self.get_logger().info('World Visualizer publishing ground truth obstacles')

    def publish_markers(self):
        """Create and publish markers for all world objects."""
        ma = MarkerArray()
        stamp = self.get_clock().now().to_msg()
        marker_id = 0

        # --- Ground plane ---
        ground = Marker()
        ground.header.stamp = stamp
        ground.header.frame_id = 'map'
        ground.ns = 'world_ground'
        ground.id = marker_id
        ground.type = Marker.CUBE
        ground.action = Marker.ADD
        ground.pose.position.x = 0.0
        ground.pose.position.y = 0.0
        ground.pose.position.z = -0.025
        ground.pose.orientation.w = 1.0
        ground.scale.x = 20.0
        ground.scale.y = 20.0
        ground.scale.z = 0.05
        ground.color = ColorRGBA(r=0.4, g=0.4, b=0.4, a=0.3)
        ma.markers.append(ground)
        marker_id += 1

        # --- Walls ---
        wall_color = ColorRGBA(r=0.6, g=0.6, b=0.7, a=0.4)
        for wall in self.world.walls:
            m = Marker()
            m.header.stamp = stamp
            m.header.frame_id = 'map'
            m.ns = 'world_walls'
            m.id = marker_id
            m.type = Marker.CUBE
            m.action = Marker.ADD

            cx = (wall.x1 + wall.x2) / 2.0
            cy = (wall.y1 + wall.y2) / 2.0
            cz = (wall.z_min + wall.z_max) / 2.0

            dx = wall.x2 - wall.x1
            dy = wall.y2 - wall.y1
            length = math.sqrt(dx * dx + dy * dy)
            yaw = math.atan2(dy, dx)

            m.pose.position.x = cx
            m.pose.position.y = cy
            m.pose.position.z = cz
            m.pose.orientation.z = math.sin(yaw / 2)
            m.pose.orientation.w = math.cos(yaw / 2)

            m.scale.x = max(length, 0.1)
            m.scale.y = wall.thickness
            m.scale.z = wall.z_max - wall.z_min

            m.color = wall_color
            ma.markers.append(m)
            marker_id += 1

        # --- Boxes ---
        box_color = ColorRGBA(r=0.8, g=0.5, b=0.2, a=0.5)
        for box in self.world.boxes:
            m = Marker()
            m.header.stamp = stamp
            m.header.frame_id = 'map'
            m.ns = 'world_boxes'
            m.id = marker_id
            m.type = Marker.CUBE
            m.action = Marker.ADD

            m.pose.position.x = box.cx
            m.pose.position.y = box.cy
            m.pose.position.z = box.cz
            m.pose.orientation.w = 1.0

            m.scale.x = box.sx * 2
            m.scale.y = box.sy * 2
            m.scale.z = box.sz * 2

            m.color = box_color
            ma.markers.append(m)
            marker_id += 1

        # --- Cylinders ---
        cyl_color = ColorRGBA(r=0.3, g=0.3, b=0.8, a=0.5)
        for cyl in self.world.cylinders:
            m = Marker()
            m.header.stamp = stamp
            m.header.frame_id = 'map'
            m.ns = 'world_cylinders'
            m.id = marker_id
            m.type = Marker.CYLINDER
            m.action = Marker.ADD

            m.pose.position.x = cyl.cx
            m.pose.position.y = cyl.cy
            m.pose.position.z = (cyl.z_min + cyl.z_max) / 2.0
            m.pose.orientation.w = 1.0

            m.scale.x = cyl.radius * 2
            m.scale.y = cyl.radius * 2
            m.scale.z = cyl.z_max - cyl.z_min

            m.color = cyl_color
            ma.markers.append(m)
            marker_id += 1

        self.marker_pub.publish(ma)


def main(args=None):
    rclpy.init(args=args)
    node = WorldVisualizerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
