"""
Main launch file for the 3D LiDAR SLAM project.
Launches all nodes: LiDAR simulator, SLAM, occupancy grid mapper,
world visualizer, and RViz2.
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('lidar_slam_3d')
    rviz_config = os.path.join(pkg_share, 'config', 'slam_viz.rviz')

    # Launch arguments
    trajectory_arg = DeclareLaunchArgument(
        'trajectory', default_value='figure8',
        description='Robot trajectory type: circle, figure8, square'
    )
    scan_rate_arg = DeclareLaunchArgument(
        'scan_rate', default_value='5.0',
        description='LiDAR scan rate in Hz'
    )
    robot_speed_arg = DeclareLaunchArgument(
        'robot_speed', default_value='0.5',
        description='Robot speed in m/s'
    )

    # LiDAR Simulator Node
    lidar_sim_node = Node(
        package='lidar_slam_3d',
        executable='lidar_simulator',
        name='lidar_simulator',
        output='screen',
        parameters=[{
            'scan_rate': LaunchConfiguration('scan_rate'),
            'h_res': 180,
            'v_res': 8,
            'max_range': 25.0,
            'noise_std': 0.02,
            'robot_speed': LaunchConfiguration('robot_speed'),
            'lidar_height': 1.0,
            'trajectory_type': LaunchConfiguration('trajectory'),
        }],
    )

    # SLAM Node
    slam_node = Node(
        package='lidar_slam_3d',
        executable='slam_node',
        name='slam_node',
        output='screen',
        parameters=[{
            'map_voxel_size': 0.2,
            'max_map_points': 500000,
            'icp_max_iter': 25,
            'icp_max_corr_dist': 2.0,
            'keyframe_dist': 0.5,
            'keyframe_angle': 0.3,
        }],
    )

    # Occupancy Grid Mapper
    occupancy_node = Node(
        package='lidar_slam_3d',
        executable='occupancy_grid_mapper',
        name='occupancy_grid_mapper',
        output='screen',
        parameters=[{
            'voxel_size': 0.4,
            'min_points_per_voxel': 3,
            'z_color_min': 0.0,
            'z_color_max': 3.0,
            'publish_rate': 1.0,
        }],
    )

    # World Visualizer
    world_viz_node = Node(
        package='lidar_slam_3d',
        executable='world_visualizer',
        name='world_visualizer',
        output='screen',
    )

    # RViz2
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', rviz_config],
        output='screen',
    )

    return LaunchDescription([
        trajectory_arg,
        scan_rate_arg,
        robot_speed_arg,
        LogInfo(msg='=== Starting 3D LiDAR SLAM System ==='),
        lidar_sim_node,
        slam_node,
        occupancy_node,
        world_viz_node,
        rviz_node,
    ])
