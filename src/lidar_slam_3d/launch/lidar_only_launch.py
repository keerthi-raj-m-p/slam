"""
Launch file for running ONLY the LiDAR simulator (without SLAM).
Useful for inspecting the synthetic dataset.
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('lidar_slam_3d')
    rviz_config = os.path.join(pkg_share, 'config', 'slam_viz.rviz')

    trajectory_arg = DeclareLaunchArgument(
        'trajectory', default_value='figure8',
        description='Robot trajectory type: circle, figure8, square'
    )

    lidar_sim_node = Node(
        package='lidar_slam_3d',
        executable='lidar_simulator',
        name='lidar_simulator',
        output='screen',
        parameters=[{
            'scan_rate': 5.0,
            'h_res': 180,
            'v_res': 8,
            'max_range': 25.0,
            'noise_std': 0.02,
            'robot_speed': 0.5,
            'lidar_height': 1.0,
            'trajectory_type': LaunchConfiguration('trajectory'),
        }],
    )

    world_viz_node = Node(
        package='lidar_slam_3d',
        executable='world_visualizer',
        name='world_visualizer',
        output='screen',
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', rviz_config],
        output='screen',
    )

    return LaunchDescription([
        trajectory_arg,
        lidar_sim_node,
        world_viz_node,
        rviz_node,
    ])
