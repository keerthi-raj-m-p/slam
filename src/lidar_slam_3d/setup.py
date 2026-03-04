from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'lidar_slam_3d'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*')),
    ],
    install_requires=['setuptools', 'numpy'],
    zip_safe=True,
    maintainer='keerthi',
    maintainer_email='keerthi@todo.todo',
    description='3D LiDAR SLAM with synthetic dataset generation and ICP mapping',
    license='MIT',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'slam_node = lidar_slam_3d.slam_node:main',
            'lidar_simulator = lidar_slam_3d.lidar_simulator_node:main',
            'occupancy_grid_mapper = lidar_slam_3d.occupancy_grid_node:main',
            'world_visualizer = lidar_slam_3d.world_visualizer_node:main',
        ],
    },
)
