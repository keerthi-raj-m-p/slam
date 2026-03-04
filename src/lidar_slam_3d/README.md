# 3D LiDAR SLAM — ROS2 Humble

A complete **Simultaneous Localization and Mapping (SLAM)** system for ROS2 Humble that generates its own synthetic LiDAR dataset via ray-casting in a procedural 3D world.

## Architecture

```
┌─────────────────────┐     /lidar/points      ┌─────────────────┐
│  LiDAR Simulator    │ ──────────────────────> │   SLAM Node     │
│  (ray-cast world)   │     /odom              │  (ICP matching) │
│                     │ ──────────────────────> │                 │
└─────────────────────┘                         └────────┬────────┘
                                                         │ /slam/map
                                                         ▼
                                               ┌─────────────────────┐
                                               │ Occupancy Grid      │
                                               │ Mapper (3D voxels)  │
                                               └─────────────────────┘

┌─────────────────────┐
│ World Visualizer    │  → /world/markers (ground truth obstacles)
└─────────────────────┘
```

## Nodes

| Node | Description |
|------|-------------|
| `lidar_simulator` | Generates synthetic 3D LiDAR scans using ray-casting against a procedural warehouse environment. Publishes `PointCloud2` on `/lidar/points` and odometry. |
| `slam_node` | ICP-based 3D SLAM — matches consecutive scans and builds a global point cloud map. Publishes map, estimated path, and keyframe markers. |
| `occupancy_grid_mapper` | Converts the SLAM map into a 3D voxel occupancy grid with height-based coloring. |
| `world_visualizer` | Publishes RViz markers showing the ground-truth 3D world (walls, boxes, cylinders). |

## Synthetic World

The environment is a **20m × 20m × 3m warehouse** containing:
- 4 boundary walls + 3 interior partitions
- 9 boxes (crates, tables, shelves)
- 5 cylinders (pillars, barrels)
- Ground floor and ceiling

## Requirements

- ROS2 Humble
- Python 3.8+
- numpy

## Build

```bash
cd ~/ros_demo
source /opt/ros/humble/setup.bash
colcon build --packages-select lidar_slam_3d
source install/setup.bash
```

## Run

### Full SLAM system (with RViz):
```bash
ros2 launch lidar_slam_3d slam_launch.py
```

### LiDAR data only (no SLAM):
```bash
ros2 launch lidar_slam_3d lidar_only_launch.py
```

### Change trajectory:
```bash
ros2 launch lidar_slam_3d slam_launch.py trajectory:=circle
ros2 launch lidar_slam_3d slam_launch.py trajectory:=square
ros2 launch lidar_slam_3d slam_launch.py trajectory:=figure8
```

### Adjust parameters:
```bash
ros2 launch lidar_slam_3d slam_launch.py scan_rate:=10.0 robot_speed:=1.0
```

## Topics

| Topic | Type | Description |
|-------|------|-------------|
| `/lidar/points` | `sensor_msgs/PointCloud2` | Raw LiDAR scan (sensor frame) |
| `/odom` | `nav_msgs/Odometry` | Robot odometry |
| `/ground_truth/path` | `nav_msgs/Path` | Ground truth trajectory |
| `/slam/map` | `sensor_msgs/PointCloud2` | Accumulated SLAM map |
| `/slam/path` | `nav_msgs/Path` | SLAM estimated trajectory |
| `/slam/pose` | `geometry_msgs/PoseStamped` | Current SLAM pose |
| `/slam/keyframes` | `visualization_msgs/MarkerArray` | Keyframe positions |
| `/slam/occupancy_grid` | `visualization_msgs/MarkerArray` | 3D voxel grid |
| `/world/markers` | `visualization_msgs/MarkerArray` | Ground truth world |

## TF Tree

```
map → odom → base_link → lidar_link
```

## RViz Visualization

The included RViz config shows:
- **Green points**: Live LiDAR scan
- **Rainbow points**: Accumulated SLAM map (colored by height)
- **Colored cubes**: 3D occupancy grid
- **Cyan path**: Ground truth trajectory
- **Red path**: SLAM estimated trajectory
- **Green spheres**: Keyframe positions
- **Semi-transparent shapes**: Ground truth world obstacles
