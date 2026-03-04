"""
Synthetic 3D World Model
Builds a procedural 3D environment with walls, boxes, cylinders, and ramps.
The world is used to generate synthetic LiDAR point clouds via ray-casting.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class Box:
    """Axis-aligned 3D box obstacle."""
    cx: float  # center x
    cy: float  # center y
    cz: float  # center z
    sx: float  # half-size x
    sy: float  # half-size y
    sz: float  # half-size z


@dataclass
class Cylinder:
    """Vertical cylinder obstacle."""
    cx: float
    cy: float
    radius: float
    z_min: float
    z_max: float


@dataclass
class Wall:
    """Thin wall segment (box with very small thickness)."""
    x1: float
    y1: float
    x2: float
    y2: float
    z_min: float
    z_max: float
    thickness: float = 0.15


class World:
    """
    Procedural 3D world model for LiDAR simulation.
    Generates a warehouse-like environment with multiple obstacle types.
    """

    def __init__(self):
        self.boxes: List[Box] = []
        self.cylinders: List[Cylinder] = []
        self.walls: List[Wall] = []
        self._build_world()

    def _build_world(self):
        """Construct the synthetic environment."""
        # --- Outer boundary walls (20m x 20m room) ---
        room_half = 10.0
        wall_h = 3.0

        # North wall
        self.walls.append(Wall(-room_half, room_half, room_half, room_half, 0.0, wall_h))
        # South wall
        self.walls.append(Wall(-room_half, -room_half, room_half, -room_half, 0.0, wall_h))
        # East wall
        self.walls.append(Wall(room_half, -room_half, room_half, room_half, 0.0, wall_h))
        # West wall
        self.walls.append(Wall(-room_half, -room_half, -room_half, room_half, 0.0, wall_h))

        # --- Interior walls / partitions ---
        self.walls.append(Wall(-3.0, 2.0, 3.0, 2.0, 0.0, 2.5))
        self.walls.append(Wall(5.0, -4.0, 5.0, 4.0, 0.0, 2.5))
        self.walls.append(Wall(-7.0, -2.0, -4.0, -2.0, 0.0, 2.0))

        # --- Boxes (crates, tables, shelves) ---
        self.boxes.append(Box(2.0, 5.0, 0.5, 0.5, 0.5, 0.5))     # small crate
        self.boxes.append(Box(-5.0, 5.0, 0.75, 0.75, 0.75, 0.75)) # medium crate
        self.boxes.append(Box(7.0, -6.0, 1.0, 1.0, 1.0, 1.0))     # large crate
        self.boxes.append(Box(-2.0, -5.0, 0.5, 1.5, 0.3, 0.5))    # table
        self.boxes.append(Box(0.0, 7.0, 0.4, 0.4, 0.8, 0.4))      # thin pillar-like box
        self.boxes.append(Box(-6.0, -7.0, 0.6, 0.6, 0.6, 0.6))    # crate
        self.boxes.append(Box(4.0, -2.0, 0.3, 0.3, 0.3, 0.3))     # small box
        self.boxes.append(Box(8.0, 3.0, 0.8, 0.8, 0.5, 0.8))      # wide crate
        self.boxes.append(Box(-8.0, 0.0, 1.0, 0.5, 2.0, 0.5))     # shelf

        # --- Cylinders (pillars, barrels) ---
        self.cylinders.append(Cylinder(0.0, 0.0, 0.3, 0.0, 3.0))   # center pillar
        self.cylinders.append(Cylinder(3.0, -5.0, 0.4, 0.0, 1.2))  # barrel
        self.cylinders.append(Cylinder(-4.0, 3.0, 0.25, 0.0, 3.0)) # thin pillar
        self.cylinders.append(Cylinder(6.0, 7.0, 0.5, 0.0, 1.5))   # large barrel
        self.cylinders.append(Cylinder(-7.0, 7.0, 0.35, 0.0, 2.5)) # pillar

        # --- Ground plane is implicit at z=0 ---

    def ray_cast(self, origin: np.ndarray, direction: np.ndarray, max_range: float = 30.0) -> float:
        """
        Cast a ray from origin along direction, return distance to nearest hit.
        Returns max_range if no intersection found.
        """
        t_min = max_range

        # Check ground plane (z=0)
        if direction[2] < -1e-6:
            t_ground = -origin[2] / direction[2]
            if 0.01 < t_ground < t_min:
                hit = origin + t_ground * direction
                if abs(hit[0]) <= 10.0 and abs(hit[1]) <= 10.0:
                    t_min = t_ground

        # Check ceiling (z=3.0)
        if direction[2] > 1e-6:
            t_ceil = (3.0 - origin[2]) / direction[2]
            if 0.01 < t_ceil < t_min:
                hit = origin + t_ceil * direction
                if abs(hit[0]) <= 10.0 and abs(hit[1]) <= 10.0:
                    t_min = t_ceil

        # Check boxes
        for box in self.boxes:
            t = self._ray_box(origin, direction, box)
            if 0.01 < t < t_min:
                t_min = t

        # Check cylinders
        for cyl in self.cylinders:
            t = self._ray_cylinder(origin, direction, cyl)
            if 0.01 < t < t_min:
                t_min = t

        # Check walls
        for wall in self.walls:
            t = self._ray_wall(origin, direction, wall)
            if 0.01 < t < t_min:
                t_min = t

        return t_min

    def _ray_box(self, origin: np.ndarray, direction: np.ndarray, box: Box) -> float:
        """Ray-AABB intersection test."""
        bmin = np.array([box.cx - box.sx, box.cy - box.sy, box.cz - box.sz])
        bmax = np.array([box.cx + box.sx, box.cy + box.sy, box.cz + box.sz])

        t_near = -1e30
        t_far = 1e30

        for i in range(3):
            if abs(direction[i]) < 1e-9:
                if origin[i] < bmin[i] or origin[i] > bmax[i]:
                    return 1e30
            else:
                t1 = (bmin[i] - origin[i]) / direction[i]
                t2 = (bmax[i] - origin[i]) / direction[i]
                if t1 > t2:
                    t1, t2 = t2, t1
                t_near = max(t_near, t1)
                t_far = min(t_far, t2)
                if t_near > t_far or t_far < 0:
                    return 1e30

        return t_near if t_near > 0 else t_far

    def _ray_cylinder(self, origin: np.ndarray, direction: np.ndarray, cyl: Cylinder) -> float:
        """Ray-cylinder intersection (vertical axis only)."""
        ox = origin[0] - cyl.cx
        oy = origin[1] - cyl.cy
        dx = direction[0]
        dy = direction[1]

        a = dx * dx + dy * dy
        b = 2.0 * (ox * dx + oy * dy)
        c = ox * ox + oy * oy - cyl.radius * cyl.radius

        if abs(a) < 1e-12:
            return 1e30

        disc = b * b - 4.0 * a * c
        if disc < 0:
            return 1e30

        sqrt_disc = np.sqrt(disc)
        t1 = (-b - sqrt_disc) / (2.0 * a)
        t2 = (-b + sqrt_disc) / (2.0 * a)

        for t in [t1, t2]:
            if t > 0.01:
                z_hit = origin[2] + t * direction[2]
                if cyl.z_min <= z_hit <= cyl.z_max:
                    return t

        return 1e30

    def _ray_wall(self, origin: np.ndarray, direction: np.ndarray, wall: Wall) -> float:
        """Ray-wall intersection (treated as thin box)."""
        dx = wall.x2 - wall.x1
        dy = wall.y2 - wall.y1
        length = np.sqrt(dx * dx + dy * dy)
        if length < 1e-6:
            return 1e30

        # Normal direction
        nx = -dy / length
        ny = dx / length

        half_t = wall.thickness / 2.0

        # Create box from wall
        cx = (wall.x1 + wall.x2) / 2.0
        cy = (wall.y1 + wall.y2) / 2.0
        cz = (wall.z_min + wall.z_max) / 2.0

        # Half extents in wall-local frame
        half_len = length / 2.0
        half_h = (wall.z_max - wall.z_min) / 2.0

        # Transform ray to wall-local coordinates
        # Wall local axes: along wall (dx/L, dy/L), normal (nx, ny), z
        ax_x = dx / length
        ax_y = dy / length

        # Translate origin
        local_ox = (origin[0] - cx) * ax_x + (origin[1] - cy) * ax_y
        local_oy = (origin[0] - cx) * nx + (origin[1] - cy) * ny
        local_oz = origin[2] - cz

        local_dx = direction[0] * ax_x + direction[1] * ax_y
        local_dy = direction[0] * nx + direction[1] * ny
        local_dz = direction[2]

        # AABB test in local space
        bmin = np.array([-half_len, -half_t, -half_h])
        bmax = np.array([half_len, half_t, half_h])
        local_o = np.array([local_ox, local_oy, local_oz])
        local_d = np.array([local_dx, local_dy, local_dz])

        t_near = -1e30
        t_far = 1e30

        for i in range(3):
            if abs(local_d[i]) < 1e-9:
                if local_o[i] < bmin[i] or local_o[i] > bmax[i]:
                    return 1e30
            else:
                t1 = (bmin[i] - local_o[i]) / local_d[i]
                t2 = (bmax[i] - local_o[i]) / local_d[i]
                if t1 > t2:
                    t1, t2 = t2, t1
                t_near = max(t_near, t1)
                t_far = min(t_far, t2)
                if t_near > t_far or t_far < 0:
                    return 1e30

        return t_near if t_near > 0 else t_far

    def generate_scan(self, pose: np.ndarray, yaw: float,
                      h_fov: float = 2 * np.pi, v_fov_range: Tuple[float, float] = (-0.4, 0.4),
                      h_res: int = 360, v_res: int = 16,
                      max_range: float = 25.0, noise_std: float = 0.02
                      ) -> np.ndarray:
        """
        Generate a synthetic 3D LiDAR scan from a given pose.
        
        Args:
            pose: [x, y, z] sensor position
            yaw: heading angle in radians
            h_fov: horizontal field of view (default 360 degrees)
            v_fov_range: (min, max) vertical angle in radians
            h_res: number of horizontal rays
            v_res: number of vertical rings
            max_range: maximum detection range
            noise_std: Gaussian noise standard deviation on distance
            
        Returns:
            Nx4 array of [x, y, z, intensity] points in sensor frame
        """
        origin = np.array(pose, dtype=np.float64)
        points = []

        h_angles = np.linspace(0, h_fov, h_res, endpoint=False)
        v_angles = np.linspace(v_fov_range[0], v_fov_range[1], v_res)

        cos_yaw = np.cos(yaw)
        sin_yaw = np.sin(yaw)

        for v_angle in v_angles:
            cos_v = np.cos(v_angle)
            sin_v = np.sin(v_angle)
            for h_angle in h_angles:
                # Direction in sensor frame
                dx_s = cos_v * np.cos(h_angle)
                dy_s = cos_v * np.sin(h_angle)
                dz_s = sin_v

                # Rotate by yaw to world frame
                dx_w = cos_yaw * dx_s - sin_yaw * dy_s
                dy_w = sin_yaw * dx_s + cos_yaw * dy_s
                dz_w = dz_s

                direction = np.array([dx_w, dy_w, dz_w])
                dist = self.ray_cast(origin, direction, max_range)

                if dist < max_range - 0.1:
                    # Add noise
                    dist += np.random.normal(0, noise_std)
                    dist = max(0.1, dist)

                    # Point in sensor frame
                    px = dist * dx_s
                    py = dist * dy_s
                    pz = dist * dz_s

                    # Intensity based on distance (inverse square falloff)
                    intensity = min(1.0, 5.0 / (dist * dist + 1.0))

                    points.append([px, py, pz, intensity])

        if len(points) == 0:
            return np.zeros((0, 4), dtype=np.float32)

        return np.array(points, dtype=np.float32)
