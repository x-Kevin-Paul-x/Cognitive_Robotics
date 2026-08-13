import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple
import logging

import numpy as np
import pybullet as p

# Import configuration
import config

# Set up logging
logger = logging.getLogger(__name__)


@dataclass
class Waypoint:
    position: Tuple[float, float, float]
    orientation: Tuple[float, float, float, float]


class PathPlanner:
    """Lightweight, collision-aware waypoint planner for a simple pick-and-place arm.

    Features:
    - Prioritizes objects in clusters by picking edge/less-occluded items first
    - Computes a conservative safe-Z approach/retreat corridor to avoid collisions
    - Chooses grasp yaw to face away from nearest obstacles for better clearance
    - Produces smooth waypoint sequences for non-teleporting motion
    """

    def __init__(self, robot_id: int, end_effector_index: int,
                 table_height: float = None,
                 nominal_clearance: float = None):
        self.robot_id = robot_id
        self.ee_index = end_effector_index
        self.obstacle_ids: List[int] = []
        self.table_height = table_height if table_height is not None else config.TABLE_HEIGHT
        self.nominal_clearance = nominal_clearance if nominal_clearance is not None else config.NOMINAL_CLEARANCE
        logger.debug(f"PathPlanner initialized with table_height={self.table_height}, clearance={self.nominal_clearance}")

    # ----------------------------- Utilities -----------------------------
    @staticmethod
    def _to_np(v: Sequence[float]) -> np.ndarray:
        return np.array(v, dtype=float)

    @staticmethod
    def _dist(a: Sequence[float], b: Sequence[float]) -> float:
        return float(np.linalg.norm(PathPlanner._to_np(a) - PathPlanner._to_np(b)))

    @staticmethod
    def _default_orientation() -> Tuple[float, float, float, float]:
        # Gripper pointing down: roll=0, pitch=pi/2, yaw=0
        return p.getQuaternionFromEuler([0.0, math.pi / 2.0, 0.0])

    # ----------------------------- Obstacles -----------------------------
    def register_obstacles(self, body_ids: List[int]) -> None:
        self.obstacle_ids = list(body_ids)

    def _max_obstacle_height_near_path(self, a_xy: Tuple[float, float], b_xy: Tuple[float, float],
                                       radius: float = None) -> float:
        """Estimate max obstacle top height near the straight XY corridor from a to b.

        Very conservative: checks obstacle base Z + a cube height margin if centroid near segment.
        Increased radius for better clearance.
        """
        if radius is None:
            radius = config.OBSTACLE_RADIUS
            
        if not self.obstacle_ids:
            return self.table_height

        ax, ay = a_xy
        bx, by = b_xy
        seg = np.array([bx - ax, by - ay])
        seg_len2 = float(np.dot(seg, seg)) + 1e-8

        def point_seg_dist(px: float, py: float) -> float:
            ap = np.array([px - ax, py - ay])
            t = np.clip(float(np.dot(ap, seg) / seg_len2), 0.0, 1.0)
            closest = np.array([ax, ay]) + t * seg
            return float(np.linalg.norm(np.array([px, py]) - closest))

        max_h = self.table_height
        for oid in self.obstacle_ids:
            try:
                pos, _ = p.getBasePositionAndOrientation(oid)
            except Exception:
                continue
            px, py, pz = pos
            if point_seg_dist(px, py) <= radius:
                # Add a buffer margin for safety using config
                top = max(pz + config.OBSTACLE_HEIGHT_MARGIN, self.table_height)
                max_h = max(max_h, top)
        return max_h

    # ------------------------ Object Prioritization -----------------------
    def prioritize_objects(self, detected_objects) -> List:
        """Sort objects to pick: prefer less-clustered and nearer to robot base.

        detected_objects: list of objects with .position, .color, .confidence
        """
        if not detected_objects:
            return []

        positions = [self._to_np(o.position) for o in detected_objects]

        # Neighbor count within radius to estimate clustering
        neighbor_radius = 0.12  # Slightly larger for better clustering detection
        nbr_counts: List[int] = []
        for i, pi in enumerate(positions):
            count = 0
            for j, pj in enumerate(positions):
                if i == j:
                    continue
                if np.linalg.norm(pi[:2] - pj[:2]) < neighbor_radius:
                    count += 1
            nbr_counts.append(count)

        # Distance to robot base [0,0]
        base_xy = np.array([0.0, 0.0])
        dists = [float(np.linalg.norm(p[:2] - base_xy)) for p in positions]

        # Sort by: fewer neighbors, nearer, higher confidence, larger area if available
        def sort_key(idx: int):
            o = detected_objects[idx]
            area = getattr(o, 'area', 0.0)
            # Prioritize isolated objects first, then by proximity and confidence
            return (nbr_counts[idx], dists[idx], -o.confidence, -area)

        order = sorted(range(len(detected_objects)), key=sort_key)
        return [detected_objects[i] for i in order]

    # ------------------------- Grasp Angle Choice -------------------------
    def calculate_optimal_grasp_angle(self, target_pos: Sequence[float]) -> float:
        """Choose a gripper yaw that points away from nearest obstacles for clearance.

        Returns yaw angle (radians) around Z.
        """
        tx, ty, tz = target_pos
        target_xy = np.array([tx, ty])

        # Aggregate obstacle XY positions
        obs_xy: List[np.ndarray] = []
        for oid in self.obstacle_ids:
            try:
                pos, _ = p.getBasePositionAndOrientation(oid)
            except Exception:
                continue
            obs_xy.append(np.array(pos[:2]))

        eff_state = p.getLinkState(self.robot_id, self.ee_index, computeForwardKinematics=True)
        eff_pos = np.array(eff_state[4][:2])

        base_vec = target_xy - eff_pos
        base_norm = np.linalg.norm(base_vec)
        if base_norm < 1e-6:
            base_vec = np.array([1.0, 0.0])
            base_norm = 1.0

        base_dir = base_vec / base_norm
        base_yaw = float(math.atan2(base_dir[1], base_dir[0]))

        if not obs_xy:
            return base_yaw

        # Compute a repulsive vector from nearby obstacles
        repulse = np.zeros(2)
        for o in obs_xy:
            v = target_xy - o
            r2 = float(np.dot(v, v)) + 1e-6
            if r2 < (0.25 ** 2):  # consider neighbors within 25 cm
                repulse += v / (r2 ** 0.5)  # Smoother repulsion

        perp_dir = np.array([-base_dir[1], base_dir[0]])
        lateral_bias = float(np.dot(repulse, perp_dir))

        bias_gain = 0.2
        max_bias = math.radians(20.0)
        delta_yaw = max(-max_bias, min(max_bias, bias_gain * lateral_bias))

        return base_yaw + delta_yaw

    # --------------------------- Path Generation --------------------------
    def plan_path(self,
                  start_pos: Sequence[float],
                  goal_pos: Sequence[float],
                  target_orn: Optional[Tuple[float, float, float, float]] = None,
                  waypoint_density: int = 5) -> List[Waypoint]:
        """Plan a conservative, smooth approach via safe-Z corridor.

        - Lift to safe Z if needed
        - Travel in XY at safe Z
        - Descend to goal
        """
        if target_orn is None:
            target_orn = self._default_orientation()

        sx, sy, sz = start_pos
        gx, gy, gz = goal_pos

        # Compute safe Z above any nearby obstacles along the XY path
        corridor_h = self._max_obstacle_height_near_path((sx, sy), (gx, gy))
        safe_z = max(self.table_height + self.nominal_clearance, corridor_h + 0.16)
        safe_z = max(safe_z, sz, gz, 0.24)  # Ensure reasonable minimum height

        # Build via points: start -> start@safeZ -> goal@safeZ -> goal
        via = [
            (sx, sy, sz),
            (sx, sy, safe_z),
            (gx, gy, safe_z),
            (gx, gy, gz),
        ]

        # Convert to smooth interpolated waypoints
        waypoints: List[Waypoint] = []
        for i in range(len(via) - 1):
            a = np.array(via[i], dtype=float)
            b = np.array(via[i + 1], dtype=float)
            seg_len = float(np.linalg.norm(b - a))
            # Determine number of interpolation steps based on length and density
            # More waypoints for smoother motion
            steps = max(3, int(math.ceil(seg_len / 0.025)) * max(1, waypoint_density))
            for t in np.linspace(0.0, 1.0, steps, endpoint=False if i < len(via) - 2 else True):
                pos = tuple((1 - t) * a + t * b)
                waypoints.append(Waypoint(position=pos, orientation=target_orn))

        return waypoints
