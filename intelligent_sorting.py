import pybullet as p
import pybullet_data
import time
import math
import os
import random
import numpy as np
import logging
from vision_intelligence import VisionSystem, DetectedObject
from path_planning import PathPlanner

# Import configuration
import config

# Set up logging
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Use config for simulation step
SIM_STEP = config.SIM_TIMESTEP


def wait_steps(steps):
    for _ in range(steps):
        p.stepSimulation()
        time.sleep(SIM_STEP)


def refresh_cube_states(cubes):
    for cube in cubes:
        try:
            pos, _ = p.getBasePositionAndOrientation(cube['id'])
        except p.error:
            continue
        cube['position'] = list(pos)


def resolve_cube_id(obj, cubes):
    cube_ids = {cube['id'] for cube in cubes}
    hinted_id = getattr(obj, 'body_id', None)
    if hinted_id in cube_ids:
        return hinted_id

    best_id = None
    best_dist = float('inf')
    for cube in cubes:
        pos = cube.get('position')
        if not pos:
            continue
        dist = math.dist(pos[:2], obj.position[:2])
        if dist < best_dist:
            best_dist = dist
            best_id = cube['id']

    if best_id is None or best_dist > 0.15:
        return None
    return best_id


def get_finger_indices(joint_info):
    return [
        joint_info['gripper_base_to_left_finger']['index'],
        joint_info['gripper_base_to_right_finger']['index'],
    ]


def has_firm_grasp(robot_id, finger_indices, cube_id, min_contacts=1):
    if cube_id is None:
        return False

    contact_count = 0
    for idx in finger_indices:
        contact_count += len(p.getContactPoints(
            bodyA=robot_id,
            linkIndexA=idx,
            bodyB=cube_id
        ))

    contact_count += len(p.getContactPoints(
        bodyA=robot_id,
        linkIndexA=-1,
        bodyB=cube_id
    ))

    return contact_count >= min_contacts


def attach_to_gripper(robot_id, end_effector_index, cube_id):
    return p.createConstraint(
        parentBodyUniqueId=robot_id,
        parentLinkIndex=end_effector_index,
        childBodyUniqueId=cube_id,
        childLinkIndex=-1,
        jointType=p.JOINT_FIXED,
        jointAxis=[0, 0, 0],
        parentFramePosition=[0, 0, 0.05],
        childFramePosition=[0, 0, 0]
    )


def build_grasp_orientation(yaw):
    # Combine a yaw about world Z with a fixed top-down pitch.
    yaw_q = p.getQuaternionFromEuler([0.0, 0.0, yaw])
    top_down_q = p.getQuaternionFromEuler([0.0, math.pi / 2.0, 0.0])
    _, combined = p.multiplyTransforms([0, 0, 0], yaw_q, [0, 0, 0], top_down_q)
    return combined


def draw_gripper_vectors(robot_id, finger_indices, cube_pos=None, end_effector_index=None,
                         length=0.08, life_time=0.8):
    left_idx, right_idx = finger_indices
    left_state = p.getLinkState(robot_id, left_idx, computeForwardKinematics=True)
    right_state = p.getLinkState(robot_id, right_idx, computeForwardKinematics=True)

    left_pos = np.array(left_state[4])
    right_pos = np.array(right_state[4])
    base_pos = None
    axis = right_pos - left_pos
    axis_norm = np.linalg.norm(axis)
    if axis_norm < 1e-6:
        axis_dir = np.array([1.0, 0.0, 0.0])
    else:
        axis_dir = axis / axis_norm

    debug_ids = []
    debug_ids.append(p.addUserDebugLine(left_pos.tolist(), (left_pos + axis_dir * length).tolist(), [1, 0.3, 0], 2, life_time))
    debug_ids.append(p.addUserDebugLine(right_pos.tolist(), (right_pos - axis_dir * length).tolist(), [1, 0.3, 0], 2, life_time))

    mid = (left_pos + right_pos) * 0.5
    debug_ids.append(p.addUserDebugLine(mid.tolist(), (mid + axis_dir * length).tolist(), [0, 0.8, 1], 2, life_time))

    if cube_pos is not None:
        cube_np = np.array(cube_pos, dtype=float)
        if end_effector_index is not None:
            ee_state = p.getLinkState(robot_id, end_effector_index, computeForwardKinematics=True)
            base_pos = np.array(ee_state[4])
            debug_ids.append(p.addUserDebugLine(base_pos.tolist(), cube_np.tolist(), [0, 1, 0], 1.5, life_time))
        debug_ids.append(p.addUserDebugLine(left_pos.tolist(), cube_np.tolist(), [1, 0, 0], 1.5, life_time))
        debug_ids.append(p.addUserDebugLine(right_pos.tolist(), cube_np.tolist(), [0, 0, 1], 1.5, life_time))

    return debug_ids, left_pos, right_pos, base_pos


def clear_debug_items(debug_ids):
    for debug_id in debug_ids:
        try:
            p.removeUserDebugItem(debug_id)
        except p.error:
            pass


def analyze_grip_alignment(left_pos, right_pos, cube_pos, margin=0.005, radial_tol=0.012):
    left = np.array(left_pos, dtype=float)
    right = np.array(right_pos, dtype=float)
    cube = np.array(cube_pos, dtype=float)
    axis = right - left
    axis_len = np.linalg.norm(axis)
    if axis_len < 1e-6:
        return False, np.array([1.0, 0.0, 0.0]), 0.0, float('inf'), axis_len, 0.0, 0.0

    axis_dir = axis / axis_len
    mid = (left + right) * 0.5
    rel = cube - mid
    along = float(np.dot(rel, axis_dir))
    radial_vec = rel - along * axis_dir
    radial_dist = float(np.linalg.norm(radial_vec))

    inside = abs(along) <= (axis_len * 0.5 - margin) and radial_dist <= radial_tol

    forward_dir = np.cross(axis_dir, np.array([0.0, 0.0, 1.0]))
    forward_xy = forward_dir[:2]
    forward_norm = np.linalg.norm(forward_xy)
    cube_xy = (cube - mid)[:2]
    cube_norm = np.linalg.norm(cube_xy)
    if forward_norm < 1e-6 or cube_norm < 1e-6:
        facing_dot = 1.0
        facing_cross = 0.0
    else:
        forward_xy = forward_xy / forward_norm
        cube_xy = cube_xy / cube_norm
        facing_dot = float(np.clip(np.dot(forward_xy, cube_xy), -1.0, 1.0))
        facing_cross = float(forward_xy[0] * cube_xy[1] - forward_xy[1] * cube_xy[0])

    return inside, axis_dir, along, radial_dist, axis_len, facing_dot, facing_cross

def setup_simulation():
    """Sets up the PyBullet simulation environment with better physics."""
    logger.info("Setting up simulation environment...")
    physicsClient = p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, config.GRAVITY)
    
    # Better physics parameters for more stable simulation
    p.setPhysicsEngineParameter(
        fixedTimeStep=config.SIM_TIMESTEP,
        numSolverIterations=config.SOLVER_ITERATIONS,
        enableConeFriction=True,
        contactBreakingThreshold=0.001
    )
    
    # Load ground plane
    plane_id = p.loadURDF("plane.urdf")
    p.changeDynamics(plane_id, -1, 
                    lateralFriction=config.GROUND_LATERAL_FRICTION, 
                    restitution=config.GROUND_RESTITUTION)
    
    # Add better lighting
    p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1)
    
    logger.info("Simulation environment ready")
    return physicsClient

def load_robot(base_path):
    """Load the robotic arm."""
    logger.info("Loading robot arm...")
    arm_start_pos = config.ARM_START_POS
    arm_start_orientation = p.getQuaternionFromEuler(config.ARM_START_ORIENTATION)
    robot_id = p.loadURDF(
        os.path.join(base_path, "arm.urdf"), 
        arm_start_pos, 
        arm_start_orientation, 
        useFixedBase=1
    )
    logger.info(f"Robot loaded (id={robot_id})")
    return robot_id

def create_colored_cubes(num_each_color=1):
    """Create 3 colored cubes evenly spaced in workspace with better physics."""
    logger.info("Creating colored cubes...")
    cubes = []
    colors = config.COLOR_RGBA
    
    # Use spawn positions from config
    evenly_spaced_positions = config.CUBE_SPAWN_POSITIONS
    
    # Randomize which color goes to which position to avoid a fixed layout
    color_items = list(colors.items())
    random.shuffle(color_items)
    for idx, (color_name, rgba) in enumerate(color_items):
        x, y, z = evenly_spaced_positions[idx]

        # Load cube with better physics properties from config
        cube_id = p.loadURDF("cube.urdf", [x, y, z], globalScaling=config.CUBE_SCALE)

        # Better dynamics for stable grasping
        p.changeDynamics(
            cube_id, -1,
            mass=config.CUBE_MASS,
            lateralFriction=config.CUBE_LATERAL_FRICTION,
            spinningFriction=config.CUBE_SPINNING_FRICTION,
            restitution=config.CUBE_RESTITUTION
        )

        # Change color
        p.changeVisualShape(cube_id, -1, rgbaColor=rgba)

        cubes.append({
            'id': cube_id,
            'color': color_name,
            'position': [x, y, z]
        })

        logger.info(f"Created {color_name} cube at ({x:.2f}, {y:.2f}, {z:.2f})")
    
    return cubes

def create_target_bases():
    """Create bigger colored target bases closer to the arm."""
    logger.info("Creating target bases...")
    bases = []
    
    # Build base configs from the centralized config module
    base_configs = {}
    for color_name, pos in config.BASE_LOCATIONS.items():
        base_configs[color_name] = {
            'pos': [pos[0], pos[1], config.BASE_HEIGHT / 2],
            'color': config.COLOR_RGBA[color_name]
        }
    
    for color_name, base_cfg in base_configs.items():
        # Create bigger cylinder as base using config values
        visual_shape = p.createVisualShape(
            shapeType=p.GEOM_CYLINDER,
            radius=config.BASE_RADIUS,
            length=config.BASE_HEIGHT,
            rgbaColor=base_cfg['color']
        )
        collision_shape = p.createCollisionShape(
            shapeType=p.GEOM_CYLINDER,
            radius=config.BASE_RADIUS,
            height=config.BASE_HEIGHT
        )
        
        base_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=collision_shape,
            baseVisualShapeIndex=visual_shape,
            basePosition=base_cfg['pos']
        )
        
        bases.append({
            'id': base_id,
            'color': color_name,
            'position': base_cfg['pos']
        })
        
        logger.info(f"Created {color_name} base at {base_cfg['pos']}")
    
    return bases

def move_through_waypoints(robot_id, end_effector_index, waypoints, joint_info):
    """Move through a series of waypoints with smooth motion."""
    arm_joint_names = sorted([
        name for name, j in joint_info.items()
        if j['type'] == p.JOINT_REVOLUTE
    ], key=lambda n: joint_info[n]['index'])

    num_joints = p.getNumJoints(robot_id)
    joint_damping = [0.01] * num_joints
    
    for idx, waypoint in enumerate(waypoints):
        current_joint_states = [
            p.getJointState(robot_id, joint_info[name]['index'])[0]
            for name in arm_joint_names
        ]
        joint_poses = p.calculateInverseKinematics(
            robot_id, end_effector_index,
            waypoint.position,
            waypoint.orientation,
            jointDamping=joint_damping,
            restPoses=current_joint_states,
            maxNumIterations=200,
            residualThreshold=.005  # Tighter tolerance
        )
        
        # Apply smoother motion with velocity control
        for name in arm_joint_names:
            target_index = joint_info[name]['index']
            p.setJointMotorControl2(
                bodyIndex=robot_id,
                jointIndex=target_index,
                controlMode=p.POSITION_CONTROL,
                targetPosition=joint_poses[target_index],
                force=500,
                maxVelocity=2.0  # Limit speed for stability
            )
        
        # Variable dwell based on waypoint index (slower near endpoints)
        steps = 30 if idx < 3 or idx > len(waypoints) - 4 else 15
        wait_steps(steps)

def set_gripper(robot_id, joint_info, open_gripper):
    """Open or close gripper with better control."""
    left_finger = joint_info['gripper_base_to_left_finger']['index']
    right_finger = joint_info['gripper_base_to_right_finger']['index']
    
    target_pos = config.GRIPPER_OPEN_POS if open_gripper else config.GRIPPER_CLOSE_POS
    force = config.GRIPPER_OPEN_FORCE if open_gripper else config.GRIPPER_CLOSE_FORCE
    
    p.setJointMotorControl2(robot_id, left_finger, p.POSITION_CONTROL, 
                           targetPosition=target_pos, force=force, 
                           maxVelocity=config.GRIPPER_MAX_VELOCITY)
    p.setJointMotorControl2(robot_id, right_finger, p.POSITION_CONTROL, 
                            targetPosition=target_pos, force=force, 
                            maxVelocity=config.GRIPPER_MAX_VELOCITY)
    
    # More time for gripper action
    wait_steps(config.GRIPPER_SETTLE_STEPS)

def get_joint_info(robot_id):
    """Get joint information."""
    num_joints = p.getNumJoints(robot_id)
    joint_info = {}
    for i in range(num_joints):
        info = p.getJointInfo(robot_id, i)
        joint_info[info[1].decode('utf-8')] = {
            'index': info[0],
            'type': info[2],
            'lower_limit': info[8],
            'upper_limit': info[9],
        }
    return joint_info

def get_end_effector_link_index(robot_id):
    """Find end effector link index."""
    num_joints = p.getNumJoints(robot_id)
    for i in range(num_joints):
        info = p.getJointInfo(robot_id, i)
        if info[12].decode('utf-8') == 'gripper_base_link':
            return i
    return -1


def sort_single_object(robot_id, joint_info, planner, vision, obj, cubes, base_ids, end_effector_index):
    refresh_cube_states(cubes)
    target_cube_id = resolve_cube_id(obj, cubes)

    if target_cube_id is None:
        print("  ! Could not match detection to a cube; skipping.")
        planner.register_obstacles([c['id'] for c in cubes] + base_ids)
        return False

    finger_indices = get_finger_indices(joint_info)
    hover_pad = 0.16
    constraint_id = None

    # Deterministic offsets help recover from pose estimation errors without randomness
    attempt_offsets = [(0.0, 0.0)]
    offset_radius = 0.015
    for shift_idx in range(5):
        angle = (2 * math.pi / 3.0) * shift_idx
        attempt_offsets.append((offset_radius * math.cos(angle), offset_radius * math.sin(angle)))

    for attempt, (dx, dy) in enumerate(attempt_offsets, start=1):
        refresh_cube_states(cubes)
        cube_entry = next((c for c in cubes if c['id'] == target_cube_id), None)
        if cube_entry is None:
            print("  ! Cube no longer available in scene.")
            planner.register_obstacles([c['id'] for c in cubes] + base_ids)
            return False

        cube_pos, _ = p.getBasePositionAndOrientation(target_cube_id)
        cube_entry['position'] = list(cube_pos)
        grasp_height = cube_pos[2] + 0.0008
        approach_top = (cube_pos[0] + dx, cube_pos[1] + dy, cube_pos[2] + hover_pad)
        grasp_pos = (cube_pos[0], cube_pos[1], grasp_height)

        base_yaw = planner.calculate_optimal_grasp_angle(cube_pos)
        target_orn = build_grasp_orientation(base_yaw)

        planner.register_obstacles([
            c['id'] for c in cubes if c['id'] != target_cube_id
        ] + base_ids)

        ee_state = p.getLinkState(robot_id, end_effector_index)
        approach_path = planner.plan_path(ee_state[0], approach_top, target_orn)
        move_through_waypoints(robot_id, end_effector_index, approach_path, joint_info)

        descent_path = planner.plan_path(approach_top, grasp_pos, target_orn, waypoint_density=4)
        move_through_waypoints(robot_id, end_effector_index, descent_path, joint_info)

        cube_pos_current, _ = p.getBasePositionAndOrientation(target_cube_id)
        debug_ids, left_pos, right_pos, base_pos = draw_gripper_vectors(
            robot_id, finger_indices, cube_pos_current, end_effector_index)
        clear_debug_items(debug_ids)

        cube_pos = cube_pos_current

        deep_z = max(planner.table_height + 0.0008, cube_pos[2] - 0.0025)
        if deep_z < grasp_pos[2] - 1e-4:
            deep_pos = (cube_pos[0], cube_pos[1], deep_z)
            deep_path = planner.plan_path(grasp_pos, deep_pos, target_orn, waypoint_density=2)
            move_through_waypoints(robot_id, end_effector_index, deep_path, joint_info)
            grasp_pos = deep_pos

        wait_steps(30)

        print(f"  Grasp attempt {attempt}...")
        set_gripper(robot_id, joint_info, open_gripper=False)
        wait_steps(60)

        if not has_firm_grasp(robot_id, finger_indices, target_cube_id):
            settle_height = max(cube_pos[2] + 0.0005, grasp_pos[2] - 0.008)
            if settle_height < grasp_pos[2] - 1e-3:
                settle_pos = (grasp_pos[0], grasp_pos[1], settle_height)
                settle_path = planner.plan_path(grasp_pos, settle_pos, target_orn, waypoint_density=2)
                move_through_waypoints(robot_id, end_effector_index, settle_path, joint_info)
                wait_steps(45)

        if not has_firm_grasp(robot_id, finger_indices, target_cube_id):
            print("    ! Poor contact detected; retrying with offset.")
            set_gripper(robot_id, joint_info, open_gripper=True)
            retreat_path = planner.plan_path(grasp_pos, approach_top, target_orn, waypoint_density=2)
            move_through_waypoints(robot_id, end_effector_index, retreat_path, joint_info)
            continue

        constraint_id = attach_to_gripper(robot_id, end_effector_index, target_cube_id)

        lift_target = (cube_pos[0], cube_pos[1], cube_pos[2] + hover_pad)
        lift_path = planner.plan_path(grasp_pos, lift_target, target_orn, waypoint_density=3)
        move_through_waypoints(robot_id, end_effector_index, lift_path, joint_info)
        wait_steps(45)

        cube_pos_after, _ = p.getBasePositionAndOrientation(target_cube_id)
        if cube_pos_after[2] < cube_pos[2] + 0.02:
            print("    ! Object slipped while lifting; retrying.")
            p.removeConstraint(constraint_id)
            constraint_id = None
            set_gripper(robot_id, joint_info, open_gripper=True)
            wait_steps(30)
            ee_state_retry = p.getLinkState(robot_id, end_effector_index)
            reset_path = planner.plan_path(ee_state_retry[0], approach_top, target_orn, waypoint_density=3)
            move_through_waypoints(robot_id, end_effector_index, reset_path, joint_info)
            continue

        break
    else:
        set_gripper(robot_id, joint_info, open_gripper=True)
        planner.register_obstacles([c['id'] for c in cubes] + base_ids)
        return False

    if constraint_id is None:
        set_gripper(robot_id, joint_info, open_gripper=True)
        planner.register_obstacles([c['id'] for c in cubes] + base_ids)
        return False

    target_base_pos = vision.get_base_location(obj.color)
    above_base = (target_base_pos[0], target_base_pos[1], target_base_pos[2] + hover_pad - 0.03)

    ee_state = p.getLinkState(robot_id, end_effector_index)
    transport_path = planner.plan_path(ee_state[0], above_base, target_orn)
    move_through_waypoints(robot_id, end_effector_index, transport_path, joint_info)

    place_pos = (target_base_pos[0], target_base_pos[1], target_base_pos[2] + 0.03)
    place_path = planner.plan_path(above_base, place_pos, target_orn, waypoint_density=4)
    move_through_waypoints(robot_id, end_effector_index, place_path, joint_info)

    print("  Placing cube...")
    p.removeConstraint(constraint_id)
    set_gripper(robot_id, joint_info, open_gripper=True)
    wait_steps(90)

    retreat_path = planner.plan_path(place_pos, above_base, target_orn, waypoint_density=3)
    move_through_waypoints(robot_id, end_effector_index, retreat_path, joint_info)

    refresh_cube_states(cubes)
    placed_entry = next((c for c in cubes if c['id'] == target_cube_id), None)
    if placed_entry is None:
        cube_pos_final, _ = p.getBasePositionAndOrientation(target_cube_id)
    else:
        cube_pos_final = placed_entry['position']

    dist_to_base = math.dist(cube_pos_final[:2], target_base_pos[:2])
    if dist_to_base > 0.12:
        print(f"  ! Cube landed {dist_to_base:.2f}m away from base center.")
        planner.register_obstacles([c['id'] for c in cubes] + base_ids)
        return False

    cubes[:] = [c for c in cubes if c['id'] != target_cube_id]
    planner.register_obstacles([c['id'] for c in cubes] + base_ids)
    print("  ✓ Placement verified.")
    return True

def main():
    """Main intelligent sorting simulation."""
    # Setup
    client = setup_simulation()
    
    if not os.path.exists("screenshots"):
        os.makedirs("screenshots")
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Load assets
    robot_id = load_robot(script_dir)
    cubes = create_colored_cubes(num_each_color=1)  # Just 3 cubes total
    bases = create_target_bases()
    
    end_effector_index = get_end_effector_link_index(robot_id)
    joint_info = get_joint_info(robot_id)
    
    # Initialize intelligent systems
    vision = VisionSystem()
    planner = PathPlanner(robot_id, end_effector_index)
    
    # Register bases as obstacles (don't collide with them)
    base_ids = [base['id'] for base in bases]
    planner.register_obstacles(base_ids)
    
    try:
        print("\n=== STARTING INTELLIGENT SORTING ===\n")
        
        # Step 1: Scan and detect objects (multiple scans for better coverage)
        print("Scanning workspace...")
        # Allow physics to settle before scanning
        for _ in range(240):
            p.stepSimulation()
            time.sleep(1./240.)
        
        # Perform multiple scans and merge results
        all_detected = []
        for scan_num in range(3):
            detected = vision.detect_objects()
            all_detected.extend(detected)
            if scan_num < 2:
                # Small delay between scans
                for _ in range(60):
                    p.stepSimulation()
                    time.sleep(1./240.)
        
        # Remove duplicates across all scans
        from vision_intelligence import DetectedObject
        detected_objects = vision._remove_duplicates(all_detected, threshold=0.08)
        
        # Fallback: if vision misses cubes, use direct position reading
        if len(detected_objects) < len(cubes) * 0.5:  # If less than half detected
            print(f"  Warning: Only {len(detected_objects)} objects detected via vision.")
            print("  Using direct position fallback for better coverage...")
            
            # Get actual cube positions and colors
            for cube in cubes:
                pos, _ = p.getBasePositionAndOrientation(cube['id'])
                
                # Check if this cube was already detected
                already_detected = False
                for obj in detected_objects:
                    dist = math.sqrt((pos[0] - obj.position[0])**2 + 
                                   (pos[1] - obj.position[1])**2)
                    if dist < 0.08 and obj.color == cube['color']:
                        already_detected = True
                        break
                
                if not already_detected:
                    detected_objects.append(DetectedObject(
                        position=(pos[0], pos[1], pos[2]),
                        color=cube['color'],
                        confidence=0.95,
                        pixel_coords=(0, 0),
                        area=200.0,
                        body_id=cube['id']
                    ))
        
        print(f"\nDetected {len(detected_objects)} objects:")
        for obj in detected_objects:
            print(f"  - {obj.color} cube at ({obj.position[0]:.2f}, {obj.position[1]:.2f}, {obj.position[2]:.2f}) (confidence: {obj.confidence:.2f})")
        
        if len(detected_objects) == 0:
            print("\nNo objects detected! Check camera configuration and lighting.")
            return
        
        vision.visualize_detections(detected_objects)
        
        # Step 2: Prioritize objects
        print("\nPrioritizing objects...")
        prioritized_objects = planner.prioritize_objects(detected_objects)
        
        print(f"Sorting order ({len(prioritized_objects)} objects):")
        for i, obj in enumerate(prioritized_objects, 1):
            print(f"  {i}. {obj.color} cube at ({obj.position[0]:.2f}, {obj.position[1]:.2f})")
        
        # Step 3: Sort each object
        set_gripper(robot_id, joint_info, open_gripper=True)

        successful_sorts = 0
        failed_sorts = 0

        for i, obj in enumerate(prioritized_objects):
            print(f"\n--- Sorting object {i+1}/{len(prioritized_objects)}: {obj.color} cube ---")
            success = sort_single_object(
                robot_id=robot_id,
                joint_info=joint_info,
                planner=planner,
                vision=vision,
                obj=obj,
                cubes=cubes,
                base_ids=base_ids,
                end_effector_index=end_effector_index
            )
            if success:
                successful_sorts += 1
            else:
                failed_sorts += 1
                set_gripper(robot_id, joint_info, open_gripper=True)
            wait_steps(60)
        
        # Return home
        print("\nReturning to home position...")
        ee_state = p.getLinkState(robot_id, end_effector_index)
        home_pos = [0.2, 0, 0.5]
        home_path = planner.plan_path(ee_state[0], home_pos)
        move_through_waypoints(robot_id, end_effector_index, home_path, joint_info)
        
        # Results
        print(f"\n=== SORTING COMPLETE ===")
        print(f"Successful sorts: {successful_sorts}/{len(prioritized_objects)}")
        print(f"Success rate: {100*successful_sorts/len(prioritized_objects):.1f}%")
        
    except Exception as e:
        print(f"\nError during sorting: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        print("\nSimulation finished. Close the GUI window to exit.")
        # Keep simulation running with better cleanup
        try:
            while p.isConnected():
                p.stepSimulation()
                time.sleep(1./240.)
        except (KeyboardInterrupt, p.error):
            pass
        finally:
            try:
                p.disconnect()
            except:
                pass

if __name__ == "__main__":
    main()