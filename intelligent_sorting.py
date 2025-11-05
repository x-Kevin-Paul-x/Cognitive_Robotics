import pybullet as p
import pybullet_data
import time
import math
import os
import random
from vision_intelligence import VisionSystem, DetectedObject
from path_planning import PathPlanner, Waypoint

def setup_simulation():
    """Sets up the PyBullet simulation environment with better physics."""
    physicsClient = p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    
    # Better physics parameters for more stable simulation
    p.setPhysicsEngineParameter(
        fixedTimeStep=1./240.,
        numSolverIterations=150,
        enableConeFriction=True,
        contactBreakingThreshold=0.001
    )
    
    # Load ground plane
    plane_id = p.loadURDF("plane.urdf")
    p.changeDynamics(plane_id, -1, lateralFriction=1.0, restitution=0.1)
    
    # Add better lighting
    p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1)
    
    return physicsClient

def load_robot(base_path):
    """Load the robotic arm."""
    arm_start_pos = [0, 0, 0]
    arm_start_orientation = p.getQuaternionFromEuler([0, 0, 0])
    robot_id = p.loadURDF(
        os.path.join(base_path, "arm.urdf"), 
        arm_start_pos, 
        arm_start_orientation, 
        useFixedBase=1
    )
    return robot_id

def create_colored_cubes(num_each_color=1):
    """Create 3 colored cubes evenly spaced in workspace with better physics."""
    cubes = []
    colors = {
        'red': [1, 0, 0, 1],
        'blue': [0, 0, 1, 1],
        'green': [0, 1, 0, 1]
    }
    
    # Evenly spaced positions for 3 cubes in a line
    evenly_spaced_positions = [
        [0.3, 0.2, 0.025],   # Left cube
        [0.4, 0.25, 0.025],  # Center cube
        [0.5, 0.2, 0.025]    # Right cube
    ]
    
    for idx, (color_name, rgba) in enumerate(colors.items()):
        x, y, z = evenly_spaced_positions[idx]
        
        # Load cube with better physics properties
        cube_id = p.loadURDF("cube.urdf", [x, y, z], globalScaling=0.05)
        
        # Better dynamics for stable grasping
        p.changeDynamics(
            cube_id, -1,
            mass=0.02,
            lateralFriction=1.2,
            spinningFriction=0.01,
            restitution=0.1
        )
        
        # Change color
        p.changeVisualShape(cube_id, -1, rgbaColor=rgba)
        
        cubes.append({
            'id': cube_id,
            'color': color_name,
            'position': [x, y, z]
        })
        
        print(f"Created {color_name} cube at ({x:.2f}, {y:.2f}, {z:.2f})")
    
    return cubes

def create_target_bases():
    """Create bigger colored target bases closer to the arm."""
    bases = []
    base_configs = {
        'red': {'pos': [-0.25, 0.45, 0.01], 'color': [1, 0, 0, 1]},
        'blue': {'pos': [0.0, 0.5, 0.01], 'color': [0, 0, 1, 1]},
        'green': {'pos': [0.25, 0.45, 0.01], 'color': [0, 1, 0, 1]}
    }
    
    for color_name, config in base_configs.items():
        # Create bigger cylinder as base
        visual_shape = p.createVisualShape(
            shapeType=p.GEOM_CYLINDER,
            radius=0.12,  # Bigger radius (was 0.075)
            length=0.02,
            rgbaColor=config['color']
        )
        collision_shape = p.createCollisionShape(
            shapeType=p.GEOM_CYLINDER,
            radius=0.12,  # Bigger radius
            height=0.02
        )
        
        base_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=collision_shape,
            baseVisualShapeIndex=visual_shape,
            basePosition=config['pos']
        )
        
        bases.append({
            'id': base_id,
            'color': color_name,
            'position': config['pos']
        })
        
        print(f"Created {color_name} base at {config['pos']}")
    
    return bases

def move_through_waypoints(robot_id, end_effector_index, waypoints, joint_info):
    """Move through a series of waypoints with smooth motion."""
    arm_joint_names = [name for name, j in joint_info.items() 
                      if j['type'] == p.JOINT_REVOLUTE]
    
    for idx, waypoint in enumerate(waypoints):
        joint_poses = p.calculateInverseKinematics(
            robot_id, end_effector_index,
            waypoint.position,
            waypoint.orientation,
            maxNumIterations=200,
            residualThreshold=.005  # Tighter tolerance
        )
        
        # Apply smoother motion with velocity control
        for i, name in enumerate(arm_joint_names):
            p.setJointMotorControl2(
                bodyIndex=robot_id,
                jointIndex=joint_info[name]['index'],
                controlMode=p.POSITION_CONTROL,
                targetPosition=joint_poses[i],
                force=500,
                maxVelocity=2.0  # Limit speed for stability
            )
        
        # Variable dwell based on waypoint index (slower near endpoints)
        steps = 30 if idx < 3 or idx > len(waypoints) - 4 else 15
        for _ in range(steps):
            p.stepSimulation()
            time.sleep(1./240.)

def set_gripper(robot_id, joint_info, open_gripper):
    """Open or close gripper with better control."""
    left_finger = joint_info['gripper_base_to_left_finger']['index']
    right_finger = joint_info['gripper_base_to_right_finger']['index']
    
    target_pos = 0.0 if open_gripper else 0.03
    force = 50 if open_gripper else 150  # More force when closing
    
    p.setJointMotorControl2(robot_id, left_finger, p.POSITION_CONTROL, 
                           targetPosition=target_pos, force=force, maxVelocity=0.5)
    p.setJointMotorControl2(robot_id, right_finger, p.POSITION_CONTROL, 
                            targetPosition=target_pos, force=force, maxVelocity=0.5)
    
    # More time for gripper action
    for _ in range(120):
        p.stepSimulation()
        time.sleep(1./240.)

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
            
            # Get current end effector position
            ee_state = p.getLinkState(robot_id, end_effector_index)
            current_pos = ee_state[0]
            
            # Calculate optimal grasp angle
            grasp_angle = planner.calculate_optimal_grasp_angle(obj.position)
            target_orn = p.getQuaternionFromEuler([0, math.pi / 2, grasp_angle])
            
            # Strictly top-down approach: go directly above object, then descend
            above_z = obj.position[2] + 0.18
            above_obj = (obj.position[0], obj.position[1], above_z)
            
            # Update obstacles (all cubes + bases). We'll allow minor inflation by planner.
            obstacle_ids = [c['id'] for c in cubes] + base_ids
            planner.register_obstacles(obstacle_ids)
            
            # Approach
            print("  Planning approach path...")
            # Move directly to above-object waypoint
            approach_path = planner.plan_path(current_pos, above_obj, target_orn)
            print(f"  Moving through {len(approach_path)} waypoints...")
            move_through_waypoints(robot_id, end_effector_index, approach_path, joint_info)
            
            # Descend to grasp
            print("  Descending to grasp...")
            grasp_pos = (obj.position[0], obj.position[1], obj.position[2] + 0.03)
            grasp_path = planner.plan_path(above_obj, grasp_pos, target_orn, waypoint_density=3)
            move_through_waypoints(robot_id, end_effector_index, grasp_path, joint_info)
            
            # Grasp
            print("  Grasping...")
            set_gripper(robot_id, joint_info, open_gripper=False)
            
            # Use vision-provided body id if available; otherwise nearest cube fallback
            target_cube_id = getattr(obj, 'body_id', None)
            if target_cube_id is None or target_cube_id not in [c['id'] for c in cubes]:
                target_cube_id = None
                min_d = float('inf')
                for c in cubes:
                    pos, _ = p.getBasePositionAndOrientation(c['id'])
                    d = math.dist(pos[:2], obj.position[:2])
                    if d < min_d:
                        min_d = d
                        target_cube_id = c['id']
                if target_cube_id is None or min_d > 0.10:
                    print("  ! Warning: no cube found sufficiently close to grasp point; skipping.")
                    failed_sorts += 1
                    continue

            # Create constraint to hold object (attach slightly below the gripper base)
            constraint_id = p.createConstraint(
                parentBodyUniqueId=robot_id,
                parentLinkIndex=end_effector_index,
                childBodyUniqueId=target_cube_id,
                childLinkIndex=-1,
                jointType=p.JOINT_FIXED,
                jointAxis=[0, 0, 0],
                parentFramePosition=[0, 0, 0.08],
                childFramePosition=[0, 0, 0]
            )
            
            # Lift
            print("  Lifting...")
            lift_path = planner.plan_path(grasp_pos, above_obj, target_orn, waypoint_density=3)
            move_through_waypoints(robot_id, end_effector_index, lift_path, joint_info)
            
            # Move to target base
            target_base_pos = vision.get_base_location(obj.color)
            above_base = (target_base_pos[0], target_base_pos[1], target_base_pos[2] + 0.15)
            
            print(f"  Moving to {obj.color} base...")
            ee_state = p.getLinkState(robot_id, end_effector_index)
            transport_path = planner.plan_path(ee_state[0], above_base, target_orn)
            move_through_waypoints(robot_id, end_effector_index, transport_path, joint_info)
            
            # Place
            print("  Placing...")
            place_pos = (target_base_pos[0], target_base_pos[1], target_base_pos[2] + 0.08)
            place_path = planner.plan_path(above_base, place_pos, target_orn, waypoint_density=3)
            move_through_waypoints(robot_id, end_effector_index, place_path, joint_info)
            
            # Release
            print("  Releasing...")
            p.removeConstraint(constraint_id)
            set_gripper(robot_id, joint_info, open_gripper=True)

            # Remove picked cube from active set and obstacles
            cubes = [c for c in cubes if c['id'] != target_cube_id]
            obstacle_ids = [c['id'] for c in cubes] + base_ids
            planner.register_obstacles(obstacle_ids)
            
            successful_sorts += 1
            print(f"  ✓ Successfully sorted {obj.color} cube")
            
            # Brief pause
            for _ in range(60):
                p.stepSimulation()
                time.sleep(1./240.)
        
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