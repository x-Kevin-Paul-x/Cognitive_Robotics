"""
Configuration file for the robotic arm simulation.
Centralizes all constants and parameters for easy tuning.
"""

# =============================================================================
# Physics Engine Settings
# =============================================================================
SIM_TIMESTEP = 1.0 / 240.0  # Simulation timestep (seconds)
SOLVER_ITERATIONS = 150      # Physics solver iterations
GRAVITY = -9.81              # Gravity (m/s^2)

# =============================================================================
# Robot Arm Settings
# =============================================================================
ARM_START_POS = [0, 0, 0]
ARM_START_ORIENTATION = [0, 0, 0]  # Euler angles (roll, pitch, yaw)

# Joint motor control
JOINT_FORCE = 500            # Maximum force for arm joints (N)
JOINT_MAX_VELOCITY = 2.0     # Maximum joint velocity (rad/s)

# =============================================================================
# Gripper Settings
# =============================================================================
GRIPPER_OPEN_POS = 0.0       # Open gripper position (m)
GRIPPER_CLOSE_POS = 0.03     # Closed gripper position (m)
GRIPPER_OPEN_FORCE = 50      # Force when opening (N)
GRIPPER_CLOSE_FORCE = 150    # Force when closing (N)
GRIPPER_MAX_VELOCITY = 0.5   # Gripper finger velocity (m/s)
GRIPPER_SETTLE_STEPS = 120   # Simulation steps to wait for gripper action

# =============================================================================
# Object (Cube) Physics
# =============================================================================
CUBE_SCALE = 0.055           # Global scaling for cube URDF
CUBE_MASS = 0.018            # Mass in kg
CUBE_LATERAL_FRICTION = 1.4  # Lateral friction coefficient
CUBE_SPINNING_FRICTION = 0.02
CUBE_RESTITUTION = 0.1       # Bounciness

# =============================================================================
# Ground Plane Physics
# =============================================================================
GROUND_LATERAL_FRICTION = 1.0
GROUND_RESTITUTION = 0.1

# =============================================================================
# Camera / Vision Settings
# =============================================================================
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FOV = 70              # Field of view (degrees)
CAMERA_NEAR = 0.05           # Near clipping plane (m)
CAMERA_FAR = 100.0           # Far clipping plane (m)

# Primary camera view (top-down for detection)
PRIMARY_CAMERA = {
    'yaw': 0,
    'pitch': -60,
    'distance': 0.8,
    'target': [0.4, 0.25, 0.0]
}

# Alternate camera view (side angle)
ALT_CAMERA = {
    'yaw': 30,
    'pitch': -35,
    'distance': 0.9,
    'target': [0.45, 0.22, 0.0]
}

# Screenshot camera
SCREENSHOT_CAMERA = {
    'target': [0.2, 0.2, 0.3],
    'distance': 1.0,
    'yaw': 45,
    'pitch': -30
}

# =============================================================================
# Color Detection (HSV ranges)
# =============================================================================
COLOR_RANGES = {
    'red': [
        ((0, 70, 70), (10, 255, 255)),
        ((170, 70, 70), (180, 255, 255))  # Red wraps around in HSV
    ],
    'blue': [
        ((90, 70, 70), (130, 255, 255))
    ],
    'green': [
        ((35, 70, 70), (85, 255, 255))
    ]
}

# Color RGB values for visualization
COLOR_RGBA = {
    'red': [1, 0, 0, 1],
    'blue': [0, 0, 1, 1],
    'green': [0, 1, 0, 1]
}

# =============================================================================
# Target Base Locations
# =============================================================================
BASE_LOCATIONS = {
    'red': [-0.25, 0.45, 0.02],
    'blue': [0.0, 0.5, 0.02],
    'green': [0.25, 0.45, 0.02]
}

BASE_RADIUS = 0.12           # Radius of target bases (m)
BASE_HEIGHT = 0.02           # Height of target bases (m)

# =============================================================================
# Path Planning Settings
# =============================================================================
TABLE_HEIGHT = 0.0           # Table/ground surface height
NOMINAL_CLEARANCE = 0.25     # Safe height above obstacles
HOVER_PAD = 0.16             # Height to hover above objects
MIN_SAFE_HEIGHT = 0.24       # Minimum safe Z height during motion

# Obstacle detection
OBSTACLE_RADIUS = 0.15       # Radius to check for obstacles near path
OBSTACLE_HEIGHT_MARGIN = 0.08  # Extra height margin above obstacles

# Waypoint generation
DEFAULT_WAYPOINT_DENSITY = 5
MIN_WAYPOINTS_PER_SEGMENT = 3
STEP_SIZE = 0.025            # Distance between interpolated waypoints (m)

# Grasp angle computation
OBSTACLE_INFLUENCE_RADIUS = 0.25  # Consider obstacles within this radius
MAX_YAW_BIAS = 20.0          # Maximum grasp yaw adjustment (degrees)
YAW_BIAS_GAIN = 0.2          # Gain for obstacle avoidance yaw

# =============================================================================
# Object Prioritization
# =============================================================================
NEIGHBOR_RADIUS = 0.12       # Radius to consider objects as neighbors
DUPLICATE_THRESHOLD = 0.08   # Min distance to consider objects as duplicates

# =============================================================================
# Grasp Settings
# =============================================================================
MAX_GRASP_ATTEMPTS = 6       # Maximum grasp retries with offsets
GRASP_OFFSET_RADIUS = 0.015  # Radius for grasp position offsets
MIN_CONTACTS_FOR_GRASP = 1   # Minimum contact points to confirm grasp

# Alignment tolerances
GRIP_MARGIN = 0.005          # Margin along gripper axis
RADIAL_TOLERANCE = 0.012     # Radial distance tolerance for alignment

# =============================================================================
# Workspace Bounds
# =============================================================================
WORKSPACE_X_MIN = 0.15
WORKSPACE_X_MAX = 0.65
WORKSPACE_Y_MIN = 0.05
WORKSPACE_Y_MAX = 0.45

# =============================================================================
# Cube Spawn Positions
# =============================================================================
CUBE_SPAWN_POSITIONS = [
    [0.3, 0.2, 0.025],   # Left
    [0.4, 0.25, 0.025],  # Center
    [0.5, 0.2, 0.025]    # Right
]

# =============================================================================
# Logging Configuration
# =============================================================================
LOG_LEVEL = 'INFO'           # DEBUG, INFO, WARNING, ERROR
LOG_TO_FILE = False          # Whether to also log to a file
LOG_FILE = 'simulation.log'

# =============================================================================
# Performance Settings
# =============================================================================
WAIT_STEPS_SHORT = 30        # Short wait (settling)
WAIT_STEPS_MEDIUM = 60       # Medium wait (gripper action)
WAIT_STEPS_LONG = 120        # Long wait (stabilization)
PHYSICS_SETTLE_STEPS = 240   # Steps to let physics settle at start
