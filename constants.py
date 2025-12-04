"""Constants for the 3D Neural Fish Tank simulation."""
from pathlib import Path

# World dimensions
WORLD_WIDTH = 2000
WORLD_HEIGHT = 2000
WORLD_DEPTH = 2000

# Viewport dimensions
VIEW_WIDTH = 1000
VIEW_HEIGHT = 800

# Simulation parameters
INITIAL_FISH_COUNT = 150
DEFAULT_MAX_FOOD = 300  # Increased from 120 to help fish survive and learn
FOOD_CAP_MIN = 20
FOOD_CAP_MAX = 400
FOOD_CAP_STEP = 10

FPS = 60
MAX_CONSUMPTION_RATE = 10.0
HUNGER_GRAPH_MAX = 100.0
GRAPH_TIME_WINDOW = 10.0
SAVE_DIR = Path(".")
SAVE_PATTERN = "simulation_3d_*.pkl"
CLUSTER_INTERVAL = 25.0
CLUSTER_RADIUS = 140.0
STATUS_MESSAGE_DURATION = 3.0

# Camera settings
CAMERA_ROTATION_SPEED = 0.003
CAMERA_MOVE_SPEED = 400.0
MOUSE_SENSITIVITY = 0.002
DEFAULT_ZOOM = 0.5  # Changed from 0.01 to be more visible
MIN_ZOOM = 0.1
MAX_ZOOM = 2.0

# Fish movement parameters (Week 1 improvements)
MAX_YAW_RATE = 4.0  # Maximum yaw rotation rate (radians per second)
MAX_PITCH_RATE = 4.0  # Maximum pitch rotation rate (radians per second)
TARGET_SPEED_MIN = 10.0  # Minimum target speed
TARGET_SPEED_MAX = 200.0  # Maximum target speed
SPEED_ACCELERATION_RATE = 3.0  # How fast to reach target speed (1/seconds)
VELOCITY_DAMPING = 0.02  # Velocity damping factor (per second)

# Week 2: Reward function parameters
REWARD_ALPHA = 2.0  # Distance improvement reward coefficient
REWARD_BETA = 100.0  # Food eaten reward
REWARD_GAMMA = 1.5  # Hunger penalty coefficient
REWARD_DELTA = 0.2  # Survival bonus per second
REWARD_THRASHING_PENALTY = 0.5  # Penalty for large rapid changes
REWARD_WALL_HUGGING_PENALTY = 0.3  # Penalty for being near walls
REWARD_ENERGY_EFFICIENCY = 0.01  # Penalty coefficient for speed² (energy cost)
WALL_PROXIMITY_THRESHOLD = 50.0  # Distance from wall to trigger penalty
THRASHING_THRESHOLD = 2.0  # Rate of change threshold for thrashing penalty

# Week 2: RL algorithm parameters
RL_GAMMA = 0.95  # Discount factor
RL_LEARNING_RATE_ACTOR = 0.001  # Learning rate for policy network
RL_LEARNING_RATE_CRITIC = 0.002  # Learning rate for value network
RL_EPISODE_LENGTH = 100  # Steps before updating (on-policy)
RL_LAMBDA = 0.95  # GAE lambda parameter

