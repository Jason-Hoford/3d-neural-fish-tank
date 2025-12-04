"""Entity classes for Fish and Food."""
import math
from dataclasses import dataclass
from typing import List

import numpy as np

from constants import (
    WORLD_DEPTH,
    WORLD_HEIGHT,
    WORLD_WIDTH,
    MAX_YAW_RATE,
    MAX_PITCH_RATE,
    TARGET_SPEED_MIN,
    TARGET_SPEED_MAX,
    SPEED_ACCELERATION_RATE,
    VELOCITY_DAMPING,
)
from neural_network import FeedForwardNet
from utils import clamp
from rl_learning import RLLearner, compute_reward, shape_reward_with_potential


@dataclass
class Food:
    x: float
    y: float
    z: float
    radius: float = 4.0


@dataclass
class Fish:
    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float
    pitch: float  # rotation around x-axis (up/down)
    yaw: float  # rotation around y-axis (left/right)
    speed: float
    net: FeedForwardNet
    hunger: float = 0.0
    age: float = 0.0
    energy: float = 0.0  # used to determine reproduction
    alive: bool = True
    size: float = 6.0  # visual radius, grows with age
    mature_age: float = 25.0
    max_size: float = 16.0
    # Fitness tracking for better learning
    total_food_eaten: int = 0
    lifetime_fitness: float = 0.0  # Accumulated fitness score
    _last_food_distance: float = 2000.0  # Track distance to food for RL
    _last_observation: np.ndarray = None  # Store last observation for RL
    _last_action: np.ndarray = None  # Store last action for RL
    rl_learner: RLLearner = None  # RL learner for this fish
    # Previous actions for temporal context (Week 1 improvement)
    _last_yaw_turn: float = 0.0
    _last_pitch_turn: float = 0.0
    _last_throttle: float = 0.0
    _target_speed: float = 50.0  # Target speed (Week 1: throttle now controls target speed)

    def update(self, dt: float, nearest_food: Food | None) -> None:
        if not self.alive:
            return

        self.age += dt

        # Growth until maturity
        if self.age < self.mature_age:
            growth_factor = self.age / self.mature_age
            self.size = 6.0 + (self.max_size - 6.0) * growth_factor
        else:
            self.size = self.max_size

        # Week 1: Optimized observation - removed redundancies, improved normalization
        # All inputs normalized to [-1, 1] for consistency
        if nearest_food is not None:
            dx = nearest_food.x - self.x
            dy = nearest_food.y - self.y
            dz = nearest_food.z - self.z
            dist = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-5
            dir_to_food_x = dx / dist
            dir_to_food_y = dy / dist
            dir_to_food_z = dz / dist
            # Week 1: Improved distance normalization (1/(1+d) gives better resolution for near objects)
            # Scale to [-1, 1] range
            dist_inv = 1.0 / (1.0 + dist / 1000.0)  # Better resolution for close objects
            dist_norm = dist_inv * 2.0 - 1.0  # Map [0, 1] to [-1, 1]
        else:
            dx, dy, dz = 0.0, 0.0, 0.0
            dist = 2000.0  # Max distance if no food
            dir_to_food_x, dir_to_food_y, dir_to_food_z = 0.0, 0.0, 0.0
            dist_norm = -1.0  # Far away (normalized)

        # Week 1: Keep only speed (removed redundant vx, vy, vz components)
        speed_norm = clamp(self.speed / 200.0, 0.0, 1.0) * 2.0 - 1.0  # Normalize to [-1, 1]
        
        # Week 1: Compute velocity towards food from dot product (removed redundant input)
        if nearest_food is not None:
            vel_towards_food = (dir_to_food_x * self.vx + dir_to_food_y * self.vy + dir_to_food_z * self.vz) / 200.0
            vel_towards_food = clamp(vel_towards_food, -1.0, 1.0)
        else:
            vel_towards_food = 0.0

        # All normalized to [-1, 1] for consistency
        hunger_norm = clamp(self.hunger / 100.0, 0.0, 1.0) * 2.0 - 1.0
        age_norm = clamp(self.age / 100.0, 0.0, 1.0) * 2.0 - 1.0
        size_norm = clamp((self.size - 6.0) / (self.max_size - 6.0), 0.0, 1.0) * 2.0 - 1.0
        
        # Week 1: Add previous actions as temporal context (prevents oscillating behavior)
        last_yaw_norm = clamp(self._last_yaw_turn / MAX_YAW_RATE, -1.0, 1.0)
        last_pitch_norm = clamp(self._last_pitch_turn / MAX_PITCH_RATE, -1.0, 1.0)
        last_throttle_norm = clamp((self._last_throttle - TARGET_SPEED_MIN) / (TARGET_SPEED_MAX - TARGET_SPEED_MIN), 0.0, 1.0) * 2.0 - 1.0

        obs = np.array(
            [
                dir_to_food_x,      # Direction to food (3D normalized vector)
                dir_to_food_y,
                dir_to_food_z,
                dist_norm,          # Distance to food (improved normalization)
                vel_towards_food,   # Velocity towards food (computed from dot product)
                speed_norm,         # Current speed (removed redundant vx, vy, vz)
                hunger_norm,        # Hunger level
                age_norm,           # Age
                size_norm,          # Size
                last_yaw_norm,      # Week 1: Previous yaw turn (temporal context)
                last_pitch_norm,    # Week 1: Previous pitch turn (temporal context)
                last_throttle_norm, # Week 1: Previous throttle (temporal context)
            ],
            dtype=np.float32,
        )
        
        # Store distance for reward calculation (for next step)
        old_distance = self._last_food_distance
        self._last_food_distance = dist

        # Week 2: RL learning with improved reward function and potential-based shaping
        if self.rl_learner is not None and self._last_observation is not None and self._last_action is not None:
            # Compute distance improvement
            distance_improvement = old_distance - dist  # Positive if getting closer
            
            # Week 2: Compute base reward with concrete parameters
            base_reward = compute_reward(
                self, nearest_food, dist, old_distance, False, dt, distance_improvement
            )
            
            # Week 2: Apply potential-based reward shaping (preserves optimal policy)
            shaped_reward = shape_reward_with_potential(base_reward, old_distance, dist)
            
            # Week 2: Add experience to episode buffer (on-policy, no replay)
            self.rl_learner.add_experience(
                self._last_observation, 
                self._last_action, 
                shaped_reward, 
                obs,
                done=False  # Episode continues
            )
        
        # Get action from network
        action = self.net.forward(obs)
        # Week 1: Outputs are desired rates/targets, not direct values
        action = np.clip(action, -1.0, 1.0)
        
        # Week 1: Interpret outputs as desired rates with clamping
        yaw_output = float(action[0])
        pitch_output = float(action[1])
        throttle_output = float(action[2])
        
        # Week 1: Convert outputs to actual rates (with max limits)
        yaw_turn = clamp(yaw_output * MAX_YAW_RATE, -MAX_YAW_RATE, MAX_YAW_RATE)
        pitch_turn = clamp(pitch_output * MAX_PITCH_RATE, -MAX_PITCH_RATE, MAX_PITCH_RATE)
        
        # Week 1: Throttle now controls target speed (not acceleration)
        # Map [-1, 1] to [TARGET_SPEED_MIN, TARGET_SPEED_MAX]
        target_speed = TARGET_SPEED_MIN + (throttle_output + 1.0) / 2.0 * (TARGET_SPEED_MAX - TARGET_SPEED_MIN)
        self._target_speed = target_speed
        
        # Store for next step's RL learning and temporal context
        self._last_observation = obs.copy()
        self._last_action = action.copy()
        self._last_yaw_turn = yaw_turn
        self._last_pitch_turn = pitch_turn
        self._last_throttle = target_speed

        # Week 1: Update orientation using rates (smooth turning)
        self.yaw += yaw_turn * dt
        self.pitch = clamp(self.pitch + pitch_turn * dt, -math.pi / 2 + 0.1, math.pi / 2 - 0.1)
        
        # Week 1: Smoothly accelerate toward target speed (reduces jittery stop-go)
        speed_diff = self._target_speed - self.speed
        self.speed += speed_diff * SPEED_ACCELERATION_RATE * dt
        self.speed = clamp(self.speed, TARGET_SPEED_MIN, TARGET_SPEED_MAX)

        # Convert orientation to velocity vector
        self.vx = math.cos(self.pitch) * math.cos(self.yaw) * self.speed
        self.vy = math.sin(self.pitch) * self.speed
        self.vz = math.cos(self.pitch) * math.sin(self.yaw) * self.speed
        
        # Week 1: Apply velocity damping to prevent unrealistic speeds
        damping_factor = 1.0 - VELOCITY_DAMPING * dt
        self.vx *= damping_factor
        self.vy *= damping_factor
        self.vz *= damping_factor
        # Recompute speed from damped velocity
        self.speed = math.sqrt(self.vx * self.vx + self.vy * self.vy + self.vz * self.vz)

        self.x += self.vx * dt
        self.y += self.vy * dt
        self.z += self.vz * dt

        # Bounce off real tank walls
        if self.x < 0:
            self.x = 0
            self.vx *= -1
            self.yaw = math.pi - self.yaw
        elif self.x > WORLD_WIDTH:
            self.x = WORLD_WIDTH
            self.vx *= -1
            self.yaw = math.pi - self.yaw

        if self.y < 0:
            self.y = 0
            self.vy *= -1
            self.pitch = -self.pitch
        elif self.y > WORLD_HEIGHT:
            self.y = WORLD_HEIGHT
            self.vy *= -1
            self.pitch = -self.pitch

        if self.z < 0:
            self.z = 0
            self.vz *= -1
            self.yaw = -self.yaw
        elif self.z > WORLD_DEPTH:
            self.z = WORLD_DEPTH
            self.vz *= -1
            self.yaw = -self.yaw

        # Hunger increases; larger fish pay higher cost (reduced rate for better survival)
        base_hunger_rate = 0.8  # Reduced from 2.0
        size_multiplier = 1.0 + (self.size / self.max_size) * 0.5  # Reduced from 3.0
        hunger_rate = base_hunger_rate * size_multiplier
        self.hunger += hunger_rate * dt

        # Increase fitness for staying alive (survival reward)
        self.lifetime_fitness += dt * 0.1

        if self.hunger > 100.0:
            self.alive = False

    def try_eat(self, foods: List[Food]) -> int:
        """Return number of pellets eaten."""
        if not self.alive:
            return 0

        eaten = 0
        eat_radius = self.size + 4.0
        remaining_foods = []
        for food in foods:
            dx = food.x - self.x
            dy = food.y - self.y
            dz = food.z - self.z

            if dx * dx + dy * dy + dz * dz <= eat_radius * eat_radius:
                eaten += 1
            else:
                remaining_foods.append(food)

        if eaten > 0:
            # Eating reduces hunger and increases energy (for reproduction)
            # Increased food value to help fish survive and learn
            hunger_reduction = 25.0 * eaten  # Increased from 15.0
            energy_gain = 30.0 * eaten  # Increased from 20.0
            self.hunger = max(0.0, self.hunger - hunger_reduction)
            self.energy += energy_gain
            
            # Track fitness: eating food is a major fitness boost
            self.total_food_eaten += eaten
            self.lifetime_fitness += eaten * 10.0  # Significant fitness boost for eating
            
            # Week 2: RL learning: big reward for eating (with potential-based shaping)
            if self.rl_learner is not None and self._last_observation is not None and self._last_action is not None:
                base_reward = compute_reward(self, None, 0.0, self._last_food_distance, True, 0.0, 0.0)
                shaped_reward = shape_reward_with_potential(base_reward, self._last_food_distance, 0.0)
                self.rl_learner.add_experience(
                    self._last_observation, 
                    self._last_action, 
                    shaped_reward,
                    next_obs=None,
                    done=False
                )

        foods[:] = remaining_foods
        return eaten

    def can_reproduce(self) -> bool:
        # Lowered reproduction threshold to allow more learning opportunities
        return self.alive and self.energy >= 40.0 and self.age > self.mature_age * 0.5
    
    def get_fitness(self) -> float:
        """Calculate overall fitness score for selection."""
        # Fitness based on: food eaten, survival time, energy, and low hunger
        food_score = self.total_food_eaten * 10.0
        survival_score = self.age * 2.0
        energy_score = self.energy * 0.5
        hunger_penalty = self.hunger * 0.2
        return food_score + survival_score + energy_score - hunger_penalty + self.lifetime_fitness

