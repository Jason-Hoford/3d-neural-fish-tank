"""Reinforcement Learning implementation for fish."""
import math
from typing import List, Tuple, Optional
import numpy as np
from neural_network import FeedForwardNet
from constants import (
    RL_GAMMA,
    RL_LEARNING_RATE_ACTOR,
    RL_LEARNING_RATE_CRITIC,
    RL_EPISODE_LENGTH,
    RL_LAMBDA,
)


class Experience:
    """Stores a single experience for RL learning."""
    def __init__(self, observation: np.ndarray, action: np.ndarray, reward: float, 
                 next_observation: Optional[np.ndarray] = None, done: bool = False):
        self.observation = observation.copy()
        self.action = action.copy()
        self.reward = reward
        self.next_observation = next_observation.copy() if next_observation is not None else None
        self.done = done


class RLLearner:
    """
    Week 2: On-policy Actor-Critic RL learner.
    Removed experience replay, added value function (critic network).
    """
    
    def __init__(self, actor_network: FeedForwardNet, critic_network: FeedForwardNet):
        self.actor = actor_network  # Policy network
        self.critic = critic_network  # Value network (Week 2 addition)
        self.learning_rate_actor = RL_LEARNING_RATE_ACTOR
        self.learning_rate_critic = RL_LEARNING_RATE_CRITIC
        self.gamma = RL_GAMMA
        self.lambda_gae = RL_LAMBDA
        
        # Week 2: On-policy episode buffer (no replay)
        self.episode_buffer: List[Experience] = []
        self.episode_length = RL_EPISODE_LENGTH
        
    def add_experience(self, obs: np.ndarray, action: np.ndarray, reward: float, 
                      next_obs: Optional[np.ndarray] = None, done: bool = False):
        """Week 2: Add experience to episode buffer (on-policy, no replay)."""
        self.episode_buffer.append(Experience(obs, action, reward, next_obs, done))
        
        # Update when episode buffer is full or episode ends
        if len(self.episode_buffer) >= self.episode_length or done:
            self.update_policy()
    
    def compute_returns_and_advantages(self) -> Tuple[List[float], List[float]]:
        """
        Week 2: Compute returns and advantages using value function.
        Returns: (returns, advantages) where advantages = returns - V(s)
        """
        if not self.episode_buffer:
            return [], []
        
        # Compute value estimates for all states
        values = []
        next_values = []
        for exp in self.episode_buffer:
            v = float(self.critic.forward(exp.observation)[0])
            values.append(v)
            if exp.next_observation is not None and not exp.done:
                v_next = float(self.critic.forward(exp.next_observation)[0])
            else:
                v_next = 0.0
            next_values.append(v_next)
        
        # Compute returns (discounted cumulative rewards)
        returns = []
        G = 0.0
        for i in reversed(range(len(self.episode_buffer))):
            exp = self.episode_buffer[i]
            if exp.done:
                G = exp.reward
            else:
                G = exp.reward + self.gamma * G
            returns.insert(0, G)
        
        # Week 2: Compute advantages using GAE (Generalized Advantage Estimation)
        advantages = []
        advantage = 0.0
        for i in reversed(range(len(self.episode_buffer))):
            exp = self.episode_buffer[i]
            delta = exp.reward + self.gamma * next_values[i] - values[i]
            advantage = delta + self.gamma * self.lambda_gae * advantage
            advantages.insert(0, advantage)
        
        return returns, advantages
    
    def update_policy(self):
        """Week 2: Update both actor and critic networks using on-policy data."""
        if len(self.episode_buffer) < 5:  # Minimum batch size
            return
        
        returns, advantages = self.compute_returns_and_advantages()
        
        if not advantages or not returns:
            self.episode_buffer.clear()
            return
        
        # Normalize advantages for stability
        if len(advantages) > 1:
            adv_mean = sum(advantages) / len(advantages)
            adv_std = math.sqrt(sum((a - adv_mean) ** 2 for a in advantages) / len(advantages))
            if adv_std > 1e-8:
                advantages = [(a - adv_mean) / adv_std for a in advantages]
        
        # Update critic network (value function)
        for exp, ret in zip(self.episode_buffer, returns):
            value_pred = self.critic.forward(exp.observation)[0]
            value_error = ret - value_pred
            self._update_critic(exp.observation, value_error)
        
        # Update actor network (policy)
        for exp, advantage in zip(self.episode_buffer, advantages):
            if abs(advantage) < 0.01:  # Skip very small advantages
                continue
            
            current_output = self.actor.forward(exp.observation)
            error = exp.action - current_output
            gradient_scale = advantage * self.learning_rate_actor
            
            self._update_actor(exp.observation, error, gradient_scale)
        
        # Clear episode buffer (on-policy: use fresh data)
        self.episode_buffer.clear()
    
    def _update_actor(self, obs: np.ndarray, error: np.ndarray, scale: float):
        """Week 2: Update actor network (policy) using policy gradient."""
        self._update_network(self.actor, obs, error, scale)
    
    def _update_critic(self, obs: np.ndarray, value_error: float):
        """Week 2: Update critic network (value function) to minimize TD error."""
        # Critic output is single value, so error is scalar
        error_array = np.array([value_error], dtype=np.float32)
        self._update_network(self.critic, obs, error_array, self.learning_rate_critic)
    
    def _update_network(self, network: FeedForwardNet, obs: np.ndarray, error: np.ndarray, scale: float):
        """Week 2: Generic network update using backpropagation."""
        # Forward pass to get activations
        activations = [obs]
        a = obs
        for i in range(len(network.weights)):
            z = network.weights[i] @ a + network.biases[i]
            if i < len(network.weights) - 1:
                a = np.maximum(0, z)  # ReLU
            else:
                a = np.tanh(z)  # tanh for output
            activations.append(a)
        
        # Backward pass
        delta = error * scale
        
        # Update output layer
        i = len(network.weights) - 1
        # tanh derivative: 1 - tanh^2
        tanh_deriv = 1.0 - activations[i + 1] ** 2
        delta = delta * tanh_deriv
        
        for j in range(network.weights[i].shape[0]):
            for k in range(network.weights[i].shape[1]):
                network.weights[i][j, k] += delta[j] * activations[i][k] * 0.1
        
        # Update biases
        network.biases[i] += delta * 0.1
        
        # Update hidden layers
        if len(network.weights) > 1:
            i = len(network.weights) - 2
            # ReLU derivative: 1 if > 0, else 0
            relu_deriv = (activations[i + 1] > 0).astype(np.float32)
            delta_hidden = (network.weights[i + 1].T @ delta) * relu_deriv
            
            for j in range(network.weights[i].shape[0]):
                for k in range(network.weights[i].shape[1]):
                    network.weights[i][j, k] += delta_hidden[j] * activations[i][k] * 0.05
            
            network.biases[i] += delta_hidden * 0.05


def compute_reward(
    fish, 
    nearest_food, 
    distance_to_food: float, 
    prev_distance: float,
    ate_food: bool, 
    dt: float,
    distance_improvement: float = 0.0
) -> float:
    """
    Week 2: Concrete reward function with clear parameters.
    r_step = α * distance_improvement + β * food_eaten - γ * hunger_penalty + δ * survival
    
    Also includes penalties for:
    - Thrashing (large rapid changes)
    - Wall hugging
    - Energy inefficiency
    """
    from constants import (
        REWARD_ALPHA,
        REWARD_BETA,
        REWARD_GAMMA,
        REWARD_DELTA,
        REWARD_THRASHING_PENALTY,
        REWARD_WALL_HUGGING_PENALTY,
        REWARD_ENERGY_EFFICIENCY,
        WALL_PROXIMITY_THRESHOLD,
        THRASHING_THRESHOLD,
        WORLD_WIDTH,
        WORLD_HEIGHT,
        WORLD_DEPTH,
    )
    
    reward = 0.0
    
    # α: Distance improvement reward (shaped reward)
    if distance_improvement > 0:
        reward += REWARD_ALPHA * distance_improvement
    elif distance_improvement < 0:
        reward += REWARD_ALPHA * distance_improvement * 0.5  # Smaller penalty for moving away
    
    # β: Big reward for eating food (primary objective)
    if ate_food:
        reward += REWARD_BETA
    
    # δ: Small reward for staying alive (survival bonus)
    reward += REWARD_DELTA * dt
    
    # -γ: Penalty for high hunger (encourages urgency)
    if fish.hunger > 70.0:
        hunger_penalty = REWARD_GAMMA * (fish.hunger - 70.0) / 30.0 * dt
        reward -= hunger_penalty
    
    # Week 2: Thrashing penalty (large rapid changes in yaw/pitch)
    if hasattr(fish, '_last_yaw_turn') and hasattr(fish, '_last_pitch_turn'):
        yaw_change = abs(fish._last_yaw_turn)
        pitch_change = abs(fish._last_pitch_turn)
        total_change = yaw_change + pitch_change
        
        if total_change > THRASHING_THRESHOLD:
            thrashing_penalty = REWARD_THRASHING_PENALTY * (total_change - THRASHING_THRESHOLD) * dt
            reward -= thrashing_penalty
    
    # Week 2: Wall hugging penalty
    dist_to_wall_x = min(fish.x, WORLD_WIDTH - fish.x)
    dist_to_wall_y = min(fish.y, WORLD_HEIGHT - fish.y)
    dist_to_wall_z = min(fish.z, WORLD_DEPTH - fish.z)
    min_wall_dist = min(dist_to_wall_x, dist_to_wall_y, dist_to_wall_z)
    
    if min_wall_dist < WALL_PROXIMITY_THRESHOLD:
        wall_penalty = REWARD_WALL_HUGGING_PENALTY * (1.0 - min_wall_dist / WALL_PROXIMITY_THRESHOLD) * dt
        reward -= wall_penalty
    
    # Week 2: Energy efficiency penalty (proportional to speed²)
    energy_cost = REWARD_ENERGY_EFFICIENCY * fish.speed * fish.speed * dt
    reward -= energy_cost
    
    return reward


def compute_potential(state_distance: float) -> float:
    """
    Week 2: Potential function for reward shaping.
    φ(s) = -distance_to_food (negative because we want to minimize distance)
    """
    return -state_distance


def shape_reward_with_potential(
    base_reward: float,
    prev_distance: float,
    current_distance: float,
    gamma: float = RL_GAMMA
) -> float:
    """
    Week 2: Apply potential-based reward shaping.
    r_shaped = r + γ*φ(s') - φ(s)
    This preserves the optimal policy while providing learning signal.
    """
    prev_potential = compute_potential(prev_distance)
    curr_potential = compute_potential(current_distance)
    shaping_bonus = gamma * curr_potential - prev_potential
    return base_reward + shaping_bonus

