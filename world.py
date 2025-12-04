"""World simulation class."""
import math
import random
from typing import List, Tuple

from constants import (
    CLUSTER_INTERVAL,
    CLUSTER_RADIUS,
    DEFAULT_MAX_FOOD,
    FOOD_CAP_MAX,
    FOOD_CAP_MIN,
    INITIAL_FISH_COUNT,
    WORLD_DEPTH,
    WORLD_HEIGHT,
    WORLD_WIDTH,
)
from entities import Fish, Food
from neural_network import FeedForwardNet
from utils import clamp
from rl_learning import RLLearner
from constants import RL_LEARNING_RATE_ACTOR, RL_LEARNING_RATE_CRITIC


class World:
    def __init__(self):
        self.fish: List[Fish] = []
        self.food: List[Food] = []
        # Timestamps (simulation time) when eaten food should respawn
        self.pending_food_respawns: list[float] = []
        self.max_food = DEFAULT_MAX_FOOD
        self.cluster_mode = False
        self.cluster_interval = CLUSTER_INTERVAL
        self.cluster_timer = self.cluster_interval
        self.cluster_radius = CLUSTER_RADIUS
        self.cluster_center = (WORLD_WIDTH / 2, WORLD_HEIGHT / 2, WORLD_DEPTH / 2)
        
        # Curriculum Learning: 0.0 = Easy (spawn near food), 1.0 = Hard (random spawn)
        self.difficulty = 1.0

        self._init_population()

    def _init_population(self):
        self._init_population_with_seeds([])
    
    def _init_population_with_seeds(self, seed_networks: List[FeedForwardNet]):
        """Initialize population, optionally using seed networks from previous generation.

        Note: this clears any existing fish and repopulates the world.
        """
        # Clear existing fish before repopulating
        self.fish = []
        seed_count = len(seed_networks)
        new_count = max(0, INITIAL_FISH_COUNT - seed_count)
        
        # Spawn fish near food for better initial conditions
        food_positions = [(f.x, f.y, f.z) for f in self.food] if self.food else []
        
        # Use seed networks (from previous best performers)
        for i, seed_net in enumerate(seed_networks):
            if i >= INITIAL_FISH_COUNT:
                break
            net = seed_net.clone()
            # Small mutation to seed networks for diversity
            net.mutate(rate=0.02, scale=0.1)
            
            # Spawn near food if available, otherwise random
            # Spawn near food if available, otherwise random
            if food_positions:
                food_x, food_y, food_z = random.choice(food_positions)
                
                # Curriculum: At low difficulty, spawn closer to food
                # difficulty 0.0 -> range 50
                # difficulty 1.0 -> range 200 (original)
                spawn_range = 50.0 + self.difficulty * 150.0
                
                x = clamp(food_x + random.uniform(-spawn_range, spawn_range), 0, WORLD_WIDTH)
                y = clamp(food_y + random.uniform(-spawn_range, spawn_range), 0, WORLD_HEIGHT)
                z = clamp(food_z + random.uniform(-spawn_range, spawn_range), 0, WORLD_DEPTH)
            else:
                x = random.uniform(0, WORLD_WIDTH)
                y = random.uniform(0, WORLD_HEIGHT)
                z = random.uniform(0, WORLD_DEPTH)
            
            # Curriculum: At low difficulty, orient towards food
            # difficulty 0.0 -> perfectly aimed at food (if near one)
            # difficulty 1.0 -> random orientation
            
            # Default random orientation
            yaw = random.uniform(0, math.tau)
            pitch = random.uniform(-math.pi / 4, math.pi / 4)
            
            if self.difficulty < 0.8 and food_positions:
                # Calculate vector to nearest food (approximate since we picked a random food above)
                dx = food_x - x
                dy = food_y - y
                dz = food_z - z
                dist = math.sqrt(dx*dx + dy*dy + dz*dz) + 1e-5
                
                target_yaw = math.atan2(dz, dx) # In 3D logic here: x=cos(yaw), z=sin(yaw)
                # Note: In our coordinate system:
                # vx = cos(pitch) * cos(yaw) * speed
                # vz = cos(pitch) * sin(yaw) * speed
                # So yaw is angle in X-Z plane. atan2(z, x) gives angle from X axis.
                
                target_pitch = math.asin(dy / dist)
                
                # Blend random and target based on difficulty
                # difficulty 0.0 -> 100% target
                # difficulty 1.0 -> 100% random (handled by if check)
                blend = self.difficulty / 0.8
                yaw = target_yaw * (1 - blend) + yaw * blend
                pitch = target_pitch * (1 - blend) + pitch * blend

            speed = random.uniform(40, 120)
            fish = Fish(
                x=x,
                y=y,
                z=z,
                vx=math.cos(pitch) * math.cos(yaw) * speed,
                vy=math.sin(pitch) * speed,
                vz=math.cos(pitch) * math.sin(yaw) * speed,
                pitch=pitch,
                yaw=yaw,
                speed=speed,
                net=net,
            )
            # Week 2: Initialize RL learner with both actor and critic networks
            critic_net = FeedForwardNet(input_size=12, hidden_sizes=[16, 16], output_size=1)  # Value function
            fish.rl_learner = RLLearner(net, critic_net)
            self.fish.append(fish)
        
        # Create new random fish for the rest
        for _ in range(new_count):
            # Week 1: Updated input size (removed redundancies, added temporal context)
            net = FeedForwardNet(input_size=12, hidden_sizes=[16, 16], output_size=3)  # 12 inputs: 9 state + 3 previous actions
            
            # Spawn near food if available
            # Spawn near food if available
            if food_positions:
                food_x, food_y, food_z = random.choice(food_positions)
                
                # Curriculum: At low difficulty, spawn closer to food
                # difficulty 0.0 -> range 50
                # difficulty 1.0 -> range 300 (original)
                spawn_range = 50.0 + self.difficulty * 250.0
                
                x = clamp(food_x + random.uniform(-spawn_range, spawn_range), 0, WORLD_WIDTH)
                y = clamp(food_y + random.uniform(-spawn_range, spawn_range), 0, WORLD_HEIGHT)
                z = clamp(food_z + random.uniform(-spawn_range, spawn_range), 0, WORLD_DEPTH)
            else:
                x = random.uniform(0, WORLD_WIDTH)
                y = random.uniform(0, WORLD_HEIGHT)
                z = random.uniform(0, WORLD_DEPTH)
            
            # Curriculum: At low difficulty, orient towards food
            yaw = random.uniform(0, math.tau)
            pitch = random.uniform(-math.pi / 4, math.pi / 4)
            
            if self.difficulty < 0.8 and food_positions:
                dx = food_x - x
                dy = food_y - y
                dz = food_z - z
                dist = math.sqrt(dx*dx + dy*dy + dz*dz) + 1e-5
                target_yaw = math.atan2(dz, dx)
                target_pitch = math.asin(dy / dist)
                
                blend = self.difficulty / 0.8
                yaw = target_yaw * (1 - blend) + yaw * blend
                pitch = target_pitch * (1 - blend) + pitch * blend
            speed = random.uniform(40, 120)
            fish = Fish(
                x=x,
                y=y,
                z=z,
                vx=math.cos(pitch) * math.cos(yaw) * speed,
                vy=math.sin(pitch) * speed,
                vz=math.cos(pitch) * math.sin(yaw) * speed,
                pitch=pitch,
                yaw=yaw,
                speed=speed,
                net=net,
            )
            # Week 2: Initialize RL learner with both actor and critic networks
            critic_net = FeedForwardNet(input_size=12, hidden_sizes=[16, 16], output_size=1)  # Value function
            fish.rl_learner = RLLearner(net, critic_net)
            self.fish.append(fish)

        self.food.clear()
        self.spawn_food(count=self.max_food)

    def spawn_food(self, count: int = 1):
        for _ in range(count):
            x, y, z = self._random_food_position()
            self.food.append(Food(x=x, y=y, z=z))

    def _random_food_position(self) -> Tuple[float, float, float]:
        if self.cluster_mode:
            cx, cy, cz = self.cluster_center
            # Random point in sphere
            angle1 = random.uniform(0, math.tau)
            angle2 = random.uniform(0, math.pi)
            radius = random.uniform(0, self.cluster_radius)
            x = clamp(cx + radius * math.sin(angle2) * math.cos(angle1), 0, WORLD_WIDTH)
            y = clamp(cy + radius * math.sin(angle2) * math.sin(angle1), 0, WORLD_HEIGHT)
            z = clamp(cz + radius * math.cos(angle2), 0, WORLD_DEPTH)
        else:
            x = random.uniform(0, WORLD_WIDTH)
            y = random.uniform(0, WORLD_HEIGHT)
            z = random.uniform(0, WORLD_DEPTH)
        return x, y, z

    def remove_all_food(self, sim_time: float | None = None) -> int:
        removed = len(self.food)
        self.food.clear()
        if sim_time is not None:
            for _ in range(min(removed, self.max_food * 2)):
                self.pending_food_respawns.append(sim_time + 10.0)
        return removed

    def set_food_cap(self, amount: int):
        new_cap = int(clamp(amount, FOOD_CAP_MIN, FOOD_CAP_MAX))
        if new_cap == self.max_food:
            return
        self.max_food = new_cap
        if len(self.food) > self.max_food:
            self.food = self.food[: self.max_food]
        else:
            deficit = self.max_food - len(self.food)
            if deficit > 0:
                self.spawn_food(deficit)
        limit = self.max_food * 2
        if len(self.pending_food_respawns) > limit:
            self.pending_food_respawns = self.pending_food_respawns[:limit]

    def adjust_food_cap(self, delta: int):
        self.set_food_cap(self.max_food + delta)

    def toggle_cluster_mode(self):
        self.cluster_mode = not self.cluster_mode
        if self.cluster_mode:
            self._start_new_cluster()
        else:
            self.cluster_timer = self.cluster_interval
            self.pending_food_respawns.clear()
            self.food.clear()
            self.spawn_food(count=self.max_food)

    def _start_new_cluster(self):
        self.cluster_center = (
            random.uniform(self.cluster_radius, WORLD_WIDTH - self.cluster_radius),
            random.uniform(self.cluster_radius, WORLD_HEIGHT - self.cluster_radius),
            random.uniform(self.cluster_radius, WORLD_DEPTH - self.cluster_radius),
        )
        self.cluster_timer = self.cluster_interval
        self.pending_food_respawns.clear()
        self.food.clear()
        self.spawn_food(count=self.max_food)

    def average_hunger(self) -> float:
        alive = [f.hunger for f in self.fish if f.alive]
        if not alive:
            return 0.0
        return sum(alive) / len(alive)

    def find_nearest_food(self, fish: Fish) -> Food | None:
        nearest = None
        best_dist_sq = float("inf")
        for food in self.food:
            dx = food.x - fish.x
            dy = food.y - fish.y
            dz = food.z - fish.z

            d_sq = dx * dx + dy * dy + dz * dz
            if d_sq < best_dist_sq:
                best_dist_sq = d_sq
                nearest = food
        return nearest

    def update(self, dt: float, sim_time: float) -> int:
        total_eaten = 0
        # Update fish behavior
        for f in self.fish:
            nearest_food = self.find_nearest_food(f)
            f.update(dt, nearest_food)

        # Simple fish-fish collision handling: push overlapping fish apart
        n = len(self.fish)
        for i in range(n):
            fi = self.fish[i]
            if not fi.alive:
                continue
            for j in range(i + 1, n):
                fj = self.fish[j]
                if not fj.alive:
                    continue

                dx = fj.x - fi.x
                dy = fj.y - fi.y
                dz = fj.z - fi.z

                min_dist = fi.size + fj.size
                dist_sq = dx * dx + dy * dy + dz * dz
                if dist_sq > 0.0 and dist_sq < min_dist * min_dist:
                    dist = math.sqrt(dist_sq)
                    # Normalized separation direction
                    nx = dx / dist
                    ny = dy / dist
                    nz = dz / dist
                    overlap = min_dist - dist
                    # Push each fish half the overlap distance away from the other
                    fi.x -= nx * overlap * 0.5
                    fi.y -= ny * overlap * 0.5
                    fi.z -= nz * overlap * 0.5
                    fj.x += nx * overlap * 0.5
                    fj.y += ny * overlap * 0.5
                    fj.z += nz * overlap * 0.5
                    fi.x = clamp(fi.x, 0, WORLD_WIDTH)
                    fi.y = clamp(fi.y, 0, WORLD_HEIGHT)
                    fi.z = clamp(fi.z, 0, WORLD_DEPTH)
                    fj.x = clamp(fj.x, 0, WORLD_WIDTH)
                    fj.y = clamp(fj.y, 0, WORLD_HEIGHT)
                    fj.z = clamp(fj.z, 0, WORLD_DEPTH)

        # Eating
        for f in self.fish:
            eaten = f.try_eat(self.food)
            total_eaten += eaten
            # Schedule respawn for each eaten pellet 10 seconds later
            if eaten > 0:
                for _ in range(eaten):
                    self.pending_food_respawns.append(sim_time + 10.0)

        # Reproduction with fitness-based selection
        new_fish: List[Fish] = []
        
        # Calculate fitness for all fish that can reproduce
        reproducers = [f for f in self.fish if f.can_reproduce()]
        if reproducers:
            # Sort by fitness (best first)
            reproducers.sort(key=lambda f: f.get_fitness(), reverse=True)
            
            # Better fish reproduce more often (fitness-based probability)
            for f in reproducers:
                # Higher fitness = higher reproduction probability
                fitness = f.get_fitness()
                max_fitness = max([fish.get_fitness() for fish in reproducers]) if reproducers else 1.0
                reproduction_prob = 0.3 + (fitness / max_fitness) * 0.7 if max_fitness > 0 else 0.5
                
                if random.random() < reproduction_prob:
                    f.energy *= 0.5  # reproduction cost (increased from 0.4 to prevent over-reproduction)
                    child_net = f.net.clone()
                    
                    # Adaptive mutation: better fish mutate less (preserve good genes)
                    base_mutation_rate = 0.05
                    base_mutation_scale = 0.15
                    fitness_factor = fitness / max_fitness if max_fitness > 0 else 1.0
                    # Better fitness = less mutation (0.3x to 1.0x of base)
                    mutation_rate = base_mutation_rate * (1.0 - fitness_factor * 0.7)
                    mutation_scale = base_mutation_scale * (1.0 - fitness_factor * 0.7)
                    
                    child_net.mutate(rate=max(0.01, mutation_rate), scale=max(0.05, mutation_scale))
                    
                    # Small position offset
                    angle1 = random.uniform(0, math.tau)
                    angle2 = random.uniform(0, math.pi)
                    dist = random.uniform(5, 20)
                    child_x = clamp(f.x + dist * math.sin(angle2) * math.cos(angle1), 0, WORLD_WIDTH)
                    child_y = clamp(f.y + dist * math.sin(angle2) * math.sin(angle1), 0, WORLD_HEIGHT)
                    child_z = clamp(f.z + dist * math.cos(angle2), 0, WORLD_DEPTH)
                    child_yaw = random.uniform(0, math.tau)
                    child_pitch = random.uniform(-math.pi / 4, math.pi / 4)
                    child_speed = random.uniform(40, 120)
                    child = Fish(
                        x=child_x,
                        y=child_y,
                        z=child_z,
                        vx=math.cos(child_pitch) * math.cos(child_yaw) * child_speed,
                        vy=math.sin(child_pitch) * child_speed,
                        vz=math.cos(child_pitch) * math.sin(child_yaw) * child_speed,
                        pitch=child_pitch,
                        yaw=child_yaw,
                        speed=child_speed,
                        net=child_net,
                        hunger=0.0,
                        age=0.0,
                        energy=15.0,  # Increased from 10.0 to give children a better start
                        size=6.0,
                    )
                    # Initialize RL learner for child (inherits parent's learning ability)
                    # Week 2: Initialize RL learner with both actor and critic networks
                    child_critic_net = FeedForwardNet(input_size=12, hidden_sizes=[16, 16], output_size=1)  # Value function
                    child.rl_learner = RLLearner(child_net, child_critic_net)
                    new_fish.append(child)

        self.fish.extend(new_fish)

        # Cull dead fish; if everyone dies, respawn a new population
        # But preserve some genetic diversity by keeping best performers' genes
        alive_fish = [f for f in self.fish if f.alive]
        dead_fish = [f for f in self.fish if not f.alive]
        
        if not alive_fish:
            # If all fish died, try to learn from the best dead fish
            if dead_fish:
                dead_fish.sort(key=lambda f: f.get_fitness(), reverse=True)
                # Keep top 20% of dead fish's networks as starting point
                top_performers = dead_fish[:max(1, len(dead_fish) // 5)]
                self._init_population_with_seeds([f.net for f in top_performers])
            else:
                self._init_population()
        else:
            self.fish = alive_fish

        # Respawn any food whose delay has elapsed
        if self.pending_food_respawns:
            remaining: list[float] = []
            for t in self.pending_food_respawns:
                if t <= sim_time and len(self.food) < self.max_food:
                    self.spawn_food()
                else:
                    remaining.append(t)
            self.pending_food_respawns = remaining

        # Refill to target cap if manual removal dropped everything (no pending)
        if not self.cluster_mode and len(self.food) < self.max_food and not self.pending_food_respawns:
            deficit = self.max_food - len(self.food)
            if deficit > 0:
                self.spawn_food(deficit)

        # Trim any excess food if cap was lowered
        if len(self.food) > self.max_food:
            self.food = self.food[: self.max_food]

        if self.cluster_mode:
            self.cluster_timer -= dt
            if self.cluster_timer <= 0:
                self._start_new_cluster()

        return total_eaten

