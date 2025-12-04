"""Offline/headless training loop for the 3D Neural Fish Tank.

Runs the world as fast as possible without any rendering and periodically:
- prints training status
- saves the weights (neural networks) of the top-performing fish

You can run this with your venv Python, e.g.:
    python train_offline.py
"""

from __future__ import annotations

import os
import time
import pickle
import pygame
from pathlib import Path
from typing import List, Tuple

from constants import GRAPH_TIME_WINDOW
from entities import Fish
from utils import format_sim_time
from world import World
from training_logger import TrainingLogger


# --- Training configuration ---

# Simulated time step per update (seconds of sim time)
# NOTE: Larger values make simulated time advance much faster relative to real time,
# at the cost of coarser physics and learning steps.
# Simulated time step per update (seconds of sim time)
# NOTE: Larger values make simulated time advance much faster relative to real time,
# at the cost of coarser physics and learning steps.
SIM_DT = 1  # Fixed: Match main_3d.py physics step for consistent learning

# Total simulated time to run (in seconds).
# Example: 3 years ~ 3 * 365 * 24 * 3600
TOTAL_SIM_TIME = 3 * 365 * 24 * 3600

# How often (in steps) to print status to the console
STATUS_PRINT_INTERVAL_STEPS = 1_000

# How often (in steps) to save top-performing policies
SAVE_POLICIES_INTERVAL_STEPS = 10_000

# How many top fish policies to save each time
TOP_K_POLICIES_TO_SAVE = 10

# Output directory for saved policy weights
POLICY_SAVE_DIR = Path("trained_policies")


def get_best_fish(world: World, k: int) -> List[Fish]:
    """Return the top-k fish by fitness (alive ones preferred)."""
    # Prefer alive fish, but fall back to all fish if needed
    candidates = [f for f in world.fish if f.alive]
    if not candidates:
        candidates = list(world.fish)

    if not candidates:
        return []

    # Sort by fitness (descending)
    candidates.sort(key=lambda f: f.get_fitness(), reverse=True)
    return candidates[: max(1, min(k, len(candidates)))]


def save_top_policies(
    world: World,
    step: int,
    sim_time: float,
    out_dir: Path = POLICY_SAVE_DIR,
    k: int = TOP_K_POLICIES_TO_SAVE,
) -> Path | None:
    """Save the neural network weights of the top-k fish to a pickle file."""
    out_dir.mkdir(parents=True, exist_ok=True)

    top_fish = get_best_fish(world, k)
    if not top_fish:
        return None

    payload: List[dict] = []
    for rank, fish in enumerate(top_fish):
        payload.append(
            {
                "rank": rank,
                "fitness": fish.get_fitness(),
                "age": fish.age,
                "hunger": fish.hunger,
                "total_food_eaten": fish.total_food_eaten,
                "lifetime_fitness": fish.lifetime_fitness,
                # Full network object (includes weights & biases)
                "network": fish.net,
            }
        )

    # Use both step and sim_time in filename for easier tracking
    filename = out_dir / f"policies_step{step}_t{int(sim_time)}.pkl"
    with open(filename, "wb") as f:
        pickle.dump(
            {
                "step": step,
                "sim_time": sim_time,
                "difficulty": world.difficulty,
                "top_k": k,
                "policies": payload,
            },
            f,
        )

    return filename


def print_status(world: World, step: int, sim_time: float, last_save_path: Path | None) -> None:
    """Print a concise training status line to the console."""
    fish_alive = sum(1 for f in world.fish if f.alive)
    total_fish = len(world.fish)
    avg_hunger = world.average_hunger()

    best_fish_list = get_best_fish(world, 1)
    best_fitness = best_fish_list[0].get_fitness() if best_fish_list else 0.0
    best_age = best_fish_list[0].age if best_fish_list else 0.0

    formatted_time = format_sim_time(sim_time)

    save_info = f", last_save={last_save_path.name}" if last_save_path is not None else ""

    print(
        f"[train] step={step:,}  sim_time={formatted_time}  "
        f"alive={fish_alive}/{total_fish}  "
        f"avg_hunger={avg_hunger:5.2f}  "
        f"best_fitness={best_fitness:7.2f}  "
        f"best_age={best_age:6.2f}  "
        f"difficulty={world.difficulty:.2f}"
        f"{save_info}"
    )


def load_latest_checkpoint(policy_dir: Path = POLICY_SAVE_DIR) -> dict | None:
    """Find and load the most recent policy checkpoint."""
    if not policy_dir.exists():
        return None
    
    files = list(policy_dir.glob("policies_step*_t*.pkl"))
    if not files:
        return None
        
    # Sort by modification time (newest first)
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    latest_file = files[0]
    
    try:
        with open(latest_file, "rb") as f:
            data = pickle.load(f)
        print(f"[train] Found checkpoint: {latest_file.name}")
        return data
    except Exception as e:
        print(f"[train] Failed to load checkpoint {latest_file}: {e}")
        return None


def run_offline_training() -> None:
    """Run the world simulation as fast as possible without rendering."""
    world = World()
    logger = TrainingLogger(live_plot=True)
    
    # Try to resume from checkpoint
    checkpoint = load_latest_checkpoint()
    
    if checkpoint:
        sim_time = checkpoint.get("sim_time", 0.0)
        step = checkpoint.get("step", 0)
        world.difficulty = checkpoint.get("difficulty", 0.0)
        
        # Load policies to seed the population
        policies_data = checkpoint.get("policies", [])
        seed_nets = [p["network"] for p in policies_data if "network" in p]
        
        if seed_nets:
            print(f"[train] Resuming from step {step:,}, time {format_sim_time(sim_time)}, difficulty {world.difficulty:.2f}")
            print(f"[train] Seeding population with {len(seed_nets)} saved policies...")
            world._init_population_with_seeds(seed_nets)
        else:
            print("[train] Checkpoint found but contained no policies. Starting fresh.")
            world.difficulty = 0.0
            sim_time = 0.0
            step = 0
    else:
        print("[train] No checkpoint found. Starting fresh.")
        # Curriculum Learning: Start easy
        world.difficulty = 0.0
        sim_time = 0.0
        step = 0

    start_wall_time = time.time()
    last_save_path: Path | None = None

    print("[train] Starting offline training loop...")
    print(f"[train] Target simulated time: {TOTAL_SIM_TIME} seconds (~{format_sim_time(TOTAL_SIM_TIME)})")

    while sim_time < TOTAL_SIM_TIME:
        step += 1

        # One simulation step
        eaten = world.update(SIM_DT, sim_time)
        sim_time += SIM_DT

        # Periodic status print
        if step % STATUS_PRINT_INTERVAL_STEPS == 0:
            elapsed_wall = time.time() - start_wall_time
            speedup = sim_time / max(elapsed_wall, 1e-6)
            print_status(world, step, sim_time, last_save_path)
            print(f"[train] Wall_clock={elapsed_wall:7.2f}s  Sim_speed={speedup:8.2f}x real time")
            
            # Curriculum Learning Update
            avg_hunger = world.average_hunger()
            if avg_hunger < 20.0:
                # Too easy, graduate them
                world.difficulty = min(1.0, world.difficulty + 0.05)
            elif avg_hunger > 80.0:
                # Too hard, ease up
                world.difficulty = max(0.0, world.difficulty - 0.02)
            
            # Log data
            best_fish_list = get_best_fish(world, 1)
            best_fitness = best_fish_list[0].get_fitness() if best_fish_list else 0.0
            fish_alive = sum(1 for f in world.fish if f.alive)
            
            logger.log(
                step=step,
                sim_time=sim_time,
                difficulty=world.difficulty,
                avg_hunger=avg_hunger,
                best_fitness=best_fitness,
                alive_count=fish_alive
            )
            
            # Update graph periodically (every status update = 1000 steps)
            if step % STATUS_PRINT_INTERVAL_STEPS == 0:
                logger.plot()

        # Periodic policy saving
        if step % SAVE_POLICIES_INTERVAL_STEPS == 0:
            saved_path = save_top_policies(world, step, sim_time)
            if saved_path is not None:
                last_save_path = saved_path
                print(f"[train] Saved top-{TOP_K_POLICIES_TO_SAVE} policies to: {saved_path}")

    elapsed_wall = time.time() - start_wall_time
    speedup = sim_time / max(elapsed_wall, 1e-6)
    print("[train] Finished offline training.")
    print(f"[train] Total steps={step:,}, sim_time={format_sim_time(sim_time)}, wall_clock={elapsed_wall:7.2f}s")
    print(f"[train] Average simulation speedup: {speedup:8.2f}x real time")
    
    pygame.quit()


if __name__ == "__main__":
    run_offline_training()


