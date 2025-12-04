# 3D Neural Fish Tank: Evolutionary Reinforcement Learning

A high-performance 3D simulation where autonomous agents ("fish") evolve neural networks to survive, eat, and reproduce. This project demonstrates the power of **Evolutionary Algorithms** and **Reinforcement Learning** in a complex, continuous 3D environment.

## Simulation Overview

| ![Simulation Demo](Assets/simulation_demo.gif) | ![Training Progress](Assets/training_graph.png) |
|:----------------------------------------------:|:-----------------------------------------------:|
|           **3D Simulation (Pygame)**           |          **Training Progress (Pygame)**         |

> **Key Features**: 3D Physics, Neural Network Brains, Genetic Evolution, Curriculum Learning, Live Training Visualization.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [How It Works](#-how-it-works)
- [The Brain (Inputs & Outputs)](#-the-brain-inputs--outputs)
- [Evolution & Learning](#-evolution--learning)
- [Features](#-features)
- [Usage](#-usage)
- [Project Structure](#-project-structure)
- [License](#-license)

---

## 🎯 Overview

This project implements a sophisticated **Artificial Life** simulation where agents must learn to navigate a 3D space to find food while managing energy (hunger).

### 1. The Simulation (`main_3d.py`)
A real-time, 3D visual environment built with **Pure Pygame**.
- **Visuals**: Custom 3D rendering engine using Pygame (no OpenGL required). Features perspective projection, camera controls, and HUD.
- **Agents**: Fish are controlled by Feed-Forward Neural Networks.
- **Physics**: Continuous 3D movement with inertia, drag, and collision detection.

### 2. Offline Training (`train_offline.py`)
A headless, high-speed training mode designed for rapid evolution.
- **Speed**: Runs simulation as fast as the CPU allows (no rendering).
- **Curriculum Learning**: Automatically adjusts difficulty based on population performance.
- **Live Graphing**: Displays real-time training metrics (Hunger, Fitness, Difficulty) using a dedicated Pygame window.
- **Resume Capability**: Automatically saves and loads checkpoints, allowing training to be paused and resumed seamlessly.

---

## ⚙️ How It Works

The simulation runs in a continuous loop where every fish makes decisions based on its environment.

1.  **Sensing**: Each fish gathers data about its surroundings (distance to food, current speed, hunger level, etc.).
2.  **Thinking**: This data is fed into the fish's **Neural Network**. The network processes the inputs through hidden layers to calculate the best course of action.
3.  **Acting**: The network outputs control signals (Turn Left/Right, Pitch Up/Down, Accelerate). These signals apply forces to the fish's physics body.
4.  **Surviving**: Fish burn energy to move. They must find and eat green food pellets to replenish energy. If energy drops to zero, they die.
5.  **Evolving**: Fish that eat enough food and survive long enough are allowed to reproduce. Their offspring inherit their "brain" (neural weights) with slight mutations, leading to smarter fish over generations.

---

## 🧠 The Brain (Inputs & Outputs)

Each fish is controlled by a **Dense Feed-Forward Neural Network**. It perceives the world through **12 sensory inputs** and controls its body with **3 motor outputs**.

### 📥 Inputs (12 Neurons)
The fish "sees" the world through these normalized values:

| Input | Description |
| :--- | :--- |
| **Direction X, Y, Z** | A normalized 3D vector pointing to the nearest food pellet. |
| **Distance** | How far away the food is (normalized so closer = higher value). |
| **Velocity to Food** | How fast the fish is currently moving *towards* the food. |
| **Current Speed** | The fish's current movement speed. |
| **Hunger** | Current hunger level (0% to 100%). |
| **Age** | How old the fish is. |
| **Size** | The fish's physical size (grows with age). |
| **Previous Yaw** | The turn rate from the last frame (provides temporal context). |
| **Previous Pitch** | The pitch rate from the last frame. |
| **Previous Throttle** | The speed target from the last frame. |

### 📤 Outputs (3 Neurons)
The network decides how to move based on the inputs:

| Output | Action |
| :--- | :--- |
| **Yaw Rate** | **Turn Left / Right**. Controls horizontal rotation. |
| **Pitch Rate** | **Turn Up / Down**. Controls vertical rotation. |
| **Throttle** | **Target Speed**. Controls how fast the fish wants to swim. |

### Architecture
- **Input Layer**: 12 Neurons
- **Hidden Layers**: 2 Layers of 16 Neurons each (ReLU activation)
- **Output Layer**: 3 Neurons (Tanh activation for smooth -1 to 1 range)

---

## 🧬 Evolution & Learning

The intelligence of the fish emerges from a hybrid system combining **Genetic Algorithms (GA)** and **Reinforcement Learning (RL)**.

### 1. Genetic Evolution (The "Nature" Part)
This process mimics natural selection to optimize the population over generations.

*   **Fitness Function**: A fish's "score" is calculated as:
    $$ Fitness = (Food \times 10) + (Survival \times 2) + (Energy \times 0.5) - (Hunger Penalty) $$
*   **Selection**: Fish with higher fitness are more likely to reproduce. When the entire population dies, the simulation re-seeds using the top 20% of the previous generation's brains.
*   **Adaptive Mutation**: The system uses a dynamic mutation rate.
    *   **High Fitness Fish**: Mutate *less* to preserve their successful genes.
    *   **Low Fitness Fish**: Mutate *more* to explore new behaviors.
    *   Mutations add Gaussian noise to the neural network's weights and biases.

### 2. Reinforcement Learning (The "Nurture" Part)
While evolution optimizes the population over long periods, RL allows individual fish to learn *during their lifetime*.

*   **Algorithm**: **Actor-Critic** (On-Policy).
    *   **Actor**: The decision-making network (Policy).
    *   **Critic**: A secondary network that estimates the "value" of the current state (how good is it to be here?).
*   **Generalized Advantage Estimation (GAE)**: The fish uses the Critic to calculate "advantage"—how much better an action was than expected. This signal is used to update the Actor.
*   **Reward Function**:
    *   **+ Reward**: Eating food (Large), Getting closer to food (Shaped), Staying alive.
    *   **- Penalty**: High hunger, "Thrashing" (rapid, jittery movements), Wall hugging, Wasting energy (swimming too fast without purpose).
*   **Reward Shaping**: Uses **Potential-Based Reward Shaping** ($\Phi(s) = -distance$) to provide a continuous learning signal for moving towards food, without altering the optimal policy.

---

## ✨ Features

- **Curriculum Learning**:
    - The environment adapts to the agents.
    - **Easy Mode**: Fish spawn near food, facing it.
    - **Hard Mode**: Random spawns, requiring active searching.
    - Difficulty adjusts dynamically based on the population's average hunger.
- **Robust Training Pipeline**:
    - **Checkpointing**: Saves top policies and simulation state periodically.
    - **Auto-Resume**: Detects and loads the latest checkpoint on startup.
    - **Live Visualization**: Watch the population's statistics evolve in real-time graphs.

---

## 🚀 Usage

### Running the Visual Simulation
To watch the fish in action (using the latest trained policies or default):
```bash
python main_3d.py
```
- **Controls**:
    - `WASD`: Move Camera
    - `Mouse Drag`: Look around
    - `Scroll`: Zoom
    - `H`: Toggle Help Overlay

### Running Offline Training
To train the population at maximum speed:
```bash
python train_offline.py
```
- A window will open showing live graphs of:
    - **Average Hunger** (Red) vs **Difficulty** (Blue)
    - **Best Fitness** (Green)
    - **Population Count** (Purple)
- Checkpoints are saved to `trained_policies/`.
- Logs are saved to `training_logs/`.

---

## 📊 Project Structure

```
3D-Neural-Fish-Tank/
├── main_3d.py           # Entry point for visual simulation
├── train_offline.py     # Entry point for headless training
├── world.py             # Physics and environment logic
├── entities.py          # Fish and Food classes
├── neural_network.py    # Neural Net implementation
├── rl_learning.py       # Actor-Critic RL implementation
├── training_logger.py   # Graphing and logging utility
├── renderer_3d.py       # Pure Pygame 3D rendering logic
├── constants.py         # Configuration parameters
├── utils.py             # Helper functions
├── requirements.txt     # Python dependencies
└── Assets/              # Images and demos
```

---

## 📄 License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.

---
