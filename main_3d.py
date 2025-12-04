import glob
import math
import os
import random
import pickle
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pygame
from pygame.locals import *

# Import all shared constants from the central constants module so that
# changing them in constants.py automatically updates the 3D view logic.
from constants import (
    WORLD_WIDTH,
    WORLD_HEIGHT,
    WORLD_DEPTH,
    VIEW_WIDTH,
    VIEW_HEIGHT,
    INITIAL_FISH_COUNT,
    DEFAULT_MAX_FOOD,
    FOOD_CAP_MIN,
    FOOD_CAP_MAX,
    FOOD_CAP_STEP,
    FPS,
    MAX_CONSUMPTION_RATE,
    HUNGER_GRAPH_MAX,
    GRAPH_TIME_WINDOW,
    SAVE_DIR,
    SAVE_PATTERN,
    CLUSTER_INTERVAL,
    CLUSTER_RADIUS,
    STATUS_MESSAGE_DURATION,
    CAMERA_ROTATION_SPEED,
    CAMERA_MOVE_SPEED,
    MOUSE_SENSITIVITY,
)


# --- Utility functions ---


from entities import Fish, Food
from neural_network import FeedForwardNet
from utils import clamp, format_sim_time, nn_to_color
from world import World


# --- Entities ---





# --- 3D Rendering ---


# Old OpenGL functions removed - now using pygame-only rendering from renderer_3d.py


# draw_world_3d is now imported from renderer_3d.py


def draw_hud(
        screen: pygame.Surface,
        world: World,
        camera_zoom: float,
        time_scale: float,
        sim_time: float,
        show_graph: bool,
        status_message: str,
):
    lines = [
        "NEURAL FISH TANK 3D",
        f"Fish: {len(world.fish)}",
        f"Food: {len(world.food)}/{world.max_food}",
        f"Pending respawn: {len(world.pending_food_respawns)}",
        f"Zoom: {camera_zoom:.2f}x",
        f"Speed: {time_scale:.1f}x",
        f"Time: {format_sim_time(sim_time)}",
        f"Graph: {'ON' if show_graph else 'OFF'}",
        f"Cluster mode: {'ON' if world.cluster_mode else 'OFF'}",
    ]

    base_height = 20 * (len(lines) + 1)
    extra = 40 if status_message else 20
    hud_height = base_height + extra
    hud_surface = pygame.Surface((320, hud_height), pygame.SRCALPHA)
    hud_surface.fill((0, 0, 0, 160))
    font = pygame.font.Font(None, 24)

    y = 10
    for i, line in enumerate(lines):
        color = (255, 210, 120) if i == 0 else (220, 220, 230)
        text = font.render(line, True, color)
        hud_surface.blit(text, (12, y))
        y += 20

    if status_message:
        status_font = pygame.font.Font(None, 22)
        status = status_font.render(status_message, True, (180, 235, 160))
        hud_surface.blit(status, (12, hud_surface.get_height() - 28))

    hud_width = hud_surface.get_width()
    screen.blit(hud_surface, (VIEW_WIDTH - hud_width - 10, 10))

    hud_width = hud_surface.get_width()
    screen.blit(hud_surface, (VIEW_WIDTH - hud_width - 10, 10))

    # Small hint for help
    hint_font = pygame.font.Font(None, 24)
    hint_text = hint_font.render("Press H for Controls", True, (150, 150, 160))
    screen.blit(hint_text, (10, VIEW_HEIGHT - 30))


def draw_graphs(
        screen: pygame.Surface,
        hunger_history: list[tuple[float, float]],
        consumption_history: list[tuple[float, float]],
        sim_time: float,
        show_graph: bool,
        font: pygame.font.Font,
):
    if not show_graph:
        return

    width = 260
    hunger_height = 80
    consumption_height = 100
    spacing = 12
    margin = 10

    total_height = hunger_height + consumption_height + spacing
    x0 = VIEW_WIDTH - width - margin
    y0 = VIEW_HEIGHT - total_height - margin

    hunger_rect = pygame.Rect(x0, y0, width, hunger_height)
    consumption_rect = pygame.Rect(x0, y0 + hunger_height + spacing, width, consumption_height)

    draw_history_graph(
        screen,
        hunger_rect,
        hunger_history,
        sim_time,
        HUNGER_GRAPH_MAX,
        "avg hunger",
        font,
        y_step=20,
        color=(255, 160, 90),
        smooth_alpha=0.15,
    )

    draw_history_graph(
        screen,
        consumption_rect,
        consumption_history,
        sim_time,
        MAX_CONSUMPTION_RATE,
        "food/sec",
        font,
        y_step=2,
        color=(80, 200, 255),
        smooth_alpha=0.3,
    )


def draw_history_graph(
        screen: pygame.Surface,
        rect: pygame.Rect,
        history: list[tuple[float, float]],
        sim_time: float,
        max_value: float,
        label: str,
        font: pygame.font.Font,
        y_step: float,
        color: Tuple[int, int, int],
        smooth_alpha: float = 0.0,
        time_window: float = GRAPH_TIME_WINDOW,
):
    pygame.draw.rect(screen, (0, 0, 0), rect)
    pygame.draw.rect(screen, (80, 80, 80), rect, 1)

    recent = [(t, v) for (t, v) in history if sim_time - t <= time_window]
    axis_color = (120, 120, 120)
    grid_color = (40, 40, 70)

    # Axes
    pygame.draw.line(screen, axis_color, (rect.x + 30, rect.y + 10), (rect.x + 30, rect.bottom - 20), 1)
    pygame.draw.line(
        screen,
        axis_color,
        (rect.x + 30, rect.bottom - 20),
        (rect.right - 10, rect.bottom - 20),
        1,
    )

    # Grid lines (vertical every 2s)
    for step in range(0, int(time_window) + 1, 2):
        frac = step / time_window if time_window else 0.0
        gx = rect.x + 30 + frac * (rect.width - 40)
        pygame.draw.line(screen, grid_color, (gx, rect.y + 10), (gx, rect.bottom - 20), 1)

    # Horizontal grid
    if y_step > 0:
        current = 0.0
        while current <= max_value:
            frac = current / max_value if max_value else 0.0
            gy = rect.bottom - 20 - frac * (rect.height - 30)
            pygame.draw.line(screen, grid_color, (rect.x + 30, gy), (rect.right - 10, gy), 1)
            current += y_step

    label_surface = font.render(label, True, (200, 200, 200))
    screen.blit(label_surface, (rect.x + 5, rect.y + 5))

    if len(recent) < 2:
        return

    min_time = max(sim_time - time_window, recent[0][0])
    smooth_val = min(recent[0][1], max_value)
    smoothed: list[float] = []
    for _, value in recent:
        value = min(value, max_value)
        if smooth_alpha > 0:
            smooth_val = (1 - smooth_alpha) * smooth_val + smooth_alpha * value
            smoothed.append(smooth_val)
        else:
            smoothed.append(value)

    points = []
    for (t, _), smooth_value in zip(recent, smoothed):
        x_norm = (t - min_time) / time_window if time_window else 0.0
        y_norm = smooth_value / max_value if max_value else 0.0
        px = rect.x + 30 + x_norm * (rect.width - 40)
        py = rect.bottom - 20 - y_norm * (rect.height - 30)
        points.append((px, py))

    if len(points) >= 2:
        pygame.draw.aalines(screen, color, False, points, blend=1)


def draw_help_overlay(screen: pygame.Surface):
    """Draws a popup overlay with control instructions."""
    overlay = pygame.Surface((660, 520), pygame.SRCALPHA)
    overlay.fill((10, 15, 30, 235))

    pygame.draw.rect(overlay, (80, 100, 140), overlay.get_rect(), 3)

    title_font = pygame.font.Font(None, 52)
    header_font = pygame.font.Font(None, 32)
    item_font = pygame.font.Font(None, 26)

    title = title_font.render("CONTROLS", True, (255, 255, 255))
    overlay.blit(title, (overlay.get_width() // 2 - title.get_width() // 2, 15))

    # Organize controls by category
    categories = [
        ("CAMERA", [
            ("Left Click + Drag", "Rotate View"),
            ("Right Click + Drag", "Pan Camera"),
            ("Mouse Wheel", "Zoom In/Out"),
            ("W / S", "Forward / Back"),
            ("A / D", "Strafe Left / Right"),
            ("Q / E", "Move Up / Down"),
            ("Space", "Focus Random Fish"),
        ]),
        ("SIMULATION", [
            ("1 / 2 / 3 / 4", "Speed: 0.5x / 1x / 2x / 4x"),
            ("[ / ]", "Decrease / Increase Food"),
            ("C", "Toggle Cluster Mode"),
            ("R", "Remove All Food"),
            ("G", "Toggle Graphs"),
        ]),
        ("SYSTEM", [
            ("F5", "Save Simulation"),
            ("L", "Load Simulation"),
            ("H", "Toggle This Help"),
            ("Esc", "Open Menu"),
        ]),
    ]

    y_offset = 70
    col_width = 330

    for col_idx, (category, controls) in enumerate(categories):
        x_base = 20 if col_idx < 2 else 340
        if col_idx == 2:
            y_offset = 70  # Reset for second column

        # Category header
        cat_surf = header_font.render(category, True, (100, 200, 255))
        overlay.blit(cat_surf, (x_base, y_offset))
        y_offset += 35

        # Draw line under header
        pygame.draw.line(overlay, (60, 80, 120),
                         (x_base, y_offset - 5),
                         (x_base + 280, y_offset - 5), 2)

        for key, desc in controls:
            # Key background
            key_bg = pygame.Rect(x_base, y_offset, 150, 24)
            pygame.draw.rect(overlay, (30, 40, 60), key_bg, border_radius=4)
            pygame.draw.rect(overlay, (80, 100, 130), key_bg, 1, border_radius=4)

            k_surf = item_font.render(key, True, (255, 220, 120))
            overlay.blit(k_surf, (x_base + 5, y_offset + 2))

            d_surf = item_font.render(desc, True, (220, 220, 230))
            overlay.blit(d_surf, (x_base + 160, y_offset + 2))

            y_offset += 30

    screen.blit(overlay, (VIEW_WIDTH // 2 - 330, VIEW_HEIGHT // 2 - 260))


def draw_menu(
        screen: pygame.Surface,
        options: list[str],
        selected_index: int,
        message: str,
        has_running_sim: bool,
):
    screen.fill((8, 10, 22))

    title_font = pygame.font.Font(None, 64)
    option_font = pygame.font.Font(None, 36)
    message_font = pygame.font.Font(None, 28)

    title = title_font.render("Neural Fish Tank 3D", True, (240, 240, 255))
    subtitle = message_font.render(
        "Select an option to begin", True, (190, 190, 210)
    )

    screen.blit(title, (VIEW_WIDTH / 2 - title.get_width() / 2, 100))
    screen.blit(subtitle, (VIEW_WIDTH / 2 - subtitle.get_width() / 2, 160))

    start_y = 230
    for idx, option in enumerate(options):
        is_selected = idx == selected_index
        bg_rect = pygame.Rect(
            VIEW_WIDTH / 2 - 200,
            start_y + idx * 60,
            400,
            50,
        )
        color = (40, 60, 110) if is_selected else (20, 30, 60)
        pygame.draw.rect(screen, color, bg_rect, border_radius=8)
        pygame.draw.rect(screen, (120, 150, 200), bg_rect, 2, border_radius=8)

        label = option_font.render(option, True, (240, 240, 255))
        screen.blit(
            label,
            (
                VIEW_WIDTH / 2 - label.get_width() / 2,
                start_y + idx * 60 + 10,
            ),
        )

    if message:
        msg = message_font.render(message, True, (255, 180, 140))
        screen.blit(msg, (VIEW_WIDTH / 2 - msg.get_width() / 2, start_y + len(options) * 60 + 20))

    if has_running_sim:
        hint = message_font.render("Press ESC during a run to return to this menu.", True, (180, 180, 200))
        screen.blit(hint, (VIEW_WIDTH / 2 - hint.get_width() / 2, VIEW_HEIGHT - 80))

    footer = message_font.render("Use ↑/↓ and Enter to choose. Esc quits.", True, (160, 160, 180))
    screen.blit(footer, (VIEW_WIDTH / 2 - footer.get_width() / 2, VIEW_HEIGHT - 40))


def save_state(
        path: str,
        world: World,
        camera_distance: float,
        camera_angle_x: float,
        camera_angle_y: float,
        camera_zoom: float,
        time_scale: float,
        sim_time: float,
        consumption_history: list[tuple[float, float]],
        hunger_history: list[tuple[float, float]],
):
    state = {
        "world": world,
        "camera_distance": camera_distance,
        "camera_angle_x": camera_angle_x,
        "camera_angle_y": camera_angle_y,
        "camera_zoom": camera_zoom,
        "time_scale": time_scale,
        "sim_time": sim_time,
        "consumption_history": consumption_history,
        "hunger_history": hunger_history,
    }
    with open(path, "wb") as f:
        pickle.dump(state, f)


def load_state(path: str):
    with open(path, "rb") as f:
        state = pickle.load(f)
    # Handle both old and new camera formats
    if "camera_distance" in state:
        return (
            state["world"],
            state["camera_distance"],
            state["camera_angle_x"],
            state["camera_angle_y"],
            state["camera_zoom"],
            state["time_scale"],
            state["sim_time"],
            state.get("consumption_history", []),
            state.get("hunger_history", []),
        )
    else:
        # Convert old format to new format
        world_diagonal = math.sqrt(WORLD_WIDTH ** 2 + WORLD_HEIGHT ** 2 + WORLD_DEPTH ** 2)
        center_x = WORLD_WIDTH / 2
        center_y = WORLD_HEIGHT / 2
        center_z = WORLD_DEPTH / 2
        old_x = state.get("camera_x", center_x)
        old_y = state.get("camera_y", center_y)
        old_z = state.get("camera_z", center_z)
        dx = old_x - center_x
        dy = old_y - center_y
        dz = old_z - center_z
        distance = math.sqrt(dx * dx + dy * dy + dz * dz) or world_diagonal * 1.5
        angle_x = math.atan2(dx, dz) if (dx != 0 or dz != 0) else 0.5
        angle_y = math.asin(dy / distance) if distance > 0 else 0.3
        return (
            state["world"],
            distance,
            angle_x,
            angle_y,
            state.get("zoom", 0.3),
            state["time_scale"],
            state["sim_time"],
            state.get("consumption_history", []),
            state.get("hunger_history", []),
        )


def generate_save_filename() -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return SAVE_DIR / f"simulation_3d_{timestamp}.pkl"


def list_save_files() -> list[Path]:
    files = list(SAVE_DIR.glob(SAVE_PATTERN))
    files.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
    return files


def draw_load_selector(
        screen: pygame.Surface,
        files: list[Path],
        selected_index: int,
        message: str,
):
    screen.fill((6, 8, 18))

    title_font = pygame.font.Font(None, 60)
    item_font = pygame.font.Font(None, 28)
    info_font = pygame.font.Font(None, 24)

    title = title_font.render("Load Saved Simulation", True, (240, 240, 255))
    screen.blit(title, (VIEW_WIDTH / 2 - title.get_width() / 2, 60))

    if not files:
        empty_text = item_font.render("No saved simulations found.", True, (200, 180, 180))
        screen.blit(empty_text, (VIEW_WIDTH / 2 - empty_text.get_width() / 2, VIEW_HEIGHT / 2))
    else:
        start_y = 150
        max_visible = 8
        offset = max(0, selected_index - max_visible + 1)
        visible = files[offset: offset + max_visible]
        for idx, path in enumerate(visible):
            actual_index = idx + offset
            is_selected = actual_index == selected_index
            bg_rect = pygame.Rect(VIEW_WIDTH / 2 - 260, start_y + idx * 50, 520, 44)
            pygame.draw.rect(screen, (25, 30, 50), bg_rect, border_radius=8)
            if is_selected:
                pygame.draw.rect(screen, (140, 170, 230), bg_rect, 2, border_radius=8)
            label = path.name
            label_surface = item_font.render(label, True, (230, 230, 240))
            screen.blit(label_surface, (bg_rect.x + 15, bg_rect.y + 10))

            try:
                modified = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
                info_surface = info_font.render(modified, True, (180, 180, 200))
                screen.blit(info_surface, (bg_rect.right - info_surface.get_width() - 15, bg_rect.y + 12))
            except OSError:
                pass

    footer = info_font.render("Enter: load  |  Esc: back", True, (180, 180, 200))
    screen.blit(footer, (VIEW_WIDTH / 2 - footer.get_width() / 2, VIEW_HEIGHT - 50))

    if message:
        msg = info_font.render(message, True, (255, 180, 140))
        screen.blit(msg, (VIEW_WIDTH / 2 - msg.get_width() / 2, VIEW_HEIGHT - 80))


def main():
    pygame.init()
    screen = pygame.display.set_mode((VIEW_WIDTH, VIEW_HEIGHT))
    pygame.display.set_caption("Neural Fish Tank 3D - RL & Evolution")
    pygame.mouse.set_visible(False)
    pygame.event.set_grab(True)

    clock = pygame.time.Clock()
    world: World | None = None

    # Camera using spherical coordinates (like fluid sim)
    # Calculate world diagonal to ensure we can see everything
    world_diagonal = math.sqrt(WORLD_WIDTH ** 2 + WORLD_HEIGHT ** 2 + WORLD_DEPTH ** 2)

    # Position camera far enough to see entire world
    camera_distance = world_diagonal * 1.5
    camera_angle_x = 0.5  # Horizontal rotation (45 degrees equivalent)
    camera_angle_y = 0.3  # Vertical rotation (look down slightly)
    camera_zoom = 0.3  # Start zoomed out to see the whole tank
    time_scale = 1.0
    sim_time = 0.0
    show_graph = False
    consumption_history: list[tuple[float, float]] = []
    hunger_history: list[tuple[float, float]] = []

    mode = "menu"  # "menu", "running", "load_select"
    menu_index = 0
    menu_message = ""
    load_message = ""
    load_files: list[Path] = []
    load_index = 0
    load_context = "menu"
    load_type = "state"  # "state" for normal saves, "policy" for trained policies
    status_message = ""
    status_timer = 0.0
    status_message = ""
    status_timer = 0.0

    # Mouse control state
    mouse_left_down = False
    mouse_right_down = False
    show_help = False

    def reset_world():
        """Reset world with a fresh random population."""
        nonlocal world, camera_distance, camera_angle_x, camera_angle_y, camera_zoom, time_scale, sim_time, show_graph, consumption_history, hunger_history
        world = World()
        # Reset camera to default position
        world_diagonal = math.sqrt(WORLD_WIDTH ** 2 + WORLD_HEIGHT ** 2 + WORLD_DEPTH ** 2)
        camera_distance = world_diagonal * 1.5
        camera_angle_x = 0.5
        camera_angle_y = 0.3
        camera_zoom = 0.3
        time_scale = 1.0
        sim_time = 0.0
        show_graph = False
        consumption_history = []
        hunger_history = []

    def list_policy_files() -> list[Path]:
        """List saved trained policy files from offline training."""
        policy_dir = Path("trained_policies")
        if not policy_dir.exists():
            return []
        files = list(policy_dir.glob("policies_step*_t*.pkl"))
        files.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
        return files

    def load_policies_from_file(path: Path):
        """Load FeedForwardNet policies from a policies_*.pkl file."""
        with open(path, "rb") as f:
            payload = pickle.load(f)
        policies = payload.get("policies", [])
        nets = []
        for entry in policies:
            net = entry.get("network")
            if net is not None:
                nets.append(net)
        return nets

    def load_trained_policies_into_world():
        """Replace current population with fish using trained policies from latest file.

        Uses the loaded policies as seeds and generates additional variations so the
        total population is at least INITIAL_FISH_COUNT.
        """
        nonlocal world, sim_time, consumption_history, hunger_history
        files = list_policy_files()
        if not files:
            set_status("No trained policies found in 'trained_policies'")
            return
        latest = files[0]
        try:
            base_nets = load_policies_from_file(latest)
            if not base_nets:
                set_status(f"No networks found in {latest.name}")
                return

            # Sanity-check input dimensionality to avoid matmul errors with old policy files
            expected_dim = 12  # current fish observation size
            first_net = base_nets[0]
            try:
                net_input_dim = first_net.layer_sizes[0]
            except Exception:
                net_input_dim = len(first_net.weights[0][0]) if getattr(first_net, "weights", None) else expected_dim
            if net_input_dim != expected_dim:
                set_status(
                    f"Policy file {latest.name} expects {net_input_dim} inputs, "
                    f"but current fish use {expected_dim}. Please retrain policies."
                )
                return
            if world is None:
                world = World()



            world.fish = []

            # We want a reasonably large population; at least INITIAL_FISH_COUNT,
            # and we also allow multiple variations per loaded policy.
            target_count = max(INITIAL_FISH_COUNT, len(base_nets) * 4)

            for i in range(target_count):


                # Cycle through base networks and create mutated clones
                base_net = base_nets[i % len(base_nets)]
                net = base_net.clone()
                # Small mutation to create variation around the trained policy
                net.mutate(rate=0.02, scale=0.1)

                x = random.uniform(0, WORLD_WIDTH)
                y = random.uniform(0, WORLD_HEIGHT)
                z = random.uniform(0, WORLD_DEPTH)
                yaw = random.uniform(0, math.tau)
                pitch = random.uniform(-math.pi / 4, math.pi / 4)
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
                world.fish.append(fish)

            # Reset sim state but keep camera
            sim_time = 0.0
            consumption_history = []
            hunger_history = []
            set_status(f"Loaded trained policies from {latest.name} (population {len(world.fish)})")
        except Exception as e:
            set_status(f"Failed to load policies: {e}")

    def refresh_load_files():
        """Refresh list of files for current load_type."""
        nonlocal load_files, load_index
        if load_type == "state":
            load_files = list_save_files()
        else:  # "policy"
            load_files = list_policy_files()
        if load_index >= len(load_files):
            load_index = max(0, len(load_files) - 1)

    def enter_load_select(context: str, which: str = "state"):
        """Enter generic load selector.

        which: "state" for simulation save states, "policy" for trained policies.
        """
        nonlocal mode, load_context, load_message, load_type
        load_context = context
        load_type = which
        refresh_load_files()
        if not load_files:
            load_message = "No saved simulations found." if load_type == "state" else "No trained policies found."
        else:
            load_message = ""
        mode = "load_select"

    def set_status(message: str):
        nonlocal status_message, status_timer
        status_message = message
        status_timer = STATUS_MESSAGE_DURATION

    running = True
    while running:
        dt = clock.tick(FPS) / 1000.0
        # dt = 1

        if mode == "menu":
            menu_options = []
            if world is not None:
                menu_options.append("Resume Simulation")
            menu_options.extend(["Start New Simulation", "Load Saved Simulation", "Quit"])
            if menu_index >= len(menu_options):
                menu_index = max(0, len(menu_options) - 1)
        else:
            menu_options = []

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif mode == "menu" and event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_UP, pygame.K_w):
                    menu_index = (menu_index - 1) % len(menu_options)
                elif event.key in (pygame.K_DOWN, pygame.K_s):
                    menu_index = (menu_index + 1) % len(menu_options)
                elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
                    choice = menu_options[menu_index]
                    if choice == "Resume Simulation" and world is not None:
                        mode = "running"
                        menu_message = ""
                        pygame.mouse.set_visible(True)
                        pygame.event.set_grab(False)
                    elif choice == "Start New Simulation":
                        reset_world()
                        mode = "running"
                        menu_message = ""
                        pygame.mouse.set_visible(True)
                        pygame.event.set_grab(False)
                    elif choice == "Load Saved Simulation":
                        enter_load_select("menu")
                    elif choice == "Quit":
                        running = False
                elif event.key == pygame.K_ESCAPE:
                    running = False
            elif mode == "load_select" and event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_UP, pygame.K_w) and load_files:
                    load_index = (load_index - 1) % len(load_files)
                elif event.key in (pygame.K_DOWN, pygame.K_s) and load_files:
                    load_index = (load_index + 1) % len(load_files)
                elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
                    if load_files:
                        path = load_files[load_index]
                        try:
                            if load_type == "state":
                                # Normal simulation state load
                                (
                                    world,
                                    camera_distance,
                                    camera_angle_x,
                                    camera_angle_y,
                                    camera_zoom,
                                    time_scale,
                                    sim_time,
                                    consumption_history,
                                    hunger_history,
                                ) = load_state(str(path))
                                show_graph = False
                                load_message = ""
                                set_status(f"Loaded {path.name}")
                                mode = "running"
                                pygame.mouse.set_visible(True)
                                pygame.event.set_grab(False)
                                if load_context == "menu":
                                    menu_message = ""
                            else:
                                # Policy load: use selected trained policies file
                                if world is None:
                                    world = World()
                                base_nets = load_policies_from_file(path)
                                if not base_nets:
                                    load_message = f"No networks in {path.name}"
                                else:
                                    # Rebuild fish population from these networks with variations


                                    world.fish = []
                                    target_count = max(INITIAL_FISH_COUNT, len(base_nets) * 4)

                                    for i in range(target_count):
                                        base_net = base_nets[i % len(base_nets)]
                                        net = base_net.clone()
                                        net.mutate(rate=0.02, scale=0.1)

                                        x = random.uniform(0, WORLD_WIDTH)
                                        y = random.uniform(0, WORLD_HEIGHT)
                                        z = random.uniform(0, WORLD_DEPTH)
                                        yaw = random.uniform(0, math.tau)
                                        pitch = random.uniform(-math.pi / 4, math.pi / 4)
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
                                        world.fish.append(fish)

                                    sim_time = 0.0
                                    consumption_history = []
                                    hunger_history = []
                                    show_graph = False
                                    load_message = ""
                                    set_status(f"Loaded policies from {path.name} (population {len(world.fish)})")
                                    mode = "running"
                                    pygame.mouse.set_visible(True)
                                    pygame.event.set_grab(False)
                                    if load_context == "menu":
                                        menu_message = ""
                        except Exception as e:
                            load_message = f"Failed to load: {e}"
                elif event.key == pygame.K_r:
                    refresh_load_files()
                    if not load_files:
                        load_message = "No saved simulations found."
                elif event.key == pygame.K_ESCAPE:
                    mode = load_context if load_context != "menu" else "menu"
                    if mode == "menu":
                        menu_message = ""
                    load_message = ""
            elif mode == "running" and event.type == pygame.KEYDOWN:
                if event.key == pygame.K_h:
                    show_help = not show_help
                elif event.key == pygame.K_g:
                    show_graph = not show_graph
                elif event.key == pygame.K_F5 and world is not None:
                    try:
                        filename = generate_save_filename()
                        save_state(
                            str(filename),
                            world,
                            camera_distance,
                            camera_angle_x,
                            camera_angle_y,
                            camera_zoom,
                            time_scale,
                            sim_time,
                            consumption_history,
                            hunger_history,
                        )
                        set_status(f"Saved {filename.name}")
                    except Exception as e:
                        set_status(f"Save failed: {e}")
                elif event.key in (pygame.K_l, pygame.K_F9):
                    pygame.mouse.set_visible(True)
                    pygame.event.set_grab(False)
                    # Normal simulation save-state loading
                    enter_load_select("running", "state")
                elif event.key == pygame.K_p:
                    # Open trained policy file selector (can be used from running mode)
                    pygame.mouse.set_visible(True)
                    pygame.event.set_grab(False)
                    enter_load_select("running", "policy")
                elif event.key == pygame.K_r and world is not None:
                    removed = world.remove_all_food(sim_time)
                    set_status(f"Removed {removed} food")
                elif event.key == pygame.K_c and world is not None:
                    world.toggle_cluster_mode()
                    set_status(f"Cluster {'ON' if world.cluster_mode else 'OFF'}")
                elif event.key in (pygame.K_LEFTBRACKET, pygame.K_MINUS) and world is not None:
                    world.adjust_food_cap(-FOOD_CAP_STEP)
                    set_status(f"Food cap {world.max_food}")
                elif event.key in (pygame.K_RIGHTBRACKET, pygame.K_EQUALS) and world is not None:
                    world.adjust_food_cap(FOOD_CAP_STEP)
                    set_status(f"Food cap {world.max_food}")
                elif event.key == pygame.K_ESCAPE:
                    pygame.mouse.set_visible(True)
                    pygame.event.set_grab(False)
                    mode = "menu"
                    menu_message = "Simulation paused."
            elif mode == "running":
                if event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1:  # Left click
                        mouse_left_down = True
                        pygame.event.set_grab(True)
                        pygame.mouse.set_visible(False)
                    elif event.button == 3:  # Right click
                        mouse_right_down = True
                        pygame.event.set_grab(True)
                        pygame.mouse.set_visible(False)
                    elif event.button == 4:  # Scroll up
                        camera_zoom *= 1.1
                    elif event.button == 5:  # Scroll down
                        camera_zoom /= 1.1
                    camera_zoom = clamp(camera_zoom, 0.1, 3.0)

                elif event.type == pygame.MOUSEBUTTONUP:
                    if event.button == 1:
                        mouse_left_down = False
                    elif event.button == 3:
                        mouse_right_down = False

                    if not mouse_left_down and not mouse_right_down:
                        pygame.event.set_grab(False)
                        pygame.mouse.set_visible(True)

                elif event.type == pygame.MOUSEMOTION:
                    dx, dy = event.rel
                    if mouse_left_down:
                        # Rotate camera (like fluid sim)
                        rotation_speed = 0.005
                        camera_angle_x += dx * rotation_speed
                        camera_angle_y = clamp(
                            camera_angle_y - dy * rotation_speed,
                            -math.pi / 2 + 0.1,
                            math.pi / 2 - 0.1
                        )
                    elif mouse_right_down:
                        # Adjust camera distance (zoom in/out by moving closer/farther)
                        distance_speed = camera_distance * 0.001
                        camera_distance = clamp(
                            camera_distance - dy * distance_speed,
                            500.0,
                            5000.0
                        )

        if status_timer > 0:
            status_timer -= dt
            if status_timer <= 0:
                status_message = ""

        if mode == "running" and world is not None:
            keys = pygame.key.get_pressed()
            rotation_speed = 0.02

            # Camera rotation with arrow keys (like fluid sim)
            if keys[pygame.K_LEFT]:
                camera_angle_x -= rotation_speed
            if keys[pygame.K_RIGHT]:
                camera_angle_x += rotation_speed
            if keys[pygame.K_UP]:
                camera_angle_y = max(camera_angle_y - rotation_speed, -math.pi / 2 + 0.1)
            if keys[pygame.K_DOWN]:
                camera_angle_y = min(camera_angle_y + rotation_speed, math.pi / 2 - 0.1)

            # Zoom controls
            if keys[pygame.K_EQUALS] or keys[pygame.K_PLUS]:
                camera_zoom = min(camera_zoom * 1.01, 3.0)
            if keys[pygame.K_MINUS] or keys[pygame.K_UNDERSCORE]:
                camera_zoom = max(camera_zoom / 1.01, 0.1)

            # Distance controls (Q/E)
            if keys[pygame.K_q]:
                camera_distance = min(camera_distance * 1.01, 5000.0)
            if keys[pygame.K_e]:
                camera_distance = max(camera_distance / 1.01, 500.0)

            # Time scaling controls
            if keys[pygame.K_1]:
                time_scale = 0.5
            if keys[pygame.K_2]:
                time_scale = 1.0
            if keys[pygame.K_3]:
                time_scale = 2.0
            if keys[pygame.K_4]:
                time_scale = 4.0

            sim_dt = dt * time_scale
            sim_time += sim_dt

            eaten = world.update(sim_dt, sim_time)
            if sim_dt > 0:
                rate = eaten / sim_dt
                consumption_history.append((sim_time, rate))
                # Keep only recent history
                cutoff = sim_time - (GRAPH_TIME_WINDOW + 1.0)
                consumption_history = [(t, r) for (t, r) in consumption_history if t >= cutoff]
                avg_hunger = world.average_hunger()
                hunger_history.append((sim_time, avg_hunger))
                hunger_history = [(t, h) for (t, h) in hunger_history if t >= cutoff]

            # Render 3D scene using pygame
            from renderer_3d import draw_world_3d
            draw_world_3d(
                screen,
                world,
                camera_distance,
                camera_angle_x,
                camera_angle_y,
                camera_zoom,
            )

            # Draw HUD overlay directly on screen
            draw_graphs(
                screen,
                hunger_history,
                consumption_history,
                sim_time,
                show_graph,
                pygame.font.Font(None, 24),
            )

            draw_hud(screen, world, camera_zoom, time_scale, sim_time, show_graph, status_message)

            if show_help:
                draw_help_overlay(screen)
        elif mode == "menu":
            # Draw menu directly on screen
            draw_menu(screen, menu_options, menu_index, menu_message, world is not None)
        elif mode == "load_select":
            # Draw load selector directly on screen
            draw_load_selector(screen, load_files, load_index, load_message)

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()

