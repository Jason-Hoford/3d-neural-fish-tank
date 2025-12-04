"""3D rendering functions using pure pygame (no OpenGL)."""
import math
from typing import List, Tuple, Optional

import pygame

from constants import VIEW_HEIGHT, VIEW_WIDTH, WORLD_DEPTH, WORLD_HEIGHT, WORLD_WIDTH
from entities import Fish, Food
from utils import nn_to_color, clamp
from world import World


def v3_add(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """Vector addition."""
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v3_sub(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """Vector subtraction."""
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v3_dot(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    """Dot product."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v3_cross(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """Cross product."""
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def v3_length(a: Tuple[float, float, float]) -> float:
    """Vector length."""
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def v3_normalize(a: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """Normalize vector."""
    length = v3_length(a)
    if length <= 1e-8:
        return (0.0, 0.0, 1.0)
    inv = 1.0 / length
    return (a[0] * inv, a[1] * inv, a[2] * inv)


class Camera3D:
    """3D camera using spherical coordinates (like fluid sim)."""
    
    def __init__(self):
        # Camera position in spherical coordinates
        self.center = (WORLD_WIDTH / 2, WORLD_HEIGHT / 2, WORLD_DEPTH / 2)
        self.distance = 2000.0  # Distance from center
        self.angle_x = 0.5  # Horizontal rotation (yaw)
        self.angle_y = 0.3  # Vertical rotation (pitch)
        self.zoom = 1.0
        
        # Perspective projection parameters
        self.fov = math.pi / 4.0  # 45 degrees
        self.near_plane = 0.1
        self.far_plane = 10000.0
        
        # Screen dimensions
        self.pixel_width = VIEW_WIDTH
        self.pixel_height = VIEW_HEIGHT
    
    def get_camera_position(self) -> Tuple[float, float, float]:
        """Get camera position in world space."""
        cam_x = self.distance * math.cos(self.angle_y) * math.sin(self.angle_x)
        cam_y = self.distance * math.sin(self.angle_y)
        cam_z = self.distance * math.cos(self.angle_y) * math.cos(self.angle_x)
        return (
            self.center[0] + cam_x,
            self.center[1] + cam_y,
            self.center[2] + cam_z
        )
    
    def project_point(self, pos: Tuple[float, float, float]) -> Optional[Tuple[int, int, float]]:
        """
        Project 3D world position to 2D screen coordinates using proper perspective projection.
        Returns (screen_x, screen_y, depth) or None if behind camera.
        """
        camera_pos = self.get_camera_position()
        look_at = self.center
        
        # Calculate forward vector (camera to look_at)
        forward = v3_normalize(v3_sub(look_at, camera_pos))
        
        # Calculate right and up vectors
        up_world = (0.0, 1.0, 0.0)
        right = v3_normalize(v3_cross(forward, up_world))
        up = v3_normalize(v3_cross(right, forward))
        
        # Vector from camera to point
        to_point = v3_sub(pos, camera_pos)
        
        # Transform to camera space
        x_cam = v3_dot(to_point, right)
        y_cam = v3_dot(to_point, up)
        z_cam = v3_dot(to_point, forward)
        
        # Check if behind camera
        if z_cam < self.near_plane:
            return None
        
        # Perspective projection
        aspect = self.pixel_width / self.pixel_height
        fov_scale = 1.0 / math.tan(self.fov / 2.0)
        
        # Project to screen space
        x_proj = (x_cam / z_cam) * fov_scale * self.zoom / aspect
        y_proj = (y_cam / z_cam) * fov_scale * self.zoom
        
        # Convert to pixel coordinates
        screen_x = int(self.pixel_width * 0.5 + x_proj * self.pixel_width * 0.5)
        screen_y = int(self.pixel_height * 0.5 - y_proj * self.pixel_height * 0.5)
        
        return (screen_x, screen_y, z_cam)


def draw_circle_3d(screen: pygame.Surface, camera: Camera3D, 
                   pos: Tuple[float, float, float], radius: float, color: Tuple[int, int, int]):
    """Draw a 3D circle (sphere projection) on the screen."""
    projected = camera.project_point(pos)
    if projected is None:
        return
    
    screen_x, screen_y, depth = projected
    
    # Scale radius based on depth (perspective)
    scale = 1.0 / max(depth * 0.001, 0.1)
    screen_radius = max(2, int(radius * scale * camera.zoom))
    
    # Fade color based on depth
    depth_factor = min(1.0, max(0.4, 1.0 - (depth - camera.near_plane) / 3000.0))
    faded_color = tuple(int(c * depth_factor) for c in color)
    
    # Draw filled circle with outline
    pygame.draw.circle(screen, faded_color, (screen_x, screen_y), screen_radius)
    pygame.draw.circle(screen, tuple(min(255, c + 40) for c in faded_color), (screen_x, screen_y), screen_radius, 1)


def draw_fish_3d(screen: pygame.Surface, camera: Camera3D, fish: Fish):
    """Draw a fish as a 3D triangle pointing in its direction."""
    if not fish.alive:
        return
    
    color = nn_to_color(fish.net.weights)
    size = fish.size
    
    # Calculate fish orientation vectors
    forward_x = math.cos(fish.pitch) * math.cos(fish.yaw)
    forward_y = math.sin(fish.pitch)
    forward_z = math.cos(fish.pitch) * math.sin(fish.yaw)
    
    # Right vector (perpendicular to forward)
    right_x = -math.sin(fish.yaw)
    right_z = math.cos(fish.yaw)
    
    # Up vector (perpendicular to forward and right)
    up_x = -math.sin(fish.pitch) * math.cos(fish.yaw)
    up_y = math.cos(fish.pitch)
    up_z = -math.sin(fish.pitch) * math.sin(fish.yaw)
    
    # Fish shape: triangle pointing forward
    nose = (
        fish.x + forward_x * size * 1.2,
        fish.y + forward_y * size * 1.2,
        fish.z + forward_z * size * 1.2
    )
    
    # Base points (behind the nose)
    base_offset = -size * 0.4
    left = (
        fish.x + forward_x * base_offset + right_x * size * 0.7,
        fish.y + forward_y * base_offset + up_y * size * 0.4,
        fish.z + forward_z * base_offset + right_z * size * 0.7
    )
    right = (
        fish.x + forward_x * base_offset - right_x * size * 0.7,
        fish.y + forward_y * base_offset - up_y * size * 0.4,
        fish.z + forward_z * base_offset - right_z * size * 0.7
    )
    
    # Project all points
    nose_proj = camera.project_point(nose)
    left_proj = camera.project_point(left)
    right_proj = camera.project_point(right)
    
    if nose_proj is None or left_proj is None or right_proj is None:
        return
    
    # Get depth for sorting (use average)
    depth = (nose_proj[2] + left_proj[2] + right_proj[2]) / 3
    
    # Fade color based on depth
    depth_factor = min(1.0, max(0.5, 1.0 - (depth - camera.near_plane) / 3000.0))
    faded_color = tuple(int(c * depth_factor) for c in color)
    
    # Draw triangle with outline
    points = [
        (nose_proj[0], nose_proj[1]),
        (left_proj[0], left_proj[1]),
        (right_proj[0], right_proj[1])
    ]
    
    pygame.draw.polygon(screen, faded_color, points)
    pygame.draw.polygon(screen, tuple(min(255, c + 50) for c in faded_color), points, 2)


def draw_world_3d(
    screen: pygame.Surface,
    world: World,
    camera_distance: float,
    camera_angle_x: float,
    camera_angle_y: float,
    camera_zoom: float,
):
    """Render the 3D world using pure pygame with improved camera system."""
    # Clear screen with dark blue background
    screen.fill((10, 10, 30))
    
    # Create camera
    camera = Camera3D()
    camera.distance = camera_distance
    camera.angle_x = camera_angle_x
    camera.angle_y = camera_angle_y
    camera.zoom = camera_zoom
    
    # Collect all drawable objects with depth for sorting
    drawables: List[Tuple[float, callable]] = []
    
    # Collect food
    for food in world.food:
        projected = camera.project_point((food.x, food.y, food.z))
        if projected:
            depth = projected[2]
            drawables.append((depth, lambda f=food: draw_circle_3d(
                screen, camera, (f.x, f.y, f.z), f.radius, (200, 200, 80)
            )))
    
    # Collect fish
    for fish in world.fish:
        if fish.alive:
            projected = camera.project_point((fish.x, fish.y, fish.z))
            if projected:
                depth = projected[2]
                drawables.append((depth, lambda f=fish: draw_fish_3d(screen, camera, f)))
    
    # Sort by depth (back to front)
    drawables.sort(key=lambda x: x[0], reverse=True)
    
    # Draw all objects
    for _, draw_func in drawables:
        draw_func()
    
    # Draw tank boundaries (wireframe box) - draw after objects for better visibility
    border_color = (100, 120, 180)
    corners = [
        (0, 0, 0),
        (WORLD_WIDTH, 0, 0),
        (WORLD_WIDTH, 0, WORLD_DEPTH),
        (0, 0, WORLD_DEPTH),
        (0, WORLD_HEIGHT, 0),
        (WORLD_WIDTH, WORLD_HEIGHT, 0),
        (WORLD_WIDTH, WORLD_HEIGHT, WORLD_DEPTH),
        (0, WORLD_HEIGHT, WORLD_DEPTH),
    ]
    
    # Project corners
    projected_corners = []
    for corner in corners:
        proj = camera.project_point(corner)
        if proj and proj[2] > 0:
            projected_corners.append((proj[0], proj[1]))
        else:
            projected_corners.append(None)
    
    # Draw edges
    edges = [
        # Bottom face
        (0, 1), (1, 2), (2, 3), (3, 0),
        # Top face
        (4, 5), (5, 6), (6, 7), (7, 4),
        # Vertical edges
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    
    for edge in edges:
        p1_idx, p2_idx = edge
        if (p1_idx < len(projected_corners) and p2_idx < len(projected_corners) and
            projected_corners[p1_idx] is not None and projected_corners[p2_idx] is not None):
            p1 = projected_corners[p1_idx]
            p2 = projected_corners[p2_idx]
            pygame.draw.line(screen, border_color, p1, p2, 2)
