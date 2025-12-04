import csv
import pygame
from pathlib import Path
from typing import List, Dict, Any

class TrainingLogger:
    def __init__(self, log_dir: str = "training_logs", live_plot: bool = False):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.data_file = self.log_dir / "training_data.csv"
        self.graph_file = self.log_dir / "training_graph.png"
        
        self.history: List[Dict[str, Any]] = []
        self.live_plot = live_plot
        
        # Pygame setup
        self.width = 800
        self.height = 600
        if self.live_plot:
            pygame.init()
            self.screen = pygame.display.set_mode((self.width, self.height))
            pygame.display.set_caption("Training Progress")
            self.font = pygame.font.SysFont("Arial", 16)
            self.title_font = pygame.font.SysFont("Arial", 20, bold=True)
        
        # Load existing data if available
        if self.data_file.exists():
            self._load_data()
            
    def _load_data(self):
        """Load history from existing CSV file."""
        try:
            with open(self.data_file, 'r', newline='') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    self.history.append({
                        "step": int(row["step"]),
                        "sim_time": float(row["sim_time"]),
                        "difficulty": float(row["difficulty"]),
                        "avg_hunger": float(row["avg_hunger"]),
                        "best_fitness": float(row["best_fitness"]),
                        "alive_count": int(row["alive_count"])
                    })
            print(f"[Logger] Loaded {len(self.history)} data points from {self.data_file}")
        except Exception as e:
            print(f"[Logger] Failed to load existing data: {e}")

    def log(self, step: int, sim_time: float, difficulty: float, avg_hunger: float, best_fitness: float, alive_count: int):
        """Record a new data point."""
        entry = {
            "step": step,
            "sim_time": sim_time,
            "difficulty": difficulty,
            "avg_hunger": avg_hunger,
            "best_fitness": best_fitness,
            "alive_count": alive_count
        }
        self.history.append(entry)
        
        # Append to CSV immediately
        file_exists = self.data_file.exists()
        with open(self.data_file, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=entry.keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(entry)

    def _draw_graph(self, surface, rect, data, color, title, min_val=None, max_val=None, y_label="Value", x_values=None):
        """Helper to draw a single line graph with grid and labels."""
        x, y, w, h = rect
        
        # Padding for axes labels
        padding_left = 50
        padding_bottom = 30
        padding_top = 30
        padding_right = 20
        
        graph_x = x + padding_left
        graph_y = y + padding_top
        graph_w = w - padding_left - padding_right
        graph_h = h - padding_top - padding_bottom
        
        # Draw background and border
        pygame.draw.rect(surface, (30, 30, 30), rect)
        pygame.draw.rect(surface, (100, 100, 100), rect, 1)
        
        # Title
        title_surf = self.title_font.render(title, True, (220, 220, 220))
        surface.blit(title_surf, (x + (w - title_surf.get_width()) // 2, y + 5))
        
        if len(data) < 2:
            return

        # Determine range
        if min_val is None: min_val = min(data)
        if max_val is None: max_val = max(data)
        if max_val == min_val: max_val += 1e-5
        
        # Grid and Y-axis labels
        num_y_ticks = 5
        for i in range(num_y_ticks + 1):
            val = min_val + (max_val - min_val) * (i / num_y_ticks)
            py = graph_y + graph_h - (i / num_y_ticks) * graph_h
            
            # Grid line
            pygame.draw.line(surface, (60, 60, 60), (graph_x, py), (graph_x + graph_w, py), 1)
            
            # Label
            label = self.font.render(f"{val:.1f}", True, (180, 180, 180))
            surface.blit(label, (graph_x - label.get_width() - 5, py - label.get_height() // 2))

        # X-axis labels (Steps)
        if x_values and len(x_values) >= 2:
            # Draw Start, Mid, End labels
            num_x_ticks = 3
            for i in range(num_x_ticks):
                idx = int(i * (len(x_values) - 1) / (num_x_ticks - 1))
                val = x_values[idx]
                px = graph_x + (i / (num_x_ticks - 1)) * graph_w
                
                label = self.font.render(f"{val:,}", True, (150, 150, 150))
                # Center align text
                lx = px - label.get_width() // 2
                # Ensure it doesn't go out of bounds
                if i == 0: lx = graph_x
                if i == num_x_ticks - 1: lx = graph_x + graph_w - label.get_width()
                
                surface.blit(label, (lx, graph_y + graph_h + 5))
        
        # Draw points
        points = []
        num_points = len(data)
        for i, val in enumerate(data):
            px = graph_x + (i / (num_points - 1)) * graph_w
            # Invert Y (screen coords)
            # Clamp value to range to avoid drawing outside
            clamped_val = max(min_val, min(max_val, val))
            py = graph_y + graph_h - ((clamped_val - min_val) / (max_val - min_val)) * graph_h
            points.append((px, py))
            
        if len(points) > 1:
            pygame.draw.lines(surface, color, False, points, 2)
            
        # Draw latest value
        val_text = f"Current: {data[-1]:.2f}"
        val_surf = self.font.render(val_text, True, color)
        surface.blit(val_surf, (graph_x + graph_w - val_surf.get_width(), graph_y - 20))
        
        # X Axis Title
        x_label_surf = self.font.render("Simulation Steps", True, (150, 150, 150))
        surface.blit(x_label_surf, (graph_x + (graph_w - x_label_surf.get_width()) // 2, graph_y + graph_h + 20))

    def plot(self):
        """Generate and save the training graph using Pygame."""
        if not self.live_plot or not self.history:
            return

        # Handle events to keep window responsive
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pass

        self.screen.fill((0, 0, 0))
        
        steps = [h["step"] for h in self.history]
        difficulty = [h["difficulty"] for h in self.history]
        avg_hunger = [h["avg_hunger"] for h in self.history]
        best_fitness = [h["best_fitness"] for h in self.history]
        alive = [h["alive_count"] for h in self.history]
        
        # Layout: 3 graphs stacked
        margin = 20
        graph_height = (self.height - 4 * margin) / 3
        
        # Graph 1: Difficulty (Blue) & Hunger (Red)
        rect1 = (margin, margin, self.width - 2*margin, graph_height)
        self._draw_graph(self.screen, rect1, avg_hunger, (255, 100, 100), "Avg Hunger (Red) vs Difficulty (Blue)", min_val=0, max_val=100, x_values=steps)
        
        # Overlay Difficulty
        x, y, w, h = rect1
        # Adjust for padding used in _draw_graph
        padding_left = 50
        padding_right = 20
        padding_top = 30
        padding_bottom = 30
        
        graph_x = x + padding_left
        graph_y = y + padding_top
        graph_w = w - padding_left - padding_right
        graph_h = h - padding_top - padding_bottom

        diff_points = []
        if len(difficulty) > 1:
            for i, val in enumerate(difficulty):
                px = graph_x + (i / (len(difficulty) - 1)) * graph_w
                py = graph_y + graph_h - (val / 1.0) * graph_h # 0-1 scale
                diff_points.append((px, py))
            if len(diff_points) > 1:
                pygame.draw.lines(self.screen, (100, 100, 255), False, diff_points, 2)
            
        # Graph 2: Best Fitness (Green)
        rect2 = (margin, margin*2 + graph_height, self.width - 2*margin, graph_height)
        self._draw_graph(self.screen, rect2, best_fitness, (100, 255, 100), "Best Fitness", x_values=steps)
        
        # Graph 3: Alive Count (Purple)
        rect3 = (margin, margin*3 + graph_height*2, self.width - 2*margin, graph_height)
        self._draw_graph(self.screen, rect3, alive, (200, 100, 255), "Alive Fish", min_val=0, x_values=steps)

        pygame.display.flip()
        
        # Save to file
        pygame.image.save(self.screen, self.graph_file)
