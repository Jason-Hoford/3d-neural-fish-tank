"""Utility functions."""
import math
from typing import List, Tuple

import numpy as np


def clamp(value: float, min_value: float, max_value: float) -> float:
    """Clamp a value between min and max."""
    return max(min_value, min(value, max_value))


def nn_to_color(weights: List[np.ndarray]) -> Tuple[int, int, int]:
    """
    Derive a stable color from a list of weight matrices.
    Color similarity corresponds to network similarity.
    """
    flat = np.concatenate([w.flatten() for w in weights])
    if flat.size == 0:
        return 128, 128, 128

    # More sensitive projections to 3 channels:
    # combine multiple weighted sums and use sharper nonlinearities
    # so that small NN differences show up clearly in color space.
    s0 = float(flat[::3].sum())
    s1 = float(flat[1::3].sum())
    s2 = float(flat[2::3].sum())
    s3 = float(flat[::5].sum())
    s4 = float(flat[2::7].sum())

    r = math.tanh(0.06 * s0 + 0.04 * s3)
    g = math.tanh(0.06 * s1 - 0.04 * s4)
    b = math.tanh(0.06 * s2 + 0.02 * s0 - 0.02 * s1)

    r = int((r * 0.5 + 0.5) * 255)
    g = int((g * 0.5 + 0.5) * 255)
    b = int((b * 0.5 + 0.5) * 255)

    return int(clamp(r, 0, 255)), int(clamp(g, 0, 255)), int(clamp(b, 0, 255))


def format_sim_time(seconds: float) -> str:
    """Format simulation time as HH:MM:SS or MM:SS."""
    total_seconds = int(seconds)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"

