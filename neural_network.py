"""Neural network implementation for fish AI."""
import math
from typing import List

import numpy as np


class FeedForwardNet:
    """
    Small fully-connected feedforward network.
    Used as the fish's policy: observation -> movement decisions.
    """

    def __init__(self, input_size: int, hidden_sizes: List[int], output_size: int):
        self.layer_sizes = [input_size] + hidden_sizes + [output_size]
        self.weights: List[np.ndarray] = []
        self.biases: List[np.ndarray] = []
        for i in range(len(self.layer_sizes) - 1):
            in_size = self.layer_sizes[i]
            out_size = self.layer_sizes[i + 1]
            # Xavier initialization
            limit = math.sqrt(6 / (in_size + out_size))
            w = np.random.uniform(-limit, limit, (out_size, in_size)).astype(np.float32)
            b = np.zeros(out_size, dtype=np.float32)
            self.weights.append(w)
            self.biases.append(b)

    def clone(self) -> "FeedForwardNet":
        clone = FeedForwardNet(self.layer_sizes[0], self.layer_sizes[1:-1], self.layer_sizes[-1])
        clone.weights = [w.copy() for w in self.weights]
        clone.biases = [b.copy() for b in self.biases]
        return clone

    def mutate(self, rate: float = 0.05, scale: float = 0.2) -> None:
        """
        Apply small random Gaussian mutations to weights and biases.
        This is our simple evolutionary RL mechanism.
        """
        for i in range(len(self.weights)):
            mask_w = np.random.rand(*self.weights[i].shape) < rate
            noise_w = np.random.normal(0.0, scale, self.weights[i].shape).astype(np.float32)
            self.weights[i] += mask_w * noise_w

            mask_b = np.random.rand(*self.biases[i].shape) < rate
            noise_b = np.random.normal(0.0, scale, self.biases[i].shape).astype(np.float32)
            self.biases[i] += mask_b * noise_b

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        x: shape (input_size,)
        returns: shape (output_size,)
        """
        a = x
        for i in range(len(self.weights)):
            z = self.weights[i] @ a + self.biases[i]
            if i < len(self.weights) - 1:
                # Hidden layers: ReLU
                a = np.maximum(0, z)
            else:
                # Output layer: tanh for smooth actions
                a = np.tanh(z)
        return a

