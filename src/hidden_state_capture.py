"""
Hidden state capture for trajectory geometry analysis.

Two capture regimes:
  - within_pass: hook into all transformer layers during one forward pass,
    capture residual stream at each layer.
  - across_step: capture final-layer hidden state at the end of each agent step,
    building a step-indexed trajectory.

Designed for Qwen2.5-7B-Instruct but should work for any HF causal LM with
a standard transformer architecture.

Notes for the experimenter:
  - Hidden state dim for Qwen2.5-7B is 3584. Trajectories of length 30 across
    28 layers = 30 * 28 * 3584 floats per trajectory. At fp16 that's ~6MB per
    trajectory. 100 trajectories = 600MB. Manageable but plan disk usage.
  - The position to capture for "across_step" is debatable. Options:
      * Last token of the agent's output (most semantic content)
      * First token after the system prompt (most context-aware)
      * Mean-pooled over the response tokens (most stable)
    Start with last-token. Compare to mean-pooled in week 2 if signal is weak.
"""

from typing import List, Dict, Optional, Callable
import numpy as np


class HiddenStateCapture:
    """Captures hidden states from a transformer model via forward hooks.

    Usage:
        capture = HiddenStateCapture(model)
        capture.enable()
        # ... run forward passes ...
        states = capture.get_states()  # dict mapping layer_idx -> list of arrays
        capture.disable()
    """

    def __init__(self, model, layer_attr_path: str = "model.layers"):
        """
        model: a HF causal LM (e.g., Qwen2.5-7B-Instruct)
        layer_attr_path: dot-path to the layer list. Default works for Qwen/Llama style.
                         For other architectures, override (e.g., "transformer.h" for GPT-2).
        """
        self.model = model
        self.layer_attr_path = layer_attr_path
        self.hooks = []
        self.states: Dict[int, List[np.ndarray]] = {}
        self._enabled = False

    def _get_layers(self):
        obj = self.model
        for attr in self.layer_attr_path.split("."):
            obj = getattr(obj, attr)
        return obj

    def _make_hook(self, layer_idx: int, token_strategy: str = "last") -> Callable:
        def hook(module, input, output):
            # output is typically a tuple where output[0] is hidden states
            hidden = output[0] if isinstance(output, tuple) else output
            # hidden shape: (batch, seq_len, hidden_dim)
            # For now, capture last-token hidden state of batch 0
            if token_strategy == "last":
                state = hidden[0, -1, :].detach().cpu().float().numpy()
            elif token_strategy == "mean":
                state = hidden[0].mean(dim=0).detach().cpu().float().numpy()
            elif token_strategy == "first":
                state = hidden[0, 0, :].detach().cpu().float().numpy()
            else:
                raise ValueError(f"Unknown token_strategy: {token_strategy}")

            if layer_idx not in self.states:
                self.states[layer_idx] = []
            self.states[layer_idx].append(state)
        return hook

    def enable(self, token_strategy: str = "last"):
        """Attach hooks to all layers."""
        if self._enabled:
            return
        layers = self._get_layers()
        for i, layer in enumerate(layers):
            h = layer.register_forward_hook(self._make_hook(i, token_strategy))
            self.hooks.append(h)
        self._enabled = True

    def disable(self):
        """Remove all hooks."""
        for h in self.hooks:
            h.remove()
        self.hooks = []
        self._enabled = False

    def clear(self):
        """Clear captured states without removing hooks."""
        self.states = {}

    def get_within_pass_trajectory(self, pass_idx: int = -1) -> np.ndarray:
        """Get the layer-indexed trajectory for a single forward pass.

        Returns array of shape (n_layers, hidden_dim).
        pass_idx selects which of the captured passes to use (-1 = most recent).
        """
        n_layers = len(self.states)
        if n_layers == 0:
            raise RuntimeError("No states captured. Did you enable hooks before running?")
        # Assume each layer has the same number of captured states
        n_passes = len(self.states[0])
        if pass_idx < 0:
            pass_idx = n_passes + pass_idx
        return np.stack([self.states[i][pass_idx] for i in range(n_layers)])

    def get_all_within_pass_trajectories(self) -> np.ndarray:
        """Returns array of shape (n_passes, n_layers, hidden_dim)."""
        n_layers = len(self.states)
        n_passes = len(self.states[0])
        return np.stack([
            np.stack([self.states[L][p] for L in range(n_layers)])
            for p in range(n_passes)
        ])


def build_across_step_trajectory(
    within_pass_trajectories: np.ndarray,
    layer_idx: int,
) -> np.ndarray:
    """Build a step-indexed trajectory by picking one layer's hidden state per step.

    within_pass_trajectories: (n_steps, n_layers, hidden_dim)
    layer_idx: which layer to extract. -1 for last layer. Per Rotational Dynamics
               findings, middle layers often carry strongest correctness signal.

    Returns: (n_steps, hidden_dim)
    """
    return within_pass_trajectories[:, layer_idx, :]


def build_across_step_trajectory_pooled(
    within_pass_trajectories: np.ndarray,
    layer_range: tuple = None,
) -> np.ndarray:
    """Build across-step trajectory by averaging over a range of layers.

    Useful when single-layer signal is noisy. Per the literature, middle layers
    (40-70% depth) often carry the most semantic content.
    """
    n_layers = within_pass_trajectories.shape[1]
    if layer_range is None:
        # Default: middle 30% of layers
        start = int(n_layers * 0.4)
        end = int(n_layers * 0.7)
    else:
        start, end = layer_range
    return within_pass_trajectories[:, start:end, :].mean(axis=1)
