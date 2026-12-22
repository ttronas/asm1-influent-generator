"""Generates time series with the generator network of a trained DoppelGANger model.

Only `numpy` is needed. The model files are created with `scripts/convert_dgan_model.py`.
"""

import os
from typing import Optional, Union

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


class DGANSampler:
    """Generator network: noise -> LSTM -> linear layer -> sigmoid -> scaling to the range of the training data.

    Each LSTM step generates several consecutive time steps of all features.

    Parameters
    ----------
    model_path : str or os.PathLike
        Path to the `.npz` file with the weights of the generator.
    seed : int
        Seed for the random noise. By default, each instance generates different data.
    """

    def __init__(self, model_path: Union[str, os.PathLike], seed: Optional[int] = None):
        with np.load(model_path, allow_pickle=False) as model:
            self._input_weight = model['input_weight']
            self._hidden_weight = model['hidden_weight']
            self._lstm_bias = model['lstm_bias']
            self._output_weight = model['output_weight']
            self._output_bias = model['output_bias']
            self._feature_min = model['feature_min']
            self._feature_max = model['feature_max']
            self._lstm_steps = int(model['lstm_steps'])
        self._rng = np.random.default_rng(seed)

    def generate(self, n_samples: int) -> np.ndarray:
        """Generates an array with the shape (n_samples, n_timesteps, n_features)."""
        noise_dim = self._input_weight.shape[1]
        noise = self._rng.standard_normal((n_samples, self._lstm_steps, noise_dim), dtype=np.float32)
        return self.generate_from_noise(noise)

    def generate_from_noise(self, noise: np.ndarray) -> np.ndarray:
        """Generates time series from noise with the shape (n_samples, lstm_steps, noise_dim)."""
        n_samples, lstm_steps, _ = noise.shape
        n_units = self._hidden_weight.shape[1]
        hidden = np.zeros((n_samples, n_units), dtype=np.float32)
        cell = np.zeros_like(hidden)
        hidden_states = np.empty((n_samples, lstm_steps, n_units), dtype=np.float32)
        for step in range(lstm_steps):
            gates = noise[:, step] @ self._input_weight.T + hidden @ self._hidden_weight.T + self._lstm_bias
            input_gate, forget_gate, candidate, output_gate = np.split(gates, 4, axis=1)
            cell = _sigmoid(forget_gate) * cell + _sigmoid(input_gate) * np.tanh(candidate)
            hidden = _sigmoid(output_gate) * np.tanh(cell)
            hidden_states[:, step] = hidden
        scaled = _sigmoid(hidden_states @ self._output_weight.T + self._output_bias)
        scaled = scaled.reshape(n_samples, -1, len(self._feature_min))
        return scaled * (self._feature_max - self._feature_min) + self._feature_min
