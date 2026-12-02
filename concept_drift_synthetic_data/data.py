"""Paired five-channel seasonal AR(1) series and 64/16 forecasting windows."""
import numpy as np
import torch
from torch.utils.data import TensorDataset

SEED = 2026
LEVELS = {"reference": 0.0, "low": 0.2, "medium": 0.4, "high": 0.8}
LENGTHS = {"train": 115200, "val": 38400, "test": 96000}
SEQ_LEN, PRED_LEN, STRIDE = 64, 16, 40


def generate_data():
    """Share background, innovations and regime boundaries across all levels."""
    arrays = {}
    streams = np.random.SeedSequence(SEED).spawn(3)
    for (split, count), stream in zip(LENGTHS.items(), streams):
        rng = np.random.default_rng(stream)
        innovations = rng.normal(size=(count, 5))
        residual = np.empty((count, 5), dtype=np.float64)
        residual[0] = innovations[0]
        for t in range(1, count):
            residual[t] = 0.85 * residual[t-1] + np.sqrt(1 - 0.85**2) * innovations[t]
        t = np.arange(count, dtype=np.float64)[:, None]
        phase = np.arange(5, dtype=np.float64)[None, :] * np.pi / 10
        arrays[f"{split}_base_mean"] = (
            1 + 0.6 * np.sin(2*np.pi*t/24 + phase)
            + 0.3 * np.cos(2*np.pi*t/48 + phase/2)
        ).astype(np.float32)
        arrays[f"{split}_noise"] = (0.2 * residual).astype(np.float32)
        arrays[f"{split}_regime"] = np.repeat(np.array([-1, 1, -1, 1], np.int8), count//4)
    return arrays


def dataset(arrays, level, split):
    """Keep every regular window, including windows crossing regime boundaries."""
    series = (arrays[f"{split}_base_mean"]
              + LEVELS[level] * arrays[f"{split}_regime"][:, None]
              + arrays[f"{split}_noise"]).astype(np.float32)
    windows = np.lib.stride_tricks.sliding_window_view(series, SEQ_LEN + PRED_LEN, axis=0)
    windows = windows[::STRIDE].transpose(0, 2, 1)
    return TensorDataset(torch.from_numpy(windows[:, :SEQ_LEN].copy()),
                         torch.from_numpy(windows[:, SEQ_LEN:].copy()))
