"""Torch run-time state shared by training and prediction: the device, the CPU thread count, the random seeds.

None of it is part of an experiment (settings.py reads QAM_DEVICE and QAM_THREADS), but all of it decides the
trained bits: v27 is reproduced bit for bit only on CPU, with the same thread count (notes-p2 T9, T18).
"""
from __future__ import annotations

import random

import numpy as np
import torch

from qam.common.errors import ConfigError


def resolve_device(setting: str) -> torch.device:
    """`auto` is CUDA when torch sees a GPU, else CPU; `cuda` without a GPU is refused rather than run on CPU."""
    if setting == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if setting == "cuda" and not torch.cuda.is_available():
        raise ConfigError("QAM_DEVICE=cuda, but torch sees no CUDA device; unset QAM_DEVICE or set it to cpu")
    return torch.device(setting)


def apply_threads(threads: int | None) -> int:
    """Pin torch's CPU thread count when given; returns the count in use."""
    if threads is not None:
        torch.set_num_threads(threads)
    return torch.get_num_threads()


def seed_all(seed: int) -> None:
    """v27's seed_all (trainer.py:26-32), verbatim: python, numpy's legacy global and torch generators.

    Called per (fold, seed) before the model is built, so every run starts from the same generator states.
    `cudnn.benchmark` picks kernels by timing, so CUDA runs are not reproducible (T9); v27 sets it all the same.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True
