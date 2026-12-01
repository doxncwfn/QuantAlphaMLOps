"""Library versions recorded with what a run produces (table manifests, run meta), never hashed."""
from __future__ import annotations

import platform

import duckdb
import numpy as np
import pandas as pd
import torch


def library_versions() -> dict[str, str]:
    """Versions that can change table values or trained bits without changing the code."""
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "duckdb": duckdb.__version__,
    }
