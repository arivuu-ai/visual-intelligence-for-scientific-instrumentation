"""Load raw patterns. Raw data only: never a rendered plot."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .types import CU_KA1, Pattern


def load_xy(path: str | Path, wavelength: float = CU_KA1) -> Pattern:
    """Two-column text (2-theta, intensity). '#' comments and commas tolerated."""
    path = Path(path)
    rows = []
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].replace(",", " ").strip()
        if not line:
            continue
        parts = line.split()
        try:
            rows.append((float(parts[0]), float(parts[1])))
        except (ValueError, IndexError):
            continue  # header or trailer text
    if not rows:
        raise ValueError(f"no numeric rows in {path}")
    arr = np.asarray(rows)
    return Pattern(arr[:, 0], arr[:, 1], wavelength=wavelength, name=path.stem)
