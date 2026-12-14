"""Loader for real micrographs (TIFF, PNG, JPEG). Optional; not used by the solvers.

Nothing is read off the picture or out of vendor tags: the pixel size and the
nominal scale-bar length are passed in by the caller from the instrument's
metadata.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .types import SemImage


def load_micrograph(
    path: str | Path,
    pixel_size_nm: float,
    scale_bar_nm: float | None = None,
    info_strip_rows: int | None = None,
) -> SemImage:
    from skimage import io

    px = np.asarray(io.imread(str(path)))
    if px.ndim == 3:  # colour or alpha: SEM images are grey, so average the colour channels
        px = px[..., :3].mean(axis=-1).round().astype(px.dtype)
    if px.ndim != 2:
        raise ValueError(f"{path}: expected a single 2-D image, got shape {px.shape}")
    return SemImage(px, float(pixel_size_nm), scale_bar_nm, info_strip_rows, name=Path(path).name)
