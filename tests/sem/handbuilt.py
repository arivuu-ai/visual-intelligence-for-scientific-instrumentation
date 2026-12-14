"""Tiny hand-built micrographs with known answers."""

from __future__ import annotations

import numpy as np

from groundedlab.sem.types import SemImage


def disc_field(shape, discs, background=60.0, level=180.0, noise=2.0, seed=0) -> np.ndarray:
    """Anti-aliased bright discs (row, col, radius) on a flat noisy background."""
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    img = np.full(shape, background)
    for r, c, rad in discs:
        cover = np.clip(rad + 0.5 - np.hypot(yy - r, xx - c), 0.0, 1.0)
        img = img * (1 - cover) + level * cover
    return img + np.random.default_rng(seed).normal(0, noise, shape)


def strip(width, bar_px, rows=24, bar_col=10, level=0, bright=255, thick=4) -> np.ndarray:
    s = np.full((rows, width), level, dtype=float)
    s[rows - 10 : rows - 10 + thick, bar_col : bar_col + bar_px] = bright
    return s


def image(field, strip_rows=None, pixel_size_nm=2.0, scale_bar_nm=None, **kw) -> SemImage:
    px = field if strip_rows is None else np.vstack([field, strip_rows])
    return SemImage(np.clip(np.round(px), 0, 255).astype(np.uint8), pixel_size_nm, scale_bar_nm, **kw)


def grid_discs(shape, radius, pitch, margin=None):
    """Discs on a grid, each shifted by a different fraction of a pixel so
    that pixel-counting errors do not repeat from disc to disc."""
    margin = margin if margin is not None else pitch // 2 + 4
    centres = [(r, c) for r in range(margin, shape[0] - margin + 1, pitch)
               for c in range(margin, shape[1] - margin + 1, pitch)]  # fmt: skip
    return [(r + (0.618 * i) % 1, c + (0.382 * i) % 1, radius) for i, (r, c) in enumerate(centres)]
