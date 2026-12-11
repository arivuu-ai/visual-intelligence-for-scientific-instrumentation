"""Synthetic cubic patterns with exact ground truth.

Line positions are exact; line intensities are random, not computed from
structure factors. Good enough to test peak finding and indexing; swap in
pymatgen's XRDCalculator for physically realistic intensities.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .solvers.bragg import allowed_reflections, two_theta_from_d
from .types import CU_KA1, Pattern


@dataclass(frozen=True)
class Truth:
    lattice: str
    a: float
    line_positions: tuple[float, ...]


def make_cubic(
    lattice: str,
    a: float,
    rng: np.random.Generator,
    tt_range: tuple[float, float] = (10.0, 90.0),
    step: float = 0.02,
    fwhm: float = 0.12,
    noise: float = 0.01,
    wavelength: float = CU_KA1,
) -> tuple[Pattern, Truth]:
    """`noise` is the noise sigma as a fraction of the strongest line."""
    tt = np.arange(tt_range[0], tt_range[1], step)
    y = 0.05 + 0.03 * np.exp(-(tt - tt_range[0]) / 30.0)  # smooth background
    sigma = fwhm / 2.3548
    lines = []
    for n in allowed_reflections(lattice, int((2.0 * a / wavelength) ** 2)):
        pos = two_theta_from_d(a / math.sqrt(n), wavelength)
        if pos is None or not (tt_range[0] + 1.0 < pos < tt_range[1] - 1.0):
            continue
        y = y + rng.uniform(0.25, 1.0) * np.exp(-0.5 * ((tt - pos) / sigma) ** 2)
        lines.append(pos)
    y = y + rng.normal(0.0, noise, size=tt.shape)
    name = f"synth_{lattice}_{a:.3f}"
    return Pattern(tt, y, wavelength, name), Truth(lattice, a, tuple(lines))
