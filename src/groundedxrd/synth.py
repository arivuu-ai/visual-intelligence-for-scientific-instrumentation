"""Synthetic cubic patterns in labelled difficulty tiers, with exact ground truth.

Line positions are exact and line heights are kinematic intensities of real
structure prototypes (see `structures.py`), scaled to an arbitrary cell edge
so that cases cannot be recognised from memory. Heights are in units of the
strongest line of the primary phase; peaks are Gaussian.

Tiers:

  clean       narrow lines, every listed line at least CLEAN_SNR sigma
  weak        noise set so that some lines are only 2-5 sigma high
  overlap     broad lines in a large cell; the closest pair is 0.9-1.4 FWHM apart
  ka2         every line is a K-alpha1/K-alpha2 doublet (truth stays K-alpha1)
  background  steep decaying background plus an amorphous hump
  two_phase   a second cubic phase at 10-30 % of the summed strongest lines

Outside `weak` the noise is lowered until no line sits between LISTED_SNR and
CLEAN_SNR sigma, so each tier isolates its own difficulty.

Ground truth conventions:

  truth.lattice, truth.a   the primary (majority) phase
  truth.line_positions     K-alpha1 lines of ALL phases at or above LISTED_SNR
                           sigma, sorted; fainter lines are in the pattern but
                           cannot be told from noise, so they are not expected
  truth.phases             every phase with all its non-extinct lines
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .structures import PROTOTYPES, powder_lines
from .types import CU_KA1, Pattern

CU_KA2 = 1.544426  # angstrom
KA2_RATIO = 0.5
TIERS = ("clean", "weak", "overlap", "ka2", "background", "two_phase")
LISTED_SNR = 2.0  # lines below this many sigma are left out of truth.line_positions
CLEAN_SNR = 8.0
NOISE_FLOOR = 5e-4  # KCl- and CsI-type superlattice lines stay buried at this level
_DEFAULT = {"P": "CsCl", "I": "W", "F": "Cu"}


@dataclass(frozen=True)
class Phase:
    prototype: str
    lattice: str
    a: float
    fraction: float  # share of the summed strongest-line heights
    line_n: tuple[int, ...]  # h^2+k^2+l^2
    line_positions: tuple[float, ...]  # K-alpha1, every non-extinct line in range
    line_heights: tuple[float, ...]


@dataclass(frozen=True)
class Truth:
    lattice: str
    a: float
    line_positions: tuple[float, ...]
    tier: str = "clean"
    phases: tuple[Phase, ...] = ()
    noise_sigma: float = 0.0
    fwhm: float = 0.0
    params: dict = field(default_factory=dict)  # tier-specific generator settings


def _gaussians(tt: np.ndarray, pos: np.ndarray, height: np.ndarray, fwhm: float) -> np.ndarray:
    sigma = fwhm / 2.3548
    return np.exp(-0.5 * ((tt[:, None] - pos[None, :]) / sigma) ** 2) @ height


def _clean_noise(heights: np.ndarray, noise: float) -> float:
    """Lower sigma until no line is marginal (between LISTED_SNR and CLEAN_SNR sigma)."""
    while noise > NOISE_FLOOR:
        marginal = heights[(heights >= LISTED_SNR * noise) & (heights < CLEAN_SNR * noise)]
        if not len(marginal):
            break
        noise = max(float(marginal.max()) / CLEAN_SNR, NOISE_FLOOR)
    return noise


def _phase(prototype: str, a: float, fraction: float, ns, pos, heights) -> Phase:
    return Phase(
        prototype, PROTOTYPES[prototype].lattice, a, fraction,
        tuple(int(n) for n in ns), tuple(float(p) for p in pos), tuple(float(h) for h in heights),
    )


def _min_gap(pos: np.ndarray, heights: np.ndarray) -> float:
    visible = pos[heights >= 0.02]
    return float(np.diff(visible).min()) if len(visible) > 1 else float("inf")


def make_pattern(
    tier: str,
    rng: np.random.Generator,
    prototype: str | None = None,
    a: float | None = None,
    lattice: str | None = None,
    tt_range: tuple[float, float] = (10.0, 90.0),
    step: float = 0.02,
    fwhm: float | None = None,
    noise: float = 0.01,
    wavelength: float = CU_KA1,
    name: str = "synth",
) -> tuple[Pattern, Truth]:
    """One pattern of the given tier.

    `prototype` defaults to a random one (of centring `lattice`, if given) and
    `a` to a random cell edge. `noise` is the sigma in units of the strongest
    line: an upper bound in most tiers (see module docstring), ignored in `weak`.
    `fwhm` overrides the tier's line width.
    """
    if tier not in TIERS:
        raise ValueError(f"unknown tier {tier!r}; choose from {TIERS}")
    names = [k for k, p in PROTOTYPES.items() if lattice in (None, p.lattice)]
    prototype = prototype or str(rng.choice(names))
    lo, hi = tt_range[0] + 1.0, tt_range[1] - 1.0

    def lines(proto: str, cell: float):
        return powder_lines(proto, cell, wavelength, (lo, hi))

    params: dict = {}
    tier_fwhm = 0.08 if tier == "ka2" else 0.12
    if tier == "overlap":
        # Cubic lines are sparse, so merging needs broad lines and a large cell:
        # grow a random cell until two visible lines come within 1.8 degrees.
        grow = a is None
        a = float(rng.uniform(4.5, 7.5)) if grow else a
        while (gap := _min_gap(*lines(prototype, a)[1:])) > 1.8 and grow:
            a *= 1.03
        tier_fwhm = float(np.clip(gap / rng.uniform(0.9, 1.4), 0.3, 2.0))
        params["min_gap_deg"] = gap
    elif a is None:
        a = float(rng.uniform(3.0, 6.5))
    fwhm = tier_fwhm if fwhm is None else fwhm

    ns, pos, heights = lines(prototype, a)
    frac = float(rng.uniform(0.1, 0.3)) if tier == "two_phase" else 0.0
    phases = [_phase(prototype, a, 1.0 - frac, ns, pos, heights)]
    if tier == "two_phase":
        other = str(rng.choice([k for k in PROTOTYPES if k != prototype]))
        a2 = float(rng.uniform(3.0, 6.5))
        ns2, pos2, h2 = lines(other, a2)
        h2 = h2 * frac / (1.0 - frac)
        phases.append(_phase(other, a2, frac, ns2, pos2, h2))
        pos, heights = np.concatenate([pos, pos2]), np.concatenate([heights, h2])

    if tier == "weak":
        seen = heights[heights >= 0.003]  # skip near-extinct superlattice lines
        faint = seen[seen <= 0.3]
        target = float(rng.choice(faint)) if len(faint) else float(seen.min())
        noise = target / float(rng.uniform(2.5, 4.5))
    else:
        noise = _clean_noise(heights, noise)

    tt = np.arange(tt_range[0], tt_range[1], step)
    y = 0.05 + 0.03 * np.exp(-(tt - tt_range[0]) / 30.0)  # smooth background
    if tier == "background":
        params |= {
            "slope_amplitude": float(rng.uniform(1.0, 3.0)),
            "slope_decay_deg": float(rng.uniform(10.0, 25.0)),
            "hump_height": float(rng.uniform(0.3, 1.0)),
            "hump_centre": float(rng.uniform(18.0, 35.0)),
            "hump_fwhm": float(rng.uniform(8.0, 14.0)),
        }
        y = y + params["slope_amplitude"] * np.exp(-(tt - tt_range[0]) / params["slope_decay_deg"])
        y = y + _gaussians(
            tt, np.array([params["hump_centre"]]), np.array([params["hump_height"]]),
            params["hump_fwhm"],
        )
    y = y + _gaussians(tt, pos, heights, fwhm)
    if tier == "ka2":
        with np.errstate(invalid="ignore"):
            half = np.arcsin(np.sin(np.radians(pos / 2.0)) * CU_KA2 / wavelength)
        ok = ~np.isnan(half)
        y = y + _gaussians(tt, np.degrees(2.0 * half[ok]), KA2_RATIO * heights[ok], fwhm)
        params |= {"ka2_wavelength": CU_KA2, "ka2_ratio": KA2_RATIO}
    y = y + rng.normal(0.0, noise, size=tt.shape)

    listed = np.sort(pos[heights >= LISTED_SNR * noise])
    truth = Truth(
        phases[0].lattice, a, tuple(float(p) for p in listed), tier, tuple(phases), noise, fwhm, params
    )
    return Pattern(tt, y, wavelength, name), truth


def make_cubic(
    lattice: str,
    a: float,
    rng: np.random.Generator,
    tt_range: tuple[float, float] = (10.0, 90.0),
    step: float = 0.02,
    fwhm: float | None = None,
    noise: float = 0.01,
    wavelength: float = CU_KA1,
    prototype: str | None = None,
) -> tuple[Pattern, Truth]:
    """A `clean` pattern of centring `lattice`; `prototype` defaults to CsCl, W or Cu."""
    prototype = prototype or _DEFAULT[lattice]
    if PROTOTYPES[prototype].lattice != lattice:
        raise ValueError(f"{prototype} is not a {lattice} lattice")
    return make_pattern(
        "clean", rng, prototype, a, tt_range=tt_range, step=step, fwhm=fwhm, noise=noise,
        wavelength=wavelength, name=f"synth_{lattice}_{a:.3f}",
    )
