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

One more tier is opt-in (`--tiers realistic`); it is left out of the default
rotation so that the headline numbers stay comparable:

  realistic   the properties measured on the ten dev patterns of the USGS
              RockJock set (data/README.md; every third case in manifest order
              is held out and was not used), all at once: 5-65 degrees at 0.02;
              integer counts with Poisson noise, 2.5e3-2e4 in the strongest
              line over a flat 10-150 with a rise of 150-350 counts at 5
              degrees decaying over 4-7 degrees; counts smoothed by a running
              mean over three points (measured noise autocorrelation 0.67,
              0.33 and 0 at lags 1, 2, 3 on every pattern); unresolved K-alpha doublets 0.20-0.42 degrees wide,
              wavelength given as the weighted mean; one to six trace lines of
              other phases at 0.1-4 % of the strongest line; W L-alpha
              satellites of every line at 0.2-0.5 %. Not reproduced: a second
              phase above 5 %, preferred orientation, sample displacement.

Outside `weak` and `realistic` the noise is lowered until no line sits between LISTED_SNR and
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
CU_KA_MEAN = (CU_KA1 + KA2_RATIO * CU_KA2) / (1.0 + KA2_RATIO)
W_LA1 = 1.47639  # tungsten L-alpha1, from filament deposit on the anode
TIERS = ("clean", "weak", "overlap", "ka2", "background", "two_phase")
OPT_IN_TIERS = ("realistic",)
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
    if tier == "realistic":
        return _realistic(rng, prototype, a, lattice, name)
    if tier not in TIERS:
        raise ValueError(f"unknown tier {tier!r}; choose from {TIERS + OPT_IN_TIERS}")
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


def _at_wavelength(pos: np.ndarray, src: float, dst: float) -> np.ndarray:
    """Where lines at `pos` for wavelength `src` fall for wavelength `dst` (NaN past 180)."""
    with np.errstate(invalid="ignore"):
        return np.degrees(2.0 * np.arcsin(np.sin(np.radians(pos / 2.0)) * dst / src))


def _realistic(
    rng: np.random.Generator, prototype: str | None, a: float | None, lattice: str | None, name: str
) -> tuple[Pattern, Truth]:
    """A laboratory scan as measured; see the module docstring for what is reproduced."""
    names = [k for k, p in PROTOTYPES.items() if lattice in (None, p.lattice)]
    prototype = prototype or str(rng.choice(names))
    a = float(rng.uniform(4.0, 9.0)) if a is None else a
    tt_range, step = (5.0, 65.0), 0.02
    tt = np.arange(tt_range[0], tt_range[1] + step / 2, step)
    fwhm = float(rng.uniform(0.20, 0.42))
    params = {
        "peak_counts": float(10 ** rng.uniform(3.4, 4.3)),
        "background_counts": float(rng.uniform(10.0, 150.0)),
        "low_angle_rise_counts": float(rng.uniform(150.0, 350.0)),
        "low_angle_decay_deg": float(rng.uniform(4.0, 7.0)),
        "smoothing_points": 3,
        "satellite_ratio": float(rng.uniform(0.002, 0.005)),
    }
    ns, pos, heights = powder_lines(prototype, a, CU_KA_MEAN, (tt_range[0] + 1.0, tt_range[1] - 1.0))
    n_trace = int(rng.integers(1, 7))
    trace_pos = rng.uniform(tt_range[0] + 3.0, tt_range[1] - 3.0, n_trace)
    trace_h = rng.uniform(0.001, 0.04, n_trace)
    params["trace_lines"] = [(float(p), float(h)) for p, h in zip(trace_pos, trace_h)]

    all_pos, all_h = np.concatenate([pos, trace_pos]), np.concatenate([heights, trace_h])
    y = np.zeros_like(tt)
    for wl, ratio in ((CU_KA1, 1.0), (CU_KA2, KA2_RATIO)):  # each line is a doublet
        at = _at_wavelength(all_pos, CU_KA_MEAN, wl)
        ok = ~np.isnan(at)
        y += _gaussians(tt, at[ok], all_h[ok] * ratio / (1.0 + KA2_RATIO), fwhm)
    y /= max(float(y.max()), 1e-12)  # strongest point is one, as measured (doublet blended)
    sat = _at_wavelength(pos, CU_KA_MEAN, W_LA1)
    y += _gaussians(tt, sat, params["satellite_ratio"] * heights, fwhm)
    expected = (
        params["peak_counts"] * y
        + params["background_counts"]
        + params["low_angle_rise_counts"] * np.exp(-(tt - tt_range[0]) / params["low_angle_decay_deg"])
    )
    counts = rng.poisson(expected).astype(float)
    # A running mean over w points leaves noise autocorrelation 1 - k / w at lag k < w.
    w = params["smoothing_points"]
    kernel = np.full(w, 1.0 / w)
    y = np.round(np.convolve(np.pad(counts, w // 2, mode="edge"), kernel, mode="valid"))
    # Point noise after smoothing, at the flat background level.
    noise = float(np.sqrt(params["background_counts"] * (kernel @ kernel)))
    listed = np.sort(all_pos[all_h * params["peak_counts"] >= LISTED_SNR * noise])
    phase = _phase(prototype, a, 1.0, ns, pos, heights)
    truth = Truth(
        phase.lattice, a, tuple(float(p) for p in listed), "realistic", (phase,), noise, fwhm, params
    )
    return Pattern(tt, y, CU_KA_MEAN, name), truth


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
