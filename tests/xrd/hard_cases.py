"""Stress patterns with exact ground truth, built directly with numpy.

Shared by tests/test_solvers_hard.py and scripts/sweep_hard.py. Each condition
is a function `rng -> Case`; `CONDITIONS` maps a name to it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from groundedlab.xrd.solvers.bragg import allowed_reflections, two_theta_from_d
from groundedlab.xrd.types import CU_KA1, Pattern

CU_KA2 = 1.544426
TT_RANGE = (10.0, 90.0)


@dataclass(frozen=True)
class Case:
    pattern: Pattern
    lattice: str
    a: float
    lines: tuple[float, ...]  # where a correct peak finder should report peaks
    single_phase: bool = True
    note: str = ""


def cubic_lines(lattice: str, a: float, wavelength: float = CU_KA1) -> list[float]:
    out = []
    for n in allowed_reflections(lattice, int((2.0 * a / wavelength) ** 2)):
        pos = two_theta_from_d(a / math.sqrt(n), wavelength)
        if pos is not None and TT_RANGE[0] + 1.0 < pos < TT_RANGE[1] - 1.0:
            out.append(pos)
    return out


def ka2_position(two_theta_ka1: float) -> float | None:
    s = math.sin(math.radians(two_theta_ka1 / 2.0)) * CU_KA2 / CU_KA1
    return None if s >= 1.0 else 2.0 * math.degrees(math.asin(s))


def render(
    lines: list[tuple[float, float]],
    rng: np.random.Generator,
    *,
    step: float = 0.02,
    fwhm: float = 0.12,
    noise: float = 0.01,
    ka2: bool = False,
    background=None,
    counts: float = 0.0,
) -> Pattern:
    """`lines` is (position, height); `noise` is sigma in absolute units."""
    tt = np.arange(TT_RANGE[0], TT_RANGE[1], step)
    y = 0.05 + 0.03 * np.exp(-(tt - TT_RANGE[0]) / 30.0)
    if background is not None:
        y = y + background(tt)
    s = fwhm / 2.3548
    for pos, h in lines:
        y = y + h * np.exp(-0.5 * ((tt - pos) / s) ** 2)
        if ka2 and (p2 := ka2_position(pos)) is not None:
            y = y + 0.5 * h * np.exp(-0.5 * ((tt - p2) / s) ** 2)
    if counts:  # counting statistics instead of constant noise
        return Pattern(tt, rng.poisson(counts * y).astype(float), CU_KA1)
    return Pattern(tt, y + rng.normal(0.0, noise, tt.shape), CU_KA1)


def _cell(rng: np.random.Generator) -> tuple[str, float]:
    return "PIF"[int(rng.integers(3))], float(rng.uniform(3.0, 6.5))


def _heights(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.uniform(0.25, 1.0, n)


def _noise(rng: np.random.Generator) -> float:
    return float(rng.choice([0.005, 0.02]))


def clean(rng) -> Case:
    lat, a = _cell(rng)
    pos = cubic_lines(lat, a)
    return Case(render(list(zip(pos, _heights(len(pos), rng))), rng, noise=_noise(rng)), lat, a, tuple(pos))


def weak_lines(rng) -> Case:
    """About 40% of the lines are only 2-5 noise sigma high."""
    lat, a = _cell(rng)
    pos = cubic_lines(lat, a)
    noise = float(rng.uniform(0.01, 0.03))
    h = _heights(len(pos), rng)
    weak = rng.random(len(pos)) < 0.4
    h[weak] = rng.uniform(2.0, 5.0, int(weak.sum())) * noise
    return Case(render(list(zip(pos, h)), rng, noise=noise), lat, a, tuple(pos))


def overlap(rng) -> Case:
    """Broad lines: FWHM 0.6-1.3 times the closest line separation (capped at 1.2 deg)."""
    lat, a = _cell(rng)
    pos = cubic_lines(lat, a)
    sep = float(np.min(np.diff(pos))) if len(pos) > 1 else 5.0
    fwhm = min(float(rng.uniform(0.6, 1.3)) * sep, 1.2)
    pat = render(list(zip(pos, _heights(len(pos), rng))), rng, fwhm=fwhm, noise=_noise(rng))
    return Case(pat, lat, a, tuple(pos), note=f"fwhm={fwhm:.2f} sep={sep:.2f}")


def ka_doublet(rng) -> Case:
    """Every line has a K-alpha2 partner at half height; truth is the K-alpha1 position."""
    lat, a = _cell(rng)
    pos = cubic_lines(lat, a)
    fwhm = float(rng.uniform(0.08, 0.15))
    pat = render(list(zip(pos, _heights(len(pos), rng))), rng, fwhm=fwhm, noise=_noise(rng), ka2=True)
    return Case(pat, lat, a, tuple(pos), note=f"fwhm={fwhm:.2f}")


def background(rng) -> Case:
    """Steep slope plus a broad amorphous hump as high as the lines."""
    lat, a = _cell(rng)
    pos = cubic_lines(lat, a)
    c, w, amp = rng.uniform(18, 35), rng.uniform(8, 20) / 2.3548, rng.uniform(0.5, 2.0)
    slope = rng.uniform(1.0, 3.0)

    def bg(tt):
        return slope * np.exp(-(tt - TT_RANGE[0]) / 15.0) + amp * np.exp(-0.5 * ((tt - c) / w) ** 2)

    pat = render(list(zip(pos, _heights(len(pos), rng))), rng, noise=_noise(rng), background=bg)
    return Case(pat, lat, a, tuple(pos))


def impurity(rng) -> Case:
    """One extra line that belongs to no cubic cell shared with the rest."""
    lat, a = _cell(rng)
    pos = cubic_lines(lat, a)
    while True:
        extra = float(rng.uniform(15.0, 85.0))
        if not pos or min(abs(extra - p) for p in pos) > 0.6:
            break
    lines = list(zip(pos, _heights(len(pos), rng))) + [(extra, float(rng.uniform(0.15, 0.6)))]
    return Case(
        render(lines, rng, noise=_noise(rng)), lat, a, tuple(sorted(pos + [extra])), note=f"extra={extra:.2f}"
    )


def missing_low_line(rng) -> Case:
    """The lowest-angle allowed line is absent (e.g. extinct or texture-suppressed)."""
    lat, a = _cell(rng)
    pos = cubic_lines(lat, a)[1:]
    return Case(render(list(zip(pos, _heights(len(pos), rng))), rng, noise=_noise(rng)), lat, a, tuple(pos))


def zero_shift(rng) -> Case:
    """All lines displaced by the same 2-theta offset of 0.03-0.07 deg, either sign."""
    lat, a = _cell(rng)
    z = float(rng.uniform(0.03, 0.07) * rng.choice([-1.0, 1.0]))
    pos = [p + z for p in cubic_lines(lat, a)]
    pat = render(list(zip(pos, _heights(len(pos), rng))), rng, noise=_noise(rng))
    return Case(pat, lat, a, tuple(pos), note=f"zero={z:+.3f}")


def coarse_step(rng) -> Case:
    lat, a = _cell(rng)
    pos = cubic_lines(lat, a)
    pat = render(list(zip(pos, _heights(len(pos), rng))), rng, step=0.05, noise=_noise(rng))
    return Case(pat, lat, a, tuple(pos))


def two_phase(rng) -> Case:
    """Two unrelated cubic phases; `lattice`/`a` describe the stronger one."""
    lat, a = _cell(rng)
    lat2, a2 = _cell(rng)
    pos, pos2 = cubic_lines(lat, a), cubic_lines(lat2, a2)
    scale = float(rng.uniform(0.3, 0.9))
    lines = list(zip(pos, _heights(len(pos), rng))) + list(zip(pos2, scale * _heights(len(pos2), rng)))
    return Case(
        render(lines, rng, noise=_noise(rng)),
        lat,
        a,
        tuple(sorted(pos + pos2)),
        single_phase=False,
        note=f"second={lat2} {a2:.4f} x{scale:.2f}",
    )


def poisson_background(rng) -> Case:
    """Counting noise on a steep low-angle background 5-40 times the line height,
    as in real laboratory scans. Lines buried in it are still listed as truth."""
    lat, a = _cell(rng)
    pos = cubic_lines(lat, a)
    amp, decay = rng.uniform(5.0, 40.0), rng.uniform(5.0, 12.0)
    pat = render(
        list(zip(pos, _heights(len(pos), rng))),
        rng,
        background=lambda tt: 0.3 + amp * np.exp(-(tt - TT_RANGE[0]) / decay),
        counts=float(rng.uniform(300.0, 3000.0)),
    )
    return Case(pat, lat, a, tuple(pos))


CONDITIONS = {
    "clean": clean,
    "weak_lines": weak_lines,
    "overlap": overlap,
    "ka_doublet": ka_doublet,
    "background": background,
    "impurity": impurity,
    "missing_low_line": missing_low_line,
    "zero_shift": zero_shift,
    "coarse_step": coarse_step,
    "two_phase": two_phase,
    "poisson_background": poisson_background,
}


def evaluate(case: Case, peaks, result, match_tol: float = 0.05) -> dict:
    """Score one solver run. A mixture has no correct single cell, so any
    `indexed` verdict on it counts as confidently wrong."""
    found, true = np.array([p.two_theta for p in peaks.peaks]), np.array(case.lines)
    if len(found) and len(true):
        dist = np.abs(found[:, None] - true[None, :])
        recall, precision = float((dist.min(0) <= match_tol).mean()), float((dist.min(1) <= match_tol).mean())
    else:
        recall, precision = (0.0 if len(true) else float("nan")), float("nan")

    def ok(c) -> bool:
        return c.lattice == case.lattice and abs(c.a - case.a) / case.a < 2e-3

    top1 = bool(result.candidates) and ok(result.candidates[0])
    indexed = result.status == "indexed"
    return {
        "recall": recall,
        "precision": precision,
        "top1": top1,
        "topk": any(ok(c) for c in result.candidates),
        "confident_wrong": indexed and (not top1 or not case.single_phase),
        "status": result.status,
        "a_rel_err": abs(result.candidates[0].a - case.a) / case.a if top1 else float("nan"),
    }
