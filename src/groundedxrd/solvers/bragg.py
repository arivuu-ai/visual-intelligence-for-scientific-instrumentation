"""Bragg's law and cubic indexing with explicit ambiguity reporting."""

from __future__ import annotations

import math

import numpy as np

from ..types import IndexCandidate, IndexedLine, IndexResult, PeakList


def d_from_two_theta(two_theta_deg: float, wavelength: float) -> float:
    return wavelength / (2.0 * math.sin(math.radians(two_theta_deg / 2.0)))


def two_theta_from_d(d: float, wavelength: float) -> float | None:
    s = wavelength / (2.0 * d)
    return None if s >= 1.0 else 2.0 * math.degrees(math.asin(s))


def _allowed(lattice: str, h: int, k: int, l: int) -> bool:
    if lattice == "P":
        return True
    if lattice == "I":
        return (h + k + l) % 2 == 0
    if lattice == "F":
        return h % 2 == k % 2 == l % 2
    raise ValueError(f"unknown lattice {lattice!r}")


def allowed_reflections(lattice: str, n_max: int) -> dict[int, tuple[int, int, int]]:
    """Map N = h^2+k^2+l^2 to one representative hkl (h>=k>=l>=0)."""
    out: dict[int, tuple[int, int, int]] = {}
    m = int(math.isqrt(n_max))
    for h in range(m + 1):
        for k in range(h + 1):
            for l in range(k + 1):
                n = h * h + k * k + l * l
                if 0 < n <= n_max and n not in out and _allowed(lattice, h, k, l):
                    out[n] = (h, k, l)
    return dict(sorted(out.items()))


def _evaluate(
    lattice: str, a: float, obs: np.ndarray, wavelength: float, tol: float
) -> IndexCandidate | None:
    """Match every observed peak to an allowed reflection, refine a, score."""
    for _ in range(3):
        n_max = int((2.0 * a / wavelength) ** 2)
        refl = allowed_reflections(lattice, n_max)
        if not refl:
            return None
        ns = np.array(list(refl))
        calc = np.array([two_theta_from_d(a / math.sqrt(n), wavelength) or np.nan for n in ns])
        keep = ~np.isnan(calc)
        ns, calc = ns[keep], calc[keep]
        j = np.abs(obs[:, None] - calc[None, :]).argmin(axis=1)
        if np.any(np.abs(obs - calc[j]) > tol) or len(set(j)) != len(j):
            return None
        # Least squares on 1/d = sqrt(N)/a.
        x = np.sqrt(ns[j])
        inv_d = 2.0 * np.sin(np.radians(obs / 2.0)) / wavelength
        inv_a = float(x @ inv_d / (x @ x))
        a = 1.0 / inv_a

    res = obs - calc[j]
    dof = max(len(obs) - 1, 1)
    inv_a_err = math.sqrt(float(np.sum((inv_d - x * inv_a) ** 2)) / dof / float(x @ x))
    lo, hi = obs.min() - tol, obs.max() + tol
    in_range = (calc >= lo) & (calc <= hi)
    return IndexCandidate(
        lattice=lattice,
        a=a,
        a_stderr=inv_a_err * a * a,
        rms_residual=float(np.sqrt(np.mean(res**2))),
        n_observed=len(obs),
        n_missing=int(in_range.sum()) - len(obs),
        lines=tuple(
            IndexedLine(refl[int(ns[jj])], float(o), float(calc[jj])) for o, jj in zip(obs, j)
        ),
    )


def index_cubic(
    peaks: PeakList,
    tol_deg: float = 0.15,
    min_peaks: int = 3,
    max_first_n: int = 12,
    top_k: int = 3,
) -> IndexResult:
    """Index a cubic pattern. Returns ranked candidates, never a single forced answer.

    A low residual is not proof: several cells can fit the same lines. Candidates
    are ranked by missing allowed reflections, then residual; when the top two
    cannot be separated the result is flagged ambiguous.
    """
    obs = np.array(sorted(p.two_theta for p in peaks.peaks))
    if len(obs) < min_peaks:
        return IndexResult((), False, "abstain", f"only {len(obs)} peaks; need {min_peaks}")

    d0 = d_from_two_theta(float(obs[0]), peaks.wavelength)
    found: dict[tuple[str, float], IndexCandidate] = {}
    for lattice in ("P", "I", "F"):
        for n in allowed_reflections(lattice, max_first_n):
            cand = _evaluate(lattice, d0 * math.sqrt(n), obs, peaks.wavelength, tol_deg)
            if cand is not None:
                found.setdefault((lattice, round(cand.a, 3)), cand)

    if not found:
        return IndexResult((), False, "abstain", "no cubic cell indexes all peaks within tolerance")

    ranked = sorted(found.values(), key=lambda c: (c.n_missing, c.rms_residual, c.a))
    ambiguous = (
        len(ranked) > 1
        and ranked[0].n_missing == ranked[1].n_missing
        and abs(ranked[0].rms_residual - ranked[1].rms_residual) < 0.25 * tol_deg
    )
    return IndexResult(
        candidates=tuple(ranked[:top_k]),
        ambiguous=ambiguous,
        status="ambiguous" if ambiguous else "indexed",
        reason="top candidates fit equally well" if ambiguous else "",
    )
