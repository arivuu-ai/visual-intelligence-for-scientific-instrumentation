"""Bragg's law and cubic indexing with explicit ambiguity reporting."""

from __future__ import annotations

import math
from dataclasses import replace
from functools import lru_cache

import numpy as np

from ..types import IndexCandidate, IndexedLine, IndexResult, PeakList

MIN_FIGURE_OF_MERIT = 10.0  # Smith-Snyder F_N below this is not a credible indexing
WEAK_SNR = 10.0  # a peak below this shows that lines can fall under the detection limit
MIN_ODDS = 10.0  # evidence odds needed to prefer one cell over another
MAX_ZERO_SHIFT_DEG = 0.12
POSITION_FLOOR_DEG = 0.02  # residuals below this do not improve the figure of merit
FREE_LINES = 4.0  # unobserved lines a rival cell typically has free to catch a stray peak
# A peak below this share of the strongest is a minor line: it may belong to a
# trace phase, so a cell is not rejected for leaving it over (it is still
# reported as unindexed, and the cell is then not committed to).
MINOR_LINE_FRACTION = 0.05
EDGE_MARGIN_DEG = 1.0  # lines this close to a scan edge are not expected to be found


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


@lru_cache(maxsize=None)
def _table(lattice: str, n_cap: int) -> tuple[dict[int, tuple[int, int, int]], np.ndarray]:
    refl = allowed_reflections(lattice, n_cap)
    return refl, np.array(list(refl), dtype=float)


def _cap(n_max: float) -> int:
    return 64 << max(0, math.ceil(math.log2(max(n_max, 64.0) / 64.0)))


def _allowed_n(lattice: str, n_max: float) -> np.ndarray:
    ns = _table(lattice, _cap(n_max))[1]
    return ns[ns <= n_max]


def _calc(ns: np.ndarray, a: float, wavelength: float) -> np.ndarray:
    return 2.0 * np.degrees(np.arcsin(np.clip(wavelength * np.sqrt(ns) / (2.0 * a), 0.0, 1.0)))


def _seed(ns: np.ndarray, a: float, obs: np.ndarray, wavelength: float, tol: float) -> float:
    """Walk up in angle, re-estimating a from the lines matched so far.

    A cell guessed from one low-angle line is not accurate enough to predict
    the high-angle lines within tolerance, least of all with a zero shift.
    """
    inv_d = 2.0 * np.sin(np.radians(obs / 2.0)) / wavelength
    sxx = sxy = 0.0
    used: set[float] = set()
    for o, q in zip(obs, inv_d):
        i = min(int(np.searchsorted(ns, (q * a) ** 2)), len(ns) - 1)
        n = min(ns[max(i - 1, 0) : i + 1], key=lambda v: abs(math.sqrt(v) / a - q))
        s = wavelength * math.sqrt(n) / (2.0 * a)
        if n in used or s >= 1.0 or abs(o - 2.0 * math.degrees(math.asin(s))) > tol:
            continue
        used.add(n)
        sxx, sxy = sxx + n, sxy + math.sqrt(n) * q
        a = sxx / sxy
    return a


def _assign(obs: np.ndarray, calc: np.ndarray, tol: float) -> np.ndarray:
    """Index of the calculated line for each peak, -1 if none. One peak per line."""
    dist = np.abs(obs[:, None] - calc[None, :])
    j = dist.argmin(axis=1)
    r = dist[np.arange(len(obs)), j]
    j[r > tol] = -1
    for line in set(j[j >= 0].tolist()):
        rivals = np.flatnonzero(j == line)
        j[rivals[rivals != rivals[r[rivals].argmin()]]] = -1
    return j


def _fit(
    obs: np.ndarray, ns: np.ndarray, a: float, wavelength: float, with_zero: bool
) -> tuple[float, float, float, float, np.ndarray]:
    """Least squares on 2-theta for a, and optionally a zero shift. Returns
    a, a_stderr, zero, zero_stderr, residuals."""
    zero, n = 0.0, len(obs)
    for _ in range(3):  # Gauss-Newton; the problem is close to linear
        calc = _calc(ns, a, wavelength)
        da = -2.0 * np.tan(np.radians(calc / 2.0)) / a * 180.0 / math.pi
        r = obs - zero - calc
        saa, sa, sar, sr = float(da @ da), float(da.sum()), float(da @ r), float(r.sum())
        det = saa * n - sa * sa if with_zero else saa
        if with_zero:
            a, zero = a + (n * sar - sa * sr) / det, zero + (saa * sr - sa * sar) / det
        else:
            a += sar / saa
    res = obs - zero - _calc(ns, a, wavelength)
    var = float(res @ res) / max(n - 1 - with_zero, 1) / det
    return a, math.sqrt(var * (n if with_zero else 1.0)), zero, math.sqrt(var * saa) * with_zero, res


def _evaluate(
    lattice: str,
    a: float,
    obs: np.ndarray,
    wavelength: float,
    tol: float,
    max_unindexed: int,
    min_peaks: int,
    scan: tuple[float, float] | None,
    major: np.ndarray | None = None,
) -> IndexCandidate | None:
    """Match peaks to allowed reflections, refine a and zero shift, score.

    At most `max_unindexed` of the `major` peaks (default: all) may be left over."""
    if major is None:
        major = np.ones(len(obs), dtype=bool)
    theta_max = math.radians(min((scan[1] if scan else obs[-1] + tol) + 1.0, 179.0) / 2.0)

    def lines(a: float) -> np.ndarray:
        return _allowed_n(lattice, (2.0 * a / wavelength * math.sin(theta_max)) ** 2)

    ns = lines(a)
    if not len(ns):
        return None
    a = _seed(ns, a, obs, wavelength, tol)
    zero = zero_err = 0.0
    for _ in range(3):
        ns = lines(a)
        if not len(ns) or a <= 0:
            return None
        j = _assign(obs - zero, _calc(ns, a, wavelength), tol)
        hit = j >= 0
        if hit.sum() < min_peaks or (~hit & major).sum() > max_unindexed:
            return None
        a, a_err, zero, zero_err, res = _fit(obs[hit], ns[j[hit]], a, wavelength, False)
        if hit.sum() >= 5:
            # Keep the zero shift only when the lines demand it.
            fz = _fit(obs[hit], ns[j[hit]], a, wavelength, True)
            if abs(fz[2]) <= MAX_ZERO_SHIFT_DEG and abs(fz[2]) > 3.0 * fz[3]:
                a, a_err, zero, zero_err, res = fz

    calc = _calc(ns, a, wavelength) + zero
    if np.any(np.abs(res) > tol):
        return None
    if scan:
        lo, hi = scan[0] + EDGE_MARGIN_DEG, scan[1] - EDGE_MARGIN_DEG
    else:
        lo, hi = obs[hit].min() - tol, obs[hit].max() + tol
    n_possible = max(int(((calc >= lo) & (calc <= hi)).sum()), int(hit.sum()))
    n_idx = int(hit.sum())
    refl = _table(lattice, _cap(ns[-1]))[0]
    return IndexCandidate(
        lattice=lattice,
        a=a,
        a_stderr=a_err,
        rms_residual=float(np.sqrt(np.mean(res**2))),
        n_observed=n_idx,
        n_missing=n_possible - n_idx,
        lines=tuple(
            IndexedLine(refl[int(ns[jj])], float(o), float(calc[jj])) for o, jj in zip(obs[hit], j[hit])
        ),
        zero_shift=zero,
        zero_shift_stderr=zero_err,
        n_unindexed=int((~hit).sum()),
        unindexed=tuple(float(o) for o in obs[~hit]),
        figure_of_merit=n_idx / (max(float(np.mean(np.abs(res))), POSITION_FLOOR_DEG) * n_possible),
    )


def _log_beta(k: int, n: int) -> float:
    return math.lgamma(k + 1) + math.lgamma(n + 1) - math.lgamma(k + n + 2)


def _evidence(c: IndexCandidate, n_weak: int = 0, stray_cost: float = 0.0) -> float:
    """Log marginal likelihood of the cell's bookkeeping: n lines indexed, m
    allowed lines absent, u peaks left over, with unknown rates for absence and
    for spurious peaks. An absent line or a leftover peak counts against a cell
    only as strongly as the rest of the pattern says such things are rare; each
    of the `n_weak` peaks seen near the detection limit says absences are not.
    A leftover peak also costs `stray_cost`: a stray peak could be anywhere in
    the scan, a line of a cell only within tolerance of one of its positions."""
    return (
        _log_beta(c.n_missing + n_weak, c.n_observed)
        + _log_beta(c.n_unindexed, c.n_observed)
        - c.n_unindexed * stray_cost
    )


def _rests_on_minor_peaks(
    best: IndexCandidate,
    rivals: list[IndexCandidate],
    minor: set[float],
    n_weak: int,
    coverage: float,
) -> tuple[float, ...]:
    """Minor peaks without which `best` would not beat some rival, or ().

    A trace phase adds weak peaks at positions unrelated to the cell, and a
    larger or less centred cell has free lines to catch them. For each rival,
    the minor peaks that only `best` indexes are set aside as if they were such
    strays: `best` then has those lines unobserved, and the rival no longer has
    them left over but pays for the coincidence, the chance that a stray falls
    within tolerance of one of the lines `best` would have free (`coverage` is
    that chance per free line). If `best` does not keep its lead, the lead
    depends on what those weak peaks are, which positions alone cannot say."""
    for c in rivals:
        only = tuple(t for t in c.unindexed if t in minor)
        if not only:
            continue
        k = len(only)
        without = replace(best, n_observed=best.n_observed - k, n_missing=best.n_missing + k)
        rival = replace(c, n_unindexed=c.n_unindexed - k)
        coincidence = k * math.log(min((best.n_missing + k) * coverage, 1.0))
        lead = _evidence(without, n_weak) - _evidence(rival, n_weak) - coincidence
        if lead < math.log(MIN_ODDS):
            return only
    return ()


def index_cubic(
    peaks: PeakList,
    tol_deg: float = 0.15,
    min_peaks: int = 3,
    max_first_n: int = 12,
    top_k: int = 3,
    max_unindexed: int = 2,
) -> IndexResult:
    """Index a cubic pattern. Returns ranked candidates, never a single forced answer.

    A low residual is not proof: several cells can fit the same lines. A cell is
    a candidate only if its figure of merit is credible. Candidates are ranked
    by how economically they account for the pattern: few allowed lines absent,
    few peaks left over. Status is `indexed` only when the best cell indexes
    every peak and no other cell is nearly as probable; up to `max_unindexed`
    peaks (at most one in four) may be left over, which is reported and
    downgrades the status to `ambiguous`. Minor peaks, below
    MINOR_LINE_FRACTION of the strongest, do not count towards that limit: a
    trace phase adds any number of them. They are reported and downgrade the
    status in the same way.
    """
    order = sorted(peaks.peaks, key=lambda p: p.two_theta)
    obs = np.array([p.two_theta for p in order])
    if len(obs) < min_peaks:
        return IndexResult((), False, "abstain", f"only {len(obs)} peaks; need {min_peaks}")

    height = np.array([p.height for p in order])
    major = height >= MINOR_LINE_FRACTION * height.max()
    n_major = int(major.sum())
    spare = min(max_unindexed, n_major // 4)
    scan = getattr(peaks, "two_theta_range", None)
    # One of the first spare + 1 major peaks must belong to the cell; the first
    # peaks of all are tried too, in case the cell's first line is a minor one.
    anchors = dict.fromkeys([*obs[major][: spare + 1], *obs[: spare + 1]])
    found: list[IndexCandidate] = []
    for anchor in anchors:
        d0 = d_from_two_theta(float(anchor), peaks.wavelength)
        for lattice in ("P", "I", "F"):
            for n in allowed_reflections(lattice, max_first_n):
                c = _evaluate(
                    lattice, d0 * math.sqrt(n), obs, peaks.wavelength, tol_deg, spare, min_peaks,
                    scan, major,
                )
                if c is None or c.figure_of_merit < MIN_FIGURE_OF_MERIT:
                    continue
                if not any(c.lattice == f.lattice and abs(c.a - f.a) < 1e-3 * f.a for f in found):
                    found.append(c)

    if not found:
        which = (
            f"{len(obs) - spare} of {len(obs)} peaks"
            if n_major == len(obs)
            else f"{n_major - spare} of the {n_major} main peaks ({len(obs)} peaks in all)"
        )
        return IndexResult(
            (),
            False,
            "abstain",
            f"no credible cubic cell indexes at least {which} within "
            f"{tol_deg} degrees; possible mixture, non-cubic phase, unresolved overlaps or spurious peaks",
        )

    n_weak = sum(0.0 < p.snr < WEAK_SNR for p in peaks.peaks)
    lo, hi = scan or (obs[0], obs[-1])
    stray = math.log(max((hi - lo) / (2.0 * tol_deg * FREE_LINES), 2.0))
    # Exact ties are P against a centred cell (bcc lines up to N=12 are simple
    # cubic lines with a/sqrt(2)). Listing the centred cell first is a prior,
    # not a measurement; the status stays ambiguous.
    ranked = sorted(
        found,
        key=lambda c: (
            -round(_evidence(c, n_weak, stray), 6),
            round(c.rms_residual / POSITION_FLOOR_DEG),
            c.lattice == "P",
            c.a,
        ),
    )
    best = ranked[0]
    reason = ""
    if best.n_unindexed:
        where = ", ".join(f"{t:.2f}" for t in best.unindexed)
        reason = (
            f"{best.n_unindexed} of {len(obs)} peaks not indexed by the best cell (2-theta {where}); "
            "possible impurity or second phase"
        )
    elif best.n_missing > best.n_observed:
        reason = (
            f"best cell leaves {best.n_missing} of {best.n_missing + best.n_observed} allowed "
            "reflections unobserved; too incomplete to trust"
        )
    elif any(
        _evidence(best, n_weak, stray) - _evidence(c, n_weak, stray) < math.log(MIN_ODDS)
        for c in ranked[1:]
    ):
        reason = "top candidates fit equally well"
    elif decisive := _rests_on_minor_peaks(
        best, ranked[1:], set(obs[~major].tolist()), n_weak, 2.0 * tol_deg / (hi - lo)
    ):
        where = ", ".join(f"{t:.2f}" for t in decisive)
        reason = (
            f"the choice of cell rests on {len(decisive)} minor peaks (2-theta {where}) "
            "that could belong to a trace phase"
        )
    return IndexResult(
        candidates=tuple(ranked[:top_k]),
        ambiguous=bool(reason),
        status="ambiguous" if reason else "indexed",
        reason=reason,
    )
