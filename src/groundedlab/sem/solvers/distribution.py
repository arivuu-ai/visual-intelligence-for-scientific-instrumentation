"""Size statistics from a particle set, with the checks that decide whether
they can be stated as measured."""

from __future__ import annotations

import numpy as np

from ..types import ABSTAIN, AMBIGUOUS, MEASURED, ParticleSet, SemImage, SizeDistribution
from .calibration import check_calibration
from .segmentation import segment_particles

THRESHOLD_DELTA = 0.05  # threshold perturbation of the sensitivity check, in contrast fraction
N_BOOTSTRAP = 300
MIN_FOR_ANY_RESULT = 5  # fewer particles than this: abstain
# limits beyond which a result is only "ambiguous"
MAX_MEDIAN_SENSITIVITY = 0.05
MAX_COUNT_SENSITIVITY = 0.05
MAX_BORDER_FRACTION = 0.3
MAX_BORDER_BIAS = 0.03  # relative shift of the median under border correction
MAX_SPLIT_FRACTION = 0.25  # above this, the cut particles must be sized like the uncut ones
MAX_SPLIT_MEDIAN_SHIFT = 0.03  # relative difference of the medians of cut and uncut particles
MIN_SPLIT_COMPARISON = 30  # particles needed in each group to compare them
MAX_LOW_SOLIDITY_FRACTION = 0.1
MAX_NEAR_RESOLUTION_FRACTION = 0.1
LOW_SOLIDITY = 0.85
MAX_SHAPE_OUTLIER_FRACTION = 0.01
# limits beyond which no result is trusted at all
ABSTAIN_MEDIAN_SENSITIVITY = 0.2
ABSTAIN_COUNT_SENSITIVITY = 0.4
ABSTAIN_NEAR_RESOLUTION_FRACTION = 0.5


def weighted_quantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    """Hazen quantile; equals np.quantile(x, q, method="hazen") for equal weights."""
    order = np.argsort(x)
    x, w = x[order], w[order]
    return float(np.interp(q, (np.cumsum(w) - 0.5 * w) / w.sum(), x))


def _stats(d: np.ndarray, w: np.ndarray) -> np.ndarray:
    mean = float(np.sum(w * d) / w.sum())
    n_eff = w.sum() ** 2 / np.sum(w**2)
    var = float(np.sum(w * (d - mean) ** 2) / w.sum()) * n_eff / max(n_eff - 1.0, 1.0)
    return np.array([mean, weighted_quantile(d, w, 0.5), np.sqrt(var), weighted_quantile(d, w, 0.1),
                     weighted_quantile(d, w, 0.9)])  # fmt: skip


def _select(ps: ParticleSet, min_diameter_px: float):
    """Whole particles at or above the minimum size, with Miles-Lantuejoul
    weights: a particle of bounding box (bh, bw) fits wholly inside the field
    with probability proportional to (H - bh)(W - bw), so large particles are
    under-represented among the uncut ones by exactly that factor."""
    inner = [p for p in ps.particles if not p.touches_border]
    used = [p for p in inner if p.equivalent_diameter_px >= min_diameter_px]
    d = np.array([p.equivalent_diameter_px for p in used])
    room = np.array([(ps.field_height_px - p.bbox_height_px) * (ps.field_width_px - p.bbox_width_px) for p in used])
    w = 1.0 / np.maximum(room, 1.0)
    return inner, used, d, w * len(used) / w.sum() if len(used) else w


def _split_pieces_agree(used: list, d: np.ndarray) -> tuple[bool, str]:
    """Whether particles cut out of touching groups are sized like the ones
    that stood alone: medians within MAX_SPLIT_MEDIAN_SHIFT and both groups
    large enough to compare. A wrong cut (one particle in two, or two left
    as one) shifts the cut group's median; correct cuts do not."""
    cut = np.array([p.from_split_blob for p in used])
    if cut.sum() < MIN_SPLIT_COMPARISON or (~cut).sum() < MIN_SPLIT_COMPARISON:
        return False, ""
    shift = abs(float(np.median(d[cut])) / float(np.median(d[~cut])) - 1.0)
    if shift <= MAX_SPLIT_MEDIAN_SHIFT:
        return True, ""
    return False, f", and their median differs by {shift:.0%} from that of the particles that stood alone"


def size_distribution(
    particles: ParticleSet,
    image: SemImage,
    min_diameter_px: float = 6.0,
    min_particles: int = 30,
    resolution_limit_px: float = 10.0,
) -> SizeDistribution:
    """Number-weighted statistics of equivalent circular diameter in nm, over
    the particles that lie wholly inside the field.

    Leaving out particles cut by the frame favours small ones. The median
    re-weighted for that is reported as `border_corrected_median_diameter_nm`
    and its relative distance from the plain median as `border_bias_fraction`.
    Standard errors are bootstrap estimates over particles and do not include
    calibration or threshold error.

    min_diameter_px: smaller particles are excluded. Safe range 4 to 20.
    min_particles: below this count the result is at best ambiguous. Safe
        range 20 to 200.
    resolution_limit_px: diameter under which a particle is too few pixels
        across to size. Safe range 8 to 20.
    """
    ps = particles
    cal = check_calibration(image)
    px_nm = float(image.pixel_size_nm)
    inner, used, d, w = _select(ps, min_diameter_px)
    n_border = ps.n_particles - len(inner)
    lost = ps.n_small_removed + ps.n_unresolved_features
    circ = float(np.median([p.circularity for p in used])) if used else 0.0
    diag = dict(
        n_used=len(used), n_excluded_border=n_border, n_excluded_small=len(inner) - len(used), pixel_size_nm=px_nm,
        border_excluded_fraction=n_border / max(ps.n_particles, 1),
        split_fraction=float(np.mean([p.from_split_blob for p in used])) if used else 0.0,
        low_solidity_fraction=float(np.mean([p.solidity < LOW_SOLIDITY for p in used])) if used else 0.0,
        near_resolution_fraction=(
            (sum(p.equivalent_diameter_px < resolution_limit_px for p in inner) + lost) / max(len(inner) + lost, 1)
        ),
        median_circularity=circ,
        shape_outlier_fraction=float(np.mean([p.circularity < 0.5 * circ for p in used])) if used else 0.0,
        contrast_to_noise=float(ps.contrast_to_noise),
        calibration_verdict=cal.verdict, calibration_mismatch_fraction=float(cal.mismatch_fraction),
    )  # fmt: skip
    names = ("mean_diameter", "median_diameter", "std_diameter", "d10", "d90")

    def result(values, errors, sens, status, reason, corrected=0.0):
        nm = {f"{k}_nm": float(v * px_nm) for k, v in zip(names, values)}
        nm["border_corrected_median_diameter_nm"] = float(corrected * px_nm)
        nm["border_bias_fraction"] = float(abs(corrected - values[1]) / values[1]) if values[1] else 0.0
        nm |= {f"{k}_stderr_nm": float(e * px_nm) for k, e in zip(names, errors)}
        nm |= {"d50_nm": nm["median_diameter_nm"], "d50_stderr_nm": nm["median_diameter_stderr_nm"]}
        return SizeDistribution(
            **diag, **nm, median_diameter_px=float(values[1]),
            threshold_sensitivity_median_fraction=float(sens[0]), threshold_sensitivity_count_fraction=float(sens[1]),
            status=status, reason=reason,
        )  # fmt: skip

    zero = np.zeros(5)
    if ps.status == ABSTAIN:
        return result(zero, zero, (0, 0), ABSTAIN, "segmentation abstained: " + ps.reason)
    if len(used) < MIN_FOR_ANY_RESULT:
        return result(zero, zero, (0, 0), ABSTAIN, f"only {len(used)} whole particles; too few for statistics")

    one = np.ones(len(d))
    values = _stats(d, one)
    corrected = weighted_quantile(d, w, 0.5)
    bias = abs(corrected - values[1]) / values[1]
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(d), (N_BOOTSTRAP, len(d)))
    errors = np.std([_stats(d[i], one) for i in idx], axis=0, ddof=1)

    # repeat the segmentation with the threshold moved either way
    medians, counts = [values[1]], [len(used)]
    for delta in (-THRESHOLD_DELTA, THRESHOLD_DELTA):
        other = segment_particles(image, ps.threshold_offset + delta, ps.min_diameter_px, ps.split_neck_ratio)
        _, u, dd, _ = _select(other, min_diameter_px)
        medians.append(float(np.median(dd)) if len(u) else 0.0)
        counts.append(len(u))
    sens = (np.ptp(medians) / values[1], np.ptp(counts) / len(used))

    stop, warn = [], []
    if cal.verdict == "mismatch":
        stop.append("calibration: " + cal.reason)
    elif cal.status == ABSTAIN and image.scale_bar_nm:
        stop.append("calibration: the metadata declares a scale bar but none could be measured in the image, "
                    "so the pixel size is unverified")  # fmt: skip
    elif cal.status != MEASURED and image.scale_bar_nm:
        warn.append("the scale bar is not the only bar-like object in the strip, so the pixel size check is uncertain")
    if sens[0] > ABSTAIN_MEDIAN_SENSITIVITY or sens[1] > ABSTAIN_COUNT_SENSITIVITY:
        stop.append(f"unstable: a threshold change of {THRESHOLD_DELTA} moves the median by {sens[0]:.0%} "
                    f"and the count by {sens[1]:.0%}")  # fmt: skip
    elif sens[0] > MAX_MEDIAN_SENSITIVITY or sens[1] > MAX_COUNT_SENSITIVITY:
        warn.append(f"a threshold change of {THRESHOLD_DELTA} moves the median by {sens[0]:.1%} "
                    f"and the count by {sens[1]:.1%}")  # fmt: skip
    near = diag["near_resolution_fraction"]
    if near > ABSTAIN_NEAR_RESOLUTION_FRACTION:
        stop.append(f"{near:.0%} of particles are under {resolution_limit_px:g} px across")
    elif near > MAX_NEAR_RESOLUTION_FRACTION:
        warn.append(f"{near:.0%} of particles are under {resolution_limit_px:g} px across, so the fine tail is unreliable")
    if len(used) < min_particles:
        warn.append(f"only {len(used)} whole particles (fewer than {min_particles})")
    if diag["border_excluded_fraction"] > MAX_BORDER_FRACTION or bias > MAX_BORDER_BIAS:
        warn.append(f"{diag['border_excluded_fraction']:.0%} of particles are cut by the frame, and correcting for "
                    f"that moves the median by {bias:.1%}")  # fmt: skip
    if diag["split_fraction"] > MAX_SPLIT_FRACTION:
        agree, note = _split_pieces_agree(used, d)
        if not agree:
            warn.append(f"{diag['split_fraction']:.0%} of particles were cut out of touching groups{note}")
    if diag["low_solidity_fraction"] > MAX_LOW_SOLIDITY_FRACTION:
        warn.append(f"{diag['low_solidity_fraction']:.0%} of particles have a concave outline and may be merged")
    if diag["shape_outlier_fraction"] > MAX_SHAPE_OUTLIER_FRACTION:
        warn.append(f"{diag['shape_outlier_fraction']:.0%} of particles are far less round than the rest "
                    "(debris or merged groups)")  # fmt: skip
    if ps.status == AMBIGUOUS:
        warn.append(ps.reason)
    if stop:  # an abstention carries no sizes a report could print
        return result(zero, zero, sens, ABSTAIN, "; ".join(stop))
    if warn:
        return result(values, errors, sens, AMBIGUOUS, "; ".join(warn), corrected)
    return result(values, errors, sens, MEASURED, "", corrected)
