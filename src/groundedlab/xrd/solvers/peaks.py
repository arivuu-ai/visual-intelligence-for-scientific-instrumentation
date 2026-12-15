"""Deterministic peak finding. Perception is done here, not by the model."""

from __future__ import annotations

import numpy as np
from scipy import ndimage, signal

from ..types import CU_KA1, CU_KA2, Pattern, Peak, PeakList
from .bragg import d_from_two_theta

KA2_RATIO = 0.5  # K-alpha2 / K-alpha1 intensity
# Other wavelengths a sealed tube emits besides K-alpha, in angstrom: tungsten
# L-alpha1 from filament deposit on the anode (any tube), and Cu K-beta that a
# filter or monochromator lets through (Cu tubes only).
W_LA1 = 1.47639
CU_KB = 1.39222
SATELLITE_MAX_RATIO = 0.02  # a satellite is at most this share of its parent line
SATELLITE_TOL_DEG = 0.08
MIN_NOISE_CORRELATION = 0.25  # lag-1 noise correlation below this is treated as none
MAX_WIDTH_RATIO = 3.0  # a feature this many times broader than the typical line is background


def estimate_baseline(two_theta: np.ndarray, intensity: np.ndarray, window_deg: float) -> np.ndarray:
    step = float(np.median(np.diff(two_theta)))
    w = max(5, int(round(window_deg / step)) | 1)
    low = ndimage.minimum_filter1d(intensity, size=w, mode="nearest")
    return ndimage.uniform_filter1d(low, size=w, mode="nearest")


def estimate_noise(intensity: np.ndarray) -> float:
    """Robust sigma from first differences (peaks are sparse, so MAD ignores them)."""
    d = np.diff(intensity)
    mad = float(np.median(np.abs(d - np.median(d))))
    return max(1.4826 * mad / np.sqrt(2.0), 1e-12)


def _scale(d: np.ndarray) -> float:
    """Robust sigma of `d`: MAD, refined by the spread of the values within 2.5
    sigma. On integer counts the MAD alone takes only a few discrete values."""
    d = d - np.median(d)
    s = 1.4826 * float(np.median(np.abs(d)))
    core = d[np.abs(d) <= 2.5 * s]
    return float(core.std()) / 0.9546 if len(core) > 8 and s > 0 else s


def _second_difference_variance(rho: float, lag: int) -> float:
    """Variance of y[i-lag] - 2 y[i] + y[i+lag] for unit noise of lag-1 correlation rho."""
    r1, r2 = rho ** (lag * lag), rho ** (4 * lag * lag)
    return 6.0 - 8.0 * r1 + 2.0 * r2


def noise_correlation(intensity: np.ndarray) -> float:
    """Correlation between the noise of neighbouring points, 0 for independent counts.

    Smoothing (in acquisition software, by a rate meter, or by resampling)
    leaves neighbouring points correlated. First differences then understate
    the noise, and a filter over several points does not average it down as
    fast as independent noise. For noise smoothed by a Gaussian the
    autocorrelation at lag k is rho**(k*k); rho follows from the ratio of the
    variances of second differences taken at spacings of two points and one.
    Second differences are used because they remove background and line
    flanks, which would otherwise pass for correlated noise in a quiet pattern.
    Estimates below MIN_NOISE_CORRELATION cannot be told from independent
    noise and are reported as 0."""
    y = np.asarray(intensity, dtype=float)
    v1 = _scale(y[2:] - 2.0 * y[1:-1] + y[:-2]) ** 2
    v2 = _scale(y[4:] - 2.0 * y[2:-2] + y[:-4]) ** 2
    if v1 <= 0.0 or v2 <= v1:
        return 0.0
    grid = np.linspace(0.0, 0.95, 96)
    model = np.array(
        [_second_difference_variance(r, 2) / _second_difference_variance(r, 1) for r in grid]
    )
    rho = float(np.interp(v2 / v1, model, grid))
    return rho if rho >= MIN_NOISE_CORRELATION else 0.0


def local_noise(intensity: np.ndarray, window: int, correlation: float = 0.0) -> np.ndarray:
    """Noise sigma at each point: the global estimate, raised wherever a running
    median of first differences says the noise is higher. Counting noise grows
    with intensity, so one global sigma is too small on a high background and
    reports its ripples as peaks. The running estimate scatters too much to be
    trusted downwards. First differences of noise with lag-1 `correlation` rho
    have variance 2 s^2 (1 - rho), so the estimate is scaled up to match."""
    d = np.abs(np.diff(intensity))
    d = np.append(d, d[-1])
    local = 1.4826 * ndimage.median_filter(d, size=window | 1, mode="reflect") / np.sqrt(2.0)
    return np.maximum(local, estimate_noise(intensity)) / np.sqrt(1.0 - correlation)


def ka2_position(two_theta: np.ndarray | float, to_ka1: bool = False) -> np.ndarray:
    """Where the K-alpha2 partner of a K-alpha1 line falls, or the inverse."""
    r = CU_KA1 / CU_KA2 if to_ka1 else CU_KA2 / CU_KA1
    s = np.clip(np.sin(np.radians(np.asarray(two_theta) / 2.0)) * r, 0.0, 1.0)
    return 2.0 * np.degrees(np.arcsin(s))


def strip_ka2(two_theta: np.ndarray, net: np.ndarray) -> np.ndarray:
    """Rachinger stripping: net(x) = k1(x) + ratio * k1(x'), with x' the angle
    whose K-alpha2 line falls at x. Solved upwards in angle, where x' < x."""
    src = ka2_position(two_theta, to_ka1=True)
    lo = np.searchsorted(two_theta, src, side="right") - 1
    out = net.astype(float).copy()
    for i in range(len(out)):
        l = lo[i]
        if l < 0:
            continue  # partner lies below the scan
        f = (src[i] - two_theta[l]) / (two_theta[l + 1] - two_theta[l])
        if l + 1 == i:  # interpolation needs the value being solved for
            out[i] = (net[i] - KA2_RATIO * (1.0 - f) * out[l]) / (1.0 + KA2_RATIO * f)
        else:
            out[i] = net[i] - KA2_RATIO * ((1.0 - f) * out[l] + f * out[l + 1])
    return out


def _centre(tt: np.ndarray, y: np.ndarray, i: int, half: int) -> float:
    """Vertex of a parabola fitted over the top of the peak."""
    lo, hi = max(i - half, 0), min(i + half, len(tt) - 1)
    if hi - lo >= 2:
        c2, c1, _ = np.polyfit(tt[lo : hi + 1] - tt[i], y[lo : hi + 1], 2)
        if c2 < 0 and abs(c1 / (2.0 * c2)) <= tt[hi] - tt[lo]:
            return float(tt[i] - c1 / (2.0 * c2))
    return float(tt[i])


def _weak_lines(
    tt: np.ndarray,
    net: np.ndarray,
    sigma: np.ndarray,
    fwhm_samples: float,
    min_snr: float,
    correlation: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lines too weak to stand out point by point, found with a zero-mean
    (Ricker) filter of the typical line width. The filter ignores offset and
    slope, so its output on line-free data is noise of known sigma whatever the
    background does; `correlation` is the lag-1 correlation of the noise, which
    raises it. Returns centre, fitted height and significance."""
    line = fwhm_samples / 2.3548
    scale = 2.0 * line  # best signal-to-noise for a Gaussian line of this width
    x = np.arange(-int(4 * scale) - 1, int(4 * scale) + 2)
    kernel = (1.0 - (x / scale) ** 2) * np.exp(-0.5 * (x / scale) ** 2)
    kernel -= kernel.mean()
    gain = float(kernel @ np.exp(-0.5 * (x / line) ** 2))
    height = np.convolve(net, kernel, mode="same") / gain
    height[: len(x)] = height[-len(x) :] = 0.0
    # Filter-output noise: k.R.k with R the noise autocorrelation (identity if independent).
    lags = (x[:, None] - x[None, :]).astype(float)
    power = kernel @ (correlation ** (lags * lags)) @ kernel if correlation > 0.0 else kernel @ kernel
    sigma = sigma * float(np.sqrt(power)) / gain
    idx, _ = signal.find_peaks(height, height=min_snr * sigma, distance=max(1, int(fwhm_samples)))
    half = max(1, int(round(0.35 * fwhm_samples)))
    centres = np.array([_centre(tt, height, int(i), half) for i in idx])
    return centres, height[idx], height[idx] / sigma[idx]


def _detect(
    pattern: Pattern,
    net: np.ndarray,
    sigma: np.ndarray,
    min_snr: float,
    min_separation_deg: float,
    correlation: float = 0.0,
) -> list[Peak]:
    tt = pattern.two_theta
    step = float(np.median(np.diff(tt)))
    smooth = ndimage.gaussian_filter1d(net, sigma=max(1.0, 0.03 / step))
    idx, props = signal.find_peaks(
        smooth,
        prominence=min_snr * sigma,
        distance=max(1, int(round(min_separation_deg / step))),
        width=1,
    )
    keep = smooth[idx] >= min_snr * sigma[idx]  # prominent, but not above the baseline
    if keep.sum() >= 3:
        keep &= props["widths"] <= MAX_WIDTH_RATIO * np.median(props["widths"][keep])
    idx, widths = idx[keep], props["widths"][keep]
    found = [
        (
            _centre(tt, smooth, int(i), max(1, int(round(0.35 * w)))),
            float(smooth[i]),
            float(w * step),
            float(smooth[i] / sigma[i]),
        )
        for i, w in zip(idx, widths)
    ]

    fwhm = float(np.median(widths)) * step if len(idx) else max(0.1, 3.0 * step)
    strong = np.array([f[0] for f in found])
    clear = max(min_separation_deg, 1.5 * fwhm)
    for centre, height, snr in zip(*_weak_lines(tt, net, sigma, fwhm / step, min_snr, correlation)):
        if not len(strong) or np.min(np.abs(strong - centre)) > clear:
            found.append((float(centre), float(height), fwhm, float(snr)))  # width assumed

    return [Peak(c, d_from_two_theta(c, pattern.wavelength), h, w, snr) for c, h, w, snr in sorted(found)]


def _has_ka2(peaks: list[Peak], min_snr: float) -> bool:
    """True when most strong lines that are narrow enough to show a resolved
    doublet have a half-height partner at the K-alpha2 position."""
    pos = np.array([p.two_theta for p in peaks])
    paired: dict[int, int] = {}
    single = []
    for i, p in enumerate(peaks):
        if p.snr < 4.0 * min_snr:
            continue
        partner = float(ka2_position(p.two_theta))
        j = int(np.abs(pos - partner).argmin())
        if j != i and abs(pos[j] - partner) <= 0.05 and 0.3 <= peaks[j].height / p.height <= 0.8:
            paired[i] = j
        elif partner - p.two_theta >= 1.5 * p.fwhm:  # a blended doublet is too broad to count
            single.append(i)
    # A partner is itself a strong single line; do not count it against.
    single = [i for i in single if i not in paired.values()]
    return bool(paired) and len(paired) >= 0.6 * (len(paired) + len(single))


def split_satellites(peaks: list[Peak], wavelength: float) -> tuple[list[Peak], list[Peak]]:
    """Separate peaks that are a strong line seen again at another tube wavelength.

    A line at theta diffracts wavelength w' at sin(theta') = sin(theta) w'/w,
    whatever the cell. A peak there, at most SATELLITE_MAX_RATIO of the line's
    height, is taken to be that satellite and not a line of the specimen."""
    others = [W_LA1] + ([CU_KB] if abs(wavelength - CU_KA1) < 0.005 else [])
    lines, satellites = [], []
    for q in peaks:
        parents = [p for p in peaks if q.height <= SATELLITE_MAX_RATIO * p.height]
        s = np.array([np.sin(np.radians(p.two_theta / 2.0)) for p in parents])
        at = [2.0 * np.degrees(np.arcsin(np.clip(s * w / wavelength, 0.0, 1.0))) for w in others]
        if parents and np.min(np.abs(np.concatenate(at) - q.two_theta)) <= SATELLITE_TOL_DEG:
            satellites.append(q)
        else:
            lines.append(q)
    return lines, satellites


def find_peaks(
    pattern: Pattern,
    min_snr: float = 5.0,
    baseline_window_deg: float = 4.0,
    min_separation_deg: float = 0.15,
    ka2: bool | None = None,
) -> PeakList:
    """A line is reported if it stands `min_snr` local noise sigma above both
    its surroundings and the baseline, or if a filter matched to the pattern's
    line width detects it at `min_snr` sigma; the second route finds lines only
    3-5 sigma high. `Peak.snr` is that significance and is never below `min_snr`.

    `ka2=None` looks for K-alpha doublets and strips the K-alpha2 component if
    they are there, so that each line is reported once at its K-alpha1 position.

    Significance allows for correlated noise (see `noise_correlation`). Weak
    peaks at the W L-alpha or Cu K-beta position of a strong line are returned
    in `spectral_satellites`, not in `peaks`.
    """
    tt, y = pattern.two_theta, pattern.intensity
    window = max(5, int(round(baseline_window_deg / float(np.median(np.diff(tt))))))
    rho = noise_correlation(y)
    sigma = local_noise(y, window, rho)
    # The minimum of `window` noisy points sits about this far below the true baseline.
    spread = np.sqrt(2.0 * np.log(window))
    dip = spread - (np.log(np.log(window)) + np.log(4.0 * np.pi)) / (2.0 * spread)
    net = y - estimate_baseline(tt, y, baseline_window_deg) - dip * sigma

    peaks = _detect(pattern, net, sigma, min_snr, min_separation_deg, rho)
    stripped = _has_ka2(peaks, min_snr) if ka2 is None else ka2
    if stripped:
        # Stripping adds the subtracted noise back in quadrature, as a geometric series.
        grown = sigma / np.sqrt(1.0 - KA2_RATIO**2)
        peaks = _detect(pattern, strip_ka2(tt, net), grown, min_snr, min_separation_deg, rho)
        # Stripping is good to a few percent of the line; drop what it leaves behind.
        peaks = [
            q
            for q in peaks
            if not any(
                q.height < 0.15 * p.height and abs(q.two_theta - ka2_position(p.two_theta)) < 2.0 * p.fwhm
                for p in peaks
            )
        ]
    peaks, satellites = split_satellites(peaks, pattern.wavelength)
    return PeakList(
        peaks=tuple(peaks),
        noise_sigma=estimate_noise(y) / float(np.sqrt(1.0 - rho)),
        wavelength=pattern.wavelength,
        two_theta_range=(float(tt[0]), float(tt[-1])),
        ka2_stripped=bool(stripped),
        spectral_satellites=tuple(satellites),
    )
