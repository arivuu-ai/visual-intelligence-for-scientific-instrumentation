"""Deterministic peak finding. Perception is done here, not by the model."""

from __future__ import annotations

import numpy as np
from scipy import ndimage, signal

from ..types import CU_KA1, Pattern, Peak, PeakList
from .bragg import d_from_two_theta

KA2_RATIO = 0.5  # K-alpha2 / K-alpha1 intensity
# Other wavelengths a sealed tube emits besides K-alpha, in angstrom. Tungsten
# L-alpha1 comes from filament tungsten deposited on the anode, so any tube with
# a tungsten filament can show it. K-beta is the anode's own: a filter or
# monochromator weakens it but need not remove it.
W_LA1 = 1.47639
# Anode: (K-alpha1, K-alpha2, K-beta1), angstrom (Hoelzer et al. 1997; ITC Vol. C 4.2.2).
ANODES = {
    "Cr": (2.289700, 2.293606, 2.084870),
    "Fe": (1.936042, 1.939980, 1.756610),
    "Co": (1.788965, 1.792850, 1.620790),
    "Cu": (1.540598, 1.544426, 1.392250),
    "Mo": (0.709319, 0.713609, 0.632305),
    "Ag": (0.559421, 0.563813, 0.497082),
}
CU_KB = ANODES["Cu"][2]
SATELLITE_MAX_RATIO = 0.02  # a satellite is at most this share of its parent line
SATELLITE_TOL_DEG = 0.08
MIN_NOISE_CORRELATION = 0.4  # lag-1 noise correlation below this is treated as none
MAX_NOISE_LAG = 3  # noise correlation is estimated up to this lag and taken as 0 beyond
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


def noise_autocorrelation(intensity: np.ndarray) -> np.ndarray:
    """Autocorrelation of the noise at lags 0 to MAX_NOISE_LAG; (1, 0, 0, ...)
    for independent counts.

    Smoothing (in acquisition software, by a rate meter, or by resampling)
    leaves neighbouring points correlated. First differences then understate
    the noise, and a filter over several points does not average it down as
    fast as independent noise. Smoothing over at most MAX_NOISE_LAG + 1 points
    leaves no correlation beyond MAX_NOISE_LAG, and the second difference
    y[i-L] - 2 y[i] + y[i+L] then has variance
        D(L) = 6 g(0) - 8 g(L) + 2 g(2L) + c L**4,
    with g the noise autocovariance and c L**4 what the curvature of lines and
    background adds (second differences remove offset and slope; a smooth
    curve's second difference grows as L**2). D at lags 1 to MAX_NOISE_LAG + 2
    gives g and c exactly. No form is assumed for the smoothing kernel. Robust
    variances keep sparse lines out. A lag-1 estimate below
    MIN_NOISE_CORRELATION cannot be told from what broad, overlapping lines
    leave in the estimate, and is reported as none."""
    y = np.asarray(intensity, dtype=float)
    m = MAX_NOISE_LAG
    lags = range(1, m + 3)
    d = np.array([_scale(y[2 * lag :] - 2.0 * y[lag:-lag] + y[: -2 * lag]) ** 2 for lag in lags])
    a = np.zeros((m + 2, m + 2))  # unknowns g(0) .. g(m), c
    for i, lag in enumerate(lags):
        a[i, 0] = 6.0
        if lag <= m:
            a[i, lag] -= 8.0
        if 2 * lag <= m:
            a[i, 2 * lag] += 2.0
        a[i, m + 1] = lag**4
    g = np.linalg.solve(a, d)[: m + 1]
    none = np.eye(1, m + 1)[0]
    if g[0] <= 0.0:
        return none
    r = g / g[0]
    r[1:] = np.clip(r[1:], -1.0, 0.95)
    return r if r[1] >= MIN_NOISE_CORRELATION else none


def noise_correlation(intensity: np.ndarray) -> float:
    """Lag-1 correlation of the noise, 0 for independent counts (see `noise_autocorrelation`)."""
    return float(noise_autocorrelation(intensity)[1])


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


def ka2_position(
    two_theta: np.ndarray | float, to_ka1: bool = False, wavelength: float = CU_KA1
) -> np.ndarray:
    """Where the K-alpha2 partner of a K-alpha1 line falls, or the inverse, for
    the anode that `wavelength` identifies (copper if none does)."""
    ka1, ka2, _ = ANODES.get(anode(wavelength) or "Cu")
    r = ka1 / ka2 if to_ka1 else ka2 / ka1
    s = np.clip(np.sin(np.radians(np.asarray(two_theta) / 2.0)) * r, 0.0, 1.0)
    return 2.0 * np.degrees(np.arcsin(s))


def strip_ka2(two_theta: np.ndarray, net: np.ndarray, wavelength: float = CU_KA1) -> np.ndarray:
    """Rachinger stripping: net(x) = k1(x) + ratio * k1(x'), with x' the angle
    whose K-alpha2 line falls at x. Solved upwards in angle, where x' < x."""
    src = ka2_position(two_theta, to_ka1=True, wavelength=wavelength)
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
    acf: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lines too weak to stand out point by point, found with a zero-mean
    (Ricker) filter of the typical line width. The filter ignores offset and
    slope, so its output on line-free data is noise of known sigma whatever the
    background does; `acf` is the noise autocorrelation by lag (none if
    absent), which raises it. Returns centre, fitted height and significance."""
    line = fwhm_samples / 2.3548
    scale = 2.0 * line  # best signal-to-noise for a Gaussian line of this width
    x = np.arange(-int(4 * scale) - 1, int(4 * scale) + 2)
    kernel = (1.0 - (x / scale) ** 2) * np.exp(-0.5 * (x / scale) ** 2)
    kernel -= kernel.mean()
    gain = float(kernel @ np.exp(-0.5 * (x / line) ** 2))
    height = np.convolve(net, kernel, mode="same") / gain
    height[: len(x)] = height[-len(x) :] = 0.0
    # Filter-output noise: k.R.k with R the noise autocorrelation (identity if independent).
    power = float(kernel @ kernel)
    if acf is not None:
        for lag, r in enumerate(acf[1:], start=1):
            power += 2.0 * r * float(kernel[:-lag] @ kernel[lag:])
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
    acf: np.ndarray | None = None,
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
    for centre, height, snr in zip(*_weak_lines(tt, net, sigma, fwhm / step, min_snr, acf)):
        if not len(strong) or np.min(np.abs(strong - centre)) > clear:
            found.append((float(centre), float(height), fwhm, float(snr)))  # width assumed

    return [Peak(c, d_from_two_theta(c, pattern.wavelength), h, w, snr) for c, h, w, snr in sorted(found)]


def _has_ka2(peaks: list[Peak], min_snr: float, wavelength: float = CU_KA1) -> bool:
    """True when most strong lines that are narrow enough to show a resolved
    doublet have a half-height partner at the K-alpha2 position."""
    pos = np.array([p.two_theta for p in peaks])
    paired: dict[int, int] = {}
    single = []
    for i, p in enumerate(peaks):
        if p.snr < 4.0 * min_snr:
            continue
        partner = float(ka2_position(p.two_theta, wavelength=wavelength))
        j = int(np.abs(pos - partner).argmin())
        if j != i and abs(pos[j] - partner) <= 0.05 and 0.3 <= peaks[j].height / p.height <= 0.8:
            paired[i] = j
        elif partner - p.two_theta >= 1.5 * p.fwhm:  # a blended doublet is too broad to count
            single.append(i)
    # A partner is itself a strong single line; do not count it against.
    single = [i for i in single if i not in paired.values()]
    return bool(paired) and len(paired) >= 0.6 * (len(paired) + len(single))


def anode(wavelength: float) -> str | None:
    """The anode whose K-alpha1, K-alpha2 or their mean is `wavelength`, if any."""
    for name, (ka1, ka2, _) in ANODES.items():
        if ka1 - 0.002 <= wavelength <= ka2 + 0.002:
            return name
    return None


def satellite_wavelengths(wavelength: float) -> list[float]:
    """Tube wavelengths other than the stated one that can show up as lines:
    W L-alpha1 always, and K-beta of the anode that `wavelength` identifies.
    A wavelength that is not a sealed-tube K-alpha line (synchrotron, a
    tunable source) gets none: neither contaminant is then in the beam."""
    tube = anode(wavelength)
    return [] if tube is None else [W_LA1, ANODES[tube][2]]


def split_satellites(peaks: list[Peak], wavelength: float) -> tuple[list[Peak], list[Peak]]:
    """Separate peaks that are a strong line seen again at another tube wavelength.

    A line at theta diffracts wavelength w' at sin(theta') = sin(theta) w'/w,
    whatever the cell. A peak there, at most SATELLITE_MAX_RATIO of the line's
    height, is taken to be that satellite and not a line of the specimen. Which
    wavelengths are looked for follows from the tube (`satellite_wavelengths`)."""
    others = satellite_wavelengths(wavelength)
    if not others:
        return list(peaks), []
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

    Significance allows for correlated noise (see `noise_autocorrelation`). Weak
    peaks at the W L-alpha or anode K-beta position of a strong line are returned
    in `spectral_satellites`, not in `peaks`.
    """
    tt, y = pattern.two_theta, pattern.intensity
    window = max(5, int(round(baseline_window_deg / float(np.median(np.diff(tt))))))
    acf = noise_autocorrelation(y)
    rho = float(acf[1])
    sigma = local_noise(y, window, rho)
    # The minimum of `window` noisy points sits about this far below the true baseline.
    spread = np.sqrt(2.0 * np.log(window))
    dip = spread - (np.log(np.log(window)) + np.log(4.0 * np.pi)) / (2.0 * spread)
    net = y - estimate_baseline(tt, y, baseline_window_deg) - dip * sigma

    peaks = _detect(pattern, net, sigma, min_snr, min_separation_deg, acf)
    wl = pattern.wavelength
    stripped = _has_ka2(peaks, min_snr, wl) if ka2 is None else ka2
    if stripped:
        # Stripping adds the subtracted noise back in quadrature, as a geometric series.
        grown = sigma / np.sqrt(1.0 - KA2_RATIO**2)
        peaks = _detect(pattern, strip_ka2(tt, net, wl), grown, min_snr, min_separation_deg, acf)
        # Stripping is good to a few percent of the line; drop what it leaves behind.
        peaks = [
            q
            for q in peaks
            if not any(
                q.height < 0.15 * p.height and abs(q.two_theta - ka2_position(p.two_theta, wavelength=wl))
                < 2.0 * p.fwhm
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
