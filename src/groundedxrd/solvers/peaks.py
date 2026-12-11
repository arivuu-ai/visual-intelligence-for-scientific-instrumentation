"""Deterministic peak finding. Perception is done here, not by the model."""

from __future__ import annotations

import numpy as np
from scipy import ndimage, signal

from ..types import Pattern, Peak, PeakList
from .bragg import d_from_two_theta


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


def find_peaks(
    pattern: Pattern,
    min_snr: float = 5.0,
    baseline_window_deg: float = 4.0,
    min_separation_deg: float = 0.15,
) -> PeakList:
    tt, y = pattern.two_theta, pattern.intensity
    step = float(np.median(np.diff(tt)))
    sigma = estimate_noise(y)
    # The minimum filter sits about this far below the true baseline in noise.
    net = y - estimate_baseline(tt, y, baseline_window_deg)
    net = net - np.median(net)
    smooth = ndimage.gaussian_filter1d(net, sigma=max(1.0, 0.03 / step))

    idx, props = signal.find_peaks(
        smooth,
        prominence=min_snr * sigma,
        distance=max(1, int(round(min_separation_deg / step))),
        width=1,
    )

    peaks = []
    for i, width in zip(idx, props["widths"]):
        centre = tt[i]
        if 0 < i < len(tt) - 1:  # three-point parabolic refinement
            y0, y1, y2 = smooth[i - 1], smooth[i], smooth[i + 1]
            denom = y0 - 2 * y1 + y2
            if denom < 0:
                centre = tt[i] + 0.5 * (y0 - y2) / denom * step
        peaks.append(
            Peak(
                two_theta=float(centre),
                d_spacing=d_from_two_theta(float(centre), pattern.wavelength),
                height=float(smooth[i]),
                fwhm=float(width * step),
                snr=float(smooth[i] / sigma),
            )
        )
    return PeakList(peaks=tuple(peaks), noise_sigma=sigma, wavelength=pattern.wavelength)
