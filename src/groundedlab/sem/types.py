"""Typed inputs and outputs of the SEM particle-sizing solvers.

Field names carry their unit as a suffix (`_nm`, `_px`, `_px2`, `_fraction`)
because a renderer appends units by field name. Outputs hold plain Python
numbers and strings only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MEASURED, AMBIGUOUS, ABSTAIN = "measured", "ambiguous", "abstain"


@dataclass(frozen=True)
class SemImage:
    """A micrograph as saved: grey levels plus what the file header states.

    `pixel_size_nm` and `scale_bar_nm` (the nominal length of the drawn bar)
    come from metadata, never from reading the picture. `info_strip_rows` is
    the height of the annotation strip at the bottom; None means detect it.
    """

    pixels: np.ndarray
    pixel_size_nm: float
    scale_bar_nm: float | None = None
    info_strip_rows: int | None = None
    name: str = ""

    def __post_init__(self) -> None:
        if self.pixels.ndim != 2 or min(self.pixels.shape) < 16:
            raise ValueError("pixels must be a 2-D array at least 16 pixels on a side")
        if not (np.isfinite(self.pixel_size_nm) and self.pixel_size_nm > 0):
            raise ValueError("pixel_size_nm must be positive")
        if self.scale_bar_nm is not None and not self.scale_bar_nm > 0:
            raise ValueError("scale_bar_nm must be positive")
        if self.info_strip_rows is not None and not 0 <= self.info_strip_rows < self.pixels.shape[0]:
            raise ValueError("info_strip_rows out of range")


@dataclass(frozen=True)
class CalibrationCheck:
    """Geometry of the drawn scale bar against the metadata.

    `verdict` is "consistent", "mismatch" or "unchecked" (no bar found, or no
    declared length to compare with). `status` says how well the bar itself
    was measured.
    """

    bar_length_px: float  # 0 if no bar was found
    bar_row_px: int
    bar_col_px: int
    strip_height_px: int
    pixel_size_nm: float  # from metadata
    declared_bar_length_nm: float  # from metadata; 0 if not declared
    implied_bar_length_nm: float  # bar_length_px * pixel_size_nm
    implied_pixel_size_nm: float  # declared_bar_length_nm / bar_length_px; 0 if unknown
    mismatch_fraction: float  # |implied - declared| / declared
    tolerance_fraction: float
    verdict: str
    status: str
    reason: str = ""


@dataclass(frozen=True)
class Particle:
    area_px2: float
    equivalent_diameter_px: float
    centroid_row_px: float
    centroid_col_px: float
    bbox_height_px: int
    bbox_width_px: int
    circularity: float  # 4 pi area / perimeter^2, capped at 1
    solidity: float  # area / convex hull area
    touches_border: bool
    from_split_blob: bool  # cut out of a merged blob by the watershed


@dataclass(frozen=True)
class ParticleSet:
    particles: tuple[Particle, ...]
    threshold_contrast_fraction: float  # position between local substrate (0) and particle (1) level
    threshold_grey_level: float  # the same threshold in input grey levels, averaged over the field
    foreground_fraction: float
    contrast_to_noise: float  # particle-substrate contrast over substrate sigma, after smoothing
    smoothing_sigma_px: float
    n_blobs: int  # connected regions before splitting
    n_split_blobs: int  # of those, how many the watershed cut into two or more
    n_small_removed: int  # regions below min_diameter_px, dropped
    n_unresolved_features: int  # bright spots that stand out of the noise but never reach the threshold
    saturated_fraction: float  # share of field pixels at the top grey level
    field_height_px: int  # analysed area, info strip excluded
    field_width_px: int
    threshold_offset: float  # arguments, echoed so the run can be repeated
    min_diameter_px: float
    split_neck_ratio: float
    status: str
    reason: str = ""

    @property
    def n_particles(self) -> int:
        return len(self.particles)


@dataclass(frozen=True)
class SizeDistribution:
    """Number-weighted distribution of equivalent circular diameters of the
    particles that lie wholly inside the field.

    All sizes are zero when `status` is "abstain"; the diagnostics stay filled.
    """

    n_used: int
    n_excluded_border: int
    n_excluded_small: int
    pixel_size_nm: float
    mean_diameter_nm: float
    mean_diameter_stderr_nm: float
    median_diameter_nm: float
    median_diameter_stderr_nm: float
    std_diameter_nm: float
    std_diameter_stderr_nm: float
    d10_nm: float
    d10_stderr_nm: float
    d50_nm: float
    d50_stderr_nm: float
    d90_nm: float
    d90_stderr_nm: float
    median_diameter_px: float
    border_corrected_median_diameter_nm: float  # Miles-Lantuejoul weighted
    border_bias_fraction: float  # |corrected - plain| / plain
    # diagnostics behind the status
    border_excluded_fraction: float
    split_fraction: float  # particles used that came out of a split blob
    low_solidity_fraction: float  # particles used that still look merged
    near_resolution_fraction: float  # features below resolution_limit_px, dropped ones and unresolved spots included
    shape_outlier_fraction: float  # particles used whose circularity is under half the median: debris or merged
    median_circularity: float
    threshold_sensitivity_median_fraction: float  # spread of the median over threshold +- delta
    threshold_sensitivity_count_fraction: float  # spread of the count over the same
    contrast_to_noise: float
    calibration_verdict: str
    calibration_mismatch_fraction: float
    status: str
    reason: str = ""
