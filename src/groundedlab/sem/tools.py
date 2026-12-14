"""The solvers as the contract sees them.

Every citable field of a tool output becomes a placeholder, so a ParticleSet
with hundreds of Particle records must not reach the contract. The
segmentation tool returns a `Segmentation`: scalar diagnostics, plus the full
particle set in a field marked `cite: False`, which the core leaves out of
everything a template or a model can see. `size_distribution` takes that step
by reference and reads the set from it.

All three outputs carry `status` and `reason`, but only `size_distribution`
decides the report's status (`Tool.decides_status` in `domain.py`). The other
two are supporting steps: the renderer states their status only when it is not
"measured".
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields

from . import solvers
from .types import ParticleSet, SemImage, SizeDistribution


@dataclass(frozen=True)
class Calibration:
    bar_length_px: float
    bar_row_px: int
    bar_col_px: int
    strip_height_px: int
    pixel_size_nm: float  # from metadata
    declared_bar_length_nm: float  # from metadata; 0 if not declared
    implied_bar_length_nm: float
    implied_pixel_size_nm: float
    mismatch_fraction: float
    verdict: str  # consistent | mismatch | unchecked
    status: str  # measured: bar found and consistent; abstain: mismatch, or a declared bar not found
    reason: str


@dataclass(frozen=True)
class Segmentation:
    n_particles: int
    n_touching_border: int
    n_blobs: int
    n_split_blobs: int
    n_small_removed: int
    n_unresolved_features: int
    threshold_contrast_fraction: float
    threshold_grey_level: float
    foreground_fraction: float
    contrast_to_noise: float
    saturated_fraction: float
    smoothing_sigma_px: float
    field_height_px: int
    field_width_px: int
    status: str
    reason: str
    particle_set: ParticleSet = field(metadata={"cite": False}, repr=False)


def _shared(cls: type, solved: object) -> dict:
    """The scalar fields a contract-facing type takes over unchanged."""
    own = ("status", "reason", "particle_set")
    return {f.name: getattr(solved, f.name) for f in fields(cls) if f.name not in own and hasattr(solved, f.name)}


def check_calibration(image: SemImage) -> Calibration:
    cal = solvers.check_calibration(image)
    shared = _shared(Calibration, cal)
    if cal.verdict == "consistent" and cal.status == "measured":
        status = "measured"
    elif cal.verdict == "mismatch" or (cal.status == "abstain" and image.scale_bar_nm):
        status = "abstain"
    else:  # nothing declared to compare with, or more than one bar-like object
        status = "ambiguous"
    return Calibration(**shared, status=status, reason=cal.reason)


def segment_particles(
    image: SemImage,
    threshold_offset: float = 0.0,
    min_diameter_px: float = 4.0,
    split_neck_ratio: float = 0.9,
) -> Segmentation:
    ps = solvers.segment_particles(image, threshold_offset, min_diameter_px, split_neck_ratio)
    shared = _shared(Segmentation, ps)
    return Segmentation(
        **shared,
        n_touching_border=sum(p.touches_border for p in ps.particles),
        status=ps.status,
        reason=ps.reason,
        particle_set=ps,
    )


def size_distribution(
    image: SemImage,
    particles: Segmentation,
    min_diameter_px: float = 6.0,
    min_particles: int = 30,
    resolution_limit_px: float = 10.0,
) -> SizeDistribution:
    """The calibration check is run inside, so a plan cannot skip it."""
    return solvers.size_distribution(
        particles.particle_set, image, min_diameter_px, min_particles, resolution_limit_px
    )
