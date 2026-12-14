"""The solvers as the contract sees them.

Every field of a tool output becomes a citable placeholder, so a ParticleSet
with hundreds of Particle records must not reach the contract. The
segmentation tool returns a `Segmentation`: scalar diagnostics only, with the
full particle set carried as a plain attribute that is not a dataclass field,
so it is never flattened, cited or printed. `size_distribution` takes that
step by reference and unwraps it.

Only `size_distribution` reports `status` and `reason`. Its status already
folds in the calibration verdict and the segmentation status, and the contract
takes the report's status from the last status-bearing step, so the other two
tools state theirs under other names.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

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
    bar_status: str  # how well the bar itself was measured
    note: str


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
    segmentation_status: str
    segmentation_note: str

    @property
    def particle_set(self) -> ParticleSet:
        return self.__dict__["_particle_set"]


def check_calibration(image: SemImage) -> Calibration:
    cal = solvers.check_calibration(image)
    shared = {f.name: getattr(cal, f.name) for f in fields(Calibration) if hasattr(cal, f.name)}
    return Calibration(**shared, bar_status=cal.status, note=cal.reason)


def segment_particles(
    image: SemImage,
    threshold_offset: float = 0.0,
    min_diameter_px: float = 4.0,
    split_neck_ratio: float = 0.9,
) -> Segmentation:
    ps = solvers.segment_particles(image, threshold_offset, min_diameter_px, split_neck_ratio)
    shared = {f.name: getattr(ps, f.name) for f in fields(Segmentation) if hasattr(ps, f.name)}
    out = Segmentation(
        **shared,
        n_touching_border=sum(p.touches_border for p in ps.particles),
        segmentation_status=ps.status,
        segmentation_note=ps.reason,
    )
    object.__setattr__(out, "_particle_set", ps)  # by reference only; see the module docstring
    return out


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
