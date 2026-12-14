"""Typed solver inputs and outputs.

Every number that reaches a report lives in one of these objects. The model
never constructs them; only solvers do.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

CU_KA1 = 1.540598  # angstrom
CU_KA2 = 1.544426


@dataclass(frozen=True)
class Pattern:
    """A powder pattern as measured: intensity against 2-theta in degrees."""

    two_theta: np.ndarray
    intensity: np.ndarray
    wavelength: float = CU_KA1
    name: str = ""

    def __post_init__(self) -> None:
        if self.two_theta.shape != self.intensity.shape or self.two_theta.ndim != 1:
            raise ValueError("two_theta and intensity must be 1-D arrays of equal length")
        if len(self.two_theta) < 16:
            raise ValueError("pattern too short")
        if np.any(np.diff(self.two_theta) <= 0):
            raise ValueError("two_theta must be strictly increasing")


@dataclass(frozen=True)
class Peak:
    two_theta: float  # degrees, sub-step refined
    d_spacing: float  # angstrom
    height: float  # above baseline
    fwhm: float  # degrees
    snr: float  # detection significance: height / local noise sigma, or matched-filter sigma for weak lines


@dataclass(frozen=True)
class PeakList:
    peaks: tuple[Peak, ...]
    noise_sigma: float
    wavelength: float
    two_theta_range: tuple[float, float] | None = None  # scan limits, if known
    ka2_stripped: bool = False  # K-alpha2 doublets were detected and removed

    @property
    def n_peaks(self) -> int:
        return len(self.peaks)


@dataclass(frozen=True)
class IndexedLine:
    hkl: tuple[int, int, int]
    two_theta_obs: float
    two_theta_calc: float

    @property
    def residual(self) -> float:
        return self.two_theta_obs - self.two_theta_calc


@dataclass(frozen=True)
class IndexCandidate:
    lattice: str  # "P", "I", "F"
    a: float  # angstrom
    a_stderr: float
    rms_residual: float  # degrees 2-theta
    n_observed: int
    n_missing: int  # allowed reflections in range with no observed peak
    lines: tuple[IndexedLine, ...]
    zero_shift: float = 0.0  # degrees 2-theta added to every calculated line; 0 if not needed
    zero_shift_stderr: float = 0.0
    n_unindexed: int = 0  # observed peaks this cell does not account for
    unindexed: tuple[float, ...] = ()  # their 2-theta positions
    figure_of_merit: float = 0.0  # Smith-Snyder F_N: n_observed / (mean |residual| * n_possible)


@dataclass(frozen=True)
class IndexResult:
    """Ranked candidates. `ambiguous` means the data cannot separate the top two."""

    candidates: tuple[IndexCandidate, ...]
    ambiguous: bool
    status: str  # "indexed" | "ambiguous" | "abstain"
    reason: str = ""

    @property
    def best(self) -> IndexCandidate | None:
        return self.candidates[0] if self.candidates else None


@dataclass
class StepRecord:
    """Provenance for one executed plan step."""

    step_id: str
    tool: str
    args: dict[str, Any]
    output: Any
    flat: dict[str, Any] = field(default_factory=dict)


def to_jsonable(obj: Any) -> Any:
    if hasattr(obj, "__dataclass_fields__"):
        return to_jsonable(asdict(obj))
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj
