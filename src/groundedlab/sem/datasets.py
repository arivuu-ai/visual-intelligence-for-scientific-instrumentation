"""Real electron micrographs of particles, with independent size references.

`data/sem_manifest.json` (committed) lists every case: where the image comes
from, its checksum, the pixel size from the file's own metadata, the nominal
length of the drawn scale bar if the image has one, and the reference size
statistics with what they measure. The images are fetched into `data/raw/sem/`
by `scripts/fetch_sem_data.py` and are not committed. See `data/README_sem.md`.

    from groundedlab.sem.datasets import load_real_cases
    for case, image in load_real_cases():      # RealSemCase, SemImage
        ...

The reference is never the same quantity as the solver's output (equivalent
circular diameter of whole particles in one field); `Reference.quantity` and
`Reference.comparable_to_ecd` say how far apart they are.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from .io import load_micrograph
from .types import SemImage

DATA_ENV = "GROUNDEDSEM_DATA"
SPLITS = ("dev", "held_out")


def default_data_dir() -> Path:
    """`$GROUNDEDSEM_DATA`, else `data/` at the root of a source checkout."""
    env = os.environ.get(DATA_ENV)
    return Path(env) if env else Path(__file__).resolve().parents[3] / "data"


@dataclass(frozen=True)
class Reference:
    """Size statistics measured by the data's authors, number-weighted, in nm.

    `d50_ecd_nm` (and d10, d90) is the reference converted to an equivalent
    circular diameter where the authors' per-particle data allow it (0 if
    not). `comparable_to_ecd` is False when the reference is a different
    quantity that no conversion brings close, so only the outcome (abstain or
    not) can be judged, not the number.
    """

    quantity: str
    method: str
    scope: str  # "image": measured on this image; "sample": pooled over the sample's images
    n: int
    d10_nm: float
    d50_nm: float
    d90_nm: float
    d10_ecd_nm: float = 0.0
    d50_ecd_nm: float = 0.0
    d90_ecd_nm: float = 0.0
    comparable_to_ecd: bool = True
    file: str = ""  # the authors' table, relative to data/raw/


@dataclass(frozen=True)
class RealSemCase:
    id: str
    source: str
    file: str  # relative to data/raw/
    technique: str  # "SEM" | "TEM"
    material: str
    polarity: str  # "bright" particles on a darker background, or "dark" on a brighter one
    pixel_size_nm: float
    pixel_size_origin: str
    scale_bar_nm: float | None  # nominal length of the drawn bar; None if the image has no bar
    split: str  # "dev" | "held_out"
    reference: Reference
    notes: str = ""


def load_manifest(data_dir: str | Path | None = None) -> tuple[dict, list[RealSemCase]]:
    """Return (sources, cases) from `sem_manifest.json`."""
    root = Path(data_dir) if data_dir else default_data_dir()
    doc = json.loads((root / "sem_manifest.json").read_text(encoding="utf-8"))
    cases = [RealSemCase(**{**c, "reference": Reference(**c["reference"])}) for c in doc["cases"]]
    return doc["sources"], cases


def load_case(case: RealSemCase, data_dir: str | Path | None = None) -> SemImage:
    """The micrograph as the instrument saved it, with the manifest's metadata."""
    root = Path(data_dir) if data_dir else default_data_dir()
    path = root / "raw" / case.file
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run scripts/fetch_sem_data.py")
    image = load_micrograph(path, case.pixel_size_nm, case.scale_bar_nm)
    return SemImage(image.pixels, image.pixel_size_nm, image.scale_bar_nm, image.info_strip_rows, name=case.id)


def load_real_cases(
    split: str | None = None, source: str | None = None, data_dir: str | Path | None = None
) -> list[tuple[RealSemCase, SemImage]]:
    if split is not None and split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    _, cases = load_manifest(data_dir)
    keep = [c for c in cases if split in (None, c.split) and source in (None, c.source)]
    return [(c, load_case(c, data_dir)) for c in keep]
