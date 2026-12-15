"""Real electron micrographs of particles, with independent size references.

`data/sem_manifest.json` (committed) lists every case: where the image comes
from, its checksum, the pixel size from the file's own metadata, the nominal
length of the drawn scale bar if the image has one, and the reference size
statistics with what they measure. The images are fetched into `data/raw/sem/`
by `scripts/fetch_sem_data.py` and are not committed. See `data/README_sem.md`.

The .h5 images of the nPSize source need h5py.

    from groundedlab.sem.datasets import load_real_cases
    for case, image in load_real_cases():      # RealSemCase, SemImage
        ...

The reference is never the same quantity as the solver's output (equivalent
circular diameter of whole particles in one field); `Reference.quantity` and
`Reference.comparable_to_ecd` say how far apart they are.
"""

from __future__ import annotations

import ast
import json
import math
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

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
    min_feret_d50_nm: float = 0.0  # authors' own per-particle measurements, where given
    max_feret_d50_nm: float = 0.0
    polygon_ecd_d50_nm: float = 0.0  # nPSize: d50 from the bare polygon area, before the Pick's-theorem pixel count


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


def read_h5_image(path: Path) -> np.ndarray:
    """The one 2-D dataset of an nPSize .h5 file (needs h5py)."""
    import h5py

    with h5py.File(path, "r") as f:
        arrays = [f[k] for k in f.keys() if isinstance(f[k], h5py.Dataset) and f[k].ndim == 2]
        if len(arrays) != 1:
            raise ValueError(f"{path}: expected one 2-D dataset, found {len(arrays)}")
        return np.asarray(arrays[0][()])


def load_case(case: RealSemCase, data_dir: str | Path | None = None) -> SemImage:
    """The micrograph as the instrument saved it, with the manifest's metadata."""
    root = Path(data_dir) if data_dir else default_data_dir()
    path = root / "raw" / case.file
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run scripts/fetch_sem_data.py")
    if path.suffix == ".h5":
        return SemImage(read_h5_image(path), case.pixel_size_nm, case.scale_bar_nm, name=case.id)
    image = load_micrograph(path, case.pixel_size_nm, case.scale_bar_nm)
    return SemImage(image.pixels, image.pixel_size_nm, image.scale_bar_nm, image.info_strip_rows, name=case.id)


def _literal(value):
    return ast.literal_eval(value) if isinstance(value, str) else value


def annotated_particles(annotations: dict, image_name: str) -> list[dict]:
    """Per-particle reference for one image of the nPSize annotation file.

    The contour vertices are integer pixel centres of the region's outermost
    pixels (their grey level is about half way between substrate and
    particle). A polygon through pixel centres encloses less than the region:
    by Pick's theorem the region holds A + B/2 + 1 pixels, A the polygon area
    and B the lattice points on its boundary. Each entry:

      ecd_nm          equivalent circular diameter of that pixel count, the
                      quantity segment_particles measures
      polygon_ecd_nm  the same from the bare polygon area (about 1 px less)
      min_feret_nm, max_feret_nm   the authors' own measurements
      contour         (rows, cols) in pixels
    """
    for lab in annotations.values():
        for key, scope in lab.items():
            if not key.startswith("microscope_"):
                continue
            for im in scope["data"].values():
                if im["name"] != image_name:
                    continue
                out = []
                for pk, p in im["particles"].items():
                    if pk == "total":
                        continue
                    a, m = _literal(p["annotation"]), _literal(p["measurements"])
                    if a.get("unit") != "pixel":
                        raise ValueError(f"{image_name}: contour unit {a.get('unit')!r}")
                    x, y = np.asarray(a["x"], float), np.asarray(a["y"], float)
                    area_px = 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))
                    step = np.abs(np.diff(np.concatenate((x, x[:1])))), np.abs(np.diff(np.concatenate((y, y[:1]))))
                    lattice = int(sum(math.gcd(int(a), int(b)) for a, b in zip(*step)))
                    pixels = area_px + lattice / 2.0 + 1.0
                    to_nm = lambda a: 2.0 * float(np.sqrt(a / np.pi)) * float(im["pixel_size"])  # noqa: E731
                    out.append({
                        "ecd_nm": to_nm(pixels),
                        "polygon_ecd_nm": to_nm(area_px),
                        "min_feret_nm": float(m["minimum_feret_diameter"]["value"]),
                        "max_feret_nm": float(m["maximum_feret_diameter"]["value"]),
                        "contour": (y, x),
                    })  # fmt: skip
                return out
    raise KeyError(f"{image_name} is not in the annotation file")


def load_annotations(data_dir: str | Path | None = None, rel: str = "sem/npsize/annotations.zip") -> dict:
    """The nPSize annotation file, read from its zip without unpacking it to disk."""
    root = Path(data_dir) if data_dir else default_data_dir()
    with zipfile.ZipFile(root / "raw" / rel) as zf:
        return json.loads(zf.read("annotations.json"))


def load_real_cases(
    split: str | None = None, source: str | None = None, data_dir: str | Path | None = None
) -> list[tuple[RealSemCase, SemImage]]:
    if split is not None and split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    _, cases = load_manifest(data_dir)
    keep = [c for c in cases if split in (None, c.split) and source in (None, c.source)]
    return [(c, load_case(c, data_dir)) for c in keep]
