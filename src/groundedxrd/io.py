"""Load raw patterns and reference cells. Raw data only: never a rendered plot.

Formats:

- `load_xy`: two-column text (2-theta, intensity).
- `load_wide_csv`: one 2-theta column and one intensity column per phase, the
  layout of the USGS RockJock library (verified against the real file).
- `load_rruff`: RRUFF powder files, `##KEY=value` headers around two-column
  data. Written from the documented layout; rruff.net blocked automated
  access when this was written, so it is NOT verified against a real file.
- `read_cif_cell`: cell, space group and names from a CIF (verified against
  real Crystallography Open Database entries).
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .types import CU_KA1, Pattern

CU_KA2 = 1.544426  # angstrom
# Intensity-weighted Ka1/Ka2 mean: the right wavelength for an unresolved doublet.
CU_KA_MEAN = 1.541874

_ESD = re.compile(r"\(\d+\)")


def _number(text: str) -> float:
    """Parse '5.6402(2)' or ' 90. ' as a float, dropping the esd in brackets."""
    return float(_ESD.sub("", text).strip().rstrip("."))


def _to_pattern(tt: list[float], y: list[float], wavelength: float, name: str, src: object) -> Pattern:
    if not tt:
        raise ValueError(f"no numeric rows in {src}")
    arr = np.asarray(sorted(zip(tt, y)), dtype=float)
    keep = np.concatenate(([True], np.diff(arr[:, 0]) > 0))  # drop repeated angles
    return Pattern(arr[keep, 0], arr[keep, 1], wavelength=wavelength, name=name)


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig", errors="replace")


def load_xy(path: str | Path, wavelength: float = CU_KA1) -> Pattern:
    """Two-column text (2-theta, intensity). '#' comments and commas tolerated."""
    path = Path(path)
    tt, y = [], []
    for line in _read_text(path).splitlines():
        line = line.split("#", 1)[0].replace(",", " ").replace(";", " ").strip()
        if not line:
            continue
        parts = line.split()
        try:
            a, b = float(parts[0]), float(parts[1])
        except (ValueError, IndexError):
            continue  # header or trailer text
        tt.append(a)
        y.append(b)
    return _to_pattern(tt, y, wavelength, path.stem, path)


def wide_csv_columns(path: str | Path) -> list[str]:
    """Phase names in a wide CSV: every header cell after the 2-theta column."""
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
        return [c.strip() for c in next(csv.reader(f))[1:]]


def load_wide_csv(
    path: str | Path, column: str, wavelength: float = CU_KA_MEAN, name: str | None = None
) -> Pattern:
    """One phase from a CSV with a 2-theta column followed by one column per phase.

    Rows where this column is empty or non-numeric are skipped, so ragged files
    and phases measured over a shorter range load cleanly.
    """
    path = Path(path)
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
        reader = csv.reader(f)
        header = [c.strip() for c in next(reader)]
        if column not in header[1:]:
            raise KeyError(f"no column {column!r} in {path.name}")
        j = header.index(column, 1)
        tt, y = [], []
        for row in reader:
            try:
                a, b = float(row[0]), float(row[j])
            except (ValueError, IndexError):
                continue
            tt.append(a)
            y.append(b)
    return _to_pattern(tt, y, wavelength, name or column, f"{path}:{column}")


# --- RRUFF -------------------------------------------------------------------

_RRUFF_HEADER = re.compile(r"^##\s*([^=]+?)\s*=\s*(.*)$")
_CELL_FIELD = re.compile(
    r"(a|b|c|alpha|beta|gamma|volume)\s*[:=]\s*([-+]?\d+(?:\.\d*)?(?:\(\d+\))?)", re.IGNORECASE
)
_CRYSTAL_SYSTEM = re.compile(r"crystal\s+system\s*[:=]\s*([A-Za-z]+)", re.IGNORECASE)


def parse_rruff_cell(text: str) -> dict[str, float | str]:
    """'a: 5.6402(2) b: ... alpha: 90 ... crystal system: cubic' -> dict."""
    out: dict[str, float | str] = {}
    for key, value in _CELL_FIELD.findall(text):
        out.setdefault(key.lower(), _number(value))
    m = _CRYSTAL_SYSTEM.search(text)
    if m:
        out["crystal_system"] = m.group(1).lower()
    return out


def load_rruff(path: str | Path, default_wavelength: float = CU_KA1) -> tuple[Pattern, dict]:
    """RRUFF powder file -> (pattern, metadata).

    Metadata keys are the header names lower-cased ('names', 'rruffid',
    'cell parameters', ...), plus 'cell' (parsed, if present) and
    'wavelength_assumed' (True when the file has no usable ##WAVELENGTH=).
    """
    path = Path(path)
    meta: dict = {}
    tt, y = [], []
    for line in _read_text(path).splitlines():
        line = line.strip()
        m = _RRUFF_HEADER.match(line)
        if m:
            key = m.group(1).lower()
            if key == "end":
                break
            meta.setdefault(key, m.group(2).strip())
            continue
        parts = line.replace(",", " ").split()
        try:
            a, b = float(parts[0]), float(parts[1])
        except (ValueError, IndexError):
            continue
        tt.append(a)
        y.append(b)
    try:
        wavelength = _number(meta["wavelength"])
        if not 0.1 < wavelength < 5.0:
            raise ValueError
        meta["wavelength_assumed"] = False
    except (KeyError, ValueError):
        wavelength, meta["wavelength_assumed"] = default_wavelength, True
    if "cell parameters" in meta:
        meta["cell"] = parse_rruff_cell(meta["cell parameters"])
    name = meta.get("rruffid") or meta.get("names") or path.stem
    return _to_pattern(tt, y, wavelength, name, path), meta


# --- CIF -----------------------------------------------------------------------


@dataclass(frozen=True)
class CifCell:
    a: float
    b: float
    c: float
    alpha: float
    beta: float
    gamma: float
    space_group: str  # Hermann-Mauguin, as written in the file
    sg_number: int | None
    mineral: str
    formula: str

    @property
    def is_cubic_metric(self) -> bool:
        same = abs(self.a - self.b) < 1e-6 and abs(self.a - self.c) < 1e-6
        return same and all(abs(x - 90.0) < 1e-6 for x in (self.alpha, self.beta, self.gamma))


_CIF_ITEM = re.compile(r"^(_\S+)\s+(.*\S)\s*$")


def read_cif_cell(path: str | Path) -> CifCell:
    """Cell, space group and names from the first data block of a CIF.

    Reads single-line `_tag value` items only, which is where these live in
    every COD file seen so far; loops and multi-line text are skipped.
    """
    items: dict[str, str] = {}
    blocks = 0
    in_text = False
    for line in _read_text(Path(path)).splitlines():
        if line.startswith(";"):
            in_text = not in_text
            continue
        if in_text:
            continue
        if line.lower().startswith("data_"):
            blocks += 1
            if blocks > 1:
                break
            continue
        m = _CIF_ITEM.match(line)
        if m:
            items.setdefault(m.group(1).lower(), m.group(2).strip().strip("'\""))

    def first(*tags: str) -> str:
        return next((items[t] for t in tags if t in items), "")

    try:
        cell = [_number(items[f"_cell_length_{x}"]) for x in "abc"]
        cell += [_number(items[f"_cell_angle_{x}"]) for x in ("alpha", "beta", "gamma")]
    except (KeyError, ValueError) as e:
        raise ValueError(f"no complete unit cell in {path}") from e
    number = first("_space_group_it_number", "_symmetry_int_tables_number")
    return CifCell(
        *cell,
        space_group=first("_space_group_name_h-m_alt", "_symmetry_space_group_name_h-m"),
        sg_number=int(number) if number.isdigit() else None,
        mineral=first("_chemical_name_mineral"),
        formula=first("_chemical_formula_sum"),
    )
