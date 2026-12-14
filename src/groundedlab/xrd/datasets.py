"""Real measured powder patterns of cubic phases, with reference cells.

`data/manifest.json` (committed) lists every case: where the pattern comes
from, its checksum, and the reference lattice parameter with its origin. The
pattern files themselves are fetched into `data/raw/` by
`scripts/fetch_real_data.py` and are not committed. See `data/README.md`.

    from groundedlab.xrd.datasets import load_real_cases
    cases = load_real_cases()          # list[tuple[Pattern, Truth]]
"""

from __future__ import annotations

import itertools
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

from .io import load_rruff, load_wide_csv, load_xy
from .solvers.bragg import two_theta_from_d
from .synth import Truth
from .types import Pattern

DATA_ENV = "GROUNDEDXRD_DATA"
QUALITIES = ("reference", "nominal")


def default_data_dir() -> Path:
    """`$GROUNDEDXRD_DATA`, else `data/` at the root of a source checkout."""
    env = os.environ.get(DATA_ENV)
    return Path(env) if env else Path(__file__).resolve().parents[3] / "data"


@dataclass(frozen=True)
class RealCase:
    """One manifest entry. `a_ref` is a literature value, not refined on this specimen."""

    id: str
    mineral: str
    formula: str
    space_group: str
    sg_number: int
    lattice: str  # Bravais letter: "P", "I", "F"
    a_ref: float  # angstrom
    a_ref_origin: str
    a_ref_url: str
    # "reference": the species has a well-defined cell and the pattern agrees with it.
    # "nominal": composition-dependent cell or impure specimen; a_ref is indicative only.
    quality: str
    single_phase: bool
    source: str
    file: str  # relative to data/raw/
    format: str  # "wide_csv" | "xy" | "rruff"
    column: str
    wavelength: float
    radiation: str
    tt_min: float
    tt_max: float
    notes: str = ""


def load_manifest(data_dir: str | Path | None = None) -> tuple[dict, list[RealCase]]:
    """Return (sources, cases) from `manifest.json`."""
    root = Path(data_dir) if data_dir else default_data_dir()
    doc = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    return doc["sources"], [RealCase(**c) for c in doc["cases"]]


# --- reflection conditions -----------------------------------------------------


def _centred(lattice: str, h: int, k: int, l: int) -> bool:
    if lattice == "I":
        return (h + k + l) % 2 == 0
    if lattice == "F":
        return h % 2 == k % 2 == l % 2
    return True


def _zonal_ok(sg: int, h: int, k: int, l: int) -> bool:
    """Glide and screw conditions (International Tables A) for one ordered hkl >= 0."""
    if sg == 205:  # P a -3: 0kl: k = 2n, cyclic
        return not ((h == 0 and k % 2) or (k == 0 and l % 2) or (l == 0 and h % 2))
    if sg == 227:  # F d -3 m: 0kl: k + l = 4n
        return not (0 in (h, k, l) and (h + k + l) % 4)
    if sg == 230:  # I a -3 d: 0kl: k, l = 2n; hhl: 2h + l = 4n
        if 0 in (h, k, l) and (h % 2 or k % 2 or l % 2):
            return False
        for x, y, z in ((h, k, l), (k, l, h), (l, h, k)):
            if x == y and (2 * x + z) % 4:
                return False
        return True
    return True  # 221, 225, 216, 229, ...: centring only


def symmetry_allowed_lines(
    lattice: str, sg_number: int, a: float, wavelength: float, tt_range: tuple[float, float]
) -> tuple[float, ...]:
    """2-theta of every reflection the space group allows inside `tt_range`.

    These are general reflection conditions only. A real pattern shows fewer
    lines: allowed reflections can have negligible structure factor. Peak
    recall against this list is therefore a lower bound on real data.
    """
    n_max = int((2.0 * a / wavelength) ** 2)
    m = math.isqrt(n_max)
    present: set[int] = set()
    for h in range(m + 1):
        for k in range(h + 1):
            for l in range(k + 1):
                n = h * h + k * k + l * l
                if not 0 < n <= n_max or n in present or not _centred(lattice, h, k, l):
                    continue
                if any(_zonal_ok(sg_number, *p) for p in set(itertools.permutations((h, k, l)))):
                    present.add(n)
    lines = []
    for n in sorted(present):
        pos = two_theta_from_d(a / math.sqrt(n), wavelength)
        if pos is not None and tt_range[0] <= pos <= tt_range[1]:
            lines.append(pos)
    return tuple(lines)


# --- loading ---------------------------------------------------------------------


def load_case(case: RealCase, data_dir: str | Path | None = None) -> tuple[Pattern, Truth]:
    root = Path(data_dir) if data_dir else default_data_dir()
    path = root / "raw" / case.file
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing; run `python scripts/fetch_real_data.py` (see data/README.md)"
        )
    if case.format == "wide_csv":
        pattern = load_wide_csv(path, case.column, case.wavelength, name=case.id)
    elif case.format == "xy":
        pattern = load_xy(path, case.wavelength)
    elif case.format == "rruff":
        pattern, _ = load_rruff(path, case.wavelength)
    else:
        raise ValueError(f"{case.id}: unknown format {case.format!r}")
    tt_range = (float(pattern.two_theta[0]), float(pattern.two_theta[-1]))
    lines = symmetry_allowed_lines(
        case.lattice, case.sg_number, case.a_ref, pattern.wavelength, tt_range
    )
    return pattern, Truth(case.lattice, case.a_ref, lines)


def select_cases(cases: list[RealCase], quality: str = "reference") -> list[RealCase]:
    if quality != "all" and quality not in QUALITIES:
        raise ValueError(f"quality must be 'all' or one of {QUALITIES}")
    return [c for c in cases if quality == "all" or c.quality == quality]


def load_real_cases(
    data_dir: str | Path | None = None, quality: str = "reference"
) -> list[tuple[Pattern, Truth]]:
    """Real patterns with ground truth, in manifest order.

    `quality="reference"` (default) keeps only cases whose reference cell can be
    scored at the benchmark's 0.2 % tolerance; `"nominal"` or `"all"` adds
    solid solutions and impure specimens whose true cell is only roughly known.
    """
    _, cases = load_manifest(data_dir)
    return [load_case(c, data_dir) for c in select_cases(cases, quality)]
