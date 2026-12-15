"""Loaders and the real-data manifest. Offline: fixtures are synthetic files
written to mimic the real formats. The last test checks the real downloads
and is skipped until `scripts/fetch_real_data.py` has been run."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from groundedlab.xrd.datasets import (
    default_data_dir,
    load_case,
    load_manifest,
    load_real_cases,
    select_cases,
    symmetry_allowed_lines,
)
from groundedlab.xrd.io import (
    CU_KA_MEAN,
    load_rruff,
    load_wide_csv,
    load_xy,
    parse_rruff_cell,
    read_cif_cell,
    wide_csv_columns,
)
from groundedlab.xrd.solvers import find_peaks, index_cubic
from groundedlab.xrd.types import CU_KA1

FIX = Path(__file__).parent / "fixtures"
LIB = FIX / "realset" / "raw" / "lib" / "library.csv"
REPO_DATA = Path(__file__).resolve().parents[2] / "data"


# --- formats -------------------------------------------------------------------


def test_wide_csv_columns_and_values():
    assert wide_csv_columns(LIB) == ["Rocksalt_F", "Primitive P", "Short.A"]
    p = load_wide_csv(LIB, "Primitive P")
    assert p.name == "Primitive P" and p.wavelength == CU_KA_MEAN
    assert p.two_theta[0] == 5.0 and p.two_theta[-1] == pytest.approx(65.0)
    assert np.all(np.diff(p.two_theta) > 0)
    assert not float(p.intensity[0]).is_integer()  # decimals survive


def test_wide_csv_skips_blank_cells_and_rejects_unknown_column():
    full = load_wide_csv(LIB, "Rocksalt_F")
    short = load_wide_csv(LIB, "Short.A", wavelength=CU_KA1, name="short")
    assert len(short.two_theta) == len(full.two_theta) - 250
    assert short.name == "short" and short.wavelength == CU_KA1
    with pytest.raises(KeyError):
        load_wide_csv(LIB, "TwoTheta")  # the angle column is not a phase
    with pytest.raises(KeyError):
        load_wide_csv(LIB, "Nope")


def test_wide_csv_pattern_indexes():
    result = index_cubic(find_peaks(load_wide_csv(LIB, "Rocksalt_F")))
    assert any(c.lattice == "F" and c.a == pytest.approx(5.6402, rel=1e-3) for c in result.candidates)


def test_rruff_headers_cell_and_wavelength():
    p, meta = load_rruff(FIX / "rruff_like.txt")
    assert p.name == "R000000" and meta["names"] == "Halite"
    assert p.wavelength == pytest.approx(1.541838) and meta["wavelength_assumed"] is False
    assert meta["cell"]["a"] == pytest.approx(5.6402)  # esd in brackets dropped
    assert meta["cell"]["alpha"] == 90.0 and meta["cell"]["volume"] == pytest.approx(179.43)
    assert meta["cell"]["crystal_system"] == "cubic"
    assert p.two_theta[-1] < 61.0  # rows after ##END= are not data
    result = index_cubic(find_peaks(p))
    assert any(c.lattice == "F" and c.a == pytest.approx(5.6402, rel=2e-3) for c in result.candidates)


def test_rruff_without_wavelength_uses_default_and_says_so():
    p, meta = load_rruff(FIX / "rruff_no_wavelength.txt", default_wavelength=1.79)
    assert p.wavelength == 1.79 and meta["wavelength_assumed"] is True
    assert p.name == "Sylvite"
    assert meta["cell"] == {"a": pytest.approx(6.2931), "crystal_system": "cubic"}


def test_parse_rruff_cell_tolerates_layout():
    cell = parse_rruff_cell("a: 11.846 b: 11.846 c:11.846(3) alpha: 90 beta: 90 gamma: 90")
    assert cell["c"] == pytest.approx(11.846) and "crystal_system" not in cell
    assert parse_rruff_cell("not determined") == {}


def test_cif_cell():
    cell = read_cif_cell(FIX / "cod_like.cif")
    assert cell.a == pytest.approx(5.4166)  # not the 99.9 in the text field, not block two
    assert cell.is_cubic_metric
    assert (cell.space_group, cell.sg_number) == ("P a -3", 205)
    assert (cell.mineral, cell.formula) == ("Pyrite", "Fe S2")
    with pytest.raises(ValueError):
        read_cif_cell(FIX / "rruff_like.txt")


def test_xy_tolerates_bom_separators_order_and_repeats(tmp_path):
    rows = [f"{10 + 0.1 * i:.1f};{i}" for i in range(30)]
    text = "﻿2Theta;Counts\n" + "\n".join(reversed(rows)) + "\n10.0;5\n# end\n"
    path = tmp_path / "scan.xy"
    path.write_text(text, encoding="utf-8")
    p = load_xy(path, wavelength=0.7093)
    assert len(p.two_theta) == 30 and p.two_theta[0] == 10.0 and p.wavelength == 0.7093
    assert np.all(np.diff(p.two_theta) > 0)
    (tmp_path / "empty.xy").write_text("no numbers here\n")
    with pytest.raises(ValueError):
        load_xy(tmp_path / "empty.xy")


# --- reflection conditions -------------------------------------------------------


def _n_values(lattice, sg, a=10.0, wl=1.0, n_max=24):
    lines = symmetry_allowed_lines(lattice, sg, a, wl, (0.0, 180.0))
    ns = [round((2 * a * math.sin(math.radians(t / 2)) / wl) ** 2) for t in lines]
    return [n for n in ns if n <= n_max]


def test_reflection_conditions():
    assert _n_values("P", 221, n_max=9) == [1, 2, 3, 4, 5, 6, 8, 9]
    assert _n_values("F", 225) == [3, 4, 8, 11, 12, 16, 19, 20, 24]
    assert _n_values("I", 229, n_max=12) == [2, 4, 6, 8, 10, 12]
    # P a -3 (pyrite): no 100, 110, 310; N = 9 is present as 221, not 300
    assert _n_values("P", 205, n_max=14) == [3, 4, 5, 6, 8, 9, 11, 12, 13, 14]
    # F d -3 m (spinel, magnetite): no 200, 420; N = 36 is present as 442, not 600
    assert _n_values("F", 227, n_max=36) == [3, 8, 11, 12, 16, 19, 24, 27, 32, 35, 36]
    # I a -3 d (garnet): first lines 211, 220, 321, 400, 420, 332, 422, 431
    assert _n_values("I", 230, n_max=26) == [6, 8, 14, 16, 20, 22, 24, 26]


# --- manifest and cases ----------------------------------------------------------


def test_load_real_cases_from_fixture_manifest():
    root = FIX / "realset"
    cases = load_real_cases(root)
    assert [p.name for p, _ in cases] == ["fix_rocksalt", "fix_primitive"]
    pattern, truth = cases[0]
    assert (truth.lattice, truth.a) == ("F", 5.6402)
    assert pattern.two_theta[0] <= min(truth.line_positions)
    assert max(truth.line_positions) <= pattern.two_theta[-1]
    found = np.array([p.two_theta for p in find_peaks(pattern).peaks])
    assert all(np.abs(found - line).min() < 0.05 for line in truth.line_positions)
    _, manifest = load_manifest(root)
    assert [c.id for c in select_cases(manifest, "nominal")] == ["fix_short", "fix_missing"]
    short, short_truth = load_case(manifest[2], root)
    assert short_truth.lattice == "I" and len(short.two_theta) < len(pattern.two_theta)
    with pytest.raises(FileNotFoundError, match="fetch_real_data"):
        load_real_cases(root, quality="all")
    with pytest.raises(ValueError):
        load_real_cases(root, quality="best")


def test_committed_manifest_is_consistent():
    sources, cases = load_manifest(REPO_DATA)
    assert 15 <= len(cases) <= 30
    assert len({c.id for c in cases}) == len(cases)
    assert {c.lattice for c in cases} == {"P", "I", "F"}
    listed = {f["path"]: f for s in sources.values() for f in s["files"]}
    cod_cells = {f["a"] for f in sources["cod"]["files"]}
    for c in cases:
        assert c.space_group[0] == c.lattice
        assert c.quality in ("reference", "nominal")
        assert c.file in listed and len(listed[c.file]["sha256"]) == 64
        assert c.a_ref in cod_cells and c.a_ref_url.startswith("https://www.crystallography.net/")
        assert 0.5 < c.wavelength < 2.5 and c.tt_min < c.tt_max
    assert all(f["url"].startswith("https://") for f in listed.values())


# --- opt-in: the real downloads ----------------------------------------------------

_HAVE_RAW = (REPO_DATA / "raw" / "usgs_rockjock_2021").is_dir()


@pytest.mark.skipif(not _HAVE_RAW, reason="real data not fetched (scripts/fetch_real_data.py)")
def test_real_downloads_match_manifest():
    sources, cases = load_manifest(REPO_DATA)
    for f in sources["usgs_rockjock_2021"]["files"]:
        data = (REPO_DATA / "raw" / f["path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == f["sha256"], f["path"]
    for case in cases:
        pattern, truth = load_case(case, REPO_DATA)
        assert pattern.two_theta[0] == pytest.approx(case.tt_min)
        assert pattern.two_theta[-1] == pytest.approx(case.tt_max)
        assert np.median(np.diff(pattern.two_theta)) == pytest.approx(0.02)
        assert truth.line_positions
        if case.quality == "reference":
            # The strongest measured point lies on a line of the reference cell.
            strongest = pattern.two_theta[np.argmax(pattern.intensity)]
            assert min(abs(strongest - x) for x in truth.line_positions) < 0.15, case.id
    assert json.loads((REPO_DATA / "manifest.json").read_text())["schema"] == 1


# --- opt-in: the pipeline on the real patterns -------------------------------

_DATA = default_data_dir()
_HAVE_PATTERNS = (_DATA / "raw" / "usgs_rockjock_2021").is_dir()


@pytest.mark.skipif(not _HAVE_PATTERNS, reason="real data not fetched (or set GROUNDEDXRD_DATA)")
def test_real_patterns_are_never_indexed_with_a_wrong_cell():
    # Wrong means: not the cell the specimen's own lines give for the true
    # lattice. For `nominal` cases the reference does not describe the specimen
    # (data/README.md), so the commitment is checked against the lines only.
    _, cases = load_manifest(_DATA)
    outcomes = {}
    for case in cases:
        pattern, truth = load_case(case, _DATA)
        result = index_cubic(find_peaks(pattern))
        best = result.best
        right = best is not None and best.lattice == truth.lattice and (
            abs(best.a - truth.a) / truth.a < 2e-3 if case.quality == "reference" else True
        )
        outcomes[case.mineral] = (result.status, right)
        if result.status == "indexed":
            assert right, (case.mineral, best)
    # Iron has one line in the scan: nothing can be indexed from it.
    assert outcomes["Iron"][0] == "abstain"
    reference = [c.mineral for c in cases if c.quality == "reference" and c.mineral != "Iron"]
    assert sum(outcomes[m][1] for m in reference) >= 9
