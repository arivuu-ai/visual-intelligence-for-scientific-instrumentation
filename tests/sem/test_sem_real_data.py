"""Real-micrograph manifest, reference derivation and fetcher safety.

The last test runs the solvers on the fetched images and is skipped until
`scripts/fetch_sem_data.py` has been run."""

from __future__ import annotations

import importlib.util
import json
import struct
import zlib
from pathlib import Path

import numpy as np
import pytest

from groundedlab.sem.datasets import annotated_particles, default_data_dir, load_manifest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("fetch_sem_data", ROOT / "scripts" / "fetch_sem_data.py")
fetch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fetch)

_RAW = default_data_dir() / "raw" / "sem"
_HAVE_RAW = (_RAW / "npsize" / "annotations.zip").exists() and any((_RAW / "npsize" / "lne").glob("*.h5"))


def test_manifest_is_complete_and_split_by_the_fixed_rule():
    sources, cases = load_manifest()
    files = {f["path"] for s in sources.values() for f in s["files"]}
    assert 25 <= len(cases) <= 31 and all(c.file in files for c in cases)
    for src in sources:
        ids = sorted(c.id for c in cases if c.source == src)
        held = {c.id for c in cases if c.source == src and c.split == "held_out"}
        assert held == {i for k, i in enumerate(ids) if k % 3 == 2}
    for c in cases:
        r = c.reference
        assert c.technique == "SEM" and c.pixel_size_nm > 0 and r.n >= 15
        assert 0 < r.d10_nm <= r.d50_nm <= r.d90_nm
        assert r.comparable_to_ecd == (c.source == "npsize_lne")


def _square_contour(n):
    """Outline through the centres of the boundary pixels of an n x n square."""
    side = list(range(n))
    rows = [0] * n + side[1:] + [n - 1] * (n - 1) + side[::-1][1:-1]
    cols = side + [n - 1] * (n - 1) + side[::-1][1:] + [0] * (n - 2)
    return rows, cols


def test_reference_counts_the_outlined_pixels():
    rows, cols = _square_contour(10)
    ann = {"lab": {"name": "X", "microscope_0": {"type": "SEM", "data": {"image_0": {
        "name": "a.h5", "pixel_size": 2.0, "particles": {"total": 1, "particle_0": {
            "annotation": str({"unit": "pixel", "x": [float(c) for c in cols], "y": [float(r) for r in rows]}),
            "measurements": str({"minimum_feret_diameter": {"value": 18.0}, "maximum_feret_diameter": {"value": 25.0}}),
        }}}}}}}  # fmt: skip
    (p,) = annotated_particles(ann, "a.h5")
    assert p["ecd_nm"] == pytest.approx(2.0 * 2.0 * np.sqrt(100 / np.pi))  # all 100 pixels
    assert p["polygon_ecd_nm"] == pytest.approx(2.0 * 2.0 * np.sqrt(81 / np.pi))  # 9 x 9 polygon
    assert (p["min_feret_nm"], p["max_feret_nm"]) == (18.0, 25.0)


def test_fetcher_keeps_paths_inside_data_raw_sem(tmp_path):
    assert fetch.inside(tmp_path, "sem/a/b.h5") == (tmp_path / "sem/a/b.h5").resolve()
    for bad in ("../x", "sem/../../x", "/etc/passwd", "other/x"):
        with pytest.raises(ValueError):
            fetch.inside(tmp_path, bad)


def test_fetcher_refuses_unsafe_archive_members(tmp_path):
    for bad in ("-oevil", "*.tif", "a/../b.tif", "a b.tif"):
        assert "refusing" in fetch.extract_7z(tmp_path / "x.7z", bad, tmp_path / "sem" / "y")


def _local_entry(name: bytes, data: bytes, method: int) -> bytes:
    packed = data if method == 0 else zlib.compress(data)[2:-4]
    head = struct.pack("<4sHHHHHIIIHH", b"PK\x03\x04", 20, 0, method, 0, 0, zlib.crc32(data), len(packed),
                       len(data), len(name), 0)  # fmt: skip
    return head + name + packed, len(packed)


@pytest.mark.parametrize("method", [0, 8])
def test_zip_member_is_cut_out_and_checked(method):
    data = bytes(range(256)) * 40
    blob, packed = _local_entry(b"m.h5", data, method)
    entry = {"zip_member": "m.h5", "zip_compressed_bytes": packed, "bytes": len(data), "zip_crc32": zlib.crc32(data)}
    assert fetch.zip_member(b"xx" + blob, 2, entry) == data
    with pytest.raises(ValueError):
        fetch.zip_member(b"xx" + blob, 2, entry | {"zip_crc32": 1})
    with pytest.raises(ValueError):
        fetch.zip_member(b"xx" + blob, 2, entry | {"zip_member": "other.h5"})


@pytest.mark.skipif(not _HAVE_RAW, reason="real data not fetched (scripts/fetch_sem_data.py)")
def test_real_micrographs_are_never_confidently_wrong():
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    from eval_sem_real import run_case

    _, cases = load_manifest()
    picked = [c for c in cases if c.id in ("npsize14_03", "npsize10_02", "titania_2000943")]
    rows = {r["id"]: r for r in map(run_case, picked)}
    assert all(r["verdict"] != "conf-wrong" for r in rows.values())
    assert rows["npsize14_03"]["cal_verdict"] == "consistent"
    assert rows["npsize14_03"]["status"] == "measured" and rows["npsize14_03"]["verdict"] == "right"
    assert rows["titania_2000943"]["status"] == "abstain"
    json.dumps(rows, default=float)  # plain values
