#!/usr/bin/env python3
"""Fetch the real-pattern files listed in data/manifest.json into data/raw/.

Standard library only. Requests are sequential with a pause between them and
carry a generic User-Agent. Files already present with the right checksum are
not downloaded again.

    python scripts/fetch_real_data.py            # patterns and reference CIFs
    python scripts/fetch_real_data.py --no-cod   # patterns only
    python scripts/fetch_real_data.py --check    # verify what is on disk, no network
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from groundedlab.xrd.io import read_cif_cell  # noqa: E402

USER_AGENT = "groundedlab-fetch/0.1 (research data download script)"
PAUSE_S = 6.0  # crystallography.net asks for Crawl-delay: 5


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)


def check_cif(path: Path, entry: dict) -> str | None:
    """A revised COD file is acceptable if it still states the cell we recorded."""
    try:
        cell = read_cif_cell(path)
    except ValueError as e:
        return str(e)
    if abs(cell.a - entry["a"]) > 1e-6 or not cell.is_cubic_metric:
        return f"cell a = {cell.a} differs from manifest {entry['a']}"
    if cell.sg_number != entry["sg_number"]:
        return f"space group {cell.sg_number} differs from manifest {entry['sg_number']}"
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--no-cod", action="store_true", help="skip the reference CIFs")
    ap.add_argument("--check", action="store_true", help="verify files on disk; no network")
    args = ap.parse_args()

    sources = json.loads((args.data_dir / "manifest.json").read_text(encoding="utf-8"))["sources"]
    raw = args.data_dir / "raw"
    failures, requests = 0, 0
    for key, source in sources.items():
        if key == "cod" and args.no_cod:
            continue
        for entry in source["files"]:
            dest = raw / entry["path"]
            if not (dest.exists() and sha256(dest) == entry["sha256"]):
                if args.check and not dest.exists():
                    print(f"MISSING  {entry['path']}")
                    failures += 1
                    continue
                if not args.check:
                    if requests:
                        time.sleep(PAUSE_S)
                    requests += 1
                    try:
                        download(entry["url"], dest)
                    except (urllib.error.URLError, TimeoutError) as e:
                        print(f"FAILED   {entry['path']}: {e}  (source: {source['landing_url']})")
                        failures += 1
                        continue
            if sha256(dest) == entry["sha256"]:
                print(f"ok       {entry['path']}")
            elif "a" in entry and (problem := check_cif(dest, entry)) is None:
                # COD revises files in place; the recorded cell is what matters.
                print(f"revised  {entry['path']}: checksum changed, cell unchanged")
            else:
                print(f"MISMATCH {entry['path']}: " + (problem if "a" in entry else "sha256 differs"))
                failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
