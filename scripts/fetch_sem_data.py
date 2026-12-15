#!/usr/bin/env python3
"""Fetch the real micrographs listed in data/sem_manifest.json into data/raw/sem/.

Standard library only (plus a `7z` executable for the one .7z archive).
Requests are sequential with a pause between them (zenodo.org asks for
Crawl-delay: 10) and carry a generic User-Agent. Files already present with
the right checksum are not downloaded again.

Three kinds of manifest entry:

  url                          the whole file
  url + zip_offset             one stored (uncompressed) member of a remote
                               zip, read with an HTTP Range request so that
                               an 8 GB archive costs a few MB per image;
                               members that lie next to each other in the
                               archive share one request
  archive + member             a member of a .7z fetched by an earlier entry

    python scripts/fetch_sem_data.py            # about 25 requests, 5 minutes, 95 MB
    python scripts/fetch_sem_data.py --check    # verify what is on disk, no network

Downloaded files are data: nothing in data/raw/ is ever executed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER_AGENT = "groundedlab-fetch/0.1 (research data download script)"
PAUSE_S = 11.0  # zenodo.org/robots.txt: Crawl-delay: 10
MERGE_GAP = 65536  # members closer than this in the archive are fetched together
LOCAL_SLACK = 1024  # room for the local file header in front of a member

_last_request = [0.0]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def http_get(url: str, byte_range: tuple[int, int] | None = None) -> bytes:
    wait = _last_request[0] + PAUSE_S - time.monotonic()
    if _last_request[0] and wait > 0:
        time.sleep(wait)
    headers = {"User-Agent": USER_AGENT}
    if byte_range:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            if byte_range and resp.status != 206:
                raise urllib.error.URLError(f"server ignored the Range header (status {resp.status})")
            return resp.read()
    finally:
        _last_request[0] = time.monotonic()


def write(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)


def stored_member(blob: bytes, at: int, entry: dict) -> bytes:
    """Cut one stored zip member out of `blob`, whose local header starts at `at`."""
    if blob[at : at + 4] != b"PK\x03\x04":
        raise ValueError("no zip local header at the recorded offset; the archive has changed")
    method, name_len, extra_len = struct.unpack("<H", blob[at + 8 : at + 10])[0], *struct.unpack("<HH", blob[at + 26 : at + 30])
    if method != 0:
        raise ValueError("zip member is compressed; only stored members are supported")
    name = blob[at + 30 : at + 30 + name_len].decode("utf-8", "replace")
    if name != entry["zip_member"]:
        raise ValueError(f"offset holds {name!r}, not {entry['zip_member']!r}")
    start = at + 30 + name_len + extra_len
    data = blob[start : start + entry["bytes"]]
    if len(data) != entry["bytes"]:
        raise ValueError("short read")
    return data


def fetch_ranges(url: str, entries: list[dict], raw: Path) -> list[str]:
    """Fetch stored zip members, merging neighbours into one request."""
    failed = []
    entries = sorted(entries, key=lambda e: e["zip_offset"])
    groups: list[list[dict]] = []
    for e in entries:
        end_prev = groups[-1][-1]["zip_offset"] + groups[-1][-1]["bytes"] + LOCAL_SLACK if groups else None
        if groups and e["zip_offset"] - end_prev <= MERGE_GAP:
            groups[-1].append(e)
        else:
            groups.append([e])
    for group in groups:
        first = group[0]["zip_offset"]
        last = group[-1]["zip_offset"] + group[-1]["bytes"] + LOCAL_SLACK
        try:
            blob = http_get(url, (first, last))
            for e in group:
                write(raw / e["path"], stored_member(blob, e["zip_offset"] - first, e))
        except (urllib.error.URLError, TimeoutError, ValueError) as err:
            print(f"FAILED   {group[0]['path']} (+{len(group) - 1} more): {err}")
            failed += [e["path"] for e in group]
    return failed


def extract_7z(archive: Path, member: str, dest: Path) -> str | None:
    exe = next((shutil.which(x) for x in ("7z", "7za", "7zr") if shutil.which(x)), None)
    if exe is None:
        return "needs a 7z executable (p7zip) to unpack " + archive.name
    done = subprocess.run([exe, "e", "-so", str(archive), member], capture_output=True, check=False)
    if done.returncode != 0 or not done.stdout:
        return f"7z could not extract {member}"
    write(dest, done.stdout)
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--check", action="store_true", help="verify files on disk; no network")
    args = ap.parse_args()

    sources = json.loads((args.data_dir / "sem_manifest.json").read_text(encoding="utf-8"))["sources"]
    raw = args.data_dir / "raw"
    failures = 0
    for source in sources.values():
        files = source["files"]
        ok = lambda e: (raw / e["path"]).exists() and sha256(raw / e["path"]) == e["sha256"]  # noqa: E731
        if not args.check:
            for e in files:  # whole files first: archives must exist before their members
                if "url" in e and "zip_offset" not in e and not ok(e):
                    try:
                        write(raw / e["path"], http_get(e["url"]))
                    except (urllib.error.URLError, TimeoutError) as err:
                        print(f"FAILED   {e['path']}: {err}  (source: {source['landing_url']})")
            by_url: dict[str, list[dict]] = {}
            for e in files:
                if "zip_offset" in e and not ok(e):
                    by_url.setdefault(e["url"], []).append(e)
            for url, entries in by_url.items():
                fetch_ranges(url, entries, raw)
            for e in files:
                if "archive" in e and not ok(e) and (raw / e["archive"]).exists():
                    problem = extract_7z(raw / e["archive"], e["member"], raw / e["path"])
                    if problem:
                        print(f"FAILED   {e['path']}: {problem}")
        for e in files:
            dest = raw / e["path"]
            if not dest.exists():
                print(f"MISSING  {e['path']}")
                failures += 1
            elif sha256(dest) != e["sha256"]:
                print(f"MISMATCH {e['path']}: sha256 differs")
                failures += 1
            else:
                print(f"ok       {e['path']}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
