#!/usr/bin/env python3
"""Fetch the real micrographs listed in data/sem_manifest.json into data/raw/sem/.

Standard library only (plus a `7z` executable for the one .7z archive).
Requests are sequential with an 11 s pause between them (zenodo.org asks for
Crawl-delay: 10), carry a generic User-Agent, and are retried once on a
gateway error. Files already present with the right checksum are skipped.

Three kinds of manifest entry:

  url                          the whole file
  url + zip_offset             one member of a remote zip (stored or deflated),
                               read with an HTTP Range request so that a 70 MB
                               archive costs only the members used; members
                               next to each other share one request, and each
                               is checked against the zip's CRC-32
  archive + member             a member of a .7z fetched by an earlier entry

    python scripts/fetch_sem_data.py            # 8 requests, about 2 minutes, 50 MB
    python scripts/fetch_sem_data.py --check    # verify what is on disk, no network

Downloaded files are data: nothing in data/raw/ is ever executed, every path
from the manifest must stay inside data/raw/sem/, and every file is checked
against the manifest's sha256 before it is used or unpacked.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER_AGENT = "groundedlab-fetch/0.1 (research data download script)"
PAUSE_S = 11.0  # zenodo.org/robots.txt: Crawl-delay: 10
MERGE_GAP = 65536  # members closer than this in the archive are fetched together
LOCAL_SLACK = 1024  # room for the local file header in front of a member
SAFE_MEMBER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]*")  # no wildcards, no leading switch character

_last_request = [0.0]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inside(raw: Path, rel: str) -> Path:
    """`raw / rel`, refusing anything that would land outside data/raw/sem/."""
    base = (raw / "sem").resolve()
    dest = (raw / rel).resolve()
    if not dest.is_relative_to(base):
        raise ValueError(f"manifest path {rel!r} leaves data/raw/sem/")
    return dest


def http_get(url: str, byte_range: tuple[int, int] | None = None, retries: int = 1) -> bytes:
    headers = {"User-Agent": USER_AGENT}
    if byte_range:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    for attempt in range(retries + 1):
        wait = _last_request[0] + PAUSE_S - time.monotonic()
        if _last_request[0] and wait > 0:
            time.sleep(wait)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=300) as resp:
                if byte_range and resp.status != 206:
                    raise urllib.error.URLError(f"server ignored the Range header (status {resp.status})")
                return resp.read()
        except urllib.error.HTTPError as err:
            if err.code not in (502, 503, 504) or attempt == retries:
                raise
        finally:
            _last_request[0] = time.monotonic()
    raise AssertionError("unreachable")


def write(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)


def zip_member(blob: bytes, at: int, entry: dict) -> bytes:
    """Cut one zip member out of `blob`, whose local header starts at `at`,
    inflate it if needed and check its CRC-32 against the manifest."""
    if blob[at : at + 4] != b"PK\x03\x04":
        raise ValueError("no zip local header at the recorded offset; the archive has changed")
    (method,) = struct.unpack("<H", blob[at + 8 : at + 10])
    name_len, extra_len = struct.unpack("<HH", blob[at + 26 : at + 30])
    name = blob[at + 30 : at + 30 + name_len].decode("utf-8", "replace")
    if name != entry["zip_member"]:
        raise ValueError(f"offset holds {name!r}, not {entry['zip_member']!r}")
    start = at + 30 + name_len + extra_len
    packed = blob[start : start + entry["zip_compressed_bytes"]]
    if len(packed) != entry["zip_compressed_bytes"]:
        raise ValueError("short read")
    if method == 0:
        data = packed
    elif method == 8:
        inflater = zlib.decompressobj(-15)
        data = inflater.decompress(packed, entry["bytes"] + 1)  # never inflate past the declared size
        if inflater.unconsumed_tail or len(data) != entry["bytes"]:
            raise ValueError("member does not inflate to the declared size")
    else:
        raise ValueError(f"zip compression method {method} is not supported")
    if zlib.crc32(data) != entry["zip_crc32"]:
        raise ValueError("CRC-32 differs from the zip directory")
    return data


def fetch_ranges(url: str, entries: list[dict], raw: Path) -> None:
    """Fetch zip members, merging neighbours into one request."""
    entries = sorted(entries, key=lambda e: e["zip_offset"])
    groups: list[list[dict]] = []
    for e in entries:
        if groups:
            prev = groups[-1][-1]
            if e["zip_offset"] - (prev["zip_offset"] + prev["zip_compressed_bytes"] + LOCAL_SLACK) <= MERGE_GAP:
                groups[-1].append(e)
                continue
        groups.append([e])
    for group in groups:
        first = group[0]["zip_offset"]
        last = group[-1]["zip_offset"] + group[-1]["zip_compressed_bytes"] + LOCAL_SLACK
        try:
            blob = http_get(url, (first, last))
            for e in group:
                write(inside(raw, e["path"]), zip_member(blob, e["zip_offset"] - first, e))
        except (urllib.error.URLError, TimeoutError, ValueError) as err:
            print(f"FAILED   {group[0]['path']} (+{len(group) - 1} more): {err}")


def extract_7z(archive: Path, member: str, dest: Path) -> str | None:
    if not SAFE_MEMBER.fullmatch(member) or ".." in member.split("/"):
        return f"refusing archive member name {member!r}"
    exe = next((shutil.which(x) for x in ("7z", "7za", "7zr") if shutil.which(x)), None)
    if exe is None:
        return "needs a 7z executable (p7zip) to unpack " + archive.name
    # list form (no shell); "--" ends switch parsing, so the names are never options
    done = subprocess.run([exe, "e", "-so", "--", str(archive), member], capture_output=True, check=False)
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
        for e in files:
            inside(raw, e["path"])  # refuse a bad manifest before any request
            if "archive" in e:
                inside(raw, e["archive"])

        def ok(e: dict) -> bool:
            path = raw / e["path"]
            return path.exists() and sha256(path) == e["sha256"]

        if not args.check:
            for e in files:  # whole files first: archives must exist before their members
                if "url" in e and "zip_offset" not in e and not ok(e):
                    try:
                        write(inside(raw, e["path"]), http_get(e["url"]))
                    except (urllib.error.URLError, TimeoutError) as err:
                        print(f"FAILED   {e['path']}: {err}  (source: {source['landing_url']})")
            by_url: dict[str, list[dict]] = {}
            for e in files:
                if "zip_offset" in e and not ok(e):
                    by_url.setdefault(e["url"], []).append(e)
            for url, entries in by_url.items():
                fetch_ranges(url, entries, raw)
            archives = {e["path"]: e for e in files}
            for e in files:
                if "archive" not in e or ok(e):
                    continue
                parent = archives.get(e["archive"])
                if parent is None or not ok(parent):
                    print(f"FAILED   {e['path']}: archive {e['archive']} is missing or fails its checksum")
                    continue
                problem = extract_7z(inside(raw, e["archive"]), e["member"], inside(raw, e["path"]))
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
