"""The core must stay instrument-agnostic: no domain imports, no domain vocabulary."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

CORE = Path(__file__).resolve().parents[2] / "src" / "groundedlab" / "core"

FORBIDDEN = [
    "two_theta", "2θ", "theta", "lattice", "hkl", "miller", "cubic", "bragg", "Å", "angstrom",
    "Kα", "IndexResult", "PeakList", "find_peaks", "index_cubic", "diffraction", "xrd", "x-ray",
    "crystal", "wavelength", "reflection", "peak",
]  # fmt: skip

# (file name, forbidden term, text the line must contain): reason. Empty on purpose;
# add an entry only with a reason a reviewer would accept.
WHITELIST: dict[tuple[str, str, str], str] = {}


def test_core_contains_no_diffraction_vocabulary():
    hits = []
    for path in sorted(CORE.glob("*.py")):
        for number, line in enumerate(path.read_text().splitlines(), 1):
            for term in FORBIDDEN:
                if term.lower() not in line.lower():
                    continue
                if any(f == path.name and t == term and text in line for f, t, text in WHITELIST):
                    continue
                hits.append(f"{path.name}:{number}: {term!r} in {line.strip()!r}")
    assert not hits, "\n".join(hits)


def test_the_vocabulary_check_would_catch_a_leak():
    assert any(term.lower() in "from ..xrd.types import PeakList".lower() for term in FORBIDDEN)
    assert len(list(CORE.glob("*.py"))) >= 6


def test_core_imports_no_domain_package():
    for path in CORE.glob("*.py"):
        for line in path.read_text().splitlines():
            m = re.match(r"\s*(?:from|import)\s+(\S+)", line)
            if m and ("groundedlab" in m.group(1) or m.group(1).startswith("..")):
                pytest.fail(f"{path.name}: core must import only from core: {line.strip()}")
    # And at run time: importing every core module loads no sibling package.
    pytest.importorskip("anthropic")
    code = (
        "import sys\n"
        "from groundedlab.core import bench, contract, domain, records, traceability, vlm\n"
        "extra = [m for m in sys.modules if m.startswith('groundedlab.')"
        " and not m.startswith('groundedlab.core')]\n"
        "assert not extra, extra\n"
    )
    src = str(CORE.parents[1])
    subprocess.run([sys.executable, "-c", code], check=True, env={"PYTHONPATH": src, "PATH": ""})
