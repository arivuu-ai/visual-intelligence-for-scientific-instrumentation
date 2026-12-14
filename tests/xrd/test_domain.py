"""The XRD domain as the core sees it."""

import subprocess
import sys
from pathlib import Path

from groundedlab.core.domain import get_domain
from groundedlab.xrd.domain import XRD

SRC = str(Path(__file__).resolve().parents[2] / "src")


def test_registry_returns_the_xrd_domain():
    assert get_domain("xrd") is XRD
    assert XRD.committed == {"indexed"} and set(XRD.statuses) == {"indexed", "ambiguous", "abstain"}
    assert [t.name for t in XRD.tools] == ["find_peaks", "index_cubic"]
    assert XRD.unit("index.candidates.0.a") == " Å" and XRD.unit("peaks.peaks.0.two_theta") == "°"
    assert XRD.unit("peaks.peaks.count") == ""


def test_registry_imports_the_domain_on_first_use():
    code = (
        "import sys\n"
        "from groundedlab import get_domain\n"
        "assert 'groundedlab.xrd' not in sys.modules\n"
        "assert get_domain('xrd').name == 'xrd'\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, env={"PYTHONPATH": SRC, "PATH": ""})
