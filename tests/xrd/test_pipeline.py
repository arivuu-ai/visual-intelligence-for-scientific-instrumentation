from functools import partial

import numpy as np
import pytest

from groundedlab.core import contract
from groundedlab.core.contract import ContractViolation, Plan, Step
from groundedlab.xrd.domain import XRD
from groundedlab.xrd.planners import RuleBasedPlanner
from groundedlab.xrd.solvers import d_from_two_theta, find_peaks, index_cubic, two_theta_from_d
from groundedlab.xrd.synth import make_cubic
from groundedlab.xrd.types import Peak, PeakList

# The contract functions take the domain first; these tests are all about XRD.
check_template, execute, render, run = (
    partial(f, XRD) for f in (contract.check_template, contract.execute, contract.render, contract.run)
)


def test_bragg_round_trip():
    d = d_from_two_theta(44.5, 1.5406)
    assert two_theta_from_d(d, 1.5406) == pytest.approx(44.5)
    assert two_theta_from_d(0.5, 1.5406) is None  # unreachable reflection


@pytest.mark.parametrize("lattice,a", [("P", 4.2), ("I", 3.3), ("F", 4.05), ("F", 5.43)])
def test_finds_lines_and_indexes(lattice, a):
    pattern, truth = make_cubic(lattice, a, np.random.default_rng(1))
    peaks = find_peaks(pattern)
    found = np.array([p.two_theta for p in peaks.peaks])
    assert len(found) == len(truth.line_positions)
    assert np.max(np.abs(found - np.array(truth.line_positions))) < 0.03
    result = index_cubic(peaks)
    assert any(
        c.lattice == lattice and c.a == pytest.approx(a, rel=1e-3) for c in result.candidates
    )


def _peaks_from(positions, wl=1.5406):
    return PeakList(
        tuple(Peak(t, d_from_two_theta(t, wl), 1.0, 0.1, 50.0) for t in positions), 0.01, wl
    )


def test_bcc_vs_simple_cubic_is_flagged_ambiguous():
    # First six lines of a bcc cell also index as simple cubic with a/sqrt(2).
    a, wl = 3.3, 1.5406
    lines = [two_theta_from_d(a / np.sqrt(n), wl) for n in (2, 4, 6, 8, 10, 12)]
    result = index_cubic(_peaks_from(lines, wl))
    assert result.status == "ambiguous"
    assert {c.lattice for c in result.candidates[:2]} == {"P", "I"}


def test_abstains_on_too_few_or_non_cubic_peaks():
    assert index_cubic(_peaks_from([30.0, 40.0])).status == "abstain"
    assert index_cubic(_peaks_from([20.0, 23.7, 31.1, 38.3, 47.9])).status == "abstain"


def test_report_numbers_come_from_solvers():
    pattern, truth = make_cubic("F", 4.05, np.random.default_rng(2))
    report = run(RuleBasedPlanner(), pattern)
    assert "4.05" in report.text
    assert all(k.split(".")[0] in {"peaks", "index"} for k in report.used_fields)


@pytest.mark.parametrize(
    "template",
    ["The lattice parameter is 4.05 Å.", "There are seven peaks.", "a = {{index.a}} and 3 lines"],
)
def test_template_with_model_written_quantity_is_rejected(template):
    with pytest.raises(ContractViolation):
        check_template(template)


def test_bad_plans_and_placeholders_are_rejected():
    pattern, _ = make_cubic("P", 4.0, np.random.default_rng(3))
    with pytest.raises(ContractViolation):
        execute(Plan((Step("s", "eyeball_it"),)), pattern)
    with pytest.raises(ContractViolation):
        execute(Plan((Step("s", "index_cubic", {"peaks": "$nope"}),)), pattern)
    with pytest.raises(ContractViolation):
        execute(Plan((Step("s", "index_cubic", {"peaks": [[30.0, 1.0]]}),)), pattern)
    records = execute(Plan((Step("peaks", "find_peaks"),)), pattern)
    with pytest.raises(ContractViolation):
        render("a = {{index.candidates.0.a}}", records)
