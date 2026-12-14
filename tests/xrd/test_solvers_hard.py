"""Peak finding and cubic indexing on hard patterns.

The rule under test: the solvers may succeed, flag ambiguity or abstain, but
never return status `indexed` with the wrong cell. Patterns are built with
numpy in tests/hard_cases.py, so every expected position and cell is exact.
`scripts/sweep_hard.py` prints the full metric table for the same conditions.
"""

import numpy as np
import pytest
from hard_cases import CONDITIONS, cubic_lines, evaluate, render

from groundedlab.xrd.solvers import d_from_two_theta, find_peaks, index_cubic
from groundedlab.xrd.types import IndexCandidate, Peak, PeakList


def _rng(seed):
    return np.random.default_rng(seed)


def _positions(peaks):
    return np.array([p.two_theta for p in peaks.peaks])


def _assert_lines_found(peaks, lines, tol=0.03):
    found = _positions(peaks)
    assert len(found) == len(lines)
    assert np.max(np.abs(found - np.array(lines))) < tol


def _is(candidate, lattice, a):
    return candidate.lattice == lattice and candidate.a == pytest.approx(a, rel=1e-3)


def test_weak_lines_are_found_without_false_peaks():
    # Three lines only four noise sigma high, among strong ones.
    pos, noise = cubic_lines("P", 4.2), 0.02
    heights = np.full(len(pos), 0.6)
    heights[[2, 5, 8]] = 4.0 * noise
    peaks = find_peaks(render(list(zip(pos, heights)), _rng(1), noise=noise))
    _assert_lines_found(peaks, pos)
    assert all(p.snr >= 5.0 for p in peaks.peaks)  # default min_snr
    result = index_cubic(peaks)
    assert result.status == "indexed" and _is(result.best, "P", 4.2)


def test_missed_weak_line_does_not_turn_bcc_into_confident_simple_cubic():
    # bcc with N=14 absent is line for line a simple cubic cell with a/sqrt(2).
    # One absent line, in a pattern that shows another line near the detection
    # limit, is not enough to commit to either.
    pos, noise = cubic_lines("I", 4.49), 0.02
    heights = np.full(len(pos), 0.6)
    heights[6], heights[3] = 0.0, 4.0 * noise
    result = index_cubic(find_peaks(render(list(zip(pos, heights)), _rng(10), noise=noise)))
    assert result.status == "ambiguous"
    assert any(_is(c, "I", 4.49) for c in result.candidates)


def test_overlapping_lines_index_or_abstain():
    pos = cubic_lines("P", 6.4)  # closest pair of lines 1.7 degrees apart
    lines = [(p, 0.6) for p in pos]
    # FWHM below the separation: every line is still a separate maximum.
    resolved = index_cubic(find_peaks(render(lines, _rng(2), fwhm=1.2)))
    assert _is(resolved.best, "P", 6.4) and resolved.status == "indexed"
    # FWHM above it: lines merge into blends at positions no cell predicts.
    # Deconvolution is out of scope; the required behaviour is to abstain.
    merged = index_cubic(find_peaks(render(lines, _rng(2), fwhm=2.0)))
    assert merged.status == "abstain" and "overlaps" in merged.reason


def test_ka_doublet_reported_once_at_ka1():
    pos = cubic_lines("F", 4.05)
    lines = [(p, 0.6) for p in pos]
    peaks = find_peaks(render(lines, _rng(3), fwhm=0.1, ka2=True))
    assert peaks.ka2_stripped
    _assert_lines_found(peaks, pos, tol=0.01)
    result = index_cubic(peaks)
    assert result.status == "indexed" and _is(result.best, "F", 4.05)
    # The same pattern without K-alpha2 must not be stripped.
    assert not find_peaks(render(lines, _rng(3), fwhm=0.1)).ka2_stripped


def test_unresolved_ka_doublet_needs_the_explicit_flag():
    # Lines too broad to show any resolved doublet: nothing tells the peak
    # finder that K-alpha2 is there, so positions sit up to 0.06 degrees high.
    # The cell is still right to 0.1%; with ka2=True the positions are too.
    pos = cubic_lines("F", 4.05)
    pattern = render([(p, 0.6) for p in pos], _rng(3), fwhm=0.4, ka2=True)
    auto = find_peaks(pattern)
    assert not auto.ka2_stripped and _is(index_cubic(auto).best, "F", 4.05)
    _assert_lines_found(find_peaks(pattern, ka2=True), pos, tol=0.01)


def test_sloping_background_with_amorphous_hump():
    pos = cubic_lines("F", 4.05)

    def background(tt):
        return 3.0 * np.exp(-(tt - 10.0) / 15.0) + 1.5 * np.exp(-0.5 * ((tt - 25.0) / 5.0) ** 2)

    peaks = find_peaks(render([(p, 0.6) for p in pos], _rng(4), background=background))
    _assert_lines_found(peaks, pos)  # the hump is not a peak
    result = index_cubic(peaks)
    assert result.status == "indexed" and _is(result.best, "F", 4.05)


def test_counting_noise_on_steep_background_gives_no_false_peaks():
    # Poisson noise is ten times larger at the low-angle end than at the lines.
    pos = cubic_lines("F", 4.05)
    pattern = render(
        [(p, 0.6) for p in pos],
        _rng(11),
        background=lambda tt: 0.3 + 30.0 * np.exp(-(tt - 10.0) / 8.0),
        counts=1000.0,
    )
    peaks = find_peaks(pattern)
    _assert_lines_found(peaks, pos)
    assert all(p.snr >= 5.0 for p in peaks.peaks)
    assert _is(index_cubic(peaks).best, "F", 4.05)


def test_impurity_line_is_reported_and_downgrades_status():
    pos = cubic_lines("F", 4.05)
    pattern = render([(p, 0.6) for p in pos] + [(33.3, 0.3)], _rng(5))
    result = index_cubic(find_peaks(pattern))
    best = result.best
    assert _is(best, "F", 4.05)
    assert best.n_unindexed == 1 and best.unindexed[0] == pytest.approx(33.3, abs=0.02)
    assert result.status == "ambiguous" and "33.30" in result.reason
    # With no tolerance for leftover peaks there is no credible cell at all.
    assert index_cubic(find_peaks(pattern), max_unindexed=0).status == "abstain"


def test_missing_low_angle_line():
    pos = cubic_lines("F", 4.05)[1:]  # no 111
    result = index_cubic(find_peaks(render([(p, 0.6) for p in pos], _rng(6))))
    assert result.status == "indexed" and _is(result.best, "F", 4.05)
    assert result.best.n_missing == 1


def test_zero_shift_is_refined_and_reported():
    pos = [p + 0.05 for p in cubic_lines("P", 4.2)]
    result = index_cubic(find_peaks(render([(p, 0.6) for p in pos], _rng(7))))
    best = result.best
    assert result.status == "indexed" and best.lattice == "P"
    assert best.a == pytest.approx(4.2, abs=5e-4)
    assert best.zero_shift == pytest.approx(0.05, abs=0.005)
    assert best.zero_shift_stderr < 0.005
    assert best.rms_residual < 0.01  # calculated positions include the shift


def test_no_zero_shift_reported_when_there_is_none():
    pos = cubic_lines("P", 4.2)
    best = index_cubic(find_peaks(render([(p, 0.6) for p in pos], _rng(7), noise=0.02))).best
    assert abs(best.zero_shift) < 0.01


def test_coarse_step():
    pos = cubic_lines("P", 4.2)
    peaks = find_peaks(render([(p, 0.6) for p in pos], _rng(8), step=0.05))
    _assert_lines_found(peaks, pos)
    result = index_cubic(peaks)
    assert result.status == "indexed" and _is(result.best, "P", 4.2)


@pytest.mark.parametrize("second", [("I", 3.3), ("P", 4.6), ("F", 5.64)])
def test_two_phase_mixture_is_never_one_confident_cell(second):
    # Indexing a mixture is out of scope. The required behaviour is to abstain,
    # or to flag the leftover lines; any cell offered is not to be trusted.
    lines = [(p, 0.6) for p in cubic_lines("F", 4.05)] + [(p, 0.4) for p in cubic_lines(*second)]
    result = index_cubic(find_peaks(render(lines, _rng(9))))
    assert result.status in ("abstain", "ambiguous")
    assert "mixture" in result.reason or "second phase" in result.reason


def test_large_cell_that_explains_few_of_its_lines_is_not_confident():
    # Two bcc cells with a ratio of sqrt(10/9) are both sublattices of one
    # primitive cell with 46 allowed lines, of which they supply 11.
    lines = [(p, 0.6) for p in cubic_lines("I", 3.651)] + [(p, 0.3) for p in cubic_lines("I", 3.8468)]
    result = index_cubic(find_peaks(render(lines, _rng(12))))
    assert result.status != "indexed"
    assert result.status == "abstain" or "unobserved" in result.reason


@pytest.mark.xfail(strict=True, reason="line positions alone cannot separate these two phases")
def test_two_phases_with_cells_equal_to_a_part_in_a_thousand():
    # Known residual: I 5.993 plus F 5.9878 is, within tolerance, a subset of
    # the lines of one P cell, and is reported as that cell with status indexed.
    lines = [(p, 0.6) for p in cubic_lines("I", 5.993)] + [(p, 0.3) for p in cubic_lines("F", 5.9878)]
    assert index_cubic(find_peaks(render(lines, _rng(9)))).status != "indexed"


def test_types_still_construct_the_old_way():
    peak = Peak(30.0, d_from_two_theta(30.0, 1.5406), 1.0, 0.1, 50.0)
    assert PeakList((peak,), 0.01, 1.5406).two_theta_range is None
    c = IndexCandidate("P", 4.0, 0.001, 0.01, 5, 0, ())
    assert (c.zero_shift, c.n_unindexed, c.unindexed) == (0.0, 0, ())


# Conditions where the sweep below is allowed a confidently-wrong case, with why.
KNOWN_RESIDUAL = {"two_phase": 1}  # case 28: the near-equal cells of the xfail test above


@pytest.mark.parametrize("name", list(CONDITIONS))
def test_sweep_is_never_confidently_wrong(name):
    index = list(CONDITIONS).index(name)
    rows = []
    for i in range(50):
        case = CONDITIONS[name](np.random.default_rng([0, index, i]))
        peaks = find_peaks(case.pattern)
        rows.append(evaluate(case, peaks, index_cubic(peaks)))
    assert sum(r["confident_wrong"] for r in rows) <= KNOWN_RESIDUAL.get(name, 0)
    if name != "two_phase":
        assert np.mean([r["precision"] for r in rows if not np.isnan(r["precision"])]) > 0.98
        assert np.mean([r["top1"] for r in rows]) > 0.85
