"""What measured laboratory scans have and clean synthetic patterns do not.

Each behaviour here was added for a property found on the dev part of the real
patterns (data/README.md): noise correlated between neighbouring points, weak
lines of trace phases, tube satellites. The tests build those properties
directly, so every expectation is exact.
"""

import math

import numpy as np
import pytest
from hard_cases import cubic_lines, render

from groundedlab.xrd.bench import BENCHMARK, build_cases
from groundedlab.xrd.solvers import bragg, d_from_two_theta, find_peaks, index_cubic
from groundedlab.xrd.solvers import peaks as peaks_mod
from groundedlab.xrd.solvers.bragg import MINOR_LINE_FRACTION
from groundedlab.xrd.solvers.peaks import (
    ANODES,
    W_LA1,
    anode,
    ka2_position,
    noise_autocorrelation,
    noise_correlation,
    satellite_wavelengths,
    split_satellites,
)
from groundedlab.xrd.synth import OPT_IN_TIERS, TIERS, make_pattern
from groundedlab.xrd.types import CU_KA1, Pattern, Peak, PeakList

CU_KA_MEAN = 1.541874


def _smooth(y: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    kernel = np.asarray(kernel, float) / np.sum(kernel)
    h = len(kernel) // 2
    return np.convolve(np.pad(y, h, mode="edge"), kernel, mode="valid")


def _acf(kernel: np.ndarray, lags: int = 3) -> list[float]:
    """Autocorrelation that smoothing independent noise with `kernel` leaves."""
    k = np.asarray(kernel, float)
    return [float(k[: len(k) - j] @ k[j:] / (k @ k)) if j < len(k) else 0.0 for j in range(1, lags + 1)]


BOX3 = np.ones(3)
GAUSS = np.exp(-0.5 * (np.arange(-4, 5) / 0.9) ** 2)  # lag-1 correlation 0.73


def _at(two_theta: float, src: float, dst: float) -> float:
    return 2.0 * math.degrees(math.asin(math.sin(math.radians(two_theta / 2.0)) * dst / src))


def _peak(tt: float, height: float, wavelength: float = CU_KA1) -> Peak:
    return Peak(tt, d_from_two_theta(tt, wavelength), height, 0.2, height / 0.01)


# --- correlated noise -------------------------------------------------------


@pytest.mark.parametrize("seed", range(3))
def test_independent_counting_noise_has_no_correlation(seed):
    y = np.random.default_rng(seed).poisson(60.0, 3001).astype(float)
    assert noise_correlation(y) == 0.0


@pytest.mark.parametrize("kernel", [BOX3, GAUSS], ids=["running-mean-3", "gaussian"])
def test_autocorrelation_of_smoothed_noise_is_recovered_whatever_the_kernel(kernel):
    y = _smooth(np.random.default_rng(1).poisson(60.0, 3001).astype(float), kernel)
    assert noise_autocorrelation(y)[1:] == pytest.approx(_acf(kernel), abs=0.06)
    assert noise_correlation(y) == pytest.approx(_acf(kernel)[0], abs=0.06)


def test_broad_lines_are_not_taken_for_correlated_noise():
    # Lines a degree wide cover the scan; their curvature is not noise.
    tt = np.arange(10.0, 90.0, 0.02)
    y = 0.05 + sum(0.5 * np.exp(-0.5 * ((tt - p) / 0.5) ** 2) for p in np.arange(14.0, 88.0, 2.3))
    y = y + np.random.default_rng(3).normal(0.0, 5e-4, tt.shape)
    assert noise_correlation(y) == 0.0


def test_smoothed_noise_is_not_reported_as_lines(monkeypatch):
    # Five strong fcc lines on smoothed counting noise, as in the measured scans.
    lines = cubic_lines("F", 5.64)[:5]
    rng = np.random.default_rng(4)
    tt = np.arange(10.0, 90.0, 0.02)
    expected = 40.0 + sum(5000.0 * np.exp(-0.5 * ((tt - p) / 0.1) ** 2) for p in lines)
    pattern = Pattern(tt, np.round(_smooth(rng.poisson(expected).astype(float), BOX3)), CU_KA1)
    found = np.array([p.two_theta for p in find_peaks(pattern).peaks])
    assert len(found) == len(lines) and np.allclose(found, lines, atol=0.03)
    # The cause: treat the same data as independent and noise passes for lines.
    monkeypatch.setattr(peaks_mod, "noise_autocorrelation", lambda y: np.eye(1, 4)[0])
    assert len(find_peaks(pattern).peaks) > len(lines)


# --- tube satellites --------------------------------------------------------


def test_anode_is_identified_from_k_alpha():
    assert anode(CU_KA1) == anode(CU_KA_MEAN) == anode(ANODES["Cu"][1]) == "Cu"
    assert anode(1.78897) == "Co" and anode(0.7107) == "Mo"
    assert anode(1.0) is None and satellite_wavelengths(1.0) == []
    assert satellite_wavelengths(CU_KA1) == [W_LA1, ANODES["Cu"][2]]
    assert satellite_wavelengths(1.78897) == [W_LA1, ANODES["Co"][2]]


def test_k_alpha2_partner_follows_the_anode():
    tt = 60.0
    for name in ("Cu", "Co"):
        ka1, ka2, _ = ANODES[name]
        assert float(ka2_position(tt, wavelength=ka1)) == pytest.approx(_at(tt, ka1, ka2))
    assert float(ka2_position(tt)) == pytest.approx(_at(tt, *ANODES["Cu"][:2]))


@pytest.mark.parametrize("name", ["Cu", "Co"])
def test_weak_line_at_the_tubes_other_wavelengths_is_a_satellite(name):
    ka1, _, kb = ANODES[name]
    strong = [_peak(30.0, 1000.0, ka1), _peak(50.0, 800.0, ka1)]
    w_la = _peak(_at(30.0, ka1, W_LA1), 4.0, ka1)
    k_beta = _peak(_at(50.0, ka1, kb), 3.0, ka1)
    lines, satellites = split_satellites([*strong, w_la, k_beta], ka1)
    assert lines == strong and satellites == [w_la, k_beta]


def test_k_beta_of_another_anode_is_not_a_satellite():
    # A Co scan: a weak peak where Cu K-beta of a strong line would fall is a line.
    co = ANODES["Co"][0]
    strong = _peak(40.0, 1000.0, co)
    stray = _peak(_at(40.0, co, ANODES["Cu"][2]), 3.0, co)
    assert split_satellites([strong, stray], co) == ([strong, stray], [])


def test_a_line_too_strong_for_a_satellite_is_kept():
    strong = _peak(30.0, 1000.0)
    there = _peak(_at(30.0, CU_KA1, W_LA1), 100.0)  # 10 % of the parent
    assert split_satellites([strong, there], CU_KA1) == ([strong, there], [])


def test_find_peaks_returns_satellites_apart():
    lines = cubic_lines("F", 5.64)
    heights = np.linspace(1.0, 0.4, len(lines))
    sats = [(_at(p, CU_KA1, W_LA1), 0.005 * h) for p, h in zip(lines, heights)]
    pattern = render([*zip(lines, heights), *sats], np.random.default_rng(2), noise=2e-4)
    result = find_peaks(pattern)
    assert len(result.spectral_satellites) >= len(lines) - 2
    assert np.allclose([p.two_theta for p in result.peaks], lines, atol=0.03)
    index = index_cubic(result)
    assert index.best.n_unindexed == 0 and index.best.a == pytest.approx(5.64, rel=1e-3)


# --- minor lines of a trace phase --------------------------------------------


def _list(lines: list[tuple[float, float]]) -> PeakList:
    return PeakList(
        tuple(_peak(t, h) for t, h in sorted(lines)), 0.01, CU_KA1, two_theta_range=(10.0, 90.0)
    )


def test_trace_lines_do_not_make_the_indexer_abstain_but_are_reported():
    main = [(p, 1.0) for p in cubic_lines("F", 5.64)]
    trace = [(21.3, 0.01), (34.7, 0.02), (47.9, 0.015), (61.1, 0.01)]  # below MINOR_LINE_FRACTION
    assert max(h for _, h in trace) < MINOR_LINE_FRACTION
    result = index_cubic(_list(main + trace))
    assert result.status == "ambiguous"
    assert result.best.lattice == "F" and result.best.a == pytest.approx(5.64, rel=1e-3)
    assert result.best.n_unindexed == len(trace) and "21.30" in result.reason


def test_the_same_lines_at_major_height_still_mean_abstain():
    main = [(p, 1.0) for p in cubic_lines("F", 5.64)]
    other = [(21.3, 0.3), (34.7, 0.3), (47.9, 0.3), (61.1, 0.3)]
    assert index_cubic(_list(main + other)).status == "abstain"


def _p_with_weak_odd_lines(a: float, n_odd: int, height: float) -> PeakList:
    """Simple cubic whose h+k+l odd lines (the first `n_odd` of them) are the
    only ones that tell it from the body-centred cell of the same a."""
    i_lines = cubic_lines("I", a)
    odd = [t for t in cubic_lines("P", a) if min(abs(t - u) for u in i_lines) > 1e-6]
    return _list([(t, 1.0) for t in i_lines] + [(t, height) for t in odd[:n_odd]])


def test_cell_choice_that_rests_on_two_minor_lines_is_not_committed_to():
    # Two weak lines could be a trace phase that happens to fall on P positions.
    result = index_cubic(_p_with_weak_odd_lines(4.2, 2, 0.02))
    assert result.status == "ambiguous" and "rests on 2 minor peaks" in result.reason
    assert result.best.lattice == "P" and any(c.lattice == "I" for c in result.candidates)


def test_many_weak_lines_on_the_cells_positions_are_not_a_coincidence():
    result = index_cubic(_p_with_weak_odd_lines(4.2, 6, 0.02))
    assert result.status == "indexed" and result.best.lattice == "P"


def test_without_the_minor_line_check_the_two_line_case_is_committed_to(monkeypatch):
    monkeypatch.setattr(bragg, "_rests_on_minor_peaks", lambda *args: ())
    assert index_cubic(_p_with_weak_odd_lines(4.2, 2, 0.02)).status == "indexed"


# --- the realistic tier -----------------------------------------------------


def test_realistic_tier_is_opt_in():
    assert "realistic" in OPT_IN_TIERS and "realistic" not in TIERS
    assert BENCHMARK.tiers == TIERS + OPT_IN_TIERS
    default = build_cases(14, 0, BENCHMARK.tiers)
    assert "realistic" not in {t.tier for _, t in default}
    assert [t for _, t in default] == [t for _, t in build_cases(14, 0, TIERS)]
    assert {t.tier for _, t in build_cases(4, 0, ("clean", "realistic"))} == {"clean", "realistic"}


@pytest.mark.parametrize("seed", range(4))
def test_realistic_tier_has_the_measured_properties(seed):
    pattern, truth = make_pattern("realistic", np.random.default_rng(seed))
    again, _ = make_pattern("realistic", np.random.default_rng(seed))
    assert np.array_equal(pattern.intensity, again.intensity)
    p = truth.params
    assert (pattern.two_theta[0], pattern.two_theta[-1]) == pytest.approx((5.0, 65.0))
    assert np.allclose(pattern.intensity, np.round(pattern.intensity))
    assert pattern.wavelength == pytest.approx(CU_KA_MEAN, abs=1e-5)
    assert p["smoothing_points"] == 3
    assert noise_autocorrelation(pattern.intensity)[1:3] == pytest.approx([2 / 3, 1 / 3], abs=0.08)
    assert 1 <= len(p["trace_lines"]) <= 6
    assert all(h < MINOR_LINE_FRACTION for _, h in p["trace_lines"])
    assert 0.002 <= p["satellite_ratio"] <= 0.005
