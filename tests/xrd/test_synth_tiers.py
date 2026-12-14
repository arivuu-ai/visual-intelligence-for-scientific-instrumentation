import json
import math
from collections import Counter
from functools import partial

import numpy as np
import pytest
from scipy import signal

from groundedlab.core import bench
from groundedlab.core.bench import main
from groundedlab.xrd.bench import build_cases
from groundedlab.xrd.domain import XRD
from groundedlab.xrd.solvers import two_theta_from_d
from groundedlab.xrd.structures import CROMER_MANN, PROTOTYPES, Prototype, form_factor, powder_lines
from groundedlab.xrd.synth import (
    CLEAN_SNR,
    CU_KA2,
    LISTED_SNR,
    NOISE_FLOOR,
    TIERS,
    Truth,
    make_cubic,
    make_pattern,
)
from groundedlab.xrd.types import CU_KA1

summarise_by_tier = partial(bench.summarise_by_tier, XRD)

Z = {"O": 8, "F": 9, "Na": 11, "Al": 13, "Si": 14, "Cl": 17, "K": 19, "Ca": 20, "Ti": 22,
     "Fe": 26, "Cu": 29, "Sr": 38, "I": 53, "Cs": 55, "W": 74}  # fmt: skip


def _intensity(prototype, a=None):
    ns, _, inten = powder_lines(prototype, a, CU_KA1, (5.0, 150.0))
    return dict(zip(ns.tolist(), inten.tolist()))


def test_form_factor_at_zero_is_atomic_number():
    assert set(Z) == set(CROMER_MANN)
    for element, z in Z.items():
        assert form_factor(element, 0.0) == pytest.approx(z, abs=0.06)
        assert form_factor(element, 0.5) < form_factor(element, 0.2) < z


def test_centring_extinctions():
    assert all(n % 2 == 0 for n in _intensity("Fe"))  # h+k+l odd absent
    for name in ("Cu", "NaCl", "Si", "CaF2"):  # mixed-parity hkl absent
        assert not {1, 2, 5, 6, 9, 10} & set(_intensity(name))
    assert {1, 2, 3, 5, 9} <= set(_intensity("CsCl"))


def test_nacl_type_odd_lines_are_weak_and_kcl_nearly_loses_them():
    nacl, kcl = _intensity("NaCl"), _intensity("KCl")
    assert 0.03 < nacl[3] / nacl[4] < 0.2  # 111 against 200
    assert nacl[11] < nacl[12] and nacl[19] < nacl[20]
    assert 0 < kcl[3] / kcl[4] < 0.02


def test_diamond_glide_removes_200_and_222():
    si = _intensity("Si")
    assert not {4, 12, 36} & set(si)  # h+k+l = 4n+2
    assert {3, 8, 11, 16, 19, 24} <= set(si)
    assert {4, 12} <= set(_intensity("Cu"))  # present for plain fcc


def test_cscl_type_with_similar_scatterers_looks_bcc():
    csi, cscl = _intensity("CsI"), _intensity("CsCl")
    assert max(v for n, v in csi.items() if n % 2) < 1e-3
    assert cscl[1] > 0.1


def test_fcc_copper_relative_intensities():
    cu = _intensity("Cu")
    assert cu[3] == 1.0
    assert cu[4] == pytest.approx(0.46, abs=0.05)  # 200, measured about 46 % of 111
    assert 0.15 < cu[8] < 0.30  # 220, measured about 20 %


def test_multiplicity_and_lorentz_polarisation_for_one_atom_cell():
    a, b_iso = 3.0, 0.6
    cell = Prototype("P", a, (("Cu", (0.0, 0.0, 0.0)),))
    ns, tt, inten = powder_lines(cell, None, CU_KA1, b_iso=b_iso)

    def expected(n, multiplicity):
        s = math.sqrt(n) / (2 * a)
        th = math.asin(s * CU_KA1)
        lp = (1 + math.cos(2 * th) ** 2) / (math.sin(th) ** 2 * math.cos(th))
        return multiplicity * form_factor("Cu", s) ** 2 * math.exp(-2 * b_iso * s**2) * lp

    got = dict(zip(ns.tolist(), inten.tolist()))
    # 100: 6 equivalents; 110: 12; N = 9 is 300 (6) plus 221 (24).
    for n, m in ((2, 12), (3, 8), (9, 30)):
        assert got[n] / got[1] == pytest.approx(expected(n, m) / expected(1, 6), rel=1e-9)


def test_scaled_prototype_keeps_bragg_positions_and_changes_intensities():
    native, scaled = _intensity("NaCl"), _intensity("NaCl", 4.321)
    assert scaled[3] / scaled[4] != pytest.approx(native[3] / native[4], rel=1e-3)
    ns, tt, _ = powder_lines("NaCl", 4.321, CU_KA1)
    for n, t in zip(ns, tt):
        assert t == pytest.approx(two_theta_from_d(4.321 / math.sqrt(n), CU_KA1))


def _model(pattern, truth, with_background=True):
    """Noise-free pattern rebuilt from the ground truth alone."""
    tt, sig = pattern.two_theta, truth.fwhm / 2.3548
    y = 0.05 + 0.03 * np.exp(-(tt - tt[0]) / 30.0)
    p = truth.params
    if truth.tier == "background" and with_background:
        y += p["slope_amplitude"] * np.exp(-(tt - tt[0]) / p["slope_decay_deg"])
        y += p["hump_height"] * np.exp(-0.5 * ((tt - p["hump_centre"]) / (p["hump_fwhm"] / 2.3548)) ** 2)
    for phase in truth.phases:
        for pos, h in zip(phase.line_positions, phase.line_heights):
            y += h * np.exp(-0.5 * ((tt - pos) / sig) ** 2)
            if truth.tier == "ka2":
                d = pattern.wavelength / (2 * math.sin(math.radians(pos / 2)))
                pos2 = two_theta_from_d(d, p["ka2_wavelength"])
                y += p["ka2_ratio"] * h * np.exp(-0.5 * ((tt - pos2) / sig) ** 2)
    return y


@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("seed", range(6))
def test_every_tier_is_fully_described_by_its_truth(tier, seed):
    pattern, truth = make_pattern(tier, np.random.default_rng(seed))
    assert truth.tier == tier
    primary = truth.phases[0]
    assert (truth.lattice, truth.a) == (primary.lattice, primary.a)
    assert primary.lattice == PROTOTYPES[primary.prototype].lattice

    every = {}
    for phase in truth.phases:
        for n, pos, h in zip(phase.line_n, phase.line_positions, phase.line_heights):
            assert pos == pytest.approx(two_theta_from_d(phase.a / math.sqrt(n), CU_KA1))
            every[pos] = h
    assert max(primary.line_heights) == 1.0
    expected = sorted(p for p, h in every.items() if h >= LISTED_SNR * truth.noise_sigma)
    assert list(truth.line_positions) == pytest.approx(expected)

    residual = pattern.intensity - _model(pattern, truth)
    assert residual.std() == pytest.approx(truth.noise_sigma, rel=0.08)
    assert abs(residual.mean()) < 0.1 * truth.noise_sigma


def _snr(truth):
    return np.array([h for ph in truth.phases for h in ph.line_heights]) / truth.noise_sigma


@pytest.mark.parametrize("seed", range(20))
def test_clean_has_no_marginal_lines(seed):
    _, truth = make_pattern("clean", np.random.default_rng(seed), noise=0.05)
    snr = _snr(truth)
    assert truth.noise_sigma <= 0.05
    if truth.noise_sigma > NOISE_FLOOR:
        assert not np.any((snr >= LISTED_SNR) & (snr < CLEAN_SNR * (1 - 1e-9)))
    assert truth.fwhm == 0.12


@pytest.mark.parametrize("seed", range(20))
def test_weak_has_listed_lines_between_two_and_five_sigma(seed):
    pattern, truth = make_pattern("weak", np.random.default_rng(seed))
    snr = _snr(truth)
    assert np.any((snr >= 2.0) & (snr <= 5.0))
    assert len(truth.line_positions) == int((snr >= LISTED_SNR).sum())
    # The noise actually in the pattern matches the label.
    d = np.diff(pattern.intensity)
    mad_sigma = 1.4826 * np.median(np.abs(d - np.median(d))) / math.sqrt(2)
    assert mad_sigma == pytest.approx(truth.noise_sigma, rel=0.15)


@pytest.mark.parametrize("seed", range(20))
def test_overlap_closest_lines_partly_merge(seed):
    pattern, truth = make_pattern("overlap", np.random.default_rng(seed))
    pos = np.array(truth.phases[0].line_positions)
    h = np.array(truth.phases[0].line_heights)
    keep = h >= 0.02
    pos, h = pos[keep], h[keep]
    i = int(np.diff(pos).argmin())
    gap = pos[i + 1] - pos[i]
    assert gap == pytest.approx(truth.params["min_gap_deg"])
    assert 0.9 <= gap / truth.fwhm <= 1.4 + 1e-9
    assert 0.3 <= truth.fwhm <= 2.0
    # Between the two lines the profile never returns to the background.
    between = (pattern.two_theta > pos[i]) & (pattern.two_theta < pos[i + 1])
    floor = 0.05 + 0.03 * np.exp(-(pattern.two_theta[between] - 10.0) / 30.0)
    valley = (pattern.intensity[between] - floor).min()
    assert valley > 0.15 * min(h[i], h[i + 1])


def test_overlap_with_fixed_cell_still_broadens():
    _, truth = make_pattern("overlap", np.random.default_rng(0), prototype="W", a=3.2)
    assert truth.a == 3.2 and truth.fwhm == 2.0  # sparse lines: width capped


def test_ka2_doublet_follows_braggs_law():
    rng = np.random.default_rng(0)
    pattern, truth = make_pattern("ka2", rng, prototype="Cu", a=3.6149, noise=0.002)
    assert truth.params["ka2_wavelength"] == CU_KA2 == 1.544426
    assert len(truth.line_positions) == len(truth.phases[0].line_positions)  # K-alpha1 only
    tt, y = pattern.two_theta, pattern.intensity
    for ka1 in truth.line_positions[1:]:  # 200 and 220: doublet resolved
        d = CU_KA1 / (2 * math.sin(math.radians(ka1 / 2)))
        ka2 = 2 * math.degrees(math.asin(CU_KA2 / (2 * d)))
        assert ka2 - ka1 == pytest.approx(
            2 * math.degrees(math.tan(math.radians(ka1 / 2)) * (CU_KA2 - CU_KA1) / CU_KA1), rel=0.01
        )
        win = (tt > ka1 - 0.3) & (tt < ka2 + 0.3)
        smooth = signal.savgol_filter(y[win] - np.median(y), 9, 2)
        idx, _ = signal.find_peaks(smooth, prominence=0.02)
        assert len(idx) == 2
        found = tt[win][idx]
        assert found[0] == pytest.approx(ka1, abs=0.02)
        assert found[1] - found[0] == pytest.approx(ka2 - ka1, abs=0.02)
        assert smooth[idx[1]] / smooth[idx[0]] == pytest.approx(0.5, abs=0.06)


@pytest.mark.parametrize("seed", range(10))
def test_background_slopes_steeply_and_has_a_hump(seed):
    pattern, truth = make_pattern("background", np.random.default_rng(seed))
    p = truth.params
    assert 1.0 <= p["slope_amplitude"] <= 3.0 and 0.3 <= p["hump_height"] <= 1.0
    assert 8.0 <= p["hump_fwhm"] <= 14.0
    y = pattern.intensity
    # The background at the low-angle end exceeds the strongest Bragg line (height 1).
    assert np.median(y[:25]) > 1.0 and np.median(y[:25]) > 8 * np.median(y[-25:])
    excess = y - _model(pattern, truth, with_background=False)
    at_hump = np.abs(pattern.two_theta - p["hump_centre"]) < 0.5
    slope_there = p["slope_amplitude"] * math.exp(-(p["hump_centre"] - 10.0) / p["slope_decay_deg"])
    assert excess[at_hump].mean() == pytest.approx(p["hump_height"] + slope_there, rel=0.03)


@pytest.mark.parametrize("seed", range(20))
def test_two_phase_truth_lists_both_phases(seed):
    _, truth = make_pattern("two_phase", np.random.default_rng(seed))
    major, minor = truth.phases
    assert major.prototype != minor.prototype
    assert 0.1 <= minor.fraction <= 0.3
    assert major.fraction + minor.fraction == pytest.approx(1.0)
    top_major, top_minor = max(major.line_heights), max(minor.line_heights)
    assert top_minor / (top_major + top_minor) == pytest.approx(minor.fraction)
    assert (truth.lattice, truth.a) == (major.lattice, major.a)
    listed = set(truth.line_positions)
    assert listed & set(major.line_positions) and listed & set(minor.line_positions)
    assert listed <= set(major.line_positions) | set(minor.line_positions)


def test_legacy_entry_points_still_work():
    assert Truth("F", 4.0, (30.0,)).tier == "clean"
    pattern, truth = make_cubic("F", 4.05, np.random.default_rng(0), fwhm=0.2, prototype="Al")
    assert (truth.lattice, truth.a, truth.fwhm) == ("F", 4.05, 0.2)
    with pytest.raises(ValueError):
        make_cubic("I", 3.0, np.random.default_rng(0), prototype="Cu")
    with pytest.raises(ValueError):
        make_pattern("murky", np.random.default_rng(0))


def test_build_cases_is_even_deterministic_and_opaque():
    cases = build_cases(36, seed=5)
    again = build_cases(36, seed=5)
    assert Counter(t.tier for _, t in cases) == {tier: 6 for tier in TIERS}
    assert Counter(t.lattice for _, t in cases) == {"P": 12, "I": 12, "F": 12}
    for (p1, t1), (p2, t2) in zip(cases, again):
        assert t1 == t2 and np.array_equal(p1.intensity, p2.intensity)
    assert not np.array_equal(cases[0][0].intensity, build_cases(36, seed=6)[0][0].intensity)
    for pattern, truth in cases:  # the planner sees the name
        assert truth.lattice not in pattern.name[4:] and truth.tier not in pattern.name
        assert f"{truth.a:.2f}" not in pattern.name
    assert {t.tier for _, t in build_cases(4, 0, ("ka2", "weak"))} == {"ka2", "weak"}


def test_benchmark_reports_per_tier(tmp_path, capsys):
    out = tmp_path / "r.json"
    main(["--domain", "xrd", "-n", "6", "--tiers", "clean,ka2", "--by-tier", "--out", str(out)])
    data = json.loads(out.read_text())["grounded"]
    assert set(data["by_tier"]) == {"clean", "ka2"}
    assert data["by_tier"]["clean"]["n"] == data["by_tier"]["ka2"]["n"] == 3
    assert all(r["tier"] in ("clean", "ka2") and r["structures"] for r in data["cases"])
    assert "| metric | clean | ka2 |" in capsys.readouterr().out
    assert summarise_by_tier([{"tier": "weak", "error": "x"}]) == {"weak": {"n": 1, "errors": 1}}
    with pytest.raises(SystemExit):
        main(["--domain", "xrd", "-n", "2", "--tiers", "clean,nope"])
