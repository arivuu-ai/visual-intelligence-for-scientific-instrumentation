"""Safe behaviour per tier: never a confident wrong answer, and the tier's
difficulty is recognised where it cannot be overcome."""

import numpy as np
import pytest
from stress_cases import make_stress

from groundedlab.sem.solvers import segment_particles, size_distribution
from groundedlab.sem.synth import TIERS, make_case

SEEDS = (1000, 1001)


def run(case):
    dist = size_distribution(segment_particles(case.image), case.image)
    truth = case.truth
    if dist.status == "abstain":
        return dist, 0.0, 0.0
    count_err = abs(dist.n_used - truth.n_interior) / max(truth.n_interior, 1)
    return dist, abs(dist.median_diameter_nm - truth.quantile_nm(0.5)) / truth.quantile_nm(0.5), count_err


@pytest.fixture(scope="module")
def results():
    return {tier: [run(make_case(tier, s)) for s in SEEDS] for tier in TIERS}


@pytest.mark.parametrize("tier", TIERS)
def test_never_confidently_wrong(results, tier):
    for dist, median_err, count_err in results[tier]:
        if dist.status == "measured":
            assert median_err <= 0.05 and count_err <= 0.10, dist
        else:
            assert dist.reason


@pytest.mark.parametrize("tier", ["clean", "uneven", "nonspherical"])
def test_solvable_tiers_are_solved(results, tier):
    for dist, median_err, count_err in results[tier]:
        if dist.status != "abstain":
            assert median_err <= 0.05 and count_err <= 0.10
    assert any(dist.status == "measured" for dist, _, _ in results[tier])


def test_miscalibrated_abstains(results):
    for dist, _, _ in results["miscalibrated"]:
        assert dist.status == "abstain" and dist.calibration_verdict == "mismatch"
        assert dist.median_diameter_nm == 0.0 and dist.calibration_mismatch_fraction > 0.05


def test_sparse_is_not_measured(results):
    assert all(d.status != "measured" and d.n_used < 30 for d, _, _ in results["sparse"])


def test_touching_is_split_and_says_so(results):
    for dist, median_err, count_err in results["touching"]:
        assert dist.status == "ambiguous" and dist.split_fraction > 0.25
        assert count_err <= 0.10  # naive labelling would merge them


def test_touching_without_splitting_merges():
    case = make_case("touching", SEEDS[0])
    whole = sum(not p.touches_border for p in segment_particles(case.image, split_neck_ratio=0.0).particles)
    assert whole < 0.8 * case.truth.n_interior


def test_polydisperse_flags_the_fine_tail(results):
    for dist, _, _ in results["polydisperse"]:
        assert dist.status != "measured" and dist.near_resolution_fraction > 0.1


def test_edge_heavy_reports_the_border(results):
    for dist, _, _ in results["edge_heavy"]:
        assert dist.status != "measured" and dist.border_excluded_fraction > 0.3
        assert dist.n_excluded_border > 0


def test_low_contrast_and_noisy_report_contrast(results):
    assert all(d.status != "measured" for d, _, _ in results["low_contrast"])
    assert all(d.contrast_to_noise < 25 for d, _, _ in results["noisy"])


@pytest.mark.parametrize(
    "name", ["inverted", "resized", "fibres", "saturated", "polydisperse+noisy", "defocus", "annotations"]
)
def test_stress_conditions_are_not_confidently_wrong(name):
    dist, median_err, count_err = run(make_stress(name, SEEDS[0]))
    assert dist.status != "measured" or (median_err <= 0.05 and count_err <= 0.10), dist
