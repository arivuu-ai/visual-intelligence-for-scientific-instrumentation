import numpy as np
import pytest
from handbuilt import disc_field, grid_discs, image, strip

from groundedlab.sem.solvers import segment_particles, size_distribution
from groundedlab.sem.solvers.distribution import _select, weighted_quantile
from groundedlab.sem.types import Particle, ParticleSet

SHAPE = (300, 400)


def _run(img, **kw):
    return size_distribution(segment_particles(img), img, **kw)


def test_identical_discs():
    discs = grid_discs(SHAPE, 12, 44)
    img = image(disc_field(SHAPE, discs), strip(400, 100), pixel_size_nm=2.5, scale_bar_nm=250.0)
    dist = _run(img)
    assert dist.status == "measured", dist.reason
    assert dist.n_used == len(discs) and dist.n_excluded_border == 0 and dist.n_excluded_small == 0
    for value in (dist.mean_diameter_nm, dist.median_diameter_nm, dist.d10_nm, dist.d50_nm, dist.d90_nm):
        assert value == pytest.approx(24 * 2.5, rel=0.03)  # half-coverage radius is 12
    assert dist.median_diameter_nm == pytest.approx(dist.median_diameter_px * 2.5)
    assert dist.std_diameter_nm < 1.0 and dist.median_diameter_stderr_nm < 0.5
    assert dist.calibration_verdict == "consistent"
    assert dist.threshold_sensitivity_median_fraction < 0.05
    assert dist.median_circularity > 0.85
    assert all(type(v) in (int, float, str) for v in vars(dist).values())


def test_two_sizes_give_the_right_quantiles():
    discs = [(r, c, 8 if i % 2 else 16) for i, (r, c, _) in enumerate(grid_discs(SHAPE, 0, 50))]
    dist = _run(image(disc_field(SHAPE, discs), pixel_size_nm=1.0, info_strip_rows=0))
    assert dist.d10_nm == pytest.approx(16, abs=1.0) and dist.d90_nm == pytest.approx(32, abs=1.0)
    assert dist.std_diameter_nm == pytest.approx(8.0, rel=0.15)
    assert dist.calibration_verdict == "unchecked"


def test_too_few_particles():
    few = image(disc_field(SHAPE, [(60, 60, 12), (150, 200, 14), (220, 320, 12)]), info_strip_rows=0)
    dist = _run(few)
    assert dist.status == "abstain" and dist.median_diameter_nm == 0.0 and "too few" in dist.reason
    some = image(disc_field(SHAPE, grid_discs(SHAPE, 12, 90)), info_strip_rows=0)
    dist = _run(some)
    assert dist.status == "ambiguous" and dist.n_used == 12 and dist.median_diameter_nm > 0
    assert _run(some, min_particles=10).status != "ambiguous" or "fewer" not in _run(some, min_particles=10).reason


def test_calibration_mismatch_abstains():
    img = image(disc_field(SHAPE, grid_discs(SHAPE, 12, 44)), strip(400, 100), pixel_size_nm=5.0, scale_bar_nm=250.0)
    dist = _run(img)
    assert dist.status == "abstain" and dist.calibration_verdict == "mismatch" and "calibration" in dist.reason
    assert dist.median_diameter_nm == 0.0 and dist.calibration_mismatch_fraction == pytest.approx(1.0)


def test_particles_near_the_resolution_limit():
    img = image(disc_field(SHAPE, grid_discs(SHAPE, 3, 20)), info_strip_rows=0)
    dist = _run(img)
    assert dist.status != "measured" and dist.near_resolution_fraction > 0.5


def test_merged_looking_particles_are_reported():
    pairs = [(r, c + dc, 12) for r, c, _ in grid_discs(SHAPE, 0, 70) for dc in (-10, 10)]
    dist = _run(image(disc_field(SHAPE, pairs), info_strip_rows=0))
    assert dist.status == "ambiguous" and dist.split_fraction > 0.9 and "touching" in dist.reason


def test_blurred_edges_fail_the_sensitivity_check():
    from scipy import ndimage

    field = ndimage.gaussian_filter(disc_field(SHAPE, grid_discs(SHAPE, 7, 30), noise=0), 3.0)
    field += np.random.default_rng(0).normal(0, 1.0, SHAPE)
    dist = _run(image(field, info_strip_rows=0))
    assert dist.status != "measured" and dist.threshold_sensitivity_median_fraction > 0.05


def test_weighted_quantile_matches_numpy():
    x = np.random.default_rng(1).lognormal(0, 0.4, 37)
    for q in (0.1, 0.5, 0.9):
        assert weighted_quantile(x, np.ones(37), q) == pytest.approx(np.quantile(x, q, method="hazen"))
    assert weighted_quantile(np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 8.0]), 0.5) > 2.5


def _particle(d, box, border=False):
    return Particle(np.pi / 4 * d * d, d, 50.0, 50.0, box, box, 1.0, 1.0, border, False)


def test_border_correction_weights_large_particles_up():
    ps = ParticleSet(
        (_particle(10, 10), _particle(60, 60), _particle(30, 30, border=True)),
        0.5, 100.0, 0.2, 20.0, 1.0, 3, 0, 0, 0, 0.0, 100, 100, 0.0, 4.0, 0.9, "measured",
    )  # fmt: skip
    inner, used, d, w = _select(ps, 6.0)
    assert len(inner) == len(used) == 2
    assert w[1] / w[0] == pytest.approx((90 * 90) / (40 * 40))
    assert len(_select(ps, 20.0)[1]) == 1


def test_correctly_cut_groups_need_no_warning():
    shape = (500, 700)
    singles = grid_discs(shape, 9, 50)[::2]
    pairs = [(r, c + dc, 9) for r, c, _ in grid_discs(shape, 0, 50)[1::2] for dc in (-9, 9)]
    dist = _run(image(disc_field(shape, singles + pairs), info_strip_rows=0))
    assert dist.split_fraction > 0.25
    assert "touching" not in dist.reason, dist.reason


def test_cut_groups_of_another_size_are_reported():
    shape = (500, 700)
    singles = grid_discs(shape, 12, 50)[::2]
    pairs = [(r, c + dc, 7) for r, c, _ in grid_discs(shape, 0, 50)[1::2] for dc in (-7, 7)]
    dist = _run(image(disc_field(shape, singles + pairs), info_strip_rows=0))
    assert dist.status == "ambiguous" and "stood alone" in dist.reason
