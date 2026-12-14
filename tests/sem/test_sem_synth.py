import numpy as np
import pytest

from groundedlab.sem.solvers import check_calibration, find_info_strip
from groundedlab.sem.synth import TIERS, make_case, rasterise, shape_area_px2


@pytest.fixture(scope="module")
def cases():
    return {tier: make_case(tier, 3) for tier in TIERS}


def test_deterministic_and_varied():
    a, b, c = make_case("clean", 5), make_case("clean", 5), make_case("clean", 6)
    assert np.array_equal(a.image.pixels, b.image.pixels) and a.truth == b.truth
    assert a.truth.pixel_size_nm != c.truth.pixel_size_nm
    assert a.truth.quantile_nm(0.5) != c.truth.quantile_nm(0.5)


@pytest.mark.parametrize("tier", TIERS)
def test_truth_is_self_consistent(cases, tier):
    case = cases[tier]
    truth = case.truth
    h, w = truth.field_shape
    assert truth.tier == tier and case.image.pixels.dtype == np.uint8
    assert case.image.pixels.shape == (h + truth.strip_rows, w)
    assert truth.scale_bar_px == round(truth.scale_bar_nm / truth.pixel_size_nm)
    for p in truth.particles:
        assert p.diameter_nm == pytest.approx(p.diameter_px * truth.pixel_size_nm)
        analytic = shape_area_px2(p.shape, p.semi_major_px, p.semi_minor_px, p.n_sides)
        assert analytic == pytest.approx(np.pi / 4 * p.diameter_px**2)
        cover, rho = rasterise(p, (h, w))
        seen = cover > 0
        on_edge = seen[0].any() or seen[-1].any() or seen[:, 0].any() or seen[:, -1].any()
        assert p.touches_border == bool(on_edge)
        assert rho.max() <= 1.0 + 1e-9
        if not p.touches_border:  # rasterised area matches the stated diameter within pixelation error
            assert cover.sum() == pytest.approx(analytic, abs=0.5 + 0.03 * analytic)
            assert seen[int(round(p.centre_row_px)), int(round(p.centre_col_px))]


@pytest.mark.parametrize("tier", TIERS)
def test_strip_and_bar_are_drawn_as_stated(cases, tier):
    case = cases[tier]
    assert find_info_strip(case.image) == case.truth.field_shape[0]
    cal = check_calibration(case.image)
    assert cal.bar_length_px == case.truth.scale_bar_px
    assert cal.verdict == ("mismatch" if tier == "miscalibrated" else "consistent")


def test_particles_are_brighter_than_substrate(cases):
    case = cases["clean"]
    h, w = case.truth.field_shape
    inside = np.zeros((h, w), bool)
    for p in case.truth.particles:
        inside |= rasterise(p, (h, w))[0] > 0.99
    field = case.image.pixels[:h].astype(float)
    assert field[inside].mean() > field[~inside].mean() + 40


def test_tiers_have_their_defining_property(cases):
    t = {k: v.truth for k, v in cases.items()}
    assert t["miscalibrated"].metadata_pixel_size_nm != t["miscalibrated"].pixel_size_nm
    assert all(t[k].metadata_pixel_size_nm == t[k].pixel_size_nm for k in TIERS if k != "miscalibrated")
    assert len(t["sparse"].particles) < 12
    assert {p.shape for p in t["nonspherical"].particles} <= {"ellipse", "polygon"}
    cut = lambda tr: np.mean([p.touches_border for p in tr.particles])  # noqa: E731
    assert cut(t["edge_heavy"]) > 0.3 > cut(t["clean"])
    d = np.array([p.diameter_px for p in t["polydisperse"].particles])
    assert d.min() < 8 and d.max() / d.min() > 5
    assert t["noisy"].params["dose"] < 100 < t["clean"].params["dose"]
    assert t["low_contrast"].params["contrast"] < 0.1

    def closest_gap(tr):
        c = np.array([[p.centre_row_px, p.centre_col_px] for p in tr.particles])
        r = np.array([p.semi_major_px for p in tr.particles])
        gap = np.hypot(*(c[:, None] - c[None]).transpose(2, 0, 1)) - r[:, None] - r[None]
        return gap[~np.eye(len(r), dtype=bool)].min()

    assert closest_gap(t["touching"]) < 0 < closest_gap(t["clean"])


def test_combined_difficulties():
    truth = make_case("touching", 1, also=("noisy", "nonspherical")).truth
    assert truth.params["dose"] < 100 and truth.params["touch"] > 0
    with pytest.raises(ValueError):
        make_case("clean", 0, also=("foggy",))
