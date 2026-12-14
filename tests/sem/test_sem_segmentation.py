import numpy as np
import pytest
from handbuilt import disc_field, grid_discs, image, strip

from groundedlab.sem.solvers import segment_particles

SHAPE = (160, 240)


def _interior(ps):
    return [p for p in ps.particles if not p.touches_border]


def test_discs_of_known_size():
    discs = [(40, 40, 10), (40, 110, 14), (110, 60, 8), (100, 180, 20)]
    ps = segment_particles(image(disc_field(SHAPE, discs)))
    assert ps.status == "measured" and ps.n_particles == 4 and ps.n_split_blobs == 0
    got = sorted(ps.particles, key=lambda p: p.equivalent_diameter_px)
    for p, (r, c, rad) in zip(got, sorted(discs, key=lambda d: d[2])):
        assert p.equivalent_diameter_px == pytest.approx(2 * rad, abs=1.0)
        assert (p.centroid_row_px, p.centroid_col_px) == pytest.approx((r, c), abs=0.5)
        assert p.area_px2 == pytest.approx(np.pi / 4 * p.equivalent_diameter_px**2)
        assert p.circularity > 0.85 and p.solidity > 0.9
        assert not p.touches_border and not p.from_split_blob
    assert ps.foreground_fraction == pytest.approx(sum(p.area_px2 for p in got) / (160 * 240))
    assert 60 < ps.threshold_grey_level < 180
    assert (ps.field_height_px, ps.field_width_px) == SHAPE


def test_border_particles_are_flagged():
    ps = segment_particles(image(disc_field(SHAPE, [(0, 60, 12), (80, 239, 12), (80, 100, 12), (159, 5, 12)])))
    assert ps.n_particles == 4 and len(_interior(ps)) == 1


def test_overlapping_discs_are_split():
    ps = segment_particles(image(disc_field(SHAPE, [(80, 80, 16), (80, 108, 16), (40, 180, 12)])))
    assert ps.n_blobs == 2 and ps.n_split_blobs == 1 and ps.n_particles == 3
    pair = [p for p in ps.particles if p.from_split_blob]
    assert len(pair) == 2
    assert all(p.equivalent_diameter_px == pytest.approx(32, rel=0.08) for p in pair)


def test_ellipse_and_rectangle_are_not_split():
    yy, xx = np.mgrid[0:160, 0:240]
    field = disc_field(SHAPE, [])
    field[((yy - 50) / 12.0) ** 2 + ((xx - 70) / 30.0) ** 2 <= 1] = 180
    field[100:120, 120:200] = 180
    ps = segment_particles(image(field))
    assert ps.n_particles == 2 and ps.n_split_blobs == 0
    ellipse, rect = sorted(ps.particles, key=lambda p: p.area_px2)
    assert ellipse.area_px2 == pytest.approx(np.pi * 12 * 30, rel=0.06)
    assert rect.area_px2 == pytest.approx(20 * 80, rel=0.08)
    assert rect.circularity < 0.7 < ellipse.circularity < 0.9


def test_illumination_gradient():
    discs = grid_discs(SHAPE, 9, 40)
    field = disc_field(SHAPE, discs, noise=1.0) * np.linspace(0.3, 1.5, 240)[None, :]
    ps = segment_particles(image(field))
    assert ps.n_particles == len(discs)
    d = [p.equivalent_diameter_px for p in ps.particles]
    assert np.ptp(d) < 2.0 and np.median(d) == pytest.approx(18, abs=1.0)
    # one grey level for the whole field cannot do this: the dim side's
    # particles are darker than the bright side's substrate
    assert np.percentile(field[:, :20], 99.9) < np.median(field[:, -30:])


def test_info_strip_is_not_segmented():
    discs = [(40, 40, 10), (40, 110, 14), (110, 60, 8), (100, 180, 20)]
    ps = segment_particles(image(disc_field(SHAPE, discs), strip(240, 80)))
    assert ps.n_particles == 4 and ps.field_height_px == 160


def test_blank_and_noise_only_fields_abstain():
    for field in (np.full(SHAPE, 90.0), disc_field(SHAPE, [], noise=8.0)):
        ps = segment_particles(image(field))
        assert ps.status == "abstain" and ps.n_particles == 0 and ps.reason


def test_small_regions_are_removed_and_counted():
    ps = segment_particles(image(disc_field(SHAPE, [(40, 40, 12), (100, 100, 12), (60, 180, 2.5)])), min_diameter_px=6)
    assert ps.n_particles == 2 and ps.n_small_removed >= 1


def test_threshold_offset_shrinks_particles():
    img = image(disc_field(SHAPE, grid_discs(SHAPE, 10, 40)))
    lo, hi = (np.median([p.area_px2 for p in segment_particles(img, threshold_offset=o).particles]) for o in (-0.1, 0.1))
    assert hi < lo


def test_float_images_and_plain_outputs():
    discs = [(40, 40, 10), (40, 110, 14), (110, 60, 8), (100, 180, 20)]
    from groundedlab.sem.types import SemImage

    ps = segment_particles(SemImage(disc_field(SHAPE, discs) * 1e-3, 1.0, info_strip_rows=0))
    assert ps.n_particles == 4 and 0.06 < ps.threshold_grey_level < 0.18
    for obj in (ps, *ps.particles):
        assert all(type(v) in (int, float, str, bool, tuple) for v in vars(obj).values())
