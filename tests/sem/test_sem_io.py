import numpy as np
from PIL import Image

from groundedlab.sem.io import load_micrograph
from groundedlab.sem.solvers import check_calibration, segment_particles
from groundedlab.sem.synth import make_case


def test_png_and_tiff_round_trip(tmp_path):
    case = make_case("clean", 2)
    for ext in ("png", "tif"):
        path = tmp_path / f"m.{ext}"
        Image.fromarray(case.image.pixels).save(path)
        img = load_micrograph(path, case.image.pixel_size_nm, scale_bar_nm=case.image.scale_bar_nm)
        assert np.array_equal(img.pixels, case.image.pixels) and img.name == path.name
        assert check_calibration(img).verdict == "consistent"


def test_rgb_is_reduced_to_grey(tmp_path):
    case = make_case("clean", 2)
    path = tmp_path / "m.png"
    Image.fromarray(np.stack([case.image.pixels] * 3, axis=-1)).save(path)
    img = load_micrograph(path, 1.0)
    assert img.pixels.shape == case.image.pixels.shape
    assert segment_particles(img).n_particles == segment_particles(case.image).n_particles
