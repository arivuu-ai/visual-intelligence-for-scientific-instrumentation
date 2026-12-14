"""Nuisance the synthetic tiers do not contain, applied to generated cases.

Each condition returns a case whose truth still holds, so the sweep can ask
the same question: is the pipeline ever confidently wrong? Run with

    PYTHONPATH=src python3 scripts/sweep_sem.py --stress
"""

from __future__ import annotations

import io
from dataclasses import replace

import numpy as np
from scipy import ndimage

from groundedlab.sem.synth import SemCase, make_case


def _split(case: SemCase) -> tuple[np.ndarray, np.ndarray]:
    h = case.truth.field_shape[0]
    return case.image.pixels[:h].astype(float), case.image.pixels[h:]


def _join(case: SemCase, field: np.ndarray, strip: np.ndarray | None = None, **meta) -> SemCase:
    strip = _split(case)[1] if strip is None else strip
    pixels = np.vstack([np.clip(np.round(field), 0, 255).astype(np.uint8), strip])
    return replace(case, image=replace(case.image, pixels=pixels, **meta))


def combo(tier: str, *also: str):
    return lambda rng, seed: make_case(tier, seed, also=also)


def inverted(rng, seed):
    """Dark particles on a bright substrate (backscatter of a light phase, or TEM-like)."""
    case = make_case("clean", seed)
    return _join(case, 255.0 - _split(case)[0])


def defocus(rng, seed):
    case = make_case("clean", seed)
    return _join(case, ndimage.gaussian_filter(_split(case)[0], rng.uniform(2.5, 5.0)))


def saturated(rng, seed):
    """Gain so high that particles clip to white."""
    case = make_case("clean", seed)
    return _join(case, _split(case)[0] * rng.uniform(1.6, 2.4))


def scan_lines(rng, seed):
    """Line-to-line brightness jumps from charging or mains pickup."""
    case = make_case("clean", seed)
    field = _split(case)[0]
    return _join(case, field + rng.normal(0, rng.uniform(6, 20), (field.shape[0], 1)))


def grainy_substrate(rng, seed):
    """Substrate grains as bright as half the particle contrast and a few pixels across."""
    case = make_case("clean", seed)
    field = _split(case)[0]
    grain = ndimage.gaussian_filter(rng.standard_normal(field.shape), rng.uniform(1.5, 4.0))
    return _join(case, field + 255 * case.truth.params["contrast"] * rng.uniform(0.15, 0.3) * grain / grain.std())


def fibres(rng, seed):
    """Bright debris that is not a particle: thin fibres across the field."""
    case = make_case("clean", seed)
    field = _split(case)[0]
    h, w = field.shape
    yy, xx = np.mgrid[0:h, 0:w]
    mark = np.zeros((h, w))
    for _ in range(int(rng.integers(3, 9))):
        y0, x0, th = rng.uniform(0, h), rng.uniform(0, w), rng.uniform(0, np.pi)
        along = (xx - x0) * np.cos(th) + (yy - y0) * np.sin(th)
        across = -(xx - x0) * np.sin(th) + (yy - y0) * np.cos(th)
        mark = np.maximum(mark, (np.abs(across) < rng.uniform(1.5, 4)) & (np.abs(along) < rng.uniform(30, 150)))
    mark = ndimage.gaussian_filter(mark.astype(float), 1.0)
    return _join(case, field * (1 - mark) + mark * np.percentile(field, 99))


def annotations(rng, seed):
    """Labels burned into the field itself, as in figures taken from papers."""
    from PIL import Image, ImageDraw

    case = make_case("clean", seed)
    field = _split(case)[0]
    im = Image.fromarray(field.astype(np.uint8))
    draw = ImageDraw.Draw(im)
    for _ in range(int(rng.integers(4, 12))):
        xy = (int(rng.integers(5, field.shape[1] - 80)), int(rng.integers(5, field.shape[0] - 30)))
        draw.text(xy, f"{rng.uniform(10, 900):.0f} nm", fill=255, font_size=int(rng.integers(11, 22)))
    return _join(case, np.asarray(im).astype(float))


def jpeg(rng, seed):
    """Whole image, strip included, saved as a low-quality JPEG."""
    from PIL import Image

    case = make_case("clean", seed)
    buf = io.BytesIO()
    Image.fromarray(case.image.pixels).save(buf, format="JPEG", quality=int(rng.integers(20, 50)))
    return replace(case, image=replace(case.image, pixels=np.asarray(Image.open(buf)).copy()))


def resized(rng, seed):
    """Image enlarged after acquisition; the header still states the old pixel size."""
    case = make_case("clean", seed)
    zoom = rng.uniform(1.15, 2.0)
    field, strip = _split(case)
    px = np.vstack([ndimage.zoom(field, zoom, order=1), ndimage.zoom(strip.astype(float), zoom, order=0)])
    image = replace(case.image, pixels=np.clip(np.round(px), 0, 255).astype(np.uint8))
    return replace(case, image=image, truth=replace(case.truth, pixel_size_nm=case.truth.pixel_size_nm / zoom))


def small_miscalibration(rng, seed):
    """Metadata pixel size off by 3-8 %, near the tolerance of the bar check."""
    case = make_case("clean", seed)
    factor = float(np.exp(rng.choice([-1, 1]) * rng.uniform(np.log(1.03), np.log(1.08))))
    return replace(case, image=replace(case.image, pixel_size_nm=case.image.pixel_size_nm * factor))


def no_strip(rng, seed):
    """No annotation strip and no declared bar: nothing to cross-check, but nothing wrong either."""
    case = make_case("clean", seed)
    return replace(case, image=replace(case.image, pixels=case.image.pixels[: case.truth.field_shape[0]],
                                       scale_bar_nm=None))  # fmt: skip


def white_strip(rng, seed):
    case = make_case("clean", seed)
    return _join(case, _split(case)[0], 255 - _split(case)[1])


CONDITIONS = {
    "noisy+uneven": combo("noisy", "uneven"),
    "noisy+touching": combo("touching", "noisy"),
    "uneven+touching": combo("touching", "uneven"),
    "nonspherical+touching": combo("nonspherical", "touching"),
    "low_contrast+uneven": combo("low_contrast", "uneven"),
    "polydisperse+noisy": combo("polydisperse", "noisy"),
    "inverted": inverted,
    "defocus": defocus,
    "saturated": saturated,
    "scan_lines": scan_lines,
    "grainy_substrate": grainy_substrate,
    "fibres": fibres,
    "annotations": annotations,
    "jpeg": jpeg,
    "resized": resized,
    "small_miscalibration": small_miscalibration,
    "no_strip": no_strip,
    "white_strip": white_strip,
}


def make_stress(name: str, seed: int) -> SemCase:
    return CONDITIONS[name](np.random.default_rng([len(name), seed, 77]), seed)
