"""Synthetic secondary-electron micrographs of particles, with exact ground truth.

Every case draws its own magnification, particle sizes, contrast, beam blur
and dose, so nothing can be recognised from memory. Each tier adds one
difficulty to the `clean` recipe:

  clean          separated round particles, good dose and contrast
  noisy          low dose: shot noise comparable to the contrast
  touching       particles in contact or overlapping
  uneven         gain gradient plus a charging patch; no global threshold works
  low_contrast   particles barely brighter than the substrate texture
  polydisperse   broad or bimodal sizes, down to a few pixels across
  edge_heavy     particles large against the frame, many cut by it
  nonspherical   ellipses and faceted polygons
  sparse         a handful of particles
  miscalibrated  metadata pixel size disagrees with the drawn scale bar

Ground truth conventions:

  TrueParticle.diameter_nm   equivalent circular diameter of the whole shape,
                             from its analytic area, hidden parts included
  touches_border             the visible part reaches the edge of the field
  centre_in_frame            the centre lies inside the field; these particles
                             are an unbiased sample of the size population
  SemTruth.pixel_size_nm     the true one; the scale bar is always drawn true
                             and only the metadata can be wrong
  SemTruth.whole_nm()        diameters of the particles not cut by the frame:
                             what the image can show, and what is scored
  SemTruth.population_nm()   diameters of the centre-in-frame particles, for
                             judging the bias that excluding cut ones causes

`make_case(tier, seed, also=(...))` adds the difficulties of other tiers.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from .types import SemImage

TIERS = (
    "clean", "noisy", "touching", "uneven", "low_contrast",
    "polydisperse", "edge_heavy", "nonspherical", "sparse", "miscalibrated",
)  # fmt: skip
SUPERSAMPLE = 4
BAR_STEPS_NM = tuple(m * 10.0**e for e in range(0, 6) for m in (1, 2, 5))


@dataclass(frozen=True)
class TrueParticle:
    centre_row_px: float
    centre_col_px: float
    diameter_nm: float
    diameter_px: float
    touches_border: bool
    centre_in_frame: bool
    shape: str  # "circle" | "ellipse" | "polygon"
    semi_major_px: float  # circumradius for polygons
    semi_minor_px: float
    angle_rad: float = 0.0
    n_sides: int = 0


@dataclass(frozen=True)
class SemTruth:
    tier: str
    particles: tuple[TrueParticle, ...]
    pixel_size_nm: float
    metadata_pixel_size_nm: float
    scale_bar_nm: float
    scale_bar_px: int
    strip_rows: int
    field_shape: tuple[int, int]
    params: dict = field(default_factory=dict)

    @property
    def n_interior(self) -> int:
        return sum(not p.touches_border for p in self.particles)

    def whole_nm(self) -> np.ndarray:
        return np.array([p.diameter_nm for p in self.particles if not p.touches_border])

    def population_nm(self) -> np.ndarray:
        return np.array([p.diameter_nm for p in self.particles if p.centre_in_frame])

    def quantile_nm(self, q: float, population: bool = False) -> float:
        d = self.population_nm() if population else self.whole_nm()
        return float(np.quantile(d, q, method="hazen")) if len(d) else float("nan")


@dataclass(frozen=True)
class SemCase:
    image: SemImage
    truth: SemTruth


def shape_area_px2(shape: str, a: float, b: float, n_sides: int = 0) -> float:
    if shape == "polygon":
        return 0.5 * n_sides * a * a * float(np.sin(2.0 * np.pi / n_sides))
    return float(np.pi * a * b)


def rasterise(p: TrueParticle, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Pixel coverage (0..1) of one particle and its normalised radius rho
    (0 at the centre, 1 on the outline), by supersampling."""
    cov, rho = np.zeros(shape), np.zeros(shape)
    box = _render(p, shape)
    if box is not None:
        r0, r1, c0, c1, a, rh, _ = box
        cov[r0:r1, c0:c1], rho[r0:r1, c0:c1] = a, rh
    return cov, rho


def _render(p: TrueParticle, shape: tuple[int, int]):
    """Coverage, mean rho and mean along-axis coordinate on the particle's bounding box."""
    reach = p.semi_major_px + 1.0
    r0, r1 = max(int(np.floor(p.centre_row_px - reach)), 0), min(int(np.ceil(p.centre_row_px + reach)) + 1, shape[0])
    c0, c1 = max(int(np.floor(p.centre_col_px - reach)), 0), min(int(np.ceil(p.centre_col_px + reach)) + 1, shape[1])
    if r0 >= r1 or c0 >= c1:
        return None
    s = SUPERSAMPLE
    # pixel (i, j) covers [i - 0.5, i + 0.5): sub-sample centres inside it
    sub = (np.arange(s) + 0.5) / s - 0.5
    y = (np.arange(r0, r1)[:, None] + sub[None, :]).ravel() - p.centre_row_px
    x = (np.arange(c0, c1)[:, None] + sub[None, :]).ravel() - p.centre_col_px
    yy, xx = np.meshgrid(y, x, indexing="ij")
    ca, sa = np.cos(p.angle_rad), np.sin(p.angle_rad)
    u, v = ca * xx + sa * yy, -sa * xx + ca * yy
    if p.shape == "polygon":
        k = np.arange(p.n_sides) * 2.0 * np.pi / p.n_sides
        apothem = p.semi_major_px * np.cos(np.pi / p.n_sides)
        rho = np.max(u[..., None] * np.cos(k) + v[..., None] * np.sin(k), axis=-1) / apothem
    else:
        rho = np.hypot(u / p.semi_major_px, v / p.semi_minor_px)
    inside = rho <= 1.0
    block = lambda z: z.reshape(r1 - r0, s, c1 - c0, s).mean(axis=(1, 3))  # noqa: E731
    cov = block(inside.astype(float))
    safe = np.maximum(cov, 1e-9)
    return r0, r1, c0, c1, cov, block(rho * inside) / safe, block(xx * inside) / safe / p.semi_major_px


def _sizes_px(rng: np.random.Generator, is_: set, area: float) -> tuple[np.ndarray, dict]:
    """Diameters in pixels for a field of `area` pixels."""
    if "sparse" in is_:
        med, sig, n = rng.uniform(22, 45), rng.uniform(0.08, 0.25), int(rng.integers(2, 10))
        return med * rng.lognormal(0.0, sig, n), {"median_px": med, "sigma_log": sig}
    cover = rng.uniform(0.14, 0.30)
    if "polydisperse" in is_:
        if rng.random() < 0.5:  # bimodal: a fine fraction near the resolution limit
            small, big = rng.uniform(3.0, 8.0), rng.uniform(26, 44)
            n_big = max(int(cover * area / (np.pi / 4 * big**2)), 8)
            n_small = int(n_big * rng.uniform(0.5, 2.5))
            d = np.concatenate([big * rng.lognormal(0, 0.12, n_big), small * rng.lognormal(0, 0.2, n_small)])
            return np.maximum(d, 2.0), {"mode": "bimodal", "small_px": small, "big_px": big}
        med, sig = rng.uniform(9, 18), rng.uniform(0.45, 0.7)
        par = {"mode": "broad", "median_px": med, "sigma_log": sig}
    elif "edge_heavy" in is_:
        med, sig = rng.uniform(60, 110), rng.uniform(0.08, 0.2)
        cover, par = rng.uniform(0.25, 0.4), {"median_px": med, "sigma_log": sig}
    else:
        med, sig = rng.uniform(18, 42), rng.uniform(0.08, 0.25)
        par = {"median_px": med, "sigma_log": sig}
    n = int(np.clip(cover * area / (np.pi / 4 * med**2 * np.exp(2 * sig**2)), 6, 500))
    return np.maximum(med * rng.lognormal(0.0, sig, n), 2.0), par


def _place(rng: np.random.Generator, radii: np.ndarray, shape: tuple[int, int], touch: float):
    """Centres for circles of the given (circumscribed) radii. Centres may fall
    outside the field by up to the largest radius, so the frame cuts particles
    the way a real field of view does. `touch` is the share of particles
    attached to an earlier one at 0.78-1.0 of the contact distance."""
    h, w = shape
    margin = float(radii.max())
    gap = rng.uniform(3.0, 6.0)
    order = rng.permutation(len(radii)) if touch > 0 else np.argsort(-radii)
    cy, cx, rr, keep = [], [], [], []
    for i in order:
        r = float(radii[i])
        for _ in range(200):
            partner = -1
            if cy and rng.random() < touch:
                partner = int(rng.integers(len(cy)))
                dist = rng.uniform(0.78, 1.0) * (r + rr[partner])
                th = rng.uniform(0, 2 * np.pi)
                y, x = cy[partner] + dist * np.sin(th), cx[partner] + dist * np.cos(th)
                if not (-margin < y < h + margin and -margin < x < w + margin):
                    continue
            else:
                y, x = rng.uniform(-margin, h + margin), rng.uniform(-margin, w + margin)
            if cy:
                clear = np.hypot(np.array(cy) - y, np.array(cx) - x) - np.array(rr) - r
                if partner >= 0:
                    clear[partner] = np.inf
                if clear.min() < gap:
                    continue
            cy.append(float(y)), cx.append(float(x)), rr.append(r), keep.append(int(i))
            break
    return np.array(cy), np.array(cx), np.array(keep)


def _scale_bar(rng: np.random.Generator, width: int, pixel_size_nm: float) -> tuple[float, int]:
    ok = [b for b in BAR_STEPS_NM if 0.12 * width <= b / pixel_size_nm <= 0.38 * width]
    nm = float(ok[int(rng.integers(len(ok)))])
    return nm, int(round(nm / pixel_size_nm))


def _label(nm: float) -> str:
    return f"{nm / 1000:g} um" if nm >= 1000 else f"{nm:g} nm"


def _info_strip(rng: np.random.Generator, width: int, bar_px: int, bar_nm: float, with_text: bool) -> np.ndarray:
    """Dark annotation strip with a solid bright bar. Text, end ticks and a
    separator line are distractors; no solver needs to read them."""
    rows = int(rng.integers(40, 60))
    level = int(rng.integers(0, 20))
    strip = np.full((rows, width), level, dtype=np.uint8)
    bright = int(rng.integers(215, 256))
    if rng.random() < 0.5:
        strip[0:2, :] = bright  # separator across the full width
    thick = int(rng.integers(3, 7))
    left = int(rng.integers(8, width - bar_px - 8)) if rng.random() < 0.5 else width - bar_px - int(rng.integers(8, 30))
    top = rows - thick - int(rng.integers(6, 12))
    strip[top : top + thick, left : left + bar_px] = bright
    if rng.random() < 0.5:  # end ticks
        strip[top - 4 : top + thick + 4, left : left + 2] = bright
        strip[top - 4 : top + thick + 4, left + bar_px - 2 : left + bar_px] = bright
    if with_text:
        try:
            from PIL import Image, ImageDraw
        except ImportError:  # the label is decoration
            return strip
        im = Image.fromarray(strip)
        draw = ImageDraw.Draw(im)
        draw.text((left + 6, top - 17), _label(bar_nm), fill=bright)
        other = f"{rng.uniform(1, 20):.1f} kV  WD {rng.uniform(3, 12):.1f} mm  SE"
        x = 8 if left > width // 2 else width - 8 - int(draw.textlength(other))
        if x + draw.textlength(other) < left - 6 or x > left + bar_px + 6:
            draw.text((x, rows // 2 - 4), other, fill=bright)
        strip = np.asarray(im).copy()
    return strip


def make_case(
    tier: str, seed: int | np.random.Generator = 0, with_text: bool = True, also: tuple[str, ...] = ()
) -> SemCase:
    if tier not in TIERS or not set(also) <= set(TIERS):
        raise ValueError(f"unknown tier in {(tier, *also)!r}")
    is_ = {tier, *also}
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng([TIERS.index(tier), seed])
    h, w = int(rng.choice([448, 480, 512])), int(rng.choice([576, 640, 704]))
    pixel_size = float(np.exp(rng.uniform(np.log(0.4), np.log(25.0))))
    d_px, params = _sizes_px(rng, is_, h * w)

    # shapes: semi-axes with the area of a circle of diameter d
    n = len(d_px)
    kind = np.full(n, "circle", dtype=object)
    sides = np.zeros(n, dtype=int)
    aspect = np.ones(n)
    if "nonspherical" in is_:
        poly = rng.random(n) < rng.uniform(0.2, 0.8)
        kind[:] = np.where(poly, "polygon", "ellipse")
        sides[poly] = rng.integers(3, 7, int(poly.sum()))
        aspect[~poly] = rng.uniform(1.3, 2.2, int((~poly).sum()))
    area = np.pi / 4 * d_px**2
    a = np.sqrt(area * aspect / np.pi)
    b = a / aspect
    is_poly = kind == "polygon"
    a[is_poly] = np.sqrt(2 * area[is_poly] / (sides[is_poly] * np.sin(2 * np.pi / np.maximum(sides[is_poly], 3))))
    b[is_poly] = a[is_poly]
    angle = rng.uniform(0, np.pi, n)

    touch = rng.uniform(0.4, 0.8) if "touching" in is_ else 0.0
    cy, cx, keep = _place(rng, a, (h, w), touch)

    # appearance
    base = rng.uniform(0.20, 0.32)
    contrast = rng.uniform(0.035, 0.07) if "low_contrast" in is_ else rng.uniform(0.25, 0.40)
    rim = rng.uniform(0.1, 0.4)  # edge brightening, as a share of the contrast
    shade = rng.uniform(0.0, 0.15)  # detector-side shading across each particle
    blur = rng.uniform(0.7, 1.4)
    dose = rng.uniform(25, 70) if "noisy" in is_ else rng.uniform(800, 2500)
    tex = rng.uniform(0.008, 0.02 if "low_contrast" in is_ else 0.03)
    params |= {"contrast": contrast, "rim": rim, "blur_px": blur, "dose": dose, "texture": tex, "touch": touch}

    texture = ndimage.gaussian_filter(rng.standard_normal((h, w)), rng.uniform(2.0, 8.0))
    img = base + tex * texture / texture.std()
    particles = []
    for j, i in enumerate(keep):
        p = TrueParticle(
            centre_row_px=float(cy[j]), centre_col_px=float(cx[j]),
            diameter_nm=float(d_px[i] * pixel_size), diameter_px=float(d_px[i]),
            touches_border=False, centre_in_frame=bool(0 <= cy[j] < h - 0.5 and 0 <= cx[j] < w - 0.5),
            shape=str(kind[i]), semi_major_px=float(a[i]), semi_minor_px=float(b[i]),
            angle_rad=float(angle[i]), n_sides=int(sides[i]),
        )  # fmt: skip
        box = _render(p, (h, w))
        if box is None or box[4].max() <= 0:
            continue
        r0, r1, c0, c1, cov, rho, along = box
        value = base + contrast * rng.normal(1.0, 0.05) * (1.0 + rim * rho**4) * (1.0 + shade * along)
        img[r0:r1, c0:c1] = img[r0:r1, c0:c1] * (1 - cov) + cov * value
        solid = cov > 0.5
        edge = (
            (r0 == 0 and solid[0].any()) or (r1 == h and solid[-1].any())
            or (c0 == 0 and solid[:, 0].any()) or (c1 == w and solid[:, -1].any())
        )  # fmt: skip
        particles.append(TrueParticle(**{**p.__dict__, "touches_border": bool(edge)}))

    yy, xx = np.mgrid[0:h, 0:w]
    u, v = 2 * xx / w - 1, 2 * yy / h - 1
    psi = rng.uniform(0, 2 * np.pi)
    slope = rng.uniform(0.2, 0.45) if "uneven" in is_ else rng.uniform(0.0, 0.04)
    img = img * (1 + slope * (u * np.cos(psi) + v * np.sin(psi)))
    if "uneven" in is_:  # charging: a broad bright patch
        amp, size = rng.uniform(0.08, 0.2), rng.uniform(0.25, 0.45) * w
        y0, x0 = rng.uniform(0, h), rng.uniform(0, w)
        img = img + amp * np.exp(-((yy - y0) ** 2 + (xx - x0) ** 2) / (2 * size**2))
        img = img * min(1.0, 0.95 / np.quantile(img, 0.999))
        params |= {"gain_slope": slope, "charging": amp}
    img = ndimage.gaussian_filter(img, blur)
    img = rng.poisson(np.clip(img, 0, None) * dose) / dose + rng.normal(0, 0.004, img.shape)
    pixels = np.round(np.clip(img, 0, 1) * 255).astype(np.uint8)

    bar_nm, bar_px = _scale_bar(rng, w, pixel_size)
    strip = _info_strip(rng, w, bar_px, bar_nm, with_text)
    meta_px = pixel_size
    if "miscalibrated" in is_:
        meta_px = pixel_size * float(np.exp(rng.choice([-1, 1]) * rng.uniform(np.log(1.08), np.log(2.5))))
    image = SemImage(np.vstack([pixels, strip]), meta_px, scale_bar_nm=bar_nm, name=f"{tier}-{seed}")
    truth = SemTruth(tier, tuple(particles), pixel_size, meta_px, bar_nm, bar_px, strip.shape[0], (h, w), params)
    return SemCase(image, truth)
