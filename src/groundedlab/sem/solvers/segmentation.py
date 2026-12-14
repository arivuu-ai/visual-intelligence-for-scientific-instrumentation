"""Particle segmentation by classical image analysis.

Bright particles on a darker substrate are assumed. The substrate level and
the particle level are both estimated as smooth surfaces, so the threshold is
a position between the two local levels and follows uneven illumination.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage import measure, segmentation

from ..types import ABSTAIN, AMBIGUOUS, MEASURED, Particle, ParticleSet, SemImage
from .calibration import find_info_strip

MIN_CONTRAST_TO_NOISE = 5.0  # below this the mask is mostly noise
GOOD_CONTRAST_TO_NOISE = 10.0  # below this, smooth harder before thresholding
THRESHOLD_GRID = np.arange(0.35, 0.651, 0.05)
MAX_FOREGROUND = 0.6
MAX_SATURATED = 0.005  # share of pixels sitting at the top grey level
MIN_NECK_DEPTH_PX = 1.0  # a neck shallower than this is pixel ripple along a fibre or an edge, not a contact
FAINT_LEVEL = 0.25  # contrast fraction above which an unsegmented bright spot counts as a feature


def analysis_field(image: SemImage) -> tuple[np.ndarray, float, float]:
    """Micrograph without the info strip, scaled to 0..1 between robust grey
    limits. Returns the field and the (offset, scale) that map it back."""
    field = image.pixels[: find_info_strip(image)].astype(float)
    lo, hi = np.percentile(field, [0.5, 99.5])
    scale = max(float(hi - lo), 1e-12)
    return (field - lo) / scale, float(lo), scale


def _wide_gaussian(x: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian filter for a sigma of many pixels, computed on a 4x coarser grid."""
    k = 4
    h, w = x.shape
    pad = np.pad(x, ((0, -h % k), (0, -w % k)), mode="edge")
    coarse = pad.reshape(pad.shape[0] // k, k, pad.shape[1] // k, k).mean(axis=(1, 3))
    coarse = ndimage.gaussian_filter(coarse, sigma / k, mode="nearest", truncate=3.0)
    out = coarse
    for axis, n in ((0, h), (1, w)):  # separable linear interpolation back to full size
        pos = np.clip((np.arange(n) + 0.5) / k - 0.5, 0, out.shape[axis] - 1)
        i = np.minimum(pos.astype(int), out.shape[axis] - 2)
        f = (pos - i).reshape((-1, 1) if axis == 0 else (1, -1))
        out = np.take(out, i, axis=axis) * (1 - f) + np.take(out, i + 1, axis=axis) * f
    return out


def _masked_smooth(values: np.ndarray, mask: np.ndarray, sigma: float, fallback: float) -> np.ndarray:
    """Gaussian average of `values` over `mask` only; `fallback` where the mask has no support."""
    w = _wide_gaussian(mask.astype(float), sigma)
    v = _wide_gaussian(np.where(mask, values, 0.0), sigma)
    return np.where(w > 0.02, v / np.maximum(w, 1e-9), fallback)


def _first_mask(s: np.ndarray, scale: float) -> np.ndarray:
    """Pixels well above the substrate mode of the high-passed image."""
    hp = s - _wide_gaussian(s, scale)
    hist, edges = np.histogram(hp, bins=256)
    hist = ndimage.gaussian_filter1d(hist.astype(float), 2.0)
    mode = 0.5 * (edges[np.argmax(hist)] + edges[np.argmax(hist) + 1])
    below = hp[hp < mode]
    sigma = float(np.sqrt(np.mean((below - mode) ** 2))) if below.size else 0.0
    return hp > mode + 4.0 * sigma


def _levels(s: np.ndarray, scale: float):
    """Contrast image n = (s - substrate) / (particle - substrate), the two
    surfaces and the substrate sigma. None if no foreground is found."""
    mask = _first_mask(s, scale)
    disk = ndimage.generate_binary_structure(2, 1)
    for _ in range(3):
        if not mask.any() or mask.all():
            return None
        ground = ~ndimage.binary_dilation(mask, disk, iterations=3)
        if ground.mean() < 0.02:
            return None
        substrate = _masked_smooth(s, ground, scale, float(np.median(s[ground])))
        above = s - substrate
        core = ndimage.binary_erosion(mask, disk, iterations=2)
        if core.sum() < 30:
            core = mask
        typical = float(np.median(above[core]))
        if typical <= 0:
            return None
        contrast = np.maximum(_masked_smooth(above, core, 2 * scale, typical), 0.4 * typical)
        n = above / contrast
        mask = n > 0.5
    resid = above[ground]
    sigma = 1.4826 * float(np.median(np.abs(resid - np.median(resid))))
    return n, substrate, contrast, sigma


def _edge_threshold(n: np.ndarray) -> float:
    """The contrast fraction whose contour runs along the steepest edges.

    For a blurred step that is 0.5; edge brightening raises the level at the
    true outline, and the gradient maximum follows it where a fixed fraction
    would draw the outline too far out.
    """
    grad = ndimage.gaussian_gradient_magnitude(n, 0.7)
    best, best_score = 0.5, -1.0
    for t in THRESHOLD_GRID:
        mask = n > t
        ring = ndimage.binary_dilation(mask) ^ ndimage.binary_erosion(mask)
        if ring.any():
            score = float(grad[ring].mean())
            if score > best_score:
                best, best_score = float(t), score
    return best


def _split_touching(mask: np.ndarray, neck_ratio: float) -> tuple[np.ndarray, np.ndarray]:
    """Watershed on the distance transform, then merge regions joined by a
    wide neck. Two regions stay apart only if the neck between them is
    narrower than `neck_ratio` times the smaller one's inscribed diameter, so
    ellipses and polygons are not cut along ripples of their ridge line.

    Returns the particle labels and the blob label of every pixel."""
    blobs, _ = ndimage.label(mask)
    dist = ndimage.distance_transform_edt(mask)
    smooth = ndimage.gaussian_filter(dist, 1.0)
    peaks = (smooth == ndimage.maximum_filter(smooth, size=5)) & mask
    markers, n = ndimage.label(peaks, structure=np.ones((3, 3)))
    labels = segmentation.watershed(-smooth, markers, mask=mask)
    peak = np.asarray(ndimage.maximum(dist, labels, index=np.arange(n + 1)), dtype=float)

    saddle: dict[tuple[int, int], float] = {}
    for a, b, da, db in (
        (labels[:, :-1], labels[:, 1:], dist[:, :-1], dist[:, 1:]),
        (labels[:-1, :], labels[1:, :], dist[:-1, :], dist[1:, :]),
    ):
        edge = (a != b) & (a > 0) & (b > 0)
        lo, hi = np.minimum(a[edge], b[edge]), np.maximum(a[edge], b[edge])
        for i, j, d in zip(lo.tolist(), hi.tolist(), np.minimum(da[edge], db[edge]).tolist()):
            if d > saddle.get((i, j), 0.0):
                saddle[(i, j)] = d

    parent = list(range(n + 1))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    while saddle:
        def keep_apart(kv) -> float:  # negative when the two sides should be merged
            low = min(peak[kv[0][0]], peak[kv[0][1]])
            return min(neck_ratio * low, low - MIN_NECK_DEPTH_PX) - kv[1]

        (i, j), d = min(saddle.items(), key=keep_apart)
        if keep_apart(((i, j), d)) > 0:
            break
        parent[j] = i
        peak[i] = max(peak[i], peak[j])
        merged: dict[tuple[int, int], float] = {}
        for (a, b), v in saddle.items():
            a, b = root(a), root(b)
            if a != b:
                key = (min(a, b), max(a, b))
                merged[key] = max(v, merged.get(key, 0.0))
        saddle = merged
    lut = np.array([root(i) for i in range(n + 1)])
    return lut[labels], blobs


def _fail(shape, args, reason: str, **diag) -> ParticleSet:
    base = dict(
        threshold_contrast_fraction=0.0, threshold_grey_level=0.0, foreground_fraction=0.0, contrast_to_noise=0.0,
        smoothing_sigma_px=0.0, n_blobs=0, n_split_blobs=0, n_small_removed=0, n_unresolved_features=0,
        saturated_fraction=0.0,
    )  # fmt: skip
    return ParticleSet((), **(base | diag), field_height_px=shape[0], field_width_px=shape[1], **args,
                       status=ABSTAIN, reason=reason)  # fmt: skip


def segment_particles(
    image: SemImage,
    threshold_offset: float = 0.0,
    min_diameter_px: float = 4.0,
    split_neck_ratio: float = 0.9,
) -> ParticleSet:
    """Find bright particles and measure each one in pixels.

    threshold_offset: shift of the threshold, in units of the local
        particle-substrate contrast, from the automatically chosen level.
        Positive shrinks particles. Safe range -0.1 to 0.1.
    min_diameter_px: regions with a smaller equivalent diameter are dropped as
        noise. Safe range 3 to 20.
    split_neck_ratio: a blob is cut where its neck is narrower than this times
        the inscribed diameter of the smaller side. Safe range 0.7 to 0.95;
        higher cuts more.
    """
    args = dict(threshold_offset=float(threshold_offset), min_diameter_px=float(min_diameter_px),
                split_neck_ratio=float(split_neck_ratio))  # fmt: skip
    field, grey0, grey_scale = analysis_field(image)
    h, w = field.shape
    scale = max(min(h, w) / 10.0, 8.0)
    for sigma in (1.0, 2.0):
        s = ndimage.gaussian_filter(field, sigma, mode="nearest")
        found = _levels(s, scale)
        if found is None:
            return _fail((h, w), args, "no bright foreground stands out from the substrate")
        n, substrate, contrast, noise = found
        cnr = float(np.median(contrast) / max(noise, 1e-9))
        if cnr >= GOOD_CONTRAST_TO_NOISE:
            break
    raw = image.pixels[:h]
    diag = dict(contrast_to_noise=cnr, smoothing_sigma_px=sigma, saturated_fraction=float(np.mean(raw == raw.max())))
    if cnr < MIN_CONTRAST_TO_NOISE:
        return _fail((h, w), args, f"contrast is only {cnr:.1f} times the substrate noise", **diag)

    t = _edge_threshold(n) + threshold_offset
    mask = ndimage.binary_fill_holes(n > t)
    min_area = np.pi / 4.0 * min_diameter_px**2
    first, n_first = ndimage.label(mask)
    sizes = np.bincount(first.ravel(), minlength=n_first + 1)
    small = sizes < min_area
    small[0] = False
    mask &= ~small[first]
    diag |= dict(
        threshold_contrast_fraction=float(t),
        threshold_grey_level=float(grey0 + grey_scale * np.mean(substrate + t * contrast)),
        foreground_fraction=float(mask.mean()),
        n_small_removed=int(small.sum()),
    )
    if not mask.any():
        return _fail((h, w), args, "no region is larger than min_diameter_px", **diag)

    # bright spots that never reach the threshold: particles too small or faint to size
    faint, n_faint = ndimage.label(n > max(FAINT_LEVEL, 4.0 / cnr))
    seen = np.unique(faint[ndimage.binary_dilation(mask, iterations=2) | small[first]])
    spot_px = np.bincount(faint.ravel(), minlength=n_faint + 1)
    spot_px[seen] = 0
    diag["n_unresolved_features"] = int(np.sum(spot_px[1:] >= 3))

    labels, blobs = _split_touching(mask, split_neck_ratio)
    particles, pieces = [], {}
    for r in measure.regionprops(labels):
        if r.area < min_area:
            diag["n_small_removed"] += 1
            continue
        r0, c0, r1, c1 = r.bbox
        blob = int(blobs[tuple(r.coords[0])])
        pieces[blob] = pieces.get(blob, 0) + 1
        perimeter = measure.perimeter_crofton(r.image, directions=4)
        particles.append((blob, Particle(
            area_px2=float(r.area),
            equivalent_diameter_px=float(np.sqrt(4.0 * r.area / np.pi)),
            centroid_row_px=float(r.centroid[0]), centroid_col_px=float(r.centroid[1]),
            bbox_height_px=int(r1 - r0), bbox_width_px=int(c1 - c0),
            circularity=float(min(4.0 * np.pi * r.area / max(perimeter, 1e-9) ** 2, 1.0)),
            solidity=float(r.solidity),
            touches_border=bool(r0 == 0 or c0 == 0 or r1 == h or c1 == w),
            from_split_blob=False,
        )))  # fmt: skip
    out = tuple(
        Particle(**{**p.__dict__, "from_split_blob": pieces[blob] > 1}) for blob, p in particles
    )
    diag |= dict(n_blobs=len(pieces), n_split_blobs=sum(k > 1 for k in pieces.values()))
    status, reason = MEASURED, ""
    if diag["foreground_fraction"] > MAX_FOREGROUND:
        status, reason = AMBIGUOUS, "more than half the field is foreground; substrate and particles may be swapped"
    elif diag["saturated_fraction"] > MAX_SATURATED:
        status, reason = AMBIGUOUS, f"{diag['saturated_fraction']:.1%} of pixels are clipped at the top grey level"
    elif cnr < GOOD_CONTRAST_TO_NOISE:
        status, reason = AMBIGUOUS, f"contrast is only {cnr:.1f} times the substrate noise after smoothing"
    return ParticleSet(out, **diag, field_height_px=h, field_width_px=w, **args, status=status, reason=reason)
