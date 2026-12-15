"""Cross-check of the drawn scale bar against the metadata.

The nominal bar length and the pixel size both come from the file header. The
solver measures only geometry: how many pixels long the bar is. It never
reads the label.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from ..types import ABSTAIN, AMBIGUOUS, MEASURED, CalibrationCheck, SemImage

MAX_STRIP_FRACTION = 0.3  # of the image height
MIN_BAR_FRACTION = 0.02  # of the image width (a 20 nm bar at 500 kX is 2.8 %)
MAX_BAR_FRACTION = 0.95  # longer than this is a border line, not a bar
MIN_BAR_ASPECT = 5.0  # length over thickness
RIVAL_RATIO = 0.6  # a second bar-like object this long relative to the first makes the bar ambiguous
STRIP_GAP_ROWS = 12  # rows of bar or text tolerated between flat strip rows
TRAILING_SCAN_ROWS = 4  # micrograph rows tolerated below the strip
FRAME_ROWS = 4  # a strip may be framed by lines this thick at another grey level
TICK_READING_TOLERANCE = 0.01  # agreement required of the tick-centre reading of the bar
MIN_STRIP_ROWS = 8  # fewer flat rows than this at the bottom are not a strip


def info_strip_span(image: SemImage) -> tuple[int, int]:
    """Rows [top, bottom) of the annotation strip; (h, h) if there is none.

    A strip is drawn digitally: most of each row sits at one grey level, with
    no pixel-to-pixel noise. The level may change from row to row (a white
    panel with a black frame line). Micrograph rows are not like that unless
    the substrate is clipped to pure black or white; pass `info_strip_rows`
    then. Up to TRAILING_SCAN_ROWS rows of micrograph below the strip are
    allowed: some instruments save the last scan lines under the panel.
    """
    px = image.pixels
    h = px.shape[0]
    if image.info_strip_rows is not None:
        return h - image.info_strip_rows, h
    x = px.astype(float)
    span = float(x.max() - x.min())
    integer = px.dtype.kind in "ui"
    close = 3.0 if integer else 0.01 * span
    level = np.median(x, axis=1)
    uniform = np.mean(np.abs(x - level[:, None]) <= close, axis=1) >= 0.6
    noiseless = np.mean(np.abs(np.diff(x, axis=1)) <= (0.0 if integer else 1e-4 * span), axis=1) >= 0.6
    flat = uniform & noiseless
    below = [r for r in range(h - 1, max(h - 1 - TRAILING_SCAN_ROWS, -1), -1) if flat[r]]
    if not below:
        return h, h
    bottom = below[0] + 1
    tol = 1.0 if integer else 0.005 * span
    ref = level[bottom - 1]  # the strip's grey level; a thin frame line at the bottom may differ
    top, gap = bottom - 1, 0
    for r in range(bottom - 1, -1, -1):
        if flat[r] and abs(level[r] - ref) > close and bottom - r <= FRAME_ROWS + 1:
            ref = level[r]
        if flat[r] and abs(level[r] - ref) <= close:
            top, gap = r, 0
        else:
            gap += 1
            if gap > STRIP_GAP_ROWS:
                break
    frame = 0
    while top > 0 and flat[top - 1] and frame < FRAME_ROWS:  # a frame line at another level on top
        top, frame = top - 1, frame + 1
    while top > 0 and np.ptp(px[top - 1].astype(float)) <= tol:
        top -= 1  # a full-width separator line directly above belongs to the strip
    if h - top > MAX_STRIP_FRACTION * h or bottom - top < MIN_STRIP_ROWS:
        return h, h
    return top, bottom


def find_info_strip(image: SemImage) -> int:
    """First row that is not micrograph: the top of the annotation strip
    (image height if there is none). Rows below the strip are left out too."""
    return info_strip_span(image)[0]


def _tick_width(part: np.ndarray, body: np.ndarray, length: float) -> float:
    """Mean width of the end ticks if the bar has one at each end, else 0.

    A tick is a run of columns at an end of the bar that reaches well above
    or below the bar's own thickness.
    """
    thick = int(body.sum())
    tall = part.sum(axis=0) > thick + 2
    edges = np.flatnonzero(np.diff(np.concatenate(([0], tall.astype(np.int8), [0]))))
    if len(edges) < 4:
        return 0.0
    starts, stops = edges[::2], edges[1::2]
    bar_cols = np.flatnonzero(part[np.flatnonzero(body)].any(axis=0))
    left, right = int(bar_cols[0]), int(bar_cols[-1]) + 1
    if starts[0] > left + 1 or stops[-1] < right - 1:
        return 0.0
    width = 0.5 * float((stops[0] - starts[0]) + (stops[-1] - starts[-1]))
    return width if width < 0.2 * length else 0.0


def _bars(strip: np.ndarray) -> list[tuple[float, int, int, float]]:
    """Bar-like objects in the strip as (length, row, col, tick width), longest
    first. `length` is the outer extent; with end ticks, the distance between
    the tick centres is `length - tick width`."""
    width = strip.shape[1]
    diff = np.abs(strip.astype(float) - float(np.median(strip)))
    if diff.max() <= 0:
        return []
    labels, n = ndimage.label(diff > 0.5 * diff.max())
    out = []
    for sl in ndimage.find_objects(labels):
        if sl[1].stop - sl[1].start < MIN_BAR_FRACTION * width:
            continue
        part = labels[sl] > 0
        runs = part.sum(axis=1)  # a bar row is one solid run; ticks and text are not
        solid = runs == np.array([_longest_run(r) for r in part])
        if not solid.any():
            continue
        longest = int(runs[solid].max())
        body = solid & (runs >= 0.9 * longest)
        length = float(np.median(runs[body]))
        if length < max(MIN_BAR_FRACTION * width, 8) or length > MAX_BAR_FRACTION * width:
            continue
        if length < MIN_BAR_ASPECT * int(body.sum()):
            continue
        row = sl[0].start + int(np.flatnonzero(body)[0])
        col = sl[1].start + int(np.argmax(part[np.flatnonzero(body)[0]]))
        out.append((length, row, col, _tick_width(part, body, length)))
    return sorted(out, reverse=True)


def _longest_run(row: np.ndarray) -> int:
    edges = np.flatnonzero(np.diff(np.concatenate(([0], row.astype(np.int8), [0]))))
    return int((edges[1::2] - edges[::2]).max()) if len(edges) else 0


def check_calibration(image: SemImage, tolerance_fraction: float = 0.03) -> CalibrationCheck:
    """Measure the scale bar in pixels and compare `bar_px * pixel_size_nm`
    with the declared bar length.

    tolerance_fraction: allowed relative disagreement, on top of one pixel of
    bar length. Safe range 0.01-0.05.
    """
    top, bottom = info_strip_span(image)
    h = image.pixels.shape[0]
    declared = float(image.scale_bar_nm or 0.0)
    px_nm = float(image.pixel_size_nm)

    def result(length, row, col, mismatch, verdict, status, reason):
        return CalibrationCheck(
            bar_length_px=float(length), bar_row_px=int(row), bar_col_px=int(col), strip_height_px=int(bottom - top),
            pixel_size_nm=px_nm, declared_bar_length_nm=declared, implied_bar_length_nm=float(length * px_nm),
            implied_pixel_size_nm=float(declared / length) if length and declared else 0.0,
            mismatch_fraction=float(mismatch), tolerance_fraction=float(tolerance_fraction),
            verdict=verdict, status=status, reason=reason,
        )  # fmt: skip

    if top >= h:
        return result(0, 0, 0, 0, "unchecked", ABSTAIN, "no info strip found at the bottom of the image")
    bars = _bars(image.pixels[top:bottom])
    if not bars:
        return result(0, 0, 0, 0, "unchecked", ABSTAIN, "no scale bar found in the info strip")
    length, row, col, tick = bars[0]
    row += top
    rival = len(bars) > 1 and bars[1][0] >= RIVAL_RATIO * length
    status = AMBIGUOUS if rival else MEASURED
    note = f"; a second bar-like object of {bars[1][0]:.0f} px is also present" if rival else ""
    if not declared:
        return result(length, row, col, 0, "unchecked", status, "bar measured; metadata declares no bar length" + note)
    mismatch = abs(length * px_nm - declared) / declared
    if tick:  # instruments differ on whether the nominal length runs to the outer edges or the tick centres
        inner = length - tick
        inner_mismatch = abs(inner * px_nm - declared) / declared
        # a second reading is a second chance to agree, so it must agree closely
        if inner_mismatch < mismatch and inner_mismatch <= TICK_READING_TOLERANCE + 1.0 / inner:
            length, mismatch = inner, inner_mismatch
            note = " (measured between the centres of the end ticks)" + note
    if mismatch <= tolerance_fraction + 1.0 / length:
        return result(length, row, col, mismatch, "consistent", status, "bar length agrees with the metadata" + note)
    reason = (
        f"bar is {length:.0f} px, which is {length * px_nm:.4g} nm at the metadata pixel size, "
        f"but the metadata declares a {declared:.4g} nm bar"
    )
    return result(length, row, col, mismatch, "mismatch", status, reason + note)
