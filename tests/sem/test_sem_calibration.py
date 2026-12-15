import numpy as np
import pytest
from handbuilt import disc_field, image, strip

from groundedlab.sem.solvers import check_calibration, find_info_strip

FIELD = disc_field((120, 240), [(40, 60, 12), (70, 150, 15)])


def test_bar_length_and_consistency():
    img = image(FIELD, strip(240, 50), pixel_size_nm=2.0, scale_bar_nm=100.0)
    cal = check_calibration(img)
    assert find_info_strip(img) == 120
    assert cal.bar_length_px == 50 and cal.strip_height_px == 24
    assert (cal.bar_row_px, cal.bar_col_px) == (120 + 14, 10)
    assert cal.implied_bar_length_nm == pytest.approx(100.0)
    assert cal.implied_pixel_size_nm == pytest.approx(2.0)
    assert (cal.status, cal.verdict) == ("measured", "consistent")


@pytest.mark.parametrize("pixel_size", [1.0, 1.8, 2.2, 4.0])
def test_mismatch_is_flagged(pixel_size):
    cal = check_calibration(image(FIELD, strip(240, 50), pixel_size_nm=pixel_size, scale_bar_nm=100.0))
    assert cal.verdict == "mismatch" and cal.status == "measured"
    assert cal.mismatch_fraction == pytest.approx(abs(50 * pixel_size - 100) / 100)
    assert "declares" in cal.reason


def test_one_pixel_of_bar_length_is_tolerated():
    cal = check_calibration(image(FIELD, strip(240, 51), pixel_size_nm=2.0, scale_bar_nm=100.0))
    assert cal.verdict == "consistent"


def test_no_declared_length_is_unchecked():
    cal = check_calibration(image(FIELD, strip(240, 50)))
    assert (cal.status, cal.verdict, cal.bar_length_px) == ("measured", "unchecked", 50)


def test_no_strip_abstains():
    cal = check_calibration(image(FIELD, scale_bar_nm=100.0))
    assert (cal.status, cal.verdict, cal.bar_length_px) == ("abstain", "unchecked", 0)


def test_strip_without_bar_abstains():
    cal = check_calibration(image(FIELD, np.zeros((24, 240)), scale_bar_nm=100.0))
    assert cal.status == "abstain" and "no scale bar" in cal.reason


def test_ticks_separator_and_short_marks_are_not_the_bar():
    s = strip(240, 50, bar_col=150)
    s[0:2, :] = 255  # separator line across the whole width
    s[10:20, 150:152] = s[10:20, 198:200] = 255  # end ticks
    for c in range(10, 90, 8):  # text-like marks
        s[6:14, c : c + 5] = 255
    img = image(FIELD, s, pixel_size_nm=2.0, scale_bar_nm=100.0)
    cal = check_calibration(img)
    assert find_info_strip(img) == 120
    assert (cal.bar_length_px, cal.bar_col_px, cal.status, cal.verdict) == (50, 150, "measured", "consistent")


def test_two_bars_are_ambiguous():
    s = strip(240, 50)
    s[4:8, 120:160] = 255
    cal = check_calibration(image(FIELD, s, pixel_size_nm=2.0, scale_bar_nm=100.0))
    assert cal.status == "ambiguous" and cal.bar_length_px == 50


def test_dark_bar_on_white_strip():
    cal = check_calibration(image(FIELD, strip(240, 50, level=255, bright=0), pixel_size_nm=2.0, scale_bar_nm=100.0))
    assert (cal.bar_length_px, cal.verdict) == (50, "consistent")


def test_declared_strip_height_overrides_detection():
    img = image(FIELD, strip(240, 50), scale_bar_nm=100.0, info_strip_rows=24)
    assert find_info_strip(img) == 120
    assert find_info_strip(image(FIELD, info_strip_rows=0)) == 120


def test_outputs_are_plain_values():
    cal = check_calibration(image(FIELD, strip(240, 50), scale_bar_nm=100.0))
    assert all(type(v) in (int, float, str) for v in vars(cal).values())


def zeiss_strip(width, bar_px, tick=4, rows=40):
    """White panel framed by black lines, dark bar with tall end ticks; the
    nominal length runs between the tick centres."""
    s = np.full((rows, width), 255.0)
    s[:2, :] = s[-2:, :] = 0
    s[20:24, 10 : 10 + bar_px + tick] = 0
    s[12:32, 10 : 10 + tick] = s[12:32, 10 + bar_px : 10 + bar_px + tick] = 0
    return s


def test_scan_lines_below_a_framed_strip():
    rng = np.random.default_rng(0)
    trailing = 60 + rng.normal(0, 3, (2, 240))
    img = image(FIELD, np.vstack([zeiss_strip(240, 50), trailing]), pixel_size_nm=2.0, scale_bar_nm=100.0)
    assert find_info_strip(img) == 120
    cal = check_calibration(img)
    assert cal.strip_height_px == 40
    assert (cal.bar_length_px, cal.verdict) == (50, "consistent")
    assert "tick" in cal.reason


def test_tick_centre_reading_does_not_hide_a_real_mismatch():
    cal = check_calibration(image(FIELD, zeiss_strip(240, 50), pixel_size_nm=2.4, scale_bar_nm=100.0))
    assert cal.verdict == "mismatch" and cal.bar_length_px == 54  # outer extent reported


def test_short_bar_is_found():
    s = np.zeros((24, 1000))
    s[14:16, 10:40] = 255  # 3 % of the width
    field = disc_field((120, 1000), [(40, 60, 12)])
    cal = check_calibration(image(field, s, pixel_size_nm=1.0, scale_bar_nm=30.0))
    assert (cal.bar_length_px, cal.verdict) == (30, "consistent")


def test_noisy_bottom_rows_are_not_a_strip():
    assert find_info_strip(image(FIELD)) == 120
