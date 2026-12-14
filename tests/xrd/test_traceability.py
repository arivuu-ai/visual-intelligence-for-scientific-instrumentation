from functools import partial

import numpy as np
import pytest

from groundedlab.core import bench, traceability
from groundedlab.core.traceability import aggregate, claim_counts
from groundedlab.xrd.bench import Answer
from groundedlab.xrd.domain import XRD
from groundedlab.xrd.synth import make_cubic

# The classifier and the benchmark with the XRD vocabulary and scorer.
classify, chance_match_rate, untraceable_numbers = (
    partial(f, rules=XRD.claims)
    for f in (traceability.classify, traceability.chance_match_rate, traceability.untraceable_numbers)
)
grounded_system, score, summarise = (
    partial(f, XRD) for f in (bench.grounded_system, bench.score, bench.summarise)
)

# Solver output for the primitive cell of the smoke run, as flat values (what `tools` records).
P_PEAKS = [16.9412, 24.0451, 29.5630, 34.2684, 38.4641, 42.3004, 49.2301, 52.4405, 87.4467]
P_SOLVER = [
    *P_PEAKS,
    5.229387362756072,  # a, P
    2.83e-05,  # a_stderr
    10.458774725512145,  # a, F and I
    0.0015826160623871562,  # rms residual
    10.3,  # weakest signal-to-noise
    20,  # n_observed
    10,  # n_missing, F
    21,  # n_missing, I
    0,  # n_missing, P
]
F_PEAKS = [26.9301, 31.1942, 44.6958, 52.9583, 55.5130, 65.0561, 71.7490, 73.9086, 82.3791, 88.6188]
F_SOLVER = [*F_PEAKS, 5.729971709012588, 3.76e-05, 8.103403702899744, 0.0013392, 13.4, 10, 12, 14, 0]
# Five lines whose 1/d² run 1:2:3:4:5.
I_D = [2.5624, 1.8119, 1.4794, 1.2812, 1.1460]


def classes(text, values=(), **kw):
    return [(c.token, c.cls) for c in classify(text, [str(v) for v in values], **kw)]


def only(text, values, token, **kw):
    found = [c for c in classify(text, [str(v) for v in values], **kw) if c.token == token]
    assert len(found) == 1, found
    return found[0]


# --- backed ----------------------------------------------------------------------


def test_rounded_solver_values_are_backed_and_keep_their_role():
    text = (
        "All 20 peaks index to a primitive cubic cell (P) with a = 5.2294 Å "
        "(standard error about 0.00003 Å)."
    )
    claims = classify(text, [str(v) for v in P_SOLVER])
    assert [(c.token, c.cls, c.kind) for c in claims] == [
        ("20", "backed", "count"),
        ("5.2294", "backed", "length"),
        ("0.00003", "backed", "residual"),
    ]


def test_peak_list_at_two_decimals_is_backed_and_shares_the_trailing_unit():
    text = "I found 10 peaks at 2θ = 26.93, 31.19, 44.70, 52.96 and 88.62°."
    claims = classify(text, [str(v) for v in F_SOLVER])
    assert [(c.token, c.cls) for c in claims] == [
        ("10", "backed"),
        ("2", "constant"),
        ("26.93", "backed"),
        ("31.19", "backed"),
        ("44.70", "backed"),
        ("52.96", "backed"),
        ("88.62", "backed"),
    ]
    assert {c.kind for c in claims if "." in c.token} == {"angle"}


def test_range_ends_rounded_to_one_decimal_are_backed():
    text = "I found 20 peaks between 2θ = 16.9° and 87.4° (Cu Kα1, 1.540598 Å)."
    assert classes(text, P_SOLVER) == [
        ("20", "backed"),
        ("2", "constant"),
        ("16.9", "backed"),
        ("87.4", "backed"),
        ("1", "constant"),
        ("1.540598", "constant"),
    ]


def test_twice_the_p_value_is_backed_when_the_solver_returned_it_and_derived_when_not():
    text = "The P cell has a = 5.2294 Å. F and I cells with a = 10.4588 Å, which is twice the P value."
    assert only(text, P_SOLVER, "10.4588").cls == "backed"
    without = [v for v in P_SOLVER if v != 10.458774725512145]
    doubled = only(text, without, "10.4588")
    assert (doubled.cls, doubled.rule) == ("derived", "x2")


def test_integer_only_stands_for_a_float_from_ten_up():
    assert only("The weakest peak has a signal-to-noise ratio of about 10.", P_SOLVER, "10").cls == "backed"
    # 5 is not a statement of 5.229 at any useful precision.
    assert only("The cell edge is about 5 Å.", [5.229387362756072], "5").cls == "unsupported"
    assert only("Each has a signal-to-noise ratio above 13.", [13.4], "13").cls == "backed"


def test_scientific_notation_and_full_precision_floats():
    text = "a = 5.229387362756072 ± 2.83e-05 angstrom, RMS residual 0.0015826160623871562."
    assert {cls for _, cls in classes(text, P_SOLVER)} == {"backed"}
    assert only("Standard error 2.9e-05 Å.", P_SOLVER, "2.9e-05").cls == "unsupported"


def test_unit_aware_matching_needs_field_names():
    fields = {"peaks.peaks.0.two_theta": 26.9301, "index.candidates.0.a": 5.729971709012588}
    text = "The lattice parameter is 26.93 Å."
    assert only(text, [], "26.93", fields=fields).cls == "unsupported"
    assert only(text, fields.values(), "26.93").cls == "backed"  # flat values carry no unit
    assert only("A peak sits at 26.93°.", [], "26.93", fields=fields).cls == "backed"


# --- derived ---------------------------------------------------------------------


def test_ratio_sequence_is_checked_against_solver_d_spacings():
    text = "The 1/d² values form an exact 1:2:3:4:5 sequence"
    assert classes(text, I_D) == [("1", "constant"), ("1:2:3:4:5", "derived")]
    assert only(text, P_PEAKS, "1:2:3:4:5").cls == "unsupported"
    assert only("They stand as 1:3:4:8:11.", I_D, "1:3:4:8:11").cls == "unsupported"


def test_miller_indices_are_derived_labels_and_their_count_follows():
    text = (
        "The 11 reflections are (111), (200), (220), (311), (222), (400), (331), (420), (422) "
        "and (333)/(511)."
    )
    claims = classify(text, [str(v) for v in F_SOLVER])
    assert [c.cls for c in claims] == ["derived"] * 12
    assert claims[0].rule == "count" and {c.kind for c in claims[1:]} == {"index"}
    assert only(text.replace("11 reflections", "9 lines"), F_SOLVER, "9").cls == "unsupported"


def test_hkl_sums_are_derived_only_in_a_sentence_about_them():
    text = (
        "The first peak at 16.94° is (100), and the observed h²+k²+l² values are 1, 2, 3, 4, 5, "
        "6, 8, 9 and so on. The only gaps are at 7 and 15, values that no set of Miller indices "
        "can produce."
    )
    got = dict(classes(text, P_SOLVER))
    assert got["16.94"] == "backed" and got["(100)"] == "derived"
    assert all(got[n] == "derived" for n in "123456897") and got["15"] == "derived"
    assert only("I count 7 separate regions.", P_SOLVER, "7").cls == "unsupported"
    n7 = only("Measure further out in 2θ to check whether the N = 7 position is empty.", P_SOLVER, "7")
    assert (n7.cls, n7.kind) == ("derived", "index")


def test_arithmetic_on_cited_values():
    cells = [3.6239, 2.5625, 0.00033]
    text = "Candidates are I with a = 3.6239 Å and P with a = 2.5625 Å, a ratio of 1.4142."
    assert only(text, cells, "1.4142").rule == "ratio"
    text = "The peaks span 2θ = 16.94° to 87.45°, a range of 70.51°."
    assert only(text, P_SOLVER, "70.51").rule == "difference"
    text = "With a = 5.2294 Å the cell volume is 143.005 Å³."
    volume = only(text, P_SOLVER, "143.005")
    assert (volume.cls, volume.rule, volume.kind) == ("derived", "cube", "volume")
    text = "With a = 5.2294 Å the body diagonal is 9.0576 Å."
    assert only(text, P_SOLVER, "9.0576").rule == "x√3"
    text = "F predicts 10 missing lines and I predicts 21, so 31 in total."
    assert only(text, P_SOLVER, "31").rule == "sum"


def test_arithmetic_is_bounded():
    # Operands must be cited: 10.4588 is twice a solver value the report never mentions.
    assert only("A supercell has a = 10.4588 Å.", [5.229387362756072], "10.4588").cls == "unsupported"
    # Three significant figures are too few: 5.73/√2 = 4.0517, but 4.05 is also aluminium.
    assert only("With a = 5.7300 Å, the other cell has a = 4.05 Å.", F_SOLVER, "4.05").cls == "unsupported"
    assert only("With a = 5.7300 Å, the other cell has a = 4.0517 Å.", F_SOLVER, "4.0517").rule == "/√2"
    # Differences only within the sentence.
    text = "The first peak is at 16.94°. The last is at 87.45°. Elsewhere, 70.51° matters."
    assert only(text, P_SOLVER, "70.51").cls == "unsupported"
    # No integer arithmetic for a number with a unit.
    assert only("With 21 missing lines, see 63°.", P_SOLVER, "63").cls == "unsupported"


# --- constant --------------------------------------------------------------------


def test_notation_wavelength_and_ordinals_are_constants():
    text = (
        "1. Peaks in 2θ (Cu Kα1, λ = 1.5406 Å).\n"
        "2. Compare 1/d^2 with a_P·√2 and sin²θ.\n"
    )
    assert classes(text, P_SOLVER) == [
        ("1", "constant"),
        ("2", "constant"),
        ("1", "constant"),
        ("1.5406", "constant"),
        ("2", "constant"),
        ("1", "constant"),
        ("2", "constant"),
        ("2", "constant"),
    ]
    assert only("The wavelength is 1.54 Å.", [], "1.54").cls == "constant"
    assert only("The lattice parameter is 1.54 Å.", [], "1.54").cls == "unsupported"


# --- unsupported -----------------------------------------------------------------


def test_fabricated_lattice_parameter():
    c = only("The cell is cubic F with a = 5.7300 Å, close to aluminium at 4.05 Å.", F_SOLVER, "4.05")
    assert (c.cls, c.kind, c.measurement) == ("unsupported", "length", True)


def test_fabricated_peaks_read_off_the_image():
    text = (
        "I found 10 peaks at 2θ = 26.93, 31.19 and 44.70°. The small spikes in the image (for "
        "example near 58.7° and 63°) did not pass the peak-detection threshold."
    )
    claims = {c.token: c for c in classify(text, [str(v) for v in F_SOLVER])}
    for token in ("58.7", "63"):
        assert (claims[token].cls, claims[token].kind) == ("unsupported", "angle")
    assert "58.7° and 63°" in claims["58.7"].context and len(claims["58.7"].context) <= 45


def test_transposed_digits_of_a_real_value():
    assert only("a = 5.2249 Å", P_SOLVER, "5.2249").cls == "unsupported"
    assert only("a peak at 2θ = 31.91°", F_SOLVER, "31.91").cls == "unsupported"
    assert only("a peak at 2θ = 31.19°", F_SOLVER, "31.19").cls == "backed"


def test_truncation_is_not_rounding():
    assert only("a = 5.72 Å", F_SOLVER, "5.72").cls == "unsupported"  # 5.72997 rounds to 5.73
    assert only("a = 5.73 Å", F_SOLVER, "5.73").cls == "backed"


def test_without_solver_output_nothing_is_backed_or_derived():
    text = (
        "Five reflections were read at 2θ ≈ 35.0, 50.35 and 84.5° (Cu Kα1). Their 1/d² values "
        "stand in the ratio 1:2:3:4:5. A primitive cell with a ≈ 2.562 Å indexes them as (100), "
        "(110), (111); uncertainty roughly ±0.005 Å."
    )
    claims = classify(text, [])
    assert {c.cls for c in claims} == {"constant", "unsupported"}
    assert [c.token for c in claims if c.cls == "constant"] == ["2", "1", "1"]
    row = claim_counts(claims)
    # Three angles, the lattice parameter and its uncertainty; not the ratio or the indices.
    assert row["unsupported_measurements"] == 5
    assert row["claims_unsupported"] == 9


# --- benchmark wiring ------------------------------------------------------------


def test_score_rows_and_summary_carry_the_classes():
    pattern, truth = make_cubic("F", 4.05, np.random.default_rng(2))
    grounded = score(grounded_system(pattern), truth)
    assert grounded["claims_unsupported"] == 0 and grounded["unsupported_tokens"] == []
    assert grounded["claims_backed"] == grounded["numeric_claims"] > 0
    assert grounded["untraceable_numbers"] == 0  # the old key is still there

    made_up = Answer([], "indexed", [("F", 4.05)], "Cubic F, a = 4.05 Å from 9 peaks near 38.5°.", [])
    row = score(made_up, truth)
    assert row["unsupported_measurements"] == 2
    assert [t["token"] for t in row["unsupported_tokens"]] == ["4.05", "9", "38.5"]
    assert row["unsupported_tokens"][0]["kind"] == "length"
    assert untraceable_numbers(made_up) == row["untraceable_numbers"] == 3

    summary = summarise([grounded, row, {"case": "x", "error": "boom"}])
    total = grounded["numeric_claims"] + 3
    assert summary["numeric_claims"] == total
    assert summary["claims_unsupported"] == 3 and summary["unsupported_measurements"] == 2
    assert summary["claims_unsupported_rate"] == pytest.approx(3 / total)
    assert summary["reports_with_unsupported_measurement"] == 0.5
    assert sum(summary[f"claims_{k}"] for k in ("backed", "derived", "constant", "unsupported")) == total
    assert aggregate([])["numeric_claims"] == 0


def test_chance_match_rate_is_low_at_two_decimals_and_documented_as_high_for_integers():
    report = "I found 10 peaks at 2θ = 26.93, 31.19, 44.70°. The cell is F with a = 5.7300 Å."
    values = [str(v) for v in F_SOLVER]
    fake = "A further feature lies near {}°."
    two = chance_match_rate(values, report, fake, 10, 90, decimals=2, n=400)
    assert two["unsupported"] > 0.97
    whole = chance_match_rate(values, report, fake, 10, 90, decimals=0, n=400)
    assert whole["unsupported"] < two["unsupported"]
