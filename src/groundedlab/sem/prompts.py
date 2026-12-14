"""The SEM sentences of the prompts, and the narration field menu.

The scaffolding around them is in `core.vlm`.
"""

from __future__ import annotations

from ..core.domain import Prompts

# The task text is the same for every case, so the two metadata values of a
# case reach the model through the caption band that `render_image` adds under
# the micrograph (and through the read_metadata tool where tools exist).
TASK = (
    "The image is a scanning electron micrograph of particles on a substrate, with the "
    "instrument's annotation strip and scale bar at the bottom. The caption band under the "
    "strip is not part of the micrograph: it states the two values taken from the file "
    "metadata, the pixel size in nm per pixel and the declared length of the scale bar in "
    "nm. Report the number of particles that lie wholly inside the field of view (not cut "
    "by the frame; the strip is not part of the field), and the median, 10th percentile "
    "(d10) and 90th percentile (d90) of their equivalent circular diameter in nm. The "
    "metadata can be wrong, so check that the drawn scale bar agrees with it. Use status "
    "'measured' when the image supports these values, 'ambiguous' when you give values but "
    "a stated problem makes them doubtful (touching or very small particles, few particles, "
    "many cut by the frame, poor contrast), and 'abstain' when the image does not support a "
    "reliable answer; then give null for the count and the sizes and say why."
)

PLAN_INTRO = (
    "The image is a scanning electron micrograph of bright particles on a darker substrate, "
    "with the instrument's annotation strip and scale bar at the bottom and a caption band "
    "stating the metadata. The aim is the number of particles wholly inside the field of view "
    "and the distribution of their equivalent circular diameter in nanometres."
)

PLAN_GUIDANCE = (
    "The usual plan is a check_calibration step, a segment_particles step and a "
    "size_distribution step that refers to the segmentation, all with their defaults. "
    "size_distribution repeats the calibration check itself and abstains on a mismatch, so "
    "the separate step only makes the bar geometry available to the report. The defaults "
    "suit most images, and each argument steers the answer, so move one only for a reason "
    "visible in the image: a lower split_neck_ratio if elongated or faceted particles would "
    "be cut apart, a higher min_diameter_px if the substrate is covered in specks that are "
    "plainly not particles. Leave threshold_offset alone unless the outlines are visibly "
    "misplaced; the solver already tests how much the result depends on it."
)

# Per-status text for the narration prompt: (outcome, guidance).
STATUS_GUIDANCE = {
    "measured": (
        "the solver committed to a size distribution.",
        "Open with the result: how many whole particles were measured and their median "
        "equivalent circular diameter with its standard error, then the spread through the "
        "lower and upper deciles. Then say why the result deserves confidence, which rests on "
        "three things the solver checked: the drawn scale bar agrees with the pixel size in "
        "the metadata, the median barely moves when the threshold is perturbed, and enough "
        "particles were whole, well separated and well resolved. Mention how many particles "
        "the frame cut and that they were excluded. Close with the caveats a careful reader "
        "would want: the standard error reflects sampling of the particles in this field "
        "only, it includes neither the calibration of the instrument nor the choice of edge "
        "definition, and a single field of view may not represent the whole specimen.",
    ),
    "ambiguous": (
        "the solver produced a size distribution but did not commit to it, for the reason it "
        "states.",
        "Say in the opening sentence that the values are provisional, and give the solver's "
        "reason through its placeholder before any size. Then give the sizes as what the "
        "segmentation returned, not as the size of the particles. Use the diagnostics that "
        "match the reason to explain what the doubt means for the numbers: particles cut out "
        "of touching groups are sized up to an assumed boundary; particles only a few pixels "
        "across are sized coarsely and the finest are missed, which pushes the median and the "
        "lower decile up; a small count gives a wide sampling error; many particles cut by the "
        "frame bias the whole-particle sample towards small sizes; low contrast or a "
        "threshold-sensitive median means the outlines themselves are uncertain. Then say "
        "what would resolve it: higher magnification for small particles, more fields of view "
        "for few or frame-cut particles, a better dispersed specimen for touching ones, a "
        "slower scan or higher dose for contrast. Do not soften the doubt into a result.",
    ),
    "abstain": (
        "the solver declined to report particle sizes.",
        "State the abstention plainly at the start and give the solver's reason through its "
        "placeholder. Report what was established short of a size: what the scale bar check "
        "found, how many regions the segmentation found and how well they stand out. If the "
        "calibration verdict is a mismatch, explain that the drawn bar and the metadata "
        "disagree about the pixel size, that the image alone cannot say which is right, that "
        "every size in nanometres would inherit the error, and that the usual causes are an "
        "image resized or cropped after acquisition or a header copied from another image; "
        "the acquisition record or the original file would settle it. Otherwise name what "
        "would make the image measurable. Do not give a size, and do not convert pixel values "
        "into nanometres in words.",
    ),
    "none": (
        "no size distribution step was run, so no particle size can be reported.",
        "Report what the steps that were run found and say plainly that no size distribution "
        "was computed, so the reader does not mistake the report for a failed measurement.",
    ),
}

_CAL = (
    ("verdict", "", "outcome of the scale bar check as a word (consistent, mismatch or unchecked)"),
    ("bar_length_px", ".4g", "length of the drawn scale bar as measured in the image, in pixels"),
    ("pixel_size_nm", ".4g", "pixel size stated in the metadata, in nanometres per pixel"),
    ("declared_bar_length_nm", ".4g", "scale bar length stated in the metadata, in nanometres"),
    ("implied_bar_length_nm", ".4g", "measured bar length times the metadata pixel size, in nanometres"),
    ("mismatch_fraction", ".2g", "relative disagreement between implied and declared bar length, as a fraction"),
)
_SEG = (
    ("n_particles", "", "number of particles segmented, those cut by the frame included"),
    ("n_touching_border", "", "number of segmented particles cut by the frame"),
    ("n_split_blobs", "", "number of merged-looking regions that were cut into separate particles"),
    ("n_unresolved_features", "", "number of bright spots too small or faint to segment"),
    ("contrast_to_noise", ".3g", "particle to substrate contrast in units of the substrate noise"),
    ("foreground_fraction", ".2g", "fraction of the field covered by particles"),
)
_SIZES = (
    ("median_diameter_nm", ".3g", "median equivalent circular diameter, in nanometres"),
    ("median_diameter_stderr_nm", ".2g", "bootstrap standard error of that median, in nanometres"),
    ("mean_diameter_nm", ".3g", "mean equivalent circular diameter, in nanometres"),
    ("std_diameter_nm", ".3g", "standard deviation of the diameters, in nanometres"),
    ("d10_nm", ".3g", "lower decile of the diameters, in nanometres"),
    ("d90_nm", ".3g", "upper decile of the diameters, in nanometres"),
)
_COUNTS = (
    ("n_used", "", "number of whole particles the statistics are over"),
    ("n_excluded_border", "", "number of particles left out because the frame cuts them"),
)
_CHECKS = (
    ("threshold_sensitivity_median_fraction", ".2g",
     "relative change of the median when the threshold is perturbed, as a fraction"),
    ("calibration_verdict", "", "outcome of the scale bar check as a word"),
)  # fmt: skip
_DOUBTS = (
    ("reason", "", "the solver's own statement of why it did not commit"),
    ("n_excluded_small", "", "number of particles left out as too small to size"),
    ("border_excluded_fraction", ".2g", "fraction of the particles found that the frame cuts"),
    ("border_bias_fraction", ".2g",
     "relative shift of the median when corrected for the particles the frame cuts, as a fraction"),
    ("split_fraction", ".2g", "fraction of the particles used that were cut out of touching groups"),
    ("low_solidity_fraction", ".2g", "fraction of the particles used whose outline is concave, so possibly merged"),
    ("near_resolution_fraction", ".2g", "fraction of the features found that are too few pixels across to size"),
    ("shape_outlier_fraction", ".2g", "fraction of the particles used that are far less round than the rest"),
    ("threshold_sensitivity_count_fraction", ".2g",
     "relative change of the particle count when the threshold is perturbed, as a fraction"),
    ("contrast_to_noise", ".3g", "particle to substrate contrast in units of the substrate noise"),
)  # fmt: skip


def field_menu(available_fields: list[str], status: str) -> list[tuple[str, str, str]]:
    """The fields worth narrating for this status, as (name, format spec, meaning).
    Sizes are not offered on an abstention: the solver zeroes them."""
    names = set(available_fields)
    menu: list[tuple[str, str, str]] = []

    def offer(step: str, rows: tuple[tuple[str, str, str], ...]) -> None:
        menu.extend((f"{step}.{leaf}", spec, meaning) for leaf, spec, meaning in rows if f"{step}.{leaf}" in names)

    for name in sorted(names):
        step, _, leaf = name.rpartition(".")
        if leaf == "n_used":  # a size_distribution step
            if status == "measured":
                offer(step, _COUNTS + _SIZES + _CHECKS)
            elif status == "ambiguous":
                offer(step, _DOUBTS[:1] + _COUNTS + _SIZES + _CHECKS + _DOUBTS[1:])
            else:
                offer(step, _DOUBTS[:1] + _COUNTS + _CHECKS + _DOUBTS[1:])
        elif leaf == "verdict":  # a check_calibration step
            offer(step, _CAL)
        elif leaf == "segmentation_status":  # a segment_particles step
            offer(step, _SEG)
    return menu


PROMPTS = Prompts(
    task=TASK,
    plan_intro=PLAN_INTRO,
    plan_guidance=PLAN_GUIDANCE,
    example_ids=("cal", "seg", "dist"),
    report="a particle sizing report for a materials scientist",
    analysis="A scale bar check, a particle segmentation and a size distribution analysis have already been run",
    unit_note="nm after sizes, px after lengths in pixels and the unit of the pixel size; fractions are printed as plain fractions with no unit",
    voice="a careful electron microscopist",
    status_guidance=STATUS_GUIDANCE,
    excluded_notation=(
        'percentile names written with digits (write "lower decile", "median", "upper decile")',
        "magnifications and accelerating voltages",
    ),
    things="quantities",
    image_word="micrograph",
)
