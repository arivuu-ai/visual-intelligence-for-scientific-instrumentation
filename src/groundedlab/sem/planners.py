"""The rule-based planner: the no-model reference for the SEM domain.

Format specs are all `f`. The renderer keeps three significant figures
whatever is asked, but with `g` it strips trailing zeros, and a value printed
as a bare small integer is no longer matched to its solver field by the
traceability check."""

from __future__ import annotations

from typing import Any

from ..core.contract import Plan, Step

_CHECK = (
    "The drawn scale bar measures {{cal.bar_length_px:.0f}}, which at the metadata pixel size of "
    "{{cal.pixel_size_nm:.3f}} is {{cal.implied_bar_length_nm:.0f}} against a declared "
    "{{cal.declared_bar_length_nm:.0f}}, and the check returned the verdict {{cal.verdict}}."
)
_SIZES = (
    "{{dist.n_used}} whole particles have a median equivalent circular diameter of "
    "{{dist.median_diameter_nm:.0f}} ± {{dist.median_diameter_stderr_nm:.0f}}, with a lower decile of "
    "{{dist.d10_nm:.0f}}, an upper decile of {{dist.d90_nm:.0f}} and a standard deviation of "
    "{{dist.std_diameter_nm:.0f}}. Particles cut by the frame were left out, numbering "
    "{{dist.n_excluded_border}}."
)


class RuleBasedPlanner:
    def plan(self, summary: dict[str, Any]) -> Plan:
        return Plan(
            (
                Step("cal", "check_calibration"),
                Step("seg", "segment_particles"),
                Step("dist", "size_distribution", {"particles": "$seg"}),
            )
        )

    def narrate(self, available_fields: list[str], status: str) -> str:
        if status == "measured":
            return (
                f"{_SIZES} Moving the threshold by a small step changes the median by a fraction of "
                "{{dist.threshold_sensitivity_median_fraction:.3f}}, and the particles stand out at "
                f"{{{{seg.contrast_to_noise:.1f}}}} times the substrate noise. {_CHECK}"
            )
        if status == "ambiguous":
            return (
                "A size distribution is given, but the solver does not commit to it: {{dist.reason}}. "
                f"Taken at face value, {_SIZES} Of the particles found, a fraction of "
                "{{dist.border_excluded_fraction:.3f}} touch the frame, a fraction of "
                "{{dist.split_fraction:.3f}} of those used were cut out of touching groups, and a fraction of "
                "{{dist.near_resolution_fraction:.3f}} of the features are near the resolution limit. "
                f"{_CHECK}"
            )
        return (
            "No particle size is reported: {{dist.reason}}. The segmentation found "
            "{{seg.n_particles}} bright regions, of which {{seg.n_touching_border}} touch the frame, at "
            f"{{{{seg.contrast_to_noise:.1f}}}} times the substrate noise. {_CHECK}"
        )
