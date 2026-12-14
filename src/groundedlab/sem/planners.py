"""The rule-based planner: the no-model reference for the SEM domain."""

from __future__ import annotations

from typing import Any

from ..core.contract import Plan, Step

_CHECK = (
    "The drawn scale bar measures {{cal.bar_length_px:.4g}}, which at the metadata pixel size of "
    "{{cal.pixel_size_nm:.4g}} is {{cal.implied_bar_length_nm:.4g}} against a declared "
    "{{cal.declared_bar_length_nm:.4g}}, and the check returned the verdict {{cal.verdict}}."
)
_NO_BAR = (
    "The metadata declares no scale bar, so the pixel size of {{cal.pixel_size_nm:.4g}} could not be "
    "checked against the image."
)
_SIZES = (
    "{{dist.n_used}} whole particles have a median equivalent circular diameter of "
    "{{dist.median_diameter_nm:.3g}} ± {{dist.median_diameter_stderr_nm:.2g}}, with a lower decile of "
    "{{dist.d10_nm:.3g}}, an upper decile of {{dist.d90_nm:.3g}} and a standard deviation of "
    "{{dist.std_diameter_nm:.3g}}. Particles cut by the frame were left out, numbering "
    "{{dist.n_excluded_border}}."
)


class RuleBasedPlanner:
    check = _CHECK

    def plan(self, summary: dict[str, Any]) -> Plan:
        self.check = _CHECK if str(summary.get("scale_bar", "declared")).startswith("declared") else _NO_BAR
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
                "{{dist.threshold_sensitivity_median_fraction:.2g}}, and the particles stand out at "
                f"{{{{seg.contrast_to_noise:.3g}}}} times the substrate noise. {self.check}"
            )
        if status == "ambiguous":
            return (
                "A size distribution is given, but the solver does not commit to it: {{dist.reason}}. "
                f"Taken at face value, {_SIZES} Of the particles found, a fraction of "
                "{{dist.border_excluded_fraction:.2g}} touch the frame, a fraction of "
                "{{dist.split_fraction:.2g}} of those used were cut out of touching groups, and a fraction of "
                "{{dist.near_resolution_fraction:.2g}} of the features are near the resolution limit. "
                f"{self.check}"
            )
        return (
            "No particle size is reported: {{dist.reason}}. The segmentation found "
            "{{seg.n_particles}} bright regions, of which {{seg.n_touching_border}} touch the frame, at "
            f"{{{{seg.contrast_to_noise:.3g}}}} times the substrate noise. {self.check}"
        )
