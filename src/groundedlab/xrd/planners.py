"""Planners. The rule-based one is the no-model reference; a VLM planner
implements the same `contract.Planner` protocol."""

from __future__ import annotations

from typing import Any

from ..core.contract import Plan, Step


class RuleBasedPlanner:
    def plan(self, summary: dict[str, Any]) -> Plan:
        return Plan(
            (
                Step("peaks", "find_peaks"),
                Step("index", "index_cubic", {"peaks": "$peaks"}),
            )
        )

    def narrate(self, available_fields: list[str], status: str) -> str:
        head = "Found {{peaks.peaks.count}} peaks (noise sigma {{peaks.noise_sigma:.3g}}). "
        if status == "abstain":
            return head + "No cubic indexing is reported: {{index.reason}}."
        body = (
            "Best cubic cell: lattice {{index.candidates.0.lattice}}, "
            "a = {{index.candidates.0.a:.4f}} ± {{index.candidates.0.a_stderr:.4f}} Å, "
            "RMS residual {{index.candidates.0.rms_residual:.3f}}° in angle, "
            "{{index.candidates.0.n_missing}} allowed reflections unobserved. "
        )
        if status == "ambiguous" and "index.candidates.1.a" in available_fields:
            body += (
                "The solver did not commit to it: {{index.reason}}. The next candidate is "
                "lattice {{index.candidates.1.lattice}} with "
                "a = {{index.candidates.1.a:.4f}} Å "
                "(RMS {{index.candidates.1.rms_residual:.3f}}°)."
            )
        return head + body
