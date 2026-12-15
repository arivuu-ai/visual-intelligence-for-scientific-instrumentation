"""The XRD benchmark: synthetic cubic patterns in difficulty tiers (see `synth.py`),
scored on peak positions and on the cell."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..core.domain import Benchmark
from ..core.records import Case
from .planners import RuleBasedPlanner
from .synth import OPT_IN_TIERS, TIERS, Truth, make_pattern
from .types import Pattern


@dataclass
class Answer:
    peak_positions: list[float]
    status: str  # indexed | ambiguous | abstain
    candidates: list[tuple[str, float]]  # (lattice, a), ranked
    text: str
    traceable_values: list[str]  # formatted numbers backed by a solver record
    # The same values keyed by solver field name, when known: makes matching unit-aware.
    traceable_fields: dict[str, Any] | None = None


def score(answer: Answer, truth: Truth, match_tol: float = 0.05) -> dict:
    """Peak and cell metrics; the core adds status and traceability."""
    found, true = np.array(answer.peak_positions), np.array(truth.line_positions)
    if len(found) and len(true):
        dist = np.abs(found[:, None] - true[None, :])
        hit_true = dist.min(axis=0) <= match_tol
        hit_found = dist.min(axis=1) <= match_tol
        pos_err = float(dist.min(axis=1)[hit_found].mean()) if hit_found.any() else float("nan")
    else:
        hit_true, hit_found, pos_err = np.zeros(len(true), bool), np.zeros(len(found), bool), float("nan")

    def ok(c: tuple[str, float]) -> bool:
        return c[0] == truth.lattice and abs(c[1] - truth.a) / truth.a < 2e-3

    top1 = bool(answer.candidates) and ok(answer.candidates[0])
    return {
        "peak_recall": float(hit_true.mean()) if len(true) else float("nan"),
        # Same, at a tolerance a careful human reading the plot could meet.
        "peak_recall_loose": float((dist.min(axis=0) <= 0.5).mean())
        if len(found) and len(true)
        else 0.0,
        "peak_precision": float(hit_found.mean()) if len(found) else float("nan"),
        "peak_pos_mae_deg": pos_err,
        "top1_correct": top1,
        "topk_correct": any(ok(c) for c in answer.candidates),
        "a_abs_err": abs(answer.candidates[0][1] - truth.a) if top1 else float("nan"),
    }


def build_cases(
    n: int, seed: int, tiers: tuple[str, ...] = TIERS
) -> list[tuple[Pattern, Truth]]:
    """Tiers and lattice centrings in rotation; structure, cell and noise drawn from the seed.

    Case names are opaque: the planner sees the name, so it must not carry the answer.
    Opt-in tiers (`realistic`) are used only when asked for by name: the full
    list, which is what the benchmark passes when no tiers are given, means the
    default rotation, so its numbers do not move.
    """
    if tuple(tiers) == TIERS + OPT_IN_TIERS:
        tiers = TIERS
    rng = np.random.default_rng(seed)
    cases = []
    for i in range(n):
        cases.append(
            make_pattern(
                tiers[i % len(tiers)],
                rng,
                lattice="PIF"[(i // len(tiers)) % 3],
                noise=float(rng.choice([0.005, 0.02, 0.05])),
                name=f"case_{i:04d}",
            )
        )
    return cases


def as_cases(pairs: list[tuple[Pattern, Truth]]) -> list[Case]:
    return [
        Case(
            pattern.name,
            truth.tier,
            pattern,
            truth,
            {"structures": [f"{p.prototype}:{p.lattice}:{p.a:.4f}" for p in truth.phases]},
        )
        for pattern, truth in pairs
    ]


def _real(quality: str) -> list[Case]:
    from .datasets import load_real_cases

    return as_cases(load_real_cases(quality=quality))


BENCHMARK = Benchmark(
    tiers=TIERS + OPT_IN_TIERS,
    build_cases=lambda n, seed, tiers: as_cases(build_cases(n, seed, tiers)),
    score=score,
    means={
        "peak_recall": "peak_recall",
        "peak_recall_loose": "peak_recall_loose",
        "peak_precision": "peak_precision",
        "peak_pos_mae_deg": "peak_pos_mae_deg",
        "top1_correct": "top1_correct",
        "topk_correct": "topk_correct",
        "a_mae_angstrom": "a_abs_err",
    },
    baseline=RuleBasedPlanner,
    correct="top1_correct",
    datasets={"reference": lambda: _real("reference"), "all": lambda: _real("all")},
)
