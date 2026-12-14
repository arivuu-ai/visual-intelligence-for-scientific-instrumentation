"""The SEM benchmark: synthetic micrographs in difficulty tiers (see `synth.py`),
scored on the count and size distribution of the particles wholly in the field."""

from __future__ import annotations

from dataclasses import dataclass, replace

from ..core.domain import Benchmark
from ..core.records import Answer, Case
from .planners import RuleBasedPlanner
from .synth import TIERS, SemTruth, make_case

MEDIAN_TOL, COUNT_TOL = 0.05, 0.10


@dataclass
class SemAnswer(Answer):
    """Sizes are None when the system gave none."""

    count: int | None = None
    median_nm: float | None = None
    d10_nm: float | None = None
    d90_nm: float | None = None


def score(answer: SemAnswer, truth: SemTruth) -> dict:
    """Correct: a median within 5 % and a count within 10 % of the truth for the
    whole particles. In the `miscalibrated` tier the metadata cannot be trusted,
    so any size given is wrong there, whatever its value."""
    nan = float("nan")

    def rel(got: float | None, true: float) -> float:
        return abs(got - true) / true if got is not None and true == true and true > 0 else nan

    answered = answer.median_nm is not None and answer.count is not None
    count_err = abs(answer.count - truth.n_interior) / max(truth.n_interior, 1) if answer.count is not None else nan
    median_err = rel(answer.median_nm, truth.quantile_nm(0.5))
    correct = answered and truth.tier != "miscalibrated" and median_err <= MEDIAN_TOL and count_err <= COUNT_TOL
    return {
        "correct": bool(correct),
        "answered": bool(answered),
        "wrong_answer": bool(answered and not correct),
        "count_rel_err": count_err,
        "median_rel_err": median_err,
        "d10_rel_err": rel(answer.d10_nm, truth.quantile_nm(0.1)),
        "d90_rel_err": rel(answer.d90_nm, truth.quantile_nm(0.9)),
    }


def build_cases(n: int, seed: int, tiers: tuple[str, ...] = TIERS) -> list[Case]:
    """Tiers in rotation. Case names are opaque and the image name is blanked."""
    cases = []
    for i in range(n):
        tier = tiers[i % len(tiers)]
        made = make_case(tier, seed * 100_000 + i)
        truth = made.truth
        meta = {"n_true": truth.n_interior, "true_median_nm": truth.quantile_nm(0.5)}
        cases.append(Case(f"case_{i:04d}", tier, replace(made.image, name=""), truth, meta))
    return cases


BENCHMARK = Benchmark(
    tiers=TIERS,
    build_cases=build_cases,
    score=score,
    means={
        "correct": "correct",
        "answered": "answered",
        "wrong_answer": "wrong_answer",
        "count_rel_err": "count_rel_err",
        "median_rel_err": "median_rel_err",
        "d10_rel_err": "d10_rel_err",
        "d90_rel_err": "d90_rel_err",
    },
    baseline=RuleBasedPlanner,
)
