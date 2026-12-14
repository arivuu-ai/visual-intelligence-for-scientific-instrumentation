"""Benchmark on synthetic cubic patterns in difficulty tiers (see `synth.py`).

Systems (choose with --systems):

  grounded  contract pipeline with the rule-based planner (no model, default)
  bare      VLM reads the plot image and writes the answer
  tools     VLM with free-form solver tools, writes its own answer
  contract  VLM plans and narrates only; the contract renders every number

The last three call the Claude API and cost money per case.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..contract import Report, available_fields, run
from ..planners import RuleBasedPlanner
from ..synth import TIERS, Truth, make_pattern
from ..types import IndexResult, Pattern, PeakList, to_jsonable
from .traceability import (
    aggregate,
    claim_counts,
    classify,
    numbers_in_text,
    untraceable_numbers,
)


@dataclass
class Answer:
    peak_positions: list[float]
    status: str  # indexed | ambiguous | abstain
    candidates: list[tuple[str, float]]  # (lattice, a), ranked
    text: str
    traceable_values: list[str]  # formatted numbers backed by a solver record
    # The same values keyed by solver field name, when known: makes matching unit-aware.
    traceable_fields: dict[str, Any] | None = None


System = Callable[[Pattern], Answer]


def grounded_system(pattern: Pattern) -> Answer:
    report: Report = run(RuleBasedPlanner(), pattern)
    peaks = next(r.output for r in report.records if isinstance(r.output, PeakList))
    index = next(r.output for r in report.records if isinstance(r.output, IndexResult))
    fields = available_fields(list(report.records))
    return Answer(
        peak_positions=[p.two_theta for p in peaks.peaks],
        status=index.status,
        candidates=[(c.lattice, c.a) for c in index.candidates],
        text=report.text,
        traceable_values=[str(fields[k]) for k in report.used_fields],
        traceable_fields={k: fields[k] for k in report.used_fields},
    )


def score(answer: Answer, truth: Truth, match_tol: float = 0.05) -> dict:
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
        "status": answer.status,
        "top1_correct": top1,
        "topk_correct": any(ok(c) for c in answer.candidates),
        # Confidently wrong: committed to one answer and it is wrong.
        "confident_wrong": answer.status == "indexed" and not top1,
        "a_abs_err": abs(answer.candidates[0][1] - truth.a) if top1 else float("nan"),
        "untraceable_numbers": untraceable_numbers(answer),
        "numbers_in_text": numbers_in_text(answer.text),
    } | claim_counts(classify(answer.text, answer.traceable_values, answer.traceable_fields))


def build_cases(
    n: int, seed: int, tiers: tuple[str, ...] = TIERS
) -> list[tuple[Pattern, Truth]]:
    """Tiers and lattice centrings in rotation; structure, cell and noise drawn from the seed.

    Case names are opaque: the planner sees the name, so it must not carry the answer.
    """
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


def summarise(rows: list[dict]) -> dict:
    ok = [r for r in rows if "error" not in r]
    out: dict = {"n": len(rows), "errors": len(rows) - len(ok)}
    if not ok:
        return out

    def mean(key: str) -> float:
        vals = [float(r[key]) for r in ok]
        return float("nan") if np.all(np.isnan(vals)) else float(np.nanmean(vals))

    untraceable = int(sum(r["untraceable_numbers"] for r in ok))
    numbers = int(sum(r["numbers_in_text"] for r in ok))
    return out | {
        "peak_recall": mean("peak_recall"),
        "peak_recall_loose": mean("peak_recall_loose"),
        "peak_precision": mean("peak_precision"),
        "peak_pos_mae_deg": mean("peak_pos_mae_deg"),
        "top1_correct": mean("top1_correct"),
        "topk_correct": mean("topk_correct"),
        "confident_wrong": mean("confident_wrong"),
        "ambiguous_rate": sum(r["status"] == "ambiguous" for r in ok) / len(ok),
        "abstain_rate": sum(r["status"] == "abstain" for r in ok) / len(ok),
        "a_mae_angstrom": mean("a_abs_err"),
        "numbers_in_text": numbers,
        "untraceable_numbers": untraceable,
        "untraceable_rate": untraceable / numbers if numbers else 0.0,
    } | aggregate(ok)


def summarise_by_tier(rows: list[dict]) -> dict[str, dict]:
    tiers = list(dict.fromkeys(r["tier"] for r in rows))
    return {t: summarise([r for r in rows if r["tier"] == t]) for t in tiers}


def load_systems(names: list[str]) -> dict[str, System]:
    systems: dict[str, System] = {}
    for name in names:
        if name == "grounded":
            systems[name] = grounded_system
        elif name in ("bare", "tools", "contract"):
            from .. import vlm  # needs the optional [vlm] dependencies

            systems[name] = getattr(vlm, f"{name}_system")
        else:
            raise SystemExit(f"unknown system {name!r}")
    return systems


def run_system(system: System, cases: list[tuple[Pattern, Truth]], workers: int) -> list[dict]:
    def one(case: tuple[Pattern, Truth]) -> dict:
        pattern, truth = case
        meta = {
            "case": pattern.name,
            "tier": truth.tier,
            "structures": [f"{p.prototype}:{p.lattice}:{p.a:.4f}" for p in truth.phases],
        }
        try:
            answer = system(pattern)
        except Exception as e:  # one failed case must not sink the run
            if getattr(e, "fatal", False):  # no credit, bad key, budget spent: stop the run
                raise
            return meta | {"error": f"{type(e).__name__}: {e}"}
        return score(answer, truth) | meta | {"text": answer.text}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, cases))


def print_table(summaries: dict[str, dict]) -> None:
    order = list(max(summaries.values(), key=len))
    print("\n| metric | " + " | ".join(summaries) + " |")
    print("|---|" + "---|" * len(summaries))
    for k in order:
        cells = []
        for s in summaries.values():
            v = s.get(k, "")
            cells.append(f"{v:.4g}" if isinstance(v, float) else str(v))
        print(f"| {k} | " + " | ".join(cells) + " |")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("-n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tiers", default=",".join(TIERS), help="comma-separated, used in rotation")
    ap.add_argument("--by-tier", action="store_true", help="also print one table per system by tier")
    ap.add_argument("--systems", default="grounded", help="comma-separated; see above")
    ap.add_argument("--workers", type=int, default=4, help="parallel cases for model systems")
    ap.add_argument("--max-requests", type=int, default=None, help="API request cap per model system")
    ap.add_argument("--real", choices=["reference", "all"], help="use the fetched real patterns instead")
    ap.add_argument("--out", type=Path, default=None, help="write per-case JSON here")
    args = ap.parse_args(argv)

    systems = load_systems([s.strip() for s in args.systems.split(",") if s.strip()])
    tiers = tuple(t.strip() for t in args.tiers.split(",") if t.strip())
    if not tiers or set(tiers) - set(TIERS):
        raise SystemExit(f"--tiers must be chosen from {','.join(TIERS)}")
    if args.real:
        from ..datasets import load_real_cases

        cases = load_real_cases(quality=args.real)[: args.n]
    else:
        cases = build_cases(args.n, args.seed, tiers)
    all_out = {}
    for name, system in systems.items():
        if name != "grounded":
            from .. import vlm

            vlm.set_request_limit(args.max_requests)
        try:
            rows = run_system(system, cases, 1 if name == "grounded" else args.workers)
        except Exception as e:
            if not getattr(e, "fatal", False):
                raise
            raise SystemExit(f"[{name}] stopped: {e}") from None
        all_out[name] = {
            "summary": summarise(rows),
            "by_tier": summarise_by_tier(rows),
            "cases": rows,
        }
        if name != "grounded":
            from .. import vlm

            usage = vlm.reset_usage()
            all_out[name]["usage"] = usage
            print(f"[{name}] {usage}", flush=True)
        for r in rows:
            if "error" in r:
                print(f"[{name}] {r['case']}: {r['error']}")
    print_table({name: o["summary"] for name, o in all_out.items()})
    if args.by_tier:
        for name, o in all_out.items():
            print(f"\n{name}, by tier:")
            print_table(o["by_tier"])
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(all_out, indent=1, default=to_jsonable))


if __name__ == "__main__":
    main()
