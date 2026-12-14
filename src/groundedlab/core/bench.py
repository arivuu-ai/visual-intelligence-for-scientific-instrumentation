"""Benchmark one instrument domain: the same task done by several systems.

Systems (choose with --systems):

  grounded  contract pipeline with the domain's rule-based planner (no model, default)
  bare      VLM looks at the image and writes the answer
  tools     VLM with free-form solver tools, writes its own answer
  contract  VLM plans and narrates only; the contract renders every number

The last three call the Claude API and cost money per case.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .contract import run
from .domain import Domain, get_domain
from .records import Answer, Case, to_jsonable
from .traceability import (
    aggregate,
    claim_counts,
    classify,
    numbers_in_text,
    untraceable_numbers,
)

System = Callable[[Any], Answer]  # sample -> answer
MODEL_SYSTEMS = ("bare", "tools", "contract")


def grounded_system(domain: Domain, sample: Any) -> Answer:
    return domain.report_answer(run(domain, domain.benchmark.baseline(), sample))


def score(domain: Domain, answer: Answer, truth: Any, sample: Any = None) -> dict:
    """The domain's metrics for one case, plus status and traceability. With the
    sample, values the task gave for it count as constants and not as unsupported."""
    bench, rules = domain.benchmark, domain.claim_rules(sample)
    metrics = bench.score(answer, truth)
    claims = classify(answer.text, answer.traceable_values, answer.traceable_fields, rules)
    return (
        metrics
        | {
            "status": answer.status,
            # Confidently wrong: committed to one answer and it is wrong.
            "confident_wrong": answer.status in domain.committed and not metrics[bench.correct],
            "untraceable_numbers": untraceable_numbers(answer, rules),
            "numbers_in_text": numbers_in_text(answer.text, rules),
        }
        | claim_counts(claims)
    )


def summarise(domain: Domain, rows: list[dict]) -> dict:
    ok = [r for r in rows if "error" not in r]
    out: dict = {"n": len(rows), "errors": len(rows) - len(ok)}
    if not ok:
        return out

    def mean(key: str) -> float:
        vals = [float(r[key]) for r in ok]
        return float("nan") if np.all(np.isnan(vals)) else float(np.nanmean(vals))

    untraceable = int(sum(r["untraceable_numbers"] for r in ok))
    numbers = int(sum(r["numbers_in_text"] for r in ok))
    hedged = [s for s in domain.statuses if s not in domain.committed]
    return (
        out
        | {name: mean(key) for name, key in domain.benchmark.means.items()}
        | {"confident_wrong": mean("confident_wrong")}
        | {f"{s}_rate": sum(r["status"] == s for r in ok) / len(ok) for s in hedged}
        | {
            "numbers_in_text": numbers,
            "untraceable_numbers": untraceable,
            "untraceable_rate": untraceable / numbers if numbers else 0.0,
        }
        | aggregate(ok)
    )


def summarise_by_tier(domain: Domain, rows: list[dict]) -> dict[str, dict]:
    tiers = list(dict.fromkeys(r["tier"] for r in rows))
    return {t: summarise(domain, [r for r in rows if r["tier"] == t]) for t in tiers}


def load_systems(domain: Domain, names: list[str]) -> dict[str, System]:
    systems: dict[str, System] = {}
    for name in names:
        if name == "grounded":
            systems[name] = partial(grounded_system, domain)
        elif name in MODEL_SYSTEMS:
            from . import vlm  # needs the optional [vlm] dependencies

            systems[name] = partial(getattr(vlm, f"{name}_system"), domain)
        else:
            raise SystemExit(f"unknown system {name!r}")
    return systems


def run_system(domain: Domain, system: System, cases: list[Case], workers: int) -> list[dict]:
    def one(case: Case) -> dict:
        meta = {"case": case.name, "tier": case.tier} | case.meta
        try:
            answer = system(case.sample)
        except Exception as e:  # one failed case must not sink the run
            if getattr(e, "fatal", False):  # no credit, bad key, budget spent: stop the run
                raise
            return meta | {"error": f"{type(e).__name__}: {e}"}
        return score(domain, answer, case.truth, case.sample) | meta | {"text": answer.text}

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
    ap.add_argument("--domain", required=True, help="name of the instrument domain")
    ap.add_argument("-n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tiers", default=None, help="comma-separated, used in rotation; default all")
    ap.add_argument("--by-tier", action="store_true", help="also print one table per system by tier")
    ap.add_argument("--systems", default="grounded", help="comma-separated; see above")
    ap.add_argument("--workers", type=int, default=4, help="parallel cases for model systems")
    ap.add_argument("--max-requests", type=int, default=None, help="API request cap per model system")
    ap.add_argument("--real", default=None, help="use one of the domain's measured datasets instead")
    ap.add_argument("--out", type=Path, default=None, help="write per-case JSON here")
    args = ap.parse_args(argv)

    try:
        domain = get_domain(args.domain)
    except KeyError as e:
        raise SystemExit(e.args[0]) from None
    bench = domain.benchmark
    systems = load_systems(domain, [s.strip() for s in args.systems.split(",") if s.strip()])
    tiers = tuple(t.strip() for t in args.tiers.split(",") if t.strip()) if args.tiers else bench.tiers
    if not tiers or set(tiers) - set(bench.tiers):
        raise SystemExit(f"--tiers must be chosen from {','.join(bench.tiers)}")
    if args.real:
        if args.real not in bench.datasets:
            raise SystemExit(f"--real must be one of {','.join(bench.datasets) or '(none)'}")
        cases = bench.datasets[args.real]()[: args.n]
    else:
        cases = bench.build_cases(args.n, args.seed, tiers)
    all_out = {}
    for name, system in systems.items():
        if name in MODEL_SYSTEMS:
            from . import vlm

            vlm.set_request_limit(args.max_requests)
        try:
            rows = run_system(domain, system, cases, 1 if name == "grounded" else args.workers)
        except Exception as e:
            if not getattr(e, "fatal", False):
                raise
            raise SystemExit(f"[{name}] stopped: {e}") from None
        all_out[name] = {
            "summary": summarise(domain, rows),
            "by_tier": summarise_by_tier(domain, rows),
            "cases": rows,
        }
        if name in MODEL_SYSTEMS:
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
