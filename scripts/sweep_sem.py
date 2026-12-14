"""Sweep the SEM particle-sizing pipeline over the synthetic tiers.

    PYTHONPATH=src python3 scripts/sweep_sem.py -n 50 [--tiers clean,noisy] [--show-wrong] [--json out.json]

Per tier: relative errors of count, median, d10 and d90 over the cases where a
result was given, the rates of measured / ambiguous / abstain, and the
confidently-wrong rate: status "measured" with the median off by more than
5 % or the count off by more than 10 %.

Truth is the set of true particles not cut by the frame, at the true pixel
size. The last two columns compare the plain and the border-corrected median
with the median of the size population (particles whose centre is in frame).

`--stress` runs nuisance conditions outside the tiers (tests/sem/stress_cases.py).
`--fixed-threshold` switches the edge-following threshold off, for
before/after comparison.
"""

from __future__ import annotations

import argparse
import json
import sys
from functools import partial
from pathlib import Path
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests" / "sem"))
from stress_cases import CONDITIONS, make_stress  # noqa: E402

from groundedlab.sem.solvers import segment_particles, segmentation, size_distribution  # noqa: E402
from groundedlab.sem.synth import TIERS, make_case  # noqa: E402

MEDIAN_TOL, COUNT_TOL = 0.05, 0.10


def run_case(job: tuple[str, int], fixed_threshold: bool = False) -> dict:
    tier, seed = job
    if fixed_threshold:
        segmentation.THRESHOLD_GRID = np.array([0.5])
    case = make_stress(tier, seed) if tier in CONDITIONS else make_case(tier, seed)
    truth = case.truth
    dist = size_distribution(segment_particles(case.image), case.image)
    row = {"tier": tier, "seed": seed, "status": dist.status, "reason": dist.reason, "n_true": truth.n_interior,
           "n_used": dist.n_used, "true_median_px": 0.0, "median_px": dist.median_diameter_px}  # fmt: skip
    nan = float("nan")
    row |= {"count_err": nan, "median_err": nan, "d10_err": nan, "d90_err": nan, "pop_plain": nan, "pop_corrected": nan}
    if dist.status != "abstain":
        row["count_err"] = abs(dist.n_used - truth.n_interior) / max(truth.n_interior, 1)
        if len(truth.whole_nm()):
            rel = lambda got, q: abs(got - truth.quantile_nm(q)) / truth.quantile_nm(q)  # noqa: E731
            row |= {"median_err": rel(dist.median_diameter_nm, 0.5), "d10_err": rel(dist.d10_nm, 0.1),
                    "d90_err": rel(dist.d90_nm, 0.9)}  # fmt: skip
            row["true_median_px"] = truth.quantile_nm(0.5) / truth.pixel_size_nm
            pop = truth.quantile_nm(0.5, population=True)
            row |= {"pop_plain": abs(dist.median_diameter_nm - pop) / pop,
                    "pop_corrected": abs(dist.border_corrected_median_diameter_nm - pop) / pop}  # fmt: skip
        else:
            row["median_err"] = float("inf")
    row["wrong"] = bool(dist.status != "abstain" and not (row["median_err"] <= MEDIAN_TOL and row["count_err"] <= COUNT_TOL))
    row["confidently_wrong"] = bool(dist.status == "measured" and row["wrong"])
    return row


def table(rows: list[dict]) -> str:
    lines = [
        "| tier | n | count err | median err | d10 err | d90 err | measured | ambiguous | abstain "
        "| conf-wrong | wrong if ambiguous | vs population: plain | corrected |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for tier in dict.fromkeys(r["tier"] for r in rows):
        rs = [r for r in rows if r["tier"] == tier]
        given = [r for r in rs if r["status"] != "abstain"]
        med = lambda k: float(np.median([r[k] for r in given])) if given else float("nan")  # noqa: E731
        rate = lambda s: sum(r["status"] == s for r in rs) / len(rs)  # noqa: E731
        amb = [r for r in rs if r["status"] == "ambiguous"]
        amb_wrong = f"{sum(r['wrong'] for r in amb)}/{len(amb)}"
        lines.append(
            f"| {tier} | {len(rs)} | {med('count_err'):.3f} | {med('median_err'):.3f} | {med('d10_err'):.3f} "
            f"| {med('d90_err'):.3f} | {rate('measured'):.2f} | {rate('ambiguous'):.2f} | {rate('abstain'):.2f} "
            f"| {sum(r['confidently_wrong'] for r in rs) / len(rs):.3f} | {amb_wrong} "
            f"| {med('pop_plain'):.3f} | {med('pop_corrected'):.3f} |"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", type=int, default=50, help="cases per tier")
    ap.add_argument("--seed", type=int, default=0, help="first case seed")
    ap.add_argument("--tiers", default=",".join(TIERS))
    ap.add_argument("--stress", action="store_true", help="run the conditions of tests/sem/stress_cases.py instead")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--show-wrong", action="store_true", help="list every confidently wrong case")
    ap.add_argument("--fixed-threshold", action="store_true", help="threshold at 0.5 of the contrast, no edge search")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    tiers = list(CONDITIONS) if a.stress else a.tiers.split(",")
    jobs = [(t, a.seed + i) for t in tiers for i in range(a.n)]
    fn = partial(run_case, fixed_threshold=a.fixed_threshold)
    with Pool(a.jobs) as pool:
        rows = pool.map(fn, jobs, chunksize=4)
    print(table(rows))
    print("\nerrors are medians over cases with a result (measured or ambiguous)")
    if a.show_wrong:
        for r in rows:
            if r["confidently_wrong"]:
                print(f"WRONG {r['tier']} seed={r['seed']} n={r['n_used']}/{r['n_true']} "
                      f"median_px={r['median_px']:.2f}/{r['true_median_px']:.2f} median_err={r['median_err']:.3f}")  # fmt: skip
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
