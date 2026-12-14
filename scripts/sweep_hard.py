"""Sweep the solvers over the stress conditions in tests/hard_cases.py.

    PYTHONPATH=src python3 scripts/sweep_hard.py -n 60 [--show-wrong] [--json out.json]

Prints one row per condition: peak recall and precision (0.05 deg), top-1 and
top-k cell correct, confidently-wrong rate, ambiguous and abstain rates.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests" / "xrd"))
from hard_cases import CONDITIONS, evaluate  # noqa: E402

from groundedlab.xrd.solvers import find_peaks, index_cubic  # noqa: E402


def sweep(n: int, seed: int, only: list[str] | None = None) -> dict[str, list[dict]]:
    out = {}
    for ci, (name, make) in enumerate(CONDITIONS.items()):
        if only and name not in only:
            continue
        rows = []
        for i in range(n):
            case = make(np.random.default_rng([seed, ci, i]))
            peaks = find_peaks(case.pattern)
            result = index_cubic(peaks)
            best = result.candidates[0] if result.candidates else None
            rows.append(
                evaluate(case, peaks, result)
                | {
                    "i": i,
                    "truth": f"{case.lattice} {case.a:.4f}",
                    "n_lines": len(case.lines),
                    "n_found": len(peaks.peaks),
                    "best": f"{best.lattice} {best.a:.4f}" if best else "",
                    "reason": result.reason,
                    "note": case.note,
                }
            )
        out[name] = rows
    return out


def table(results: dict[str, list[dict]]) -> str:
    lines = [
        "| condition | n | recall | precision | top-1 | top-k | conf-wrong | ambiguous | abstain | a rel err |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, rows in results.items():
        m = lambda k: float(np.nanmean([float(r[k]) for r in rows]))  # noqa: E731
        st = lambda s: sum(r["status"] == s for r in rows) / len(rows)  # noqa: E731
        lines.append(
            f"| {name} | {len(rows)} | {m('recall'):.3f} | {m('precision'):.3f} | {m('top1'):.3f} | "
            f"{m('topk'):.3f} | {m('confident_wrong'):.3f} | {st('ambiguous'):.3f} | {st('abstain'):.3f} | "
            f"{m('a_rel_err'):.1e} |"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("-n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", default="", help="comma-separated condition names")
    ap.add_argument("--show-wrong", action="store_true", help="list confidently-wrong cases")
    ap.add_argument("--show-all", action="store_true", help="list every case that is not top-1 correct")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    results = sweep(args.n, args.seed, [s for s in args.only.split(",") if s] or None)
    print(table(results))
    if args.show_wrong or args.show_all:
        for name, rows in results.items():
            for r in rows:
                if r["confident_wrong"] or (args.show_all and not r["top1"]):
                    print(
                        f"{name}[{r['i']}] truth {r['truth']} lines {r['n_lines']} found {r['n_found']} -> "
                        f"{r['status']} {r['best']} | {r['reason']} | {r['note']}"
                    )
    if args.json:
        args.json.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
