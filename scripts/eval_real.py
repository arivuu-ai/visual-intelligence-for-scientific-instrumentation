#!/usr/bin/env python3
"""Run the grounded pipeline on every real pattern and say where it breaks.

For each case this runs `contract.run` with the rule-based planner (find_peaks
then index_cubic, default arguments) and scores the result against the
reference cell. It then explains the outcome with diagnostics that use the
known answer: which found peaks belong to the true cell, which are spurious
(background ripple at low angle, trace quartz, tube contamination lines, a
line cut off by the end of the scan), whether K-alpha doublets were split, and
whether the indexer succeeds when handed only the true peaks.

    python scripts/eval_real.py                      # markdown table on stdout
    python scripts/eval_real.py --json results/real_eval.json

Every third case in manifest order (the 3rd, 6th, ...) is held out: solver
changes are developed on the others (dev) and the two are reported apart.
"Top-1" scores against the reference cell; "specimen" scores against the cell
the specimen's own lines give for the true lattice (`a from lines`), which is
the fair target for the `nominal` cases whose reference does not describe the
specimen.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from groundedlab.core.contract import run  # noqa: E402
from groundedlab.xrd.datasets import load_case, load_manifest, symmetry_allowed_lines  # noqa: E402
from groundedlab.xrd.domain import XRD  # noqa: E402
from groundedlab.xrd.io import CU_KA2  # noqa: E402
from groundedlab.xrd.planners import RuleBasedPlanner  # noqa: E402
from groundedlab.xrd.solvers import index_cubic  # noqa: E402
from groundedlab.xrd.types import CU_KA1, IndexResult, PeakList  # noqa: E402

A_TOL = 2e-3  # relative, the benchmark's tolerance (xrd/bench.py: score)
MATCH_DEG = 0.15  # index_cubic's default line tolerance
SAT_DEG = 0.12  # tolerance for naming a spurious line
QUARTZ = (20.86, 26.64)  # strongest quartz lines, Cu K-alpha
TUBE_LINES = {"W L-alpha": 1.47639, "Cu K-beta": 1.39222}  # angstrom


def _matches(obs: np.ndarray, lines: np.ndarray, tol: float = MATCH_DEG) -> np.ndarray:
    if not len(lines) or not len(obs):
        return np.zeros(len(obs), bool)
    return np.abs(obs[:, None] - lines[None, :]).min(axis=1) <= tol


def specimen_cell(case, pattern, peaks: PeakList) -> tuple[float, int]:
    """Best `a` for the TRUE lattice near the reference, from the strong peaks.

    Uses the answer (lattice, space group, rough a), so it is a check on the
    reference value, not something the pipeline could do.
    """
    top = max(p.snr for p in peaks.peaks)
    strong = np.array([p.two_theta for p in peaks.peaks if p.snr >= 0.03 * top])
    tt_range = (float(pattern.two_theta[0]), float(pattern.two_theta[-1]))
    best = (-1, 0.0, case.a_ref)
    for a in case.a_ref * np.linspace(0.97, 1.03, 1201):
        lines = np.array(
            symmetry_allowed_lines(case.lattice, case.sg_number, a, pattern.wavelength, tt_range)
        )
        if not len(lines):
            continue
        d = np.abs(strong[:, None] - lines[None, :]).min(axis=1)
        hit = d <= 0.08
        key = (int(hit.sum()), -float(np.sum(d[hit] ** 2)))
        if key > best[:2]:
            best = (*key, float(a))
    return best[2], best[0]


def diagnose(case, pattern, peaks: PeakList, index: IndexResult) -> dict:
    obs = np.array([p.two_theta for p in peaks.peaks])
    snr = np.array([p.snr for p in peaks.peaks])
    tt_range = (float(pattern.two_theta[0]), float(pattern.two_theta[-1]))
    a_fit, n_fit = specimen_cell(case, pattern, peaks)
    lines = np.array(
        symmetry_allowed_lines(case.lattice, case.sg_number, a_fit, pattern.wavelength, tt_range)
    )
    true_peak = _matches(obs, lines)
    # Where the K-alpha-2 component of each allowed line falls if the pattern
    # wavelength is taken as the K-alpha-1/2 mean (doublet resolved at high angle).
    s = np.sin(np.radians(lines / 2.0))
    ka1 = 2.0 * np.degrees(np.arcsin(np.clip(s * CU_KA1 / pattern.wavelength, 0, 1)))
    ka2 = 2.0 * np.degrees(np.arcsin(np.clip(s * CU_KA2 / pattern.wavelength, 0, 1)))
    # A doublet is "split" when two found peaks sit on the Ka1 and Ka2 positions of one line.
    split = 0
    for p1, p2 in zip(ka1, ka2):
        near1, near2 = np.abs(obs - p1) < 0.06, np.abs(obs - p2) < 0.06
        if near1.any() and near2.any() and obs[near1][0] != obs[near2][0]:
            split += 1
    other = ~true_peak
    first_line = float(lines[0]) if len(lines) else float("nan")
    low_bg = other & (obs < min(first_line - 0.5, 15.0))
    # Name what the remaining spurious peaks are, where a simple rule can.
    rest = other & ~low_bg
    edge = rest & (obs > tt_range[1] - 0.1)
    quartz = rest & ~edge & _matches(obs, np.array(QUARTZ), SAT_DEG)
    tube = np.zeros(len(obs), bool)
    for wl in TUBE_LINES.values():
        sat = 2.0 * np.degrees(np.arcsin(np.clip(s * wl / pattern.wavelength, 0, 1)))
        tube |= _matches(obs, sat, SAT_DEG)
    tube &= rest & ~edge & ~quartz
    unexplained = rest & ~edge & ~quartz & ~tube
    clean = PeakList(
        tuple(p for p, t in zip(peaks.peaks, true_peak) if t), peaks.noise_sigma, peaks.wavelength
    )
    clean_index = index_cubic(clean)
    clean_top = clean_index.best
    return {
        "a_fit": a_fit,
        "a_fit_rel_dev": (a_fit - case.a_ref) / case.a_ref,
        "n_strong_matched": n_fit,
        "n_peaks": len(obs),
        "n_true": int(true_peak.sum()),
        "n_allowed_lines": int(len(lines)),
        "n_low_angle_background": int(low_bg.sum()),
        "low_angle_max_snr": float(snr[low_bg].max()) if low_bg.any() else 0.0,
        "n_quartz": int(quartz.sum()),
        "n_tube_line": int(tube.sum()),
        "n_scan_edge": int(edge.sum()),
        "n_unexplained": int(unexplained.sum()),
        "unexplained": [[round(float(x), 2), round(float(q), 1)] for x, q in zip(obs[unexplained], snr[unexplained])],
        "n_doublets_split": split,
        "clean_status": clean_index.status,
        "clean_reason": clean_index.reason,
        "clean_top": [clean_top.lattice, clean_top.a] if clean_top else None,
        "clean_top_ok": bool(
            clean_top
            and clean_top.lattice == case.lattice
            and abs(clean_top.a - a_fit) / a_fit < A_TOL
        ),
        "clean_in_candidates": any(
            c.lattice == case.lattice and abs(c.a - a_fit) / a_fit < A_TOL
            for c in clean_index.candidates
        ),
    }


def evaluate(data_dir: Path | None = None) -> list[dict]:
    _, cases = load_manifest(data_dir)
    rows = []
    for i, case in enumerate(cases):
        pattern, truth = load_case(case, data_dir)
        report = run(XRD, RuleBasedPlanner(), pattern)
        peaks = next(r.output for r in report.records if isinstance(r.output, PeakList))
        index = next(r.output for r in report.records if isinstance(r.output, IndexResult))

        def ok(c) -> bool:
            return c.lattice == truth.lattice and abs(c.a - truth.a) / truth.a < A_TOL

        rows.append(
            {
                "id": case.id,
                "split": "held-out" if i % 3 == 2 else "dev",
                "mineral": case.mineral,
                "lattice": case.lattice,
                "space_group": case.space_group,
                "a_ref": case.a_ref,
                "quality": case.quality,
                "single_phase": case.single_phase,
                "status": index.status,
                "reason": index.reason,
                "candidates": [[c.lattice, c.a, c.n_missing] for c in index.candidates],
                "top1": bool(index.candidates) and ok(index.candidates[0]),
                "in_candidates": any(ok(c) for c in index.candidates),
                "report": report.text,
                **diagnose(case, pattern, peaks, index),
            }
        )
        r = rows[-1]
        r["top1_specimen"] = bool(index.candidates) and (
            index.candidates[0].lattice == case.lattice
            and abs(index.candidates[0].a - r["a_fit"]) / r["a_fit"] < A_TOL
        )
    return rows


def summary(rows: list[dict]) -> str:
    n = len(rows)
    return (
        f"{n} patterns: top-1 correct {sum(r['top1'] for r in rows)} "
        f"(specimen cell {sum(r['top1_specimen'] for r in rows)}), "
        f"true cell in candidates {sum(r['in_candidates'] for r in rows)}, "
        f"confident wrong {sum(r['status'] == 'indexed' and not r['top1'] for r in rows)}, "
        f"indexed {sum(r['status'] == 'indexed' for r in rows)}, "
        f"ambiguous {sum(r['status'] == 'ambiguous' for r in rows)}, "
        f"abstain {sum(r['status'] == 'abstain' for r in rows)}"
    )


def markdown(rows: list[dict]) -> str:
    out = [
        "| Mineral | Split | True cell | Quality | Status | Top candidate | Top-1 | In cands | "
        "Peaks found | of true cell | low-angle bg | quartz | tube line | scan edge | unexplained "
        "| Doublets split | "
        "a from lines (dev) | Indexer on true peaks only |",
        "|" + "---|" * 18,
    ]
    for r in rows:
        top = f"{r['candidates'][0][0]} {r['candidates'][0][1]:.3f}" if r["candidates"] else "-"
        clean = r["clean_status"] + (
            f": {r['clean_top'][0]} {r['clean_top'][1]:.3f}"
            + (" (true)" if r["clean_top_ok"] else " (wrong)")
            if r["clean_top"]
            else ""
        )
        out.append(
            f"| {r['mineral']} | {r['split']} | {r['lattice']} {r['a_ref']:.4f} | {r['quality']} | {r['status']} "
            f"| {top} | {'yes' if r['top1'] else 'no'} | {'yes' if r['in_candidates'] else 'no'} "
            f"| {r['n_peaks']} | {r['n_true']} | {r['n_low_angle_background']} | {r['n_quartz']} "
            f"| {r['n_tube_line']} | {r['n_scan_edge']} | {r['n_unexplained']} "
            f"| {r['n_doublets_split']} | {r['a_fit']:.4f} ({100 * r['a_fit_rel_dev']:+.2f} %) "
            f"| {clean} |"
        )
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--json", type=Path, default=None, help="also write full rows as JSON")
    args = ap.parse_args()
    rows = evaluate(args.data_dir)
    print(markdown(rows))
    print("\nall      " + summary(rows))
    for split in ("dev", "held-out"):
        print(f"{split:8s} " + summary([r for r in rows if r["split"] == split]))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(rows, indent=1, default=lambda o: o.item()) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
