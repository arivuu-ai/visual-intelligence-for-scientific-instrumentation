#!/usr/bin/env python3
"""Run the SEM solvers on every real micrograph and say where they break.

For each case in data/sem_manifest.json: check_calibration, segment_particles
and size_distribution with default arguments, scored against the reference.

What the references are (see data/README_sem.md):

  npsize_lne   per-particle outlines distributed with the images (nPSize
               project). Reference = number-weighted ECD of the annotated
               outlines, the same quantity the solver reports. Only some of
               the particles in each field are annotated, so there is no
               reference count; the score is the median alone.
  jrc_titania  minimum Feret widths measured by hand by the data's authors on
               elongated, agglomerated particles. Not an ECD: only the outcome
               (abstain / ambiguous / measured) is judged.

Tolerance on the median: max(5 %, 2 px) relative to the reference d50. The
annotators' outline and the solver's threshold can each sit a pixel either
side of the edge, which moves a diameter by up to 2 px (8 % of a 25 px
silica sphere at 1.861 nm/px); 5 % is the synthetic sweep's tolerance. d10
and d90 are reported with max(10 %, 2 px) but do not enter the verdict: 20 to
120 annotated particles per image give them a sampling error of several %.

Verdicts: "right" (result given, median within tolerance), "wrong" (given,
outside), "conf-wrong" (wrong with status measured), "abstain", and for a
non-comparable reference "measured?" / "ambiguous" / "abstain".

Diagnostics use the reference outlines: each annotated particle is matched
to the solver particle whose centroid lies inside it, and the per-particle
ECD ratio (solver / annotation) separates edge placement from selection.

    python scripts/eval_sem_real.py                         # markdown table
    python scripts/eval_sem_real.py --split held_out --json results/sem_real.json
"""

from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from groundedlab.sem.datasets import annotated_particles, load_annotations, load_case, load_manifest  # noqa: E402
from groundedlab.sem.solvers import check_calibration, segment_particles, size_distribution  # noqa: E402
from groundedlab.sem.solvers.calibration import find_info_strip  # noqa: E402

MEDIAN_TOL, TAIL_TOL, EDGE_PX = 0.05, 0.10, 2.0


def tolerance(ref_nm: float, px_nm: float, frac: float) -> float:
    return max(frac, EDGE_PX * px_nm / ref_nm)


def match(ps, outlines) -> dict:
    """Pair annotated outlines with solver particles by centroid."""
    from skimage.draw import polygon

    if not ps.particles or not outlines:
        return {"n_matched": 0, "matched_fraction": 0.0, "ecd_ratio_median": float("nan")}
    cents = np.array([(p.centroid_row_px, p.centroid_col_px) for p in ps.particles])
    ratios = []
    for o in outlines:
        rows, cols = o["contour"]
        rr, cc = polygon(rows, cols)
        inside = {(int(r), int(c)) for r, c in zip(rr, cc)}
        hits = [i for i, (r, c) in enumerate(cents) if (int(round(r)), int(round(c))) in inside]
        if len(hits) == 1:
            ratios.append(ps.particles[hits[0]].equivalent_diameter_px / (o["ecd_nm"] / o["px_nm"]))
    return {"n_matched": len(ratios), "matched_fraction": len(ratios) / len(outlines),
            "ecd_ratio_median": float(np.median(ratios)) if ratios else float("nan")}  # fmt: skip


def run_case(case) -> dict:
    image = load_case(case)
    cal = check_calibration(image)
    ps = segment_particles(image)
    dist = size_distribution(ps, image)
    ref = case.reference
    px = case.pixel_size_nm
    row = {
        "id": case.id, "source": case.source, "split": case.split, "status": dist.status, "reason": dist.reason,
        "n_used": dist.n_used, "d10_nm": dist.d10_nm, "d50_nm": dist.d50_nm, "d90_nm": dist.d90_nm,
        "ref_n": ref.n, "ref_d10_nm": ref.d10_nm, "ref_d50_nm": ref.d50_nm, "ref_d90_nm": ref.d90_nm,
        "comparable": ref.comparable_to_ecd,
        # diagnostics
        "strip_rows": int(image.pixels.shape[0] - find_info_strip(image)), "bar_px": cal.bar_length_px,
        "cal_verdict": cal.verdict, "cal_status": cal.status, "cal_mismatch": cal.mismatch_fraction,
        "seg_status": ps.status, "seg_reason": ps.reason, "n_particles": ps.n_particles,
        "foreground": ps.foreground_fraction, "saturated": ps.saturated_fraction, "cnr": ps.contrast_to_noise,
        "split_fraction": dist.split_fraction, "low_solidity": dist.low_solidity_fraction,
        "shape_outliers": dist.shape_outlier_fraction, "border_fraction": dist.border_excluded_fraction,
        "near_resolution": dist.near_resolution_fraction, "median_circularity": dist.median_circularity,
        "sens_median": dist.threshold_sensitivity_median_fraction, "sens_count": dist.threshold_sensitivity_count_fraction,
    }  # fmt: skip
    nan = float("nan")
    row |= {"median_err": nan, "d10_err": nan, "d90_err": nan, "median_tol": nan}
    if ref.comparable_to_ecd:
        row["median_tol"] = tolerance(ref.d50_ecd_nm, px, MEDIAN_TOL)
        if dist.status != "abstain":
            for k, r in (("median", ref.d50_ecd_nm), ("d10", ref.d10_ecd_nm), ("d90", ref.d90_ecd_nm)):
                got = dist.d50_nm if k == "median" else getattr(dist, f"{k}_nm")
                row[f"{k}_err"] = (got - r) / r
            ok = abs(row["median_err"]) <= row["median_tol"]
            row["verdict"] = "right" if ok else ("conf-wrong" if dist.status == "measured" else "wrong")
        else:
            row["verdict"] = "abstain"
        if case.source == "npsize_lne":
            outlines = annotated_particles(load_annotations(), Path(case.file).name)
            for o in outlines:
                o["px_nm"] = px
            row |= match(ps, outlines)
    else:
        row["verdict"] = {"measured": "measured?", "ambiguous": "ambiguous", "abstain": "abstain"}[dist.status]
    return row


def fmt(x, pct=False):
    if isinstance(x, float) and np.isnan(x):
        return "-"
    return f"{x:+.1%}" if pct else (f"{x:.3g}" if isinstance(x, float) else str(x))


def table(rows: list[dict]) -> str:
    out = ["| case | split | status | verdict | n | d50 nm (ref) | median err (tol) | d10 err | d90 err | reason |",
           "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in rows:
        tol = "-" if np.isnan(r["median_tol"]) else f"±{r['median_tol']:.1%}"
        out.append(
            f"| {r['id']} | {r['split']} | {r['status']} | {r['verdict']} | {r['n_used']} | "
            f"{fmt(r['d50_nm'])} ({fmt(r['ref_d50_nm'])}) | {fmt(r['median_err'], True)} ({tol}) | "
            f"{fmt(r['d10_err'], True)} | {fmt(r['d90_err'], True)} | {r['reason'][:110]} |"
        )
    return "\n".join(out)


def diagnostics(rows: list[dict]) -> str:
    out = ["| case | strip rows | bar px | calibration | seg | particles | fg | sat | CNR | split | low-sol | shape-out | "
           "border | near-res | circ | sens med/count | matched | ECD ratio |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in rows:
        out.append(
            f"| {r['id']} | {r['strip_rows']} | {r['bar_px']:.0f} | {r['cal_verdict']} | {r['seg_status']} | "
            f"{r['n_particles']} | {r['foreground']:.2f} | {r['saturated']:.3f} | {r['cnr']:.0f} | "
            f"{r['split_fraction']:.2f} | {r['low_solidity']:.2f} | {r['shape_outliers']:.2f} | "
            f"{r['border_fraction']:.2f} | {r['near_resolution']:.2f} | {r['median_circularity']:.2f} | "
            f"{r['sens_median']:.2f}/{r['sens_count']:.2f} | "
            f"{fmt(r.get('matched_fraction', float('nan')))} | {fmt(r.get('ecd_ratio_median', float('nan')))} |"
        )
    return "\n".join(out)


def summary(rows: list[dict]) -> str:
    lines = ["| source | split | n | measured | ambiguous | abstain | right | wrong (ambiguous) | conf-wrong | measured? |",
             "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for src in dict.fromkeys(r["source"] for r in rows):
        for split in ("dev", "held_out"):
            rs = [r for r in rows if r["source"] == src and r["split"] == split]
            if not rs:
                continue
            c = lambda k, v: sum(r[k] == v for r in rs)  # noqa: E731
            lines.append(f"| {src} | {split} | {len(rs)} | {c('status', 'measured')} | {c('status', 'ambiguous')} | "
                         f"{c('status', 'abstain')} | {c('verdict', 'right')} | {c('verdict', 'wrong')} | "
                         f"{c('verdict', 'conf-wrong')} | {c('verdict', 'measured?')} |")  # fmt: skip
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=("dev", "held_out"))
    ap.add_argument("--source")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    _, cases = load_manifest()
    cases = [c for c in cases if args.split in (None, c.split) and args.source in (None, c.source)]
    with Pool(args.jobs) as pool:
        rows = pool.map(run_case, cases)
    print(summary(rows), "", table(rows), "", diagnostics(rows), sep="\n")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(rows, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
