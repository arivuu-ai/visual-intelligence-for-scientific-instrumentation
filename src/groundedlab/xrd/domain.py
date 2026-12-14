"""The powder XRD domain: cubic indexing of a measured pattern.

Importing this module registers the domain as "xrd".
"""

from __future__ import annotations

import io
from typing import Any

from ..core.contract import Report, available_fields
from ..core.domain import Domain, FreeTool, Tool, register
from ..core.records import to_jsonable
from .bench import BENCHMARK, Answer
from .claims import CLAIMS
from .prompts import PROMPTS, field_menu
from .solvers import d_from_two_theta, find_peaks, index_cubic
from .types import IndexResult, Pattern, Peak, PeakList

TOOLS = (
    Tool(
        "find_peaks",
        find_peaks,
        "locates peaks in the raw data",
        bounds={
            "min_snr": (float, 3.0, 100.0),
            "baseline_window_deg": (float, 1.0, 20.0),
            "min_separation_deg": (float, 0.05, 2.0),
        },
        returns=PeakList,
    ),
    Tool(
        "index_cubic",
        index_cubic,
        "fits cubic cells to a peak list and ranks them",
        bounds={
            "tol_deg": (float, 0.02, 0.3),
            "min_peaks": (int, 3, 20),
            "top_k": (int, 2, 10),  # at least two, so an alternative cell stays visible
            "max_unindexed": (int, 0, 5),
        },
        refs={"peaks": PeakList},
        on_sample=False,
        returns=IndexResult,
        advertised=("peaks", "tol_deg", "top_k"),
    ),
)

_LENGTHS = ("a", "a_stderr", "d_spacing", "wavelength")
_ANGLES = (
    "two_theta", "two_theta_obs", "two_theta_calc", "rms_residual", "fwhm",
    "tol_deg", "baseline_window_deg", "min_separation_deg",
)  # fmt: skip
UNITS = {leaf: " Å" for leaf in _LENGTHS} | {leaf: "°" for leaf in _ANGLES}

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "peak_two_theta": {"type": "array", "items": {"type": "number"}},
        "status": {"type": "string", "enum": ["indexed", "ambiguous", "abstain"]},
        "candidates": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "lattice": {"type": "string", "enum": ["P", "I", "F"]},
                    "a": {"type": "number"},
                },
                "required": ["lattice", "a"],
                "additionalProperties": False,
            },
        },
        "report": {"type": "string", "description": "Short prose report for a scientist."},
    },
    "required": ["peak_two_theta", "status", "candidates", "report"],
    "additionalProperties": False,
}


def render_png(pattern: Pattern) -> bytes:
    # Figure is used directly: pyplot keeps global state and the benchmark calls
    # this from several worker threads.
    from matplotlib.figure import Figure
    from matplotlib.ticker import MultipleLocator

    fig = Figure(figsize=(12, 4), dpi=150)
    ax = fig.subplots()
    ax.plot(pattern.two_theta, pattern.intensity, lw=0.8, color="black")
    ax.set_xlabel("2θ (degrees)")
    ax.set_ylabel("Intensity (a.u.)")
    ax.set_xlim(pattern.two_theta[0], pattern.two_theta[-1])
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.xaxis.set_minor_locator(MultipleLocator(2))
    ax.grid(True, which="major", alpha=0.3)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    return buf.getvalue()



def _free_find_peaks(pattern: Pattern, args: dict[str, Any]) -> Any:
    kw = {"min_snr": float(args["min_snr"])} if "min_snr" in args else {}
    return to_jsonable(find_peaks(pattern, **kw))


def _free_index_cubic(pattern: Pattern, args: dict[str, Any]) -> Any:
    wl = pattern.wavelength
    positions = [float(t) for t in args["two_theta"]]
    peaks = PeakList(
        tuple(Peak(t, d_from_two_theta(t, wl), 1.0, 0.1, 0.0) for t in positions), 0.0, wl
    )
    kw = {"tol_deg": float(args["tol_deg"])} if "tol_deg" in args else {}
    return to_jsonable(index_cubic(peaks, **kw))


_FREE_SCHEMAS = [
    {
        "name": "find_peaks",
        "description": "Find diffraction peaks in the raw pattern data (not the image). "
        "Returns peak positions in degrees, d-spacings and signal-to-noise.",
        "input_schema": {
            "type": "object",
            "properties": {"min_snr": {"type": "number", "description": "Default 5."}},
            "additionalProperties": False,
        },
    },
    {
        "name": "index_cubic",
        "description": "Index a list of peak positions (degrees) as a cubic cell. Returns "
        "ranked candidate cells with lattice type, lattice parameter and residuals.",
        "input_schema": {
            "type": "object",
            "properties": {
                "two_theta": {"type": "array", "items": {"type": "number"}},
                "tol_deg": {"type": "number", "description": "Default 0.15."},
            },
            "required": ["two_theta"],
            "additionalProperties": False,
        },
    },
]
FREE_TOOLS = tuple(
    FreeTool(schema, run) for schema, run in zip(_FREE_SCHEMAS, (_free_find_peaks, _free_index_cubic))
)


def parse_answer(data: dict[str, Any], traceable: list[str]) -> Answer:
    return Answer(
        peak_positions=[float(x) for x in data["peak_two_theta"]],
        status=data["status"],
        candidates=[(c["lattice"], float(c["a"])) for c in data["candidates"]],
        text=data["report"],
        traceable_values=traceable,
    )


def report_answer(report: Report) -> Answer:
    # The last step of each kind, which is also where contract.run takes the status from.
    outputs = [r.output for r in reversed(report.records)]
    peaks = next((o for o in outputs if isinstance(o, PeakList)), None)
    index = next((o for o in outputs if isinstance(o, IndexResult)), None)
    fields = available_fields(list(report.records))
    return Answer(
        peak_positions=[p.two_theta for p in peaks.peaks] if peaks else [],
        status=index.status if index else "abstain",
        candidates=[(c.lattice, c.a) for c in index.candidates] if index else [],
        text=report.text,
        traceable_values=[str(fields[k]) for k in report.used_fields],
        traceable_fields={k: fields[k] for k in report.used_fields},
    )


XRD = register(
    Domain(
        name="xrd",
        tools=TOOLS,
        units=UNITS,
        statuses=("indexed", "ambiguous", "abstain"),
        committed=frozenset({"indexed"}),
        no_status="no indexing step was run",
        # The pattern name is withheld: file names can carry the answer or instructions.
        summary=lambda pattern: {"kind": "powder_xrd"},
        render_image=render_png,
        prompts=PROMPTS,
        field_menu=field_menu,
        answer_schema=ANSWER_SCHEMA,
        parse_answer=parse_answer,
        report_answer=report_answer,
        benchmark=BENCHMARK,
        free_tools=FREE_TOOLS,
        claims=CLAIMS,
        prose_symbols="Å°θλαβσχμΔ",
        text_fields=frozenset({"lattice"}),
        integer_fields=frozenset({"n_observed", "n_missing"}),
    )
)
