"""Claude-backed systems for the benchmark.

Three ways of using the same vision-language model on the same task:

- `bare_system`      the model reads the plot image and writes the answer.
- `tools_system`     the model has solver tools but writes its own final answer.
- `contract_system`  the model only plans and narrates; `contract.run` renders.

Requires `pip install groundedxrd[vlm]` and Anthropic credentials.
"""

from __future__ import annotations

import base64
import io
import json
import threading
from typing import Any

import anthropic

from .bench.run import Answer
from .contract import TOOLS, ContractViolation, Plan, Step, available_fields, check_template, run
from .solvers import d_from_two_theta, find_peaks, index_cubic
from .types import IndexResult, Pattern, Peak, PeakList, to_jsonable

MODEL = "claude-opus-5-5"
EFFORT = "medium"
MAX_TOOL_TURNS = 8

TASK = (
    "The image is a powder X-ray diffraction pattern (intensity against diffraction "
    "angle 2θ in degrees, Cu Kα1, wavelength 1.540598 Å). The sample is expected to be "
    "a single cubic phase. Determine the peak positions, the Bravais lattice type "
    "(P, I or F) and the lattice parameter a in Å. Use status 'indexed' when one cell "
    "is clearly best, 'ambiguous' when two cells fit equally well (list both), and "
    "'abstain' when the pattern cannot be indexed as cubic."
)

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

_ARGS_SCHEMA = {
    "type": "object",
    "properties": {
        "peaks": {"type": "string", "description": "Reference to an earlier step, e.g. $peaks"},
        "min_snr": {"type": "number"},
        "baseline_window_deg": {"type": "number"},
        "min_separation_deg": {"type": "number"},
        "tol_deg": {"type": "number"},
        "top_k": {"type": "integer"},
    },
    "additionalProperties": False,
}

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "tool": {"type": "string", "enum": sorted(TOOLS)},
                    "args": _ARGS_SCHEMA,
                },
                "required": ["id", "tool", "args"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["steps"],
    "additionalProperties": False,
}

TEMPLATE_SCHEMA = {
    "type": "object",
    "properties": {"template": {"type": "string"}},
    "required": ["template"],
    "additionalProperties": False,
}


# Token usage across all requests since the last reset; read by the benchmark.
USAGE = {"requests": 0, "input_tokens": 0, "output_tokens": 0}
_USAGE_LOCK = threading.Lock()


def reset_usage() -> dict[str, int]:
    """Return usage so far and zero the counters."""
    with _USAGE_LOCK:
        snapshot = dict(USAGE)
        for k in USAGE:
            USAGE[k] = 0
    return snapshot


class VLMError(RuntimeError):
    """The model did not produce a usable response (refusal, truncation, loop limit)."""


def render_png(pattern: Pattern) -> bytes:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 4), dpi=150)
    ax.plot(pattern.two_theta, pattern.intensity, lw=0.8, color="black")
    ax.set_xlabel("2θ (degrees)")
    ax.set_ylabel("Intensity (a.u.)")
    ax.set_xlim(pattern.two_theta[0], pattern.two_theta[-1])
    ax.xaxis.set_major_locator(plt.MultipleLocator(10))
    ax.xaxis.set_minor_locator(plt.MultipleLocator(2))
    ax.grid(True, which="major", alpha=0.3)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def _image_block(png: bytes) -> dict[str, Any]:
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            "data": base64.standard_b64encode(png).decode(),
        },
    }


def _create(client: anthropic.Anthropic, schema: dict, messages: list, **kw: Any):
    # No refusal fallback on purpose: a fallback would let a different model
    # answer, which would contaminate a model-for-model comparison.
    response = client.messages.create(
        model=MODEL,
        max_tokens=16000,
        output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": schema}},
        messages=messages,
        **kw,
    )
    with _USAGE_LOCK:
        USAGE["requests"] += 1
        USAGE["input_tokens"] += response.usage.input_tokens
        USAGE["output_tokens"] += response.usage.output_tokens
    if response.stop_reason in ("refusal", "max_tokens"):
        raise VLMError(f"model stopped with {response.stop_reason}")
    return response


def _json(response: Any) -> dict:
    text = next((b.text for b in response.content if b.type == "text"), None)
    if text is None:
        raise VLMError("no text block in response")
    return json.loads(text)


def _answer(data: dict, traceable: list[str]) -> Answer:
    return Answer(
        peak_positions=[float(x) for x in data["peak_two_theta"]],
        status=data["status"],
        candidates=[(c["lattice"], float(c["a"])) for c in data["candidates"]],
        text=data["report"],
        traceable_values=traceable,
    )


# --- 1. bare ---------------------------------------------------------------


def bare_system(pattern: Pattern, client: anthropic.Anthropic | None = None) -> Answer:
    client = client or anthropic.Anthropic()
    content = [_image_block(render_png(pattern)), {"type": "text", "text": TASK}]
    data = _json(_create(client, ANSWER_SCHEMA, [{"role": "user", "content": content}]))
    return _answer(data, traceable=[])  # nothing the model wrote is solver-backed


# --- 2. free-form tools ------------------------------------------------------

FREE_TOOLS = [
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


def _numeric_leaves(obj: Any, out: list[str]) -> None:
    if isinstance(obj, dict):
        for v in obj.values():
            _numeric_leaves(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _numeric_leaves(v, out)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out.append(str(obj))


def _run_free_tool(name: str, args: dict, pattern: Pattern) -> Any:
    if name == "find_peaks":
        kw = {"min_snr": float(args["min_snr"])} if "min_snr" in args else {}
        return to_jsonable(find_peaks(pattern, **kw))
    if name == "index_cubic":
        wl = pattern.wavelength
        positions = [float(t) for t in args["two_theta"]]
        peaks = PeakList(
            tuple(Peak(t, d_from_two_theta(t, wl), 1.0, 0.1, 0.0) for t in positions), 0.0, wl
        )
        kw = {"tol_deg": float(args["tol_deg"])} if "tol_deg" in args else {}
        return to_jsonable(index_cubic(peaks, **kw))
    raise ValueError(f"unknown tool {name}")


def tools_system(pattern: Pattern, client: anthropic.Anthropic | None = None) -> Answer:
    client = client or anthropic.Anthropic()
    prompt = TASK + " Solver tools that operate on the raw data are available."
    messages: list = [
        {"role": "user", "content": [_image_block(render_png(pattern)), {"type": "text", "text": prompt}]}
    ]
    traceable: list[str] = []
    for _ in range(MAX_TOOL_TURNS):
        response = _create(client, ANSWER_SCHEMA, messages, tools=FREE_TOOLS)
        if response.stop_reason != "tool_use":
            return _answer(_json(response), traceable)
        messages.append({"role": "assistant", "content": response.content})
        results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            try:
                output = _run_free_tool(block.name, dict(block.input), pattern)
                _numeric_leaves(output, traceable)
                results.append(
                    {"type": "tool_result", "tool_use_id": block.id, "content": json.dumps(output)}
                )
            except (KeyError, TypeError, ValueError) as e:
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": f"error: {e}",
                        "is_error": True,
                    }
                )
        messages.append({"role": "user", "content": results})
    raise VLMError("tool loop did not finish")


# --- 3. contract -------------------------------------------------------------

PLAN_PROMPT = (
    TASK + "\n\nYou do not answer directly. Produce a plan of solver calls that will be "
    "executed on the raw data. Tools:\n"
    "- find_peaks(min_snr?, baseline_window_deg?, min_separation_deg?)\n"
    "- index_cubic(peaks, tol_deg?, top_k?) where peaks is a reference to a find_peaks "
    "step written as $<step id>.\n"
    "Step ids are plain identifiers such as peaks or index."
)

NARRATE_PROMPT = (
    "The plan was executed. Indexing status: {status}. Write a short report for a "
    "scientist as a template. You must not write any quantity yourself: no digits and no "
    "spelled-out numbers anywhere in the prose (write 'diffraction angle' instead of the "
    "usual symbol, and do not name the radiation line). Insert solver values with "
    "placeholders of the form {{{{field}}}} or {{{{field:.4f}}}} using only these fields:\n"
    "{fields}\n"
    "State the lattice type, lattice parameter with its standard error, the residual, and "
    "any ambiguity or abstention honestly."
)


class VLMPlanner:
    """`contract.Planner` backed by Claude. It sees the image but can only plan and narrate."""

    def __init__(self, client: anthropic.Anthropic, png: bytes, max_template_tries: int = 3):
        self.client, self.png, self.max_template_tries = client, png, max_template_tries
        self.template_retries = 0

    def plan(self, summary: dict[str, Any]) -> Plan:
        content = [_image_block(self.png), {"type": "text", "text": PLAN_PROMPT}]
        data = _json(_create(self.client, PLAN_SCHEMA, [{"role": "user", "content": content}]))
        return Plan(tuple(Step(s["id"], s["tool"], dict(s["args"])) for s in data["steps"]))

    def narrate(self, available_fields: list[str], status: str) -> str:
        # Per-peak and per-line fields are omitted from the menu to keep it short.
        menu = [f for f in available_fields if ".lines." not in f and ".peaks." not in f]
        menu += [f for f in available_fields if f.endswith(".peaks.count")]
        prompt = NARRATE_PROMPT.format(status=status, fields="\n".join(sorted(set(menu))))
        messages: list = [{"role": "user", "content": prompt}]
        error = None
        for attempt in range(self.max_template_tries):
            response = _create(self.client, TEMPLATE_SCHEMA, messages)
            template = _json(response)["template"]
            try:
                check_template(template)
                return template
            except ContractViolation as e:
                error = e
                self.template_retries = attempt + 1
                messages.append({"role": "assistant", "content": response.content})
                messages.append(
                    {"role": "user", "content": f"Rejected: {e}. Rewrite the template."}
                )
        raise ContractViolation(f"no valid template after retries: {error}")


def contract_system(pattern: Pattern, client: anthropic.Anthropic | None = None) -> Answer:
    client = client or anthropic.Anthropic()
    report = run(VLMPlanner(client, render_png(pattern)), pattern)
    peaks = next((r.output for r in report.records if isinstance(r.output, PeakList)), None)
    index = next((r.output for r in report.records if isinstance(r.output, IndexResult)), None)
    fields = available_fields(list(report.records))
    return Answer(
        peak_positions=[p.two_theta for p in peaks.peaks] if peaks else [],
        status=index.status if index else "abstain",
        candidates=[(c.lattice, c.a) for c in index.candidates] if index else [],
        text=report.text,
        traceable_values=[str(fields[k]) for k in report.used_fields],
    )
