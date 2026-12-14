"""Claude-backed systems for the benchmark.

Three ways of using the same vision-language model on the same task:

- `bare_system`      the model reads the plot image and writes the answer.
- `tools_system`     the model has solver tools but writes its own final answer.
- `contract_system`  the model only plans and narrates; `contract.run` renders.

Requires `pip install groundedxrd[vlm]` and Anthropic credentials.
"""

from __future__ import annotations

import base64
import inspect
import io
import json
import re
import threading
from typing import Any

import anthropic

from .bench.run import Answer
from .contract import ARG_BOUNDS, TOOLS, ContractViolation, Plan, Step, available_fields, check_template, run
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


# Requests sent and tokens used since the last reset; read by the benchmark.
USAGE = {"requests": 0, "input_tokens": 0, "output_tokens": 0}
_USAGE_LOCK = threading.Lock()
_request_limit: int | None = None
_fatal: str | None = None  # once set, every request fails without being sent


class VLMError(RuntimeError):
    """The model did not produce a usable response (refusal, truncation, loop limit)."""


class VLMFatalError(VLMError):
    """No further request can succeed (billing, credentials, request budget): stop the run."""

    fatal = True  # lets a caller recognise it without importing this module


def set_request_limit(limit: int | None) -> None:
    """Cap the requests sent between calls to `reset_usage`. None removes the cap."""
    global _request_limit
    _request_limit = limit


def reset_usage() -> dict[str, int]:
    """Return usage so far, zero the counters and clear a latched fatal error."""
    global _fatal
    with _USAGE_LOCK:
        snapshot = dict(USAGE)
        for k in USAGE:
            USAGE[k] = 0
        _fatal = None
    return snapshot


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


def _image_block(png: bytes) -> dict[str, Any]:
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            "data": base64.standard_b64encode(png).decode(),
        },
    }


def _fail(message: str) -> VLMFatalError:
    global _fatal
    _fatal = message
    return VLMFatalError(message)


def _create(client: anthropic.Anthropic, schema: dict, messages: list, **kw: Any):
    with _USAGE_LOCK:
        if _fatal is not None:
            raise VLMFatalError(_fatal)
        if _request_limit is not None and USAGE["requests"] >= _request_limit:
            raise _fail(f"request budget of {_request_limit} reached; nothing further is sent")
        USAGE["requests"] += 1  # counted before sending so parallel workers cannot overshoot
    # No refusal fallback on purpose: a fallback would let a different model
    # answer, which would contaminate a model-for-model comparison.
    try:
        response = client.messages.create(
            model=MODEL,
            max_tokens=16000,
            output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": schema}},
            messages=messages,
            **kw,
        )
    except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
        with _USAGE_LOCK:
            raise _fail(f"the API rejected the credentials: {e}") from e
    except anthropic.BadRequestError as e:
        if "credit balance" not in str(e).lower():
            raise
        with _USAGE_LOCK:
            raise _fail(f"the API account has no credit: {e}") from e
    with _USAGE_LOCK:
        USAGE["input_tokens"] += response.usage.input_tokens
        USAGE["output_tokens"] += response.usage.output_tokens
    if response.stop_reason in ("refusal", "max_tokens"):
        raise VLMError(f"model stopped with {response.stop_reason}")
    return response


def _json(response: Any) -> dict:
    text = next((b.text for b in response.content if b.type == "text"), None)
    if text is None:
        raise VLMError("no text block in response")
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise VLMError(f"response is not valid JSON: {e}") from e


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
            except (KeyError, TypeError, ValueError, ArithmeticError) as e:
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


def _default(fn: Any, name: str) -> Any:
    return inspect.signature(fn).parameters[name].default


PLAN_PROMPT = (
    "The image is a powder X-ray diffraction pattern: intensity against diffraction angle "
    "2θ in degrees, measured with Cu Kα1 radiation. The sample is expected to be a single "
    "cubic phase, and the aim is its Bravais lattice type and lattice parameter.\n\n"
    "In this pipeline you do not read values off the plot. Deterministic solvers work on "
    "the raw data behind the image, so that every number in the final report can be traced "
    "to a recorded calculation. Your part at this stage is to decide which solver calls to "
    "run; afterwards you will be asked to interpret what they returned.\n\n"
    "The solvers are:\n"
    "- find_peaks(min_snr, baseline_window_deg, min_separation_deg) locates peaks in the "
    f"raw data. Defaults: min_snr {_default(find_peaks, 'min_snr')}, baseline_window_deg "
    f"{_default(find_peaks, 'baseline_window_deg')}, min_separation_deg "
    f"{_default(find_peaks, 'min_separation_deg')}.\n"
    "- index_cubic(peaks, tol_deg, top_k) fits cubic cells to a peak list and ranks them. "
    "Its peaks argument refers to a find_peaks step and is written as $ followed by that "
    f"step's id. Defaults: tol_deg {_default(index_cubic, 'tol_deg')}, top_k "
    f"{_default(index_cubic, 'top_k')}.\n\n"
    "The usual plan is a find_peaks step followed by an index_cubic step that refers to it, "
    "and the defaults suit a clean pattern with sharp, well-separated lines. Use the image "
    "to judge whether this pattern calls for something else: a higher min_snr if the "
    "background is noisy enough to throw up spurious peaks, a lower one if real lines look "
    "weak, a wider tol_deg only if the lines are visibly broad. Leave an argument out to "
    "accept its default. Step ids are short plain identifiers such as peaks and index, made "
    "of letters and underscores only (no digits); they become the prefixes of the field "
    "names used in the report. Arguments outside these ranges are refused: "
    + "; ".join(
        f"{name} {low:g} to {high:g}" for tool in ARG_BOUNDS.values() for name, (_, low, high) in tool.items()
    )
    + ". Any argument you move off its default is disclosed in the report."
)

NARRATE_PROMPT = """\
You are writing the interpretation paragraph of a powder X-ray diffraction report for a \
materials scientist. A peak search and a cubic indexing have already been run on the raw \
data by deterministic solvers, and the outcome is known: {outcome}

You write the report as a template. Wherever a measured or fitted value belongs you put a \
placeholder, and a renderer substitutes the solver's value. That is what lets a reader \
trust every number in the report: none of them was typed by a language model. To keep the \
guarantee, the renderer rejects any template with a digit or a number word outside a \
placeholder. This reaches further than results. It also excludes the usual symbol for the \
diffraction angle (write "diffraction angle"), the name of the radiation line, Miller \
indices, numeric ratios, and counting words of every kind, including "one", "two", \
"both", "single", "pair", "first", "second", "half" and "double". Refer to cells by the \
names the list below gives them, and to quantities by name.

You are shown which values exist, not the values themselves. These are the placeholders \
you may use, written exactly as they should appear in the template. The format after the \
colon prints a sensible number of digits, so copy it unchanged:

{menu}
{facts}
The renderer adds Å after lengths and ° after angles itself, so write no unit after those \
placeholders. It also opens the report with a line stating the solver's status, which you \
need not repeat word for word. Keep to plain letters and ordinary punctuation: brackets, \
slashes, percent signs and other symbols are rejected. Put at least a word between any two \
placeholders (or "±" between a value and its standard error), and no dash directly before \
one, so that every value stands on its own. Use the \
placeholders the argument needs and leave the rest out; a report that recites every field \
is harder to read than one that makes its point.

What makes the report worth reading is the reasoning between the numbers, and that \
reasoning needs no numbers. {guidance}

Write a single paragraph of connected prose, about as long as the abstract of a short \
paper, in the voice of a careful crystallographer addressing a colleague. Leave out \
headings, lists and label-then-value lines. Leave out sentences about what would hold \
under some other outcome, since the outcome is known. Describe only what the solvers \
reported, not how the plot looks."""

# Per-status text for NARRATE_PROMPT: (outcome, guidance).
STATUS_GUIDANCE = {
    "indexed": (
        "the indexing settled on a single cubic cell.",
        "Open with the conclusion: the centring type and the lattice parameter with its "
        "standard error. Then say why the assignment deserves confidence, which is a matter "
        "of how many peaks the cell accounts for, how closely calculated positions match "
        "observed ones, and whether any reflection the cell allows is absent from the data. "
        "If lower-ranked candidates were returned, a clause on why they lose (they would "
        "require reflections that are not observed, or they fit less closely) tells the "
        "reader more than listing them. Close with the caveat a careful reader would want: "
        "the standard error measures the internal consistency of the fit and does not "
        "include systematic effects such as sample displacement or an instrument offset.",
    ),
    "ambiguous": (
        "the leading candidate cells account for the same peaks equally well, and the "
        "solver could not choose between them.",
        "Say in the opening sentence that the pattern does not determine a unique cell, and "
        "present the leading cell and the alternative on an equal footing, each with its "
        "centring type and lattice parameter, without implying that the order means "
        "anything. Then give the reader what they most need. Explain why the cells cannot "
        "be told apart: centring types are distinguished by which reflections are "
        "systematically absent, and over a limited angular range a smaller cell of "
        "different centring can produce the same sequence of line positions as a larger "
        "one. Explain what would break the tie: a scan to higher angle, where the cells "
        "stop predicting the same lines; longer counting to search for a weak reflection "
        "that only the less restrictive cell allows; or independent knowledge such as the "
        "density or the expected structure type. Do not soften the ambiguity into a "
        "preference.",
    ),
    "abstain": (
        "the solver declined to report a cubic cell.",
        "State the abstention plainly at the start and give the solver's reason through its "
        "placeholder. Report what the peak search did find. Then help the reader decide "
        "what to do next: name the likely explanations (too few peaks above the noise to "
        "constrain a cell, a phase of lower symmetry, more than one phase, or spurious "
        "peaks) and the measurement or comparison that would show which applies. Do not "
        "suggest a cell. An abstention that is clearly explained is a result in its own "
        "right, and a forced cell would give a lattice parameter with no physical meaning.",
    ),
    "none": (
        "no indexing step was run, so only the peak search can be reported.",
        "Report what the peak search found and say plainly that no cell was sought, so the "
        "reader does not mistake the report for a failed indexing.",
    ),
}

# Flattened field leaf -> (meaning with unit, recommended format spec).
_CELL_FIELDS = {
    "lattice": ("centring type as a letter (P primitive, I body-centred, F face-centred)", ""),
    "a": ("lattice parameter, in angstrom", ".4f"),
    "a_stderr": ("standard error of that lattice parameter from the fit, in angstrom", ".2g"),
    "rms_residual": (
        "root-mean-square difference between observed and calculated peak positions, "
        "in degrees of diffraction angle",
        ".2g",
    ),
    "n_observed": ("number of observed peaks this cell accounts for", ""),
    "n_missing": (
        "number of reflections this cell allows inside the measured range that have no "
        "observed peak",
        "",
    ),
}
_STRING_LEAVES = {"lattice", "reason", "status"}
_INTEGER_LEAVES = {"count", "n_observed", "n_missing"}

# Same syntax as the renderer's placeholder pattern in contract.py.
_PLACEHOLDER = re.compile(r"\{\{\s*([\w.]+)\s*(?::\s*([^}\s]+))?\s*\}\}")


def field_menu(available_fields: list[str], status: str) -> list[tuple[str, str, str]]:
    """The fields worth narrating for this status, as (name, format spec, meaning)."""
    names = set(available_fields)
    menu: list[tuple[str, str, str]] = []
    for name in sorted(names):
        step, _, leaf = name.rpartition(".")
        if leaf == "noise_sigma":  # a find_peaks step
            n = sum(f"{step}.peaks.{i}.two_theta" in names for i in range(len(names)))
            menu.append((f"{step}.peaks.count", "", "number of peaks found"))
            if n:
                where = "position of the {} peak, in degrees of diffraction angle"
                menu.append((f"{step}.peaks.0.two_theta", ".2f", where.format("lowest-angle")))
            if n > 1:
                last = f"{step}.peaks.{n - 1}.two_theta"
                menu.append((last, ".2f", where.format("highest-angle")))
            noise = "noise level (standard deviation), in the intensity units of the pattern"
            menu.append((name, ".2g", noise))
            menu.append((f"{step}.wavelength", ".4f", "X-ray wavelength, in angstrom"))
        elif name.endswith(".candidates.count"):  # an index_cubic step
            cells = 0
            while f"{step}.{cells}.a" in names:
                second = "the alternative" if status == "ambiguous" else "the runner-up"
                rank = ("the leading cell", second)[cells] if cells < 2 else "a lower-ranked cell"
                for field, (meaning, spec) in _CELL_FIELDS.items():
                    menu.append((f"{step}.{cells}.{field}", spec, f"{rank}: {meaning}"))
                cells += 1
            if cells > 1:
                menu.append((name, "", "number of candidate cells the indexing returned"))
            reason = step.removesuffix("candidates") + "reason"
            if status != "indexed" and reason in names:  # empty when a cell was chosen
                menu.append((reason, "", "the solver's own statement of why it did not commit"))
    return menu


def check_placeholders(template: str, available_fields: list[str]) -> None:
    """Catch at narration time what the renderer would otherwise reject with no retry."""
    names = set(available_fields)
    for name, spec in _PLACEHOLDER.findall(template):
        if name not in names:
            raise ContractViolation(f"placeholder {{{{{name}}}}} is not an available field")
        leaf = name.rpartition(".")[2]
        sample = "x" if leaf in _STRING_LEAVES else 1 if leaf in _INTEGER_LEAVES else 1.0
        try:
            format(sample, spec)
        except ValueError:
            raise ContractViolation(f"format {spec!r} does not suit {{{{{name}}}}}") from None
    stray = re.search(r"[{}]", _PLACEHOLDER.sub("", template))
    if stray:
        raise ContractViolation("stray brace: placeholders are {{field}} or {{field:format}}")


def narrate_prompt(
    available_fields: list[str], status: str, facts: dict[str, str] | None = None
) -> str:
    outcome, guidance = STATUS_GUIDANCE.get(status, STATUS_GUIDANCE["none"])
    menu = "\n".join(
        f"- {{{{{name}{':' + spec if spec else ''}}}}}  {meaning}"
        for name, spec, meaning in field_menu(available_fields, status)
    )
    shown = ""
    if facts:
        shown = (
            "\nThe solver outputs that are words and not measurements are shown below so "
            "that you can choose the explanation that fits this case. In the template, "
            "still refer to them through their placeholders.\n\n"
            + "\n".join(f"- {k} is {v!r}" for k, v in sorted(facts.items()))
            + "\n"
        )
    return NARRATE_PROMPT.format(outcome=outcome, menu=menu, facts=shown, guidance=guidance)


class VLMPlanner:
    """`contract.Planner` backed by Claude. It sees the image but can only plan and narrate."""

    def __init__(self, client: anthropic.Anthropic, png: bytes, max_template_tries: int = 3):
        self.client, self.png, self.max_template_tries = client, png, max_template_tries
        self.template_retries = 0

    def plan(self, summary: dict[str, Any]) -> Plan:
        content = [_image_block(self.png), {"type": "text", "text": PLAN_PROMPT}]
        data = _json(_create(self.client, PLAN_SCHEMA, [{"role": "user", "content": content}]))
        return Plan(tuple(Step(s["id"], s["tool"], dict(s["args"])) for s in data["steps"]))

    def narrate(
        self, available_fields: list[str], status: str, facts: dict[str, str] | None = None
    ) -> str:
        # `facts` is unused by contract.run today; see narrate_prompt.
        prompt = narrate_prompt(available_fields, status, facts)
        messages: list = [{"role": "user", "content": prompt}]
        error = None
        for attempt in range(self.max_template_tries):
            response = _create(self.client, TEMPLATE_SCHEMA, messages)
            template = _json(response)["template"]
            try:
                check_template(template)
                check_placeholders(template, available_fields)
                return template
            except ContractViolation as e:
                error = e
                self.template_retries = attempt + 1
                messages.append({"role": "assistant", "content": response.content})
                messages.append(
                    {
                        "role": "user",
                        "content": f"The renderer rejected that template: {e}. Rewrite the "
                        "whole template with this corrected and the rest of its content kept.",
                    }
                )
        raise ContractViolation(f"no valid template after retries: {error}")


def contract_system(pattern: Pattern, client: anthropic.Anthropic | None = None) -> Answer:
    client = client or anthropic.Anthropic()
    report = run(VLMPlanner(client, render_png(pattern)), pattern)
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
