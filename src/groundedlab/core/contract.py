"""The verification contract.

A planner (a VLM, or anything else) may produce exactly two things:

1. a Plan: an ordered list of tool calls with JSON arguments, and
2. a narrative template: prose containing `{{step.field}}` placeholders.

It never writes a number. The executor validates and runs the plan with
deterministic solvers, and the renderer fills placeholders from solver output
only. Prose is restricted to a small alphabet with no digits, so every digit in
a rendered report was printed by the renderer from a recorded solver call.
Text in square brackets is written by the renderer and cannot be written,
removed or imitated by the planner: solver status, units, non-default settings.
"""

from __future__ import annotations

import inspect
import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from .solvers import find_peaks, index_cubic
from .types import IndexResult, Pattern, PeakList, StepRecord, to_jsonable

MAX_STEPS = 8
MAX_TEMPLATE_CHARS = 4000


class ContractViolation(Exception):
    pass


@dataclass(frozen=True)
class Step:
    id: str
    tool: str
    args: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Plan:
    steps: tuple[Step, ...]


class Planner(Protocol):
    """Implement this for a VLM. `summary` is non-numeric context only."""

    def plan(self, summary: dict[str, Any]) -> Plan: ...

    def narrate(self, available_fields: list[str], status: str) -> str: ...


# --- tools -----------------------------------------------------------------

_REF = re.compile(r"\$([A-Za-z_]+)")


def _tool_find_peaks(ctx: "_Context", **kw: Any) -> PeakList:
    return find_peaks(ctx.pattern, **kw)


def _tool_index_cubic(ctx: "_Context", peaks: PeakList, **kw: Any) -> IndexResult:
    return index_cubic(peaks, **kw)


# name -> (callable, allowed argument names)
TOOLS: dict[str, tuple[Callable[..., Any], frozenset[str]]] = {
    "find_peaks": (
        _tool_find_peaks,
        frozenset({"min_snr", "baseline_window_deg", "min_separation_deg"}),
    ),
    "index_cubic": (_tool_index_cubic, frozenset({"peaks", "tol_deg", "min_peaks", "top_k", "max_unindexed"})),
}

# Planner-chosen numbers steer the answer, so each has a (type, low, high)
# range inside which the solver still means what its name says. Defaults are
# read from the solver signatures; any departure is disclosed by `render`.
_SOLVERS = {"find_peaks": find_peaks, "index_cubic": index_cubic}
ARG_BOUNDS: dict[str, dict[str, tuple[type, float, float]]] = {
    "find_peaks": {
        "min_snr": (float, 3.0, 100.0),
        "baseline_window_deg": (float, 1.0, 20.0),
        "min_separation_deg": (float, 0.05, 2.0),
    },
    "index_cubic": {
        "tol_deg": (float, 0.02, 0.3),
        "min_peaks": (int, 3, 20),
        "top_k": (int, 2, 10),  # at least two, so an alternative cell stays visible
        "max_unindexed": (int, 0, 5),
    },
}
_REF_ARGS = {"index_cubic": {"peaks": PeakList}}  # required, and must be a $reference


@dataclass
class _Context:
    pattern: Pattern
    outputs: dict[str, Any] = field(default_factory=dict)


def _flatten(prefix: str, obj: Any, out: dict[str, Any]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _flatten(f"{prefix}.{k}" if prefix else str(k), v, out)
    elif isinstance(obj, list):
        out[f"{prefix}.count" if prefix else "count"] = len(obj)
        for i, v in enumerate(obj):
            _flatten(f"{prefix}.{i}", v, out)
    else:
        out[prefix] = obj


def _number(where: str, value: Any, kind: type, low: float, high: float) -> float | int:
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    if ok and kind is int and float(value).is_integer():
        value = int(value)
    elif ok and kind is float:
        value = float(value)
    else:
        ok = False
    if not ok or not low <= value <= high:
        raise ContractViolation(f"{where} must be a finite {kind.__name__} in [{low}, {high}]")
    return value


def _resolve(step: Step, outputs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validated solver kwargs, and the numeric ones that depart from the default."""
    allowed, refs = TOOLS[step.tool][1], _REF_ARGS.get(step.tool, {})
    if not isinstance(step.args, dict) or not all(isinstance(k, str) for k in step.args):
        raise ContractViolation(f"{step.id}: args must be an object")
    if set(step.args) - allowed or set(refs) - set(step.args):
        raise ContractViolation(
            f"{step.id}: arguments must be within {sorted(allowed)} and include {sorted(refs)}"
        )
    defaults = inspect.signature(_SOLVERS[step.tool]).parameters
    kwargs: dict[str, Any] = {}
    chosen: dict[str, Any] = {}
    for name, value in step.args.items():
        if name in refs:
            m = _REF.fullmatch(value) if isinstance(value, str) else None
            if not m or not isinstance(outputs.get(m.group(1)), refs[name]):
                raise ContractViolation(
                    f"{step.id}.{name} must be $<id of an earlier {refs[name].__name__} step>"
                )
            kwargs[name] = outputs[m.group(1)]
        else:
            kwargs[name] = _number(f"{step.id}.{name}", value, *ARG_BOUNDS[step.tool][name])
            if kwargs[name] != defaults[name].default:
                chosen[name] = kwargs[name]
    return kwargs, chosen


def execute(plan: Plan, pattern: Pattern) -> list[StepRecord]:
    steps = getattr(plan, "steps", None)
    if not isinstance(steps, (tuple, list)) or len(steps) > MAX_STEPS:
        raise ContractViolation(f"a plan is a list of at most {MAX_STEPS} steps")
    ctx = _Context(pattern)
    records: list[StepRecord] = []
    for step in steps:
        if not isinstance(step, Step) or not isinstance(step.id, str):
            raise ContractViolation("plan steps must be Step objects with string ids")
        # Ids are printed in renderer-written text, so they obey the prose rules.
        if not re.fullmatch(r"[A-Za-z_]{1,24}", step.id) or step.id in ctx.outputs:
            raise ContractViolation(f"bad or duplicate step id {step.id!r}: letters and _ only")
        _check_prose(step.id.replace("_", " "))
        if not isinstance(step.tool, str) or step.tool not in TOOLS:
            raise ContractViolation(f"unknown tool {step.tool!r}")
        kwargs, chosen = _resolve(step, ctx.outputs)
        output = TOOLS[step.tool][0](ctx, **kwargs)
        ctx.outputs[step.id] = output
        flat: dict[str, Any] = {}
        _flatten(step.id, to_jsonable(output), flat)
        flat.update({f"{step.id}.args.{k}": v for k, v in chosen.items()})
        records.append(StepRecord(step.id, step.tool, dict(step.args), output, flat))
    return records


# --- template rules ----------------------------------------------------------

# Prose is checked after NFKC against this alphabet. No digits, no other
# scripts, no invisible characters, no markup (& < # *), no operators that
# could sign or combine values (+ / ^ %), and no square brackets: those mark
# renderer-written text.
_ALPHABET = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    " \n.,;:!?()'\"-=–—‘’“”Å°±θλαβσχμΔ"
)
_PLACEHOLDER = re.compile(r"\{\{(.*?)\}\}", re.DOTALL)
# Precision only: no fill, width, sign, grouping, %, e or any other transform.
_BODY = re.compile(r"\s*([A-Za-z_][\w.]*)\s*(?::\s*\.(\d)([fg]))?\s*")
_BEFORE, _AFTER, _DASHES = {"", *" \n(=±'\"‘“"}, {"", *" \n.,;:!?)'\"’”°Å"}, {*"-–—"}
MIN_SIG_FIGS = 3

# Words that state or scale a specific number. Vague quantifiers (several, few,
# many), "first"/"second" as references and "single" are allowed; see README.
_TENS = "twen|thir|for|fif|six|seven|eigh|nine"
_NUMBER_WORDS = re.compile(
    r"\b(?:(?:zero|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    rf"(?:thir|four|fif|six|seven|eigh|nine)teen|(?:{_TENS})t(?:y|ie)|hundred|thousand|"
    r"[mbtr]{1,2}illion|dozen|third|fifth|eighth|ninth|twelfth|quarter|couple|pair)"
    r"(?:s|th|ths|fold)?|half|halves|halved|double[ds]?|triple[ds]?|quadruple[ds]?|"
    r"twice|thrice|both|percent|percentage|squared|cubed|nil|nought|naught|pi|minus|negative|"
    # "one" as a count, but not as a pronoun: "no one", "one of", "one can".
    r"(?<!\bno )one(?! (?:of|can|may|might|could|should|would|must)\b))\b",
    re.IGNORECASE,
)
_ROMAN = re.compile(r"M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})")
_DIGITLIKE = "lIOoSsZzBbgq"
_LOOKALIKE = re.compile(
    rf"(?<![A-Za-z])(?:[lIO]{{2,}}|[{_DIGITLIKE}]+[.,][{_DIGITLIKE}]+)(?![A-Za-z])"
)
_SPELLED_OUT = re.compile(r"\b(?:[A-Za-z][ -]){2,}[A-Za-z]\b")  # "s e v e n"

_UNITS = {
    "Å": {"a", "a_stderr", "d_spacing", "wavelength"},
    "°": {
        "two_theta", "two_theta_obs", "two_theta_calc", "rms_residual", "fwhm",
        "tol_deg", "baseline_window_deg", "min_separation_deg",
    },
}
_UNIT_SUFFIX = {"Å": " Å", "°": "°", "": ""}


def _unit(key: str) -> str:
    leaf = key.rsplit(".", 1)[-1]
    return next((u for u, leaves in _UNITS.items() if leaf in leaves), "")


def _check_prose(prose: str) -> None:
    for ch in prose:
        if ch not in _ALPHABET:
            name = unicodedata.name(ch, f"U+{ord(ch):04X}")
            raise ContractViolation(f"character outside the prose alphabet: {ch!r} ({name})")
    m = _LOOKALIKE.search(prose)
    if m:
        raise ContractViolation(f"template contains letters that read as a number: {m.group(0)!r}")
    # Also catch sevenPeaks, se-ven and s e v e n.
    split = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", prose)
    joined = _SPELLED_OUT.sub(lambda s: re.sub("[ -]", "", s.group(0)), split)
    for text in (split, split.replace("-", ""), joined):
        m = _NUMBER_WORDS.search(text)
        if m:
            raise ContractViolation(f"template spells out a quantity: {m.group(0)!r}")
        for word in re.findall(r"[A-Za-z]{2,}", text):
            upper = word if word.isupper() or set(word) <= set("ivxIVX") else ""
            if upper and _ROMAN.fullmatch(upper.upper()):
                raise ContractViolation(f"template contains a Roman numeral: {word!r}")


def _parse(template: str) -> tuple[list[str], list[tuple[str, str]]]:
    """Check a template; return its prose pieces and the (key, spec) between them."""
    if not isinstance(template, str) or len(template) > MAX_TEMPLATE_CHARS:
        raise ContractViolation(f"a template is at most {MAX_TEMPLATE_CHARS} characters of text")
    # NFKC would turn a lone numeral such as U+2164 into an innocent-looking letter.
    if any(unicodedata.numeric(ch, None) is not None and not ch.isascii() for ch in template):
        raise ContractViolation("template contains a non-ASCII numeral")
    parts = _PLACEHOLDER.split(unicodedata.normalize("NFKC", template))
    prose, holes = parts[::2], []
    for text in prose:
        _check_prose(text)
    for i, body in enumerate(parts[1::2]):
        m = _BODY.fullmatch(body)
        if not m:
            raise ContractViolation(
                f"bad placeholder {{{{{body}}}}}: write {{{{field}}}}, {{{{field:.Nf}}}} or"
                " {{field:.Ng}} with a single digit N"
            )
        key, spec = m.group(1), (m.group(2) or "") + (m.group(3) or "")
        before, after = prose[i], prose[i + 1]
        # A value must stand alone: nothing may sign it, extend it or join it to
        # the next value into a new number.
        hole = f"placeholder {{{{{key}}}}}"
        alone = before[-1:] in _BEFORE and after[:1] in _AFTER
        if not alone or before.rstrip(" ")[-1:] in _DASHES:
            raise ContractViolation(f"{hole} must stand alone, set off by spaces or punctuation")
        if i and not (re.search(r"\s", before) and re.search(r"[A-Za-z]{2}|[±,;]", before)):
            raise ContractViolation(f"{hole} must be separated from the previous one by words")
        claimed = re.match(r" ?([Å°])", after)
        if claimed and claimed.group(1) != _unit(key):
            raise ContractViolation(f"{hole} is not a quantity in {claimed.group(1)}")
        holes.append((key, spec))
    return prose, holes


def check_template(template: str) -> None:
    """Raise ContractViolation unless the template obeys every static rule."""
    _parse(template)


# --- rendering ---------------------------------------------------------------


@dataclass(frozen=True)
class Report:
    text: str  # renderer-written [status] line, narrative, [settings] line if any
    used_fields: tuple[str, ...]
    records: tuple[StepRecord, ...]
    narrative: str = ""  # the filled template alone
    provenance: str = ""  # one line per value shown: field path, full value, solver call

    @property
    def full_text(self) -> str:
        return f"{self.text}\n{self.provenance}" if self.provenance else self.text


def available_fields(records: list[StepRecord]) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    for r in records:
        fields.update(r.flat)
    return fields


def _show(value: Any, spec: str = "") -> str:
    """Format a solver value. A float keeps at least MIN_SIG_FIGS significant
    figures whatever precision was asked for, and never uses e-notation."""
    if not isinstance(value, float) or not math.isfinite(value):
        return str(value)
    exponent = math.floor(math.log10(abs(value))) if value else 0
    digits, kind = (int(spec[0]), spec[1]) if spec else (6, "g")
    decimals = digits if kind == "f" else max(0, digits - 1 - exponent)
    text = format(value, f".{max(decimals, MIN_SIG_FIGS - 1 - exponent)}f")
    return text.rstrip("0").rstrip(".") if kind == "g" and "." in text else text


def render(template: str, records: list[StepRecord]) -> Report:
    prose, holes = _parse(template)
    fields = available_fields(records)
    used: list[str] = []

    def value(key: str, spec: str = "", following: str = "") -> str:
        if key not in fields:
            raise ContractViolation(f"placeholder {{{{{key}}}}} has no solver output")
        used.append(key)
        unit = _unit(key)
        # The renderer writes the unit unless the template already has the right one.
        written = bool(unit) and re.match(f" ?{unit}", following)
        return _show(fields[key], spec) + ("" if written else _UNIT_SUFFIX[unit])

    narrative = prose[0] + "".join(
        value(key, spec, prose[i + 1]) + prose[i + 1] for i, (key, spec) in enumerate(holes)
    )
    # Disclosures the planner cannot omit: the status of every indexing step and
    # every solver setting it moved off the default.
    status = []
    for r in records:
        if isinstance(r.output, IndexResult):
            reason = f": {value(f'{r.step_id}.reason')}" if r.output.reason else ""
            state = value(f"{r.step_id}.status")
            status.append(f"[solver status of step {r.step_id}: {state}{reason}]")
    chosen = [f"{k} = {value(k)}" for k in fields if ".args." in k]
    lines = status or ["[solver status: no indexing step was run]"]
    lines.append(narrative)
    if chosen:
        settings = "; ".join(chosen)
        lines.append(f"[solver settings changed from the defaults by the planner: {settings}]")
    calls = {
        r.step_id: f"{r.tool}({', '.join(f'{k}={v}' for k, v in r.args.items())})" for r in records
    }
    provenance = [
        f"[{key} = {fields[key]} {_unit(key)}".rstrip() + f", from {calls[key.split('.')[0]]}]"
        for key in dict.fromkeys(used)
    ]
    return Report("\n".join(lines), tuple(used), tuple(records), narrative, "\n".join(provenance))


def run(planner: Planner, pattern: Pattern) -> Report:
    """Plan, execute, narrate, render. The only path to a report."""
    # The pattern name is withheld: file names can carry the answer or instructions.
    summary = {"kind": "powder_xrd", "tools": sorted(TOOLS)}
    records = execute(planner.plan(summary), pattern)
    status = next(
        (r.output.status for r in reversed(records) if isinstance(r.output, IndexResult)), "none"
    )
    template = planner.narrate(sorted(available_fields(records)), status)
    return render(template, records)
