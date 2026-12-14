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

Nothing here knows an instrument: tools, units and the sample type come from the
`Domain` passed to every function.
"""

from __future__ import annotations

import inspect
import math
import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Protocol

from .domain import Domain, Tool
from .records import StepRecord, has_status, to_jsonable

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


# --- plan execution ----------------------------------------------------------

# Planner-chosen numbers steer the answer, so each has a (type, low, high) range
# in `Tool.bounds` inside which the solver still means what its name says.
# Defaults are read from the solver signatures; any departure is disclosed by
# `render`.
_REF = re.compile(r"\$([A-Za-z_]+)")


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


def _resolve(
    step: Step, tool: Tool, outputs: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validated solver kwargs, and the numeric ones that depart from the default."""
    allowed, refs = {*tool.bounds, *tool.refs}, tool.refs
    if not isinstance(step.args, dict) or not all(isinstance(k, str) for k in step.args):
        raise ContractViolation(f"{step.id}: args must be an object")
    if set(step.args) - allowed or set(refs) - set(step.args):
        raise ContractViolation(
            f"{step.id}: arguments must be within {sorted(allowed)} and include {sorted(refs)}"
        )
    defaults = inspect.signature(tool.fn).parameters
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
            kwargs[name] = _number(f"{step.id}.{name}", value, *tool.bounds[name])
            if kwargs[name] != defaults[name].default:
                chosen[name] = kwargs[name]
    return kwargs, chosen


def execute(domain: Domain, plan: Plan, sample: Any) -> list[StepRecord]:
    steps = getattr(plan, "steps", None)
    if not isinstance(steps, (tuple, list)) or len(steps) > MAX_STEPS:
        raise ContractViolation(f"a plan is a list of at most {MAX_STEPS} steps")
    outputs: dict[str, Any] = {}
    records: list[StepRecord] = []
    for step in steps:
        if not isinstance(step, Step) or not isinstance(step.id, str):
            raise ContractViolation("plan steps must be Step objects with string ids")
        # Ids are printed in renderer-written text, so they obey the prose rules.
        if not re.fullmatch(r"[A-Za-z_]{1,24}", step.id) or step.id in outputs:
            raise ContractViolation(f"bad or duplicate step id {step.id!r}: letters and _ only")
        _check_prose(domain, step.id.replace("_", " "))
        tool = domain.tool(step.tool) if isinstance(step.tool, str) else None
        if tool is None:
            raise ContractViolation(f"unknown tool {step.tool!r}")
        kwargs, chosen = _resolve(step, tool, outputs)
        output = tool.fn(sample, **kwargs) if tool.on_sample else tool.fn(**kwargs)
        outputs[step.id] = output
        flat: dict[str, Any] = {}
        _flatten(step.id, to_jsonable(output), flat)
        flat.update({f"{step.id}.args.{k}": v for k, v in chosen.items()})
        records.append(StepRecord(step.id, step.tool, dict(step.args), output, flat))
    return records


# --- template rules ----------------------------------------------------------

# Prose is checked after NFKC against this alphabet plus the domain's
# `prose_symbols` (unit glyphs, Greek letters). No digits, no other scripts, no
# invisible characters, no markup (& < # *), no operators that could sign or
# combine values (+ / ^ %), and no square brackets: those mark renderer-written
# text.
_BASE_ALPHABET = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    " \n.,;:!?()'\"-=–—‘’“”±"
)
_PLACEHOLDER = re.compile(r"\{\{(.*?)\}\}", re.DOTALL)
# Precision only: no fill, width, sign, grouping, %, e or any other transform.
_BODY = re.compile(r"\s*([A-Za-z_][\w.]*)\s*(?::\s*\.(\d)([fg]))?\s*")
_BEFORE, _AFTER, _DASHES = {"", *" \n(=±'\"‘“"}, {"", *" \n.,;:!?)'\"’”"}, {*"-–—"}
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


@lru_cache(maxsize=None)
def _alphabet(domain: Domain) -> frozenset[str]:
    return _BASE_ALPHABET | frozenset(domain.prose_symbols)


def _symbol(suffix: str) -> str:
    """A unit as it would read in prose, which is NFKC-normalised before checking."""
    return unicodedata.normalize("NFKC", suffix.strip())


@lru_cache(maxsize=None)
def _unit_claim(domain: Domain) -> re.Pattern | None:
    """Matches one of the domain's units written in prose right after a value.
    A unit that ends in a letter must end the word, so "K" is not found in "Kept"."""
    symbols = sorted({_symbol(s) for s in domain.units.values()}, key=len, reverse=True)
    units = [
        re.escape(s) + ("(?![A-Za-z])" if s[-1].isascii() and s[-1].isalpha() else "")
        for s in symbols
    ]
    return re.compile(f" ?({'|'.join(units)})") if units else None


def _check_prose(domain: Domain, prose: str) -> None:
    alphabet = _alphabet(domain)
    for ch in prose:
        if ch not in alphabet:
            name = unicodedata.name(ch, f"U+{ord(ch):04X}")
            raise ContractViolation(f"character outside the prose alphabet: {ch!r} ({name})")
    m = _LOOKALIKE.search(prose)
    if m:
        raise ContractViolation(f"template contains letters that read as a number: {m.group(0)!r}")
    # Also catch sevenItems, se-ven and s e v e n.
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


def _parse(domain: Domain, template: str) -> tuple[list[str], list[tuple[str, str]]]:
    """Check a template; return its prose pieces and the (key, spec) between them."""
    if not isinstance(template, str) or len(template) > MAX_TEMPLATE_CHARS:
        raise ContractViolation(f"a template is at most {MAX_TEMPLATE_CHARS} characters of text")
    # NFKC would turn a lone numeral such as U+2164 into an innocent-looking letter.
    if any(unicodedata.numeric(ch, None) is not None and not ch.isascii() for ch in template):
        raise ContractViolation("template contains a non-ASCII numeral")
    parts = _PLACEHOLDER.split(unicodedata.normalize("NFKC", template))
    prose, holes = parts[::2], []
    for text in prose:
        _check_prose(domain, text)
    unit_claim = _unit_claim(domain)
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
        # A unit written in the prose may touch its value; it must be the field's own.
        claimed = unit_claim.match(after) if unit_claim else None
        glued_unit = claimed is not None and claimed.start(1) == 0
        alone = before[-1:] in _BEFORE and (after[:1] in _AFTER or glued_unit)
        if not alone or before.rstrip(" ")[-1:] in _DASHES:
            raise ContractViolation(f"{hole} must stand alone, set off by spaces or punctuation")
        if i and not (re.search(r"\s", before) and re.search(r"[A-Za-z]{2}|[±,;]", before)):
            raise ContractViolation(f"{hole} must be separated from the previous one by words")
        if claimed and claimed.group(1) != _symbol(domain.unit(key)):
            raise ContractViolation(f"{hole} is not a quantity in {claimed.group(1)}")
        holes.append((key, spec))
    return prose, holes


def check_template(domain: Domain, template: str) -> None:
    """Raise ContractViolation unless the template obeys every static rule."""
    _parse(domain, template)


# --- rendering ---------------------------------------------------------------


@dataclass(frozen=True)
class Report:
    text: str  # renderer-written [status] line, narrative, [settings] line if any
    used_fields: tuple[str, ...]
    records: tuple[StepRecord, ...]
    narrative: str = ""  # the filled template alone
    status: str = "none"  # of the last step whose tool decides it; "none" if no such step ran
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
    figures whatever precision was asked for, and never uses e-notation. With a
    `g` format trailing zeros are dropped, but not so far that a float reads as
    a bare integer of fewer than MIN_SIG_FIGS digits: "5" would claim a count
    where the solver gave a rounded measurement."""
    if not isinstance(value, float) or not math.isfinite(value):
        return str(value)
    exponent = math.floor(math.log10(abs(value))) if value else 0
    digits, kind = (int(spec[0]), spec[1]) if spec else (6, "g")
    decimals = digits if kind == "f" else max(0, digits - 1 - exponent)
    text = format(value, f".{max(decimals, MIN_SIG_FIGS - 1 - exponent)}f")
    if kind != "g" or "." not in text:
        return text
    short = text.rstrip("0").rstrip(".")
    if "." in short or len(short.lstrip("-")) >= MIN_SIG_FIGS:
        return short
    return format(value, f".{max(0, MIN_SIG_FIGS - 1 - exponent)}f")


def render(domain: Domain, template: str, records: list[StepRecord]) -> Report:
    prose, holes = _parse(domain, template)
    fields = available_fields(records)
    unit_claim = _unit_claim(domain)
    used: list[str] = []

    def value(key: str, spec: str = "", following: str = "") -> str:
        if key not in fields:
            raise ContractViolation(f"placeholder {{{{{key}}}}} has no solver output")
        used.append(key)
        # The renderer writes the unit unless the template already has it; `_parse`
        # has checked that a unit written there is the right one.
        written = unit_claim is not None and unit_claim.match(following)
        return _show(fields[key], spec) + ("" if written else domain.unit(key))

    narrative = prose[0] + "".join(
        value(key, spec, prose[i + 1]) + prose[i + 1] for i, (key, spec) in enumerate(holes)
    )
    # Disclosures the planner cannot omit: the status of every step that decides
    # the report's, any other status that is not a committed one, and every solver
    # setting moved off the default. A supporting step that went well gets no line,
    # so its "all is well" cannot be read as the status of the report.
    status, supporting = [], []
    for r in records:
        if not has_status(r.output):
            continue
        decides = _decides(domain, r)
        if not decides and r.output.status in domain.committed:
            continue
        reason = f": {value(f'{r.step_id}.reason')}" if r.output.reason else ""
        state = value(f"{r.step_id}.status")
        if decides:
            status.append(f"[solver status of step {r.step_id}: {state}{reason}]")
        else:
            supporting.append(f"[solver status of supporting step {r.step_id}: {state}{reason}]")
    chosen = [f"{k} = {value(k)}" for k in fields if ".args." in k]
    lines = (status or [f"[solver status: {domain.no_status}]"]) + supporting
    lines.append(narrative)
    if chosen:
        settings = "; ".join(chosen)
        lines.append(f"[solver settings changed from the defaults by the planner: {settings}]")
    calls = {
        r.step_id: f"{r.tool}({', '.join(f'{k}={v}' for k, v in r.args.items())})" for r in records
    }
    provenance = [
        f"[{key} = {fields[key]} {domain.unit(key).strip()}".rstrip() + f", from {calls[key.split('.')[0]]}]"
        for key in dict.fromkeys(used)
    ]
    return Report(
        "\n".join(lines),
        tuple(used),
        tuple(records),
        narrative,
        last_status(records, domain),
        "\n".join(provenance),
    )


def _decides(domain: Domain | None, record: StepRecord) -> bool:
    tool = domain.tool(record.tool) if domain is not None else None
    return tool is None or tool.decides_status


def last_status(records: list[StepRecord], domain: Domain | None = None) -> str:
    """Status of the last step that reports one, or "none". With the domain, only
    steps whose tool decides the report's status count."""
    return next(
        (r.output.status for r in reversed(records) if has_status(r.output) and _decides(domain, r)),
        "none",
    )


def _check_summary(value: Any) -> None:
    items = value.items() if isinstance(value, dict) else enumerate(value)
    for key, v in items:
        if isinstance(v, (dict, list, tuple)):
            _check_summary(v)
        elif not isinstance(v, str) or any(ch.isnumeric() for ch in v):
            raise ValueError(f"planner summary must be non-numeric text, got {key!r}: {v!r}")


def run(domain: Domain, planner: Planner, sample: Any) -> Report:
    """Plan, execute, narrate, render. The only path to a report."""
    # The domain's summary withholds the sample's name: file names can carry the
    # answer or instructions.
    summary = domain.summary(sample)
    _check_summary(summary)
    summary = {**summary, "tools": sorted(t.name for t in domain.tools)}
    records = execute(domain, planner.plan(summary), sample)
    template = planner.narrate(sorted(available_fields(records)), last_status(records, domain))
    return render(domain, template, records)
