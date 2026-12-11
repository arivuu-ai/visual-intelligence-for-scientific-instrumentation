"""The verification contract.

A planner (a VLM, or anything else) may produce exactly two things:

1. a Plan: an ordered list of tool calls with JSON arguments, and
2. a narrative template: prose containing `{{step.field}}` placeholders.

It never writes a number. The executor runs the plan with deterministic
solvers, and the renderer fills placeholders from solver output only. A
template containing any digit outside a placeholder is rejected, so every
number in a rendered report is traceable to a recorded solver call.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from .solvers import find_peaks, index_cubic
from .types import IndexResult, Pattern, PeakList, StepRecord, to_jsonable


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

# name -> (callable, allowed argument names, required input type or None)
_REF = re.compile(r"^\$([A-Za-z_]\w*)$")


def _tool_find_peaks(ctx: "_Context", **kw: Any) -> PeakList:
    return find_peaks(ctx.pattern, **kw)


def _tool_index_cubic(ctx: "_Context", peaks: PeakList, **kw: Any) -> IndexResult:
    if not isinstance(peaks, PeakList):
        raise ContractViolation("index_cubic.peaks must reference a find_peaks step")
    return index_cubic(peaks, **kw)


TOOLS: dict[str, tuple[Callable[..., Any], frozenset[str]]] = {
    "find_peaks": (
        _tool_find_peaks,
        frozenset({"min_snr", "baseline_window_deg", "min_separation_deg"}),
    ),
    "index_cubic": (_tool_index_cubic, frozenset({"peaks", "tol_deg", "min_peaks", "top_k"})),
}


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


def execute(plan: Plan, pattern: Pattern) -> list[StepRecord]:
    ctx = _Context(pattern)
    records: list[StepRecord] = []
    for step in plan.steps:
        if not re.fullmatch(r"[A-Za-z_]\w*", step.id) or step.id in ctx.outputs:
            raise ContractViolation(f"bad or duplicate step id {step.id!r}")
        if step.tool not in TOOLS:
            raise ContractViolation(f"unknown tool {step.tool!r}")
        fn, allowed = TOOLS[step.tool]
        unknown = set(step.args) - allowed
        if unknown:
            raise ContractViolation(f"{step.tool}: unknown arguments {sorted(unknown)}")
        resolved = {}
        for k, v in step.args.items():
            m = _REF.match(v) if isinstance(v, str) else None
            if m:
                if m.group(1) not in ctx.outputs:
                    raise ContractViolation(f"{step.id}: reference to unknown step {v}")
                resolved[k] = ctx.outputs[m.group(1)]
            else:
                resolved[k] = v
        output = fn(ctx, **resolved)
        ctx.outputs[step.id] = output
        flat: dict[str, Any] = {}
        _flatten(step.id, to_jsonable(output), flat)
        records.append(StepRecord(step.id, step.tool, dict(step.args), output, flat))
    return records


# --- rendering ---------------------------------------------------------------

_PLACEHOLDER = re.compile(r"\{\{\s*([\w.]+)\s*(?::\s*([^}\s]+))?\s*\}\}")
_NUMBER_WORDS = re.compile(
    r"\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"dozen|hundred|thousand|half|double|twice)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Report:
    text: str
    used_fields: tuple[str, ...]
    records: tuple[StepRecord, ...]


def available_fields(records: list[StepRecord]) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    for r in records:
        fields.update(r.flat)
    return fields


def check_template(template: str) -> None:
    prose = _PLACEHOLDER.sub("", template)
    if re.search(r"\d", prose):
        raise ContractViolation("template contains a digit outside a placeholder")
    m = _NUMBER_WORDS.search(prose)
    if m:
        raise ContractViolation(f"template spells out a quantity: {m.group(0)!r}")


def render(template: str, records: list[StepRecord]) -> Report:
    check_template(template)
    fields = available_fields(records)
    used: list[str] = []

    def sub(m: re.Match[str]) -> str:
        key, fmt = m.group(1), m.group(2)
        if key not in fields:
            raise ContractViolation(f"placeholder {{{{{key}}}}} has no solver output")
        used.append(key)
        value = fields[key]
        try:
            if fmt:
                return format(value, fmt)
            # Unformatted floats print at six significant figures, not full repr.
            return format(value, ".6g") if isinstance(value, float) else str(value)
        except (ValueError, TypeError) as e:
            raise ContractViolation(f"bad format {fmt!r} for {key}") from e

    return Report(_PLACEHOLDER.sub(sub, template), tuple(used), tuple(records))


def run(planner: Planner, pattern: Pattern) -> Report:
    """Plan, execute, narrate, render. The only path to a report."""
    summary = {"name": pattern.name, "kind": "powder_xrd", "tools": sorted(TOOLS)}
    records = execute(planner.plan(summary), pattern)
    status = next(
        (r.output.status for r in reversed(records) if isinstance(r.output, IndexResult)), "none"
    )
    template = planner.narrate(sorted(available_fields(records)), status)
    return render(template, records)
