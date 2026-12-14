"""The interface between the core and one instrument.

A `Domain` is everything the core needs to know about an instrument: its solver
tools, the units of their outputs, how to show a sample to a model, the
domain-specific sentences of the prompts, the vocabulary for classifying numbers
in a report, and a benchmark. The core never looks inside a sample or a truth.

Conventions the core relies on:

- A tool returns a (frozen) dataclass. Its fields, flattened to dotted names, are
  what a template may cite. A field declared with `metadata={"cite": False}` is
  working data for later steps only and is never cited, shown or sent to a model.
- A tool output with `status` and `reason` attributes gets a renderer-written
  status line; `Domain.committed` names the statuses that claim a definite answer.
  The report's own status is that of the last such step whose tool has
  `decides_status` (the default).
- Defaults of numeric arguments are read from the tool function's signature.
"""

from __future__ import annotations

import importlib
import unicodedata
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Callable, Mapping

from .records import Answer, Case
from .traceability import GENERIC, ClaimRules, Constant

if TYPE_CHECKING:
    from .contract import Planner, Report


@dataclass(frozen=True)
class Tool:
    """A deterministic solver the planner may call."""

    name: str
    fn: Callable[..., Any]  # fn(sample, **args) if on_sample, else fn(**args)
    description: str  # one line for the plan prompt, completing "<name>(<args>) ..."
    # Numeric arguments: name -> (int or float, low, high). Anything else is refused.
    bounds: Mapping[str, tuple[type, float, float]] = field(default_factory=dict)
    # Required arguments written as $<id of an earlier step>: name -> output type.
    refs: Mapping[str, type] = field(default_factory=dict)
    on_sample: bool = True
    returns: type | None = None  # output type, so prompts can say what a reference points to
    advertised: tuple[str, ...] | None = None  # arguments offered to a model; default all
    # Whether this tool's status is the report's. A tool that only supports the answer
    # (a check, a preparation step) sets False: its status never stands for the report,
    # and the renderer states it only when it is not one of `Domain.committed`.
    decides_status: bool = True

    @property
    def offered(self) -> tuple[str, ...]:
        return (*self.refs, *self.bounds) if self.advertised is None else self.advertised


@dataclass(frozen=True)
class FreeTool:
    """A tool for the unconstrained `tools` system: the model supplies any numbers."""

    schema: dict[str, Any]  # name, description, input_schema, as sent to the model
    run: Callable[[Any, dict[str, Any]], Any]  # (sample, model arguments) -> JSON-able output


@dataclass(frozen=True)
class Prompts:
    """The domain's sentences; the scaffolding around them lives in `core.vlm`."""

    task: str  # the whole task statement for the bare and tools systems
    plan_intro: str  # what the image shows and what is wanted
    plan_guidance: str  # the usual plan and when the image should change it
    example_ids: tuple[str, ...]  # step ids to suggest
    report: str  # "a <kind of> report for <reader>"
    analysis: str  # "<What was computed> have already been run"
    unit_note: str  # "<unit> after <quantities> and ..."
    voice: str  # "a careful <specialist>"
    # status -> (the outcome in a clause, guidance for narrating it); "none" is the fallback.
    status_guidance: Mapping[str, tuple[str, str]]
    excluded_notation: tuple[str, ...] = ()  # notation with digits the template may not use
    things: str = "results"  # what the menu's names refer to
    image_word: str = "image"  # how the rendered sample is called


@dataclass(frozen=True)
class Benchmark:
    tiers: tuple[str, ...]
    build_cases: Callable[[int, int, tuple[str, ...]], list[Case]]  # (n, seed, tiers)
    # Domain metrics for one case; must hold a boolean under `correct`.
    score: Callable[[Any, Any], dict[str, Any]]
    means: Mapping[str, str]  # summary key -> row key, averaged over cases ignoring NaN
    baseline: Callable[[], "Planner"]  # the rule-based planner: the no-model system
    correct: str = "correct"
    datasets: Mapping[str, Callable[[], list[Case]]] = field(default_factory=dict)  # --real


@dataclass(frozen=True, eq=False)
class Domain:
    name: str
    tools: tuple[Tool, ...]
    units: Mapping[str, str]  # field leaf name -> suffix the renderer appends, e.g. " K"
    statuses: tuple[str, ...]  # every status a tool can return
    committed: frozenset[str]  # those that claim a definite answer
    no_status: str  # status line text when no status-bearing step was run
    # Planner context. Strings without digits only, and nothing that could carry the
    # answer or instructions (a file name can).
    summary: Callable[[Any], dict[str, Any]]
    render_image: Callable[[Any], bytes]  # PNG shown to the model
    prompts: Prompts
    # (available field names, status) -> [(field, format spec, meaning with unit)]
    field_menu: Callable[[list[str], str], list[tuple[str, str, str]]]
    answer_schema: dict[str, Any]  # structured answer of the bare and tools systems
    parse_answer: Callable[[dict[str, Any], list[str]], Answer]  # (model JSON, traceable values)
    report_answer: Callable[["Report"], Answer]  # the same answer type from a contract report
    benchmark: Benchmark
    free_tools: tuple[FreeTool, ...] = ()
    claims: ClaimRules = GENERIC
    prose_symbols: str = ""  # characters allowed in prose beyond the base alphabet
    text_fields: frozenset[str] = frozenset()  # leaves holding strings (status, reason are known)
    # What the task gives for this one sample, as text (an instrument setting from the
    # file header, say). Appended to the task of the bare and tools systems and to the
    # plan prompt; never shown when a template is written.
    case_text: Callable[[Any], str] | None = None
    # The same values for the claim classifier, each marked `given=True`: a report that
    # quotes one is repeating the task, not inventing a number.
    case_constants: Callable[[Any], tuple[Constant, ...]] | None = None
    integer_fields: frozenset[str] = frozenset()  # leaves holding integers (count is known)

    def __post_init__(self) -> None:
        for ch in self.prose_symbols:
            if (
                unicodedata.numeric(ch, None) is not None
                or unicodedata.category(ch)[0] in "NC"
                or ch in "[]{}"
                or unicodedata.normalize("NFKC", ch) != ch
            ):
                raise ValueError(f"prose symbol {ch!r} could write a number or forge renderer text")
        for leaf, suffix in self.units.items():
            if not suffix.strip() or any(ch.isdecimal() or ch in "[]{}" for ch in suffix):
                raise ValueError(f"bad unit suffix {suffix!r} for {leaf!r}")
        if len({t.name for t in self.tools}) != len(self.tools):
            raise ValueError("duplicate tool name")
        if not self.committed <= set(self.statuses):
            raise ValueError("committed statuses must be among statuses")

    def tool(self, name: str) -> Tool | None:
        return next((t for t in self.tools if t.name == name), None)

    def given(self, sample: Any) -> str:
        """The per-sample text, as a paragraph to append to a prompt, or ''."""
        text = self.case_text(sample) if self.case_text else ""
        return f"\n\n{text}" if text else ""

    def claim_rules(self, sample: Any = None) -> ClaimRules:
        """The domain's vocabulary, with what the task gave for this sample added."""
        extra = self.case_constants(sample) if self.case_constants and sample is not None else ()
        return replace(self.claims, constants=(*self.claims.constants, *extra)) if extra else self.claims

    def unit(self, key: str) -> str:
        """The renderer's unit suffix for a dotted field name, or ''."""
        return self.units.get(key.rsplit(".", 1)[-1], "")


_REGISTRY: dict[str, Domain] = {}


def register(domain: Domain) -> Domain:
    _REGISTRY[domain.name] = domain
    return domain


def get_domain(name: str) -> Domain:
    """Look a domain up; `groundedlab.<name>.domain` is imported on first use and
    is expected to call `register`."""
    if name not in _REGISTRY and name.isidentifier():
        package = f"{__package__.rpartition('.')[0]}.{name}"
        try:
            importlib.import_module(f"{package}.domain")
        except ModuleNotFoundError as e:
            if e.name not in (package, f"{package}.domain"):
                raise
    if name not in _REGISTRY:
        raise KeyError(f"unknown domain {name!r}; known: {sorted(_REGISTRY)}")
    return _REGISTRY[name]
