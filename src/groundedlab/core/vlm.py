"""Claude-backed systems for the benchmark.

Three ways of using the same vision-language model on the same task:

- `bare_system`      the model looks at the image and writes the answer.
- `tools_system`     the model has solver tools but writes its own final answer.
- `contract_system`  the model only plans and narrates; `contract.run` renders.

The instrument comes in as a `Domain`: its task statement, tools, image renderer
and the domain-specific sentences of the prompts. The scaffolding of the prompts,
the request handling and the usage accounting are here.

Requires `pip install groundedlab[vlm]` and Anthropic credentials.
"""

from __future__ import annotations

import base64
import inspect
import json
import re
import threading
from typing import Any

import anthropic

from .contract import ContractViolation, Plan, Step, check_template, run
from .domain import Domain
from .records import Answer

MODEL = "claude-opus-5-5"
EFFORT = "medium"
MAX_TOOL_TURNS = 8

_JSON_TYPES = {float: "number", int: "integer"}


def plan_schema(domain: Domain) -> dict[str, Any]:
    """Structured-output schema for a plan over the arguments each tool offers."""
    offered = [(tool, name) for tool in domain.tools for name in tool.offered]
    properties: dict[str, Any] = {
        name: {"type": "string", "description": f"Reference to an earlier step, e.g. ${name}"}
        for tool, name in offered
        if name in tool.refs
    }
    properties |= {
        name: {"type": _JSON_TYPES[tool.bounds[name][0]]}
        for tool, name in offered
        if name in tool.bounds
    }
    step = {
        "type": "object",
        "properties": {
            "id": {"type": "string"},
            "tool": {"type": "string", "enum": sorted(t.name for t in domain.tools)},
            "args": {"type": "object", "properties": properties, "additionalProperties": False},
        },
        "required": ["id", "tool", "args"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"steps": {"type": "array", "items": step}},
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


# --- 1. bare ---------------------------------------------------------------


def bare_system(domain: Domain, sample: Any, client: anthropic.Anthropic | None = None) -> Answer:
    client = client or anthropic.Anthropic()
    image = _image_block(domain.render_image(sample))
    content = [image, {"type": "text", "text": domain.prompts.task + domain.given(sample)}]
    data = _json(_create(client, domain.answer_schema, [{"role": "user", "content": content}]))
    return domain.parse_answer(data, [])  # nothing the model wrote is solver-backed


# --- 2. free-form tools ------------------------------------------------------


def _numeric_leaves(obj: Any, out: list[str]) -> None:
    if isinstance(obj, dict):
        for v in obj.values():
            _numeric_leaves(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _numeric_leaves(v, out)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out.append(str(obj))


def _run_free_tool(domain: Domain, name: str, args: dict, sample: Any) -> Any:
    tool = next((t for t in domain.free_tools if t.schema["name"] == name), None)
    if tool is None:
        raise ValueError(f"unknown tool {name}")
    return tool.run(sample, args)


def tools_system(domain: Domain, sample: Any, client: anthropic.Anthropic | None = None) -> Answer:
    client = client or anthropic.Anthropic()
    prompt = domain.prompts.task + " Solver tools that operate on the raw data are available."
    prompt += domain.given(sample)
    image = _image_block(domain.render_image(sample))
    messages: list = [{"role": "user", "content": [image, {"type": "text", "text": prompt}]}]
    schemas = [t.schema for t in domain.free_tools]
    traceable: list[str] = []
    for _ in range(MAX_TOOL_TURNS):
        response = _create(client, domain.answer_schema, messages, tools=schemas)
        if response.stop_reason != "tool_use":
            return domain.parse_answer(_json(response), traceable)
        messages.append({"role": "assistant", "content": response.content})
        results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            try:
                output = _run_free_tool(domain, block.name, dict(block.input), sample)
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


def plan_prompt(domain: Domain) -> str:
    p = domain.prompts
    lines = []
    for tool in domain.tools:
        defaults = inspect.signature(tool.fn).parameters
        line = f"- {tool.name}({', '.join(tool.offered)}) {tool.description}."
        for name in (n for n in tool.offered if n in tool.refs):
            makers = " or ".join(t.name for t in domain.tools if t.returns is tool.refs[name])
            line += (
                f" Its {name} argument refers to a {makers} step and is written as $ followed "
                "by that step's id."
            )
        numeric = [f"{n} {defaults[n].default}" for n in tool.offered if n in tool.bounds]
        lines.append(line + (f" Defaults: {', '.join(numeric)}." if numeric else ""))
    ranges = "; ".join(
        f"{name} {low:g} to {high:g}"
        for tool in domain.tools
        for name, (_, low, high) in tool.bounds.items()
    )
    return (
        f"{p.plan_intro}\n\n"
        f"In this pipeline you do not read values off the {p.image_word}. Deterministic "
        "solvers work on the raw data behind the image, so that every number in the final "
        "report can be traced to a recorded calculation. Your part at this stage is to decide "
        "which solver calls to run; afterwards you will be asked to interpret what they "
        "returned.\n\n"
        "The solvers are:\n" + "\n".join(lines) + "\n\n"
        f"{p.plan_guidance} Leave an argument out to accept its default. Step ids are short "
        f"plain identifiers such as {' and '.join(p.example_ids)}, made of letters and "
        "underscores only (no digits); they become the prefixes of the field names used in "
        f"the report. Arguments outside these ranges are refused: {ranges}. Any argument you "
        "move off its default is disclosed in the report."
    )


# Slots in braces are filled by `narrate_prompt`, the domain's from `Prompts`.
NARRATE_PROMPT = """\
You are writing the interpretation paragraph of {report}. {analysis} on the raw \
data by deterministic solvers, and the outcome is known: {outcome}

You write the report as a template. Wherever a measured or fitted value belongs you put a \
placeholder, and a renderer substitutes the solver's value. That is what lets a reader \
trust every number in the report: none of them was typed by a language model. To keep the \
guarantee, the renderer rejects any template with a digit or a number word outside a \
placeholder. This reaches further than results. It also excludes {excluded}, and counting \
words of every kind, including "one", "two", \
"both", "single", "pair", "first", "second", "half" and "double". Refer to {things} by the \
names the list below gives them, and to quantities by name.

You are shown which values exist, not the values themselves. These are the placeholders \
you may use, written exactly as they should appear in the template. The format after the \
colon prints a sensible number of digits, so copy it unchanged:

{menu}
{facts}
The renderer adds {unit_note} itself, so write no unit after those \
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
paper, in the voice of {voice} addressing a colleague. Leave out \
headings, lists and label-then-value lines. Leave out sentences about what would hold \
under some other outcome, since the outcome is known. Describe only what the solvers \
reported, not how the {image_word} looks."""

_STRING_LEAVES = {"reason", "status"}
_INTEGER_LEAVES = {"count"}

# Same syntax as the renderer's placeholder pattern in contract.py.
_PLACEHOLDER = re.compile(r"\{\{\s*([\w.]+)\s*(?::\s*([^}\s]+))?\s*\}\}")


def check_placeholders(domain: Domain, template: str, available_fields: list[str]) -> None:
    """Catch at narration time what the renderer would otherwise reject with no retry."""
    names = set(available_fields)
    strings, integers = _STRING_LEAVES | domain.text_fields, _INTEGER_LEAVES | domain.integer_fields
    for name, spec in _PLACEHOLDER.findall(template):
        if name not in names:
            raise ContractViolation(f"placeholder {{{{{name}}}}} is not an available field")
        leaf = name.rpartition(".")[2]
        sample = "x" if leaf in strings else 1 if leaf in integers else 1.0
        try:
            format(sample, spec)
        except ValueError:
            raise ContractViolation(f"format {spec!r} does not suit {{{{{name}}}}}") from None
    stray = re.search(r"[{}]", _PLACEHOLDER.sub("", template))
    if stray:
        raise ContractViolation("stray brace: placeholders are {{field}} or {{field:format}}")


def narrate_prompt(
    domain: Domain, available_fields: list[str], status: str, facts: dict[str, str] | None = None
) -> str:
    p = domain.prompts
    outcome, guidance = p.status_guidance.get(status, p.status_guidance["none"])
    menu = "\n".join(
        f"- {{{{{name}{':' + spec if spec else ''}}}}}  {meaning}"
        for name, spec, meaning in domain.field_menu(available_fields, status)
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
    return NARRATE_PROMPT.format(
        report=p.report,
        analysis=p.analysis,
        outcome=outcome,
        excluded=", ".join([*p.excluded_notation, "numeric ratios"]),
        things=p.things,
        menu=menu,
        facts=shown,
        unit_note=p.unit_note,
        guidance=guidance,
        voice=p.voice,
        image_word=p.image_word,
    )


class VLMPlanner:
    """`contract.Planner` backed by Claude. It sees the image but can only plan and narrate."""

    def __init__(
        self,
        domain: Domain,
        client: anthropic.Anthropic,
        png: bytes,
        max_template_tries: int = 3,
        given: str = "",
    ):
        self.domain, self.client, self.png, self.given = domain, client, png, given
        self.max_template_tries = max_template_tries
        self.template_retries = 0

    def plan(self, summary: dict[str, Any]) -> Plan:
        # The planner gets what the other systems are given, so the comparison is fair.
        # It cannot pass it on: arguments are bounded and a template may hold no digit.
        text = plan_prompt(self.domain) + self.given
        content = [_image_block(self.png), {"type": "text", "text": text}]
        schema = plan_schema(self.domain)
        data = _json(_create(self.client, schema, [{"role": "user", "content": content}]))
        return Plan(tuple(Step(s["id"], s["tool"], dict(s["args"])) for s in data["steps"]))

    def narrate(
        self, available_fields: list[str], status: str, facts: dict[str, str] | None = None
    ) -> str:
        # `facts` is unused by contract.run today; see narrate_prompt.
        prompt = narrate_prompt(self.domain, available_fields, status, facts)
        messages: list = [{"role": "user", "content": prompt}]
        error = None
        for attempt in range(self.max_template_tries):
            response = _create(self.client, TEMPLATE_SCHEMA, messages)
            template = _json(response)["template"]
            try:
                check_template(self.domain, template)
                check_placeholders(self.domain, template, available_fields)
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


def contract_system(
    domain: Domain, sample: Any, client: anthropic.Anthropic | None = None
) -> Answer:
    client = client or anthropic.Anthropic()
    planner = VLMPlanner(domain, client, domain.render_image(sample), given=domain.given(sample))
    return domain.report_answer(run(domain, planner, sample))
