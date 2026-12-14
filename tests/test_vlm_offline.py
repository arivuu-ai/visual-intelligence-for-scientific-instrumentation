"""vlm.py against a scripted fake client. Nothing here touches the network."""

import copy
import json
import struct
from types import SimpleNamespace

import numpy as np
import pytest

anthropic = pytest.importorskip("anthropic")
pytest.importorskip("matplotlib")
httpx = pytest.importorskip("httpx")

from groundedxrd import vlm  # noqa: E402
from groundedxrd.contract import ContractViolation, Plan  # noqa: E402
from groundedxrd.synth import make_cubic  # noqa: E402
from test_narration_examples import EXAMPLES, PLAN, pattern_for, rendered_example  # noqa: E402


class FakeClient:
    """Replays scripted responses (or raises scripted exceptions) and records each request."""

    def __init__(self, *script):
        self.script, self.calls, self.messages = list(script), [], self

    def create(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def response(*blocks, stop="end_turn", tokens=(100, 20)):
    usage = SimpleNamespace(input_tokens=tokens[0], output_tokens=tokens[1])
    return SimpleNamespace(content=list(blocks), stop_reason=stop, usage=usage)


def text(data):
    return SimpleNamespace(type="text", text=data if isinstance(data, str) else json.dumps(data))


def tool_use(id, name, **input):
    return SimpleNamespace(type="tool_use", id=id, name=name, input=input)


def api_error(cls, status, message):
    request = httpx.Request("POST", "https://api.invalid/v1/messages")
    return cls(message, response=httpx.Response(status, request=request), body=None)


ANSWER = {
    "peak_two_theta": [38.5, 44.7],
    "status": "indexed",
    "candidates": [{"lattice": "F", "a": 4.05}],
    "report": "Face-centred cubic, a = 4.05 Å.",
}
PLAN_JSON = {
    "steps": [
        {"id": "peaks", "tool": "find_peaks", "args": {"min_snr": 6}},
        {"id": "index", "tool": "index_cubic", "args": {"peaks": "$peaks"}},
    ]
}


@pytest.fixture(autouse=True)
def clean_module_state():
    vlm.set_request_limit(None)
    vlm.reset_usage()
    yield
    vlm.set_request_limit(None)
    vlm.reset_usage()


@pytest.fixture(scope="module")
def pattern():
    return make_cubic("F", 4.05, np.random.default_rng(2))[0]


def assert_request_shape(call):
    assert call["model"] == "claude-opus-5-5"
    config = call["output_config"]
    assert config["effort"] == vlm.EFFORT
    assert config["format"]["type"] == "json_schema" and config["format"]["schema"]["type"] == "object"
    # Rejected by this model, or not allowed alongside structured output.
    assert not {"thinking", "temperature", "top_p", "top_k", "tool_choice"} & set(call)
    assert call["messages"][0]["role"] == "user"
    assert call["messages"][-1]["role"] == "user"  # no assistant prefill


# --- rendering and the bare system -------------------------------------------


def test_render_png_is_a_png_of_the_expected_size(pattern):
    png = vlm.render_png(pattern)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert struct.unpack(">II", png[16:24]) == (1800, 600)
    assert 10_000 < len(png) < 2_000_000


def test_bare_parses_the_answer_and_marks_nothing_traceable(pattern):
    client = FakeClient(response(text(ANSWER)))
    answer = vlm.bare_system(pattern, client)
    assert answer.peak_positions == [38.5, 44.7]
    assert (answer.status, answer.candidates) == ("indexed", [("F", 4.05)])
    assert answer.text == ANSWER["report"]
    assert answer.traceable_values == []

    (call,) = client.calls
    assert_request_shape(call)
    assert call["output_config"]["format"]["schema"] == vlm.ANSWER_SCHEMA
    assert "tools" not in call
    image, prompt = call["messages"][0]["content"]
    assert image["type"] == "image" and image["source"]["media_type"] == "image/png"
    assert prompt == {"type": "text", "text": vlm.TASK}


# --- the tool loop -----------------------------------------------------------


def test_tools_loop_answers_every_call_in_one_user_message(pattern):
    client = FakeClient(
        response(
            text("Running the solvers."),
            tool_use("t1", "find_peaks", min_snr=5),
            tool_use("t2", "index_cubic", two_theta=[38.47, 44.71, 65.09, 78.21, 82.42]),
            stop="tool_use",
        ),
        response(text(ANSWER)),
    )
    answer = vlm.tools_system(pattern, client)
    assert answer.status == "indexed"

    first, second = client.calls
    for call in (first, second):
        assert_request_shape(call)
        assert [t["name"] for t in call["tools"]] == ["find_peaks", "index_cubic"]
    assert first["messages"][0]["content"][0]["type"] == "image"
    assert first["messages"][0]["content"][1]["type"] == "text"

    _, assistant, user = second["messages"]
    assert assistant["role"] == "assistant" and len(assistant["content"]) == 3
    assert [r["tool_use_id"] for r in user["content"]] == ["t1", "t2"]
    assert all(r["type"] == "tool_result" and "is_error" not in r for r in user["content"])

    peaks = json.loads(user["content"][0]["content"])
    cells = json.loads(user["content"][1]["content"])
    assert cells["candidates"][0]["lattice"] == "F"
    # Solver numbers, and only solver numbers, are recorded as traceable.
    assert str(peaks["peaks"][0]["two_theta"]) in answer.traceable_values
    assert str(cells["candidates"][0]["a"]) in answer.traceable_values
    assert "4.05" not in answer.traceable_values  # written by the model in its report


@pytest.mark.parametrize(
    "call",
    [
        tool_use("t1", "refine_cell"),
        tool_use("t1", "index_cubic"),
        tool_use("t1", "find_peaks", min_snr="high"),
        tool_use("t1", "index_cubic", two_theta=[0.0, 30.0, 40.0]),
    ],
)
def test_tool_errors_go_back_to_the_model_as_error_results(pattern, call):
    client = FakeClient(response(call, stop="tool_use"), response(text(ANSWER)))
    answer = vlm.tools_system(pattern, client)
    (result,) = client.calls[1]["messages"][-1]["content"]
    assert result["is_error"] is True and result["tool_use_id"] == "t1"
    assert result["content"].startswith("error")
    assert answer.traceable_values == []


def test_tool_loop_stops_at_the_turn_cap(pattern):
    turns = [
        response(tool_use(f"t{i}", "find_peaks"), stop="tool_use")
        for i in range(vlm.MAX_TOOL_TURNS + 2)
    ]
    client = FakeClient(*turns)
    with pytest.raises(vlm.VLMError, match="did not finish"):
        vlm.tools_system(pattern, client)
    assert len(client.calls) == vlm.MAX_TOOL_TURNS


# --- stop reasons and malformed output ---------------------------------------


@pytest.mark.parametrize("stop", ["refusal", "max_tokens"])
@pytest.mark.parametrize("system", [vlm.bare_system, vlm.tools_system, vlm.contract_system])
def test_refusal_and_truncation_raise(pattern, system, stop):
    client = FakeClient(response(text('{"peak_two_theta": [3'), stop=stop))
    with pytest.raises(vlm.VLMError, match=stop) as info:
        system(pattern, client)
    assert not isinstance(info.value, vlm.VLMFatalError)  # the next case may still succeed


@pytest.mark.parametrize("blocks", [(), (text("not json"),)])
def test_unusable_output_raises_vlm_error(pattern, blocks):
    with pytest.raises(vlm.VLMError):
        vlm.bare_system(pattern, FakeClient(response(*blocks)))


# --- usage, request budget, fatal errors -------------------------------------


def test_usage_accumulates_and_resets(pattern):
    client = FakeClient(
        response(tool_use("t1", "find_peaks"), stop="tool_use", tokens=(1000, 50)),
        response(text(ANSWER), tokens=(1500, 200)),
        response(text(ANSWER), stop="refusal", tokens=(7, 1)),
    )
    vlm.tools_system(pattern, client)
    with pytest.raises(vlm.VLMError):
        vlm.bare_system(pattern, client)
    # A refused request is still billed, so it is still counted.
    assert vlm.reset_usage() == {"requests": 3, "input_tokens": 2507, "output_tokens": 251}
    assert vlm.reset_usage() == {"requests": 0, "input_tokens": 0, "output_tokens": 0}


def test_request_limit_stops_requests_until_reset(pattern):
    vlm.set_request_limit(2)
    client = FakeClient(*[response(text(ANSWER)) for _ in range(5)])
    vlm.bare_system(pattern, client)
    vlm.bare_system(pattern, client)
    for _ in range(2):
        with pytest.raises(vlm.VLMFatalError, match="budget of 2"):
            vlm.bare_system(pattern, client)
    assert len(client.calls) == 2
    assert vlm.reset_usage()["requests"] == 2
    vlm.bare_system(pattern, client)  # a reset starts a new budget
    vlm.set_request_limit(None)
    vlm.bare_system(pattern, client)
    vlm.bare_system(pattern, client)
    assert len(client.calls) == 5


def test_request_limit_counts_requests_inside_one_case(pattern):
    vlm.set_request_limit(1)
    client = FakeClient(response(text(PLAN_JSON)), response(text({"template": "No cell."})))
    with pytest.raises(vlm.VLMFatalError):
        vlm.contract_system(pattern, client)
    assert len(client.calls) == 1


@pytest.mark.parametrize(
    "error",
    [
        api_error(anthropic.BadRequestError, 400, "Your credit balance is too low to access the API."),
        api_error(anthropic.AuthenticationError, 401, "invalid x-api-key"),
        api_error(anthropic.PermissionDeniedError, 403, "not permitted to use this model"),
    ],
)
def test_account_errors_are_fatal_and_latch(pattern, error):
    client = FakeClient(error, response(text(ANSWER)), response(text(ANSWER)))
    with pytest.raises(vlm.VLMFatalError) as info:
        vlm.bare_system(pattern, client)
    assert info.value.fatal and isinstance(info.value, vlm.VLMError)
    assert info.value.__cause__ is error
    # Later cases fail the same way without sending anything.
    with pytest.raises(vlm.VLMFatalError, match=str(info.value).split(":")[0]):
        vlm.tools_system(pattern, client)
    assert len(client.calls) == 1
    vlm.reset_usage()
    assert vlm.bare_system(pattern, client).status == "indexed"


def test_an_ordinary_bad_request_is_not_fatal(pattern):
    error = api_error(anthropic.BadRequestError, 400, "messages: image exceeds the size limit")
    client = FakeClient(error, response(text(ANSWER)))
    with pytest.raises(anthropic.BadRequestError):
        vlm.bare_system(pattern, client)
    assert vlm.bare_system(pattern, client).status == "indexed"


# --- the contract planner ----------------------------------------------------


def fields_for(status):
    _, records, _ = rendered_example(status)
    names = set()
    for r in records:
        names.update(r.flat)
    return sorted(names)


def test_plan_builds_a_plan_from_the_image(pattern):
    client = FakeClient(response(text(PLAN_JSON)))
    plan = vlm.VLMPlanner(client, b"png-bytes").plan({"name": "x"})
    assert isinstance(plan, Plan)
    assert [(s.id, s.tool, s.args) for s in plan.steps] == [
        ("peaks", "find_peaks", {"min_snr": 6}),
        ("index", "index_cubic", {"peaks": "$peaks"}),
    ]
    (call,) = client.calls
    assert_request_shape(call)
    assert call["output_config"]["format"]["schema"] == vlm.PLAN_SCHEMA
    image, prompt = call["messages"][0]["content"]
    assert image["type"] == "image" and prompt["text"] == vlm.PLAN_PROMPT


def test_narrate_returns_a_valid_template_on_the_first_try():
    template = rendered_example("ambiguous")[0]
    client = FakeClient(response(text({"template": template})))
    planner = vlm.VLMPlanner(client, b"")
    assert planner.narrate(fields_for("ambiguous"), "ambiguous") == template
    assert planner.template_retries == 0
    (call,) = client.calls
    assert_request_shape(call)
    assert call["output_config"]["format"]["schema"] == vlm.TEMPLATE_SCHEMA
    assert isinstance(call["messages"][0]["content"], str)  # text only: no reading the plot


@pytest.mark.parametrize(
    "bad, complaint",
    [
        ("The cell has a = 4.05 Å.", "DIGIT"),
        ("There are two candidate cells.", "spells out"),
        ("a = {{index.candidates.0.b:.4f}} Å.", "index.candidates.0.b"),
        ("Lattice {{index.candidates.0.lattice:.4f}}.", "does not suit"),
        ("Noise level {{peaks.noise_sigma:g units}}.", "bad placeholder"),
        ("Noise level {peaks.noise_sigma}.", "CURLY BRACKET"),
    ],
)
def test_narrate_feeds_a_rejection_back_and_retries(bad, complaint):
    good = rendered_example("indexed")[0]
    client = FakeClient(response(text({"template": bad})), response(text({"template": good})))
    planner = vlm.VLMPlanner(client, b"")
    assert planner.narrate(fields_for("indexed"), "indexed") == good
    assert planner.template_retries == 1

    first, second = client.calls
    assert_request_shape(second)
    assert len(first["messages"]) == 1 and len(second["messages"]) == 3
    _, assistant, feedback = second["messages"]
    assert assistant["role"] == "assistant" and json.loads(assistant["content"][0].text)["template"] == bad
    assert complaint in feedback["content"]


def test_narrate_gives_up_after_the_cap():
    bad = response(text({"template": "Found 5 peaks."}))
    client = FakeClient(bad, bad, bad, bad)
    planner = vlm.VLMPlanner(client, b"", max_template_tries=3)
    with pytest.raises(ContractViolation, match="no valid template after retries.*DIGIT"):
        planner.narrate(fields_for("indexed"), "indexed")
    assert len(client.calls) == 3 and planner.template_retries == 3


# --- the narration prompt ----------------------------------------------------


@pytest.mark.parametrize("status", ["indexed", "ambiguous", "abstain"])
def test_narration_prompt_is_specific_to_the_status(status):
    names = fields_for(status)
    prompt = vlm.narrate_prompt(names, status)
    outcome, guidance = vlm.STATUS_GUIDANCE[status]
    assert outcome in prompt and guidance in prompt
    for other in set(vlm.STATUS_GUIDANCE) - {status}:
        assert vlm.STATUS_GUIDANCE[other][1] not in prompt

    menu = vlm.field_menu(names, status)
    assert {name for name, _, _ in menu} <= set(names)
    for name, spec, _ in menu:
        assert f"{{{{{name}{':' + spec if spec else ''}}}}}" in prompt
    shown = {name for name, _, _ in menu}
    # Booleans and enums are for the model to phrase, and an empty reason is not offered.
    assert not {"index.ambiguous", "index.status"} & shown
    assert ("index.reason" in shown) == (status != "indexed")
    assert ("index.candidates.0.a" in shown) == (status != "abstain")
    assert {"peaks.peaks.count", "peaks.peaks.0.two_theta", "peaks.noise_sigma"} <= shown


def test_menu_formats_print_sensible_precision():
    _, records, _ = rendered_example("indexed")
    values = {}
    for r in records:
        values.update(r.flat)
    printed = {n: format(values[n], spec) for n, spec, _ in vlm.field_menu(sorted(values), "indexed")}
    a = printed["index.candidates.0.a"]
    assert abs(float(a) - 4.05) < 5e-4 and len(a) == 6
    stderr = printed["index.candidates.0.a_stderr"]
    assert float(stderr) > 0 and len(stderr) <= 8  # neither "0.0000" nor seventeen digits
    assert float(printed["index.candidates.0.rms_residual"]) > 0
    assert printed["peaks.wavelength"] == "1.5406"
    assert all(len(text) <= 8 for text in printed.values())


def test_menu_follows_the_step_ids_the_plan_chose():
    names = [n.replace("peaks.", "pk.", 1).replace("index.", "cells.", 1) for n in fields_for("ambiguous")]
    shown = {name for name, _, _ in vlm.field_menu(names, "ambiguous")}
    assert {"pk.peaks.count", "pk.noise_sigma", "cells.candidates.1.a", "cells.reason"} <= shown


def test_narration_prompt_can_show_non_numeric_solver_outputs():
    names = fields_for("abstain")
    assert "no cubic cell indexes" not in vlm.narrate_prompt(names, "abstain")
    prompt = vlm.narrate_prompt(names, "abstain", {"index.reason": "no cubic cell indexes all peaks"})
    assert "index.reason is 'no cubic cell indexes all peaks'" in prompt


# --- the contract system, end to end -----------------------------------------


@pytest.mark.parametrize("status", sorted(EXAMPLES))
def test_contract_system_end_to_end(status):
    template, records, expected = rendered_example(status)
    plan = {"steps": [{"id": s.id, "tool": s.tool, "args": s.args} for s in PLAN.steps]}
    client = FakeClient(response(text(plan)), response(text({"template": template})))
    answer = vlm.contract_system(pattern_for(status), client)

    assert answer.status == status
    assert answer.text == expected.text
    assert bool(answer.candidates) == (status != "abstain")
    assert len(answer.peak_positions) == records[0].output.n_peaks
    assert len(answer.traceable_values) == len(expected.used_fields) > 0

    from groundedxrd.bench.run import untraceable_numbers

    assert untraceable_numbers(answer) == 0

    plan_call, narrate_call = client.calls
    assert_request_shape(plan_call)
    assert_request_shape(narrate_call)
    assert plan_call["messages"][0]["content"][0]["type"] == "image"
    assert vlm.STATUS_GUIDANCE[status][0] in narrate_call["messages"][0]["content"]
    assert vlm.reset_usage() == {"requests": 2, "input_tokens": 200, "output_tokens": 40}


def test_contract_system_reports_the_last_indexing_step(pattern):
    # Status comes from the last index step, as in contract.run, not the first.
    plan = {
        "steps": [
            {"id": "peaks", "tool": "find_peaks", "args": {}},
            {"id": "strict", "tool": "index_cubic", "args": {"peaks": "$peaks", "tol_deg": 0.02}},
            {"id": "index", "tool": "index_cubic", "args": {"peaks": "$peaks"}},
        ]
    }
    template = "Lattice type {{index.candidates.0.lattice}}."
    client = FakeClient(response(text(plan)), response(text({"template": template})))
    answer = vlm.contract_system(pattern, client)
    assert answer.status == "indexed" and answer.candidates[0][0] == "F"
    assert vlm.STATUS_GUIDANCE["indexed"][0] in client.calls[1]["messages"][0]["content"]
