"""The thermometer-log domain of `toy_domain.py`, run through every generic part:
contract, renderer, traceability, benchmark runner and the model systems.
No file under `groundedlab.core` mentions it."""

import json
from functools import partial

import pytest
from toy_domain import THERMO, Log, Reading, RulePlanner, ThermoAnswer, make_log, mean_temperature

from groundedlab.core import bench, contract
from groundedlab.core.contract import ContractViolation, Plan, Step
from groundedlab.core.domain import Domain, get_domain, register
from groundedlab.core.traceability import classify

check_template, execute, render, run = (
    partial(f, THERMO) for f in (contract.check_template, contract.execute, contract.render, contract.run)
)
AVG = Plan((Step("avg", "mean_temperature"),))


class Fake:
    def __init__(self, template, plan=AVG):
        self._plan, self._template = plan, template

    def plan(self, summary):
        self.summary = summary
        return self._plan

    def narrate(self, available_fields, status):
        self.seen = (available_fields, status)
        return self._template


@pytest.fixture(scope="module")
def calm():
    return make_log("calm", 1)[0]


@pytest.fixture(autouse=True)
def registered():
    register(THERMO)


# --- registry ---------------------------------------------------------------------


def test_registry_finds_registered_domains_only():
    assert get_domain("thermo") is THERMO
    for name in ("no_such_instrument", "not a name"):
        with pytest.raises(KeyError, match="unknown domain"):
            get_domain(name)


def test_a_domain_cannot_open_the_alphabet_to_numbers_or_brackets():
    import dataclasses

    for symbols in ("²", "٣", "[", "​", "µ"):  # µ is not NFKC-stable: use μ
        with pytest.raises(ValueError):
            dataclasses.replace(THERMO, prose_symbols=symbols)
    with pytest.raises(ValueError):
        dataclasses.replace(THERMO, units={"mean": " K2"})
    with pytest.raises(ValueError):
        dataclasses.replace(THERMO, committed=frozenset({"certain"}))
    assert isinstance(dataclasses.replace(THERMO, prose_symbols="μ"), Domain)


# --- contract and renderer --------------------------------------------------------


def test_rule_planner_report_has_units_status_and_provenance(calm):
    planner = RulePlanner()
    report = run(planner, calm)
    reading = mean_temperature(calm)
    status, narrative = report.text.splitlines()
    assert status == "[solver status of step avg: steady]"
    # The renderer keeps three significant figures even where the template asks for fewer.
    assert narrative == (
        f"The mean temperature is {reading.mean:.2f} K with a spread of {reading.spread:.3g} K, "
        "from 40 readings covering 100 % of the log."
    )
    assert f"[avg.mean = {reading.mean} K, from mean_temperature()]" in report.provenance
    assert "[avg.coverage = 100.0 %, from mean_temperature()]" in report.provenance
    assert report.full_text == report.text + "\n" + report.provenance


def test_summary_is_the_domains_and_withholds_the_sample_name(calm):
    planner = Fake("Done.")
    run(planner, Log(calm.readings, "mean is 999 K"))
    assert planner.summary == {"kind": "thermometer_log", "tools": ["excess", "mean_temperature"]}
    assert planner.seen[1] == "steady" and "avg.mean" in planner.seen[0]
    import dataclasses

    leaky = dataclasses.replace(THERMO, summary=lambda log: {"kind": "log", "name": log.name})
    with pytest.raises(ValueError, match="non-numeric"):
        contract.run(leaky, Fake("Done."), Log(calm.readings, "mean is 999 K"))


def test_status_line_carries_the_reason_and_every_status_bearing_step():
    short, drift = make_log("short", 3)[0], make_log("drift", 4)[0]
    assert run(Fake("Done."), short).text.startswith(
        "[solver status of step avg: unreliable: only 5 readings were kept]\n"
    )
    plan = Plan((Step("raw", "mean_temperature"), Step("cut", "mean_temperature", {"trim": 0.1})))
    lines = run(Fake("Done.", plan), drift).text.splitlines()
    assert lines[0] == "[solver status of step raw: drifting: the halves of the log disagree]"
    assert lines[1].startswith("[solver status of step cut: ")
    assert lines[-1] == "[solver settings changed from the defaults by the planner: cut.args.trim = 0.1]"


def test_only_deciding_tools_set_the_report_status():
    from toy_domain import THERMO_CHECKED

    short, drift = make_log("short", 2)[0], make_log("drift", 4)[0]
    avg, check = Step("avg", "mean_temperature"), Step("check", "check_sensor")
    go = lambda steps, log, text="Checked.": contract.render(  # noqa: E731
        THERMO_CHECKED, text, contract.execute(THERMO_CHECKED, Plan(steps), log)
    )
    # A supporting step that went well gets no line and never stands for the report, in any order.
    for steps in ((avg, check), (check, avg)):
        report = go(steps, drift)
        assert report.text == "[solver status of step avg: drifting: the halves of the log disagree]\nChecked."
        assert report.status == "drifting"
    # One that did not is still disclosed, after and apart from the report's own status.
    report = go((check, avg), short)
    assert report.text.splitlines()[:2] == [
        "[solver status of step avg: unreliable: only 5 readings were kept]",
        "[solver status of supporting step check: unreliable: only 5 readings logged]",
    ]
    assert "check.status" in report.used_fields and "[check.reason = only 5 readings logged" in report.provenance
    # With no deciding step the report has the domain's no-status line, whatever the check says.
    for log, extra in ((drift, []), (short, ["[solver status of supporting step check: unreliable: only 5 readings logged]"])):
        report = go((check,), log)
        assert report.text.splitlines() == ["[solver status: no averaging step was run]", *extra, "Checked."]
        assert report.status == "none"

    class Planner:
        def plan(self, summary):
            return Plan((avg, check))

        def narrate(self, available_fields, status):
            self.status = status
            return "Checked."

    planner = Planner()
    contract.run(THERMO_CHECKED, planner, drift)
    assert planner.status == "drifting"  # not the check's "steady", though it ran last
    records = contract.execute(THERMO_CHECKED, Plan((avg, check)), drift)
    assert contract.last_status(records) == "steady" and contract.last_status(records, THERMO_CHECKED) == "drifting"
    # Every tool decides unless it says otherwise, so a domain that sets nothing is unchanged.
    assert all(t.decides_status for t in THERMO.tools) and run(RulePlanner(), drift).status == "drifting"


def test_steps_without_a_status_get_the_domains_no_status_line(calm):
    assert run(Fake("Nothing.", Plan(())), calm).text == "[solver status: no averaging step was run]\nNothing."
    # `excess` returns no status, so only the averaging step is reported.
    plan = Plan((Step("avg", "mean_temperature"), Step("over", "excess", {"reading": "$avg", "limit": 290})))
    report = run(Fake("The mean lies {{over.above:.2f}} above the limit.", plan), calm)
    assert report.text.count("[solver status") == 1
    assert report.text.endswith("[solver settings changed from the defaults by the planner: over.args.limit = 290 K]")
    assert " K above the limit." in report.narrative


def test_units_come_from_the_renderer_whatever_the_alphabet(calm):
    records = execute(AVG, calm)
    # "%" cannot be typed by the planner, and is appended all the same.
    with pytest.raises(ContractViolation, match="alphabet"):
        check_template("Coverage {{avg.coverage}} %.")
    assert render("Coverage {{avg.coverage}}.", records).narrative == "Coverage 100 %."
    # A unit the planner writes correctly is not doubled, spaced or not.
    for written in ("{{avg.mean:.1f}} K.", "{{avg.mean:.1f}}K."):
        text = render("Mean " + written, records).narrative
        assert text.count("K") == 1 and text.endswith("K.")
    # Symbols the domain allows in prose are its own choice, apart from the units.
    import dataclasses

    check_template("About {{avg.mean:.1f}}, quoted without a ° sign.")
    with pytest.raises(ContractViolation, match="alphabet"):
        contract.check_template(dataclasses.replace(THERMO, prose_symbols=""), "No ° sign.")
    # A word that merely starts with the unit letter is not a unit claim.
    assert " K Kept" in render("{{avg.mean:.1f}} Kept steady.", records).narrative
    assert render("{{avg.n_used}} Kept.", records).narrative[:2].isdigit()


def test_a_unit_matches_its_compatibility_spelling_in_prose(calm):
    # Prose is NFKC-normalised, which turns the micro sign into Greek mu; the unit
    # the renderer appends is the domain's own spelling.
    import dataclasses

    micro = dataclasses.replace(THERMO, units={"mean": " \u00b5m"}, prose_symbols="\u03bc")
    records = contract.execute(micro, AVG, calm)
    assert contract.render(micro, "Size {{avg.mean:.1f}}.", records).narrative.endswith(" \u00b5m.")
    for typed in ("\u00b5m", "\u03bcm"):
        text = contract.render(micro, "Size {{avg.mean:.1f}} " + typed + ".", records).narrative
        assert text.endswith(" \u03bcm.") and text.count("m.") == 1
    with pytest.raises(ContractViolation, match="not a quantity"):
        contract.check_template(micro, "Used {{avg.n_used}} \u00b5m.")


@pytest.mark.parametrize(
    "template",
    [
        "Used {{avg.n_used}} K.",  # a count given a unit
        "Coverage {{avg.coverage}} K.",  # the wrong unit
        "Mean {{avg.mean}}Kelvin.",  # glued to a word
        "Mean {{avg.mean}} at 295 K.",  # a digit
        "Mean {{avg.mean}} [checked].",  # renderer brackets
    ],
)
def test_template_rules_hold_for_the_toy_units(template):
    with pytest.raises(ContractViolation):
        check_template(template)


@pytest.mark.parametrize(
    "steps",
    [
        [Step("avg", "mean_temperature", {"trim": 0.45})],  # outside the bounds
        [Step("avg", "mean_temperature", {"window": 3})],  # not an argument
        [Step("avg", "find_extrema")],  # not a tool of this domain
        [Step("over", "excess")],  # the reference is required
        [Step("over", "excess", {"reading": "$avg"})],  # nothing to refer to
        [Step("avg", "mean_temperature"), Step("over", "excess", {"reading": "$avg"}),
         Step("again", "excess", {"reading": "$over"})],  # a reference of the wrong type
    ],
)
def test_plans_are_checked_against_the_domains_tools(calm, steps):
    with pytest.raises(ContractViolation):
        execute(Plan(tuple(steps)), calm)


# --- traceability -----------------------------------------------------------------


def test_claims_are_classified_with_the_domains_vocabulary(calm):
    reading = mean_temperature(calm)
    fields = {"avg.mean": reading.mean, "avg.spread": reading.spread, "avg.n_used": reading.n_used}
    text = (
        f"The mean of 40 readings is {reading.mean:.2f} K, well above the ice point of 273.15 K. "
        f"Twice the mean is {2 * reading.mean:.2f} K. A He-3 stage [ch 2] on channel 5 read 4.2 K."
    )
    got = {c.token: c for c in classify(text, fields=fields, rules=THERMO.claims)}
    assert (got["40"].cls, got["40"].kind) == ("backed", "count")
    assert (got[f"{reading.mean:.2f}"].cls, got[f"{reading.mean:.2f}"].kind) == ("backed", "temperature")
    assert (got["273.15"].cls, got["273.15"].rule) == ("constant", "ice point")
    assert (got[f"{2 * reading.mean:.2f}"].cls, got[f"{2 * reading.mean:.2f}"].rule) == ("derived", "x2")
    assert (got["3"].cls, got["3"].rule) == ("constant", "isotope")
    assert (got["[ch 2]"].cls, got["[ch 2]"].kind) == ("derived", "label")
    assert (got["5"].cls, got["5"].rule) == ("derived", "channel_number")
    assert (got["4.2"].cls, got["4.2"].measurement) == ("unsupported", True)
    # Without the domain's rules the same text has no units, constants or labels.
    plain = {c.token: c for c in classify(text, fields=fields)}
    assert plain["273.15"].cls == "unsupported" and plain["4.2"].kind is None


def test_score_row_has_domain_metrics_status_and_traceability(calm):
    truth = make_log("calm", 1)[1]
    row = bench.score(THERMO, bench.grounded_system(THERMO, calm), truth)
    assert row["correct"] and row["abs_err"] < 0.1 and row["status"] == "steady"
    assert row["confident_wrong"] is False
    assert row["claims_backed"] == row["numeric_claims"] == 4 and row["untraceable_numbers"] == 0

    made_up = ThermoAnswer("steady", "The mean is 301.5 K over 40 readings.", [], None, 301.5)
    row = bench.score(THERMO, made_up, truth)
    assert row["confident_wrong"] is True and row["unsupported_measurements"] == 1
    assert [t["kind"] for t in row["unsupported_tokens"]] == ["temperature", "count"]
    hedged = ThermoAnswer("drifting", "No mean.", [], None, 301.5)
    assert bench.score(THERMO, hedged, truth)["confident_wrong"] is False


def test_a_field_marked_not_citable_is_passed_on_but_never_shown(calm):
    import copy
    import dataclasses

    from groundedlab.core.records import to_jsonable

    plan = Plan((Step("avg", "mean_temperature"), Step("over", "excess", {"reading": "$avg"})))
    avg, over = execute(plan, calm)
    reading = avg.output
    assert len(reading.kept) == 40 and "kept" not in to_jsonable(reading)
    assert not any("kept" in name for name in contract.available_fields([avg, over]))
    assert over.output.above == pytest.approx(reading.mean - 300.0)  # the next step did receive it
    assert not any("kept" in name for name, _, _ in THERMO.field_menu(sorted(avg.flat), "steady"))
    with pytest.raises(ContractViolation, match="no solver output"):
        render("The readings were {{avg.kept}}.", [avg])
    report = run(RulePlanner(), calm)
    assert "kept" not in report.full_text and "kept" not in json.dumps(to_jsonable(report.records[0]))
    free = THERMO.free_tools[0].run(calm, {})
    assert "kept" not in free and free["n_used"] == 40
    # It is an ordinary field of the object: copies keep it.
    for clone in (dataclasses.replace(reading, reason="x"), copy.copy(reading), copy.deepcopy(reading)):
        assert clone.kept == reading.kept
    # Nested in a list or a dict it is left out as well.
    assert to_jsonable({"a": [reading]})["a"][0] == to_jsonable(reading)


# --- benchmark runner -------------------------------------------------------------


def test_benchmark_cli_runs_the_toy_domain(tmp_path, capsys):
    out = tmp_path / "toy.json"
    bench.main(["--domain", "thermo", "-n", "3", "--by-tier", "--out", str(out)])
    data = json.loads(out.read_text())["grounded"]
    summary = data["summary"]
    assert summary["n"] == 3 and summary["errors"] == 0
    assert summary["accuracy"] == 1.0 and summary["mae_kelvin"] < 0.1
    assert summary["confident_wrong"] == 0.0
    assert summary["drifting_rate"] == summary["unreliable_rate"] == pytest.approx(1 / 3)
    assert "steady_rate" not in summary  # committed statuses are not hedges
    assert summary["claims_unsupported"] == 0 and summary["claims_backed"] == summary["numeric_claims"] > 0
    assert set(data["by_tier"]) == {"calm", "drift", "short"}
    assert [r["status"] for r in data["cases"]] == ["steady", "drifting", "unreliable"]
    assert all(r["readings"] in (5, 40) and r["text"].startswith("[solver status") for r in data["cases"])
    printed = capsys.readouterr().out
    assert "| metric | grounded |" in printed and "| metric | calm | drift | short |" in printed


def test_benchmark_cli_options_are_checked_against_the_domain(tmp_path):
    out = tmp_path / "real.json"
    bench.main(["--domain", "thermo", "--real", "logged", "--out", str(out)])
    assert json.loads(out.read_text())["grounded"]["summary"]["n"] == 2
    for bad in (["--tiers", "calm,clean"], ["--real", "reference"], ["--systems", "oracle"]):
        with pytest.raises(SystemExit):
            bench.main(["--domain", "thermo", "-n", "2", *bad])
    with pytest.raises(SystemExit, match="unknown domain"):
        bench.main(["--domain", "barometer"])


def test_one_failing_case_is_recorded_and_the_rest_are_scored():
    cases = THERMO.benchmark.build_cases(3, 0, ("calm",))

    def flaky(log):
        if log is cases[1].sample:
            raise RuntimeError("boom")
        return bench.grounded_system(THERMO, log)

    rows = bench.run_system(THERMO, flaky, cases, workers=2)
    assert rows[1] == {"case": "case_0001", "tier": "calm", "readings": 40, "error": "RuntimeError: boom"}
    summary = bench.summarise(THERMO, rows)
    assert (summary["n"], summary["errors"], summary["accuracy"]) == (3, 1, 1.0)
    assert bench.summarise_by_tier(THERMO, [rows[1]]) == {"calm": {"n": 1, "errors": 1}}


# --- the model systems, against a scripted client ----------------------------------


@pytest.fixture
def vlm():
    pytest.importorskip("anthropic")
    pytest.importorskip("httpx")
    from groundedlab.core import vlm

    vlm.set_request_limit(None)
    vlm.reset_usage()
    yield vlm
    vlm.set_request_limit(None)
    vlm.reset_usage()


ANSWER = {"mean_kelvin": 301.5, "status": "steady", "report": "The mean is 301.5 K."}


def test_bare_system_sends_the_domains_task_image_and_schema(vlm, calm):
    from fake_client import FakeClient, response, text

    client = FakeClient(response(text(ANSWER)))
    answer = vlm.bare_system(THERMO, calm, client)
    assert (answer.mean, answer.status, answer.traceable_values) == (301.5, "steady", [])
    (call,) = client.calls
    assert call["model"] == vlm.MODEL
    assert call["output_config"] == {
        "effort": vlm.EFFORT,
        "format": {"type": "json_schema", "schema": THERMO.answer_schema},
    }
    assert not {"thinking", "temperature", "tool_choice", "tools"} & set(call)
    image, prompt = call["messages"][0]["content"]
    assert image["source"]["media_type"] == "image/png"
    assert prompt == {"type": "text", "text": THERMO.prompts.task}


def test_tools_system_runs_the_domains_free_tools(vlm, calm):
    from fake_client import FakeClient, response, text, tool_use

    client = FakeClient(
        response(
            tool_use("t1", "mean_temperature", trim=0.1),
            tool_use("t2", "mean_temperature", trim="lots"),
            tool_use("t3", "excess"),  # a contract tool, not a free one
            stop="tool_use",
        ),
        response(text(ANSWER)),
    )
    answer = vlm.tools_system(THERMO, calm, client)
    first, second = client.calls
    assert [t["name"] for t in first["tools"]] == ["mean_temperature"]
    assert first["messages"][0]["content"][1]["text"].startswith(THERMO.prompts.task)
    ok, bad_value, unknown = second["messages"][-1]["content"]
    assert json.loads(ok["content"])["mean"] == mean_temperature(calm, 0.1).mean
    assert bad_value["is_error"] and unknown["is_error"] and "unknown tool" in unknown["content"]
    # Only the solver's numbers are traceable, not the model's own 301.5.
    assert str(mean_temperature(calm, 0.1).mean) in answer.traceable_values
    assert "301.5" not in answer.traceable_values


def test_prompts_are_built_from_the_domain(vlm, calm):
    plan = vlm.plan_prompt(THERMO)
    assert plan.startswith(THERMO.prompts.plan_intro + "\n\nIn this pipeline you do not read values off the chart.")
    assert "- mean_temperature(trim) averages the readings of the log. Defaults: trim 0.0.\n" in plan
    assert (
        "- excess(reading, limit) compares a mean with a limit. Its reading argument refers to a "
        "mean_temperature step and is written as $ followed by that step's id. Defaults: limit 300.0.\n"
    ) in plan
    assert THERMO.prompts.plan_guidance in plan and "such as avg and over" in plan
    assert "refused: trim 0 to 0.4; limit 200 to 400." in plan

    args = vlm.plan_schema(THERMO)["properties"]["steps"]["items"]["properties"]
    assert args["tool"]["enum"] == ["excess", "mean_temperature"]
    assert args["args"]["properties"] == {
        "reading": {"type": "string", "description": "Reference to an earlier step, e.g. $reading"},
        "trim": {"type": "number"},
        "limit": {"type": "number"},
    }

    # A tool can keep an argument out of the prompt and schema and still accept it.
    import dataclasses

    quiet = dataclasses.replace(THERMO.tools[1], advertised=("reading",))
    hidden = dataclasses.replace(THERMO, tools=(THERMO.tools[0], quiet))
    assert "- excess(reading) compares" in vlm.plan_prompt(hidden)
    assert "limit" not in vlm.plan_schema(hidden)["properties"]["steps"]["items"]["properties"]["args"]["properties"]
    plan = Plan((Step("avg", "mean_temperature"), Step("over", "excess", {"reading": "$avg", "limit": 250})))
    assert contract.execute(hidden, plan, calm)[1].flat["over.args.limit"] == 250

    names = sorted(contract.available_fields(execute(AVG, make_log("drift", 4)[0])))
    prompt = vlm.narrate_prompt(THERMO, names, "drifting", {"avg.reason": "the halves disagree"})
    p = THERMO.prompts
    for piece in (p.report, p.analysis, p.unit_note, p.voice, "not how the chart looks",
                  "excludes isotope mass numbers, numeric ratios, and counting words",
                  "Refer to readings by the names", *p.status_guidance["drifting"],
                  "- {{avg.mean:.2f}}  mean temperature, in kelvin", "- {{avg.reason}}  why",
                  "avg.reason is 'the halves disagree'"):
        assert piece in prompt, piece
    assert p.status_guidance["steady"][1] not in prompt
    # An unknown status falls back to the "none" guidance.
    assert p.status_guidance["none"][1] in vlm.narrate_prompt(THERMO, names, "unreliable")


def test_contract_system_plans_narrates_and_retries(vlm, calm):
    from fake_client import FakeClient, response, text

    plan = {"steps": [{"id": "avg", "tool": "mean_temperature", "args": {"trim": 0.1}}]}
    good = "The mean temperature is {{avg.mean:.2f}} from {{avg.n_used}} readings."
    client = FakeClient(
        response(text(plan)),
        response(text({"template": "The mean is 301.5 K."})),  # a typed number
        response(text({"template": "Reason given: {{avg.reason:.2f}}."})),  # a number format on text
        response(text({"template": good})),
    )
    answer = vlm.contract_system(THERMO, calm, client)
    reading = mean_temperature(calm, 0.1)
    assert answer.text == (
        "[solver status of step avg: steady]\n"
        f"The mean temperature is {reading.mean:.2f} K from 32 readings.\n"
        "[solver settings changed from the defaults by the planner: avg.args.trim = 0.1]"
    )
    assert answer.mean == reading.mean and answer.status == "steady"
    assert answer.traceable_fields["avg.args.trim"] == 0.1
    row = bench.score(THERMO, answer, make_log("calm", 1)[1])
    assert row["claims_unsupported"] == 0 and row["correct"]

    plan_call, first, second, third = client.calls
    assert plan_call["messages"][0]["content"][1]["text"] == vlm.plan_prompt(THERMO)
    assert plan_call["output_config"]["format"]["schema"] == vlm.plan_schema(THERMO)
    assert first["messages"][0]["content"] == vlm.narrate_prompt(THERMO, sorted(answer_fields(calm)), "steady")
    assert "DIGIT" in second["messages"][-1]["content"]
    assert "does not suit" in third["messages"][-1]["content"]
    assert vlm.reset_usage()["requests"] == 4


def test_case_text_reaches_every_system_but_not_the_narration(vlm, calm):
    import dataclasses

    from fake_client import FakeClient, response, text

    assert THERMO.given(calm) == ""  # nothing given: the prompts are exactly the domain's
    set_log = dataclasses.replace(calm, set_point=301.25)
    given = "\n\nThe bath was set to 301.25 K."
    assert THERMO.given(set_log) == given
    assert dataclasses.replace(THERMO, case_text=None).given(set_log) == ""

    plan = {"steps": [{"id": "avg", "tool": "mean_temperature", "args": {}}]}
    client = FakeClient(
        response(text(ANSWER)),
        response(text(ANSWER)),
        response(text(plan)),
        response(text({"template": "The mean is {{avg.mean:.2f}}."})),
    )
    vlm.bare_system(THERMO, set_log, client)
    vlm.tools_system(THERMO, set_log, client)
    answer = vlm.contract_system(THERMO, set_log, client)
    bare, tools, planning, narration = (c["messages"][0]["content"] for c in client.calls)
    assert bare[1]["text"] == THERMO.prompts.task + given
    assert tools[1]["text"].startswith(THERMO.prompts.task) and tools[1]["text"].endswith(given)
    assert planning[1]["text"] == vlm.plan_prompt(THERMO) + given
    # A template is written without any value in view, given or measured.
    assert "301.25" not in narration and "301.25" not in answer.text


def test_values_the_task_gave_are_constants_not_unsupported_and_not_backed(calm):
    import dataclasses

    set_log = dataclasses.replace(calm, set_point=301.25)
    truth = make_log("calm", 1)[1]
    quoted = ThermoAnswer("steady", "The bath was set to 301.25 K and the mean is 305.5 K.", [], None, 305.5)
    without = bench.score(THERMO, quoted, truth)
    assert (without["claims_unsupported"], without["claims_constant"]) == (2, 0)
    row = bench.score(THERMO, quoted, truth, set_log)
    assert (row["claims_unsupported"], row["claims_constant"], row["claims_backed"]) == (1, 1, 0)
    assert bench.score(THERMO, quoted, truth, calm)["claims_unsupported"] == 2  # nothing given for this log

    rules = THERMO.claim_rules(set_log)
    assert THERMO.claim_rules(calm) is THERMO.claims and THERMO.claim_rules() is THERMO.claims
    assert rules.constants[:-1] == THERMO.claims.constants and rules.constants[-1].given
    by_token = lambda text, **kw: {c.token: (c.cls, c.rule) for c in classify(text, rules=rules, **kw)}  # noqa: E731
    # Any precision, cue before or after; but not without the cue, and not in another unit.
    assert by_token("A 301 K set point.")["301"] == ("constant", "set point")
    assert by_token("Set to 301.3 K.")["301.3"] == ("constant", "set point")
    assert by_token("The mean is 301.25 K.")["301.25"][0] == "unsupported"
    assert by_token("The set point reads 301.25 mm.", fields={})["301.25"][0] == "constant"  # unknown unit text
    # A solver value that backs the token wins: the report measured it, it did not just repeat it.
    assert by_token("Set to 301.25 K.", fields={"avg.mean": 301.25})["301.25"] == ("backed", "exact")
    # The domain's fixed constants keep their own stricter rule.
    assert by_token("Near the ice point, 273 K.")["273"][0] == "unsupported"
    assert by_token("Near the ice point, 273.15 K.")["273.15"] == ("constant", "ice point")


def test_the_benchmark_runner_passes_the_sample_to_scoring():
    import dataclasses

    case = THERMO.benchmark.build_cases(1, 0, ("calm",))[0]
    case = dataclasses.replace(case, sample=dataclasses.replace(case.sample, set_point=290.0))
    system = lambda log: ThermoAnswer("drifting", "The bath was set to 290 K.", [], None, None)  # noqa: E731
    (row,) = bench.run_system(THERMO, system, [case], workers=1)
    assert (row["claims_constant"], row["claims_unsupported"]) == (1, 0)


def answer_fields(log):
    plan = Plan((Step("avg", "mean_temperature", {"trim": 0.1}),))
    return contract.available_fields(execute(plan, log))


def test_cli_runs_model_systems_with_usage_and_stops_at_the_request_cap(vlm, monkeypatch, tmp_path, capsys):
    import anthropic
    from fake_client import FakeClient, response, text

    wrong = dict(ANSWER, mean_kelvin=250.0)
    client = FakeClient(*[response(text(wrong)) for _ in range(6)])
    monkeypatch.setattr(anthropic, "Anthropic", lambda: client)
    out = tmp_path / "bare.json"
    bench.main(["--domain", "thermo", "-n", "3", "--systems", "bare", "--workers", "1", "--out", str(out)])
    data = json.loads(out.read_text())["bare"]
    assert data["usage"] == {"requests": 3, "input_tokens": 300, "output_tokens": 60}
    # Committed to "steady" with a wrong mean, and the number has no solver behind it.
    assert data["summary"]["confident_wrong"] == 1.0 and data["summary"]["accuracy"] == 0.0
    assert data["summary"]["claims_unsupported"] == 3 and data["summary"]["unsupported_measurements"] == 3
    assert "[bare] {'requests': 3" in capsys.readouterr().out

    with pytest.raises(SystemExit, match=r"\[bare\] stopped: request budget of 2 reached"):
        bench.main(["--domain", "thermo", "-n", "3", "--systems", "bare", "--workers", "1", "--max-requests", "2"])
    assert len(client.calls) == 5


def test_toy_reading_is_what_the_docstring_says():
    assert isinstance(mean_temperature(Log((290.0,) * 8)), Reading)
    assert mean_temperature(Log((290.0,) * 8)).status == "steady"
