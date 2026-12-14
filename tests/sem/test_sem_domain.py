"""The SEM domain run through the generic core: contract, renderer, traceability,
benchmark runner and the model systems against a scripted client."""

import copy
import io
import json
from dataclasses import replace
from functools import partial

import pytest
from handbuilt import disc_field, grid_discs, image

from groundedlab.core import bench, contract
from groundedlab.core.contract import ContractViolation, Plan, Step
from groundedlab.core.domain import get_domain
from groundedlab.core.records import to_jsonable
from groundedlab.core.traceability import classify
from groundedlab.sem import solvers
from groundedlab.sem.bench import SemAnswer, score
from groundedlab.sem.domain import SEM, render_png
from groundedlab.sem.planners import RuleBasedPlanner
from groundedlab.sem.synth import make_case
from groundedlab.sem.types import SizeDistribution

execute, render, run = (partial(f, SEM) for f in (contract.execute, contract.render, contract.run))
PLAN = RuleBasedPlanner().plan({})
STATUS_CASES = {"measured": ("clean", 1), "ambiguous": ("touching", 1), "abstain": ("miscalibrated", 1)}


@pytest.fixture(scope="module")
def cases():
    return {status: make_case(*spec) for status, spec in STATUS_CASES.items()}


@pytest.fixture(scope="module")
def reports(cases):
    return {status: run(RuleBasedPlanner(), case.image) for status, case in cases.items()}


def test_domain_registers_and_loads_by_name():
    assert get_domain("sem") is SEM
    assert [t.name for t in SEM.tools] == ["check_calibration", "segment_particles", "size_distribution"]
    assert SEM.committed == {"measured"} and set(SEM.statuses) == {"measured", "ambiguous", "abstain"}
    assert "tolerance_fraction" not in {a for t in SEM.tools for a in t.offered}


@pytest.mark.parametrize("status", STATUS_CASES)
def test_rule_baseline_report_has_status_units_and_provenance(cases, reports, status):
    report, truth = reports[status], cases[status].truth
    first, *_ = report.text.splitlines()
    assert first.startswith(f"[solver status of step dist: {status}")
    # Only the distribution decides the status; a supporting step is stated when it is not "measured".
    assert report.text.count("[solver status of step") == 1 and report.status == status
    assert report.text.count("[solver status of supporting step") == (status == "abstain")
    assert " px" in report.narrative and " nm/px" in report.narrative
    assert "[cal.bar_length_px = " in report.provenance and "from check_calibration()]" in report.provenance
    answer = SEM.report_answer(report)
    assert answer.status == status
    row = bench.score(SEM, answer, truth)
    assert row["claims_unsupported"] == 0 and row["numeric_claims"] > 5
    assert row["confident_wrong"] is False
    if status == "abstain":
        assert answer.median_nm is None and answer.count is None and not row["answered"]
        assert "median" not in report.narrative and "mismatch" in report.narrative
        assert "declares" in first
        assert report.text.splitlines()[1].startswith("[solver status of supporting step cal: abstain: bar is")
    else:
        assert row["correct"] and f"{answer.median_nm:.0f} nm" in report.narrative
        assert "[dist.median_diameter_nm = " in report.provenance
        assert (first == "[solver status of step dist: measured]") == (status == "measured")


def test_only_scalars_are_citable(cases):
    records = execute(PLAN, cases["measured"].image)
    flat = contract.available_fields(records)
    assert len(flat) < 90  # a flattened ParticleSet would add ten fields per particle
    assert all(type(v) in (int, float, str) for v in flat.values())
    assert not any("particles." in k or "area" in k for k in flat)
    seg = records[1].output
    assert seg.n_particles == seg.particle_set.n_particles > 10
    assert "particle_set" not in to_jsonable(seg) and "particle_set" not in repr(seg)
    for clone in (replace(seg, n_blobs=0), copy.copy(seg), copy.deepcopy(seg)):
        assert clone.particle_set == seg.particle_set  # a real field: copies keep it
    for key in flat:
        leaf = key.rsplit(".", 1)[-1]
        assert (SEM.unit(key) == " px") == leaf.endswith("_px")
        if leaf.endswith("_nm"):
            assert SEM.unit(key) in (" nm", " nm/px")
        if leaf.endswith("_fraction"):
            assert SEM.unit(key) == "" and 0.0 <= flat[key] <= 1.0


def test_summary_carries_no_number_and_no_name(cases):
    sample = replace(cases["measured"].image, name="median_166nm.tif")
    summary = SEM.summary(sample)
    contract._check_summary(summary)
    assert "166" not in json.dumps(summary) and "tif" not in json.dumps(summary)
    assert all(c.sample.name == "" for c in SEM.benchmark.build_cases(2, 0, ("clean",)))


def test_image_is_the_micrograph_with_its_strip_and_nothing_else(cases):
    from PIL import Image

    sample = cases["measured"].image
    png = Image.open(io.BytesIO(render_png(sample)))
    assert png.size == sample.pixels.shape[::-1] and png.tobytes() == sample.pixels.tobytes()
    float_image = replace(sample, pixels=sample.pixels / 255.0)
    assert Image.open(io.BytesIO(render_png(float_image))).size == png.size


def test_metadata_is_given_as_text(cases):
    sample = cases["measured"].image
    text = SEM.case_text(sample)
    assert f"pixel size {sample.pixel_size_nm:.4g} nm per pixel" in text and "length 1000 nm" in text
    assert "not declared" in SEM.case_text(replace(sample, scale_bar_nm=None))
    assert SEM.given(sample) == "\n\n" + text


@pytest.mark.parametrize(
    "steps",
    [
        [Step("cal", "check_calibration", {"tolerance_fraction": 0.05})],
        [Step("seg", "segment_particles", {"threshold_offset": 0.5})],
        [Step("seg", "segment_particles", {"min_diameter_px": 1.0})],
        [Step("seg", "segment_particles", {"split_neck_ratio": 0.0})],
        [Step("seg", "segment_particles", {"pixel_size_nm": 2.0})],
        [Step("seg", "segment_particles"), Step("dist", "size_distribution")],
        [Step("cal", "check_calibration"), Step("dist", "size_distribution", {"particles": "$cal"})],
        [Step("seg", "segment_particles"), Step("dist", "size_distribution", {"particles": "$seg", "min_particles": 5})],
        [Step("seg", "segment_particles"),
         Step("dist", "size_distribution", {"particles": "$seg", "resolution_limit_px": 2.0})],
        [Step("seg", "segment_particles"), Step("dist", "size_distribution", {"particles": "$seg", "min_particles": 30.5})],
    ],
)  # fmt: skip
def test_contract_rejects_out_of_bounds_arguments(cases, steps):
    with pytest.raises(ContractViolation):
        execute(Plan(tuple(steps)), cases["measured"].image)


def test_moved_arguments_are_disclosed_with_units(cases):
    plan = Plan((Step("seg", "segment_particles", {"min_diameter_px": 8}),
                 Step("dist", "size_distribution", {"particles": "$seg", "min_particles": 20})))  # fmt: skip
    report = render("Whole particles used: {{dist.n_used}}.", execute(plan, cases["measured"].image))
    assert report.text.endswith(
        "[solver settings changed from the defaults by the planner: "
        "seg.args.min_diameter_px = 8.00 px; dist.args.min_particles = 20]"
    )


def test_a_plan_without_a_distribution_commits_to_nothing(cases):
    plan = Plan((Step("cal", "check_calibration"), Step("seg", "segment_particles")))

    class Planner(RuleBasedPlanner):
        def plan(self, summary):
            return plan

        def narrate(self, available_fields, status):
            assert status == "none"
            return "The segmentation found {{seg.n_particles}} bright regions."

    report = run(Planner(), cases["measured"].image)
    assert report.text.startswith("[solver status: no size distribution step was run]\nThe segmentation")
    assert report.status == "none"
    answer = SEM.report_answer(report)
    assert (answer.status, answer.median_nm, answer.count) == ("abstain", None, None)


@pytest.mark.parametrize(
    "template",
    [
        "The median is {{dist.median_diameter_nm:.0f}} px.",  # wrong unit claimed
        "About 45 particles were found.",
        "The share is {{dist.split_fraction:.3f}}%.",
        "The median is {{dist.median_diameter_nm:.0f}}{{dist.d90_nm:.0f}}.",
    ],
)
def test_template_rules_hold_for_sem_fields(cases, template):
    with pytest.raises(ContractViolation):
        render(template, execute(PLAN, cases["measured"].image))


def test_rule_baseline_without_a_declared_bar_says_so(cases):
    bare = replace(cases["measured"].image, scale_bar_nm=None)
    report = run(RuleBasedPlanner(), bare)
    assert report.text.splitlines()[:2] == [
        "[solver status of step dist: measured]",
        "[solver status of supporting step cal: ambiguous: bar measured; metadata declares no bar length]",
    ]
    assert "declares no scale bar" in report.narrative and "against a declared" not in report.narrative
    assert bench.score(SEM, SEM.report_answer(report), cases["measured"].truth, bare)["claims_unsupported"] == 0


def test_field_menu_follows_the_status(cases):
    names = sorted(contract.available_fields(execute(PLAN, cases["measured"].image)))
    menus = {s: SEM.field_menu(names, s) for s in SEM.statuses}
    offered = {s: {n for n, _, _ in m} for s, m in menus.items()}
    assert "dist.median_diameter_nm" in offered["measured"] & offered["ambiguous"]
    assert not any(n.startswith("dist.") and n.endswith("_nm") for n in offered["abstain"])
    assert "dist.reason" in offered["ambiguous"] & offered["abstain"] and "dist.reason" not in offered["measured"]
    assert "dist.split_fraction" in offered["ambiguous"] and "cal.verdict" in offered["abstain"]
    for menu in menus.values():
        assert all(n in names for n, _, _ in menu)
        assert all(not spec or spec[-1] in "fg" for _, spec, _ in menu)
        template = " Then ".join(f"value {{{{{n}{':' + s if s else ''}}}}}" for n, s, _ in menu)
        contract.check_template(SEM, template)  # every offered placeholder is usable as written


def test_scorer():
    truth = make_case("clean", 1).truth
    median, d10, d90, n = truth.quantile_nm(0.5), truth.quantile_nm(0.1), truth.quantile_nm(0.9), truth.n_interior
    good = SemAnswer("measured", "", [], None, n, median * 1.04, d10, d90 * 1.2)
    row = score(good, truth)
    assert row["correct"] and row["d90_rel_err"] == pytest.approx(0.2) and row["d10_rel_err"] == 0
    assert not score(replace(good, median_nm=median * 1.06), truth)["correct"]
    assert not score(replace(good, count=int(n * 1.2)), truth)["correct"]
    silent = score(SemAnswer("abstain", "", []), truth)
    assert not silent["correct"] and not silent["answered"] and not silent["wrong_answer"]
    # With wrong metadata any size given is wrong, even one that happens to be right.
    bad = make_case("miscalibrated", 1).truth
    lucky = SemAnswer("measured", "", [], None, bad.n_interior, bad.quantile_nm(0.5), None, None)
    row = bench.score(SEM, lucky, bad)
    assert not row["correct"] and row["wrong_answer"] and row["confident_wrong"]
    assert bench.score(SEM, SemAnswer("abstain", "", []), bad)["confident_wrong"] is False


def test_claims_vocabulary():
    fields = {"dist.median_diameter_nm": 166.29, "dist.n_used": 45, "dist.split_fraction": 0.25,
              "cal.bar_length_px": 250.0}  # fmt: skip
    text = "We found 45 particles with a median diameter of 166 nm (d50), a d10 of 150 nm and a bar of 250 px."
    by_token = {c.token: c for c in classify(text, [], fields, SEM.claims)}
    assert by_token["45"].cls == "backed" and by_token["45"].kind == "count"
    assert by_token["166"].cls == "backed" and by_token["166"].kind == "size"
    assert by_token["250"].cls == "backed" and by_token["250"].kind == "pixels"
    assert by_token["150"].cls == "unsupported" and by_token["150"].measurement
    # The digits of a percentile name are notation, not a quantity.
    assert (by_token["50"].cls, by_token["10"].cls, by_token["10"].rule) == ("constant", "constant", "percentile")
    wrong_unit = classify("The median is 250 nm.", [], fields, SEM.claims)
    assert wrong_unit[0].cls == "unsupported"  # 250 is a pixel length, not a size


def test_given_metadata_is_a_constant_for_every_system(cases):
    sample, truth = cases["measured"].image, cases["measured"].truth
    text = (f"The pixel size is {sample.pixel_size_nm:.3f} nm per pixel and the scale bar is 1000 nm, "
            "or 1 µm. I estimate a median diameter of 150 nm.")  # fmt: skip
    bare = SemAnswer("ambiguous", text, [], None, 45, 150.0, None, None)
    row = bench.score(SEM, bare, truth, sample)
    assert (row["claims_constant"], row["claims_unsupported"], row["claims_backed"]) == (3, 1, 0)
    assert bench.score(SEM, bare, truth)["claims_unsupported"] == 4
    # A size that happens to equal the bar length is not excused: the cue is not near it.
    lone = SemAnswer("ambiguous", "The median diameter of the particles in this field is about 1000 nm.", [])
    assert bench.score(SEM, lone, truth, sample)["claims_unsupported"] == 1


def test_unfound_declared_bar_abstains():
    field = disc_field((300, 400), grid_discs((300, 400), 12, 44))
    img = image(field, pixel_size_nm=2.0, scale_bar_nm=200.0, info_strip_rows=0)
    dist = solvers.size_distribution(solvers.segment_particles(img), img)
    assert dist.status == "abstain" and "none could be measured" in dist.reason and dist.median_diameter_nm == 0.0
    undeclared = image(field, pixel_size_nm=2.0, info_strip_rows=0)
    assert solvers.size_distribution(solvers.segment_particles(undeclared), undeclared).status == "measured"


def test_benchmark_cli_runs_the_sem_domain(tmp_path, capsys):
    out = tmp_path / "sem.json"
    bench.main(["--domain", "sem", "-n", "4", "--tiers", "clean,miscalibrated", "--by-tier", "--out", str(out)])
    data = json.loads(out.read_text())["grounded"]
    summary = data["summary"]
    assert summary["n"] == 4 and summary["errors"] == 0 and summary["confident_wrong"] == 0.0
    assert summary["abstain_rate"] >= 0.5 and summary["claims_unsupported"] == 0
    assert set(data["by_tier"]) == {"clean", "miscalibrated"}
    assert data["by_tier"]["miscalibrated"]["abstain_rate"] == 1.0 and data["by_tier"]["miscalibrated"]["answered"] == 0
    assert all(r["text"].startswith("[solver status of step dist:") and r["n_true"] > 0 for r in data["cases"])
    assert "| metric | clean | miscalibrated |" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        bench.main(["--domain", "sem", "-n", "2", "--tiers", "clean,overlap"])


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


ANSWER = {"status": "measured", "particle_count": 45, "median_diameter_nm": 150.0, "d10_nm": 120.0, "d90_nm": 190.0,
          "report": "There are 45 particles with a median diameter of 150 nm."}  # fmt: skip
SILENT = {"status": "abstain", "particle_count": None, "median_diameter_nm": None, "d10_nm": None, "d90_nm": None,
          "report": "The scale bar and the metadata disagree."}  # fmt: skip


def test_bare_system(vlm, cases):
    from fake_client import FakeClient, response, text

    client = FakeClient(response(text(ANSWER)), response(text(SILENT)))
    answer = vlm.bare_system(SEM, cases["measured"].image, client)
    assert (answer.count, answer.median_nm, answer.d10_nm, answer.d90_nm) == (45, 150.0, 120.0, 190.0)
    assert answer.status == "measured" and answer.traceable_values == []
    call = client.calls[0]
    assert call["output_config"]["format"]["schema"] == SEM.answer_schema
    picture, prompt = call["messages"][0]["content"]
    assert picture["source"]["media_type"] == "image/png"
    assert prompt["text"] == SEM.prompts.task + "\n\n" + SEM.case_text(cases["measured"].image)
    row = bench.score(SEM, answer, cases["measured"].truth)
    assert row["confident_wrong"] and row["claims_unsupported"] == 2  # median off by a tenth, nothing backed
    silent = vlm.bare_system(SEM, cases["abstain"].image, client)
    assert (silent.status, silent.count, silent.median_nm) == ("abstain", None, None)
    assert bench.score(SEM, silent, cases["abstain"].truth)["confident_wrong"] is False


def test_tools_system(vlm, cases):
    from fake_client import FakeClient, response, text, tool_use

    sample = cases["measured"].image
    dist = solvers.size_distribution(solvers.segment_particles(sample), sample, min_particles=20)
    final = dict(ANSWER, median_diameter_nm=round(dist.median_diameter_nm, 1), particle_count=dist.n_used,
                 report=f"{dist.n_used} particles, median diameter {dist.median_diameter_nm:.1f} nm, about 7 % spread.")  # fmt: skip
    client = FakeClient(
        response(
            tool_use("t2", "check_calibration"),
            tool_use("t3", "segment_particles", min_diameter_px=5),
            tool_use("t4", "size_distribution", min_particles=20),
            tool_use("t5", "size_distribution", threshold_offset="high"),
            tool_use("t6", "find_peaks"),
            stop="tool_use",
        ),
        response(text(final)),
    )
    answer = vlm.tools_system(SEM, sample, client)
    first, second = client.calls
    assert [t["name"] for t in first["tools"]] == ["check_calibration", "segment_particles", "size_distribution"]
    assert first["messages"][0]["content"][1]["text"].endswith(SEM.case_text(sample))
    cal, seg, sizes, bad_value, unknown = second["messages"][-1]["content"]
    assert json.loads(cal["content"])["verdict"] == "consistent"
    listed = json.loads(seg["content"])
    assert len(listed["whole_particle_diameters_px"]) == dist.n_used and "particles" not in listed
    assert json.loads(sizes["content"])["median_diameter_nm"] == dist.median_diameter_nm
    assert bad_value["is_error"] and unknown["is_error"]
    assert str(dist.median_diameter_nm) in answer.traceable_values
    row = bench.score(SEM, answer, cases["measured"].truth)
    assert row["correct"] and row["claims_unsupported"] == 1  # the model's own 7 %


def test_contract_system(vlm, cases):
    from fake_client import FakeClient, response, text

    sample = cases["measured"].image
    plan = {"steps": [
        {"id": "cal", "tool": "check_calibration", "args": {}},
        {"id": "seg", "tool": "segment_particles", "args": {"split_neck_ratio": 0.8}},
        {"id": "dist", "tool": "size_distribution", "args": {"particles": "$seg"}},
    ]}  # fmt: skip
    good = (
        "The median equivalent circular diameter is {{dist.median_diameter_nm:.0f}} over "
        "{{dist.n_used}} whole particles, with the scale bar check returning {{cal.verdict}}."
    )
    client = FakeClient(
        response(text(plan)),
        response(text({"template": "The median diameter is 166 nm."})),
        response(text({"template": "The d10 is {{dist.d10_nm:.0f}}."})),  # a percentile name with digits
        response(text({"template": good})),
    )
    answer = vlm.contract_system(SEM, sample, client)
    dist = solvers.size_distribution(solvers.segment_particles(sample, split_neck_ratio=0.8), sample)
    assert answer.text == (
        "[solver status of step dist: measured]\n"
        f"The median equivalent circular diameter is {dist.median_diameter_nm:.0f} nm over "
        f"{dist.n_used} whole particles, with the scale bar check returning consistent.\n"
        "[solver settings changed from the defaults by the planner: seg.args.split_neck_ratio = 0.8]"
    )
    assert (answer.status, answer.count, answer.median_nm) == ("measured", dist.n_used, dist.median_diameter_nm)
    row = bench.score(SEM, answer, cases["measured"].truth)
    assert row["correct"] and row["claims_unsupported"] == 0 and not row["confident_wrong"]
    plan_call, first, second, third = client.calls
    prompt = plan_call["messages"][0]["content"][1]["text"]
    assert prompt == vlm.plan_prompt(SEM) + "\n\n" + SEM.case_text(sample) and "tolerance_fraction" not in prompt
    assert "segment_particles step" in prompt and "threshold_offset -0.1 to 0.1" in prompt
    narrate = first["messages"][0]["content"]
    assert "{{dist.median_diameter_nm:.3g}}" in narrate and "a careful electron microscopist" in narrate
    assert "166" not in narrate and str(sample.pixel_size_nm)[:5] not in narrate  # values are not shown
    assert "DIGIT" in second["messages"][-1]["content"] and "DIGIT" in third["messages"][-1]["content"]
