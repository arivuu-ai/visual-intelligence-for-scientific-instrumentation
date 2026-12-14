"""A second instrument defined entirely in the tests: a thermometer log.

It is the smallest complete `Domain`, and the template for a real one: every
hook the core calls is set here, and nothing in `groundedlab.core` knows it.
"""

from __future__ import annotations

import dataclasses
import statistics
import struct
import zlib
from dataclasses import dataclass, field

from groundedlab.core.contract import Plan, Report, Step, available_fields, last_status
from groundedlab.core.domain import Benchmark, Domain, FreeTool, Prompts, Tool
from groundedlab.core.records import Answer, Case, to_jsonable
from groundedlab.core.traceability import ClaimRules, Constant

# --- sample and solvers -------------------------------------------------------


@dataclass(frozen=True)
class Log:
    readings: tuple[float, ...]  # kelvin, in time order
    name: str = ""
    set_point: float | None = None  # kelvin the bath was set to, from the log's header


@dataclass(frozen=True)
class Reading:
    mean: float  # kelvin
    spread: float  # kelvin, standard deviation
    coverage: float  # percent of the readings kept
    n_used: int
    status: str  # steady | drifting | unreliable
    reason: str = ""
    # Working data for later steps: too long to cite, so kept out of every report.
    kept: tuple[float, ...] = field(default=(), metadata={"cite": False})


@dataclass(frozen=True)
class SensorCheck:
    n_readings: int
    status: str  # steady | unreliable
    reason: str = ""


@dataclass(frozen=True)
class Excess:
    above: float  # kelvin above the limit


def mean_temperature(log: Log, trim: float = 0.0) -> Reading:
    """Mean after dropping the fraction `trim` of readings from each end of the sorted log."""
    ordered = sorted(log.readings)
    k = int(len(ordered) * trim)
    kept = ordered[k : len(ordered) - k]
    mean, spread = statistics.fmean(kept), statistics.pstdev(kept)
    half = len(log.readings) // 2
    drift = statistics.fmean(log.readings[half:]) - statistics.fmean(log.readings[:half])
    if len(kept) < 6:
        status, reason = "unreliable", f"only {len(kept)} readings were kept"
    elif abs(drift) > 1.0:
        status, reason = "drifting", "the halves of the log disagree"
    else:
        status, reason = "steady", ""
    return Reading(mean, spread, 100.0 * len(kept) / len(ordered), len(kept), status, reason, tuple(kept))


def check_sensor(log: Log) -> SensorCheck:
    """A supporting check: it says whether the log is long enough, not what the mean is."""
    n = len(log.readings)
    return SensorCheck(n, "steady", "") if n >= 6 else SensorCheck(n, "unreliable", f"only {n} readings logged")


def excess(reading: Reading, limit: float = 300.0) -> Excess:
    """Uses the readings the averaging kept, which no report can cite."""
    return Excess(statistics.fmean(reading.kept) - limit)


# --- hooks ----------------------------------------------------------------------


@dataclass
class ThermoAnswer(Answer):
    mean: float | None = None


def render_image(log: Log) -> bytes:
    """A one-pixel PNG: enough for a fake model."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    header = struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0)
    pixels = zlib.compress(b"\x00\x80")
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", pixels) + chunk(b"IEND", b"")


def case_text(log: Log) -> str:
    """What the task gives for this one log, beyond the picture."""
    return f"The bath was set to {log.set_point:.2f} K." if log.set_point is not None else ""


def case_constants(log: Log) -> tuple[Constant, ...]:
    if log.set_point is None:
        return ()
    return (Constant(log.set_point, "set point", r"set to|set point", frozenset({"K"}), given=True),)


def field_menu(available_fields: list[str], status: str) -> list[tuple[str, str, str]]:
    menu = []
    for name in sorted(available_fields):
        step, _, leaf = name.rpartition(".")
        if leaf == "mean":
            menu.append((name, ".2f", "mean temperature, in kelvin"))
            menu.append((f"{step}.spread", ".2g", "standard deviation of the readings, in kelvin"))
            menu.append((f"{step}.n_used", "", "number of readings averaged"))
            if status != "steady":
                menu.append((f"{step}.reason", "", "why the solver did not commit"))
    return menu


def parse_answer(data: dict, traceable: list[str]) -> ThermoAnswer:
    return ThermoAnswer(data["status"], data["report"], traceable, None, float(data["mean_kelvin"]))


def report_answer(report: Report) -> ThermoAnswer:
    records = list(report.records)
    fields = available_fields(records)
    used = {k: fields[k] for k in report.used_fields}
    reading = next((r.output for r in reversed(records) if isinstance(r.output, Reading)), None)
    status = last_status(records)
    return ThermoAnswer(
        "unreliable" if status == "none" else status,
        report.text,
        [str(v) for v in used.values()],
        used,
        reading.mean if reading else None,
    )


class RulePlanner:
    def plan(self, summary: dict) -> Plan:
        return Plan((Step("avg", "mean_temperature"), Step("over", "excess", {"reading": "$avg"})))

    def narrate(self, available_fields: list[str], status: str) -> str:
        if status != "steady":
            return "No steady mean is reported: {{avg.reason}}. The raw mean was {{avg.mean:.2f}}."
        return (
            "The mean temperature is {{avg.mean:.2f}} with a spread of {{avg.spread:.2g}}, from "
            "{{avg.n_used}} readings covering {{avg.coverage:.0f}} of the log."
        )


# --- benchmark ------------------------------------------------------------------

TIERS = ("calm", "drift", "short")


def make_log(tier: str, seed: int) -> tuple[Log, float]:
    import random

    rng = random.Random(seed)
    true = rng.uniform(280.0, 320.0)
    n = 5 if tier == "short" else 40
    slope = 4.0 / n if tier == "drift" else 0.0
    values = tuple(true + slope * (i - n / 2) + rng.gauss(0, 0.05) for i in range(n))
    return Log(values, f"log_{seed}"), true


def build_cases(n: int, seed: int, tiers: tuple[str, ...]) -> list[Case]:
    cases = []
    for i in range(n):
        tier = tiers[i % len(tiers)]
        log, true = make_log(tier, seed * 1000 + i)
        cases.append(Case(f"case_{i:04d}", tier, log, true, {"readings": len(log.readings)}))
    return cases


def score(answer: ThermoAnswer, true: float) -> dict:
    err = abs(answer.mean - true) if answer.mean is not None else float("nan")
    return {"abs_err": err, "correct": err < 0.1}


SCHEMA = {
    "type": "object",
    "properties": {
        "mean_kelvin": {"type": "number"},
        "status": {"type": "string", "enum": ["steady", "drifting", "unreliable"]},
        "report": {"type": "string"},
    },
    "required": ["mean_kelvin", "status", "report"],
    "additionalProperties": False,
}

THERMO = Domain(
    name="thermo",
    tools=(
        Tool(
            "mean_temperature",
            mean_temperature,
            "averages the readings of the log",
            bounds={"trim": (float, 0.0, 0.4)},
            returns=Reading,
        ),
        Tool(
            "excess",
            excess,
            "compares a mean with a limit",
            bounds={"limit": (float, 200.0, 400.0)},
            refs={"reading": Reading},
            on_sample=False,
            returns=Excess,
        ),
    ),
    # "%" is not in the prose alphabet: only the renderer can write it.
    units={"mean": " K", "spread": " K", "above": " K", "limit": " K", "coverage": " %"},
    statuses=("steady", "drifting", "unreliable"),
    committed=frozenset({"steady"}),
    no_status="no averaging step was run",
    summary=lambda log: {"kind": "thermometer_log"},  # not the log's name
    render_image=render_image,
    prompts=Prompts(
        task="The image is a thermometer log in kelvin. Report its mean temperature.",
        plan_intro="The image is a thermometer log, and the aim is its mean temperature.",
        plan_guidance="The usual plan is a single mean_temperature step; trim if spikes show.",
        example_ids=("avg", "over"),
        report="a temperature report for a laboratory manager",
        analysis="An averaging of the log has already been run",
        unit_note="K after temperatures",
        voice="a careful metrologist",
        status_guidance={
            "steady": ("the log is steady.", "Give the mean and its spread."),
            "drifting": ("the log drifts.", "Say that no single mean describes the log."),
            "none": ("no averaging was run.", "Say that nothing was averaged."),
        },
        excluded_notation=("isotope mass numbers",),
        things="readings",
        image_word="chart",
    ),
    field_menu=field_menu,
    answer_schema=SCHEMA,
    parse_answer=parse_answer,
    report_answer=report_answer,
    benchmark=Benchmark(
        tiers=TIERS,
        build_cases=build_cases,
        score=score,
        means={"mae_kelvin": "abs_err", "accuracy": "correct"},
        baseline=RulePlanner,
        datasets={"logged": lambda: build_cases(2, 99, ("calm",))},
    ),
    free_tools=(
        FreeTool(
            {
                "name": "mean_temperature",
                "description": "Average the raw readings.",
                "input_schema": {
                    "type": "object",
                    "properties": {"trim": {"type": "number"}},
                    "additionalProperties": False,
                },
            },
            lambda log, args: to_jsonable(mean_temperature(log, **{k: float(v) for k, v in args.items()})),
        ),
    ),
    claims=ClaimRules(
        field_dims={"mean": "K", "spread": "K", "above": "K", "n_used": "count"},
        kinds={"temperature": "K"},
        units=((r"K\b|kelvin", "K"),),
        cues=(("temperature", r"temperatures?|\bmean\b"),),
        count_nouns="readings?",
        list_units="K",
        constants=(Constant(273.15, "ice point", r"ice point|freez\w+", frozenset({"K"})),),
        notation=(("isotope", r"He-(\d)"),),
        labels=(("channel", r"\[ch \d\]", "label"),),
        integer_contexts=(("channel_number", r"\bchannels?\b", 8),),
        legacy_notation=(r"He-\d",),
    ),
    prose_symbols="°",
    case_text=case_text,
    case_constants=case_constants,
    integer_fields=frozenset({"n_used"}),
)

# The same domain with a supporting tool whose status is not the report's.
CHECK = Tool(
    "check_sensor", check_sensor, "checks that the log is long enough", returns=SensorCheck, decides_status=False
)
THERMO_CHECKED = dataclasses.replace(THERMO, name="thermo_checked", tools=(*THERMO.tools, CHECK))
