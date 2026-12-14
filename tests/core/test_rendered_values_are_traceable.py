"""Whatever legal format a planner picks, a value the renderer printed from a solver
field must classify as backed. Checked for every unit-bearing field of every domain."""

import math
import random

import pytest
from toy_domain import THERMO

from groundedlab.core import contract
from groundedlab.core.domain import get_domain
from groundedlab.core.records import StepRecord
from groundedlab.core.traceability import classify

SPECS = ["", *(f".{n}{kind}" for n in range(10) for kind in "fg")]
AWKWARD = [0.0, -0.0, 1.0, 5.0, 4.998, 9.9996, 0.9995, 99.95, 999.5, 250.0, 22.0, 0.02, -3.0, -0.5, 1e-9, 123456789.0]


def _domain(name):
    if name == "thermo":
        return THERMO
    if name == "sem":
        pytest.importorskip("skimage")
    return get_domain(name)


def _values(seed):
    rng = random.Random(seed)
    drawn = [rng.choice((1, 1, 1, -1)) * 10 ** rng.uniform(-6, 7) for _ in range(40)]
    rounded = [round(v, rng.randrange(0, 4)) for v in drawn[:20]]  # values that end in zeros
    return AWKWARD + drawn + rounded


@pytest.mark.parametrize("name", ["thermo", "xrd", "sem"])
def test_render_then_classify_leaves_nothing_unsupported(name):
    domain = _domain(name)
    leaves = sorted({*domain.units, *domain.claims.field_dims, "plain"} - domain.text_fields - {"hkl"})
    values = _values(len(name))
    checked = 0
    for i, leaf in enumerate(leaves):
        integer = leaf in domain.integer_fields or domain.claims.field_dim(leaf) == "count"
        for j, raw in enumerate(values[i % 7 :: 7] + AWKWARD):
            value = int(raw) if integer else raw
            record = StepRecord("s", "solver", {}, None, {f"s.{leaf}": value})
            for spec in SPECS[(i + j) % 3 :: 3] if j >= 7 else SPECS:
                report = contract.render(domain, f"The value is {{{{s.{leaf}:{spec}}}}} as found."
                                         if spec else f"The value is {{{{s.{leaf}}}}} as found.", [record])  # fmt: skip
                claims = classify(report.text, [], {f"s.{leaf}": value}, domain.claims)
                assert [c.cls for c in claims] == ["backed"], (leaf, value, spec, report.text, claims)
                checked += 1
    assert checked > 500


@pytest.mark.parametrize(
    "value, spec, shown",
    [
        (0.0, ".3g", "0.00"), (4.998, ".3g", "5.00"), (5.0, ".1g", "5.00"), (22.0, ".3g", "22.0"), (-3.0, "", "-3.00"),
        # Unchanged: trailing zeros still go where digits remain to tell a float from a count.
        (0.02, ".3g", "0.02"), (0.5, ".3g", "0.5"), (250.0, ".4g", "250"), (4.0495, ".4f", "4.0495"),
        (166.29, ".3g", "166"), (1234.6, ".2g", "1235"), (0.015906, ".2g", "0.0159"), (7, ".3g", "7"),
    ],
)  # fmt: skip
def test_a_float_never_prints_as_a_short_bare_integer(value, spec, shown):
    assert contract._show(value, spec.lstrip(".")) == shown
    if isinstance(value, float):
        assert "." in shown or len(shown.lstrip("-")) >= contract.MIN_SIG_FIGS
        assert math.isclose(float(shown), value, rel_tol=0.01, abs_tol=0.005)
