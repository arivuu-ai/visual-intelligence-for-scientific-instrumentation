"""Hand-written templates of the kind the narration prompt asks for, one per status.

They are the quality bar for a contract report, and these tests keep them valid:
each must pass the template check and render against real solver output.
"""

import re
from functools import partial

import numpy as np
import pytest

from groundedlab.core import contract
from groundedlab.core.contract import Plan, Step, available_fields
from groundedlab.xrd.domain import XRD
from groundedlab.xrd.synth import make_cubic
from groundedlab.xrd.types import Pattern

check_template, execute, render = (
    partial(f, XRD) for f in (contract.check_template, contract.execute, contract.render)
)

# LAST stands for the index of the highest-angle peak, which depends on the pattern.
EXAMPLES = {
    "indexed": (
        "The pattern indexes as a cubic {{index.candidates.0.lattice}} lattice with "
        "a = {{index.candidates.0.a:.4f}} Å (standard error "
        "{{index.candidates.0.a_stderr:.2g}} Å). The peak search found "
        "{{peaks.peaks.count}} peaks between {{peaks.peaks.0.two_theta:.2f}}° and "
        "{{peaks.peaks.LAST.two_theta:.2f}}° in diffraction angle, and this cell accounts "
        "for all {{index.candidates.0.n_observed}} of them: calculated and observed "
        "positions agree to {{index.candidates.0.rms_residual:.2g}}° RMS, and the number of "
        "reflections the cell allows across that range without an observed peak is "
        "{{index.candidates.0.n_missing}}. It is that combination which makes the "
        "assignment secure, because a cell of the wrong centring or size would either "
        "leave observed lines unexplained or predict lines that are not there. The "
        "runner-up fails on exactly that ground: a {{index.candidates.1.lattice}} cell "
        "with a = {{index.candidates.1.a:.4f}} Å matches the observed positions as "
        "closely, but it requires {{index.candidates.1.n_missing}} further reflections "
        "inside the measured range, and none of them is seen. The quoted standard error "
        "describes the internal consistency of the fit only; systematic effects such as "
        "sample displacement or an instrument offset are not included and would need an "
        "internal standard to assess."
    ),
    "ambiguous": (
        "This pattern does not determine a unique cubic cell. The {{peaks.peaks.count}} "
        "observed peaks are indexed equally well by lattice type "
        "{{index.candidates.0.lattice}} with a = {{index.candidates.0.a:.4f}} Å and by "
        "lattice type {{index.candidates.1.lattice}} with a = {{index.candidates.1.a:.4f}} Å: "
        "the RMS misfits in diffraction angle are {{index.candidates.0.rms_residual:.2g}}° "
        "and {{index.candidates.1.rms_residual:.2g}}° respectively, and the counts of "
        "allowed reflections left unobserved are {{index.candidates.0.n_missing}} and "
        "{{index.candidates.1.n_missing}}, so the order in which the cells are listed "
        "carries no weight. Centring types are distinguished by which reflections are "
        "systematically absent, and over a limited angular range a smaller cell of "
        "different centring can generate the same sequence of line positions as a larger "
        "cell, which is why the lines recorded here cannot separate them. The tie would be "
        "broken by extending the scan beyond {{peaks.peaks.LAST.two_theta:.2f}}° to where "
        "the cells stop predicting the same lines, or by independent information such as "
        "the measured density or the expected structure type. Until then the lattice "
        "parameter should be quoted only together with the centring it assumes."
    ),
    "abstain": (
        "No cubic cell is reported for this pattern. The peak search found "
        "{{peaks.peaks.count}} peaks above a noise level of {{peaks.noise_sigma:.2g}} (in "
        "the intensity units of the pattern), but the indexing step declined to assign a "
        "cell, giving as its reason: {{index.reason}}. An abstention of this kind usually "
        "means either that the sample is not what the analysis assumed or that the peak "
        "list is not clean: a phase of lower symmetry, a mixture of phases, or spurious or "
        "missing peaks would each defeat a cubic indexing, which must account for every "
        "line. Comparing the peak list against the phases expected in the sample, or "
        "repeating the measurement with better counting statistics to confirm which weak "
        "features are real, would show which of these applies. Forcing a cubic cell onto "
        "these peaks would give a lattice parameter with no physical meaning, so none is "
        "quoted."
    ),
}

PLAN = Plan((Step("peaks", "find_peaks"), Step("index", "index_cubic", {"peaks": "$peaks"})))


def pattern_for(status: str) -> Pattern:
    rng = np.random.default_rng(7)
    if status == "indexed":
        return make_cubic("F", 4.05, rng)[0]
    if status == "ambiguous":  # the few bcc lines below ninety degrees also index as P
        return make_cubic("I", 3.3, rng)[0]
    a, b = make_cubic("P", 4.2, rng)[0], make_cubic("F", 5.43, rng)[0]  # a mixture of phases
    return Pattern(a.two_theta, a.intensity + b.intensity, a.wavelength, "synth_mixture")


def rendered_example(status: str):
    """(template, records, report) for the example of this status."""
    records = execute(PLAN, pattern_for(status))
    assert records[-1].output.status == status
    last = records[0].output.n_peaks - 1
    template = EXAMPLES[status].replace("LAST", str(last))
    return template, records, render(template, records)


@pytest.mark.parametrize("status", sorted(EXAMPLES))
def test_example_template_is_valid_and_renders(status):
    template, records, report = rendered_example(status)
    check_template(template)
    assert "{" not in report.text and "}" not in report.text
    fields = available_fields(records)
    assert set(report.used_fields) <= set(fields)
    # No raw field dumps, no long digit strings, no uncertainty rounded to nothing.
    assert "True" not in report.text and "False" not in report.text
    assert not re.search(r"\d\.\d{9,}", report.text)
    assert "0.0000 " not in report.text
    if status == "abstain":
        assert fields["index.reason"] in report.text
    else:
        assert f"{fields['index.candidates.0.a']:.4f} Å" in report.text


@pytest.mark.parametrize("status", sorted(EXAMPLES))
def test_example_uses_only_menu_placeholders_and_formats(status):
    pytest.importorskip("anthropic")
    from groundedlab.core import vlm

    template, records, _ = rendered_example(status)
    names = sorted(available_fields(records))
    vlm.check_placeholders(XRD, template, names)
    menu = {(name, spec) for name, spec, _ in XRD.field_menu(names, status)}
    assert set(vlm._PLACEHOLDER.findall(template)) <= menu


if __name__ == "__main__":
    for name in EXAMPLES:
        print(f"--- {name}\n{rendered_example(name)[2].text}\n")
