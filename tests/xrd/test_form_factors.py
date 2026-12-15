"""The Cromer-Mann table against a committed reference copy of ITC Vol. C Table 6.1.1.4."""

import json
from pathlib import Path

import numpy as np
import pytest

from groundedlab.xrd.structures import CROMER_MANN, PROTOTYPES, form_factor

REFERENCE = json.loads((Path(__file__).parent / "fixtures" / "cromer_mann_itc_c_6114.json").read_text())
ELECTRONS = REFERENCE["electrons"]


def test_reference_covers_exactly_the_table_and_every_prototype_species():
    assert set(REFERENCE["coefficients"]) == set(CROMER_MANN) == set(ELECTRONS)
    used = {element for proto in PROTOTYPES.values() for element, _ in proto.sites}
    assert used <= set(CROMER_MANN)


@pytest.mark.parametrize("element", sorted(CROMER_MANN))
def test_coefficients_equal_the_reference_exactly(element):
    # Exact: these are transcribed decimal constants, not computed values.
    assert list(CROMER_MANN[element]) == REFERENCE["coefficients"][element]


@pytest.mark.parametrize("element", sorted(CROMER_MANN))
def test_forward_scattering_is_the_electron_count(element):
    cm = CROMER_MANN[element]
    f0 = sum(cm[0:8:2]) + cm[8]
    assert f0 == pytest.approx(ELECTRONS[element], abs=0.05)
    assert float(form_factor(element, 0.0)) == pytest.approx(f0, abs=1e-9)


@pytest.mark.parametrize("element", sorted(CROMER_MANN))
def test_form_factor_falls_monotonically_and_stays_positive(element):
    # 0..2 per angstrom is the fit's stated range; Cu K-alpha reaches 0.65.
    f = form_factor(element, np.linspace(0.0, 2.0, 401))
    assert np.all(np.diff(f) < 0.0)
    assert f[-1] > 0.0
