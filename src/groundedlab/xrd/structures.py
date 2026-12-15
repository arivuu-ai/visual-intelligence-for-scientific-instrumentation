"""Kinematic powder intensities for a few cubic structure prototypes.

Self-contained: neutral-atom Cromer-Mann form factors (International Tables
vol. C, table 6.1.1.4), structure factor, multiplicity, Lorentz-polarisation
and one isotropic Debye-Waller factor. No absorption, no anomalous dispersion,
no preferred orientation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# element: (a1, b1, a2, b2, a3, b3, a4, b4, c); f(0) = sum(a) + c = Z.
#
# Source: International Tables for Crystallography Vol. C (1992), Table 6.1.1.4
# (a reprint of Int. Tables Vol. IV (1974) Table 2.2B, Cromer & Waber), the
# four-Gaussian-plus-constant fit, stated valid for 0 < sin(theta)/lambda < 2.0.
# These are the NEUTRAL-atom rows, used for every prototype including the ionic
# ones (NaCl, KCl, CsCl, CsI, CaF2, SrTiO3): no Na1+/Cl1-/O2- factors. Neutral
# and ionic factors differ only at low angle, so the first lines of those
# compounds carry that approximation.
#
# Checked 2026-12-15: all 135 numbers equal, digit for digit, the same table as
# transcribed in three independently maintained packages that also agree with
# each other (cctbx eltbx/xray_scattering/it1992.cpp, GSAS-II atmdata.py XrayFF,
# Dans_Diffraction "Dans Element Properties.txt"); no value needed changing.
# sum(a) + c is within 0.05 of Z for every element (worst: W, 73.952) and f(s)
# falls monotonically on 0..2. Not checked against the printed volume. The
# reference copy and the test that pins it: tests/xrd/fixtures/
# cromer_mann_itc_c_6114.json, tests/xrd/test_form_factors.py.
CROMER_MANN = {
    "O": (3.0485, 13.2771, 2.2868, 5.7011, 1.5463, 0.3239, 0.867, 32.9089, 0.2508),
    "F": (3.5392, 10.2825, 2.6412, 4.2944, 1.517, 0.2615, 1.0243, 26.1476, 0.2776),
    "Na": (4.7626, 3.285, 3.1736, 8.8422, 1.2674, 0.3136, 1.1128, 129.424, 0.676),
    "Al": (6.4202, 3.0387, 1.9002, 0.7426, 1.5936, 31.5472, 1.9646, 85.0886, 1.1151),
    "Si": (6.2915, 2.4386, 3.0353, 32.3337, 1.9891, 0.6785, 1.541, 81.6937, 1.1407),
    "Cl": (11.4604, 0.0104, 7.1964, 1.1662, 6.2556, 18.5194, 1.6455, 47.7784, -9.5574),
    "K": (8.2186, 12.7949, 7.4398, 0.7748, 1.0519, 213.187, 0.8659, 41.6841, 1.4228),
    "Ca": (8.6266, 10.4421, 7.3873, 0.6599, 1.5899, 85.7484, 1.0211, 178.437, 1.3751),
    "Ti": (9.7595, 7.8508, 7.3558, 0.5, 1.6991, 35.6338, 1.9021, 116.105, 1.2807),
    "Fe": (11.7695, 4.7611, 7.3573, 0.3072, 3.5222, 15.3535, 2.3045, 76.8805, 1.0369),
    "Cu": (13.338, 3.5828, 7.1676, 0.247, 5.6158, 11.3966, 1.6735, 64.8126, 1.191),
    "Sr": (17.5663, 1.5564, 9.8184, 14.0988, 5.422, 0.1664, 2.6694, 132.376, 2.5064),
    "I": (20.1472, 4.347, 18.9949, 0.3814, 7.5138, 27.766, 2.2735, 66.8776, 4.0712),
    "Cs": (20.3892, 3.569, 19.1062, 0.3107, 10.662, 24.3879, 1.4953, 213.904, 3.3352),
    "W": (29.0818, 1.72029, 15.43, 9.2259, 14.4327, 0.321703, 5.11982, 57.056, 9.8875),
}


def form_factor(element: str, s: np.ndarray | float) -> np.ndarray:
    """Atomic form factor at s = sin(theta)/lambda in 1/angstrom."""
    cm = CROMER_MANN[element]
    s2 = np.asarray(s, dtype=float) ** 2
    return sum(a * np.exp(-b * s2) for a, b in zip(cm[0:8:2], cm[1:8:2])) + cm[8]


@dataclass(frozen=True)
class Prototype:
    lattice: str  # Bravais centring: "P", "I", "F"
    a: float  # angstrom, the real compound's cell
    sites: tuple[tuple[str, tuple[float, float, float]], ...]  # full conventional cell


_FCC = ((0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0))
_BCC = ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5))


def _at(element: str, centring=((0.0, 0.0, 0.0),), origin: float = 0.0):
    return tuple((element, tuple(x + origin for x in t)) for t in centring)


PROTOTYPES = {
    "Cu": Prototype("F", 3.6149, _at("Cu", _FCC)),
    "Al": Prototype("F", 4.0495, _at("Al", _FCC)),
    "NaCl": Prototype("F", 5.6402, _at("Na", _FCC) + _at("Cl", _FCC, 0.5)),
    # K and Cl scatter almost alike: odd lines nearly vanish, mimicking P with a/2.
    "KCl": Prototype("F", 6.2931, _at("K", _FCC) + _at("Cl", _FCC, 0.5)),
    "Si": Prototype("F", 5.4310, _at("Si", _FCC) + _at("Si", _FCC, 0.25)),
    "CaF2": Prototype("F", 5.4626, _at("Ca", _FCC) + _at("F", _FCC, 0.25) + _at("F", _FCC, 0.75)),
    "Fe": Prototype("I", 2.8665, _at("Fe", _BCC)),
    "W": Prototype("I", 3.1652, _at("W", _BCC)),
    "CsCl": Prototype("P", 4.123, _at("Cs") + _at("Cl", origin=0.5)),
    # Cs and I scatter almost alike: h+k+l odd lines nearly vanish, mimicking bcc.
    "CsI": Prototype("P", 4.567, _at("Cs") + _at("I", origin=0.5)),
    "SrTiO3": Prototype(
        "P", 3.905, _at("Sr") + _at("Ti", origin=0.5) + _at("O", _FCC[1:])
    ),
}


def powder_lines(
    prototype: str | Prototype,
    a: float | None,
    wavelength: float,
    tt_range: tuple[float, float] = (0.0, 180.0),
    b_iso: float = 0.6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lines of the prototype scaled to cell edge `a` (None: the real cell).

    Returns (N, two_theta_deg, intensity) with N = h^2+k^2+l^2, intensity
    normalised to the strongest line in range and exact extinctions dropped.
    Summing |F|^2 over every hkl with the same N supplies the multiplicity and
    handles families that share N (300/221) but differ in F.
    """
    proto = PROTOTYPES[prototype] if isinstance(prototype, str) else prototype
    a = proto.a if a is None else a
    m = int(2.0 * a / wavelength)
    h = np.arange(-m, m + 1)
    hkl = np.stack(np.meshgrid(h, h, h, indexing="ij"), axis=-1).reshape(-1, 3)
    n = (hkl**2).sum(axis=1)
    hkl, n = hkl[n > 0], n[n > 0]
    s = np.sqrt(n) / (2.0 * a)  # sin(theta)/lambda
    keep = s * wavelength < 1.0
    hkl, n, s = hkl[keep], n[keep], s[keep]

    f = np.zeros(len(n), dtype=complex)
    for element, xyz in proto.sites:
        # Not `hkl @ xyz`: measured about 50x slower here for large cells.
        phase = sum(hkl[:, i] * x for i, x in enumerate(xyz))
        f += form_factor(element, s) * np.exp(2j * np.pi * phase)
    per_hkl = np.abs(f) ** 2 * np.exp(-2.0 * b_iso * s**2)

    total = np.bincount(n, weights=per_hkl)
    ns = np.nonzero(total > 1e-9 * total.max())[0]
    theta = np.arcsin(np.sqrt(ns) * wavelength / (2.0 * a))
    lp = (1.0 + np.cos(2.0 * theta) ** 2) / (np.sin(theta) ** 2 * np.cos(theta))
    tt, inten = np.degrees(2.0 * theta), total[ns] * lp
    keep = (tt > tt_range[0]) & (tt < tt_range[1])
    ns, tt, inten = ns[keep], tt[keep], inten[keep]
    return ns, tt, inten / inten.max() if len(inten) else inten
