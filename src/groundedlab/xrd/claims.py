"""XRD vocabulary for the numeric-claim classifier (`core.traceability`).

On top of the generic rules, these count as `derived` for a diffraction report:

  miller      a bracketed (hkl) triple of single digits. A label, not checked
              against the solver's own assignment.
  hkl_sum     an integer 1..100 in a sentence that talks about h²+k²+l², "N ="
              or Miller indices. Context only: every such integer passes.
  ratio_seq   also 1/v_i² ∝ k_i (d-spacings of a cubic cell).
  cube        a³ for a token in Å³.

and as `constant`: the wavelength, the 2 in 2θ, the 1 in Kα1, the 1 in 1/d.

False-match risk, measured with `chance_match_rate` against the full flat output
of find_peaks + index_cubic on a synthetic pattern (217 to 417 values, 10 to 20
peaks): the share of random numbers that did not come out `unsupported`.

  decimals printed      0        1        2        3       4
  angle, 10-90°      26-39 %   3-6 %    1-2 %   <=0.2 %   ~0
  length, 2-11 Å      ~60 %   11-13 %   ~2 %   <=0.5 %  <=0.1 %

With field names, a token in degrees cannot match a value in Å or a Miller index.
Arithmetic adds about one point at two decimals.
"""

from __future__ import annotations

from ..core.traceability import ClaimRules, Constant
from .types import CU_KA1

_MILLER = r"[(\[{]\s*\d(?:\s*\d){2}\s*[)\]}]"

CLAIMS = ClaimRules(
    field_dims={
        "two_theta": "deg", "two_theta_obs": "deg", "two_theta_calc": "deg", "fwhm": "deg",
        "rms_residual": "deg", "residual": "deg",
        "d_spacing": "ang", "a": "ang", "a_stderr": "ang", "wavelength": "ang",
        "height": "int", "noise_sigma": "int", "snr": "int",
        "n_observed": "count", "n_missing": "count", "n_peaks": "count",
        "hkl": "index",
    },  # fmt: skip
    kinds={"angle": "deg", "length": "ang", "volume": "vol", "intensity": "int"},
    units=(
        (r"°|º|deg(?:rees?)?\b", "deg"),
        (r"Å\s*³|Å\s*\^\s*3|cubic\s+(?:Å|angstroms?)", "vol"),
        (r"Å|angstroms?\b", "ang"),
    ),
    cues=(
        ("intensity", r"signal-to-noise|\bsnr\b|\bs/n\b|intensit\w+|heights?|noise|counts"),
        ("angle", r"2\s*θ|2-?theta|angles?|fwhm|widths?|positions?"),
        (
            "length",
            r"\b[ad](?:_\w+)?\s*[=≈~]|d-spacings?|(?:lattice|cell) parameters?|cell edges?",
        ),
        ("index", r"\bN\s*[=≈]|l\s*(?:²|\^?\s*2)\s*[=≈]"),
    ),
    count_nouns=(
        "peaks?|lines?|reflections?|candidates?|cells?|lattices?|solutions?|maxima|spikes?|"
        "values?|missing|matched|observed|unobserved"
    ),
    list_units=r"°|º|Å|deg\w*|angstroms?",
    # A wavelength quoted bare or in Å; "vol" is kept from the original rule, which
    # only excluded degrees.
    constants=(
        Constant(CU_KA1, "wavelength", r"wavelength|λ|K\s*-?\s*(?:α|alpha)", frozenset({"ang", "vol"})),
    ),
    notation=(
        ("2theta", r"(?i)(?<![\w.])(2)\s*(?:θ|-?\s*theta)"),
        ("radiation line", r"(?i)K\s*-?\s*(?:α|alpha|β|beta)\s*-?\s*(\d)"),
        ("reciprocal", r"(?<![\w.])(1)\s*/\s*(?=d(?![a-z])|λ)"),
    ),
    labels=(("miller", _MILLER, "index"),),
    integer_contexts=(("hkl_sum", r"h\s*(?:²|\^?\s*2)\s*\+\s*k|\bN\s*=|Miller ind", 100),),
    ratio_powers=(1.0, -0.5),  # v ∝ k, or 1/v² ∝ k
    powers={"vol": ("ang", 3)},
    legacy_notation=(r"\b2\s*(?:θ|-?theta)", r"K\s*(?:α|alpha)\s*[12]", _MILLER),
)
