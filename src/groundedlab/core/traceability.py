"""Where does each number in a report come from?

Every numeric token in the report prose gets exactly one class:

  backed       equals a solver output at the precision it was printed with
               (rounding to fewer digits is fine; truncation is not).
  derived      follows from solver outputs by one step of the closed operation
               set below. Nothing outside that set counts.
  constant     given by the task or pure notation: the wavelength, the 2 in 2θ,
               the 1 in Kα1, exponents, √2, list ordinals.
  unsupported  everything else. This is the hallucination candidate.

With no solver output at all (the bare system) nothing can be backed or derived.

Operation set for `derived`:

  miller      a bracketed (hkl) triple of single digits. A label, not checked
              against the solver's own assignment.
  hkl_sum     an integer 1..100 in a sentence that talks about h²+k²+l², "N ="
              or Miller indices. Context only: every such integer passes.
  ratio_seq   k1:k2:...:kn (n >= 3) when solver values exist with v_i ∝ k_i or
              1/v_i² ∝ k_i to 0.2 % (d-spacings of a cubic cell).
  arithmetic  on solver values the report itself cites (the operands of its
              backed tokens), result rounding to the token:
                one operand, cited anywhere: ×2 ×3 ×4, ÷2 ÷3 ÷4, ×√2 ×√3, ÷√2
                  ÷√3, √b, and b³ for a token in Å³;
                two operands cited in the token's sentence: sum, difference,
                  ratio.
              A decimal token needs four significant figures
              (at three, 4.05 Å passes as 5.73/√2). An integer token
              needs integer operands, an exact result, only ×k, sum or
              difference, and no unit.
  count       an integer followed by a count noun that equals the length of a
              list in the text whose members are all backed or derived.

Min, max and range ends of solver values are solver values, so they are `backed`.

False-match risk. A token printed with d decimals matches any solver value within
0.5·10^-d, so low-precision tokens match by chance. Measured with `chance_match_rate`
against the full flat output of find_peaks + index_cubic on a synthetic pattern
(217 to 417 values, 10 to 20 peaks), the share of random numbers that did not come
out `unsupported`:

  decimals printed      0        1        2        3       4
  angle, 10-90°      26-39 %   3-6 %    1-2 %   <=0.2 %   ~0
  length, 2-11 Å      ~60 %   11-13 %   ~2 %   <=0.5 %  <=0.1 %

So a bare integer or a one-decimal length being `backed` is weak evidence, and an
`unsupported` count is a lower bound for such tokens. To limit this, an integer
matches a non-integer solver value only when it is >= 10, and integers below 10
only match solver integers. Units narrow it further when the caller passes `fields`
(flattened solver output keyed by field name): a token in degrees then cannot match
a value in Å or a Miller index. Arithmetic adds about one point at two decimals.

Not seen at all: spelled-out numbers ("five peaks", "twice") and numbers glued to
letters ("10x").
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from itertools import combinations
from numbers import Integral, Real
from typing import Any, Iterable, Mapping, Sequence

from ..types import CU_KA1

CLASSES = ("backed", "derived", "constant", "unsupported")
MEASUREMENT_KINDS = frozenset({"angle", "length", "volume", "intensity", "residual"})


@dataclass(frozen=True)
class Claim:
    token: str
    cls: str  # one of CLASSES
    rule: str  # which rule decided, for audit
    kind: str | None  # angle | length | volume | intensity | residual | count | index (hkl or N)
    context: str  # about 40 characters around the token

    @property
    def measurement(self) -> bool:
        return self.kind in MEASUREMENT_KINDS


# --- what the solvers produced ---------------------------------------------------

_FIELD_DIM = {
    "two_theta": "deg", "two_theta_obs": "deg", "two_theta_calc": "deg", "fwhm": "deg",
    "rms_residual": "deg", "residual": "deg",
    "d_spacing": "ang", "a": "ang", "a_stderr": "ang", "wavelength": "ang",
    "height": "int", "noise_sigma": "int", "snr": "int",
    "n_observed": "count", "n_missing": "count", "n_peaks": "count", "count": "count",
    "hkl": "index",
}  # fmt: skip
_KIND_DIM = {"angle": "deg", "length": "ang", "volume": "vol", "intensity": "int", "count": "count"}


@dataclass(frozen=True)
class _Value:
    value: float
    is_int: bool
    dim: str | None
    sentence: int = -1


def _backing(values: Iterable[Any], fields: Mapping[str, Any] | None) -> list[_Value]:
    out: list[_Value] = []

    def add(v: Any, dim: str | None) -> None:
        if isinstance(v, bool):
            return
        if isinstance(v, Real):
            out.append(_Value(float(v), isinstance(v, Integral), dim))
            return
        s = str(v)
        try:
            out.append(_Value(float(s), re.fullmatch(r"-?\d+", s) is not None, dim))
        except ValueError:
            # A solver-written string (e.g. an abstain reason): its numbers are backed.
            out.extend(_Value(float(t), t.lstrip("-").isdigit(), None) for t in _NUM.findall(s))

    if fields is not None:
        for key, v in fields.items():
            names = [p for p in key.split(".") if not p.isdigit()]
            add(v, _FIELD_DIM.get(names[-1]) if names else None)
    else:
        for v in values:
            add(v, None)
    return [b for b in out if math.isfinite(b.value)]


# --- finding tokens ---------------------------------------------------------------

_NUMBER = re.compile(
    r"(?<![\w.])(?:(?<![°º)\]])-)?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?![A-Za-z_\d])"
)
_MILLER = re.compile(r"[(\[{]\s*\d(?:\s*\d){2}\s*[)\]}]")
_RATIO = re.compile(r"(?<![\w.:])\d+(?:\s*:\s*\d+){2,}(?![\w:]|\.\d)")
# Group 1 is the digit that is notation, not a quantity.
_NOTATION = [
    ("2theta", re.compile(r"(?<![\w.])(2)\s*(?:θ|-?\s*theta)", re.I)),
    ("radiation line", re.compile(r"K\s*-?\s*(?:α|alpha|β|beta)\s*-?\s*(\d)", re.I)),
    ("reciprocal", re.compile(r"(?<![\w.])(1)\s*/\s*(?=d(?![a-z])|λ)")),
    ("exponent", re.compile(r"\^\s*\(?-?(\d)")),
    ("root", re.compile(r"(?:√|sqrt)\s*\(?\s*(\d)(?![\d.])", re.I)),
    ("ordinal", re.compile(r"(?m)^\s*\(?(\d{1,2})[.)](?=\s)")),
]

_UNIT = re.compile(
    r"\s*(?:(°|º|deg(?:rees?)?\b)|(Å\s*³|Å\s*\^\s*3|cubic\s+(?:Å|angstroms?))|(Å|angstroms?\b))",
    re.I,
)
_COUNT_NOUN = re.compile(
    r"\s+(?:[a-z-]+\s+){0,2}?(?:peaks?|lines?|reflections?|candidates?|cells?|lattices?|"
    r"solutions?|maxima|spikes?|values?|missing|matched|observed|unobserved)\b"
)
_CUE = re.compile(
    r"(?P<residual>residuals?|\brms\b|standard error|std\.?\s*err\w*|stderr|uncertaint\w+|±|"
    r"\+/-|\berrors?\b)"
    r"|(?P<intensity>signal-to-noise|\bsnr\b|\bs/n\b|intensit\w+|heights?|noise|counts)"
    r"|(?P<angle>2\s*θ|2-?theta|angles?|fwhm|widths?|positions?)"
    r"|(?P<length>\b[ad](?:_\w+)?\s*[=≈~]|d-spacings?|(?:lattice|cell) parameters?|cell edges?)"
    r"|(?P<count>observed|missing|matched|unobserved|\bfound\b|total of)"
    r"|(?P<index>\bN\s*[=≈]|l\s*(?:²|\^?\s*2)\s*[=≈])",
    re.I,
)
_WAVELENGTH_CUE = re.compile(r"wavelength|λ|K\s*-?\s*(?:α|alpha)", re.I)
_HKL_CUE = re.compile(r"h\s*(?:²|\^?\s*2)\s*\+\s*k|\bN\s*=|Miller ind", re.I)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])|\n+")
# Text allowed between two members of one list: "26.93, 31.19 and 44.70°", "a ± b Å".
_LIST_SEP = re.compile(
    r"\s*(?:°|º|Å|deg\w*|angstroms?)?\s*(?:,\s*(?:and|or)?|;|/|–|—|-|±|\+/-|and|or|to)\s*[≈~]?\s*",
    re.I,
)
_CUE_REACH = 30
_ARITHMETIC_SIG_FIGS = 4


@dataclass
class _Token:
    start: int
    end: int
    text: str
    form: str  # number | miller | ratio | notation
    rule: str = ""
    unit: str | None = None
    cue: str | None = None
    count_noun: bool = False
    cls: str = "unsupported"

    @property
    def is_int(self) -> bool:
        return self.text.lstrip("-").isdigit()

    @property
    def kind(self) -> str | None:
        if self.form == "miller":
            return "index"
        if self.form != "number":
            return None
        if self.cue == "residual":
            return "residual"
        if self.unit:
            return {"deg": "angle", "ang": "length", "vol": "volume"}[self.unit]
        if self.is_int and self.count_noun:
            return "count"
        return self.cue

    @property
    def dim(self) -> str | None:
        return self.unit or _KIND_DIM.get(self.kind or "")


def _tokens(text: str) -> list[_Token]:
    found: list[_Token] = []
    masked = text

    def take(start: int, end: int, lo: int, hi: int, form: str, rule: str = "") -> None:
        nonlocal masked
        found.append(_Token(start, end, text[start:end], form, rule))
        masked = masked[:lo] + " " * (hi - lo) + masked[hi:]

    for rule, rx in _NOTATION:
        for m in list(rx.finditer(masked)):
            take(m.start(1), m.end(1), m.start(1), m.end(1), "notation", rule)
    for m in list(_MILLER.finditer(masked)):
        take(m.start(), m.end(), m.start(), m.end(), "miller", "miller")
    for m in list(_RATIO.finditer(masked)):
        take(m.start(), m.end(), m.start(), m.end(), "ratio", "ratio_seq")
    for m in _NUMBER.finditer(masked):
        found.append(_Token(m.start(), m.end(), m.group(), "number"))
    return sorted(found, key=lambda t: t.start)


def _sentence_of(text: str) -> list[int]:
    """Sentence index of every character."""
    out, n, last = [], 0, 0
    for m in _SENTENCE_END.finditer(text):
        out += [n] * (m.end() - last)
        n, last = n + 1, m.end()
    return out + [n] * (len(text) - last + 1)


def _lists(tokens: list[_Token], text: str, form: str) -> list[list[_Token]]:
    """Runs of same-form tokens separated only by list punctuation."""
    runs: list[list[_Token]] = []
    for t in (t for t in tokens if t.form == form):
        if runs and _LIST_SEP.fullmatch(text, runs[-1][-1].end, t.start):
            runs[-1].append(t)
        else:
            runs.append([t])
    return runs


def _annotate(tokens: list[_Token], text: str, sentence: list[int]) -> None:
    """Attach unit, role cue and count noun to number tokens, sharing them along a list."""
    for t in tokens:
        if t.form != "number":
            continue
        m = _UNIT.match(text, t.end)
        if m:
            t.unit = "deg" if m.group(1) else "vol" if m.group(2) else "ang"
        t.count_noun = _COUNT_NOUN.match(text, t.end) is not None
        lo = max(0, t.start - _CUE_REACH)
        while sentence[lo] != sentence[t.start]:
            lo += 1
        cues = list(_CUE.finditer(text, lo, t.start))
        if cues and not re.search(r"\d", text[cues[-1].end() : t.start]):
            t.cue = cues[-1].lastgroup
    for run in _lists(tokens, text, "number"):
        unit = next((t.unit for t in run if t.unit), None)
        noun = run[-1].count_noun
        for t in run:
            t.unit = t.unit or unit
            t.cue = t.cue or run[0].cue
            t.count_noun = t.count_noun or noun


# --- matching ---------------------------------------------------------------------


def _half_width(tok: str) -> float:
    """Half of the last printed digit: the window a rounded value must fall in."""
    mant, _, exp = tok.lower().partition("e")
    decimals = len(mant.split(".")[1]) if "." in mant else 0
    return 0.5 * 10.0 ** (int(exp or 0) - decimals)


def _sig_figs(tok: str) -> int:
    return len(re.sub(r"[-.]", "", tok.lower().partition("e")[0]).lstrip("0"))


def _close(x: float, target: float, half_width: float) -> bool:
    return abs(x - target) <= half_width * (1 + 1e-9) + 1e-12 * abs(target)


def _same_dim(a: str | None, b: str | None) -> bool:
    return a is None or b is None or a == b


def _match_backed(t: _Token, backing: list[_Value]) -> _Value | None:
    x, hw = float(t.text), _half_width(t.text)
    best = None
    for b in backing:
        if not _same_dim(t.dim, b.dim):
            continue
        if t.is_int:
            # An integer is too coarse to pin down a small non-integer value.
            ok = b.value == x or (not b.is_int and abs(x) >= 10 and _close(x, b.value, hw))
        else:
            ok = _close(x, b.value, hw)
        if ok and (best is None or abs(b.value - x) < abs(best.value - x)):
            best = b
    return best


def _ratio_seq(tok: str, backing: list[_Value]) -> bool:
    ks = [int(k) for k in re.findall(r"\d+", tok)]
    if min(ks) <= 0:
        return False
    values = [b.value for b in backing if b.value > 0]
    for power in (1.0, -0.5):  # v ∝ k, or 1/v² ∝ k
        for first in values:
            wanted = [first * (k / ks[0]) ** power for k in ks[1:]]
            if all(any(abs(v - w) <= 2e-3 * w for v in values) for w in wanted):
                return True
    return False


def _arithmetic(t: _Token, sentence: int, cited: list[_Value]) -> str | None:
    x = float(t.text)
    here = [c for c in cited if c.sentence == sentence]
    if t.is_int:
        if t.kind in MEASUREMENT_KINDS:
            return None
        ints = [c for c in cited if c.is_int]
        for c in ints:
            for k in (2, 3, 4):
                if c.value * k == x and c.value:
                    return f"x{k}"
        for p, q in combinations([c for c in here if c.is_int], 2):
            if p.value + q.value == x:
                return "sum"
            if abs(p.value - q.value) == x:
                return "difference"
        return None
    if _sig_figs(t.text) < _ARITHMETIC_SIG_FIGS:
        return None
    hw, dim = _half_width(t.text), t.dim
    for c in cited:
        if c.value <= 0:
            continue
        if dim == "vol":
            images = [(c.value**3, "cube")] if c.dim in (None, "ang") else []
        else:
            images = [(math.sqrt(c.value), "sqrt")]
            if _same_dim(dim, c.dim):
                images += [(c.value * k, f"x{k}") for k in (2, 3, 4)]
                images += [(c.value / k, f"/{k}") for k in (2, 3, 4)]
                images += [(c.value * math.sqrt(r), f"x√{r}") for r in (2, 3)]
                images += [(c.value / math.sqrt(r), f"/√{r}") for r in (2, 3)]
        for value, name in images:
            if _close(x, value, hw):
                return name
    if dim == "vol":
        return None
    for p, q in combinations([c for c in here if c.value > 0], 2):
        if _same_dim(dim, p.dim) and _same_dim(dim, q.dim) and _same_dim(p.dim, q.dim):
            if _close(x, p.value + q.value, hw):
                return "sum"
            if _close(x, abs(p.value - q.value), hw):
                return "difference"
        ratios = (p.value / q.value, q.value / p.value)
        if t.unit is None and any(_close(x, r, hw) for r in ratios):
            return "ratio"
    return None


def classify(
    text: str,
    traceable_values: Iterable[Any] = (),
    fields: Mapping[str, Any] | None = None,
    constants: Sequence[float] = (CU_KA1,),
) -> list[Claim]:
    """Classify every numeric token of `text`.

    `traceable_values` are the solver outputs as a flat list. `fields`, when given,
    replaces it: flattened solver output keyed by field name ("index.candidates.0.a"),
    which also tells the matcher each value's unit.
    """
    backing = _backing(traceable_values, fields)
    tokens = _tokens(text)
    sentence = _sentence_of(text)
    _annotate(tokens, text, sentence)

    cited: dict[tuple[float, int], _Value] = {}
    for t in tokens:
        if t.form == "notation":
            t.cls = "constant"
        elif t.form == "number":
            hw = _half_width(t.text)
            decimals = -round(math.log10(2 * hw))
            near_cue = _WAVELENGTH_CUE.search(text, max(0, t.start - _CUE_REACH), t.start)
            if (
                t.unit != "deg"
                and (decimals >= 3 or (decimals == 2 and near_cue))
                and any(_close(float(t.text), c, hw) for c in constants)
            ):
                t.cls, t.rule = "constant", "wavelength"
                continue
            b = _match_backed(t, backing)
            if b is not None:
                t.cls = "backed"
                t.rule = "exact" if b.value == float(t.text) else "rounded"
                s = sentence[t.start]
                cited[(b.value, s)] = _Value(b.value, b.is_int, b.dim, s)
    if backing:
        operands = list(cited.values())
        hkl_sentences = {sentence[m.start()] for m in _HKL_CUE.finditer(text)}
        for t in tokens:
            if t.form == "miller":
                t.cls = "derived"
            elif t.form == "ratio" and _ratio_seq(t.text, backing):
                t.cls = "derived"
            elif t.form == "number" and t.cls == "unsupported":
                s = sentence[t.start]
                if (
                    t.is_int
                    and 0 < int(t.text) <= 100
                    and t.kind not in MEASUREMENT_KINDS
                    and s in hkl_sentences
                ):
                    t.cls, t.rule = "derived", "hkl_sum"
                elif rule := _arithmetic(t, s, operands):
                    t.cls, t.rule = "derived", rule
        lengths = {
            len(run)
            for form in ("number", "miller")
            for run in _lists(tokens, text, form)
            if len(run) >= 2 and all(t.cls in ("backed", "derived") for t in run)
        }
        for t in tokens:
            if t.form == "number" and t.cls == "unsupported" and t.kind == "count":
                if int(t.text) in lengths:
                    t.cls, t.rule = "derived", "count"

    def context(t: _Token) -> str:
        return " ".join(text[max(0, t.start - 20) : t.end + 20].split())

    return [Claim(t.text, t.cls, t.rule or t.cls, t.kind, context(t)) for t in tokens]


# --- benchmark rows ---------------------------------------------------------------


def claim_counts(claims: list[Claim]) -> dict:
    """Per-report fields for a benchmark row."""
    unsupported = [c for c in claims if c.cls == "unsupported"]
    out: dict = {"numeric_claims": len(claims)}
    out |= {f"claims_{k}": sum(c.cls == k for c in claims) for k in CLASSES}
    out["unsupported_measurements"] = sum(c.measurement for c in unsupported)
    out["unsupported_tokens"] = [
        {"token": c.token, "kind": c.kind, "context": c.context} for c in unsupported
    ]
    return out


def aggregate(rows: list[dict]) -> dict:
    """Totals and rates over benchmark rows carrying `claim_counts` fields."""
    rows = [r for r in rows if "numeric_claims" in r]
    total = sum(r["numeric_claims"] for r in rows)
    out: dict = {"numeric_claims": total}
    for k in CLASSES:
        n = sum(r[f"claims_{k}"] for r in rows)
        out[f"claims_{k}"] = n
        out[f"claims_{k}_rate"] = n / total if total else 0.0
    n = sum(r["unsupported_measurements"] for r in rows)
    out["unsupported_measurements"] = n
    out["unsupported_measurement_rate"] = n / total if total else 0.0
    out["reports_with_unsupported_measurement"] = (
        sum(r["unsupported_measurements"] > 0 for r in rows) / len(rows) if rows else 0.0
    )
    return out


def chance_match_rate(
    backing_values: Iterable[Any],
    report: str,
    template: str,
    lo: float,
    hi: float,
    decimals: int,
    n: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """How often a number unrelated to the solver output is not `unsupported`.

    Appends `template` (with `{}` for the number) to `report`, fills in `n` uniform
    random values from [lo, hi) printed with `decimals` digits, and returns the
    fraction that came out in each class.
    """
    import random

    rng = random.Random(seed)
    values = list(backing_values)
    hits = dict.fromkeys(CLASSES, 0)
    for _ in range(n):
        fake = f"{rng.uniform(lo, hi):.{decimals}f}"
        hits[classify(report + " " + template.format(fake), values)[-1].cls] += 1
    return {k: v / n for k, v in hits.items()}


# --- the original single count, kept so old result keys stay comparable -----------

_NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def _prose(text: str) -> str:
    """Drop digits that are notation, not quantities: 2θ, Kα1, Miller indices."""
    text = re.sub(r"\b2\s*(?:θ|-?theta)", "", text, flags=re.IGNORECASE)
    text = re.sub(r"K\s*(?:α|alpha)\s*[12]", "", text, flags=re.IGNORECASE)
    return re.sub(r"[(\[{]\s*\d(?:\s*\d){2}\s*[)\]}]", "", text)


def numbers_in_text(text: str) -> int:
    return len(_NUM.findall(_prose(text)))


def untraceable_numbers(answer: Any) -> int:
    """Legacy metric: numbers that match no solver output at the printed precision.

    Lumps derived values, constants the solver happened not to return and real
    hallucinations together. Prefer `classify`.
    """
    backed = []
    for v in answer.traceable_values:
        try:
            backed.append(float(v))
        except ValueError:
            backed.extend(float(t) for t in _NUM.findall(v))
    count = 0
    for tok in _NUM.findall(_prose(answer.text)):
        decimals = len(tok.split(".")[1]) if "." in tok and "e" not in tok.lower() else 0
        x = float(tok)
        if not any(
            abs(x - b) <= 0.5 * 10.0**-decimals + 1e-12 or f"{b:.3g}" == tok for b in backed
        ):
            count += 1
    return count
