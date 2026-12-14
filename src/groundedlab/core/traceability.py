"""Where does each number in a report come from?

Every numeric token in the report prose gets exactly one class:

  backed       equals a solver output at the precision it was printed with
               (rounding to fewer digits is fine; truncation is not).
  derived      follows from solver outputs by one step of the closed operation
               set below. Nothing outside that set counts.
  constant     given by the task or pure notation: a constant the domain names,
               a value the task states for this one case, exponents, roots, list
               ordinals, and digits the domain declares to be part of a symbol.
  unsupported  everything else. This is the hallucination candidate.

With no solver output at all (the bare system) nothing can be backed or derived.

Operation set for `derived`:

  ratio_seq   k1:k2:...:kn (n >= 3) when solver values exist with v_i ∝ k_i^p to
              0.2 %, for a power p the domain allows (p = 1 unless it says otherwise).
  arithmetic  on solver values the report itself cites (the operands of its
              backed tokens), result rounding to the token:
                one operand, cited anywhere: ×2 ×3 ×4, ÷2 ÷3 ÷4, ×√2 ×√3, ÷√2
                  ÷√3, √b, and b^n for a token whose unit the domain declares
                  to be the n-th power of another;
                two operands cited in the token's sentence: sum, difference,
                  ratio.
              A decimal token needs four significant figures (at three, too
              many unrelated values pass). An integer token needs integer
              operands, an exact result, only ×k, sum or difference, and no unit.
  count       an integer followed by a count noun that equals the length of a
              list in the text whose members are all backed or derived.
  (domain)    bracketed labels and integers in a cued sentence, as declared in
              `ClaimRules.labels` and `ClaimRules.integer_contexts`.

Min, max and range ends of solver values are solver values, so they are `backed`.

False-match risk. A token printed with d decimals matches any solver value within
0.5·10^-d, so low-precision tokens match by chance; `chance_match_rate` measures
it. A bare integer or a one-decimal value being `backed` is weak evidence, and an
`unsupported` count is a lower bound for such tokens. To limit this, an integer
matches a non-integer solver value only when it is >= 10, and integers below 10
only match solver integers. Units narrow it further when the caller passes `fields`
(flattened solver output keyed by field name): a token in one unit then cannot
match a value of another dimension.

Not seen at all: spelled-out numbers ("five items", "twice") and numbers glued to
letters ("10x").
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from functools import cached_property
from itertools import combinations
from numbers import Integral, Real
from typing import Any, Iterable, Mapping, Sequence

CLASSES = ("backed", "derived", "constant", "unsupported")
# Roles the core knows itself; a domain adds its own through `ClaimRules`.
_RESIDUAL_CUE = (
    r"residuals?|\brms\b|standard error|std\.?\s*err\w*|stderr|uncertaint\w+|±|\+/-|\berrors?\b"
)
_COUNT_CUE = r"observed|missing|matched|unobserved|\bfound\b|total of"
_GENERIC_NOTATION = (
    ("exponent", r"\^\s*\(?-?(\d)"),
    ("root", r"(?i)(?:√|sqrt)\s*\(?\s*(\d)(?![\d.])"),
    ("ordinal", r"(?m)^\s*\(?(\d{1,2})[.)](?=\s)"),
)
_POWER_NAMES = {2: "square", 3: "cube"}


@dataclass(frozen=True)
class Constant:
    """A number the task itself gives, such as an instrument setting."""

    value: float
    rule: str  # name shown in the audit trail
    cue: str  # regex: near these words two decimals are enough to recognise it
    dims: frozenset[str] = frozenset()  # unit dimensions a token may carry and still be it
    # Stated to the model for one case (see `Domain.case_constants`). Recognised at any
    # printed precision, but only with its cue close by, before or after, and only where
    # no solver output backs the token: quoting what was given is neither a measurement
    # nor an invention.
    given: bool = False


@dataclass(frozen=True, eq=False)
class ClaimRules:
    """A domain's vocabulary for classifying numbers.

    `units`, `cues`, `list_units`, constant cues, `integer_contexts` and
    `legacy_notation` are matched case-insensitively and must not contain capturing
    groups; `notation` and `labels` are compiled as written."""

    field_dims: Mapping[str, str] = field(default_factory=dict)  # field leaf -> dimension
    kinds: Mapping[str, str] = field(default_factory=dict)  # measurement role -> dimension
    units: tuple[tuple[str, str], ...] = ()  # (regex, dimension) of a unit after a number
    cues: tuple[tuple[str, str], ...] = ()  # (role, regex) of words that precede a number
    count_nouns: str = "values?"  # regex alternation of nouns that follow a count
    list_units: str = ""  # regex: unit text allowed between two members of a list
    constants: tuple[Constant, ...] = ()
    # (rule, regex): group 1 is a digit that belongs to a symbol, not a quantity.
    notation: tuple[tuple[str, str], ...] = ()
    # (rule, regex, kind): a bracketed label; derived whenever solver output exists.
    labels: tuple[tuple[str, str, str], ...] = ()
    # (rule, cue regex, largest): integers 1..largest in a sentence matching the cue.
    integer_contexts: tuple[tuple[str, str, int], ...] = ()
    ratio_powers: tuple[float, ...] = (1.0,)  # p for which v ∝ k^p makes a sequence
    powers: Mapping[str, tuple[str, int]] = field(default_factory=dict)  # dim -> (base dim, n)
    legacy_notation: tuple[str, ...] = ()  # regexes dropped before the legacy count

    @cached_property
    def measurement_kinds(self) -> frozenset[str]:
        return frozenset(self.kinds) | {"residual"}

    @cached_property
    def kind_dims(self) -> dict[str, str]:
        return {**self.kinds, "count": "count"}

    @cached_property
    def unit_kinds(self) -> dict[str, str]:
        return {dim: kind for kind, dim in self.kinds.items()}

    @cached_property
    def unit_rx(self) -> re.Pattern | None:
        alternatives = "|".join(f"({rx})" for rx, _ in self.units)
        return re.compile(rf"\s*(?:{alternatives})", re.I) if alternatives else None

    @cached_property
    def cue_rx(self) -> re.Pattern:
        cues = (("residual", _RESIDUAL_CUE), *self.cues, ("count", _COUNT_CUE))
        return re.compile("|".join(f"(?P<{kind}>{rx})" for kind, rx in cues), re.I)

    @cached_property
    def count_noun_rx(self) -> re.Pattern:
        return re.compile(rf"\s+(?:[a-z-]+\s+){{0,2}}?(?:{self.count_nouns})\b")

    @cached_property
    def list_sep_rx(self) -> re.Pattern:
        # Text allowed between two members of one list: "1.2, 3.4 and 5.6 <unit>", "a ± b".
        unit = f"(?:{self.list_units})?" if self.list_units else ""
        return re.compile(
            rf"\s*{unit}\s*(?:,\s*(?:and|or)?|;|/|–|—|-|±|\+/-|and|or|to)\s*[≈~]?\s*", re.I
        )

    @cached_property
    def notation_rx(self) -> list[tuple[str, re.Pattern]]:
        return [(rule, re.compile(rx)) for rule, rx in (*self.notation, *_GENERIC_NOTATION)]

    @cached_property
    def label_rx(self) -> list[tuple[str, re.Pattern, str]]:
        return [(rule, re.compile(rx), kind) for rule, rx, kind in self.labels]

    @cached_property
    def context_rx(self) -> list[tuple[str, re.Pattern, int]]:
        return [(rule, re.compile(rx, re.I), top) for rule, rx, top in self.integer_contexts]

    @cached_property
    def constant_rx(self) -> list[tuple[Constant, re.Pattern]]:
        return [(c, re.compile(c.cue, re.I)) for c in self.constants]

    @cached_property
    def legacy_rx(self) -> list[re.Pattern]:
        return [re.compile(rx, re.I) for rx in self.legacy_notation]

    def field_dim(self, leaf: str | None) -> str | None:
        return self.field_dims.get(leaf, "count" if leaf == "count" else None)


GENERIC = ClaimRules()


@dataclass(frozen=True)
class Claim:
    token: str
    cls: str  # one of CLASSES
    rule: str  # which rule decided, for audit
    kind: str | None  # residual | count | a role or label kind of the domain
    context: str  # about 40 characters around the token
    measurement: bool = False  # the token carries a unit or a measurement role


# --- what the solvers produced ---------------------------------------------------

@dataclass(frozen=True)
class _Value:
    value: float
    is_int: bool
    dim: str | None
    sentence: int = -1


def _backing(
    values: Iterable[Any], fields: Mapping[str, Any] | None, rules: ClaimRules
) -> list[_Value]:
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
            # A solver-written string (e.g. a status reason): its numbers are backed.
            out.extend(_Value(float(t), t.lstrip("-").isdigit(), None) for t in _NUM.findall(s))

    if fields is not None:
        for key, v in fields.items():
            names = [p for p in key.split(".") if not p.isdigit()]
            add(v, rules.field_dim(names[-1] if names else None))
    else:
        for v in values:
            add(v, None)
    return [b for b in out if math.isfinite(b.value)]


# --- finding tokens ---------------------------------------------------------------

_NUMBER = re.compile(
    r"(?<![\w.])(?:(?<![°º)\]])-)?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?![A-Za-z_\d])"
)
_RATIO = re.compile(r"(?<![\w.:])\d+(?:\s*:\s*\d+){2,}(?![\w:]|\.\d)")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])|\n+")
_CUE_REACH = 30
_ARITHMETIC_SIG_FIGS = 4


@dataclass
class _Token:
    start: int
    end: int
    text: str
    form: str  # number | ratio | notation | the rule name of a domain label
    rules: ClaimRules
    rule: str = ""
    label_kind: str | None = None
    unit: str | None = None  # a dimension
    cue: str | None = None
    count_noun: bool = False
    cls: str = "unsupported"

    @property
    def is_int(self) -> bool:
        return self.text.lstrip("-").isdigit()

    @property
    def kind(self) -> str | None:
        if self.form != "number":
            return self.label_kind
        if self.cue == "residual":
            return "residual"
        if self.unit:
            return self.rules.unit_kinds.get(self.unit)
        if self.is_int and self.count_noun:
            return "count"
        return self.cue

    @property
    def measurement(self) -> bool:
        return self.kind in self.rules.measurement_kinds

    @property
    def dim(self) -> str | None:
        return self.unit or self.rules.kind_dims.get(self.kind or "")


def _tokens(text: str, rules: ClaimRules) -> list[_Token]:
    found: list[_Token] = []
    masked = text

    def take(start: int, end: int, form: str, rule: str, kind: str | None = None) -> None:
        nonlocal masked
        found.append(_Token(start, end, text[start:end], form, rules, rule, kind))
        masked = masked[:start] + " " * (end - start) + masked[end:]

    for rule, rx in rules.notation_rx:
        for m in list(rx.finditer(masked)):
            take(m.start(1), m.end(1), "notation", rule)
    for rule, rx, kind in rules.label_rx:
        for m in list(rx.finditer(masked)):
            take(m.start(), m.end(), rule, rule, kind)
    for m in list(_RATIO.finditer(masked)):
        take(m.start(), m.end(), "ratio", "ratio_seq")
    for m in _NUMBER.finditer(masked):
        found.append(_Token(m.start(), m.end(), m.group(), "number", rules))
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
        if runs and t.rules.list_sep_rx.fullmatch(text, runs[-1][-1].end, t.start):
            runs[-1].append(t)
        else:
            runs.append([t])
    return runs


def _annotate(tokens: list[_Token], text: str, sentence: list[int], rules: ClaimRules) -> None:
    """Attach unit, role cue and count noun to number tokens, sharing them along a list."""
    for t in tokens:
        if t.form != "number":
            continue
        m = rules.unit_rx.match(text, t.end) if rules.unit_rx else None
        if m:
            t.unit = rules.units[m.lastindex - 1][1]
        t.count_noun = rules.count_noun_rx.match(text, t.end) is not None
        lo = max(0, t.start - _CUE_REACH)
        while sentence[lo] != sentence[t.start]:
            lo += 1
        cues = list(rules.cue_rx.finditer(text, lo, t.start))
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


def _ratio_seq(tok: str, backing: list[_Value], powers: Sequence[float]) -> bool:
    ks = [int(k) for k in re.findall(r"\d+", tok)]
    if min(ks) <= 0:
        return False
    values = [b.value for b in backing if b.value > 0]
    for power in powers:  # v ∝ k^power
        for first in values:
            wanted = [first * (k / ks[0]) ** power for k in ks[1:]]
            if all(any(abs(v - w) <= 2e-3 * w for v in values) for w in wanted):
                return True
    return False


def _arithmetic(t: _Token, sentence: int, cited: list[_Value]) -> str | None:
    x = float(t.text)
    here = [c for c in cited if c.sentence == sentence]
    if t.is_int:
        if t.measurement:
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
    power = t.rules.powers.get(dim or "")
    for c in cited:
        if c.value <= 0:
            continue
        if power:
            base, n = power
            name = _POWER_NAMES.get(n, f"^{n}")
            images = [(c.value**n, name)] if c.dim in (None, base) else []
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
    if power:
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
    rules: ClaimRules = GENERIC,
) -> list[Claim]:
    """Classify every numeric token of `text`.

    `traceable_values` are the solver outputs as a flat list. `fields`, when given,
    replaces it: flattened solver output keyed by field name ("step.items.0.size"),
    which also tells the matcher each value's unit. `rules` is the domain's
    vocabulary; without it only the generic rules apply.
    """
    backing = _backing(traceable_values, fields, rules)
    tokens = _tokens(text, rules)
    sentence = _sentence_of(text)
    _annotate(tokens, text, sentence, rules)
    labels = {rule for rule, _, _ in rules.labels}

    cited: dict[tuple[float, int], _Value] = {}
    for t in tokens:
        if t.form == "notation":
            t.cls = "constant"
        elif t.form == "number":
            hw = _half_width(t.text)
            decimals = -round(math.log10(2 * hw))
            constant = next(
                (
                    c.rule
                    for c, cue in rules.constant_rx
                    if not c.given
                    and (t.unit is None or t.unit in c.dims)
                    and _close(float(t.text), c.value, hw)
                    and (
                        decimals >= 3
                        or (decimals == 2 and cue.search(text, max(0, t.start - _CUE_REACH), t.start))
                    )
                ),
                None,
            )
            if constant:
                t.cls, t.rule = "constant", constant
                continue
            b = _match_backed(t, backing)
            if b is not None:
                t.cls = "backed"
                t.rule = "exact" if b.value == float(t.text) else "rounded"
                s = sentence[t.start]
                cited[(b.value, s)] = _Value(b.value, b.is_int, b.dim, s)
                continue
            given = next(
                (
                    c.rule
                    for c, cue in rules.constant_rx
                    if c.given
                    and (t.unit is None or t.unit in c.dims)
                    and _close(float(t.text), c.value, hw)
                    and cue.search(text, max(0, t.start - _CUE_REACH), t.end + _CUE_REACH)
                ),
                None,
            )
            if given:
                t.cls, t.rule = "constant", given
    if backing:
        operands = list(cited.values())
        contexts = [
            (rule, {sentence[m.start()] for m in rx.finditer(text)}, top)
            for rule, rx, top in rules.context_rx
        ]
        for t in tokens:
            if t.form in labels:
                t.cls = "derived"
            elif t.form == "ratio" and _ratio_seq(t.text, backing, rules.ratio_powers):
                t.cls = "derived"
            elif t.form == "number" and t.cls == "unsupported":
                s = sentence[t.start]
                context = next(
                    (
                        rule
                        for rule, sentences, top in contexts
                        if t.is_int and 0 < int(t.text) <= top and not t.measurement and s in sentences
                    ),
                    None,
                )
                if context:
                    t.cls, t.rule = "derived", context
                elif rule := _arithmetic(t, s, operands):
                    t.cls, t.rule = "derived", rule
        lengths = {
            len(run)
            for form in ("number", *labels)
            for run in _lists(tokens, text, form)
            if len(run) >= 2 and all(t.cls in ("backed", "derived") for t in run)
        }
        for t in tokens:
            if t.form == "number" and t.cls == "unsupported" and t.kind == "count":
                if int(t.text) in lengths:
                    t.cls, t.rule = "derived", "count"

    def context(t: _Token) -> str:
        return " ".join(text[max(0, t.start - 20) : t.end + 20].split())

    return [
        Claim(t.text, t.cls, t.rule or t.cls, t.kind, context(t), t.measurement) for t in tokens
    ]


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
    rules: ClaimRules = GENERIC,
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
        hits[classify(report + " " + template.format(fake), values, rules=rules)[-1].cls] += 1
    return {k: v / n for k, v in hits.items()}


# --- the original single count, kept so old result keys stay comparable -----------

_NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def _prose(text: str, rules: ClaimRules) -> str:
    """Drop digits the domain declares to be notation, not quantities."""
    for rx in rules.legacy_rx:
        text = rx.sub("", text)
    return text


def numbers_in_text(text: str, rules: ClaimRules = GENERIC) -> int:
    return len(_NUM.findall(_prose(text, rules)))


def untraceable_numbers(answer: Any, rules: ClaimRules = GENERIC) -> int:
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
    for tok in _NUM.findall(_prose(answer.text, rules)):
        decimals = len(tok.split(".")[1]) if "." in tok and "e" not in tok.lower() else 0
        x = float(tok)
        if not any(
            abs(x - b) <= 0.5 * 10.0**-decimals + 1e-12 or f"{b:.3g}" == tok for b in backed
        ):
            count += 1
    return count
