# groundedlab

Solver-grounded reporting for scientific instruments: powder XRD patterns and SEM
particle sizing so far. A language or
vision-language model may choose which analysis to run and how to describe the
outcome, but it never writes a number: every quantity in a report is produced
by a deterministic solver and carries a record of the call that produced it.

Status: early scaffold. Cubic cells only. Benchmarks run on synthetic data; a small
set of real patterns is available for checking (see `data/README.md`).

## The contract

A planner produces exactly two things:

1. a **plan**: an ordered list of tool calls with JSON arguments;
2. a **narrative template**: prose with `{{step.field}}` placeholders.

The executor runs the plan against the raw pattern. The renderer fills
placeholders from solver output and rejects any template that contains a digit
or a spelled-out quantity outside a placeholder. See `src/groundedlab/core/contract.py`.

Two further rules follow from where these systems actually fail:

- **Perception is deterministic too.** Peak finding runs on the raw
  `(2θ, intensity)` arrays, not on a model reading a plot image.
- **A low residual is not proof.** The indexer returns ranked candidates and
  flags `ambiguous` or `abstain` rather than forcing one answer. The first six
  lines of a bcc cell, for example, index equally well as simple cubic with
  `a/√2`.

## What the contract guarantees

Guaranteed, by construction and tested in `tests/xrd/test_contract_adversarial.py`:

- **Every digit in a report was printed by the renderer from a recorded solver
  call.** Planner prose is NFKC-normalised and restricted to a small alphabet
  with no digits, no numerals of any script, no invisible characters, no markup
  and no operators. The digits of a report are the fields in
  `Report.used_fields`: solver outputs, plus any solver argument the planner
  changed, which is validated and recorded with the call.
- **Values are not transformed.** A placeholder may only ask for a precision
  (`.Nf`, `.Ng`). A float is always shown to at least three significant figures
  and never in e-notation; nothing can pad, sign, scale, slice or join values.
  `.Ng` drops trailing zeros, but never so far that a float reads as a bare integer
  of fewer than three digits, so a rounded measurement is not mistaken for a count.
- **Units come from the renderer.** Lengths get Å and angles get °, taken from
  the field, not from the prose.
- **Text in square brackets is written by the renderer.** It always states the
  solver status of every step that decides the report's status (for XRD, every
  indexing step) or that none was run, the status of any supporting step that is
  not a committed one, and every solver setting moved off its default.
- **Plans are bounded.** Arguments are typed, finite and inside fixed ranges
  (`Tool.bounds`, set per instrument: `src/groundedlab/xrd/domain.py`); plans have at most
  eight steps.
- `Report.provenance` lists every value shown with its field path, full
  precision value, unit and the solver call that produced it.

Not guaranteed:

- **That the prose describes a value correctly.** A planner can present the
  second candidate as the best one, or a residual as a lattice parameter.
- **That the prose is free of unsupported claims** made in words.
- **That no quantity is spelled in words.** English number words, Roman
  numerals and digit-like letter tricks are filtered, but this is a filter, not
  a proof.
- **That the solvers are right.** The contract proves where a number came from,
  not that it is correct. On real patterns the current solvers are usually wrong
  (see "Not done yet").

Related work and how this project is positioned against it: `docs/prior-art.md`.

## Layout

The package is an instrument-agnostic core plus one subpackage per instrument.
`core/` imports nothing from an instrument and contains no diffraction vocabulary
(`tests/core/test_core_is_generic.py`).

| Path | Purpose |
|---|---|
| `src/groundedlab/core/domain.py` | The `Domain` interface an instrument implements, and the registry |
| `src/groundedlab/core/contract.py` | Plan execution, template check, rendering |
| `src/groundedlab/core/records.py` | `StepRecord`, `Answer`, `Case`, JSON conversion |
| `src/groundedlab/core/traceability.py` | Classifies each number in a report by provenance |
| `src/groundedlab/core/vlm.py` | Claude-backed systems: bare, free-form tools, contract |
| `src/groundedlab/core/bench.py` | Benchmark runner, summaries, CLI |
| `src/groundedlab/xrd/domain.py` | The XRD domain: tools, bounds, units, free-form tools, answer schema |
| `src/groundedlab/xrd/prompts.py` | XRD sentences of the prompts, narration field menu |
| `src/groundedlab/xrd/claims.py` | XRD rules for the traceability classifier |
| `src/groundedlab/xrd/bench.py` | XRD benchmark cases and scorer |
| `src/groundedlab/xrd/planners.py` | Rule-based reference planner |
| `src/groundedlab/xrd/types.py` | Typed solver inputs and outputs |
| `src/groundedlab/xrd/solvers/peaks.py` | Baseline, noise estimate, peak finding |
| `src/groundedlab/xrd/solvers/bragg.py` | Bragg's law, cubic indexing with ambiguity |
| `src/groundedlab/xrd/structures.py` | Cubic structure prototypes, form factors, kinematic intensities |
| `src/groundedlab/xrd/synth.py` | Synthetic cubic patterns in difficulty tiers, with ground truth |
| `src/groundedlab/xrd/io.py` | Loaders: xy, wide CSV, RRUFF, CIF cells |
| `src/groundedlab/xrd/datasets.py` | Real measured patterns with reference cells |
| `data/manifest.json`, `scripts/` | Real-data manifest, fetch and evaluation scripts |
| `src/groundedlab/sem/domain.py` | The SEM particle-sizing domain: tools, bounds, units, image, free-form tools, answer schema |
| `src/groundedlab/sem/tools.py` | The solvers as the contract sees them: scalar outputs only |
| `src/groundedlab/sem/prompts.py`, `claims.py`, `bench.py`, `planners.py` | SEM prompt sentences and field menu, traceability rules, benchmark and scorer, rule-based planner |
| `src/groundedlab/sem/solvers/` | Scale-bar check, particle segmentation, size distribution with stability checks |
| `src/groundedlab/sem/synth.py` | Synthetic micrographs in difficulty tiers, with ground truth |
| `src/groundedlab/sem/io.py` | Loader for TIFF/PNG micrographs; pixel size is passed in, nothing is read off the picture |
| `scripts/sweep_sem.py` | SEM solver sweep over the tiers and over nuisance outside them (`--stress`) |

## Run

```bash
pip install -e ".[dev]"
pytest
groundedlab-bench --domain xrd -n 150 --out results/synth.json   # offline, no model
groundedlab-bench --domain xrd -n 150 --by-tier                  # one column per difficulty tier
groundedlab-bench --domain xrd -n 60 --tiers ka2,two_phase       # only some tiers
pip install -e ".[dev,sem]"                                      # SEM needs scikit-image and Pillow
groundedlab-bench --domain sem -n 100 --by-tier                  # SEM particle sizing, rule-based baseline
```

## Synthetic tiers

Line heights are kinematic intensities (Cromer-Mann form factors, structure
factor, multiplicity, Lorentz-polarisation) of real prototypes: Cu, Al, NaCl,
KCl, Si, CaF2, Fe, W, CsCl, CsI, SrTiO3. Each case scales a prototype to a
random cell edge, so a pattern cannot be recognised from memory.

| Tier | Defining property |
|---|---|
| `clean` | narrow lines, none marginal against the noise |
| `weak` | some lines only 2-5 noise sigma high |
| `overlap` | broad lines in a large cell; the closest pair partly merges |
| `ka2` | every line is a Kα1/Kα2 doublet; truth stays the Kα1 position |
| `background` | steep decaying background plus an amorphous hump |
| `two_phase` | a second cubic phase at 10-30 % |

`truth.lattice` and `truth.a` describe the primary phase; `truth.line_positions`
lists the lines of all phases that stand at least two sigma above the noise;
`truth.phases` holds every phase with all its lines and heights. KCl-type and
CsI-type cases are scored against the true cell even though their superlattice
lines are buried, so a P or I sub-cell answer counts as wrong there.

## SEM particle sizing

The second instrument: the number of particles lying wholly inside the field of view of
a scanning electron micrograph, and the median, d10 and d90 of their equivalent circular
diameter in nm. The pixel size and the nominal scale-bar length come from metadata. The
solvers measure the drawn bar in pixels and abstain when it disagrees with the metadata,
segment bright particles with a threshold that follows uneven illumination, split
touching particles, and report statistics over whole particles only. A result is
`measured` only if the calibration is consistent, at least 30 whole particles were used,
the median and count are stable under a threshold change, and few particles are cut by
the frame, split out of groups, concave, oddly shaped or near the resolution limit;
otherwise it is `ambiguous` with the reason, or `abstain` with no sizes.

Synthetic only: every number below is from generated images. No real micrograph has been
run, and the generator lacks stacked particles, sintered necks, hollow or core-shell
contrast, structured substrates and vendor-specific annotation strips.

| Tier | Defining property |
|---|---|
| `clean` | separated round particles, good dose and contrast |
| `noisy` | low dose: shot noise comparable to the contrast |
| `touching` | particles in contact or overlapping |
| `uneven` | gain gradient plus a charging patch; no global threshold works |
| `low_contrast` | particles barely brighter than the substrate texture |
| `polydisperse` | broad or bimodal sizes, down to a few pixels across |
| `edge_heavy` | particles large against the frame, many cut by it |
| `nonspherical` | ellipses and faceted polygons |
| `sparse` | a handful of particles |
| `miscalibrated` | metadata pixel size disagrees with the drawn scale bar |

A case is correct when the median is within 5 % and the count within 10 % of the truth
for the whole particles; in `miscalibrated` any size given is wrong. Rule-based baseline
(`groundedlab-bench --domain sem -n 100 --by-tier`, ten cases per tier):

| tier | correct | confidently wrong | ambiguous | abstain | wrong answers given | unsupported claims |
|---|---|---|---|---|---|---|
| `clean` | 1.00 | 0.00 | 0.10 | 0.00 | 0.00 | 0 |
| `noisy` | 1.00 | 0.00 | 0.10 | 0.00 | 0.00 | 0 |
| `touching` | 1.00 | 0.00 | 1.00 | 0.00 | 0.00 | 0 |
| `uneven` | 1.00 | 0.00 | 0.10 | 0.00 | 0.00 | 0 |
| `low_contrast` | 0.60 | 0.00 | 0.60 | 0.40 | 0.00 | 0 |
| `polydisperse` | 0.30 | 0.00 | 0.80 | 0.20 | 0.50 | 0 |
| `edge_heavy` | 1.00 | 0.00 | 1.00 | 0.00 | 0.00 | 0 |
| `nonspherical` | 1.00 | 0.00 | 0.20 | 0.00 | 0.00 | 0 |
| `sparse` | 0.40 | 0.00 | 0.40 | 0.60 | 0.00 | 0 |
| `miscalibrated` | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 | 0 |
| all | 0.73 | 0.00 | 0.43 | 0.22 | 0.05 | 0 |

The wrong answers are all `ambiguous`, in `polydisperse`, where the fine fraction is
lost; the report says so through the solver's reason.

`python scripts/sweep_sem.py -n 100` gives the solver-only picture with more cases per
tier, and `--stress` runs conditions outside the tiers (inverted contrast, defocus,
saturation, fibres, burned-in labels, JPEG, resized images, small miscalibration).

How the domain uses the optional hooks of the core. A segmentation holds hundreds of
particle records, so `segment_particles` returns scalar diagnostics plus the particle
set in a field marked `cite: False`; `size_distribution` receives it by reference and no
per-particle value can be cited. The two metadata values of a case are given to every
system as text through `case_text` (the image is the micrograph with its strip and
nothing else) and declared through `case_constants`, so a report that quotes them is
not charged with an unsupported number. Only `size_distribution` decides the report's
status; the calibration check and the segmentation are supporting steps, whose status
is printed only when it is not `measured`.

## Model comparison

`src/groundedlab/core/vlm.py` runs the same Claude model three ways on the same
task, each given the same rendered plot of the pattern:

| System | What the model does |
|---|---|
| `bare` | Reads the plot image and writes the answer itself |
| `tools` | Calls the solvers freely, then writes its own answer |
| `contract` | Emits a plan and a template only; the contract renders every number |

```bash
pip install -e ".[vlm]"
ant auth login   # or set ANTHROPIC_API_KEY
groundedlab-bench --domain xrd -n 30 --systems grounded,bare,tools,contract --out results/compare.json
```

These three systems call the Claude API and are billed per case. Refusal
fallbacks are deliberately off so that one model answers every case; a refused
or truncated case is recorded as an error.

## Benchmark metrics

- peak recall, precision and position error against true line positions
  (`peak_recall` at 0.05°, `peak_recall_loose` at 0.5°)
- top-1 and top-k correctness of lattice type and lattice parameter
- **confident-wrong rate**: committed to a single answer that is wrong
- ambiguous and abstain rates
- **numeric claims by class**: every number in the report text is `backed` (a solver
  output at its printed precision), `derived` (one step from solver outputs by a fixed
  operation set: Miller labels, h²+k²+l² integers, ratio sequences, counts of listed
  items, and bounded arithmetic on cited values), `constant` (the wavelength, notation
  such as 2θ and Kα1) or `unsupported`. See `src/groundedlab/core/traceability.py` for
  the generic rules, and `src/groundedlab/xrd/claims.py` for the XRD rules and the
  chance-match risk of low-precision numbers.
- **unsupported measurements**: unsupported numbers that carry a unit or role (an angle,
  a length in Å, an intensity, a residual). This is the number to quote. Each row lists
  its unsupported tokens with context in `unsupported_tokens` for manual audit.
- `untraceable_numbers` is the older single count (anything not matching a solver output),
  kept for comparison with earlier results.

## Adding an instrument

An instrument is one `Domain` object (`src/groundedlab/core/domain.py`), built in
`src/groundedlab/<name>/domain.py` and passed to `register`; `get_domain("<name>")` and
`groundedlab-bench --domain <name>` import that module on first use. Nothing in `core/`
changes. `tests/core/toy_domain.py` is a complete example in about 250 lines (a
thermometer log), and `tests/core/test_toy_domain.py` runs it through every part of the
core. A domain provides:

- **Solvers** that return frozen dataclasses. An output with `status` and `reason`
  fields gets the bracketed status line. A field declared with
  `field(metadata={"cite": False})` is working data: a later step that refers to the
  output receives it, but it is never flattened into citable fields, offered for
  narration, printed in a report or its provenance, or sent to a model.
- **`tools`**: one `Tool` per solver the planner may call: name, function, one-line
  description, `bounds` for every numeric argument (type, low, high), `refs` for
  arguments that point to an earlier step (with the output type required), whether it
  runs on the sample (`on_sample`) and what it `returns`. Defaults are read from the
  function signature. `decides_status` (default true) says whether the tool's status is
  the report's. Set it to false on a check or a preparation step: the report's status
  is then that of the last deciding step (`Report.status`, `"none"` if there was none),
  and the supporting step's status is printed, as a separate bracketed line, only when
  it is not one of `committed`.
- **`units`**: field leaf name to the suffix the renderer appends (`" K"`, `" nm"`,
  `" %"`). **`prose_symbols`**: any non-ASCII letters the prose may use.
- **`statuses`**, **`committed`** (the statuses that claim a definite answer, used for
  the confident-wrong rate) and **`no_status`** (the status line when no such step ran).
- **`summary(sample)`**: non-numeric context for the planner, without the sample's name.
  **`render_image(sample)`**: PNG bytes for the model.
- **`case_text(sample)`** (optional): what the task gives for this one sample as text,
  such as a setting from the file header. It follows the task of the `bare` and `tools`
  systems and the plan prompt of the `contract` system; the narration prompt never
  shows it, and a template may hold no digit, so the planner cannot pass it on.
  **`case_constants(sample)`** (optional): the same values as `Constant(..., given=True)`
  for the claim classifier. A given value is classed `constant` at any precision, but
  only next to its cue and only where no solver output backs the token.
- **`prompts`**: a `Prompts` with the task statement, the domain sentences of the plan
  and narration prompts, and per-status narration guidance. **`field_menu`**: which
  fields to offer for narration, with meaning and format. **`text_fields`**,
  **`integer_fields`**: leaves that are not floats.
- **`free_tools`**, **`answer_schema`**, **`parse_answer`** for the `bare` and `tools`
  systems, and **`report_answer`** to build the same answer type from a contract report.
- **`claims`**: a `ClaimRules` with the vocabulary for classifying numbers: units and
  role cues as they appear in free text, the dimension of each field, count nouns,
  task constants, and any notation, labels or cued integers specific to the field.
- **`benchmark`**: a `Benchmark` with tiers, a case builder, a scorer returning the
  domain's metrics and a correctness flag, the metrics to average, the rule-based
  planner, and optional measured datasets for `--real`.

## Not done yet

- A full comparison run; only a three-pattern smoke test has been run so far
- Real patterns: 15 are loadable (`data/README.md`). The pipeline now abstains on 14
  of them instead of returning a wrong cell, but indexes none correctly, because each
  scan has several impurity, tube-line or background peaks and the indexer tolerates
  at most two leftover peaks (`python scripts/eval_real.py`)
- Mixtures: two-phase patterns mostly abstain; phase identification needs intensities
- Ionic form factors, per-site thermal factors, absorption, non-Gaussian line shapes
- Non-cubic indexing and phase identification against a reference database
- A model run on the harder tiers (only the offline pipeline has been run on them)
- SEM: no real micrograph and no model run; dark-on-bright contrast, coverage above
  about half the field and round debris are not handled (the first two abstain or are
  flagged, the last is counted as particles)
