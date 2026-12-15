# groundedlab in half a page

groundedlab is a sabbatical project and a companion to my book on vision-language AI.
It asks one question: when a vision-language model reports a quantitative result from
a scientific instrument, does it make fewer unsupported and confidently wrong numeric
claims if its numbers are forced through deterministic solvers under a fixed contract,
compared with the same model reading the image itself or using the same solvers as
free-form tools? Under the contract the model may only plan solver calls, with typed
and bounded arguments, and write a prose template that contains no digits; a renderer
fills every number from solver output and always prints the solver's status. The code
is open source and built so that new instruments plug into a common core. Two are
implemented: powder X-ray diffraction (cubic indexing) and SEM particle sizing.

The idea of rendering numbers from data into model-written text is not mine. Symbolic
references (SymGen, 2023), claim-locked reporting (2026) and data-to-paper (2024) predate
it, and several 2026 systems already let language models drive real diffraction
software. The project applies those ideas to instrument images and sets up the
comparison; [prior-art.md](prior-art.md) lists the sources and what each one did.

**Where it stands.** Rule-based baselines, with no model, run on synthetic data for both
instruments. No model comparison has been run yet; an earlier three-pattern smoke run
is void because of an answer leak, since fixed. On real XRD patterns the solvers mostly
abstain, and no real micrograph has been analysed.

**What would make this a result.** Running the three-way comparison (image only, free
tools, contract) with the same model, on real patterns and real micrographs as well as
synthetic ones, and reporting per arm the rate of numbers no solver produced (audited
by hand) and the rate of confidently wrong answers, with confidence intervals and with
the contract's costs: rejected templates, numbers attached to the wrong claim, and
what the model left out. A useful outcome could also be negative: if current models in
the free-tools arm rarely state unsupported numbers, the contract solves a problem they
do not have on these tasks, and that is worth saying.

**What this is not.** It is not a system that cannot be wrong. The contract guarantees
where each number in a report came from, not that the number is correct: a solver can
be wrong, and the prose can mislead in words while every number is traceable. It is
not a state-of-the-art diffraction or microscopy tool; the indexer handles cubic cells
only and the particle segmenter is threshold-based. Under the contract the model's
vision is not used to measure anything, by design; only the image-only arm measures
by eye. And until the comparison has been run it is a harness, not a finding.
