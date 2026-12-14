# Prior-art survey for groundedxrd

Survey date: December 2026. Scope: what already exists around the four things this
project does (a render-only "verification contract", classical perception on raw
data, ranked candidates with ambiguous/abstain statuses, and a bare / tools /
contract benchmark for powder XRD).

## Frank assessment

**The idea is largely prior art. One narrow, measurable piece appears unclaimed.**

**Already established practice**

- *LLM agents that drive real XRD solvers.* During 2026 at least six groups
  published LLM agents for powder diffraction (AutoXRD/XRDBench, Gan
  Jiang/DeltaXRDbench, Verifiable pXRD/pXRD-Bench, Rongzai, AgentBuild,
  Dartsi et al.). Several wrap GSAS-II, FullProf or DICVOL14, work from data
  files rather than plot images, and ship benchmarks. This project's
  cubic-only toy indexer is well behind them on capability.
- *The contract mechanism.* "The model writes prose with references; a renderer
  substitutes the values" is SymGen (2023). "The renderer emits every number,
  the LLM writes connective prose only" is claim-locked reporting (2026), whose
  weaker baseline is close to this project's contract. Fail-closed numeric
  verification is Proof-Carrying Numbers (2025). Plans with evidence
  placeholders are ReWOO (2023). Template NLG that never invents values is
  decades old.
- *Perception on raw data, not on a picture.* The XRD agents whose inputs
  could be checked (AutoXRD, Verifiable pXRD) already do this. MaCBench and CrystalXRD-Bench already show that VLMs misread XRD plots.
- *Ranked candidates and ambiguity.* de Wolff M20, Smith-Snyder FN, and every
  indexing program return ranked cells. Dara makes multiple-hypothesis output
  the headline feature; XRD-AutoAnalyzer reports per-phase confidence.

**What appears unclaimed** (within the limits of this search): a *controlled,
same-model ablation on instrument data* that measures (a) how often a
free-form tool-using model puts numbers in its report that no solver produced,
and (b) whether a render-only contract removes them without losing accuracy
or coverage. CrystalXRD-Bench has no tool or numeric-input arm and lists
modality ablations as future work. AutoXRD and Crucible note unsupported
values but do not isolate or count them.

**Closest work a reviewer would cite against a novelty claim**

1. Hennigen et al., SymGen (arXiv 2311.09188): the placeholder mechanism.
2. Fan et al., claim-locked reporting (arXiv 2608.25336): renderer-owned
   numbers, plus an unsupported-number audit metric.
3. Wu and Sun, AutoXRD (arXiv 2609.00070) and Cao et al., Gan Jiang
   (arXiv 2610.07862): tool-grounded XRD agents with evidence-linked reports.
4. Xu et al., CrystalXRD-Bench (arXiv 2605.29446) and MaCBench: VLMs misread
   XRD plots.

**What the benchmark must show to be worth publishing**

- A non-trivial unsupported-number rate for *current* models in the `tools`
  arm on real patterns, hand-audited into harmful versus benign (derived
  ratios, counts). If the rate is near zero, the contract solves a non-problem.
- The contract's own costs: template rejection rate, wrong-placeholder rate
  (a traceable number bound to the wrong claim), and what the model chose not
  to report. Zero untraceable numbers under the contract is true by
  construction and is not a result.
- That the model adds something: the rule-based planner already in this repo
  is the baseline to beat. If it matches the VLM planner, say so.
- Real solvers (DICVOL, GSAS-II, Dara/BGMN), non-cubic and multi-phase cases,
  real data (opXRD, RRUFF), non-LLM baselines, more than one model vendor, a
  raw-data-as-text arm beside the image arm, and confidence intervals.
- Credit for abstention assigned correctly: it comes from the solver.

**Recommended README wording**

Say: "Every number in a report is rendered from a recorded solver call; the
model cannot place a numeral in the report text. This is an application of
symbolic-reference generation (SymGen) and renderer-owned numbers
(claim-locked reporting) to powder XRD." Say that the contract guarantees
*provenance*, not correctness.

Do not say: "non-hallucinating", "first", "novel contract", or "visual
intelligence" (the design removes the model's vision from the measurement
path). Do not say the model "never writes a number": it writes numeric tool
arguments (`min_snr`, `tol_deg`) that change the results. Note that AgentBuild
already uses "contract" for a different thing in GSAS-II Rietveld work.

**Narrowest useful contribution:** a small render-only reporting layer that
sits on top of existing XRD agents and solvers, plus the ablation above run on
existing public benchmarks rather than a private synthetic cubic set.

---

## How to read the entries

Each entry gives the citation, year, URL, what the work does, and how it
relates to this project. The tag at the end states how it was checked:

- **[A]** primary page opened in this survey (arXiv abstract or HTML, repository, project site).
- **[C]** bibliographic record confirmed through the Crossref API for that DOI;
  the publisher page was not read (older paper, or the publisher refused
  automated access). The description is from the title, the arXiv version
  where one exists, or general knowledge of the field, and is not a reading of
  the full text.
- **[S]** seen only in a search-result snippet. Treat as unverified.

Pages were read through a fetch tool that summarises them, so numbers below
are as that tool reported them. Re-check any figure against the source before
quoting it. Many 2026 items are preprints without peer review. Model names
such as "GPT-5.6" are as given by the cited pages.

## 1. LLM and VLM agents with tools: chemistry, materials, and XRD

### General chemistry and materials agents

- **Bran, Cox, Schilter, Baldassari, White, Schwaller. "ChemCrow: Augmenting large-language models with chemistry tools."** 2023 preprint; Nature Machine Intelligence 6, 525-535 (2024). https://arxiv.org/abs/2304.05376 (journal: https://doi.org/10.1038/s42256-024-00832-8). An LLM agent with 18 expert-designed chemistry tools for synthesis planning and related tasks. Relation: the origin of the "tools arm" pattern; the model still writes the final answer freely. [A; journal record C]
- **Boiko, MacKnight, Kline, Gomes. "Autonomous chemical research with large language models" (Coscientist).** Nature 624, 570-578 (2023). https://doi.org/10.1038/s41586-023-06792-0 (preprint: https://arxiv.org/abs/2304.05332). Multi-LLM agent that plans and runs laboratory experiments. Relation: canonical citation for LLM-driven instrumentation; no output-grounding constraint. [C; preprint A]
- **Chiang, Hsieh, Chou, Riebesell. "LLaMP: Large Language Model Made Powerful for High-fidelity Materials Knowledge Retrieval and Distillation."** arXiv 2024; EMNLP 2025, pp. 25200-25232. https://arxiv.org/abs/2401.17244. Hierarchical ReAct agents that fetch Materials Project data at query time; the abstract calls the approach "nearly hallucination-free" and proposes a self-consistency metric. Relation: the closest materials-domain precedent for a grounding claim; grounding is by retrieval, not by a rendering constraint. Also a caution about the phrase "hallucination-free". [A; venue C]
- **Szymanski et al. "An autonomous laboratory for the accelerated synthesis of inorganic materials" (A-Lab).** Nature 624, 86-91 (2023). https://doi.org/10.1038/s41586-023-06734-w. Closed-loop synthesis with automated XRD interpretation in the loop. Relation: the setting where automated XRD analysis mistakes have real consequences; motivates ambiguity-aware output. [C]
- **Zhang et al. "Towards Agentic Intelligence for Materials Science."** arXiv, January 2026. https://arxiv.org/abs/2602.00169. Survey of LLM agents across the materials pipeline, including characterization. Relation: the survey to cite instead of listing every agent. [A]

### Agents specifically for X-ray and neutron diffraction

- **Wu, Sun. "AutoXRD: Autonomous Large Language Model Agents and Comprehensive Evaluation for Powder X-Ray Diffraction Analysis."** arXiv, August 2026 (v2 November 2026). https://arxiv.org/abs/2609.00070 (project page given in the paper: https://stephen-smj.github.io/AutoXRD/). Staged LLM agent over GSAS-II and FullProf that reads data files, checks fits against crystallographic criteria and writes a report; introduces XRDBench (100 QA tasks, 34 end-to-end workflows; 1,340 runs over ten LLMs; mean score 57.8/100, best 81.1). Its evaluator recomputes fit metrics from output files; reported failures include indexing runs that pass validation with wrong cells and weak "evidence preservation". Relation: the strongest direct overlap. It already does tools-on-raw-data with real solvers and an XRD benchmark; it does not constrain how numbers enter the report, and the LLM writes `final_report.md`. [A, HTML read]
- **Cao, Zhou, Yang, Li, Sun, Song, Gao, Yu, Zhang, Wang. "A self-learning scientific agent for X-ray diffraction" (Gan Jiang).** arXiv, October 2026. https://arxiv.org/abs/2610.07862 (benchmark: https://github.com/DeltaGanjiang/deltaxrdbench, repository not opened). An agent over four in-house engines that revises its own skills after failures; reports single-phase top-1 accuracy without composition of 96.30% (MP500), 81.78% (RRUFF) and 40.83% (opXRD). Produces an "evidence-linked report", ranks candidates, gates acceptance on an inspector verdict, and states that acceptance "indicates profile consistency, not structural uniqueness". Relation: overlaps with ranked candidates, the "low residual is not proof" rule and traceable reports; no render-only constraint on numbers is described. [A, HTML partly read]
- **Chen, Bai, Cheng, Bernales, Aspuru-Guzik. "Verifiable pXRD: Hill-climbing pXRD structure determination with LLM agents."** arXiv, November 2026. https://arxiv.org/abs/2611.17539 (code: https://github.com/sache07/verifiable-pxrd, not opened). Treats structure determination as verifiable search using forward-simulated profiles; pXRD-Bench has 200 simulated single-phase problems; adaptation raises recovery from 27% to 69%; the agent has GSAS-II and DICVOL14; reported residuals are recomputed independently, and the authors note this verifies profile agreement, not the structural interpretation. Relation: "verifiable" here means checkable by simulation, a different sense from this project's provenance; it shares the warning that a low residual is not proof. [A, HTML partly read]
- **Li et al. "Rongzai agent: A Large Language Model-Based Autonomous Assistant for Rietveld Refinement of Neutron Diffraction Data."** arXiv, May 2026. https://arxiv.org/abs/2605.13911. LLM plus knowledge base plus GSAS-II, from task parsing to report generation; lower Rwp than specialists on three of five samples; deployed at a neutron source. Relation: LLM-driven GSAS-II with LLM-written reports; no number-grounding constraint stated. [A]
- **Shin, Bridges, McDonnell, Ferreira da Silva. "Fantastic Scientific Agents and How to Build Them: AgentBuild for Rietveld Refinement."** arXiv, June 2026. https://arxiv.org/abs/2606.12834. Builds a GSAS-II Rietveld agent from a scientist-authored "contract" (rubric, curriculum, knowledge base). Relation: same domain and the same word, with a different meaning; a reader may confuse the two, so define the term or choose another. [A]
- **Dartsi, Walters, Trewartha, Torrisi, Volk, Joyce, Ceder, Jain. "Automating Chemical Reasoning in High-Throughput Phase Identification With a Probabilistic, LLM-Guided Framework."** Advanced Science (2026). https://doi.org/10.1002/advs.76450 (open copy: https://escholarship.org/uc/item/1fc7w8w9, did not render). Per search snippets: probabilistic phase identification whose likelihoods are adjusted by an LLM plausibility estimate, with a trustworthiness score. Relation: an alternative division of labour in which the LLM contributes a prior rather than prose; relevant to the "confidently wrong" metric. [C for the record; content S]
- **Szymanski, Bartel, Zeng, Diallo, Kim, Ceder. "Adaptively driven X-ray diffraction guided by machine learning for autonomous phase identification."** npj Computational Materials 9 (2023). https://doi.org/10.1038/s41524-023-00984-y. Non-LLM: a CNN's confidence steers which angular regions to rescan. Relation: precedent for acting on model uncertainty in XRD rather than forcing an answer. [C; method description S]
- **Liu et al. "Crucible: Evaluating LLM Agents in Executable Chemistry Research Environments."** arXiv, November 2026. https://arxiv.org/abs/2611.34254. 1,078 tasks with 75 MCP tools; includes 40 XRD phase-identification tasks drawn from the Dara dataset; best model scores 0.545 overall; has a section headed "Agents report values that their calculations do not support". Relation: independent evidence that the failure this project targets occurs in the tools setting; it does not test a fix. [A, HTML read; XRD-specific scores not extracted]
- A 2025 hackathon project ("guillemot") reportedly drives TOPAS with an LLM agent. Mentioned in a search summary of https://arxiv.org/abs/2605.03205; the abstract page does not name it. [S, unverified]

## 2. Machine learning for XRD without LLMs

- **Park, Chung, Jung, Sohn, Singh, Pyo, Shin, Sohn. "Classification of crystal structure using a convolutional neural network."** IUCrJ 4, 486-494 (2017). https://doi.org/10.1107/S205225251700714X. Early CNN classification of symmetry from powder patterns. Relation: the baseline a reviewer names first for "why an LLM at all". [C]
- **Oviedo et al. "Fast and interpretable classification of small X-ray diffraction datasets using data augmentation and deep neural networks."** npj Computational Materials 5 (2019). https://doi.org/10.1038/s41524-019-0196-x. Physics-informed augmentation for small experimental sets. Relation: precedent for simulated-to-real transfer, which this project's synthetic-only data will face. [C]
- **Lee, Park, Lee, Singh, Sohn. "A deep-learning technique for phase identification in multiphase inorganic compounds using synthetic XRD powder patterns."** Nature Communications 11 (2020). https://doi.org/10.1038/s41467-019-13749-3. CNN trained on synthetic mixtures for multiphase identification. Relation: non-LLM phase-identification baseline. [C]
- **Szymanski, Bartel, Zeng, Tu, Ceder. "Probabilistic Deep Learning Approach to Automate the Interpretation of Multi-phase Diffraction Spectra."** Chemistry of Materials 33, 4204-4215 (2021). https://doi.org/10.1021/acs.chemmater.1c01071; code https://github.com/njszym/XRD-AutoAnalyzer (MIT). Ensemble CNN that prints a confidence per predicted phase, with a default 40% display cut-off. Relation: confidence-bearing output in XRD predates this project by five years. [C; repository A]
- **Maffettone et al. "Crystallography companion agent for high-throughput materials discovery" (XCA).** Nature Computational Science 1, 290-297 (2021). https://doi.org/10.1038/s43588-021-00059-2. Ensemble classifiers giving probabilistic phase labels. Relation: another uncertainty-aware non-LLM baseline; "agent" predates LLM usage of the word. [C]
- **Chitturi et al. "Automated prediction of lattice parameters from X-ray powder diffraction patterns."** J. Appl. Cryst. 54, 1799-1810 (2021). https://doi.org/10.1107/S1600576721010840. Neural estimates of lattice parameters as a starting point for refinement. Relation: ML alternative to the indexing step this project implements for cubic cells only. [C]
- **Andrejevic et al. "AlphaDiffract: Automated Crystallographic Analysis of Powder X-ray Diffraction Data."** arXiv, March 2026. https://arxiv.org/abs/2603.23367. 1D ConvNeXt trained on over 31 million simulated patterns; 81.7% crystal-system and 66.2% space-group accuracy on RRUFF; predicts all six lattice parameters. Relation: current single-shot baseline for the indexing task on real data. [A]
- **Tong, Jin, Xu, Rao, Jiang, Szymanski. "Scalable machine learning framework for multiphase identification from powder X-ray diffraction" (GALAXI).** arXiv, September 2026. https://arxiv.org/abs/2609.06908. One-versus-all classifiers for 64,594 COD structures followed by Rietveld selection; micro-F1 0.935 on curated experimental patterns. Relation: current non-LLM phase-identification baseline. [A]
- **Generative structure solution.** Lai et al., XtalNet, Advanced Science 12 (2025), https://arxiv.org/abs/2401.03862 (top-10 match 90.2% on hMOF-100) [A]; Guo, Saidi, Terban, Valsecchi, Billinge, Lipson, PXRDnet, Nature Materials 24, 1726-1734 (2025), https://arxiv.org/abs/2406.10796 (correct candidates in about four of five simulated cases) [A; journal C]; Segal, Li, Miller, Gómez-Bombarelli, XRDiff, arXiv June 2026, https://arxiv.org/abs/2606.14003 (peak-based encoding transfers to experimental data better than full-pattern encoding) [A]; Choudhary, DiffractGPT, https://arxiv.org/abs/2508.08349 [A]. Relation: these go further than indexing or phase matching and all return several candidates to be refined, the same "ranked candidates" shape. XRDiff's finding supports deterministic peak extraction as the interface.

## 3. LLM and VLM agents for microscopy, beamlines and spectroscopy

- **Mandal, Soni, Zaki, Smedskjaer, Wondraczek, Wondraczek, Gosvami, Krishnan. "Evaluating large language model agents for automation of atomic force microscopy" (AILA, AFMBench).** Nature Communications 16 (2025). https://arxiv.org/abs/2501.10385 (journal: https://doi.org/10.1038/s41467-025-64105-7). LLM agents that run an AFM, with a benchmark across the experimental workflow; finds prompt sensitivity and agents departing from instructions. Relation: the instrumentation-agent benchmark to cite; it measures task success, not grounding of reported numbers. [A; journal record C]
- **Wall, Pattison, Barnard, Ribet, Ercius. "TEM Agent: enhancing transmission electron microscopy with modern AI tools."** npj Computational Materials 12 (2026). https://arxiv.org/abs/2511.08819. Commercial LLM controlling TEM subsystems through MCP tools. Relation: generalises the "LLM plans, tools act" pattern to microscopy. [A; journal record C]
- **Diao, Matsumoto, Hou, Ohara, Yamashita, Abe. "Integrating Domain-Specialized Language Models with AI Measurement Tools for Deterministic Atomic-Resolution Experimentation."** arXiv, February 2026. https://arxiv.org/abs/2602.20669. Small fine-tuned models issue commands while measurement tools keep execution deterministic; 99.3% and 95.2% command accuracy. Relation: the same split between a language model that chooses and deterministic tools that measure, argued for scanning probe microscopy. [A]
- **Mathur, van der Vleuten, Yager, Tsai. "VISION: A Modular AI Assistant for Natural Human-Instrument Interaction at Scientific User Facilities."** arXiv, December 2024. https://arxiv.org/abs/2412.18161 (prototype: https://arxiv.org/abs/2312.17180). Modular LLM components for beamline control, including voice-driven operation of an X-ray scattering beamline. Relation: LLM operation of X-ray instruments at a user facility; the earlier prototype paper notes that LLM tools lack the reliability science needs. [A]
- **Du, Luo, Banerjee, Wojcik, Popovic, Cherukara. "EAA: Automating materials characterization with vision language model agents."** arXiv, February 2026. https://arxiv.org/abs/2602.15294. A VLM-driven agent at an APS imaging beamline that interprets images to focus and search. Relation: the opposite design choice, with the VLM in the perception path; a useful contrast case. [A]
- **Noh, Lee, Na, Kim, Park. "IR-Agent: Expert-Inspired LLM Agents for Structure Elucidation from Infrared Spectra."** ICLR 2026 per arXiv comments. https://arxiv.org/abs/2508.16112. Multi-agent interpretation of IR spectra. Relation: spectra interpretation by LLM agents; no rendering constraint. [A]
- **Espejo Morales, Hinz, Alberts, Krawezik, Jeong, Ho. "NMR Elucidation as an Agentic Search Problem, Not a Modeling Problem."** arXiv, July 2026. https://arxiv.org/abs/2607.19406. A frozen LLM with processing tools and validation checks reaches 71% top-1 on one set (66% for graduate students) and 20% on an industrial set. Relation: supports "LLM plus deterministic tools" over end-to-end models for instrument data, with a large gap on real data. [A]
- **Yang et al. "SpectrumWorld: Artificial Intelligence Foundation for Spectroscopy" (SpectrumBench).** arXiv, August 2025. https://arxiv.org/abs/2508.01188. 14 spectroscopy tasks; 18 multimodal LLMs evaluated. Relation: a benchmark home for a spectroscopy version of this project. [A]

## 4. Benchmarks on VLMs reading figures, plots and characterisation data

- **Alampara, Schilling-Wilhelmi, Ríos-García, Mandal, Khetarpal, Grover, Krishnan, Jablonka. "Probing the limitations of multimodal language models for chemistry and materials research" (MaCBench).** Nature Computational Science 5, 952-961 (2025). https://arxiv.org/abs/2411.16955 (HTML: https://arxiv.org/html/2411.16955v2). Averaged over models: 0.74 for identifying the highest XRD peak, 0.28 for ranking relative intensities, 0.69 for amorphous versus crystalline, 0.35 for MS and NMR, 0.24 for AFM; giving peak positions as text instead of an image raised performance by nearly 35%. Relation: the main citation for "VLMs misread XRD plots", and the text-versus-image result already supports perception outside the model. [A; journal record C]
- **Xu, Li, Xiao, Wang, Wei, Zhao. "CrystalXRD-Bench: Benchmarking Vision-Language Models for XRD Peak Indexing Across Diverse Crystalline Materials."** arXiv, May 2026. https://arxiv.org/abs/2605.29446 (data: https://huggingface.co/datasets/xiaodu-ali/CrystalXRD-Bench, not opened). 250 samples; models get the rendered pattern, CIF text and formula and must return the Miller indices of the strongest peak. Best Jaccard 0.5888 (GPT-5.4) with 37.6% exact match; six of seven models are below 0.50; Claude Opus 4.6 scored 0.2085. No arm gives tools or numeric peak lists; modality ablations are listed as future work. Relation: the closest benchmark to this project's `bare` arm, on indexing itself. The missing tool and raw-data arms are the opening for this project. [A, HTML read]
- **Vosoughi, Shahnazari, Xi, Zhang, Hess, Xu, Abdolrahim. "OPENXRD: A Comprehensive Benchmark Framework for LLM/MLLM XRD Question Answering."** arXiv 2025; accepted at Digital Discovery per arXiv comments. https://arxiv.org/abs/2507.09155. 217 expert XRD questions; 74 models; closed-book versus open-book. Relation: tests XRD knowledge, not pattern analysis; cite to show the difference. [A; publisher page refused]
- **Weng, Gao, Zhu, Huang. "MatQnA."** arXiv, September 2025. https://arxiv.org/abs/2509.11335. Multimodal questions across ten characterisation techniques including XRD; leading models near 90% on objective questions. Relation: a counterweight; on multiple-choice characterisation questions VLMs look strong, so claims should be limited to quantitative reading. [A]
- **McGrath, Chong, Kulkarni, Ceder, Kolluru. "MATRIX: A Multimodal Benchmark and Post-Training Framework for Materials Science."** arXiv, January 2026. https://arxiv.org/abs/2602.00376. Post-training with paired experimental images improves experimental interpretation by 10-25%. Relation: the rival approach, improving the model's perception instead of bypassing it. [A; XRD coverage S]
- **Wang et al. "CharXiv: Charting Gaps in Realistic Chart Understanding in Multimodal LLMs."** arXiv, June 2024. https://arxiv.org/abs/2406.18521. 2,323 charts from arXiv papers; at release GPT-4o reached 47.1% on reasoning questions against 80.5% for humans. Relation: general evidence on scientific-chart reading; frontier scores have risen since, so do not quote 2024 numbers as current. [A; venue not checked]
- **Masry et al. "ChartQAPro."** arXiv, April 2025. https://arxiv.org/abs/2504.05506. 1,948 questions over 1,341 charts; Claude Sonnet 3.5 falls from 90.5% on ChartQA to 55.81%. Relation: shows chart benchmarks saturate and then fail on harder distributions. Foundation: Masry, Long, Tan, Joty, Hoque, "ChartQA", Findings of ACL 2022, https://doi.org/10.18653/v1/2022.findings-acl.177 [C]. [A]
- **Garre, Mutty, Mehta, Chen. "Chartography: A Benchmark for Professional Chart Understanding."** arXiv, August 2026. https://arxiv.org/abs/2608.10677. 100 expert-written tasks on professional charts; best of 30 configurations reaches 45.0% pass@1; errors cluster in perception, including misread values on sparsely labelled axes. Relation: the most recent evidence that frontier VLMs still misread specialist plots. [A]
- **Polak, Morgan. "Leveraging Vision Capabilities of Multimodal LLMs for Automated Data Extraction from Plots" (PlotExtract).** arXiv, March 2025. https://arxiv.org/abs/2503.12326. Over 90% precision and about 5% positional error on extractable two-axis plots. Relation: a counterpoint; about 5% error in position is far too coarse for indexing, which quantifies why the image path fails here. [A]

## 5. Enforcing that numbers come from tools: nearest equivalents to the contract

Ordered from closest to furthest.

- **Torroba Hennigen, Shen, Nrusimha, Gapp, Sontag, Kim. "Towards Verifiable Text Generation with Symbolic References" (SymGen).** arXiv, November 2023. https://arxiv.org/abs/2311.09188. The LLM writes prose with Jinja-like `{{ field }}` references into a JSON record and a parser substitutes the values; supports computed values; the authors state it "cannot completely ensure the avoidance of hallucinations" because the surrounding prose or the choice of reference can be wrong. **How close: the same mechanism as this project's template rendering.** Differences: SymGen references supplied data rather than outputs of model-planned tool calls, and it does not reject literal numbers outside references. [A, HTML read]
- **Fan, Li, Guo, Han, Zhang. "Provenance Before Prose: Claim-Locked Reporting for Statistical Text Generation."** arXiv, August 2026. https://arxiv.org/abs/2608.25336. A deterministic renderer emits all numbers from a ledger of typed claims; the LLM writes connective prose only. Their baseline "hybrid template", in which the LLM picks slot values and a renderer prints them, reproduced only 61.1% of report-visible numbers across seeds because the model still chose what to show. Includes an audit flag for report numbers with no evidence match. **How close: the baseline is nearly this project's contract, and the paper's point is that it is not enough.** It also has an equivalent of the "untraceable numbers" metric. Domain is fMRI and clinical-trial statistics. [A, HTML read]
- **Solatorio. "Proof-Carrying Numbers (PCN): A Protocol for Trustworthy Numeric Answers from LLMs via Claim Verification."** arXiv, September 2025. https://arxiv.org/abs/2509.06902. Numeric spans are emitted as claim-bound tokens; a renderer verifies each against structured claims under a policy and is fail-closed; formal properties proved, no empirical evaluation. **How close: the same guarantee stated formally (verification in the renderer, not the model).** It marks unverified numbers rather than forbidding them. [A]
- **Hoang. "Structured Hallucination in Tool-Using Agents: Measuring and Mitigating LLM Synthesis Corruption in Production."** ICML 2026 workshop poster. https://icml.cc/virtual/2026/67945. Measures 11-13% cell-level corruption when an LLM re-synthesises tool output; the fix sends tool output to the client as typed events, bypassing the model. **How close: same diagnosis and same remedy (do not let the model re-type tool values), with a measured corruption rate.** Travel-booking domain, single author, workshop. [A]
- **Basu. "Tool Receipts, Not Zero-Knowledge Proofs: Practical Hallucination Detection for AI Agents."** arXiv, March 2026. https://arxiv.org/abs/2603.10060. HMAC-signed tool-execution receipts and post-hoc cross-referencing of claims; detects 94.2% of fabricated tool references and 87.6% of count misstatements on its own benchmark. Relation: detection after generation instead of prevention; its receipts correspond to this project's `StepRecord`. [A]
- **Xu, Peng, Lei, Mukherjee, Liu, Xu. "ReWOO: Decoupling Reasoning from Observations for Efficient Augmented Language Models."** arXiv, May 2023. https://arxiv.org/abs/2305.18323. A planner writes all tool calls up front with evidence variables (`#E1`), workers fill them, and a solver writes the answer. Relation: the plan-with-placeholders half of the contract; ReWOO's solver still writes freely. [A, HTML read]
- **Debenedetti et al. "Defeating Prompt Injections by Design" (CaMeL).** arXiv, March 2025. https://arxiv.org/abs/2503.18813. Separates control flow from data flow so the planning model never sees tool-returned data. Relation: the same architecture justified by security rather than faithfulness; worth citing for the pattern. [A]
- **Gao et al. "PAL: Program-aided Language Models."** arXiv, November 2022. https://arxiv.org/abs/2211.10435. **Chen, Ma, Wang, Cohen. "Program of Thoughts Prompting."** TMLR 2023. https://arxiv.org/abs/2211.12588. The model writes a program and an interpreter computes the result. Relation: the foundation for "the model plans, code computes"; neither constrains the final prose. [A]
- **Heras Rivera et al. "BTReport."** MIDL 2026. https://arxiv.org/abs/2602.16006. Deterministic image-feature extraction produces the measurements; LLMs do only structuring and narrative. Relation: the same two rules (classical perception, LLM for wording) in radiology. [A]
- **Heiman, Zhang, Chen, Kim, Rajpurkar. "FactCheXcker: Mitigating Measurement Hallucinations in Chest X-ray Report Generation Models."** CVPR 2025. https://arxiv.org/abs/2411.18672. Finds measurements in a generated report, computes them with code and rewrites the report; improves 10 of 11 models. Relation: a post-hoc version of replacing model-written measurements with computed ones. [A]
- **Niu et al. "Development and Validation of a Large Language Model for Generating Fully-Structured Radiology Reports."** arXiv, September 2024. https://arxiv.org/abs/2409.18319. Template-constrained decoding so that fixed text is emitted verbatim and slots take only allowed values. Relation: the constrained-decoding route to the same end. [A]
- **Shamseldein. "Grid-Mind."** arXiv, February 2026. https://arxiv.org/abs/2602.20683. Power-systems agent with layered defences including post-response grounding validation; claims mitigation, not a guarantee. Relation: an engineering-domain agent that is careful about what its grounding layer promises; a model for wording. [A]
- **Gao, Yen, Yu, Chen. "Enabling Large Language Models to Generate Text with Citations" (ALCE).** EMNLP 2023. https://arxiv.org/abs/2305.14627. On ELI5 the best models lack complete citation support half the time. Foundation: Rashkin et al., "Measuring Attribution in Natural Language Generation Models", Computational Linguistics 49, 777-840 (2023), https://doi.org/10.1162/coli_a_00486 [C]. Relation: the attribution literature shows that asking a model to cite does not make the content supported; an argument for structural enforcement. [A]
- **Wiseman, Shieber, Rush. "Challenges in Data-to-Document Generation."** EMNLP 2017. https://arxiv.org/abs/1707.08052. Templated baselines beat neural generators on some fidelity measures. Foundation: Reiter and Dale, *Building Natural Language Generation Systems*, Cambridge University Press (2000), https://doi.org/10.1017/CBO9780511519857 [C]. Relation: slot-filling templates as the faithful baseline are a long-standing result; the contract is a return to template NLG with an LLM writing the template. [A]

Related evidence that the problem exists in tool-using agents: Li et al., IDA-Bench, https://arxiv.org/abs/2505.18223 (a search snippet of the paper text says agents fabricate numerical outputs from code never run; the abstract does not) [A for the record; claim S], and Crucible in section 1.

## 6. Classical powder indexing, figures of merit and open tools

The papers below are the real versions of what `solvers/bragg.py` approximates.

- **de Wolff. "A simplified criterion for the reliability of a powder pattern indexing."** J. Appl. Cryst. 1, 108-113 (1968). https://doi.org/10.1107/S002188986800508X. Defines the M20 figure of merit. Relation: the standard measure of whether an indexing solution should be believed; the project's status flags should be expressed in or beside it. [C]
- **Smith, Snyder. "FN: a criterion for rating powder diffraction patterns and evaluating the reliability of powder-pattern indexing."** J. Appl. Cryst. 12, 60-65 (1979). https://doi.org/10.1107/S002188987901178X. Defines FN. Relation: as above. [C]
- **Visser. "A fully automatic program for finding the unit cell from powder data" (ITO).** J. Appl. Cryst. 2, 89-95 (1969). https://doi.org/10.1107/S0021889869006649. Zone-indexing program. Relation: classical solver to wrap or compare against. [C]
- **Werner, Eriksson, Westdahl. "TREOR, a semi-exhaustive trial-and-error powder indexing program for all symmetries."** J. Appl. Cryst. 18, 367-370 (1985). https://doi.org/10.1107/S0021889885010512. Successor: Altomare et al., "New techniques for indexing: N-TREOR in EXPO", J. Appl. Cryst. 33, 1180-1186 (2000), https://doi.org/10.1107/S0021889800006427. Relation: as above. [C]
- **Boultif, Louër. "Powder pattern indexing with the dichotomy method" (DICVOL04/06).** J. Appl. Cryst. 37, 724-731 (2004). https://doi.org/10.1107/S0021889804014876. Earlier: J. Appl. Cryst. 24, 987-993 (1991), https://doi.org/10.1107/S0021889891006441. Later: Louër and Boultif, Powder Diffraction 29, S7-S12 (2014), https://doi.org/10.1017/S0885715614000906 (DICVOL14, the version the Verifiable pXRD agent uses). Relation: the most likely real indexer to wrap. [C]
- **Le Bail. "Monte Carlo indexing with McMaille."** Powder Diffraction 19, 249-254 (2004). https://doi.org/10.1154/1.1763152; program page https://www.cristal.org/McMaille/ (no licence stated). Monte Carlo and grid-search indexing with its own figure of merit. Relation: an indexer built to tolerate impurity lines, relevant to abstain behaviour. [C; page A]
- **Coelho. "Indexing of powder diffraction patterns by iterative use of singular value decomposition."** J. Appl. Cryst. 36, 86-95 (2003). https://doi.org/10.1107/S0021889802019878. The indexing method in TOPAS (Coelho, J. Appl. Cryst. 51, 210-218 (2018), https://doi.org/10.1107/S1600576718000183; commercial, with an academic version). [C]
- **Bergmann, Le Bail, Shirley, Zlokazov. "Renewed interest in powder diffraction data indexing."** Z. Kristallogr. 219, 783-790 (2004). https://doi.org/10.1524/zkri.219.12.783.55862. A comparison of indexing programs. Relation: likely the reference for how indexers are compared; check before designing a new protocol. [C, title only]
- **Toby, Von Dreele. "GSAS-II: the genesis of a modern open-source all purpose crystallography software package."** J. Appl. Cryst. 46, 544-549 (2013). https://doi.org/10.1107/S0021889813003531; code https://github.com/AdvancedPhotonSource/GSAS-II. Python package with indexing, Rietveld refinement and a scripting API; custom permissive licence (royalty-free use, with attribution and grant-back conditions). Relation: the solver that AutoXRD, Rongzai, AgentBuild and Verifiable pXRD already wrap; the obvious first real backend. [C; repository and licence A]
- **Ong et al. "Python Materials Genomics (pymatgen)."** Computational Materials Science 68, 314-319 (2013). https://doi.org/10.1016/j.commatsci.2012.10.028; `XRDCalculator` docs https://pymatgen.org/pymatgen.analysis.diffraction.html. Computes patterns from structures with scattering, Lorentz-polarisation and Debye-Waller factors. Relation: already on the project's to-do list for realistic intensities. [C; docs A]
- **Doebelin, Kleeberg. "Profex: a graphical user interface for the Rietveld refinement program BGMN."** J. Appl. Cryst. 48, 1573-1580 (2015). https://doi.org/10.1107/S1600576715014685; https://www.profex-xrd.org/ (GPL v2 or later). Relation: BGMN is the refinement engine under Dara. [C; site A]
- **Fei, McDermott, Rom, Wang, Ceder. "Dara: Automated Multiple-Hypothesis Phase Identification and Refinement from Powder X-ray Diffraction."** Chemistry of Materials 38, 1364-1376 (2026). https://arxiv.org/abs/2510.19667; code https://github.com/CederGroupHub/dara (MIT, `pip install dara-xrd`). Tree search over phase combinations, each validated by BGMN refinement; returns several hypotheses when the pattern is ambiguous, for a human or further measurement to decide. Relation: **the direct precedent for "ranked candidates with explicit ambiguity"** in phase identification, and a ready solver to place behind the contract. [A; PDF first pages read]
- **Cao. "XMatcher: An Open-Source Framework for X-Ray Diffraction Phase Identification."** arXiv, July 2026. https://arxiv.org/abs/2607.17162. Search-match that shows supporting and conflicting evidence rather than one score. Relation: evidence-first output from a classical tool. [A]
- **Yadav, Cheng, Doucet. "Automated multiphase identification and refinement in powder diffraction using mismatch-tolerant machine learning" (RADAR-PD).** arXiv, May 2026. https://arxiv.org/abs/2605.12478. Neural candidate generation plus Rietveld verification; claims to beat Dara on a RRUFF benchmark. Relation: alternative backend and a baseline. [A]
- **Ashiotis et al. "The fast azimuthal integration Python library: pyFAI."** J. Appl. Cryst. 48, 510-519 (2015). https://doi.org/10.1107/S1600576715004306; https://github.com/silx-kit/pyFAI (licence not confirmed here). Reduces 2D detector images to 1D patterns. Relation: the deterministic perception step for area-detector data. [C; repository A]
- **Kriegner, Wintersberger, Stangl. "xrayutilities."** J. Appl. Cryst. 46, 1162-1170 (2013). https://doi.org/10.1107/S0021889813017214; https://github.com/dkriegner/xrayutilities (GPL-2.0). Analysis and simulation including fundamental-parameters powder patterns. Relation: alternative simulator; note the copyleft licence. [C; repository A]
- FullProf: Rodríguez-Carvajal, Physica B 192, 55-69 (1993), https://doi.org/10.1016/0921-4526(93)90108-I. Distribution terms were not checked here. [C]

## 7. Open datasets usable for a benchmark

- **opXRD.** Hollarek, Schopmans, Östreicher, Teufel, Cao and 19 others, "opXRD: Open Experimental Powder X-ray Diffraction Database", Advanced Intelligent Discovery 2 (2025). https://arxiv.org/abs/2503.05577; data https://zenodo.org/records/14254270 (v11, 1.4 GB). 92,552 experimental diffractograms, 2,179 labelled. Licence: CC BY 4.0 on the Zenodo record. Relation: the best open experimental set; the Gan Jiang paper reports 40.83% top-1 on it, so it is hard and unsaturated. [A]
- **RRUFF.** Lafuente, Downs, Yang, Stone, "The power of databases: The RRUFF project", in *Highlights in Mineralogical Crystallography* (2015), pp. 1-30. https://doi.org/10.1515/9783110417104-003. Site: https://www.rruff.net/ (moved from rruff.info; refused automated access). Experimental mineral powder patterns with structures; used as an experimental test set by AlphaDiffract, Gan Jiang and RADAR-PD. Licence: **not verified.** A search snippet of the old site says the material is provided "solely for personal educational purposes". Check the current terms before redistributing any RRUFF-derived benchmark files. [C; licence S]
- **Crystallography Open Database.** Gražulis et al., J. Appl. Cryst. 42, 726-729 (2009). https://doi.org/10.1107/S0021889809016690; https://www.crystallography.net/cod/. Open crystal structures, 535,109 entries when visited. Licence: the site states that all data and the database are dedicated to the public domain (CC0), and asks that the original authors be acknowledged. Relation: the cleanest source for simulated patterns and for a reference library. [A]
- **Materials Project.** Jain et al., APL Materials 1 (2013). https://doi.org/10.1063/1.4812323. Computed structures from which patterns can be simulated. Licence: **not verified**; the terms page refused automated access, and the FAQ that was opened does not state a licence. [C; licence unverified]
- **SimXRD-4M.** Cao, Liu, Zheng, Tan, Li, Zhang. https://arxiv.org/abs/2406.15469. 4,065,346 simulated patterns from 119,569 structures under 33 conditions, with a 21-model symmetry-classification benchmark. Dataset licence not confirmed (the arXiv paper is CC BY 4.0). Relation: ready-made simulated patterns with realistic variation, in place of the project's own generator. [A]
- **Existing agent and VLM benchmarks to reuse rather than rebuild.** XRDBench (AutoXRD; public inorganic data per the paper), DeltaXRDbench (https://github.com/DeltaGanjiang/deltaxrdbench), pXRD-Bench (https://github.com/sache07/verifiable-pxrd), CrystalXRD-Bench (Hugging Face link above), and the Dara dataset folder in https://github.com/CederGroupHub/dara. None of these repositories was opened and no licence was checked. [S for availability and licence]
- **XRD-AutoAnalyzer example data.** Linked from https://github.com/njszym/XRD-AutoAnalyzer (figshare; not opened). [S]

## Could not verify

- RRUFF and Materials Project licence terms (sites refused automated access).
- Publisher pages for Nature, npj, PMC and RSC items; these were confirmed through Crossref records or arXiv versions only. Digital Discovery volume and pages for OPENXRD were not obtained.
- Content of Dartsi et al. (2026): bibliographic record confirmed, text not read.
- The method description for Szymanski et al. (2023) adaptive XRD, and the full text of every classical indexing paper in section 6 (records only).
- The "guillemot" TOPAS agent; XRD-specific scores in Crucible; the IDA-Bench fabrication statement; whether MATRIX and MatQnA include XRD image questions.
- Venues for PAL, CharXiv, ChartQAPro and SimXRD-4M beyond what arXiv pages state.
- Availability and licences of the benchmark repositories listed in section 7; pyFAI's licence.
- Works named inside other papers but not opened: Uni3DAR, PXRDGen, Periodic Labs (2026), Woo et al. PXRD-Bench (2026), NeuDiff Agent, CALMS.
- Completeness: this was a keyword search over open sources in one pass. The absence of a controlled bare / tools / contract study on instrument data is "not found", not "does not exist".
