# Prior-art survey for groundedlab

First written December 2026 by a search pass that did not check its sources.
**Every entry was re-checked on 15 December 2026, twice** (the first pass was
interrupted before its notes were saved, so a second pass repeated the checks from
primary sources) and carries a status tag; the method and its limits are in "How the
entries were checked". Scope: what already
exists around the things this project does (a render-only reporting contract,
deterministic perception on raw data, ranked candidates with ambiguous and abstain
statuses, and a bare / tools / contract comparison of one model on instrument data,
for powder XRD and SEM particle sizing).

## Assessment

**The mechanism is prior art. The experiment the project is built to run has not
been found elsewhere in this exact form, and it has not been run here either.**

### What came first

- *The placeholder mechanism.* A model writes prose with `{{ field }}` references
  and a renderer substitutes the values: SymGen (Hennigen et al., 2023), whose
  authors already state the limit this project has ("verifiable but incorrect
  generations" when the surrounding text is wrong).
- *Renderer-owned numbers.* A deterministic renderer emits every number and the
  model writes connective prose only: claim-locked reporting (Fan et al., 2026).
  Its "hybrid template" arm, where the model picks which slots a template renders,
  is close to this project's contract.
- *Number provenance to code.* data-to-paper (Ifargan et al., 2024) links every
  numeric value cited in a generated manuscript, through checked hyperlinks, to the
  line of code that produced it.
- *Fail-closed numeric display.* Proof-Carrying Numbers (Solatorio, 2025) puts
  verification in the renderer and proves its properties; Hoang (2026) bypasses the
  model for tool values and reports full fidelity by construction.
- *Plans with evidence variables.* ReWOO (2023); PAL and Program of Thoughts (2022)
  for "the model plans, code computes"; CaMeL (2025) for the same separation
  justified by security.
- *Template NLG that cannot invent a value* is decades old (Reiter and Dale, 2000;
  Wiseman et al., 2017).
- *LLM agents that drive real XRD software.* At least seven 2026 systems (AutoXRD,
  Gan Jiang, Verifiable pXRD, Rongzai, AgentBuild, guillemot, and the LLM-assisted
  framework of Dartsi et al.) wrap GSAS-II, FullProf, DICVOL14, TOPAS or their own
  engines, work from data files, and several ship benchmarks. This project's
  cubic-only indexer is far behind them in capability.
- *Deterministic perception and "LLM for wording only".* BTReport (radiology, 2026)
  states the same split. MaCBench (2025) measured that models do better when XRD
  peak positions are given as text than as an image; CrystalXRD-Bench (2026)
  measured how badly VLMs index from a rendered pattern.
- *Ranked candidates, ambiguity, abstention.* de Wolff M20 and Smith-Snyder FN;
  Dara makes multiple hypotheses the headline feature; XRD-AutoAnalyzer prints a
  confidence per phase; Gan Jiang states that acceptance "indicates profile
  consistency, not structural uniqueness".

### Controlled comparisons that already exist

The earlier version of this survey said a "controlled, same-model ablation" was
unclaimed. Verification found four studies that each do part of it:

| Study | What is held fixed | Arms | What is measured | What it lacks relative to this project |
|---|---|---|---|---|
| Fan et al. 2026, claim-locked reporting | evidence record, provider, seed | free-form, prompt-only, structured output, retrieval, post-hoc verifier, hybrid template, claim-locked | cross-run reproducibility of numbers; a flag for report numbers with no evidence match; human audits | statistical reports from structured records: no image, no tool calls, no instrument data, no solver status |
| Chen et al. 2026, Verifiable pXRD | one model with fixed weights | tool-free; coding harness; plus GSAS-II and DICVOL14; plus learned guidance | structure recovery on 200 simulated problems | does not count unsupported numbers; no constrained-report arm |
| Liu et al. 2026, Crucible | each of 14 models | with tools; all tool calls disabled | task score over 1,078 tasks, 40 of them XRD phase identification | reports "values that their calculations do not support" as a case study, not a count; no constrained-report arm |
| Alampara et al. 2025, MaCBench | each model | image input; the same information as text | accuracy | question answering, not report generation; no tools |

Rates of fabricated or corrupted values in tool-using agents have also been
measured outside science: 11-13 % of table cells corrupted when a model re-types
tool output (Hoang, 2026); 14.1 % dishonest responses after a tool failure
(Sethi et al., 2026); 6-26 % of faulted runs ending in a confident fabrication
(Kaynar et al., 2026); numerical hallucination in 38.5 % of generated reports
(MM-ReportBench, 2026).

### What was not found

Within the limits of this search, no published study combines all of:

1. one model, three arms: reading the instrument image unaided, using solver tools
   and writing freely, and planning plus a digit-free template under a renderer;
2. instrument data rather than tables or statistical records;
3. two counts per arm: numbers in the report that no solver produced, and reports
   that commit to a single answer that is wrong;
4. more than one instrument under the same harness.

Each component exists separately (see the table). For SEM particle sizing no
LLM-agent work with a reporting constraint was found at all; the nearest items are
an LLM-assisted scale-bar reader, qualitative VLM tests on micrographs, a hackathon
pipeline (ms2nano) in which computer vision measures TEM particles and an LLM writes
interpretations, and non-LLM segmentation pipelines (section 3).

One design detail of this repository differs from SymGen: in the `contract` system
the call that writes the template is shown the names of the available fields and the
solver status, but not the values (`narrate_prompt` in `src/groundedlab/core/vlm.py`),
whereas SymGen conditions the model on the data it refers to. Whether the writer in
claim-locked reporting sees the values was not established from the parts of that
paper read. Whether writing blind to the values helps or hurts the prose is untested
here; it is a design choice, not a finding.

That is the whole of the claim, and it is narrower than the earlier wording: an
ablation of free versus renderer-controlled numbers *with* an unsupported-number
metric is no longer unclaimed (Fan et al. did it for statistical reports, and found
that slot rendering lowers the unsupported-number flag but leaves the model free to
choose what to show). What is left is that comparison moved to instrument images
and solver tools, with an image-only arm and a confidently-wrong rate. "Not found"
is not "does not exist". And the comparison has not been run in this repository:
until it is, the project contributes a harness and no finding.

### What the comparison would have to show

- A non-trivial rate of unsupported numbers for current models in the `tools` arm,
  hand-audited into harmful and benign (derived ratios, counts). If the rate is near
  zero, the contract addresses a problem that current models do not have on this
  task. Zero untraceable numbers under the contract is true by construction and is
  not a result.
- The contract's costs: template rejection rate, a traceable number bound to the
  wrong claim, and what the model left out. Fan et al. found the last of these to be
  the weakness of slot rendering.
- That the model adds something: the rule-based planner in this repository is the
  baseline. If it matches the model as planner, say so.
- Credit assigned correctly: abstention and ambiguity come from the solver, not from
  the contract.
- Real solvers and real data. Synthetic cubic patterns and synthetic micrographs do
  not support a claim about instruments. Existing public benchmarks (XRDBench,
  DeltaXRDbench, pXRD-Bench, opXRD, the Dara dataset) are the obvious targets.
- More than one model vendor, a raw-data-as-text arm beside the image arm, and
  confidence intervals.

### Wording

Say: every number in a contract report is printed by the renderer from a recorded
solver call; this applies symbolic-reference generation (SymGen) and renderer-owned
numbers (claim-locked reporting) to instrument analysis; the guarantee is provenance,
not correctness.

Do not say "non-hallucinating", "first", "novel contract" or "visual intelligence"
(the design takes the model's vision out of the measurement path). Do not say the
model "never writes a number": it writes numeric tool arguments, which are bounded
and disclosed but do change the result. AgentBuild already uses "contract" for a
different thing (a scientist-authored rubric, curriculum and knowledge base) in
GSAS-II Rietveld work, and Proof-Carrying Numbers uses the word for its display rule;
define the term where it is used.

---

## How the entries were checked

Two verification passes on 15 December 2026. The second pass, run because the
first pass's working notes were lost, repeated the following from primary sources:
all 71 arXiv identifiers re-resolved in one arXiv API query, with titles, authors,
dates, comments and abstracts compared against each entry; all 43 DOIs, plus 6 DOIs
found in arXiv metadata, resolved through Crossref; the full-text passages quoted for
15 load-bearing entries (SymGen, claim-locked reporting, data-to-paper, Proof-Carrying
Numbers, Verifiable pXRD, Crucible, MaCBench, CrystalXRD-Bench, AutoXRD, Gan Jiang,
IDA-Bench, Grid-Mind, ReWOO, MATRIX, the 2025 hackathon paper) found again in the arXiv
HTML or PDF; the three conference-only papers read on their icml.cc and neurips.cc
pages; repositories and licences read through the GitHub and Hugging Face APIs.
Corrections from the second pass are marked "(second pass)". Zenodo did not respond
during the second pass, so the opXRD data record was not re-checked.

- **arXiv items**: title, authors, dates, comments and abstract were taken from the
  arXiv API (not a summary of the page). All 55 arXiv identifiers in the first version
  resolve to the papers named, and so do the 16 added in the first verification pass. Where a claim goes beyond the abstract, the arXiv HTML
  full text was downloaded and searched for the passage; this is noted as "full text".
- **DOIs**: resolved through the Crossref API (title, authors, journal, volume, pages,
  year, and the abstract where the record has one). Publisher pages were not read.
- **Repositories and data records**: GitHub, Zenodo and Hugging Face APIs, and the
  licence file where a licence is quoted.
- **Conference pages**: the icml.cc and neurips.cc virtual-site pages.

Status tags:

- **[verified]** the work exists as cited and the description matches the abstract or
  the full-text passage found.
- **[verified, corrected]** it exists; a detail of the earlier entry was wrong or
  incomplete, and the entry now says what changed.
- **[verified, record only]** bibliographic record confirmed through Crossref, with no
  abstract available or needed; the description is limited to what the title says.
  These are mostly pre-2020 journal papers. Their full text was not read.
- **[not supported]** the work exists but the earlier claim about it could not be
  confirmed; the claim has been removed or marked.
- **[not found]** could not be located. No entry in the first version ended in this
  state; the works that were only named inside other papers are listed at the end and
  are not cited.

Numbers are quoted from abstracts unless "full text" is stated. Most 2026 items are
preprints without peer review. Model names such as "GPT-5.6 Sol" are as given by the
cited papers.

## 1. LLM and VLM agents with tools: chemistry, materials, and XRD

### General chemistry and materials agents

- **Bran, Cox, Schilter, Baldassari, White, Schwaller. "ChemCrow: Augmenting large-language models with chemistry tools."** arXiv 2023, https://arxiv.org/abs/2304.05376; journal version titled "Augmenting large language models with chemistry tools", Nature Machine Intelligence 6, 525-535 (2024), https://doi.org/10.1038/s42256-024-00832-8. An LLM agent with 18 expert-designed chemistry tools. Relation: an early instance of the free-form tools arrangement; the model writes the final answer. **[verified, corrected: the journal title has no "ChemCrow:" prefix]**
- **Boiko, MacKnight, Kline, Gomes. "Autonomous chemical research with large language models" (Coscientist).** Nature 624, 570-578 (2023). https://doi.org/10.1038/s41586-023-06792-0. Preprint: Boiko, MacKnight, Gomes, "Emergent autonomous scientific research capabilities of large language models", https://arxiv.org/abs/2304.05332. An agent combining several LLMs that designs, plans and executes experiments. Relation: standard citation for LLM-driven laboratory work; no constraint on how results are reported. **[verified, corrected: the preprint has a different title and three authors]**
- **Chiang, Hsieh, Chou, Riebesell. "LLaMP: Large Language Model Made Powerful for High-fidelity Materials Knowledge Retrieval and Distillation."** https://arxiv.org/abs/2401.17244; EMNLP 2025, pp. 25200-25232, https://doi.org/10.18653/v1/2025.emnlp-main.1280, where the title is "LLaMP: Large Language Model Made Powerful for High-fidelity Materials Knowledge Retrieval" (no "and Distillation"). Hierarchical ReAct agents that fetch Materials Project data at query time; the abstract calls the approach "nearly hallucination-free" and proposes a self-consistency metric. Relation: a materials-domain grounding claim made by retrieval, not by a rendering constraint; also a caution about that phrase. **[verified, corrected (second pass): the EMNLP title is shorter than the arXiv title]**
- **Szymanski et al. "An autonomous laboratory for the accelerated synthesis of inorganic materials" (A-Lab).** Nature 624, 86-91 (2023). https://doi.org/10.1038/s41586-023-06734-w. A robotic laboratory that uses machine learning to plan and interpret solid-state synthesis experiments; 36 of 57 targets made in 17 days. Relation: a setting where automated interpretation of characterisation data feeds decisions. The abstract does not describe the XRD analysis; the earlier entry's "automated XRD interpretation in the loop" is from the paper body, which was not read. **[verified, corrected: XRD detail marked as unread]**
- **Zhang et al. "Towards Agentic Intelligence for Materials Science."** https://arxiv.org/abs/2602.00169 (submitted 29 January 2026, 81 pages). Survey of LLM agents across the materials pipeline, including agents that interface with experimental platforms. **[verified]**

### Agents for X-ray and neutron diffraction

- **Wu, Sun. "AutoXRD: Autonomous Large Language Model Agents and Comprehensive Evaluation for Powder X-Ray Diffraction Analysis."** https://arxiv.org/abs/2609.00070 (v1 30 August 2026, v2 24 November 2026); project page https://stephen-smj.github.io/AutoXRD/. A staged LLM agent that executes FullProf, GSAS-II or task code on data files and checks fits against crystallographic criteria. XRDBench: 100 QA tasks and 34 end-to-end workflows; 1,340 runs of ten LLMs; mean 57.8 of 100, best 81.1. Full text: the evaluator recomputes Rwp from submitted files; 90 % of indexing runs pass validation yet numerical accuracy is 26.9 because of inaccurate cells; "evidence preservation" is a named recurring failure; the agent itself writes `final_report.md`. Relation: the strongest direct overlap in XRD: real solvers on raw data plus a benchmark. Nothing in it constrains how numbers enter the report. **[verified, full text]**
- **Cao, Zhou, Yang, Li, Sun, Song, Gao, Yu, Zhang, Wang. "A self-learning scientific agent for X-ray diffraction" (Gan Jiang).** https://arxiv.org/abs/2610.07862 (October 2026); benchmark repository https://github.com/DeltaGanjiang/deltaxrdbench (exists; no licence stated). An agent over the authors' own engines (XMatcher, XQueryer, XDecomposer, WPEM) that revises its skills after failures; single-phase top-1 accuracy without composition 96.30 % (MP500), 81.78 % (RRUFF), 40.83 % (opXRD). Full text: outputs include "an evidence-linked report"; finalisation requires an inspector verdict; "acceptance indicates profile consistency, not structural uniqueness". Relation: overlaps with ranked candidates, the low-residual caution and traceable reports; no render-only constraint on numbers is described. **[verified, full text]**
- **Chen, Bai, Cheng, Bernales, Aspuru-Guzik. "Verifiable pXRD: Hill-climbing pXRD structure determination with LLM agents."** https://arxiv.org/abs/2611.17539 (November 2026; arXiv comment: NeurIPS 2026 AI4Mat workshop spotlight, earlier version); code https://github.com/sache07/verifiable-pxrd (Apache-2.0). pXRD-Bench: 200 simulated single-phase problems. Full text: "a controlled adaptation ladder around the same frontier model" runs from tool-free prediction (27.0 %) to a coding harness with materials libraries (52.0 %), then GSAS-II and DICVOL14 (57.0 %), then learned guidance (69.0 %); the evaluator recomputes the residual, which "verifies the reported profile agreement, not the structural interpretation". Relation: "verifiable" means checkable by simulation, not provenance of reported numbers. **Its ladder is a same-model, bare-versus-tools ablation on XRD**, measuring structure recovery; this was missing from the earlier entry and bears on the novelty assessment. **[verified, corrected, full text]**
- **Li et al. "Rongzai agent: A Large Language Model-Based Autonomous Assistant for Rietveld Refinement of Neutron Diffraction Data."** https://arxiv.org/abs/2605.13911 (May 2026). LLM plus knowledge base plus GSAS-II, from task parsing to report generation; lower Rwp than specialists on three of five samples; deployed at the China Spallation Neutron Source. Relation: LLM-driven refinement with an LLM-written report. **[verified]**
- **Shin, Bridges, McDonnell, Ferreira da Silva. "Fantastic Scientific Agents and How to Build Them: AgentBuild for Rietveld Refinement."** https://arxiv.org/abs/2606.12834 (June 2026). Builds a GSAS-II Rietveld agent from "a contract the scientist authors": a version-controlled rubric, a graded curriculum and a knowledge base. Relation: same domain, same word, different meaning. **[verified]**
- **Dartsi, Walters, Trewartha, Torrisi, Volk, Joyce, Ceder, Jain. "Automating Chemical Reasoning in High-Throughput Phase Identification With a Probabilistic, LLM-Guided Framework."** Advanced Science (2026; no volume in the Crossref record yet). https://doi.org/10.1002/advs.76450. Phase identification from powder XRD that scores several candidate interpretations, adjusts them with composition balance and an LLM plausibility estimate, and outputs a trustworthiness score; its top-ranked interpretation was preferred over the lowest-residual baseline in 93 % of cases with a clear expert preference, and its trust decisions agreed with experts in about 75-80 % of cases. Relation: the LLM contributes a prior, not prose; directly relevant to "a low residual is not proof". **[verified, corrected: the abstract has now been read (Crossref record); the earlier entry relied on search snippets]**
- **Szymanski, Bartel, Zeng, Diallo, Kim, Ceder. "Adaptively driven X-ray diffraction guided by machine learning for autonomous phase identification."** npj Computational Materials 9 (2023). https://doi.org/10.1038/s41524-023-00984-y. Non-LLM: early measurements steer the diffractometer toward features that improve the confidence of a phase-identification model. Relation: acting on model confidence in XRD instead of forcing an answer. **[verified, corrected: abstract now read]**
- **Liu, Li, Peng, Gao, Xu, Song, Chen. "Crucible: Evaluating LLM Agents in Executable Chemistry Research Environments."** https://arxiv.org/abs/2611.34254 (November 2026). 1,078 tasks, 75 MCP tools, 14 models, best overall score 0.545. Full text: 40 tasks are XRD phase identification from the Dara dataset; a subsection is headed "Agents report values that their calculations do not support" and gives a case study, not a rate; **an ablation re-runs every model on the same tasks with all tool calls disabled** (Table 4; every model scores lower). Relation: evidence that the failure this project targets occurs with tools, and a same-model tools ablation; no fix is tested. **[verified, corrected: the tools ablation was missing from the earlier entry; full text]**
- **"guillemot: Automated Rietveld Refinement Using Agents"**, project 25 in Roy et al., "From Knowledge to Action: Outcomes of the 2025 Large Language Model (LLM) Hackathon for Applications in Materials Science and Chemistry", https://arxiv.org/abs/2605.03205 (May 2026). A multimodal LLM agent that queries structure databases and drives TOPAS, inspecting the fit visually. Relation: the opposite choice from this project, with the model's vision in the fitting loop. **[verified, corrected: previously "unverified, from a search summary"; the project is in the paper's full text, and TOPAS is named in its Figure 31 caption]**
- **Mostafa, Ratcliff, Billinge, Abdolrahim. "ERAF4XRD: A multimodal agentic framework for constructing validated experimental X-ray diffraction databases from scientific literature."** https://arxiv.org/abs/2609.18583 (September 2026). Multimodal agents find XRD figures in papers, extract and link metadata, and an independent validation agent checks outputs against source evidence; 98.5 % precision and 90.7 % recall on manual assessment, "no unsupported metadata observed among 443 evaluated fields". Relation: an unsupported-value count, for extraction from literature rather than analysis of a measurement. **[verified; added in the second pass]**
- **Cai, Mo. "Universal crystal structure determination from powder diffraction via deep learning and a closed-loop agentic framework" (PRISM).** https://arxiv.org/abs/2612.11138 (December 2026). A symmetry predictor and a flow-matching generator inside a closed-loop agent that reads diffraction residuals; 44.7 % of 206 unseen experimental COD patterns solved blind. The paper's own comparison table classes Verifiable pXRD, not PRISM, as an LLM agent. Relation: "agentic" XRD without a language model in the loop. **[verified; added in the second pass]**

## 2. Machine learning for XRD without LLMs

- **Park, Chung, Jung, Sohn, Singh, Pyo, Shin, Sohn. "Classification of crystal structure using a convolutional neural network."** IUCrJ 4, 486-494 (2017). https://doi.org/10.1107/S205225251700714X. Relation: the non-LLM baseline for symmetry classification. **[verified, record only]**
- **Oviedo et al. "Fast and interpretable classification of small X-ray diffraction datasets using data augmentation and deep neural networks."** npj Computational Materials 5 (2019). https://doi.org/10.1038/s41524-019-0196-x. Relation: augmentation for small measured sets; the simulated-to-real gap this project also faces. **[verified, record only]**
- **Lee, Park, Lee, Singh, Sohn. "A deep-learning technique for phase identification in multiphase inorganic compounds using synthetic XRD powder patterns."** Nature Communications 11 (2020). https://doi.org/10.1038/s41467-019-13749-3. Relation: non-LLM phase identification trained on synthetic patterns. **[verified, record only]**
- **Szymanski, Bartel, Zeng, Tu, Ceder. "Probabilistic Deep Learning Approach to Automate the Interpretation of Multi-phase Diffraction Spectra."** Chemistry of Materials 33, 4204-4215 (2021). https://doi.org/10.1021/acs.chemmater.1c01071; code https://github.com/njszym/XRD-AutoAnalyzer (MIT). The repository README states that each predicted phase is printed with a probability and that only phases above 40 % confidence are shown by default. Relation: confidence-bearing XRD output predates this project. **[verified: record, repository and README]**
- **Maffettone et al. "Crystallography companion agent for high-throughput materials discovery" (XCA).** Nature Computational Science 1, 290-297 (2021). https://doi.org/10.1038/s43588-021-00059-2. Relation: "agent" before LLM usage of the word. The earlier description (ensemble classifiers with probabilistic labels) could not be checked: the record has no abstract. **[verified, record only; method description not confirmed]**
- **Chitturi et al. "Automated prediction of lattice parameters from X-ray powder diffraction patterns."** J. Appl. Cryst. 54, 1799-1810 (2021). https://doi.org/10.1107/S1600576721010840. 1D CNNs giving lattice-parameter estimates with about 10 % mean absolute percentage error per crystal system, to narrow the search space. Relation: ML alternative to the indexing step. **[verified]**
- **Andrejevic et al. "AlphaDiffract: Automated Crystallographic Analysis of Powder X-ray Diffraction Data."** https://arxiv.org/abs/2603.23367 (March 2026). 1D ConvNeXt trained on over 31 million simulated patterns; 81.7 % crystal-system and 66.2 % space-group accuracy on RRUFF. **[verified]**
- **Tong, Jin, Xu, Rao, Jiang, Szymanski. "Scalable machine learning framework for multiphase identification from powder X-ray diffraction" (GALAXI).** https://arxiv.org/abs/2609.06908 (September 2026). One-versus-all classifiers for 64,594 COD structures followed by Rietveld selection; micro-F1 0.935 on curated experimental patterns. **[verified]**
- **Generative structure solution.** Lai et al., "End-to-End Crystal Structure Prediction from Powder X-Ray Diffraction" (XtalNet), Advanced Science 12(8) (2025), https://doi.org/10.1002/advs.202410722, https://arxiv.org/abs/2401.03862: top-10 match 90.2 % on hMOF-100 **[verified]**. Guo, Saidi, Terban, Valsecchi, Billinge, Lipson (PXRDnet), Nature Materials 24, 1726-1734 (2025), https://doi.org/10.1038/s41563-025-02220-y, https://arxiv.org/abs/2406.10796: structural candidates found "four out of five times" on simulated nanocrystals **[verified]**. Segal, Li, Miller, Gómez-Bombarelli (XRDiff), https://arxiv.org/abs/2606.14003: a peak-descriptor encoding generalises to experimental data "substantially better" than a full-spectrum encoding **[verified]**. Choudhary (DiffractGPT), J. Phys. Chem. Lett. 16(8), 2110-2119 (2025), https://doi.org/10.1021/acs.jpclett.4c03137, https://arxiv.org/abs/2508.08349 **[verified, corrected (second pass): journal version added]**. PXRDnet's journal title ends "via diffusion models". Relation: these return candidates to be refined; XRDiff's finding supports deterministic peak extraction as the interface.

## 3. LLM and VLM agents for microscopy, beamlines and spectroscopy

- **Mandal, Soni, Zaki, Smedskjaer, Wondraczek, Wondraczek, Gosvami, Krishnan. "Evaluating large language model agents for automation of atomic force microscopy" (AILA, AFMBench).** Nature Communications 16 (2025), https://doi.org/10.1038/s41467-025-64105-7; arXiv version titled "Autonomous Microscopy Experiments through Large Language Model Agents", https://arxiv.org/abs/2501.10385. LLM agents that run an AFM, with a benchmark across the workflow; models "struggle with basic tasks", and the abstract reports sensitivity to prompts and departures from instructions. Relation: an instrument-agent benchmark that scores task success, not provenance of reported numbers. **[verified, corrected: the arXiv title differs]**
- **Wall, Pattison, Barnard, Ribet, Ercius. "TEM Agent: enhancing transmission electron microscopy with modern AI tools."** npj Computational Materials 12 (2026), https://doi.org/10.1038/s41524-026-02103-z; https://arxiv.org/abs/2511.08819. A commercial LLM controlling TEM subsystems through MCP tools. **[verified]**
- **Diao, Matsumoto, Hou, Ohara, Yamashita, Abe. "Integrating Domain-Specialized Language Models with AI Measurement Tools for Deterministic Atomic-Resolution Experimentation."** https://arxiv.org/abs/2602.20669 (February 2026). Small fine-tuned models issue commands, measurement tools execute; 99.3 % and 95.2 % command accuracy. Relation: the same split between a model that chooses and deterministic tools that measure. **[verified]**
- **Mathur, van der Vleuten, Yager, Tsai. "VISION: A Modular AI Assistant for Natural Human-Instrument Interaction at Scientific User Facilities."** https://arxiv.org/abs/2412.18161 (December 2024); Machine Learning: Science and Technology 6(2), 025051 (2025), https://doi.org/10.1088/2632-2153/add9e4 (journal version added in the second pass). Voice-controlled operation of an X-ray scattering beamline. Earlier prototype: Potemkin, Soto, Li, Yager, Tsai, "Virtual Scientific Companion for Synchrotron Beamlines: A Prototype", https://arxiv.org/abs/2312.17180, whose abstract notes "the low credibility and reproducibility of existing large language models and tools". **[verified, corrected: the prototype paper has different authors, now named]**
- **Du, Luo, Banerjee, Wojcik, Popovic, Cherukara. "EAA: Automating materials characterization with vision language model agents."** https://arxiv.org/abs/2602.15294 (February 2026). A VLM-driven agent at an Advanced Photon Source imaging beamline: zone-plate focusing, feature search. Relation: the VLM is in the perception path; a contrast case. **[verified]**
- **Noh, Lee, Na, Kim, Park. "IR-Agent: Expert-Inspired LLM Agents for Structure Elucidation from Infrared Spectra."** ICLR 2026 (arXiv comment). https://arxiv.org/abs/2508.16112. **[verified]**
- **Espejo Morales, Hinz, Alberts, Krawezik, Jeong, Ho. "NMR Elucidation as an Agentic Search Problem, Not a Modeling Problem."** https://arxiv.org/abs/2607.19406 (July 2026). A frozen LLM with processing tools and validation checks: 71 % top-1 on one set (graduate students 66 %), 20 % on an industrial set. Relation: supports "LLM plus deterministic tools" for instrument data and shows the drop on harder real data. **[verified]**
- **Yang et al. "SpectrumWorld: Artificial Intelligence Foundation for Spectroscopy."** https://arxiv.org/abs/2508.01188. SpectrumBench: 14 spectroscopy tasks, 18 multimodal LLMs evaluated. **[verified]**

### Electron-microscopy image analysis and particle sizing (added in the verification pass)

No LLM- or VLM-agent system for SEM particle sizing with a constraint on reported
numbers was found. The nearest items:

- **Chen, Yang, Zhang, Ahmed, Wang. "A Large-Language-Model Assisted Automated Scale Bar Detection and Extraction Framework for Scanning Electron Microscopic Images."** https://arxiv.org/abs/2510.11260 (October 2025). Object detection plus OCR read the scale bar; an LLM agent checks the result. Detection precision 100 %, recall 95.8 %; OCR precision 89 %, recall 65 %. Relation: the calibration step that this project instead cross-checks against metadata; here the model verifies, the detectors measure. **[verified]**
- **Verma, Van, Wu. "Beyond Human Vision: The Role of Large Vision Language Models in Microscope Image Analysis."** https://arxiv.org/abs/2405.00876 (May 2024). ChatGPT, LLaVA, Gemini and SAM on classification, segmentation, counting and VQA over microscopy images; performance "is not close to that of a domain expert" and degrades with impurities, defects and overlaps. Relation: evidence about the `bare` arm on micrographs; no particle-size accuracy is given in the abstract. **[verified]**
- **Yin, Ren, Yin, Zhang, Kim, Hsu, Li. "Collaborative AI Enhances Image Understanding in Materials Science."** https://arxiv.org/abs/2503.13169 (March 2025). Two VLMs debate over materials images, including a particle-counting task. Relation: counting done by the models' own vision, the arrangement this project argues against. **[verified]**
- **Genc, Marlowe, Jalil, Kovarik, Christopher. "A versatile machine learning workflow for high-throughput analysis of supported metal catalyst particles."** https://arxiv.org/abs/2410.01213 (October 2024). Non-LLM: object detection plus a promptable vision transformer for particle size distributions from TEM and STEM images. Relation: the kind of segmentation solver that could replace this project's thresholding. **[verified]**
- **Barnatan et al. "Zero-shot Shape Classification of Nanoparticles in SEM Images using Vision Foundation Models."** https://arxiv.org/abs/2508.03235 (August 2025). SAM plus DINOv2 for nanoparticle shape; outperforms a fine-tuned YOLOv11 and a ChatGPT o4-mini-high baseline. Shape, not size. **[verified]**
- **"Nanoparticles Image Analysis with ms2nano"**, project 58 in the hackathon paper above (https://arxiv.org/abs/2605.03205). TEM images of nanocrystals: detection, filtering and segmentation produce morphological descriptors (roughness, shell thickness, porosity), and "an integrated large language model layer (Llama 3 via Ollama) generates direct, interpretive insights from the extracted morphological data" (full text, Figure 68 and its section). Relation: the same division of labour as this project (computer vision measures, an LLM writes), in a hackathon project, with no constraint described on how numbers enter the LLM's text. **[verified, corrected (second pass): the LLM's role is now confirmed in the full text]**
- **Yu, Yang, Liu, Du, McSweeney, Lin. "GenCellAgent: Generalizable, Training-Free Cellular Image Segmentation via Large Language Model Agents."** https://arxiv.org/abs/2510.13896. A planner-executor-evaluator loop that routes images to segmentation tools. Relation: an LLM that chooses among segmenters, for cells, not particles. **[verified]**
- **Yang et al. "AutoMat: Enabling Automated Crystal Structure Reconstruction from Microscopy via Agentic Tool Use."** https://arxiv.org/abs/2505.12650 (May 2025); code https://github.com/yyt-2378/AutoMat, benchmark STEM2Mat-Bench (450+ annotated STEM images). A "failure-aware agentic controller" composes denoising, template retrieval, atomic reconstruction and MLIP relaxation, with rollback when verification fails; reported to beat closed-source multimodal models used as baselines. The abstract does not say whether the controller is a language model. Relation: tools-plus-verification on electron-microscopy images against a model-reads-the-image baseline; it scores structures, not report text. **[verified; added in the second pass]**
- **Mohinta, Cardona. "Spatial Action Review: A Visual Analytics Dashboard for Auditing Language-to-Action Hand-offs in Electron Microscopy."** https://arxiv.org/abs/2609.24470 (September 2026; IEEE VIS 2026 workshop VAxAutoSci per arXiv comment). For an EM-adapted Qwen3-VL on mitochondria, 27.4 % of 541 records are "silent failures": the VQA answer is correct while the paired point output misses the annotated objects. Relation: a measured case of a VLM's words and its spatial measurement disagreeing on EM images. **[verified; added in the second pass]**
- **Johnson, Abshire. "Agentic self-driving microscopy benchmarks support qualification but do not necessarily generalize to unseen tasks."** https://arxiv.org/abs/2608.05266 (August 2026). 105 agent configurations, 1,949 runs over 53 microscopy benchmark tests; surrogate models trained on architecture and test results "did not reliably predict an agent's performance on new, unseen tasks". Relation: a caution for any claim drawn from a small synthetic benchmark, this project's included. **[verified; added in the second pass]**
- **Hong et al. "Uni-AIMS: AI-Powered Microscopy Image Analysis."** https://arxiv.org/abs/2505.06918 (May 2025). Non-LLM: a segmentation model for thousands of closely spaced objects plus automatic scale-bar recognition, deployed as an online service. Relation: the deterministic perception half of SEM particle sizing, done at scale. **[verified; added in the second pass]**
- **Benchmarks.** Lozano et al., "μ-Bench: A Vision-Language Benchmark for Microscopy Understanding", https://arxiv.org/abs/2407.01791 (22 biomedical tasks; models "struggle on all categories") **[verified]**. Burgess et al., "MicroVQA", CVPR 2025, https://arxiv.org/abs/2503.13399 (1,042 expert multiple-choice questions; peak model performance 53 %) **[verified]**. Xiao et al., "SPM-Bench: Benchmarking Large Language Models for Scanning Probe Microscopy", https://arxiv.org/abs/2602.22971 **[verified]**. Polat, Serpedin, Kurban, Kurban, "STEMGym", https://arxiv.org/abs/2606.29592 (production VLMs underperform task CNNs by about 13x on crystallographic defect analysis; the perception pipeline, not the navigator, determines dose efficiency) **[verified]**. Relation: none of these measures particle sizing; they bound what to expect from the image-only arm.

### Facility and crystallography agents with governance (added)

- **Xiao, Zhang, Zhang, Wang. "NeuDiff Agent: A Governed AI Workflow for Single-Crystal Neutron Crystallography."** J. Appl. Cryst. 59(4), 1102-1111 (2026), https://doi.org/10.1107/S1600576726004474 (confirmed through Crossref in the second pass); https://arxiv.org/abs/2602.16812. A tool-using workflow that restricts actions to allowlisted tools, enforces "fail-closed verification gates", and records provenance for audit and replay; wall time 435 minutes manual against about 87-94 minutes. Relation: the closest diffraction work in spirit to a contract (allowlist, fail-closed, provenance), applied to the workflow and not to the numbers in the report. **[verified]**
- **Prince et al. "Opportunities for Retrieval and Tool Augmented Large Language Models in Scientific Facilities" (CALMS).** npj Computational Materials 10 (2024), https://doi.org/10.1038/s41524-024-01423-2; https://arxiv.org/abs/2312.01291. Retrieval and tool use to operate instruments conversationally. **[verified]**
- **Woo, Segal, Kim, Kim, Gomez-Bombarelli, Ahn. "PXRD-Bench: How Close Are We to Determining Crystal Structures from Powder Diffraction?"** https://arxiv.org/abs/2610.16480 (October 2026). A benchmark for PXRD-to-structure generative models (not agents); 44.2 % top-1 match on RRUFF with known composition for its baseline. **[verified]**

## 4. Benchmarks on VLMs reading figures, plots and characterisation data

- **Alampara, Schilling-Wilhelmi, Ríos-García, Mandal, Khetarpal, Grover, Krishnan, Jablonka. "Probing the limitations of multimodal language models for chemistry and materials research" (MaCBench).** Nature Computational Science 5, 952-961 (2025), https://doi.org/10.1038/s43588-025-00836-3; https://arxiv.org/abs/2411.16955. Full text (arXiv v2), averages over models: 0.74 for identifying the highest XRD peak against 0.28 for ranking relative intensities; 0.69 for amorphous versus crystalline; 0.35 for MS and NMR; 0.24 for AFM images; "nearly a 35% increase" when the same peak positions are given as text instead of as an image. Relation: the main citation for "VLMs misread XRD plots"; its text-versus-image comparison already supports perception outside the model. **[verified, full text]**
- **Xu, Li, Xiao, Wang, Wei, Zhao. "CrystalXRD-Bench: Benchmarking Vision-Language Models for XRD Peak Indexing Across Diverse Crystalline Materials."** https://arxiv.org/abs/2605.29446 (May 2026); dataset https://huggingface.co/datasets/xiaodu-ali/CrystalXRD-Bench (exists). 250 samples; the model gets the rendered pattern, the CIF text and the formula and must return all Miller indices contributing to the strongest peak. Best Jaccard 0.5888 (GPT-5.4), exact match 37.6 %; six of seven models below 0.50. Full text: Claude Opus 4.6 scored 0.2085; numerical arrays were excluded on purpose so that visual extraction stays measured; "modality ablations (image-only, CIF-only, full-input)" are listed as the next extension. Relation: the closest benchmark to this project's `bare` arm, on indexing; it has no tool arm. **[verified, full text]**
- **Vosoughi, Shahnazari, Xi, Zhang, Hess, Xu, Abdolrahim. "OPENXRD: A Comprehensive Benchmark Framework for LLM/MLLM XRD Question Answering."** https://arxiv.org/abs/2507.09155; Digital Discovery 5(5), 1991-2015 (2026), https://doi.org/10.1039/d5dd00519a. 217 expert XRD questions, 74 models, closed-book against open-book. Relation: tests XRD knowledge, not pattern analysis. **[verified, corrected (second pass): volume and pages now taken from the Crossref record of the article]**
- **Weng, Gao, Zhu, Huang. "MatQnA: A Benchmark Dataset for Multi-modal Large Language Models in Materials Characterization and Analysis."** https://arxiv.org/abs/2509.11335. Ten characterisation methods including XRD and SEM; leading models near 90 % on objective questions. Relation: on multiple-choice characterisation questions VLMs look strong, so claims should be limited to quantitative reading. **[verified]**
- **McGrath, Chong, Kulkarni, Ceder, Kolluru. "MATRIX: A Multimodal Benchmark and Post-Training Framework for Materials Science."** https://arxiv.org/abs/2602.00376. Post-training with paired experimental images improves experimental interpretation by 10-25 %. Full text: the figure types include SEM, XRD, EDS and TGA. Relation: the rival approach, improving the model's perception instead of bypassing it. **[verified, corrected: XRD and SEM coverage now confirmed]**
- **Wang et al. "CharXiv: Charting Gaps in Realistic Chart Understanding in Multimodal LLMs."** NeurIPS 2024 (Advances in Neural Information Processing Systems 37); https://arxiv.org/abs/2406.18521. 2,323 charts from arXiv papers; GPT-4o 47.1 % on reasoning questions against 80.5 % for humans at release. Do not quote 2024 scores as current. **[verified, corrected: venue added]**
- **Masry et al. "ChartQAPro: A More Diverse and Challenging Benchmark for Chart Question Answering."** Findings of ACL 2025; https://arxiv.org/abs/2504.05506. 1,948 questions over 1,341 charts; Claude Sonnet 3.5 falls from 90.5 % on ChartQA to 55.81 %. Foundation: Masry, Long, Tan, Joty, Hoque, "ChartQA", Findings of ACL 2022, https://doi.org/10.18653/v1/2022.findings-acl.177 **[verified, record only]**. **[verified, corrected: venue added]**
- **Garre, Mutty, Mehta, Chen. "Chartography: A Benchmark for Professional Chart Understanding."** https://arxiv.org/abs/2608.10677 (August 2026; ECCV 2026 BEAM 2 workshop per arXiv comment). 100 expert-written tasks; best of 30 configurations 45.0 % pass@1; failures concentrate in visual perception. **[verified]**
- **Polak, Morgan. "Leveraging Vision Capabilities of Multimodal LLMs for Automated Data Extraction from Plots" (PlotExtract).** https://arxiv.org/abs/2503.12326. Over 90 % precision and about 5 % positional error on extractable two-axis plots. Relation: a positional error of that size is far too coarse for indexing. **[verified]**

## 5. Enforcing that numbers come from tools: nearest equivalents to the contract

Ordered from closest to furthest.

- **Torroba Hennigen, Shen, Nrusimha, Gapp, Sontag, Kim. "Towards Verifiable Text Generation with Symbolic References" (SymGen).** https://arxiv.org/abs/2311.09188 (November 2023). The LLM interleaves text with references to fields of the conditioning data, in "Jinja-like syntax, i.e., to use {{ field }}"; a renderer substitutes the values; variables and arithmetic are supported. Full text, section 6: "it cannot completely ensure the avoidance of hallucinations ... the surrounding context text may still be incorrect, thus leading to verifiable but incorrect generations." **How close: the same mechanism as this project's template rendering, and the same stated limit.** Differences: SymGen references supplied data, not outputs of model-planned tool calls, and plain text outside references is unrestricted. **[verified, full text]**
- **Fan, Li, Guo, Han, Zhang. "Provenance Before Prose: Claim-Locked Reporting for Statistical Text Generation."** https://arxiv.org/abs/2608.25336 (August 2026); code https://github.com/XiuFan719/Claim-Locked-Reporting (MIT; the repository description says "EMNLP main 2026", not checked against proceedings). A claim ledger fixes each claim's source, numbers, direction and allowed strength; "a deterministic renderer emits numbers, tables, entity labels, and direction tags from the ledger; and the LLM writes only connective prose". Seven control configurations are compared on identical evidence records with two model providers: free-form, prompt-only, structured output, retrieval, post-hoc verifier, hybrid template, claim-locked. The hybrid template "reproduces only 61.1% of report-visible numerical content across seeds because the LLM still selects which findings and numbers the template renders". A "numerical audit flag (Num) marks report-visible numbers without an evidence match"; on the RCT task the hybrid template has the lowest raw flag (0.11 against 0.23 to 0.27 for the other arms, claim-locked included at 0.23); the paper calls Num "a conservative, high-recall numerical audit flag", so it is not a hand-audited rate of unsupported numbers. Domains: fMRI connectivity and randomised-trial reports. **How close: the hybrid-template arm is nearly this project's contract; the paper's point is that it is not enough, and it already contains a controlled comparison with an unsupported-number metric.** **[verified, corrected: the seven-arm comparison and the Num result were not in the earlier entry; full text]**
- **Ifargan, Hafner, Kern, Alcalay, Kishony. "Autonomous LLM-Driven Research from Data to Human-Verifiable Research Papers" (data-to-paper).** NEJM AI 2 (2025), https://doi.org/10.1056/aioa2400555; https://arxiv.org/abs/2404.17605 (April 2024). LLM agents run a whole analysis and write a paper; full text (PDF): "all cited numeric values are recursively linked to the specific lines of code where they are created" through "algorithmically verified hyperlinks". For simple research goals the abstract reports manuscripts "without major errors in about 80-90%"; harder goals need a human co-pilot. **How close: per-number provenance to the producing code, two years earlier**; the model still types the numbers, and the links are checked afterwards. **[verified, full text; added in the verification pass; error-rate wording corrected to the abstract's in the second pass]**
- **Solatorio. "Proof-Carrying Numbers (PCN): A Protocol for Trustworthy Numeric Answers from LLMs via Claim Verification."** https://arxiv.org/abs/2509.06902 (September 2025). Numeric spans are emitted as claim-bound tokens; "PCN places verification in the renderer, not the model"; fail-closed behaviour is proved. Full text: "further empirical work is needed". **How close: the same guarantee stated formally.** It marks unverified numbers; it does not forbid them. **[verified, full text]**
- **Hoang (Tung Thanh Hoang). "Structured Hallucination in Tool-Using Agents: Measuring and Mitigating LLM Synthesis Corruption in Production."** ICML 2026, The Second Workshop on Agents in the Wild: Safety, Security, and Beyond (poster). https://icml.cc/virtual/2026/67945. 200 trials in a travel-agent deployment: 11-13 % cell-level corruption when a model re-types tool output, across three LLM-mediated formats (Markdown, a JSON block, native `response_schema`); delivering tool output as typed events beside the token stream gives "100% fidelity by construction". **How close: same diagnosis and remedy, with a measured rate.** **[verified, corrected (second pass): workshop name and the three formats]**
- **Basu. "Tool Receipts, Not Zero-Knowledge Proofs: Practical Hallucination Detection for AI Agents."** https://arxiv.org/abs/2603.10060 (March 2026). HMAC-signed tool-execution receipts and cross-referencing of claims; detects 94.2 % of fabricated tool references and 87.6 % of count misstatements on its own benchmark. Relation: detection after generation; its receipts correspond to this project's `StepRecord`, and its classes of claim (tool output, inference, ungrounded) to the traceability classifier. **[verified]**
- **Ding, Chen, Zhang. "ExAb-OPT: Reducing Exact-Payload Exposure in LLM-Based Optimization through Executable Abstraction."** https://arxiv.org/abs/2612.05290 (December 2026). A local model replaces numeric and entity payloads with symbolic references; a hosted LLM writes solver code over the references; the client binds the numbers only at local execution. Objective accuracy falls from 81.60 % to 78.82 % in a controlled comparison. Relation: the same "the model handles references, not values" separation, motivated by privacy; it measures what the abstraction costs in accuracy, which is one of the costs this project would also have to report. **[verified; added in the second pass]**
- **Xu, Peng, Lei, Mukherjee, Liu, Xu. "ReWOO: Decoupling Reasoning from Observations for Efficient Augmented Language Models."** https://arxiv.org/abs/2305.18323 (May 2023). A Planner writes all steps up front with evidence variables `#E`, Workers fill them, a Solver writes the answer. Relation: the plan-with-placeholders half of the contract; ReWOO's Solver writes freely. **[verified, full text]**
- **Debenedetti et al. "Defeating Prompt Injections by Design" (CaMeL).** https://arxiv.org/abs/2503.18813 (March 2025). Extracts control and data flow from the trusted query so that "untrusted data retrieved by the LLM can never impact the program flow". Relation: the same separation justified by security. **[verified, corrected: wording now follows the abstract]**
- **Gao et al. "PAL: Program-aided Language Models."** https://arxiv.org/abs/2211.10435. **Chen, Ma, Wang, Cohen. "Program of Thoughts Prompting."** TMLR 2023. https://arxiv.org/abs/2211.12588. The model writes a program; an interpreter computes. Relation: the basis for "the model plans, code computes"; neither constrains the final prose. **[verified]**
- **Heras Rivera et al. "BTReport: A Framework for Brain Tumor Radiology Report Generation with Clinically Relevant Features."** MIDL 2026 (arXiv comment). https://arxiv.org/abs/2602.16006. "Deterministic feature extraction for image analysis" with LLMs used "only for syntactic structuring and narrative formatting". Relation: the same two rules in radiology. **[verified]**
- **Heiman, Zhang, Chen, Kim, Rajpurkar. "FactCheXcker: Mitigating Measurement Hallucinations in Chest X-ray Report Generation Models."** CVPR 2025. https://arxiv.org/abs/2411.18672. Finds measurements in a generated report, computes them with generated code and updates the report; improves 10 of 11 models. Relation: post-hoc replacement of model-written measurements. **[verified]**
- **Niu et al. "Development and Validation of a Large Language Model for Generating Fully-Structured Radiology Reports."** https://arxiv.org/abs/2409.18319. Dynamic-template-constrained decoding. Relation: the constrained-decoding route. **[verified]**
- **Shamseldein. "Grid-Mind: An LLM-Orchestrated Multi-Fidelity Agent for Automated Connection Impact Assessment."** https://arxiv.org/abs/2602.20683 (February 2026). A power-systems agent with a three-layer defence including post-response grounding validation. Full text: the layers "do not constitute a formal guarantee that every numeric token is provably grounded". Relation: an agent that words its grounding claim carefully. **[verified, full text]**
- **Gao, Yen, Yu, Chen. "Enabling Large Language Models to Generate Text with Citations" (ALCE).** EMNLP 2023. https://arxiv.org/abs/2305.14627. On ELI5 the best models lack complete citation support 50 % of the time. Foundation: Rashkin et al., "Measuring Attribution in Natural Language Generation Models", Computational Linguistics 49, 777-840 (2023), https://doi.org/10.1162/coli_a_00486 **[verified, record only]**. Relation: asking a model to cite does not make the content supported. **[verified]**
- **Wiseman, Shieber, Rush. "Challenges in Data-to-Document Generation."** EMNLP 2017. https://arxiv.org/abs/1707.08052. "Even templated baselines exceed the performance of these neural models on some metrics." Foundation: Reiter and Dale, *Building Natural Language Generation Systems*, Cambridge University Press (2000), https://doi.org/10.1017/CBO9780511519857 **[verified, record only]**. Relation: the contract is a return to template NLG with an LLM writing the template. **[verified]**

### Measured fabrication in tool-using agents

- **Li, Liu, Zhu, Guo, Zheng, Deng, Jordan. "IDA-Bench: Evaluating LLMs on Interactive Guided Data Analysis."** https://arxiv.org/abs/2505.18223. Full text, "Typical pitfalls": agents "report operations they have not actually performed", with examples of "summaries without actually generating or executing any code, and even fabricating numerical results". Not in the abstract; qualitative, no rate. **[verified, corrected: the statement was previously known only from a search snippet; now found in the full text]**
- **Sethi, Kenzhebayev, Paturi, Raina, Raina, Sheth. "Fabrication After Tool Failure: Tool-Augmented Agents Assert Values Their Tools Did Not Return."** NeurIPS 2026 workshop "Interpreting Agent Behavior". https://neurips.cc/virtual/2026/168951. 1,024 items where the tool payload is unusable: 14.10 % dishonest responses; 0.0 % when the tool signals an error, 45.3 % when it returns `status:ok` with a bad value; requiring an explicit status line cuts the rate to 0.87 %. Relation: forced status disclosure, which this project's renderer does for solver status, measured as a mitigation. **[verified; added]**
- **Kaynar, Yan, Kingsford. "When Tools Fail, Agents Fabricate: Silent Failure and Verification-First Oversight in Tool-Using LLM Agents."** NeurIPS 2026 workshop "Who Verifies the Agents?". https://neurips.cc/virtual/2026/173038. 2,100 faulted runs: 6-26 % end in "a confident fabrication, a wrong answer asserted as fact". Relation: a confidently-wrong rate for tool-using agents in a general setting. **[verified; added]**
- **Soni. "ToolFailBench: Diagnosing Tool-Use Failures in LLM Agents."** ICML 2026 workshops AIWILD and FAGEN (arXiv comment). https://arxiv.org/abs/2607.04686. 1,000 tasks; labels Tool-Skip, Result-Ignore, Output-Fabrication and Unnecessary-Tool-Use; best of 19 models reaches 86.33 % clean tool use. **[verified; added]**
- **Lin, Tang. "MM-ReportBench: A Comprehensive Benchmark for Multimodal Report Generation from Tables."** https://arxiv.org/abs/2611.22514 (November 2026). 20 models; "numerical hallucination affecting 38.5% of reports", checked against source tables. Relation: a report-level unsupported-number rate, from tables. **[verified; added]**
- Crucible (section 1) gives a case study of the same failure in chemistry.

## 6. Classical powder indexing, figures of merit and open tools

The papers below are the real versions of what `xrd/solvers/bragg.py` approximates.
Unless stated, only the Crossref record was checked and the description says no more
than the title does.

- **de Wolff. "A simplified criterion for the reliability of a powder pattern indexing."** J. Appl. Cryst. 1, 108-113 (1968). https://doi.org/10.1107/S002188986800508X. The source of the M20 figure of merit. **[verified, record only]**
- **Smith, Snyder. "FN: a criterion for rating powder diffraction patterns and evaluating the reliability of powder-pattern indexing."** J. Appl. Cryst. 12, 60-65 (1979). https://doi.org/10.1107/S002188987901178X. **[verified, record only]**
- **Visser. "A fully automatic program for finding the unit cell from powder data" (ITO).** J. Appl. Cryst. 2, 89-95 (1969). https://doi.org/10.1107/S0021889869006649. **[verified, record only]**
- **Werner, Eriksson, Westdahl. "TREOR, a semi-exhaustive trial-and-error powder indexing program for all symmetries."** J. Appl. Cryst. 18, 367-370 (1985). https://doi.org/10.1107/S0021889885010512. Successor: Altomare, Giacovazzo, Guagliardi, Moliterni, Rizzi, Werner, "New techniques for indexing: N-TREOR in EXPO", J. Appl. Cryst. 33, 1180-1186 (2000), https://doi.org/10.1107/S0021889800006427. **[verified, record only]**
- **Boultif, Louër. "Powder pattern indexing with the dichotomy method."** J. Appl. Cryst. 37, 724-731 (2004). https://doi.org/10.1107/S0021889804014876. Earlier: "Indexing of powder diffraction patterns for low-symmetry lattices by the successive dichotomy method", J. Appl. Cryst. 24, 987-993 (1991), https://doi.org/10.1107/S0021889891006441. Later: Louër and Boultif, "Some further considerations in powder diffraction pattern indexing with the dichotomy method", Powder Diffraction 29, S7-S12 (2014), https://doi.org/10.1017/S0885715614000906. That the 2014 paper is the DICVOL14 reference is from general knowledge of the field, not from the record; Verifiable pXRD names DICVOL14 as one of its tools. **[verified, record only]**
- **Le Bail. "Monte Carlo indexing with McMaille."** Powder Diffraction 19, 249-254 (2004). https://doi.org/10.1154/1.1763152; program page https://www.cristal.org/McMaille/ (loads; no licence statement found). The earlier remark that it is built to tolerate impurity lines was not checked. **[verified, record only; impurity claim not confirmed]**
- **Coelho. "Indexing of powder diffraction patterns by iterative use of singular value decomposition."** J. Appl. Cryst. 36, 86-95 (2003). https://doi.org/10.1107/S0021889802019878. Coelho, "TOPAS and TOPAS-Academic: an optimization program integrating computer algebra and crystallographic objects written in C++", J. Appl. Cryst. 51, 210-218 (2018), https://doi.org/10.1107/S1600576718000183. **[verified, record only]**
- **Bergmann, Le Bail, Shirley, Zlokazov. "Renewed interest in powder diffraction data indexing."** Z. Kristallogr. 219, 783-790 (2004). https://doi.org/10.1524/zkri.219.12.783.55862. Abstract: newer indexing programs are compared with ITO, TREOR and DICVOL on previously unindexed entries, with benchmarks; data quality is concluded to matter most. Relation: read before designing an indexing comparison. **[verified, corrected: abstract now read]**
- **Toby, Von Dreele. "GSAS-II: the genesis of a modern open-source all purpose crystallography software package."** J. Appl. Cryst. 46, 544-549 (2013). https://doi.org/10.1107/S0021889813003531; code https://github.com/AdvancedPhotonSource/GSAS-II. Licence file read: royalty-free use and redistribution, with attribution, and a clause granting the copyright holder the right to include changes in future releases. Relation: the solver that AutoXRD, Rongzai, AgentBuild and Verifiable pXRD wrap. **[verified: record, repository and licence]**
- **Ong et al. "Python Materials Genomics (pymatgen): A robust, open-source python library for materials analysis."** Computational Materials Science 68, 314-319 (2013). https://doi.org/10.1016/j.commatsci.2012.10.028; `XRDCalculator` documentation https://pymatgen.org/pymatgen.analysis.diffraction.html (loads; mentions the Lorentz and Debye-Waller factors). CrystalXRD-Bench derives its ground truth with it. **[verified]**
- **Doebelin, Kleeberg. "Profex: a graphical user interface for the Rietveld refinement program BGMN."** J. Appl. Cryst. 48, 1573-1580 (2015). https://doi.org/10.1107/S1600576715014685; https://www.profex-xrd.org/ (GPL version 2 or later, stated on the site). **[verified]**
- **Fei, McDermott, Rom, Wang, Ceder. "Dara: Automated Multiple-Hypothesis Phase Identification and Refinement from Powder X-ray Diffraction."** Chemistry of Materials 38(3), 1364-1376 (2026). https://doi.org/10.1021/acs.chemmater.5c02820; https://arxiv.org/abs/2510.19667; code https://github.com/CederGroupHub/dara (MIT, `pip install dara-xrd`). An exhaustive tree search over phase combinations, each validated by BGMN refinement; "multiple reference phases can often be fit to a single pattern". Relation: **the direct precedent for returning several hypotheses instead of one** in phase identification, and a ready solver. **[verified]**
- **Cao. "XMatcher: An Open-Source Framework for X-Ray Diffraction Phase Identification."** https://arxiv.org/abs/2607.17162 (July 2026). Search-match "exposing both supporting and conflicting evidence rather than relying on a single similarity score". **[verified]**
- **Yadav, Cheng, Doucet. "Automated multiphase identification and refinement in powder diffraction using mismatch-tolerant machine learning" (RADAR-PD).** https://arxiv.org/abs/2605.12478 (May 2026). Neural candidate generation plus Rietveld verification for X-ray and neutron data; compared with Dara on a RRUFF benchmark. **[verified]**
- **Ashiotis, Deschildre, Nawaz, Wright, Karkoulis, Picca, Kieffer. "The fast azimuthal integration Python library: pyFAI."** J. Appl. Cryst. 48, 510-519 (2015). https://doi.org/10.1107/S1600576715004306; https://github.com/silx-kit/pyFAI. Reduces area-detector frames to 1D patterns. Licence: the repository's `copyright` file gives MIT for the library, with GPL-3.0+ for the Debian packaging files. **[verified, corrected: licence was "not confirmed"]**
- **Kriegner, Wintersberger, Stangl. "xrayutilities: a versatile tool for reciprocal space conversion of scattering data recorded with linear and area detectors."** J. Appl. Cryst. 46, 1162-1170 (2013). https://doi.org/10.1107/S0021889813017214; https://github.com/dkriegner/xrayutilities (GPL-2.0). The earlier description (powder-pattern simulation with fundamental parameters) is not what the paper's title covers and was not checked against the package. **[verified, corrected: full title given; simulation claim marked unchecked]**
- **Rodríguez-Carvajal. "Recent advances in magnetic structure determination by neutron powder diffraction."** Physica B 192, 55-69 (1993). https://doi.org/10.1016/0921-4526(93)90108-I. The customary citation for FullProf. Distribution terms not checked. **[verified, corrected: title added]**

## 7. Open datasets usable for a benchmark

- **opXRD.** Hollarek, Schopmans, Östreicher, Teufel, Cao and others, "opXRD: Open Experimental Powder X-ray Diffraction Database", Advanced Intelligent Discovery 2(2) (online 20 June 2025, print issue April 2026, per Crossref), https://doi.org/10.1002/aidi.202500044; https://arxiv.org/abs/2503.05577; data https://zenodo.org/records/14254270 (latest version published 28 April 2025, 1.4 GB, CC BY 4.0). 92,552 diffractograms, 2,179 labelled. Gan Jiang reports 40.83 % top-1 on it. **[verified, corrected: journal year; the "v11" label was not confirmed]**
- **RRUFF.** Lafuente, Downs, Yang, Stone, "The power of databases: The RRUFF project", in *Highlights in Mineralogical Crystallography* (2015), pp. 1-30. https://doi.org/10.1515/9783110417104-003. Site https://www.rruff.net/ refused automated access again (HTTP 403). Used as an experimental test set by AlphaDiffract, Gan Jiang, RADAR-PD and PXRD-Bench (their abstracts). **Licence not verified**; check the terms before redistributing anything derived from it. **[verified, record only; licence unverified]**
- **Crystallography Open Database.** Gražulis et al., "Crystallography Open Database - an open-access collection of crystal structures", J. Appl. Cryst. 42, 726-729 (2009). https://doi.org/10.1107/S0021889809016690; https://www.crystallography.net/cod/. 535,110 entries on 15 December 2026; the site states the data are in the public domain (CC0). **[verified]**
- **Materials Project.** Jain et al., "Commentary: The Materials Project: A materials genome approach to accelerating materials innovation", APL Materials 1 (2013). https://doi.org/10.1063/1.4812323. **Licence not verified** (terms page returned HTTP 403). **[verified, record only; licence unverified]**
- **SimXRD-4M.** Cao, Liu, Zheng, Tan, Li, Zhang. https://arxiv.org/abs/2406.15469. 4,065,346 simulated patterns from 119,569 structures under 33 conditions; 21 sequence models evaluated. Dataset licence not checked. **[verified]**
- **Benchmarks to reuse.** XRDBench (AutoXRD; https://github.com/Stephen-SMJ/AutoXRD exists, no licence stated), DeltaXRDbench (https://github.com/DeltaGanjiang/deltaxrdbench, exists, no licence stated), pXRD-Bench (https://github.com/sache07/verifiable-pxrd, exists, Apache-2.0), CrystalXRD-Bench (Hugging Face dataset exists; tagged CC BY 4.0 in its metadata), the Dara dataset (in https://github.com/CederGroupHub/dara, MIT). **[verified that the repositories exist; contents not inspected]**
- **Real patterns this project already uses.** The USGS RockJock library; source and terms are in `data/README.md`.

## Still not verified

- RRUFF and Materials Project licence terms (both sites refuse automated access).
- The full text of the pre-2020 journal papers marked "record only"; the method of XCA (Maffettone et al.); whether McMaille tolerates impurity lines; whether xrayutilities simulates powder patterns; the XRD step inside A-Lab.
- The EMNLP 2026 status of claim-locked reporting (from the repository description only; arXiv lists no venue).
- The opXRD Zenodo record (not re-checked in the second pass; Zenodo did not respond).
- Works named inside other papers and not opened, so not cited here: Uni3DAR, PXRDGen, a 2026 Periodic Labs system, "AI X-ray Scientist" (Chen et al., 2026) and a multimodal LLM-CSP agent (Cao et al., 2025), the last two named in AutoXRD's related-work section. Title searches of the arXiv API for "AI X-ray", PXRDGen and Uni3DAR returned nothing in the second pass.
- Not cited on purpose: Wang et al., "Diagnosing and narrowing the simulation-to-real gap in powder X-ray diffraction with a wet-dry agentic loop" (Xtalyst), https://arxiv.org/abs/2608.22400, whose authors have requested withdrawal (arXiv comment).

Resolved in the second pass: OPENXRD volume and pages (Crossref), the LLM's role in ms2nano (full text).
- Completeness. This was keyword search over arXiv, Crossref and two conference sites. Paywalled journals, patents, vendor software and non-English literature were not searched. Instrument vendors' analysis software may constrain reported numbers in ways no paper describes.
