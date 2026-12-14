"""The XRD sentences of the prompts, and the narration field menu.

The scaffolding around them is in `core.vlm`.
"""

from __future__ import annotations

from ..core.domain import Prompts

TASK = (
    "The image is a powder X-ray diffraction pattern (intensity against diffraction "
    "angle 2θ in degrees, Cu Kα1, wavelength 1.540598 Å). The sample is expected to be "
    "a single cubic phase. Determine the peak positions, the Bravais lattice type "
    "(P, I or F) and the lattice parameter a in Å. Use status 'indexed' when one cell "
    "is clearly best, 'ambiguous' when two cells fit equally well (list both), and "
    "'abstain' when the pattern cannot be indexed as cubic."
)

PLAN_INTRO = (
    "The image is a powder X-ray diffraction pattern: intensity against diffraction angle "
    "2θ in degrees, measured with Cu Kα1 radiation. The sample is expected to be a single "
    "cubic phase, and the aim is its Bravais lattice type and lattice parameter."
)

PLAN_GUIDANCE = (
    "The usual plan is a find_peaks step followed by an index_cubic step that refers to it, "
    "and the defaults suit a clean pattern with sharp, well-separated lines. Use the image "
    "to judge whether this pattern calls for something else: a higher min_snr if the "
    "background is noisy enough to throw up spurious peaks, a lower one if real lines look "
    "weak, a wider tol_deg only if the lines are visibly broad."
)

# Per-status text for the narration prompt: (outcome, guidance).
STATUS_GUIDANCE = {
    "indexed": (
        "the indexing settled on a single cubic cell.",
        "Open with the conclusion: the centring type and the lattice parameter with its "
        "standard error. Then say why the assignment deserves confidence, which is a matter "
        "of how many peaks the cell accounts for, how closely calculated positions match "
        "observed ones, and whether any reflection the cell allows is absent from the data. "
        "If lower-ranked candidates were returned, a clause on why they lose (they would "
        "require reflections that are not observed, or they fit less closely) tells the "
        "reader more than listing them. Close with the caveat a careful reader would want: "
        "the standard error measures the internal consistency of the fit and does not "
        "include systematic effects such as sample displacement or an instrument offset.",
    ),
    "ambiguous": (
        "the leading candidate cells account for the same peaks equally well, and the "
        "solver could not choose between them.",
        "Say in the opening sentence that the pattern does not determine a unique cell, and "
        "present the leading cell and the alternative on an equal footing, each with its "
        "centring type and lattice parameter, without implying that the order means "
        "anything. Then give the reader what they most need. Explain why the cells cannot "
        "be told apart: centring types are distinguished by which reflections are "
        "systematically absent, and over a limited angular range a smaller cell of "
        "different centring can produce the same sequence of line positions as a larger "
        "one. Explain what would break the tie: a scan to higher angle, where the cells "
        "stop predicting the same lines; longer counting to search for a weak reflection "
        "that only the less restrictive cell allows; or independent knowledge such as the "
        "density or the expected structure type. Do not soften the ambiguity into a "
        "preference.",
    ),
    "abstain": (
        "the solver declined to report a cubic cell.",
        "State the abstention plainly at the start and give the solver's reason through its "
        "placeholder. Report what the peak search did find. Then help the reader decide "
        "what to do next: name the likely explanations (too few peaks above the noise to "
        "constrain a cell, a phase of lower symmetry, more than one phase, or spurious "
        "peaks) and the measurement or comparison that would show which applies. Do not "
        "suggest a cell. An abstention that is clearly explained is a result in its own "
        "right, and a forced cell would give a lattice parameter with no physical meaning.",
    ),
    "none": (
        "no indexing step was run, so only the peak search can be reported.",
        "Report what the peak search found and say plainly that no cell was sought, so the "
        "reader does not mistake the report for a failed indexing.",
    ),
}

# Flattened field leaf -> (meaning with unit, recommended format spec).
_CELL_FIELDS = {
    "lattice": ("centring type as a letter (P primitive, I body-centred, F face-centred)", ""),
    "a": ("lattice parameter, in angstrom", ".4f"),
    "a_stderr": ("standard error of that lattice parameter from the fit, in angstrom", ".2g"),
    "rms_residual": (
        "root-mean-square difference between observed and calculated peak positions, "
        "in degrees of diffraction angle",
        ".2g",
    ),
    "n_observed": ("number of observed peaks this cell accounts for", ""),
    "n_missing": (
        "number of reflections this cell allows inside the measured range that have no "
        "observed peak",
        "",
    ),
}


def field_menu(available_fields: list[str], status: str) -> list[tuple[str, str, str]]:
    """The fields worth narrating for this status, as (name, format spec, meaning)."""
    names = set(available_fields)
    menu: list[tuple[str, str, str]] = []
    for name in sorted(names):
        step, _, leaf = name.rpartition(".")
        if leaf == "noise_sigma":  # a find_peaks step
            n = sum(f"{step}.peaks.{i}.two_theta" in names for i in range(len(names)))
            menu.append((f"{step}.peaks.count", "", "number of peaks found"))
            if n:
                where = "position of the {} peak, in degrees of diffraction angle"
                menu.append((f"{step}.peaks.0.two_theta", ".2f", where.format("lowest-angle")))
            if n > 1:
                last = f"{step}.peaks.{n - 1}.two_theta"
                menu.append((last, ".2f", where.format("highest-angle")))
            noise = "noise level (standard deviation), in the intensity units of the pattern"
            menu.append((name, ".2g", noise))
            menu.append((f"{step}.wavelength", ".4f", "X-ray wavelength, in angstrom"))
        elif name.endswith(".candidates.count"):  # an index_cubic step
            cells = 0
            while f"{step}.{cells}.a" in names:
                second = "the alternative" if status == "ambiguous" else "the runner-up"
                rank = ("the leading cell", second)[cells] if cells < 2 else "a lower-ranked cell"
                for field, (meaning, spec) in _CELL_FIELDS.items():
                    menu.append((f"{step}.{cells}.{field}", spec, f"{rank}: {meaning}"))
                cells += 1
            if cells > 1:
                menu.append((name, "", "number of candidate cells the indexing returned"))
            reason = step.removesuffix("candidates") + "reason"
            if status != "indexed" and reason in names:  # empty when a cell was chosen
                menu.append((reason, "", "the solver's own statement of why it did not commit"))
    return menu


PROMPTS = Prompts(
    task=TASK,
    plan_intro=PLAN_INTRO,
    plan_guidance=PLAN_GUIDANCE,
    example_ids=("peaks", "index"),
    report="a powder X-ray diffraction report for a materials scientist",
    analysis="A peak search and a cubic indexing have already been run",
    unit_note="Å after lengths and ° after angles",
    voice="a careful crystallographer",
    status_guidance=STATUS_GUIDANCE,
    excluded_notation=(
        'the usual symbol for the diffraction angle (write "diffraction angle")',
        "the name of the radiation line",
        "Miller indices",
    ),
    things="cells",
    image_word="plot",
)
