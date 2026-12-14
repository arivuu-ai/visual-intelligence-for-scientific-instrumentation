"""SEM vocabulary for the numeric-claim classifier (`core.traceability`).

Dimensions: nm (sizes), px (lengths in the image), count, frac (fractions
between 0 and 1) and pct (a percentage written in free text). The solvers
report fractions, so a percentage in a model's own prose is only backed when
it repeats one from a solver's reason string.

Not expressible here: the metadata pixel size and declared bar length are task
constants that differ per case, and `ClaimRules.constants` is fixed per
domain. They are backed only when a report cites them from a solver field.
Micrometre values are not matched against nm fields either.
"""

from __future__ import annotations

from dataclasses import fields

from ..core.traceability import ClaimRules
from .tools import Calibration, Segmentation
from .types import SizeDistribution

_LEAVES = [f.name for cls in (Calibration, Segmentation, SizeDistribution) for f in fields(cls)]
_ARGS = {"min_diameter_px": "px", "resolution_limit_px": "px", "min_particles": "count", "threshold_offset": "frac",
         "split_neck_ratio": "frac"}  # fmt: skip


def _dim(leaf: str) -> str | None:
    for suffix, dim in (("_nm", "nm"), ("_px", "px"), ("_fraction", "frac")):
        if leaf.endswith(suffix):
            return dim
    return "count" if leaf.startswith("n_") else None


CLAIMS = ClaimRules(
    field_dims={leaf: d for leaf in _LEAVES if (d := _dim(leaf))}
    | _ARGS
    | {"pixel_size_nm": "nm_per_px", "implied_pixel_size_nm": "nm_per_px"},
    kinds={"size": "nm", "pixels": "px", "scale": "nm_per_px", "fraction": "frac", "percentage": "pct"},
    units=(
        (r"nm\s?/\s?px\b|nm per pixel", "nm_per_px"),
        (r"nm\b|nanomet(?:er|re)s?\b", "nm"),
        (r"px\b|pixels?\b", "px"),
        (r"%|per\s?cent\b", "pct"),
    ),
    cues=(
        ("size", r"diameters?|\bsizes?\b|median|\bmean\b|deciles?|percentiles?|standard deviation|scale bar"),
        ("scale", r"pixel size"),
        ("fraction", r"fractions?|\bshare\b|proportion"),
    ),
    count_nouns=(
        "particles?|grains?|blobs?|objects?|regions?|features?|spots?|spheres?|beads?|crystallites?|"
        "nanoparticles?|agglomerates?|groups?"
    ),
    list_units=r"nm|nanomet\w+|px|pixels?",
    # The digits of d10 / d50 / d90 name a percentile; written with a space they would read as a number.
    notation=(("percentile", r"(?i)\bd\s?-?\s?(10|50|90)\b"), ("percentile", r"(?i)\b(10|50|90)\s?th\b")),
    legacy_notation=(r"\bd\s?-?\s?(?:10|50|90)\b",),
)
