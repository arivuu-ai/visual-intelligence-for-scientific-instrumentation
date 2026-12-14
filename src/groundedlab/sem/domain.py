"""The SEM particle-sizing domain.

Importing this module registers the domain as "sem".
"""

from __future__ import annotations

import io
from dataclasses import fields
from typing import Any

import numpy as np

from ..core.contract import Report, available_fields
from ..core.domain import Domain, FreeTool, Tool, register
from ..core.records import to_jsonable
from . import tools
from .bench import BENCHMARK, SemAnswer
from .claims import CLAIMS
from .prompts import PROMPTS, field_menu
from .tools import Calibration, Segmentation
from .types import SemImage, SizeDistribution

STATUSES = ("measured", "ambiguous", "abstain")

# check_calibration's tolerance is deliberately not a planner argument.
TOOLS = (
    Tool(
        "check_calibration",
        tools.check_calibration,
        "measures the drawn scale bar in pixels and compares it with the metadata",
        returns=Calibration,
    ),
    Tool(
        "segment_particles",
        tools.segment_particles,
        "finds the particles in the raw image, splitting those that touch",
        bounds={
            "threshold_offset": (float, -0.1, 0.1),
            "min_diameter_px": (float, 3.0, 20.0),
            "split_neck_ratio": (float, 0.7, 0.95),
        },
        returns=Segmentation,
    ),
    Tool(
        "size_distribution",
        tools.size_distribution,
        "computes size statistics of the whole particles of a segmentation and decides whether they can be trusted",
        bounds={
            "min_diameter_px": (float, 4.0, 20.0),
            "min_particles": (int, 20, 200),
            "resolution_limit_px": (float, 8.0, 20.0),
        },
        refs={"particles": Segmentation},
        returns=SizeDistribution,
    ),
)

_OUTPUTS = (Calibration, Segmentation, SizeDistribution)
_LEAVES = [f.name for cls in _OUTPUTS for f in fields(cls)] + [a for t in TOOLS for a in t.bounds]
# Units by the suffix of the field name. Fractions are printed as they are: a
# percent sign would need the value rescaled, and the renderer transforms nothing.
UNITS = {leaf: f" {leaf[-2:]}" for leaf in _LEAVES if leaf.endswith(("_nm", "_px"))} | {
    "pixel_size_nm": " nm/px",
    "implied_pixel_size_nm": " nm/px",
}
TEXT_FIELDS = frozenset(f.name for cls in _OUTPUTS for f in fields(cls) if f.type in ("str", str))
INTEGER_FIELDS = frozenset(f.name for cls in _OUTPUTS for f in fields(cls) if f.type in ("int", int)) | {
    "min_particles"
}

_NUMBER = {"type": ["number", "null"]}
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": list(STATUSES)},
        "particle_count": {"type": ["integer", "null"], "description": "Particles wholly inside the field."},
        "median_diameter_nm": _NUMBER,
        "d10_nm": _NUMBER,
        "d90_nm": _NUMBER,
        "report": {"type": "string", "description": "Short prose report for a scientist."},
    },
    "required": ["status", "particle_count", "median_diameter_nm", "d10_nm", "d90_nm", "report"],
    "additionalProperties": False,
}


def _caption(image: SemImage) -> str:
    bar = f"{image.scale_bar_nm:g} nm" if image.scale_bar_nm else "not declared"
    return f"Metadata: pixel size {image.pixel_size_nm:.4g} nm per pixel; scale bar {bar}."


def render_png(image: SemImage) -> bytes:
    """The micrograph with its info strip, and under it a caption band with the
    two metadata values: the only per-case text channel to a model."""
    from PIL import Image, ImageDraw, ImageFont

    px = image.pixels
    if px.dtype != np.uint8:
        lo, hi = np.percentile(px, [0.1, 99.9])
        px = np.clip((px.astype(float) - lo) / max(float(hi - lo), 1e-12) * 255, 0, 255).astype(np.uint8)
    band = 30
    canvas = Image.new("L", (px.shape[1], px.shape[0] + band), 255)
    canvas.paste(Image.fromarray(px), (0, 0))
    ImageDraw.Draw(canvas).text((6, px.shape[0] + 6), _caption(image), fill=0, font=ImageFont.load_default(size=15))
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


def _numbers(args: dict[str, Any], names: tuple[str, ...]) -> dict[str, float]:
    return {k: float(args[k]) for k in names if k in args}


_SEG_ARGS = ("threshold_offset", "min_diameter_px", "split_neck_ratio")


def _free_metadata(image: SemImage, args: dict[str, Any]) -> Any:
    return {"pixel_size_nm": image.pixel_size_nm, "declared_scale_bar_nm": image.scale_bar_nm}


def _free_calibration(image: SemImage, args: dict[str, Any]) -> Any:
    return to_jsonable(tools.check_calibration(image))


def _free_segment(image: SemImage, args: dict[str, Any]) -> Any:
    seg = tools.segment_particles(image, **_numbers(args, _SEG_ARGS))
    whole = sorted(p.equivalent_diameter_px for p in seg.particle_set.particles if not p.touches_border)
    return to_jsonable(seg) | {"whole_particle_diameters_px": [round(d, 2) for d in whole]}


def _free_distribution(image: SemImage, args: dict[str, Any]) -> Any:
    seg = tools.segment_particles(image, **_numbers(args, _SEG_ARGS[:1] + _SEG_ARGS[2:]))
    kw = _numbers(args, ("min_diameter_px", "resolution_limit_px"))
    if "min_particles" in args:
        kw["min_particles"] = int(args["min_particles"])
    return to_jsonable(tools.size_distribution(image, seg, **kw))


def _schema(name: str, description: str, **properties: str) -> dict[str, Any]:
    props = {k: {"type": "number", "description": v} for k, v in properties.items()}
    return {
        "name": name,
        "description": description,
        "input_schema": {"type": "object", "properties": props, "additionalProperties": False},
    }


_SEG_DOC = {
    "threshold_offset": "Shift of the threshold in units of local contrast. Default 0.",
    "split_neck_ratio": "Higher cuts touching particles apart more readily. Default 0.9.",
}
FREE_TOOLS = (
    FreeTool(
        _schema("read_metadata", "Pixel size (nm per pixel) and declared scale bar length (nm) from the file header."),
        _free_metadata,
    ),
    FreeTool(
        _schema(
            "check_calibration",
            "Measure the drawn scale bar in the raw image (not the picture you see) in pixels and "
            "compare it with the metadata. Returns the bar length and a verdict.",
        ),
        _free_calibration,
    ),
    FreeTool(
        _schema(
            "segment_particles",
            "Segment bright particles in the raw image. Returns counts, diagnostics and the equivalent "
            "circular diameters in pixels of the particles not cut by the frame.",
            min_diameter_px="Smaller regions are dropped. Default 4.",
            **_SEG_DOC,
        ),
        _free_segment,
    ),
    FreeTool(
        _schema(
            "size_distribution",
            "Segment and compute size statistics in nm (count, mean, median, d10, d90 with standard "
            "errors), with diagnostics and a status saying whether they can be trusted.",
            min_diameter_px="Smaller particles are left out of the statistics. Default 6.",
            min_particles="Fewer whole particles than this is at best ambiguous. Default 30.",
            resolution_limit_px="Diameter under which a particle is too small to size. Default 10.",
            **_SEG_DOC,
        ),
        _free_distribution,
    ),
)


def _optional(value: Any, kind: type = float) -> Any:
    return None if value is None else kind(value)


def parse_answer(data: dict[str, Any], traceable: list[str]) -> SemAnswer:
    return SemAnswer(
        status=data["status"],
        text=data["report"],
        traceable_values=traceable,
        count=_optional(data["particle_count"], int),
        median_nm=_optional(data["median_diameter_nm"]),
        d10_nm=_optional(data["d10_nm"]),
        d90_nm=_optional(data["d90_nm"]),
    )


def report_answer(report: Report) -> SemAnswer:
    """The answer is the last size_distribution step. Without one nothing was
    measured, whatever the other steps returned."""
    outputs = (r.output for r in reversed(report.records))
    dist = next((o for o in outputs if isinstance(o, SizeDistribution)), None)
    flat = available_fields(list(report.records))
    answer = SemAnswer(
        status=dist.status if dist else "abstain",
        text=report.text,
        traceable_values=[str(flat[k]) for k in report.used_fields],
        traceable_fields={k: flat[k] for k in report.used_fields},
    )
    if dist and dist.status != "abstain":
        answer.count, answer.median_nm = dist.n_used, dist.median_diameter_nm
        answer.d10_nm, answer.d90_nm = dist.d10_nm, dist.d90_nm
    return answer


SEM = register(
    Domain(
        name="sem",
        tools=TOOLS,
        units=UNITS,
        statuses=STATUSES,
        committed=frozenset({"measured"}),
        no_status="no size distribution step was run",
        # Nothing numeric and not the file name: either could carry the answer.
        summary=lambda image: {
            "kind": "sem_micrograph",
            "scale_bar": "declared in metadata" if image.scale_bar_nm else "not declared in metadata",
        },
        render_image=render_png,
        prompts=PROMPTS,
        field_menu=field_menu,
        answer_schema=ANSWER_SCHEMA,
        parse_answer=parse_answer,
        report_answer=report_answer,
        benchmark=BENCHMARK,
        free_tools=FREE_TOOLS,
        claims=CLAIMS,
        text_fields=TEXT_FIELDS,
        integer_fields=INTEGER_FIELDS,
    )
)
