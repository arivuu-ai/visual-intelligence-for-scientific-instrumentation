"""Generic record types shared by the contract, the model systems and the benchmark."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass
class StepRecord:
    """Provenance for one executed plan step."""

    step_id: str
    tool: str
    args: dict[str, Any]
    output: Any
    flat: dict[str, Any] = field(default_factory=dict)


@dataclass
class Answer:
    """What a system under test returns for one case.

    A domain may use its own answer class with more fields (the structured result
    its scorer needs); the core reads only the four attributes below.
    """

    status: str
    text: str
    traceable_values: list[str]  # formatted numbers backed by a solver record
    # The same values keyed by solver field name, when known: makes matching unit-aware.
    traceable_fields: dict[str, Any] | None = None


@dataclass(frozen=True)
class Case:
    """One benchmark case. `sample` and `truth` are opaque to the core."""

    name: str  # opaque: must not carry the answer
    tier: str
    sample: Any
    truth: Any
    meta: dict[str, Any] = field(default_factory=dict)  # copied into the result row


def has_status(output: Any) -> bool:
    """Outputs with `status` and `reason` get a renderer-written status line."""
    return hasattr(output, "status") and hasattr(output, "reason")


def to_jsonable(obj: Any) -> Any:
    if hasattr(obj, "__dataclass_fields__"):
        return to_jsonable(asdict(obj))
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj
