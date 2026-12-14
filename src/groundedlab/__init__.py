"""Solver-grounded reporting for scientific instruments.

`core` holds the instrument-agnostic contract, traceability metric, model systems
and benchmark runner; each instrument is a `Domain` in its own subpackage.
"""

from .core.domain import Domain, get_domain, register

__all__ = ["Domain", "get_domain", "register"]
