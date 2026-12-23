"""Typed refusal for constructs the OpenCL C emitter cannot lower.

The emitter refuses as soon as it meets a construct it has no faithful OpenCL C 3.0 spelling for, so a translation
either compiles to the program the CrossGL source describes or raises :class:`OpenCLLoweringRefused` naming the
construct; it never writes a placeholder.
"""

from __future__ import annotations

from ..diagnostics import CODE_PREFIX
from .lowering_refusals import LoweringRefused

__all__ = ["OpenCLLoweringRefused", "refuse"]


class OpenCLLoweringRefused(LoweringRefused):
    """One or more constructs in a program have no faithful OpenCL C lowering."""

    target_name = "opencl"
    label = "OpenCL C"
    code = f"{CODE_PREFIX}opencl-lowering-unsupported"


def refuse(reason: str):
    """Raise :class:`OpenCLLoweringRefused` for one construct, described by ``reason``."""
    raise OpenCLLoweringRefused([reason])
