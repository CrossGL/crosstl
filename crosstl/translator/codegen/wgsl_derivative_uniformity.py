"""Derivatives and implicit samples under a condition in WGSL output.

WGSL refuses ``textureSample``, ``dpdx`` and the other operations that take a derivative where the neighbouring
invocations may not all arrive (section 15.2, the ``derivative_uniformity`` diagnostic, an error by default). GLSL,
HLSL, Metal and SPIR-V accept such a program and leave the value of the derivative undefined. Shaders rely on it, for
example for a shadow map that only the lit side samples, so a module that may contain one switches the diagnostic off.
"""

from __future__ import annotations

import re

__all__ = ["DERIVATIVE_UNIFORMITY_DIRECTIVE", "takes_conditional_derivatives"]

DERIVATIVE_UNIFORMITY_DIRECTIVE = "diagnostic(off, derivative_uniformity);"

_FUNCTION = re.compile(r"\bfn\s+(\w+)\s*\(")
_DERIVATIVE = re.compile(
    r"\b(?:textureSample|textureSampleBias|textureSampleCompare|(?:dpdx|dpdy|fwidth)(?:Coarse|Fine)?)\s*\("
)
_BRANCH = re.compile(r"\b(?:if|for|while|loop|switch)\b|&&|\|\|")


def takes_conditional_derivatives(lines) -> bool:
    """Whether a function in ``lines`` of WGSL takes a derivative, itself or in a call, after its first branch."""
    text = "\n".join(lines)
    if "@fragment" not in text or not _DERIVATIVE.search(text):
        return False
    starts = list(_FUNCTION.finditer(text))
    ends = [start.start() for start in starts[1:]] + [len(text)]
    bodies = {
        start.group(1): text[start.end() : end] for start, end in zip(starts, ends)
    }
    taking = {name for name, body in bodies.items() if _DERIVATIVE.search(body)}
    pending = True
    while pending:
        call = re.compile(rf"\b(?:{'|'.join(map(re.escape, taking))})\s*\(")
        found = {name for name, body in bodies.items() if call.search(body)} - taking
        taking |= found
        pending = bool(found)
    call = re.compile(
        rf"{_DERIVATIVE.pattern}|\b(?:{'|'.join(map(re.escape, taking))})\s*\("
    )
    for name in taking:
        branch = _BRANCH.search(bodies[name])
        if branch and call.search(bodies[name], branch.end()):
            return True
    return False
