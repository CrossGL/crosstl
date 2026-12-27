"""Initializers of workgroup variables, which only Metal and one extension of GLSL have.

Workgroup memory holds unspecified values until an invocation writes it, so no other target takes an initializer
there. :func:`settle_workgroup_initializers` decides what becomes of one:

* HLSL source: DXC ignores the initializer of a ``groupshared`` variable ("Initializer of external global will be
  ignored"), so it is left out.
* A zero, which GLSL writes as ``{}`` with ``GL_EXT_null_initializer``: WGSL's workgroup memory is zero at the start of
  every workgroup, so WGSL output leaves it out, and GLSL output keeps GLSL's form.
* Anything else is refused. Output without the value, or with a private variable in place of the shared one, would
  compile and compute something else.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic

__all__ = ["WorkgroupInitializerError", "settle_workgroup_initializers"]

_WORKGROUP = frozenset({"groupshared", "shared", "threadgroup", "workgroup"})
_KEEPS = frozenset({"metal", "cgl", "crossgl"})
_HLSL = frozenset({"directx", "hlsl"})
_GLSL = frozenset({"opengl", "glsl"})


class WorkgroupInitializerError(TranslationDiagnostic):
    """A workgroup variable with an initial value, which the target's workgroup memory cannot have."""

    code = CODE_PREFIX + "workgroup-initializer-unsupported"

    def __init__(self, variable, target):
        self.source_location = getattr(variable, "source_location", None)
        super().__init__(
            f"the workgroup variable '{variable.name}' has an initial value, and workgroup memory of {target} has "
            "none; assign it in one invocation and wait at a barrier",
            target=target,
        )


def settle_workgroup_initializers(program, source, target) -> None:
    """Leave out, keep or refuse the initial values of the workgroup variables of ``program``."""
    source, target = (str(name or "").lower() for name in (source, target))
    if target in _KEEPS and source not in _HLSL:
        return
    of_the_program = set(map(id, program.global_variables or ()))
    for node in program.walk():
        if not _is_initialized_workgroup_memory(node):
            continue
        zero = id(node) in of_the_program and _is_zero(node.initial_value)
        if source in _HLSL or zero and target == "wgsl":
            node.initial_value = None
        elif zero and source in _GLSL and target in _GLSL:
            node.initial_value = A.ArrayLiteralNode([])
        else:
            raise WorkgroupInitializerError(node, target)


def _is_initialized_workgroup_memory(node) -> bool:
    if not isinstance(node, A.VariableNode) or node.initial_value is None:
        return False
    qualifiers = {str(name).lower() for name in node.qualifiers or ()}
    declared = node.var_type
    while isinstance(declared, A.ArrayType):
        declared = declared.element_type
    if isinstance(declared, (A.PointerType, A.ReferenceType)):
        return False
    return bool(qualifiers & _WORKGROUP) and not str(declared).endswith(("*", "&"))


def _is_zero(value) -> bool:
    if isinstance(value, A.ArrayLiteralNode):
        return all(map(_is_zero, value.elements))
    return isinstance(value, A.LiteralNode) and not value.value
