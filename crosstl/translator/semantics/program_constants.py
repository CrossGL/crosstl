"""HLSL's loose program constants, gathered into the constant buffer they belong to.

A module variable without ``static`` is a member of HLSL's implicit ``$Globals`` constant buffer, whose value the host
sets. The importer marks such a variable ``@hlsl_program_constant``, which HLSL and Slang output write as they found
it, GLSL output as a plain uniform and Metal output as a block of its own. SPIR-V and WGSL have no loose constants:
their generators declared a private variable nothing ever wrote, so every read gave zero.

:func:`gather_program_constants` declares one ``cbuffer`` with these variables as members, in the order of the source
and with HLSL's constant buffer layout, as DXC does. The members keep their names, so references stay as they are.
"""

from __future__ import annotations

from .. import ast as A
from .compute_entry_values import _global_names, _unique
from .uniform_variables import literal_counts

__all__ = ["gather_program_constants"]

TARGETS = frozenset({"vulkan", "spirv", "wgsl"})
_MARK = "hlsl_program_constant"


def _is_program_constant(node) -> bool:
    return isinstance(node, A.VariableNode) and any(
        str(getattr(attribute, "name", "")).lower() == _MARK
        for attribute in getattr(node, "attributes", None) or []
    )


def gather_program_constants(program, target) -> None:
    """Declare the ``@hlsl_program_constant`` variables of ``program`` as one constant buffer for ``target``."""
    if str(target or "").lower() not in TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return
    variables = [
        item
        for item in getattr(program, "global_variables", None) or []
        if _is_program_constant(item)
    ]
    if not variables:
        return
    members = []
    for variable in variables:
        program.global_variables.remove(variable)
        literal_counts(variable.var_type)
        attributes = [
            attribute
            for attribute in variable.attributes
            if str(getattr(attribute, "name", "")).lower() != _MARK
        ]
        members.append(
            A.StructMemberNode(variable.name, variable.var_type, attributes=attributes)
        )
    block = A.StructNode(
        _unique("Globals", _global_names(program)),
        members,
        attributes=[
            A.AttributeNode("buffer_layout", [A.IdentifierNode("hlsl_cbuffer")])
        ],
    )
    block.is_cbuffer = True
    block.source_location = getattr(variables[0], "source_location", None)
    program.cbuffers = [block, *(getattr(program, "cbuffers", None) or [])]
