"""The ``uint`` lane, mask, delta and cluster-size operands of the GLSL subgroup built-ins.

GL_KHR_shader_subgroup declares these operands ``uint``: ``subgroupBroadcast(T value, uint id)``,
``subgroupShuffle(T value, uint id)``, ``subgroupShuffleXor(T value, uint mask)``,
``subgroupClusteredAdd(T value, uint clusterSize)`` and the others in :data:`SUBGROUP_UINT_OPERANDS`. Desktop GLSL
from 4.00 converts an ``int`` argument to ``uint`` while it resolves the overload (GLSL 4.60 section 4.1.10), but
GLSL ES has no implicit conversions (ESSL 3.20 section 4.1.10), so the signed lane index of HLSL's
``WaveReadLaneAt`` or Slang's ``WaveShuffle`` matched no overload there (glslang: ``'subgroupShuffle' : no matching
overloaded function found``).

:func:`subgroup_call_operands` writes such an operand as a ``uint``: a non-negative integer literal with the ``u``
suffix, which keeps ``subgroupBroadcast``'s id a constant expression, and any other signed value as
``uint(value)``, the value the implicit conversion gives.
"""

from __future__ import annotations

__all__ = ["SUBGROUP_UINT_OPERANDS", "subgroup_call_operands"]

_CLUSTERED_OPERATIONS = ("Add", "Mul", "Min", "Max", "And", "Or", "Xor")

# Built-in name -> the argument positions GL_KHR_shader_subgroup (and GL_KHR_shader_subgroup_rotate) declare uint.
SUBGROUP_UINT_OPERANDS = {
    "subgroupBroadcast": (1,),
    "subgroupShuffle": (1,),
    "subgroupShuffleXor": (1,),
    "subgroupShuffleUp": (1,),
    "subgroupShuffleDown": (1,),
    "subgroupQuadBroadcast": (1,),
    "subgroupBallotBitExtract": (1,),
    "subgroupRotate": (1,),
    "subgroupClusteredRotate": (1, 2),
    **{f"subgroupClustered{operation}": (1,) for operation in _CLUSTERED_OPERATIONS},
}


def subgroup_call_operands(codegen, builtin, arguments):
    """The rendered arguments of a call of the GLSL built-in ``builtin``, its ``uint`` operands written as uint."""
    positions = SUBGROUP_UINT_OPERANDS.get(builtin, ())
    rendered = []
    for index, argument in enumerate(arguments):
        if index in positions and _signed(codegen, argument):
            rendered.append(codegen.glsl_converted_operand(argument, "uint"))
        else:
            rendered.append(codegen.generate_expression(argument))
    return rendered


def _signed(codegen, argument):
    info = codegen.glsl_value_type_info(codegen.glsl_source_expression_type(argument))
    return info is not None and info["family"] == "int" and info["width"] == 1
