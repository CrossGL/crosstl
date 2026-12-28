"""CrossGL spellings of the Slang core-module functions that a CrossGL built-in means under another name.

Slang's core module (``hlsl.meta.slang``, Slang v2026.20) spells GLSL's unpacking functions with the result type in
the name: ``unpackUnorm4x8ToFloat`` is GLSL's ``unpackUnorm4x8``, and ``unpackUnorm4x8ToHalf`` is defined as
``half4(unpackUnorm4x8ToFloat(x))`` on every target but Metal, where it is MSL's ``unpack_unorm4x8_to_half``, the
same value. ``copysign_half``, ``copysign_float`` and ``copysign_double`` are ``copysign`` for one floating-point
type. ``EvaluateAttributeAtCentroid`` and ``EvaluateAttributeAtSample`` are GLSL's ``interpolateAtCentroid`` and
``interpolateAtSample`` (``InterpolateAtCentroid`` and ``InterpolateAtSample`` on SPIR-V); the generators convert the
``uint`` sample index to the type each target's function takes.

Outside Metal, the core module defines ``sinpi(x)``, ``cospi(x)`` and ``tanpi(x)`` as ``sin(T.getPi() * x)``,
``cos(T.getPi() * x)`` and ``tan(T.getPi() * x)`` (``hlsl.meta.slang``, Slang v2026.20). CrossGL's ``sinpi`` is the
exact function MSL and CUDA define, a different value, so the importer writes the core module's expression: ``pi``
of the argument's type, which is ``double`` pi for a ``double`` argument.
"""

from __future__ import annotations

import re

from ..common_ast import (
    ArrayAccessNode,
    BinaryOpNode,
    CastNode,
    FunctionCallNode,
    MemberAccessNode,
    TernaryOpNode,
    UnaryOpNode,
    VariableNode,
    VectorConstructorNode,
)
from ..import_refusals import SlangImportRefused

__all__ = [
    "SLANG_CORE_FUNCTION_IMPORTS",
    "check_abort_arguments",
    "crossgl_half_unpack_call",
    "crossgl_pi_function_call",
    "crossgl_ray_hit_call",
    "refuse_unwritable",
    "is_double_operand",
]

# Functions and types of the core module that CrossGL has no form of.
_UNWRITABLE = {
    "__dispatch_kernel": "starting a CUDA kernel from a shader",
    "__requireComputeDerivative": "an execution mode chosen by a call",
    "__requireMaximallyReconverges": "an execution mode chosen by a call",
    "__requireQuadDerivatives": "an execution mode chosen by a call",
    "__requirePrelude": "text copied in front of the target's program",
    "TensorView": "a CUDA tensor",
}


def refuse_unwritable(name) -> None:
    """Refuse a function or a type of the core module without a form in CrossGL."""
    meaning = _UNWRITABLE.get(name)
    if meaning is not None:
        raise SlangImportRefused(
            [f"Slang's {name} is {meaning}, which CrossGL cannot express"]
        )


SLANG_CORE_FUNCTION_IMPORTS = {
    "unpackHalf2x16ToFloat": "unpackHalf2x16",
    "unpackSnorm2x16ToFloat": "unpackSnorm2x16",
    "unpackSnorm4x8ToFloat": "unpackSnorm4x8",
    "unpackUnorm2x16ToFloat": "unpackUnorm2x16",
    "unpackUnorm4x8ToFloat": "unpackUnorm4x8",
    "debugBreak": "DebugBreak",
    "copysign_half": "copysign",
    "copysign_float": "copysign",
    "copysign_double": "copysign",
    "EvaluateAttributeAtCentroid": "interpolateAtCentroid",
    "EvaluateAttributeAtSample": "interpolateAtSample",
    # Its integer offset counts sixteenths of a pixel; semantics/hlsl_call_forms.py divides it where a target needs that.
    "EvaluateAttributeSnapped": "interpolateAtOffset",
    # hlsl.meta.slang's "Pack/Unpack Math Intrinsics": HLSL's SM 6.6 pack_* and unpack_* functions call these
    # and return their value, so each one is the CrossGL function of the HLSL name.
    "packInt4x8": "pack_s8",
    "packUint4x8": "pack_u8",
    "packInt4x8Clamp": "pack_clamp_s8",
    "packUint4x8Clamp": "pack_clamp_u8",
    "unpackInt4x8ToInt16": "unpack_s8s16",
    "unpackInt4x8ToInt32": "unpack_s8s32",
    "unpackUint4x8ToUint16": "unpack_u8u16",
    "unpackUint4x8ToUint32": "unpack_u8u32",
}

# Each half-precision unpacking function: the CrossGL unpacking function and the half vector it converts to.
_HALF_UNPACKS = {
    "unpackHalf2x16ToHalf": ("unpackHalf2x16", "f16vec2"),
    "unpackSnorm2x16ToHalf": ("unpackSnorm2x16", "f16vec2"),
    "unpackSnorm4x8ToHalf": ("unpackSnorm4x8", "f16vec4"),
    "unpackUnorm2x16ToHalf": ("unpackUnorm2x16", "f16vec2"),
    "unpackUnorm4x8ToHalf": ("unpackUnorm4x8", "f16vec4"),
}


def check_abort_arguments(target, arguments) -> None:
    """Keep the message overload of Slang v2026.20 hlsl.meta.slang for a Slang round trip.

    Only the literal-message overload maps to OpAbortKHR. The separate HLSL abort() declaration
    has no message and cannot be implemented by silently introducing an empty one.
    """
    if (
        not arguments
        or not isinstance(arguments[0], str)
        or not arguments[0].startswith('"')
    ):
        raise SlangImportRefused(
            ["Slang abort requires a literal message for VK_KHR_shader_abort"]
        )
    if target not in (None, "cgl", "crossgl", "slang"):
        raise SlangImportRefused(
            [
                f"Slang abort requires VK_KHR_shader_abort, which the {target} generator cannot emit"
            ]
        )


def crossgl_ray_hit_call(name, rendered_args):
    """CrossGL source of ``HitTriangleVertexPosition(i)`` or ``GetClusterID()``, or ``None`` for any other callee.

    The first is an element of GLSL's array of the hit triangle's vertices, the second HLSL's ``ClusterID()`` as an
    ``int``.
    """
    if name == "HitTriangleVertexPosition" and len(rendered_args) == 1:
        return f"gl_HitTriangleVertexPositionsEXT[{rendered_args[0]}]"
    if name == "GetClusterID" and not rendered_args:
        return "int(ClusterID())"
    return None


def crossgl_half_unpack_call(name, rendered_args):
    """CrossGL source of a call to a Slang ``unpack...ToHalf`` function, or ``None`` for any other callee."""
    if name not in _HALF_UNPACKS or len(rendered_args) != 1:
        return None
    function, vector_type = _HALF_UNPACKS[name]
    return f"{vector_type}({function}({rendered_args[0]}))"


# ``T.getPi()`` as a CrossGL literal: an unsuffixed literal is its decimal value rounded once to its context's type,
# so the binary32 value of pi serves ``float`` and ``half`` operands and the binary64 value serves ``double`` ones.
_PI_FUNCTIONS = {"sinpi": "sin", "cospi": "cos", "tanpi": "tan"}
_FLOAT_PI = "3.14159274"
_DOUBLE_PI = "3.141592653589793"


def crossgl_pi_function_call(name, rendered_arg, is_double):
    """CrossGL source of Slang's ``sinpi``, ``cospi`` or ``tanpi`` of one argument, or ``None`` for another callee.

    ``rendered_arg`` must already be parenthesized when it is not a primary expression.
    """
    function = _PI_FUNCTIONS.get(name)
    if function is None:
        return None
    pi = _DOUBLE_PI if is_double else _FLOAT_PI
    return f"{function}({pi} * {rendered_arg})"


_DOUBLE_TYPE = re.compile(r"\b(?:double|float64_t)(?:[1-4](?:x[1-4])?)?\b")
_DOUBLE_LITERAL = re.compile(r"[0-9.eE+-]+[lL]")


def is_double_operand(codegen, expr):
    """Whether Slang types ``expr`` as ``double`` or a vector or matrix of ``double``, as far as the importer knows."""
    if isinstance(expr, (VariableNode, MemberAccessNode, ArrayAccessNode)):
        return bool(_DOUBLE_TYPE.search(str(codegen.expression_type(expr) or "")))
    if isinstance(expr, CastNode):
        return bool(_DOUBLE_TYPE.search(str(expr.target_type)))
    if isinstance(expr, VectorConstructorNode):
        return bool(_DOUBLE_TYPE.search(str(expr.type_name)))
    if isinstance(expr, str):
        return bool(_DOUBLE_LITERAL.fullmatch(expr))
    if isinstance(expr, UnaryOpNode):
        return is_double_operand(codegen, expr.operand)
    if isinstance(expr, TernaryOpNode):
        return is_double_operand(codegen, expr.true_expr) or is_double_operand(
            codegen, expr.false_expr
        )
    if isinstance(expr, BinaryOpNode):
        return is_double_operand(codegen, expr.left) or is_double_operand(
            codegen, expr.right
        )
    if isinstance(expr, FunctionCallNode):
        if _DOUBLE_TYPE.fullmatch(str(expr.name)):
            return True
        if str(expr.name) in codegen.user_function_names:
            return False
        return any(is_double_operand(codegen, arg) for arg in expr.args)
    return False
