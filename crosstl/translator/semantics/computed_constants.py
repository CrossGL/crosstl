"""Module-scope constants that a running shader computes, as private variables that each entry point sets.

``const vec2 AXIS = turned(1.0, 2.0);`` calls a function of the program. C++, Rust, HLSL and CrossGL allow it, and
:mod:`.constant_calls` replaces such a call by its value where that is a scalar. For the others no target has a
constant: a GLSL, WGSL or SPIR-V constant expression calls no function of the program, Slang wants a value that it can
compute while it compiles, and HLSL and Metal output write the constant ahead of the function.

``static const float2 Texel = 1 / Size;`` with a constant buffer's member ``Size`` is common in HLSL, which computes it
when the shader starts. No other language has such a constant, and HLSL output writes its buffers behind it.

:func:`set_computed_constants` makes a ``static`` variable of such a constant and of each constant that reads one. The
passes after this one set the value where a target cannot do so in the declaration. A few functions of the targets are
no constant expressions either, such as GLSL's ``inverse`` in glslang and HLSL's, which CrossTL defines after the
constants.

A constant that a size, a ``case`` or an attribute names has to be one, and stays.
"""

from __future__ import annotations

import re

from .. import ast as A
from .array_constructors import array_constructor
from .hub_types import call_name, iter_functions, type_from_name
from .rewrite import iter_subtree_nodes

__all__ = [
    "constant_buffer_names",
    "functions_without_constants",
    "names_read",
    "passes_a_built_array",
    "set_computed_constants",
]

_CARRYING = frozenset({"", "cgl", "crossgl"})
_BIT_CASTS = frozenset(
    "asfloat asint asuint floatBitsToInt floatBitsToUint intBitsToFloat uintBitsToFloat".split()
)
_MATRIX = re.compile(r"(?:d|f16)?mat[234](?:x[234])?|(?:float|half|double)[234]x[234]")
# ``private`` is what CUDA's ``constexpr`` variables become.
_CONSTANT = frozenset({"const", "constant", "constexpr", "private"})
# Storage that another program or stage sets, and constants that the host chooses.
_NOT_PRIVATE = frozenset(
    """buffer cbuffer constant_id device extern groupshared in inout out push_constant shared specialization
    threadgroup uniform varying workgroup""".split()
)
_PACKED = frozenset(
    """packHalf2x16 packSnorm2x16 packSnorm4x8 packUnorm2x16 packUnorm4x8 unpackHalf2x16 unpackSnorm2x16
    unpackSnorm4x8 unpackUnorm2x16 unpackUnorm4x8""".split()
)
_BITS = frozenset(
    "bitCount bitfieldExtract bitfieldInsert bitfieldReverse findLSB findMSB".split()
)
_FIELDS = frozenset({"bitfieldExtract", "bitfieldInsert"})
_VECTORS = frozenset({"faceforward", "reflect", "refract"})
_CLASSES = frozenset({"isinf", "isnan"})
_MATRICES = frozenset({"determinant", "inverse", "transpose"})
# What glslang, DXC, slangc and naga refuse, and what the generators define after the constants. The specifications of
# GLSL and WGSL allow most of these.
_GLSL = _BITS | _PACKED | _MATRICES | {"fma", "ldexp"}
_HLSL = _FIELDS | _PACKED | {"acosh", "asinh", "atanh", "inverse"}
_SLANG = _FIELDS | _PACKED | {"inverse", "outerProduct"}
# The SPIR-V generator computes the value of the others.
_SPIRV = _BITS | _CLASSES | _PACKED | _VECTORS | {"determinant", "inverse"}
_WGSL = _CLASSES | _FIELDS | _MATRICES | _PACKED | _VECTORS
_WGSL |= {"floatBitsToInt", "floatBitsToUint", "ldexp", "mix", "smoothstep"}
_NO_CONSTANT_FUNCTIONS = {
    **dict.fromkeys(("opengl", "glsl", "webgl", "gles", "essl"), _GLSL),
    **dict.fromkeys(("directx", "hlsl"), _HLSL),
    **dict.fromkeys(("vulkan", "spirv"), _SPIRV),
    "slang": _SLANG,
    "wgsl": _WGSL,
}


def functions_without_constants(program, target):
    """The names of the functions that no constant expression of ``target`` calls: the program's, and some built in."""
    names = {function.name for function in iter_functions(program)}
    return names | _NO_CONSTANT_FUNCTIONS.get(target, frozenset())


def constant_buffer_names(program):
    """The names of the constant buffers of ``program`` and of their members."""
    names = set()
    for block in getattr(program, "cbuffers", None) or []:
        names.add(getattr(block, "name", None))
        names.update(getattr(m, "name", None) for m in getattr(block, "members", ()))
    names.discard(None)
    return names


def _names_of_running_values(program, variables):
    """The names of what only a running shader can read: constant buffers, resources and private variables."""
    return constant_buffer_names(program) | {
        variable.name
        for variable in variables
        if isinstance(variable, A.VariableNode)
        and not _CONSTANT
        & {str(q).lower() for q in getattr(variable, "qualifiers", None) or []}
    }


def set_computed_constants(program, target) -> int:
    """Turn the constants of ``program`` that a running shader computes into private variables; returns how many."""
    target = str(target or "").lower()
    if target in _CARRYING or not isinstance(program, A.ShaderNode):
        return 0
    stages = getattr(program, "stages", None) or {}
    stages = stages.values() if isinstance(stages, dict) else stages
    if not any(getattr(stage, "entry_point", None) is not None for stage in stages):
        # Nothing in a library would set the values.
        return 0
    functions = functions_without_constants(program, target)
    builds = _constructors(program)
    constants = list(getattr(program, "constants", None) or [])
    variables = list(getattr(program, "global_variables", None) or [])
    running = _names_of_running_values(program, variables)
    computed = {}
    for declaration in (*constants, *filter(_is_constant, variables)):
        value = _value(declaration)
        if not isinstance(value, A.ASTNode):
            continue
        nodes = list(iter_subtree_nodes(value))
        # Metal output writes a function for a single value, and has nothing like it for an array.
        array = target == "metal" and isinstance(_type(declaration), A.ArrayType)
        if any(_computes(node, functions, running) for node in nodes) or (
            array and any(_calls_a_function(node, builds) for node in nodes)
        ):
            computed[declaration.name] = declaration
            running.add(declaration.name)
    if not computed:
        return 0
    fixed = _compile_time_names(program)
    # A constant that has to be one keeps the constants it reads.
    for name in reversed(list(computed)):
        if name in fixed:
            fixed.update(names_read(_value(computed.pop(name))))
    moved = []
    for constant in constants:
        if computed.get(constant.name) is constant:
            moved.append(
                A.VariableNode(constant.name, constant.const_type, constant.value)
            )
    for variable in (*moved, *variables):
        if variable.name in computed:
            variable.qualifiers = ["static"]
            variable.is_mutable = True
    if moved:
        program.constants = [
            constant
            for constant in constants
            if computed.get(constant.name) is not constant
        ]
        program.global_variables = [*moved, *variables]
    return len(computed)


def _type(declaration):
    if isinstance(declaration, A.ConstantNode):
        return declaration.const_type
    return getattr(declaration, "var_type", None)


def _constructors(program):
    """The names of the structures and enumerations of ``program``, which a constant may build."""
    declared = [*(program.structs or []), *(getattr(program, "enums", None) or [])]
    return {getattr(item, "name", None) for item in declared}


def _calls_a_function(node, constructors):
    if not isinstance(node, A.FunctionCallNode) or array_constructor(node) is not None:
        return False
    name = str(call_name(node))
    return (
        name not in constructors
        # The state of a sampler that the program fixes.
        and name != "sampler"
        and name not in _BIT_CASTS
        and type_from_name(name) is None
        and _MATRIX.fullmatch(name) is None
    )


def _value(declaration):
    if isinstance(declaration, A.ConstantNode):
        return declaration.value
    return getattr(declaration, "initial_value", None)


def _is_constant(variable):
    qualifiers = {str(q).lower() for q in getattr(variable, "qualifiers", None) or []}
    return (
        isinstance(variable, A.VariableNode)
        and bool(qualifiers & _CONSTANT)
        and not qualifiers & _NOT_PRIVATE
        and not getattr(variable, "attributes", None)
    )


def _computes(node, functions, running):
    if isinstance(node, A.FunctionCallNode):
        return call_name(node) in functions
    return isinstance(node, A.IdentifierNode) and node.name in running


def passes_a_built_array(node):
    """Whether ``node`` calls something with an array that it builds in place, as in ``f(float[2](1.0, 2.0))``."""
    return any(
        isinstance(argument, A.FunctionCallNode)
        and array_constructor(argument) is not None
        for call in iter_subtree_nodes(node)
        if isinstance(call, A.FunctionCallNode) and array_constructor(call) is None
        for argument in call.arguments or []
    )


def names_read(node):
    """The names that ``node`` reads."""
    return {
        inner.name
        for inner in iter_subtree_nodes(node)
        if isinstance(inner, A.IdentifierNode)
    }


def _compile_time_names(program):
    """The names that the program reads where a language takes constant expressions only."""
    names = set()
    for node in iter_subtree_nodes(program):
        if isinstance(node, A.ArrayType):
            places = [node.size]
        elif isinstance(node, A.CaseNode):
            places = [node.value]
        elif isinstance(node, A.AttributeNode):
            places = node.arguments or []
        elif isinstance(node, A.NamedType):
            places = node.generic_args or []
        else:
            continue
        for place in places:
            if isinstance(place, A.ASTNode):
                names |= names_read(place)
            elif isinstance(place, str):
                names.add(place)
    return names
