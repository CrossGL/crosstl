"""Locals and parameters that share a name with a global texture, sampler, image or buffer.

Every source language lets an inner declaration hide a global one: a ``float t`` next to ``Texture2D t``. Several
generators look resources up by name, so the GLSL and Metal ones refused such a program, and the SPIR-V and Slang ones
sampled the wrong ``t`` after the block that hid it. :func:`rename_resource_shadows` gives each such local or
parameter, with its uses in its scope, a name of its own. An entry point's parameters keep their names, which are
part of the stage's interface, and so do pointer parameters, which stand for the buffer they are called with.

The Metal generator names the locals that hide a buffer itself, so for Metal only the other resources are considered.
WGSL output lets a local hide a resource as its source does. There a local may not hide a parameter that is passed by
reference, nor in Slang a reference to a constant, so :func:`rename_reference_shadows` renames it. GLSL output calls a
copy of a function for each image it is given, and :func:`rename_image_parameters` keeps the parameter apart from an
image of the same name. The GLSL generator proves the ranges of its loops with the constants of the program and dropped
``for (int SIZE = 0; SIZE < 4; SIZE++)`` next to ``const int SIZE = 5;``, so :func:`rename_constant_shadows` renames
such a local.
"""

from __future__ import annotations

import re

from .. import ast as A
from .declaration_scopes import ScopedRenamer, declared_names
from .hub_types import element_type_node, iter_functions
from .scoped_walk import program_stages

__all__ = [
    "rename_constant_shadows",
    "rename_image_parameters",
    "rename_reference_shadows",
    "rename_resource_shadows",
    "rename_shadows",
    "rename_workgroup_shadows",
]

_RESOURCE = re.compile(
    r"[iu]?(image|sampler|texture|subpassInput)\w*|comparison_sampler"
    r"|(RW|RasterizerOrdered|Append|Consume)?(Structured|ByteAddress)?(Buffer|Texture)\w*"
    r"|Sampler\w*|accelerationStructure\w*|RaytracingAccelerationStructure"
)

_IMAGE = re.compile(r"[iu]?image(\d|Cube|Buffer)|(RW|RasterizerOrdered)Texture")

_KEEPING_TARGETS = frozenset({"", "cgl", "crossgl", "wgsl"})
_MODULE_WORKGROUP_TARGETS = frozenset(
    {"directx", "hlsl", "opengl", "glsl", "vulkan", "spirv", "slang", "rust"}
)
_CONSTANT_TARGETS = frozenset({"glsl", "opengl", "webgl"})
_CONSTANT = frozenset({"const", "constant", "constexpr"})
_WORKGROUP = frozenset({"threadgroup", "groupshared", "workgroup", "shared"})
_WRITTEN = frozenset({"inout", "out"})
_BUFFER = re.compile(
    r"(RW|RasterizerOrdered|Append|Consume)?(Structured|ByteAddress)?Buffer\w*"
)


def _is_resource(type_node, buffers=True):
    while type_node is not None and not isinstance(type_node, str):
        name = getattr(type_node, "name", None)
        if isinstance(name, str):
            name = name.split("<")[0]
            return _RESOURCE.fullmatch(name) is not None and (
                buffers or not _BUFFER.fullmatch(name)
            )
        type_node = element_type_node(type_node)
    return False


def _is_image(type_node):
    while type_node is not None and not isinstance(type_node, str):
        name = getattr(type_node, "name", None)
        if isinstance(name, str):
            return _IMAGE.match(name) is not None
        type_node = element_type_node(type_node)
    return False


def _is_plain(type_node):
    return not _is_pointer(type_node) and not _is_resource(type_node)


def _is_pointer(type_node):
    """Whether a parameter is a pointer or a reference; the OpenCL reader names pointers ``ptr<T>``."""
    return isinstance(type_node, (A.PointerType, A.ReferenceType)) or (
        getattr(type_node, "name", None) == "ptr"
    )


def _module_variables(program):
    variables = list(getattr(program, "global_variables", None) or [])
    for stage in program_stages(program):
        variables += getattr(stage, "local_variables", None) or []
    return variables


def _resource_names(program, buffers):
    return {
        variable.name
        for variable in _module_variables(program)
        if isinstance(getattr(variable, "name", None), str)
        and _is_resource(getattr(variable, "var_type", None), buffers)
    }


def rename_resource_shadows(program, target) -> None:
    """Rename the locals and parameters of ``program`` that hide one of its global resources."""
    target = str(target or "").lower()
    if target in _KEEPING_TARGETS or not isinstance(program, A.ShaderNode):
        return
    names = _resource_names(program, buffers=target != "metal")
    if not names:
        return
    _rename(program, names, lambda node: _is_resource(node.var_type))


def rename_shadows(program, names) -> None:
    """Rename the locals of ``program``, and the plain parameters of its functions, that are called one of ``names``."""
    if names:
        _rename(program, names, lambda node: False)


def rename_constant_shadows(program, target) -> None:
    """Rename the locals and parameters of ``program`` that hide one of its constants."""
    target = str(target or "").lower()
    if target not in _CONSTANT_TARGETS or not isinstance(program, A.ShaderNode):
        return
    constants = [
        variable
        for variable in _module_variables(program)
        if _is_constant(variable)
        and not _is_resource(getattr(variable, "var_type", None))
    ]
    names = {
        declared.name
        for declared in [*constants, *(program.constants or [])]
        if isinstance(getattr(declared, "name", None), str)
    }
    if names:
        _rename(program, names, lambda node: False, lambda type_node: True)


def _is_constant(variable):
    """Whether the program cannot change a variable of the module whose value it states.

    OpenCL C's ``__constant int N = 3;`` is a uniform with a value.
    """
    words = {str(word) for word in variable.qualifiers or []}
    return not _CONSTANT.isdisjoint(words) or (
        "uniform" in words and getattr(variable, "initial_value", None) is not None
    )


def rename_workgroup_shadows(program, target) -> None:
    """Rename the locals of ``program`` that share a name with a workgroup variable, also with another kernel's.

    HLSL, GLSL, SPIR-V and Slang have no workgroup variables in a function, so their generators declare the ones of
    every kernel at module scope, where a ``float4 acc`` of one kernel was taken for the shared ``acc`` of the next.
    """
    if str(target or "").lower() not in _MODULE_WORKGROUP_TARGETS:
        return
    variables = _module_variables(program)
    for function in iter_functions(program):
        body = getattr(function, "body", None)
        if isinstance(body, A.BlockNode):
            variables += [n for n in body.walk() if isinstance(n, A.VariableNode)]
    names = {variable.name for variable in variables if _is_shared(variable)}
    if names:
        _rename(program, names, _is_shared)


def rename_image_parameters(program, target) -> None:
    """Rename the image parameters of ``program``'s functions that share a name with a resource of the program.

    A kernel ``f(texture2d<uint, access::read_write> t)`` declares the resource ``t`` in GLSL output, whose format was
    taken for that of a function's own ``t``.
    """
    if str(target or "").lower() not in {"opengl", "glsl"}:
        return
    names = _resource_names(program, buffers=False)
    for stage in program_stages(program):
        entry = getattr(stage, "entry_point", None)
        names |= {
            parameter.name
            for parameter in getattr(entry, "parameters", None) or []
            if _is_resource(parameter.param_type, buffers=False)
        }
    if names:
        _rename(program, names, None, _is_image)


def rename_reference_shadows(program, target) -> None:
    """Rename the locals of ``program`` that hide a parameter their function writes for its caller, or a reference.

    WGSL passes such a parameter as a pointer, and its generator writes ``(*v)`` for every ``v`` in the function. The
    Slang generator writes ``uint(v)`` for every ``v`` in a kernel with a ``constant uint& v``.
    """
    target = str(target or "").lower()
    if target not in {"wgsl", "slang"} or not isinstance(program, A.ShaderNode):
        return
    written = _WRITTEN if target == "wgsl" else frozenset()
    renamer = None
    names = set()
    for function in iter_functions(program):
        names.clear()
        names.update(
            parameter.name
            for parameter in function.parameters or []
            if any(str(word).lower() in written for word in parameter.qualifiers or [])
            or isinstance(parameter.param_type, A.ReferenceType)
        )
        body = getattr(function, "body", None)
        if (
            not names
            or not isinstance(body, A.BlockNode)
            or not any(
                isinstance(node, A.VariableNode) and node.name in names
                for node in body.walk()
            )
        ):
            continue
        if renamer is None:
            taken = declared_names(program, include_reads=True)
            taken |= {str(known.name) for known in iter_functions(program)}
            renamer = ScopedRenamer(taken, lambda node: node.name in names)
        renamer.statements(body.statements or [], {})


def _is_shared(variable):
    return any(str(word).lower() in _WORKGROUP for word in variable.qualifiers or [])


def _rename(program, names, keeps, renames_parameter=_is_plain):
    """Give the locals and parameters called one of ``names`` other names.

    The locals that ``keeps`` accepts keep theirs, all of them where it is ``None``. ``renames_parameter`` picks the
    parameters by their types.
    """

    def hides(node):
        return keeps is not None and node.name in names and not keeps(node)

    entries = {
        id(getattr(stage, "entry_point", None)) for stage in program_stages(program)
    }

    renamer = None
    for function in iter_functions(program):
        body = getattr(function, "body", None)
        if not isinstance(body, A.BlockNode):
            continue
        parameters = [
            parameter
            for parameter in function.parameters or []
            if id(function) not in entries
            and parameter.name in names
            and renames_parameter(parameter.param_type)
        ]
        if not parameters and not any(
            isinstance(node, A.VariableNode) and hides(node) for node in body.walk()
        ):
            continue
        if renamer is None:
            taken = declared_names(program, include_reads=True)
            taken |= {str(known.name) for known in iter_functions(program)}
            renamer = ScopedRenamer(taken, hides)
        renames = {}
        for parameter in parameters:
            renames[parameter.name] = parameter.name = renamer.fresh(parameter.name)
        renamer.statements(body.statements or [], renames)
