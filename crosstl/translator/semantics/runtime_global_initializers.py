"""Module-scope variables whose initializer runs, for WGSL, SPIR-V and GLSL.

CrossGL, GLSL, HLSL and Slang let a private module-scope variable start from any expression, such as
``float scale = base * 3.0;`` for another variable ``base``, or ``float seed = start();``. WGSL takes only a
const-expression or override-expression there (WGSL section 7.3, "var Declarations"), and a SPIR-V ``OpVariable``
initializer is a constant instruction or a module-scope variable (SPIR-V section 3.3.8). GLSL takes any expression,
but this generator declares the blocks and functions such an initializer names after the variable.

:func:`lower_runtime_global_initializers` turns such an initializer into an assignment at the start of each entry
point that uses the variable, in declaration order, which is when the source evaluates it. A constant initializer
stays on the declaration.
"""

from __future__ import annotations

from copy import deepcopy

from .. import ast as A
from .device_private_globals import (
    _callee_name,
    _entry_ids,
    _helper_needs,
    _is_static_variable,
    _make_names_unique,
    _reached,
)
from .hub_types import TypeScope, _stages, iter_functions
from .stage_private_variables import _prepend, _walk
from .static_locals import _constant_names, _is_constant

__all__ = ["lower_runtime_global_initializers"]

_WGSL = frozenset({"wgsl", "webgpu"})
_SPIRV = frozenset({"vulkan", "spirv", "spv"})
_GLSL = frozenset({"opengl", "glsl", "webgl", "gles", "essl"})


def _runs(value, names, functions, constants, target):
    """Whether the initializer ``value`` reads a variable or calls a function that has no constant value."""
    for node in _walk(value):
        if isinstance(node, A.IdentifierNode) and node.name in names:
            return True
        if isinstance(node, A.FunctionCallNode):
            if _callee_name(node) in functions:
                return True
            if target in _SPIRV and not _is_constant(node, constants):
                # A built-in call is an instruction, which only a function can hold.
                return True
    return False


def _constant_block_names(program):
    """The names of ``program``'s constant buffers and their members, which hold a value only while a shader runs."""
    blocks = list(getattr(program, "cbuffers", None) or [])
    for stage in _stages(program):
        blocks.extend(getattr(stage, "local_cbuffers", None) or [])
    return {
        name
        for block in blocks
        for node in (block, *(getattr(block, "members", None) or []))
        if (name := getattr(node, "name", None))
    }


_TYPE_NAMES = {
    ("f", 32): "float",
    ("f", 64): "double",
    ("i", 32): "int",
    ("u", 32): "uint",
    ("b", 1): "bool",
}


def _variable_types(program, variables):
    """The type of each module variable by ``id``; ``let v = value;`` has the type of ``value``, if it is known."""
    types = {id(variable): _declared_type(variable) for variable in variables}
    if all(written is not None for written in types.values()):
        return types
    scope = TypeScope(program)
    for block in getattr(program, "cbuffers", None) or []:
        scope.declare_cbuffer(block)
    for variable in variables:
        if types[id(variable)] is None:
            inferred = scope.infer(variable.initial_value)
            name = _TYPE_NAMES.get((inferred.kind, inferred.bits)) if inferred else None
            if name is not None:
                written = A.PrimitiveType(name)
                if inferred.lanes > 1:
                    written = A.VectorType(written, inferred.lanes)
                types[id(variable)] = written
        scope.declare(variable.name, types[id(variable)])
    return types


def _declared_type(variable):
    return getattr(variable, "var_type", None) or getattr(variable, "vtype", None)


def lower_runtime_global_initializers(program, target) -> int:
    """Assign the run-time initializers of ``program``'s module variables in its entry points; returns how many."""
    target = str(target or "").lower()
    if target not in _WGSL | _SPIRV | _GLSL or not isinstance(program, A.ShaderNode):
        return 0
    constants = _constant_names(program)
    module_variables = list(getattr(program, "global_variables", None) or [])
    # A stage-scope variable belongs to the entry point of its stage.
    owners = {}
    for stage in _stages(program):
        for variable in getattr(stage, "local_variables", None) or []:
            owners[id(variable)] = id(getattr(stage, "entry_point", None))
            module_variables.append(variable)
    names = {
        v.name
        for v in module_variables
        if not {str(q).lower() for q in getattr(v, "qualifiers", None) or []}
        & {"const", "constexpr", "constant"}
    } | _constant_block_names(program)
    names -= constants
    functions = [f for f in iter_functions(program) if isinstance(f, A.FunctionNode)]
    function_names = {function.name for function in functions}
    types = _variable_types(program, module_variables)
    moved = [
        variable
        for variable in module_variables
        if _is_static_variable(variable)
        and types[id(variable)] is not None
        and variable.initial_value is not None
        and _runs(variable.initial_value, names, function_names, constants, target)
    ]
    entries = _entry_ids(program)
    if not moved or not any(id(function) in entries for function in functions):
        # A library keeps its initializers, since nothing in the output would run them.
        return 0
    _make_names_unique(program, functions, moved)
    order = [variable.name for variable in moved]
    helpers = [function for function in functions if id(function) not in entries]
    needs = _helper_needs(helpers, set(order))
    initializer_needs = {}
    for variable in moved:
        initializer_needs.setdefault(variable.name, set()).update(
            _reached(variable.initial_value, needs, order)
        )
    for function in functions:
        if id(function) not in entries:
            continue
        required = _reached(getattr(function, "body", None), needs, order)
        pending = list(required)
        while pending:
            new = initializer_needs[pending.pop()] - required
            required |= new
            pending.extend(new)
        assignments = [
            A.AssignmentNode(
                A.IdentifierNode(variable.name), deepcopy(variable.initial_value)
            )
            for variable in moved
            if variable.name in required
            and owners.get(id(variable), id(function)) == id(function)
        ]
        if assignments:
            _prepend(function, assignments)
    for variable in moved:
        if _declared_type(variable) is None:
            variable.var_type = variable.vtype = types[id(variable)]
        variable.initial_value = None
        if hasattr(variable, "value"):
            variable.value = None
    return len(moved)
