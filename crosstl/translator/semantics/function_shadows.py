"""Variables that share a name with a function that is called where they are visible.

A Metal kernel may take ``constant float& max`` and call ``metal::max``, and a GLSL function may write
``float length = length(v);``, since GLSL and WGSL declare a variable behind its initializer. Every target reads a
name as the variable while one is visible, so the output did not compile. :func:`rename_function_shadows` gives such a
local or parameter, with its uses in its scope, a name of its own.

An argument of a kernel becomes a variable of the module in the targets of ``_MODULE_ARGUMENTS`` and in GLSL. There a
function of the program with its name gets another one, since the host binds the argument by its name. A library function
keeps its name, and so an argument that hides one which any kernel calls loses its own.
"""

from __future__ import annotations

from .. import ast as A
from .declaration_scopes import ScopedRenamer, declared_names, read_names
from .function_name_collisions import rename_functions
from .hub_types import call_name, iter_functions
from .rewrite import child_slot_list, get_child
from .scoped_walk import program_stages

__all__ = ["rename_function_shadows"]

# CrossGL keeps the names of its source, SPIR-V refers to variables and functions by number, and the GLSL generator
# renames such variables itself (:mod:`..codegen.glsl_builtin_function_names`).
_KEEPING_TARGETS = frozenset(
    {"", "cgl", "crossgl", "opengl", "spirv", "vulkan", "webgl"}
)
_MODULE_ARGUMENTS = frozenset(
    {"d3d11", "d3d12", "directx", "dx11", "dx12", "hlsl", "slang", "wgsl"}
)
_GLSL = frozenset({"glsl", "opengl", "webgl"})
# Functions that a generator calls for operators, such as ``?:``, and in the functions it adds.
_GENERATED = {"wgsl": frozenset({"bitcast", "select"})}
# Targets in which a variable is not visible in its own initializer.
_LATE_NAMES = frozenset({"wgsl"})
# Functions that a generator may write under another name.
_SPELLED = {
    "fmax": ("max",),
    "fmin": ("min",),
    "fabs": ("abs",),
    "lerp": ("mix",),
    "mix": ("lerp",),
}


class _VariableRenamer(ScopedRenamer):
    """Renames variables and leaves the function that a call names."""

    def visit(self, node, renames):
        if isinstance(node, A.FunctionCallNode) and call_name(node):
            self.visit(node.arguments, renames)
        else:
            super().visit(node, renames)


def _called(function, target):
    names = set()
    pending = [(function.body, None)]
    while pending:
        node, declared = pending.pop()
        if isinstance(node, A.VariableNode) and target in _LATE_NAMES:
            declared = node.name
        if isinstance(node, A.FunctionCallNode):
            name = call_name(node)
            names.update({name, *_SPELLED.get(name, ())} - {declared})
        pending += [
            (get_child(node, field, key), declared)
            for field, key in child_slot_list(node)
        ]
    return names


def rename_function_shadows(program, target) -> None:
    """Rename the locals and parameters of ``program`` that hide a function called in their place."""
    target = str(target or "").lower()
    if not isinstance(program, A.ShaderNode):
        return
    if target in _MODULE_ARGUMENTS | _GLSL:
        rename_functions(program, _argument_names(program))
    if target in _KEEPING_TARGETS:
        return
    functions = [
        function
        for function in iter_functions(program)
        if isinstance(getattr(function, "body", None), A.BlockNode)
    ]
    called = {id(function): _called(function, target) for function in functions}
    everywhere = set().union(_GENERATED.get(target, ()), *called.values())
    everywhere &= declared_names(program)
    if not everywhere:
        return
    entries = {
        id(getattr(stage, "entry_point", None)) for stage in program_stages(program)
    }
    taken = read_names(program) | declared_names(program) | everywhere
    taken |= {str(function.name) for function in iter_functions(program)}
    if target in _MODULE_ARGUMENTS:
        _rename_module_variables(program, functions, everywhere, taken)
    for function in functions:
        here = (called[id(function)] | _GENERATED.get(target, frozenset())) & everywhere
        shared = target in _MODULE_ARGUMENTS and id(function) in entries
        hiding = everywhere if shared else here
        parameters = [
            parameter
            for parameter in function.parameters or []
            if parameter.name in hiding
        ]
        if not here and not parameters:
            continue
        # A type alias in a block is a declaration too, and a conversion to it is written as a call.
        renamer = _VariableRenamer(
            taken,
            lambda node, here=here: not getattr(node, "is_type_alias", False)
            and node.name in here,
        )
        renames = {}
        for parameter in parameters:
            name = f"{function.name}_{parameter.name}"
            if not shared or name in taken:
                name = renamer.fresh(parameter.name)
            taken.add(name)
            renames[parameter.name] = parameter.name = name
        renamer.statements(function.body.statements or [], renames)


def _argument_names(program):
    """The names of the parameters of the entry points of ``program``."""
    return {
        parameter.name
        for stage in program_stages(program)
        for parameter in (
            getattr(getattr(stage, "entry_point", None), "parameters", None) or []
        )
    }


def _rename_module_variables(program, functions, hiding, taken):
    """Rename the buffers and other variables of the module that are among ``hiding``, and their uses."""
    renamer = _VariableRenamer(taken, lambda node: False)
    renames = {}
    for variable in program.global_variables or []:
        if (
            isinstance(variable, A.VariableNode)
            and variable.name in hiding
            and not getattr(variable, "is_type_alias", False)
        ):
            renames[variable.name] = variable.name = renamer.fresh(variable.name)
    if not renames:
        return
    for function in functions:
        own = {parameter.name for parameter in function.parameters or []}
        visible = {name: new for name, new in renames.items() if name not in own}
        renamer.statements(function.body.statements or [], visible)
