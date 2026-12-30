"""Variables that share a name with a function that is called, or a type that is named, where they are visible.

A Metal kernel may take ``constant float& max`` and call ``metal::max``, and a GLSL function may write
``float length = length(v);``, since GLSL and WGSL declare a variable behind its initializer. Every target reads a
name as the variable while one is visible, so the output did not compile. So does ``struct Light Light = make();`` in
C++, where ``struct Light other;`` still names the type. :func:`rename_function_shadows` gives such a local or
parameter, with its uses in its scope, a name of its own.

An argument of a kernel becomes a variable of the module in the targets of ``_MODULE_ARGUMENTS``, where it hides a
function that any other kernel calls. Only such an argument loses its name, which the host reads in the reflection.
"""

from __future__ import annotations

from .. import ast as A
from .declaration_scopes import ScopedRenamer, declared_names, read_names
from .hub_types import call_name, iter_functions, iter_structs
from .rewrite import child_slot_list, get_child
from .scoped_walk import program_stages

__all__ = ["rename_function_shadows"]

# CrossGL keeps the names of its source, and SPIR-V refers to variables, functions and types by number.
_KEEPING_TARGETS = frozenset({"", "cgl", "crossgl", "spirv", "vulkan"})
# The GLSL generator renames the variables that hide a function itself (:mod:`..codegen.glsl_builtin_function_names`).
_TYPES_ONLY = frozenset({"opengl", "webgl"})
_MODULE_ARGUMENTS = frozenset(
    {"d3d11", "d3d12", "directx", "dx11", "dx12", "hlsl", "slang", "wgsl"}
)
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
    """The names of the functions and types that the body of ``function`` uses where a variable could hide them."""
    names = set()
    pending = [(function.body, None)]
    while pending:
        node, declared = pending.pop()
        if isinstance(node, A.VariableNode) and target in _LATE_NAMES:
            declared = node.name
        if isinstance(node, A.NamedType):
            names.update({node.name} - {declared})
        if isinstance(node, A.FunctionCallNode):
            name = call_name(node)
            names.update({name, *_SPELLED.get(name, ())} - {declared})
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            # ``Light Light = ...`` names the type before the variable is declared.
            own = isinstance(node, A.VariableNode) and isinstance(child, A.TypeNode)
            pending.append((child, node.name if own else declared))
    return names


def rename_function_shadows(program, target) -> None:
    """Rename the locals and parameters of ``program`` that hide a function called in their place."""
    target = str(target or "").lower()
    if target in _KEEPING_TARGETS or not isinstance(program, A.ShaderNode):
        return
    functions = [
        function
        for function in iter_functions(program)
        if isinstance(getattr(function, "body", None), A.BlockNode)
    ]
    called = {id(function): _called(function, target) for function in functions}
    everywhere = set().union(_GENERATED.get(target, ()), *called.values())
    everywhere &= declared_names(program)
    if target in _TYPES_ONLY:
        everywhere &= {struct.name for struct in iter_structs(program)}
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
