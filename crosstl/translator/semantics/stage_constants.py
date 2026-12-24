"""Constants that several stages declare share one scope in the output.

A CrossGL stage may declare its own constants. Most targets have no scope for a stage, so the constants of every
stage end up side by side at module scope, which went wrong in two ways:

* a specialization constant (``@constant_id(3) const int N = 4;``) lost its declaration in HLSL and GLSL output, and
  its id on the other targets, so nothing could set it any more. :func:`hoist_stage_specialization_constants` moves
  it to module scope, where every generator reads it, with the constants computed from it and those they read.
  Stages that declare the same one share it.
* WGSL, Rust and Mojo output kept only the first of two stages' constants or variables of one name, so the other
  stage read a wrong value. :func:`rename_shared_stage_names` gives the later one the name of its stage, as
  :mod:`.stage_private_variables` does for the targets whose stage variables it moves.

An id that two stages give to different constants means a constant each in a pipeline, which one module-level
declaration cannot express, so it is refused.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .binding_constants import SPECIALIZATION_INDEX_ATTRIBUTES
from .stage_private_variables import (
    _module_names,
    _redeclares,
    _rename,
    _stage_name,
    _stages,
    _walk,
)
from .static_locals import _declared_names, _fresh_name

__all__ = [
    "StageSpecializationConstantError",
    "hoist_stage_specialization_constants",
    "rename_shared_stage_names",
]

_ONE_SCOPE_TARGETS = frozenset({"wgsl", "rust", "mojo"})


class StageSpecializationConstantError(TranslationDiagnostic):
    """Stages declare one specialization constant in ways one declaration cannot express."""

    code = f"{CODE_PREFIX}stage-specialization-constant-unsupported"


def _functions(stage):
    entry = getattr(stage, "entry_point", None)
    functions = list(getattr(stage, "local_functions", None) or [])
    return functions if entry is None else [entry, *functions]


def _specialization_id(variable):
    for attribute in getattr(variable, "attributes", None) or []:
        if str(attribute.name).lower() in SPECIALIZATION_INDEX_ATTRIBUTES:
            return repr(attribute.arguments)
    return None


def _definition(variable):
    return repr(getattr(variable, "var_type", None)), repr(
        getattr(variable, "initial_value", None)
    )


def hoist_stage_specialization_constants(program, target) -> int:
    """Move the specialization constants stages declare to module scope; returns how many moved."""
    if not isinstance(program, A.ShaderNode):
        return 0
    stages = _stages(program)
    if not any(
        _specialization_id(variable)
        for stage in stages
        for variable in getattr(stage, "local_variables", None) or []
    ):
        return 0
    module = list(getattr(program, "global_variables", None) or [])
    by_id = {
        identity: variable
        for variable in module
        if (identity := _specialization_id(variable))
    }
    names = _module_names(program)
    taken = _declared_names(program)
    hoisted, derived = [], []
    for stage in stages:
        functions = _functions(stage)
        kept = []
        for variable in getattr(stage, "local_variables", None) or []:
            identity = _specialization_id(variable)
            if identity is None:
                kept.append(variable)
                continue
            shared = by_id.get(identity)
            if shared is not None and _definition(shared) != _definition(variable):
                raise StageSpecializationConstantError(
                    f"the specialization constants '{shared.name}' and '{variable.name}' have the same id but "
                    "different types or default values; give them different ids",
                    target=target,
                )
            name = variable.name if shared is None else shared.name
            if shared is None and name in names:
                name = _fresh_name(f"{_stage_name(stage)}_{name}", taken)
            if name != variable.name:
                if any(_redeclares(function, name) for function in functions):
                    raise StageSpecializationConstantError(
                        f"the specialization constant '{variable.name}' is '{name}' in another stage, a name this "
                        "stage uses for a local variable; give the constant one name",
                        target=target,
                    )
                _rename(stage, functions, variable.name, name)
            if shared is None:
                variable.name = name
                variable.parent = program
                names.add(name)
                by_id[identity] = variable
                hoisted.append(variable)
        stage.local_variables = kept
        moving = _computed_from(kept, {v.name for v in by_id.values()})
        for variable in moving:
            same = next((v for v in derived if v.name == variable.name), None)
            if same is not None and _definition(same) == _definition(variable):
                continue
            if variable.name in names:
                name = _fresh_name(f"{_stage_name(stage)}_{variable.name}", taken)
                _rename(stage, functions, variable.name, name)
                variable.name = name
            variable.parent = program
            names.add(variable.name)
            derived.append(variable)
        stage.local_variables = [v for v in kept if all(v is not m for m in moving)]
    # The program's constants may use the specialization constants, and the computed ones may use the program's.
    program.global_variables = hoisted + module + derived
    return len(hoisted) + len(derived)


def _computed_from(variables, names):
    """The constants of ``variables`` that read one of ``names``, and the constants those read, in order."""
    constants = [
        variable
        for variable in variables
        if type(variable) is A.VariableNode
        and variable.initial_value is not None
        and {str(q).lower() for q in variable.qualifiers or []} & {"const", "constant"}
    ]
    reads = {
        id(variable): {
            node.name
            for node in _walk(variable.initial_value)
            if isinstance(node, A.IdentifierNode)
        }
        for variable in constants
    }
    computed, reached = set(names), set()
    for variable in constants:
        if reads[id(variable)] & computed:
            computed.add(variable.name)
            reached.add(variable.name)
    for variable in reversed(constants):
        if variable.name in reached:
            reached |= reads[id(variable)]
    return [variable for variable in constants if variable.name in reached]


def rename_shared_stage_names(program, target) -> int:
    """Rename a stage's variable that another stage declares differently, for targets with one scope for all."""
    if (
        not isinstance(program, A.ShaderNode)
        or str(target or "").lower() not in _ONE_SCOPE_TARGETS
    ):
        return 0
    first = {}
    module = _module_names(program)
    taken = _declared_names(program)
    renamed = 0
    for stage in _stages(program):
        functions = _functions(stage)
        for variable in getattr(stage, "local_variables", None) or []:
            name = getattr(variable, "name", None)
            if type(variable) is not A.VariableNode or not name:
                continue
            definition = (
                _definition(variable),
                repr(variable.qualifiers),
                repr(variable.attributes),
            )
            if name not in module and first.setdefault(name, definition) == definition:
                continue
            new_name = _fresh_name(f"{_stage_name(stage)}_{name}", taken)
            _rename(stage, functions, name, new_name)
            variable.name = new_name
            renamed += 1
    return renamed
