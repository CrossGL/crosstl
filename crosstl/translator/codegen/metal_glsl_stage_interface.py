"""The interface of a tessellation stage in the GLSL form, taken out of its program.

GLSL declares a stage's inputs and outputs at program scope, as variables or as interface blocks (GLSL 4.60 sections
4.3.4, 4.3.6 and 4.3.9), and the SPIR-V importer declares them in the stage. A Metal kernel or patch function has
neither, so :mod:`.metal_glsl_tessellation_control` and :mod:`.metal_glsl_tessellation` take them away with
:func:`take_stage_interface` and give the stage buffers, parameters or structures instead.
"""

from __future__ import annotations

from .. import ast as A
from ..semantics.hub_types import call_name
from ..semantics.stage_varyings import attribute_text, slots, stages
from .hlsl_glsl_tessellation import _direction, _is_patch
from .hlsl_glsl_tessellation_helpers import identifier_names

__all__ = [
    "StageFunctions",
    "builtin_name",
    "plain_structure_names",
    "take_stage_interface",
]

_POINT_ARRAYS = frozenset({"gl_in", "gl_out"})


def builtin_name(variable):
    """The built-in that a stage variable is: its ``@gl_...`` attribute's, else its own ``gl_`` name."""
    names = [
        str(getattr(attribute, "name", "")) for attribute in variable.attributes or []
    ]
    for name in names:
        if name.startswith("gl_"):
            return name
    if variable.name.startswith("gl_") and "location" not in names:
        return variable.name
    return None


class StageFunctions:
    """The functions of ``ast`` that its stages reach."""

    def __init__(self, ast, stage):
        self.ast = ast
        self.stage = stage
        self.by_name = {}
        for function in [*(ast.functions or []), *(stage.local_functions or [])]:
            self.by_name.setdefault(function.name, []).append(function)
        self.own = self.reachable(stage.entry_point)

    def reachable(self, entry):
        """``entry`` and every function that it calls, directly or not."""
        found, pending = [], [entry]
        while pending:
            function = pending.pop()
            if function.body is None or any(function is seen for seen in found):
                continue
            found.append(function)
            for _parent, _field, _key, node in slots(function.body):
                if isinstance(node, A.FunctionCallNode):
                    pending += self.by_name.get(call_name(node), [])
        return found

    def others(self):
        """The functions that the program's other stages reach."""
        return [
            function
            for stage in stages(self.ast)
            if stage is not self.stage
            and getattr(stage, "entry_point", None) is not None
            for function in self.reachable(stage.entry_point)
        ]

    def refuse_shared(self, names, refuse):
        """Refuse a function that uses one of ``names``, the stage's own, and that another stage calls too."""
        for function in self.others():
            if not any(function is own for own in self.own):
                continue
            touched = sorted(identifier_names(function.body) & names)
            if touched:
                refuse(
                    f"the helper '{function.name}' uses the stage variable '{touched[0]}' and another stage calls "
                    "it too"
                )


def _block(struct):
    """``(instance name or None, qualifiers, whether an array)`` of a GLSL interface block, else None."""
    qualifiers, instance, array = None, None, False
    for attribute in struct.attributes or []:
        arguments = [attribute_text(node) for node in attribute.arguments or []]
        if attribute.name == "glsl_interface_block":
            qualifiers = {str(argument).lower() for argument in arguments}
        elif attribute.name == "glsl_interface_instance":
            instance = arguments[0]
        elif attribute.name == "glsl_interface_array":
            array = True
    return None if qualifiers is None else (instance, qualifiers, array)


def _block_variables(struct, instance, array):
    """The variables that stand for an interface block, which becomes a plain structure if it has an instance name."""
    location = [
        attribute for attribute in struct.attributes if attribute.name == "location"
    ]
    if instance is None:
        return [
            A.VariableNode(
                member.name,
                member.member_type,
                attributes=[*(member.attributes or []), *location],
            )
            for member in struct.members
        ]
    struct.attributes = []
    block_type = A.NamedType(struct.name)
    if array:
        block_type = A.ArrayType(block_type, None)
    return [A.VariableNode(instance, block_type, attributes=location)]


def take_stage_interface(functions, patch_direction, refuse):
    """Take the interface of a stage out of its program; returns ``[(variable, direction, patch)]``.

    ``functions`` are the stage's :class:`StageFunctions` and ``patch_direction`` is that of its per-patch variables,
    ``"input"`` or ``"output"``. An interface block with an instance name is one variable of the block's type, and
    each member of a block without one is a variable. A variable at program scope that this stage doesn't use stays
    when the program has other stages.
    """
    ast, stage = functions.ast, functions.stage
    alone = len(stages(ast)) == 1
    used = identifier_names(*(function.body for function in functions.own))
    others = identifier_names(*(function.body for function in functions.others()))
    found = []

    def owned(names, direction, patch):
        if alone:
            return True
        if patch:
            return direction == patch_direction
        if not names & used:
            return False
        if names & others:
            refuse(
                f"another stage uses the stage variable '{sorted(names & others)[0]}' too"
            )
        return True

    kept = []
    for variable in ast.global_variables or []:
        direction = (
            _direction(variable) if isinstance(variable, A.VariableNode) else None
        )
        if direction and owned({variable.name}, direction, _is_patch(variable)):
            found.append((variable, direction, _is_patch(variable)))
        else:
            kept.append(variable)
    ast.global_variables = kept
    kept = []
    for struct in ast.structs or []:
        block = _block(struct)
        if block is None:
            kept.append(struct)
            continue
        instance, qualifiers, array = block
        if struct.name == "gl_PerVertex" and instance in _POINT_ARRAYS:
            continue
        direction = "output" if "out" in qualifiers else "input"
        patch = "patch" in qualifiers
        names = {instance} if instance else {member.name for member in struct.members}
        if not owned(names, direction, patch):
            kept.append(struct)
            continue
        if instance is not None:
            kept.append(struct)
        found += [
            (variable, direction, patch)
            for variable in _block_variables(struct, instance, array)
        ]
    ast.structs = kept
    kept = []
    for variable in stage.local_variables or []:
        direction = (
            _direction(variable) if isinstance(variable, A.VariableNode) else None
        )
        if direction:
            found.append((variable, direction, _is_patch(variable)))
        else:
            kept.append(variable)
    stage.local_variables = kept
    return found


def plain_structure_names(ast, records):
    """The names of ``records`` and of the structures they hold, whose members are no interface."""
    declared = {struct.name: struct for struct in ast.structs or []}
    names, pending = set(), [struct.name for struct in records]
    while pending:
        name = pending.pop()
        if name in names or name not in declared:
            continue
        names.add(name)
        for member in declared[name].members:
            value_type = member.member_type
            while isinstance(value_type, A.ArrayType):
                value_type = value_type.element_type
            if isinstance(value_type, A.NamedType):
                pending.append(value_type.name)
    return names
