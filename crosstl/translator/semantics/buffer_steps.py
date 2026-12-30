"""Steps of buffer elements inside expressions, for the buffers that a layout pass stores as words."""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name, iter_functions
from .rewrite import child_slot_list, get_child
from .scoped_walk import parameter_type, program_stages
from .value_steps import (
    STEPS,
    ValueStepSplitter,
    ValueStepTypes,
    place_path,
    written_positions,
)

__all__ = ["split_buffer_steps"]


class _Changes(ValueStepTypes):
    """The changes of elements of the buffers whose types a pass replaced; ``declared`` has the types they had."""

    def __init__(self, program, declared, replaced):
        self.declared, self.replaced = declared, replaced
        super().__init__(program)

    def declared_type(self, declaration):
        return self.declared.get(id(declaration)) or super().declared_type(declaration)

    def is_buffer(self, name, declared):
        return any(declared is item for item in self.replaced.get(name, ()))


def _declarations(program):
    yield from program.global_variables or []
    for stage in program_stages(program):
        yield from getattr(stage, "local_variables", None) or []
    for function in iter_functions(program):
        yield from getattr(function, "parameters", None) or []


def _uses_a_change(node, names, written):
    """Whether an expression under ``node`` uses the value of a change of one of ``names``.

    ``written`` has the arguments that the functions of the program write (:func:`.value_steps.written_positions`).
    """
    for slot in child_slot_list(node):
        child = get_child(node, *slot)
        if isinstance(child, A.AssignmentNode):
            places = [child.target]
        elif isinstance(child, A.UnaryOpNode) and child.op in STEPS:
            places = [child.operand]
        elif isinstance(child, A.FunctionCallNode):
            positions = written.get((call_name(child), len(child.arguments)), ())
            places = [child.arguments[position] for position in positions]
        else:
            places = []
        if any(place_path(place)[0] in names for place in places) and not isinstance(
            node, (A.BlockNode, A.ExpressionStatementNode)
        ):
            return True
        if isinstance(child, A.ASTNode) and _uses_a_change(child, names, written):
            return True
    return False


def split_buffer_steps(program, declared) -> int:
    """Write the steps of and assignments to elements inside expressions as statements of their own; returns how many
    statements were split.

    ``declared`` is the result of :func:`.stored_value_types.declared_types` before the pass changed declarations.
    """
    replaced = {}
    for declaration in _declarations(program):
        before = declared.get(id(declaration))
        if before is not None and parameter_type(declaration) is not before:
            replaced.setdefault(declaration.name, []).append(before)
    written = written_positions(program)
    if not any(
        _uses_a_change(function.body, replaced, written)
        for function in iter_functions(program)
        if getattr(function, "body", None) is not None
    ):
        return 0
    changes = _Changes(program, declared, replaced)
    changes.run_program()
    return ValueStepSplitter(program, changes).run()
