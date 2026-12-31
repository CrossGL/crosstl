"""Calls and subscripts in which a later part changes what an earlier part names.

GLSL and HLSL evaluate the arguments of a call from the left to the right, and an ``out`` or ``inout`` argument is a
place that is chosen, and copied, in its turn (GLSL 4.60 section 6.1.1)::

    put(list[i], i++);      // writes the element that i named before the step
    put(n, n++);            // put gets the old n, and its result replaces the stepped one

WGSL has no steps inside expressions, so its generator runs them in front of the call, and passes a pointer to the
place, which then names another element or holds another value. slangc passes the place itself, and glslang, the reference
compiler of GLSL, reads every argument that is only a name or a part of one after it evaluated them all, also those that
the function does not write. :func:`order_call_arguments` keeps the index and the value in locals first, as
:mod:`.value_steps` does for the elements of buffers::

    uint index_0 = i; uint operand_0 = i++; put(list[index_0], operand_0);

A reference of C++ stays a name for its argument, so :mod:`.reference_call_order` settles these calls before. The GLSL
generator writes ``f(n, n++)`` for a local ``n`` itself, as one expression (``opengl_call_order``).

The indices of ``grid[i][i++]`` follow the same order. The SPIR-V generator evaluates the last one first, and HLSL holds
the columns of a CrossGL matrix as rows, so that its text swaps the two. The first index becomes a local there as well.
For HLSL and Slang sources, which have orders of their own (:mod:`.subscript_order`), it does so in every target.

HLSL has no structure constructor inside an expression that evaluates its arguments in this order, so ``Pair(i++, i).x``
gets a declaration for the structure there. The generator does it itself for ``T x = f(Pair(i++, j));``.
"""

from __future__ import annotations

from .. import ast as A
from .assignment_order import assignment_order
from .expression_effects import LazyExpressionEffects
from .hub_types import call_name
from .rewrite import is_pure, iter_subtree_nodes
from .scoped_walk import program_stages
from .value_steps import STEPS, ValueStepSplitter, ValueStepTypes, indices, place_path

__all__ = ["order_call_arguments"]

_READ_LATE = frozenset({"opengl", "glsl", "gles", "opengles", "webgl"})
_NAMES = (A.IdentifierNode, A.LiteralNode)
_MOVED = frozenset({"wgsl", "webgpu"})
_CALLS = _READ_LATE | _MOVED | {"slang"}
_HLSL = frozenset({"directx", "hlsl", "dx11", "dx12", "d3d11", "d3d12"})
_SUBSCRIPTS = _HLSL | {"vulkan", "spirv", "slang"}


def order_call_arguments(program, target) -> int:
    """Settle the calls of ``program`` whose later arguments change earlier ones, and the subscripts with such indices;
    returns how many statements changed."""
    target = str(target or "").lower()
    if not isinstance(program, A.ShaderNode):
        return 0
    if target not in _CALLS | _SUBSCRIPTS and not assignment_order(program).rows_first:
        return 0
    found = _Reordered(program, target)
    found.run_program()
    return _Splitter(program, found).run() if found.holders else 0


class _Reordered(ValueStepTypes):
    """Finds the calls to settle, for GLSL also those that write none of their arguments, and the subscripts."""

    def __init__(self, program, target):
        super().__init__(program)
        self.target = target
        self.read_late = target in _READ_LATE
        # The generator writes the changes in a later argument in front of the call, and so of a call in an index.
        self.moves_changes = target in _MOVED
        self.effects = LazyExpressionEffects(program)
        self.passed = None
        self.shared = {
            declaration.name
            for owner in (program, *program_stages(program))
            for field in ("global_variables", "local_variables")
            for declaration in getattr(owner, field, None) or []
        }

    visit_empty_slots = True

    def visit_slots(self, node, slots):
        if not isinstance(node, A.VariableNode):
            self.visit(node, slots)

    def splits_access(self, node, subscripts):
        parts = [access.index_expr for access in subscripts]
        if self.target not in _SUBSCRIPTS and parts == indices(node):
            return False
        return self.conflict(parts)

    def is_passed(self, node):
        """Whether the HLSL generator declares the structure ``node`` itself: an argument of the function that gives a
        local its value, when no argument changes what another one reads."""
        if self.passed is None:
            functions = self.effects.effects.groups
            self.passed = {
                id(argument)
                for local in iter_subtree_nodes(self.program)
                if isinstance(local, A.VariableNode)
                and isinstance(local.initial_value, A.FunctionCallNode)
                and call_name(local.initial_value) in functions
                and not self.conflict(local.initial_value.arguments)
                for argument in local.initial_value.arguments
            }
        return id(node) in self.passed and not self.conflict(node.arguments)

    def conflict(self, parts):
        """Whether the order of ``parts`` matters."""
        return any(
            self.follow(first, second)
            for position, first in enumerate(parts)
            for second in parts[position + 1 :]
        )

    def follow(self, first, second):
        """Whether it matters that ``first`` is evaluated before ``second``."""
        reads, writes = self.effects.of(first)
        later_reads, later_writes = self.effects.of(second)
        return bool(later_writes & (reads | writes) or later_reads & writes)

    def splits_call(self, node, positions):
        if super().splits_call(node, positions):
            return True
        if isinstance(node, A.ConstructorNode):
            name = getattr(node.constructor_type, "name", None)
        else:
            name = call_name(node)
        if self.target in _HLSL and name in self.scope.structs:
            return bool(self.effects.of(node)[1]) and not self.is_passed(node)
        if self.target not in _CALLS:
            return False
        arguments = node.arguments
        changed = [
            position
            for position, place in enumerate(arguments)
            if place_path(place)[0] is not None
            and any(
                self.changes_place(later, place) for later in arguments[position + 1 :]
            )
        ]
        if not self.read_late:
            return any(position in positions for position in changed)
        functions = changed and self.effects.effects.groups.get(name)
        if not functions:
            return False
        shared = any(place_path(arguments[at])[0] in self.shared for at in changed)
        return shared or not _is_written_in_place(functions, arguments, changed)

    def changes_place(self, later, place):
        reads, writes = self.effects.of(place)
        changed = self.effects.of(later)[1]
        return bool(
            changed & (reads | writes) or self.moves_changes and changed and writes
        )


def _is_written_in_place(functions, arguments, changed):
    """Whether the GLSL generator orders the call itself: names of variables in front, or an element of an array that
    ``functions`` only write, and the changes of these names as arguments."""
    return all(
        isinstance(argument, _NAMES)
        or _is_named_element(argument)
        and all(_only_writes(function, position) for function in functions)
        or position > max(changed)
        and _changes_a_name(argument)
        for position, argument in enumerate(arguments)
    )


def _is_named_element(argument):
    return (
        isinstance(argument, A.ArrayAccessNode)
        and isinstance(argument.array_expr, A.IdentifierNode)
        and isinstance(argument.index_expr, _NAMES)
    )


def _only_writes(function, position):
    parameters = function.parameters or []
    return position < len(parameters) and "out" in {
        str(item).lower() for item in parameters[position].qualifiers or []
    }


def _changes_a_name(argument):
    if isinstance(argument, A.UnaryOpNode):
        return argument.op in STEPS and isinstance(argument.operand, A.IdentifierNode)
    if isinstance(argument, A.AssignmentNode):
        return isinstance(argument.target, A.IdentifierNode) and is_pure(argument.value)
    return isinstance(argument, A.FunctionCallNode) and all(
        isinstance(inner, _NAMES) for inner in argument.arguments
    )


class _Splitter(ValueStepSplitter):
    effects_first = True
