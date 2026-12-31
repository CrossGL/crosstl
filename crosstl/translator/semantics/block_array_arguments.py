"""Values of a GLSL buffer block that a function writes, for outputs that hold the block as bytes.

HLSL and Metal output reach a block through byte offsets, so an array of it is no l-value: ``flip(b.values)`` with
``void flip(inout float values[3])`` has nothing to pass. GLSL copies such an argument in and out (GLSL 4.60 section
6.1.1), and :func:`copy_block_arrays` writes the copies with :mod:`.structured_layout_arguments`::

    float cgl_element_argument0[3] = b.values; flip(cgl_element_argument0); b.values = cgl_element_argument0;

The outputs copy the other arguments of the program's own functions, but not those of a built-in function that the
target lacks, so the outputs of ``uaddCarry(a, b, block.carry)`` are copied here as well.

Neither has an expression for ``i > 0 ? b.first : b.second``, so the choice between arrays of a block becomes an ``if``
that fills a local. HLSL returns an array in a structure or a vector, which it fills from the elements of a local.
"""

from __future__ import annotations

from dataclasses import dataclass

from .. import ast as A
from ..diagnostics import CODE_PREFIX
from ..refusals import TargetRefusal
from .block_increments import block_types
from .hub_types import call_name, iter_functions
from .match_values import type_node
from .rewrite import clone
from .scoped_walk import ScopedWalker
from .statement_split import StatementSplitter
from .structured_layout_arguments import ElementArgumentCopies
from .value_steps import place_path

__all__ = ["BlockArrayArgumentError", "copy_block_arrays"]

_TARGETS = frozenset({"directx", "metal", "slang"})
# Targets that keep whole arrays of a block as they are.
_KEEPS_ARRAYS = frozenset({"slang"})
# Targets that reach a block member by its byte offset, where a built-in function cannot write it.
_COPIES_BUILTIN_OUTPUTS = frozenset({"directx", "metal", "slang"})


class BlockArrayArgumentError(TargetRefusal):
    """A call that writes a whole array of a block where no copy can follow it."""

    code = f"{CODE_PREFIX}block-array-argument"


@dataclass(frozen=True)
class _Place:
    """The type of an array, as :class:`ElementArgumentCopies` wants it."""

    shape: object


class _Arguments(ScopedWalker):
    """Finds the arrays of blocks that calls write, and the chosen arrays that blocks are assigned."""

    def __init__(self, program, blocks, target):
        super().__init__(program)
        self.blocks = blocks
        self.places = {}
        self.target = target
        # The statements whose value is a choice between arrays or a returned array, with the type of the array.
        self.chosen = {}
        self.copies = ElementArgumentCopies(
            program,
            lambda node: self.places.get(id(node)),
            clone,
            lambda reason: _refuse(target, reason),
        )

    def visit(self, node):
        if isinstance(node, A.AssignmentNode):
            self.choose(node, node.value)
        elif isinstance(node, A.ReturnNode):
            self.choose(node, node.value)
            declared = self.array_type(node.value) if self.target == "directx" else None
            if declared is not None:
                self.chosen[id(node)] = node, declared
        elif isinstance(node, A.FunctionCallNode):
            arguments = node.arguments or []
            name = call_name(node)
            builtin = self.target in _COPIES_BUILTIN_OUTPUTS and (
                name not in self.scope.functions
            )
            for index in self.copies.positions(name, len(arguments)):
                if index < len(arguments):
                    declared = self.array_type(arguments[index], builtin)
                    if declared is not None:
                        self.places[id(arguments[index])] = _Place(declared)

    def visit_declaration(self, node):
        self.choose(node, getattr(node, "initial_value", None))

    def choose(self, node, value):
        """Note the statement ``node`` whose ``value`` chooses an array of a block."""
        if not isinstance(value, A.TernaryOpNode):
            return
        for branch in (value.true_expr, value.false_expr):
            declared = self.array_type(branch)
            if declared is not None:
                self.chosen[id(node)] = node, declared

    def array_type(self, node, any_type=False):
        """The type of the array of fixed length that ``node`` names in a block, or ``None``.

        With ``any_type`` it is the type of whatever ``node`` names.
        """
        name = place_path(node)[0]
        if name not in self.blocks:
            return None
        if self.scope.lookup(name) is not self.blocks[name]:
            return None
        declared = self.scope.node_type(node)
        if any_type:
            value = self.scope.infer(node)
            return declared or (type_node(value) if value is not None else None)
        if self.target in _KEEPS_ARRAYS:
            return None
        fixed = isinstance(declared, A.ArrayType) and declared.size is not None
        return declared if fixed else None


class _Choices(StatementSplitter):
    """Writes each choice of an array as an ``if``, and gives each returned array a local."""

    def __init__(self, program, chosen):
        super().__init__(program)
        self.chosen = chosen

    def parts(self, statement):
        node = getattr(statement, "expression", statement)
        found = self.chosen.get(id(node))
        if found is None or getattr(node, "operator", "=") != "=":
            return None
        if isinstance(node, A.VariableNode):
            choice, local = node.initial_value, node
            node.initial_value = None
            # The branches assign it.
            node.qualifiers = [
                item for item in node.qualifiers or [] if str(item) != "const"
            ]
            after = []
        elif isinstance(node, A.ReturnNode):
            choice, local = node.value, self.local("returned_array", found[1], None)
            after = [A.ReturnNode(A.IdentifierNode(local.name))]
        else:
            choice, local = node.value, self.local("chosen_array", found[1], None)
            stored = A.AssignmentNode(node.target, A.IdentifierNode(local.name))
            after = [A.ExpressionStatementNode(stored)]
        if not isinstance(choice, A.TernaryOpNode):
            local.initial_value = choice
            return [local, *after]
        return [local, self.chosen_if(choice, local.name), *after]

    def chosen_if(self, choice, name):
        """The ``if`` that assigns the branches of ``choice`` to ``name``."""
        branches = []
        for value in (choice.true_expr, choice.false_expr):
            if isinstance(value, A.TernaryOpNode):
                branches.append(self.chosen_if(value, name))
                continue
            stored = A.AssignmentNode(A.IdentifierNode(name), value)
            branches.append(A.ExpressionStatementNode(stored))
        return A.IfNode(choice.condition, *(A.BlockNode([line]) for line in branches))


def copy_block_arrays(program, target) -> None:
    """Copy the arrays of ``program``'s blocks around the calls that write them, for ``target``."""
    target = str(target or "").lower()
    if target not in _TARGETS or not isinstance(program, A.ShaderNode):
        return
    blocks = block_types(program)
    if not blocks:
        return
    found = _Arguments(program, blocks, target)
    found.run_program()
    if found.places:
        for function in iter_functions(program):
            if function.body is not None:
                found.copies.rewrite(function)
    if found.chosen:
        _Choices(program, found.chosen).run()


def _refuse(target, reason):
    raise BlockArrayArgumentError(
        f"an array of a GLSL buffer block is held as bytes, and {reason.replace('structured-buffer element', 'whole array')}",
        target=target,
    )
