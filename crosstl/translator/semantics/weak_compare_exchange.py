"""Metal's and WGSL's weak compare-exchange for the targets that have only a compare-exchange returning the old value.

``atomicCompareExchangeWeak(memory, expected, desired)`` stores ``desired`` where ``memory`` holds ``expected``, writes
the old value to ``expected`` and returns whether it stored. SPIR-V, Slang, OpenCL C, Mojo and Rust output have
``atomicCompSwap``, which returns the old value and never fails without a reason, as a weak one may.

:func:`lower_weak_compare_exchange` writes ``exchanged(atomicCompSwap(memory, expected, desired), expected)`` with a
helper function that compares the old value with ``expected`` and replaces it. The exchange is the first argument, so
it reads ``expected`` before the helper writes it.

GLSL and HLSL output have functions of their own for this exchange on structured buffers and workgroup memory. There
only the members of storage blocks (``@glsl_buffer_block``) take the helper.

Slang and HLSL output write an atomic of a buffer as a statement before the one that uses its value, so a loop condition cannot hold
one. The loop tests the condition at the start of its body there; a ``do`` loop skips the test the first time.
"""

from __future__ import annotations

import copy

from .. import ast as A
from .hub_types import BOOL, call_name
from .lane_reads import parse_helper_function
from .rewrite import call, child_slot_list, get_child, set_child
from .scoped_walk import ScopedWalker

__all__ = ["lower_weak_compare_exchange"]

_WEAK = "atomicCompareExchangeWeak"
_TARGETS = frozenset({"vulkan", "spirv", "slang", "opencl", "mojo", "rust"})
# The targets whose own function takes any memory but a storage block.
_BLOCK_TARGETS = frozenset({"opengl", "glsl", "directx", "hlsl"})
_BLOCK = "glsl_buffer_block"
_SPELLINGS = {
    ("i", 32): "int",
    ("u", 32): "uint",
    ("i", 64): "int64_t",
    ("u", 64): "uint64_t",
}


class _WeakExchanges(ScopedWalker):
    infers_locals = True

    def __init__(self, program, blocks=None):
        super().__init__(program)
        self.blocks = blocks  # The only memory to change, or ``None`` for any.
        self.functions = {}
        self.taken = {
            getattr(node, "name", None)
            for node in program.walk()
            if isinstance(node, (A.FunctionNode, A.VariableNode, A.IdentifierNode))
        }

    def _walk(self, node):
        super()._walk(node)
        if isinstance(node, A.VariableNode):
            self.visit(node)

    def visit(self, node):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if not isinstance(child, A.FunctionCallNode) or call_name(child) != _WEAK:
                continue
            arguments = list(child.arguments or [])
            if self.blocks is not None and not (
                arguments and _root(arguments[0]) in self.blocks
            ):
                continue
            expected = self.scope.infer(arguments[1]) if len(arguments) == 3 else None
            if expected is None or expected.lanes != 1:
                continue
            spelling = _SPELLINGS.get((expected.kind, expected.bits))
            if spelling is None:
                continue
            swap = call("atomicCompSwap", arguments)
            swap.annotations["cgl_rule_type"] = expected
            written = call(self._helper(spelling), [swap, copy.deepcopy(arguments[1])])
            written.annotations["cgl_rule_type"] = BOOL
            written.source_location = child.source_location
            set_child(node, field, key, written)

    def _helper(self, spelling):
        if spelling not in self.functions:
            name = f"crossgl_exchanged_{spelling}"
            while name in self.taken:
                name += "_"
            self.taken.add(name)
            self.functions[spelling] = parse_helper_function(
                f"bool {name}({spelling} old, inout {spelling} expected) {{\n"
                "    bool stored = old == expected;\n"
                "    expected = old;\n"
                "    return stored;\n}\n"
            )
        return self.functions[spelling].name


def _root(node):
    """The name of the variable that the member or element ``node`` is part of."""
    while isinstance(node, (A.MemberAccessNode, A.ArrayAccessNode)):
        member = isinstance(node, A.MemberAccessNode)
        node = node.object_expr if member else node.array_expr
    return getattr(node, "name", None)


def _storage_blocks(program):
    return {
        variable.name
        for variable in program.global_variables or []
        if any(
            attribute.name == _BLOCK
            for attribute in getattr(variable, "attributes", None) or []
        )
    }


def _calls_weak(node):
    return isinstance(node, A.ASTNode) and any(
        isinstance(child, A.FunctionCallNode) and call_name(child) == _WEAK
        for child in node.walk()
    )


def _true():
    return A.LiteralNode(True, A.PrimitiveType("bool"))


def _statements(body):
    return body.statements if isinstance(body, A.BlockNode) else [body]


def _leave_unless(condition):
    return A.IfNode(A.UnaryOpNode("!", condition), A.BlockNode([A.BreakNode()]))


def _test_in_loop_bodies(program, taken):
    """Move the loop conditions that hold a weak exchange into the bodies of their loops."""
    for node in list(program.walk()):
        if not isinstance(node, A.BlockNode) or not isinstance(node.statements, list):
            continue
        for index in reversed(range(len(node.statements))):
            loop = node.statements[index]
            if not isinstance(loop, (A.WhileNode, A.ForNode, A.DoWhileNode)):
                continue
            if not _calls_weak(loop.condition):
                continue
            test, body = loop.condition, _statements(loop.body)
            if not isinstance(loop, A.DoWhileNode):
                loop.condition = _true()
                loop.body = A.BlockNode([_leave_unless(test), *body])
                continue
            again = "tested"
            while again in taken:
                again += "_"
            taken.add(again)
            assign = A.AssignmentNode(A.IdentifierNode(again), _true())
            node.statements[index : index + 1] = [
                A.VariableNode(
                    again,
                    A.PrimitiveType("bool"),
                    A.LiteralNode(False, A.PrimitiveType("bool")),
                ),
                A.WhileNode(
                    _true(),
                    A.BlockNode(
                        [
                            A.IfNode(
                                A.IdentifierNode(again),
                                A.BlockNode([_leave_unless(test)]),
                            ),
                            A.ExpressionStatementNode(assign),
                            *body,
                        ]
                    ),
                ),
            ]


def lower_weak_compare_exchange(program, target) -> int:
    """Rewrite these calls of ``program`` in place for ``target``; returns how many helpers it added."""
    target = str(target or "").lower()
    if target not in _TARGETS | _BLOCK_TARGETS or not isinstance(program, A.ShaderNode):
        return 0
    if any(isinstance(n, A.FunctionNode) and n.name == _WEAK for n in program.walk()):
        return 0
    if not any(
        isinstance(node, A.FunctionCallNode) and call_name(node) == _WEAK
        for node in program.walk()
    ):
        return 0
    blocks = _storage_blocks(program) if target in _BLOCK_TARGETS else None
    if blocks is not None and not blocks:
        return 0
    lowering = _WeakExchanges(program, blocks)
    if target in ("slang", "directx", "hlsl"):
        _test_in_loop_bodies(program, lowering.taken)
    lowering.run_program()
    program.functions = [*lowering.functions.values(), *(program.functions or [])]
    return len(lowering.functions)
