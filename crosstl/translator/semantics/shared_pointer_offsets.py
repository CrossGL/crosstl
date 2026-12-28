"""``f(tile + i)`` for a workgroup array, as ``f(&tile[i])``.

SPIR-V output passes the address of an element of workgroup memory to a function, and has no pointer to add an offset
to. Both spellings mean the same in C ([expr.sub]), so :func:`select_shared_elements` writes the second for each
argument that counts on from a workgroup array.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import iter_functions
from .rewrite import child_slots, get_child, set_child
from .scoped_walk import ScopedWalker, program_stages

__all__ = ["declare_shared_memory_first", "select_shared_elements"]

_TARGETS = frozenset({"vulkan", "spirv"})
_SHARED = frozenset({"workgroup", "groupshared", "shared", "threadgroup"})


def _is_shared(declaration) -> bool:
    words = [
        *(getattr(declaration, "qualifiers", None) or []),
        *(getattr(declaration, "resource_qualifiers", None) or []),
    ]
    return any(str(word).lower() in _SHARED for word in words)


def _offset_place(argument):
    """``(tile, i)`` of ``tile + i``, or ``None``."""
    terms = []
    while isinstance(argument, A.BinaryOpNode) and argument.operator == "+":
        terms.insert(0, argument.right)
        argument = argument.left
    if not terms or not isinstance(argument, A.IdentifierNode):
        return None
    index = terms[0]
    for term in terms[1:]:
        index = A.BinaryOpNode(index, "+", term)
    return argument, index


class _Arguments(ScopedWalker):
    def __init__(self, program):
        super().__init__(program)
        declared = list(program.global_variables or [])
        for stage in program_stages(program):
            declared += getattr(stage, "local_variables", None) or []
        for function in iter_functions(program):
            declared += function.parameters or []
        self.shared_types = {
            id(getattr(node, "var_type", None) or getattr(node, "param_type", None))
            for node in declared
            if _is_shared(node)
        }
        self.found = []

    def visit_declaration(self, node):
        if _is_shared(node):
            self.shared_types.add(id(node.var_type))

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode):
            return
        for field, key in child_slots(node):
            place = _offset_place(get_child(node, field, key))
            if place is None:
                continue
            array, index = place
            declared = self.scope.lookup(array.name)
            if isinstance(declared, A.ArrayType) and id(declared) in self.shared_types:
                self.found.append((node, field, key, array, index))


def select_shared_elements(program, target) -> None:
    """Write each argument ``tile + i`` of a workgroup array as the address of an element."""
    if str(target or "").lower() not in _TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return
    walker = _Arguments(program)
    walker.run_program()
    for node, field, key, array, index in walker.found:
        element = A.ArrayAccessNode(array, index)
        set_child(node, field, key, A.UnaryOpNode("&", element))


def declare_shared_memory_first(program, target) -> None:
    """Declare a stage's workgroup memory in the module where a function outside the stage names it.

    The pointers of helpers become indices into the memory they were passed. SPIR-V output writes the functions of a
    module before its stages, so they only know the memory that the module declares.
    """
    if str(target or "").lower() not in _TARGETS:
        return
    named = {
        node.name
        for function in program.functions or []
        for node in function.walk()
        if isinstance(node, A.IdentifierNode)
    }
    stages = [s for s in program_stages(program) if getattr(s, "local_variables", None)]
    declared = [v.name for s in stages for v in s.local_variables]
    declared += [v.name for v in program.global_variables or []]
    for stage in stages:
        moved = [
            variable
            for variable in stage.local_variables
            if _is_shared(variable)
            and variable.name in named
            and declared.count(variable.name) == 1
        ]
        if moved:
            stage.local_variables = [v for v in stage.local_variables if v not in moved]
            program.global_variables = [*(program.global_variables or []), *moved]
