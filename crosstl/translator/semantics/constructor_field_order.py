"""Structure literals whose fields are written in another order than the structure declares them.

Rust evaluates the values of ``Pair { b: step(&mut v), a: v }`` in the order in which they are written (Rust Reference,
"Evaluation order of operands"), and CrossGL does the same. The targets build a structure from its members in the order
of the declaration, so ``Pair(v, step(v))`` would read ``v`` before the call changes it.

:func:`keep_written_field_order` hands such values to a function, whose arguments keep their order in every target::

    Pair Pair_from_b_a(int b, int a) { return Pair { b: b, a: a }; }
    Pair_from_b_a(step(v), v)

Literals without side effects stay as they are.
"""

from __future__ import annotations

from .. import ast as A
from .declaration_scopes import declared_names
from .hub_types import call_name, iter_functions
from .rewrite import (
    call,
    child_slot_list,
    clone,
    get_child,
    is_pure,
    iter_subtree_nodes,
    pure_user_function_names,
    set_child,
)
from .scoped_walk import program_stages
from .struct_scalar_splats import struct_member_types

__all__ = ["keep_written_field_order"]


def keep_written_field_order(program, target) -> int:
    """Rewrite the structure literals of ``program`` whose order of evaluation matters; returns how many there were.

    Rust output keeps the literals as they are written.
    """
    if (
        target == "rust"
        or not isinstance(program, A.ShaderNode)
        or not any(
            isinstance(node, A.ConstructorNode) and len(node.named_arguments) > 1
            for node in program.walk()
        )
    ):
        return 0
    return _FieldOrder(program).run()


class _FieldOrder:
    def __init__(self, program):
        self.program = program
        self.structures = struct_member_types(program)
        self.pure = pure_user_function_names(iter_functions(program))
        self.impure = {f.name for f in iter_functions(program)} - self.pure
        self.taken = {
            *declared_names(program, include_reads=True),
            *(function.name for function in iter_functions(program)),
            *self.structures,
        }
        self.functions = {}  # (structure, fields) -> name
        self.changed = 0

    def run(self):
        # A function of a stage can name the stage's own structures.
        local = {
            structure.name: stage
            for stage in program_stages(self.program)
            for structure in getattr(stage, "local_structs", None) or []
        }
        for function in list(iter_functions(self.program)):
            self.visit(function.body, local)
        return self.changed

    def visit(self, node, local):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            self.visit(child, local)
            if isinstance(child, A.ConstructorNode) and self.is_reordered(child):
                replacement = self.written_call(child, local)
                replacement.source_location = getattr(child, "source_location", None)
                set_child(node, field, key, replacement)
                self.changed += 1

    def is_reordered(self, node):
        """Whether the fields of ``node`` are in another order than declared, and one of the values has effects."""
        members = self.structures.get(getattr(node.constructor_type, "name", None))
        if not members or node.arguments or node.constructor_type.generic_args:
            return False
        written = list(node.named_arguments)
        declared = [name for name, _ in members if name in node.named_arguments]
        return (
            written != declared
            and len(written) == len(declared)
            and any(map(self.has_effects, node.named_arguments.values()))
        )

    def has_effects(self, value):
        """Whether ``value`` changes something. A function of the program can have the name of a pure built-in one."""
        return not is_pure(value, self.pure) or any(
            isinstance(node, A.FunctionCallNode) and call_name(node) in self.impure
            for node in iter_subtree_nodes(value)
        )

    def written_call(self, node, local):
        """The call of a function that takes the values of ``node`` in the order in which they are written."""
        structure, written = node.constructor_type.name, tuple(node.named_arguments)
        if (structure, written) not in self.functions:
            stem = name = "_".join((structure, "from", *written))
            number = 2
            while name in self.taken:
                name, number = f"{stem}_{number}", number + 1
            self.taken.add(name)
            self.functions[structure, written] = name
            types = dict(self.structures[structure])
            literal = A.ConstructorNode(
                clone(node.constructor_type),
                [],
                {field: A.IdentifierNode(field) for field in written},
            )
            function = A.FunctionNode(
                name,
                clone(node.constructor_type),
                [A.ParameterNode(field, clone(types[field])) for field in written],
                body=A.BlockNode([A.ReturnNode(literal)]),
            )
            owner = local.get(structure)
            functions = (
                self.program.functions if owner is None else owner.local_functions
            )
            functions.insert(0, function)
        return call(
            self.functions[structure, written], list(node.named_arguments.values())
        )
