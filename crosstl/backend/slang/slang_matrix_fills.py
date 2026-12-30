"""Conversions to matrices that Slang makes by itself, written out for CrossGL.

``float2x3 m = 0;``, ``m = x;``, ``f(4)`` for a parameter ``float2x3 m`` and ``return x;`` in a function that returns
a matrix all put the scalar into every component (slangc reports no conversion). CrossGL has no such conversion, and
``mat3x2(x)`` is a diagonal matrix, so the reader treats the value as the cast ``(float2x3)x``, which
:mod:`.slang_matrix_import` writes by columns. A matrix of another element type, as in ``float2x2 m = int2x2(...)``,
becomes a cast too. Slang converts no matrix to another shape.
"""

from __future__ import annotations

from ..common_ast import CastNode, InitializerListNode, TernaryOpNode

__all__ = ["SlangMatrixFillMixin"]


class SlangMatrixFillMixin:
    def reset_matrix_fills(self, functions, structures=()):
        """Remember the types that the parameters of ``functions`` and of the members of ``structures`` have."""
        self.matrix_fill_result = None
        self.matrix_fill_parameters = {}
        for owner, function in (
            *((None, function) for function in functions),
            *(
                (structure.name, method)
                for structure in structures
                for method in getattr(structure, "methods", None) or []
            ),
        ):
            types = [
                None if getattr(each, "array_sizes", None) else each.vtype
                for each in function.params or []
            ]
            self.matrix_fill_parameters.setdefault(function.name, []).append(
                (owner, types)
            )

    def filled_matrix(self, declared, value):
        """``value``, as a cast where a matrix of the type ``declared`` takes it through a conversion."""
        shape = self.slang_matrix_shape(declared) if declared else None
        if shape is None or value is None or isinstance(value, InitializerListNode):
            return value
        if isinstance(value, TernaryOpNode):
            arms = [
                self.filled_matrix(declared, arm)
                for arm in (value.true_expr, value.false_expr)
            ]
            if arms == [value.true_expr, value.false_expr]:
                return value
            return TernaryOpNode(value.condition, *arms)
        given = self.matrix_shape(value)
        if given is None:
            converts = self.matrix_component_count(value) == 1
        else:
            converts = given[0] != shape[0] and given[1:] == shape[1:]
        return CastNode(declared, value) if converts else value

    def filled_branches(self, choice):
        """``c ? 1 : m`` with a number beside a matrix as a matrix."""
        arms = [
            self.matrix_value_type(each)
            for each in (choice.true_expr, choice.false_expr)
        ]
        for typed in arms:
            if typed is not None and not typed[1] and self.slang_matrix_shape(typed[0]):
                return self.filled_matrix(typed[0], choice)
        return choice

    def fill_assigned_matrix(self, assignment):
        """Turn a scalar that ``assignment`` stores in a whole matrix into a cast."""
        target = assignment.left
        if assignment.operator != "=":
            return
        declared = getattr(target, "vtype", None)
        if declared:
            if not getattr(target, "array_sizes", None):
                assignment.right = self.filled_matrix(declared, assignment.right)
            return
        typed = self.matrix_value_type(target)
        if typed is not None and not typed[1]:
            assignment.right = self.filled_matrix(typed[0], assignment.right)

    def filled_arguments(self, name, arguments, receiver=None):
        """The ``arguments`` of a call of the function, structure or, for a ``receiver``, member ``name``, converted."""
        arguments = list(arguments or [])
        for position, wanted in enumerate(
            self._parameter_types(name, len(arguments), receiver)
        ):
            arguments[position] = self.filled_matrix(wanted, arguments[position])
        return arguments

    def _parameter_types(self, name, count, receiver):
        """The type of each of ``count`` arguments, ``None`` where overloads differ."""
        known = self.matrix_fill_parameters.get(name)
        if known is None:
            members = self.struct_member_types.get(name) or {}
            ranks = self.matrix_struct_member_ranks.get(name, {})
            return [
                None if ranks.get(member) else kind for member, kind in members.items()
            ][:count]
        typed = None if receiver is None else self.matrix_value_type(receiver)
        owned = [types for owner, types in known if typed and owner == typed[0]]
        fitting = [
            types
            for types in owned or [types for _, types in known]
            if len(types) >= count
        ]
        if not fitting:
            return []
        return [
            kinds[0] if len(set(kinds)) == 1 else None
            for kinds in list(zip(*(types[:count] for types in fitting)))
        ]
