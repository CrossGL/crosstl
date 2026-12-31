"""The values of a function's own constants in the arguments of generics.

In ``const uint K = 4u; h<K + 1u>(a)`` the argument names a constant that only the function around the call knows, so
neither the instance of ``h`` nor that of ``Vec<uint, K>`` can name it. Its value takes the place of its name.
"""

from __future__ import annotations

import re

from .. import ast as A
from ..codegen.generic_value_arguments import value_argument_expression
from .binding_constants import _ConstantTable, _Unresolved
from .rewrite import child_slot_list, get_child
from .scoped_walk import program_stages

__all__ = ["write_local_constants_in_generic_arguments"]

_NAME = re.compile(r"(?<![\w.:])[A-Za-z_]\w*(?!\s*(?:::|\w))")
_INTEGERS = frozenset(
    "bool int uint int16_t uint16_t int64_t uint64_t i32 u32 i16 u16 i64 u64".split()
)
_KEEP_GENERICS = frozenset({"", "cgl", "crossgl"})
_TYPE_FIELDS = ("var_type", "target_type")


def write_local_constants_in_generic_arguments(program, target) -> int:
    """Replace the local constants that generic arguments in ``program`` name by their values; returns how many."""
    if not isinstance(program, A.ShaderNode) or target in _KEEP_GENERICS:
        return 0
    functions = [*(program.functions or [])]
    structs = [*(program.structs or [])]
    for stage in program_stages(program):
        functions += [*(stage.local_functions or []), stage.entry_point]
    functions = [item for item in functions if isinstance(item, A.FunctionNode)]
    if not any(
        getattr(item, "generic_params", None) for item in (*functions, *structs)
    ):
        return 0
    constants = _LocalConstants(program)
    for function in functions:
        if function.body is not None:
            parameters = [item.name for item in function.parameters or []]
            constants.scopes = [dict.fromkeys(parameters)]
            constants.walk(function.body)
    return constants.replaced


class _LocalConstants:
    def __init__(self, program):
        self.program, self.table = program, None
        self.scopes, self.replaced = [], 0

    def lookup(self, name):
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        return None

    def is_free(self, name):
        return not any(name in scope for scope in self.scopes)

    def walk(self, node):
        scoped = isinstance(node, (A.BlockNode, A.ForNode))
        if scoped:
            self.scopes.append({})
        for field, key in child_slot_list(node):
            self.walk(
                getattr(node, field) if key is None else get_child(node, field, key)
            )
        for field in _TYPE_FIELDS:
            self.write_type(getattr(node, field, None))
        if isinstance(node, A.FunctionCallNode):
            self.write_arguments(getattr(node, "generic_args", None))
        elif isinstance(node, A.IdentifierNode) and "<" in node.name:
            head, bracket, arguments = node.name.partition("<")
            name = f"{head}{bracket}{self.written(arguments)}"
            if name != node.name:
                node.name = name
                if hasattr(node, "identifier"):
                    node.identifier = name
        elif isinstance(node, A.VariableNode):
            self.scopes[-1][node.name] = self.value_text(node)
        if scoped:
            self.scopes.pop()

    def written(self, text):
        def value(match):
            known = self.lookup(match[0])
            self.replaced += known is not None
            return known or match[0]

        return _NAME.sub(value, text)

    def write_type(self, node):
        if isinstance(node, A.TypeNode):
            for field in ("element_type", "pointee_type", "referenced_type"):
                self.write_type(getattr(node, field, None))
            self.write_arguments(getattr(node, "generic_args", None))

    def write_arguments(self, arguments):
        for index, argument in enumerate(arguments or []):
            name = getattr(argument, "name", None)
            known = self.lookup(name) if isinstance(name, str) else None
            if known is not None:
                arguments[index] = value_argument_expression(known) or argument
                self.replaced += 1
            elif isinstance(argument, A.TypeNode):
                self.write_type(argument)
            elif isinstance(argument, A.ExpressionNode):
                text = self.spelled(argument)
                if text is not None:
                    text = self.evaluated(text)
                    arguments[index] = value_argument_expression(text) or argument

    def value_text(self, variable):
        """What the constant ``variable`` stands for, or ``None`` when it is no integer known here."""
        qualifiers = {str(item) for item in variable.qualifiers or []}
        kind = str(getattr(variable.var_type, "name", ""))
        if "const" not in qualifiers or (kind and kind not in _INTEGERS):
            return None
        text = self.spelled(variable.initial_value)
        if text is None or kind == "bool":
            return text
        return self.evaluated(f"{kind}({text})" if kind else text)

    def evaluated(self, text):
        """The number that ``text`` is; ``N * 2`` of a type parameter ``N`` has a value for each instance."""
        if self.table is None:
            self.table = _ConstantTable(self.program)
        try:
            return str(self.table.evaluate(value_argument_expression(text)))
        except _Unresolved:
            return text

    def spelled(self, value):
        """The text of an integer expression without this function's names, or ``None``."""
        if isinstance(value, A.LiteralNode):
            if isinstance(value.value, bool):
                return str(value.value).lower()
            return str(value.value) if isinstance(value.value, int) else None
        if isinstance(value, A.IdentifierNode):
            for scope in reversed(self.scopes):
                if value.name in scope:
                    return scope[value.name]
            return value.name if re.fullmatch(r"[\w:]+", value.name) else None
        if isinstance(value, A.MemberAccessNode):
            owner = getattr(value.object_expr, "name", None)
            is_type = isinstance(owner, str) and self.is_free(owner)
            return f"{owner}::{value.member}" if is_type else None
        if isinstance(value, A.UnaryOpNode) and value.op in {"-", "+", "~", "!"}:
            operand = self.spelled(value.operand)
            return operand and f"({value.op}{operand})"
        if isinstance(value, A.BinaryOpNode):
            left, right = self.spelled(value.left), self.spelled(value.right)
            return left and right and f"({left} {value.op} {right})"
        if isinstance(value, A.FunctionCallNode) and len(value.arguments or []) == 1:
            kind = getattr(value.function, "name", None)
            operand = self.spelled(value.arguments[0]) if kind in _INTEGERS else None
            return operand and f"{kind}({operand})"
        return None
