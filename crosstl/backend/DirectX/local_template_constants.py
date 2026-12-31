"""The values of a function's or structure's own constants in template arguments, for the HLSL and Slang readers.

In ``static const uint K = 4; h<K + 1>(a)`` the argument names a constant that only the function around the call
knows, or only the structure of the method around it. Neither the instance of ``h`` nor a CrossGL generic function can name it, and ``vector<float, K>`` has to have
a size before its type is known, so the value takes the place of the name.
"""

from __future__ import annotations

import re
from collections import ChainMap

from ..common_ast import (
    AssignmentNode,
    BinaryOpNode,
    CastNode,
    MemberAccessNode,
    UnaryOpNode,
    VariableNode,
    VectorConstructorNode,
)
from .program_types import fields, is_node
from .template_constants import INTEGER_WIDTHS, ConstantExpressions, converted

__all__ = ["write_local_constants_in_template_arguments"]

_TEMPLATED = re.compile(r"\w\s*<")
_NAME = re.compile(r"(?<![\w.:])[A-Za-z_]\w*(?:\s*(?:::|\.)\s*[A-Za-z_]\w*)*")
_NEGATIVE_ARGUMENT = re.compile(r"([<,]\s*)\((-\d+)\)(?=\s*[,>])")
_WORD = re.compile(r"[\w:.]+")


def write_local_constants_in_template_arguments(ast):
    """Replace the local constants that template arguments in ``ast``'s functions name by their values."""
    _LocalConstants(ast).run()


class _LocalConstants(ConstantExpressions):
    def __init__(self, ast):
        super().__init__()
        self.ast = ast
        self.aliases = {
            alias.name: str(getattr(alias, "alias_type", None))
            for alias in getattr(ast, "typedefs", None) or []
            if getattr(alias, "template_parameters", None) is None
        }
        self.enums = {
            getattr(node, "name", None) for node in getattr(ast, "enums", None) or []
        }

    def resolve_text(self, text):
        return text

    def lineage(self, _name):
        return ()

    def run(self):
        for item in getattr(self.ast, "global_variables", None) or []:
            variable, value = _declaration(item)
            if variable is not None and "const" in (variable.qualifiers or []):
                value = self.constant(value)
                if value is not None:
                    self.constants[variable.name] = converted(value, variable.vtype)
        structs = {
            struct.name: struct
            for struct in getattr(self.ast, "structs", None) or []
            if hasattr(struct, "members")
        }
        members = {name: self.member_values(name, structs) for name in structs}
        qualified = {
            f"{struct}::{name}": text
            for struct, values in members.items()
            for name, text in values.items()
            if not getattr(structs[struct], "template_parameters", None)
            and not getattr(structs[struct], "generic_parameters", None)
        }
        for function in getattr(self.ast, "functions", None) or []:
            self.run_function(function, qualified)
        for name, struct in structs.items():
            for method in getattr(struct, "methods", None) or []:
                self.run_function(method, members[name], qualified)

    def run_function(self, function, *outer):
        names = dict.fromkeys(
            getattr(item, "name", None) for item in function.params or []
        )
        function.body = self.rewritten(function.body, ChainMap(names, *outer))

    def member_values(self, name, structs, seen=()):
        """``{member: text}`` for the static constants of the structure ``name`` and of its bases."""
        struct = structs.get(name)
        if struct is None or name in seen:
            return {}
        known = {}
        for base in [
            *(getattr(struct, "base_classes", None) or []),
            *(getattr(struct, "conformances", None) or []),
        ]:
            known.update(self.member_values(str(base), structs, (*seen, name)))
        for member in struct.members or []:
            variable, value = _declaration(member)
            if variable is not None and "static" in (variable.qualifiers or []):
                known[variable.name] = self.value_text(variable, value, ChainMap(known))
        return {name: text for name, text in known.items() if text is not None}

    def rewritten(self, value, known):
        """``value`` with the constants in ``known``, ``{name: text}``, written in its template arguments."""
        if isinstance(value, str):
            return self.written(value, known)
        if isinstance(value, list):
            value[:] = [self.rewritten(item, known) for item in value]
            return value
        if not is_node(value):
            return value
        variable, initializer = _declaration(value)
        # A declaration reaches the statements behind it, any other node keeps its own to itself.
        scope = known.new_child() if variable is None else known
        for name, item in fields(value):
            if variable is not value or name != "name":
                setattr(value, name, self.rewritten(item, scope))
        if variable is not None and isinstance(variable.name, str):
            known[variable.name] = self.value_text(variable, initializer, known)
        return value

    def written(self, text, known):
        if "<" not in text or text[:1] in {'"', "'"} or not _TEMPLATED.search(text):
            return text
        head, bracket, arguments = text.partition("<")

        def value(match):
            name = re.sub(r"\s+", "", match[0]).replace(".", "::")
            return known.get(name) or match[0]

        arguments = _NAME.sub(value, arguments)
        return _NEGATIVE_ARGUMENT.sub(r"\1\2", f"{head}{bracket}{arguments}")

    def value_text(self, variable, initializer, known):
        """What the constant ``variable`` stands for, or ``None`` when that is no integer known here."""
        if (
            "const" not in (variable.qualifiers or [])
            or getattr(variable, "array_sizes", None)
            or initializer is None
        ):
            return None
        kind = str(variable.vtype)
        while kind in self.aliases:
            kind = self.aliases[kind]
        text = self.spelled(initializer, known)
        if text is None or kind in self.enums:
            return text
        value = self.constant(text)
        if kind == "bool":
            return f"({text})" if value is None else str(bool(value)).lower()
        if kind not in INTEGER_WIDTHS:
            return None
        # ``K = N * 2`` of a template parameter ``N`` has a value for each instance.
        if value is None:
            return f"({text})"
        value = converted(value, kind)
        return f"({value})" if value < 0 else str(value)

    def spelled(self, value, known):
        """The text of an integer expression without this function's names, or ``None``."""
        if isinstance(value, bool):
            return str(value).lower()
        if isinstance(value, VariableNode) and not value.vtype:
            value = value.name
        if isinstance(value, (int, str)):
            text = str(value)
            if _WORD.fullmatch(text) is None or re.fullmatch(r"\d+\.\w*|\.\w+", text):
                return None
            return known[text] if text in known else text
        if isinstance(value, MemberAccessNode):
            owner = self.spelled(value.object, known)
            if owner is None:
                return None
            name = f"{owner}.{value.member}"
            return known.get(name.replace(".", "::")) or name
        if isinstance(value, UnaryOpNode) and value.op in {"-", "+", "~", "!"}:
            operand = self.spelled(value.operand, known)
            return None if operand is None else f"({value.op}{operand})"
        if isinstance(value, BinaryOpNode):
            left = self.spelled(value.left, known)
            right = self.spelled(value.right, known)
            if left is None or right is None:
                return None
            return f"({left} {value.op} {right})"
        return self.converted_text(value, known)

    def converted_text(self, value, known):
        """``uint(3)`` and ``(uint)3`` as the number they give."""
        if isinstance(value, CastNode):
            kind, operand = value.target_type, value.expression
        elif isinstance(value, VectorConstructorNode) and len(value.args) == 1:
            kind, operand = value.type_name, value.args[0]
        else:
            return None
        number = self.constant(self.spelled(operand, known))
        if number is None or kind not in INTEGER_WIDTHS:
            return None
        return f"({converted(number, kind)})"


def _declaration(node):
    """``(variable, its value)`` when ``node`` declares a variable, as HLSL's or as Slang's reader writes it."""
    if isinstance(node, VariableNode) and node.vtype:
        return node, getattr(node, "value", None)
    if (
        isinstance(node, AssignmentNode)
        and isinstance(node.left, VariableNode)
        and node.left.vtype
    ):
        return node.left, node.right
    return None, None
