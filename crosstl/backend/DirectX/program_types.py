"""What the declarations of an HLSL program say about the types of its expressions.

:class:`ProgramTypes` answers for the program's structures, functions, aliases and enumerations, which
:class:`~crosstl.backend.DirectX.expression_types.ExpressionTypes` asks for. A pass over the program derives from it.
"""

from __future__ import annotations

from ..common_ast import FunctionNode, VariableNode
from .buffer_pointers import is_buffer_pointer, pointer_cast_type
from .expression_types import ExpressionTypes, numeric_shape, numeric_type
from .function_templates import TemplateParameter
from .template_constants import ConstantExpressions

__all__ = ["ProgramTypes", "fields", "is_node", "strings"]

_SKIPPED_FIELDS = frozenset(
    {"parent", "source_location", "op", "operator", "semantic", "register"}
)


def _has_parameters(node):
    return bool(getattr(node, "template_parameters", None))


def fields(node):
    return [
        (name, value)
        for name, value in vars(node).items()
        if name not in _SKIPPED_FIELDS and value is not None
    ]


def is_node(value):
    return hasattr(value, "__dict__") and not isinstance(
        value, (int, TemplateParameter)
    )


def strings(value, seen=None):
    """Every string under ``value``."""
    seen = set() if seen is None else seen
    if isinstance(value, str):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from strings(item, seen)
    elif is_node(value) and id(value) not in seen:
        seen.add(id(value))
        for _, item in fields(value):
            yield from strings(item, seen)


class ProgramTypes(ConstantExpressions):
    """The types of the names and expressions of ``ast``."""

    def __init__(self, ast):
        super().__init__()
        self.ast = ast
        self.types = ExpressionTypes(self)
        self.structs, self.functions, self.globals = {}, {}, {}
        self.aliases = {
            alias.name: alias for alias in getattr(ast, "typedefs", None) or []
        }
        self.enumerators, self.enums = {}, set()

    def resolve_text(self, text):
        """``text`` with the templates it spells replaced by the names of their instances."""
        return text

    def name_enumerators(self):
        """Fill ``enumerators`` and ``enums``."""
        values, names = self.enumerators, self.enums
        for enum in getattr(self.ast, "enums", None) or []:
            names.add(enum.name)
            following = 0
            for name, value in enum.members or []:
                if value is not None:
                    following = self.constant(value, values)
                if following is None:
                    break
                values[f"{enum.name}::{name}"] = following
                if not getattr(enum, "is_scoped", False):
                    values[name] = following
                following += 1

    def canonical(self, type_name):
        """``type_name`` with its aliases expanded and its templates instantiated."""
        text = self.resolve_text(str(type_name).strip())
        shape = numeric_shape(text)
        if shape is not None:
            return numeric_type(*shape)
        alias = self.aliases.get(text)
        if alias is not None and not _has_parameters(alias) and not alias.array_sizes:
            return self.canonical(alias.alias_type)
        return text

    def declared(self, type_name, array_sizes):
        """The type pair of a declaration, or ``None`` when an array extent is not known."""
        dims = []
        for size in array_sizes or []:
            extent = self.constant(size) if size is not None else 0
            if extent is None:
                return None
            dims.append(extent)
        alias = self.aliases.get(str(type_name).strip())
        if alias is not None and not _has_parameters(alias) and alias.array_sizes:
            inner = self.declared(alias.alias_type, alias.array_sizes)
            return (inner[0], tuple(dims) + inner[1]) if inner is not None else None
        return self.canonical(type_name), tuple(dims)

    def lineage(self, name):
        """The structure ``name`` and its bases."""
        pending, seen = [name], set()
        while pending:
            struct = self.structs.get(pending.pop())
            if struct is None or struct.name in seen:
                continue
            seen.add(struct.name)
            yield struct
            pending.extend(
                self.canonical(base)
                for base in getattr(struct, "base_classes", None) or []
            )

    def struct_member(self, type_name, name):
        for struct in self.lineage(type_name):
            for member in struct.members or []:
                if isinstance(member, VariableNode) and member.name == name:
                    return self.declared(member.vtype, member.array_sizes)
        return None

    def _methods(self, type_name, name):
        for struct in self.lineage(type_name):
            for method in getattr(struct, "methods", None) or []:
                if isinstance(method, FunctionNode) and method.name == name:
                    yield struct, method

    def method_result(self, type_name, name, arguments):
        return self._common_result(
            [method for _, method in self._methods(type_name, name)], arguments
        )

    def function_result(self, name, arguments):
        pointer = pointer_cast_type(name) or name
        if is_buffer_pointer(self.canonical(pointer)):
            return self.canonical(pointer), ()
        if "::" in name:
            owner, method = name.rsplit("::", 1)
            return self.method_result(owner, method, arguments)
        return self._common_result(self.functions.get(name) or [], arguments)

    def _common_result(self, functions, arguments):
        results = {
            self.canonical(function.return_type)
            for function in functions
            if not _has_parameters(function)
            and len(function.params or []) >= len(arguments)
        }
        return (results.pop(), ()) if len(results) == 1 else None

    def scoped_value(self, name):
        if name in {"true", "false"}:
            return "bool", ()
        owner, _, member = name.rpartition("::")
        if owner in self.enums:
            return owner, ()
        if owner:
            return self.struct_member(owner, member)
        return ("int", ()) if name in self.enumerators else None
