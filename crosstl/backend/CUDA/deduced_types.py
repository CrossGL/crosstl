"""``decltype(x)`` and the ``auto`` that a function returns, as the types that they stand for in CUDA and HIP programs.

CrossGL has neither, and an ``auto`` in the place of ``decltype(x)`` would take the type of its initializer:
``decltype(x) sum = 0;`` is a ``float`` for a ``float x`` ([dcl.type.decltype]).
"""

from __future__ import annotations

import re

from ..common_ast import (
    ArrayAccessNode,
    BinaryOpNode,
    CastNode,
    FunctionNode,
    MemberAccessNode,
    ReturnNode,
    VariableNode,
)
from .arithmetic_types import promoted_type
from .function_templates import template_parameters
from .record_types import parameter_name, parameter_type, walk

__all__ = ["DeducedTypes", "names_deduced_types"]

_DECLTYPE = re.compile(r"\bdecltype\s*\((?P<expression>(?:[^()]|\([^()]*\))*)\)")
_FIELDS = ("vtype", "target_type")
_ARRAY = re.compile(r"([^&*()\[\]]+?)\s*&?\s*\[[^\[\]]*\]")
_POINTER = re.compile(r"([^&*()\[\]]+?)\s*\*\s*(?:const)?")


def names_deduced_types(function):
    """Whether the types in ``function`` depend on an expression, so that a copy for each argument has to tell them."""
    returned = str(function.return_type)
    return (
        "auto" in returned.split()
        or "decltype" in returned
        or any(
            "decltype" in str(getattr(node, field, ""))
            for node in walk(function.body)
            for field in _FIELDS
        )
    )


class DeducedTypes:
    """Writes the types of ``types``, a ``TypeReader``; ``parsed(source)`` gives the functions of a source text."""

    def __init__(self, types, parsed):
        self.types, self.parsed = types, parsed
        self.expressions = {}

    def expression(self, text):
        """The tree of the expression ``text``, or ``None``."""
        if text not in self.expressions:
            try:
                made = self.parsed(f"__device__ int f() {{ return {text}; }}")
                self.expressions[text] = next(
                    node.value for node in walk(made) if isinstance(node, ReturnNode)
                )
            except (SyntaxError, StopIteration):
                self.expressions[text] = None
        return self.expressions[text]

    def rewrite(self, function):
        """Name the types that ``function`` takes from expressions, where they are known."""

        def named(match):
            text = match["expression"].strip()
            if text.startswith("("):
                return match[0]  # a reference to the object
            node = self.expression(text)
            vtype = None if node is None else self.types.type_of(node, function)
            return match[0] if vtype is None else str(vtype)

        returned = str(function.return_type)
        if "decltype" in returned and "decltype(auto)" not in returned:
            function.return_type = _DECLTYPE.sub(named, returned)
        for node in walk(function.body):
            for field in _FIELDS:
                vtype = getattr(node, field, None)
                if isinstance(vtype, str) and "decltype" in vtype:
                    setattr(node, field, _DECLTYPE.sub(named, vtype))
            if isinstance(node, VariableNode):
                self.name_pointer(node, function)

    def name_pointer(self, node, function):
        """A by-value auto binding to a C array holds its address, not an array copy."""
        words = str(node.vtype).replace("*", " * ").split()
        if "auto" not in words:
            return
        value = node.value
        if isinstance(value, CastNode) and str(value.target_type).rstrip().endswith(
            "*"
        ):
            node.vtype = str(value.target_type)
        if words.count("*") > 1 or set(words) - {"auto", "const", "*"}:
            return
        # auto* initialized by a pointer parameter already carries the
        # indirection. A local pointer can itself be a view of an array.
        if (
            "*" in words
            and isinstance(value, str)
            and any(
                parameter_name(param) == value and "*" in parameter_type(param)
                for param in function.params or ()
            )
        ):
            return
        element = self.pointer_element(value, function)
        if not element:
            return
        # const auto is a constant pointer. In const auto * it is the pointed-to
        # element that is constant. Preserve const already present on the array.
        star = words.index("*") if "*" in words else 0
        if "const" in words[:star] and "const" not in element.split():
            element = "const " + element
        fixed = " const" if "const" in words[star:] else ""
        node.vtype = f"{element} *{fixed}"

    def pointer_element(self, value, function):
        """The element of a one-dimensional array or a simple copy of a pointer."""
        if isinstance(value, BinaryOpNode) and value.op in ("+", "-"):
            element = self.pointer_element(value.left, function)
            offset = value.right
            if not element and value.op == "+":
                element = self.pointer_element(value.right, function)
                offset = value.left
            # Pointer subtraction yields a distance. Require an integral offset.
            if element and promoted_type(self.types.type_of(offset, function)) in {
                "int",
                "unsigned int",
                "long long",
                "unsigned long long",
            }:
                return element
            return None
        if not isinstance(value, (str, ArrayAccessNode, MemberAccessNode, CastNode)):
            return None
        if isinstance(value, str) and not value.isidentifier():
            return None
        raw = self.types.type_of(value, function) or ""
        pointer = _POINTER.fullmatch(raw)
        if pointer:
            return pointer[1]
        array = _ARRAY.fullmatch(raw)
        if not array:
            return None
        element = array[1]
        while isinstance(value, MemberAccessNode) and "const" not in element.split():
            owner = self.types.type_of(value.object, function) or ""
            if "const" in owner.partition("*")[0].split():
                return "const " + element
            if value.is_pointer:
                break
            value = value.object
        return element

    def run(self, program):
        """Name them in every function of ``program`` that is no template."""
        for name in ("functions", "kernels", "statements"):
            for function in getattr(program, name, None) or []:
                if (
                    not isinstance(function, FunctionNode)
                    or not function.body
                    or template_parameters(function)
                ):
                    continue
                self.rewrite(function)
                if "auto" in str(function.return_type).split():
                    function.return_type = (
                        self.types.returned_type(function) or function.return_type
                    )
