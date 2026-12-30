"""``decltype(x)`` and the ``auto`` that a function returns, as the types that they stand for in CUDA and HIP programs.

CrossGL has neither, and an ``auto`` in the place of ``decltype(x)`` would take the type of its initializer:
``decltype(x) sum = 0;`` is a ``float`` for a ``float x`` ([dcl.type.decltype]). An expression that is an lvalue and
not only a name gives a reference: ``decltype(a[0]) first = a[0];`` and ``decltype((x)) y = x;``.
"""

from __future__ import annotations

import re
from dataclasses import replace

from ..common_ast import (
    ArrayAccessNode,
    AssignmentNode,
    ASTNode,
    BinaryOpNode,
    CastNode,
    EnumNode,
    FunctionCallNode,
    FunctionNode,
    MemberAccessNode,
    ReturnNode,
    StructNode,
    TernaryOpNode,
    TypeAliasNode,
    UnaryOpNode,
    VariableNode,
)
from .arithmetic_types import promoted_type
from .array_extents import IntegerConstants
from .function_templates import template_parameters
from .record_types import parameter_name, parameter_type, walk
from .type_spellings import composite_pointer, type_spelling
from .type_traits import fold_traits

__all__ = ["DeducedTypes", "names_deduced_types", "refuse_unknown_types"]

_DECLTYPE = re.compile(r"\bdecltype\s*\(")
_TYPEOF = re.compile(r"__typeof__\s*\((.*)\)", re.S)
_FIELDS = ("vtype", "target_type")
_ARRAY = re.compile(r"([^&*()\[\]]+?)\s*&?\s*\[[^\[\]]*\]")
_REFERENCES = {"lvalue": "&", "xvalue": "&&", "prvalue": ""}
_CATEGORIES = {reference: category for category, reference in _REFERENCES.items()}
_FORWARDS = re.compile(
    r"(?:::)?(?:cuda::)?std::(?:move|forward\s*<(?P<type>.*)>)", re.S
)
_CHOOSES = re.compile(r"(?:::)?(?:cuda::)?std::(?:min|max)")
_REFERENCE = re.compile(r"\s*(&&?)")
_POINTER = re.compile(r"([^&*()\[\]]+?)\s*\*\s*(?:const)?")


def _closing(text, opened):
    """The index of the ``)`` that closes the ``(`` at ``opened``, or ``None``. The text may have literals of characters."""
    depth = 0
    for match in re.compile(r"'(?:\\.|[^'\\])+'|\"(?:\\.|[^\"\\])*\"|[()]").finditer(
        text, opened
    ):
        if match[0] in ("(", ")"):
            depth += 1 if match[0] == "(" else -1
            if depth == 0:
                return match.start()
    return None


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


def refuse_unknown_types(program, refuse):
    """Call ``refuse`` for each variable of ``program`` whose ``decltype`` could not be told, outside of templates."""
    for name in ("functions", "kernels", "statements"):
        for function in getattr(program, name, None) or []:
            if not isinstance(function, FunctionNode) or template_parameters(function):
                continue
            for node in walk(function.body):
                vtype = getattr(node, "vtype", None)
                if isinstance(vtype, str) and "decltype" in vtype:
                    if "decltype(auto)" not in vtype:
                        refuse(
                            f"'{vtype} {node.name}': the type of the expression cannot be told"
                        )


def _is_null(node):
    return isinstance(node, str) and node.strip() in ("nullptr", "NULL", "0")


def _as_pointer(vtype):
    """The pointer that a value of the pointer or array type ``vtype`` is, or ``None``."""
    vtype = vtype.decayed()
    return vtype if vtype.is_pointer else None


class DeducedTypes:
    """Writes the types of ``types``, a ``TypeReader``; ``parsed(source)`` gives the functions of a source text."""

    def __init__(self, types, parsed):
        self.types, self.parsed = types, parsed
        self.expressions, self.initializing = {}, set()

    def expression(self, text):
        """The tree of the expression ``text``, or ``None``."""
        if text not in self.expressions:
            try:
                made = self.parsed(f"__device__ int f() {{ return ({text}); }}")
                self.expressions[text] = next(
                    node.value for node in walk(made) if isinstance(node, ReturnNode)
                )
            except (SyntaxError, StopIteration):
                self.expressions[text] = None
        return self.expressions[text]

    def rewrite(self, function):
        """Name the types that ``function`` takes from expressions, where they are known."""

        returned = str(function.return_type)
        if "decltype" in returned:
            function.return_type = self.named(returned, function)
        for parameter in function.params or ():
            # HIP keeps its parameters as dictionaries.
            if isinstance(parameter, dict) and "decltype" in str(parameter.get("type")):
                parameter["type"] = self.named(str(parameter["type"]), function)
        self.name_types([function.params, function.body], function)
        for node in walk(function.body):
            if isinstance(node, VariableNode):
                self.name_pointer(node, function)

    def name_types(self, tree, function):
        """Name the types in every text of ``tree``, which is a part of ``function``."""

        def replaced(text):
            if (
                isinstance(text, str)
                and ("decltype" in text or "std::" in text)
                and not text.startswith('"')
            ):
                return self.named(text, function)
            return text

        def converted(value):
            """The name of the type for a ``decltype(x)`` that the parser read as a call, as in ``sizeof(decltype(x))``."""
            if isinstance(value, FunctionCallNode) and value.name == "decltype":
                vtype = value.args and self.types.type_of(value.args[0], function)
                if vtype and not {"*", "&", "["} & set(vtype):
                    words = [
                        word
                        for word in vtype.split()
                        if word not in ("const", "volatile")
                    ]
                    name = " ".join(words)
                    return name if len(words) == 1 else self.types.canonical(name)
            return replaced(value)

        for node in walk(tree):
            if not isinstance(node, ASTNode):
                continue
            self.types.place = node
            if getattr(node, "vtype", None) == "decltype(auto)":
                value = getattr(node, "value", None)
                if (
                    value is not None
                    and not isinstance(value, (str, MemberAccessNode))
                    and self.is_lvalue(value, function)
                    and (vtype := self.types.type_of(value, function)) is not None
                    and "[" not in vtype
                ):
                    node.vtype = f"{vtype.rstrip('& ')} &"
                continue
            for field, value in vars(node).items():
                if isinstance(value, (str, FunctionCallNode)):
                    setattr(node, field, converted(value))
                elif isinstance(value, list):
                    value[:] = map(converted, value)
        self.types.place = None

    def named(self, vtype, function):
        """The type ``vtype`` in ``function`` with what each ``decltype`` in it stands for, where that is known."""
        position = 0
        while True:
            match = _DECLTYPE.search(vtype, position)
            closed = match and _closing(vtype, match.end() - 1)
            if closed is None:
                if "std::" in vtype:
                    # ``std::remove_reference_t<decltype(a[0])>`` asks about the type that is known now.
                    resolve = self.types.named_in(function)
                    return fold_traits(
                        vtype, self.types.canonical, IntegerConstants(), resolve
                    )
                return vtype
            text = vtype[match.end() : closed].strip()
            found = None if text == "auto" else self.type_of(text, function)
            if found is None:
                position = closed
                continue
            behind = vtype[closed + 1 :]
            outer = _REFERENCE.match(behind)
            if "&" in found and outer is not None:
                # A reference to a reference is one reference ([dcl.ref]p6).
                if outer[1] == "&":
                    found = f"{found.rstrip('& ')} &"
                behind = behind[outer.end() :]
            vtype = f"{vtype[: match.start()]}{found}{behind}"
            position = match.start() + len(found)

    def type_of(self, text, function):
        """The type that ``decltype(text)`` names in ``function``, or ``None``."""
        operand = _TYPEOF.fullmatch(text)
        if operand is not None:
            text = operand[1].strip()
            if self.types.is_type_name(text):
                return text
            found = self.type_of(text, function)
            return None if found is None else found.rstrip("& ")
        inner = self.named(text, function)
        if inner != text:
            # ``decltype(x)(1)`` is a conversion to the type.
            text = re.sub(r"^([\w ]+?)\s*&?\s*(?=\()", r"(\1)", inner)
        node = self.expression(text)
        if node is None:
            return None
        # The name of a variable or member has its declared type, unless it is in parentheses.
        whole = text.startswith("(") and _closing(text, 0) == len(text) - 1
        if isinstance(node, (str, MemberAccessNode)) and not whole:
            return self.declared(node, function)
        vtype, category = self.value(node, function)
        if vtype is None or vtype.extents:
            return None
        return str(vtype.referred(_REFERENCES[category]))

    def declared(self, node, function):
        """The type that the variable or member ``node`` was declared with, or ``None``."""
        vtype = self.types.type_of(node, function)
        item = (
            self.types.declaration(node.strip(), function)
            if isinstance(node, str)
            else None
        )
        if isinstance(item, VariableNode) and "auto" in str(item.vtype).split():
            made = self.initialized(item, function)
            return vtype if made is None else str(made)
        fixed = "constexpr" in (getattr(item, "qualifiers", None) or ())
        spelling = self.spelled(vtype, function) if fixed else None
        return (
            vtype
            if spelling is None
            else str(spelling.with_outer(spelling.outer | {"const"}))
        )

    def initialized(self, item, function):
        """The type of the variable ``item`` that is declared with ``auto`` ([dcl.type.auto.deduct]), or ``None``."""
        given = type_spelling(item.vtype)
        value = getattr(item, "value", None)
        if given is None or value is None or given.name != "auto":
            return None
        if id(item) in self.initializing:
            return None
        self.initializing.add(id(item))
        try:
            vtype, category = self.value(value, function)
        finally:
            self.initializing.discard(id(item))
        if vtype is None:
            return None
        if not given.reference:
            vtype = vtype.decayed()
        elif vtype.extents:
            return None
        if "constexpr" in (item.qualifiers or ()):
            given = given.with_outer(given.outer | {"const"})
        if given.pointers:
            if len(given.pointers) != 1 or not vtype.is_pointer:
                return None
            element = vtype.pointee()
            element = element.with_outer(element.outer | given.qualifiers)
            vtype = element.pointer().with_outer(given.outer)
        else:
            vtype = vtype.with_outer(vtype.outer | given.outer)
        if given.reference == "&&" and category == "lvalue" and not given.outer:
            return vtype.referred("&")
        return vtype.referred(given.reference)

    def spelled(self, vtype, function):
        """The parts of the type ``vtype`` in ``function``, or ``None``."""
        return (
            None
            if vtype is None
            else type_spelling(vtype, self.types.named_in(function))
        )

    def value(self, node, function):
        """The type of the object that ``node`` in ``function`` gives, or ``None``, and its value category ([basic.lval])."""
        if isinstance(node, str):
            vtype = self.spelled(self.declared(node, function), function)
            named = node.strip() != "this" and self.types.declared_type(
                node.strip(), function
            )
            return self.result(vtype, "lvalue" if named else "prvalue")
        if isinstance(node, MemberAccessNode):
            return self.member_value(node, function)
        if isinstance(node, AssignmentNode):
            return self.value(node.left, function)
        if isinstance(node, TernaryOpNode):
            return self.chosen_value(node, function)
        if isinstance(node, BinaryOpNode) and node.op == ",":
            return self.value(node.right, function)
        if isinstance(node, FunctionCallNode):
            if node.name == "cuda_comma_expression":
                return self.value(node.args[-1], function)
            return self.returned_value(node, function)
        if isinstance(node, (ArrayAccessNode, UnaryOpNode)):
            result = self.types.overload_type(node, function)
            if result is not None:
                return self.result(self.spelled(result, function))
            operand = node.array if isinstance(node, ArrayAccessNode) else node.operand
            if isinstance(node, ArrayAccessNode) or node.op == "*":
                vtype, category = self.value(operand, function)
                inner = vtype and vtype.pointee()
                if inner is None:
                    inner = self.spelled(self.types.type_of(node, function), function)
                    return self.result(inner, "lvalue")
                if vtype.extents and category != "lvalue":
                    return inner, "xvalue"
                return inner, "lvalue"
            if node.op in ("++", "--"):
                return self.value(operand, function)
            if node.op == "&":
                vtype, _category = self.value(operand, function)
                if vtype is None or vtype.extents:
                    return None, "prvalue"
                return vtype.pointer(), "prvalue"
        # A cast, or an operator that computes a value.
        vtype = self.spelled(self.types.type_of(node, function), function)
        if vtype is not None and not isinstance(node, CastNode):
            return self.result(vtype.plain())
        return self.result(vtype)

    def result(self, vtype, category=None):
        """The object and category of a value that is declared as ``vtype``: a reference to ``T`` gives a ``T``."""
        if vtype is None:
            return None, category or "prvalue"
        if category is None:
            category = _CATEGORIES[vtype.reference]
        vtype = vtype.plain()
        if category == "prvalue" and (
            vtype.pointers or vtype.name not in self.types.members
        ):
            # A value of a scalar type has no qualifiers ([expr.type]p2).
            vtype = vtype.with_outer(())
        return vtype, category

    def member_value(self, node, function):
        vtype = self.spelled(self.types.type_of(node, function), function)
        owner, category = self.value(node.object, function)
        if vtype is None or vtype.reference:
            return self.result(vtype, "lvalue")
        if node.is_pointer:
            owner, category = owner and owner.pointee(), "lvalue"
        if owner is not None:
            vtype = vtype.with_outer(vtype.outer | owner.outer)
        # A member of a temporary object is one that expires as well ([expr.ref]p6).
        return vtype, "lvalue" if category == "lvalue" else "xvalue"

    def chosen_value(self, node, function):
        """The value of a conditional expression ([expr.cond]): an object only where both sides are objects of one type."""
        sides = [
            self.value(side, function) for side in (node.true_expr, node.false_expr)
        ]
        (left, first), (right, second) = sides
        # ``nullptr`` and ``0`` have the type of the pointer on the other side.
        for side, (other, _category) in (
            (node.true_expr, sides[1]),
            (node.false_expr, sides[0]),
        ):
            if _is_null(side) and other is not None:
                if (pointer := _as_pointer(other)) is not None:
                    return pointer, "prvalue"
        if left is None or right is None:
            return None, "prvalue"
        alike = (
            self.same_type(left.name, right.name)
            and len(left.pointers) == len(right.pointers)
            and left.extents == right.extents
        )
        one, other = left.with_outer(()), right.with_outer(())
        outer = left.outer | right.outer
        if alike and first == second != "prvalue":
            if replace(one, name=other.name) == other and outer in (
                left.outer,
                right.outer,
            ):
                return left.with_outer(outer), first
            if self.binds_differently(left, right):
                return None, "prvalue"
        pointers = _as_pointer(left), _as_pointer(right)
        if None not in pointers:
            return composite_pointer(*pointers, self.same_type), "prvalue"
        if pointers != (None, None):
            return None, "prvalue"
        if alike:
            return self.result(left.with_outer(outer), "prvalue")
        return self.result(
            self.spelled(self.types.type_of(node, function), function), "prvalue"
        )

    def same_type(self, name, other):
        return self.types.canonical(name) == self.types.canonical(other)

    def binds_differently(self, left, right):
        """Whether compilers disagree on ``c ? p : q``.

        For a ``const short* const p`` and a ``short* q`` it is ``p`` or a copy: C++20 lets a reference to the type of
        ``p`` bind to ``q`` (CWG 2352), which Clang does here and GCC does not.
        """
        if left.extents or not left.pointers:
            return False
        for one, other in ((left, right), (right, left)):
            joined = composite_pointer(one, other, self.same_type)
            if (
                "const" in one.outer
                and other.outer <= one.outer
                and joined == one.with_outer(())
            ):
                return True
        return False

    def returned_value(self, node, function):
        """The value of the call ``node``, by the type that the function declares."""
        name = str(node.name)
        passed = _FORWARDS.fullmatch(name)
        if passed is not None and node.args:
            if passed["type"]:
                vtype = self.spelled(passed["type"].strip(), function)
                return (
                    (None, "prvalue")
                    if vtype is None
                    else self.result(vtype.referred("&&"))
                )
            return self.value(node.args[0], function)[0], "xvalue"
        if _CHOOSES.fullmatch(name) and len(node.args or ()) == 2:
            # ``std::min`` returns one of its arguments, and not a copy ([alg.min.max]).
            kinds = {self.value(item, function)[0] for item in node.args}
            kinds = {kind and kind.with_outer({"const"}) for kind in kinds}
            if len(kinds) == 1 and None not in kinds:
                return kinds.pop(), "lvalue"
        vtype = self.spelled(self.types.overload_type(node, function), function)
        if vtype is not None and "declval" in name:
            vtype = vtype.referred("&&")
        return self.result(vtype)

    def is_lvalue(self, node, function):
        """Whether the expression ``node`` in ``function`` names an object ([basic.lval])."""
        vtype, category = self.value(node, function)
        return vtype is not None and category == "lvalue"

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
                "long",
                "unsigned long",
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
        self.name_program_types(program)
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

    def name_program_types(self, program):
        """Name the types of the variables, aliases and structures of ``program``, and those in member functions."""
        lists = ("typedefs", "global_variables", "statements", "structs")
        items = [item for name in lists for item in getattr(program, name, None) or []]
        outside = FunctionNode("void", "", [], [])
        self.types.variables = {
            str(item.name): item for item in items if isinstance(item, VariableNode)
        }
        for item in items:
            if isinstance(item, EnumNode) and item.name:
                kind = str(item.name)
                scoped = getattr(item, "is_scoped", False)
                if not scoped:
                    self.types.integers[kind] = promoted_type(
                        getattr(item, "underlying_type", None) or "int"
                    )
                for member in item.members or ():
                    name = str(member[0] if isinstance(member, tuple) else member)
                    self.types.enumerators[f"{kind}::{name}"] = kind
                    if not scoped:
                        self.types.enumerators[name] = kind
            if isinstance(item, (TypeAliasNode, VariableNode)):
                self.name_types(item, outside)
        for record in items:
            if not isinstance(record, StructNode) or template_parameters(record):
                continue
            inside = FunctionNode("void", "", [], [])
            self.types.owners[id(inside)] = (inside, str(record.name))
            for part in ("members", "methods", "static_methods"):
                for member in getattr(record, part, None) or []:
                    if not isinstance(member, FunctionNode):
                        self.name_types(member, inside)
                    elif member.body and not template_parameters(member):
                        self.types.owners[id(member)] = (member, str(record.name))
                        self.rewrite(member)
            self.types.add_record(record)
