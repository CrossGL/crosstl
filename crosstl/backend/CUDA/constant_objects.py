"""Whether an expression of a CUDA or HIP function names a constant object.

``T& at(int)`` and ``const T& at(int) const`` are two member functions, and a call takes the second one for an object
that is ``const`` ([over.match.funcs]p4): one declared ``const``, one behind a ``const S&`` or a ``const S*``, a member
of a constant object, or a member that a ``const`` member function names, unless it is ``mutable``. :class:`.record_types.RecordTypes` gives types
without their qualifiers, so this module reads the declarations again.
"""

from __future__ import annotations

from operator import eq

from ..common_ast import (
    ArrayAccessNode,
    AssignmentNode,
    BinaryOpNode,
    CastNode,
    FunctionCallNode,
    MemberAccessNode,
    RangeForNode,
    TernaryOpNode,
    UnaryOpNode,
)
from .overload_ranks import pointer_or_null
from .record_types import (
    best_overload,
    parameter_name,
    parameter_type,
    type_words,
    walk,
)
from .type_spellings import TypeSpelling, composite_pointer, type_spelling

__all__ = ["ConstantObjects", "members_for"]

_CONSTANT = frozenset({"const"})
_DEPTH = 16


class ConstantObjects:
    """The qualified types of what one function names, read from ``types`` (:class:`.record_types.RecordTypes`)."""

    def __init__(self, types, function, owner, scope):
        self.types = types
        self.owner = owner
        self.scope = scope
        self.is_constant_member = bool(
            getattr(function, "struct_method_is_const", False)
        )
        self.parameters = {
            parameter_name(item): parameter_type(item) for item in function.params or []
        }
        self.locals = {}
        for node in walk(getattr(function, "body", None)):
            if hasattr(node, "vtype") and isinstance(getattr(node, "name", None), str):
                self.locals.setdefault(node.name, []).append(node)
        self.depth = 0

    def is_constant(self, node):
        """Whether ``node`` names an object that is certainly ``const``."""
        found = self.spelling(node)
        return found is not None and "const" in found.outer

    def spelling(self, node):
        """The type of ``node`` with its qualifiers, or ``None`` when it is not known."""
        if self.depth > _DEPTH:
            return None
        self.depth += 1
        try:
            return self._spelling(node)
        finally:
            self.depth -= 1

    def _spelling(self, node):
        if (kind := getattr(node, "requalified_type", None)) is not None:
            # The place that a function returns a ``const T&`` to.
            return self.read(kind)
        if isinstance(node, str):
            return self.named(node.strip())
        if isinstance(node, CastNode):
            return self.read(node.target_type)
        if isinstance(node, MemberAccessNode):
            found = self.spelling(node.object)
            if found is not None and node.is_pointer:
                found = found.pointee()
            if found is None:
                return None
            return self.member(
                self.types.record_of(found.name),
                str(node.member),
                "const" in found.outer,
            )
        if isinstance(node, ArrayAccessNode):
            found = self.spelling(node.array)
            return None if found is None else found.pointee()
        if isinstance(node, UnaryOpNode) and node.op in ("*", "&", "++", "--"):
            found = self.spelling(node.operand)
            if found is None or node.op in ("++", "--"):
                return found
            return found.pointee() if node.op == "*" else found.pointer()
        if isinstance(node, BinaryOpNode) and node.op in ("+", "-", ","):
            sides = [self.spelling(node.left), self.spelling(node.right)]
            if node.op == ",":
                return sides[1]
            return next(
                (item for item in sides if item and (item.pointers or item.extents)),
                None,
            )
        if isinstance(node, TernaryOpNode):
            left, right = self.spelling(node.true_expr), self.spelling(node.false_expr)
            if (pointer := pointer_or_null(node, left, right)) is not None:
                return pointer
            if left is None or right is None:
                return None
            # References name the pointers themselves. Combining their
            # pointed-to qualifications can involve more than one level.
            if left.pointers and right.pointers:
                joined = composite_pointer(left.decayed(), right.decayed(), eq)
                if joined is not None:
                    return joined
            held = right.pointee() or right
            return right if "const" in held.outer else left
        if isinstance(node, AssignmentNode):
            return self.spelling(node.left)
        if isinstance(node, FunctionCallNode):
            return self.result(node)
        return None

    def named(self, name):
        """The type of the variable, the parameter or the member ``name``."""
        if name == "nullptr":
            return TypeSpelling("std::nullptr_t")
        if name == "this":
            constant = _CONSTANT if self.is_constant_member else frozenset()
            return self.owner and TypeSpelling(self.owner, constant, (frozenset(),))
        if name in self.locals:
            found = [self.declared(node) for node in self.locals[name]]
            if None in found or name in self.parameters:
                return None
            # Two blocks can declare one name. Their constness has to agree.
            return found[0] if len({item.outer for item in found}) == 1 else None
        if name in self.parameters:
            return self.read(self.parameters[name])
        if name in self.types.fields.get(self.owner, {}):
            return self.member(self.owner, name, self.is_constant_member)
        return self.read(self.types.globals.get(name))

    def declared(self, node):
        """The type of a local, whose ``auto`` takes the one of its initializer."""
        words = str(node.vtype).replace("&", " & ").replace("*", " * ").split()
        value = getattr(node, "value", None)
        if isinstance(node, RangeForNode):
            value = ArrayAccessNode(node.iterable, "0")
        if "auto" not in words:
            found = self.read(node.vtype)
            if found is not None and found.reference and value is not None:
                # Only a reference to a constant can name a constant object.
                bound = self.spelling(value)
                if bound is not None and "const" in bound.outer:
                    return _constant(found)
            elif found is not None and "constexpr" in (node.qualifiers or ()):
                return _constant(found)
            return found
        found = self.spelling(value)
        if found is None:
            return None
        if "&" not in words and "&&" not in words:
            # A copy is no constant. That of a pointer still points to one.
            found = found.decayed()
            if "constexpr" in (node.qualifiers or ()):
                return _constant(found)
        before = words[: words.index("*")] if "*" in words else words
        if "const" not in before:
            return found
        if "*" in words and (element := found.pointee()) is not None:
            return _constant(element).pointer()
        return _constant(found)

    def member(self, record, name, constant):
        found = self.read(self.types.fields.get(record or "", {}).get(name))
        if found is None or found.reference or not constant:
            return found
        if self.types.is_mutable(record, name):
            # [dcl.stc]p9: the constness of the object does not reach it.
            return found
        return _constant(found)

    def result(self, node):
        """The type that the call ``node`` returns."""
        callee, functions, constant = node.name, (), False
        if isinstance(callee, MemberAccessNode):
            found = self.spelling(callee.object)
            if found is not None and callee.is_pointer:
                found = found.pointee()
            if found is None:
                return None
            constant = "const" in found.outer
            methods = self.types.methods.get(self.types.record_of(found.name) or "", ())
            functions = [item for item in methods if str(item.name) == callee.member]
        elif isinstance(callee, str):
            if self.types.record_of(callee) is not None:
                return self.read(callee)
            functions = self.types.returns.get(callee, ())
        functions = members_for(functions, constant)
        if len(functions) > 1:
            given = [self.types.type_of(arg, self.scope) for arg in node.args or []]
            chosen = best_overload(self.types, functions, given)
            functions = [chosen] if chosen is not None else []
        return self.read(functions[0].return_type) if functions else None

    def read(self, text):
        """The parts of the type ``text``, with the types that aliases stand for."""
        return None if text is None else type_spelling(text, self.unaliased)

    def unaliased(self, name):
        for _ in range(_DEPTH):
            known = self.types.aliases.get(name)
            if known is None or known == name:
                break
            name = known
        return name


def members_for(methods, constant):
    """The ones of ``methods`` that a call on an object takes, which is ``constant`` or not.

    Of two member functions with the same parameters, the one without ``const`` is for the other objects.
    """
    if constant:
        methods = [item for item in methods if _is_const(item)] or methods
    kept = {}
    for method in methods:
        key = tuple(type_words(parameter_type(item)) for item in method.params or [])
        if key not in kept or _is_const(kept[key]):
            kept[key] = method
    return list(kept.values())


def _is_const(function):
    return bool(getattr(function, "struct_method_is_const", False))


def _constant(found):
    return found.with_outer(found.outer | _CONSTANT)
