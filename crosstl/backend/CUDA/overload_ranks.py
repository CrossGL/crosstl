"""Which of the functions that share a name a call in a CUDA or HIP program means ([over.match.best]).

:class:`OverloadRanks` compares the conversions that each function needs for the arguments. It leaves a function out
only where C++ surely takes another one: an argument whose type is not known, or a conversion that a structure may
define, keeps every function that such an argument could decide for.
"""

from __future__ import annotations

import re

from ..common_ast import BinaryOpNode, CastNode, PostfixOpNode, UnaryOpNode
from .arithmetic_types import component_type, literal_type, promoted_type

__all__ = ["OverloadRanks", "argument_kind"]

# From the best conversion to the worst; one that a structure may define is worse than each of the language.
_SAME, _QUALIFIED, _PROMOTED, _CONVERTED, _POINTER_TO_BOOL, _BY_STRUCTURE = range(6)
_UNKNOWN, _IMPOSSIBLE = None, -1
# A reference that takes what a parameter without one does.
_AS_VALUE = -2
_SMALL = re.compile(r"-?\s*\d{1,9}")
_ZERO = re.compile(r"0[xXbB]?0*[uUlL]*")
# The operators whose result has no name, on operands that are no structures.
_VALUES = frozenset("+ - * / % & | ^ << >> < > <= >= == != && ||".split())


def argument_kind(node, is_variable, is_enumerator):
    """``"zero"``, ``"value"``, ``"variable"``, or ``None`` when it is not clear what the argument ``node`` is.

    The literal zero is a null pointer too ([conv.ptr]), and only a variable is surely an object with a name.
    ``is_variable`` and ``is_enumerator`` tell what a name is.
    """
    if not isinstance(node, str):
        makes_value = (
            isinstance(node, PostfixOpNode)
            or isinstance(node, CastNode)
            and "&" not in str(node.target_type)
            or isinstance(node, BinaryOpNode)
            and node.op in _VALUES
            or isinstance(node, UnaryOpNode)
            and node.op in ("-", "+", "~", "!", "&")
        )
        return "value" if makes_value else None
    text = node.strip()
    if literal_type(text) is not None:
        return "zero" if _ZERO.fullmatch(text) else "value"
    if is_enumerator(text):
        return "value"
    return "variable" if is_variable(text) else None


def _constant(value):
    if isinstance(value, UnaryOpNode) and value.op == "-":
        return f"-{value.operand}"
    return str(value).strip()


class OverloadRanks:
    """Compares functions by their parameters.

    ``records`` has the names of the structures, ``canonical(name)`` gives one spelling for each fundamental type.
    """

    def __init__(self, records, canonical):
        self.records, self.canonical = records, canonical
        # The enumerations by name, ``None`` for a name that several have.
        self.enumerations = {}

    def add_enumeration(self, node):
        name = str(node.name)
        self.enumerations[name] = None if name in self.enumerations else node

    def _same(self, one, other):
        return self.canonical(one.name) == self.canonical(other.name)

    def _kind(self, vtype):
        """``"scalar"``, ``"enumeration"``, ``"structure"``, ``"void"``, or ``None`` for a name that is not known."""
        name = vtype.name
        if name in self.records or component_type(name, "x") is not None:
            return "structure"
        if name in self.enumerations:
            return "enumeration" if self.enumerations[name] is not None else None
        if name == "void":
            return name
        return "scalar" if promoted_type(self.canonical(name)) is not None else None

    def rank(self, wanted, given, node):
        """The conversion of an argument of the type ``given`` and :func:`argument_kind` ``node`` to a ``wanted`` one."""
        if wanted is None or given is None:
            return _UNKNOWN
        target = wanted.plain()
        if wanted.reference and "const" not in target.outer:
            bound = self._bound(wanted.reference, target, given.plain(), node)
            if bound is not _AS_VALUE:
                return bound
        target, given = target.decayed(), given.decayed()
        if target.pointers or given.pointers:
            return self._pointer_rank(target, given, node)
        if self._same(target, given):
            return _SAME
        kinds = self._kind(target), self._kind(given)
        if None in kinds:
            return _UNKNOWN
        if "structure" in kinds:
            return _BY_STRUCTURE
        if kinds == ("scalar", "enumeration"):
            return self._enumeration_rank(target, self.enumerations[given.name])
        if kinds != ("scalar", "scalar"):
            return _IMPOSSIBLE
        wide, narrow = self.canonical(target.name), self.canonical(given.name)
        if (narrow, wide) == ("float", "double"):
            return _PROMOTED
        promoted = self.canonical(promoted_type(narrow))
        return _PROMOTED if promoted == wide != narrow else _CONVERTED

    def _bound(self, reference, target, given, node):
        """The rank for a reference to an object that is not ``const``, which a value of another type cannot give."""
        if not self._same(target, given) or target.pointers != given.pointers:
            kinds = self._kind(target), self._kind(given)
            if None in kinds or given.extents or target.extents:
                return _UNKNOWN
            if reference == "&&":
                # It refers to the converted value.
                return _UNKNOWN if "structure" in kinds else _AS_VALUE
            is_structure = kinds[1] == "structure" and not given.pointers
            return _UNKNOWN if is_structure else _IMPOSSIBLE
        if node is None or target.extents != given.extents:
            return _UNKNOWN
        if node != "variable":
            if self._kind(given) == "structure" and not given.pointers:
                return _UNKNOWN
            return _SAME if reference == "&&" else _IMPOSSIBLE
        if reference == "&&" or given.outer - target.outer:
            return _IMPOSSIBLE
        return _SAME if target == given else _UNKNOWN

    def _pointer_rank(self, target, given, node):
        if not target.pointers:
            if target.name == "bool":
                return _POINTER_TO_BOOL
            kind = self._kind(target)
            if kind is None:
                return _UNKNOWN
            return _BY_STRUCTURE if kind == "structure" else _IMPOSSIBLE
        if not given.pointers:
            if node == "zero":
                return _CONVERTED
            kind = self._kind(given)
            if kind is None:
                return _UNKNOWN
            return _BY_STRUCTURE if kind == "structure" else _IMPOSSIBLE
        depths = len(target.pointers), len(given.pointers)
        if depths == (1, 1) or target.name == "void" and depths[0] == 1:
            lost = given.pointee().outer - target.qualifiers
            if lost:
                return _IMPOSSIBLE
            if depths == (1, 1) and self._same(target, given):
                return _SAME if target.qualifiers == given.qualifiers else _QUALIFIED
            if target.name == "void":
                return _CONVERTED
        elif depths[0] == depths[1] and self._same(target, given):
            return _SAME if target == given else _UNKNOWN
        kinds = {self._kind(target), self._kind(given)}
        if None in kinds or kinds == {"structure"}:
            return _UNKNOWN
        return _IMPOSSIBLE

    def _enumeration_rank(self, target, enumeration):
        if getattr(enumeration, "is_scoped", False):
            return _IMPOSSIBLE
        values = [
            item[1] if isinstance(item, (list, tuple)) else None
            for item in enumeration.members or ()
        ]
        wanted = self.canonical(target.name)
        underlying = getattr(enumeration, "underlying_type", None)
        if underlying:
            fixed = self.canonical(str(underlying))
            promoted = promoted_type(fixed)
            if promoted is None:
                return _UNKNOWN
            is_promoted = wanted in (fixed, self.canonical(promoted))
            return _PROMOTED if is_promoted else _CONVERTED
        if not all(
            value is None or _SMALL.fullmatch(_constant(value)) for value in values
        ):
            # Its values can need another type than ``int``.
            return _UNKNOWN
        return _PROMOTED if wanted == "int32_t" else _CONVERTED

    def form(self, vtype):
        """What a parameter of ``vtype`` has in common with the arguments that it takes without a conversion."""
        if vtype is None:
            return None
        vtype = vtype.decayed()
        return self.canonical(vtype.name), vtype.qualifiers, vtype.pointers

    def exact(self, candidates, given, nodes):
        """Those of ``candidates`` that need no conversion, which C++ takes before each other function."""
        return [
            function
            for function, wanted in candidates
            if all(self.rank(*item) == _SAME for item in zip(wanted, given, nodes))
        ]

    def possible(self, candidates, given, nodes):
        """Those of ``candidates`` that a call can mean, each a pair of a function and the types of its parameters.

        ``given`` has the types of the arguments, ``None`` for one that is not known, and ``nodes`` their
        :func:`argument_kind`.
        """
        ranked = []
        for function, wanted in candidates:
            ranks = [self.rank(*item) for item in zip(wanted, given, nodes)]
            if _IMPOSSIBLE not in ranks:
                ranked.append((function, wanted, ranks))
        if not ranked:
            return [function for function, _wanted in candidates]
        best = ranked[0]
        for item in ranked[1:]:
            if self._is_better(item, best):
                best = item
        return [item[0] for item in ranked if not self._is_better(best, item)]

    @staticmethod
    def _is_better(one, other):
        """Whether C++ surely takes ``one`` before ``other``."""
        better = False
        for wanted, left, instead, right in zip(one[1], one[2], other[1], other[2]):
            if _UNKNOWN in (left, right) or left == right == _BY_STRUCTURE:
                if wanted is None or wanted != instead:
                    return False
            elif left > right or left == _BY_STRUCTURE:
                return False
            better = better or left != right
        return better
