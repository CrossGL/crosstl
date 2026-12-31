"""Which of the functions that share a name a call in a CUDA or HIP program means ([over.match.best]).

:class:`OverloadRanks` compares the conversions that each function needs for the arguments. It leaves a function out
only where C++ surely takes another one: an argument whose type is not known, or a conversion that a structure may
define, keeps every function that such an argument could decide for.
"""

from __future__ import annotations

import re

from ..common_ast import BinaryOpNode, CastNode, PostfixOpNode, UnaryOpNode
from .arithmetic_types import component_type, literal_type, promoted_type
from .type_spellings import TypeSpelling, type_spelling

__all__ = ["OverloadRanks", "argument_kind", "null_pointer_constant", "pointer_or_null"]

# From the best conversion to the worst; one that a structure may define is worse than each of the language.
(
    _SAME,
    _QUALIFIED,
    _PROMOTED_TO_FIXED,
    _PROMOTED,
    _CONVERTED,
    _POINTER_TO_BOOL,
    _BY_STRUCTURE,
) = range(7)
_UNKNOWN, _IMPOSSIBLE = None, -1
# A reference that takes what a parameter without one does.
_AS_VALUE = -2
_CV = frozenset({"const", "volatile"})
_SMALL = re.compile(r"-?\s*\d{1,9}")
_NULL_TYPES = ("std::nullptr_t", "nullptr_t", "::nullptr_t")
_ZERO = re.compile(r"0[xXbB]?0*[uUlL]*")
# The operators whose result has no name, on operands that are no structures.
_VALUES = frozenset("+ - * / % & | ^ << >> < > <= >= == != && ||".split())


def null_pointer_constant(node, vtype=None):
    """Whether a conditional operand is a zero integer literal or has type nullptr_t ([conv.ptr])."""
    if isinstance(vtype, TypeSpelling):
        if vtype.pointers or vtype.extents:
            return False
        vtype = vtype.name
    if vtype in _NULL_TYPES:
        return True
    if not isinstance(node, str):
        return False
    text = node.strip()
    if text == "nullptr" or (text == "NULL" and vtype is None):
        return True
    return (
        text.startswith("0")
        and _ZERO.fullmatch(text.replace("'", "")) is not None
        and literal_type(text) is not None
    )


def pointer_or_null(node, left, right):
    """The pointer type of a choice between a pointer or array and a null pointer constant."""
    for expr, side, other in (
        (node.true_expr, left, right),
        (node.false_expr, right, left),
    ):
        if other is not None and null_pointer_constant(expr, side):
            pointer = other.decayed()
            if pointer.is_pointer:
                return pointer
    return None


def argument_kind(node, is_variable, is_enumerator):
    """``"null"``, ``"zero"``, ``"value"``, ``"variable"``, or ``None`` when it is not clear what ``node`` is.

    The literal zero is an integer and a null pointer ([conv.ptr]), and ``nullptr`` only the latter. Only a variable is
    surely an object with a name.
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
    if text == "nullptr":
        return "null"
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

    ``records`` has the names of the structures, ``canonical(name)`` gives one spelling for each fundamental type, and
    ``resolved(text)`` the name of the type that the program calls ``text``, or ``None``.
    """

    def __init__(self, records, canonical, resolved):
        self.records, self.canonical, self.resolved = records, canonical, resolved
        # The enumerations by name, ``None`` for a name that several have.
        self.enumerations = {}
        # The fixed underlying types of those in functions, by the id of the node.
        self.fixed = {}

    def add_enumeration(self, node, fixed=None):
        name = str(node.name)
        if fixed is not None:
            self.fixed[id(node)] = fixed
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
        if name in _NULL_TYPES:
            return "null"
        return "scalar" if promoted_type(self.canonical(name)) is not None else None

    def rank(self, wanted, given, node):
        """The conversion of an argument of the type ``given`` and :func:`argument_kind` ``node`` to a ``wanted`` one."""
        if wanted is None:
            return _UNKNOWN
        if node == "null" or given is not None and self._is_null(given.decayed()):
            return self._null_rank(wanted, given, node)
        if given is None:
            return _UNKNOWN
        target = wanted.plain()
        if wanted.reference:
            bound = self._bound(wanted.reference, target, given.plain(), node)
            if bound is not _AS_VALUE:
                return bound
        is_volatile = "volatile" in given.outer
        target, given = target.decayed(), given.decayed()
        if target.pointers or given.pointers:
            return self._pointer_rank(target, given, node)
        kinds = self._kind(target), self._kind(given)
        if is_volatile and kinds[1] == "structure":
            # Its copy needs a constructor for ``volatile`` objects.
            return _UNKNOWN
        if self._same(target, given):
            return _SAME
        if None in kinds:
            return _UNKNOWN
        if "structure" in kinds:
            return _BY_STRUCTURE
        if kinds == ("null", "scalar") and node == "zero":
            return _CONVERTED
        if kinds == ("scalar", "enumeration"):
            return self._enumeration_rank(target, self.enumerations[given.name])
        if kinds != ("scalar", "scalar"):
            return _IMPOSSIBLE
        wide, narrow = self.canonical(target.name), self.canonical(given.name)
        if (narrow, wide) == ("float", "double"):
            return _PROMOTED
        promoted = self.canonical(promoted_type(narrow))
        return _PROMOTED if promoted == wide != narrow else _CONVERTED

    @staticmethod
    def _is_null(vtype):
        return vtype.name in _NULL_TYPES and not vtype.pointers

    def _null_rank(self, wanted, given, node):
        """The conversion of ``nullptr``, or of an object of its type, which gives a pointer but no ``bool``."""
        target = wanted.plain()
        if wanted.reference and target.extents:
            return _UNKNOWN
        if wanted.reference:
            if node == "null":
                node, given = "value", type_spelling("std::nullptr_t")
            if self._is_null(target):
                bound = self._bound(wanted.reference, target, given.plain(), node)
                if bound is not _AS_VALUE:
                    return bound
            elif not self._takes_values(wanted.reference, target):
                return _IMPOSSIBLE
        target = target.decayed()
        if target.pointers:
            return _CONVERTED
        if self._is_null(target):
            return _SAME
        kind = self._kind(target)
        if kind is None:
            return _UNKNOWN
        return _BY_STRUCTURE if kind == "structure" else _IMPOSSIBLE

    @staticmethod
    def _takes_values(reference, target):
        """Whether a ``reference`` to ``target`` can refer to a value: ``T&&``, and ``const T&`` without ``volatile``."""
        return reference == "&&" or target.outer & _CV == {"const"}

    def _bound(self, reference, target, given, node):
        """The rank for a ``reference`` to ``target`` ([dcl.init.ref]p5), or ``_AS_VALUE`` if it takes what a value does.

        An object with a name binds to ``T&`` of its own type that has each of its qualifiers, and to no ``T&&`` of
        that type. Each other argument needs a reference that takes values.
        """
        takes_values = self._takes_values(reference, target)
        lost = given.outer & _CV - target.outer
        same_name = self._same(target, given)
        depths = len(target.pointers), len(given.pointers)
        if target.extents or given.extents:
            if reference == "&&" or not takes_values or lost:
                return _UNKNOWN
            return _AS_VALUE
        if not same_name or depths[0] != depths[1]:
            # It refers to the converted value.
            kinds = self._kind(target), self._kind(given)
            if None in kinds:
                return _UNKNOWN
            if takes_values:
                is_moved = reference == "&&" and "structure" in kinds
                return _UNKNOWN if is_moved else _AS_VALUE
            is_structure = kinds[1] == "structure" and not given.pointers
            return _UNKNOWN if is_structure else _IMPOSSIBLE
        inner = [
            (item.qualifiers, item.pointers)
            for item in (target.with_outer(()), given.with_outer(()))
        ]
        if inner[0] != inner[1]:
            if not takes_values:
                # Other qualifiers inside of a pointer need ``const`` outside ([conv.qual]).
                is_possible = node != "value" and "const" in target.outer
                return _UNKNOWN if is_possible else _IMPOSSIBLE
            # Whether ``const int*&&`` takes an ``int*`` with a name changed with a defect report (CWG2352).
            is_certain = node == "value" or reference == "&" and not lost
            return _AS_VALUE if is_certain else _UNKNOWN
        if node is None:
            is_certain = reference == "&" and takes_values and not lost
            return _AS_VALUE if is_certain else _UNKNOWN
        if node != "variable":
            if self._kind(given) == "structure" and not given.pointers:
                return _UNKNOWN
            return _SAME if takes_values else _IMPOSSIBLE
        return _IMPOSSIBLE if reference == "&&" or lost else _SAME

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
            fixed = self.fixed.get(id(enumeration)) or self.resolved(str(underlying))
            if fixed is None:
                return _UNKNOWN
            fixed = self.canonical(fixed)
            promoted = promoted_type(fixed)
            if promoted is None:
                return _UNKNOWN
            if wanted == fixed:
                # Better than the promotion of that type ([over.ics.rank]/4).
                return _PROMOTED_TO_FIXED
            return _PROMOTED if wanted == self.canonical(promoted) else _CONVERTED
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

    def ranked(self, candidates, given, nodes):
        """Those of ``candidates`` that can take the arguments, with the rank of each conversion."""
        ranked = []
        for function, wanted in candidates:
            ranks = [self.rank(*item) for item in zip(wanted, given, nodes)]
            if _IMPOSSIBLE not in ranks:
                ranked.append((function, wanted, ranks))
        return ranked

    def exact(self, candidates, given, nodes):
        """Those of ``candidates`` that need no conversion, which C++ takes before each other function.

        There are none when it is not clear whether one of them can take the arguments.
        """
        ranked = self.ranked(candidates, given, nodes)
        if any(rank != _SAME for item in ranked for rank in item[2]):
            return []
        return self._best(ranked)

    def possible(self, candidates, given, nodes):
        """Those of ``candidates`` that a call can mean, each a pair of a function and the types of its parameters.

        ``given`` has the types of the arguments, ``None`` for one that is not known, and ``nodes`` their
        :func:`argument_kind`.
        """
        return self._best(self.ranked(candidates, given, nodes)) or [
            function for function, _wanted in candidates
        ]

    def _best(self, ranked):
        if not ranked:
            return []
        best = ranked[0]
        for item in ranked[1:]:
            if self._is_better(item, best):
                best = item
        return [item[0] for item in ranked if not self._is_better(best, item)]

    @staticmethod
    def _binds_better(wanted, instead, rank):
        """Whether C++ takes the reference ``wanted`` before ``instead`` for conversions of one ``rank``.

        A value rather binds to ``T&&``, and an object to the reference with fewer qualifiers ([over.ics.rank]/3).
        """
        if wanted.reference != instead.reference:
            return wanted.reference == "&&" and instead.reference == "&"
        one, other = wanted.plain(), instead.plain()
        return (
            bool(wanted.reference)
            and rank == _SAME
            and one.with_outer(()) == other.with_outer(())
            and one.outer < other.outer
        )

    @classmethod
    def _is_better(cls, one, other):
        """Whether C++ surely takes ``one`` before ``other``."""
        better = False
        for wanted, left, instead, right in zip(one[1], one[2], other[1], other[2]):
            if _UNKNOWN in (left, right) or left == right == _BY_STRUCTURE:
                if wanted is None or wanted != instead:
                    return False
            elif left > right or left == _BY_STRUCTURE:
                return False
            elif left == right:
                if cls._binds_better(instead, wanted, left):
                    return False
                better = better or cls._binds_better(wanted, instead, left)
            else:
                better = True
        return better
