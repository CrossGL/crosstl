"""Slang's enumerations without a name, whose enumerators are constants of the scope around them.

``enum { COUNT = 5, STEP };`` declares ``COUNT`` and ``STEP`` in the module or in a structure, and slangc converts them
to a number wherever one is read. They are read as ``static const int COUNT = 5;`` is.
"""

from __future__ import annotations

from .SlangAst import AssignmentNode, BinaryOpNode, VariableNode

__all__ = ["enumerator_constants", "enumerator_members"]


def _enumerators(enum):
    """``(declaration, value)`` of each enumerator; one without a value is one more than the enumerator before it."""
    declared = enum.underlying_type or "int"
    value = None
    for name, given in enum.members:
        if given is not None:
            value = given
        elif value is None:
            value = "0"
        elif str(value).isdigit():
            value = str(int(str(value)) + 1)
        else:
            value = BinaryOpNode(value, "+", "1")
        yield VariableNode(declared, name, qualifiers=["static", "const"]), value


def enumerator_constants(enum):
    """The constants of the module that the unnamed ``enum`` declares."""
    return [AssignmentNode(variable, value) for variable, value in _enumerators(enum)]


def enumerator_members(enum):
    """The static members that the unnamed ``enum`` declares in a structure."""
    members = []
    for variable, value in _enumerators(enum):
        variable.value = value
        members.append(variable)
    return members
