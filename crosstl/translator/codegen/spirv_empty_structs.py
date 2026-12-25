"""Give a structure without members one unused member.

SPIR-V allows ``OpTypeStruct`` without operands, but Mesa fails to create a pipeline whose functions take such a
value, and slangc and DXC never write one. A Slang type that only has functions, ``struct Triangle : IShape { int
sides() { return 3; } }``, is one. The member is a 32-bit integer nobody reads, and a value built from nothing becomes
the zero constant, or ``OpUndef`` in a function body.
"""

from __future__ import annotations

import re

__all__ = ["fill_empty_structs"]

_EMPTY = re.compile(r"(%\S+) = OpTypeStruct\s*")
_INTEGER = re.compile(r"(%\S+) = OpTypeInt 32 1\s*")
_BUILT = re.compile(r"(\s*%\S+ = )(OpConstantComposite|OpCompositeConstruct) (%\S+)\s*")


def fill_empty_structs(declarations, body):
    """``(declarations, body)`` with a member in each empty structure type."""
    empty = {
        match.group(1) for line in declarations if (match := _EMPTY.fullmatch(line))
    }
    if not empty:
        return declarations, body
    integer = next(
        match.group(1) for line in declarations if (match := _INTEGER.fullmatch(line))
    )

    def filled(line):
        match = _EMPTY.fullmatch(line)
        if match is not None:
            return f"{match.group(1)} = OpTypeStruct {integer}"
        match = _BUILT.fullmatch(line)
        if match is None or match.group(3) not in empty:
            return line
        constant = match.group(2) == "OpConstantComposite"
        return f"{match.group(1)}{'OpConstantNull' if constant else 'OpUndef'} {match.group(3)}"

    return [filled(line) for line in declarations], [filled(line) for line in body]
