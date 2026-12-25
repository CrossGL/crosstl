"""Generic structures that hold an instance of themselves.

``generic<T> struct Nest { T value; Nest<Box<T>> inner; }`` has no finite size: every instance holds another one. A C++
template of this form ends in a specialization, which its reader has to instantiate, and a CrossGL generic structure
has none. Generators that declare an instance for each use of a generic structure would go on forever, so
:func:`refuse_endless_generic_structs` refuses a program that uses such an instance. A definition that nothing uses
stays, as the residue of a C++ template that was instantiated under other names does.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic

__all__ = ["EndlessGenericStructError", "refuse_endless_generic_structs"]


class EndlessGenericStructError(TranslationDiagnostic):
    """A used generic structure contains itself."""

    code = f"{CODE_PREFIX}endless-generic-struct"


def refuse_endless_generic_structs(program) -> None:
    """Raise :class:`EndlessGenericStructError` for a used generic structure of ``program`` that contains itself."""
    if not isinstance(program, A.ShaderNode):
        return
    generic = {
        struct.name: struct
        for struct in program.structs or []
        if isinstance(struct, A.StructNode) and struct.generic_params
    }
    held = {name: _held_structs(struct, generic) for name, struct in generic.items()}
    endless = {name for name in held if _reaches(held, name)}
    if not endless:
        return
    parameters = {
        str(getattr(parameter, "name", parameter))
        for node in program.walk()
        for parameter in getattr(node, "generic_params", None) or []
    }
    for node in program.walk():
        if (
            isinstance(node, A.NamedType)
            and node.name in endless
            and node.generic_args
            and not any(
                _mentions(argument, parameters) for argument in node.generic_args
            )
        ):
            raise EndlessGenericStructError(
                f"generic structure {node.name} has no finite size: each instance of it holds another one",
            )


def _held_structs(struct, generic) -> set:
    held = set()
    for member in struct.members or []:
        pending = [getattr(member, "member_type", None)]
        while pending:
            held_type = pending.pop()
            if isinstance(held_type, A.ArrayType):
                pending.append(held_type.element_type)
            elif isinstance(held_type, A.NamedType):
                # An argument may be the type of a member in turn; a pointer holds nothing.
                pending.extend(held_type.generic_args or [])
                if held_type.name in generic:
                    held.add(held_type.name)
    return held


def _reaches(held, name) -> bool:
    seen, pending = set(), list(held[name])
    while pending:
        other = pending.pop()
        if other == name:
            return True
        if other not in seen:
            seen.add(other)
            pending.extend(held[other])
    return False


def _mentions(argument, parameters) -> bool:
    if not isinstance(argument, A.ASTNode):
        return str(argument) in parameters
    return any(getattr(node, "name", None) in parameters for node in argument.walk())
