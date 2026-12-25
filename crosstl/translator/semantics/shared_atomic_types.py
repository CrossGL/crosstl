"""Atomic types of shared memory, written as the scalars that the atomic functions take.

CrossGL applies its atomic functions to ordinary ``uint`` and ``int`` memory, as GLSL and HLSL do, and the readers of
every language write such memory with its scalar type. A program may also name Metal's types, ``groupshared atomic_uint
bins[16];`` or ``RWStructuredBuffer<atomic_int> counts``, or WGSL's ``atomic<uint>``. An atomic variable has the size
and the representation of its scalar, so :func:`write_atomic_types_as_scalars` replaces the type, and a target whose
atomic functions need an atomic type declares it again where the program uses them.

Only memory that invocations share is rewritten: workgroup variables, what a buffer, a pointer or a reference refers
to, an ``inout`` parameter, and the members of the structures these hold. Elsewhere the type stays as it is written. A
uniform ``atomic_uint`` or a parameter of that type is a GLSL atomic counter, with a buffer of its own (GLSL 4.60
section 4.1.7.3), and an atomic local variable is an error in every language that has the type. WGSL output keeps
``atomic<T>``, which is its own type.
"""

from __future__ import annotations

from .. import ast as A

__all__ = ["ATOMIC_TYPE_WORDS", "write_atomic_types_as_scalars"]

_SCALARS = {
    "atomic_uint": "uint",
    "atomic_int": "int",
    "atomic_bool": "bool",
    "atomic_float": "float",
    "atomic_ulong": "uint64",
}
ATOMIC_TYPE_WORDS = frozenset({"atomic", *_SCALARS})
_KEEPING_TARGETS = frozenset({"", "cgl", "crossgl"})
# An opaque type cannot be an ``inout`` parameter (GLSL 4.60 section 4.1.7), so such an ``atomic_uint`` is memory.
_SHARED = frozenset({"shared", "groupshared", "threadgroup", "workgroup", "inout"})


class _Types:
    def __init__(self, program, target):
        self.structs = {
            struct.name: struct
            for struct in program.walk()
            if isinstance(struct, A.StructNode)
        }
        self.keeps_generic = target == "wgsl" or "atomic" in self.structs
        self.in_memory = set()
        self.elsewhere = set()

    def scalar(self, declared, memory):
        """``declared`` with the scalar of each atomic type in ``memory``, and note the structures it holds."""
        if isinstance(declared, A.ArrayType):
            declared.element_type = self.scalar(declared.element_type, memory)
        elif isinstance(declared, A.PointerType):
            declared.pointee_type = self.scalar(declared.pointee_type, True)
        elif isinstance(declared, A.ReferenceType):
            declared.referenced_type = self.scalar(declared.referenced_type, True)
        elif isinstance(declared, A.NamedType):
            name, arguments = declared.name, declared.generic_args
            if name in self.structs:
                (self.in_memory if memory else self.elsewhere).add(name)
            elif name in _SCALARS and not arguments:
                return A.PrimitiveType(_SCALARS[name]) if memory else declared
            elif name == "atomic" and len(arguments) == 1:
                if memory and not self.keeps_generic:
                    return arguments[0]
                return declared
            arguments[:] = [
                self.scalar(item, True) if isinstance(item, A.TypeNode) else item
                for item in arguments
            ]
        return declared

    def rewrite(self, node, field, memory):
        declared = getattr(node, field, None)
        if not isinstance(declared, A.TypeNode):
            return
        written = self.scalar(declared, memory)
        if written is not declared:
            setattr(node, field, written)
            if getattr(node, "vtype", None) is declared:
                node.vtype = written

    def rewrite_members(self):
        """Rewrite the members of the structures in shared memory, and of the structures inside those."""
        done = set()
        # No target can write the atomic members of a structure that nothing declares a variable of, either.
        named = {
            name
            for struct in self.structs.values()
            for name in _member_structs(struct, self.structs)
        }
        self.in_memory |= set(self.structs) - self.elsewhere - named
        while self.in_memory - done:
            name = min(self.in_memory - done)
            done.add(name)
            for member in self.structs[name].members or []:
                self.rewrite(member, "member_type", True)


def _member_structs(struct, structs):
    """The names in ``structs`` that the member types of ``struct`` hold."""
    for member in struct.members or []:
        declared = getattr(member, "member_type", None)
        while isinstance(declared, A.ArrayType):
            declared = declared.element_type
        if getattr(declared, "name", None) in structs:
            yield declared.name


def _is_shared(node):
    return any(
        str(name).lower() in _SHARED for name in getattr(node, "qualifiers", None) or []
    )


def write_atomic_types_as_scalars(program, target) -> None:
    """Replace the atomic types of the shared memory of ``program`` with their scalars, for ``target``."""
    target = str(target or "").lower()
    if target in _KEEPING_TARGETS or not isinstance(program, A.ShaderNode):
        return
    types = _Types(program, target)
    for node in list(program.walk()):
        if isinstance(node, A.VariableNode):
            types.rewrite(node, "var_type", _is_shared(node))
        elif isinstance(node, A.ParameterNode):
            types.rewrite(node, "param_type", _is_shared(node))
    types.rewrite_members()
