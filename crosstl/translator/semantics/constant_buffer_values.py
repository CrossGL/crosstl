"""Constant buffers of a scalar, vector, matrix or array, declared as structures with one member.

Slang's ``ConstantBuffer<float4> tint`` is a buffer of its own whose content is read as ``tint``. SPIR-V, WGSL and
HLSL give a binding to a structure alone: SPIR-V output counted such a buffer among the loose uniforms, which share
one block at another binding, and DXC refuses ``ConstantBuffer<float4>``. :func:`wrap_constant_buffer_values` declares
the content as the member of a structure, which every layout places at offset zero::

    ConstantBuffer<vec4> tint;          struct tint_block { vec4 value; }  ConstantBuffer<tint_block> tint;
    ... tint.x ...                      ... tint.value.x ...
"""

from __future__ import annotations

from .. import ast as A
from .compute_entry_values import _global_names, _unique
from .constant_buffers import constant_buffer_element
from .hub_types import iter_structs
from .rewrite import child_slots, get_child, set_child
from .scoped_walk import ScopedWalker

__all__ = ["TARGETS", "wrap_constant_buffer_values"]

TARGETS = frozenset({"directx", "hlsl", "opengl", "spirv", "vulkan", "wgsl"})
_MEMBER = "value"
_WRITTEN = "constant_buffer_value"


class _Reads(ScopedWalker):
    """Writes ``name.value`` for each read of a wrapped buffer."""

    def __init__(self, program):
        super().__init__(program)
        # Name -> its former type and whether it is an array of buffers.
        self.wrapped = {}

    def _walk(self, node):
        if (
            isinstance(node, A.ASTNode)
            and not isinstance(node, (A.FunctionNode, A.StructNode))
            and not getattr(node, _WRITTEN, False)
        ):
            for field, key in list(child_slots(node)):
                child = get_child(node, field, key)
                if self._is_read(child):
                    read = A.MemberAccessNode(child, _MEMBER)
                    setattr(read, _WRITTEN, True)
                    set_child(node, field, key, read)
        super()._walk(node)

    def _is_read(self, node):
        several = isinstance(node, A.ArrayAccessNode)
        buffer = node.array_expr if several else node
        if not isinstance(buffer, A.IdentifierNode):
            return False
        name = buffer.name
        declared, is_array = self.wrapped.get(name, (None, None))
        return (
            declared is not None
            and is_array == several
            and self.scope.lookup(name) is declared
        )


def wrap_constant_buffer_values(program, target) -> int:
    """Wrap the values that constant buffers of ``program`` hold directly; returns how many buffers changed."""
    if str(target or "").lower() not in TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return 0
    structs = {struct.name for struct in iter_structs(program)}
    reads, taken = _Reads(program), None
    for variable in getattr(program, "global_variables", None) or []:
        declared = variable.var_type
        several = isinstance(declared, A.ArrayType)
        held = constant_buffer_element(declared.element_type if several else declared)
        if held is None or _names_structure(held, structs):
            continue
        taken = _global_names(program) if taken is None else taken
        block = _unique(f"{variable.name}_block", taken)
        taken.add(block)
        program.structs.append(A.StructNode(block, [A.StructMemberNode(_MEMBER, held)]))
        wrapped = A.NamedType("ConstantBuffer", [A.NamedType(block)])
        variable.var_type = A.ArrayType(wrapped, declared.size) if several else wrapped
        reads.wrapped[variable.name] = (declared, several)
    if reads.wrapped:
        reads.run_program()
    return len(reads.wrapped)


def _names_structure(held, structs):
    if isinstance(held, (A.VectorType, A.MatrixType, A.ArrayType, A.PrimitiveType)):
        return False
    name = str(getattr(held, "name", held))
    return name in structs or bool(getattr(held, "generic_args", None))
