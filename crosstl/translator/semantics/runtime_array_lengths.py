"""``length()`` of the runtime-sized array of a storage block, for targets that pass the array as a pointer.

``b.data.length()`` is the number of elements the bound buffer holds (GLSL 4.60 section 4.1.9). CUDA and HIP declare
the block as a structure with a pointer member, ``float* data;``, and a pointer has no length. The host knows it,
so :func:`declare_runtime_array_lengths` adds a member ``int data_length;`` after the pointer, which the host fills
with it, and reads that member. A block that nothing asks for a length keeps its members.

``a.length()`` of a buffer that is a parameter or a global, ``StructuredBuffer<float> a``, is the number of elements
that ``buffer_dimensions(a)`` returns, which these targets take as an argument beside the buffer.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import iter_functions
from .rewrite import child_slots, get_child, set_child

__all__ = ["declare_runtime_array_lengths"]

_TARGETS = frozenset({"cuda", "hip"})


def declare_runtime_array_lengths(program, target) -> int:
    """Read the lengths of runtime-sized block members from members of their own; returns how many it added."""
    if str(target or "").lower() not in _TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return 0
    counted = _count_buffer_elements(program)
    blocks = _blocks(program)
    if not blocks:
        return counted
    added = {}

    def visit(owner):
        for slot in list(child_slots(owner)):
            node = get_child(owner, *slot)
            visit(node)
            array = _length_operand(node)
            if array is None:
                continue
            struct = blocks.get(array.object.name)
            if struct is None or array.member not in _runtime_arrays(struct):
                continue
            key = (struct.name, array.member)
            if key not in added:
                added[key] = _add_length(struct, array.member)
            set_child(owner, *slot, A.MemberAccessNode(array.object, added[key]))

    for function in iter_functions(program):
        visit(function)
    return counted + len(added)


def _count_buffer_elements(program):
    shared = _buffers(program.global_variables)
    changed = 0
    for function in iter_functions(program):
        parameters = {parameter.name for parameter in function.parameters or []}
        buffers = (shared - parameters) | _buffers(function.parameters)
        pending = [function] if buffers else []
        while pending:
            owner = pending.pop()
            for slot in list(child_slots(owner)):
                node = get_child(owner, *slot)
                pending.append(node)
                buffer = _length_receiver(node)
                if isinstance(buffer, A.IdentifierNode) and buffer.name in buffers:
                    count = A.FunctionCallNode(
                        A.IdentifierNode("buffer_dimensions"), [buffer]
                    )
                    integer = A.FunctionCallNode(A.IdentifierNode("int"), [count])
                    set_child(owner, *slot, integer)
                    changed += 1
    return changed


def _buffers(variables):
    """The names of the structured buffers among ``variables``."""
    names = set()
    for variable in variables or []:
        type_node = getattr(variable, "var_type", None) or getattr(
            variable, "param_type", None
        )
        name = str(getattr(type_node, "name", None) or "")
        if name.removeprefix("RW").startswith("StructuredBuffer"):
            names.add(variable.name)
    return names


def _blocks(program):
    structs = {struct.name: struct for struct in program.structs or []}
    return {
        variable.name: structs[variable.var_type.name]
        for variable in program.global_variables or []
        if isinstance(getattr(variable, "var_type", None), A.NamedType)
        and variable.var_type.name in structs
    }


def _length_receiver(node):
    """``x`` in ``x.length()``, or ``None``."""
    if not isinstance(node, A.FunctionCallNode) or node.arguments:
        return None
    callee = node.function
    if not isinstance(callee, A.MemberAccessNode) or callee.member != "length":
        return None
    return callee.object


def _length_operand(node):
    """``b.data`` in ``b.data.length()``, or ``None``."""
    array = _length_receiver(node)
    if isinstance(array, A.MemberAccessNode) and isinstance(
        array.object, A.IdentifierNode
    ):
        return array
    return None


def _runtime_arrays(struct):
    return {
        member.name
        for member in struct.members or []
        if isinstance(member.member_type, A.ArrayType)
        and member.member_type.size is None
    }


def _add_length(struct, array):
    names = {member.name for member in struct.members}
    name = f"{array}_length"
    while name in names:
        name += "_"
    position = next(i for i, m in enumerate(struct.members) if m.name == array)
    struct.members.insert(
        position + 1, A.StructMemberNode(name, A.PrimitiveType("int"))
    )
    return name
