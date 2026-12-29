"""Which local pointer casts can use SPIR-V's own storage-buffer reads?

After splitting a Metal argument buffer a resource such as ``slots[i].indices``
can be a descriptor selected from an array. It has no single buffer name for
the word-view pass. The generator can still bind that selection once and
extract the bytes of an indexed scalar from its backing word.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.generic_pointer_spaces import function_body_nodes, program_function_nodes
from ..codegen.pointer_reinterpret import scalar_storage_layout
from ..codegen.pointer_view_uses import reads_pointer_element
from .buffer_array_pointers import keeps_its_buffers
from .declaration_scopes import ScopedRenamer, declared_names, read_names
from .hub_types import call_name
from .rewrite import child_slots, get_child

__all__ = ["untraced_view"]


def _word_buffer(program, name):
    matches = [
        v for v in program.global_variables or [] if getattr(v, "name", None) == name
    ]
    if len(matches) != 1 or not isinstance(matches[0].var_type, A.ArrayType):
        return False
    buffer = matches[0].var_type.element_type
    if getattr(buffer, "name", None) != "StructuredBuffer":
        return False
    types = getattr(buffer, "generic_args", ())
    if len(types) != 1:
        return False
    layout = scalar_storage_layout(getattr(types[0], "name", None))
    return layout is not None and layout.bit_width == 32


def _reads_value(value, node):
    if isinstance(node, A.FunctionCallNode) and call_name(node) == "buffer_store":
        return len(node.arguments) == 3 and node.arguments[2] is value
    if isinstance(node, A.ArrayAccessNode):
        return node.index_expr is value
    return reads_pointer_element(value, node)


def _indexed_reads(program, function, view, nodes, parents):
    buffer = view.expression
    if not isinstance(buffer, A.ArrayAccessNode) or not isinstance(
        buffer.array_expr, A.IdentifierNode
    ):
        return False
    root = buffer.array_expr.name
    if not _word_buffer(program, root) or not keeps_its_buffers(function, buffer):
        return False
    local = parents.get(id(view))
    if not isinstance(local, A.VariableNode) or local.initial_value is not view:
        return False
    if any(p.name in {root, local.name} for p in function.parameters or []):
        return False
    if not isinstance(local.var_type, A.PointerType) or not isinstance(
        view.target_type, A.PointerType
    ):
        return False
    space = local.var_type.address_space
    if space != view.target_type.address_space or space not in {
        "constant",
        "device",
        "storage",
    }:
        return False
    # The generator checks that the view is a supported scalar layout.
    kind = scalar_storage_layout(getattr(view.target_type.pointee_type, "name", None))
    if kind is None or kind != scalar_storage_layout(
        getattr(local.var_type.pointee_type, "name", None)
    ):
        return False
    found = declared = False
    for node in nodes:
        if isinstance(node, A.VariableNode) and node.name == local.name:
            if node is not local or declared:
                return False
            declared = True
        if not isinstance(node, A.IdentifierNode) or node.name != local.name:
            continue
        access = parents.get(id(node))
        if (
            not declared
            or not isinstance(access, A.ArrayAccessNode)
            or access.array_expr is not node
        ):
            return False
        if not _reads_value(access, parents.get(id(access))):
            return False
        found = True
    return found


def _parents(nodes):
    # A shared expression can also be used as a write target in another statement.
    parents = {}
    for node in nodes:
        for field, key in child_slots(node):
            child = id(get_child(node, field, key))
            parents[child] = None if child in parents else node
    return parents


def _separate_views(program, function, nodes, parents):
    """Keep each block's descriptor selection and pointee width local to its own reads."""
    declarations = {}
    for node in nodes:
        if isinstance(node, A.VariableNode):
            declarations.setdefault(node.name, []).append(node)
    names = set()
    for name, group in declarations.items():
        if len(group) < 2 or any(p.name == name for p in function.parameters or []):
            continue
        # Only split casts declared in different blocks. A redeclaration or a use in
        # the initializer still needs the more general pointer analysis.
        blocks = [parents.get(id(v)) for v in group]
        if (
            all(isinstance(b, A.BlockNode) for b in blocks)
            and len({id(b) for b in blocks}) == len(group)
            and all(
                isinstance(v.initial_value, A.PointerReinterpretNode)
                and name not in read_names(v.initial_value)
                for v in group
            )
        ):
            names.add(name)
    if not names:
        return True
    # Rename every occurrence, including the first, so an out-of-scope use
    # cannot be mistaken for a read of whichever declaration was visited first.
    renamer = ScopedRenamer(
        declared_names(program, include_reads=True), lambda v: v.name in names
    )
    renamer.statements(function.body.statements or [], {})
    return not any(isinstance(n, A.IdentifierNode) and n.name in names for n in nodes)


def untraced_view(program, target):
    """Separate block-local views and return the first one still requiring word lowering."""
    for function in program_function_nodes(program):
        if not isinstance(getattr(function, "body", None), A.BlockNode):
            continue
        nodes = list(function_body_nodes(function))
        parents = None
        for node in nodes:
            if not isinstance(node, A.PointerReinterpretNode):
                continue
            if target not in {"vulkan", "spirv"}:
                return node
            if parents is None:
                parents = _parents(nodes)
                if not _separate_views(program, function, nodes, parents):
                    return node
            if not _indexed_reads(program, function, node, nodes, parents):
                return node
    return None
