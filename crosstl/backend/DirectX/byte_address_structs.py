"""``Load<S>`` and ``Store<S>`` of a structure in an HLSL byte-address buffer, as word accesses of its members.

HLSL moves the bytes of ``S`` with every member at its natural alignment: a scalar, a vector and an array element of
32-bit components start at the next multiple of four bytes, those of 64-bit components at one of eight, those of
16-bit components at one of two (:mod:`.byte_address_narrow`), and a nested structure at one of its widest member's
size. A matrix member has the order of its storage, column by column unless it is ``row_major``.

The importer calls a helper function per buffer and structure, which reads or writes the members one by one, so the
address and the value are evaluated once. A helper names its buffer, so the buffer must be a global one. A matrix
without a structure around it is refused: DXC writes it column by column and, for Direct3D only, reads it back row by
row.
"""

from __future__ import annotations

from ..common_ast import VariableNode
from .byte_address_methods import typed_load, wide_shape, word_shape, word_store
from .byte_address_narrow import (
    is_narrow_family,
    narrow_shape,
    single_move,
    word_loads,
    word_stores,
)

__all__ = ["HLSLByteAddressStructMixin"]

_MAXIMUM_ACCESSES = 256


def _aligned(offset, alignment):
    return (offset + alignment - 1) // alignment * alignment


def _component_size(family):
    """The bytes of one component."""
    if wide_shape(family) is not None:
        return 8
    return 2 if is_narrow_family(family) else 4


def _append_lanes(shape, path, offset, leaves):
    family, lanes = shape
    for lane in range(lanes):
        place = path if lanes == 1 else f"{path}.{'xyzw'[lane]}"
        leaves.append((place, (family, 1), offset + _component_size(family) * lane))


class HLSLByteAddressStructMixin:
    """Members of ``HLSLToCrossGLConverter`` that move structures through byte-address buffers."""

    def byte_address_struct_access(self, kind, raw_type, buffer, arguments):
        """The helper call for ``Load<raw_type>`` or ``Store<raw_type>``, or ``None`` when there is no helper."""
        name = self.raw_type_base(raw_type)
        resolved = self.resolve_type_alias(raw_type)
        lanes = wide_shape(resolved) or narrow_shape(resolved)
        if lanes is not None:
            name = lanes[0] if lanes[1] == 1 else f"{lanes[0]}{lanes[1]}"
        elif getattr(self, "structs_by_name", {}).get(name) is None:
            return None
        function = getattr(self, "current_source_function", None)
        parameters = {param.name for param in getattr(function, "params", None) or []}
        if buffer not in {
            self.render_identifier(name)
            for name in self.global_variable_types
            if name not in parameters
        }:
            return None
        helpers = self.__dict__.setdefault("byte_address_struct_helpers", {})
        key = (kind, buffer, name)
        if key not in helpers:
            leaves = []
            if lanes is not None:
                _append_lanes(lanes, "value", 0, leaves)
            elif self._byte_address_leaves(name, "value", 0, leaves) is None:
                return None
            helper = f"{buffer}_{kind}_{self.sanitize_scoped_identifier_name(name)}"
            taken = self.source_function_names | {text for text, _ in helpers.values()}
            while helper in taken or helper in self.integer_helper_reserved_names:
                helper += "_"
            helpers[key] = (helper, self._struct_helper(kind, helper, name, leaves))
        return f"{helpers[key][0]}({', '.join(arguments)})"

    def _struct_helper(self, kind, helper, name, leaves):
        buffer = helper[: helper.index(f"_{kind}_")]
        struct_type = self.map_type(name)
        if all(is_narrow_family(shape[0]) for _path, shape, _offset in leaves):
            lines = self._unaligned_moves(kind, buffer, leaves)
        else:
            lines = self._aligned_moves(kind, buffer, "address", leaves)
        if kind == "load":
            lines = [f"{struct_type} value;", *lines, "return value;"]
            head = f"{struct_type} {helper}(uint address)"
        else:
            head = f"void {helper}(uint address, {struct_type} value)"
        body = "".join(f"        {line}\n" for line in lines)
        return f"    {head} {{\n{body}    }}\n\n"

    def _aligned_moves(self, kind, buffer, base, leaves):
        """The accesses of ``leaves`` for an address ``base`` that is a multiple of four."""
        narrow = [leaf for leaf in leaves if is_narrow_family(leaf[1][0])]
        lines = []
        for path, shape, offset in leaves:
            if is_narrow_family(shape[0]):
                continue
            address = f"{base} + {offset}u" if offset else base
            if kind == "load":
                lines.append(f"{path} = {typed_load(shape, buffer, address)};")
            else:
                lines.append(f"{word_store(shape, buffer, address, path, shape)};")
        moves = word_loads if kind == "load" else word_stores
        return lines + moves(buffer, base, narrow)

    def _unaligned_moves(self, kind, buffer, leaves):
        """The accesses of 16-bit ``leaves`` for an ``address`` that is a multiple of two."""
        if len(leaves) == 1:
            ((path, (family, _lanes), _offset),) = leaves
            return single_move(kind, buffer, path, family)
        shifted = [(path, shape, offset + 2) for path, shape, offset in leaves]
        return [
            "if ((address & 2u) == 0u) {",
            *(
                f"    {line}"
                for line in self._aligned_moves(kind, buffer, "address", leaves)
            ),
            "} else {",
            "    uint start = address - 2u;",
            *(
                f"    {line}"
                for line in self._aligned_moves(kind, buffer, "start", shifted)
            ),
            "}",
        ]

    def _byte_address_leaves(self, struct_name, path, offset, leaves):
        """Append ``(path, shape, offset)`` of each word access; returns the end offset, or ``None``."""
        members = getattr(self.structs_by_name.get(struct_name), "members", None) or []
        if not members:
            return None
        for member in members:
            if not isinstance(member, VariableNode) or getattr(
                member, "bit_width", None
            ):
                return None
            sizes = [
                self.evaluate_integer_constant_expression_text(
                    getattr(size, "name", size)
                )
                for size in getattr(member, "array_sizes", None) or []
            ]
            if any(size is None or size <= 0 for size in sizes):
                return None
            text = f"{path}.{self.render_identifier(member.name)}"
            offset = self._byte_address_elements(member, sizes, text, offset, leaves)
            if offset is None or len(leaves) > _MAXIMUM_ACCESSES:
                return None
        return _aligned(offset, self._byte_address_alignment(struct_name))

    def _byte_address_alignment(self, raw_type):
        """The size of a type's widest component: 8, 4 or 2 bytes."""
        raw_type = self.resolve_type_alias(raw_type)
        matrix = self.hlsl_matrix_shape(raw_type)
        lanes = matrix or wide_shape(raw_type) or narrow_shape(raw_type)
        if lanes is not None:
            return _component_size(self.resolve_type_alias(lanes[0]))
        struct = self.structs_by_name.get(self.raw_type_base(raw_type))
        members = getattr(struct, "members", None) or []
        return max(
            (
                self._byte_address_alignment(member.vtype)
                for member in members
                if isinstance(member, VariableNode)
            ),
            default=4,
        )

    def _byte_address_elements(self, member, sizes, path, offset, leaves):
        if sizes:
            for index in range(sizes[0]):
                offset = self._byte_address_elements(
                    member, sizes[1:], f"{path}[{index}]", offset, leaves
                )
                if offset is None or len(leaves) > _MAXIMUM_ACCESSES:
                    return None
            return offset
        raw_type = self.resolve_type_alias(member.vtype)
        offset = _aligned(offset, self._byte_address_alignment(raw_type))
        lanes = wide_shape(raw_type) or narrow_shape(raw_type)
        if lanes is not None:
            _append_lanes(lanes, path, offset, leaves)
            return offset + _component_size(lanes[0]) * lanes[1]
        shape = word_shape(raw_type)
        if shape is not None:
            leaves.append((path, shape, offset))
            return offset + 4 * shape[1]
        matrix = self.hlsl_matrix_shape(raw_type)
        if matrix is not None:
            return self._byte_address_matrix(member, matrix, path, offset, leaves)
        return self._byte_address_leaves(
            self.raw_type_base(raw_type), path, offset, leaves
        )

    def _byte_address_matrix(self, member, matrix, path, offset, leaves):
        family, rows, columns = matrix
        family = self.resolve_type_alias(family)
        size = _component_size(family)
        qualifiers = {
            str(getattr(item, "name", item)).lower()
            for item in [*(member.qualifiers or []), *(member.attributes or [])]
        }
        rows_are_columns = self.hlsl_matrix_rows_are_columns()
        by_rows = "row_major" in qualifiers or (
            rows_are_columns and "column_major" not in qualifiers
        )
        lines, length = (rows, columns) if by_rows else (columns, rows)
        for line in range(lines):
            if by_rows == rows_are_columns and word_shape(family) is not None:
                leaves.append((f"{path}[{line}]", (family, length), offset))
            else:
                leaves.extend(
                    (
                        (
                            f"{path}[{line}][{item}]"
                            if by_rows == rows_are_columns
                            else f"{path}[{item}][{line}]"
                        ),
                        (family, 1),
                        offset + size * item,
                    )
                    for item in range(length)
                )
            offset += size * length
        return offset

    def generate_byte_address_struct_helpers(self):
        helpers = self.__dict__.pop("byte_address_struct_helpers", None) or {}
        return "".join(code for _name, code in helpers.values())
