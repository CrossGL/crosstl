"""``Load<S>`` and ``Store<S>`` of a structure in an HLSL byte-address buffer, as word accesses of its members.

HLSL moves the bytes of ``S`` with every member at its natural alignment: a scalar, a vector and an array element of
32-bit components start at the next multiple of four bytes, those of 64-bit components at one of eight, and a nested
structure at one of its widest member's size. A matrix member has the order of its storage, column by column unless it is ``row_major``.

The importer calls a helper function per buffer and structure, which reads or writes the members one by one, so the
address and the value are evaluated once. A helper names its buffer, so the buffer must be a global one. Structures
with 16-bit members are refused, and so is a matrix without a structure around it: DXC writes such a matrix
column by column and, for Direct3D only, reads it back row by row.
"""

from __future__ import annotations

from ..common_ast import VariableNode
from .byte_address_methods import typed_load, wide_shape, word_shape, word_store

__all__ = ["HLSLByteAddressStructMixin"]

_MAXIMUM_ACCESSES = 256


def _aligned(offset, alignment):
    return (offset + alignment - 1) // alignment * alignment


def _append_wide_lanes(shape, path, offset, leaves):
    family, lanes = shape
    for lane in range(lanes):
        place = path if lanes == 1 else f"{path}.{'xyzw'[lane]}"
        leaves.append((place, (family, 1), offset + 8 * lane))


class HLSLByteAddressStructMixin:
    """Members of ``HLSLToCrossGLConverter`` that move structures through byte-address buffers."""

    def byte_address_struct_access(self, kind, raw_type, buffer, arguments):
        """The helper call for ``Load<raw_type>`` or ``Store<raw_type>``, or ``None`` when there is no helper."""
        name = self.raw_type_base(raw_type)
        wide = wide_shape(self.resolve_type_alias(raw_type))
        if wide is not None:
            name = wide[0] if wide[1] == 1 else f"{wide[0]}{wide[1]}"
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
            if wide is not None:
                _append_wide_lanes(wide, "value", 0, leaves)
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
        lines = []
        for path, shape, offset in leaves:
            address = f"address + {offset}u" if offset else "address"
            if kind == "load":
                lines.append(f"{path} = {typed_load(shape, buffer, address)};")
            else:
                lines.append(f"{word_store(shape, buffer, address, path, shape)};")
        if kind == "load":
            lines = [f"{struct_type} value;", *lines, "return value;"]
            head = f"{struct_type} {helper}(uint address)"
        else:
            head = f"void {helper}(uint address, {struct_type} value)"
        body = "".join(f"        {line}\n" for line in lines)
        return f"    {head} {{\n{body}    }}\n\n"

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
        """8 for a type with 64-bit components, else 4."""
        raw_type = self.resolve_type_alias(raw_type)
        if wide_shape(raw_type) is not None:
            return 8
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
        wide = wide_shape(raw_type)
        if wide is not None:
            _append_wide_lanes(wide, path, offset, leaves)
            return offset + 8 * wide[1]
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
        if family != "float":
            return None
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
            if by_rows == rows_are_columns:
                leaves.append((f"{path}[{line}]", (family, length), offset))
            else:
                leaves.extend(
                    (f"{path}[{item}][{line}]", (family, 1), offset + 4 * item)
                    for item in range(length)
                )
            offset += 4 * length
        return offset

    def generate_byte_address_struct_helpers(self):
        helpers = self.__dict__.pop("byte_address_struct_helpers", None) or {}
        return "".join(code for _name, code in helpers.values())
