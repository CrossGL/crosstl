"""Import of HLSL matrices with one row or one column.

CrossGL matrices have two to four rows and columns, so ``float1x3`` and ``float3x1`` import as ``vec3`` and
``float1x1`` as ``float``. A subscript of such a matrix still names a row first: ``m[0][2]`` is component 2 of a
``float1x3`` and ``m[2][0]`` is component 2 of a ``float3x1``. The product of a column and a row is a matrix.

A constant buffer gives each column of a matrix, or each row of a ``row_major`` one, a register of its own, so
``float1x3 m`` takes 36 bytes there: ``m[0][1]`` is the first number of the second register (DXC's reflection). Such a
member is imported as ``float m[3]``, whose elements CrossGL's constant buffers place the same way, and read as
``vec3(m[0], m[1], m[2])``. A structure in a constant buffer has such members too. An array of such matrices is refused.
"""

from __future__ import annotations

import re

from crosstl.translator.refusals import DirectXSourceRefusal

from ..common_ast import (
    ArrayAccessNode,
    FunctionCallNode,
    MemberAccessNode,
    VariableNode,
)

__all__ = ["HLSLThinMatrixMixin"]

_THIN_MATRIX = re.compile(
    r"(float|half|fixed|double|min16float|min10float|float16_t|int|uint|bool|"
    r"min16int|min12int|int16_t|min16uint|uint16_t)([1-4])x([1-4])"
)
_ONE_COMPONENT = re.compile(
    r"(?:float|half|fixed|double|min16float|min10float|float16_t|u?int|bool|min16u?int|"
    r"min12int|u?int16_t|u?int64_t)1|vector\s*<[^<>,]*,\s*1\s*>"
)


class _SpreadType(str):
    """The type of a constant whose components are in registers of their own."""


class HLSLThinMatrixMixin:
    """Members of ``HLSLToCrossGLConverter`` for one-row and one-column matrices."""

    def thin_matrix_type_shape(self, raw_type):
        """``(scalar, rows, cols)`` of a matrix type with one row or one column, else ``None``."""
        if not raw_type:
            return None
        text = self.resolve_type_alias(str(raw_type).strip())
        if text.startswith("matrix<") and text.endswith(">"):
            args = self.split_generic_arguments(text[len("matrix<") : -1])
            sizes = [self.parse_template_dimension(arg) for arg in args[1:3]]
            if len(sizes) != 2 or None in sizes:
                return None
            shape = (self.resolve_type_alias(args[0]), *sizes)
        else:
            match = _THIN_MATRIX.fullmatch(text)
            if match is None:
                return None
            shape = (match[1], int(match[2]), int(match[3]))
        return shape if 1 in shape[1:] else None

    def spread_component_count(self, node):
        """How many registers the components of a constant take, one each, or 0 for a member that is one vector."""
        shape = self.thin_matrix_type_shape(getattr(node, "vtype", None))
        if shape is None or shape[1] == shape[2]:
            return 0
        qualifiers = {str(q).lower() for q in getattr(node, "qualifiers", []) or []}
        by_rows = "row_major" in qualifiers or (
            self.matrix_packing == "row_major" and "column_major" not in qualifiers
        )
        components = shape[1] if by_rows else shape[2]
        return components if components > 1 else 0

    def spread_constant_declaration(self, node, type_map):
        """``(type, array suffix)`` of a constant whose components take a register each, else ``None``."""
        count = self.spread_component_count(node)
        if not count:
            return None
        if getattr(node, "array_sizes", None):
            raise DirectXSourceRefusal(
                f"constant '{node.name}' is an array of {node.vtype}, whose components take a register each"
            )
        type_map[node.name] = _SpreadType(node.vtype)
        scalar, _rows, _columns = self.thin_matrix_type_shape(node.vtype)
        return self.map_type(scalar), f"[{count}]"

    def spread_struct_members(self, ast):
        """Mark the members with registers of their own in the structures that constant buffers hold.

        Such a member is an array of numbers in every value of the structure, so a structure that a structured buffer
        holds as well, where the member is one vector, is refused.
        """
        constants = [
            member
            for cbuffer in ast.cbuffers or []
            for member in getattr(cbuffer, "members", None) or []
        ]
        others = []
        for node in ast.global_variables or []:
            text = str(getattr(node, "vtype", ""))
            if id(node) in self.hlsl_program_constant_global_ids:
                constants.append(node)
            elif text.startswith("ConstantBuffer<"):
                constants.append(node)
            elif "StructuredBuffer<" in text:
                others.append(node)
        stored = self._held_structs(others)
        for name in self._held_structs(constants):
            for member in self.structs_by_name[name].members:
                if not isinstance(
                    member, VariableNode
                ) or not self.spread_component_count(member):
                    continue
                if name in stored or getattr(member, "array_sizes", None):
                    raise DirectXSourceRefusal(
                        f"{name}.{member.name} is a {member.vtype} in a constant buffer, where its components take a "
                        "register each, and an array or a member of a structured buffer as well"
                    )
                self.struct_member_types[name][member.name] = _SpreadType(member.vtype)

    def _held_structs(self, nodes):
        """The names of the structures in the types of ``nodes``, with those of their members."""
        held = set()
        waiting = [str(getattr(node, "vtype", "")) for node in nodes]
        while waiting:
            for name in re.findall(r"[A-Za-z_]\w*", waiting.pop()):
                if name in self.structs_by_name and name not in held:
                    held.add(name)
                    waiting += [
                        str(getattr(member, "vtype", ""))
                        for member in self.structs_by_name[name].members
                    ]
        return held

    def struct_member_spelling(self, struct, member):
        """``(type, array suffix)`` of a member; :meth:`spread_struct_members` makes an array of some."""
        declared = self.struct_member_types.get(struct.name, {}).get(member.name)
        if not isinstance(declared, _SpreadType):
            return self.map_variable_type(member), self.format_array_suffixes(member)
        scalar, rows, columns = self.thin_matrix_type_shape(declared)
        return self.map_type(scalar), f"[{rows * columns}]"

    def spread_member_type(self, expr):
        """The declared type of ``s.m`` for a marked member, else ``None``."""
        owner = self.member_owner_type(self.expression_raw_type(expr.object) or "")
        declared = self.struct_member_types.get(owner, {}).get(expr.member)
        return declared if isinstance(declared, _SpreadType) else None

    def refuse_spread_assignment(self, target):
        while isinstance(target, (ArrayAccessNode, MemberAccessNode)):
            if isinstance(target, MemberAccessNode) and self.spread_member_type(target):
                raise DirectXSourceRefusal(
                    f"the member '{target.member}' of a constant buffer's structure takes a register for each "
                    "component, and CrossTL does not write such a member of a variable"
                )
            target = getattr(target, "object", None) or getattr(target, "array", None)

    def _spread_vector(self, declared, spelled):
        scalar, rows, columns = self.thin_matrix_type_shape(declared)
        count = rows * columns
        components = ", ".join(f"{spelled}[{index}]" for index in range(count))
        return f"{self.map_type(f'{scalar}{count}')}({components})"

    def spread_constant_count(self, name):
        """The number of components of the constant ``name`` with a register each, else 0."""
        declared = self.current_variable_types.get(name)
        if not isinstance(declared, _SpreadType):
            return 0
        _scalar, rows, columns = self.thin_matrix_type_shape(declared)
        return rows * columns

    def spread_constant_value(self, name):
        """``vec3(m[0], m[1], m[2])`` for such a constant, else ``None``."""
        if not self.spread_constant_count(name):
            return None
        return self._spread_vector(
            self.current_variable_types[name], self.render_identifier(name)
        )

    def thin_matrix_shape(self, expr):
        if isinstance(expr, FunctionCallNode) and isinstance(expr.name, str):
            shape = self._thin_call_shape(expr)
            if shape is not None:
                return shape
        if self.matrix_operand_is_array(expr):
            return None
        try:
            return self.thin_matrix_type_shape(self.expression_value_raw_type(expr))
        except ValueError:
            return None

    def _thin_call_shape(self, expr):
        """The shape of a ``transpose`` or ``mul`` that gives one row or one column."""
        name = self.normalize_hlsl_intrinsic_name(expr.name)
        args = list(expr.args or [])
        if name in self.source_function_names:
            return None
        if name == "transpose" and len(args) == 1:
            shape = self.thin_matrix_shape(args[0])
            return None if shape is None else (shape[0], shape[2], shape[1])
        if name != "mul" or len(args) != 2:
            return None
        left, right = (
            self.matrix_expression_shape(arg) or self.thin_matrix_shape(arg)
            for arg in args
        )
        if left is None or right is None or 1 not in (left[1], right[2]):
            return None
        return left[0], left[1], right[2]

    def thin_matrix_row_raw_type(self, raw_type):
        """The type of ``m[i]``: one component per column."""
        shape = self.thin_matrix_type_shape(raw_type)
        if shape is None:
            return None
        return shape[0] if shape[2] == 1 else f"{shape[0]}{shape[2]}"

    def _thin_component(self, matrix, shape, row, column, is_main):
        rendered = self.postfix_operand(
            matrix, self.generate_expression(matrix, is_main)
        )
        _scalar, rows, columns = shape
        if rows == columns == 1:
            return rendered
        name = matrix.name if isinstance(matrix, VariableNode) else matrix
        if isinstance(name, str) and self.spread_constant_count(name):
            rendered = self.render_identifier(name)
        return f"{rendered}[{column if rows == 1 else row}]"

    def thin_matrix_index_expression(self, expr, is_main):
        """``m[row]`` and ``m[row][column]`` of a one-row or one-column matrix, else ``None``."""
        inner = expr.array
        if isinstance(inner, ArrayAccessNode):
            shape = self.thin_matrix_shape(inner.array)
            if shape is not None:
                return self._thin_component(
                    inner.array,
                    shape,
                    self.subscript_text(inner.index, is_main),
                    self.subscript_text(expr.index, is_main),
                    is_main,
                )
        shape = self.thin_matrix_shape(inner)
        if shape is None:
            return self._only_component(inner, is_main)
        if shape[1] == 1:
            # The only row is the whole vector.
            return self.generate_expression(inner, is_main)
        return self._thin_component(
            inner, shape, self.subscript_text(expr.index, is_main), "0", is_main
        )

    def _only_component(self, vector, is_main):
        """``c`` for ``c[0]`` of a ``float1``, which CrossGL reads as ``float``, else ``None``."""
        if self.matrix_operand_is_array(vector):
            return None
        raw_type = self.expression_value_raw_type(vector)
        if raw_type is None:
            if self.hlsl_component_width(vector) != 1:
                return None
        elif not _ONE_COMPONENT.fullmatch(str(self.resolve_type_alias(raw_type))):
            return None
        return self.postfix_operand(vector, self.generate_expression(vector, is_main))

    def thin_matrix_member_expression(self, expr, is_main):
        """``m._m02`` and ``m._11_12`` of a one-row or one-column matrix, else ``None``."""
        elements = self.matrix_element_members(expr.member)
        if elements is None:
            return None
        shape = self.thin_matrix_shape(expr.object)
        if shape is None:
            return None
        rendered = self.postfix_operand(
            expr.object, self.generate_expression(expr.object, is_main)
        )
        _scalar, rows, columns = shape
        if rows == columns == 1:
            return rendered if len(elements) == 1 else None
        positions = [column if rows == 1 else row for row, column in elements]
        if max(positions) >= rows * columns:
            return None
        return f"{rendered}.{''.join('xyzw'[position] for position in positions)}"

    def thin_matrix_product_shape(self, args):
        """The shape of ``mul(column, row)``, the one product of thin matrices that is a matrix."""
        left, right = (self.thin_matrix_shape(arg) for arg in args)
        if left is None or right is None or left[2] != 1 or right[1] != 1:
            return None
        if left[1] < 2 or right[2] < 2:
            return None
        return left[0], left[1], right[2]
