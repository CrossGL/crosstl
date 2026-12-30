"""Stores to parts of a mesh shader's outputs that a subscript names: ``v[i].m[1][0]``, ``v[i].uv[k]``, ``v[i].a[2].xy``.

:mod:`.spirv_mesh_outputs` stores whole members and their named components. Each output is an array of its own in
SPIR-V, so a part of ``v[i].m`` is one access chain into it. As there, a private copy receives the value too, and a
compound assignment reads that copy, since a mesh shader cannot read what it writes to an output.
"""

from __future__ import annotations

from ..ast import ArrayAccessNode, MemberAccessNode
from .spirv_values import SpirvId

__all__ = ["SpirvMeshOutputPartMixin"]


class SpirvMeshOutputPartMixin:
    def process_mesh_output_part_assignment(
        self, target, value_expr, spv_operator: str | None = None, is_precise=False
    ) -> bool:
        """Store ``value_expr``, combined by ``spv_operator`` if there is one, to a part of a member of an output."""
        steps, node, found = [], target, None
        while found is None and isinstance(node, (ArrayAccessNode, MemberAccessNode)):
            found = self.mesh_output_member_access_info(node)
            if found is None:
                steps.append(node)
                node = node.array if isinstance(node, ArrayAccessNode) else node.object
        if found is None or not steps:
            return False
        info, index_expr, member_name = found
        index = self.process_expression(index_expr)
        pointers = (
            None
            if index is None
            else self._mesh_output_member_pointers(info, index_expr, index, member_name)
        )
        components = None
        for step in reversed(steps):
            if pointers is None:
                break
            if isinstance(step, ArrayAccessNode):
                position = self.process_expression(step.index)
                pointers = position and self._each(
                    pointers,
                    lambda pointer: self.local_array_offset_element_pointer(
                        pointer, position
                    ),
                )
                continue
            swizzle = (
                self.vector_swizzle_info(
                    self.variable_value_types[pointers[0].id].type.base_type,
                    step.member,
                )
                if step is target
                else None
            )
            if swizzle is not None and len(swizzle[0]) == len(set(swizzle[0])) > 1:
                components = swizzle
            else:
                pointers = self._each(
                    pointers,
                    lambda pointer: self.create_member_access_pointer(
                        pointer, step.member
                    )
                    or self.vector_component_reference_pointer(pointer, step.member),
                )
        if pointers is None:
            self.refuse_lowering(
                f"SPIR-V mesh output {info['name']} has no part "
                f"{self.diagnostic_expression(target)}"
            )
            return True
        self.precise_expression_depth += is_precise
        try:
            if components is None:
                self._store_mesh_output_part(pointers, value_expr, spv_operator)
            else:
                self._store_mesh_output_lanes(
                    pointers, value_expr, spv_operator, components, target.member
                )
        finally:
            self.precise_expression_depth -= is_precise
        return True

    def _each(self, pointers, access) -> list[SpirvId] | None:
        found = [access(pointer) for pointer in pointers]
        return None if None in found else found

    def _mesh_output_member_pointers(self, info, index_expr, index, member_name):
        """Pointers to the member in the output and in its private copy, or ``None``."""
        member = info["members"].get(member_name)
        literal_index = self.literal_int_argument(index_expr)
        if member is None or not self.validate_mesh_output_literal_index(
            info["role"], literal_index, f"{info['name']} output", info
        ):
            return None
        semantic, member_type = member.get("semantic"), member["type"]
        if (
            info["role"] == "vertices"
            and self.mesh_output_member_builtin("vertices", semantic) == "Position"
        ):
            variable = self.ensure_mesh_vertex_position_output(literal_index)
            member_type = self.register_vector_type(
                self.register_primitive_type("float"), 4
            )
            first = self.register_constant(0, self.register_primitive_type("int"))
            path = [index, first]
        else:
            variable = self.ensure_mesh_member_output_variable(
                info, member_name, member_type, semantic, literal_index
            )
            path = [index]
        copy, _ = self.mesh_output_member_shadow_pointer(
            info, member_name, index, literal_index
        )
        if variable is None or copy is None:
            return None
        output = self.access_chain(
            variable, path, self.register_pointer_type(member_type, "Output")
        )
        self.variable_value_types[output.id] = member_type
        return [output, copy]

    def _store_mesh_output_part(self, pointers, value_expr, spv_operator):
        kind = self.variable_value_types[pointers[0].id]
        value = self.process_expression_with_expected_type(
            value_expr, kind.type.base_type
        )
        if value is None:
            return
        if spv_operator is not None:
            current = self.load_from_variable(pointers[1], kind)
            value = self.binary_operation(spv_operator, kind, current, value)
        value = self.convert_value_to_type(value, kind)
        if not self.value_has_type(value, kind):
            self.refuse_lowering(
                f"SPIR-V mesh output value does not match {kind.type.base_type}"
            )
            return
        for pointer in pointers:
            self.store_to_variable(pointer, value)

    def _store_mesh_output_lanes(
        self, pointers, value_expr, spv_operator, components, name
    ):
        lanes, kind, whole = components
        value = self.process_expression(value_expr)
        if value is None:
            return
        parts = self.convert_vector_swizzle_assignment_components(
            value, kind, len(lanes), name
        )
        if parts is None:
            return
        if spv_operator is not None:
            stored = self.variable_value_types[pointers[1].id]
            current = self.vector_shuffle(
                self.load_from_variable(pointers[1], stored), whole, lanes
            )
            result = self.binary_operation(
                spv_operator, whole, current, self.composite_construct(whole, parts)
            )
            parts = [
                self.composite_extract(result, kind, place)
                for place in range(len(lanes))
            ]
        for lane, part in zip(lanes, parts):
            position = self.register_constant(lane, self.register_primitive_type("int"))
            for pointer in pointers:
                self.store_to_variable(
                    self.local_array_offset_element_pointer(pointer, position), part
                )
