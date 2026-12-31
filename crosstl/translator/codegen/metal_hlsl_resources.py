"""Metal emission of HLSL resource semantics.

The members here give ``MetalCodeGen`` the HLSL resource model that Metal needs
spelled out: binding records for each HLSL register, HLSL buffer layouts
(packed constant buffers and structured buffers), register-class binding
assignment, fences for image stores the same thread reads back, explicit 1D
texture levels of detail and strong atomic compare-exchange on pointers.
"""

import re

from ..ast import (
    ArrayAccessNode,
    ArrayType,
    BinaryOpNode,
    FunctionCallNode,
    FunctionNode,
    IdentifierNode,
    LiteralNode,
    MemberAccessNode,
    ParameterNode,
    PointerAccessNode,
    PointerType,
    PrimitiveType,
    TernaryOpNode,
    UnaryOpNode,
    VariableNode,
)
from ..refusals import MetalRefusal
from ..semantics.constant_buffers import constant_buffer_element
from .buffer_member_layout import member_explicit_offset, member_is_row_major
from .glsl_block_layout import (
    GLSL_BLOCK_LAYOUTS,
    METAL_LAYOUT,
    STD140_LAYOUT,
    STD430_LAYOUT,
    declared_buffer_layout,
    member_explicit_alignment,
)
from .hlsl_buffer_layout import (
    HLSL_CBUFFER_LAYOUT,
    HLSL_STRUCTURED_LAYOUT,
    HlslLayoutError,
)
from .metal_compare_exchange import compare_exchange_loop
from .metal_hlsl_buffer_layout import LAYOUT_LABELS, MetalHlslBufferLayouts
from .metal_nodes import iter_metal_nodes
from .metal_packed_pointer_locals import plan_packed_pointer_locals
from .metal_unbounded_arrays import BLOCK_ELEMENT, BUFFER_ELEMENT, BUFFER_MEMBER
from .push_constant_blocks import is_push_constant, push_constant_block_layout

# Element layouts of structured buffers and buffer pointers that Metal declarations reproduce: HLSL's, and the
# std430 rules of a CrossGL buffer (marked by ``semantics.default_buffer_layouts`` where MSL's differ).
ELEMENT_LAYOUTS = (HLSL_STRUCTURED_LAYOUT, STD430_LAYOUT)
# The row a single-component selection of a matrix column names.
METAL_COMPONENT_INDICES = {
    letter: str(index)
    for names in ("xyzw", "rgba", "stpq")
    for index, letter in enumerate(names)
}


def metal_layout_refusal(message, layout):
    """The typed diagnostic for a buffer layout Metal declarations cannot reproduce."""
    from .metal_codegen import UnsupportedMetalFeatureError

    return UnsupportedMetalFeatureError(
        "buffer layout",
        message,
        missing_capabilities=(f"metal.buffer_layout.{layout}",),
    )


def metal_layout_subscripts(expr):
    """``(root, indices)`` of the subscript chain ``root[i][j]...``, indices outermost first."""
    indices = []
    while isinstance(expr, ArrayAccessNode):
        indices.append(getattr(expr, "index", getattr(expr, "index_expr", None)))
        expr = getattr(expr, "array", getattr(expr, "array_expr", None))
    indices.reverse()
    return expr, indices


def metal_flattened_index(subscripts, inner_counts):
    """Row-major index of the element ``subscripts`` select in an array whose inner extents are ``inner_counts``."""
    flat = subscripts[0]
    for subscript, count in zip(subscripts[1:], inner_counts):
        flat = f"({flat}) * {count} + ({subscript})"
    return flat


class MetalHlslResourceMixin:
    """HLSL resource, binding and buffer-layout members of ``MetalCodeGen``."""

    def resource_binding_records(self):
        """Describe the argument-table slot assigned to each resource.

        Valid after ``generate``. Each record names the source resource, its Metal
        namespace (``buffer``, ``texture`` or ``sampler``) and slot, the slot count
        for arrays, and the HLSL register that bound it when the source used one.
        Hidden buffers synthesized for a resource (structured-buffer lengths and
        counters) carry ``of`` with the owning resource name.
        """

        def register_of(node):
            return self.metal_hlsl_register_bindings_by_id.get(id(node))

        def count_of(node):
            try:
                return max(int(self.global_resource_shape(node)[1] or 1), 1)
            except Exception:  # noqa: BLE001 - shape inference is best effort here
                return 1

        records = []
        for cbuffer in self.cbuffer_variables:
            records.append(
                {
                    "name": getattr(cbuffer, "name", None),
                    "parameter": self.cbuffer_parameter_name(cbuffer),
                    "kind": "constant-buffer",
                    "namespace": "buffer",
                    "binding": self.cbuffer_binding_indices.get(id(cbuffer), 0),
                    "count": 1,
                    "register": register_of(cbuffer),
                }
            )
        groups = (
            ("buffer", "buffer", self.metal_buffer_resource_variables),
            ("texture", "texture", self.texture_variables),
            ("acceleration-structure", "buffer", self.acceleration_structure_variables),
            ("visible-function-table", "buffer", self.visible_function_table_variables),
            (
                "intersection-function-table",
                "buffer",
                self.intersection_function_table_variables,
            ),
            ("structured-buffer", "buffer", self.structured_buffer_variables),
            ("buffer-block", "buffer", self.glsl_buffer_block_variables),
        )
        for kind, namespace, entries in groups:
            for entry in entries:
                node, binding = entry[0], entry[1]
                record = {
                    "name": getattr(node, "name", None),
                    "kind": kind,
                    "namespace": namespace,
                    "binding": binding,
                    "count": count_of(node),
                    "register": register_of(node),
                }
                if (
                    kind in {"texture", "structured-buffer", "buffer"}
                    and len(entry) > 2
                ):
                    record["type"] = str(entry[2])
                records.append(record)
        for kind, entries in (
            ("structured-buffer-length", self.structured_buffer_length_variables),
            ("structured-buffer-counter", self.structured_buffer_counter_variables),
        ):
            for node, binding, _type, _array_size in entries:
                records.append(
                    {
                        "name": None,
                        "of": getattr(node, "name", None),
                        "kind": kind,
                        "namespace": "buffer",
                        "binding": binding,
                        "count": count_of(node),
                        "register": None,
                    }
                )
        for node, binding, _array_size in self.sampler_variables:
            records.append(
                {
                    "name": getattr(node, "name", None),
                    "kind": "sampler",
                    "namespace": "sampler",
                    "binding": binding,
                    "count": count_of(node),
                    "register": register_of(node),
                }
            )
        return records

    def metal_hlsl_layout_type_resolver(self, raw_type):
        """Resolve a CrossGL member type for the HLSL buffer layout planner."""
        name = str(raw_type).strip()
        struct = self.structs_by_name.get(name)
        if struct is not None:
            static_members = self.metal_static_struct_members.get(name, set())
            # A member's @offset and @align place it inside the struct as they do in a block (Vulkan 1.3
            # section 15.6.4); the planner pads the Metal struct to those bytes.
            members = [
                (
                    member.name,
                    self.struct_member_raw_type(member),
                    member_is_row_major(member),
                    member_explicit_offset(member),
                    member_explicit_alignment(member),
                )
                for member in getattr(struct, "members", []) or []
                if getattr(member, "name", None)
                and not isinstance(member, FunctionNode)
                and member.name not in static_members
            ]
            return ("struct", name, members)
        return self.map_type(name)

    def collect_metal_hlsl_buffer_layouts(self, ast):
        """Plan Metal storage that reproduces the HLSL buffer layouts of a program.

        Constant buffers marked ``@ buffer_layout(hlsl_cbuffer)`` or, for GLSL
        uniform and push-constant blocks, ``@ buffer_layout(std140)``,
        ``std430`` or ``scalar``, and the element types of
        structured buffers marked ``@ buffer_layout(hlsl_structured)`` get Metal
        declarations with the exact member offsets of those layouts.

        A constant buffer that declares no layout is a std140 block, as the GLSL and SPIR-V generators declare it
        (GLSL 4.60 section 7.6.2.2); MSL's natural layout differs for ``vec3``, ``bool``, arrays and matrices (MSL
        3.2 section 2.2). A constant buffer marked ``@ buffer_layout(metal)`` keeps the natural layout.
        """
        self.metal_hlsl_cbuffer_plans = {}
        self.metal_hlsl_struct_plans = {}
        self.metal_hlsl_structured_buffers = {}
        # Subscripts that reach a structured buffer through its resource arrays: ``bufs[2]`` has one.
        self.metal_hlsl_structured_buffer_ranks = {}
        self.metal_hlsl_pointer_parameters = {}
        self.metal_hlsl_buffer_slots = {}
        # The matrix storage that a slot structure points to, declared before the structure.
        self.metal_hlsl_slot_definitions = {}
        self.metal_packed_pointer_locals = {}
        self.metal_hlsl_cbuffer_array_members = {}
        planner = MetalHlslBufferLayouts(
            self.metal_hlsl_layout_type_resolver,
            int_constants=getattr(self, "literal_int_constants", None),
        )
        self.metal_hlsl_layout_planner = planner
        blocks = []
        for cbuffer in self.cbuffer_variables or []:
            layout = self.metal_constant_block_layout(cbuffer, cbuffer.name)
            if layout is None:
                layout = STD140_LAYOUT
            if layout != HLSL_CBUFFER_LAYOUT and layout not in GLSL_BLOCK_LAYOUTS:
                continue
            members = [
                (
                    member.name,
                    self.struct_member_raw_type(member),
                    member_is_row_major(member),
                    member_explicit_offset(member),
                    member_explicit_alignment(member),
                )
                for member in getattr(cbuffer, "members", []) or []
                if getattr(member, "name", None)
            ]
            blocks.append((cbuffer, layout, members))
        for cbuffer, layout, members in blocks:
            if layout == HLSL_CBUFFER_LAYOUT:
                try:
                    planner.find_shared_tails(
                        planner.block_layout_type(cbuffer.name, members)
                    )
                except HlslLayoutError:
                    continue  # The plan below names what has no layout.
        for cbuffer, layout, members in blocks:
            try:
                plan = planner.plan_cbuffer(cbuffer.name, members, layout)
            except HlslLayoutError as exc:
                raise metal_layout_refusal(
                    f"Cannot reproduce the {LAYOUT_LABELS[layout]} layout of cbuffer "
                    f"'{cbuffer.name}' in Metal: {exc}",
                    layout,
                ) from exc
            self.metal_hlsl_cbuffer_plans[id(cbuffer)] = plan
            for member in plan.members:
                if member.element_load or (
                    member.array_count is not None
                    and (member.element_suffix or member.read_conversion)
                ):
                    self.metal_hlsl_cbuffer_array_members[member.name] = member
        for node in self.metal_hlsl_structured_declarations(ast):
            self.plan_metal_push_constant_struct(planner, node)
            layout = declared_buffer_layout(getattr(node, "attributes", None))
            element = (
                node.get_annotation(BLOCK_ELEMENT)
                if isinstance(node, VariableNode)
                else None
            )
            if element is not None:
                # One pointer per descriptor. Only the pointed-to block uses the source packing rules.
                layout = layout or STD140_LAYOUT
                if layout != METAL_LAYOUT:
                    self.plan_metal_constant_struct(
                        planner, node, element, layout, "buffer array"
                    )
                continue
            if layout not in ELEMENT_LAYOUTS:
                continue
            vtype = getattr(
                node,
                "var_type",
                getattr(node, "vtype", getattr(node, "param_type", None)),
            )
            slots = (
                node.get_annotation(BUFFER_ELEMENT)
                if isinstance(node, VariableNode)
                else None
            )
            if slots is not None:
                self.plan_metal_buffer_slots(planner, ast, node, slots, layout)
                continue
            if isinstance(vtype, PointerType):
                # A helper's buffer pointer: its pointee gets the storage of the buffers passed to it.
                self.metal_hlsl_pointer_parameters[id(node)] = (
                    self.metal_hlsl_pointer_storage(
                        planner, node, vtype.pointee_type, "pointer", layout
                    )
                )
                continue
            if isinstance(vtype, ArrayType) and isinstance(node, ParameterNode):
                if vtype.size is not None:
                    raise metal_layout_refusal(
                        f"Cannot reproduce the {LAYOUT_LABELS[layout]} buffer layout of array "
                        f"parameter '{node.name}' in Metal: only a runtime-sized buffer "
                        "parameter takes a buffer layout",
                        layout,
                    )
                # A bound runtime array (``var<storage> x: array<T>``) is a buffer pointer in Metal.
                self.metal_hlsl_pointer_parameters[id(node)] = (
                    self.metal_hlsl_pointer_storage(
                        planner, node, vtype.element_type, "buffer parameter", layout
                    )
                )
                continue
            type_name = str(self.resource_base_type(vtype))
            if "<" not in type_name or not type_name.endswith(">"):
                continue
            element_type = type_name.split("<", 1)[1][:-1].strip()
            try:
                storage = planner.plan_structured_element(element_type, layout)
            except HlslLayoutError as exc:
                raise metal_layout_refusal(
                    f"Cannot reproduce the {LAYOUT_LABELS[layout]} layout of structured buffer "
                    f"'{node.name}' in Metal: {exc}",
                    layout,
                ) from exc
            previous = self.metal_hlsl_structured_buffers.get(node.name)
            if previous is not None and previous != storage:
                raise MetalRefusal(
                    f"Cannot reproduce the {LAYOUT_LABELS[layout]} layouts of the structured buffers named "
                    f"'{node.name}' in Metal: they hold different element types"
                )
            self.metal_hlsl_structured_buffers[node.name] = storage
            rank = 0
            while self.is_array_type_node(vtype):
                vtype = vtype.element_type
                rank += 1
            self.metal_hlsl_structured_buffer_ranks[node.name] = rank
        self.metal_hlsl_struct_plans = dict(planner.struct_plans)
        self.metal_packed_pointer_locals = plan_packed_pointer_locals(
            self.metal_program_functions(ast),
            self.metal_hlsl_structured_buffers,
            self.metal_hlsl_pointer_parameters,
            self.map_type,
        )

    @staticmethod
    def metal_constant_block_layout(node, name):
        """The layout a constant block or buffer declares, or the layout of a push-constant block (std430 unless it
        declares std140 or scalar, :mod:`.push_constant_blocks`), which the host pushes as Vulkan lays it out.
        """
        if is_push_constant(node):
            return push_constant_block_layout(node, "metal", name)
        return declared_buffer_layout(getattr(node, "attributes", None))

    def plan_metal_push_constant_struct(self, planner, node):
        """Plan the struct ``T`` of a push-constant ``ConstantBuffer<T>`` or ``uniform T`` with the push-constant
        layout, so that its Metal declaration holds every member at the byte the host pushes it to. A push-constant
        buffer that declares a layout is a block holding one ``T`` (:mod:`..semantics.constant_buffer_layouts`), and
        the block's plan places it."""
        if not is_push_constant(node) or declared_buffer_layout(
            getattr(node, "attributes", None)
        ):
            return
        vtype = getattr(node, "var_type", getattr(node, "vtype", None))
        element = constant_buffer_element(vtype)
        if element is None:
            element = vtype
        layout = self.metal_constant_block_layout(node, node.name)
        self.plan_metal_constant_struct(
            planner, node, element, layout, "push-constant buffer"
        )

    def plan_metal_constant_struct(self, planner, node, element, layout, kind):
        type_name = str(self.resource_base_type(element))
        if type_name not in self.structs_by_name:
            return
        try:
            planner.require_struct(planner.layout_type(type_name), layout)
        except HlslLayoutError as exc:
            raise metal_layout_refusal(
                f"Cannot reproduce the {LAYOUT_LABELS[layout]} layout of {kind} "
                f"'{node.name}' in Metal: {exc}",
                layout,
            ) from exc

    def plan_metal_buffer_slots(self, planner, ast, node, element, layout):
        """Give the buffers behind an argument buffer (:mod:`.metal_unbounded_arrays`) the layout ``node`` declares."""
        storage = self.metal_hlsl_pointer_storage(
            planner, node, element, "structured buffer", layout
        )
        slot = node.var_type.generic_args[0].name
        for struct in ast.structs:
            if struct.name == slot:
                self.metal_hlsl_pointer_parameters[id(struct.members[0])] = storage
        self.metal_hlsl_buffer_slots[node.name] = storage
        self.metal_hlsl_slot_definitions[slot] = planner.matrix_storages.get(
            storage[0], ""
        )

    def metal_hlsl_pointer_storage(
        self, planner, node, element_type, kind, layout=HLSL_STRUCTURED_LAYOUT
    ):
        """The Metal storage of the elements of a pointer or runtime-array parameter marked
        ``@buffer_layout(hlsl_structured)`` or ``@buffer_layout(std430)``."""
        element_type = self.convert_type_node_to_string(element_type)
        try:
            return planner.plan_structured_element(str(element_type), layout)
        except HlslLayoutError as exc:
            raise metal_layout_refusal(
                f"Cannot reproduce the {LAYOUT_LABELS[layout]} layout of {kind} "
                f"'{node.name}' in Metal: {exc}",
                layout,
            ) from exc

    @staticmethod
    def metal_hlsl_structured_declarations(ast):
        """Global and stage structured buffers, then the parameters of every function, in program order."""
        yield from getattr(ast, "global_variables", []) or []
        stages = getattr(ast, "stages", None) or {}
        stages = list(stages.values() if isinstance(stages, dict) else stages)
        for stage in stages:
            yield from getattr(stage, "local_variables", None) or []
        for function in MetalHlslResourceMixin.metal_program_functions(ast):
            yield from getattr(function, "parameters", None) or []

    @staticmethod
    def metal_program_functions(ast):
        """Every function of a program, the stages' own ones after the shared ones."""
        functions = list(getattr(ast, "functions", []) or [])
        stages = getattr(ast, "stages", None) or {}
        for stage in stages.values() if isinstance(stages, dict) else stages:
            functions.extend(getattr(stage, "local_functions", None) or [])
            if getattr(stage, "entry_point", None) is not None:
                functions.append(stage.entry_point)
        return functions

    def metal_hlsl_layout_struct_code(self, plan):
        member_names = {member.name for member in plan.members}

        def padding_name(index):
            candidate = f"_pad{index}"
            while candidate in member_names:
                candidate = f"_{candidate}"
            return candidate

        lines = plan.declaration_lines(padding_name)
        body = "".join(f"    {line}\n" for line in lines)
        storage = self.metal_hlsl_layout_planner.storage_definitions(plan)
        return f"{storage}struct {plan.name} {{\n{body}}};\n"

    def metal_hlsl_layout_member(self, expr):
        """The planned storage of a struct member access, if its struct has one."""
        plan = self.metal_hlsl_layout_member_plan(expr)
        if plan is None:
            return None
        return plan.member(str(getattr(expr, "member", "")))

    def metal_hlsl_layout_member_plan(self, expr):
        """The layout plan of the struct whose member ``expr`` accesses, if it has one."""
        plans = getattr(self, "metal_hlsl_struct_plans", None)
        if not plans or not isinstance(expr, MemberAccessNode):
            return None
        object_expr = getattr(expr, "object", getattr(expr, "object_expr", None))
        object_type = self.expression_result_type(object_expr)
        if object_type is None:
            return None
        struct_name = self.type_name_string(self.member_lookup_type_name(object_type))
        return plans.get(struct_name)

    def metal_hlsl_structured_buffer_storage(self, array_expr):
        slots = getattr(self, "metal_hlsl_buffer_slots", None)
        if (
            slots
            and isinstance(array_expr, MemberAccessNode)
            and array_expr.member == BUFFER_MEMBER
            and isinstance(array_expr.object, ArrayAccessNode)
        ):
            # ``b[i].elements``: a buffer of an array whose length the host decides.
            name = self.expression_name(array_expr.object.array)
            local_type = self.local_variable_types.get(name)
            if local_type is None or self.is_structured_buffer_type(
                self.type_name_string(local_type)
            ):
                return slots.get(name)
        storages = getattr(self, "metal_hlsl_structured_buffers", None)
        if not storages:
            return None
        name = self.expression_name(array_expr)
        if not isinstance(name, str) or name not in storages:
            return None
        # Only the buffer itself, ``b`` or ``bufs[k]``, is indexed by element: ``b[i][j]`` subscripts the element.
        base, depth = array_expr, 0
        while isinstance(base, ArrayAccessNode):
            base = getattr(base, "array", getattr(base, "array_expr", None))
            depth += 1
        ranks = getattr(self, "metal_hlsl_structured_buffer_ranks", None) or {}
        if depth != ranks.get(name, 0):
            return None
        local_type = self.local_variable_types.get(name)
        if local_type is not None and not self.is_structured_buffer_type(
            self.type_name_string(local_type)
        ):
            return None
        return storages[name]

    def metal_hlsl_structured_element_definitions(self):
        """Definitions of the matrix storage that structured buffers and buffer pointers hold as elements."""
        planner = getattr(self, "metal_hlsl_layout_planner", None)
        if planner is None:
            return ""
        storages = list(
            (getattr(self, "metal_hlsl_structured_buffers", None) or {}).values()
        )
        storages += list(
            (getattr(self, "metal_hlsl_pointer_parameters", None) or {}).values()
        )
        declared = set(self.metal_hlsl_slot_definitions.values())
        names = []
        for storage in storages:
            if (
                storage[0] in planner.matrix_storages
                and storage[0] not in names
                and planner.matrix_storages[storage[0]] not in declared
            ):
                names.append(storage[0])
        return "".join(planner.matrix_storages[name] for name in names)

    def metal_hlsl_layout_element_access(self, expr):
        """``(access, read_conversion)`` for an element read with HLSL storage."""
        array_expr = getattr(expr, "array", getattr(expr, "array_expr", None))
        index_expr = getattr(expr, "index", getattr(expr, "index_expr", None))
        root, indices = metal_layout_subscripts(expr)
        name = self.expression_name(root)
        cbuffer_arrays = getattr(self, "metal_hlsl_cbuffer_array_members", {}) or {}
        storage = self.metal_hlsl_structured_buffer_storage(array_expr)
        if (
            isinstance(root, IdentifierNode)
            and isinstance(name, str)
            and name in cbuffer_arrays
            and name not in self.local_variable_types
            and name in self.cbuffer_member_references
        ):
            member = cbuffer_arrays[name]
            base = self.cbuffer_member_references[name]
        elif storage is not None and storage[1]:
            array = self.generate_expression(array_expr)
            index = self.generate_expression(index_expr)
            return f"{array}[{index}]", storage[1]
        elif isinstance(root, MemberAccessNode):
            member = self.metal_hlsl_layout_member(root)
            if member is None or not (
                member.element_load
                or (
                    member.array_count is not None
                    and (member.element_suffix or member.read_conversion)
                )
            ):
                return None
            base = None
        else:
            return None
        if len(indices) != member.dimensions:
            # More subscripts select within the element read below; fewer leave an inner array, which the array
            # copies, initializers and arguments read element by element through this method.
            return None
        if base is None:
            base = self.generate_expression(root)
        subscripts = [self.generate_expression(index) for index in indices]
        if member.element_load:
            flat = metal_flattened_index(subscripts, member.inner_counts)
            return f"{member.element_load}({base}, {flat})", member.read_conversion
        access = base + "".join(f"[{index}]" for index in subscripts)
        return f"{access}{member.element_suffix}", member.read_conversion

    def metal_hlsl_layout_member_object_code(self, expr):
        object_expr = getattr(expr, "object", getattr(expr, "object_expr", None))
        obj = self.generate_expression_with_expected(object_expr, None)
        if isinstance(
            object_expr, (BinaryOpNode, TernaryOpNode, UnaryOpNode)
        ) and not self.metal_expression_is_parenthesized(obj):
            obj = f"({obj})"
        return obj

    def metal_hlsl_matrix_word_storage(self, matrix):
        """``(storage_lvalue, storage_name)`` of a matrix held as words, or ``None``.

        ``matrix`` is a structured-buffer element ``b[i]``, a struct member ``s.m`` or an element ``s.m[k]`` of an
        array member, whose Metal storage is one of the planner's register-word matrix structs.
        """
        planner = getattr(self, "metal_hlsl_layout_planner", None)
        if planner is None:
            return None
        words = planner.matrix_word_layouts
        if isinstance(matrix, ArrayAccessNode):
            storage = self.metal_hlsl_structured_buffer_storage(matrix.array)
            if storage is not None:
                if storage[0] not in words:
                    return None
                array = self.generate_expression(matrix.array)
                return f"{array}[{self.generate_expression(matrix.index)}]", storage[0]
            root, indices = metal_layout_subscripts(matrix)
        else:
            root, indices = matrix, []
        if not isinstance(root, MemberAccessNode):
            return None
        member = self.metal_hlsl_layout_member(root)
        if member is None or len(indices) != member.dimensions:
            return None
        if member.storage_type in planner.trimmed_matrices:
            element = self.metal_hlsl_element_reference(root, indices, member)
            return element, planner.trimmed_matrices[member.storage_type]
        if member.element_load or member.storage_type not in words:
            return None
        lvalue = f"{self.metal_hlsl_layout_member_object_code(root)}.{root.member}"
        lvalue += "".join(f"[{self.generate_expression(index)}]" for index in indices)
        return lvalue, member.storage_type

    def metal_hlsl_element_reference(self, root, indices, member):
        """The call of the helper that refers to an element of the array member ``root``."""
        array = f"{self.metal_hlsl_layout_member_object_code(root)}.{root.member}"
        subscripts = [self.generate_expression(index) for index in indices]
        flat = metal_flattened_index(subscripts, member.inner_counts)
        return f"{member.element_load}({array}, {flat})"

    def metal_hlsl_matrix_element_store_target(self, target):
        """``(lhs, write_conversion)`` for a store to one element of a matrix held as words.

        ``m[c][r]`` and ``m[c].y`` name the word that holds the element, so the store, or an update such as
        ``+=``, writes that word in place and leaves the matrix's other elements as they are.
        """
        if isinstance(target, ArrayAccessNode):
            column_access, row = target.array, target.index
            row_code = None
        elif isinstance(target, MemberAccessNode) and len(str(target.member)) == 1:
            column_access, row = target.object, None
            row_code = METAL_COMPONENT_INDICES.get(str(target.member))
            if row_code is None:
                return None
        else:
            return None
        if not isinstance(column_access, ArrayAccessNode):
            return None
        storage = self.metal_hlsl_matrix_word_storage(column_access.array)
        if storage is None:
            return None
        lvalue, name = storage
        column_code = self.generate_expression(column_access.index)
        if row_code is None:
            row_code = self.generate_expression(row)
        index, conversion = self.metal_hlsl_layout_planner.matrix_element_word(
            name, column_code, row_code
        )
        return f"{lvalue}.v[{index}]", conversion

    def metal_hlsl_trimmed_element_store_target(self, target):
        """``(lhs, write_conversion)`` for a store to an element, or a component of one, of an array that is held as
        register words without the last element's padding."""
        planner = getattr(self, "metal_hlsl_layout_planner", None)
        if planner is None or not planner.trimmed_arrays:
            return None
        access, component = target, None
        if isinstance(target, MemberAccessNode):
            component = METAL_COMPONENT_INDICES.get(str(target.member))
            if component is None:
                return None
            access = target.object
        root, indices = metal_layout_subscripts(access)
        member = (
            self.metal_hlsl_layout_member(root)
            if isinstance(root, MemberAccessNode)
            else None
        )
        storage = planner.trimmed_arrays.get(getattr(member, "storage_type", None))
        if storage is None:
            return None
        word, width, step = storage
        subscripts = [self.generate_expression(index) for index in indices]
        if component is None and len(subscripts) == member.dimensions + 1:
            component = subscripts.pop()
        if len(subscripts) != member.dimensions:
            return None
        flat = metal_flattened_index(subscripts, member.inner_counts)
        first = str(step * int(flat)) if flat.isdigit() else f"{step} * ({flat})"
        words = f"{self.metal_hlsl_layout_member_object_code(root)}.{root.member}.v"
        is_bool = member.read_conversion is None and "_bool" in member.storage_type
        if component is not None or width == 1:
            if component not in (None, "0"):
                known = first.isdigit() and component.isdigit()
                first = (
                    str(int(first) + int(component))
                    if known
                    else f"{first} + {component}"
                )
            return f"{words}[{first}]", word if is_bool else None
        space = self.argument_address_space(root) or "thread"
        vector = f"{space} packed_{word}{width}"
        return (
            f"reinterpret_cast<{vector}&>({words}[{first}])",
            f"{word}{width}" if is_bool else None,
        )

    @staticmethod
    def metal_hlsl_layout_whole_element(target, member_node, member):
        """Whether ``target`` selects one whole element, ``s.m[k]``, of the word-held array member ``member_node``."""
        if member.array_count is None and not (
            member.element_load and member.write_conversion
        ):
            return False
        root, indices = metal_layout_subscripts(target)
        return root is member_node and len(indices) == member.dimensions

    def metal_hlsl_layout_store_target(self, target):
        """``(lhs, write_conversion)`` for a store into HLSL layout storage."""
        planner = getattr(self, "metal_hlsl_layout_planner", None)
        element_store = self.metal_hlsl_matrix_element_store_target(
            target
        ) or self.metal_hlsl_trimmed_element_store_target(target)
        if element_store is not None:
            return element_store
        node = target
        while planner is not None and isinstance(
            node, (MemberAccessNode, ArrayAccessNode)
        ):
            node = node.object if isinstance(node, MemberAccessNode) else node.array
            member = self.metal_hlsl_layout_member(node)
            if (
                member is not None
                and (
                    member.storage_type in planner.matrix_storages
                    or member.storage_type in planner.trimmed_matrices
                )
                and not self.metal_hlsl_layout_whole_element(target, node, member)
            ):
                kind = "array" if member.element_load else "matrix"
                layout = self.metal_hlsl_layout_member_plan(node).layout
                if layout == HLSL_CBUFFER_LAYOUT:
                    label, words = "HLSL constant-buffer", "register words"
                elif layout == HLSL_STRUCTURED_LAYOUT:
                    label, words = "HLSL structured-buffer", "words"
                else:
                    label, words = LAYOUT_LABELS[layout], "words"
                raise MetalRefusal(
                    f"Cannot store to part of {label} {kind} '{node.member}' "
                    f"in Metal: it is held as {words}"
                )
            if isinstance(node, ArrayAccessNode):
                storage = self.metal_hlsl_structured_buffer_storage(node.array)
                if storage is not None and storage[0] in planner.matrix_storages:
                    raise MetalRefusal(
                        "Cannot store to part of a matrix element of HLSL structured buffer "
                        f"'{self.expression_name(node)}' in Metal: it is held as words"
                    )
        if isinstance(target, MemberAccessNode):
            member = self.metal_hlsl_layout_member(target)
            if (
                member is not None
                and not member.dimensions
                and (member.read_conversion or member.write_conversion)
            ):
                obj = self.metal_hlsl_layout_member_object_code(target)
                return f"{obj}.{target.member}", member.write_conversion
            object_expr = getattr(
                target, "object", getattr(target, "object_expr", None)
            )
            inner = self.metal_hlsl_layout_member(object_expr)
            if inner is not None and not inner.dimensions and inner.read_conversion:
                obj = self.metal_hlsl_layout_member_object_code(object_expr)
                return f"{obj}.{object_expr.member}.{target.member}", None
            if isinstance(object_expr, (MemberAccessNode, ArrayAccessNode)):
                # A component of a vector whose reads convert (``uint3(v[i])``) is
                # stored through the storage vector: ``v[i].y``.
                outer = self.metal_hlsl_layout_store_target(object_expr)
                if outer is not None:
                    lhs, conversion = outer
                    if conversion:
                        width = len(str(target.member))
                        conversion = re.sub(
                            r"[234]$", str(width) if width > 1 else "", conversion
                        )
                    return f"{lhs}.{target.member}", conversion
            return None
        if isinstance(target, ArrayAccessNode):
            array_expr = getattr(target, "array", getattr(target, "array_expr", None))
            index_expr = getattr(target, "index", getattr(target, "index_expr", None))
            storage = self.metal_hlsl_structured_buffer_storage(array_expr)
            if storage is not None and storage[1]:
                array = self.generate_expression(array_expr)
                index = self.generate_expression(index_expr)
                return f"{array}[{index}]", storage[2]
            root, indices = metal_layout_subscripts(target)
            if isinstance(root, MemberAccessNode):
                member = self.metal_hlsl_layout_member(root)
                if (
                    member is not None
                    and (member.array_count is not None or member.element_load)
                    and member.read_conversion
                ):
                    if len(indices) == member.dimensions:
                        if member.element_load:
                            return (
                                self.metal_hlsl_element_reference(
                                    root, indices, member
                                ),
                                member.write_conversion,
                            )
                        access = self.generate_expression(root) + "".join(
                            f"[{self.generate_expression(index)}]" for index in indices
                        )
                        return (
                            f"{access}{member.element_suffix}",
                            member.write_conversion,
                        )
            if isinstance(array_expr, (MemberAccessNode, ArrayAccessNode)):
                # A subscripted component of a vector whose reads convert is stored through the storage
                # vector, ``v[i][2]``, as a named component is.
                value_type = self.expression_result_type(array_expr)
                value_type = self.type_name_string(value_type) if value_type else ""
                if re.fullmatch(r"(?:bool|u?int|float|[biu]?vec)[2-4]", value_type):
                    outer = self.metal_hlsl_layout_store_target(array_expr)
                    if outer is not None:
                        lhs, conversion = outer
                        if conversion:
                            conversion = re.sub(r"[234]$", "", conversion)
                        index = self.generate_expression(index_expr)
                        return f"{lhs}[{index}]", conversion
        return None

    def metal_global_resource_value_type(self, name):
        """Declared type of a program-scope constant-buffer member or buffer.

        Constant-buffer members are referenced by bare name in CrossGL and
        structured buffers are program-scope resources; neither is recorded
        as a local or program-scope value, so expression typing would
        otherwise treat them as unknown.
        """
        if not isinstance(name, str) or not name:
            return None
        if name not in getattr(self, "ambiguous_cbuffer_members", set()):
            cbuffers = self.current_metal_cbuffers
            if cbuffers is None:
                cbuffers = self.cbuffer_variables
            for cbuffer in cbuffers or ():
                for member in getattr(cbuffer, "members", []) or []:
                    if getattr(member, "name", None) == name:
                        return (
                            getattr(member, "member_type", None)
                            or getattr(member, "vtype", None)
                            or getattr(member, "var_type", None)
                        )
        for node, _binding, vtype, _size in (
            getattr(self, "structured_buffer_variables", []) or []
        ):
            if getattr(node, "name", None) == name and self.metal_current_entry_takes(
                node
            ):
                return vtype
        return None

    METAL_STORAGE_READ_NODES = (
        IdentifierNode,
        ArrayAccessNode,
        MemberAccessNode,
        PointerAccessNode,
    )

    def is_metal_bfloat_storage_read(self, expr):
        """Whether ``expr`` reads a variable, element or member of type bfloat."""
        if (
            isinstance(expr, FunctionCallNode)
            and self.function_call_name(expr) == "buffer_load"
            and len(getattr(expr, "args", None) or []) == 2
        ):
            # buffer_load(buffer, index) is emitted as buffer[index].
            expr = ArrayAccessNode(expr.args[0], expr.args[1])
        elif (
            isinstance(expr, UnaryOpNode)
            and expr.operator == "*"
            and not getattr(expr, "is_postfix", False)
        ):
            # A dereference reads the first element: *pointer is pointer[0].
            expr = ArrayAccessNode(expr.operand, LiteralNode(0, PrimitiveType("int")))
        if not isinstance(expr, self.METAL_STORAGE_READ_NODES):
            return False
        expr_type = self.expression_result_type(expr)
        return expr_type is not None and self.map_type(expr_type) == "bfloat"

    HLSL_REGISTER_CLASS_ORDER = {"b": 0, "t": 1, "u": 2, "s": 3}

    @staticmethod
    def metal_namespace_register_classes(namespace):
        if namespace == "buffer":
            return ("b", "t", "u")
        if namespace == "texture":
            return ("t", "u")
        if namespace == "sampler":
            return ("s",)
        return ()

    def hlsl_register_binding(self, node, register_classes):
        """Return ``(class, index, space)`` when ``node`` is bound only by an HLSL register.

        HLSL register classes (``b``, ``t``, ``u`` and ``s``) are separate binding
        namespaces, while Metal shares one argument table between constant,
        shader-resource and unordered-access buffers and another between read-only
        and read-write textures. Register numbers are therefore source bindings,
        not target slots; explicit ``@binding``/``@buffer``/``@texture`` attributes
        keep their exact target meaning.
        """
        selected = None
        for attr in getattr(node, "attributes", None) or []:
            attr_name = str(getattr(attr, "name", "") or "").lower()
            arguments = getattr(attr, "arguments", []) or []
            if attr_name in {"binding", "buffer", "texture", "sampler"} and arguments:
                return None
            if attr_name != "register" or not arguments:
                continue
            raw_value = self.attribute_value_to_string(arguments[0])
            if raw_value is None:
                continue
            raw_value = str(raw_value).strip().lower()
            register_class = raw_value[:1]
            digits = raw_value[1:]
            if register_class not in register_classes or not digits.isdigit():
                continue
            space = self.explicit_resource_set_index(node) if arguments[1:] else 0
            selected = (register_class, int(digits), space)
        return selected

    def defer_hlsl_register_binding(
        self, node, namespace, resource_count, name, register_classes
    ):
        register = self.hlsl_register_binding(node, register_classes)
        if register is None:
            return False
        if any(entry[0] is node for entry in self.metal_deferred_register_bindings):
            return True
        self.metal_deferred_register_bindings.append(
            (
                node,
                namespace,
                register,
                max(resource_count or 1, 1),
                name,
                len(self.metal_deferred_register_bindings),
            )
        )
        return True

    def reserve_deferred_hlsl_register_bindings(self, used_bindings, source_bindings):
        """Assign Metal slots to register-bound resources after exact bindings.

        Each resource keeps its register number when that slot is free in the Metal
        namespace and otherwise takes the next free slot. Resources are visited by
        register space, then in register-class order (b, t, u, s), then by register
        number, so the mapping does not depend on declaration order. Two resources
        with one register of one space remain an error. An array may reach over the registers after its own: that is HLSL for
        Vulkan, where DXC gives an array a single binding.
        """
        deferred = sorted(
            self.metal_deferred_register_bindings,
            key=lambda entry: (
                entry[2][2],
                self.HLSL_REGISTER_CLASS_ORDER.get(entry[2][0], 99),
                entry[2][1],
                entry[5],
            ),
        )
        for node, namespace, register, count, name, _order in deferred:
            if id(node) in self.metal_resource_binding_indices_by_id:
                continue
            register_class, register_index, space = register
            self.reserve_source_resource_binding_range(
                source_bindings,
                f"register {register_class}",
                space,
                register_index,
                1,
                name,
                stage_scope=self.metal_source_binding_stage_scope(node),
            )
            with self.metal_binding_tables_of(node):
                target_binding = self.next_available_resource_binding(
                    used_bindings, namespace, register_index, count
                )
                self.reserve_resource_binding_range(
                    used_bindings, "Metal", namespace, target_binding, count, name
                )
            self.metal_resource_binding_indices_by_id[id(node)] = target_binding
            self.metal_hlsl_register_bindings_by_id[id(node)] = (
                f"{register_class}{register_index}"
                + (f", space{space}" if space else "")
            )
        self.metal_deferred_register_bindings = []

    def metal_texture1d_explicit_lod_matches_kernel_sampling(self, lod_arg):
        """Return whether an explicit 1D LOD equals Metal kernel sampling.

        Metal 1D and 1D-array textures always have exactly one mip level and
        their sample() overloads take no LOD argument. Kernel functions have no
        derivatives, so sample() selects level 0 with the magnification filter,
        which is exactly what an explicit LOD of zero selects. Graphics stages
        derive an implicit LOD that can select the minification filter instead,
        so only programs whose emitted entry points are all kernels qualify.
        """
        if not getattr(self, "metal_compute_only_program", False):
            return False
        if self.literal_int_value(lod_arg, self.literal_int_constants) == 0:
            return True
        value = getattr(lod_arg, "value", lod_arg)
        if isinstance(value, bool):
            return False
        if isinstance(value, (int, float)):
            return float(value) == 0.0
        if isinstance(value, str):
            text = value.strip()
            while text and text[-1] in "fFhHlLuU":
                text = text[:-1]
            try:
                return float(text) == 0.0
            except ValueError:
                return False
        return False

    def pointer_atomic_compare_helper_name(self, address_space, component_type):
        return f"__crossgl_{address_space}_atomic_compare_exchange_{component_type}"

    def generate_pointer_atomic_compare_helpers(self):
        """Strong compare-exchange returning the original value.

        Metal only provides the weak form, which may fail spuriously; retry
        while the observed value still equals the comparand. A ``float``
        target compares bits (``metal_compare_exchange``).
        """
        helpers = []
        for address_space, component_type in sorted(
            getattr(self, "required_pointer_atomic_compare_helpers", set())
        ):
            helper_name = self.pointer_atomic_compare_helper_name(
                address_space, component_type
            )
            helpers.append(
                f"{component_type} {helper_name}({address_space} {component_type}* target, "
                f"{component_type} compareValue, {component_type} value) {{\n"
                + compare_exchange_loop(
                    f"{address_space} atomic_", "target", component_type
                )
                + "}\n\n"
            )
        return "".join(helpers)

    def collect_metal_read_after_write_images(self, ast, *, identifiers=None):
        """Names of storage images the program both loads and stores.

        A thread only observes its own earlier ``write`` to a read_write
        texture after a texture fence. ``True`` means every stored image needs
        one because a load goes through a name other than a global image.
        At program setup, also record the identifiers seen on this walk.
        """
        loaded = set()
        stored = False
        fence_all = False
        for node in self.iter_unique_ast_nodes(ast):
            if identifiers is not None:
                name = getattr(node, "name", None)
                if isinstance(name, str):
                    identifiers.add(name)
            if fence_all or not isinstance(node, FunctionCallNode):
                continue
            name = self.function_call_name(node)
            if name == "imageStore":
                stored = True
            if name != "imageLoad":
                continue
            args = list(getattr(node, "args", []) or [])
            if not args:
                continue
            image = args[0]
            image_name = getattr(image, "name", None)
            if not isinstance(image, (IdentifierNode, VariableNode)) or not image_name:
                if identifiers is None:
                    return True
                # Later nodes can still name a generated temporary's spelling.
                fence_all = True
                continue
            loaded.add(image_name)
        if fence_all:
            return True
        if not stored:
            return set()
        global_images = {
            getattr(node, "name", None)
            for node in getattr(ast, "global_variables", []) or []
        }
        if loaded - global_images:
            return True
        return loaded

    def iter_unique_ast_nodes(self, root):
        return iter_metal_nodes(root)

    def metal_image_store_fence_statement(self, stmt, indent_str):
        """Fence after an image store whose image the program also reads.

        Metal only makes a thread's ``write`` to a read_write texture visible to
        its own later reads after ``fence()``.
        """
        if not isinstance(stmt, FunctionCallNode):
            return ""
        if self.function_call_name(stmt) != "imageStore":
            return ""
        args = list(getattr(stmt, "args", []) or [])
        if len(args) < 3:
            return ""
        fenced = getattr(self, "metal_fenced_image_names", set())
        image_name = getattr(args[0], "name", None)
        if fenced is not True and image_name not in fenced:
            return ""
        image_type = self.texture_resource_type(args[0])
        if self.is_multisample_storage_image_resource(image_type):
            return ""
        return f"{indent_str}{self.generate_expression(args[0])}.fence();\n"
