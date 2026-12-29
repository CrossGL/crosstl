"""Buffer attributes, stage entry buffer bindings and structured buffer access."""

from itertools import count

from ..aggregate_scalar_conversions import render_aggregate_scalar_conversion
from ..atomic_result_conversions import (
    convert_atomic_result,
    is_atomic_result_call,
)
from ..implicit_constructor_conversions import converting_constructor_value
from ..MetalAst import (
    ArrayAccessNode,
    AttributeNode,
    VariableNode,
)
from .support import MetalStageEntryArrayResourceError


class MetalStructuredBufferMixin:
    """Members of ``MetalToCrossGLConverter``: buffer attributes, stage entry buffer bindings and structured buffer access."""

    def is_samplerless_sample_expression(self, expr):
        metal_type = self.resolve_type_alias(self.expression_metal_type(expr))
        return self.normalized_metal_type(metal_type) in {"SwiftUI::Layer"}

    def has_attribute(self, node, name):
        name = str(name).lower()
        return any(
            str(getattr(attr, "name", "")).lower() == name
            for attr in getattr(node, "attributes", []) or []
        )

    def buffer_attribute_binding(self, node, kind="buffer"):
        for attr in getattr(node, "attributes", []) or []:
            if str(getattr(attr, "name", "")).lower() != kind:
                continue
            args = getattr(attr, "args", getattr(attr, "arguments", [])) or []
            if not args:
                return None
            text = self.format_metadata_argument(args[0]).strip()
            return int(text) if text.isdigit() else None
        return None

    def reference_element_type(self, metal_type):
        if not metal_type:
            return None
        base = str(metal_type).strip()
        if base.startswith("metal::"):
            base = base.split("metal::", 1)[1]

        reference_depth = 0
        while base.endswith("*") or base.endswith("&"):
            if base.endswith("&"):
                reference_depth += 1
            base = base[:-1].strip()
        return base if reference_depth else None

    def pointer_element_type(self, metal_type):
        if not metal_type:
            return None
        base = str(metal_type).strip()
        if base.startswith("metal::"):
            base = base.split("metal::", 1)[1]

        pointer_depth = 0
        while base.endswith("*") or base.endswith("&"):
            if base.endswith("*"):
                pointer_depth += 1
            base = base[:-1].strip()
        return base if pointer_depth else None

    def is_stage_entry_buffer_resource_parameter(self, var):
        if not getattr(var, "name", None):
            return False
        qualifiers = set(self.effective_declaration_qualifiers(var))
        if not qualifiers.intersection({"device", "constant"}):
            return False
        if self.stage_entry_array_resource_element_type(var) is not None:
            return True
        raw_type = self.resolve_type_alias(getattr(var, "vtype", None))
        if self.pointer_element_type(raw_type):
            return True
        return bool(self.reference_element_type(raw_type))

    def stage_entry_array_resource_element_type(self, var):
        array_dimensions = list(getattr(var, "array_sizes", None) or [])
        if not array_dimensions:
            return None
        qualifiers = set(self.effective_declaration_qualifiers(var))
        if not qualifiers.intersection({"device", "constant"}):
            return None
        element_type = str(getattr(var, "vtype", "") or "").strip()
        if not element_type or element_type.endswith(("*", "&")):
            return None
        if len(array_dimensions) != 1:
            raise MetalStageEntryArrayResourceError(
                getattr(var, "name", None),
                array_dimensions,
                "multidimensional-parameter-array",
                getattr(var, "source_location", None),
            )
        return element_type

    def is_threadgroup_argument(self, var):
        """Whether ``var`` is a pointer or reference to threadgroup memory that the host sizes."""
        declared = str(self.resolve_type_alias(getattr(var, "vtype", None)) or "")
        return "threadgroup" in self.effective_declaration_qualifiers(
            var
        ) and declared.rstrip().endswith(("*", "&"))

    def apply_implicit_stage_entry_bindings(self, func):
        """Number the arguments of an entry point without an index as Metal does, each kind from its first free index.

        Returns each changed parameter with the attributes that it had.
        """
        snapshots = []
        for kind, takes in (
            ("buffer", self.is_stage_entry_buffer_resource_parameter),
            ("threadgroup", self.is_threadgroup_argument),
        ):
            params = list(getattr(func, "params", []) or [])
            used = {self.buffer_attribute_binding(param, kind) for param in params}
            free = (index for index in count() if index not in used)
            for param in params:
                attributes = list(getattr(param, "attributes", []) or [])
                # An argument with only ``[[function_constant(flag)]]`` takes the next index too.
                if not takes(param) or any(
                    item.name != "function_constant" for item in attributes
                ):
                    continue
                param.attributes = [
                    *attributes,
                    AttributeNode(kind, [str(next(free))]),
                ]
                snapshots.append((param, attributes))
        return snapshots

    def standard_array_of_pointers(self, var):
        """Whether ``var`` is an ``array<device T*, N>`` or a reference to one, of any number of dimensions."""
        declared = self.resolve_type_alias(getattr(var, "vtype", None))
        element = self.reference_element_type(declared) or declared
        parts = self.metal_array_type_parts(element)
        while parts is not None:
            element = self.resolve_type_alias(parts[0])
            parts = self.metal_array_type_parts(element)
            if parts is None:
                return element.rstrip().endswith("*")
        return False

    def refuse_buffer_pointer_array(self, var):
        """Raise for ``array<device T*, N> p [[buffer(0)]]``, which Metal has in argument buffers only."""
        dimensions = list(getattr(var, "array_sizes", None) or [])
        pointers = str(getattr(var, "vtype", "") or "").rstrip().endswith("*")
        if self.standard_array_of_pointers(var) or (dimensions and pointers):
            raise MetalStageEntryArrayResourceError(
                getattr(var, "name", None),
                dimensions,
                "a buffer argument holds one pointer, and only an argument buffer holds an array of them",
                getattr(var, "source_location", None),
            )

    def structured_buffer_element_source_type(self, var):
        """The Metal element type of a buffer resource declaration that becomes a structured buffer."""
        if not (
            self.has_attribute(var, "buffer")
            or id(var) in self.current_stage_entry_resource_parameter_ids
        ):
            return None
        self.refuse_buffer_pointer_array(var)

        qualifiers = set(self.effective_declaration_qualifiers(var))
        if not qualifiers.intersection({"device", "constant"}):
            return None

        element_type = self.pointer_element_type(
            self.resolve_type_alias(getattr(var, "vtype", None))
        )
        array_element_type = self.stage_entry_array_resource_element_type(var)
        if element_type is None:
            element_type = array_element_type
        if not element_type:
            return None
        return self.resolve_type_alias(element_type)

    @staticmethod
    def const_qualifies_only_the_pointer(var):
        """Whether ``var`` is a const pointer to writable storage, ``device T* const p``."""
        pointee_qualifiers = getattr(var, "pointee_qualifiers", None)
        return bool(
            "const" in (getattr(var, "indirection_qualifiers", None) or ())
            and pointee_qualifiers is not None
            and not {"const", "constant"} & set(pointee_qualifiers)
        )

    def structured_buffer_pointer_type(self, var):
        element_type = self.structured_buffer_element_source_type(var)
        if not element_type:
            return None
        qualifiers = set(self.effective_declaration_qualifiers(var))
        # A ``device const`` buffer that the function stores through after a
        # const cast is still bound writable: keep the store.
        read_only = (
            qualifiers.intersection({"constant", "const"})
            and not self.const_qualifies_only_the_pointer(var)
            and not getattr(var, "metal_storage_written", False)
        )
        buffer_type = "StructuredBuffer" if read_only else "RWStructuredBuffer"
        mapped_element_type = self.map_resource_pointer_element_type(var, element_type)
        return f"{buffer_type}<{mapped_element_type}>"

    def is_structured_buffer_expression(self, expr):
        name = self.expression_base_name(expr)
        return bool(
            name
            and (
                name in self.current_structured_buffer_names
                or name in self.global_structured_buffer_names
            )
        )

    def is_structured_buffer_element_access(self, expr):
        return self.is_direct_structured_buffer_element_access(expr)

    def is_direct_structured_buffer_element_access(self, expr):
        if not isinstance(expr, ArrayAccessNode):
            return False
        if not isinstance(expr.array, VariableNode):
            return False
        if not self.is_structured_buffer_expression(expr.array):
            return False
        base_type = self.expression_metal_type(expr.array)
        return bool(
            self.metal_pointer_pointee_type_once(base_type) is not None
            or self.split_outer_metal_declarator_array_type(base_type) is not None
        )

    def generate_without_structured_buffer_index_lowering(self, expr, is_main=False):
        previous = self.suppress_structured_buffer_index_lowering
        self.suppress_structured_buffer_index_lowering = True
        try:
            return self.generate_expression(expr, is_main)
        finally:
            self.suppress_structured_buffer_index_lowering = previous

    def binds_reference_to_structured_buffer_element(self, node):
        declaration = getattr(node, "left", None)
        return (
            getattr(node, "operator", None) == "="
            and isinstance(declaration, VariableNode)
            and bool(getattr(declaration, "vtype", None))
            and self.reference_parameter(declaration)
            and self.is_structured_buffer_element_access(node.right)
        )

    def generate_structured_buffer_element_lvalue(self, access, is_main=False):
        buffer = self.generate_without_structured_buffer_index_lowering(
            access.array, is_main
        )
        index = self.generate_index(access.index, is_main)
        return f"{buffer}[{index}]"

    def generate_structured_buffer_load(self, access, is_main=False):
        buffer = self.generate_without_structured_buffer_index_lowering(
            access.array, is_main
        )
        index = self.generate_index(access.index, is_main)
        return f"buffer_load({buffer}, {index})"

    def generate_structured_buffer_store(self, access, value, operator, is_main=False):
        buffer = self.generate_without_structured_buffer_index_lowering(
            access.array, is_main
        )
        index = self.generate_index(access.index, is_main)
        converted = (
            converting_constructor_value(
                self,
                self.expression_metal_type(access),
                value,
                is_main,
                assignment=True,
            )
            if operator == "="
            else None
        )
        if converted is not None:
            return self.structured_buffer_write(access, buffer, index, converted)
        rendered_value = render_aggregate_scalar_conversion(
            self, self.expression_metal_type(access), value, operator, is_main
        ) or self.generate_expression(value, is_main)
        if operator == "=" and is_atomic_result_call(self, value):
            rendered_value = convert_atomic_result(
                self, value, rendered_value, self.expression_metal_type(access)
            )
        if operator == "=" and "assignment" in self.binary32_boolean_conversion_profile:
            rendered_value = (
                self.profiled_boolean_value(
                    value,
                    "assignment",
                    is_main,
                    target=self.expression_metal_type(access),
                    rendered=rendered_value,
                )
                or rendered_value
            )
        if self.binary16_widening_profile is not None:
            rendered_value = self.render_metal_half_widening(
                rendered_value,
                self.expression_metal_type(value),
                self.expression_metal_type(access),
                getattr(value, "source_location", None),
            )
        if operator != "=":
            compound_ops = {
                "+=": "+",
                "-=": "-",
                "*=": "*",
                "/=": "/",
                "%=": "%",
                "&=": "&",
                "|=": "|",
                "^=": "^",
                "<<=": "<<",
                ">>=": ">>",
            }
            binary_op = compound_ops.get(operator)
            if binary_op is None:
                return None
            bfloat_plan = self.metal_bfloat_arithmetic_plan(
                binary_op,
                self.expression_metal_type(access),
                self.expression_metal_type(value),
                getattr(access, "source_location", None),
            )
            if bfloat_plan is not None and bfloat_plan[1][1] is not None:
                rendered_value = f"{self.map_type(bfloat_plan[1][1])}({rendered_value})"
            conversion = self.metal_vector_scalar_conversion(
                binary_op,
                self.expression_metal_type(access),
                self.expression_metal_type(value),
            )
            if conversion is not None and conversion[0] == 1:
                rendered_value = self.metal_vector_scalar_operand(
                    rendered_value, self.expression_metal_type(value), conversion[1]
                )
            # Keep the lvalue intact so target lowering evaluates its index once.
            return f"{buffer}[{index}] {operator} {rendered_value}"
        return self.structured_buffer_write(access, buffer, index, rendered_value)

    def structured_buffer_write(self, access, buffer, index, value):
        if id(access) in self.assigned_value_elements:
            return f"({buffer}[{index}] = {value})"
        return f"buffer_store({buffer}, {index}, {value})"
