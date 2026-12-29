"""GLSL buffer blocks in the Slang generator: block discovery and the Slang resource types that replace them."""

from ..semantics.shader_records import is_shader_record_buffer
from .array_utils import (
    evaluate_literal_int_expression,
    split_array_type_suffix,
)
from .glsl_buffer_layout import (
    GLSL_BUFFER_LAYOUTS,
    collect_lowered_glsl_buffer_blocks,
    glsl_buffer_block_node_type,
)
from .hlsl_byteaddress_typed_access import hlsl_byteaddress_component_refusal


class SlangBufferBlockTypesMixin:
    """GLSL buffer-block type members of ``SlangCodeGen``."""

    def collect_slang_glsl_buffer_blocks(self, node):
        declarations = self.collect_slang_resource_declaration_nodes(node)
        (
            self.lowered_glsl_buffer_blocks,
            self.glsl_buffer_block_lowering_failures,
            self.glsl_buffer_block_struct_lowering_failures,
        ) = collect_lowered_glsl_buffer_blocks(
            declarations,
            structs_by_name=self.structs_by_name,
            is_glsl_buffer_block_variable=self.is_glsl_buffer_block_variable,
            resource_base_type=self.resource_base_type,
            glsl_buffer_block_layout=self.glsl_buffer_block_layout,
            convert_type_node_to_string=self.convert_type_node_to_string,
            literal_int_value=lambda expr: evaluate_literal_int_expression(
                expr, self.literal_int_constants
            ),
            map_type=self.map_type,
            target_type_key="slang_type",
            unsupported_type_message=(
                "type is not supported by Slang ByteAddressBuffer lowering"
            ),
            component_refusal=lambda info: hlsl_byteaddress_component_refusal(
                self, info
            ),
            layouts=GLSL_BUFFER_LAYOUTS,
        )
        self.decorate_slang_lowered_glsl_buffer_blocks(declarations)
        self.glsl_buffer_block_struct_names = {
            block["type_name"]
            for block in self.lowered_glsl_buffer_blocks.values()
            if block.get("type_name")
        }

    def decorate_slang_lowered_glsl_buffer_blocks(self, declarations):
        for node in declarations:
            var_name = getattr(node, "name", getattr(node, "variable_name", None))
            block = self.lowered_glsl_buffer_blocks.get(var_name)
            if block is None:
                continue
            access = self.explicit_resource_access(node)
            if access is None:
                access = "readonly" if block.get("readonly") else "readwrite"
            block["access"] = access
            block["readonly"] = access == "readonly"
            block["writeonly"] = access == "writeonly"

    def glsl_buffer_block_attribute(self, node):
        for attr in getattr(node, "attributes", []) or []:
            attr_name = getattr(attr, "name", None)
            if attr_name and str(attr_name).lower() == "glsl_buffer_block":
                return attr
        return None

    def glsl_buffer_block_layout(self, node):
        attr = self.glsl_buffer_block_attribute(node)
        arguments = getattr(attr, "arguments", []) if attr is not None else []
        if arguments:
            layout = self.attribute_value_to_string(arguments[0])
            if layout:
                return layout
        return "std430"

    def is_glsl_buffer_block_attribute(self, attr):
        attr_name = getattr(attr, "name", None)
        return bool(attr_name and str(attr_name).lower() == "glsl_buffer_block")

    def is_glsl_buffer_block_variable(self, node, vtype=None):
        # A shader record is a constant buffer of its struct (:mod:`.slang_shader_records`), not a lowered block.
        if self.glsl_buffer_block_attribute(node) is None or is_shader_record_buffer(
            node
        ):
            return False
        type_name = self.resource_base_type(vtype or glsl_buffer_block_node_type(node))
        return str(type_name) in self.structs_by_name

    def collect_glsl_buffer_block_struct_names(self, declarations):
        names = set()
        for node in declarations:
            node_type = glsl_buffer_block_node_type(node)
            if self.is_glsl_buffer_block_variable(node, node_type):
                names.add(str(self.resource_base_type(node_type)))
        return names

    def is_glsl_buffer_array_declaration(self, node):
        qualifiers = {str(q).lower() for q in getattr(node, "qualifiers", []) or []}
        if "buffer" not in qualifiers:
            return False
        attributes = {
            str(getattr(attr, "name", "")).lower()
            for attr in getattr(node, "attributes", []) or []
        }
        if not attributes.intersection({"std140", "std430", "scalar"}):
            return False
        node_type = glsl_buffer_block_node_type(node)
        if getattr(node_type, "__class__", None).__name__ == "ArrayType":
            return True
        type_name = self.type_name_string(node_type)
        return isinstance(type_name, str) and type_name.endswith("[]")

    def glsl_buffer_array_element_type(self, node):
        node_type = glsl_buffer_block_node_type(node)
        if getattr(node_type, "__class__", None).__name__ == "ArrayType":
            return self.convert_type_node_to_string(node_type.element_type)
        type_name = self.type_name_string(node_type)
        if not isinstance(type_name, str) or not type_name.endswith("[]"):
            return None
        return type_name[:-2]

    def slang_glsl_buffer_array_resource_type(self, node):
        if not self.is_glsl_buffer_array_declaration(node):
            return None
        element_type = self.glsl_buffer_array_element_type(node)
        if not element_type:
            return None
        access = self.explicit_resource_access(node) or "readwrite"
        resource_type = (
            "StructuredBuffer" if access == "readonly" else "RWStructuredBuffer"
        )
        return f"{resource_type}<{self.convert_type(element_type)}>"

    def slang_glsl_buffer_block_resource_type(self, node):
        var_name = getattr(node, "name", getattr(node, "variable_name", None))
        block = self.lowered_glsl_buffer_blocks.get(var_name)
        if block is None:
            return None
        resource_type = (
            "ByteAddressBuffer" if block.get("readonly") else "RWByteAddressBuffer"
        )
        _base_type, array_suffix = split_array_type_suffix(
            self.type_name_string(glsl_buffer_block_node_type(node))
        )
        return f"{resource_type}{array_suffix or ''}"

    def slang_storage_buffer_resource_type(self, node, vtype=None):
        """Return the structured-buffer type a CrossGL storage buffer declares.

        ``buffer T* name`` names bound storage, so it becomes ``RWStructuredBuffer<T>``
        (``StructuredBuffer<T>`` when it is declared ``readonly``). Slang has no pointer to
        bound memory: a global pointer is an implicit shader parameter, one
        ``PhysicalStorageBuffer`` address per buffer, which a host cannot bind as a
        storage buffer on any slangc target (#2921).
        """
        if node is None:
            return None

        qualifiers = {
            str(value).lower() for value in getattr(node, "qualifiers", []) or []
        }
        if "buffer" not in qualifiers:
            return None
        if self.glsl_buffer_block_attribute(node) is not None:
            return None

        if vtype is None:
            vtype = getattr(node, "var_type", getattr(node, "vtype", None))
            if vtype is None:
                vtype = getattr(node, "param_type", None)
        if vtype is None:
            return None

        element_type = self.slang_storage_buffer_element_type(vtype)
        if element_type is None:
            return None

        resource_type = (
            "StructuredBuffer"
            if self.explicit_resource_access(node) == "readonly"
            else "RWStructuredBuffer"
        )
        return f"{resource_type}<{element_type}>"

    def slang_storage_buffer_element_type(self, vtype):
        """Return the element type ``buffer T* name`` declares, or ``None``.

        ``buffer BlockName instance`` (an interface block instance, whose members are read directly) is not this
        form: it keeps the emitter's block lowering.
        """
        element_type = self.pointer_pointee_type_name(vtype)
        if element_type is None:
            return None

        element_type = str(element_type).strip()
        if element_type.startswith("atomic<") and element_type.endswith(">"):
            element_type = element_type[len("atomic<") : -1].strip()
        return self.convert_type(element_type) if element_type else None

    def slang_resource_declaration_type(self, node):
        return (
            self.slang_glsl_buffer_array_resource_type(node)
            or self.slang_glsl_buffer_block_resource_type(node)
            or self.slang_storage_buffer_resource_type(node)
            or self.variable_declaration_type(node)
        )
