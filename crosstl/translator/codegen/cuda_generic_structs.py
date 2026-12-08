"""Specializations of CrossGL generic structs in CUDA output.

CUDA output declared ``generic<T> struct Box { T x; }`` as ``struct Box { T x; };`` and wrote each use as
``Box<float>``, which nvcc rejects: ``T`` is undeclared and ``Box`` is no template. Like HIP output, CUDA output now
declares one struct per instance the program uses, ``struct Box_float { float x; };``, names the instance by it, and
drops the generic definition. Each struct is declared after the structs its members name.
"""

from .array_utils import split_array_type_suffix
from .generic_struct_utils import (
    collect_generic_struct_definitions,
    collect_generic_struct_specialization_member_types,
    collect_generic_struct_specializations,
    generic_struct_declaration_member_types,
    generic_struct_specialized_fields,
    generic_struct_specialized_type_name,
    order_generic_struct_declarations,
)


class CudaGenericStructMixin:
    """Generic struct members of ``CudaCodeGen``."""

    generic_struct_definitions = {}
    generic_struct_specializations = {}

    def setup_cuda_generic_structs(self, ast_node, structs):
        """Collect the generic struct definitions and the instances of them that ``ast_node`` uses."""
        self.generic_struct_definitions = collect_generic_struct_definitions(structs)
        self.generic_struct_specializations = collect_generic_struct_specializations(
            ast_node,
            self.generic_struct_definitions,
            self.type_name_string,
        )
        self.struct_member_types.update(
            collect_generic_struct_specialization_member_types(
                self, self.generic_struct_specializations
            )
        )

    def cuda_generic_struct_type(self, type_text):
        """The CUDA struct name of the generic struct instance ``type_text``, else ``None``."""
        if not self.generic_struct_definitions:
            return None
        base_type, array_suffix = split_array_type_suffix(str(type_text or ""))
        name = generic_struct_specialized_type_name(self, base_type.strip())
        if name is None:
            return None
        return f"{name}{array_suffix}"

    def cuda_struct_aggregate_type(self, func_name):
        """The CUDA type a struct constructor call initializes, else ``None``.

        The structure has no constructor; aggregate initialization sets its
        members in order, for plain structs and generic struct instances alike.
        """
        if func_name in self.structs_by_name:
            return self.convert_crossgl_type_to_cuda(func_name)
        return self.cuda_generic_struct_type(func_name)

    def cuda_struct_declaration_order(self, structs):
        """The structs to declare, in order, with each generic struct instance as its specialization dict."""
        return order_generic_struct_declarations(
            structs,
            self.generic_struct_definitions,
            self.generic_struct_specializations,
            self.cuda_member_struct_names,
        )

    def cuda_member_struct_names(self, item):
        """The names CUDA output gives the member types of a struct or of a generic struct instance."""
        names = []
        for type_text in generic_struct_declaration_member_types(
            item, self.type_name_string
        ):
            base_type, _array_suffix = split_array_type_suffix(str(type_text or ""))
            base_type = base_type.strip()
            names.append(self.cuda_generic_struct_type(base_type) or base_type)
        return names

    def emit_cuda_generic_struct_specialization(self, specialization):
        """Declare one instance of a generic struct, with its type parameters substituted."""
        self.emit(f"struct {specialization['struct_name']} {{")
        self.indent_level += 1
        for field_name, field_type in generic_struct_specialized_fields(
            self.type_name_string, specialization
        ):
            self.emit(f"{self.format_typed_declarator(field_type, field_name)};")
        self.indent_level -= 1
        self.emit("};")
