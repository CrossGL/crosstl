"""Specializations of CrossGL generic structs in Slang output.

Slang output declared ``generic<T> struct Box { T x; }`` as ``struct Box { T x; };`` and wrote each use as
``Box<float>``, which slangc rejects: ``T`` is undeclared and ``Box`` is not generic. Like HIP, Metal, HLSL and GLSL
output, Slang output now declares one struct per instance the program uses, ``struct Box_float { float x; };``, names
the instance by it, and drops the generic definition. Each struct is declared after the structs its members name.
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


class SlangGenericStructsMixin:
    """Generic struct members of ``SlangCodeGen``."""

    generic_struct_definitions = {}
    generic_struct_specializations = {}

    def setup_slang_generic_structs(self, ast, user_structs):
        """Collect the generic struct definitions and the instances of them that ``ast`` uses."""
        self.generic_struct_definitions = collect_generic_struct_definitions(
            user_structs,
            excluded_names=set(self.generic_enum_struct_definitions),
        )
        self.generic_struct_specializations = collect_generic_struct_specializations(
            ast,
            self.generic_struct_definitions,
            self.type_name_string,
        )
        self.user_struct_names.update(
            specialization["struct_name"]
            for specialization in self.generic_struct_specializations.values()
        )
        self.struct_member_types.update(
            collect_generic_struct_specialization_member_types(
                self, self.generic_struct_specializations
            )
        )

    def slang_generic_struct_type(self, type_text):
        """The Slang struct name of the generic struct instance ``type_text``, else ``None``."""
        if not self.generic_struct_definitions:
            return None
        return generic_struct_specialized_type_name(self, type_text)

    def slang_struct_declaration_order(self, structs):
        """The structs to declare, in order, with each generic struct instance as its specialization dict."""
        return order_generic_struct_declarations(
            structs,
            self.generic_struct_definitions,
            self.generic_struct_specializations,
            self.slang_member_struct_names,
        )

    def slang_member_struct_names(self, item):
        """The names Slang output gives the member types of a struct or of a generic struct instance."""
        names = []
        for type_text in generic_struct_declaration_member_types(
            item, self.type_name_string
        ):
            base_type, _array_suffix = split_array_type_suffix(str(type_text or ""))
            base_type = base_type.strip()
            names.append(self.slang_generic_struct_type(base_type) or base_type)
        return names

    def generate_slang_generic_struct_specialization(self, specialization):
        """Declare one instance of a generic struct, with its type parameters substituted."""
        result = f"struct {specialization['struct_name']}\n{{\n"
        for field_name, field_type in generic_struct_specialized_fields(
            self.type_name_string, specialization
        ):
            declaration = self.format_declaration(
                self.convert_type(field_type), field_name
            )
            result += f"    {declaration};\n"
        return result + "};"
