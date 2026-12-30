"""Metal's spelling of a table of functions, ``visible_function_table<float3(Light, thread Payload&)>``.

CrossGL lists the types of such a table's functions behind its name. The rule passes put a name of their own in their
place (:mod:`..semantics.function_tables`), since a type travels through this generator as text, and this module
writes the signature the way the generator declares the functions.
"""

import copy
import re

from ..ast import ParameterNode

_PARAMETER = "crosstl_table_parameter"


class MetalFunctionTableMixin:
    """The signatures of ``MetalCodeGen``'s tables of functions."""

    metal_table_signatures = None

    def visible_function_table_signature(self, vtype):
        type_name = str(self.resource_base_type(vtype))
        if "<" not in type_name or not type_name.endswith(">"):
            return "void()"

        payload_type = type_name.split("<", 1)[1][:-1].strip()
        if not payload_type or payload_type == "void":
            return "void()"
        if payload_type.endswith(")"):
            return payload_type
        signature = (self.metal_table_signatures or {}).get(payload_type)
        if signature is not None:
            returned = self.map_type(self.type_name_string(signature["types"][0]))
            parameters = self.metal_table_parameters(signature)
            return (
                f"{returned}({', '.join(map(self.metal_table_parameter, parameters))})"
            )
        return f"void(thread {self.map_type(payload_type)}&)"

    def metal_table_functions(self, program):
        """The functions of ``program`` that the host can put into its tables, which no code names."""
        signatures = getattr(program, "annotations", None) or {}
        fitting = {
            name
            for signature in signatures.get("table_signatures", {}).values()
            for name in signature["functions"]
        }
        return [f for f in program.functions or [] if fitting and f.name in fitting]

    def metal_table_parameters(self, signature):
        """The parameters of the first of the program's functions that fit the table, or else ones of its types."""
        for name in signature["functions"]:
            function = self.functions_by_name.get(name)
            if function is not None:
                return function.parameters
        types = signature["types"][1:]
        if len(types) == 1 and self.type_name_string(types[0]) == "void":
            return []
        return [
            ParameterNode(
                _PARAMETER, declared, qualifiers=getattr(declared, "qualifiers", None)
            )
            for declared in types
        ]

    def metal_table_parameter(self, parameter):
        """One parameter's type, as the generator declares it in a function."""
        parameter = copy.copy(parameter)
        parameter.name = _PARAMETER
        raw_type = parameter.param_type
        if getattr(raw_type, "generic_args", None):
            raw_type = self.type_name_string(raw_type)
        declaration = self.format_parameter_declaration(
            raw_type,
            self.map_resource_type_with_format(raw_type, parameter),
            _PARAMETER,
            parameter,
        )
        return re.sub(rf"\s*\b{_PARAMETER}\b", "", declaration)

    def metal_table_call_result_type(self, callee):
        """The type that a call of a function of the table ``callee.array_expr`` returns, or ``None``."""
        table = self.expression_result_type(callee.array_expr)
        if table is None or not self.is_visible_function_table_type(table):
            return None
        signature = self.visible_function_table_signature(table)
        return signature.partition("(")[0].strip()
