"""HLSL calls whose ``out`` or ``inout`` argument has another type than the parameter.

HLSL copies such arguments: ``void f(inout int a)`` called with a ``float`` converts the value to ``int`` before the
call and back to ``float`` after it. CrossGL needs a variable of the parameter's type, so the importer calls a helper
that takes the argument's own type and does both conversions.
"""

from __future__ import annotations

__all__ = ["HLSLConvertedOutArgumentMixin"]


class HLSLConvertedOutArgumentMixin:
    """Members of ``HLSLToCrossGLConverter`` for converted ``out`` and ``inout`` arguments."""

    def _single_source_function(self, name, count):
        """The one function that ``name`` can mean, or ``None`` for templates and overload sets."""
        found = {}
        for function in getattr(self, "source_functions", {}).get(name, []):
            if getattr(function, "template_parameters", None):
                return None
            found[tuple(str(param.vtype) for param in function.params)] = function
        if len(found) != 1:
            return None
        function = next(iter(found.values()))
        if len(function.params) != count or getattr(function, "array_sizes", None):
            return None
        return function

    @staticmethod
    def _parameter_direction(param):
        qualifiers = {str(item).lower() for item in param.qualifiers or []}
        if "inout" in qualifiers or {"in", "out"} <= qualifiers:
            return "inout"
        return "out" if "out" in qualifiers else ""

    def _converted_out_type(self, param, arg):
        """The CrossGL type of ``arg`` when it differs from ``param``'s and both hold as many numbers."""
        if getattr(param, "array_sizes", None) or self.matrix_operand_is_array(arg):
            return None
        try:
            actual = self.expression_value_raw_type(arg)
        except ValueError:
            return None
        if not actual:
            return None
        width = self.raw_type_component_width(actual)
        if width is None or width != self.raw_type_component_width(param.vtype):
            return None
        mapped = self.map_type(self.resolve_type_alias(actual))
        return None if mapped == self.map_type(param.vtype) else mapped

    def converted_out_argument_callee(self, name, args):
        """The helper that a call of ``name`` with ``args`` goes through, or ``None`` when no type differs."""
        function = self._single_source_function(name, len(args))
        if function is None:
            return None
        converted = {
            index: actual
            for index, (param, arg) in enumerate(zip(function.params, args))
            if self._parameter_direction(param)
            and (actual := self._converted_out_type(param, arg)) is not None
        }
        if not converted:
            return None
        helpers = self.__dict__.setdefault("converted_out_helpers", {})
        key = (name, tuple(sorted(converted.items())))
        if key not in helpers:
            helper = f"{self.render_function_identifier(name)}_converted"
            taken = self.source_function_names | {
                text for text, _code in helpers.values()
            }
            while helper in taken or helper in self.integer_helper_reserved_names:
                helper += "_"
            helpers[key] = (
                helper,
                self._converted_out_helper(helper, function, converted),
            )
        return helpers[key][0]

    def _converted_out_helper(self, helper, function, converted):
        parameters, before, values, after = [], [], [], []
        for index, param in enumerate(function.params):
            own_type = self.map_type(param.vtype)
            direction = self._parameter_direction(param)
            suffix = self.format_array_suffixes(param)
            prefix = f"{direction} " if direction else ""
            if index not in converted:
                parameters.append(f"{prefix}{own_type} p{index}{suffix}")
                values.append(f"p{index}")
                continue
            parameters.append(f"{prefix}{converted[index]} p{index}")
            start = f" = {own_type}(p{index})" if direction == "inout" else ""
            before.append(f"{own_type} v{index}{start};")
            values.append(f"v{index}")
            after.append(f"p{index} = {converted[index]}(v{index});")
        result = self.map_type(function.return_type)
        call = f"{self.render_function_identifier(function.name)}({', '.join(values)});"
        if result != "void":
            call = f"{result} result = {call}"
            after.append("return result;")
        body = "".join(f"        {line}\n" for line in [*before, call, *after])
        return f"    {result} {helper}({', '.join(parameters)}) {{\n{body}    }}\n\n"

    def generate_converted_out_helpers(self):
        helpers = self.__dict__.pop("converted_out_helpers", None) or {}
        return "".join(code for _name, code in helpers.values())
