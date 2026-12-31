"""CrossGL spelling of HLSL's implicit conversions of vectors, subscripts and boolean operands.

HLSL converts a vector to a narrower vector or to a scalar implicitly by keeping its leading components; DXC
accepts it with warning X3206 ("implicit truncation of vector type"). CrossGL, like GLSL (GLSL 4.60 section
4.1.10), has no implicit width-changing conversion, so the importer spells the truncation as a swizzle of the
leading components: on assignment and initialization, in the arguments of a call and in the value that a function
returns.

A subscript of a floating-point type is converted to ``uint``, and the operand of a unary ``+``, ``-`` or ``~`` from
``bool`` to ``int``, as DXC does.
"""

_COMPONENTS = "xyzw"
_COMPARISONS = frozenset({"==", "!=", "<=", ">="})
_PROMOTING_OPERATORS = frozenset({"+", "-", "~"})


def _is_wide_literal(expr):
    return type(expr) is int and abs(expr) > 0x7FFFFFFF


class HLSLImplicitVectorTruncationMixin:
    """Implicit vector truncation members of ``HLSLToCrossGLConverter``."""

    def implicitly_truncated_value(self, value, rendered, target_width):
        """``rendered`` narrowed to ``target_width`` components when ``value`` is a wider vector."""
        if not target_width or not isinstance(rendered, str):
            return rendered
        if self.matrix_expression_shape(value) is not None:
            return rendered
        width = self.hlsl_component_width(value)
        if width is None or width <= 1 or width <= target_width:
            return rendered
        return self.swizzle_rendered_expression(rendered, _COMPONENTS[:target_width])

    def assignment_target_width(self, target):
        """Component count of a scalar or vector assignment target, otherwise ``None``."""
        if self.matrix_expression_shape(target) is not None:
            return None
        return self.hlsl_component_width(target)

    def truncated_assignment_value(self, node, rendered):
        """The right-hand side of ``node`` narrowed to its target's width."""
        return self.implicitly_truncated_value(
            node.right, rendered, self.assignment_target_width(node.left)
        )

    def truncated_initializer_value(self, declaration, rendered):
        """A local initializer narrowed to its declared scalar or vector type."""
        if getattr(declaration, "array_size", None) or getattr(
            declaration, "array_sizes", None
        ):
            return rendered
        width = self.raw_type_component_width(getattr(declaration, "vtype", None))
        return self.implicitly_truncated_value(declaration.value, rendered, width)

    def _is_float(self, expr):
        return self.hlsl_scalar_family(expr) == "float"

    def truncated_call_arguments(self, name, args, rendered):
        """The arguments of a call to a source function, narrowed to the types of its parameters."""
        chosen = self.converting_overload_types(name, args)
        if chosen is not None:
            return [
                self.converted_to_parameter(arg, text, param_type)
                for arg, text, param_type in zip(args, rendered, chosen)
            ]
        return self.truncated_to_types(
            args, rendered, self.source_parameter_types(name, args)
        )

    def truncated_to_types(self, args, rendered, types):
        """``rendered`` with each of ``args`` cut to the width of its parameter's type."""
        return [
            (
                text
                if self.matrix_operand_is_array(arg)
                else self.implicitly_truncated_value(
                    arg, text, self.raw_type_component_width(param_type)
                )
            )
            for arg, text, param_type in zip(args, rendered, types)
        ]

    def converting_overload_types(self, name, args):
        """The parameter types of the overload that ``name(args)`` means only after conversions, otherwise ``None``.

        HLSL prefers the overload that keeps the widths of all arguments: ``f(int2)`` calls ``f(float2)`` rather than
        ``f(float)``. Targets that have other rules, or none, need the converted arguments.
        """
        functions = self.source_functions.get(name, [])
        signatures = {
            tuple(param.vtype for param in function.params): function
            for function in functions
            if len(function.params) == len(args)
            and not getattr(function, "template_parameters", None)
        }
        if len(signatures) < 2:
            return None
        widths = [self.hlsl_component_width(arg) for arg in args]
        if None in widths:
            return None
        matches = []
        for types, function in signatures.items():
            if [self.raw_type_component_width(item) for item in types] != widths:
                continue
            if any(getattr(param, "array_sizes", None) for param in function.params):
                continue
            outputs = [
                (param, arg)
                for param, arg in zip(function.params, args)
                if self._parameter_direction(param)
            ]
            if not outputs:
                matches.append(types)
            elif all(
                self._converted_out_type(param, arg) is None for param, arg in outputs
            ):
                # Casting a matching lvalue can select a value overload
                # and lose the store through an out or inout parameter.
                return None
        return matches[0] if len(matches) == 1 else None

    def converted_to_parameter(self, arg, rendered, param_type):
        """``rendered`` with the scalar type of a parameter that is as wide as ``arg``."""
        family = self.hlsl_scalar_family(arg)
        element = self.vector_element_raw_type(param_type) or param_type
        if family in {None, "literal"} or family == self._type_family(element):
            return rendered
        return f"{self.map_type(param_type)}({rendered})"

    def matched_operands(self, expr, left, right):
        """The rendered operands of a binary ``expr``, both as wide as the shorter vector.

        An integer literal that needs 64 bits is written as a floating-point one beside a ``float``.
        """
        if str(expr.op).endswith("=") and str(expr.op) not in _COMPARISONS:
            return left, right
        if _is_wide_literal(expr.left) and self._is_float(expr.right):
            left = f"{expr.left}.0"
        elif _is_wide_literal(expr.right) and self._is_float(expr.left):
            right = f"{expr.right}.0"
        widths = [self.hlsl_component_width(side) for side in (expr.left, expr.right)]
        if None in widths or min(widths) < 2 or widths[0] == widths[1]:
            return left, right
        width = min(widths)
        return (
            self.implicitly_truncated_value(expr.left, left, width),
            self.implicitly_truncated_value(expr.right, right, width),
        )

    def global_initializer_text(self, node):
        """The initializer of a module-scope variable: a scalar fills the vector it initializes."""
        rendered = self.generate_expression(node.value, expected_type=node.vtype)
        rendered = self.truncated_initializer_value(node, rendered)
        if getattr(node, "array_size", None) or getattr(node, "array_sizes", None):
            return rendered
        width = self.raw_type_component_width(node.vtype) or 1
        filled = f"{self.map_type(node.vtype)}("
        if width == 1 or self.hlsl_component_width(node.value) != 1:
            return rendered
        return rendered if rendered.startswith(filled) else f"{filled}{rendered})"

    def truncated_return_value(self, value, rendered):
        """``rendered`` narrowed to the return type of the current function."""
        width = self.raw_type_component_width(self.current_function_return_type)
        return self.implicitly_truncated_value(value, rendered, width)

    def subscript_text(self, index, is_main=False):
        """The rendered ``index`` of a subscript, converted to ``uint`` when it is a floating-point number."""
        rendered = self.generate_expression(index, is_main)
        if self.hlsl_scalar_family(index) != "float":
            return rendered
        width = self.hlsl_component_width(index) or 1
        return f"{self.map_type('uint' if width == 1 else f'uint{width}')}({rendered})"

    def promoted_unary_operand(self, expr, rendered):
        """The operand of a unary ``+``, ``-`` or ``~``, converted to ``int`` when it is boolean."""
        if str(expr.op) not in _PROMOTING_OPERATORS:
            return rendered
        if self.matrix_expression_shape(expr.operand) is not None:
            return rendered
        if self.hlsl_scalar_family(expr.operand) != "bool":
            return rendered
        width = self.hlsl_component_width(expr.operand) or 1
        return f"{self.map_type('int' if width == 1 else f'int{width}')}({rendered})"
