"""Opt-in Metal binary32 truth conversions, independently selected by source syntax."""

from collections.abc import Mapping

from .crossgl_codegen.source_overloads import names_template_parameter

_FORMS = {
    "constructor",
    "cast",
    "static_cast",
    "vector_constructor",
    "vector_components",
    "vector_cast",
    "vector_static_cast",
    "initializer",
    "assignment",
    "return",
    "argument",
    "condition",
    "conditional",
    "negation",
    "logical",
}


class MetalBooleanConversionProfileError(ValueError):
    """An explicit truth conversion contract could not be applied."""

    project_diagnostic_code = (
        "project.translate.metal-boolean-conversion-profile-unsupported"
    )
    missing_capabilities = ("metal.boolean-conversion-profile-lowering",)

    def __init__(self, reason, source_location=None):
        self.reason = reason
        self.source_location = source_location
        super().__init__(
            f"Cannot apply Metal binary32_boolean_conversion_profile: {reason}"
        )


def boolean_conversion_profile(profile):
    """Unspecified spellings retain the default conversion."""
    if not isinstance(profile, Mapping) or not profile:
        raise MetalBooleanConversionProfileError(
            "expected a nonempty table of conversion forms"
        )
    for form, policy in profile.items():
        if form not in _FORMS:
            raise MetalBooleanConversionProfileError(
                f"unknown conversion form {form!r}"
            )
        if policy not in ("preserve-subnormals", "flush-subnormals"):
            raise MetalBooleanConversionProfileError(
                f"{form} must select 'preserve-subnormals' or 'flush-subnormals'"
            )
    return dict(profile)


class MetalBooleanConversionMixin:
    def boolean_target_width(self, target):
        target = self.metal_source_overload_value_type(target)
        if target == "bool":
            return 1
        vector = self.metal_vector_component_parts(target)
        if vector and vector[0] == "bool":
            return vector[1] or -1
        return None

    def profiled_boolean_value(
        self, expr, form, is_main, *, target="bool", rendered=None, component=False
    ):
        """Classify only a resolved binary32 operand. The word mask discards its
        sign and, for flush, its fraction. NaNs and infinities always test true.
        """
        profile = self.binary32_boolean_conversion_profile.get(form)
        if not profile:
            return None
        width = self.boolean_target_width(target)
        if width is None:
            return None
        source = self.metal_source_overload_value_type(self.expression_metal_type(expr))
        location = getattr(expr, "source_location", None)
        if not source or names_template_parameter(source, self.current_function):
            raise MetalBooleanConversionProfileError(
                f"{form} requires a resolved operand type", location
            )
        vector = self.metal_vector_component_parts(source)
        element, lanes = vector[:2] if vector else (source, 1)
        if element != "float":
            return None
        if (
            width not in (1, 2, 3, 4)
            or lanes not in (1, 2, 3, 4)
            or (lanes != width and not component)
            or lanes > width
            or self.current_function is None
        ):
            raise MetalBooleanConversionProfileError(
                f"{form} of {source} to {target} requires compatible one- to four-lane values in a function",
                location,
            )
        if rendered is None:
            rendered = self.generate_expression(expr, is_main)
        mask = "0x7f800000u" if profile == "flush-subnormals" else "0x7fffffffu"
        if lanes > 1:
            mask = f"uvec{lanes}({mask})"
        masked = f"asuint({rendered}) & {mask}"
        if component and lanes == width:
            return masked
        result = "bool" if lanes == 1 else f"bvec{lanes}"
        return f"{result}({masked})"

    def profiled_boolean_constructor(
        self, target, arguments, is_main, form="constructor"
    ):
        if not self.binary32_boolean_conversion_profile:
            return None
        width = self.boolean_target_width(target)
        if width is None:
            return None
        if width != 1:
            form = "vector_components" if len(arguments) > 1 else f"vector_{form}"
        if form not in self.binary32_boolean_conversion_profile:
            return None
        values = [
            self.profiled_boolean_value(
                argument, form, is_main, target=target, component=width != 1
            )
            for argument in arguments
        ]
        if not any(values):
            return None
        if width == 1 and len(values) == 1:
            return values[0]
        # A single scalar may splat across a vector. Otherwise every
        # component must be consumed exactly once, including mixed types.
        lanes = 0
        for argument in arguments:
            vector = self.metal_vector_component_parts(
                self.expression_metal_type(argument)
            )
            lanes += (vector[1] or 0) if vector else 1
        if lanes != width and not (len(arguments) == 1 and lanes == 1):
            raise MetalBooleanConversionProfileError(
                f"{form} requires compatible component counts for {target}",
                getattr(arguments[0], "source_location", None),
            )
        parts = [
            value or self.generate_expression(argument, is_main)
            for value, argument in zip(values, arguments)
        ]
        return f"{self.map_type(target)}({', '.join(parts)})"
