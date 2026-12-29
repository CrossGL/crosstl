"""Utilities for lowering vector arithmetic expressions during code generation."""

import re

from ..ast import (
    ArrayAccessNode,
    AssignmentNode,
    BinaryOpNode,
    FunctionCallNode,
    IdentifierNode,
    LiteralNode,
    MemberAccessNode,
    PrimitiveType,
    TernaryOpNode,
    UnaryOpNode,
    VariableNode,
)
from .c_family_operands import prefix_unary_operand
from .c_wide_integer_vectors import (
    WIDE_INTEGER_COMPONENT_C_TYPES,
    is_integer_vector_component,
    wide_integer_vector_details,
    wide_integer_vector_prefix,
)
from .cuda_hip_output_copies import composed_swizzle
from .cuda_subscripts import visit_as_reference

# C scalar types the CUDA and HIP generators write, keyed by the type names
# their own mappings produce. ``min`` and ``max`` pick their intrinsic from
# this, because ``fminf``/``fmaxf`` would round integer operands through
# ``float``. Both compilers have ``min`` and ``max`` for ``int``,
# ``unsigned int``, ``long long`` and ``unsigned long long`` only, so the
# other integer spellings are widened to the one they promote to.
MIN_MAX_SCALAR_TYPES = {
    "bool": "bool",
    "float": "float",
    "f32": "float",
    "half": "float",
    "f16": "float",
    "bfloat16": "float",
    "double": "double",
    "f64": "double",
    "char": "char",
    "signed char": "char",
    "int8_t": "char",
    "unsigned char": "unsigned char",
    "uchar": "unsigned char",
    "uint8_t": "unsigned char",
    "short": "short",
    "short int": "short",
    "int16_t": "short",
    "unsigned short": "unsigned short",
    "unsigned short int": "unsigned short",
    "ushort": "unsigned short",
    "uint16_t": "unsigned short",
    "int": "int",
    "int32_t": "int",
    "unsigned int": "unsigned int",
    "uint": "unsigned int",
    "uint32_t": "unsigned int",
    "long": "long long",
    "long int": "long long",
    "unsigned long": "unsigned long long",
    "ulong": "unsigned long long",
    "long long": "long long",
    "long long int": "long long",
    "int64_t": "long long",
    "unsigned long long": "unsigned long long",
    "unsigned long long int": "unsigned long long",
    "uint64_t": "unsigned long long",
    "ptrdiff_t": "long long",
    "size_t": "unsigned long long",
}

# Spellings that are the same C type as the entry they point at, so a min/max
# operand written this way needs no cast. ``int64_t`` and ``uint64_t`` are not
# here: they are ``long`` on LP64 Linux, and ``long`` next to ``long long``
# makes the CUDA and HIP overloads ambiguous.
MIN_MAX_SCALAR_ALIASES = {
    "int32_t": "int",
    "uint": "unsigned int",
    "uint32_t": "unsigned int",
}

# Integer rank and signedness of the types above, as C++ orders them.
MIN_MAX_INTEGER_SCALAR_RANKS = {
    "char": 1,
    "unsigned char": 1,
    "short": 2,
    "unsigned short": 2,
    "int": 3,
    "unsigned int": 3,
    "long long": 4,
    "unsigned long long": 4,
}

MIN_MAX_INTEGER_SCALAR_TYPES = {
    1: ("char", "unsigned char"),
    2: ("short", "unsigned short"),
    3: ("int", "unsigned int"),
    4: ("long long", "unsigned long long"),
}

FLOAT_SCALARS = {"float", "double", "half"}
INTEGER_SCALARS = {"int", "uint", "unsigned int"}
NUMERIC_SCALARS = FLOAT_SCALARS | INTEGER_SCALARS
# GLSL geometric built-ins that neither CUDA nor HIP declares, with their arity.
REFLECTION_BUILTIN_ARITIES = {"reflect": 2, "refract": 3, "faceforward": 3}
# Component-wise on vectors (GLSL 4.60 section 8.3); CUDA and HIP declare them for scalars only.
FLOAT_CLASSIFICATION_FUNCTIONS = frozenset({"isnan", "isinf"})


# ``const float&``, as Metal's ``constant float& scale`` is written, has the type of the object it names.
_REFERENCE = re.compile(r"\s*(?:const\s+)?([\w:]+)\s*&\s*")


def _may_have_side_effects(expression):
    walk = getattr(expression, "walk", None)
    if walk is None:
        return False
    for node in walk():
        if isinstance(node, (AssignmentNode, FunctionCallNode)):
            return True
        if isinstance(node, UnaryOpNode) and node.operator in {"++", "--"}:
            return True
    return False


# The names and numbers whose text may stand several times in an expression.
_REPEATABLE = re.compile(r"-?[\w.]+")
_BITWISE_NAMES = {"&": "and", "|": "or", "^": "xor", "<<": "shl", ">>": "shr"}


# Functions of C's library that give the common type of their arguments.
_LIBRARY_MATH = frozenset("""
    acosh asinh atanh cbrt copysign erf erfc erfcinv erfinv expm1 fdim fmax fmin fmod hypot lgamma log10 log1p logb
    nextafter rcbrt powi remainder rint tgamma
    """.split())


class VectorArithmeticMixin:
    """Helpers for inferring and lowering vector arithmetic expressions."""

    def collect_function_return_types(self, ast_node):
        """Collect function return types from global and stage-local functions."""
        function_return_types = {}

        for func in getattr(ast_node, "functions", []):
            function_return_types[func.name] = getattr(func, "return_type", None)

        for stage in getattr(ast_node, "stages", {}).values():
            entry_point = getattr(stage, "entry_point", None)
            if entry_point is not None:
                function_return_types[entry_point.name] = getattr(
                    entry_point, "return_type", None
                )
            for func in getattr(stage, "local_functions", []):
                function_return_types[func.name] = getattr(func, "return_type", None)

        return function_return_types

    def is_user_defined_function(self, func_name):
        """Return whether a call target names a CrossGL-defined function."""
        return isinstance(func_name, str) and func_name in getattr(
            self,
            "function_return_types",
            {},
        )

    def resource_call_result_type(self, func_name, raw_args):
        """Infer the result type of resource-related intrinsic calls."""
        if not isinstance(func_name, str):
            return None

        resource_type = None
        if raw_args:
            resource_type = self.resource_base_type(
                self.get_expression_type(raw_args[0])
            )

        if func_name in {"textureSize", "imageSize"} and resource_type:
            spec = self.dimension_query_spec(resource_type)
            if spec is None:
                return None
            return self.query_return_type(spec["dimensions"])

        if func_name in {"textureSamples", "imageSamples", "textureQueryLevels"}:
            return "int"

        if func_name == "textureQueryLod":
            return "float2"

        if func_name in {
            "textureGather",
            "textureGatherOffset",
            "textureGatherOffsets",
            "textureGatherCompare",
            "textureGatherCompareOffset",
        }:
            return "float4"

        if func_name in {
            "textureCompare",
            "textureCompareLod",
            "textureCompareGrad",
            "textureCompareOffset",
            "textureCompareLodOffset",
            "textureCompareGradOffset",
        }:
            return "float"

        if func_name in {"texture", "textureLod", "textureGrad", "texelFetch"}:
            if self.is_shadow_resource_type(resource_type):
                return "float"
            return "float4"

        if func_name == "imageLoad" and resource_type:
            return self.image_value_type(resource_type)

        return None

    def operand_result_type(self, node):
        """The type of the value of ``node`` in an operation, where a reference stands for the object it names."""
        declared = self.expression_result_type(node)
        referenced = (
            _REFERENCE.fullmatch(declared) if isinstance(declared, str) else None
        )
        return referenced[1] if referenced else declared

    def expression_result_type(self, node):
        """Infer the best-effort result type for an expression node."""
        if node is None:
            return None
        if isinstance(node, (IdentifierNode, VariableNode)):
            return self.get_expression_type(node)
        if isinstance(node, ArrayAccessNode):
            array_expr = getattr(node, "array_expr", getattr(node, "array", None))
            array_type = self.expression_result_type(array_expr)
            element_type = self.array_access_element_type(array_type)
            if element_type is not None:
                return element_type
            return self.get_expression_type(node)
        if isinstance(node, LiteralNode):
            literal_type = getattr(getattr(node, "literal_type", None), "name", None)
            if literal_type:
                return literal_type
            if isinstance(node.value, bool):
                return "bool"
            if isinstance(node.value, float):
                return "float"
            if isinstance(node.value, int):
                return "int"
            return None
        if isinstance(node, FunctionCallNode):
            func_expr = getattr(node, "function", getattr(node, "name", None))
            func_name = getattr(func_expr, "name", func_expr)
            if isinstance(func_name, str) and self.vector_type_info(func_name):
                return func_name
            struct = self.structs_by_name.get(func_name)
            if struct is not None and not getattr(struct, "generic_params", None):
                return func_name
            resource_result_type = self.resource_call_result_type(
                func_name, getattr(node, "arguments", getattr(node, "args", []))
            )
            if resource_result_type is not None:
                return resource_result_type
            raw_args = getattr(node, "arguments", getattr(node, "args", []))
            if func_name == "normalize" and raw_args:
                arg_type = self.expression_result_type(raw_args[0])
                vector_info = self.vector_type_info(arg_type)
                if vector_info is not None and is_integer_vector_component(
                    vector_info["component_type"]
                ):
                    return self.vector_type_for_components(
                        "float", len(vector_info["components"])
                    )
                if self.is_integer_scalar_type(arg_type):
                    return "float"
                return arg_type
            if func_name == "cross" and raw_args:
                return self.expression_result_type(raw_args[0])
            if func_name in {"dot", "distance", "length"} and raw_args:
                vector_info = self.geometric_vector_type_info(
                    self.expression_result_type(raw_args[0])
                )
                if vector_info is not None:
                    if func_name in {"distance", "length"}:
                        return self.geometric_vector_scalar_return_type(
                            vector_info["component_type"]
                        )
                    return vector_info["component_type"]
                if func_name == "length":
                    arg_type = self.expression_result_type(raw_args[0])
                    if self.is_integer_scalar_type(arg_type):
                        return "float"
                    return arg_type
                if func_name == "distance":
                    operand_types = self.scalar_distance_operand_types(raw_args)
                    if operand_types is not None:
                        return self.scalar_distance_result_type(operand_types)
            if (
                func_name in {
                    "abs",
                    "sign",
                    "fract",
                    "frac",
                    "floor",
                    "ceil",
                    "round",
                    "roundEven",
                    "trunc",
                    "saturate",
                }
                and raw_args
            ):
                return self.expression_result_type(raw_args[0])
            if func_name in {"mod", "min", "max", "atan2", "pow"} and raw_args:
                return self.expression_result_type(raw_args[0]) or (
                    self.expression_result_type(raw_args[1])
                    if len(raw_args) > 1
                    else None
                )
            if func_name == "clamp" and raw_args:
                return self.expression_result_type(raw_args[0])
            if func_name == "mix" and raw_args:
                return self.expression_result_type(raw_args[0]) or (
                    self.expression_result_type(raw_args[1])
                    if len(raw_args) > 1
                    else None
                )
            classified = self.float_classification_vector_info(func_name, raw_args)
            if classified is not None:
                return self.vector_type_for_components(
                    "bool", len(classified["components"])
                )
            if func_name in self.scalar_float_math_functions() and raw_args:
                return self.expression_result_type(raw_args[0])
            if isinstance(func_name, str):
                declared = self.function_return_types.get(func_name)
                if declared is None and func_name in _LIBRARY_MATH and raw_args:
                    return self.common_float_result_type(raw_args)
                return declared or self.scalar_cast_result_type(node)
            return None
        if isinstance(node, BinaryOpNode):
            left_type = self.operand_result_type(node.left)
            right_type = self.operand_result_type(node.right)
            left_info = self.vector_type_info(left_type)
            right_info = self.vector_type_info(right_type)
            operator = getattr(node, "operator", getattr(node, "op", "+"))
            if operator in {"<", "<=", ">", ">=", "==", "!="}:
                vector_info = left_info or right_info
                if vector_info is not None:
                    return self.vector_type_for_components(
                        "bool",
                        len(vector_info["components"]),
                    )
                return "bool"
            if left_info:
                return left_type
            if right_info:
                return right_type
            return left_type or right_type
        if isinstance(node, UnaryOpNode):
            return self.expression_result_type(node.operand)
        if isinstance(node, TernaryOpNode):
            return self.expression_result_type(
                node.true_expr
            ) or self.expression_result_type(node.false_expr)
        if isinstance(node, MemberAccessNode):
            object_expr = getattr(node, "object_expr", getattr(node, "object", None))
            object_type = self.expression_result_type(object_expr)
            object_type_name = (
                self.convert_type_node_to_string(object_type)
                if object_type is not None and not isinstance(object_type, str)
                else object_type
            )
            member = getattr(node, "member", "")
            struct_members = self.struct_member_types.get(object_type_name, {})
            if member in struct_members:
                return struct_members[member]
            vector_info = self.vector_type_info(object_type)
            if not vector_info:
                native_component_type = self.native_vector_component_type(object_type)
                if native_component_type is not None and (
                    len(member) == 1 and member in "xyzwrgba"
                ):
                    return native_component_type
                return None
            if len(member) == 1:
                return vector_info["component_type"]
            if all(component in "xyzwrgba" for component in member):
                return self.swizzle_vector_type(vector_info, len(member))
        return None

    def array_access_element_type(self, type_name):
        """Return the element type yielded by one indexing operation."""
        if type_name is None:
            return None

        vector_info = self.vector_type_info(type_name)
        if vector_info is not None:
            return vector_info["component_type"]

        if not isinstance(type_name, str):
            if type_name.__class__.__name__ == "ArrayType":
                return getattr(type_name, "element_type", None)
            type_name = self.convert_type_node_to_string(type_name)

        if "[" not in type_name or "]" not in type_name:
            return None

        open_bracket = type_name.find("[")
        close_bracket = type_name.find("]", open_bracket)
        if close_bracket == -1:
            return None

        base_type = type_name[:open_bracket]
        remaining_suffix = type_name[close_bracket + 1 :]
        if remaining_suffix:
            return f"{base_type}{remaining_suffix}"
        return base_type

    def native_vector_component_type(self, type_name):
        """Return the component type of a native vector that ``vector_type_info``
        deliberately leaves undescribed (so its arithmetic stays native), or None."""
        return None

    def vector_type_info(self, type_name):
        """Return constructor and component metadata for a vector type."""
        if type_name is None:
            return None
        if not isinstance(type_name, str):
            type_name = self.convert_type_node_to_string(type_name)
        mapped_type = self.map_vector_arithmetic_type(type_name)
        vector_details = {
            "float2": ("make_float2", "float", ("x", "y")),
            "float3": ("make_float3", "float", ("x", "y", "z")),
            "float4": ("make_float4", "float", ("x", "y", "z", "w")),
            "double2": ("make_double2", "double", ("x", "y")),
            "double3": ("make_double3", "double", ("x", "y", "z")),
            "double4": ("make_double4", "double", ("x", "y", "z", "w")),
            "int2": ("make_int2", "int", ("x", "y")),
            "int3": ("make_int3", "int", ("x", "y", "z")),
            "int4": ("make_int4", "int", ("x", "y", "z", "w")),
            "uint2": ("make_uint2", "uint", ("x", "y")),
            "uint3": ("make_uint3", "uint", ("x", "y", "z")),
            "uint4": ("make_uint4", "uint", ("x", "y", "z", "w")),
            "uchar2": ("make_uchar2", "bool", ("x", "y")),
            "uchar3": ("make_uchar3", "bool", ("x", "y", "z")),
            "uchar4": ("make_uchar4", "bool", ("x", "y", "z", "w")),
        }
        vector_details.update(wide_integer_vector_details())
        details = vector_details.get(mapped_type)
        if details is None:
            return None
        constructor, component_type, components = details
        return {
            "type": mapped_type,
            "constructor": constructor,
            "component_type": component_type,
            "components": components,
        }

    def math_vector_type_info(self, type_name):
        """Return vector type info for scalar math built-ins, including native half2."""
        vector_info = self.vector_type_info(type_name)
        if vector_info is not None:
            return vector_info
        if self.native_vector_component_type(type_name) == "half":
            return {
                "type": "half2",
                "constructor": "__floats2half2_rn",
                "component_type": "half",
                "components": ("x", "y"),
                "narrow_lanes": False,
            }
        return None

    def geometric_vector_type_info(self, type_name):
        """Return vector type info for ``length``, ``normalize``, ``distance`` and ``dot``, including native half2.

        The native ``half2`` (``__half2``) gets ``lane_floats``: the functions that read its lanes as ``float``.
        Its members cannot be read directly on every toolkit: ``cuda_fp16.h`` declares ``x`` and ``y`` as
        ``__half``, but HIP's ``amd_hip_fp16.h`` (ROCm 5.7) declares them as ``unsigned short`` bit patterns, which
        ``__half``'s integral constructor converts as numbers. ``__low2float`` and ``__high2float`` read the lanes
        correctly in both, and ``__floats2half2_rn`` builds the result.
        """
        vector_info = self.vector_type_info(type_name)
        if vector_info is not None:
            return vector_info
        if self.native_vector_component_type(type_name) == "half":
            return {
                "type": "half2",
                "constructor": "__floats2half2_rn",
                "component_type": "half",
                "components": ("x", "y"),
                "lane_floats": ("__low2float", "__high2float"),
            }
        return None

    def geometric_lane_read(self, vector_info, operand, component):
        """Read ``component`` of ``operand`` in the type geometric helpers compute in."""
        lane_floats = vector_info.get("lane_floats")
        if lane_floats is not None:
            return (
                f"{lane_floats[vector_info['components'].index(component)]}({operand})"
            )
        return self.geometric_vector_component_read(
            vector_info["component_type"], f"{operand}.{component}"
        )

    def arithmetic_vector_type_info(self, type_name):
        """Vector info for arithmetic helper generation, including native half2.

        ``vector_type_info`` deliberately leaves native ``half2`` undescribed so
        its arithmetic stays native. Binary ``%`` and ``mod`` cannot stay native
        for half components, so use ``math_vector_type_info`` for that case. Its
        constructor takes floats, while the helpers assemble already-converted
        ``__half`` components, hence the constructor swap.
        """
        info = self.vector_type_info(type_name)
        if info is not None:
            return info
        info = self.math_vector_type_info(type_name)
        if info is not None and info.get("component_type") == "half":
            return {**info, "constructor": "__halves2half2"}
        return None

    def is_repeat_safe_expression(self, expr):
        """Return whether an expression can be safely emitted more than once."""
        if isinstance(expr, (IdentifierNode, VariableNode, LiteralNode)):
            return True
        if isinstance(expr, str):
            return True
        if isinstance(expr, MemberAccessNode):
            object_expr = getattr(expr, "object_expr", getattr(expr, "object", None))
            return self.is_repeat_safe_expression(object_expr)
        if isinstance(expr, ArrayAccessNode):
            array_expr = getattr(expr, "array_expr", getattr(expr, "array", None))
            index_expr = getattr(expr, "index_expr", getattr(expr, "index", None))
            return self.is_repeat_safe_expression(
                array_expr
            ) and self.is_repeat_safe_expression(index_expr)
        return False

    def generate_vector_scalar_splat_call(self, vector_info, raw_args, args):
        """Return a single-evaluation helper call for complex scalar splats."""
        if len(args) != 1:
            return None

        arg_type = self.expression_result_type(
            raw_args[0]
        ) or self.scalar_cast_result_type(raw_args[0])
        if arg_type is None or self.vector_type_info(arg_type):
            return None
        if self.is_repeat_safe_expression(raw_args[0]):
            return None

        helper_name = self.require_vector_splat_helper(vector_info)
        return f"{helper_name}({args[0]})"

    def scalar_cast_result_type(self, expr):
        """Return the target type of a one-argument scalar cast such as ``int(x)``.

        Scalar casts are parsed as calls and have no inferred type, so a vector
        constructor such as ``ivec3(int(x))`` would otherwise not be splatted.
        """
        if not isinstance(expr, FunctionCallNode):
            return None
        raw_args = getattr(expr, "arguments", getattr(expr, "args", [])) or []
        if len(raw_args) != 1:
            return None
        function_expr = getattr(expr, "function", getattr(expr, "name", None))
        type_name = getattr(function_expr, "name", function_expr)
        if not isinstance(type_name, str) or self.is_user_defined_function(type_name):
            return None
        if self.vector_type_info(type_name) is not None:
            return None
        if (
            self.scalar_component_type(type_name) is None
            and self.map_vector_arithmetic_type(type_name) != "half"
        ):
            return None
        return type_name

    def require_vector_splat_helper(self, vector_info):
        """Register a helper that splats one scalar into a CUDA/HIP vector."""
        vector_type = vector_info["type"]
        helper_name = f"cgl_{vector_type}_splat"
        if helper_name in self.helper_functions:
            return helper_name

        scalar_type = self.vector_scalar_parameter_type(vector_info)
        constructor = vector_info["constructor"]
        args = ["value"] * len(vector_info["components"])
        helper = (
            f"__device__ inline {vector_type} {helper_name}({scalar_type} value)\n"
            "{\n"
            f"    return {constructor}({', '.join(args)});\n"
            "}"
        )
        self.helper_functions[helper_name] = helper
        return helper_name

    def generate_vector_constructor_single_eval_call(self, vector_info, raw_args, args):
        """Return a helper call for constructors that flatten complex vector inputs."""
        pieces, helper_needed = self.vector_constructor_helper_pieces(
            vector_info, raw_args, args
        )
        if not helper_needed:
            return None

        helper_name = self.require_vector_constructor_helper(vector_info, pieces)
        return f"{helper_name}({', '.join(piece['arg_expr'] for piece in pieces)})"

    def vector_constructor_helper_pieces(self, vector_info, raw_args, args):
        target_size = len(vector_info["components"])
        pieces = []
        helper_needed = False
        emitted_lanes = 0

        for raw_arg, arg_expr in zip(raw_args, args):
            if emitted_lanes >= target_size:
                break

            swizzle_components = self.member_swizzle_components(raw_arg)
            if swizzle_components is not None:
                object_node = getattr(
                    raw_arg,
                    "object_expr",
                    getattr(raw_arg, "object", None),
                )
                object_info = self.swizzle_result_vector_info(
                    self.expression_result_type(object_node)
                )
                if object_info is not None:
                    components = swizzle_components[: target_size - emitted_lanes]
                    pieces.append(
                        {
                            "kind": "vector",
                            "param_type": object_info["type"],
                            "arg_expr": self.visit(object_node),
                            "components": components,
                        }
                    )
                    helper_needed = helper_needed or not self.is_repeat_safe_expression(
                        object_node
                    )
                    emitted_lanes += len(components)
                    continue

            arg_info = self.swizzle_result_vector_info(
                self.expression_result_type(raw_arg)
            )
            if arg_info is not None:
                components = arg_info["components"][: target_size - emitted_lanes]
                pieces.append(
                    {
                        "kind": "vector",
                        "param_type": arg_info["type"],
                        "arg_expr": arg_expr,
                        "components": components,
                    }
                )
                helper_needed = helper_needed or not self.is_repeat_safe_expression(
                    raw_arg
                )
                emitted_lanes += len(components)
                continue

            pieces.append(
                {
                    "kind": "scalar",
                    "param_type": self.vector_constructor_scalar_parameter_type(
                        self.expression_result_type(raw_arg),
                        vector_info["component_type"],
                    ),
                    "arg_expr": arg_expr,
                    "components": (),
                }
            )
            emitted_lanes += 1

        return pieces, helper_needed

    def vector_constructor_scalar_parameter_type(self, type_name, fallback_type):
        # A 64-bit lane or a 64-bit scalar keeps its width in the helper
        # parameter: the component classes below would narrow it to ``int``.
        wide_scalar = self.wide_integer_scalar_c_type(type_name)
        if wide_scalar is not None:
            return wide_scalar
        if fallback_type in WIDE_INTEGER_COMPONENT_C_TYPES:
            return WIDE_INTEGER_COMPONENT_C_TYPES[fallback_type]
        component_type = self.scalar_component_type(type_name) or fallback_type
        if component_type == "uint":
            return "unsigned int"
        return component_type

    def wide_integer_scalar_c_type(self, type_name):
        """``long long`` or ``unsigned long long`` for a 64-bit integer scalar type, else None."""
        if type_name is None:
            return None
        if not isinstance(type_name, str):
            type_name = self.convert_type_node_to_string(type_name)
        mapped_type = MIN_MAX_SCALAR_TYPES.get(
            self.map_vector_arithmetic_type(type_name)
        )
        if mapped_type in {"long long", "unsigned long long"}:
            return mapped_type
        return None

    def require_vector_constructor_helper(self, vector_info, pieces):
        vector_type = vector_info["type"]
        signature = "_".join(
            self.vector_constructor_piece_signature(piece) for piece in pieces
        )
        helper_name = self.sanitize_helper_name(
            f"cgl_{vector_type}_construct_{signature}"
        )
        if helper_name in self.helper_functions:
            return helper_name

        constructor = vector_info["constructor"]
        params = [
            f"{piece['param_type']} arg{index}" for index, piece in enumerate(pieces)
        ]
        lanes = []
        for index, piece in enumerate(pieces):
            if piece["kind"] == "vector":
                lanes.extend(
                    f"arg{index}.{component}" for component in piece["components"]
                )
            else:
                lanes.append(f"arg{index}")

        helper = (
            f"__device__ inline {vector_type} {helper_name}({', '.join(params)})\n"
            "{\n"
            f"    return {constructor}({', '.join(lanes)});\n"
            "}"
        )
        self.helper_functions[helper_name] = helper
        return helper_name

    def generate_vector_swizzle_single_eval_call(
        self, result_info, source_info, object_node, object_expr, components
    ):
        """Return a helper call for multi-lane swizzles of complex expressions."""
        if self.is_repeat_safe_expression(object_node):
            return None

        pieces = [
            {
                "kind": "vector",
                "param_type": source_info["type"],
                "arg_expr": object_expr,
                "components": components,
            }
        ]
        helper_name = self.require_vector_constructor_helper(result_info, pieces)
        return f"{helper_name}({object_expr})"

    def vector_operation_piece(
        self,
        node,
        arg_expr,
        vector_info,
        component_count,
        fallback_component_type,
    ):
        if vector_info is not None:
            return {
                "kind": "vector",
                "param_type": vector_info["type"],
                "arg_expr": arg_expr,
                "components": vector_info["components"][:component_count],
                "repeat_safe": self.is_repeat_safe_expression(node),
            }

        return {
            "kind": "scalar",
            "param_type": self.vector_constructor_scalar_parameter_type(
                self.expression_result_type(node),
                fallback_component_type,
            ),
            "arg_expr": arg_expr,
            "components": (),
            "repeat_safe": self.is_repeat_safe_expression(node),
        }

    def vector_operation_piece_expr(self, piece, component):
        if piece["kind"] == "vector":
            return f"{piece['arg_expr']}.{component}"
        return piece["arg_expr"]

    def vector_operation_piece_param_expr(self, piece, index, component):
        if piece["kind"] == "vector":
            return f"arg{index}.{component}"
        return f"arg{index}"

    def generate_vector_binary_single_eval_call(
        self,
        result_info,
        operation_name,
        operator,
        pieces,
    ):
        if all(piece["repeat_safe"] for piece in pieces):
            return None

        helper_name = self.require_vector_binary_component_helper(
            result_info,
            operation_name,
            operator,
            pieces,
        )
        return f"{helper_name}({', '.join(piece['arg_expr'] for piece in pieces)})"

    def require_vector_binary_component_helper(
        self,
        result_info,
        operation_name,
        operator,
        pieces,
    ):
        signature = "_".join(
            self.vector_constructor_piece_signature(piece) for piece in pieces
        )
        helper_name = self.sanitize_helper_name(
            f"cgl_{result_info['type']}_{operation_name}_{signature}"
        )
        if helper_name in self.helper_functions:
            return helper_name

        params = [
            f"{piece['param_type']} arg{index}" for index, piece in enumerate(pieces)
        ]
        component_args = []
        for component in result_info["components"]:
            left_value = self.vector_operation_piece_param_expr(pieces[0], 0, component)
            right_value = self.vector_operation_piece_param_expr(
                pieces[1], 1, component
            )
            component_args.append(f"({left_value} {operator} {right_value})")

        helper = (
            f"__device__ inline {result_info['type']} {helper_name}"
            f"({', '.join(params)})\n"
            "{\n"
            f"    return {result_info['constructor']}({', '.join(component_args)});\n"
            "}"
        )
        self.helper_functions[helper_name] = helper
        return helper_name

    def generate_vector_ternary_single_eval_call(self, result_info, pieces):
        if all(piece["repeat_safe"] for piece in pieces):
            return None

        helper_name = self.require_vector_ternary_helper(result_info, pieces)
        return f"{helper_name}({', '.join(piece['arg_expr'] for piece in pieces)})"

    def generate_scalar_clamp_single_eval_call(self, scalar_type, raw_args, args):
        if scalar_type in {"float", "double"}:
            return None
        if all(self.is_repeat_safe_expression(raw_arg) for raw_arg in raw_args):
            return None

        helper_name = self.require_scalar_clamp_helper(scalar_type)
        return f"{helper_name}({', '.join(args)})"

    def require_scalar_clamp_helper(self, scalar_type):
        helper_name = self.sanitize_helper_name(f"cgl_{scalar_type}_clamp")
        if helper_name in self.helper_functions:
            return helper_name

        helper = (
            f"__device__ inline {scalar_type} {helper_name}"
            f"({scalar_type} value, {scalar_type} min_value, "
            f"{scalar_type} max_value)\n"
            "{\n"
            "    return "
            f"{self.format_clamp_component(scalar_type, 'value', 'min_value', 'max_value')};\n"
            "}"
        )
        self.helper_functions[helper_name] = helper
        return helper_name

    def generate_scalar_mix_single_eval_call(self, raw_args, args):
        if all(self.is_repeat_safe_expression(raw_arg) for raw_arg in raw_args):
            return None

        scalar_type = self.scalar_mix_type(raw_args)
        if scalar_type is None:
            return None

        helper_name = self.require_scalar_mix_helper(scalar_type)
        return f"{helper_name}({', '.join(args)})"

    def scalar_mix_type(self, raw_args):
        component_types = []
        for raw_arg in raw_args:
            arg_type = self.expression_result_type(raw_arg)
            if self.vector_type_info(arg_type) is not None:
                return None
            component_type = self.scalar_component_type(arg_type)
            if component_type not in {"float", "double", None}:
                return None
            component_types.append(component_type)
        return "double" if "double" in component_types else "float"

    def require_scalar_mix_helper(self, scalar_type):
        helper_name = self.sanitize_helper_name(f"cgl_{scalar_type}_mix")
        if helper_name in self.helper_functions:
            return helper_name

        helper = (
            f"__device__ inline {scalar_type} {helper_name}"
            f"({scalar_type} x, {scalar_type} y, {scalar_type} a)\n"
            "{\n"
            f"    return {self.format_mix_component('x', 'y', 'a')};\n"
            "}"
        )
        self.helper_functions[helper_name] = helper
        return helper_name

    def scalar_boolean_builtin_result_type(self, func_name, raw_args):
        """``bool`` for ``any``/``all`` and for ``isnan``/``isinf`` of a floating scalar, else ``None``.

        A ``mix`` whose selector is one of these calls then selects (lower_bool_scalar_mix_operation) instead of
        blending, as GLSL's ``mix(x, y, bool)`` does.
        """
        if len(raw_args) != 1 or self.is_user_defined_function(func_name):
            return None
        if func_name in {"any", "all"}:
            return "bool"
        if func_name in {"isnan", "isinf"}:
            argument_type = self.expression_result_type(raw_args[0])
            if self.vector_type_info(argument_type) is None and (
                self.scalar_component_type(argument_type) in {"float", "double"}
            ):
                return "bool"
        return None

    def lower_bool_scalar_mix_operation(
        self,
        x_node,
        x_expr,
        y_node,
        y_expr,
        factor_node,
        factor_expr,
    ):
        """Lower mix(x, y, bool) using scalar selection semantics."""
        factor_type = self.expression_result_type(factor_node)
        if self.scalar_component_type(factor_type) != "bool":
            return None

        scalar_type = self.scalar_select_type(x_node, y_node)
        if scalar_type is None:
            return None

        if all(
            self.is_repeat_safe_expression(raw_arg)
            for raw_arg in (x_node, y_node, factor_node)
        ):
            return f"({factor_expr} ? {y_expr} : {x_expr})"

        helper_name = self.require_scalar_select_helper(scalar_type)
        return f"{helper_name}({factor_expr}, {y_expr}, {x_expr})"

    def scalar_select_type(self, true_or_false_node, other_node):
        component_types = []
        mapped_types = []
        for raw_arg in (true_or_false_node, other_node):
            arg_type = self.expression_result_type(raw_arg)
            if self.vector_type_info(arg_type) is not None:
                return None
            component_type = self.scalar_component_type(arg_type)
            if component_type is None:
                return None
            component_types.append(component_type)
            mapped_types.append(self.map_vector_arithmetic_type(arg_type))

        if set(component_types) <= {"float", "double"}:
            return "double" if "double" in component_types else "float"
        if len(set(component_types)) == 1:
            if mapped_types[0] == mapped_types[1]:
                return mapped_types[0]
            return self.map_vector_arithmetic_type(component_types[0])
        return None

    def require_scalar_select_helper(self, scalar_type):
        helper_name = self.sanitize_helper_name(f"cgl_{scalar_type}_select")
        if helper_name in self.helper_functions:
            return helper_name

        helper = (
            f"__device__ inline {scalar_type} {helper_name}"
            f"(bool condition, {scalar_type} true_value, "
            f"{scalar_type} false_value)\n"
            "{\n"
            "    return condition ? true_value : false_value;\n"
            "}"
        )
        self.helper_functions[helper_name] = helper
        return helper_name

    def require_vector_ternary_helper(self, result_info, pieces):
        signature = "_".join(
            self.vector_constructor_piece_signature(piece) for piece in pieces
        )
        helper_name = self.sanitize_helper_name(
            f"cgl_{result_info['type']}_select_{signature}"
        )
        if helper_name in self.helper_functions:
            return helper_name

        params = [
            f"{piece['param_type']} arg{index}" for index, piece in enumerate(pieces)
        ]
        component_args = []
        for component in result_info["components"]:
            condition_value = self.vector_operation_piece_param_expr(
                pieces[0], 0, component
            )
            true_value = self.vector_operation_piece_param_expr(pieces[1], 1, component)
            false_value = self.vector_operation_piece_param_expr(
                pieces[2], 2, component
            )
            component_args.append(f"({condition_value} ? {true_value} : {false_value})")

        helper = (
            f"__device__ inline {result_info['type']} {helper_name}"
            f"({', '.join(params)})\n"
            "{\n"
            f"    return {result_info['constructor']}({', '.join(component_args)});\n"
            "}"
        )
        self.helper_functions[helper_name] = helper
        return helper_name

    def vector_constructor_piece_signature(self, piece):
        if piece["kind"] == "vector":
            return f"{piece['param_type']}_{''.join(piece['components'])}"
        return piece["param_type"]

    def sanitize_helper_name(self, value):
        return "".join(character if character.isalnum() else "_" for character in value)

    def swizzle_vector_type(self, vector_info, component_count):
        """The type of a ``component_count``-component swizzle of a vector ``vector_info`` describes.

        A vector of 8- or 16-bit integers reads its components as ``int`` or ``uint``, but a swizzle of it is a
        vector of the same element (``vec4<i16>``), not an ``int4``.
        """
        element = vector_info.get("vector_element")
        if element is not None and 2 <= component_count <= 4:
            return f"vec{component_count}<{element}>"
        return self.vector_type_for_components(
            vector_info["component_type"], component_count
        )

    def vector_type_for_components(self, component_type, component_count):
        """Return a vector type name for a component type/count pair."""
        if component_count < 2 or component_count > 4:
            return component_type
        prefixes = {
            "float": "vec",
            "double": "dvec",
            "int": "ivec",
            "uint": "uvec",
            "bool": "bvec",
        }
        prefix = prefixes.get(component_type) or wide_integer_vector_prefix(
            component_type
        )
        if prefix is None:
            return None
        return f"{prefix}{component_count}"

    def lower_vector_unary_operation(self, operand_node, operand_expr, operator):
        """Lower vector unary arithmetic into a helper call when required."""
        if operator not in {"-", "~", "!", "not"}:
            return None

        operand_type = self.expression_result_type(operand_node)
        vector_info = self.vector_type_info(operand_type)
        if vector_info is None:
            return None

        helper_name = self.require_vector_unary_helper(
            vector_info, "!" if operator == "not" else operator
        )
        if helper_name is None:
            return None
        return f"{helper_name}({operand_expr})"

    def lower_vector_increment(self, operand_node, operand_expr, operator, is_postfix):
        """Lower ``++`` or ``--`` of a vector to a helper call, or return ``None`` for a type that has the operator."""
        target_node = composed_swizzle(self, operand_node)
        lanes = self.member_swizzle_components(target_node)
        if lanes is not None and len(lanes) > 1:
            return self.lower_swizzle_increment(
                target_node, lanes, operator, is_postfix
            )
        if target_node is not operand_node:
            target = self.visit(target_node)
            return f"{target}{operator}" if is_postfix else f"{operator}{target}"
        vector_info = self.vector_type_info(self.expression_result_type(operand_node))
        if vector_info is None or vector_info["component_type"] == "bool":
            return None
        # A matrix column reads as a copy; as a reference it is a view of the matrix's components.
        target = visit_as_reference(self, operand_node)
        helper_name = self.require_vector_increment_helper(
            vector_info, operator, is_postfix, is_view=target != operand_expr
        )
        return f"{helper_name}({target})"

    def lower_swizzle_increment(self, swizzle_node, lanes, operator, is_postfix):
        """Lower ``v.xy++`` to a helper that steps those components of ``v``: the swizzle itself reads as a copy."""
        object_node = getattr(
            swizzle_node, "object_expr", getattr(swizzle_node, "object", None)
        )
        vector_info = self.swizzle_result_vector_info(
            self.expression_result_type(object_node)
        )
        target = visit_as_reference(self, object_node)
        helper_name = self.require_vector_increment_helper(
            vector_info,
            operator,
            is_postfix,
            is_view=target != self.visit(object_node),
            lanes=lanes,
        )
        return f"{helper_name}({target})"

    def format_vector_compound_assignment(
        self, target_node, target, value_node, value, operator
    ):
        """Keep the lvalue stable when CUDA or HIP needs an explicit read and write."""
        if operator in {"+=", "-=", "*=", "/=", "%="}:
            lower = self.lower_vector_binary_operation
        elif operator in {"&=", "|=", "^=", "<<=", ">>="}:
            lower = self.lower_vector_bitwise_operation
        else:
            return f"{target} {operator} {value}"

        # Select a helper for the stored element. For this lookup *p is
        # equivalent to p[0], even when p is a post-increment expression.
        # Preserve the original spelling when binding the destination.
        if isinstance(target_node, UnaryOpNode) and target_node.op == "*":
            target_node = ArrayAccessNode(
                target_node.operand, LiteralNode(0, PrimitiveType("int"))
            )

        # Native scalar operators already evaluate the destination once.
        # A vector helper needs both a source operand and a destination.
        save = _may_have_side_effects(target_node)
        operand = target
        if save:
            operand = "cgl_destination"
            while operand in target or operand in value:
                operand += "_"
        lowered = lower(target_node, operand, value_node, value, operator[:-1])
        if lowered is not None:
            if save:
                # Keep evaluation in the original branch and return the stored
                # value even when the assignment is part of a larger expression.
                return (
                    f"[&]() {{ auto& {operand} = {target}; "
                    f"return {operand} = {lowered}; }}()"
                )
            return f"{target} = {lowered}"
        if operator == "%=":
            modulo = self.lower_scalar_modulo_operation(
                target_node, target, value_node, value
            )
            if modulo is not None:
                return f"{target} = {modulo}"
        return f"{target} {operator} {value}"

    def lower_vector_binary_operation(
        self,
        left_node,
        left_expr,
        right_node,
        right_expr,
        operator,
    ):
        """Lower vector binary arithmetic into a helper call when required.

        ``%`` is the C, HLSL and CrossGL remainder, truncated toward zero on floating components; the pseudo-operator
        ``mod`` is GLSL's ``mod``, which floors the quotient.
        """
        if operator not in {"+", "-", "*", "/", "%", "mod"}:
            return None
        left_type = self.operand_result_type(left_node)
        right_type = self.operand_result_type(right_node)
        left_info = self.vector_type_info(left_type)
        right_info = self.vector_type_info(right_type)
        # Native half2 is deliberately absent from vector_type_info. Only half2 combined with a scalar needs a vector
        # helper here: cuda_fp16.h has no operator for it, and half2 against half2 is native arithmetic or handled by
        # the dedicated remainder helper.
        left_mapped = self.map_vector_arithmetic_type(left_type) if left_type else None
        right_mapped = (
            self.map_vector_arithmetic_type(right_type) if right_type else None
        )
        if left_mapped == "half2" and (
            right_mapped == "half" or self.scalar_component_type(right_type)
        ):
            left_info = self.arithmetic_vector_type_info(left_type)
        elif right_mapped == "half2" and (
            left_mapped == "half" or self.scalar_component_type(left_type)
        ):
            right_info = self.arithmetic_vector_type_info(right_type)
        if not left_info and not right_info:
            return None
        if left_info and right_info:
            if len(left_info["components"]) != len(right_info["components"]):
                return None
            helper_name = self.require_vector_binary_helper(
                left_info, operator, "vector"
            )
            if helper_name is None:
                return None
            return f"{helper_name}({left_expr}, {right_expr})"
        if left_info and self.vector_binary_scalar_operand(left_info, right_type):
            helper_name = self.require_vector_binary_helper(
                left_info, operator, "scalar_right"
            )
            if helper_name is None:
                return None
            return f"{helper_name}({left_expr}, {right_expr})"
        if right_info and self.vector_binary_scalar_operand(right_info, left_type):
            helper_name = self.require_vector_binary_helper(
                right_info, operator, "scalar_left"
            )
            if helper_name is None:
                return None
            return f"{helper_name}({left_expr}, {right_expr})"
        return None

    def vector_binary_scalar_operand(self, vector_info, scalar_type):
        """Return whether a scalar operand can use the vector-scalar helpers.

        ``half`` is not a general scalar component type, but a half vector
        combined with a ``half`` scalar still needs the helper, because the
        generated ``cgl_halfN`` structures define no arithmetic operators.
        """
        if self.scalar_component_type(scalar_type) is not None:
            return True
        if vector_info.get("component_type") != "half" or scalar_type is None:
            return False
        if not isinstance(scalar_type, str):
            scalar_type = self.convert_type_node_to_string(scalar_type)
        return self.map_vector_arithmetic_type(scalar_type) in {"half", "float16_t"}

    def lower_scalar_modulo_operation(
        self,
        left_node,
        left_expr,
        right_node,
        right_expr,
    ):
        """Lower floating-point scalar modulo to CUDA/HIP math functions."""
        half_type = self.half_remainder_type(left_node, right_node)
        if half_type is not None:
            helper_name = self.require_half_remainder_helper(half_type, glsl_mod=False)
            return f"{helper_name}({left_expr}, {right_expr})"
        left_type = self.operand_result_type(left_node)
        right_type = self.operand_result_type(right_node)
        left_component = self.scalar_component_type(left_type)
        right_component = self.scalar_component_type(right_type)
        if left_component == "double" or right_component == "double":
            return f"fmod({left_expr}, {right_expr})"
        if left_component == "float" or right_component == "float":
            return f"fmodf({left_expr}, {right_expr})"
        return None

    def half_remainder_type(self, left_node, right_node):
        """Return ``half`` or ``half2`` when both operands of a remainder have that type.

        ``__half`` and ``__half2`` define no ``%`` and ``fmodf`` takes ``float``
        operands, so their remainders are computed on the values converted to
        ``float`` and rounded back.
        """
        mapped_types = set()
        for node in (left_node, right_node):
            type_name = self.expression_result_type(node)
            if type_name is None:
                return None
            if not isinstance(type_name, str):
                type_name = self.convert_type_node_to_string(type_name)
            mapped_types.add(self.map_vector_arithmetic_type(type_name))
        if len(mapped_types) == 1 and mapped_types <= {"half", "half2"}:
            return mapped_types.pop()
        return None

    def require_half_remainder_helper(self, half_type, glsl_mod):
        """Helper for the truncated (``%``) or floored (``mod``) remainder of halves."""
        suffix = "glsl_mod" if glsl_mod else "mod"
        helper_name = f"cgl_{half_type}_{suffix}"
        if helper_name in self.helper_functions:
            return helper_name

        def remainder(lhs, rhs):
            if glsl_mod:
                return f"({lhs} - {rhs} * floorf({lhs} / {rhs}))"
            return f"fmodf({lhs}, {rhs})"

        if half_type == "half":
            body = (
                "    float l = __half2float(lhs);\n"
                "    float r = __half2float(rhs);\n"
                f"    return __float2half({remainder('l', 'r')});\n"
            )
        else:
            body = (
                "    float lx = __low2float(lhs);\n"
                "    float ly = __high2float(lhs);\n"
                "    float rx = __low2float(rhs);\n"
                "    float ry = __high2float(rhs);\n"
                "    return __floats2half2_rn("
                f"{remainder('lx', 'rx')}, {remainder('ly', 'ry')});\n"
            )
        self.helper_functions[helper_name] = (
            f"__device__ inline {half_type} {helper_name}"
            f"({half_type} lhs, {half_type} rhs)\n"
            "{\n" + body + "}"
        )
        return helper_name

    def generate_min_max_call(self, func_name, raw_args, args):
        if len(raw_args) != 2 or len(args) != 2:
            return None

        left_type = self.expression_result_type(raw_args[0])
        right_type = self.expression_result_type(raw_args[1])
        left_info = self.vector_type_info(left_type)
        right_info = self.vector_type_info(right_type)
        if not left_info and not right_info:
            return self.generate_scalar_min_max_call(
                func_name,
                left_type,
                right_type,
                args,
            )

        if left_info and right_info:
            if len(left_info["components"]) != len(right_info["components"]):
                return None
            helper_name = self.require_vector_min_max_helper(
                left_info,
                func_name,
                "vector",
            )
        elif left_info:
            helper_name = self.require_vector_min_max_helper(
                left_info,
                func_name,
                "scalar_right",
            )
        else:
            helper_name = self.require_vector_min_max_helper(
                right_info,
                func_name,
                "scalar_left",
            )

        if helper_name is None:
            return None
        return f"{helper_name}({args[0]}, {args[1]})"

    def lower_vector_logical_operation(
        self,
        left_node,
        left_expr,
        right_node,
        right_expr,
        operator,
    ):
        """Lower bool-vector logical operations into constructor expressions."""
        logical_operators = {
            "&&": "&&",
            "and": "&&",
            "||": "||",
            "or": "||",
        }
        if operator not in logical_operators:
            return None

        lowered_operator = logical_operators[operator]
        left_type = self.operand_result_type(left_node)
        right_type = self.operand_result_type(right_node)
        left_info = self.vector_type_info(left_type)
        right_info = self.vector_type_info(right_type)
        if not left_info and not right_info:
            return None

        vector_info = left_info or right_info
        if vector_info["component_type"] != "bool":
            return None

        component_count = len(vector_info["components"])
        left_piece = self.vector_operation_piece(
            left_node, left_expr, left_info, component_count, "bool"
        )
        right_piece = self.vector_operation_piece(
            right_node, right_expr, right_info, component_count, "bool"
        )

        if left_info and right_info:
            if (
                len(left_info["components"]) != len(right_info["components"])
                or right_info["component_type"] != "bool"
            ):
                return None
        elif left_info and self.scalar_component_type(right_type) == "bool":
            pass
        elif right_info and self.scalar_component_type(left_type) == "bool":
            pass
        else:
            return None

        helper_call = self.generate_vector_binary_single_eval_call(
            vector_info,
            f"logical_{'and' if lowered_operator == '&&' else 'or'}",
            lowered_operator,
            (left_piece, right_piece),
        )
        if helper_call is not None:
            return helper_call

        component_args = []
        for component in vector_info["components"]:
            left_value = self.vector_operation_piece_expr(left_piece, component)
            right_value = self.vector_operation_piece_expr(right_piece, component)
            component_args.append(f"({left_value} {lowered_operator} {right_value})")

        return f"{vector_info['constructor']}({', '.join(component_args)})"

    def lower_vector_bitwise_operation(
        self,
        left_node,
        left_expr,
        right_node,
        right_expr,
        operator,
    ):
        """Lower integer-vector bitwise operations into constructor expressions.

        An operand that is more than a name goes to a function, so that it is evaluated once.
        """
        if operator not in {"&", "|", "^", "<<", ">>"}:
            return None

        left_type = self.operand_result_type(left_node)
        right_type = self.operand_result_type(right_node)
        left_info = self.vector_type_info(left_type)
        right_info = self.vector_type_info(right_type)
        if not left_info and not right_info:
            return None

        result_info = self.vector_bitwise_result_info(
            left_type,
            left_info,
            right_type,
            right_info,
            operator,
        )
        if result_info is None:
            return None

        if not all(map(_REPEATABLE.fullmatch, (str(left_expr), str(right_expr)))):
            helper = self.require_vector_bitwise_helper(
                result_info, left_info, right_info, operator
            )
            return f"{helper}({left_expr}, {right_expr})"

        component_args = []
        for component in result_info["components"]:
            left_value = f"{left_expr}.{component}" if left_info else left_expr
            right_value = f"{right_expr}.{component}" if right_info else right_expr
            component_args.append(f"({left_value} {operator} {right_value})")

        return f"{result_info['constructor']}({', '.join(component_args)})"

    def require_vector_bitwise_helper(
        self, result_info, left_info, right_info, operator
    ):
        """The function that applies a bitwise ``operator`` to each component; an operand without an info is a scalar."""
        scalar_type = self.vector_scalar_parameter_type(result_info)
        types = [
            info["type"] if info else scalar_type for info in (left_info, right_info)
        ]
        if left_info and right_info:
            operands = "" if types[0] == types[1] else types[1]
        else:
            operands = "scalar" if left_info else "scalar_left"
        name = "_".join(
            filter(
                None, ("cgl", result_info["type"], _BITWISE_NAMES[operator], operands)
            )
        )
        if name not in self.helper_functions:
            lanes = [
                f"(lhs{f'.{c}' if left_info else ''} {operator} rhs{f'.{c}' if right_info else ''})"
                for c in result_info["components"]
            ]
            self.helper_functions[name] = (
                f"__device__ inline {result_info['type']} {name}({types[0]} lhs, {types[1]} rhs)\n"
                "{\n"
                f"    return {result_info['constructor']}({', '.join(lanes)});\n"
                "}"
            )
        return name

    def vector_bitwise_result_info(
        self,
        left_type,
        left_info,
        right_type,
        right_info,
        operator,
    ):
        left_component = (
            left_info["component_type"]
            if left_info
            else self.scalar_component_type(left_type)
        )
        right_component = (
            right_info["component_type"]
            if right_info
            else self.scalar_component_type(right_type)
        )
        if not is_integer_vector_component(left_component):
            return None
        if right_component is not None and not is_integer_vector_component(
            right_component
        ):
            return None

        if left_info is not None:
            result_info = left_info
        elif right_info is not None and operator in {"&", "|", "^"}:
            result_info = right_info
        else:
            return None

        if not is_integer_vector_component(result_info["component_type"]):
            return None

        if right_info is not None:
            if len(right_info["components"]) != len(result_info["components"]):
                return None
            if operator in {"&", "|", "^"} and (
                right_info["component_type"] != result_info["component_type"]
            ):
                return None

        # C converts a scalar operand of the other signedness, which keeps its bits.
        return result_info

    def lower_vector_ternary_operation(
        self,
        condition_node,
        condition_expr,
        true_node,
        true_expr,
        false_node,
        false_expr,
    ):
        """Lower bool-vector ternary selection into a component-wise constructor."""
        condition_info = self.vector_type_info(
            self.expression_result_type(condition_node)
        )
        if condition_info is None or condition_info["component_type"] != "bool":
            return None

        true_type = self.expression_result_type(true_node)
        false_type = self.expression_result_type(false_node)
        true_info = self.vector_type_info(true_type)
        false_info = self.vector_type_info(false_type)
        result_info = self.vector_ternary_result_info(
            condition_info,
            true_type,
            true_info,
            false_type,
            false_info,
        )
        if result_info is None:
            return None

        component_count = len(condition_info["components"])
        pieces = (
            self.vector_operation_piece(
                condition_node,
                condition_expr,
                condition_info,
                component_count,
                "bool",
            ),
            self.vector_operation_piece(
                true_node,
                true_expr,
                true_info,
                component_count,
                result_info["component_type"],
            ),
            self.vector_operation_piece(
                false_node,
                false_expr,
                false_info,
                component_count,
                result_info["component_type"],
            ),
        )
        helper_call = self.generate_vector_ternary_single_eval_call(result_info, pieces)
        if helper_call is not None:
            return helper_call

        component_args = []
        for component in condition_info["components"]:
            true_value = self.vector_operation_piece_expr(pieces[1], component)
            false_value = self.vector_operation_piece_expr(pieces[2], component)
            condition_value = self.vector_operation_piece_expr(pieces[0], component)
            component_args.append(f"({condition_value} ? {true_value} : {false_value})")

        return f"{result_info['constructor']}({', '.join(component_args)})"

    def lower_bool_vector_mix_operation(
        self,
        x_node,
        x_expr,
        y_node,
        y_expr,
        factor_node,
        factor_expr,
        x_info,
        y_info,
        factor_info,
    ):
        """Lower mix(x, y, bvec) using component-wise boolean selection."""
        if factor_info is None or factor_info["component_type"] != "bool":
            return None
        if x_info is None or y_info is None:
            return None
        if (
            len(x_info["components"]) != len(y_info["components"])
            or len(factor_info["components"]) != len(x_info["components"])
            or x_info["component_type"] != y_info["component_type"]
        ):
            return None

        return self.lower_vector_ternary_operation(
            factor_node,
            factor_expr,
            y_node,
            y_expr,
            x_node,
            x_expr,
        )

    def vector_ternary_result_info(
        self,
        condition_info,
        true_type,
        true_info,
        false_type,
        false_info,
    ):
        component_count = len(condition_info["components"])

        if true_info is not None:
            if len(true_info["components"]) != component_count:
                return None
            result_info = true_info
        elif false_info is not None:
            if len(false_info["components"]) != component_count:
                return None
            result_info = false_info
        else:
            component_type = self.scalar_component_type(true_type)
            false_component_type = self.scalar_component_type(false_type)
            if component_type is None:
                component_type = false_component_type
            elif (
                false_component_type is not None
                and false_component_type != component_type
            ):
                return None
            vector_type = self.vector_type_for_components(
                component_type, component_count
            )
            return self.vector_type_info(vector_type)

        if false_info is not None:
            if (
                len(false_info["components"]) != component_count
                or false_info["component_type"] != result_info["component_type"]
            ):
                return None
        elif self.scalar_component_type(false_type) not in {
            None,
            result_info["component_type"],
        }:
            return None

        if true_info is None and self.scalar_component_type(true_type) not in {
            None,
            result_info["component_type"],
        }:
            return None

        return result_info

    def lower_vector_comparison_operation(
        self,
        left_node,
        left_expr,
        right_node,
        right_expr,
        operator,
    ):
        """Lower vector comparisons into bool-vector constructor expressions."""
        if operator not in {"<", "<=", ">", ">=", "==", "!="}:
            return None

        left_type = self.operand_result_type(left_node)
        right_type = self.operand_result_type(right_node)
        left_info = self.vector_type_info(left_type)
        right_info = self.vector_type_info(right_type)
        if not left_info and not right_info:
            return None

        vector_info = left_info or right_info
        component_count = len(vector_info["components"])
        left_piece = self.vector_operation_piece(
            left_node,
            left_expr,
            left_info,
            component_count,
            vector_info["component_type"],
        )
        right_piece = self.vector_operation_piece(
            right_node,
            right_expr,
            right_info,
            component_count,
            vector_info["component_type"],
        )

        if left_info and right_info:
            if len(left_info["components"]) != len(right_info["components"]):
                return None
        elif left_info and right_type is not None:
            pass
        elif right_info and left_type is not None:
            pass
        else:
            return None

        result_type = self.vector_type_for_components(
            "bool",
            len(vector_info["components"]),
        )
        result_info = self.vector_type_info(result_type)
        if result_info is None:
            return None
        operator_names = {
            "<": "lt",
            "<=": "le",
            ">": "gt",
            ">=": "ge",
            "==": "eq",
            "!=": "ne",
        }
        helper_call = self.generate_vector_binary_single_eval_call(
            result_info,
            f"compare_{operator_names[operator]}",
            operator,
            (left_piece, right_piece),
        )
        if helper_call is not None:
            return helper_call

        component_args = []
        for component in vector_info["components"]:
            left_value = self.vector_operation_piece_expr(left_piece, component)
            right_value = self.vector_operation_piece_expr(right_piece, component)
            component_args.append(f"({left_value} {operator} {right_value})")

        return f"{result_info['constructor']}({', '.join(component_args)})"

    def require_vector_min_max_helper(self, vector_info, func_name, operand_shape):
        component_type = vector_info["component_type"]
        if component_type == "bool":
            return None

        vector_type = vector_info["type"]
        scalar_type = self.vector_scalar_parameter_type(vector_info)
        helper_name = f"cgl_{vector_type}_{func_name}"
        if operand_shape == "scalar_right":
            helper_name += "_scalar"
        elif operand_shape == "scalar_left":
            helper_name = f"cgl_scalar_{func_name}_{vector_type}"

        if helper_name in self.helper_functions:
            return helper_name

        components = vector_info["components"]
        constructor = vector_info["constructor"]
        if operand_shape == "vector":
            params = f"{vector_type} lhs, {vector_type} rhs"
            args = [
                self.format_min_max_component(
                    func_name,
                    component_type,
                    f"lhs.{component}",
                    f"rhs.{component}",
                )
                for component in components
            ]
        elif operand_shape == "scalar_right":
            params = f"{vector_type} lhs, {scalar_type} rhs"
            args = [
                self.format_min_max_component(
                    func_name,
                    component_type,
                    f"lhs.{component}",
                    "rhs",
                )
                for component in components
            ]
        else:
            params = f"{scalar_type} lhs, {vector_type} rhs"
            args = [
                self.format_min_max_component(
                    func_name,
                    component_type,
                    "lhs",
                    f"rhs.{component}",
                )
                for component in components
            ]

        helper = (
            f"__device__ inline {vector_type} {helper_name}({params})\n"
            "{\n"
            f"    return {constructor}({', '.join(args)});\n"
            "}"
        )
        self.helper_functions[helper_name] = helper
        return helper_name

    def format_min_max_component(self, func_name, component_type, left, right):
        if component_type == "float":
            intrinsic = "fminf" if func_name == "min" else "fmaxf"
            return f"{intrinsic}({left}, {right})"
        if component_type == "double":
            intrinsic = "fmin" if func_name == "min" else "fmax"
            return f"{intrinsic}({left}, {right})"

        operator = "<" if func_name == "min" else ">"
        return f"(({left}) {operator} ({right}) ? ({left}) : ({right}))"

    def generate_scalar_min_max_call(self, func_name, left_type, right_type, args):
        """Lower a scalar ``min``/``max`` onto the intrinsic its operands need.

        ``fminf`` and ``fmaxf`` convert their arguments to ``float``, which
        rounds integers above 2^24, so integer operands keep CUDA's and HIP's
        overloaded integer ``min``/``max`` and ``double`` operands use the
        ``fmin``/``fmax`` forms.
        """
        left_spelling = self.min_max_scalar_spelling(left_type)
        right_spelling = self.min_max_scalar_spelling(right_type)
        scalar_types = {
            MIN_MAX_SCALAR_TYPES.get(left_spelling),
            MIN_MAX_SCALAR_TYPES.get(right_spelling),
        }
        if "bool" in scalar_types:
            return None
        if "double" in scalar_types:
            # NVCC's mixed overloads of fmin and fmax are host functions only.
            return self.format_scalar_min_max(
                func_name,
                "double",
                *(
                    arg if spelling == "double" else f"static_cast<double>({arg})"
                    for spelling, arg in zip((left_spelling, right_spelling), args)
                ),
            )
        if "float" in scalar_types:
            return self.format_scalar_min_max(func_name, "float", *args)
        if None in scalar_types:
            return None
        if left_spelling == right_spelling:
            # Two operands of one type match an overload as written.
            return self.format_scalar_min_max(func_name, "integer", *args)

        unified_type = self.unified_integer_scalar_type(
            MIN_MAX_SCALAR_TYPES[left_spelling],
            MIN_MAX_SCALAR_TYPES[right_spelling],
        )
        return self.format_scalar_min_max(
            func_name,
            "integer",
            self.min_max_integer_operand(left_spelling, args[0], unified_type),
            self.min_max_integer_operand(right_spelling, args[1], unified_type),
        )

    def format_scalar_min_max(self, func_name, scalar_class, left, right):
        """Format a scalar ``min``/``max`` call for its operand class."""
        if scalar_class == "integer":
            return f"{func_name}({left}, {right})"
        prefix = "fmin" if func_name == "min" else "fmax"
        suffix = "f" if scalar_class == "float" else ""
        return f"{prefix}{suffix}({left}, {right})"

    def min_max_scalar_spelling(self, type_name):
        """Return the C type name a min/max operand is written with, or None."""
        if type_name is None:
            return None
        if not isinstance(type_name, str):
            type_name = self.convert_type_node_to_string(type_name)
        mapped_type = self.map_vector_arithmetic_type(type_name)
        if not isinstance(mapped_type, str):
            return None
        return " ".join(mapped_type.split())

    def min_max_integer_operand(self, spelling, arg, unified_type):
        """Cast an integer operand to the type both min/max operands promote to."""
        if spelling == unified_type:
            return arg
        if MIN_MAX_SCALAR_ALIASES.get(spelling) == unified_type:
            return arg
        return f"static_cast<{unified_type}>({arg})"

    def unified_integer_scalar_type(self, left_scalar, right_scalar):
        """Return the C integer type two operands promote to, as in C++."""
        if left_scalar == right_scalar:
            return left_scalar
        left_rank = MIN_MAX_INTEGER_SCALAR_RANKS[left_scalar]
        right_rank = MIN_MAX_INTEGER_SCALAR_RANKS[right_scalar]
        signed_type, unsigned_type = MIN_MAX_INTEGER_SCALAR_TYPES[
            max(left_rank, right_rank)
        ]
        if left_rank == right_rank:
            return unsigned_type
        wider_scalar = left_scalar if left_rank > right_rank else right_scalar
        return signed_type if wider_scalar == signed_type else unsigned_type

    def require_vector_binary_helper(self, vector_info, operator, operand_shape):
        """Register and return a helper function for vector binary arithmetic."""
        if vector_info["component_type"] == "bool":
            return None

        operator_names = {
            "+": "add",
            "-": "sub",
            "*": "mul",
            "/": "div",
            "%": "mod",
            "mod": "glsl_mod",
        }
        operation_name = operator_names[operator]
        helper_name = f"cgl_{vector_info['type']}_{operation_name}"
        if operand_shape == "scalar_right":
            helper_name += "_scalar"
        elif operand_shape == "scalar_left":
            helper_name = f"cgl_scalar_{operation_name}_{vector_info['type']}"
        # A precisely evaluated function calls helpers that keep its arithmetic uncontracted (precise_evaluation).
        precise_hook = getattr(self, "precise_vector_helper", None)
        format_component = self.format_vector_binary_component
        prologue = ""
        if precise_hook is not None and precise_hook(vector_info, operator):
            helper_name += "_precise"
            format_component = self.format_precise_vector_component
            prologue = self.precise_helper_prologue()

        if helper_name in self.helper_functions:
            return helper_name

        vector_type = vector_info["type"]
        scalar_type = self.vector_scalar_parameter_type(vector_info)
        components = vector_info["components"]
        constructor = vector_info["constructor"]

        if operand_shape == "vector":
            params = f"{vector_type} lhs, {vector_type} rhs"
            args = [
                format_component(
                    vector_info["component_type"],
                    operator,
                    f"lhs.{component}",
                    f"rhs.{component}",
                )
                for component in components
            ]
        elif operand_shape == "scalar_right":
            params = f"{vector_type} lhs, {scalar_type} rhs"
            args = [
                format_component(
                    vector_info["component_type"],
                    operator,
                    f"lhs.{component}",
                    "rhs",
                )
                for component in components
            ]
        else:
            params = f"{scalar_type} lhs, {vector_type} rhs"
            args = [
                format_component(
                    vector_info["component_type"],
                    operator,
                    "lhs",
                    f"rhs.{component}",
                )
                for component in components
            ]

        helper = (
            f"__device__ inline {vector_type} {helper_name}({params})\n"
            "{\n"
            f"{prologue}"
            f"    return {constructor}({', '.join(args)});\n"
            "}"
        )
        self.helper_functions[helper_name] = helper
        return helper_name

    def format_vector_binary_component(self, component_type, operator, left, right):
        if operator == "%" and component_type in {"float", "double"}:
            func_name = "fmod" if component_type == "double" else "fmodf"
            return f"{func_name}({left}, {right})"
        if operator == "mod" and component_type in {"float", "double"}:
            # GLSL mod floors the quotient; the operands are parameter names.
            floor_name = "floor" if component_type == "double" else "floorf"
            return f"({left} - {right} * {floor_name}({left} / {right}))"
        if operator in {"%", "mod"} and component_type == "half":
            # ``__half`` has no ``%`` operator: take the remainder of the
            # components converted to ``float`` the way float vectors do and
            # round the result back to half.
            remainder = self.format_vector_binary_component(
                "float", operator, f"__half2float({left})", f"__half2float({right})"
            )
            return f"__float2half({remainder})"
        if operator == "mod":
            operator = "%"
        return f"({left} {operator} {right})"

    def generate_mod_call(self, raw_args, args):
        """Lower vector GLSL ``mod`` builtins, which floor the quotient."""
        if len(raw_args) != 2 or len(args) != 2:
            return None
        return self.lower_vector_binary_operation(
            raw_args[0],
            args[0],
            raw_args[1],
            args[1],
            "mod",
        )

    def is_floating_value_type(self, vtype):
        """Whether ``vtype`` is a floating-point scalar or vector."""
        if vtype is None:
            return False
        vector_info = self.vector_type_info(vtype)
        if vector_info is not None:
            return vector_info["component_type"] in {"float", "double", "half"}
        return self.scalar_component_type(vtype) in {"float", "double", "half"}

    def require_vector_unary_helper(self, vector_info, operator):
        """Register and return a helper that applies ``-``, ``~`` or, to a bool vector, ``!`` to each component.

        CUDA's vector types are plain structures without operators.
        """
        component_type = vector_info["component_type"]
        if (component_type == "bool") != (operator == "!") or (
            operator == "~" and component_type in {"float", "double", "half"}
        ):
            return None

        vector_type = vector_info["type"]
        name = {"-": "neg", "~": "complement", "!": "not"}[operator]
        helper_name = f"cgl_{vector_type}_{name}"
        if helper_name in self.helper_functions:
            return helper_name

        components = [
            f"({operator}value.{component})" for component in vector_info["components"]
        ]
        helper = (
            f"__device__ inline {vector_type} {helper_name}({vector_type} value)\n"
            "{\n"
            f"    return {vector_info['constructor']}({', '.join(components)});\n"
            "}"
        )
        self.helper_functions[helper_name] = helper
        return helper_name

    def require_vector_increment_helper(
        self, vector_info, operator, is_postfix, is_view, lanes=None
    ):
        """Register and return a helper that steps a vector in place, as ``++`` and ``--`` do.

        ``lanes`` are the components that a swizzle names; without them it steps and returns the whole vector.
        """
        vector_type = result_type = vector_info["type"]
        value = "value"
        name = ("post" if is_postfix else "pre") + (
            "inc" if operator == "++" else "dec"
        )
        helper_name = f"cgl_{vector_type}_{name}" + ("_column" if is_view else "")
        if lanes is not None:
            helper_name += f"_{''.join(lanes)}"
            result_info = self.swizzle_result_vector_info(
                self.swizzle_vector_type(vector_info, len(lanes))
            )
            result_type = result_info["type"]
            components = ", ".join(f"value.{lane}" for lane in lanes)
            value = f"{result_info['constructor']}({components})"
        if helper_name in self.helper_functions:
            return helper_name

        template, parameter_type = "", f"{vector_type}&"
        if is_view:
            template, parameter_type = "template <typename Column>\n", "Column&&"
        steps = "".join(
            f"    {operator}value.{component};\n"
            for component in lanes or vector_info["components"]
        )
        if is_postfix:
            body = (
                f"    {result_type} previous = {value};\n{steps}    return previous;\n"
            )
        else:
            body = f"{steps}    return {value};\n"
        self.helper_functions[helper_name] = (
            f"{template}__device__ inline {result_type} {helper_name}({parameter_type} value)\n"
            f"{{\n{body}}}"
        )
        return helper_name

    def generate_vector_geometric_call(self, func_name, raw_args, args):
        """Lower vector geometric builtins to generated component-wise helpers."""
        if func_name in REFLECTION_BUILTIN_ARITIES:
            return self.generate_reflection_call(func_name, raw_args, args)

        if func_name in {"length", "normalize"}:
            if len(raw_args) != 1:
                return None
            arg_type = self.expression_result_type(
                raw_args[0]
            ) or self.scalar_cast_result_type(raw_args[0])
            vector_info = self.geometric_vector_type_info(arg_type)
            if vector_info is not None:
                if func_name == "length":
                    helper_name = self.require_vector_length_helper(vector_info)
                else:
                    helper_name = self.require_vector_normalize_helper(vector_info)
                if helper_name is None:
                    return None
                return f"{helper_name}({args[0]})"

            scalar_type = self.map_vector_arithmetic_type(arg_type)
            arg_expr = args[0]
            if self.is_integer_scalar_type(arg_type):
                scalar_type = "float"
                arg_expr = self.float_cast_expr(arg_expr)
            if (
                func_name == "normalize"
                and scalar_type in FLOAT_SCALARS
                and not self.is_repeat_safe_expression(raw_args[0])
            ):
                # x / |x| names its operand twice; the helper evaluates it once.
                helper_name = self.require_scalar_normalize_helper(scalar_type)
                return f"{helper_name}({arg_expr})"
            if scalar_type == "float":
                if func_name == "length":
                    return f"fabsf({arg_expr})"
                return f"({arg_expr} / fabsf({arg_expr}))"
            if scalar_type == "double":
                if func_name == "length":
                    return f"fabs({arg_expr})"
                return f"({arg_expr} / fabs({arg_expr}))"
            if scalar_type == "half":
                if func_name == "length":
                    return f"__float2half(fabsf(__half2float({arg_expr})))"
                return (
                    f"__float2half(__half2float({arg_expr}) / "
                    f"fabsf(__half2float({arg_expr})))"
                )
            return None

        if func_name == "distance":
            operand_types = self.scalar_distance_operand_types(raw_args)
            if operand_types is not None:
                left_scalar, right_scalar = operand_types
                result_type = self.scalar_distance_result_type(operand_types)
                if result_type == "half":
                    return (
                        f"__float2half(fabsf(__half2float({args[0]}) - "
                        f"__half2float({args[1]})))"
                    )
                if all(scalar_type in INTEGER_SCALARS for scalar_type in operand_types):
                    left_expr = self.float_cast_expr(args[0])
                    right_expr = self.float_cast_expr(args[1])
                    return f"fabsf({left_expr} - {right_expr})"
                left_expr = (
                    f"__half2float({args[0]})" if left_scalar == "half" else args[0]
                )
                right_expr = (
                    f"__half2float({args[1]})" if right_scalar == "half" else args[1]
                )
                if result_type == "double":
                    return f"fabs({left_expr} - {right_expr})"
                return f"fabsf({left_expr} - {right_expr})"

        if func_name in {"dot", "cross", "distance"}:
            if len(raw_args) != 2:
                return None
            left_info = self.geometric_vector_type_info(
                self.expression_result_type(raw_args[0])
            )
            right_info = self.geometric_vector_type_info(
                self.expression_result_type(raw_args[1])
            )
            if (
                left_info is None
                or right_info is None
                or len(left_info["components"]) != len(right_info["components"])
                or left_info["component_type"] != right_info["component_type"]
                or left_info.get("lane_floats") != right_info.get("lane_floats")
                or (func_name == "distance" and left_info["type"] != right_info["type"])
            ):
                return None
            if func_name == "dot":
                helper_name = self.require_vector_dot_helper(left_info)
            elif func_name == "distance":
                helper_name = self.require_vector_distance_helper(left_info)
            else:
                helper_name = self.require_vector_cross_helper(left_info)
            if helper_name is None:
                return None
            return f"{helper_name}({args[0]}, {args[1]})"

        return None

    def generate_reflection_call(self, func_name, raw_args, args):
        """Lower ``reflect``, ``refract`` and ``faceforward`` to generated helpers.

        CUDA and HIP declare none of the three, for any scalar or vector type, so a
        call the helpers do not cover is refused instead of being copied as written.
        """
        signature = self.reflection_call_signature(func_name, raw_args)
        if signature is None:
            raise self.LOWERING_REFUSAL_TYPE(
                [self.reflection_refusal_reason(func_name, raw_args)]
            )
        helper_name = self.require_reflection_helper(func_name, *signature)
        return f"{helper_name}({', '.join(args)})"

    def reflection_result_type(self, func_name, raw_args):
        """Return the result type of a ``reflect``/``refract``/``faceforward`` call, or None."""
        if func_name not in REFLECTION_BUILTIN_ARITIES:
            return None
        signature = self.reflection_call_signature(func_name, raw_args)
        return signature[0] if signature is not None else None

    def reflection_operand_type(self, raw_arg):
        return self.expression_result_type(raw_arg) or self.scalar_cast_result_type(
            raw_arg
        )

    def reflection_call_signature(self, func_name, raw_args):
        """Resolve the helper a ``reflect``/``refract``/``faceforward`` call needs.

        Returns ``(value_type, component_type, accessors, constructor)``. Every
        operand except ``refract``'s scalar ``eta`` has ``value_type``, which is
        also the result type. Returns None when the operands do not resolve to one
        float, double or half scalar or vector type.
        """
        if len(raw_args) != REFLECTION_BUILTIN_ARITIES[func_name]:
            return None
        value_operands = raw_args[:2] if func_name == "refract" else raw_args
        operand_types = [
            self.reflection_operand_type(raw_arg) for raw_arg in value_operands
        ]
        if any(operand_type is None for operand_type in operand_types):
            return None
        if func_name == "refract":
            eta_type = self.reflection_operand_type(raw_args[2])
            if eta_type is not None and self.math_vector_type_info(eta_type):
                return None

        vector_infos = [
            self.math_vector_type_info(operand_type) for operand_type in operand_types
        ]
        if vector_infos[0] is not None:
            vector_info = vector_infos[0]
            if any(
                info is None or info["type"] != vector_info["type"]
                for info in vector_infos
            ):
                return None
            component_type = vector_info["component_type"]
            if self.geometric_component_float_type(component_type) is None:
                return None
            return (
                vector_info["type"],
                component_type,
                [f".{component}" for component in vector_info["components"]],
                vector_info["constructor"],
            )

        if any(info is not None for info in vector_infos):
            return None
        scalar_types = [
            self.map_vector_arithmetic_type(operand_type)
            for operand_type in operand_types
        ]
        if any(scalar_type not in NUMERIC_SCALARS for scalar_type in scalar_types):
            return None
        if all(scalar_type in INTEGER_SCALARS for scalar_type in scalar_types):
            return None
        if "double" in scalar_types:
            scalar_type = "double"
        elif all(scalar_type == "half" for scalar_type in scalar_types):
            scalar_type = "half"
        else:
            scalar_type = "float"
        return (scalar_type, scalar_type, [""], None)

    def reflection_refusal_reason(self, func_name, raw_args):
        arity = REFLECTION_BUILTIN_ARITIES[func_name]
        if len(raw_args) != arity:
            return f"{func_name} takes {arity} arguments, got {len(raw_args)}"
        names = []
        for raw_arg in raw_args:
            operand_type = self.reflection_operand_type(raw_arg)
            if operand_type is None:
                names.append("unknown type")
            elif isinstance(operand_type, str):
                names.append(operand_type)
            else:
                names.append(self.convert_type_node_to_string(operand_type))
        return (
            f"{func_name}({', '.join(names)}): {self.LOWERING_REFUSAL_TYPE.label} "
            f"declares no {func_name}, and its generated helpers need operands of "
            "one float, double or half scalar or vector type"
            + (" with a scalar eta" if func_name == "refract" else "")
        )

    def require_reflection_helper(
        self, func_name, value_type, component_type, accessors, constructor
    ):
        """Register a ``reflect``/``refract``/``faceforward`` helper, per GLSL 4.60 8.5.

        ``accessors`` are the member suffixes of a vector value (``[".x", ...]``)
        or ``[""]`` for a scalar, which has no ``constructor``.
        """
        compute_type = self.geometric_component_float_type(component_type)
        if constructor is None:
            helper_name = f"cgl_{func_name}_{value_type}"
        else:
            helper_name = f"cgl_{value_type}_{func_name}"
        if helper_name in self.helper_functions:
            return helper_name

        suffix = "" if compute_type == "double" else "f"
        one, two, zero = (f"{value}{suffix}" for value in ("1.0", "2.0", "0.0"))

        def read(name, accessor):
            return self.geometric_component_read(component_type, f"{name}{accessor}")

        def dot(left, right):
            return " + ".join(
                f"({read(left, accessor)} * {read(right, accessor)})"
                for accessor in accessors
            )

        def build(component_expression):
            values = [component_expression(accessor) for accessor in accessors]
            if constructor is None:
                return self.geometric_scalar_result(component_type, values[0])
            return f"{constructor}({', '.join(values)})"

        if func_name == "reflect":
            parameters = f"{value_type} i, {value_type} n"
            body = (
                f"    {compute_type} d = {two} * ({dot('n', 'i')});\n"
                "    return "
                + build(lambda a: f"{read('i', a)} - d * {read('n', a)}")
                + ";\n"
            )
        elif func_name == "refract":
            parameters = f"{value_type} i, {value_type} n, {compute_type} eta"
            body = (
                f"    {compute_type} d = {dot('n', 'i')};\n"
                f"    {compute_type} k = {one} - eta * eta * ({one} - d * d);\n"
                f"    if (k < {zero})\n"
                "    {\n"
                f"        return {build(lambda a: zero)};\n"
                "    }\n"
                f"    {compute_type} s = eta * d + "
                f"{self.geometric_sqrt_name(component_type)}(k);\n"
                "    return "
                + build(lambda a: f"eta * {read('i', a)} - s * {read('n', a)}")
                + ";\n"
            )
        else:
            parameters = f"{value_type} n, {value_type} i, {value_type} nref"
            body = (
                f"    if (({dot('nref', 'i')}) < {zero})\n"
                "    {\n"
                "        return n;\n"
                "    }\n"
                "    return " + build(lambda a: "-" + read("n", a)) + ";\n"
            )
        helper = (
            f"__device__ inline {value_type} {helper_name}({parameters})\n"
            "{\n"
            f"{body}"
            "}"
        )
        self.helper_functions[helper_name] = helper
        return helper_name

    def is_integer_scalar_type(self, type_name):
        """Return whether ``type_name`` is a non-boolean integer scalar type."""
        if type_name is None or self.vector_type_info(type_name) is not None:
            return False
        mapped_type = self.map_vector_arithmetic_type(type_name)
        if mapped_type in {"bool", "float", "double", "half"}:
            return False
        min_max_type = MIN_MAX_SCALAR_TYPES.get(mapped_type)
        if min_max_type is not None:
            return min_max_type not in {"bool", "float", "double"}
        return self.scalar_component_type(type_name) in {"int", "uint"}

    @staticmethod
    def float_cast_expr(expr):
        """Cast a scalar expression to ``float``, parenthesizing compound operands."""
        return f"(float){prefix_unary_operand('(float)', expr)}"

    def scalar_distance_operand_types(self, raw_args):
        """Return the mapped scalar types of ``distance(a, b)``, or None.

        None when an operand is a vector, unresolved or not numeric.
        """
        if len(raw_args) != 2:
            return None
        operand_types = []
        for raw_arg in raw_args:
            arg_type = self.expression_result_type(
                raw_arg
            ) or self.scalar_cast_result_type(raw_arg)
            if arg_type is None or self.vector_type_info(arg_type) is not None:
                return None
            scalar_type = self.map_vector_arithmetic_type(arg_type)
            if scalar_type in FLOAT_SCALARS:
                operand_types.append(scalar_type)
            elif self.is_integer_scalar_type(arg_type):
                operand_types.append(self.scalar_component_type(arg_type) or "int")
            else:
                return None
        return tuple(operand_types)

    def scalar_distance_result_type(self, operand_types):
        """Return the type scalar ``distance`` lowers to for its operand types."""
        if "double" in operand_types:
            return "double"
        if all(scalar_type == "half" for scalar_type in operand_types):
            return "half"
        return "float"

    def generate_abs_call(self, raw_args, args):
        """Lower abs with scalar type awareness and vector helper support."""
        if len(raw_args) != 1 or len(args) != 1:
            return None

        arg_type = self.expression_result_type(raw_args[0])
        vector_info = self.vector_type_info(arg_type)
        if vector_info is not None:
            helper_name = self.require_vector_abs_helper(vector_info)
            if helper_name is not None:
                return f"{helper_name}({args[0]})"
            return None

        return self.format_abs_component(self.abs_component_type(arg_type), args[0])

    def require_vector_abs_helper(self, vector_info):
        component_type = vector_info["component_type"]
        if component_type == "bool":
            return None

        vector_type = vector_info["type"]
        helper_name = f"cgl_{vector_type}_abs"
        if helper_name in self.helper_functions:
            return helper_name

        components = [
            self.format_abs_component(component_type, f"value.{component}")
            for component in vector_info["components"]
        ]
        helper = (
            f"__device__ inline {vector_type} {helper_name}({vector_type} value)\n"
            "{\n"
            f"    return {vector_info['constructor']}({', '.join(components)});\n"
            "}"
        )
        self.helper_functions[helper_name] = helper
        return helper_name

    def format_abs_component(self, component_type, value):
        if component_type == "half":
            # abs(__half) and fabsf(__half) are ambiguous in cuda_fp16.h and HIP's header.
            return f"__float2half(fabsf(__half2float({value})))"
        if component_type == "double":
            return f"fabs({value})"
        if component_type == "float" or component_type is None:
            return f"fabsf({value})"
        if component_type in {"uint", "u64"}:
            return value
        if component_type == "i64":
            return f"llabs({value})"
        return f"abs({value})"

    def generate_sign_call(self, raw_args, args):
        """Lower sign with scalar type awareness and vector helper support."""
        if len(raw_args) != 1 or len(args) != 1:
            return None

        arg_type = self.expression_result_type(raw_args[0])
        vector_info = self.vector_type_info(arg_type)
        if vector_info is not None:
            helper_name = self.require_vector_sign_helper(vector_info)
            if helper_name is not None:
                return f"{helper_name}({args[0]})"
            return None

        component_type = self.scalar_component_type(arg_type)
        if component_type == "bool":
            return None
        if arg_type is not None:
            if not isinstance(arg_type, str):
                arg_type = self.convert_type_node_to_string(arg_type)
            if self.map_vector_arithmetic_type(arg_type) in {"half", "__half"}:
                component_type = "half"
        if component_type not in {None, "uint"} and _may_have_side_effects(raw_args[0]):
            # The inline form reads its operand twice, so a call or i++ would run twice.
            scalar_type = self.map_vector_arithmetic_type(arg_type)
            helper_name = f"cgl_{scalar_type.replace(' ', '_')}_sign"
            if helper_name not in self.helper_functions:
                self.helper_functions[helper_name] = (
                    f"__device__ inline {scalar_type} {helper_name}({scalar_type} value)\n"
                    "{\n"
                    f"    return {self.format_sign_component(component_type, 'value')};\n"
                    "}"
                )
            return f"{helper_name}({args[0]})"
        return self.format_sign_component(component_type or "float", args[0])

    def require_vector_sign_helper(self, vector_info):
        component_type = vector_info["component_type"]
        if component_type == "bool":
            return None

        vector_type = vector_info["type"]
        helper_name = f"cgl_{vector_type}_sign"
        if helper_name in self.helper_functions:
            return helper_name

        components = [
            self.format_sign_component(component_type, f"value.{component}")
            for component in vector_info["components"]
        ]
        helper = (
            f"__device__ inline {vector_type} {helper_name}({vector_type} value)\n"
            "{\n"
            f"    return {vector_info['constructor']}({', '.join(components)});\n"
            "}"
        )
        self.helper_functions[helper_name] = helper
        return helper_name

    def format_sign_component(self, component_type, value):
        if component_type == "half":
            # __half compared with a literal matches both the built-in and __half operators.
            lane = f"__half2float({value})"
            return (
                f"__float2half(({lane}) > 0.0f ? 1.0f : "
                f"(({lane}) < 0.0f ? -1.0f : 0.0f))"
            )
        if component_type == "uint":
            return f"(({value}) > 0u ? 1u : 0u)"
        if component_type == "u64":
            return f"(({value}) > 0ull ? 1ull : 0ull)"

        if component_type == "double":
            zero = "0.0"
            one = "1.0"
            minus_one = "-1.0"
        elif component_type == "float" or component_type is None:
            zero = "0.0f"
            one = "1.0f"
            minus_one = "-1.0f"
        else:
            zero = "0"
            one = "1"
            minus_one = "-1"

        return (
            f"(({value}) > {zero} ? {one} : "
            f"(({value}) < {zero} ? {minus_one} : {zero}))"
        )

    def generate_scalar_math_call(self, func_name, raw_args, args):
        """Lower scalar float/double math builtins with precision-aware names."""
        function_map = self.scalar_float_math_functions()
        signatures = function_map.get(func_name)
        if signatures is None or len(raw_args) != len(args):
            return None

        expected_arity = 2 if func_name == "pow" else 1
        if len(raw_args) != expected_arity:
            return None

        component_types = []
        for raw_arg in raw_args:
            arg_type = self.expression_result_type(raw_arg)
            if (
                self.vector_type_info(arg_type) is not None
                or self.native_vector_component_type(arg_type) is not None
            ):
                return None
            component_type = self.scalar_component_type(arg_type)
            if component_type not in {"float", "double", None}:
                return None
            component_types.append(component_type)

        scalar_type = "double" if "double" in component_types else "float"
        if func_name == "inversesqrt" and scalar_type == "double":
            return f"(1.0 / sqrt({args[0]}))"

        target = signatures[scalar_type]
        return f"{target}({', '.join(args)})"

    def generate_vector_scalar_math_call(self, func_name, raw_args, args):
        """Lower unary scalar math builtins applied to vectors component-wise."""
        function_map = self.scalar_float_math_functions()
        signatures = function_map.get(func_name)
        if func_name == "pow":
            return self.generate_vector_pow_call(raw_args, args)
        if func_name in FLOAT_CLASSIFICATION_FUNCTIONS:
            return self.generate_vector_float_classification_call(
                func_name, raw_args, args
            )
        if signatures is None or len(raw_args) != len(args) or len(raw_args) != 1:
            return None

        vector_info = self.math_vector_type_info(
            self.expression_result_type(raw_args[0])
        )
        if vector_info is None:
            return None

        component_type = vector_info["component_type"]
        if component_type not in {"float", "double", "half"}:
            return None

        helper_name = self.require_vector_scalar_math_helper(
            func_name,
            component_type,
            vector_info,
        )
        if helper_name is None:
            return None
        return f"{helper_name}({args[0]})"

    def require_vector_scalar_math_helper(
        self,
        func_name,
        component_type,
        vector_info,
    ):
        """Register and return a helper for component-wise vector math calls."""
        vector_type = vector_info["type"]
        helper_name = f"cgl_{vector_type}_{func_name}"
        if helper_name in self.helper_functions:
            return helper_name

        narrow_half = vector_info.get("narrow_lanes", True)
        components = [
            self.format_scalar_math_component(
                func_name,
                component_type,
                f"value.{component}",
                narrow_half=narrow_half,
            )
            for component in vector_info["components"]
        ]
        helper = (
            f"__device__ inline {vector_type} {helper_name}({vector_type} value)\n"
            "{\n"
            f"    return {vector_info['constructor']}({', '.join(components)});\n"
            "}"
        )
        self.helper_functions[helper_name] = helper
        return helper_name

    def float_classification_vector_info(self, func_name, raw_args):
        """Vector info of the floating vector argument of ``isnan``/``isinf``, else ``None``."""
        if (
            func_name not in FLOAT_CLASSIFICATION_FUNCTIONS
            or len(raw_args or []) != 1
            or self.is_user_defined_function(func_name)
        ):
            return None
        vector_info = self.math_vector_type_info(
            self.expression_result_type(raw_args[0])
        )
        if vector_info is None or vector_info["component_type"] not in {
            "float",
            "double",
            "half",
        }:
            return None
        return vector_info

    def generate_vector_float_classification_call(self, func_name, raw_args, args):
        """Lower ``isnan``/``isinf`` of a vector to the ``uchar``N the generators use for ``bvecN``."""
        vector_info = self.float_classification_vector_info(func_name, raw_args)
        if vector_info is None or len(args) != 1:
            return None
        result_info = self.vector_type_info(
            self.vector_type_for_components("bool", len(vector_info["components"]))
        )
        if result_info is None:
            return None

        vector_type = vector_info["type"]
        helper_name = f"cgl_{vector_type}_{func_name}"
        if helper_name not in self.helper_functions:
            components = []
            # HIP declares the lanes of native half2 as raw unsigned short bits, so read them with
            # __low2float/__high2float, which convert correctly in both CUDA and HIP.
            native_half2_lanes = {"x": "__low2float(value)", "y": "__high2float(value)"}
            for component in vector_info["components"]:
                value = f"value.{component}"
                if vector_type == "half2":
                    value = native_half2_lanes[component]
                elif vector_info["component_type"] == "half":
                    # __half has no isnan/isinf overload in every toolkit; widening keeps NaN and infinity.
                    value = f"__half2float({value})"
                components.append(f"{func_name}({value})")
            self.helper_functions[helper_name] = (
                f"__device__ inline {result_info['type']} {helper_name}"
                f"({vector_type} value)\n"
                "{\n"
                f"    return {result_info['constructor']}({', '.join(components)});\n"
                "}"
            )
        return f"{helper_name}({args[0]})"

    def generate_vector_pow_call(self, raw_args, args):
        """Lower vector pow(base, exponent) component-wise."""
        if len(raw_args) != 2 or len(args) != 2:
            return None

        base_info = self.math_vector_type_info(self.expression_result_type(raw_args[0]))
        if base_info is None or base_info["component_type"] not in {
            "float",
            "double",
            "half",
        }:
            return None

        exponent_info = self.math_vector_type_info(
            self.expression_result_type(raw_args[1])
        )
        if exponent_info is not None:
            if exponent_info["component_type"] != base_info["component_type"] or len(
                exponent_info["components"]
            ) != len(base_info["components"]):
                return None
            helper_name = self.require_vector_pow_helper(base_info, exponent_info)
            return f"{helper_name}({args[0]}, {args[1]})"

        exponent_type = self.scalar_component_type(
            self.expression_result_type(raw_args[1])
        )
        if exponent_type not in {"float", "double", None}:
            return None
        helper_name = self.require_vector_pow_helper(base_info, None)
        return f"{helper_name}({args[0]}, {args[1]})"

    def require_vector_pow_helper(self, base_info, exponent_info):
        vector_type = base_info["type"]
        component_type = base_info["component_type"]
        exponent_shape = "vector" if exponent_info is not None else "scalar"
        helper_name = f"cgl_{vector_type}_pow_{exponent_shape}"
        if helper_name in self.helper_functions:
            return helper_name

        exponent_type = (
            exponent_info["type"]
            if exponent_info is not None
            else self.vector_scalar_parameter_type(base_info)
        )
        narrow_half = base_info.get("narrow_lanes", True)
        components = []
        for component in base_info["components"]:
            exponent_component = (
                f"exponent.{component}" if exponent_info is not None else "exponent"
            )
            components.append(
                self.format_scalar_math_component(
                    "pow",
                    component_type,
                    f"base.{component}, {exponent_component}",
                    narrow_half=narrow_half,
                )
            )
        helper = (
            f"__device__ inline {vector_type} {helper_name}"
            f"({vector_type} base, {exponent_type} exponent)\n"
            "{\n"
            f"    return {base_info['constructor']}({', '.join(components)});\n"
            "}"
        )
        self.helper_functions[helper_name] = helper
        return helper_name

    def generate_smoothstep_call(self, raw_args, args):
        """Lower scalar smoothstep through a CUDA/HIP-compatible helper."""
        if len(raw_args) != 3 or len(args) != 3:
            return None
        if self.vector_type_info(self.expression_result_type(raw_args[2])) is not None:
            return None

        component_types = [
            self.scalar_component_type(self.expression_result_type(raw_arg))
            for raw_arg in raw_args
        ]
        if any(
            component_type not in {"float", "double", None}
            for component_type in component_types
        ):
            return None
        scalar_type = "double" if "double" in component_types else "float"
        helper_name = self.require_smoothstep_helper(scalar_type)
        return f"{helper_name}({', '.join(args)})"

    def require_smoothstep_helper(self, scalar_type):
        helper_name = f"cgl_smoothstep_{scalar_type}"
        if helper_name in self.helper_functions:
            return helper_name

        min_func = "fmin" if scalar_type == "double" else "fminf"
        max_func = "fmax" if scalar_type == "double" else "fmaxf"
        zero = "0.0" if scalar_type == "double" else "0.0f"
        one = "1.0" if scalar_type == "double" else "1.0f"
        three = "3.0" if scalar_type == "double" else "3.0f"
        two = "2.0" if scalar_type == "double" else "2.0f"
        helper = (
            f"__device__ inline {scalar_type} {helper_name}"
            f"({scalar_type} edge0, {scalar_type} edge1, {scalar_type} value)\n"
            "{\n"
            f"    {scalar_type} t = {max_func}({zero}, "
            f"{min_func}({one}, (value - edge0) / (edge1 - edge0)));\n"
            f"    return t * t * ({three} - {two} * t);\n"
            "}"
        )
        self.helper_functions[helper_name] = helper
        return helper_name

    def format_scalar_math_component(
        self, func_name, component_type, value, narrow_half=True
    ):
        """Format one scalar component for a precision-aware math builtin."""
        if component_type == "half":
            # ``__half`` has no math overloads in every toolkit, so widen each
            # operand to float, call the float function and narrow the result.
            operands = ", ".join(
                f"__half2float({operand.strip()})" for operand in value.split(",")
            )
            float_call = self.format_scalar_math_component(func_name, "float", operands)
            if not narrow_half:
                return float_call
            return f"__float2half({float_call})"
        signatures = self.scalar_float_math_functions()[func_name]
        if func_name == "inversesqrt" and component_type == "double":
            return f"(1.0 / sqrt({value}))"
        target = signatures[component_type]
        return f"{target}({value})"

    def common_float_result_type(self, raw_args):
        """The vector type, or the wider of ``float`` and ``double``, that a function of ``raw_args`` gives."""
        scalar_result_type = None
        for raw_arg in raw_args:
            arg_type = self.expression_result_type(raw_arg)
            if self.vector_type_info(arg_type) is not None:
                return arg_type
            component_type = self.scalar_component_type(arg_type)
            if component_type == "double":
                scalar_result_type = "double"
            elif component_type == "float" and scalar_result_type is None:
                scalar_result_type = "float"
        return scalar_result_type

    def scalar_float_math_functions(self):
        return {
            "sqrt": {"float": "sqrtf", "double": "sqrt"},
            "pow": {"float": "powf", "double": "pow"},
            "sin": {"float": "sinf", "double": "sin"},
            "cos": {"float": "cosf", "double": "cos"},
            "sinpi": {"float": "sinpif", "double": "sinpi"},
            "cospi": {"float": "cospif", "double": "cospi"},
            "tan": {"float": "tanf", "double": "tan"},
            "asin": {"float": "asinf", "double": "asin"},
            "acos": {"float": "acosf", "double": "acos"},
            "atan": {"float": "atanf", "double": "atan"},
            "sinh": {"float": "sinhf", "double": "sinh"},
            "cosh": {"float": "coshf", "double": "cosh"},
            "tanh": {"float": "tanhf", "double": "tanh"},
            "exp": {"float": "expf", "double": "exp"},
            "exp2": {"float": "exp2f", "double": "exp2"},
            "log": {"float": "logf", "double": "log"},
            "log2": {"float": "log2f", "double": "log2"},
            "floor": {"float": "floorf", "double": "floor"},
            "ceil": {"float": "ceilf", "double": "ceil"},
            "round": {"float": "roundf", "double": "round"},
            "roundEven": {"float": "rintf", "double": "rint"},
            "trunc": {"float": "truncf", "double": "trunc"},
            "inversesqrt": {"float": "rsqrtf", "double": "sqrt"},
        }

    def abs_component_type(self, type_name):
        if type_name is None:
            return None
        if not isinstance(type_name, str):
            type_name = self.convert_type_node_to_string(type_name)
        mapped_type = self.map_vector_arithmetic_type(type_name)
        if mapped_type == "double":
            return "double"
        if mapped_type == "float":
            return "float"
        if mapped_type in {
            "unsigned char",
            "unsigned short",
            "unsigned int",
            "unsigned long long",
            "uint",
            "uint8_t",
            "uint16_t",
            "uint32_t",
            "uint64_t",
        }:
            return "uint"
        if mapped_type in {
            "char",
            "short",
            "int",
            "long",
            "long long",
            "int8_t",
            "int16_t",
            "int32_t",
            "int64_t",
        }:
            return "int"
        return None

    def scalar_component_type(self, type_name):
        """Return the vector component type corresponding to a scalar type."""
        if type_name is None:
            return None
        if not isinstance(type_name, str):
            type_name = self.convert_type_node_to_string(type_name)
        mapped_type = self.map_vector_arithmetic_type(type_name)
        if mapped_type == "bool":
            return "bool"
        if mapped_type in {"float", "double"}:
            return mapped_type
        return self.abs_component_type(type_name)

    def require_vector_dot_helper(self, vector_info):
        if vector_info["component_type"] == "bool":
            return None

        vector_type = vector_info["type"]
        helper_name = f"cgl_{vector_type}_dot"
        if helper_name in self.helper_functions:
            return helper_name

        scalar_type = self.vector_scalar_parameter_type(vector_info)
        if vector_info.get("lane_floats") is not None:
            # A native half2's lanes are read as float, so the sum is rounded to half once.
            terms = [
                f"({self.geometric_lane_read(vector_info, 'lhs', component)} * "
                f"{self.geometric_lane_read(vector_info, 'rhs', component)})"
                for component in vector_info["components"]
            ]
            result = self.geometric_scalar_result(
                vector_info["component_type"], " + ".join(terms)
            )
        else:
            terms = [
                f"(lhs.{component} * rhs.{component})"
                for component in vector_info["components"]
            ]
            result = " + ".join(terms)
        helper = (
            f"__device__ inline {scalar_type} {helper_name}"
            f"({vector_type} lhs, {vector_type} rhs)\n"
            "{\n"
            f"    return {result};\n"
            "}"
        )
        self.helper_functions[helper_name] = helper
        return helper_name

    def geometric_component_float_type(self, component_type):
        """Return the type geometric helpers compute in, or None if unsupported.

        ``half`` components are widened to ``float`` because the generated
        ``cgl_halfN`` structures have no arithmetic of their own and CUDA/HIP
        provide no ``sqrt`` overload for ``__half`` in host-compatible code.
        """
        if component_type in {"float", "double"}:
            return component_type
        if component_type == "half":
            return "float"
        return None

    def geometric_component_read(self, component_type, expression):
        if component_type == "half":
            return f"__half2float({expression})"
        return expression

    def geometric_scalar_result(self, component_type, expression):
        if component_type == "half":
            return f"__float2half({expression})"
        return expression

    def geometric_sqrt_name(self, component_type):
        return "sqrt" if component_type == "double" else "sqrtf"

    def require_vector_cross_helper(self, vector_info):
        component_type = vector_info["component_type"]
        if (
            self.geometric_component_float_type(component_type) is None
            or len(vector_info["components"]) != 3
        ):
            return None

        vector_type = vector_info["type"]
        helper_name = f"cgl_{vector_type}_cross"
        if helper_name in self.helper_functions:
            return helper_name

        def read(side, component):
            return self.geometric_component_read(component_type, f"{side}.{component}")

        terms = []
        for first, second in (("y", "z"), ("z", "x"), ("x", "y")):
            terms.append(
                f"({read('lhs', first)} * {read('rhs', second)} - "
                f"{read('lhs', second)} * {read('rhs', first)})"
            )
        constructor = vector_info["constructor"]
        helper = (
            f"__device__ inline {vector_type} {helper_name}"
            f"({vector_type} lhs, {vector_type} rhs)\n"
            "{\n"
            f"    return {constructor}({', '.join(terms)});\n"
            "}"
        )
        self.helper_functions[helper_name] = helper
        return helper_name

    def geometric_vector_compute_type(self, component_type):
        """Return the compute type for length/distance/normalize helpers."""
        float_type = self.geometric_component_float_type(component_type)
        if float_type is not None:
            return float_type
        if is_integer_vector_component(component_type):
            return "float"
        return None

    def geometric_vector_component_read(self, component_type, expression):
        """Read one vector lane in the compute type of a geometric helper."""
        if is_integer_vector_component(component_type):
            return f"(float){expression}"
        return self.geometric_component_read(component_type, expression)

    @staticmethod
    def geometric_vector_scalar_return_type(component_type):
        """Return the scalar return type for vector length and distance helpers."""
        if is_integer_vector_component(component_type):
            return "float"
        return component_type

    def require_vector_length_helper(self, vector_info):
        component_type = vector_info["component_type"]
        compute_type = self.geometric_vector_compute_type(component_type)
        if compute_type is None:
            return None

        vector_type = vector_info["type"]
        helper_name = f"cgl_{vector_type}_length"
        if helper_name in self.helper_functions:
            return helper_name

        squares = []
        for component in vector_info["components"]:
            value = self.geometric_lane_read(vector_info, "value", component)
            squares.append(f"({value} * {value})")
        return_type = self.geometric_vector_scalar_return_type(component_type)
        result = self.geometric_scalar_result(
            component_type,
            f"{self.geometric_sqrt_name(component_type)}({' + '.join(squares)})",
        )
        helper = (
            f"__device__ inline {return_type} {helper_name}({vector_type} value)\n"
            "{\n"
            f"    return {result};\n"
            "}"
        )
        self.helper_functions[helper_name] = helper
        return helper_name

    def require_vector_distance_helper(self, vector_info):
        component_type = vector_info["component_type"]
        compute_type = self.geometric_vector_compute_type(component_type)
        if compute_type is None:
            return None

        vector_type = vector_info["type"]
        helper_name = f"cgl_{vector_type}_distance"
        if helper_name in self.helper_functions:
            return helper_name

        declarations = []
        squares = []
        for component in vector_info["components"]:
            lhs = self.geometric_lane_read(vector_info, "lhs", component)
            rhs = self.geometric_lane_read(vector_info, "rhs", component)
            declarations.append(f"    {compute_type} d{component} = {lhs} - {rhs};\n")
            squares.append(f"(d{component} * d{component})")
        return_type = self.geometric_vector_scalar_return_type(component_type)
        result = self.geometric_scalar_result(
            component_type,
            f"{self.geometric_sqrt_name(component_type)}({' + '.join(squares)})",
        )
        helper = (
            f"__device__ inline {return_type} {helper_name}"
            f"({vector_type} lhs, {vector_type} rhs)\n"
            "{\n"
            f"{''.join(declarations)}"
            f"    return {result};\n"
            "}"
        )
        self.helper_functions[helper_name] = helper
        return helper_name

    def require_vector_normalize_helper(self, vector_info):
        component_type = vector_info["component_type"]
        compute_type = self.geometric_vector_compute_type(component_type)
        if compute_type is None:
            return None

        vector_type = vector_info["type"]
        helper_name = f"cgl_{vector_type}_normalize"
        if helper_name in self.helper_functions:
            return helper_name

        if is_integer_vector_component(component_type):
            return_info = self.vector_type_info(
                self.vector_type_for_components("float", len(vector_info["components"]))
            )
            return_type = return_info["type"]
            return_constructor = return_info["constructor"]
        else:
            return_type = vector_type
            return_constructor = vector_info["constructor"]

        one_literal = "1.0" if compute_type == "double" else "1.0f"
        if component_type == "half":
            # Keep the length in float so a half vector is not rounded twice
            squares = []
            for component in vector_info["components"]:
                value = self.geometric_lane_read(vector_info, "value", component)
                squares.append(f"({value} * {value})")
            length_expression = f"sqrtf({' + '.join(squares)})"
        else:
            length_helper = self.require_vector_length_helper(vector_info)
            if length_helper is None:
                return None
            length_expression = f"{length_helper}(value)"

        components = [
            f"({self.geometric_lane_read(vector_info, 'value', component)} * inv_length)"
            for component in vector_info["components"]
        ]
        helper = (
            f"__device__ inline {return_type} {helper_name}({vector_type} value)\n"
            "{\n"
            f"    {compute_type} inv_length = {one_literal} / {length_expression};\n"
            f"    return {return_constructor}({', '.join(components)});\n"
            "}"
        )
        self.helper_functions[helper_name] = helper
        return helper_name

    def require_scalar_normalize_helper(self, scalar_type):
        helper_name = f"cgl_normalize_{scalar_type}"
        if helper_name in self.helper_functions:
            return helper_name

        if scalar_type == "half":
            body = (
                "    float widened = __half2float(value);\n"
                "    return __float2half(widened / fabsf(widened));\n"
            )
        else:
            fabs_name = "fabs" if scalar_type == "double" else "fabsf"
            body = f"    return value / {fabs_name}(value);\n"
        helper = (
            f"__device__ inline {scalar_type} {helper_name}({scalar_type} value)\n"
            "{\n"
            f"{body}"
            "}"
        )
        self.helper_functions[helper_name] = helper
        return helper_name

    def vector_scalar_parameter_type(self, vector_info):
        if vector_info["component_type"] == "uint":
            return "unsigned int"
        if vector_info["component_type"] in WIDE_INTEGER_COMPONENT_C_TYPES:
            return WIDE_INTEGER_COMPONENT_C_TYPES[vector_info["component_type"]]
        return vector_info["component_type"]
