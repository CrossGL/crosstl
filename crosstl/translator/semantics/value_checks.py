"""Check function arguments, implicit conversions and matrix operands in CrossGL source.

A scalar can be splatted. Constructors can select components explicitly.
An implicit change in the width of a vector has no common meaning across
the targets. Check known types in the declaration shape walk so later
references see the same declarations even when names are shadowed.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from ..matrix_shape import crossgl_matrix_function_type, crossgl_matrix_shape
from ..refusals import WGSLRefusal
from .builtin_function_names import BUILTIN_FUNCTION_NAMES
from .declared_types import entry_dropped_function_ids
from .function_name_collisions import positional_argument_counts, rename_functions
from .hub_types import (
    BOOL,
    SAME_AS_ARGUMENTS,
    VECTOR_RELATION_ARITIES,
    bitfield_broadcast_type,
    call_name,
    component_result,
    iter_functions,
    type_from_name,
    type_from_node,
)
from .initializer_shapes import (
    ShapeWalker,
    arithmetic_result_shape,
    declared_shape,
    refuse_initializer_shape_mismatches,
)
from .lane_reads import type_spelling
from .scalar_swizzles import _COMPONENT_NAMES, _positions, _swizzle_parts
from .scoped_walk import parameter_type

_SWIZZLE_LETTERS = frozenset("".join(_COMPONENT_NAMES))
_CONTROL_STATEMENTS = (A.IfNode, A.ForNode, A.WhileNode, A.DoWhileNode)
_COMPONENT_OPS = frozenset({"+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>"})
_ASSIGNMENTS = {"="} | {op + "=" for op in _COMPONENT_OPS}

_GEOMETRIC_ARITIES = {
    "length": 1,
    "normalize": 1,
    "dot": 2,
    "distance": 2,
    "reflect": 2,
    "refract": 3,
    "faceforward": 3,
}

_MATCHED_VECTOR_ARITIES = {
    "min": 2,
    "max": 2,
    "clamp": 3,
    "mix": 3,
    "lerp": 3,
    "step": 2,
    "smoothstep": 3,
    "pow": 2,
    "atan": 2,
    "atan2": 2,
    "mod": 2,
    "fmod": 2,
    "ldexp": 2,
    "copysign": 2,
    "nextafter": 2,
    "fma": 3,
    "mad": 3,
}

_UNARY_BIT_FUNCTIONS = {"bitCount", "bitfieldReverse", "findLSB", "findMSB"}
_BITFIELD_ARITIES = {"bitfieldExtract": 3, "bitfieldInsert": 4}
_BIT_COMPONENT_CALLS = (
    SAME_AS_ARGUMENTS
    | _UNARY_BIT_FUNCTIONS
    | {"intBitsToFloat", "uintBitsToFloat", "floatBitsToInt", "floatBitsToUint"}
)

_MATRIX_COUNTS = {
    "determinant": (1,),
    "inverse": (1,),
    "transpose": (1,),
    "matrixCompMult": (2,),
    "outerProduct": (2,),
}

# Only plain calls with known library signatures. The two-argument atan
# also checks vector widths. Its single-argument form has no second width.
_MATH_COUNTS = {
    **_MATRIX_COUNTS,
    "all": (1,),
    "any": (1,),
    **{name: (count,) for name, count in VECTOR_RELATION_ARITIES.items()},
    **{name: (1,) for name in _UNARY_BIT_FUNCTIONS},
    **{name: (count,) for name, count in _BITFIELD_ARITIES.items()},
    "cross": (2,),
    **{name: (count,) for name, count in _GEOMETRIC_ARITIES.items()},
    **{name: (count,) for name, count in _MATCHED_VECTOR_ARITIES.items()},
    **{
        name: (1,)
        for name in (
            "abs",
            "acos",
            "acosh",
            "asin",
            "asinh",
            "atanh",
            "ceil",
            "clz",
            "cos",
            "cosh",
            "countbits",
            "ctz",
            "degrees",
            "exp",
            "exp10",
            "exp2",
            "expm1",
            "fabs",
            "firstbithigh",
            "firstbitlow",
            "floor",
            "frac",
            "inversesqrt",
            "isfinite",
            "isinf",
            "isnan",
            "log",
            "log10",
            "log1p",
            "log2",
            "popcount",
            "radians",
            "rcp",
            "reversebits",
            "rint",
            "round",
            "roundEven",
            "rsqrt",
            "saturate",
            "sign",
            "sin",
            "sinh",
            "sqrt",
            "tan",
            "tanh",
            "trunc",
        )
    },
    "atan": (1, 2),
}


class InvalidConversionError(TranslationDiagnostic):
    """An implicit conversion would change a vector or matrix shape."""

    code = CODE_PREFIX + "crossgl-invalid-conversion"

    def __init__(self, node, source, destination, where, target):
        self.source_location = getattr(node, "source_location", None)
        self.source_type = _type_name(source)
        self.target_type = _type_name(destination)
        if isinstance(source, str) or isinstance(destination, str):
            self.conversion_reason = "matrix-shape-mismatch"
        else:
            self.conversion_reason = (
                "vector-to-scalar"
                if destination.lanes == 1
                else "vector-width-mismatch"
            )
        super().__init__(
            f"cannot implicitly convert '{self.source_type}' to '{self.target_type}' {where}",
            target=target,
        )


class ExtraConstructorArgumentError(TranslationDiagnostic):
    """A vector is already complete before this argument is evaluated."""

    code = CODE_PREFIX + "crossgl-extra-constructor-argument"

    def __init__(self, call, vector, position, target):
        self.source_location = getattr(call, "source_location", None)
        self.vector_width = vector.lanes
        self.argument_position = position
        super().__init__(
            f"cannot use argument {position} of '{_type_name(vector)}' because the "
            f"preceding arguments already supply all {vector.lanes} components",
            target=target,
        )


class InvalidSwizzleError(TranslationDiagnostic):
    """A vector selector names missing lanes or writes one lane twice."""

    code = CODE_PREFIX + "crossgl-invalid-swizzle"

    def __init__(self, node, selector, vector, reason, target):
        self.source_location = getattr(node, "source_location", None)
        self.selector = selector
        self.vector_width = vector.lanes
        self.swizzle_reason = reason
        detail = {
            "out-of-range": f"the vector has only {vector.lanes} components",
            "mixed-components": (
                "the component names must come from a single set (xyzw, rgba or stpq)"
            ),
            "too-many-components": "a swizzle selects at most four components",
            "repeated-write": "a write cannot select the same component twice",
        }[reason]
        super().__init__(
            f"invalid swizzle '.{selector}' on '{_type_name(vector)}' because {detail}",
            target=target,
        )


class MatrixOperandError(TranslationDiagnostic):
    """An operation on a matrix has incompatible dimensions."""

    code = CODE_PREFIX + "crossgl-matrix-operands"

    def __init__(self, node, left, right, target, *, result=None):
        self.source_location = getattr(node, "source_location", None)
        self.left_type = left[-1]
        self.right_type = right[-1]
        self.operator = node.operator
        if result is not None:
            reason = f"the result '{result[-1]}' does not fit the left operand"
        elif self.operator in {"*", "*="}:
            reason = "the inner dimensions must match"
        else:
            reason = "component-wise operations require matching shapes"
        super().__init__(
            f"cannot compute '{self.left_type} {self.operator} {self.right_type}' because {reason}",
            target=target,
        )


class ArgumentCountError(TranslationDiagnostic):
    """The supplied argument count fits none of the function's declarations."""

    code = CODE_PREFIX + "crossgl-argument-count"

    def __init__(self, call, name, accepted, target):
        self.source_location = getattr(call, "source_location", None)
        self.function_name = name
        self.argument_count = len(call.arguments or ())
        self.accepted_counts = tuple(sorted(accepted))
        counts = [str(count) for count in self.accepted_counts]
        expected = (
            counts[0]
            if len(counts) == 1
            else f"{', '.join(counts[:-1])} or {counts[-1]}"
        )
        noun = "argument" if self.accepted_counts == (1,) else "arguments"
        super().__init__(
            f"'{name}' expects {expected} {noun}, got {self.argument_count}",
            target=target,
        )


def _argument_count_error(call, name, accepted, target):
    # Keep the public target diagnostics even when a call is rejected
    # before the generator runs.
    if target == "wgsl" and name in {
        "bitCount",
        "findLSB",
        "findMSB",
        "bitfieldExtract",
        "bitfieldInsert",
    }:
        from ..refusals import WGSLRefusal

        return WGSLRefusal.bit_argument_count(
            name, accepted[0], len(call.arguments or ())
        )
    if target in {"cuda", "hip"}:
        from ..codegen.vector_arithmetic import reflection_argument_count_reason

        reason = reflection_argument_count_reason(name, len(call.arguments or ()))
        if reason:
            if target == "cuda":
                from ..codegen.cuda_refusals import CudaLoweringRefused

                return CudaLoweringRefused([reason])
            from ..codegen.hip_refusals import HipLoweringRefused

            return HipLoweringRefused([reason])
    return ArgumentCountError(call, name, accepted, target)


def _storage_buffer(type_):
    if isinstance(type_, A.ReferenceType):
        type_ = type_.referenced_type
    return isinstance(type_, A.PointerType) or (
        isinstance(type_, A.NamedType)
        and type_.name in {
            "StructuredBuffer",
            "RWStructuredBuffer",
            "AppendStructuredBuffer",
            "ConsumeStructuredBuffer",
            "ByteAddressBuffer",
            "RWByteAddressBuffer",
        }
    )


def _may_pass_buffer_scratch(scope, parameters, arguments):
    """Leave storage-buffer argument alignment to Vulkan only when it can apply."""
    from .structured_buffer_counters import argument_has_side_effects

    needed = sum(_storage_buffer(parameter_type(p)) for p in parameters)
    if not needed:
        return False
    # The inliner can skip scratch locals and evaluates unbound side
    # effects in source order. A buffer is still needed for each binding.
    buffers = extras = 0
    for arg in arguments:
        if _storage_buffer(scope.node_type(arg)):
            buffers += 1
        elif isinstance(arg, A.IdentifierNode):
            extras += scope.is_declared(arg.name)
        elif argument_has_side_effects(arg):
            extras += 1
    return buffers >= needed and extras >= len(arguments) - len(parameters)


def _accepted_counts(overloads):
    """All positional lengths allowed by trailing defaults, when known."""
    counts = set()
    for function in overloads:
        if function.generic_params:
            # Specialization checks calls of templates and parameter packs.
            return None
        counts.update(positional_argument_counts(function.parameters))
    return counts


class InvalidArgumentError(TranslationDiagnostic):
    """No overload accepts the shape of the supplied argument."""

    code = CODE_PREFIX + "crossgl-invalid-argument"

    def __init__(
        self, call, name, value, position, target, *, expected_lanes=None, expected=None
    ):
        self.source_location = getattr(call, "source_location", None)
        self.function_name = name
        self.argument_position = position
        self.source_type = _type_name(value)
        message = f"no matching overload of '{name}' accepts '{self.source_type}' for argument {position}"
        if expected_lanes is not None:
            expected = (
                "a scalar" if expected_lanes == 1 else f"{expected_lanes} components"
            )
        if expected is not None:
            message += f", expected {expected}"
        super().__init__(message, target=target)


def _type_name(value):
    if isinstance(value, str):
        return value
    if value.kind == "b" and value.lanes > 1:
        return f"bvec{value.lanes}"
    return type_spelling(value) or (
        f"{value.kind}{value.bits}"
        if value.lanes == 1
        else f"vec{value.lanes}<{value.kind}{value.bits}>"
    )


def _component_shape(value):
    return ("vector" if value.lanes > 1 else "scalar", value.lanes, value)


def check_values(program, report, entry_point=None, *, lowering=False):
    """Keep the original declaration rules for programs imported from another language."""
    if report.source != "cgl" or report.declared_families:
        refuse_initializer_shape_mismatches(program, report.source, report.target)
    elif isinstance(program, A.ShaderNode):
        values = _CheckedValues(program, report.target, entry_point, lowering)
        values.run_program()
        if (
            lowering
            and values.four_lane_products
            and report.target not in {"opencl", "cgl", "crossgl"}
        ):
            _lower_four_lane_cross(values.four_lane_products)
        names = values.shared_names
        if lowering and names and report.target not in {"cgl", "crossgl"}:
            # Separate calls to a user function from library calls that only
            # match by name. WGSL already maps aliases like lerp to a distinct
            # built-in (mix), and escapes a shadowing declaration with "_".
            if report.target == "wgsl":
                from ..codegen.wgsl_builtin_functions import WGSL_MATH_ALIASES

                rename_functions(
                    program,
                    names.difference(WGSL_MATH_ALIASES),
                    by_arity=True,
                    suffix="_",
                )
            else:
                rename_functions(program, names, by_arity=True)
        if values.operator_relations:
            from ..codegen.relational_builtins import lower_relational_builtins

            lower_relational_builtins(program, selected=values.operator_relations)


def _lower_four_lane_cross(products):
    """OpenCL's four-lane cross ignores w and produces positive zero there.

    Keep the cross in a single constructor so a call or increment in
    either operand is evaluated just once. The three-lane form is native.
    """
    for call, vector in products.items():
        scalar = A.PrimitiveType(type_spelling(vector.scalar))
        xyz = [A.MemberAccessNode(arg, "xyz") for arg in call.arguments]
        inner = A.FunctionCallNode(
            call.function, xyz, source_location=call.source_location
        )
        call.function = call.name = A.IdentifierNode(type_spelling(vector))
        call.arguments = [inner, A.LiteralNode(0.0, scalar)]


class _CheckedValues(ShapeWalker):
    infers_locals = True
    fixed_vector_calls = _BITFIELD_ARITIES

    def __init__(self, program, target, entry_point, lowering):
        super().__init__(program, target)
        self.function = None
        self.lowering = lowering
        self.arithmetic = {}
        self.four_lane_products = {}
        self.operator_relations = set()
        self.matrix_results = {}
        self.skip = entry_dropped_function_ids(program, entry_point)
        self.signatures = {}
        self.shared_names = set()
        math_overloads = {}
        for function in iter_functions(program):
            if function.name in _MATH_COUNTS:
                math_overloads.setdefault(function.name, []).append(function)
            elif function.name not in BUILTIN_FUNCTION_NAMES:
                self.signatures.setdefault(function.name, []).append(function)
        self.math_counts = {
            name: _accepted_counts(functions)
            for name, functions in math_overloads.items()
        }

    def run(self, function, stage):
        if id(function) not in self.skip:
            self.arithmetic.clear()
            self.matrix_results.clear()
            self.function = function
            result = type_from_node(function.return_type)
            self.result = (
                _component_shape(result)
                if result
                else declared_shape(function.return_type)
            )
            try:
                super().run(function, stage)
            except InvalidSwizzleError:
                # A malformed stage input can make a valid component look
                # missing. Report the interface error first, for example a
                # float2 SV_DomainLocation on a triangular patch.
                if (
                    self.target == "slang"
                    and stage is not None
                    and stage.entry_point is function
                    and function.parameters
                ):
                    from ..codegen.slang_codegen import SlangCodeGen

                    validator = SlangCodeGen()
                    validator.validate_slang_stage_parameter_semantics(
                        validator.get_stage_name(stage.stage),
                        function.parameters,
                        function=function,
                    )
                raise

    def _vector(self, value):
        source = self._operand(value)
        return source if source and source.lanes > 1 else None

    def _operand(self, value):
        if self.four_lane_products and isinstance(value, A.FunctionCallNode):
            # A nested cross can supply a four-lane operand to its parent.
            product_type = self.four_lane_products.get(value)
            if product_type is not None:
                return product_type
        if isinstance(value, A.BinaryOpNode):
            shape = self.matrix_results.get(value)
            if shape is not None:
                return type_from_name(shape[-1]) if shape[0] == "vector" else None
            cached = self.arithmetic.pop(value, None)
            if cached:
                return cached
        source = self.scope.infer_certain(value)
        if not source or source.lanes == 1:
            return source
        # Comparisons can yield a scalar or a mask depending on the target.
        # Explicit boolean constructors can also be parsed as calls. For a
        # call, value_shape requires a known constructor or declared result.
        if source.kind == "b" and not isinstance(
            value, (A.ConstructorNode, A.IdentifierNode, A.FunctionCallNode)
        ):
            return None
        # Library results can take their width from context. For example,
        # imageLoad into a vec2 may select the leading two components.
        shape = self.value_shape(value)
        return source if shape and shape[0] == "vector" else None

    def _conversion(self, destination, value, where):
        if destination is None or value is None:
            return
        source = self._known_shape(value)
        if source and source[0] != "scalar" and source[:-1] != destination[:-1]:
            raise InvalidConversionError(
                value, source[-1], destination[-1], where, self.target
            )

    def check_declaration(self, node, declared_type, value):
        # Keep the existing shape diagnostic for vector and matrix declarations.
        super().check_declaration(node, declared_type, value)
        if self.function is None:
            self._walk(value)
        destination = type_from_node(declared_type)
        if destination and destination.lanes == 1:
            self._conversion(
                _component_shape(destination), value, f"in initializer of '{node.name}'"
            )

    def visit(self, node):
        if isinstance(node, A.ReturnNode):
            self._conversion(
                self.result, node.value, f"in return from '{self.function.name}'"
            )
        elif isinstance(node, A.AssignmentNode) and node.operator in _ASSIGNMENTS:
            self._check_swizzle(node.target, writing=True)
            if node.operator in {"*=", "+=", "-=", "/="}:
                # A compound assignment stores the result of the operation.
                # For example, v *= m can produce a vector of the original width.
                if self._check_matrix_operands(node):
                    return
            destination = self.scope.infer_certain(node.target)
            self._conversion(
                (
                    _component_shape(destination)
                    if destination
                    else self._matrix_shape(node.target)
                ),
                node.value,
                "in assignment",
            )
        elif isinstance(node, (A.MemberAccessNode, A.SwizzleNode)):
            self._check_swizzle(node)
        elif isinstance(node, A.UnaryOpNode) and node.op in {"++", "--"}:
            self._check_swizzle(node.operand, writing=True)
        elif isinstance(node, A.BinaryOpNode) and node.operator in _COMPONENT_OPS:
            self._check_arithmetic(node)
        elif isinstance(node, A.TernaryOpNode):
            # A scalar may broadcast to the other arm's width. Do not select
            # a common width for two known, incompatible aggregate values.
            left = self._known_shape(node.true_expr)
            if left is not None and left[0] != "scalar":
                self._conversion(left, node.false_expr, "in conditional expression")
        elif isinstance(node, A.ConstructorNode):
            if len(node.arguments or ()) > 1 and not node.named_arguments:
                self._check_constructor(node, type_from_node(node.constructor_type))
        elif isinstance(node, A.FunctionCallNode):
            self._check_arguments(node)
        elif isinstance(node, _CONTROL_STATEMENTS):
            # A branch or loop takes one path. Vector masks are valid in
            # component-wise selections, or after a reduction such as any().
            self._conversion(
                _component_shape(BOOL), node.condition, "as a control-flow condition"
            )

    def _repeated_write(self, value, positions):
        # point.xxy.xy writes x twice, but point.xxy.xz writes x and y.
        # Follow only selectors on vectors. A field named rr can itself
        # hold a vector whose two components are independent.
        if len(positions) < 2:
            return False
        while len(set(positions)) == len(positions):
            base, selector = _swizzle_parts(value)
            inner = _positions(selector)
            if not inner or max(positions) >= len(inner) or not self._vector(base):
                return False
            positions = [inner[p] for p in positions]
            value = base
        return True

    def _check_swizzle(self, node, *, writing=False):
        value, selector = _swizzle_parts(node)
        if (
            not isinstance(selector, str)
            or not selector
            or not _SWIZZLE_LETTERS.issuperset(selector)
        ):
            return
        positions = _positions(selector)
        if writing:
            if not positions or not self._repeated_write(value, positions):
                return
            reason = "repeated-write"
        elif positions is None:
            reason = "too-many-components" if len(selector) > 4 else "mixed-components"
        elif max(positions) < 2:
            return
        else:
            reason = "out-of-range"
        # Struct fields can have any of these names. Only a known vector
        # width establishes a violation, even for an apparent swizzle.
        vector = self._vector(value)
        if vector and (reason != "out-of-range" or max(positions) >= vector.lanes):
            raise InvalidSwizzleError(node, selector, vector, reason, self.target)

    def _check_matrix_operands(self, node):
        # Component inference alone cannot represent a rectangular matrix.
        # The walker visits children first, so use the known dimensions of
        # inner products instead of walking the whole chain for each operand.
        assignment = isinstance(node, A.AssignmentNode)
        first, second = (
            (node.target, node.value) if assignment else (node.left, node.right)
        )
        left = self.matrix_results.get(first) or self.value_shape(first)
        right = self.matrix_results.get(second) or self.value_shape(second)
        if left is None or right is None or "matrix" not in (left[0], right[0]):
            return False
        shape = arithmetic_result_shape(node.operator.removesuffix("="), left, right)
        if shape is None:
            # WGSL already diagnoses mismatched matrices in its column-wise
            # division helpers. Keep that refusal for both public entry points.
            if (
                self.target == "wgsl"
                and node.operator in {"/", "/="}
                and left[0] == right[0] == "matrix"
            ):
                raise WGSLRefusal.matrix_operands(node.operator)
            raise MatrixOperandError(node, left, right, self.target)
        if assignment:
            if shape[:-1] != left[:-1]:
                raise MatrixOperandError(node, left, right, self.target, result=shape)
        else:
            self.matrix_results[node] = shape
        return True

    def _check_arithmetic(self, node):
        # The component types settle vector arithmetic and broadcasts.
        # A matrix has no component type here, even when its shape is known.
        left, right = self._operand(node.left), self._operand(node.right)
        if not left or not right:
            if node.operator in {"*", "+", "-", "/"}:
                self._check_matrix_operands(node)
            return
        if left.lanes != right.lanes and min(left.lanes, right.lanes) > 1:
            raise InvalidConversionError(
                node.right, right, left, f"in '{node.operator}' expression", self.target
            )
        # The walk visits children first. Reuse their checked result instead
        # of inferring an increasingly long chain of sums at each '+'.
        result = component_result(node.operator, left, right)
        if result and result.kind != "b":
            self.arithmetic[node] = result

    def _target_reports_width(self, name, first, second):
        # These generators already reject mismatches with the original operand
        # spellings, target profile or capability. The standalone checker has
        # no generator, even if a backend was specified for name resolution.
        if not self.lowering:
            return False
        if name == "ldexp":
            return (
                self.target in {"cuda", "hip"}
                and first.kind == "f"
                and second.kind in {"i", "u"}
            )
        if name == "fmod":
            return (
                self.target in {"opengl", "webgl"} and first.kind == second.kind == "f"
            )
        return (
            name in {"min", "max"}
            and first.kind == second.kind == "b"
            and self.target in {"directx", "opengl", "webgl"}
        )

    def _check_cross(self, call):
        # Unlike a component-wise operation, cross cannot broadcast a scalar.
        previous = None
        for position, argument in enumerate(call.arguments, 1):
            shape = self._known_shape(argument)
            if shape is None:
                continue
            widths = (previous.lanes,) if previous else (3, 4)
            if shape[0] != "vector" or shape[1] not in widths:
                raise InvalidArgumentError(
                    call,
                    "cross",
                    shape[-1],
                    position,
                    self.target,
                    expected_lanes=previous.lanes if previous else None,
                    expected="a vector with 3 or 4 components",
                )
            value = shape[-1]
            if (
                value == previous
                and value.lanes == 4
                and value.kind == "f"
                and value.bits in (32, 64)
            ):
                self.four_lane_products[call] = value
            previous = value

    def _check_geometric_arguments(self, call, name):
        # Some targets broadcast scalars in dot, distance and faceforward.
        # reflect and refract require matching incident and normal shapes.
        width = None
        for position, argument in enumerate(call.arguments, 1):
            shape = self._known_shape(argument)
            if shape is None:
                continue
            if shape[0] == "scalar" and name in {"dot", "distance", "faceforward"}:
                continue
            if name == "refract" and position == 3:
                width = 1
            if shape[0] == "matrix" or (width is not None and shape[1] != width):
                raise InvalidArgumentError(
                    call,
                    name,
                    shape[-1],
                    position,
                    self.target,
                    expected_lanes=width,
                    expected="a scalar or vector",
                )
            width = shape[1]

    def _check_relation(self, node, name):
        left, right = map(self._operand, node.arguments)
        if not left or not right:
            return
        if left.lanes != right.lanes and min(left.lanes, right.lanes) > 1:
            raise InvalidArgumentError(
                node, name, right, 2, self.target, expected_lanes=left.lanes
            )
        # The named built-ins take matching vectors. The target's binary
        # operators also handle scalar comparisons and numeric promotions.
        if (
            self.lowering
            and self.target in {"opengl", "webgl", "rust"}
            and (left.lanes == 1 or left != right)
        ):
            self.operator_relations.add(node)

    def _fixed_bit_width(self, value):
        """Follow component operations only as far as a fixed-width value.

        An integer vector from imageLoad can still take its width from
        context, including inside a call such as abs(imageLoad(...)).
        """
        if isinstance(value, A.FunctionCallNode):
            name = call_name(value)
            if (
                name not in _BIT_COMPONENT_CALLS
                or name in self.scope.functions
                or name in self.scope.structs
                or self.scope.is_declared(name)
                or value.generic_args
                or not value.arguments
            ):
                return False
            operands = value.arguments
        elif isinstance(value, A.BinaryOpNode) and value.op in _COMPONENT_OPS:
            operands = value.left, value.right
        elif isinstance(value, A.UnaryOpNode):
            operands = (value.operand,)
        elif isinstance(value, A.TernaryOpNode):
            operands = value.condition, value.true_expr, value.false_expr
        elif isinstance(value, (A.MemberAccessNode, A.SwizzleNode)):
            base, _ = _swizzle_parts(value)
            operands = (base,)
        else:
            return False
        return all(
            self._known_shape(operand) or self._fixed_bit_width(operand)
            for operand in operands
        )

    def _check_bit_arguments(self, call, name):
        # Only the bit field operations have a shared offset and count.
        operands = 2 if name == "bitfieldInsert" else 1
        values = []
        for position, argument in enumerate(call.arguments, 1):
            shape = self._known_shape(argument)
            # Calls such as sin(v) may have no context-independent width
            # here. A floating-point or boolean result still cannot supply bits.
            value = shape[-1] if shape else self.scope.infer_certain(argument)
            if (
                not shape
                and value is not None
                and value.kind in {"i", "u"}
                and value.lanes > 1
                and (name == "bitfieldInsert" or position > operands)
                and self._fixed_bit_width(argument)
            ):
                shape = _component_shape(value)
            if shape and position > operands and shape[0] != "scalar":
                raise InvalidArgumentError(
                    call,
                    name,
                    value,
                    position,
                    self.target,
                    expected="a scalar integer",
                )
            if value is not None and (
                isinstance(value, str) or value.kind not in {"i", "u"}
            ):
                if self.target == "metal" and name in {"findLSB", "findMSB"}:
                    from ..codegen.metal_bit_scans import invalid_bit_scan_operand
                    from ..codegen.metal_refusals import MetalLoweringRefused

                    raise MetalLoweringRefused(
                        [invalid_bit_scan_operand(name, _type_name(value))]
                    )
                expected = (
                    "a scalar integer"
                    if position > operands
                    else "a scalar or vector of integers"
                )
                raise InvalidArgumentError(
                    call, name, value, position, self.target, expected=expected
                )
            if position <= operands:
                values.append(value if shape else None)
        if len(values) != 2 or not all(values):
            return
        base, insert = values
        if min(base.lanes, insert.lanes) > 1 and base.lanes != insert.lanes:
            raise InvalidArgumentError(
                call, name, insert, 2, self.target, expected_lanes=base.lanes
            )
        if not self.lowering:
            return
        vector = bitfield_broadcast_type(base, insert)
        spelling = type_spelling(vector) if vector else None
        if spelling is None:
            return
        # Casting both operands to the type of a scalar base can silently
        # discard all but the first field. Convert once per operand.
        for index, value in enumerate(values):
            if value != vector:
                arg = call.arguments[index]
                call.arguments[index] = A.FunctionCallNode(
                    A.IdentifierNode(spelling),
                    [arg],
                    source_location=arg.source_location,
                )

    def _check_vector_widths(self, call, name):
        # Only constrain known vector widths. Scalar broadcasts and results
        # whose width is selected by the surrounding expression stay implicit.
        previous = None
        for position, argument in enumerate(call.arguments, 1):
            value = self._vector(argument)
            if value is None:
                continue
            width = previous.lanes if previous is not None else None
            if width is not None and width != value.lanes:
                if previous is not None and self._target_reports_width(
                    name, previous, value
                ):
                    return
                raise InvalidArgumentError(
                    call, name, value, position, self.target, expected_lanes=width
                )
            previous = value

    def _matrix_shape(self, value):
        shape = self.matrix_results.get(value) or self.value_shape(value)
        return shape if shape and shape[0] == "matrix" else None

    def _known_shape(self, value):
        """Dimensions and diagnostic type. Matrices have a spelling in place of a HubType."""
        component = self._operand(value)
        return _component_shape(component) if component else self._matrix_shape(value)

    def _check_matrix_arguments(self, call, name):
        # The walker visits children first. A product of rectangular
        # matrices can be square, including inside another built-in call.
        shapes = [
            self.matrix_results.get(arg) or self.value_shape(arg)
            for arg in call.arguments
        ]
        first = shapes[0]
        for position, shape in enumerate(shapes, 1):
            if shape is None:
                continue
            if name == "outerProduct":
                # The two vectors determine independent dimensions.
                if shape[0] == "vector":
                    continue
                expected = "a vector"
            elif name in {"inverse", "determinant"}:
                if shape[0] == "matrix" and shape[1] == shape[2]:
                    continue
                expected = "a square matrix"
            elif shape[0] != "matrix":
                expected = "a matrix"
            elif name == "matrixCompMult" and first and first[:-1] != shape[:-1]:
                expected = first[-1]
            else:
                continue
            raise InvalidArgumentError(
                call, name, shape[-1], position, self.target, expected=expected
            )

        if None in shapes:
            return
        if name == "determinant":
            self.matrix_results[call] = ("scalar", 1, "scalar")
            return
        spelling = crossgl_matrix_function_type(name, shapes, lambda shape: shape[-1])
        if spelling is not None:
            _, columns, rows = crossgl_matrix_shape(spelling)
            self.matrix_results[call] = ("matrix", columns, rows, spelling)

    def _check_constructor(self, call, vector):
        if not vector or vector.lanes < 2:
            return
        # The last argument may be a wider vector. Only reject an
        # argument that cannot contribute even its first component.
        remaining = vector.lanes
        for position, argument in enumerate(call.arguments, 1):
            if remaining <= 0:
                raise ExtraConstructorArgumentError(call, vector, position, self.target)
            if position == len(call.arguments):
                return
            operand = self._operand(argument)
            if operand is None:
                return
            remaining -= operand.lanes

    def _check_arguments(self, call):
        name = call_name(call)
        accepted = _MATH_COUNTS.get(name)
        if accepted:
            if (
                name not in self.scope.structs
                and not self.scope.is_declared(name)
                and not call.generic_args
            ):
                count = len(call.arguments or ())
                if name in self.scope.functions:
                    user = self.math_counts.get(name)
                    # A template or a user function with this arity may take
                    # different shapes from the built-in, e.g. scalar dot.
                    if user is None or count in user:
                        return
                    if count not in accepted:
                        raise ArgumentCountError(
                            call, name, user.union(accepted), self.target
                        )
                    self.shared_names.add(name)
                if count not in accepted:
                    raise _argument_count_error(call, name, accepted, self.target)
                if name == "cross":
                    self._check_cross(call)
                elif name in _BITFIELD_ARITIES or name in _UNARY_BIT_FUNCTIONS:
                    self._check_bit_arguments(call, name)
                elif name in _GEOMETRIC_ARITIES:
                    self._check_geometric_arguments(call, name)
                elif count == 2 and name in VECTOR_RELATION_ARITIES:
                    self._check_relation(call, name)
                elif count == _MATCHED_VECTOR_ARITIES.get(name):
                    self._check_vector_widths(call, name)
                elif name in _MATRIX_COUNTS:
                    self._check_matrix_arguments(call, name)
            return
        if (
            len(call.arguments or ()) > 1
            and not call.generic_args
            and name not in self.scope.functions
            and name not in self.scope.structs
            and not self.scope.is_declared(name)
        ):
            self._check_constructor(call, type_from_name(name))
        overloads = self.signatures.get(name)
        if (
            not overloads
            or name in self.scope.structs
            or self.scope.is_declared(name)
            or call.generic_args
        ):
            return
        # Only compare overloads which can take the supplied arguments. A generic
        # or an unresolved parameter may still accept the call.
        count = len(call.arguments or ())
        candidates = []
        for function in overloads:
            params = function.parameters or []
            # Vulkan storage-buffer inlining aligns the parameters with a
            # subsequence of the arguments. A generated call may also pass
            # scratch locals that have no parameter of their own.
            if (
                count > len(params)
                and self.target == "vulkan"
                and _may_pass_buffer_scratch(self.scope, params, call.arguments)
            ):
                return
            if count <= len(params) and all(
                getattr(p, "default_value", None) is not None for p in params[count:]
            ):
                if function.generic_params:
                    return
                candidates.append(params)
        if not candidates:
            accepted = _accepted_counts(overloads)
            if accepted is not None:
                raise ArgumentCountError(call, name, accepted, self.target)
            return
        for index, argument in enumerate(call.arguments or ()):
            shape = self._known_shape(argument)
            if shape is None:
                continue
            remaining = []
            for params in candidates:
                declared = parameter_type(params[index])
                if isinstance(declared, A.ReferenceType):
                    declared = declared.referenced_type
                wanted = declared_shape(declared)
                # Scalars can broadcast to a vector. Matrix parameters still
                # require a matching shape or an explicit constructor.
                if (
                    wanted is None
                    or wanted[:-1] == shape[:-1]
                    or (shape[0] == "scalar" and wanted[0] == "vector")
                ):
                    remaining.append(params)
            if not remaining:
                raise InvalidArgumentError(
                    call, name, shape[-1], index + 1, self.target
                )
            candidates = remaining
