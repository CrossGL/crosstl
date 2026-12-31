"""Import Slang matrices with CrossGL's column-by-row meaning (ADR 0004).

Slang matrices follow HLSL: ``floatRxC`` has R rows and C columns, ``m[i]`` is row ``i``, constructors and
initializer lists fill rows, ``m._mRC`` (zero-based) and ``m._RC`` (one-based) name element (R, C), ``*`` between
two matrices is componentwise and ``mul`` is the linear-algebra product. CrossGL follows GLSL, so the same matrix
is ``matCxR``: C columns of R components, ``m[c][r]`` is element (r, c), constructors fill columns and ``*`` is the
linear-algebra product.

The importer keeps the HLSL importer's convention (:mod:`crosstl.backend.DirectX.hlsl_matrix_import`): the CrossGL
value is the Slang matrix itself. Constructors and initializer lists are re-listed column by column, ``m[i][j]``
becomes ``m[j][i]``, a row read becomes ``transpose(m)[i]``, a row write writes its components
(:mod:`crosstl.backend.matrix_component_writes`) or, used as a value, calls a generated setter, and ``*`` of two
matrices becomes ``matrixCompMult``, so ``mul(a, b)`` is the CrossGL ``a * b``. Slang's default ``column_major``
layout stores the C columns of a ``floatRxC`` as CrossGL stores those of ``matCxR``; ``row_major`` and
``column_major`` declarations are carried as ``@ row_major`` and ``@ column_major``.

Expressions whose matrix shape the importer cannot determine keep their spelling. Matrix constructs it cannot write
faithfully (a conversion from a value of unknown type, a value written through a multi-component swizzle, a struct
initializer list with a matrix member) raise :class:`SlangImportRefused`.
"""

from __future__ import annotations

import re

from ...translator.semantics.slang_traversal import TRAVERSAL_QUERIES
from ..common_ast import (
    ArrayAccessNode,
    AssignmentNode,
    BinaryOpNode,
    CastNode,
    FunctionCallNode,
    InitializerListNode,
    MemberAccessNode,
    MethodCallNode,
    TernaryOpNode,
    UnaryOpNode,
    VariableNode,
    VectorConstructorNode,
)
from ..DirectX.hlsl_matrix_import import (
    RAYTRACING_MATRIX_INTRINSICS,
    crossgl_matrix_type_name,
)
from ..import_refusals import SlangImportRefused
from ..matrix_component_writes import identifier_names, matrix_component_write
from .slang_expression_types import OTHER_SCALAR_FUNCTIONS, SAME_TYPE_FUNCTIONS
from .slang_pointers import pointee
from .slang_type_names import matrix_parts, vector_parts
from .slang_value_casts import (
    UNSIGNED_BIT_QUERIES,
    integer_result_type,
)

_MATRIX_SCALARS = ("float", "half", "float16_t", "double", "int", "uint", "bool")
# The element types for which a product with one is the number itself.
_FLOATING_MATRIX_SCALARS = frozenset({"float", "half", "float16_t", "double"})
_MATRIX_TYPE = re.compile(r"(float16_t|float|half|double|int|uint|bool)([1-4])x([1-4])")
_MATRIX_BUFFER = re.compile(
    r"(\w*(?:Buffer|ParameterBlock)<)((?:float16_t|float|half|double|int|uint|bool)([1-4])x([1-4]))((?:\[\d+\])*>)"
)
_SCALAR_TYPE = re.compile(
    r"float|half|double|int|uint|bool|(?:u?int|float)(?:8|16|32|64)_t|min1[06]float|min1[26]int|min16uint"
)
_VECTOR_TYPE = re.compile(rf"({_SCALAR_TYPE.pattern})([1-4])")
_TEXTURE_TYPE = re.compile(
    r"(?:RW|RasterizerOrdered|WO|Feedback)?(?:Texture\w*|Buffer|Sampler\d\w*|SamplerCube\w*)"
)
_TEXTURE_READS = re.compile(
    r"(?:Load|Sample)(?:Level|Bias|Grad)?|Gather(?:Red|Green|Blue|Alpha)?"
)
_WORD_INTEGER = re.compile(r"u?int(?:8|16|64)_t")
_ZERO_BASED_ELEMENTS = re.compile(r"(?:_m[0-3][0-3])+")
_ONE_BASED_ELEMENTS = re.compile(r"(?:_[1-4][1-4])+")
_BOOL_LITERALS = frozenset({"true", "false"})
_ARITHMETIC_OPERATORS = frozenset({"+", "-", "*", "/", "%"})
_COMPARISON_OPERATORS = frozenset({"==", "!=", "<", "<=", ">", ">="})
_LOGICAL_OPERATORS = frozenset({"&&", "||"})
_BUFFER_ELEMENT_RESOURCES = frozenset({"StructuredBuffer", "RWStructuredBuffer"})
# The matrices a hit shader reads: HLSL's, and the two end points (rows) of a linear swept sphere with their radii.
_HIT_MATRIX_FUNCTIONS = {
    **RAYTRACING_MATRIX_INTRINSICS,
    "GetLssPositionsAndRadii": "float2x4",
}
_FOUR_COMPONENT_RESULTS = {
    "dst": "float4",
    "lit": "float4",
    "WaveActiveBallot": "uint4",
    "WaveMatch": "uint4",
}
# Componentwise intrinsics: the result has the shape of their matrix (or widest) argument.
_ELEMENTWISE_INTRINSICS = SAME_TYPE_FUNCTIONS | frozenset(
    {
        "abs",
        "acos",
        "asin",
        "atan",
        "atan2",
        "ceil",
        "clamp",
        "cos",
        "cosh",
        "degrees",
        "exp",
        "exp2",
        "floor",
        "fmod",
        "frac",
        "lerp",
        "log",
        "log10",
        "log2",
        "mad",
        "max",
        "min",
        "pow",
        "radians",
        "round",
        "rsqrt",
        "saturate",
        "sin",
        "sinh",
        "smoothstep",
        "sqrt",
        "step",
        "tan",
        "tanh",
        "trunc",
    }
)
_SCALAR_RESULT_INTRINSICS = frozenset({"dot", "length", "distance", "determinant"})


def _refuse(reason):
    raise SlangImportRefused([reason])


def _literal_scalar_type(text):
    """Scalar type of a Slang literal token, ``None`` when ``text`` is not a literal."""
    if text in _BOOL_LITERALS:
        return "bool"
    if not text or not (text[0].isdigit() or text[0] == "."):
        return None
    lowered = text.lower()
    if lowered.startswith("0x"):
        return "uint" if lowered.endswith("u") else "int"
    if any(marker in lowered for marker in (".", "e")) or lowered.endswith(
        ("f", "h", "l")
    ):
        return "double" if lowered.endswith("l") else "float"
    return "uint" if lowered.endswith("u") else "int"


class SlangMatrixImportMixin:
    """Matrix lowerings of :class:`SlangToCrossGLConverter`."""

    # ------------------------------------------------------------- state

    def reset_matrix_import_state(self, ast, structs):
        """Collect the array ranks and return types the shape analysis needs; forget earlier setters."""
        self.matrix_row_setters = {}
        self.matrix_inferred_scopes = [{}]
        self.matrix_method_return_types = {}
        self.matrix_source_names = identifier_names(ast)
        self.matrix_struct_member_ranks = {}
        for struct in structs:
            self._collect_matrix_member_ranks(struct)
            self._collect_method_return_types(struct)
        for cbuffer in getattr(ast, "cbuffers", []) or []:
            self._collect_matrix_member_ranks(cbuffer)
        global_ranks = {}
        self.matrix_cbuffer_member_types = {}
        for node in getattr(ast, "global_vars", []) or []:
            declaration = node.left if isinstance(node, AssignmentNode) else node
            name = getattr(declaration, "name", None)
            if name is not None:
                global_ranks[name] = len(
                    getattr(declaration, "array_sizes", None) or []
                )
        for cbuffer in getattr(ast, "cbuffers", []) or []:
            for instance in getattr(cbuffer, "instances", []) or []:
                name = getattr(instance, "name", None)
                if name is not None:
                    global_ranks[name] = len(
                        getattr(instance, "array_sizes", None) or []
                    )
            if getattr(cbuffer, "instances", None):
                continue
            for member in getattr(cbuffer, "members", []) or []:
                name = getattr(member, "name", None)
                if name is not None and getattr(member, "vtype", None):
                    self.matrix_cbuffer_member_types[name] = (
                        member.vtype,
                        len(getattr(member, "array_sizes", None) or []),
                    )
        self.matrix_rank_scopes = [global_ranks]
        returns = {}
        for function in getattr(ast, "functions", []) or []:
            name = getattr(function, "name", None)
            if name is not None:
                returns.setdefault(name, set()).add(
                    str(getattr(function, "return_type", None) or "")
                )
        self.matrix_function_return_types = returns

    def _collect_matrix_member_ranks(self, struct):
        name = getattr(struct, "name", None)
        if name is None:
            return
        ranks = self.matrix_struct_member_ranks.setdefault(name, {})
        for member in getattr(struct, "members", []) or []:
            member_name = getattr(member, "name", None)
            if member_name is not None:
                ranks[member_name] = len(getattr(member, "array_sizes", None) or [])
        for nested in getattr(struct, "structs", []) or []:
            self._collect_matrix_member_ranks(nested)

    def _collect_method_return_types(self, struct):
        for method in getattr(struct, "methods", None) or []:
            types = self.matrix_method_return_types.setdefault(
                (struct.name, method.name), set()
            )
            types.add(str(getattr(method, "return_type", None) or ""))
        for nested in getattr(struct, "structs", []) or []:
            self._collect_method_return_types(nested)

    def push_matrix_rank_scope(self, params):
        scope = {}
        for param in params or []:
            name = getattr(param, "name", None)
            if name is not None:
                scope[name] = len(getattr(param, "array_sizes", None) or [])
        self.matrix_rank_scopes.append(scope)
        self.matrix_inferred_scopes.append({})

    def pop_matrix_rank_scope(self):
        if len(self.matrix_rank_scopes) > 1:
            self.matrix_rank_scopes.pop()
            self.matrix_inferred_scopes.pop()

    def record_matrix_rank(self, node):
        name = getattr(node, "name", None)
        if name is not None:
            self.matrix_rank_scopes[-1][name] = len(
                getattr(node, "array_sizes", None) or []
            )

    def record_inferred_matrix_type(self, node):
        """Give ``let m = <matrix>`` and ``var m = <matrix>`` the matrix type of their initializer.

        The type of any other initializer is kept for :meth:`matrix_value_type` alone.
        """
        target = node.left
        if not (
            isinstance(target, VariableNode)
            and target.vtype in {"let", "var"}
            and target.name is not None
        ):
            return
        typed = self.matrix_value_type(node.right)
        if typed is not None and not typed[1] and self.slang_matrix_shape(typed[0]):
            self.variable_type_scopes[-1][target.name] = typed[0]
        elif typed is not None:
            self.matrix_inferred_scopes[-1][target.name] = typed

    def _variable_rank(self, name):
        for scope in reversed(self.matrix_rank_scopes):
            if name in scope:
                return scope[name]
        return 0

    # ------------------------------------------------------------ shapes

    def slang_matrix_shape(self, type_name):
        """``(scalar, rows, cols)`` of a Slang matrix type with two to four rows and columns, else ``None``."""
        if not type_name:
            return None
        text = self.resolve_type_alias(type_name)
        if text == "matrix":
            return "float", 4, 4
        if text.startswith("matrix<") and text.endswith(">"):
            args = [str(arg).strip() for arg in self.generic_type_arguments(text)]
            if len(args) != 3 or args[1] not in "1234" or args[2] not in "1234":
                return None
            scalar, rows, cols = (
                self.resolve_type_alias(args[0]),
                int(args[1]),
                int(args[2]),
            )
        else:
            match = _MATRIX_TYPE.fullmatch(text)
            if match is None:
                return None
            scalar, rows, cols = (
                match.group(1),
                int(match.group(2)),
                int(match.group(3)),
            )
        if scalar not in _MATRIX_SCALARS or not (2 <= rows <= 4 and 2 <= cols <= 4):
            return None
        return scalar, rows, cols

    def map_matrix_elements(self, type_name):
        """``type_name`` with the matrix a buffer holds spelled as CrossGL's ``matCxR``.

        ``RWStructuredBuffer<float3x4>`` holds 3 rows of 4 columns, a name CrossGL refuses because Metal reads it as
        3 columns. Square matrices have one shape under either name; a square half matrix has CrossGL's name too.
        """
        match = _MATRIX_BUFFER.fullmatch(str(type_name))
        if match is None:
            return type_name
        square = match.group(3) == match.group(4)
        if square and not match.group(2).startswith(("half", "float16_t")):
            return type_name
        return f"{match.group(1)}{self.map_slang_matrix_type(match.group(2))}{match.group(5)}"

    def map_slang_matrix_type(self, type_name):
        """CrossGL spelling of a Slang matrix type, ``None`` for other types."""
        shape = self.slang_matrix_shape(type_name)
        if shape is not None:
            return crossgl_matrix_type_name(*shape)
        name = self.resolve_type_alias(type_name)
        parts = matrix_parts(name)
        if parts is not None and _WORD_INTEGER.fullmatch(parts[0]):
            raise SlangImportRefused(
                [
                    f"Slang type {name}: CrossGL's integer matrices hold 32-bit numbers only"
                ]
            )
        return None

    def matrix_shape(self, expr):
        """Matrix shape of the value of ``expr``; ``None`` for non-matrices, arrays and unknown types."""
        typed = self.matrix_value_type(expr)
        if typed is None or typed[1]:
            return None
        return self.slang_matrix_shape(typed[0])

    def matrix_value_type(self, expr):
        """``(Slang type, remaining array rank)`` of the value of ``expr``, ``None`` when unknown."""
        typed = self._value_type(expr)
        if typed is None:
            return None
        name = "".join(vector_parts(self.resolve_type_alias(typed[0])) or ())
        return (name, typed[1]) if _VECTOR_TYPE.fullmatch(name) else typed

    def _value_type(self, expr):
        if isinstance(expr, str):
            scalar = _literal_scalar_type(expr)
            return None if scalar is None else (scalar, 0)
        if isinstance(expr, VariableNode):
            if expr.vtype:
                return expr.vtype, len(getattr(expr, "array_sizes", None) or [])
            vtype = self.lookup_variable_type(expr.name)
            if vtype in {"let", "var"}:
                for scope in reversed(self.matrix_inferred_scopes):
                    if expr.name in scope:
                        return scope[expr.name]
                return None
            if vtype:
                return vtype, self._variable_rank(expr.name)
            if expr.name in _BOOL_LITERALS:
                return "bool", 0
            return self.matrix_cbuffer_member_types.get(expr.name)
        if isinstance(expr, MemberAccessNode):
            return self._member_value_type(expr)
        if isinstance(expr, ArrayAccessNode):
            return self._element_value_type(expr)
        if isinstance(expr, MethodCallNode):
            return self._method_value_type(expr)
        if isinstance(expr, VectorConstructorNode):
            return expr.type_name, 0
        if isinstance(expr, CastNode):
            return expr.target_type, 0
        if isinstance(expr, FunctionCallNode) and isinstance(expr.name, str):
            return self._call_value_type(expr)
        if isinstance(expr, BinaryOpNode):
            return self._binary_value_type(expr)
        if isinstance(expr, UnaryOpNode):
            typed = self.matrix_value_type(expr.operand)
            if expr.op == "!":
                return self._with_scalar(typed[0] if typed else "", "bool"), 0
            if expr.op == "*" and typed is not None:
                element = pointee(typed[0])
                return None if element is None else (element, 0)
            if expr.op == "&" and typed is not None:
                return f"{typed[0]}*", typed[1]
            return typed
        if isinstance(expr, TernaryOpNode):
            return self._wider_value_type([expr.true_expr, expr.false_expr])
        if isinstance(expr, AssignmentNode):
            return self.matrix_value_type(expr.left)
        return None

    def _wider_value_type(self, choices):
        """The type of a choice between two values: a number takes the shape of the other one."""
        typed = [self.matrix_value_type(choice) for choice in choices]
        for candidate in typed:
            if candidate and not _SCALAR_TYPE.fullmatch(str(candidate[0])):
                return candidate
        return typed[0] or typed[1]

    def _member_value_type(self, expr):
        qualified_name = self.member_access_qualified_name(expr)
        if qualified_name:
            qualified_type = self.lookup_variable_type(qualified_name)
            if qualified_type:
                # A namespaced global such as ``ns.table`` keeps its declared array rank.
                return qualified_type, self._variable_rank(qualified_name)
        owner = self.matrix_value_type(expr.object)
        if owner is None or owner[1]:
            return None
        owner = pointee(owner[0]) or owner[0], 0
        member = expr.member
        shape = self.slang_matrix_shape(owner[0])
        if shape is not None:
            elements = self.matrix_element_members(member)
            if not elements:
                return None
            return self._slang_vector_type(shape[0], len(elements)), 0
        struct_type = self.unwrap_resource_container_type(owner[0])
        members = self.struct_member_types.get(struct_type)
        if members is not None and member in members:
            rank = self.matrix_struct_member_ranks.get(struct_type, {}).get(member, 0)
            return members[member], rank
        if _SCALAR_TYPE.fullmatch(owner[0]) and re.fullmatch(r"x+|r+", member):
            # ``x.xxx`` of a number.
            return self._slang_vector_type(owner[0], len(member)), 0
        swizzled = self.vector_swizzle_type(self.resolve_type_alias(owner[0]), member)
        return None if swizzled is None else (swizzled, 0)

    def _element_value_type(self, expr):
        owner = self.matrix_value_type(expr.array)
        if owner is None:
            return None
        vtype, rank = owner
        if rank:
            return vtype, rank - 1
        element = pointee(vtype)
        if element is not None:
            return element, 0
        base = str(vtype).split("<", 1)[0].strip()
        if base in _BUFFER_ELEMENT_RESOURCES:
            args = self.generic_type_arguments(vtype)
            return (str(args[0]).strip(), 0) if args else None
        if _TEXTURE_TYPE.fullmatch(base):
            return self._texel_type(vtype), 0
        shape = self.slang_matrix_shape(vtype)
        if shape is not None:
            return self._slang_vector_type(shape[0], shape[2]), 0
        vector = _VECTOR_TYPE.fullmatch(str(vtype).strip())
        if vector is not None:
            return vector.group(1), 0
        return None

    def _texel_type(self, texture):
        """What a read of the texture or typed buffer ``texture`` gives."""
        elements = self.generic_type_arguments(texture)
        return str(elements[0]).strip() if elements else "float4"

    def _method_value_type(self, expr):
        """The type that a structure's method returns, or a read of a buffer or texture."""
        owner = self.matrix_value_type(expr.object)
        if owner is None or owner[1]:
            return None
        base = str(owner[0]).split("<", 1)[0].strip()
        returns = self.matrix_method_return_types.get((base, expr.method))
        if returns is not None:
            return (next(iter(returns)), 0) if len(returns) == 1 else None
        method, _, loaded = str(expr.method).removesuffix(">").partition("<")
        if base in _BUFFER_ELEMENT_RESOURCES and method == "Load":
            elements = self.generic_type_arguments(owner[0])
            return (str(elements[0]).strip(), 0) if elements else None
        if base in self.BYTE_ADDRESS_BUFFER_RESOURCE_TYPES:
            if loaded:
                return loaded.strip(), 0
            words = re.fullmatch(r"Load([234]?)", method)
            return None if words is None else (f"uint{words.group(1)}", 0)
        if _TEXTURE_TYPE.fullmatch(base) and _TEXTURE_READS.fullmatch(method):
            element = self._texel_type(owner[0])
            if method.startswith("Gather"):
                return f"{self._slang_scalar_type(element)}4", 0
            return element, 0
        return None

    def _call_value_type(self, expr):
        name, _ = self.canonical_function_call_name(expr.name)
        receiver = self.lookup_variable_type("this")
        returns = self.matrix_method_return_types.get((receiver, expr.name))
        if returns is None and expr.name in self.user_function_names:
            returns = self.matrix_function_return_types.get(expr.name, set())
        if returns is not None:
            return (next(iter(returns)), 0) if len(returns) == 1 else None
        if self.slang_matrix_shape(name) is not None:
            return name, 0
        if name in self.struct_member_types or _SCALAR_TYPE.fullmatch(name):
            return name, 0
        if _VECTOR_TYPE.fullmatch(name):
            return name, 0
        args = list(expr.args or [])
        if name in UNSIGNED_BIT_QUERIES and len(args) == 1:
            result = integer_result_type(self, args[0])
            return (result, 0) if result else None
        if name in TRAVERSAL_QUERIES:
            arity, result = TRAVERSAL_QUERIES[name]
            if len(args) == arity:
                return result, 0
        if not args and name in _HIT_MATRIX_FUNCTIONS:
            return _HIT_MATRIX_FUNCTIONS[name], 0
        if name == "mul" and len(args) == 2:
            left = self.matrix_shape(args[0])
            right = self.matrix_shape(args[1])
            if left is not None and right is not None:
                return f"{left[0]}{left[1]}x{right[2]}", 0
            if left is not None:
                if self.matrix_component_count(args[1]) == 1:
                    return f"{left[0]}{left[1]}x{left[2]}", 0
                return self._slang_vector_type(left[0], left[1]), 0
            if right is not None:
                if self.matrix_component_count(args[0]) == 1:
                    # A product with a scalar keeps the shape of the matrix.
                    return f"{right[0]}{right[1]}x{right[2]}", 0
                return self._slang_vector_type(right[0], right[2]), 0
            if self.multiplies_vectors(args):
                return self._slang_scalar_type(self.matrix_value_type(args[0])[0]), 0
            # A product with a number keeps the vector.
            counts = [self.matrix_component_count(arg) for arg in args]
            if None in counts:
                return None
            return self.matrix_value_type(args[0 if counts[0] > 1 else 1])
        if name == "transpose" and len(args) == 1:
            shape = self.matrix_shape(args[0])
            return None if shape is None else (f"{shape[0]}{shape[2]}x{shape[1]}", 0)
        if name in ("and", "or") and len(args) == 2:
            return self.matrix_value_type(args[0])
        if name == "select" and len(args) == 3:
            return self._wider_value_type(args[1:])
        if name in _FOUR_COMPONENT_RESULTS:
            return _FOUR_COMPONENT_RESULTS[name], 0
        if name == "asdouble" and len(args) == 2:
            return (
                self._with_scalar(
                    (self.matrix_value_type(args[0]) or "?")[0], "double"
                ),
                0,
            )
        if name in OTHER_SCALAR_FUNCTIONS and len(args) == 1:
            typed = self.matrix_value_type(args[0])
            if typed is None or typed[1]:
                return None
            if self.slang_matrix_shape(typed[0]):
                # CrossGL's sign of a matrix has the elements of the matrix.
                return typed if name == "sign" else None
            return self._with_scalar(typed[0], OTHER_SCALAR_FUNCTIONS[name]), 0
        if name in _ELEMENTWISE_INTRINSICS:
            typed = [self.matrix_value_type(arg) for arg in args]
            for candidate in typed:
                if candidate and self.slang_matrix_shape(candidate[0]):
                    return candidate
            for candidate in typed:
                if candidate and _VECTOR_TYPE.fullmatch(str(candidate[0]).strip()):
                    return candidate
            return typed[0] if typed and typed[0] else None
        if name in _SCALAR_RESULT_INTRINSICS and args:
            typed = self.matrix_value_type(args[0])
            return None if typed is None else (self._slang_scalar_type(typed[0]), 0)
        return None

    def _binary_value_type(self, expr):
        if expr.op in _LOGICAL_OPERATORS:
            return "bool", 0
        left = self.matrix_value_type(expr.left)
        right = self.matrix_value_type(expr.right)
        if expr.op in _COMPARISON_OPERATORS:
            for side in (left, right):
                shape = self.slang_matrix_shape(side[0]) if side else None
                if shape is not None:
                    return f"bool{shape[1]}x{shape[2]}", 0
            for side in (left, right):
                vector = _VECTOR_TYPE.fullmatch(str(side[0]).strip()) if side else None
                if vector is not None:
                    return f"bool{vector.group(2)}", 0
            return "bool", 0
        for side in (left, right):
            if side and not side[1] and self.slang_matrix_shape(side[0]):
                return side
        for side in (left, right):
            if side and not side[1] and _VECTOR_TYPE.fullmatch(str(side[0]).strip()):
                return side
        return left or right

    def _slang_vector_type(self, scalar, width):
        return scalar if width == 1 else f"{scalar}{width}"

    def _slang_scalar_type(self, vtype):
        text = str(vtype).strip()
        shape = self.slang_matrix_shape(text)
        if shape is not None:
            return shape[0]
        vector = _VECTOR_TYPE.fullmatch(text)
        return vector.group(1) if vector is not None else text

    def _with_scalar(self, vtype, scalar):
        """``uint3`` for ``float3`` and ``uint``."""
        vector = _VECTOR_TYPE.fullmatch(str(vtype).strip())
        return scalar if vector is None else f"{scalar}{vector.group(2)}"

    def matrix_component_count(self, expr):
        """Scalar component count of a scalar or vector ``expr``; ``None`` for matrices and unknown types."""
        typed = self.matrix_value_type(expr)
        if typed is None or typed[1]:
            return None
        text = str(typed[0]).strip()
        if _SCALAR_TYPE.fullmatch(text):
            return 1
        vector = _VECTOR_TYPE.fullmatch(text)
        return int(vector.group(2)) if vector is not None else None

    def multiplies_vectors(self, args):
        """Whether ``mul`` of the two ``args`` is the dot product of two vectors."""
        types = [self.matrix_value_type(arg) for arg in args]
        return all(
            typed is not None
            and not typed[1]
            and (_VECTOR_TYPE.fullmatch(str(typed[0])) or vector_parts(typed[0]))
            for typed in types
        )

    def matrix_operand_is_pure(self, expr):
        """Whether ``expr`` can be evaluated twice: names, members, literals and side-effect-free indexing."""
        if isinstance(expr, (str, VariableNode)):
            return True
        if isinstance(expr, FunctionCallNode) and expr.name in _MATRIX_SCALARS:
            # ``half(x)`` converts a number.
            return all(self.matrix_operand_is_pure(each) for each in expr.args or [])
        if isinstance(expr, MemberAccessNode):
            return self.matrix_operand_is_pure(expr.object)
        if isinstance(expr, ArrayAccessNode):
            return self.matrix_operand_is_pure(
                expr.array
            ) and self.matrix_operand_is_pure(expr.index)
        if isinstance(expr, BinaryOpNode):
            return self.matrix_operand_is_pure(
                expr.left
            ) and self.matrix_operand_is_pure(expr.right)
        if isinstance(expr, UnaryOpNode):
            return expr.op not in {
                "++",
                "--",
                "PRE_INCREMENT",
                "PRE_DECREMENT",
                "POST_INCREMENT",
                "POST_DECREMENT",
            } and self.matrix_operand_is_pure(expr.operand)
        return False

    # --------------------------------------------------------- rendering

    def _crossgl_vector_type(self, scalar, width):
        if width == 1:
            return self.map_type(scalar)
        return self.map_generic_vector_type(f"vector<{scalar}, {width}>") or (
            f"{scalar}{width}"
        )

    def _postfix_operand(self, expr, is_main):
        rendered = self.generate_expression(expr, is_main)
        if isinstance(expr, (BinaryOpNode, TernaryOpNode, AssignmentNode, UnaryOpNode)):
            return f"({rendered})"
        return rendered

    def matrix_row_access(self, expr):
        """``(matrix, row)`` when ``expr`` is ``m[row]`` on a matrix value ``m``."""
        if not isinstance(expr, ArrayAccessNode):
            return None
        if self.matrix_shape(expr.array) is None:
            return None
        return expr.array, expr.index

    def matrix_index_expression(self, expr, is_main):
        """``m[i][j]`` -> ``m[j][i]`` and the row read ``m[i]`` -> ``transpose(m)[i]``; ``None`` otherwise.

        ``c[0]`` of a ``float1``, which CrossGL reads as ``float``, is ``c``.
        """
        if self.matrix_component_count(expr.array) == 1:
            return self._postfix_operand(expr.array, is_main)
        inner = self.matrix_row_access(expr.array)
        if inner is not None:
            matrix, row = inner
            rendered = self._postfix_operand(matrix, is_main)
            row_text = self.generate_subscript_index(row, is_main)
            column_text = self.generate_subscript_index(expr.index, is_main)
            return f"{rendered}[{column_text}][{row_text}]"
        access = self.matrix_row_access(expr)
        if access is None:
            return None
        matrix, row = access
        rendered = self.generate_expression(matrix, is_main)
        return f"transpose({rendered})[{self.generate_subscript_index(row, is_main)}]"

    def matrix_element_members(self, member):
        """``[(row, col), ...]`` for a ``_mRC`` or ``_RC`` matrix swizzle, else ``None``."""
        if not isinstance(member, str):
            return None
        if _ZERO_BASED_ELEMENTS.fullmatch(member):
            return [
                (int(member[i + 2]), int(member[i + 3]))
                for i in range(0, len(member), 4)
            ]
        if _ONE_BASED_ELEMENTS.fullmatch(member):
            return [
                (int(member[i + 1]) - 1, int(member[i + 2]) - 1)
                for i in range(0, len(member), 3)
            ]
        return None

    def matrix_member_expression(self, expr, is_main):
        """Element swizzles ``m._mRC...`` and single-component swizzles ``m[i].x`` of a row."""
        member, value = expr.member, expr.object
        typed = self.matrix_value_type(value)
        if typed is not None and not typed[1] and pointee(typed[0]):
            value = UnaryOpNode("*", value)
        shape = self.matrix_shape(value)
        elements = self.matrix_element_members(member) if shape else None
        if elements:
            if any(row >= shape[1] or col >= shape[2] for row, col in elements):
                _refuse(
                    f"Slang matrix swizzle .{member} is outside "
                    f"{shape[0]}{shape[1]}x{shape[2]}"
                )
            rendered = self._postfix_operand(value, is_main)
            parts = [f"{rendered}[{col}][{row}]" for row, col in elements]
            if len(parts) == 1:
                return parts[0]
            vector_type = self._crossgl_vector_type(shape[0], len(parts))
            return f"{vector_type}({', '.join(parts)})"
        access = self.matrix_row_access(expr.object)
        if access is None or not isinstance(member, str) or len(member) != 1:
            return None
        column = "xyzw".find(member) if member in "xyzw" else "rgba".find(member)
        if column < 0:
            return None
        matrix, row = access
        rendered = self._postfix_operand(matrix, is_main)
        return f"{rendered}[{column}][{self.generate_subscript_index(row, is_main)}]"

    def matrix_constructor_expression(self, type_name, args, is_main):
        """``floatRxC(...)`` fills rows; render the equal CrossGL ``matCxR`` value, ``None`` for other types."""
        if not isinstance(type_name, str) or type_name in self.user_function_names:
            return None
        shape = self.slang_matrix_shape(type_name)
        if shape is None:
            return None
        args = list(args or [])
        if len(args) == 1:
            return self.matrix_conversion_expression(shape, args[0], is_main)
        reordered = self.column_filled_matrix_expression(shape, args, is_main)
        if reordered is not None:
            return reordered
        rendered = ", ".join(self.generate_expression(arg, is_main) for arg in args)
        return self.row_filled_matrix_expression(shape, rendered)

    def row_filled_matrix_expression(self, shape, rendered):
        """CrossGL value of the Slang matrix whose rows the rendered argument list fills."""
        scalar, rows, cols = shape
        return f"transpose({crossgl_matrix_type_name(scalar, cols, rows)}({rendered}))"

    def column_filled_matrix_expression(self, shape, leaves, is_main):
        """Row-major scalar elements of side-effect-free leaves, re-listed column by column.

        The result stays a constant expression when the elements are, which ``transpose(...)`` is not in GLSL ES
        3.00 or in glslang's global initializers.
        """
        scalar, rows, cols = shape
        if len(leaves) != rows * cols:
            return None
        if any(
            self.matrix_component_count(leaf) != 1
            or not self.matrix_operand_is_pure(leaf)
            for leaf in leaves
        ):
            return None
        rendered = [self.generate_expression(leaf, is_main) for leaf in leaves]
        ordered = [
            rendered[row * cols + col] for col in range(cols) for row in range(rows)
        ]
        return f"{crossgl_matrix_type_name(*shape)}({', '.join(ordered)})"

    def matrix_conversion_expression(self, shape, value, is_main):
        """``(floatRxC)value`` and one-argument constructors: truncate a matrix, splat a scalar, reshape a vector."""
        rendered = self.generate_expression(value, is_main)
        target = crossgl_matrix_type_name(*shape)
        if self.matrix_shape(value) is not None:
            # GLSL keeps the upper-left columns and rows, the elements Slang's truncation keeps.
            return f"{target}({rendered})"
        count = self.matrix_component_count(value)
        if count is not None and count > 1:
            # A vector lists the elements row by row.
            return self.row_filled_matrix_expression(shape, rendered)
        if count is None:
            _refuse(
                f"Slang conversion to {shape[0]}{shape[1]}x{shape[2]} from a value whose "
                "type the importer cannot determine"
            )
        if not self.matrix_operand_is_pure(value):
            if shape[0] in _FLOATING_MATRIX_SCALARS:
                # ``ones * transpose(row)``: each column is ``ones`` times the scalar, which is evaluated once.
                ones, row = (
                    self._crossgl_vector_type(shape[0], lanes) for lanes in shape[1:]
                )
                return f"outerProduct({ones}(1.0), {row}({rendered}))"
            _refuse(
                f"Slang scalar-to-{shape[0]}{shape[1]}x{shape[2]} conversion of an "
                "expression with side effects"
            )
        column_type = self._crossgl_vector_type(shape[0], shape[1])
        columns = ", ".join(f"{column_type}({rendered})" for _ in range(shape[2]))
        return f"{target}({columns})"

    def matrix_cast_expression(self, expr, is_main):
        shape = self.slang_matrix_shape(expr.target_type)
        if shape is None:
            return None
        return self.matrix_conversion_expression(shape, expr.expression, is_main)

    def matrix_initializer_expression(self, declared_type, rank, initializer, is_main):
        """A brace initializer of a Slang matrix (or array of matrices) lists rows; render CrossGL constructors."""
        if not isinstance(initializer, InitializerListNode):
            return None
        shape = self.slang_matrix_shape(declared_type)
        if shape is None:
            self._refuse_struct_matrix_initializer(declared_type)
            return None
        if rank > 1:
            _refuse(
                f"Slang initializer list for a {rank}-dimensional array of "
                f"{shape[0]}{shape[1]}x{shape[2]}"
            )
        if rank == 0:
            return self._matrix_from_leaves(
                shape, self._flatten_initializer(initializer), is_main
            )
        size = shape[1] * shape[2]
        elements = list(initializer.elements or [])
        if elements and all(
            isinstance(element, InitializerListNode)
            or self.matrix_shape(element) is not None
            for element in elements
        ):
            matrices = [
                (
                    self._matrix_from_leaves(
                        shape, self._flatten_initializer(element), is_main
                    )
                    if isinstance(element, InitializerListNode)
                    else self.generate_expression(element, is_main)
                )
                for element in elements
            ]
            return f"{{{', '.join(matrices)}}}"
        leaves = self._flatten_initializer(initializer)
        counts = [self.matrix_component_count(leaf) for leaf in leaves]
        if None in counts or any(count != 1 for count in counts) or len(leaves) % size:
            _refuse(
                f"Slang initializer list for an array of {shape[0]}{shape[1]}x{shape[2]} "
                "whose elements the importer cannot match to the matrices"
            )
        matrices = [
            self._matrix_from_leaves(shape, leaves[start : start + size], is_main)
            for start in range(0, len(leaves), size)
        ]
        return f"{{{', '.join(matrices)}}}"

    def _matrix_from_leaves(self, shape, leaves, is_main):
        if not leaves:
            # ``{}`` is zero.
            leaves = ["0.0"] * (shape[1] * shape[2])
        counts = [self.matrix_component_count(leaf) for leaf in leaves]
        if None in counts or sum(counts) != shape[1] * shape[2]:
            _refuse(
                f"Slang initializer list for {shape[0]}{shape[1]}x{shape[2]} whose "
                "component count the importer cannot match to the matrix"
            )
        reordered = self.column_filled_matrix_expression(shape, leaves, is_main)
        if reordered is not None:
            return reordered
        rendered = ", ".join(self.generate_expression(leaf, is_main) for leaf in leaves)
        return self.row_filled_matrix_expression(shape, rendered)

    def _flatten_initializer(self, node):
        if isinstance(node, InitializerListNode):
            leaves = []
            for element in node.elements or []:
                leaves.extend(self._flatten_initializer(element))
            return leaves
        return [node]

    def _refuse_struct_matrix_initializer(self, declared_type, seen=None):
        """Refuse a brace initializer of a struct that holds a matrix, whose rows it would list unconverted."""
        struct_type = self.unwrap_resource_container_type(declared_type)
        members = self.struct_member_types.get(struct_type)
        if not members:
            return
        seen = set() if seen is None else seen
        if struct_type in seen:
            return
        seen.add(struct_type)
        for member_type in members.values():
            if self.slang_matrix_shape(member_type) is not None:
                _refuse(
                    f"Slang initializer list for {struct_type}, which has a matrix member"
                )
            self._refuse_struct_matrix_initializer(member_type, seen)

    def matrix_product_expression(self, expr, left, right):
        """Slang ``*`` of two matrices is componentwise, unless the module imports ``glsl``."""
        if expr.op != "*":
            return None
        if self.is_glsl_product(expr.left, expr.right):
            return f"({right}) * ({left})"
        if (
            self.matrix_shape(expr.left) is None
            or self.matrix_shape(expr.right) is None
        ):
            return None
        return f"matrixCompMult({left}, {right})"

    def is_glsl_product(self, left, right):
        """Whether ``left * right`` is the linear-algebra product that Slang's ``glsl`` module declares.

        It reads a matrix's rows as GLSL's columns, so ``left * right`` is Slang's ``mul(right, left)``.
        """
        if not self.imports_glsl_module:
            return False
        matrices = [self.matrix_shape(side) is not None for side in (left, right)]
        if all(matrices) or not any(matrices):
            return all(matrices)
        typed = self.matrix_value_type(right if matrices[0] else left)
        return (
            typed is not None
            and not typed[1]
            and _VECTOR_TYPE.fullmatch(str(typed[0]).strip()) is not None
        )

    # ------------------------------------------------------------ assignment

    def matrix_component_statement(self, node, indent, is_main):
        """The block that writes a matrix row or several matrix elements as a statement, or ``None``."""
        return matrix_component_write(
            self,
            node,
            indent,
            is_main,
            shape_of=self.matrix_shape,
            vector_type=self._crossgl_vector_type,
            reserved=self.matrix_source_names,
            function_names=self.user_function_names,
            index_first=True,
            index_text=self.generate_subscript_index,
        )

    def matrix_assignment_expression(self, node, is_main):
        """Lower assignments Slang spells through rows or componentwise: ``m[i] = v``, ``m *= n``."""
        target = node.left
        operator = node.operator
        if isinstance(target, VariableNode) and target.vtype:
            initializer = self.matrix_initializer_expression(
                target.vtype,
                len(getattr(target, "array_sizes", None) or []),
                node.right,
                is_main,
            )
            if initializer is None:
                return None
            return f"{self.generate_expression(target, is_main)} = {initializer}"
        if operator == "*=" and self.is_glsl_product(target, node.right):
            if not self.matrix_operand_is_pure(target):
                _refuse("GLSL matrix *= on a target with side effects")
            product = self.matrix_product_expression(
                BinaryOpNode(target, "*", node.right),
                self.generate_expression(target, is_main),
                self.generate_expression(node.right, is_main),
            )
            return f"{self.generate_expression(target, is_main)} = {product}"
        if operator == "*=" and self.matrix_shape(target) is not None:
            if self.matrix_shape(node.right) is None:
                return None
            if not self.matrix_operand_is_pure(target):
                _refuse("Slang componentwise matrix *= on a target with side effects")
            lhs = self.generate_expression(target, is_main)
            rhs = self.generate_expression(node.right, is_main)
            return f"{lhs} = matrixCompMult({lhs}, {rhs})"
        if isinstance(target, MemberAccessNode):
            elements = self.matrix_element_members(target.member)
            if (
                elements
                and len(elements) > 1
                and self.matrix_shape(target.object) is not None
            ) or (
                self.matrix_row_access(target.object) is not None
                and len(str(target.member)) > 1
            ):
                _refuse(
                    "Slang assignment through the multi-component matrix swizzle "
                    f".{target.member}"
                )
            return None
        access = self.matrix_row_access(target)
        if access is None:
            return None
        matrix, row = access
        if not (
            self.matrix_operand_is_pure(matrix) and self.matrix_operand_is_pure(row)
        ):
            _refuse(
                "Slang matrix row assignment whose matrix or row index has side effects"
            )
        shape = self.matrix_shape(matrix)
        matrix_text = self.generate_expression(matrix, is_main)
        row_text = self.generate_subscript_index(row, is_main)
        value = self.generate_expression(node.right, is_main)
        row_type = self._crossgl_vector_type(shape[0], shape[2])
        if operator != "=":
            binary = operator[:-1]
            if binary not in _ARITHMETIC_OPERATORS:
                _refuse(f"Slang matrix row compound assignment {operator}")
            value = f"transpose({matrix_text})[{row_text}] {binary} ({value})"
        if operator != "=" or self.matrix_value_type(node.right) != (
            self._slang_vector_type(shape[0], shape[2]),
            0,
        ):
            value = f"{row_type}({value})"
        helper = self.matrix_row_setter_name(shape)
        return f"{helper}({matrix_text}, int({row_text}), {value})"

    def refuse_matrix_row_update(self, expr):
        """``++``/``--`` of a matrix row has no CrossGL lvalue."""
        if expr.op in {
            "PRE_INCREMENT",
            "PRE_DECREMENT",
            "POST_INCREMENT",
            "POST_DECREMENT",
        } and (
            self.matrix_row_access(expr.operand) is not None
            or (
                isinstance(expr.operand, MemberAccessNode)
                and self.matrix_row_access(expr.operand.object) is not None
                and len(str(expr.operand.member)) > 1
            )
        ):
            _refuse("Slang increment or decrement of a matrix row")

    def matrix_row_setter_name(self, shape):
        key = crossgl_matrix_type_name(*shape)
        if key not in self.matrix_row_setters:
            name = f"cgl_slang_set_row_{key}"
            taken = {entry[0] for entry in self.matrix_row_setters.values()}
            while name in self.user_function_names or name in taken:
                name += "_"
            self.matrix_row_setters[key] = (name, shape)
        return self.matrix_row_setters[key][0]

    def generate_matrix_row_setters(self):
        code = ""
        for matrix_type, (name, shape) in sorted(self.matrix_row_setters.items()):
            row_type = self._crossgl_vector_type(shape[0], shape[2])
            code += (
                f"    {row_type} {name}(inout {matrix_type} target, int row, "
                f"{row_type} value) {{\n"
            )
            for column in range(shape[2]):
                code += f"        target[{column}][row] = value.{'xyzw'[column]};\n"
            code += "        return value;\n    }\n\n"
        return code

    # ---------------------------------------------------------------- layout

    def matrix_layout_attributes(self, node, indent):
        """``@ row_major`` / ``@ column_major`` lines for a declaration that carries the qualifier."""
        qualifiers = {str(q).lower() for q in getattr(node, "qualifiers", []) or []}
        return "".join(
            "    " * indent + f"@ {qualifier}\n"
            for qualifier in ("row_major", "column_major")
            if qualifier in qualifiers
        )
