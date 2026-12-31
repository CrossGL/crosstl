"""The Slang types of expressions, as far as :mod:`.slang_object_import` needs them.

A type is the text the parser keeps, without aliases and with generic structures made concrete. ``None`` means that
the type is not known here; the caller then leaves the expression alone or refuses it.
"""

from __future__ import annotations

import re

from ..DirectX.ray_values import RAY_VALUES, ray_query_value_type
from .slang_atomic_type_import import ATOMIC_METHODS, atomic_element
from .slang_descriptor_handles import TYPED_HANDLE_CALLS, handle_element
from .slang_packs import concrete_type
from .slang_pointers import pointee
from .slang_type_names import (
    array_element,
    literal_type,
    matrix_parts,
    split_generic,
    substitute,
    vector_parts,
)
from .SlangAst import (
    ArrayAccessNode,
    AssignmentNode,
    BinaryOpNode,
    CallNode,
    CastNode,
    FunctionCallNode,
    MemberAccessNode,
    MethodCallNode,
    TernaryOpNode,
    UnaryOpNode,
    VariableNode,
    VectorConstructorNode,
)

__all__ = [
    "ExpressionTypes",
    "OTHER_SCALAR_FUNCTIONS",
    "SAME_TYPE_FUNCTIONS",
    "matrix_parts",
]

_COMPARISONS = frozenset({"==", "!=", "<", ">", "<=", ">=", "&&", "||"})
_BUFFER = re.compile(r"\w*StructuredBuffer|(?:RW|RasterizerOrdered)?Buffer")
_HOLDER = re.compile(r"ConstantBuffer|ParameterBlock|TextureBuffer")
_CONSTRUCTIBLE = re.compile(
    r"(?:bool|half|float|double|int|uint|(?:u?int|float)(?:8|16|32|64)_t)(?:[1-4](?:x[1-4])?)?"
)
# Built-in functions whose result has the type of their first argument.
SAME_TYPE_FUNCTIONS = frozenset(
    "abs acos asin atan atan2 ceil clamp cos cosh cross exp exp2 floor fmod frac lerp log log2 log10 mad max min "
    "normalize pow radians rcp degrees reflect refract round rsqrt saturate sin sinh smoothstep sqrt step tan tanh trunc "
    "ddx ddx_coarse ddx_fine ddy ddy_coarse ddy_fine fwidth fwidth_coarse fwidth_fine faceforward fma ldexp "
    "NonUniformResourceIndex reversebits WaveReadLaneFirst WaveReadLaneAt WaveActiveSum "
    "WaveActiveProduct WaveActiveMin WaveActiveMax WaveActiveBitAnd WaveActiveBitOr WaveActiveBitXor WavePrefixSum "
    "WavePrefixProduct QuadReadAcrossX QuadReadAcrossY QuadReadAcrossDiagonal QuadReadLaneAt".split()
)
# Built-in functions whose result has another scalar type and as many components.
OTHER_SCALAR_FUNCTIONS = {
    "asuint": "uint",
    "asint": "int",
    "asfloat": "float",
    "countbits": "uint",
    "firstbithigh": "uint",
    "firstbitlow": "uint",
    "f32tof16": "uint",
    "f16tof32": "float",
    "isnan": "bool",
    "isinf": "bool",
    "isfinite": "bool",
    "sign": "int",
    "asfloat16": "float16_t",
    "asint16": "int16_t",
    "asuint16": "uint16_t",
}
# The untyped reads of a byte-address buffer.
_BYTE_LOADS = {"Load": "uint", "Load2": "uint2", "Load3": "uint3", "Load4": "uint4"}
_FIXED = {
    "any": "bool",
    "all": "bool",
    "WaveGetLaneIndex": "uint",
    "WaveGetLaneCount": "uint",
    "WaveActiveCountBits": "uint",
    "WavePrefixCountBits": "uint",
    "WaveIsFirstLane": "bool",
}
_RANKS = {"bool": 0, "int": 1, "uint": 2, "half": 3, "float": 4, "double": 5}


def product_type(left, right):
    """The type of ``mul(left, right)``."""
    first, second = matrix_parts(left), matrix_parts(right)
    if first and second:
        return f"{first[0]}{first[1]}x{second[2]}"
    if first:
        return f"{first[0]}{first[1]}" if vector_parts(right) else left
    if second:
        return f"{second[0]}{second[2]}" if vector_parts(left) else right
    if vector_parts(left) and vector_parts(right):
        return vector_parts(left)[0]
    return right if vector_parts(right) else left


class ExpressionTypes:
    """Expression types for a walk that keeps ``scopes``, ``structs``, ``functions`` and ``receiver``."""

    def declare(self, variable, kind=None):
        if isinstance(variable, VariableNode):
            self.scopes[-1][variable.name] = kind or self.member_type(variable)

    def lookup(self, name):
        """The type of the variable ``name``, or ``None`` when no variable has that name."""
        for scope in reversed(self.scopes[1:]):
            if name in scope:
                return self.resolved(scope[name])
        if self.receiver is not None:
            for member in self.receiver.members:
                if member.name == name:
                    return self.resolved(self.member_type(member))
            base = self.named_base(name)
            if base is not None:
                return self.type_of(MemberAccessNode(base, name))
        return self.resolved(self.scopes[0].get(name))

    def member_type(self, variable):
        """The declared type of a variable, its array sizes included: ``T[2]`` for ``T a[2]``."""
        written = str(variable.vtype or "")
        sizes = getattr(variable, "array_sizes", None) or []
        for size in sizes:
            text = size.name if isinstance(size, VariableNode) else size
            written += (
                f"[{text if isinstance(text, str) else '' if text is None else '?'}]"
            )
        return written

    def container_element(self, kind):
        """``T`` for ``ConstantBuffer<T>`` and ``T*``, whose members are reached without an index."""
        base, arguments = split_generic(kind)
        if arguments and _HOLDER.fullmatch(base):
            return self.container_element(arguments[0])
        handled = handle_element(kind)
        if handled is not None:
            return self.container_element(handled)
        return pointee(kind) or kind

    def type_of(self, node):
        if isinstance(node, str):
            return literal_type(node)
        handler = {
            VariableNode: self._name_type,
            MemberAccessNode: self._member_access_type,
            ArrayAccessNode: self._element_type,
            FunctionCallNode: self._call_type,
            MethodCallNode: self._method_type,
            CastNode: lambda item: self.resolved(item.target_type),
            VectorConstructorNode: lambda item: self.resolved(item.type_name),
            BinaryOpNode: self._binary_type,
            UnaryOpNode: self._unary_type,
            TernaryOpNode: self._choice_type,
            AssignmentNode: lambda item: self.type_of(item.left),
            CallNode: self.derivative_type,
        }.get(type(node))
        return handler(node) if handler else None

    def _name_type(self, node):
        if node.vtype:
            return self.resolved(self.member_type(node))
        if node.name == "this" and self.receiver is not None:
            return self.receiver.name
        head, _, member = node.name.rpartition("::")
        if head:
            return self._static_member_type(head, member)
        return self.lookup(node.name)

    def _static_member_type(self, owner, name):
        struct = self.struct_of(owner)
        if struct is None:
            return owner if owner in self.enums else None
        for member in struct.members:
            if member.name == name:
                return self.resolved(self.member_type(member))
        return None

    def _member_access_type(self, node):
        if isinstance(node.object, VariableNode):
            name = node.object.name
            if node.object.vtype == "" and self.lookup(name) is None:
                found = self._static_member_type(name, node.member)
                if found is not None:
                    return found
        self.name_pair_member(node)
        self.through_base(node)
        kind = self.container_element(self.type_of(node.object))
        struct = self.struct_of(kind)
        if struct is not None:
            for member in struct.members:
                if member.name == node.member:
                    return self.resolved(self.member_type(member))
            return None
        parts = vector_parts(kind)
        if parts and re.fullmatch(r"[xyzwrgba]{1,4}", node.member):
            count = len(node.member)
            return parts[0] if count == 1 else f"{parts[0]}{count}"
        return None

    def _element_type(self, node):
        kind = self.type_of(node.array)
        kind = handle_element(kind) or kind
        if kind is None:
            return None
        element = array_element(kind) or pointee(kind)
        if element is not None:
            return self.resolved(element)
        base, arguments = split_generic(kind)
        if arguments and _BUFFER.fullmatch(base):
            return self.resolved(arguments[0])
        parts = vector_parts(kind)
        if parts:
            return parts[0]
        matrix = matrix_parts(kind)
        if matrix:
            return f"{matrix[0]}{matrix[2]}"
        struct = self.struct_of(kind)
        if struct is not None:
            indices = getattr(node.index, "expressions", None) or [node.index]
            indices = [item for item in indices if item is not None]
            found = self.declare_accessors(struct).get(("[]", len(indices)))
            return self.resolved(found["type"]) if found else None
        return None

    def tuple_concat_types(self, node):
        """The two tuple types and their concatenation, preserving each member's type and order."""
        if (
            len(node.args) != 2
            or "concat" in self.functions
            or "concat" in self.generic_functions
            or self.lookup("concat") is not None
            or (self.receiver is not None and self.has_method(self.receiver, "concat"))
        ):
            return None
        kinds = tuple(self.type_of(arg) for arg in node.args)
        members = []
        for kind in kinds:
            base, args = self.instances.get(kind, (None, ()))
            if base is None or self.tuple_structs.get(len(args)) != base:
                return None
            members.extend(args)
        return kinds, self.resolved(f"Tuple<{', '.join(members)}>")

    def _call_type(self, node):
        name = str(node.name)
        if name in ("diffPair", "detach") and name not in self.functions:
            return self.derivative_type(node)
        if handle_element(name) is not None:
            return name
        if name == "nonuniform" and len(node.args) == 1:
            return self.type_of(node.args[0])
        base_name, explicit_args = split_generic(name)
        if (
            base_name in TYPED_HANDLE_CALLS
            and base_name not in self.functions
            and base_name not in self.generic_functions
            and node.args
        ):
            if explicit_args and len(explicit_args) == 1:
                return self.resolved(explicit_args[0])
            handled = handle_element(self.type_of(node.args[0]))
            if handled is not None:
                return self.resolved(handled)
        if name == "concat":
            joined = self.tuple_concat_types(node)
            if joined is not None:
                return joined[1]
        if name == "makeTuple" and name not in self.functions:
            types = [self.type_of(item) for item in node.args]
            if None in types:
                return None
            return self.resolved(f"Tuple<{', '.join(types)}>")
        struct = self.struct_of(name)
        if struct is not None:
            return struct.name
        if _CONSTRUCTIBLE.fullmatch(name):
            return name
        if base_name in ("vector", "matrix") and explicit_args:
            return substitute(self.resolved(name), {})
        variable = self.lookup(name)
        if str(variable).startswith("lambda:"):
            function = self.functions[variable.partition(":")[2]][0]
            return self.resolved(function.return_type)
        if variable is not None:
            return self._called_type(self.struct_of(variable), "operator()", node.args)
        head, _, method = name.rpartition("::")
        if head == "hlsl" and method in OTHER_SCALAR_FUNCTIONS and len(node.args) == 1:
            return self._other_scalar_type(method, node.args[0])
        if head:
            return self._called_type(self.struct_of(head), method, node.args)
        if self.receiver is not None and self.has_method(self.receiver, name):
            return self._called_type(self.receiver, name, node.args)
        candidates = self.functions.get(name)
        if candidates:
            return self._result(candidates, node.args)
        base, explicit = split_generic(name)
        for function in self.generic_functions.get(base, []):
            types = [self.type_of(item) for item in node.args]
            values = self.call_values(function, explicit, types)
            if values is not None:
                return self.resolved(concrete_type(function.return_type, values))
        if base in SAME_TYPE_FUNCTIONS and node.args:
            return self.type_of(node.args[0])
        if base in _FIXED:
            return _FIXED[base]
        if base in RAY_VALUES and not node.args:
            return RAY_VALUES[base]
        if base in OTHER_SCALAR_FUNCTIONS and len(node.args) == 1:
            return self._other_scalar_type(base, node.args[0])
        if base == "select" and len(node.args) == 3:
            return self.type_of(node.args[1])
        if base in ("dot", "length", "distance") and node.args:
            parts = vector_parts(self.type_of(node.args[0]))
            return parts[0] if parts else self.type_of(node.args[0])
        if base == "mul" and len(node.args) == 2:
            return product_type(*(self.type_of(item) for item in node.args))
        if base in ("transpose", "determinant") and node.args:
            matrix = matrix_parts(self.type_of(node.args[0]))
            if matrix is None:
                return None
            scalar, rows, columns = matrix
            return f"{scalar}{columns}x{rows}" if base == "transpose" else scalar
        return None

    def _other_scalar_type(self, name, operand):
        kind = self.type_of(operand)
        parts = vector_parts(kind) or (kind, "")
        return kind and f"{OTHER_SCALAR_FUNCTIONS[name]}{parts[1]}"

    def _result(self, functions, arguments):
        fitting = [
            function
            for function in functions
            if sum(item.value is None for item in function.params)
            <= len(arguments)
            <= len(function.params)
        ]
        results = {self.resolved(function.return_type) for function in fitting}
        if len(results) > 1:
            types = [self.type_of(item) for item in arguments]
            results = {
                self.resolved(function.return_type)
                for function in fitting
                if all(
                    kind is None or kind == self.resolved(self.member_type(item))
                    for kind, item in zip(types, function.params)
                )
            }
        return results.pop() if len(results) == 1 else None

    def _called_type(self, struct, name, arguments):
        if struct is None:
            return None
        methods = [
            method for method in struct.methods if method.name == split_generic(name)[0]
        ]
        plain = [
            item for item in methods if not getattr(item, "generic_parameters", None)
        ]
        if plain:
            return self._result(plain, arguments)
        types = [self.type_of(item) for item in arguments]
        for method in methods:
            values = self.call_values(method, split_generic(name)[1], types)
            if values is not None:
                return self.resolved(concrete_type(method.return_type, values))
        return None

    def _method_type(self, node):
        self.through_base(node)
        if node.method in ("dzero", "dadd"):
            made = self.differential_method_type(node)
            if made is not None:
                return made
        kind = self.type_of(node.object)
        element = atomic_element(kind)
        if element is not None and node.method in ATOMIC_METHODS:
            return element
        struct = self.struct_of(self.container_element(kind))
        if struct is None and isinstance(node.object, VariableNode) and kind is None:
            struct = self.struct_of(node.object.name)
        if struct is not None:
            return self._called_type(struct, str(node.method), node.args)
        base, arguments = split_generic(kind)
        if base == "RayQuery":
            return ray_query_value_type(node.method)
        if arguments and _BUFFER.fullmatch(base) and node.method == "Load":
            return self.resolved(arguments[0])
        if "ByteAddressBuffer" in str(kind):
            name, loaded = split_generic(node.method)
            if name in ("Load", "LoadAligned") and loaded:
                return self.resolved(loaded[0])
            return _BYTE_LOADS.get(name)
        free = self.builtin_methods.get((kind, node.method))
        if free is not None:
            return self.resolved(free.return_type)
        if node.method == "getCount":
            return "int"
        return None

    def _operator_type(self, operator, operands):
        name = self.operators.get((operator, len(operands)))
        if name is None:
            return None
        types = [self.type_of(item) for item in operands]
        for function in self.functions.get(name, []):
            wanted = [self.resolved(self.member_type(item)) for item in function.params]
            if any(left == right for left, right in zip(wanted, types)) and all(
                kind is None or kind == item or self.struct_of(item) is None
                for item, kind in zip(wanted, types)
            ):
                return self.resolved(function.return_type)
        for function in self.generic_functions.get(name, []):
            values = self.call_values(function, None, types)
            if values is not None:
                return self.resolved(concrete_type(function.return_type, values))
        return None

    def _binary_type(self, node):
        found = self._operator_type(node.op, [node.left, node.right])
        if found is not None:
            return found
        left, right = self.type_of(node.left), self.type_of(node.right)
        if node.op in _COMPARISONS:
            for kind in (left, right):
                parts = vector_parts(kind)
                if parts:
                    return f"bool{parts[1]}"
            return "bool"
        if node.op in ("+", "-"):
            for kind in (left, right):
                if pointee(kind):
                    return kind
        if left is None or right is None:
            return None
        if left == right or node.op in ("<<", ">>"):
            return left
        if matrix_parts(left) or matrix_parts(right):
            return left if matrix_parts(left) else right
        left_parts, right_parts = vector_parts(left), vector_parts(right)
        scalars = [
            parts[0] if parts else kind
            for parts, kind in ((left_parts, left), (right_parts, right))
        ]
        if any(scalar not in _RANKS for scalar in scalars):
            return None
        scalar = max(scalars, key=_RANKS.__getitem__)
        size = next((parts[1] for parts in (left_parts, right_parts) if parts), "")
        return f"{scalar}{size}"

    def _unary_type(self, node):
        found = self._operator_type(node.op, [node.operand])
        if found is not None:
            return found
        if node.op == "!":
            return "bool"
        kind = self.type_of(node.operand)
        if node.op == "*":
            return self.resolved(pointee(kind) or handle_element(kind))
        return f"{kind}*" if node.op == "&" and kind else kind

    def _choice_type(self, node):
        kinds = [self.type_of(item) for item in (node.true_expr, node.false_expr)]
        known = [kind for kind in kinds if kind is not None]
        if len(known) == 2 and all(kind in _RANKS for kind in known):
            return max(known, key=_RANKS.__getitem__)
        return known[0] if known else None
