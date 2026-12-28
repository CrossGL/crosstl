"""The CrossGL types of Mojo expressions, which the importer reads to translate SIMD methods and library functions.

Mojo writes an operation on a vector as it writes one on a scalar (``pop_count(x)``, ``a.lt(b)``, ``~mask``), and
CrossGL often does not: a scalar comparison is an operator and a vector one is ``lessThan``. The importer therefore
records the type of every parameter and local it declares, and :meth:`MojoValueTypes.expression_type` derives the type
of an expression from them. Types are the CrossGL spellings ``map_type`` returns, with ``ptr<T>`` for a pointer to
``T``. An expression whose type the rules do not give has the type ``None``, and a translation that needs the type is
refused rather than guessed.
"""

from __future__ import annotations

import re

from .mojo_generic_functions import parameters_of_result_type
from .mojo_stack_allocations import shared_stack_allocation
from .mojo_structure_methods import method_call, operator_type
from .pointer_kernels import unsafe_pointer_arguments

__all__ = [
    "FLOAT_SCALARS",
    "INDEX_VALUES",
    "SIGNED_SCALARS",
    "UNSIGNED_SCALARS",
    "MojoValueTypes",
    "element_type",
    "is_pure_value",
    "pointer_type",
    "pointer_element",
    "scalar_and_width",
    "vector_type",
]

SIGNED_SCALARS = {"int8_t": 8, "int16_t": 16, "int": 32, "int64_t": 64}
UNSIGNED_SCALARS = {"uint8_t": 8, "uint16_t": 16, "uint": 32, "uint64_t": 64}
FLOAT_SCALARS = {"half": 16, "float": 32, "double": 64}
_SCALARS = {*SIGNED_SCALARS, *UNSIGNED_SCALARS, *FLOAT_SCALARS, "bool"}
_VECTOR_PREFIXES = {
    "float": "vec",
    "double": "dvec",
    "int": "ivec",
    "uint": "uvec",
    "bool": "bvec",
}
_PREFIX_SCALARS = {prefix: scalar for scalar, prefix in _VECTOR_PREFIXES.items()}
_VECTOR = re.compile(r"^(d|i|u|b)?vec([234])$")
_POINTER = re.compile(r"^ptr<(.+)>$")
_ARRAY = re.compile(r"^(?P<element>.+?)\[[^\[\]]+\](?P<rest>(?:\[[^\[\]]+\])*)$")
_COMPARISONS = {"==", "!=", "<", ">", "<=", ">=", "is", "is not", "in", "not in"}
_LOGICAL = {"and", "or", "&&", "||"}
_SHIFTS = {"<<", ">>"}
_LITERAL_TYPES = {"int literal": "int", "float literal": "float"}
# max.gpu's index values, whose x, y and z the importer writes as an unsigned CrossGL built-in's.
INDEX_VALUES = {
    "block_dim",
    "block_idx",
    "global_idx",
    "grid_dim",
    "thread_idx",
}


def scalar_and_width(type_name) -> tuple[str, int] | None:
    """``(scalar, number of components)`` of a CrossGL scalar or vector type, else ``None``."""
    if not isinstance(type_name, str):
        return None
    if type_name in _LITERAL_TYPES:
        type_name = _LITERAL_TYPES[type_name]
    if type_name in _SCALARS:
        return type_name, 1
    match = _VECTOR.match(type_name)
    if match is None:
        return None
    return _PREFIX_SCALARS[f"{match.group(1) or ''}vec"], int(match.group(2))


def vector_type(scalar: str, width: int) -> str | None:
    """The CrossGL type of ``width`` components of ``scalar``, or ``None`` when the importer has no name for it."""
    if width == 1:
        return scalar
    prefix = _VECTOR_PREFIXES.get(scalar)
    return f"{prefix}{width}" if prefix and 2 <= width <= 4 else None


def pointer_element(type_name) -> str | None:
    """The element of a device or shared pointer, keeping its address space on the pointer."""
    if not isinstance(type_name, str):
        return None
    if type_name.startswith("threadgroup ") and type_name.endswith("*"):
        return type_name[len("threadgroup ") : -1]
    match = _POINTER.match(type_name)
    return match.group(1) if match else None


def element_type(type_name) -> str | None:
    """The type of ``value[index]`` for a pointer, array or vector ``value``, else ``None``."""
    if not isinstance(type_name, str):
        return None
    pointer = pointer_element(type_name)
    if pointer:
        return pointer
    array = _ARRAY.match(type_name)
    if array:
        return array.group("element") + array.group("rest")
    shape = scalar_and_width(type_name)
    return shape[0] if shape and shape[1] > 1 else None


def is_pure_value(node) -> bool:
    """Whether evaluating the Mojo expression ``node`` twice gives the same value and has no effect."""
    if node is None or isinstance(node, (str, int, float)):
        return True
    kind = type(node).__name__
    if kind == "VariableNode":
        return True
    if kind == "MemberAccessNode":
        return is_pure_value(node.object)
    if kind == "UnaryOpNode":
        return node.op != "await" and is_pure_value(node.operand)
    if kind == "BinaryOpNode":
        return (
            node.op != ":=" and is_pure_value(node.left) and is_pure_value(node.right)
        )
    if kind == "ArrayAccessNode":
        return is_pure_value(node.array) and is_pure_value(node.index)
    if kind == "TupleNode":
        return all(is_pure_value(element) for element in node.elements)
    if kind == "CastNode":
        return is_pure_value(node.expression)
    if kind == "FunctionCallNode":
        # Float32(x) and the other scalar conversions.
        return node.name in _CONVERSIONS and all(map(is_pure_value, node.args or []))
    if kind == "VectorConstructorNode":
        name = str(node.type_name)
        return (name in _CONVERSIONS or name.startswith("SIMD[")) and all(
            map(is_pure_value, node.args or [])
        )
    return False


_CONVERSIONS = {
    "Bool",
    "Float16",
    "Float32",
    "Float64",
    "Int",
    "Int16",
    "Int32",
    "Int64",
    "Int8",
    "UInt",
    "UInt16",
    "UInt32",
    "UInt64",
    "UInt8",
}


def pointer_type(converter, mojo_type) -> str | None:
    """``ptr<T>`` for the type ``UnsafePointer[T, ...]``, else ``None``.

    One in ``AddressSpace.SHARED`` is ``threadgroup T*``. Any other is left out: CrossGL gives a function's pointer
    parameter that of its argument.
    """
    arguments = unsafe_pointer_arguments(mojo_type)
    if arguments is None or not arguments[0]:
        return None
    element = converter.map_type(arguments[0])
    if arguments[2].rpartition(".")[2] == "SHARED":
        return f"threadgroup {element}*"
    return f"ptr<{element}>"


class MojoValueTypes:
    """Records the types of the names in scope and derives those of expressions."""

    def reset_value_types(self, ast):
        self.value_type_scopes = []
        self.structure_members = {}
        self.function_result_types = {}
        self.generic_result_parameters = {}
        for node in getattr(ast, "functions", None) or []:
            if type(node).__name__ == "StructNode":
                self.structure_members[node.name] = {
                    member.name: getattr(member, "vtype", None)
                    for member in node.members
                    if getattr(member, "name", None)
                }
            elif type(node).__name__ == "FunctionNode":
                # An overload set has no single result type.
                self.function_result_types[node.name] = (
                    node.return_type
                    if node.name not in self.function_result_types
                    else None
                )
                self.generic_result_parameters[node.name] = parameters_of_result_type(
                    node, self.structure_members
                )

    def remember_value_type(self, name, type_name):
        if isinstance(name, str) and self.value_type_scopes:
            self.value_type_scopes[-1][self.map_identifier_name(name)] = type_name

    def remember_declared_type(self, node):
        """Record the type of the local or global that the declaration ``node`` introduces."""
        value = getattr(node, "initial_value", None)
        if type(node.name).__name__ == "TupleNode":
            values = getattr(value, "elements", None) or []
            for index, element in enumerate(node.name.elements):
                self.remember_value_type(
                    getattr(element, "name", None),
                    (
                        self.declared_value_type(values[index])
                        if index < len(values)
                        else None
                    ),
                )
            return
        if getattr(node, "vtype", None):
            self.remember_value_type(node.name, self.value_type_of(node.vtype))
        else:
            self.remember_value_type(node.name, self.declared_value_type(value))

    def declared_value_type(self, value):
        """The type ``var name = value`` gives ``name``."""
        type_name = self.expression_type(value)
        return _LITERAL_TYPES[type_name] if type_name in _LITERAL_TYPES else type_name

    def value_type_of(self, mojo_type):
        """The CrossGL type of a value of the Mojo type ``mojo_type``, with ``ptr<T>`` for a pointer."""
        pointer = pointer_type(self, mojo_type)
        if pointer is not None:
            return pointer
        mapped = self.map_type(mojo_type)
        return mapped if isinstance(mapped, str) else None

    def lookup_value_type(self, name):
        name = self.map_identifier_name(name)
        for scope in reversed(self.value_type_scopes):
            if name in scope:
                return scope[name]
        return None

    def expression_type(self, node):
        """The CrossGL type of the Mojo expression ``node``; ``"int literal"`` or ``"float literal"`` for a number."""
        if isinstance(node, bool):
            return "bool"
        if isinstance(node, int):
            return "int literal"
        if isinstance(node, float):
            return "float literal"
        if isinstance(node, str):
            text = node.strip()
            if text.lower() in {"true", "false"}:
                return "bool"
            if self.is_integer_literal(text):
                return "int literal"
            return "float literal" if self.is_numeric_literal(text) else None
        method = getattr(self, f"_type_of_{type(node).__name__}", None)
        return method(node) if method else None

    def _type_of_VariableNode(self, node):
        known = self.lookup_value_type(node.name)
        if known is None and not self.is_scoped_value_name(node.name):
            library = self.library_value(node)
            return library[1] if library else None
        return known

    def _type_of_MemberAccessNode(self, node):
        receiver = node.object
        if (
            type(receiver).__name__ == "VariableNode"
            and receiver.name in INDEX_VALUES
            and not self.is_scoped_value_name(receiver.name)
        ):
            return "uint"
        library = self.library_value(node)
        if library:
            return library[1]
        members = self.structure_members.get(self.expression_type(receiver))
        if members and members.get(node.member):
            return self.value_type_of(members[node.member])
        return None

    def _type_of_ArrayAccessNode(self, node):
        value = self.library_call_value(node.array)
        if value is not None and isinstance(value[1], tuple):
            # A function that returns a Tuple, divmod(a, b)[0].
            return value[1][int(node.index)] if str(node.index).isdigit() else None
        own = operator_type(self, node)
        if own is not None:
            return own
        return element_type(self.expression_type(node.array))

    def _type_of_UnaryOpNode(self, node):
        if node.op in {"not", "!"}:
            return "bool"
        return operator_type(self, node) or self.expression_type(node.operand)

    def _type_of_BinaryOpNode(self, node):
        own = operator_type(self, node)
        if own is not None:
            return own
        if node.op in _COMPARISONS or node.op in _LOGICAL:
            return "bool"
        left = self.expression_type(node.left)
        right = self.expression_type(node.right)
        if pointer_element(left) is not None:
            return left
        if node.op in _SHIFTS and left != "int literal":
            return left
        if left in _LITERAL_TYPES and right in _LITERAL_TYPES:
            return left if left == right else "float literal"
        if left in _LITERAL_TYPES:
            return right
        if right in _LITERAL_TYPES or left == right:
            return left
        left_shape, right_shape = scalar_and_width(left), scalar_and_width(right)
        if left_shape and right_shape and left_shape[0] == right_shape[0]:
            # A scalar operand splats to the other operand's width.
            return left if left_shape[1] > right_shape[1] else right
        return None

    def _type_of_CastNode(self, node):
        return self.value_type_of(node.target_type)

    def _type_of_TernaryOpNode(self, node):
        chosen = self.expression_type(node.true_expr)
        if chosen in _LITERAL_TYPES or chosen is None:
            other = self.expression_type(node.false_expr)
            return chosen if other is None else other
        return chosen

    def _type_of_VectorConstructorNode(self, node):
        value = self.library_call_value(node)
        if value is not None:
            return value[1]
        allocation = shared_stack_allocation(node)
        if allocation:
            element = self.value_type_of(allocation[1])
            return f"threadgroup {element}*" if element else None
        return None if allocation is False else self.value_type_of(node.type_name)

    def _type_of_FunctionCallNode(self, node):
        if self.is_user_defined_function(node.name, len(node.args or [])):
            result = self.function_result_types.get(node.name)
            generic = self.generic_result_parameters.get(node.name)
            if result and generic:
                kinds = [
                    self.expression_type(argument)
                    for index, argument in enumerate(node.args or [])
                    if index in generic
                ]
                return next(
                    (kind for kind in kinds if kind and kind not in _LITERAL_TYPES),
                    None,
                )
            return self.value_type_of(result) if result else None
        value = self.library_call_value(node)
        if value is not None:
            return value[1]
        if node.name in self.structure_members:
            return node.name
        constructed = self.map_constructor_function(node.name)
        if constructed:
            return constructed
        if node.args and self.map_function(node.name, len(node.args)) in _SAME_TYPE:
            types = [self.expression_type(argument) for argument in node.args]
            known = [kind for kind in types if kind not in _LITERAL_TYPES]
            return known[0] if known else types[0]
        return None

    def _type_of_MethodCallNode(self, node):
        own = method_call(self, node) if self.structure_methods else None
        if own is not None:
            return own[1]
        value = self.library_call_value(node)
        if value is not None:
            return value[1]
        if node.method == "copy" and not node.args:
            return self.expression_type(node.object)
        return None

    def _type_of_CallNode(self, node):
        value = self.library_call_value(node)
        return value[1] if value is not None else None


# CrossGL math functions whose result has the type of their operands.
_SAME_TYPE = {
    "abs",
    "acos",
    "asin",
    "atan",
    "atan2",
    "ceil",
    "clamp",
    "cos",
    "cosh",
    "exp",
    "exp2",
    "floor",
    "fma",
    "fmod",
    "inversesqrt",
    "log",
    "log2",
    "max",
    "min",
    "mix",
    "pow",
    "round",
    "sin",
    "sinh",
    "sqrt",
    "tan",
    "tanh",
    "trunc",
}
