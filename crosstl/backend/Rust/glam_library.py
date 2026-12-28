"""Calls of glam's functions as calls of the CrossGL functions of :mod:`.glam_functions`, and glam's quaternions.

A program that calls ``q.slerp(r, s)`` gets the CrossGL function ``quat_slerp`` and the functions that one calls, each
once. A call passes its operands once, so any expression can be one.

CrossGL has no quaternion type: ``Quat`` is the ``vec4`` of its elements, and ``DQuat`` the ``dvec4``. The importer
keeps the Rust type of a value beside its text, so ``q * r`` and ``q * v`` are the Hamilton product and the rotation,
not the elementwise products. A structure the program declares under one of glam's names is the program's own.

Arrays and slices are read element by element: ``Vec3::from_array(a)`` and ``Vec3::from(a)`` are
``vec3(a[0], a[1], a[2])``, for a named array, an array literal, or a slice of a buffer. An array taken from a vector
or a matrix column is that vector: ``Vec4::from_array(m.to_cols_array_2d()[0])`` is ``vec4(m[0])``.
"""

from __future__ import annotations

import re

from .glam_affine import AFFINE_TYPES
from .glam_functions import (
    called_function,
    euler_function,
    glam_functions,
    to_euler_function,
)
from .integer_methods import INTEGER_TYPES
from .RustAst import (
    ArrayAccessNode,
    ArrayNode,
    BinaryOpNode,
    DereferenceNode,
    FunctionCallNode,
    MemberAccessNode,
    RangeNode,
    ReferenceNode,
    VariableNode,
)

_QUATERNIONS = {"Quat": "quat", "DQuat": "dquat"}
_QUATERNION_VECTORS = {"Quat": "vec4", "DQuat": "dvec4"}
_RUST_TYPES = {"quat": "Quat", "dquat": "DQuat"}
_SCALARS = frozenset({*INTEGER_TYPES, "float", "double"})
_MATRIX = re.compile(r"^(d?)mat([234])$")
_VECTOR = re.compile(r"^(d|i|u|b)?vec([234])$")
_ALIGNED = re.compile(r"(?<=\d)a$")
_ARRAY_FUNCTION = re.compile(
    r"^from_(?:(cols|rows)_)?(array|array_2d|slice)$|^to_(?:(cols|rows)_)?(array|array_2d)$"
)
# CrossGL built-in functions that read a quaternion as the vector of its elements, with their result.
_QUATERNION_BUILTINS = {
    "dot": ("dot({0}, {1})", 1, "{scalar}"),
    "length": ("length({0})", 0, "{scalar}"),
    "length_recip": ("(1.0 / length({0}))", 0, "{scalar}"),
    "normalize": ("normalize({0})", 0, "{quaternion}"),
    "is_nan": ("any(isnan({0}))", 0, "bool"),
    "xyz": ("{0}.xyz", 0, "{prefix}vec3"),
    "as_dquat": ("dvec4({0})", 0, "DQuat"),
    "as_quat": ("vec4({0})", 0, "Quat"),
}
# Conversions between glam's 16-byte aligned types and the plain ones, which hold the same values.
_ALIGNED_CONVERSIONS = frozenset({"to_vec3", "to_vec3a"})
_MUTATING_METHODS = frozenset({"set", "set_row", "col_mut"})
# Methods of ``i32`` and ``u32`` that CrossGL has a built-in function or an operator for, or a short expression.
_WORD_BUILTINS = frozenset(
    "count_ones reverse_bits wrapping_add wrapping_sub wrapping_mul wrapping_neg signum div_euclid rem_euclid is_multiple_of".split()
)
_FUNCTION_PREFIX = "glam_"


def _rust_type(type_name):
    """The Rust type of a library type: CrossGL's name for a vector or a matrix, and glam's for a quaternion."""
    if type_name.startswith("TUPLE("):
        elements = type_name.removeprefix("TUPLE(").removesuffix(")").split(",")
        return f"({', '.join(_rust_type(element.strip()) for element in elements)},)"
    if type_name.startswith("OPTION("):
        element = type_name.removeprefix("OPTION(").removesuffix(")")
        return f"Option<{_rust_type(element)}>"
    return _RUST_TYPES[type_name] if type_name in _RUST_TYPES else type_name


def _crossgl_type(type_name):
    """The CrossGL type of a library type, which has no quaternion."""
    if type_name in _RUST_TYPES:
        return _QUATERNION_VECTORS[_RUST_TYPES[type_name]]
    return type_name


def _referenced(node):
    while isinstance(node, (ReferenceNode, DereferenceNode)):
        node = node.expression
    return node


class RustGlamLibraryMixin:
    """Members of ``RustToCrossGLConverter`` for the functions of :mod:`.glam_functions` (module docstring)."""

    def reset_glam_library(self):
        self.glam_library_calls = {}

    # Types ------------------------------------------------------------------------------------------------------

    def quaternion_type(self, rust_type):
        """``Quat`` or ``DQuat`` when ``rust_type`` names glam's quaternion, else ``None``."""
        if not isinstance(rust_type, str) or "uat" not in rust_type:
            return None
        name = self.strip_reference_type(self.strip_lifetime_type_syntax(rust_type))
        name = self.resolve_imported_module_path(name.strip())
        if name in self.imported_type_aliases:
            name = self.imported_type_aliases[name]
        name = name.rsplit("::", 1)[-1]
        if name not in _QUATERNIONS or name in self.struct_member_types:
            return None
        return name

    def map_quaternion_type(self, rust_type):
        return _QUATERNION_VECTORS.get(self.quaternion_type(rust_type))

    def glam_library_type(self, rust_type):
        """The name :mod:`.glam_functions` has for ``rust_type``: ``quat``, or a CrossGL vector or matrix type."""
        quaternion = self.quaternion_type(rust_type)
        if quaternion is not None:
            return _QUATERNIONS[quaternion]
        mapped = self.glam_mapped_type(rust_type)
        if mapped in _SCALARS or _MATRIX.match(mapped) or _VECTOR.match(mapped):
            return mapped
        return None

    # Functions --------------------------------------------------------------------------------------------------

    def _glam_function(self, type_name, method_name, args, arg_nodes):
        """The library function for ``method_name`` of ``type_name``, and its operands."""
        if type_name is None:
            return None
        if method_name == "from_euler" and len(args) == 4 and arg_nodes:
            order = arg_nodes[0]
            if not isinstance(order, str) or "EulerRot::" not in order:
                return None
            function = euler_function(type_name, order.rsplit("::", 1)[-1])
            return function and (function, args[1:])
        if method_name == "to_euler" and len(args) == 2:
            order = arg_nodes[1]
            if not isinstance(order, str) or "EulerRot::" not in order:
                return None
            function = to_euler_function(type_name, order.rsplit("::", 1)[-1])
            return function and (function, args[:1])
        if type_name in {"int", "uint"} and method_name in _WORD_BUILTINS:
            return None
        # ``mul_vec3a`` and the like take glam's aligned types, which hold the same values.
        name = f"{type_name}_{_ALIGNED.sub('', method_name.replace('mat3a_', 'mat3_'))}"
        function = glam_functions().get(name)
        if function is None or len(function.parameters) != len(args):
            return None
        return function, args

    def _glam_call(self, found):
        function, args = found
        self.glam_library_calls[function.name] = function
        # The structure of a result that is a tuple or an ``Option``.
        self.map_type(self._glam_result_type(function))
        return f"{_FUNCTION_PREFIX}{function.name}({', '.join(args)})"

    def _glam_result_type(self, function):
        return _rust_type(function.result)

    def generate_glam_library(self, indent=1):
        """The library functions the program calls and the ones those call, each after its callees."""
        ordered = {}

        def add(function):
            if function.name in ordered:
                return
            for name in sorted(function.calls):
                called = called_function(name)
                if called is not None:
                    add(called)
            ordered[function.name] = function

        for function in self.glam_library_calls.values():
            add(function)
        names = "|".join(sorted(ordered, key=len, reverse=True))
        indentation = "    " * indent
        code = ""
        for function in ordered.values():
            text = re.sub(
                rf"\b(?:{names})\(", rf"{_FUNCTION_PREFIX}\g<0>", function.text
            )
            code += "".join(f"{indentation}{line}\n" for line in text.splitlines())
        return code + ("\n" if code else "")

    # Methods ----------------------------------------------------------------------------------------------------

    def format_glam_library_method(
        self, method_name, obj, args, arg_nodes, receiver, receiver_node=None
    ):
        """The CrossGL of ``obj.method_name(args)`` for a glam value of type ``receiver``, or ``None``."""
        type_name = self.glam_library_type(receiver)
        if type_name is None:
            return None
        if method_name == "col_mut" and len(args) == 1 and _MATRIX.match(type_name):
            # A reference to the column: a read, a write or a method call on it reaches the matrix.
            return f"{obj}[{args[0]}]"
        call = self._glam_function(
            type_name, method_name, [obj, *args], [None, *arg_nodes]
        )
        if call is not None:
            return self._glam_call(call)
        if type_name in _RUST_TYPES:
            builtin = _QUATERNION_BUILTINS.get(_ALIGNED.sub("", method_name))
            if builtin is not None and len(args) == builtin[1]:
                return builtin[0].format(obj, *args)
        if method_name in _ALIGNED_CONVERSIONS and not args:
            return obj
        return self._format_glam_to_array(
            method_name, obj, args, type_name, receiver_node
        )

    def is_pure_glam_call(self, node):
        """Whether the method call ``node`` is one of a glam value, whose methods only read, on pure operands."""
        if not isinstance(node.name, MemberAccessNode):
            return False
        receiver, method_name = node.name.object, node.name.member
        return (
            method_name not in _MUTATING_METHODS
            and self.glam_library_type(self.infer_value_type(receiver)) is not None
            and all(
                self._exact_operand_is_pure(part) for part in (receiver, *node.args)
            )
        )

    def is_glam_library_method(self, method_name, receiver):
        """Whether glam's ``method_name`` on a value of type ``receiver`` is one this module writes."""
        type_name = self.glam_library_type(receiver)
        if type_name is None or not isinstance(method_name, str):
            return False
        name = f"{type_name}_{_ALIGNED.sub('', method_name)}"
        return (
            name in glam_functions()
            or method_name in {"col_mut", "to_euler"}
            or method_name in _ALIGNED_CONVERSIONS
            or (type_name in _RUST_TYPES and method_name != "clone")
            or _ARRAY_FUNCTION.match(method_name) is not None
        )

    def infer_glam_library_method_type(self, method_name, receiver, args):
        type_name = self.glam_library_type(receiver)
        if type_name is None or not isinstance(method_name, str):
            return None
        matrix = _MATRIX.match(type_name)
        if method_name == "col_mut" and matrix:
            return f"{matrix[1]}vec{matrix[2]}"
        if method_name == "to_euler" and to_euler_function(type_name, "XYZ"):
            return "(float, float, float,)"
        function = glam_functions().get(f"{type_name}_{_ALIGNED.sub('', method_name)}")
        if function is not None and len(function.parameters) == len(args) + 1:
            return self._glam_result_type(function)
        quaternion = _RUST_TYPES.get(type_name)
        if quaternion is not None:
            prefix = "d" if quaternion == "DQuat" else ""
            builtin = _QUATERNION_BUILTINS.get(method_name)
            if builtin is not None:
                return builtin[2].format(
                    scalar="double" if prefix else "float",
                    quaternion=quaternion,
                    prefix=prefix,
                )
        if method_name in _ALIGNED_CONVERSIONS:
            return type_name
        shape = self._glam_array_shape(method_name, type_name)
        if shape is None or args:
            return None
        scalar, count, nested = shape
        return f"[[{scalar}; {nested}]; {count}]" if nested else f"[{scalar}; {count}]"

    # Associated functions ---------------------------------------------------------------------------------------

    def _glam_associated_type(self, function_name):
        """``(library type, function)`` of glam's ``Type::function``, or ``None``."""
        if not isinstance(function_name, str) or "::" not in function_name:
            return None
        rust_type, name = self.resolve_imported_module_path(function_name).rsplit(
            "::", 1
        )
        type_name = self.glam_library_type(rust_type)
        return None if type_name is None else (type_name, name)

    def format_glam_library_associated_call(self, function_name, args, arg_nodes):
        """The CrossGL of glam's ``Type::function(args)``, or ``None``."""
        resolved = self._glam_associated_type(function_name)
        if resolved is None:
            return None
        type_name, name = resolved
        if name == "from" and len(args) == 1:
            affine = str(self.infer_value_type(arg_nodes[0])).rsplit("::", 1)[-1]
            if affine in AFFINE_TYPES:
                return f"{affine}_to_matrix({args[0]})"
        if name in ("from_affine3", "from_affine3a") and len(args) == 1:
            # The rotation of an affine transform is that of its matrix.
            matrix = "mat3" if type_name == "quat" else "dmat3"
            call = self._glam_function(type_name, "from_mat3", args, arg_nodes)
            member = self.generate_expression(
                MemberAccessNode(_referenced(arg_nodes[0]), "matrix3")
            )
            return call and self._glam_call((call[0], [f"{matrix}({member})"]))
        call = self._glam_function(type_name, name, args, arg_nodes)
        if call is not None:
            return self._glam_call(call)
        quaternion = _RUST_TYPES.get(type_name)
        if quaternion is not None:
            vector = _QUATERNION_VECTORS[quaternion]
            if (name == "from_xyzw" and len(args) == 4) or (
                name == "from_vec4" and len(args) == 1
            ):
                return f"{vector}({', '.join(args)})"
            if args:
                method = self.format_glam_library_method(
                    name, args[0], args[1:], arg_nodes[1:], quaternion
                )
                if method is not None:
                    return method
        if name == "from_rows" and _MATRIX.match(type_name):
            return f"transpose({type_name}({', '.join(args)}))"
        if name in {"from_vec4", "from"} and len(args) == 1:
            return self._format_glam_conversion(type_name, args[0], arg_nodes)
        if name.startswith("from_") and _ARRAY_FUNCTION.match(name) and len(args) == 1:
            return self._format_glam_from_array(type_name, name, arg_nodes[0])
        return None

    def _format_glam_conversion(self, type_name, text, arg_nodes):
        """glam's ``Vec3A::from_vec4(v)``, and ``From`` between a type and its aligned form or its elements' vector."""
        node = _referenced(arg_nodes[0]) if arg_nodes else None
        source = arg_nodes and self.glam_library_type(
            self.infer_value_type(arg_nodes[0])
        )
        vector = _VECTOR.match(type_name)
        if not source and vector and self._is_array_value(node):
            # ``Vec4::from([x, y, z, w])``
            return self._format_glam_from_array(type_name, "from", node)
        if not source or type_name in _SCALARS:
            return None
        source = _crossgl_type(source)
        if _VECTOR.match(source) and source.replace("4", "3") == type_name:
            return f"{text}.xyz"
        matrices = _MATRIX.match(source), _MATRIX.match(type_name)
        if all(matrices) and matrices[0][2] == matrices[1][2]:
            return f"{type_name}({text})"
        if source == type_name:
            return f"{type_name}({text})"
        return None

    def infer_glam_library_associated_type(self, function_name, args):
        resolved = self._glam_associated_type(function_name)
        if resolved is None:
            return None
        type_name, name = resolved
        args = args or []
        function = glam_functions().get(f"{type_name}_{_ALIGNED.sub('', name)}")
        if function is not None and len(function.parameters) == len(args):
            return self._glam_result_type(function)
        if name.startswith("from_") or name in {"new", "splat", "from"}:
            return _rust_type(type_name)
        if type_name in _RUST_TYPES and args:
            return self.infer_glam_library_method_type(
                name, _RUST_TYPES[type_name], args[1:]
            )
        return None

    def format_glam_library_constant(self, value):
        """``Quat::IDENTITY`` and the matrices' ``IDENTITY`` and ``ZERO``, or ``None``."""
        resolved = self._glam_associated_type(value)
        if resolved is None:
            return None
        type_name, name = resolved
        if type_name in _RUST_TYPES:
            vector = _QUATERNION_VECTORS[_RUST_TYPES[type_name]]
            return f"{vector}(0.0, 0.0, 0.0, 1.0)" if name == "IDENTITY" else None
        matrix = _MATRIX.match(type_name)
        if matrix is None or name not in {"IDENTITY", "ZERO"}:
            return None
        size, diagonal = int(matrix[2]), "1.0" if name == "IDENTITY" else "0.0"
        elements = (
            diagonal if c == r else "0.0" for c in range(size) for r in range(size)
        )
        return f"{type_name}({', '.join(elements)})"

    # Quaternion operators ---------------------------------------------------------------------------------------

    def quaternion_product(self, op, left_node, right_node):
        """The library function glam's ``*`` between a quaternion and a quaternion or vector is, or ``None``."""
        if op != "*":
            return None
        quaternion = self.quaternion_type(self.infer_value_type(left_node))
        if quaternion is None:
            return None
        right = self.glam_library_type(self.infer_value_type(right_node))
        if right == _QUATERNIONS[quaternion]:
            return glam_functions()[f"{right}_mul_quat"]
        if right == ("dvec3" if quaternion == "DQuat" else "vec3"):
            return glam_functions()[f"{_QUATERNIONS[quaternion]}_mul_vec3"]
        return None

    def format_quaternion_binary(self, op, left_node, right_node, left, right):
        """glam's operator between a quaternion and another value as CrossGL, or ``None`` for the plain operator."""
        function = self.quaternion_product(op, left_node, right_node)
        return None if function is None else self._glam_call((function, [left, right]))

    def infer_quaternion_binary_type(self, expression):
        types = [
            self.quaternion_type(self.infer_value_type(node))
            for node in (expression.left, expression.right)
        ]
        if types == [None, None]:
            return None
        function = self.quaternion_product(
            expression.op, expression.left, expression.right
        )
        return self._glam_result_type(function) if function else types[0] or types[1]

    def infer_glam_binary_type(self, left_type, right_type):
        """The type of an arithmetic operator between a glam vector or matrix and a scalar, or a matrix and a vector."""
        left, right = map(self.glam_library_type, (left_type, right_type))
        if left is None or right is None or left == right:
            return None
        if left in _SCALARS or right in _SCALARS:
            return left if right in _SCALARS else right
        if _MATRIX.match(left) and _VECTOR.match(right) and left[-1] == right[-1]:
            return right
        return None

    # Arrays -----------------------------------------------------------------------------------------------------

    def _glam_array_shape(self, name, type_name):
        """``(scalar, count, nested count or None)`` of the array glam's ``to_array`` and its variants give."""
        match = _ARRAY_FUNCTION.match(name)
        if match is None:
            return None
        order, form = match[1] or match[3], match[2] or match[4]
        matrix, vector = _MATRIX.match(type_name), _VECTOR.match(type_name)
        if matrix is vector is None and type_name not in _RUST_TYPES:
            return None
        if matrix is not None:
            if order is None:
                return None
            size = int(matrix[2])
            scalar = "f64" if matrix[1] else "f32"
            return (
                (scalar, size, size) if form == "array_2d" else (scalar, size**2, None)
            )
        if order is not None or form == "array_2d":
            return None
        if type_name in _RUST_TYPES:
            return ("f64" if type_name == "dquat" else "f32"), 4, None
        scalar = {"d": "f64", "i": "i32", "u": "u32", "b": "bool"}.get(vector[1], "f32")
        return scalar, int(vector[2]), None

    def glam_slice_write(self, call, indent):
        """A glam slice write evaluates its receiver once and writes the leading elements in column order."""
        method = call.name
        if not isinstance(method, MemberAccessNode) or method.member not in (
            "write_to_slice",
            "write_cols_to_slice",
        ):
            return None
        receiver = method.object
        kind = self.glam_library_type(self.infer_value_type(receiver))
        if not kind:
            return None
        columns = method.member == "write_cols_to_slice"
        shape = self._glam_array_shape("to_cols_array" if columns else "to_array", kind)
        if shape is None:
            return None
        scalar, count, _ = shape
        destination = call.args[0] if len(call.args) == 1 else None
        if isinstance(destination, ReferenceNode) and destination.is_mutable:
            destination = destination.expression
        if not isinstance(destination, str) or not self.is_plain_identifier(
            destination
        ):
            self.refuse_import(
                f"{method.member} needs one mutable slice or array variable"
            )
            return ""
        element = self.map_type(scalar)
        declared = self.map_type(self.infer_value_type(destination))
        array = re.fullmatch(rf"{re.escape(element)}\[(\d+)\]", declared)
        if declared != f"RWStructuredBuffer<{element}>" and (
            not array or int(array[1]) < count
        ):
            self.refuse_import(
                f"{method.member} needs a writable slice of at least {count} {element} elements"
            )
            return ""
        value = self.generate_expression(receiver)
        target = self.generate_expression(destination)
        local = self.crossgl_identifier(
            "_rust_slice_value", re.findall(r"\w+", value + " " + target)
        )
        lines = [f"{_crossgl_type(kind)} {local} = {value};"]
        width = int(kind[-1]) if columns else None
        for i in range(count):
            field = f"[{i // width}][{i % width}]" if columns else "." + "xyzw"[i]
            lines.append(f"{target}[{i}] = {local}{field};")
        body = "".join(f"{indent}    {line}\n" for line in lines)
        return f"{indent}{{\n{body}{indent}}}\n"

    def _format_glam_to_array(self, method_name, obj, args, type_name, receiver_node):
        if args or not method_name.startswith("to_"):
            return None
        shape = self._glam_array_shape(method_name, type_name)
        if shape is None:
            return None
        if not self._exact_operands_are_pure(obj, receiver_node, []):
            return self._refuse_exact_method(method_name)
        _, count, nested = shape
        if _MATRIX.match(type_name) is None:
            return "{" + ", ".join(f"{obj}.{c}" for c in "xyzw"[:count]) + "}"
        size = nested or round(count**0.5)
        rows = "rows" in method_name
        elements = [
            [f"{obj}[{b}][{a}]" if rows else f"{obj}[{a}][{b}]" for b in range(size)]
            for a in range(size)
        ]
        if nested:
            return (
                "{" + ", ".join("{" + ", ".join(line) + "}" for line in elements) + "}"
            )
        return "{" + ", ".join(element for line in elements for element in line) + "}"

    def infer_glam_array_element_type(self, expression):
        """The type of :meth:`format_glam_array_element`'s element, or ``None``."""
        array = self.infer_value_type(expression.array)
        match = re.match(r"^\[(\[\w+; ?\d+\]|\w+); ?\d+\]$", array or "")
        return match and match[1]

    def format_glam_array_element(self, expression):
        """``v.to_array()[i]`` and its variants as the element of the vector or matrix, or ``None``."""
        call = expression.array
        if not isinstance(call, FunctionCallNode) or call.args:
            return None
        if not isinstance(call.name, MemberAccessNode):
            return None
        name = call.name.member
        if not isinstance(name, str) or not name.startswith("to_"):
            return None
        type_name = self.glam_library_type(self.infer_value_type(call.name.object))
        if type_name is None or self._glam_array_shape(name, type_name) is None:
            return None
        obj = self.generate_expression(call.name.object)
        if "rows" in name:
            obj = f"transpose({obj})"
        index = self.generate_expression(expression.index)
        matrix = _MATRIX.match(type_name)
        if matrix is None or name.endswith("_2d"):
            return f"{obj}[{index}]"
        if not self._exact_operand_is_pure(expression.index):
            return self._refuse_exact_method(name)
        if index.isdigit():
            column, row = divmod(int(index), int(matrix[2]))
            return f"{obj}[{column}][{row}]"
        return f"{obj}[{index} / {matrix[2]}u][{index} % {matrix[2]}u]"

    def _glam_array_vector(self, shape, node):
        """The vector whose elements the array ``node`` of the shape ``shape`` lists, or ``None``.

        That is ``v`` for ``v.to_array()``, and the column for an element of ``m.to_cols_array_2d()``.
        """
        scalar, count, nested = shape
        if nested or self.infer_value_type(node) != f"[{scalar}; {count}]":
            return None
        if isinstance(node, ArrayAccessNode):
            return self.format_glam_array_element(node)
        if (
            isinstance(node, FunctionCallNode)
            and isinstance(node.name, MemberAccessNode)
            and node.name.member == "to_array"
            and self.glam_library_type(self.infer_value_type(node.name.object))
        ):
            return self.generate_expression(node.name.object)
        return None

    def _format_glam_from_array(self, type_name, name, node):
        shape = self._glam_array_shape(
            "from_array" if name == "from" else name, type_name
        )
        if shape is None:
            return None
        node = _referenced(node)
        vector = self._glam_array_vector(shape, node)
        if vector is not None:
            return f"{_crossgl_type(type_name)}({vector})"
        _, count, nested = shape
        if nested:
            columns = self._glam_array_elements(node, count, texts=False)
            elements = columns and [
                element
                for column in columns
                for element in self._glam_array_elements(column, nested) or [None]
            ]
            if elements and None in elements:
                elements = None
        else:
            elements = self._glam_array_elements(node, count)
        if elements is None:
            return self.refuse_import(
                f"'{name}' with an operand that is not a named array, an array literal or a slice of either",
                placeholder="0",
            )
        constructor = _crossgl_type(type_name)
        text = f"{constructor}({', '.join(elements)})"
        return f"transpose({text})" if "rows" in name else text

    def _glam_array_elements(self, node, count, texts=True):
        """The first ``count`` elements of an array or slice as CrossGL texts, or as nodes, or ``None``."""
        node = _referenced(node)
        if isinstance(node, ArrayNode):
            if node.size is not None or len(node.elements) != count:
                return None
            elements = list(node.elements)
        else:
            start = None
            if isinstance(node, ArrayAccessNode) and isinstance(node.index, RangeNode):
                node, start = node.array, node.index.start
                if start is not None and not self._exact_operand_is_pure(start):
                    return None
            if not self._is_glam_array(node):
                return None
            indices = [str(n) for n in range(count)]
            if start is not None:
                indices = [start, *(BinaryOpNode(start, "+", n) for n in indices[1:])]
            elements = [ArrayAccessNode(node, index) for index in indices]
        if not texts:
            return elements
        return [self.generate_expression(element) for element in elements]

    def _is_array_value(self, node):
        if isinstance(node, ArrayNode):
            return True
        value_type = self.infer_value_type(node)
        return isinstance(value_type, str) and (
            value_type.startswith("[") or value_type.endswith("]")
        )

    def _is_glam_array(self, node):
        """Whether ``node`` names an array or a buffer, or an element of a nested one, and reading it is pure."""
        if isinstance(node, ArrayAccessNode):
            return self._is_glam_array(node.array) and self._exact_operand_is_pure(
                node.index
            )
        if isinstance(node, MemberAccessNode):
            return self._is_glam_array(node.object)
        return isinstance(node, (VariableNode, str))
