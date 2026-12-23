"""Fixed-size array return values for CUDA and HIP (#3728).

C++ cannot return a built-in array, so a CrossGL function whose return type is
``float[2]`` used to be written as ``__device__ float[2] same(float x[2])``,
which both nvcc and hipcc reject. Each such array type instead gets a generated
wrapper struct holding the array::

    struct CrossGLFixedArray_float_2 {
        float value[2];
        __host__ __device__ float& operator[](int index) { return value[index]; }
        __host__ __device__ const float& operator[](int index) const { return value[index]; }
    };

The function returns the wrapper, ``return x;`` becomes a brace-initialized
wrapper of the elements, and a local initialized from such a call is declared
with the wrapper type so subscripts keep working through ``operator[]``. Where
a plain C array is assigned from a result, the result is held in a temporary
and copied element by element, as in :mod:`cuda_hip_array_copies`. A wrapper
value passed where an array parameter is expected is passed as ``.value``,
which decays to the pointer a by-value array parameter is adjusted to and binds
to the reference an ``inout`` array parameter becomes.
"""

from __future__ import annotations

import re
from hashlib import sha256

from ..ast import (
    ArrayAccessNode,
    ArrayLiteralNode,
    FunctionCallNode,
    IdentifierNode,
    LiteralNode,
    PrimitiveType,
)
from ..semantics.rewrite import is_pure
from .generic_function_utils import iter_function_nodes

__all__ = ["adjust_call_arguments", "array_returns", "reset_array_returns"]

_ARRAY_TYPE = re.compile(r"^(?P<element>.+?)(?P<extents>(?:\s*\[\s*[^\]]*\])+)\s*$")
_EXTENT = re.compile(r"\[\s*([^\]]*?)\s*\]")


def array_returns(codegen):
    """The per-generation :class:`CppArrayReturns` state of a CUDA or HIP generator."""
    state = getattr(codegen, "_cpp_array_returns", None)
    if state is None:
        if hasattr(codegen, "convert_crossgl_type_to_cuda"):
            state = CppArrayReturns(
                codegen, "CUDA", codegen.convert_crossgl_type_to_cuda
            )
        else:
            state = CppArrayReturns(codegen, "HIP", codegen.map_type)
        codegen._cpp_array_returns = state
    return state


def reset_array_returns(codegen):
    codegen._cpp_array_returns = None


class CppArrayReturns:
    """Wrapper structs for the array types a program's functions return."""

    def __init__(self, codegen, label, convert_type):
        self.codegen = codegen
        self.label = label
        self.convert_type = convert_type
        # Source array type text -> wrapper struct name.
        self.wrappers = {}
        # Wrapper struct name -> its definition text, in registration order.
        self.definitions = {}
        # Locals of the function being rendered that hold a wrapper, name -> source array type.
        self.locals = {}
        self.result_index = 0

    # Shapes -----------------------------------------------------------------------------------------------------

    def array_parts(self, type_text):
        """``(element type text, [extent, ...])`` for a fixed-size array type, or ``None``."""
        if not isinstance(type_text, str):
            return None
        match = _ARRAY_TYPE.match(type_text.strip())
        if match is None:
            return None
        extents = []
        for extent in _EXTENT.findall(match.group("extents")):
            if not extent.isdigit() or int(extent) <= 0:
                return None
            extents.append(int(extent))
        return match.group("element").strip(), extents

    def is_array_type(self, type_text):
        return self.array_parts(type_text) is not None

    def wrapper_for(self, type_text):
        """The wrapper struct name for array type ``type_text``, registering its definition."""
        parts = self.array_parts(type_text)
        if parts is None:
            return None
        name = self.wrappers.get(type_text)
        if name is not None:
            return name
        element, extents = parts
        base = "CrossGLFixedArray_" + re.sub(r"\W+", "_", element).strip("_")
        base += "".join(f"_{extent}" for extent in extents)
        name = base
        taken = set(getattr(self.codegen, "structs_by_name", {}) or {})
        taken.update(getattr(self.codegen, "value_array_struct_names", ()) or ())
        if name in taken:
            name = f"{base}_{sha256(type_text.encode('utf-8')).hexdigest()[:8]}"
        self.wrappers[type_text] = name
        self.definitions[name] = self._definition(name, element, extents)
        return name

    def _definition(self, name, element, extents):
        mapped = self.convert_type(element)
        declarator = "value" + "".join(f"[{extent}]" for extent in extents)
        if len(extents) == 1:
            subscript = f"{mapped}&"
            const_subscript = f"const {mapped}&"
        else:
            # A nested row decays to a pointer, which the next subscript indexes.
            subscript = f"{mapped}*"
            const_subscript = f"const {mapped}*"
        return (
            f"struct {name} {{\n"
            f"    {mapped} {declarator};\n"
            f"    __host__ __device__ {subscript} operator[](int index) "
            "{ return value[index]; }\n"
            f"    __host__ __device__ {const_subscript} operator[](int index) const "
            "{ return value[index]; }\n"
            "};"
        )

    def collect(self, ast_node):
        """Register a wrapper for every array type a function of the program returns."""
        functions = list(iter_function_nodes(ast_node))
        specializations = (
            getattr(self.codegen, "generic_function_specializations", {}) or {}
        )
        functions.extend(specializations.values())
        for function in functions:
            return_type = self.codegen.type_name_string(
                getattr(function, "return_type", None)
            )
            if return_type:
                self.wrapper_for(return_type)

    def definitions_text(self):
        return "\n\n".join(self.definitions.values())

    # Function signatures and returns ----------------------------------------------------------------------------

    def return_type_text(self, node):
        """The wrapper name when function ``node`` returns a fixed-size array, else ``None``."""
        return_type = self.codegen.type_name_string(getattr(node, "return_type", None))
        if not return_type:
            return None
        return self.wrapper_for(return_type)

    def render_return(self, value):
        """The returned expression of an array-returning function, or ``None`` to render it as usual."""
        codegen = self.codegen
        return_type = codegen.type_name_string(codegen.current_function_return_type)
        parts = self.array_parts(return_type)
        if parts is None or value is None:
            return None
        if self.is_array_return_call(value):
            return codegen.visit(value)
        if isinstance(value, ArrayLiteralNode):
            return "{" + codegen.visit(value) + "}"
        if not is_pure(value):
            return codegen.refuse_lowering(
                f"array return: '{return_type}' is returned element by element in "
                f"{self.label}, which evaluates the returned value once per element, "
                "and this return value has effects"
            )
        return "{" + self._element_list(value, parts) + "}"

    def _element_list(self, expr, parts):
        _element, extents = parts
        elements = []
        for index in range(extents[0]):
            access = ArrayAccessNode(expr, LiteralNode(index, PrimitiveType("int")))
            if len(extents) > 1:
                rendered = self._element_list(access, (_element, extents[1:]))
            else:
                rendered = self.codegen.visit(access)
            elements.append(rendered)
        return "{" + ", ".join(elements) + "}"

    # Locals and assignments -------------------------------------------------------------------------------------

    def is_array_return_call(self, expr):
        """Whether ``expr`` calls a program function returning a fixed-size array."""
        if not isinstance(expr, FunctionCallNode):
            return False
        result_type = self.codegen.type_name_string(
            self.codegen.expression_result_type(expr)
        )
        return self.is_array_type(result_type)

    def declaration_type(self, node, var_type_text, initial_value):
        """The wrapper type a local initialized from an array result takes, or ``None``."""
        if initial_value is None or not self.is_array_return_call(initial_value):
            return None
        if not self.is_array_type(var_type_text):
            return None
        self.locals[node.name] = var_type_text
        return self.wrapper_for(var_type_text)

    def assignment_lines(self, target, value):
        """Statement lines assigning an array result to a plain C array, or ``None``."""
        if not self.is_array_return_call(value):
            return None
        codegen = self.codegen
        if isinstance(target, IdentifierNode) and target.name in self.locals:
            return None
        target_type = codegen.type_name_string(codegen.expression_result_type(target))
        parts = self.array_parts(target_type)
        if parts is None:
            return None
        if not is_pure(target):
            return codegen.refuse_lowering(
                f"array assignment: '{target_type}' values are copied element by "
                f"element in {self.label}, which evaluates the assigned array once "
                "per element, and this assignment's target has effects"
            )
        temporary = f"__crossgl_array_result_{self.result_index}"
        self.result_index += 1
        indent = "    " * codegen.indent_level
        lines = [f"{indent}auto {temporary} = {codegen.visit(value)};"]
        lines.extend(self._copy_lines(target, IdentifierNode(temporary), parts, indent))
        return "\n".join(lines)

    def _copy_lines(self, target, value, parts, indent):
        _element, extents = parts
        lines = []
        for index in range(extents[0]):
            literal = LiteralNode(index, PrimitiveType("int"))
            target_access = ArrayAccessNode(target, literal)
            value_access = ArrayAccessNode(value, literal)
            if len(extents) > 1:
                lines.extend(
                    self._copy_lines(
                        target_access, value_access, (_element, extents[1:]), indent
                    )
                )
            else:
                lines.append(
                    f"{indent}{self.codegen.visit(target_access)} = "
                    f"{self.codegen.visit(value_access)};"
                )
        return lines

    # Call arguments ---------------------------------------------------------------------------------------------

    def _wrapper_value(self, expr):
        """``(root local name or None, subscript depth)`` when ``expr`` holds a wrapper value."""
        if isinstance(expr, IdentifierNode) and expr.name in self.locals:
            return expr.name, 0
        if self.is_array_return_call(expr):
            return None, 0
        if isinstance(expr, ArrayAccessNode):
            root = self._wrapper_value(expr.array_expr)
            if root is not None:
                name, depth = root
                type_text = (
                    self.locals.get(name)
                    if name is not None
                    else self.codegen.type_name_string(
                        self.codegen.expression_result_type(expr.array_expr)
                    )
                )
                parts = self.array_parts(type_text)
                if parts is not None and depth + 1 < len(parts[1]):
                    return name, depth + 1
        return None

    def argument(self, arg, rendered):
        """Render a wrapper value passed to an array parameter as its ``value`` member.

        ``None`` leaves the argument as rendered.
        """
        if self._wrapper_value(arg) is None:
            return None
        if isinstance(arg, ArrayAccessNode):
            # h[1] of a wrapper local h is h.value[1], not h[1].value.
            root = arg
            indices = []
            while isinstance(root, ArrayAccessNode):
                indices.append(root.index_expr)
                root = root.array_expr
            if isinstance(root, IdentifierNode) and root.name in self.locals:
                rendered = f"{root.name}.value"
                for index in reversed(indices):
                    rendered += f"[{self.codegen.visit(index)}]"
                return rendered
        return f"{rendered}.value"

    def refuse_struct_member_argument(self, func_name, raw_args):
        """Refuse an array result initializing a structure member, which has no wrapper form."""
        structs = getattr(self.codegen, "structs_by_name", {}) or {}
        if func_name not in structs:
            return False
        for arg in raw_args or []:
            if self.is_array_return_call(arg) or (
                isinstance(arg, IdentifierNode) and arg.name in self.locals
            ):
                self.codegen.refuse_lowering(
                    "array member initializer: an array result is held in a "
                    f"generated wrapper struct in {self.label} and cannot initialize "
                    f"the array member of '{func_name}'"
                )
                return True
        return False


def adjust_call_arguments(codegen, func_name, raw_args, args):
    """Pass wrapper-held array values to a program function as their ``value`` member.

    A structure constructor instead refuses an array result, which cannot
    initialize its array member.
    """
    state = array_returns(codegen)
    if not codegen.is_user_defined_function(func_name):
        state.refuse_struct_member_argument(func_name, raw_args)
        return args
    return [
        state.argument(arg, rendered) or rendered
        for arg, rendered in zip(raw_args, args)
    ]
