"""Calls that read an element of a texture array chosen at run time, for WebGL 2.

GLSL ES 3.00 indexes a sampler array with constant expressions only (ESSL 3.00 section 12.30). The WebGL generator
writes a ``switch`` around a declaration, an assignment or a return whose value makes one such call. Any other place,
``colour += textures[k].Sample(s, uv)``, an ``if`` condition or an expression with two such calls, has no statement to
put the ``switch`` in, so :func:`select_sampler_array_elements` moves the call into a function:

.. code-block:: glsl

    vec4 cgl_select_textures(int element, vec2 a2) {
        if (element == 1) { return texture(textures[1], a2); }
        return texture(textures[0], a2);
    }

A call whose operand types cannot be inferred stays as it is, and the generator refuses it.
"""

from __future__ import annotations

import functools

from .. import ast as A
from .helpers import HELPER_MARK
from .hub_types import call_name, iter_functions
from .rewrite import clone
from .scoped_walk import ScopedWalker

__all__ = [
    "ConstantIndexWalker",
    "ElementCalls",
    "array_size",
    "is_resource_type",
    "parsed_function",
    "select_sampler_array_elements",
]

_PREFIX = "cgl_select_"
_MARK = "webgl_sampler_arrays"
_SAMPLERS = ("sampler", "texture", "isampler", "usampler", "itexture", "utexture")
_SHORT_CIRCUIT = frozenset({"&&", "||"})
_SCALARS = {"b": "bool", "i": "int", "u": "uint", "f": "float"}
_VECTORS = {"b": "bvec", "i": "ivec", "u": "uvec", "f": "vec"}


def _type_name(node):
    return str(getattr(node, "name", "") or "")


def is_resource_type(node):
    return _type_name(node).lower().startswith(_SAMPLERS)


def _constant(expr):
    """Whether ``expr`` is built of literals alone, as a texel offset has to be."""
    if isinstance(expr, A.LiteralNode):
        return True
    if isinstance(expr, A.UnaryOpNode):
        return expr.op in ("+", "-") and _constant(expr.operand)
    return (
        isinstance(expr, A.FunctionCallNode)
        and call_name(expr) in ("vec2", "vec3", "vec4", "ivec2", "ivec3", "ivec4")
        and all(_constant(argument) for argument in expr.arguments or [])
    )


def array_size(node):
    size = getattr(node, "size", None)
    size = getattr(size, "value", size)
    return size if isinstance(size, int) and not isinstance(size, bool) else None


@functools.lru_cache(maxsize=None)
def parsed_function(source):
    from ..source_registry import SOURCE_REGISTRY, register_default_sources

    register_default_sources()
    text = "shader __cgl_sampler_arrays {\n" + source + "\n}\n"
    (function,) = SOURCE_REGISTRY.get("cgl").parse(text).functions
    return function


class ConstantIndexWalker(ScopedWalker):
    """Knows which indices are constant expressions in GLSL ES."""

    def __init__(self, program):
        super().__init__(program)
        self.constants = {
            constant.name for constant in getattr(program, "constants", None) or []
        }
        for variable in getattr(program, "global_variables", None) or []:
            self.note_constant(variable)

    def note_constant(self, node):
        if "const" in {
            str(name).lower() for name in getattr(node, "qualifiers", None) or []
        }:
            self.constants.add(node.name)

    def is_constant_index(self, expr):
        return all(
            isinstance(node, (A.LiteralNode, A.UnaryOpNode, A.BinaryOpNode))
            or not isinstance(node, A.ExpressionNode)
            or (isinstance(node, A.IdentifierNode) and node.name in self.constants)
            for node in expr.walk()
        )


class ElementCalls(ConstantIndexWalker):
    """Moves each call that reads a run-time element of a texture array to a function."""

    prefix = _PREFIX
    # Keeps apart the functions of calls that differ in more than their operands.
    variant = None

    def __init__(self, program):
        super().__init__(program)
        self.added = {}
        self.kept = set()
        self.globals = {
            variable.name
            for variable in getattr(program, "global_variables", None) or []
            if getattr(variable, "name", None)
        }
        self.taken = {str(function.name) for function in iter_functions(program)}

    def run(self, function, stage):
        self.locals = {parameter.name for parameter in function.parameters or []}
        super().run(function, stage)

    def _walk(self, node):
        value = None
        if isinstance(node, A.VariableNode):
            value = node.initial_value
            self.note_constant(node)
        elif isinstance(node, A.ReturnNode):
            value = node.value
        elif isinstance(node, A.AssignmentNode) and str(node.operator) == "=":
            value = node.value
        if isinstance(value, A.ASTNode):
            self.keep_single_call(value)
        super()._walk(node)

    def keep_single_call(self, value):
        """The generator writes the ``switch`` of a value that makes one such call unconditionally."""
        calls = [
            node for node in value.walk() if self.dynamic_argument(node) is not None
        ]
        conditional = any(
            isinstance(node, A.TernaryOpNode)
            or (isinstance(node, A.BinaryOpNode) and node.op in _SHORT_CIRCUIT)
            for node in value.walk()
        )
        if len(calls) == 1 and not conditional:
            self.kept.add(id(calls[0]))

    def dynamic_argument(self, node):
        """The position and the size of the texture array element ``node`` is called with, or ``None``."""
        if not isinstance(node, A.FunctionCallNode):
            return None
        for position, argument in enumerate(node.arguments or []):
            if not isinstance(argument, A.ArrayAccessNode) or not isinstance(
                argument.array_expr, A.IdentifierNode
            ):
                continue
            declared = self.scope.node_type(argument.array_expr)
            if not isinstance(declared, A.ArrayType) or not self.is_resource(
                declared.element_type
            ):
                continue
            size = array_size(declared)
            if size and not self.is_constant_index(argument.index_expr):
                return position, size
        return None

    def spelled_result(self, node):
        """The CrossGL spelling of the type the call ``node`` returns, or ``None``."""
        return self.spelled(node)

    def is_resource(self, node):
        """Whether the type ``node`` is a texture or a sampler."""
        return is_resource_type(node)

    def refuse(self, node):
        """Called for a call that stays as it is; WebGL's generator refuses it."""

    def is_other_element(self, argument):
        """Whether ``argument`` is an element of another program-scope array of samplers or textures."""
        return (
            isinstance(argument, A.ArrayAccessNode)
            and isinstance(argument.array_expr, A.IdentifierNode)
            and argument.array_expr.name in self.globals
            and argument.array_expr.name not in self.locals
            and isinstance(self.scope.node_type(argument.array_expr), A.ArrayType)
            and self.is_resource(self.scope.node_type(argument.array_expr).element_type)
        )

    def spelled(self, expr):
        """The CrossGL spelling of the type of ``expr``, or ``None``."""
        kind = self.scope.infer(expr)
        if kind is None or kind.bits not in (1, 32) or kind.kind not in _SCALARS:
            return None
        if kind.lanes == 1:
            return _SCALARS[kind.kind]
        return f"{_VECTORS[kind.kind]}{kind.lanes}"

    def visit(self, node):
        found = self.dynamic_argument(node)
        if found is None or id(node) in self.kept:
            return
        position, size = found
        result = self.spelled_result(node)
        if result is None:
            self.refuse(node)
            return
        parameters, passed, inner = ["int element"], [], []
        for index, argument in enumerate(node.arguments):
            if index == position:
                inner.append(argument.array_expr)
                array = argument.array_expr.name
                if array in self.locals:
                    # A texture array parameter has no name outside this function.
                    self.refuse(node)
                    return
                continue
            if _constant(argument) or (
                isinstance(argument, A.IdentifierNode)
                and self.is_resource(self.scope.node_type(argument))
                and argument.name in self.globals
                and argument.name not in self.locals
            ):
                inner.append(argument)
                continue
            if self.is_other_element(argument):
                if self.is_constant_index(argument.index_expr):
                    inner.append(argument)
                    continue
                parameters.append(f"int e{index}")
                passed.append(
                    A.FunctionCallNode(A.IdentifierNode("int"), [argument.index_expr])
                )
                inner.append(
                    A.ArrayAccessNode(
                        argument.array_expr, A.IdentifierNode(f"e{index}")
                    )
                )
                continue
            spelled = self.spelled(argument)
            if spelled is None:
                self.refuse(node)
                return
            parameters.append(f"{spelled} a{index}")
            passed.append(argument)
            inner.append(A.IdentifierNode(f"a{index}"))
        name = self.helper(node, position, size, result, parameters, inner)
        element = node.arguments[position].index_expr
        node.function = node.name = A.IdentifierNode(name)
        node.arguments = node.args = [
            A.FunctionCallNode(A.IdentifierNode("int"), [element]),
            *passed,
        ]
        node.generic_args = []

    def helper(self, node, position, size, result, parameters, inner):
        """The name of the function that makes the call ``node`` for each element of the array."""
        key = (
            call_name(node),
            position,
            result,
            tuple(parameters),
            str(inner),
            self.variant,
        )
        if key in self.added:
            return self.added[key].name
        base = name = f"{self.prefix}{inner[position].name}"
        count = 1
        while name in self.taken:
            count += 1
            name = f"{base}_{count}"
        self.taken.add(name)
        function = self.selection(name, node, position, size, result, parameters, inner)
        self.added[key] = function
        self.scope.functions[name] = function.return_type
        return name

    def selection(self, name, node, position, size, result, parameters, inner):
        """The function ``name``, which makes the call ``node`` with the element it is told."""
        cases = "\n".join(
            f"if (element == {element}) {{ return {result}(0); }}"
            for element in range(1, size)
        )
        source = f"{result} {name}({', '.join(parameters)}) {{\n{cases}\nreturn {result}(0);\n}}"
        function = clone(parsed_function(source))
        function.annotations[HELPER_MARK] = _MARK
        returns = [
            item for item in function.body.walk() if isinstance(item, A.ReturnNode)
        ]
        # The last return is element 0, which an index past the end reads as well.
        for element, returned in zip([*range(1, size), 0], returns):
            called = clone(node)
            called.arguments = called.args = [
                (
                    clone(argument)
                    if index != position
                    else A.ArrayAccessNode(
                        clone(argument), A.LiteralNode(element, A.PrimitiveType("int"))
                    )
                )
                for index, argument in enumerate(inner)
            ]
            returned.value = called
        return function


def select_sampler_array_elements(program, target) -> None:
    """Move the calls WebGL cannot write in place, which read a run-time element of a texture array, to functions."""
    if str(target or "").lower() != "webgl" or not isinstance(program, A.ShaderNode):
        return
    if not isinstance(getattr(program, "functions", None), list):
        return
    calls = ElementCalls(program)
    calls.run_program()
    program.functions[0:0] = calls.added.values()
