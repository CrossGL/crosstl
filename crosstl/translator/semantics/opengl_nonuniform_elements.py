"""Texture array elements that differ between the invocations of a draw, for OpenGL.

``textures[NonUniformResourceIndex(k)].Sample(s, uv)`` and ``texture(tex[nonuniformEXT(k)], uv)`` read the element of
each invocation. OpenGL has no such index: an array of samplers or images takes a dynamically uniform one only (GLSL
4.60 section 4.1.7.1), and a driver may read one element for every invocation of a group, which Mesa does. A call that
marks its index is therefore moved to a function that goes through the elements with a loop, whose index is uniform:

.. code-block:: glsl

    vec4 cgl_nonuniform_tex(int element, vec2 a1) {
    #ifdef VULKAN
        return texture(tex[nonuniformEXT(element)], a1);
    #else
        vec2 across = dFdx(a1);
        vec2 down = dFdy(a1);
        for (int candidate = 0; candidate < 4; candidate++) {
            if (candidate == element) { return textureGrad(tex[candidate], a1, across, down); }
        }
        return vec4(0);
    #endif
    }

The branch on the element is no uniform control flow, so an implicit sample takes gradients from before it. A call
without such a form is made for every element, and so is a call that a stage without gradients reaches as well. A
call that such stages alone reach samples level 0, wherever it stands. An index past the end reads zero and stores nothing. The generator
writes the two branches (:mod:`crosstl.translator.codegen.glsl_nonuniform_extension`), and there an array whose
length the generator chooses gets its ``length()`` as the end of the loop.

Metal marks no index, so its reader marks each one. An index of literals and counters of enclosing ``for`` loops is the
same for every invocation that reads with it, and stays; the loop would otherwise go through the array for each step.

A call with an operand whose type is not known, or with two marked elements, keeps its marked indices.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.call_graph import CallGraph
from .annotate import _counter_step, _writes
from .hub_types import call_name, iter_functions
from .implicit_lod import BASE_LEVEL_STAGES, IMPLICIT_FORM_NAMES, _StageReach
from .non_uniform_indices import NON_UNIFORM_INDEX_FUNCTIONS
from .rewrite import clone
from .scoped_walk import parameter_type
from .webgl_sampler_arrays import ElementCalls, array_size
from .webgl_unsized_arrays import texture_array_sizes
from .wgsl_resource_arrays import (
    _GRADIENT_FORMS,
    ArrayElementCalls,
    _is_resource,
    declare_entry_parameters,
)

__all__ = [
    "ARRAY_LENGTH",
    "INFERRED_TEXTURE_LENGTH",
    "NATIVE_INDEX",
    "NONUNIFORM_HELPER_PREFIX",
    "select_nonuniform_elements",
    "implicit_gradients",
]

NONUNIFORM_HELPER_PREFIX = "cgl_nonuniform_"
# Stands for the condition of the branch that Vulkan takes.
NATIVE_INDEX = "CROSSGL_NONUNIFORM_INDEX"
# Stands for the length of the array that the loop reads.
ARRAY_LENGTH = "CROSSGL_ARRAY_LENGTH"
# An extent inferred for OpenGL's loop leaves Vulkan's descriptor array runtime-sized.
INFERRED_TEXTURE_LENGTH = "cgl_opengl_inferred_texture_length"
_TARGETS = frozenset({"opengl", "glsl", "gles"})
_LOOP = "for (int candidate = 0; candidate < {size}; candidate++) {{\n{body}\n}}"


def _is_marked(index):
    return (
        isinstance(index, A.FunctionCallNode)
        and call_name(index) in NON_UNIFORM_INDEX_FUNCTIONS
        and len(index.arguments or []) == 1
    )


def _uniform_indices(node, counters):
    """The marked indices in ``node`` of literals and ``counters``, which have one value in each step of their loops."""
    if isinstance(node, A.ForNode):
        counter, _step, _update = _counter_step(node.update)
        written = counter is None or _writes(node.body, counter)
        if not written and _starts_with_literal(node.init, counter):
            counters = counters | {counter}
    if _is_marked(node):
        names = {
            item.name
            for item in node.arguments[0].walk()
            if isinstance(item, A.IdentifierNode)
        }
        plain = all(
            isinstance(
                item, (A.LiteralNode, A.BinaryOpNode, A.UnaryOpNode, A.IdentifierNode)
            )
            for item in node.arguments[0].walk()
            if isinstance(item, A.ExpressionNode)
        )
        if plain and names <= counters:
            yield node
        return
    for child in node.child_nodes():
        yield from _uniform_indices(child, counters)


def _starts_with_literal(init, counter):
    if isinstance(init, A.VariableNode):
        name, value = init.name, init.initial_value
    else:
        node = getattr(init, "expression", init)
        if not isinstance(node, A.AssignmentNode) or node.operator != "=":
            return False
        name, value = getattr(node.target, "name", None), node.value
    return name == counter and isinstance(value, A.LiteralNode)


def _has_derivative_group(stage):
    return any(
        str(entry.name).startswith("derivative_group_")
        for layout in getattr(stage, "layout_qualifiers", None) or []
        for entry in layout.entries
    )


def implicit_gradients(program):
    """For each function, by id, whether the stages that reach it have gradients: ``"all"``, ``"some"`` or ``"none"``."""
    graph = CallGraph(program)
    reach = _StageReach(program, graph)
    without = set(BASE_LEVEL_STAGES)
    if not any(
        _has_derivative_group(stage) for stage in (program.stages or {}).values()
    ):
        without |= {"compute", "mesh", "task"}
    found = {}
    for function, stages in zip(graph.functions, reach.stages):
        missing = stages & without
        found[id(function)] = (
            "all" if not missing else "none" if missing == stages else "some"
        )
    return found


def _marked_parameters(entry):
    """The textures and samplers of an entry point that reads an element of one with a marked index, as Metal's do."""
    resources = [
        parameter
        for parameter in entry.parameters or []
        if _is_resource(parameter_type(parameter))
    ]
    arrays = {
        parameter.name
        for parameter in resources
        if isinstance(parameter_type(parameter), A.ArrayType)
    }
    calls = _marked_arrays(entry) if arrays else set()
    return resources if arrays & calls else []


class _Calls(ArrayElementCalls):
    """The calls that read an element with a marked index, each moved to a function."""

    prefix = NONUNIFORM_HELPER_PREFIX
    mark = "opengl_nonuniform_elements"

    def __init__(self, program):
        super().__init__(program)
        self.uniform = {
            id(node)
            for function in iter_functions(program)
            for node in _uniform_indices(function.body, frozenset())
        }
        self.gradients_of = implicit_gradients(program)

    def run(self, function, stage):
        self.variant = self.gradients_of.get(id(function), "all")
        super().run(function, stage)

    def dynamic_argument(self, node):
        if not isinstance(node, A.FunctionCallNode) or call_name(node) in self.taken:
            return None
        found = []
        for position, argument in enumerate(node.arguments or []):
            if (
                isinstance(argument, A.ArrayAccessNode)
                and isinstance(argument.array_expr, A.IdentifierNode)
                and _is_marked(argument.index_expr)
                and id(argument.index_expr) not in self.uniform
            ):
                declared = self.scope.node_type(argument.array_expr)
                if isinstance(declared, A.ArrayType) and self.is_resource(
                    declared.element_type
                ):
                    found.append((position, array_size(declared) or ARRAY_LENGTH))
        return found[0] if len(found) == 1 else None

    def refuse(self, node):
        """The call keeps its marked index."""

    def visit(self, node):
        if (found := self.dynamic_argument(node)) is None:
            return
        element = node.arguments[found[0]]
        ElementCalls.visit(self, node)
        if call_name(node) in self.taken:
            # The function marks the index where it reads the element.
            operand = element.index_expr.arguments[0]
            node.arguments[0] = A.FunctionCallNode(A.IdentifierNode("int"), [operand])

    def selection(self, name, node, position, size, result, parameters, inner):
        called = call_name(node)
        implicit = called in IMPLICIT_FORM_NAMES or called.startswith("textureQueryLod")
        if implicit and self.variant != "none":
            if (
                self.variant == "all"
                and called in _GRADIENT_FORMS
                and inner[position].name not in self.compared
            ):
                return self.gradients(
                    name, node, position, size, result, parameters, inner
                )
            return self.every_element(
                name, node, position, size, result, parameters, inner
            )
        if result == "void":
            return self.stores(name, node, position, size, parameters, inner)
        return self.written(
            name,
            node,
            position,
            result,
            parameters,
            inner,
            [],
            self.chosen(size, result),
        )

    def chosen(self, size, result):
        body = "if (candidate == element) { return cgl_element(0); }"
        return f"{_LOOP.format(size=size, body=body)}\nreturn {result}(0);"

    def written(
        self, name, node, position, result, parameters, inner, before, text, call=None
    ):
        """The function with the statement for Vulkan first and the loop after it."""
        native = clone(node)
        native.arguments = native.args = [clone(argument) for argument in inner]
        # The source's own mark: a fetch with GLSL's keeps the texture apart from its samplers.
        mark = clone(node.arguments[position].index_expr.function)
        marked = A.FunctionCallNode(mark, [A.IdentifierNode("element")])
        native.arguments[position] = A.ArrayAccessNode(clone(inner[position]), marked)
        first = "cgl_element(1);" if result == "void" else "return cgl_element(1);"
        first = f"if (element == {NATIVE_INDEX}) {{ {first} }}"
        lines = "\n".join([first, *before, text])
        return self.function(
            f"{result} {name}({', '.join(parameters)}) {{\n{lines}\n}}",
            [call or self.candidate_call(node, position, inner), native],
        )

    def candidate_call(self, node, position, inner):
        return self.element_call(node, position, inner, A.IdentifierNode("candidate"))

    def stores(self, name, node, position, size, parameters, inner):
        body = "if (candidate == element) { cgl_element(0); }"
        loop = _LOOP.format(size=size, body=body)
        return self.written(name, node, position, "void", parameters, inner, [], loop)

    def every_element(self, name, node, position, size, result, parameters, inner):
        body = f"{result} read = cgl_element(0);\nif (candidate == element) {{ value = read; }}"
        text = f"{_LOOP.format(size=size, body=body)}\nreturn value;"
        return self.written(
            name,
            node,
            position,
            result,
            parameters,
            inner,
            [f"{result} value = {result}(0);"],
            text,
        )

    def with_gradients(
        self, name, node, position, size, result, parameters, inner, before, call
    ):
        return self.written(
            name,
            node,
            position,
            result,
            parameters,
            inner,
            before,
            self.chosen(size, result),
            self.candidate_call(*call),
        )


def _marked_arrays(program):
    return {
        node.array_expr.name
        for node in program.walk()
        if isinstance(node, A.ArrayAccessNode)
        and isinstance(node.array_expr, A.IdentifierNode)
        and _is_marked(node.index_expr)
    }


def select_nonuniform_elements(program, target) -> None:
    """Move each call that reads an element with a marked index to a function, for OpenGL and OpenGL ES."""
    if str(target or "").lower() not in _TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return
    if not isinstance(getattr(program, "functions", None), list):
        return
    marked = _marked_arrays(program)
    if not marked:
        return
    declare_entry_parameters(program, _marked_parameters)
    # The loop hides the range of the index from the generator, which would size the array by it.
    unsized, sizes, _unbounded = texture_array_sizes(program, target, marked)
    for name in marked & sizes.keys():
        unsized[name].size = sizes[name]
        unsized[name].annotations[INFERRED_TEXTURE_LENGTH] = True
    calls = _Calls(program)
    calls.run_program()
    program.functions[0:0] = reversed(list(calls.added.values()))
