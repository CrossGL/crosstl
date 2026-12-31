"""Arrays of textures and storage images for WebGPU, which binds every texture on its own.

A WGSL array holds plain values only, so ``Texture2D t[4]`` is four variables with a binding each. The WGSL generator
declares those variables for sampled textures and reads an element with a constant index.
:func:`lower_resource_arrays` does the rest:

* an array of storage images or multisampled textures becomes one variable per element, ``image2D slots[2]`` becoming
  ``slots_0`` and ``slots_1``. The first keeps the binding of the array, and the generator gives the others the next
  free ones;
* an array of buffers becomes one variable per element as well, after :mod:`glsl_es_block_arrays` has written the
  elements chosen at run time;
* a call that takes an element chosen at run time, ``textureLod(t[k], s, uv, 0)``, calls a function that chooses the
  element:

.. code-block:: wgsl

    fn cgl_select_t(element: i32, a2: vec2<f32>) -> vec4<f32> {
        if (element == 1) { return textureSampleLevel(t_1, s, a2, 0.0); }
        return textureSampleLevel(t_0, s, a2, 0.0);
    }

An index past the end reads element 0 and stores nothing; the source languages leave both undefined.

``textureSample`` needs uniform control flow, which a branch on the element is not. An implicit sample therefore
becomes one with gradients that are computed before the branch. Projected samples and shadow comparisons have no such
form in WGSL, nor has a depth texture, so they are computed for every element and one result is chosen.
"""

from __future__ import annotations

import collections

from .. import ast as A
from ..diagnostics import TranslationDiagnostic
from ..wide_image_types import STORAGE_IMAGE_PREFIXES
from .constant_buffers import constant_buffer_element
from .glsl_es_block_arrays import write_block_array_elements
from .helpers import HELPER_MARK
from .hub_types import call_name, iter_functions
from .implicit_lod import IMPLICIT_FORM_NAMES
from .rewrite import child_slot_list, clone, get_child, replace_identifier, set_child
from .scoped_walk import ScopedWalker, parameter_type, program_stages
from .webgl_sampler_arrays import (
    ElementCalls,
    array_size,
    is_resource_type,
    parsed_function,
)

__all__ = [
    "ARRAY_BASE",
    "ArrayElementCalls",
    "ResourceArrayIndexError",
    "declare_entry_parameters",
    "lower_buffer_arrays",
    "lower_resource_arrays",
]

# The annotation of an expanded element that names the array's declaration.
ARRAY_BASE = "resource_array_base"
_BINDINGS = frozenset(
    {"texture", "sampler", "binding", "register", "vk_binding", "group", "set", "space"}
)
_INDEX_MARKS = frozenset({"NonUniformResourceIndex", "nonuniformEXT"})
_SAMPLERS = frozenset(
    {"sampler", "samplerstate", "samplercomparisonstate", "comparison_sampler"}
)
_BUFFERS = frozenset(
    "StructuredBuffer RWStructuredBuffer ByteAddressBuffer RWByteAddressBuffer".split()
)
_GRADIENT_FORMS = {"texture": "textureGrad", "textureOffset": "textureGradOffset"}


class ResourceArrayIndexError(TranslationDiagnostic):
    """An element of a texture array is chosen at run time in a call that no function can stand for."""


def _children(node):
    return [
        (field, key, get_child(node, field, key))
        for field, key in child_slot_list(node)
    ]


def _needs_variables(node):
    """Whether the generator can't declare an array of ``node`` itself: a storage image, multisampled texture, sampler."""
    name = str(getattr(node, "name", "") or "").lower()
    return (
        name.startswith(STORAGE_IMAGE_PREFIXES)
        or name.endswith("2dms")
        or name in _SAMPLERS
    )


def _is_buffer(variable):
    """Whether ``variable`` is an array of constant buffers, storage buffers or buffer blocks."""
    held = variable.var_type.element_type
    return (
        constant_buffer_element(held) is not None
        or str(getattr(held, "name", "") or "") in _BUFFERS
        or any(
            str(attribute.name).lower() == "glsl_buffer_block"
            for attribute in variable.attributes or []
        )
    )


def _identifiers(program, names):
    """How often each of ``names`` is used in the functions of ``program``."""
    counts = dict.fromkeys(names, 0)
    for function in iter_functions(program):
        for node in function.walk():
            if isinstance(node, A.IdentifierNode) and node.name in counts:
                counts[node.name] += 1
    return counts


def _compared_arrays(program):
    """The texture arrays that a shadow comparison reads: WGSL samples such depth textures without gradients."""
    return {
        argument.array_expr.name
        for function in iter_functions(program)
        for node in function.walk()
        if isinstance(node, A.FunctionCallNode)
        and str(call_name(node)).startswith("textureCompare")
        for argument in (node.arguments or [])[:1]
        if isinstance(argument, A.ArrayAccessNode)
        and isinstance(argument.array_expr, A.IdentifierNode)
    }


class _Marks(ScopedWalker):
    """Drops the marks of non-uniform indices, which WGSL has none of."""

    def visit(self, node):
        for field, key, child in _children(node):
            if (
                isinstance(child, A.FunctionCallNode)
                and call_name(child) in _INDEX_MARKS
                and len(child.arguments or []) == 1
            ):
                set_child(node, field, key, child.arguments[0])


class ArrayElementCalls(ElementCalls):
    """The calls that read an element chosen at run time, each moved to a function."""

    mark = "wgsl_resource_arrays"

    def __init__(self, program):
        super().__init__(program)
        self.compared = _compared_arrays(program)

    def keep_single_call(self, value):
        """WGSL's generator writes no such call in place."""

    def is_resource(self, node):
        return is_resource_type(node) or _needs_variables(node)

    def is_constant_index(self, expr):
        return _literal_index(expr) is not None or super().is_constant_index(expr)

    def dynamic_argument(self, node):
        if isinstance(node, A.FunctionCallNode) and call_name(node) in self.taken:
            # The generator chooses the function's copy for a texture array element.
            return None
        return super().dynamic_argument(node)

    def spelled_result(self, node):
        return "void" if call_name(node) == "imageStore" else self.spelled(node)

    def refuse(self, node):
        raise ResourceArrayIndexError(
            f"WGSL has no arrays of textures, and the call to {call_name(node)} with an element chosen at run time "
            "has operands that no function can take",
            target="wgsl",
        )

    def selection(self, name, node, position, size, result, parameters, inner):
        called = call_name(node)
        if called == "imageStore":
            return self.stores(name, node, position, size, parameters, inner)
        if called in _GRADIENT_FORMS and inner[position].name not in self.compared:
            return self.gradients(name, node, position, size, result, parameters, inner)
        if called in IMPLICIT_FORM_NAMES:
            return self.every_element(
                name, node, position, size, result, parameters, inner
            )
        return super().selection(name, node, position, size, result, parameters, inner)

    def element_call(self, node, position, inner, element):
        """The call ``node`` with element ``element`` of the array, a number or an expression."""
        if isinstance(element, int):
            element = A.LiteralNode(element, A.PrimitiveType("int"))
        called = clone(node)
        called.arguments = called.args = [clone(argument) for argument in inner]
        called.arguments[position] = A.ArrayAccessNode(clone(inner[position]), element)
        return called

    def function(self, source, calls):
        """The function ``source``, whose calls ``cgl_element(N)`` stand for ``calls[N]``."""
        function = clone(parsed_function(source))
        function.annotations[HELPER_MARK] = self.mark
        for parent in list(function.body.walk()):
            for field, key, child in _children(parent):
                if (
                    isinstance(child, A.FunctionCallNode)
                    and call_name(child) == "cgl_element"
                ):
                    set_child(parent, field, key, calls[child.arguments[0].value])
        return function

    def stores(self, name, node, position, size, parameters, inner):
        lines = "\n".join(
            f"if (element == {element}) {{ cgl_element({element}); }}"
            for element in range(size)
        )
        source = f"void {name}({', '.join(parameters)}) {{\n{lines}\n}}"
        return self.function(
            source,
            [self.element_call(node, position, inner, item) for item in range(size)],
        )

    def every_element(self, name, node, position, size, result, parameters, inner):
        """Computes the call for every element before it chooses one."""
        values = "\n".join(
            f"{result} value{element} = cgl_element({element});"
            for element in range(size)
        )
        cases = "\n".join(
            f"if (element == {element}) {{ return value{element}; }}"
            for element in range(1, size)
        )
        source = f"{result} {name}({', '.join(parameters)}) {{\n{values}\n{cases}\nreturn value0;\n}}"
        return self.function(
            source,
            [self.element_call(node, position, inner, item) for item in range(size)],
        )

    def gradients(self, name, node, position, size, result, parameters, inner):
        """Computes the gradients of the coordinate, then samples one element with them."""
        array_type = self.scope.node_type(node.arguments[position].array_expr)
        separate = len(inner) > 1 and _is_sampler(
            self.scope.node_type(_root(node.arguments[1]))
        )
        place = 2 if separate else 1
        coordinate = node.arguments[place]
        lanes = getattr(self.scope.infer(coordinate), "lanes", None)
        offsets = 1 if call_name(node) == "textureOffset" else 0
        rest = inner[place + 1 :]
        if lanes is None or len(rest) not in (offsets, offsets + 1):
            self.refuse(node)
            return self.every_element(
                name, node, position, size, result, parameters, inner
            )
        if "array" in str(array_type.element_type.name).lower():
            lanes -= 1
        kind = "float" if lanes == 1 else f"vec{lanes}"
        used = f"a{place}"
        if not any(parameter.endswith(f" {used}") for parameter in parameters):
            # A coordinate built of literals alone is no parameter.
            return self.every_element(
                name, node, position, size, result, parameters, inner
            )
        part = used if lanes == self.scope.infer(coordinate).lanes else ""
        part = part or f"{used}.{'xyz'[:lanes]}"
        scale = ""
        if len(rest) > offsets:
            bias = rest[-1]
            spelled = getattr(bias, "name", None) or str(getattr(bias, "value", ""))
            scale = f" * exp2(float({spelled}))"
        before = [
            f"{kind} across = dFdx({part}){scale};",
            f"{kind} down = dFdy({part}){scale};",
        ]
        operands = [
            *inner[: place + 1],
            A.IdentifierNode("across"),
            A.IdentifierNode("down"),
            *rest[:offsets],
        ]
        sampled = clone(node)
        sampled.function = sampled.name = A.IdentifierNode(
            _GRADIENT_FORMS[call_name(node)]
        )
        return self.with_gradients(
            name,
            node,
            position,
            size,
            result,
            parameters,
            inner,
            before,
            (sampled, position, operands),
        )

    def with_gradients(
        self, name, node, position, size, result, parameters, inner, before, call
    ):
        """The function that declares the gradients, ``before``, and makes ``call`` with one element."""
        cases = "\n".join(
            f"if (element == {element}) {{ return cgl_element({element}); }}"
            for element in range(1, size)
        )
        lines = "\n".join([*before, cases, "return cgl_element(0);"])
        return self.function(
            f"{result} {name}({', '.join(parameters)}) {{\n{lines}\n}}",
            [self.element_call(*call, item) for item in range(size)],
        )


def _root(node):
    return node.array_expr if isinstance(node, A.ArrayAccessNode) else node


def _is_sampler(node):
    while isinstance(node, A.ArrayType):
        node = node.element_type
    return str(getattr(node, "name", "") or "").lower() in _SAMPLERS


def _literal_index(expr):
    value = getattr(expr, "value", None) if isinstance(expr, A.LiteralNode) else None
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _is_resource(node):
    if isinstance(node, A.ArrayType):
        return bool(array_size(node)) and _is_resource(node.element_type)
    return is_resource_type(node) or _needs_variables(node)


def _textures_beside_arrays(entry):
    """The textures and samplers of an entry point that takes an array of them, as Metal's do.

    A function that chooses an element has to name them.
    """
    resources = [
        parameter
        for parameter in entry.parameters or []
        if _is_resource(parameter_type(parameter))
    ]
    if any(isinstance(parameter_type(item), A.ArrayType) for item in resources):
        return resources
    return []


def declare_entry_parameters(program, chosen):
    """Declare the parameters that ``chosen`` lists for an entry point at program scope."""
    declared = collections.Counter(
        node.name
        for node in program.walk()
        if isinstance(node, (A.VariableNode, A.ParameterNode, A.FunctionNode))
        or type(node) in (A.StructNode, A.ConstantNode)
    )
    for stage in program_stages(program):
        entry = getattr(stage, "entry_point", None)
        if not isinstance(entry, A.FunctionNode):
            continue
        resources = chosen(entry)
        for parameter in resources:
            name = parameter.name
            if declared[name] > 1:
                name = f"{entry.name}_{name}"
                while declared[name]:
                    name += "_"
                declared[name] += 1
                replace_identifier(entry.body, parameter.name, A.IdentifierNode(name))
            variable = A.VariableNode(
                name,
                parameter_type(parameter),
                attributes=list(parameter.attributes or []),
                qualifiers=list(parameter.qualifiers or []),
                resource_qualifiers=list(parameter.resource_qualifiers or []),
            )
            variable.source_location = parameter.source_location
            program.global_variables.append(variable)
        if resources:
            entry.parameters = [
                parameter
                for parameter in entry.parameters
                if not any(parameter is moved for moved in resources)
            ]


class _Elements(ScopedWalker):
    """Finds the constant element accesses of arrays that become one variable per element."""

    def __init__(self, program, arrays):
        super().__init__(program)
        self.arrays = arrays
        self.uses = []

    def visit(self, node):
        for field, key, child in _children(node):
            if not isinstance(child, A.ArrayAccessNode) or not isinstance(
                child.array_expr, A.IdentifierNode
            ):
                continue
            name, index = child.array_expr.name, _literal_index(child.index_expr)
            if index is not None and 0 <= index < self.arrays.get(name, 0):
                self.uses.append((node, field, key, name, index))


def _declare_elements(program, expanded_type):
    """Declare a variable per element of each array ``expanded_type`` accepts that constants alone index."""
    variables = program.global_variables
    arrays = {
        variable.name: array_size(variable.var_type)
        for variable in variables
        if isinstance(getattr(variable, "var_type", None), A.ArrayType)
        and (_needs_variables(variable.var_type.element_type) or _is_buffer(variable))
        and array_size(variable.var_type)
    }
    if not arrays:
        return
    elements = _Elements(program, arrays)
    elements.run_program()
    counts = _identifiers(program, arrays)
    found = dict.fromkeys(arrays, 0)
    for *_place, name, _index in elements.uses:
        found[name] += 1
    # The generator refuses an array that is used in another way.
    arrays = {
        name: size for name, size in arrays.items() if counts[name] == found[name]
    }
    expanded = []
    for variable in variables:
        size = arrays.get(getattr(variable, "name", None))
        if size is None:
            expanded.append(variable)
            continue
        for index in range(size):
            element = clone(variable)
            element.name = f"{variable.name}_{index}"
            element.var_type = clone(variable.var_type.element_type)
            if index:
                element.attributes = [
                    attribute
                    for attribute in element.attributes or []
                    if attribute.name not in _BINDINGS
                ]
                element.annotations[ARRAY_BASE] = variable
            expanded.append(element)
    variables[:] = expanded
    for node, field, key, name, index in elements.uses:
        if name in arrays:
            set_child(node, field, key, A.IdentifierNode(f"{name}_{index}"))


def lower_buffer_arrays(program, target) -> None:
    """Declare a variable per element of each array of buffers of ``program`` for WGSL.

    It runs before the passes that lay out buffers, which then see single buffers alone.
    """
    if str(target or "").lower() != "wgsl" or not isinstance(program, A.ShaderNode):
        return
    if not isinstance(getattr(program, "functions", None), list) or not any(
        isinstance(getattr(variable, "var_type", None), A.ArrayType)
        and array_size(variable.var_type)
        and _is_buffer(variable)
        for variable in program.global_variables or []
    ):
        return
    write_block_array_elements(program, target)
    _declare_elements(program, _is_buffer)


def lower_resource_arrays(program, target) -> None:
    """Write the arrays of textures, images and samplers of ``program`` for WGSL."""
    if str(target or "").lower() != "wgsl" or not isinstance(program, A.ShaderNode):
        return
    if not isinstance(getattr(program, "functions", None), list):
        return
    declare_entry_parameters(program, _textures_beside_arrays)
    if not any(
        isinstance(getattr(variable, "var_type", None), A.ArrayType)
        for variable in program.global_variables or []
    ):
        return
    _Marks(program).run_program()
    calls = ArrayElementCalls(program)
    calls.run_program()
    done = 0
    while len(calls.added) > done:
        # A function that takes an element of a second array, a sampler's, needs one more.
        added = list(calls.added.values())[done:]
        done = len(calls.added)
        for function in added:
            calls.run(function, None)
    program.functions[0:0] = reversed(list(calls.added.values()))
    _declare_elements(
        program, lambda variable: _needs_variables(variable.var_type.element_type)
    )
