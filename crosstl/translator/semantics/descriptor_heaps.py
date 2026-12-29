"""The descriptor heaps of Shader Model 6.6, written as unsized arrays where a target has no heap.

.. code-block:: hlsl

    Texture2D<float4> albedo = ResourceDescriptorHeap[material.albedo];
    SamplerState linear = SamplerDescriptorHeap[0];

A heap holds a descriptor of any type at every index, and the type an element is used with is that of the variable,
parameter, result or cast it goes to (https://microsoft.github.io/DirectX-Specs/d3d/HLSL_ShaderModel6_6.html). HLSL,
Slang and CrossGL keep the heaps. For every other target :func:`lower_descriptor_heaps` declares one unsized array for
each type a heap is used with, as DXC does for SPIR-V::

    @descriptor_heap(resource) texture2D ResourceDescriptorHeap_texture2D[];

The arrays of a heap share one descriptor binding, since they are views of one table: index ``i`` is the same
descriptor in all of them, and Vulkan hosts create the binding with ``VK_DESCRIPTOR_TYPE_MUTABLE_EXT`` where the
descriptors differ in type. For a program that comes from Slang the bindings are slangc's: 2 for resources, 1 for
textures with their sampler and 0 for samplers, in the first descriptor set the program leaves free. A target without unsized resource arrays refuses them as it does those of a program.

A cast of an element, ``(Texture2D<float4>)ResourceDescriptorHeap[i]``, has no counterpart in CrossGL's types. HLSL and
Slang get a function that returns the element with that type.
"""

from __future__ import annotations

import re

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .hub_types import call_name, iter_functions
from .resource_locals import index_resource_locals
from .rewrite import call, child_slots, get_child, set_child
from .scoped_walk import ScopedWalker, parameter_type

__all__ = [
    "DESCRIPTOR_HEAPS",
    "HEAP_ATTRIBUTE",
    "DescriptorHeapTypeError",
    "lower_descriptor_heaps",
]

DESCRIPTOR_HEAPS = {
    "ResourceDescriptorHeap": "resource",
    "SamplerDescriptorHeap": "sampler",
}
HEAP_ATTRIBUTE = "descriptor_heap"

_NATIVE = frozenset({"directx", "hlsl", "slang"})
_TEXT = frozenset({"cgl", "crossgl", ""})
_NON_UNIFORM = frozenset({"NonUniformResourceIndex", "nonuniformEXT"})
_COMBINED = re.compile(r"[iu]?sampler(?:[123]D|Cube)\w*", re.IGNORECASE)
_IMAGE = re.compile(r"[iu]?image\w+", re.IGNORECASE)


class DescriptorHeapTypeError(TranslationDiagnostic):
    """An element of a descriptor heap is used where nothing says which resource it is."""

    def __init__(self, target, heap, *, source_location=None):
        self.source_location = source_location
        self.missing_capabilities = (f"{target}.untyped-descriptor-heap",)
        super().__init__(
            f"an element of {heap} is used where nothing names its type: assign it to a variable of the resource's "
            "type first",
            target=target,
            code=f"{CODE_PREFIX}descriptor-heap-type-unknown",
        )


def _heap_of(node):
    """The heap ``node`` is an element of, or ``None``."""
    if not isinstance(node, A.ArrayAccessNode):
        return None
    name = getattr(node.array_expr, "name", None)
    return name if name in DESCRIPTOR_HEAPS else None


def _named_type(text):
    """The type node of ``StructuredBuffer<Item>``, which a cast keeps as one name."""
    base, opened, rest = text.partition("<")
    if not opened:
        return A.NamedType(text.strip())
    arguments, depth, start = [], 0, 0
    inner = rest[: rest.rindex(">")]
    for index, character in enumerate(inner):
        depth += (character == "<") - (character == ">")
        if character == "," and depth == 0:
            arguments.append(inner[start:index])
            start = index + 1
    arguments.append(inner[start:])
    return A.NamedType(base.strip(), [_named_type(item) for item in arguments])


def _spelling(type_node):
    name = str(getattr(type_node, "name", type_node))
    arguments = getattr(type_node, "generic_args", None) or []
    if arguments:
        name += "<" + ", ".join(_spelling(argument) for argument in arguments) + ">"
    return name


class _Heaps(ScopedWalker):
    def __init__(self, program, target, source=None):
        super().__init__(program)
        self.source = str(source or "").lower()
        self.target = target
        self.arrays = {}
        self.taken = {variable.name for variable in program.global_variables}
        self.functions = {}
        for function in iter_functions(program):
            self.functions.setdefault(function.name, []).append(function)

    def run(self, function, stage):
        self.function = function
        super().run(function, stage)

    def element(self, access, type_node):
        """``access`` as an element of the array that holds the heap's descriptors of ``type_node``."""
        heap = _heap_of(access)
        spelling = _spelling(type_node)
        name = self.arrays.get((heap, spelling))
        if name is None:
            words = re.sub(r"\W+", "_", spelling).strip("_")
            name = f"{heap}_{words}"
            while name in self.taken:
                name += "_"
            self.taken.add(name)
            self.arrays[heap, spelling] = name
            self.scope.declare(name, A.ArrayType(type_node))
            self.program.global_variables.append(self.array(name, heap, type_node))
        return A.ArrayAccessNode(A.IdentifierNode(name), access.index_expr)

    def array(self, name, heap, type_node):
        type_name = str(getattr(type_node, "name", ""))
        kind = DESCRIPTOR_HEAPS[heap]
        if _COMBINED.fullmatch(type_name):
            kind = "combined"
        arguments = [A.IdentifierNode(kind)]
        if self.source == "slang":
            arguments.append(A.IdentifierNode("slang"))
        attributes = [A.AttributeNode(HEAP_ATTRIBUTE, arguments)]
        if type_name.endswith("StructuredBuffer"):
            attributes.append(
                A.AttributeNode("buffer_layout", [A.IdentifierNode("hlsl_structured")])
            )
        elif _IMAGE.fullmatch(type_name):
            attributes.append(A.AttributeNode("format", [A.IdentifierNode("unknown")]))
        return A.VariableNode(name, A.ArrayType(type_node), attributes=attributes)

    def visit_declaration(self, node):
        value = node.initial_value
        if _heap_of(value):
            node.initial_value = self.element(value, node.var_type)
        else:
            node.initial_value = self.cast(value) or value

    def visit(self, node):
        for slot in list(child_slots(node)):
            child = get_child(node, *slot)
            made = self.cast(child)
            if made is None and _heap_of(child):
                type_node = self.expected_type(node, *slot)
                made = None if type_node is None else self.element(child, type_node)
            if made is not None:
                set_child(node, *slot, made)

    def expected_type(self, node, field, key):
        """The type of the resource that ``node`` takes in a slot, or ``None`` where it says none."""
        if isinstance(node, A.AssignmentNode):
            return self.scope.lookup(getattr(node.target, "name", None))
        if isinstance(node, A.ReturnNode):
            return self.function.return_type
        if isinstance(node, A.FunctionCallNode) and field == "arguments":
            types = {
                _spelling(declared): declared
                for function in self.functions.get(call_name(node), ())
                if len(function.parameters) > key
                for declared in [parameter_type(function.parameters[key])]
            }
            if len(types) == 1:
                return next(iter(types.values()))
        return None

    def cast(self, node):
        """The element that a cast such as ``(Texture2D<float4>)ResourceDescriptorHeap[i]`` names the type of."""
        arguments = getattr(node, "arguments", None) or []
        if len(arguments) != 1 or not _heap_of(arguments[0]):
            return None
        if isinstance(node, A.ConstructorNode):
            return self.element(arguments[0], node.constructor_type)
        name = call_name(node)
        if not name or name in self.functions:
            return None
        return self.element(arguments[0], _named_type(name))


class _Casts(_Heaps):
    """The casts of a program for a target that has the heaps itself."""

    def element(self, access, type_node):
        heap = _heap_of(access)
        index = access.index_expr
        non_uniform = call_name(index) in _NON_UNIFORM
        key = heap, _spelling(type_node), non_uniform
        name = self.arrays.get(key)
        if name is None:
            words = re.sub(r"\W+", "_", key[1]).strip("_")
            name = f"{heap}_{'NonUniform_' if non_uniform else ''}{words}"
            while name in self.taken or name in self.functions:
                name += "_"
            self.taken.add(name)
            self.arrays[key] = name
            self.program.functions.insert(0, self.getter(name, access, type_node))
        return call(name, [index.arguments[0] if non_uniform else index])

    def getter(self, name, access, type_node):
        index = A.IdentifierNode("index")
        if call_name(access.index_expr) in _NON_UNIFORM:
            index = call("NonUniformResourceIndex", [index])
        element = A.ArrayAccessNode(A.IdentifierNode(_heap_of(access)), index)
        parameter = A.ParameterNode("index", A.PrimitiveType("uint"))
        body = A.BlockNode([A.ReturnNode(element)])
        return A.FunctionNode(name, type_node, [parameter], body)

    def visit_declaration(self, node):
        made = self.cast(node.initial_value)
        if made is not None:
            node.initial_value = made

    def expected_type(self, node, field, key):
        # slangc converts an element of a heap only where a variable is declared with it and where it is returned.
        if self.target.lower() == "slang" and not isinstance(node, A.ReturnNode):
            return super().expected_type(node, field, key)
        return None


def _heap_elements(node):
    """Every access to an element of a heap below ``node``."""
    found = []
    for slot in child_slots(node):
        child = get_child(node, *slot)
        if isinstance(child, A.ASTNode):
            if _heap_of(child):
                found.append(child)
            found.extend(_heap_elements(child))
    return found


def lower_descriptor_heaps(program, target, source=None, *, may_use_heaps=True) -> None:
    """Declare the arrays that ``program`` reads its descriptor heaps through, and index those."""
    target_name = str(target or "").lower()
    if target_name in _TEXT or not isinstance(program, A.ShaderNode):
        return
    # Local resource arrays still need indexing on non-native targets even
    # when no descriptor heap was named.
    used = (
        may_use_heaps
        and not any(
            variable.name in DESCRIPTOR_HEAPS for variable in program.global_variables
        )
        and _heap_elements(program)
    )
    if target_name in _NATIVE:
        if used:
            _Casts(program, target).run_program()
        return
    arrays = ()
    if used:
        heaps = _Heaps(program, target, source)
        heaps.run_program()
        for access in _heap_elements(program):
            raise DescriptorHeapTypeError(
                target,
                _heap_of(access),
                source_location=getattr(access, "source_location", None),
            )
        arrays = heaps.arrays.values()
    index_resource_locals(program, target, frozenset(arrays))
