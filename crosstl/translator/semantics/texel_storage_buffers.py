"""Texel buffers of WGSL output, as storage buffers.

A texel buffer is a buffer whose elements the hardware converts from a texel format: ``Buffer<T>`` and ``RWBuffer<T>``
in HLSL, ``samplerBuffer`` and ``imageBuffer`` in GLSL, ``texture_buffer`` in Metal. WebGPU has none.
:func:`write_texel_buffers_as_storage` makes each one a storage buffer:

* the elements of an image buffer in ``r32``, ``rg32`` and ``rgba32`` formats are the scalars and vectors that the host
  has in memory already;
* a buffer with atomic operations has elements of one 32-bit integer, since no other format has them (``image_atomic_formats.py``);
* every other element is a vector of four 32-bit components, because the format is known to the host alone, or packs
  components that WGSL cannot address. The host writes the converted texels, with 0, 0 and 1 for the green, blue and
  alpha components that the format lacks. Reflection reports the element type.

A parameter takes the elements of its arguments, and a function called with two kinds of them is refused.
"""

from __future__ import annotations

import re

from .. import ast as A
from ..refusals import WGSLRefusal
from .hub_types import call_name, iter_functions, resource_declarations
from .image_atomic_formats import named_resource_type
from .rewrite import call, child_slot_list, clone, get_child, is_pure, set_child
from .scoped_walk import ScopedWalker, parameter_type

__all__ = ["write_texel_buffers_as_storage"]

_BUFFER = re.compile(r"(?P<kind>[iu]?)(?P<use>sampler|texture|image)Buffer")
_EXACT = re.compile(r"(?P<lanes>r|rg|rgba)32(?:f|i|ui)")
_NORMALIZED = re.compile(r"[rgba]+(?:8|16|10_a2)(?P<signed>_snorm)?")
_NORMALIZED_TEXELS = {"snorm": -1.0, "unorm": 0.0}
_LANES = {"r": 1, "rg": 2, "rgba": 4}
_SCALARS = {"": "float", "i": "int", "u": "uint"}
_SIZES = frozenset({"imageSize", "textureSize"})
_LOADS = frozenset({"imageLoad", "texelFetch"})
_ATOMIC = "imageAtomic"
_IMAGE_ATTRIBUTES = frozenset(
    {"coherent", "format", "readonly", "readwrite", "restrict", "texel", "writeonly"}
)


def write_texel_buffers_as_storage(program, target) -> None:
    """Declare the texel buffers of ``program`` as storage buffers, and index them, for WGSL."""
    if target != "wgsl" or not isinstance(program, A.ShaderNode):
        return
    declarations = [
        (declaration, named)
        for declaration in resource_declarations(program)
        for named in (named_resource_type(parameter_type(declaration), _BUFFER),)
        if named is not None
    ]
    if not declarations:
        return
    elements = _Elements(program, declarations)
    elements.run_program()
    elements.settle()
    _Accesses(program, elements).run_program()
    for declaration, named in declarations:
        _declare(declaration, named, elements.lanes_of(named))


def _formats(declaration):
    """The names of the attributes of ``declaration`` and of the values of its ``@format`` and ``@texel``."""
    for attribute in getattr(declaration, "attributes", None) or []:
        yield str(attribute.name)
        if attribute.name in ("format", "texel"):
            for argument in attribute.arguments or []:
                yield str(getattr(argument, "name", None) or argument)


class _Elements(ScopedWalker):
    """How many components the elements of each texel buffer have, by the type node that declares it."""

    def __init__(self, program, declarations):
        super().__init__(program)
        self.names = {id(named): declared.name for declared, named in declarations}
        self.lanes = {}
        self.ranges = {}
        self.passed = []
        self.parameters = {}
        for declaration, named in declarations:
            for name in _formats(declaration):
                exact = _EXACT.fullmatch(name)
                if exact is not None:
                    self.lanes[id(named)] = _LANES[exact["lanes"]]
                if name in _NORMALIZED_TEXELS:
                    self.ranges[id(named)] = _NORMALIZED_TEXELS[name]
                normalized = _NORMALIZED.fullmatch(name)
                if normalized is not None:
                    self.ranges[id(named)] = -1.0 if normalized["signed"] else 0.0
        for function in iter_functions(program):
            for position, parameter in enumerate(function.parameters or []):
                named = named_resource_type(parameter_type(parameter), _BUFFER)
                if named is not None:
                    key = (function.name, len(function.parameters), position)
                    self.parameters.setdefault(key, []).append(id(named))

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode):
            return
        name, arguments = call_name(node), node.arguments
        for position, argument in enumerate(arguments):
            named = named_resource_type(self.scope.node_type(argument), _BUFFER)
            if named is None:
                continue
            for parameter in self.parameters.get((name, len(arguments), position), ()):
                self.passed.append((id(named), parameter))

    def settle(self):
        """Give every parameter the elements of its arguments."""
        given = {}
        roots = set(self.names) - {parameter for _, parameter in self.passed}
        reached = {
            root: (self.lanes.get(root, 4), self.ranges.get(root)) for root in roots
        }
        changed = True
        while changed:
            changed = False
            for argument, parameter in self.passed:
                if argument not in reached:
                    continue
                element = reached[argument]
                if given.setdefault(parameter, element) != element:
                    raise WGSLRefusal(
                        f"WGSL target cannot pass texel buffers of different formats to the parameter "
                        f"'{self.names[parameter]}': they become storage buffers with elements of different types"
                    )
                if parameter not in reached:
                    reached[parameter] = element
                    changed = True
        for buffer, (lanes, lowest) in reached.items():
            self.lanes[buffer] = lanes
            self.ranges[buffer] = lowest

    def lanes_of(self, named):
        return self.lanes.get(id(named), 4)

    def lowest_of(self, named):
        """The least value of a normalized format, whose greatest is 1, or ``None``."""
        return self.ranges.get(id(named))


class _Accesses(ScopedWalker):
    """Rewrites the calls that read, write and measure a texel buffer, while its declaration is in scope."""

    def __init__(self, program, elements):
        super().__init__(program)
        self.elements = elements
        # The scalar elements that calls made here widen to four components, by the call.
        self.scalars = {}

    def visit(self, node):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            made = None
            if isinstance(child, A.MemberAccessNode) and child.member in ("x", "r"):
                # The only component of a scalar element needs no vector.
                widened, element = self.scalars.get(id(child.object_expr), (None, None))
                made = element if widened is child.object_expr else None
            elif isinstance(child, A.FunctionCallNode):
                made = self.lowered(child)
            if made is not None:
                set_child(node, field, key, made)

    def visit_declaration(self, node):
        self.visit(node)

    def lowered(self, node):
        name, arguments = call_name(node), node.arguments
        if not name or not arguments or name in self.scope.functions:
            return None
        named = named_resource_type(self.scope.node_type(arguments[0]), _BUFFER)
        if named is None:
            return None
        kind = _BUFFER.fullmatch(named.name)["kind"]
        lanes, buffer = self.elements.lanes_of(named), arguments[0]
        if name in _SIZES:
            length = A.FunctionCallNode(A.MemberAccessNode(buffer, "length"), [])
            return call("int", [length])
        if name in _LOADS:
            element = A.ArrayAccessNode(buffer, arguments[1])
            if lanes == 4:
                return element
            scalar = A.PrimitiveType(_SCALARS[kind])
            fill = [A.LiteralNode(value, scalar) for value in (0, 0, 1)[lanes - 1 :]]
            widened = call(f"{kind}vec4", [element, *fill])
            if lanes == 1:
                self.scalars[id(widened)] = widened, element
            return widened
        if name == "imageStore":
            value = self.stored(arguments[2], kind, lanes, named)
            return A.AssignmentNode(A.ArrayAccessNode(buffer, arguments[1]), value, "=")
        if name.startswith(_ATOMIC):
            element = A.ArrayAccessNode(buffer, arguments[1])
            return call("atomic" + name[len(_ATOMIC) :], [element, *arguments[2:]])
        raise WGSLRefusal(
            f"WGSL target cannot lower {name}() on the texel buffer '{getattr(buffer, 'name', 'buffer')}', which "
            "becomes a storage buffer"
        )

    def stored(self, value, kind, lanes, named):
        """The components of the texel ``value`` that an element holds."""
        if lanes == 4:
            lowest = self.elements.lowest_of(named)
            if lowest is None or kind:
                return value
            # A normalized format holds no value outside its range.
            bounds = [
                A.LiteralNode(bound, A.PrimitiveType("float"))
                for bound in (lowest, 1.0)
            ]
            return call("clamp", [value, *(call("vec4", [bound]) for bound in bounds)])
        if (
            lanes == 1
            and isinstance(value, A.FunctionCallNode)
            and call_name(value) == f"{kind}vec4"
            and len(value.arguments) == 4
            and all(is_pure(argument) for argument in value.arguments[1:])
        ):
            return call(_SCALARS[kind], [value.arguments[0]])
        return A.MemberAccessNode(value, "xy" if lanes == 2 else "x")


def _declare(declaration, named, lanes):
    """Make ``declaration`` a storage buffer with elements of ``lanes`` components."""
    found = _BUFFER.fullmatch(named.name)
    element = A.PrimitiveType(_SCALARS[found["kind"]])
    if lanes > 1:
        element = A.VectorType(element, lanes)
    named.name = "RWStructuredBuffer" if found["use"] == "image" else "StructuredBuffer"
    named.generic_args = [clone(element)]
    kept = [
        attribute
        for attribute in getattr(declaration, "attributes", None) or []
        if attribute.name not in _IMAGE_ATTRIBUTES
        and not _EXACT.fullmatch(attribute.name)
        and not _NORMALIZED.fullmatch(attribute.name)
    ]
    declaration.attributes = kept
