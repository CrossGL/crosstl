"""Textures, storage images and samplers of the OpenCL C emitter.

An OpenCL C image is a kernel argument with one access (OpenCL C 3.0 section 6.13.14): ``__read_only image2d_t`` for a
texture, and for a storage image what the program does with it, ``__write_only`` when it only stores and
``__read_write`` (OpenCL C 2.0) when it also loads. A sampler is a ``sampler_t`` argument, so a GLSL ``sampler2D tex``
is the two arguments ``tex`` and ``tex_sampler``, and a sampler the source fixes is a program-scope constant. C has no
arrays of images: ``texture2D tex[2]`` is the arguments ``tex_0`` and ``tex_1``, and a computed index selects between
the reads.

A kernel has no derivatives, so ``texture`` reads the base level as GLSL and MSL compute programs do. A constant level
0 needs no level argument. Another level or a mip-level count needs ``cl_khr_mipmap_image``. Multisampled
textures use the samplerless, sample-indexed reads of ``cl_khr_gl_msaa_sharing``.
"""

from __future__ import annotations

import re
from dataclasses import replace

from .. import ast as A
from ..semantics.opencl_intrinsics import IMAGE_FORMAT_QUERIES
from ..semantics.rewrite import is_pure
from ..semantics.sampler_states import (
    SamplerState,
    decode_sampler_state,
    is_fixed_sampler_declaration,
    is_sampler_constructor,
)
from .opencl_gathers import GATHERS, gather_function
from .opencl_names import cl_name
from .opencl_refusals import refuse
from .opencl_types import FLOAT, INT, UINT, CLType, spell

__all__ = [
    "IMAGE_FUNCTIONS",
    "OpenCLImageMixin",
    "image_accesses",
    "is_image_attribute",
    "is_image_resource",
]

_COMPONENTS = {"f": FLOAT, "i": INT, "u": UINT}
_READS = {"f": "read_imagef", "i": "read_imagei", "u": "read_imageui"}
_WRITES = {"f": "write_imagef", "i": "write_imagei", "u": "write_imageui"}
# The lanes of a coordinate, by the dimensions of the image.
_LANES = {"1d": 1, "2d": 2, "3d": 3, "1d_array": 2, "2d_array": 3, "1d_buffer": 1}
_NON_UNIFORM = frozenset({"NonUniformResourceIndex", "nonuniformEXT"})
IMAGE_FUNCTIONS = frozenset(
    {
        "texture",
        "textureLod",
        "texelFetch",
        "textureSize",
        "textureSamples",
        "textureQueryLevels",
        "imageLoad",
        "imageStore",
        "imageSize",
        *GATHERS,
        *IMAGE_FORMAT_QUERIES,
    }
)
_ADDRESS = {
    "clamp_to_edge": "CLK_ADDRESS_CLAMP_TO_EDGE",
    "clamp_to_zero": "CLK_ADDRESS_CLAMP",
    "clamp_to_border": "CLK_ADDRESS_CLAMP",
    "repeat": "CLK_ADDRESS_REPEAT",
    "mirrored_repeat": "CLK_ADDRESS_MIRRORED_REPEAT",
}
_FILTER = {"nearest": "CLK_FILTER_NEAREST", "linear": "CLK_FILTER_LINEAR"}


def is_image_attribute(name):
    """Whether ``name`` states the access, the coherence or the texel format of a storage image."""
    return name in _IMAGE_ATTRIBUTES or _TEXEL_FORMAT.fullmatch(name) is not None


def is_image_resource(t):
    while t.kind == "array":
        t = t.element
    return t.kind in ("image", "sampler")


# Accesses ---------------------------------------------------------------------------------------------------------
def _calls(node):
    stack = [node]
    while stack:
        current = stack.pop()
        if isinstance(current, (list, tuple)):
            stack.extend(current)
        elif isinstance(current, A.ASTNode):
            if isinstance(current, A.FunctionCallNode):
                yield current
            stack.extend(
                child
                for key, child in vars(current).items()
                if key not in ("annotations", "parent")
            )


def _named(node):
    while isinstance(node, A.ArrayAccessNode):
        node = node.array_expr
    return node.name if isinstance(node, A.IdentifierNode) else None


def image_accesses(functions, entries):
    """What the program does with each image: ``{(function, parameter) or (None, resource): {"load", "store"}}``.

    An image a call passes on is one with the parameter it reaches, because OpenCL C requires an argument's access
    to be its parameter's. ``functions`` maps a written name to its function; ``entries`` are the kernel bodies.
    Return the access lookup and whether any image is both read and written in the unit.
    """
    parents = {}

    def find(key):
        while parents.setdefault(key, key) != key:
            key = parents[key]
        return key

    used = {}
    by_name = {}
    for name, node in functions.items():
        by_name.setdefault(node.name, []).append((name, node))
    bodies = [
        (name, {p.name for p in node.parameters or []}, node.body)
        for name, node in functions.items()
    ]
    bodies += [(None, set(), entry) for entry in entries]
    for name, parameters, body in bodies:

        def key(node, name=name, parameters=parameters):
            image = _named(node)
            return (
                None
                if image is None
                else (name if image in parameters else None, image)
            )

        for call in _calls(body):
            called = getattr(call.function, "name", None)
            arguments = list(call.arguments or [])
            if called in ("imageLoad", "imageStore") and arguments:
                image = key(arguments[0])
                if image is not None:
                    kind = "load" if called == "imageLoad" else "store"
                    used.setdefault(image, set()).add(kind)
            for unique, node in by_name.get(called, ()):
                for argument, parameter in zip(arguments, node.parameters or []):
                    image = key(argument)
                    if image is not None:
                        parents[find(image)] = find((unique, parameter.name))
    result = {}
    for image, kinds in used.items():
        result.setdefault(find(image), set()).update(kinds)

    def access(function, name):
        return result.get(find((function, name)), set())

    return access, any(kinds == {"load", "store"} for kinds in result.values())


_IMAGE_ATTRIBUTES = frozenset(
    {
        "access",
        "coherent",
        "format",
        "readonly",
        "readwrite",
        "restrict",
        "volatile",
        "writeonly",
    }
)
_TEXEL_FORMAT = re.compile(
    r"r(g(b(a)?)?)?\d+(f|i|ui|_snorm)?|r11f_g11f_b10f|rgb10_a2(ui)?"
)


class OpenCLImageMixin:
    """Lowers image declarations and the texture and image built-in functions."""

    def with_access(self, t, kinds, qualifiers=()):
        """The image type ``t`` (or an array of it) with the access that ``kinds`` of use need."""
        if t.kind == "array":
            return replace(t, element=self.with_access(t.element, kinds, qualifiers))
        if t.kind == "image" and t.name.endswith("_msaa"):
            self.uses_multisampling = True
        if t.kind != "image" or t.space == "__read_only":
            return t
        if kinds == {"store"} or (not kinds and "writeonly" in qualifiers):
            return replace(t, space="__write_only")
        if kinds == {"load", "store"}:
            return replace(t, space="__read_write")
        return replace(t, space="__read_only")

    def fixed_sampler(self, name, node, qualifier="__constant"):
        """The constant of the sampler that ``node``, a ``sampler(...)`` constructor, fixes."""
        state = SamplerState() if node is None else decode_sampler_state(node)
        if state.min_filter != state.mag_filter:
            refuse(f"sampler: '{name}' minifies and magnifies with different filters")
        if len({state.s_address, state.t_address, state.r_address}) != 1:
            refuse(f"sampler: '{name}' addresses its axes differently")
        address = _ADDRESS.get(state.s_address)
        if address is None:
            refuse(f"sampler: '{name}' addresses with {state.s_address}")
        if (
            state.border_color != "transparent_black"
            and state.s_address == "clamp_to_border"
        ):
            refuse(f"sampler: '{name}' has a border color")
        if state.compare_func != "never" or state.lod_clamp is not None:
            refuse(f"sampler: '{name}' compares or clamps levels")
        if state.max_anisotropy != 1:
            refuse(f"sampler: '{name}' is anisotropic")
        if state.coord == "pixel" and state.s_address in ("repeat", "mirrored_repeat"):
            refuse(f"sampler: '{name}' repeats pixel coordinates")
        if state.coord == "pixel":
            self.pixel_samplers.add(cl_name(name))
        normalized = "TRUE" if state.coord == "normalized" else "FALSE"
        flags = f"CLK_NORMALIZED_COORDS_{normalized} | {address} | {_FILTER[state.min_filter]}"
        return f"{qualifier} sampler_t {cl_name(name)} = {flags};"

    def is_fixed_sampler(self, node):
        value = getattr(node, "value", None) or getattr(node, "initial_value", None)
        if value is None:
            return is_fixed_sampler_declaration(node)
        return is_sampler_constructor(value)

    # Operands -----------------------------------------------------------------------------------------------------
    def image_operand(self, node):
        """``(names, index, type)`` of an image argument: one name, or those a computed ``index`` picks from."""
        index = None
        if isinstance(node, A.ArrayAccessNode):
            index, node = node.index_expr, node.array_expr
            if (
                isinstance(index, A.FunctionCallNode)
                and getattr(index.function, "name", None) in _NON_UNIFORM
            ):
                index = index.arguments[0]
        symbol = self.lookup(node.name) if isinstance(node, A.IdentifierNode) else None
        if symbol is None or not is_image_resource(symbol.type):
            refuse("image: a texture operand that is not a declared texture")
        t = symbol.type
        if t.kind != "array":
            if index is not None:
                refuse("image: an index of a single texture")
            return [symbol.text], None, t
        if index is None or t.element.kind == "array":
            refuse("image: a whole array of textures used as one")
        constant = self.constant_int(index)
        names = [f"{symbol.text}_{k}" for k in range(t.size)]
        if constant is not None:
            if not 0 <= constant < t.size:
                refuse(f"image: element {constant} of an array of {t.size}")
            return [names[constant]], None, t.element
        if not is_pure(index):
            refuse("image: a texture index with side effects")
        return names, self._index(index), t.element

    def image_argument(self, name, argument, t):
        """The text of an image or sampler passed to the parameter type ``t`` of ``name``."""
        names, index, source = self.image_operand(argument)
        if index is not None:
            refuse(f"function: '{name}' is passed a texture a computed index selects")
        if source != t:
            refuse(f"function: an argument of '{name}' is another kind of texture")
        return names[0] + (f", {names[0]}_sampler" if t.combined else "")

    def _is_sampler(self, node):
        """Whether ``node`` names a sampler, which a texture that could bring its own is read through."""
        symbol = self.lookup(node.name) if isinstance(node, A.IdentifierNode) else None
        return symbol is not None and symbol.type.kind == "sampler"

    def _sampler(self, node):
        names, index, t = self.image_operand(node)
        if t.kind != "sampler" or index is not None:
            refuse("image: a sampler operand that is not one declared sampler")
        return names[0]

    def _selected(self, names, index, write):
        """``write(name)`` for the image ``names`` holds at ``index``; the last for an index outside the array."""
        if index is None:
            return write(names[0])
        text = write(names[-1])
        for k in reversed(range(len(names) - 1)):
            text = f"({index} == {k} ? {write(names[k])} : {text})"
        return text

    def _coordinate(self, node, t, element):
        """An image coordinate: three lanes take the space of four, and its lanes are ``element``'s."""
        text, source = self.expression(node)
        lanes = _LANES[t.name.removesuffix("_msaa")]
        if not source.is_value or source.lanes != lanes:
            refuse(f"image: a coordinate of a {t.name} image has {lanes} lanes")
        text = self.converted(text, source, element.with_lanes(lanes))
        return f"({spell(element)}4)({text}, 0)" if lanes == 3 else text

    # Functions ----------------------------------------------------------------------------------------------------
    def image_call(self, name, arguments):
        """A texture or image built-in function, or None when ``name`` is none."""
        if name not in IMAGE_FUNCTIONS:
            return None
        if not arguments:
            refuse(f"image: {name} without a texture")
        names, index, t = self.image_operand(arguments[0])
        if t.kind != "image":
            refuse(f"image: {name} of a sampler")
        rest = arguments[1:]
        multisampled = t.name.endswith("_msaa")
        if name in IMAGE_FORMAT_QUERIES:
            if rest:
                refuse(f"image: {name} takes one image")
            return self._selected(names, index, lambda n: f"{name}({n})"), INT
        if name == "textureQueryLevels":
            if (
                rest
                or multisampled
                or t.name == "1d_buffer"
                or t.space != "__read_only"
            ):
                refuse("image: textureQueryLevels requires one mipmappable texture")
            self.uses_mipmaps = True
            return (
                self._selected(
                    names, index, lambda n: f"get_image_num_mip_levels({n})"
                ),
                INT,
            )
        if name == "textureSamples":
            if rest or not multisampled:
                refuse("image: textureSamples requires one multisampled texture")
            return (
                self._selected(names, index, lambda n: f"get_image_num_samples({n})"),
                INT,
            )
        if name in ("textureSize", "imageSize"):
            if multisampled and rest:
                refuse("image: multisampled texture size takes no level")
            return self._image_size(name, names[0], index, t, rest)
        component = _COMPONENTS[t.value.kind]
        read = _READS[t.value.kind]
        result = component.with_lanes(4)
        if multisampled:
            if name != "texelFetch" or len(rest) != 2:
                refuse(
                    "image: a multisampled texture requires a texel fetch with a sample index"
                )
            coordinate = self._coordinate(rest[0], t, INT)
            sample = self._index(rest[1])
            return (
                self._selected(
                    names, index, lambda n: f"{read}({n}, {coordinate}, {sample})"
                ),
                result,
            )
        if name == "imageStore":
            return self._image_store(names, index, t, rest, component)
        if name in ("imageLoad", "texelFetch"):
            if len(rest) == 2 and name == "texelFetch":
                self._base_level(name, rest.pop())
            if len(rest) != 1:
                refuse(f"image: {name} with {len(arguments)} arguments")
            coordinate = self._coordinate(rest[0], t, INT)
            return (
                self._selected(names, index, lambda n: f"{read}({n}, {coordinate})"),
                result,
            )
        if t.name == "1d_buffer":
            refuse(f"image: {name} of a texel buffer")
        sampler = None
        if not t.combined or (rest and self._is_sampler(rest[0])):
            if not rest:
                refuse(f"image: {name} without a sampler")
            sampler = self._sampler(rest.pop(0))
        if name in GATHERS:
            return self._gather(name, names, index, t, sampler, rest)
        if len(rest) != (2 if name == "textureLod" else 1):
            refuse(f"image: {name} with {len(arguments)} arguments")
        coordinate = self._coordinate(rest[0], t, FLOAT)
        level = ""
        if name == "textureLod" and not _is_zero(rest[1]):
            self.uses_mipmaps = True
            level = f", {self.typed(rest[1], FLOAT)}"

        def sample(image):
            used = sampler or f"{image}_sampler"
            return f"{read}({image}, {used}, {coordinate}{level})"

        return self._selected(names, index, sample), result

    def _gather(self, name, names, index, t, sampler, rest):
        """The four texels that linear filtering would read, through a generated function."""
        given = dict(zip(GATHERS[name], rest[1:]))
        if t.name not in ("2d", "2d_array") or not rest or len(rest) > len(given) + 1:
            refuse(f"image: {name} of a {t.name} image with {len(rest)} arguments")
        if sampler in self.pixel_samplers:
            refuse(f"image: {name} at pixel coordinates")
        lane = self.constant_int(given["component"]) if "component" in given else 0
        if lane not in range(4):
            refuse(f"image: {name} of a component that is no constant from 0 to 3")
        component = _COMPONENTS[t.value.kind]
        function = gather_function(self, t, component, lane)
        coordinate = self._coordinate(rest[0], t, FLOAT)
        offset = "(int2)(0, 0)"
        if "offset" in given:
            offset = self.typed(given["offset"], INT.with_lanes(2))

        def gather(image):
            used = sampler or f"{image}_sampler"
            return f"{function}({image}, {used}, {coordinate}, {offset})"

        return self._selected(names, index, gather), component.with_lanes(4)

    def _base_level(self, name, node):
        if self.constant_int(node) != 0:
            refuse(f"image: {name} of a level other than 0")

    def _image_store(self, names, index, t, rest, component):
        if len(rest) != 2:
            refuse(f"image: imageStore with {len(rest) + 1} arguments")
        coordinate = self._coordinate(rest[0], t, INT)
        value = self.typed(rest[1], component.with_lanes(4))
        write = _WRITES[t.value.kind]
        text = self._selected(
            names, index, lambda n: f"{write}({n}, {coordinate}, {value})"
        )
        if t.space == "__read_write":
            # A later read of the same work-item sees the store only after a fence (section 6.13.14).
            text = (
                f"({text}, atomic_work_item_fence(CLK_IMAGE_MEM_FENCE, memory_order_acq_rel, "
                "memory_scope_work_item))"
            )
        return text, CLType("void")

    def _image_size(self, name, image, index, t, rest):
        if index is not None:
            refuse(f"image: {name} of a texture a computed index selects")
        if rest:
            self._base_level(name, rest[0])
        dimensions = t.name.removesuffix("_msaa")
        width = f"get_image_width({image})"
        parts = {
            "1d": [width],
            "1d_buffer": [width],
            "2d": [f"get_image_dim({image})"],
            "3d": [f"get_image_dim({image}).xyz"],
            "1d_array": [width, f"(int)get_image_array_size({image})"],
            "2d_array": [
                f"get_image_dim({image})",
                f"(int)get_image_array_size({image})",
            ],
        }[dimensions]
        result = INT.with_lanes(_LANES[dimensions])
        if len(parts) == 1:
            return parts[0], result
        return f"(({spell(result)})({', '.join(parts)}))", result


def _is_zero(node):
    return isinstance(node, A.LiteralNode) and re.fullmatch(
        r"0*\.?0*[fFhH]?", str(node.value)
    )
