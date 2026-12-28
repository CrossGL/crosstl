"""Reads through a sampler whose state the source fixes, written as texel fetches where a target cannot carry it.

MSL's ``constexpr sampler`` (MSL 3.2 section 2.10) and OpenCL C's ``sampler_t`` constants (OpenCL C 3.0 section
6.15.15.1) fix the filter, the addressing and the coordinate form of a read in the shader source. Metal output keeps
them, and the hosts of Direct3D, Vulkan, OpenGL and WebGPU bind an equal sampler (:mod:`.fixed_samplers`). That leaves

* pixel (unnormalized) coordinates, which no Direct3D or OpenGL sampler has and Vulkan allows only for some reads;
* integer textures on Direct3D and WebGPU, whose shaders sample none;
* a border on WebGPU, whose samplers have none;
* states OpenCL C's one filter and one addressing mode do not hold, on OpenCL C;
* every fixed state on the other targets, whose shaders declare no sampler state.

There, a read of mipmap level 0 becomes the texel fetches the sampler makes, by the formulas of the OpenCL C
specification (section "Addressing and filter modes") and of Direct3D and Vulkan, which agree on them::

    nearest   texel(address(floor(u)))
    linear    the texels around u - 0.5, weighted by the distance to their centres

where ``u`` is the coordinate in texels. Linear weights have the precision of the coordinate's type; a hardware
sampler keeps at least eight bits of them. The address of a texel outside the texture is clamped, repeated or
mirrored, or its value is the border colour. The border of ``clamp_to_zero`` is transparent black, also for a texture
whose format has no alpha, which a shader cannot see.

A read is rewritten when it is of level 0 whatever the derivatives are: at an explicit level 0, or through a sampler
without mipmap filter whose two filters are equal. A gather returns the four texels a linear filter reads, and a
comparison filters the results of comparing the reference with each texel. The reference is compared as it is: a sampler
clamps it to 0..1 first where the texture's format holds no other depths, which a shader cannot see.

The operands are evaluated more than once, so one with side effects keeps the read. Cube textures and anisotropic
filtering are left to the passes that carry or refuse them.
"""

from __future__ import annotations

import re

from .. import ast as A
from .builtin_definitions import parsed_function
from .fixed_samplers import (
    BINDING_TARGETS,
    BORDERLESS_TARGETS,
    addresses_border,
    fixed_declaration_state,
    is_sampler_type,
    ordered_nodes,
)
from .helpers import HELPER_MARK
from .hub_types import call_name, iter_functions
from .rewrite import call, clone, is_pure, set_child
from .sampler_states import decode_sampler_state, is_sampler_constructor
from .scoped_walk import ScopedWalker, program_stages

__all__ = ["READ_HELPER_PREFIX", "write_fixed_sampler_reads"]

# The functions this pass adds; none has a side effect.
READ_HELPER_PREFIX = "cgl_rule_sampler_"
_MARK = "fixed-sampler-read"
_TEXTURE = re.compile(
    r"(?P<kind>[iu]?)texture(?P<rank>[123])D(?P<array>Array)?(?P<depth>Shadow)?"
)
# What the arguments of each read hold after the texture, the sampler and the coordinate. The last one may be left out
# where it is a component.
_READS = {
    "texture": (),
    "textureOffset": ("offset",),
    "textureLod": ("level",),
    "textureLodOffset": ("level", "offset"),
    "textureCompare": ("reference",),
    "textureCompareOffset": ("reference", "offset"),
    "textureCompareLod": ("reference", "level"),
    "textureCompareLodOffset": ("reference", "level", "offset"),
    "textureGather": ("component",),
    "textureGatherOffset": ("offset", "component"),
    "textureGatherCompare": ("reference",),
    "textureGatherCompareOffset": ("reference", "offset"),
}
# The texels of a gather in the order of its result, counted from the lower corner of the four.
_GATHERED = ((0, 1), (1, 1), (1, 0), (0, 0))
# The comparison of a reference with a texel, ``reference < texel`` for ``compare_func::less``.
_COMPARISONS = {
    "less": "<",
    "less_equal": "<=",
    "greater": ">",
    "greater_equal": ">=",
    "equal": "==",
    "not_equal": "!=",
}
_DIRECT3D = frozenset({"directx", "hlsl", "dx11", "dx12", "d3d11", "d3d12"})
_NO_INTEGER_SAMPLES = _DIRECT3D | {"slang", "wgsl"}
_LANES = "xyz"
_FLOATS = {1: "float", 2: "vec2", 3: "vec3"}
_INTS = {1: "int", 2: "ivec2", 3: "ivec3"}
_BORDERS = {"clamp_to_zero", "clamp_to_border"}
_BORDER_COLOURS = {
    "transparent_black": (0, 0),
    "opaque_black": (0, 1),
    "opaque_white": (1, 1),
}
# The texel index of a floored coordinate along one axis. The arithmetic stays in floating point until the index is
# inside the texture, so a coordinate no int holds is addressed as well.
_AXES = {
    "clamp": "return int(clamp(c, 0.0, float(size - 1)));",
    "repeat": (
        "float extent = float(size);\n"
        "    return min(int(c - extent * floor(c / extent)), size - 1);"
    ),
    "mirrored_repeat": (
        "float extent = 2.0 * float(size);\n"
        "    int index = min(int(c - extent * floor(c / extent)), 2 * size - 1);\n"
        "    return index < size ? index : 2 * size - 1 - index;"
    ),
    "layer": "return int(clamp(floor(c + 0.5), 0.0, float(size - 1)));",
}


def _axis_function(address):
    return address if address in ("repeat", "mirrored_repeat") else "clamp"


def _opencl_declares(state):
    """Whether a program-scope ``sampler_t`` holds ``state`` (OpenCL C 3.0 section 6.15.15.1).

    It has one filter and one addressing mode for all axes, repeats normalized coordinates only, and has a transparent
    border.
    """
    addresses = {state.s_address, state.t_address, state.r_address}
    return (
        state.min_filter == state.mag_filter
        and len(addresses) == 1
        and not (state.coord == "pixel" and addresses & {"repeat", "mirrored_repeat"})
        and not (
            "clamp_to_border" in addresses and state.border_color != "transparent_black"
        )
    )


class _Shape:
    """The kind, dimensions and array layers of a sampled texture type."""

    def __init__(self, match):
        self.kind = match["kind"]
        self.rank = int(match["rank"])
        self.array = match["array"] is not None
        self.depth = match["depth"] is not None
        self.lanes = self.rank + self.array


def _texture_shape(type_node):
    match = _TEXTURE.fullmatch(str(getattr(type_node, "name", "") or ""))
    return _Shape(match) if match is not None else None


class _Reads(ScopedWalker):
    infers_locals = True

    def __init__(self, program, target):
        super().__init__(program)
        self.target = target
        self.definitions = {}
        self.replacements = {}
        self.rewritten = set()
        self.global_states = {}
        for variable in getattr(program, "global_variables", None) or []:
            self.record(self.global_states, variable)
        for constant in getattr(program, "constants", None) or []:
            value = getattr(constant, "value", None)
            if is_sampler_type(
                getattr(constant, "const_type", None)
            ) and is_sampler_constructor(value):
                self.global_states[constant.name] = decode_sampler_state(value)
        self.states = {}

    @staticmethod
    def record(states, variable):
        name = getattr(variable, "name", None)
        if name:
            states[name] = fixed_declaration_state(variable)

    def run(self, function, stage):
        self.states = dict(self.global_states)
        for variable in getattr(stage, "local_variables", None) or []:
            self.record(self.states, variable)
        for parameter in function.parameters or []:
            self.states.pop(getattr(parameter, "name", None), None)
        super().run(function, stage)

    def visit_declaration(self, node):
        self.record(self.states, node)

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode):
            return
        name = call_name(node)
        arguments = list(node.arguments or [])
        extra = _extra_arguments(name, arguments[3:])
        if len(arguments) < 3 or extra is None or name in self.scope.functions:
            return
        texture, sampler, coordinate = arguments[:3]
        state = self.sampler_state(sampler)
        shape = _texture_shape(self.scope.node_type(texture))
        if state is None or shape is None:
            return
        gathers = "Gather" in name
        if not self.is_written_out(state, shape, gathers):
            return
        if gathers:
            if shape.rank != 2:
                return
        elif not self.reads_level_zero(state, extra):
            return
        value = self.scope.infer(coordinate)
        operands = [texture, coordinate, *extra.values()]
        if (
            value is None
            or value.kind != "f"
            or value.lanes != shape.lanes
            or not all(is_pure(operand) for operand in operands)
        ):
            return
        if value.bits != 32:
            coordinate = call(_FLOATS[shape.lanes], [coordinate])
        replacement = self.read(state, shape, texture, coordinate, extra, gathers)
        if replacement is None:
            return
        replacement.annotations["cgl_rule_type"] = self.scope.infer(node)
        self.replacements[id(node)] = replacement
        if isinstance(sampler, A.IdentifierNode):
            self.rewritten.add(sampler.name)

    def sampler_state(self, sampler):
        if is_sampler_constructor(sampler):
            return decode_sampler_state(sampler)
        if isinstance(sampler, A.IdentifierNode):
            return self.states.get(sampler.name)
        return None

    def is_written_out(self, state, shape, gathers):
        pixel = state.coord == "pixel"
        if self.target == "metal":
            # Metal samples pixel coordinates on 1D and 2D textures only.
            return pixel and shape.lanes > 2 - (shape.rank == 1 and shape.array)
        if self.target == "opencl":
            return not _opencl_declares(state)
        if self.target in BINDING_TARGETS:
            # Direct3D and WebGPU gather integer texels, and sample none.
            integers = shape.kind != "" and not gathers
            bordered = BORDERLESS_TARGETS.get(self.target) and addresses_border(state)
            return (
                pixel or bordered or (integers and self.target in _NO_INTEGER_SAMPLES)
            )
        return True

    @staticmethod
    def reads_level_zero(state, extra):
        compares = state.compare_func != "never"
        if compares != ("reference" in extra) or state.max_anisotropy != 1:
            return False
        if state.lod_clamp is not None and state.lod_clamp[0] > 0:
            return False
        if state.mip_filter == "none" and state.mag_filter == state.min_filter:
            return True
        level = extra.get("level")
        if not isinstance(level, A.LiteralNode):
            return False
        try:
            return float(str(level.value).rstrip("fFuU")) == 0.0
        except ValueError:
            return False

    def read(self, state, shape, texture, coordinate, extra, gathers):
        """The value of a read, or ``None`` where it has a form that no texel fetches write."""
        offset, reference = extra.get("offset"), extra.get("reference")

        def size():
            zero = A.LiteralNode(0, A.PrimitiveType("int"))
            return call("textureSize", [clone(texture), zero])

        def fetch(corner):
            operands = [clone(coordinate), size()]
            moved = _moved(corner, offset)
            if moved is not None:
                operands.append(moved)
            zero = A.LiteralNode(0, A.PrimitiveType("int"))
            form = _texel_form(corner, offset)
            texel = call(self.texel_function(state, shape, form), operands)
            value = call("texelFetch", [clone(texture), texel, zero])
            if shape.depth:
                value = A.MemberAccessNode(value, "x")
            inside = self.inside_function(state, shape, form)
            if inside is not None:
                value = A.TernaryOpNode(
                    call(inside, [clone(operand) for operand in operands]),
                    value,
                    _border(state, shape),
                )
            return value if reference is None else _compared(state, reference, value)

        if gathers:
            component = _component(extra.get("component"))
            if component is None:
                return None
            lanes = [fetch(corner) for corner in _GATHERED]
            if not shape.depth:
                lanes = [A.MemberAccessNode(lane, component) for lane in lanes]
            return call(f"{shape.kind}vec4", lanes)
        if state.mag_filter == "nearest" or shape.kind:
            total = fetch(None)
        else:
            total = None
            for index in range(1 << shape.rank):
                corner = [index >> axis & 1 for axis in range(shape.rank)]
                weight = call(
                    self.weight_function(state, shape),
                    [clone(coordinate), size(), _integers(corner)],
                )
                term = A.BinaryOpNode(fetch(corner), "*", weight)
                total = term if total is None else A.BinaryOpNode(total, "+", term)
        # The result of a comparison is a number, and that of a depth texture a vector.
        return call("vec4", [total]) if shape.depth and reference is None else total

    def define(self, name, text):
        """Keep the function ``name``, after the ones its text names, which are defined before it."""
        self.definitions.setdefault(name, text)
        return name

    def texels(self, state, shape):
        """The coordinate ``p`` in texels, as a value of the texture's rank."""
        value = "p" if not shape.array else f"p.{_LANES[: shape.rank]}"
        size = "size" if not shape.array else f"size.{_LANES[: shape.rank]}"
        if state.coord == "pixel":
            return value
        return f"{value} * {_FLOATS[shape.rank]}({size})"

    def key(self, state, shape, *parts):
        form = "pixel" if state.coord == "pixel" else "unit"
        return "_".join(
            [form, f"{shape.rank}d{'_array' if shape.array else ''}", *parts]
        )

    def floored(self, state, shape, form):
        """The line that declares ``c``, the floored coordinate of the texel."""
        texels = self.texels(state, shape)
        ranked = _FLOATS[shape.rank]
        if form == "nearest":
            return f"{ranked} c = floor({texels});"
        half = " - 0.5" if form == "linear" else ""
        return f"{ranked} c = floor({texels}{half}) + {ranked}(corner);"

    @staticmethod
    def parameters(shape, form):
        text = f"{_FLOATS[shape.lanes]} p, {_INTS[shape.lanes]} size"
        return text if form == "nearest" else f"{text}, {_INTS[shape.rank]} corner"

    def texel_function(self, state, shape, form):
        addresses = (state.s_address, state.t_address, state.r_address)[: shape.rank]
        axes = [_axis_function(address) for address in addresses]
        lanes = _lanes(shape.rank)
        values = [
            f"{self.axis(axis)}(c{lane}, size{_lanes(shape.lanes)[index]})"
            for index, (axis, lane) in enumerate(zip(axes, lanes))
        ]
        if shape.array:
            last = _LANES[shape.rank]
            values.append(f"{self.axis('layer')}(p.{last}, size.{last})")
        body = values[0]
        if len(values) > 1:
            body = f"{_INTS[shape.lanes]}({', '.join(values)})"
        name = READ_HELPER_PREFIX + self.key(state, shape, form, *axes)
        return self.define(
            name,
            f"{_INTS[shape.lanes]} {name}({self.parameters(shape, form)}) {{\n"
            f"    {self.floored(state, shape, form)}\n    return {body};\n}}",
        )

    def inside_function(self, state, shape, form):
        """The function that tells a texel inside the texture along every axis with a border, or ``None``."""
        addresses = (state.s_address, state.t_address, state.r_address)[: shape.rank]
        sizes = _lanes(shape.lanes)
        tests = [
            f"c{lane} >= 0.0 && c{lane} < float(size{sizes[index]})"
            for index, (address, lane) in enumerate(zip(addresses, _lanes(shape.rank)))
            if address in _BORDERS
        ]
        if not tests:
            return None
        axes = "".join(
            lane for address, lane in zip(addresses, _LANES) if address in _BORDERS
        )
        name = READ_HELPER_PREFIX + self.key(state, shape, form, "inside", axes)
        return self.define(
            name,
            f"bool {name}({self.parameters(shape, form)}) {{\n"
            f"    {self.floored(state, shape, form)}\n    return {' && '.join(tests)};\n}}",
        )

    def weight_function(self, state, shape):
        name = READ_HELPER_PREFIX + self.key(state, shape, "weight")
        ranked = _FLOATS[shape.rank]
        product = " * ".join(f"w{lane}" for lane in _lanes(shape.rank))
        return self.define(
            name,
            f"float {name}({self.parameters(shape, 'linear')}) {{\n"
            f"    {ranked} c = {self.texels(state, shape)} - 0.5;\n"
            f"    {ranked} part = c - floor(c);\n"
            f"    {ranked} w = {ranked}(1 - corner) * (1.0 - part) + {ranked}(corner) * part;\n"
            f"    return {product};\n}}",
        )

    def axis(self, kind):
        name = f"{READ_HELPER_PREFIX}axis_{kind}"
        return self.define(
            name, f"int {name}(float c, int size) {{\n    {_AXES[kind]}\n}}"
        )


def _extra_arguments(name, arguments):
    """The arguments of the read ``name`` after its coordinate, by what they hold; ``None`` for another function."""
    kinds = _READS.get(name)
    if kinds is None or len(arguments) > len(kinds):
        return None
    missing = kinds[len(arguments) :]
    if missing and missing != ("component",):
        return None
    return dict(zip(kinds, arguments))


def _texel_form(corner, offset):
    if corner is not None:
        return "linear"
    return "nearest" if offset is None else "moved"


def _moved(corner, offset):
    """The distance of a texel from the floored coordinate, or ``None`` for none."""
    if corner is None:
        return None if offset is None else clone(offset)
    if offset is None:
        return _integers(corner)
    return A.BinaryOpNode(clone(offset), "+", _integers(corner))


def _component(argument):
    if argument is None:
        return "x"
    text = str(argument.value) if isinstance(argument, A.LiteralNode) else ""
    text = text.rstrip("uU")
    return "xyzw"[int(text)] if text in ("0", "1", "2", "3") else None


def _compared(state, reference, texel):
    """1 where ``reference`` passes the comparison with ``texel``, a number, and 0 elsewhere."""
    one, zero = (A.LiteralNode(value, A.PrimitiveType("float")) for value in (1.0, 0.0))
    if state.compare_func not in _COMPARISONS:
        return one if state.compare_func == "always" else zero
    operator = _COMPARISONS[state.compare_func]
    return A.TernaryOpNode(A.BinaryOpNode(clone(reference), operator, texel), one, zero)


def _lanes(count):
    return [""] if count == 1 else [f".{lane}" for lane in _LANES[:count]]


def _integers(values):
    literals = [A.LiteralNode(value, A.PrimitiveType("int")) for value in values]
    return literals[0] if len(literals) == 1 else call(_INTS[len(values)], literals)


def _border(state, shape):
    colour, alpha = _BORDER_COLOURS[state.border_color]
    if "clamp_to_border" not in (state.s_address, state.t_address, state.r_address):
        colour, alpha = 0, 0
    if shape.depth:
        return A.LiteralNode(float(colour), A.PrimitiveType("float"))
    kind = {"": "float", "i": "int", "u": "uint"}[shape.kind]
    vector = {"": "vec4", "i": "ivec4", "u": "uvec4"}[shape.kind]
    return call(
        vector,
        [
            A.LiteralNode(
                float(value) if kind == "float" else value, A.PrimitiveType(kind)
            )
            for value in (colour, colour, colour, alpha)
        ],
    )


def _read_names(root, owner=None, field=None):
    return {
        node.name
        for node, *_ in ordered_nodes(root, owner, field)
        if isinstance(node, A.IdentifierNode)
    }


def _remove_unread_samplers(program, names):
    """Drop the declarations of the samplers ``names`` that no read uses any more.

    A sampler declared in a function is only read there, so a function's reads decide about its own samplers.
    """

    def drop(declarations, used, is_fixed):
        declarations[:] = [
            node
            for node in declarations
            if not (is_fixed(node) and node.name in names and node.name not in used)
        ]

    def is_declaration(node):
        return fixed_declaration_state(node) is not None

    used = _read_names(program)
    drop(program.global_variables, used, is_declaration)
    for stage in program_stages(program):
        drop(stage.local_variables, used, is_declaration)
    drop(
        getattr(program, "constants", None) or [],
        used,
        lambda node: is_sampler_type(getattr(node, "const_type", None)),
    )
    for function in iter_functions(program):
        used = _read_names(function.body, function, "body")
        removals = {
            id(statements): statements
            for node, owner, field, key in ordered_nodes(
                function.body, function, "body"
            )
            if key is not None and is_declaration(node)
            for statements in [getattr(owner, field)]
        }
        for statements in removals.values():
            drop(statements, used, is_declaration)


def write_fixed_sampler_reads(program, target) -> int:
    """Write out the reads ``target`` cannot make through a fixed sampler; returns the number of reads."""
    target = str(target or "").lower()
    if target in ("", "cgl", "crossgl") or not isinstance(program, A.ShaderNode):
        return 0
    if not any(
        is_sampler_constructor(node) or fixed_declaration_state(node) is not None
        for node, *_ in ordered_nodes(program)
    ):
        return 0
    walker = _Reads(program, target)
    walker.run_program()
    # A sampler that nothing reads is no reason to refuse the program.
    unbound = {
        name
        for name, state in walker.global_states.items()
        if state is not None
        and (state.coord == "pixel" or target not in BINDING_TARGETS)
    }
    if not walker.replacements:
        _remove_unread_samplers(program, unbound)
        return 0
    slots = [
        (owner, field, key, walker.replacements[id(node)])
        for node, owner, field, key in ordered_nodes(program)
        if id(node) in walker.replacements
    ]
    for owner, field, key, replacement in slots:
        set_child(owner, field, key, replacement)
    _remove_unread_samplers(program, walker.rewritten | unbound)
    added = []
    for text in walker.definitions.values():
        function = clone(parsed_function(text))
        function.annotations[HELPER_MARK] = _MARK
        added.append(function)
    program.functions[0:0] = added
    return len(slots)
