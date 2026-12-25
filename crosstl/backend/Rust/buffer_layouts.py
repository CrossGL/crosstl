"""The byte layout of rust-gpu buffers and push constants, for the ``@buffer_layout`` of the CrossGL declarations.

rust-gpu stores a structure at its ``repr(C)`` offsets with glam's alignments: ``Vec2``, ``Vec3`` and the integer vectors
are aligned to their component, ``Vec4``, ``Mat2`` and ``Mat4`` to 16 bytes, and ``Mat3`` is three ``Vec3`` columns of 12
bytes. ``struct { a: f32, b: Vec3, c: f32 }`` therefore takes 20 bytes with ``b`` at byte 4, and ``&[Vec3]`` has a stride of
12 bytes. CrossGL gives an unmarked storage buffer std430's offsets and an unmarked ``uniform`` those of std140, which put
``b`` at byte 16.

:class:`RustBufferLayoutMixin` compares the layouts before the program is rendered. A storage buffer that std430 lays out
otherwise is marked ``@buffer_layout(hlsl_structured)`` or, with ``@packed`` structure members, ``@buffer_layout(metal)``; a
uniform becomes a ``@buffer_layout(metal) constant T&`` parameter, and a push constant block is marked
``@buffer_layout(scalar)``. A layout that none of them reproduces is refused. An element type this module does not know is
left unmarked.
"""

import re

from ..CUDA.buffer_layout_import import (
    METAL,
    KernelBufferLayoutError,
    KernelBufferLayouts,
    _layout,
    _struct_names,
    _Unknown,
)

_VECTOR = re.compile(r"^(b|i|u|d)?vec([234])$")
_MATRIX = re.compile(r"^(d)?mat([234])(?:x([234]))?$")
_SCALARS = {
    "float": "f32",
    "double": "f64",
    "int": "i32",
    "uint": "u32",
    "bool": "bool",
    "int8_t": "i8",
    "uint8_t": "u8",
    "int16_t": "i16",
    "uint16_t": "u16",
    "float16_t": "f16",
    "half": "f16",
    "int64_t": "i64",
    "uint64_t": "u64",
}
_COMPONENTS = {None: "f32", "d": "f64", "i": "i32", "u": "u32", "b": "bool"}
_BUFFER = re.compile(r"^(?:RW)?StructuredBuffer<(.+)>$")


class RustBufferLayouts(KernelBufferLayouts):
    """The buffer layouts of :class:`KernelBufferLayouts`, with those of uniform blocks and push constants."""

    def plan_program(self, elements, uniforms, blocks):
        """Decide the layouts of storage buffer ``elements``, ``uniforms`` and push constant ``blocks``."""
        self.uniform_blocks = set()
        self.scalar_blocks = set()
        nodes = []
        for context, text in uniforms:
            node = self._known(text)
            if node is None:
                continue
            nodes.append((context, text, node))
            source = self._check_modelled(context, node)
            # A block holds one value, so only the offsets inside it count, not its rounded size.
            if source[1] == _layout(node, "std140")[1]:
                continue
            self.packed_structs.update(_struct_names(node))
            self.uniform_blocks.add(text)
            self.layouts[self._key(text)] = METAL
        self.plan(
            [
                *elements,
                *(
                    (context, text)
                    for context, text, _node in nodes
                    if text in self.uniform_blocks
                ),
            ]
        )
        for context, text, node in nodes:
            if (
                self.packed_structs.isdisjoint(_struct_names(node))
                and text not in self.uniform_blocks
            ):
                continue
            if _layout(node, self.rules) != _layout(node, "metal", self.packed_structs):
                self._refuse(
                    context,
                    "no CrossGL uniform block has the rust-gpu layout of its type",
                )
            self.uniform_blocks.add(text)
        for context, text in blocks:
            node = self._known(text)
            if node is None:
                continue
            _size, offsets = self._check_modelled(context, node)
            if offsets == _layout(node, "std430")[1]:
                continue
            if offsets != _layout(node, "hlsl")[1]:
                self._refuse(
                    context,
                    "no CrossGL push constant block has the rust-gpu layout of its type",
                )
            self.scalar_blocks.add(text)

    def _known(self, text):
        try:
            return self._type(self._key(text), ())
        except _Unknown:
            return None


def planner_type(text, constants):
    """The type text :class:`KernelBufferLayouts` reads for the CrossGL type ``text``; an unknown type stays as it is."""
    text = re.sub(r"\s+", "", str(text or ""))
    match = re.match(r"^([\w<>,]+)((?:\[\w+\])+)$", text)
    if match is not None:
        element = planner_type(match.group(1), constants)
        for size in reversed(re.findall(r"\[(\w+)\]", match.group(2))):
            count = size if size.isdigit() else constants.get(size)
            if count is None:
                return text  # A size that is not known has no layout.
            element = f"array<{element},{count}>"
        return element
    if text in _SCALARS:
        return _SCALARS[text]
    match = _VECTOR.match(text)
    if match is not None:
        return f"vec{match.group(2)}<{_COMPONENTS[match.group(1)]}>"
    match = _MATRIX.match(text)
    if match is not None:
        columns, rows = match.group(2), match.group(3) or match.group(2)
        return f"mat{columns}x{rows}<{_COMPONENTS[match.group(1)]}>"
    return text


class RustBufferLayoutMixin:
    """The ``@buffer_layout`` attributes of the buffers, uniforms and push constants of rust-gpu entry points."""

    def reset_buffer_layouts(self):
        self.buffer_layout_plan = None

    def plan_buffer_layouts(self, ast):
        """Decide the layout of every buffer the entry points of ``ast`` declare, before anything is rendered."""
        constants = {}
        for node in getattr(ast, "global_variables", None) or ():
            value = str(getattr(getattr(node, "value", None), "value", ""))
            match = re.match(r"^(\d+)", value.replace("_", ""))
            if match is not None:
                constants[str(node.name)] = match.group(1)
        self.buffer_layout_constants = constants
        structs = {}
        aliases = {}
        elements, uniforms, blocks = [], [], []
        for struct in ast.structs:
            members = getattr(struct, "members", None)
            if members:
                structs[struct.name] = (
                    tuple(
                        (self.planned_type(member.vtype), member.name)
                        for member in members
                    ),
                    (),
                    getattr(struct, "is_union", False),
                )
        for alias in getattr(ast, "type_aliases", None) or ():
            aliases[str(alias.name)] = self.planned_type(alias.alias_type)
        for function in ast.functions:
            if not self.get_shader_type_from_attributes(function.attributes):
                continue
            for parameter in function.params:
                kinds = self.spirv_attribute_args(parameter)
                mapped = self.normalize_parameter_type(
                    parameter.vtype,
                    attributes=getattr(parameter, "attributes", []),
                )
                context = f"buffer '{parameter.name}' of '{function.name}'"
                if "storage_buffer" in kinds:
                    match = _BUFFER.match(str(mapped).replace(" ", ""))
                    if match is not None:
                        elements.append((context, self.planned_type(match.group(1))))
                elif "uniform" in kinds:
                    uniforms.append((context, self.planned_type(mapped)))
                elif "push_constant" in kinds:
                    blocks.append((context, self.planned_type(mapped)))
        for name, members in self.tuple_structs.items():
            structs[name] = (
                tuple(
                    (self.planned_type(self.map_type(member)), str(index))
                    for index, member in enumerate(members)
                ),
                (),
            )
        plan = RustBufferLayouts(structs, aliases, "rust-gpu", "rust")
        self.record_layouts = plan
        try:
            plan.plan_program(elements, uniforms, blocks)
        except KernelBufferLayoutError as error:
            self.refuse_import(error.reason, placeholder="0")
            return
        self.buffer_layout_plan = plan

    def planned_type(self, rust_type):
        return planner_type(self.map_type(rust_type), self.buffer_layout_constants)

    def packed_member_attribute(self, struct_name, rust_type):
        """``"@packed "`` for a structure member that a planned buffer stores without its vector's alignment."""
        plan = self.buffer_layout_plan
        if plan is None or not plan.packed_member(
            struct_name, self.planned_type(rust_type)
        ):
            return ""
        return "@packed "

    def storage_buffer_layout(self, param, param_type):
        """`` @buffer_layout(..)`` for the storage buffer parameter ``param``, empty where std430 is its layout."""
        plan = self.buffer_layout_plan
        match = _BUFFER.match(str(param_type).replace(" ", ""))
        if plan is None or match is None:
            return ""
        if "storage_buffer" not in self.spirv_attribute_args(param):
            return ""
        layout = plan.layout(self.planned_type(match.group(1)))
        return f" @buffer_layout({layout})" if layout else ""

    def placed_uniform(self, param_type):
        """Whether the uniform of CrossGL type ``param_type`` needs a block in its rust-gpu layout."""
        plan = self.buffer_layout_plan
        return plan is not None and self.planned_type(param_type) in plan.uniform_blocks

    def push_constant_layout(self, param_type):
        """`` @buffer_layout(scalar)`` for a push constant block that std430 lays out otherwise, else empty."""
        plan = self.buffer_layout_plan
        if plan is None or self.planned_type(param_type) not in plan.scalar_blocks:
            return ""
        return " @buffer_layout(scalar)"
