"""Fragment inputs that read colour attachments (MSL programmable blending) on targets without them.

A Metal fragment function can take a colour attachment as an input, as Apple's single-pass deferred renderers do:
``GBufferData gbuffer`` whose members are ``[[color(n)]]`` reads the G-buffer the earlier draws wrote to the
same pixel (MSL 5.2.3.4, "programmable blending"). CrossGL keeps those members as ``@gl_FragColor<n>``. The other
targets declare no such input: a generator that carried it over would read a varying instead of the attachment.

OpenGL reads an attachment through GL_EXT_shader_framebuffer_fetch, whose ``inout`` fragment outputs hold the
attachment's value, in primitive order, until the shader writes them. Core OpenGL 4.5 reads a texture bound both as the
attachment and as a texture at the fragment's own pixel, which is defined for texels that no draw since the last
``glTextureBarrier`` wrote (section 9.3.1). :func:`lower_colour_attachment_inputs` rewrites an OpenGL program to the
second form: the input becomes a local variable that the entry point first fills with
``texelFetch(cgl_color_input_<n>, ivec2(gl_FragCoord.xy), 0)``, and the program's ``colour_attachment_inputs``
annotation maps each of those textures to its attachment. The GLSL generator then writes both forms and lets the
driver's extension macro choose (:mod:`crosstl.translator.codegen.glsl_framebuffer_fetch`).

Direct3D cannot bind one resource as a render target and a shader resource. HLSL output reads an attachment that the
entry point does not write as a texture, ``Texture2D<float4> cgl_color_input_<n>``. One that it reads and writes is a
rasterizer-ordered view, ``RasterizerOrderedTexture2D<float4> cgl_color_attachment_<n>``: overlapping triangles read
and write it in primitive order, as Metal's do, and the entry point stores the colour there instead of returning it as
``SV_Target<n>``. The host binds it as an unordered access view and not as a render target. The depth and stencil tests
have to run before such a shader, because Direct3D does not take back what it stored, so an entry point that discards
fragments or writes the depth, the stencil value or the coverage is refused.

Vulkan reads attachments through input attachments. SPIR-V and Slang output declare a ``subpassInput`` whose
``InputAttachmentIndex`` is the attachment's number, which is the index dynamic rendering gives it
(VK_KHR_dynamic_rendering_local_read); VK_EXT_rasterization_order_attachment_access orders overlapping triangles.

The other targets refuse the input with :class:`ColourAttachmentInputUnsupportedError`: WebGL 2 reports the feedback
loop as an error.
"""

from __future__ import annotations

import re

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .blend_sources import BLEND_SOURCE, colour_attachment
from .declaration_scopes import FreshNames
from .fragment_colour_outputs import _is_output
from .hub_types import call_name, iter_functions, type_from_node
from .rewrite import call, child_slot_list, clone, get_child, set_child

__all__ = [
    "ANNOTATION",
    "ColourAttachmentInputUnsupportedError",
    "lower_colour_attachment_inputs",
]

ANNOTATION = "colour_attachment_inputs"
_TEXTURE_PREFIXES = {"f": "", "i": "i", "u": "u"}

_CARRYING = frozenset({"metal", "cgl", "crossgl", ""})
_COLOUR = re.compile(r"gl_FragColor\d*|gl_FragData(?:\[\d+\])?")
_VECTORS = {"f": "vec4", "i": "ivec4", "u": "uvec4"}
_SHAPE_REASON = (
    "{target} output reads an attachment only as a scalar or vector, in a parameter of its own or in a structure that "
    "holds nothing but attachments"
)
_KEPT_STORES = (
    "Direct3D output stores such a colour in a rasterizer-ordered view, whose stores no later test or blending undoes, "
    "and this function {reason}"
)
# The outputs that decide after the shader ran whether its colour reaches the attachment.
_LATE_OUTPUTS = re.compile(
    r"gl_(FragDepth|FragStencil|SampleMask)\w*|SV_(Depth|Coverage|StencilRef)\w*", re.I
)
_REASONS = {
    "webgl": "WebGL has no framebuffer fetch",
}


class ColourAttachmentInputUnsupportedError(TranslationDiagnostic):
    """A fragment input that reads a colour attachment, which the target cannot read in the shader."""

    def __init__(self, target, function, name, semantic, reason=None):
        family = _family(target)
        self.missing_capabilities = (f"{family}.colour-attachment-input",)
        reason = reason or _REASONS.get(
            family, f"{target} has no colour attachment reads"
        )
        super().__init__(
            f"fragment function '{function}' reads colour attachment {semantic} through input '{name}' "
            f"(MSL programmable blending), but {reason}",
            target=target,
            code=f"{CODE_PREFIX}{family}-colour-attachment-input-unsupported",
        )


def _family(target):
    if target in {"directx", "hlsl", "dx11", "dx12", "d3d11", "d3d12"}:
        return "directx"
    if target in {"vulkan", "spirv"}:
        return "vulkan"
    if target in {"webgl", "essl"}:
        return "webgl"
    if target in {"opengl", "glsl"}:
        return "opengl"
    return target


def _colour_semantic(node):
    for attribute in getattr(node, "attributes", None) or []:
        name = str(getattr(attribute, "name", ""))
        if _COLOUR.fullmatch(name):
            return name
    semantic = getattr(node, "semantic", None)
    if semantic and _COLOUR.fullmatch(str(semantic)):
        return str(semantic)
    return None


def _struct_members(program):
    structs = {}
    for node in getattr(program, "structs", None) or []:
        if isinstance(node, A.StructNode):
            structs[node.name] = node.members
    stages = getattr(program, "stages", None) or {}
    for stage in stages.values() if isinstance(stages, dict) else stages:
        for node in getattr(stage, "local_structs", None) or []:
            if isinstance(node, A.StructNode):
                structs[node.name] = node.members
    return structs


def _fragment_entries(program):
    stages = getattr(program, "stages", None) or {}
    for key, stage in stages.items() if isinstance(stages, dict) else ():
        if "fragment" not in str(getattr(key, "value", key)).lower():
            continue
        if getattr(stage, "entry_point", None) is not None:
            yield stage, stage.entry_point
        for function in getattr(stage, "local_functions", None) or []:
            if any(
                str(getattr(attribute, "name", "")).lower() == "stage_entry"
                for attribute in getattr(function, "attributes", None) or []
            ):
                yield stage, function


def fragment_pixel():
    """The integer coordinates of the fragment's own pixel."""
    pixel = call("ivec2", [A.MemberAccessNode(A.IdentifierNode("gl_FragCoord"), "xy")])
    # Every pixel coordinate is an int, so no rule about conversions out of range applies.
    pixel.annotations["cgl_rule_exempt"] = True
    return pixel


def _attachment_index(semantic):
    digits = re.search(r"\d+", semantic)
    return int(digits.group()) if digits else 0


class _Reads:
    """The resources a program reads its colour attachments through: textures at the fragment's own pixel."""

    prefix, resource = "cgl_color_input", "sampler2D"

    def __init__(self, program):
        self.program = program
        self.resources = {}

    def read(self, value_type, semantic):
        """The attachment's value as ``value_type``, or None when a texel has no such type."""
        shape = type_from_node(value_type)
        prefix = _TEXTURE_PREFIXES.get(getattr(shape, "kind", None))
        if prefix is None:
            return None
        index = _attachment_index(semantic)
        resource_type = f"{prefix}{self.resource}"
        name = f"{self.prefix}_{index}"
        found = self.resources.setdefault(index, (name, resource_type))
        if found[1] != resource_type:
            return None
        texel = self.load(name)
        lanes = shape.lanes or 1
        return A.MemberAccessNode(texel, "xyzw"[:lanes]) if lanes < 4 else texel

    def load(self, name):
        return call(
            "texelFetch",
            [
                A.IdentifierNode(name),
                fragment_pixel(),
                A.LiteralNode(0, A.PrimitiveType("int")),
            ],
        )

    def attributes(self, index, resource_type):
        return []

    def declare(self):
        if not self.resources:
            return
        self.program.global_variables = [
            *(self.program.global_variables or []),
            *(
                A.VariableNode(
                    name,
                    A.NamedType(resource_type),
                    attributes=self.attributes(index, resource_type),
                )
                for index, (name, resource_type) in self.resources.items()
            ),
        ]
        self.program.annotations.setdefault(ANNOTATION, {}).update(
            {name: index for index, (name, _type) in sorted(self.resources.items())}
        )


class _SubpassReads(_Reads):
    """Vulkan input attachments."""

    resource = "subpassInput"

    def load(self, name):
        return call("subpassLoad", [A.IdentifierNode(name)])

    def attributes(self, index, resource_type):
        number = A.LiteralNode(index, A.PrimitiveType("int"))
        return [A.AttributeNode("input_attachment_index", [number])]


class _OrderedReads(_Reads):
    """Rasterizer-ordered views of the attachments that an entry point reads and writes."""

    prefix, resource = "cgl_color_attachment", "image2D"
    _FORMATS = {"": "rgba32f", "i": "rgba32i", "u": "rgba32ui"}

    def load(self, name):
        return call("imageLoad", [A.IdentifierNode(name), fragment_pixel()])

    def attributes(self, index, resource_type):
        texel_format = self._FORMATS[resource_type[: -len(self.resource)]]
        return [A.AttributeNode("rasterizer_ordered"), A.AttributeNode(texel_format)]


_READS = {
    "opengl": _Reads,
    "directx": _Reads,
    "vulkan": _SubpassReads,
    "slang": _SubpassReads,
}


def lower_colour_attachment_inputs(program, target) -> None:
    """Read the colour attachments of ``program``'s fragment inputs as ``target`` does, or refuse them."""
    target = str(target or "").lower()
    if target in _CARRYING or not isinstance(program, A.ShaderNode):
        return
    structs = _struct_members(program)
    family = _family(target)
    reads = _READS[family](program) if family in _READS else None
    ordered = _OrderedReads(program) if family == "directx" else None
    for stage, function in list(_fragment_entries(program)):
        inputs = [
            (parameter, _colour_slots(parameter, structs))
            for parameter in getattr(function, "parameters", None) or []
            if not _is_output(parameter)
        ]
        inputs = [
            (parameter, slots)
            for parameter, slots in inputs
            if any(semantic is not None for _member, _type, semantic in slots)
        ]
        if not inputs:
            continue
        stored = set()
        if ordered is not None:
            stored = _stored_attachments(stage, function, inputs, structs)
        prologue = []
        for parameter, slots in inputs:
            prologue += _read_input(
                target, function, parameter, slots, reads, ordered, stored
            )
        if stored:
            reason = _kept_stores(program, stage, function, structs, stored)
            if reason:
                reason = _KEPT_STORES.format(reason=reason)
                raise _unsupported(target, function, *inputs[0], reason)
            images = {index: ordered.resources[index][0] for index in stored}
            _ColourStores(program, stage, function, images, structs).write()
        dropped = {id(parameter) for parameter, _slots in inputs}
        function.parameters = [p for p in function.parameters if id(p) not in dropped]
        function.body.statements[0:0] = prologue
    for resources in (reads, ordered):
        if resources is not None:
            resources.declare()


def _stored_attachments(stage, function, inputs, structs):
    """The attachments that ``function`` reads and writes a colour of."""
    read = {
        _attachment_index(semantic)
        for _parameter, slots in inputs
        for _member, _type, semantic in slots
        if semantic is not None
    }
    written = {index for _member, _type, index in _colour_outputs(function, structs)}
    written.update(map(colour_attachment, _other_outputs(stage, function, structs)))
    return read & written


def _unsupported(target, function, parameter, slots, reason=None):
    member, _type, semantic = next(slot for slot in slots if slot[2] is not None)
    name = f"{parameter.name}.{member}" if member else parameter.name
    return ColourAttachmentInputUnsupportedError(
        target, function.name, name, semantic, reason
    )


def _read_input(target, function, parameter, slots, reads, ordered, stored):
    """The statements that declare ``parameter`` as a local variable holding the attachments' values."""
    local = A.IdentifierNode(parameter.name)
    whole, members = None, []
    for member, value_type, semantic in slots:
        value = None
        if semantic is not None and reads is not None:
            source = ordered if _attachment_index(semantic) in stored else reads
            value = source.read(value_type, semantic)
        if value is None:
            reason = _SHAPE_REASON.format(target=target) if reads else None
            failed = [(member, value_type, semantic)] if semantic else slots
            raise _unsupported(target, function, parameter, failed, reason)
        if member:
            members.append(A.AssignmentNode(A.MemberAccessNode(local, member), value))
        else:
            whole = value
    declared = A.VariableNode(parameter.name, parameter.param_type, initial_value=whole)
    return [declared, *members]


def _colour_slots(parameter, structs):
    """``(member or None, type, semantic or None)`` of the parameter itself or of each member of its structure."""
    semantic = _colour_semantic(parameter)
    if semantic is not None:
        return [(None, parameter.param_type, semantic)]
    return [
        (member.name, member.member_type, _colour_semantic(member))
        for member in structs.get(getattr(parameter.param_type, "name", None), ())
    ]


def _colour_outputs(function, structs):
    """``(member or None, type, attachment or None)`` of what the fragment entry ``function`` returns."""
    returned = function.return_type
    index = colour_attachment(function)
    if index is not None or getattr(type_from_node(returned), "kind", None) in _VECTORS:
        return [(None, returned, index or 0)]
    return [
        (member.name, member.member_type, colour_attachment(member))
        for member in structs.get(getattr(returned, "name", None), ())
    ]


def _other_outputs(stage, function, structs):
    """The outputs of ``function`` that it does not return: ``out`` parameters and variables of the stage."""
    outputs = []
    for node in (
        *(getattr(stage, "local_variables", None) or ()),
        *function.parameters,
    ):
        if _is_output(node):
            node_type = getattr(node, "param_type", None) or node.var_type
            outputs += structs.get(getattr(node_type, "name", None), [node])
    return outputs


def _kept_stores(program, stage, function, structs, stored):
    """Why the colours that ``function`` writes to ``stored`` cannot be stores of its own, or ``None``."""
    others = _other_outputs(stage, function, structs)
    if stored & set(map(colour_attachment, others)):
        return "writes the attachment through a variable that it does not return"
    if _discards(program, function):
        return "discards fragments"
    returned = structs.get(getattr(function.return_type, "name", None), ())
    for output in (function, *returned, *others):
        if getattr(output, "annotations", {}).get(BLEND_SOURCE, (0, 0))[1] != 0:
            return "gives blending a second colour"
        for attribute in getattr(output, "attributes", None) or []:
            if _LATE_OUTPUTS.fullmatch(str(attribute.name)):
                return "writes the depth, the stencil value or the coverage"
    return None


def _discards(program, function):
    """Whether ``function`` or a function that it calls discards the fragment."""
    overloads = {}
    for other in iter_functions(program):
        overloads.setdefault(other.name, []).append(other)
    reached, pending = set(), [function]
    while pending:
        current = pending.pop()
        if id(current) in reached:
            continue
        reached.add(id(current))
        for node in current.body.walk() if current.body is not None else ():
            name = call_name(node) if isinstance(node, A.FunctionCallNode) else None
            pending += overloads.get(name, ())
            if "discard" in (name, getattr(node, "name", None)):
                return True
    return False


class _ColourStores:
    """Stores the colours of a fragment entry's ``images`` where it returns them, and returns the other outputs."""

    def __init__(self, program, stage, function, images, structs):
        self.program, self.stage, self.function = program, stage, function
        self.names = FreshNames(program)
        self.returned = function.return_type
        self.stored, self.kept = [], []
        for member, value_type, index in _colour_outputs(function, structs):
            if index in images:
                self.stored.append((member, value_type, images[index]))
            else:
                self.kept.append(member)
        self.members = structs.get(getattr(self.returned, "name", None), ())

    def write(self):
        function = self.function
        self.rest = A.PrimitiveType("void")
        if self.kept:
            name = self.names.fresh(f"{self.returned.name}_kept")
            members = [
                clone(member) for member in self.members if member.name in self.kept
            ]
            self.program.structs = [
                *self.program.structs,
                A.StructNode(name, members),
            ]
            self.rest = A.NamedType(name)
        self._returns(function.body)
        function.return_type = self.rest
        function.attributes = [
            attribute
            for attribute in function.attributes or []
            if colour_attachment(A.VariableNode("", None, attributes=[attribute]))
            is None
        ]
        tests_first = [A.AttributeNode("early_fragment_tests")]
        self.stage.layout_qualifiers = [
            *(self.stage.layout_qualifiers or []),
            A.LayoutQualifierNode(tests_first, "in"),
        ]

    def _returns(self, holder):
        # From the end, so that the statements that replace a return do not move the slots still to be read.
        for field, key in reversed(child_slot_list(holder)):
            node = get_child(holder, field, key)
            if isinstance(node, A.ReturnNode):
                statements = self._stores(node.value)
                if isinstance(holder, A.BlockNode) and field == "statements":
                    holder.statements[key : key + 1] = statements
                else:
                    set_child(holder, field, key, A.BlockNode(statements))
            elif not isinstance(node, A.ExpressionNode):
                self._returns(node)

    def _stores(self, value):
        """The statements that replace ``return value;``."""
        output = A.IdentifierNode(self.names.fresh("cgl_output"))
        statements = [A.VariableNode(output.name, self.returned, initial_value=value)]
        for member, value_type, image in self.stored:
            colour = A.MemberAccessNode(output, member) if member else output
            shape = type_from_node(value_type)
            texel = call(
                _VECTORS[shape.kind],
                [colour, *(_zero() for _ in range(4 - (shape.lanes or 1)))],
            )
            store = [A.IdentifierNode(image), fragment_pixel(), texel]
            statements.append(A.ExpressionStatementNode(call("imageStore", store)))
        if not self.kept:
            return [*statements, A.ReturnNode()]
        rest = A.IdentifierNode(self.names.fresh("cgl_kept"))
        statements.append(A.VariableNode(rest.name, self.rest))
        statements += [
            A.AssignmentNode(
                A.MemberAccessNode(rest, member), A.MemberAccessNode(output, member)
            )
            for member in self.kept
        ]
        return [*statements, A.ReturnNode(rest)]


def _zero():
    return A.LiteralNode(0, A.PrimitiveType("int"))
