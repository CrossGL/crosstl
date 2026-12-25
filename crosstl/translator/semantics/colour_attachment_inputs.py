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

The other targets refuse the input with :class:`ColourAttachmentInputUnsupportedError`: Direct3D cannot bind one
resource as a render target and a shader resource, WebGL 2 reports that feedback loop as an error, and Vulkan reads
attachments through input attachments that the render pass must declare.
"""

from __future__ import annotations

import re

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .hub_types import type_from_node
from .rewrite import call

__all__ = [
    "ANNOTATION",
    "ColourAttachmentInputUnsupportedError",
    "lower_colour_attachment_inputs",
]

ANNOTATION = "colour_attachment_inputs"
_TEXTURE_PREFIXES = {"f": "", "i": "i", "u": "u"}

_CARRYING = frozenset({"metal", "cgl", "crossgl", ""})
_COLOUR = re.compile(r"gl_FragColor\d*|gl_FragData(?:\[\d+\])?")
_OUTPUT_QUALIFIERS = frozenset({"out", "inout"})
_REASONS = {
    "directx": (
        "Direct3D pixel shaders cannot read a render target (there is no framebuffer fetch)"
    ),
    "vulkan": (
        "Vulkan reads earlier subpasses only through input attachments its render pass declares"
    ),
    "opengl": (
        "OpenGL output reads an attachment only as a scalar or vector, in a parameter of its own or in a "
        "structure that holds nothing but attachments"
    ),
    "webgl": "WebGL has no framebuffer fetch",
}


class ColourAttachmentInputUnsupportedError(TranslationDiagnostic):
    """A fragment input that reads a colour attachment, which the target cannot read in the shader."""

    def __init__(self, target, function, name, semantic):
        family = _family(target)
        self.missing_capabilities = (f"{family}.colour-attachment-input",)
        reason = _REASONS.get(family, f"{target} has no colour attachment reads")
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
            yield stage.entry_point
        for function in getattr(stage, "local_functions", None) or []:
            if any(
                str(getattr(attribute, "name", "")).lower() == "stage_entry"
                for attribute in getattr(function, "attributes", None) or []
            ):
                yield function


def _is_input(parameter):
    qualifiers = {str(q).lower() for q in getattr(parameter, "qualifiers", None) or []}
    return not qualifiers & _OUTPUT_QUALIFIERS


def _attachment_index(semantic):
    digits = re.search(r"\d+", semantic)
    return int(digits.group()) if digits else 0


class _OpenGLReads:
    """The textures an OpenGL program reads its colour attachments through."""

    def __init__(self, program):
        self.program = program
        self.textures = {}

    def read(self, value_type, semantic):
        """The attachment's value as ``value_type``, or None when a texel has no such type."""
        shape = type_from_node(value_type)
        prefix = _TEXTURE_PREFIXES.get(getattr(shape, "kind", None))
        if prefix is None:
            return None
        index = _attachment_index(semantic)
        texture_type = f"{prefix}sampler2D"
        name = f"cgl_color_input_{index}"
        if self.textures.setdefault(index, (name, texture_type))[1] != texture_type:
            return None
        pixel = call(
            "ivec2", [A.MemberAccessNode(A.IdentifierNode("gl_FragCoord"), "xy")]
        )
        # Every pixel coordinate is an int, so no rule about conversions out of range applies.
        pixel.annotations["cgl_rule_exempt"] = True
        texel = call(
            "texelFetch",
            [
                A.IdentifierNode(name),
                pixel,
                A.LiteralNode(0, A.PrimitiveType("int")),
            ],
        )
        lanes = shape.lanes or 1
        if lanes < 4:
            texel = A.MemberAccessNode(texel, "xyzw"[:lanes])
        return texel

    def declare(self):
        if not self.textures:
            return
        self.program.global_variables = [
            *(self.program.global_variables or []),
            *(
                A.VariableNode(name, A.NamedType(texture_type))
                for name, texture_type in self.textures.values()
            ),
        ]
        self.program.annotations[ANNOTATION] = {
            name: index for index, (name, _type) in sorted(self.textures.items())
        }


def lower_colour_attachment_inputs(program, target) -> None:
    """Read the colour attachments of ``program``'s fragment inputs as ``target`` does, or refuse them."""
    target = str(target or "").lower()
    if target in _CARRYING or not isinstance(program, A.ShaderNode):
        return
    structs = _struct_members(program)
    reads = _OpenGLReads(program) if _family(target) == "opengl" else None
    for function in _fragment_entries(program):
        kept, prologue = [], []
        for parameter in getattr(function, "parameters", None) or []:
            slots = _colour_slots(parameter, structs) if _is_input(parameter) else []
            coloured = [slot for slot in slots if slot[2] is not None]
            if not coloured:
                kept.append(parameter)
                continue
            local = A.IdentifierNode(parameter.name)
            assignments = []
            for member, value_type, semantic in slots:
                value = (
                    reads.read(value_type, semantic)
                    if reads is not None and semantic is not None
                    else None
                )
                if value is None:
                    member, _type, semantic = (
                        (member, value_type, semantic) if semantic else coloured[0]
                    )
                    raise ColourAttachmentInputUnsupportedError(
                        target,
                        function.name,
                        f"{parameter.name}.{member}" if member else parameter.name,
                        semantic,
                    )
                place = A.MemberAccessNode(local, member) if member else None
                assignments.append((place, value))
            whole = [value for place, value in assignments if place is None]
            prologue.append(
                A.VariableNode(
                    parameter.name,
                    parameter.param_type,
                    initial_value=(whole or [None])[0],
                )
            )
            prologue.extend(
                A.AssignmentNode(place, value)
                for place, value in assignments
                if place is not None
            )
        if prologue:
            function.parameters = kept
            function.body.statements[0:0] = prologue
    if reads is not None:
        reads.declare()


def _colour_slots(parameter, structs):
    """``(member or None, type, semantic or None)`` of the parameter itself or of each member of its structure."""
    semantic = _colour_semantic(parameter)
    if semantic is not None:
        return [(None, parameter.param_type, semantic)]
    type_name = getattr(getattr(parameter, "param_type", None), "name", None)
    return [
        (member.name, member.member_type, _colour_semantic(member))
        for member in structs.get(type_name, ())
    ]
