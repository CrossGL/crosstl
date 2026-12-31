"""Multisampled storage images that a program only reads, as multisampled textures.

GLSL's ``readonly image2DMS`` and HLSL's ``RWTexture2DMS`` load one sample of a pixel. WebGPU's storage textures and
the images of OpenGL ES have a single sample, but both read multisampled textures: a load of the same pixel and
sample has the same value. :func:`read_multisampled_images` declares such an image as ``sampler2DMS`` and rewrites its
loads and queries. The host binds the same texture for sampling instead of storage. OpenGL ES numbers its image units
and texture units apart, so an image whose number another texture has gets the next free unit.

A program that writes to a sample stays refused, and so does an array of multisampled images in WGSL, which has no
such texture.
"""

from __future__ import annotations

import re

from .. import ast as A
from ..refusals import WGSLRefusal
from ..validation import (
    IMAGE_FORMAT_METADATA_NAMES,
    RESOURCE_ACCESS_METADATA_NAMES,
    STORAGE_IMAGE_QUALIFIER_NAMES,
)
from .hub_types import call_name
from .rewrite import iter_subtree_nodes
from .scoped_walk import ScopedWalker
from .texture_float_operands import resource_type_name
from .webgl_sampler_arrays import array_size

__all__ = ["read_multisampled_images"]

_WGSL_TARGETS = frozenset({"wgsl", "webgpu"})
_WGSL_TYPES = {f"{kind}image2DMS": f"{kind}sampler2DMS" for kind in ("", "i", "u")}
_ES_TYPES = {
    **_WGSL_TYPES,
    **{f"{kind}image2DMSArray": f"{kind}sampler2DMSArray" for kind in ("", "i", "u")},
}
_READS = {
    "imageLoad": "texelFetch",
    "imageSize": "textureSize",
    "imageSamples": "textureSamples",
    "textureSize": "textureSize",
    "textureSamples": "textureSamples",
}
_REGISTER = re.compile(r"[ut](\d+)")
_TEXTURES = ("sampler", "isampler", "usampler", "texture", "itexture", "utexture")
_STORAGE_MARKS = (
    IMAGE_FORMAT_METADATA_NAMES
    | frozenset(RESOURCE_ACCESS_METADATA_NAMES)
    | STORAGE_IMAGE_QUALIFIER_NAMES
    | {"format", "texel"}
)


class _Uses(ScopedWalker):
    """The reads of the program's multisampled images, and the first built-in call that does more than read one."""

    def __init__(self, program, types):
        super().__init__(program)
        self.types = types
        self.reads = []
        self.writer = None

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode) or not node.arguments:
            return
        name = call_name(node)
        if name in self.scope.functions:
            return
        image = resource_type_name(self.scope.node_type(node.arguments[0]))
        if image not in self.types:
            return
        if name in _READS:
            self.reads.append(node)
        elif self.writer is None:
            self.writer = name


def _without_storage_marks(node, field):
    marks = getattr(node, field, None)
    if marks:
        setattr(
            node,
            field,
            [
                mark
                for mark in marks
                if str(getattr(mark, "name", mark)).lower() not in _STORAGE_MARKS
            ],
        )


def _declarations(program):
    """Every variable, parameter and structure member of ``program`` with the field that holds its type."""
    fields = {
        A.VariableNode: "var_type",
        A.ParameterNode: "param_type",
        A.StructMemberNode: "member_type",
    }
    for node in iter_subtree_nodes(program):
        field = fields.get(type(node))
        if field is not None:
            yield node, getattr(node, field, None)


def _unit(node):
    """The attribute that numbers the resource ``node``, and the number: of ``@binding(3)`` and ``@register(u3)``."""
    for attribute in getattr(node, "attributes", None) or []:
        if str(attribute.name).lower() not in ("binding", "register"):
            continue
        for argument in attribute.arguments or []:
            number = getattr(argument, "value", None)
            if isinstance(number, int):
                return attribute, number
            register = _REGISTER.fullmatch(str(getattr(argument, "name", "")))
            if register:
                return attribute, int(register.group(1))
    return None, None


def _span(node, number):
    size = array_size(node.var_type) if isinstance(node.var_type, A.ArrayType) else 1
    return range(number, number + (size or 1))


def _take_texture_units(program, images):
    """Number the images of an OpenGL ES program among its textures; one without a number gets a free unit."""
    chosen = {id(node) for node, _declared in images}
    taken = set()
    for node, declared in _declarations(program):
        name = str(resource_type_name(declared) or "").lower()
        if id(node) in chosen or not name.startswith(_TEXTURES):
            continue
        attribute, number = _unit(node)
        if attribute is not None and isinstance(node, A.VariableNode):
            taken.update(_span(node, number))
    for node, _declared in images:
        attribute, number = _unit(node)
        if attribute is None or not isinstance(node, A.VariableNode):
            continue
        units = _span(node, number)
        if taken.intersection(units):
            node.attributes = [
                other for other in node.attributes if other is not attribute
            ]
            continue
        taken.update(units)
        if str(attribute.name).lower() == "register":
            attribute.arguments = [
                (
                    A.IdentifierNode(f"t{number}")
                    if _REGISTER.fullmatch(str(getattr(argument, "name", "")))
                    else argument
                )
                for argument in attribute.arguments
            ]


def read_multisampled_images(program, target) -> None:
    """Declare the multisampled images that ``program`` only reads as textures, for WGSL and OpenGL ES."""
    wgsl = target in _WGSL_TARGETS
    if not wgsl and target != "gles":
        return
    types = _WGSL_TYPES if wgsl else _ES_TYPES
    images = [
        (node, declared)
        for node, declared in _declarations(program)
        if resource_type_name(declared) in types
    ]
    if not images:
        return
    uses = _Uses(program, types)
    uses.run_program()
    if uses.writer is not None:
        if wgsl:
            raise WGSLRefusal(
                f"'{uses.writer}' on the multisampled image needs a storage texture with several samples, and "
                "WebGPU's storage textures have one; an image that is only read becomes a multisampled texture"
            )
        return
    if not wgsl:
        _take_texture_units(program, images)
    for node, declared in images:
        while isinstance(declared, A.ArrayType):
            declared = declared.element_type
        declared.name = types[declared.name]
        _without_storage_marks(node, "attributes")
        _without_storage_marks(node, "qualifiers")
    for node in uses.reads:
        node.function = A.IdentifierNode(_READS[call_name(node)])
