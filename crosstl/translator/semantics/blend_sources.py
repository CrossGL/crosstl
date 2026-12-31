"""Two fragment outputs that dual-source blending combines on one colour attachment.

GLSL, Vulkan and Metal give both outputs attachment 0 and tell them apart by an index (``layout(location = 0, index =
1)``, ``Index 1``, ``[[color(0), index(1)]]``), which CrossGL writes ``@location(0) @index(1)``. Direct3D has no index:
with a ``SRC1`` blend factor, the output merger reads the second source from ``SV_Target1`` (Direct3D 11.3 functional
specification section 17.6). HLSL output gave both outputs ``SV_Target0`` and refused them as a conflict.

:func:`place_blend_sources` finds the outputs with an ``@index`` among a fragment entry point's outputs and

- writes the attachment of each as ``@location(N)``, also where it was ``gl_FragColor`` or ``gl_FragData[N]``, because
  GLSL accepts an ``index`` only beside a ``location``;
- for HLSL, moves the second source to location 1 and keeps the index as an annotation, :data:`BLEND_SOURCE`, from
  which HLSL output writes ``[[vk::location(0), vk::index(1)]]`` for DXC's SPIR-V output.

Direct3D blends two sources on render target 0 alone. A second source on another attachment, or beside an output at
location 1, is refused with :class:`BlendSourceUnsupportedError`.
"""

from __future__ import annotations

import re

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .fragment_colour_outputs import _is_output, _stage_name, _stages, _type_name
from .hub_types import iter_structs

__all__ = [
    "BLEND_SOURCE",
    "SHARED_BLEND_SOURCE",
    "BlendSourceUnsupportedError",
    "colour_attachment",
    "place_blend_sources",
]

BLEND_SOURCE = "blend_source"
# An output that is the second source in some variants and colour attachment 1 in others (:mod:`.optional_outputs`).
SHARED_BLEND_SOURCE = "shared_blend_source"

_COLOUR = re.compile(
    r"(?:gl_FragColor|gl_FragData\[?|SV_Target)(\d*)\]?", re.IGNORECASE
)
_HLSL = frozenset({"directx", "hlsl"})
_WGSL = frozenset({"wgsl"})
_CROSSGL = frozenset({"", "cgl", "crossgl"})


class BlendSourceUnsupportedError(TranslationDiagnostic):
    """A second blend source that Direct3D cannot place."""

    def __init__(self, name, reason, target):
        self.missing_capabilities = (f"{target}.second-blend-source",)
        super().__init__(
            f"fragment output '{name}' is a second blend source, which {reason}",
            target=target,
            code=f"{CODE_PREFIX}{target}-blend-source-unsupported",
        )


def _literal(attribute):
    arguments = getattr(attribute, "arguments", None) or []
    value = getattr(arguments[0], "value", None) if len(arguments) == 1 else None
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _attribute(node, name):
    for attribute in getattr(node, "attributes", None) or []:
        if str(getattr(attribute, "name", "")).lower() == name:
            return attribute
    return None


def _colour_attachment(attribute):
    match = _COLOUR.fullmatch(str(getattr(attribute, "name", "") or ""))
    if match is None:
        return None
    index = _literal(attribute)
    return index if index is not None else int(match.group(1) or 0)


def colour_attachment(node):
    """The colour attachment that the fragment output ``node`` names, or ``None``."""
    location = _attribute(node, "location")
    if location is not None:
        return _literal(location)
    for attribute in getattr(node, "attributes", None) or []:
        attachment = _colour_attachment(attribute)
        if attachment is not None:
            return attachment
    return None


def _place(node, location):
    node.attributes = [
        attribute
        for attribute in node.attributes
        if str(attribute.name).lower() != "location"
        and _colour_attachment(attribute) is None
    ]
    node.attributes.insert(
        0,
        A.AttributeNode("location", [A.LiteralNode(location, A.PrimitiveType("int"))]),
    )


def _outputs(program):
    """The nodes of each fragment entry point's outputs, one list for each entry point."""
    structs = {struct.name: struct for struct in iter_structs(program)}
    for key, stage in _stages(program):
        function = getattr(stage, "entry_point", None)
        if function is None or _stage_name(key, stage) != "fragment":
            continue
        outputs = [
            variable
            for variable in getattr(stage, "local_variables", None) or []
            if _attribute(variable, "output") is not None or _is_output(variable)
        ]
        values = [(function, function.return_type)]
        values.extend(
            (parameter, parameter.param_type)
            for parameter in function.parameters or []
            if _is_output(parameter)
        )
        for node, type_node in values:
            struct = structs.get(_type_name(type_node))
            outputs.extend([node] if struct is None else struct.members or [])
        yield outputs


def place_blend_sources(program, target):
    """Place the outputs of ``program`` that carry a blend source index for ``target``, in place."""
    target = str(target or "").lower()
    if target in _CROSSGL or not isinstance(program, A.ShaderNode):
        return
    for outputs in _outputs(program):
        sources = []
        for node in outputs:
            source = _literal(_attribute(node, "index"))
            attachment = colour_attachment(node)
            if source is not None and attachment is not None:
                sources.append((node, attachment, source))
        for node, attachment, source in sources:
            _place(node, attachment)
        if target in _HLSL:
            _number_render_targets(outputs, sources, target)
        elif target in _WGSL and any(source for _, _, source in sources):
            _refuse_other_attachments(outputs, sources, target)


def _refuse_other_attachments(outputs, sources, target):
    """WGSL: a structure with ``@blend_src`` has no other ``@location``."""
    second, attachment = next(
        (node, attachment) for node, attachment, source in sources if source
    )
    for other in outputs:
        # An output of the same attachment without an index is its first source.
        if colour_attachment(other) not in (None, attachment):
            raise BlendSourceUnsupportedError(
                second.name,
                f"WGSL has only without an output for another attachment, as '{other.name}' is",
                target,
            )


def _number_render_targets(outputs, sources, target):
    placed = {id(node) for node, _, _ in sources}
    for node, attachment, source in sources:
        node.attributes.remove(_attribute(node, "index"))
        node.add_annotation(BLEND_SOURCE, (attachment, source))
        if source == 0:
            continue
        if attachment != 0 or source != 1:
            raise BlendSourceUnsupportedError(
                node.name, "Direct3D reads only for render target 0", target
            )
        for other in outputs:
            if id(other) not in placed and colour_attachment(other) == 1:
                raise BlendSourceUnsupportedError(
                    node.name,
                    f"Direct3D reads from render target 1, where '{other.name}' is",
                    target,
                )
        _place(node, 1)
