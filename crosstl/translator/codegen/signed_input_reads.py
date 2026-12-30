"""How HLSL, Metal and Slang entry points read GLSL's ``int`` stage inputs by name.

GLSL declares its indices ``int`` (GLSL 4.60 section 7.1, GL_KHR_vulkan_glsl, GL_EXT_multiview), and CrossGL does as
well. Direct3D's system values for them (``SV_VertexID``, ``SV_SampleIndex``) and Metal's attributes (``[[vertex_id]]``)
are ``uint``. The entry point's ``uint`` parameter was read as it is, so ``gl_VertexIndex - 3`` was a large number for
the first three vertices, and ``gl_VertexIndex > -1`` was false.

A read converts the parameter to ``int``. The values are below 2^31, so the conversion is exact, and a read that is a
whole subscript (``positions[gl_VertexIndex]``) or is converted itself (``float(gl_VertexIndex)``) needs none.
"""

import re

from ..ast import IdentifierNode, VariableNode

__all__ = ["SIGNED_INPUTS", "signed_input_read", "plain_signed_input"]

SIGNED_INPUTS = frozenset(
    "gl_VertexID gl_InstanceID gl_VertexIndex gl_InstanceIndex gl_BaseInstance gl_DrawID gl_ViewIndex gl_PrimitiveID "
    "gl_PrimitiveIDIn gl_InvocationID gl_SampleID gl_Layer gl_ViewportIndex".split()
)

_READ = re.compile(r"int\(([\w.]+)\)")


def signed_input_read(parameter):
    """The ``int`` value of the input that ``parameter`` delivers as ``uint``."""
    return f"int({parameter})"


def plain_signed_input(node, code):
    """``code``, the text of ``node``, without the conversion when ``node`` only names an input.

    For places where the value alone counts: subscripts and conversions.
    """
    if isinstance(node, (IdentifierNode, VariableNode)) and node.name in SIGNED_INPUTS:
        match = _READ.fullmatch(code)
        if match is not None:
            return match.group(1)
    return code
