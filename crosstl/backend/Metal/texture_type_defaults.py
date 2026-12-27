"""The access argument a Metal texture type leaves out.

``texture2d<float>`` and ``texture2d<float, access::sample>`` name one type, since every texture template declares a
default for its access parameter (MSL 3.2 section 2.9): ``access::sample``, and ``access::read`` for multisampled
textures and texture buffers. Template argument deduction compares type spellings, so it compares them without a
default that is written out.
"""

from __future__ import annotations

import re

__all__ = ["without_default_texture_access"]

_TEXTURE_WITH_ACCESS = re.compile(
    r"(?P<head>(?:metal\s*::\s*)?(?P<name>(?:texture|depth)\w+)\s*<[^<>,]+?)\s*,\s*"
    r"(?:metal\s*::\s*)?access\s*::\s*(?P<access>\w+)\s*>"
)


def without_default_texture_access(type_text: str) -> str:
    """``type_text`` without the access argument of a texture type that writes its default out."""
    matched = _TEXTURE_WITH_ACCESS.fullmatch(type_text)
    if matched is None:
        return type_text
    name = matched["name"]
    reads = "_ms" in name or name == "texture_buffer"
    if matched["access"] != ("read" if reads else "sample"):
        return type_text
    return f"{matched['head']}>"
