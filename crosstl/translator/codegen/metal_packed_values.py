"""Metal variables and parameters of packed vectors: ``packed_float3 v[2]``, ``thread packed_float3* p``.

CrossGL marks them ``@packed`` (:mod:`crosstl.translator.semantics.packed_locals`). Their declarations here name the
packed type again, because MSL converts neither ``thread packed_float3*`` to ``thread float3*`` nor an array.
"""

from __future__ import annotations

import re

from .buffer_member_layout import member_is_packed

__all__ = ["packed_declaration"]

_VECTOR = re.compile(
    r"(?<![\w:])(?:metal::)?((?:float|half|int|uint|short|ushort|char|uchar|long|ulong|bfloat)[234])\b"
)


def packed_declaration(node, text):
    """``text``, which declares ``node`` or its type, with packed vectors where ``node`` is marked ``@packed``."""
    if node is None or not member_is_packed(node):
        return text
    return _VECTOR.sub(r"packed_\1", text, count=1)
