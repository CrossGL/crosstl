"""Imageblocks and pixel storage formats on targets without them.

An imageblock is the memory Apple's tile-based GPUs keep for the pixels of one tile. A Metal tile function reads and
writes it through an ``imageblock<T>`` argument, and a fragment function through structures marked
``@imageblock_data`` (Metal Shading Language Specification, "Imageblocks"). No other target gives a shader that
memory: a storage image is loaded and stored for real, is bound by the host and keeps its contents after the render
pass, so writing one in its place would change what the program needs from its host.

``@pixel_format(rgba8unorm)`` on a structure member is MSL's pixel data type, which packs the value into the format's
bits; the other targets have no structure member with that storage.

:func:`refuse_imageblocks` refuses both with :class:`ImageblockUnsupportedError`.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .declared_types import _nodes, entry_dropped_function_ids

__all__ = ["ImageblockUnsupportedError", "refuse_imageblocks"]

_CARRYING = frozenset({"metal", "cgl", "crossgl", ""})


class ImageblockUnsupportedError(TranslationDiagnostic):
    """A program that uses Metal tile memory, or a pixel storage format, for a target that has neither."""

    def __init__(self, target, reason, source_location=None):
        self.source_location = source_location
        self.missing_capabilities = (f"{target}.imageblock",)
        super().__init__(
            reason,
            target=target,
            code=f"{CODE_PREFIX}imageblock-unsupported",
        )


def _attribute_names(node):
    return {
        str(getattr(attribute, "name", "") or "").lower()
        for attribute in getattr(node, "attributes", None) or ()
    }


def refuse_imageblocks(program, target, entry_point=None):
    """Raise :class:`ImageblockUnsupportedError` for tile memory or a pixel storage format ``target`` lacks."""
    target = str(target or "").lower()
    if target in _CARRYING or not isinstance(program, A.ShaderNode):
        return
    dropped = entry_dropped_function_ids(program, entry_point)
    for node in _nodes(program, dropped):
        name = getattr(node, "name", None)
        location = getattr(node, "source_location", None)
        if isinstance(node, A.NamedType) and name == "imageblock":
            raise ImageblockUnsupportedError(
                target,
                "the program reads or writes an imageblock, the tile memory of Metal's tile functions, which "
                f"{target} has no form of",
                location,
            )
        attributes = _attribute_names(node)
        if "imageblock_data" in attributes:
            raise ImageblockUnsupportedError(
                target,
                f"'{name}' is imageblock data, the tile memory Metal keeps between the draws of a render pass, "
                f"which {target} has no form of",
                location,
            )
        if "pixel_format" in attributes:
            raise ImageblockUnsupportedError(
                target,
                f"structure member '{name}' is stored in a pixel data type of Metal (@pixel_format), which "
                f"{target} has no structure member for",
                location,
            )
