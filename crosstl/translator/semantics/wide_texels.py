"""Operations on images of 64-bit integers where those are pairs of words (:mod:`.wide_integers`).

naga knows the texel format ``r64uint`` and the scalar ``u64``. The generator turns the pair into a ``u64`` and back
beside each texture call (``wgsl_wide_texels``), so ``imageLoad`` of a ``u64image2D`` returns the pair here, and
``imageStore`` and the atomic operations take one. naga has only the minimum and the maximum as atomic operations of
these images, and no signed format; the others are refused.
"""

from __future__ import annotations

from .. import ast as A
from ..wide_image_types import wide_image_kind
from .hub_types import call_name
from .image_atomic_formats import named_resource_type
from .rewrite import is_pure

__all__ = ["wide_texel_call"]

_ATOMICS = frozenset({"imageAtomicMax", "imageAtomicMin"})
_OPERATIONS = frozenset({"imageLoad", "imageStore", *_ATOMICS})


def _image_kind(legalizer, node):
    declared = legalizer.scope.node_type(node)
    named = named_resource_type(declared, _WideNames)
    return wide_image_kind(named.name) if named is not None else None


class _WideNames:
    """The names of images of 64-bit integers, as a pattern has them."""

    fullmatch = staticmethod(wide_image_kind)


def wide_texel_call(legalizer, node, structure, pair, wide):
    """The call ``node`` on an image of 64-bit integers with pairs for its values, or ``None`` for any other call.

    ``structure`` names the vector of four pairs, ``pair`` writes a constant one and ``wide`` is the type ``uint64``.
    """
    name = call_name(node)
    arguments = list(node.arguments or [])
    if legalizer.target != "wgsl" or name not in _OPERATIONS or not arguments:
        return None
    kind = _image_kind(legalizer, arguments[0])
    if kind is None:
        return None
    if kind != "u64":
        legalizer.refuse("an image of signed 64-bit integers", node)
    if len(arguments) != (2 if name == "imageLoad" else 3):
        legalizer.refuse(f"'{name}' with {len(arguments)} arguments", node)
    arguments[1] = legalizer.visit(arguments[1])
    if name == "imageLoad":
        load = legalizer.with_arguments(node, arguments)
        return A.FunctionCallNode(
            A.IdentifierNode(structure), [load, pair(0), pair(0), pair(1)]
        )
    value = legalizer.scope.infer(arguments[2])
    if value is not None and value.lanes > 1:
        texel = legalizer.take(arguments[2], wide.with_lanes(value.lanes))
        lanes = list(getattr(texel, "arguments", None) or [])
        if call_name(texel) == structure and all(map(is_pure, lanes[1:])):
            arguments[2] = lanes[0]
        else:
            arguments[2] = A.MemberAccessNode(texel, "x")
    else:
        arguments[2] = legalizer.take(arguments[2], wide)
    return legalizer.with_arguments(node, arguments)
