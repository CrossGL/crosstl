"""Interpolation qualifiers of stage inputs and outputs in the one form the generators read.

CrossGL writes ``centroid vec2 uv @ TexCoord0`` and ``vec2 uv @ TexCoord0 @ centroid`` for the same input, and HLSL
and Slang say ``nointerpolation`` where GLSL says ``flat``. The Slang importer writes the first form. A parameter then
keeps the word in its qualifier list, which the SPIR-V, WGSL and Rust generators did not read, so the input was
interpolated; a structure member gets it as its first attribute, which generators took for its semantic, so its
location changed too.

:func:`canonicalize_interpolation_qualifiers` turns the qualifiers of structure members and entry point parameters into
the attributes ``flat``, ``smooth``, ``noperspective``, ``centroid`` and ``sample``, after the semantic.
"""

from __future__ import annotations

from .. import ast as A

__all__ = ["canonicalize_interpolation_qualifiers"]

_CANONICAL = {
    "flat": ("flat",),
    "nointerpolation": ("flat",),
    "smooth": ("smooth",),
    "linear": ("smooth",),
    "noperspective": ("noperspective",),
    "centroid": ("centroid",),
    "sample": ("sample",),
    "linear_centroid": ("centroid",),
    "linear_sample": ("sample",),
    "linear_noperspective": ("noperspective",),
    "linear_noperspective_centroid": ("noperspective", "centroid"),
}
_KEEPING_TARGETS = frozenset({"", "cgl", "crossgl"})


def _canonical(name):
    return _CANONICAL.get(str(name).lower())


def _canonicalize(declaration):
    attributes = list(getattr(declaration, "attributes", None) or [])
    qualifiers = list(getattr(declaration, "qualifiers", None) or [])
    names = [name for name in qualifiers if _canonical(name)]
    names += [
        attribute.name
        for attribute in attributes
        if _canonical(attribute.name) and not attribute.arguments
    ]
    if not names:
        return
    written = dict.fromkeys(part for name in names for part in _canonical(name))
    if "noperspective" in written:
        # ``linear noperspective`` is one mode in HLSL.
        written.pop("smooth", None)
    declaration.attributes = [
        attribute
        for attribute in attributes
        if not _canonical(attribute.name) or attribute.arguments
    ] + [A.AttributeNode(name) for name in written]
    if qualifiers:
        declaration.qualifiers = [name for name in qualifiers if not _canonical(name)]


def canonicalize_interpolation_qualifiers(program, target) -> None:
    """Rewrite the interpolation qualifiers of ``program`` in place for ``target``."""
    if str(target or "").lower() in _KEEPING_TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return
    for struct in program.structs:
        for member in getattr(struct, "members", None) or []:
            _canonicalize(member)
    for stage in program.stages.values():
        entry = getattr(stage, "entry_point", None)
        for parameter in getattr(entry, "parameters", None) or []:
            _canonicalize(parameter)
