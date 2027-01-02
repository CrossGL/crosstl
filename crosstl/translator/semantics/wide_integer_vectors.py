"""Vectors of 64-bit integers for :mod:`.wide_integers`: a structure of pairs, and helpers that work lane by lane.

``ulong4`` becomes ``cgl_wide_vec4``, with one ``uvec2`` pair for each of ``x``, ``y``, ``z`` and ``w``. A vector of
three takes the place of four as the element of an array or a buffer, so its elements are structures ``cgl_wide_slot3``
with a fourth, unused pair behind the vector ``value``. The lane form of a scalar helper takes and returns the vectors of
the scalar's types and is generated from the scalar's signature.
"""

from __future__ import annotations

import re

from .wide_integer_helpers import HELPERS, PREFIX

__all__ = [
    "SLOT",
    "STRUCTURE",
    "lane_dependencies",
    "lane_source",
    "structure_source",
]

STRUCTURE = PREFIX + "vec"
# The element of an array of vectors of three.
SLOT = PREFIX + "slot3"
LANES = "xyzw"
_VECTORS = {"uint": "uvec", "int": "ivec", "float": "vec", "bool": "bvec"}
_SIGNATURE = re.compile(r"(\w+) cgl_wide_\w+\(([^)]*)\) \{")
# Operations WGSL has on a pair as it is: name -> (result type, parameters, one lane).
_DIRECT = {
    "and": ("uvec2", "uvec2 a, uvec2 b", "a & b"),
    "or": ("uvec2", "uvec2 a, uvec2 b", "a | b"),
    "xor": ("uvec2", "uvec2 a, uvec2 b", "a ^ b"),
    "not": ("uvec2", "uvec2 a", "~a"),
    "low": ("uint", "uvec2 a", "a.x"),
    "from_uint": ("uvec2", "uint a", "uvec2(a, 0u)"),
    "pick": ("uvec2", "uvec2 a, uvec2 b, bool c", "c ? b : a"),
}


def _vector(name, lanes):
    return f"{STRUCTURE}{lanes}" if name == "uvec2" else f"{_VECTORS[name]}{lanes}"


def _built(result, lanes, values):
    return f"{_vector(result, lanes)}({', '.join(values)})"


def structure_source(lanes):
    if lanes == SLOT:
        return f"struct {SLOT} {{ {STRUCTURE}3 value; uvec2 unused; }}"
    members = " ".join(f"uvec2 {lane};" for lane in LANES[:lanes])
    return f"struct {STRUCTURE}{lanes} {{ {members} }}"


def lane_dependencies(key):
    """The scalar helpers that the lane helper ``key`` (its name and lanes, and the lanes a swizzle reads) calls."""
    return (key[0],) if key[0] in HELPERS else ()


def lane_source(key):
    """The CrossGL definition of a lane helper."""
    name, lanes, *components = key
    function = PREFIX + "_".join(str(part) for part in key)
    whole = f"{STRUCTURE}{lanes}"
    if name == "splat":
        return f"{whole} {function}(uvec2 a) {{ return {_built('uvec2', lanes, ['a'] * lanes)}; }}"
    if name == "swizzle":
        values = [f"a.{component}" for component in components[0]]
        result = _built("uvec2", len(values), values)
        return f"{STRUCTURE}{len(values)} {function}({whole} a) {{ return {result}; }}"
    if name == "put":
        steps = " ".join(
            f"a.{component} = b.{lane};"
            for component, lane in zip(components[0], LANES)
        )
        part = f"{STRUCTURE}{len(components[0])}"
        return f"{whole} {function}({whole} a, {part} b) {{ {steps} return a; }}"
    if name == "set":
        steps = " ".join(
            f"if (i == {index}u) {{ a.{lane} = b; }}"
            for index, lane in enumerate(LANES[:lanes])
        )
        return f"{whole} {function}({whole} a, uint i, uvec2 b) {{ {steps} return a; }}"
    if name == "choose":
        return f"{whole} {function}(bool c, {whole} a, {whole} b) {{ if (c) {{ return a; }} return b; }}"
    if name == "at":
        steps = " ".join(
            f"if (i == {index}u) {{ return a.{lane}; }}"
            for index, lane in enumerate(LANES[: lanes - 1])
        )
        return f"uvec2 {function}({whole} a, uint i) {{ {steps} return a.{LANES[lanes - 1]}; }}"
    if name in _DIRECT:
        result, declared, lane_value = _DIRECT[name]
    else:
        result, declared = _SIGNATURE.search(HELPERS[name][1]).groups()
        lane_value = None
    parameters = [parameter.split() for parameter in declared.split(", ")]
    values = []
    for lane in LANES[:lanes]:
        if lane_value is None:
            arguments = ", ".join(f"{word}.{lane}" for _, word in parameters)
            values.append(f"{PREFIX}{name}({arguments})")
        else:
            names = "|".join(word for _, word in parameters)
            values.append(re.sub(rf"\b({names})\b(?!\()", rf"\1.{lane}", lane_value))
    heads = ", ".join(f"{_vector(kind, lanes)} {word}" for kind, word in parameters)
    return f"{_vector(result, lanes)} {function}({heads}) {{ return {_built(result, lanes, values)}; }}"
