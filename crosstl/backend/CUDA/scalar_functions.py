"""CUDA's and HIP's scalar intrinsics that CrossGL has no function for, as CUDA source.

Each entry defines a function with the operators that every target has (:mod:`.library_functions` reads it with the
program):

- ``umin``, ``llmax`` and the others whose names give the type of their operands;
- HIP's bit fields, lane masks and searches for a set bit (``amd_device_functions.h`` of ROCm's clr).
"""

from __future__ import annotations

__all__ = ["scalar_definition"]

_WIDE = "unsigned long long int"
_WORD = "unsigned int"
_LONG = "long long int"


def _find_set(bits, integer, one):
    """The body of ``__fns32`` and ``__fns64``: the ``offset``-th set bit of ``mask`` from ``base`` on."""
    return (
        f"{integer} word = ({integer})mask; int at = (int)base; "
        f"if (offset == 0) return ((word >> at) & {one}) != 0u ? at : -1; "
        "int left = offset > 0 ? offset : -offset; int step = offset > 0 ? 1 : -1; "
        f"for (; at >= 0 && at < {bits}; at += step) {{ "
        f"if (((word >> at) & {one}) != 0u) {{ left -= 1; if (left == 0) return at; }} }} return -1;"
    )


# Name -> result, parameters and body.
_FUNCTIONS = {
    "labs": ("long int", "long int a", "return a < 0 ? -a : a;"),
    "llabs": (_LONG, f"{_LONG} a", "return a < 0 ? -a : a;"),
    "__bitextract_u64": (
        _WIDE,
        f"{_WIDE} value, {_WORD} start, {_WORD} bits",
        "return (value >> (start & 63u)) & ((~0ull >> (63u - (bits & 63u))) >> 1u);",
    ),
    "__bitinsert_u32": (
        _WORD,
        f"{_WORD} value, {_WORD} field, {_WORD} start, {_WORD} bits",
        f"{_WORD} mask = (1u << (bits & 31u)) - 1u; {_WORD} at = start & 31u; "
        "return (value & ~(mask << at)) | ((field & mask) << at);",
    ),
    "__bitinsert_u64": (
        _WIDE,
        f"{_WIDE} value, {_WIDE} field, {_WORD} start, {_WORD} bits",
        f"{_WIDE} mask = (1ull << (bits & 63u)) - 1ull; {_WORD} at = start & 63u; "
        "return (value & ~(mask << at)) | ((field & mask) << at);",
    ),
    "__fns32": (
        "int",
        f"{_WIDE} mask, {_WORD} base, int offset",
        _find_set(32, _WORD, "1u"),
    ),
    "__fns64": (
        "int",
        f"{_WIDE} mask, {_WORD} base, int offset",
        _find_set(64, _WIDE, "1ull"),
    ),
}
for _prefix, _type in (("u", _WORD), ("ll", _LONG), ("ull", _WIDE)):
    for _name in ("min", "max"):
        _FUNCTIONS[_prefix + _name] = (
            _type,
            f"{_type} a, {_type} b",
            f"return {_name}(a, b);",
        )
# HIP's functions of the calling lane's place in its wavefront.
for _name, _mask in (
    ("eq", "1ull << __lane_id()"),
    ("lt", "((1ull << __lane_id()) - 1ull) & __ballot64(1)"),
    ("gt", "((~1ull) << __lane_id()) & __ballot64(1)"),
):
    _FUNCTIONS[f"__lanemask_{_name}"] = (_WIDE, "", f"return {_mask};")
_FUNCTIONS["__mbcnt_lo"] = (
    _WORD,
    f"{_WORD} mask, {_WORD} base",
    f"{_WORD} lane = __lane_id(); "
    "return base + __popc(lane > 31u ? mask : mask & ((1u << lane) - 1u));",
)
_FUNCTIONS["__mbcnt_hi"] = (
    _WORD,
    f"{_WORD} mask, {_WORD} base",
    f"{_WORD} lane = __lane_id(); "
    "return lane > 32u ? base + __popc(mask & ((1u << (lane - 32u)) - 1u)) : base;",
)
# ``DS_BPERMUTE_B32`` reads the word of the lane that the byte address names and ``DS_PERMUTE_B32`` sends it there, with
# the highest lane first in a tie. Lanes that are off, and words that nobody sends, give 0.
for _suffix, _type, _zero in (("", "int", "0"), ("f", "float", "0.0f")):
    _FUNCTIONS[f"__hip_ds_bpermute{_suffix}"] = (
        _type,
        f"int index, {_type} src",
        f"{_type} result = {_zero}; {_WIDE} active = __ballot64(1); int from = (index >> 2) & (warpSize - 1); "
        "for (int lane = 0; lane < warpSize; lane++) { if (((active >> lane) & 1ull) != 0ull) { "
        f"{_type} sent = __shfl(src, lane); if (lane == from) result = sent; }} }} return result;",
    )
    _FUNCTIONS[f"__hip_ds_permute{_suffix}"] = (
        _type,
        f"int index, {_type} src",
        f"{_type} result = {_zero}; {_WIDE} active = __ballot64(1); int here = (int)__lane_id(); "
        "for (int lane = 0; lane < warpSize; lane++) { if (((active >> lane) & 1ull) != 0ull) { "
        f"int to = (__shfl(index, lane) >> 2) & (warpSize - 1); {_type} sent = __shfl(src, lane); "
        "if (to == here) result = sent; } } return result;",
    )


def scalar_definition(name):
    """The CUDA source of the scalar intrinsic ``name``, or ``None`` when it is none of them."""
    parts = _FUNCTIONS.get(name)
    if parts is None:
        return None
    result, parameters, body = parts
    return f"static __device__ {result} {name}({parameters}) {{ {body} }}\n"
