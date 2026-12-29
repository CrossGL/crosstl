"""Groupshared arrays of 8-bit integers in HLSL programs that need more groupshared memory than Direct3D has.

HLSL has no 8-bit type, so ``threadgroup char keys[4096]`` takes an ``int``, and 16 KiB, for its 4 KiB. Direct3D
allows a kernel 32 KiB. PyTorch's radix sort holds 4,096 keys beside as many indices, which fits in Metal and did not
here. :func:`byte_arrays_in_16_bits` picks such arrays of a kernel over the limit, and they are declared with
``int16_t`` or ``uint16_t`` elements. Every value is one of 8 bits already, since a store narrows it. The profiles
without 16-bit types, and kernels within the limit, keep the words.
"""

from __future__ import annotations

import re

from ..semantics.common_group_memory import common_owners
from .array_utils import split_array_type_suffix

__all__ = ["LIMIT", "byte_arrays_in_16_bits", "declared_in_16_bits"]

LIMIT = 32 * 1024
_BYTES = re.compile(r"(?P<unsigned>u)?(?:int8(?:_t)?|char)|(?P<signed>i8)|(?P<byte>u8)")
_SCALAR = re.compile(
    r"(?P<name>bool|u?int(?:16|32|64)?(?:_t)?|float(?:16|32|64)?(?:_t)?|double|half)"
    r"(?P<rows>[1-4])?(?:x(?P<columns>[1-4]))?"
)


def _count(suffix):
    """The number of elements of an array type's ``suffix``, 0 where the host decides an extent."""
    count = 1
    for extent in re.findall(r"\[([^\]]*)\]", suffix):
        count *= int(extent) if extent.strip().isdigit() else 0
    return count


def _size(mapped):
    """The bytes a declaration of the HLSL type ``mapped`` takes, 0 for one that is not known here."""
    base, suffix = split_array_type_suffix(str(mapped))
    match = _SCALAR.fullmatch(base)
    if match is None:
        return 0
    name = match["name"]
    width = 8 if "64" in name or name == "double" else 2 if "16" in name else 4
    return (
        width
        * int(match["rows"] or 1)
        * int(match["columns"] or 1)
        * _count(suffix or "")
    )


def byte_arrays_in_16_bits(codegen, declarations):
    """The ids of the nodes in ``declarations`` that are arrays of bytes in a kernel over the limit.

    ``declarations`` has the nodes with their names. An array that a function declares belongs to that function, one
    that several kernels declared alike to each of them, and any other one at the scope of the stage counts for all.
    """
    if codegen.target_profile in {"dx10", "dx11"}:
        return frozenset()
    owners = codegen.hlsl_hoisted_groupshared_function_names_by_declaration
    sizes, arrays, shared = {}, {}, 0
    for node, _name in declarations:
        source = codegen.type_name_string(
            codegen.hlsl_groupshared_declaration_type(node)
        )
        size = _size(codegen.map_type(source))
        users = [owners[id(node)]] if id(node) in owners else common_owners(node)
        if not users:
            shared += size
        for owner in users:
            sizes[owner] = sizes.get(owner, 0) + size
        base, suffix = split_array_type_suffix(str(source))
        if suffix and _BYTES.fullmatch(base):
            for owner in users or [None]:
                arrays.setdefault(owner, set()).add(id(node))
    over = {owner for owner, size in sizes.items() if size + shared > LIMIT}
    if over or shared > LIMIT:
        over.add(None)
    return frozenset().union(*(arrays.get(owner, ()) for owner in over))


def declared_in_16_bits(source, mapped):
    """The HLSL type ``mapped`` of an array of bytes ``source`` with elements of 16 bits."""
    match = _BYTES.fullmatch(split_array_type_suffix(str(source))[0])
    suffix = split_array_type_suffix(str(mapped))[1]
    unsigned = match["unsigned"] or match["byte"]
    return f"{'uint16_t' if unsigned else 'int16_t'}{suffix}"
