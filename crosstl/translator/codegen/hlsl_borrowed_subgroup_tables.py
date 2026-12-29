"""The subgroup index of an HLSL kernel that needs all of Direct3D's group memory itself.

Direct3D numbers no waves, so :mod:`.directx_subgroup_helpers` finds a wave's number through a table in ``groupshared``
memory. A compute shader may declare 32,768 bytes of it, and DXC refuses more. llama.cpp's 8,192-point Hadamard
transform takes all of them, as Metal allows, which leaves no room for the table. The memory that a kernel declares
holds no defined values when it starts, so :func:`borrowing_helper` has the table written there first.
Each invocation writes whether it is the first of its wave, and a wave's number is the number of firsts in front of
its own. A last barrier keeps the kernel's writes behind these reads.
"""

from __future__ import annotations

import re

from ..semantics.common_group_memory import common_owners

__all__ = ["borrowing_helper", "render_borrowing_helpers"]

_GROUP_MEMORY = 32768
_TABLE = 128
_LARGEST_GROUP = 1024  # The invocations that ``numthreads`` may give a group.
_ARRAY = re.compile(r"(\w+)((?:\[\d+\])+)")
_BYTES = {"float": 4, "int": 4, "uint": 4, "int64_t": 8, "uint64_t": 8, "double": 8}


def borrowing_helper(codegen, function):
    """The name of the helper that finds the wave's number in the memory of ``function``, or ``None`` when the
    table has room beside that memory."""
    owners = codegen.hlsl_hoisted_groupshared_function_names_by_declaration
    kernel = getattr(function, "name", None)
    total, largest = 0, (0, None, None)
    for node, alias in [
        *codegen.hlsl_hoisted_groupshared_declarations,
        *codegen.hlsl_common_groupshared_declarations,
    ]:
        if owners.get(id(node)) != kernel and kernel not in common_owners(node):
            continue
        declared = str(codegen.hlsl_groupshared_declaration_type(node)).replace(" ", "")
        array = _ARRAY.fullmatch(declared)
        scalar = codegen.map_type(array[1]) if array else None
        if scalar not in _BYTES:
            continue
        extents = [int(extent) for extent in re.findall(r"\d+", array[2])]
        count = 1
        for extent in extents:
            count *= extent
        total += count * _BYTES[scalar]
        if len(extents) == 1 and count > largest[0]:
            largest = (count, alias, scalar)
    count, alias, scalar = largest
    if total + _TABLE <= _GROUP_MEMORY or count < _LARGEST_GROUP:
        return None
    name = f"{codegen.hlsl_physical_subgroup_id_helper_name()}_in_{alias}"
    codegen.hlsl_borrowed_subgroup_tables[name] = (alias, scalar)
    return name


def render_borrowing_helpers(codegen):
    return "".join(f"""uint {name}(uint groupIndex) {{
    uint leader = WaveActiveMin(groupIndex);
    {alias}[groupIndex] = {scalar}(groupIndex == leader ? 1 : 0);
    GroupMemoryBarrierWithGroupSync();
    uint subgroupIndex = 0u;
    for (uint index = 0u; index < leader; ++index) {{
        subgroupIndex += uint({alias}[index]);
    }}
    GroupMemoryBarrierWithGroupSync();
    return subgroupIndex;
}}
""" for name, (alias, scalar) in codegen.hlsl_borrowed_subgroup_tables.items())
