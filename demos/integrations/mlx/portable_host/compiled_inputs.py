"""Pack like-typed inputs of wide MLX tapes for OpenGL's per-stage block limit.

MLX can fuse 24 arrays. Mesa exposes 16 compute storage blocks, including
the outputs and shape buffers. Keep the tape and its logical arguments
intact, sharing a physical buffer across read-only inputs of the same type.
Offsets are in elements, so the same package works for different extents.
"""

import re
from collections import Counter

from demos.integrations.mlx.portable_host import compiled_layout

BLOCKS = 16
OFFSETS = "crosstl_offsets"


def groups(target, parameters):
    """Designate the first input of each group as its physical binding."""
    if target != "opengl" or len(parameters) <= BLOCKS:
        return ()
    by_type = {}
    for name, dtype, output in parameters:
        # Stride, count and shape parameters are separate from device inputs.
        if not output and name.isupper():
            by_type.setdefault(dtype, []).append(name)
    selected = []
    blocks = len(parameters) + 1  # One offset table for the entire tape.
    for names in sorted(by_type.values(), key=len, reverse=True):
        if len(names) < 2:
            break
        # Use as few extra loads and copies as the binding limit allows.
        names = names[: blocks - BLOCKS + 1]
        selected.append(tuple(names))
        blocks -= len(names) - 1
        if blocks <= BLOCKS:
            break
    return tuple(selected) if blocks < len(parameters) else ()


def translation_source(target, entry, source):
    """Lower only the input declarations and exact loads emitted by build_kernel."""
    if target != "opengl":
        return source
    parameters = compiled_layout.parse(entry, source)
    selected = groups(target, parameters)
    if not selected:
        return source
    lines = source.splitlines(keepends=True)
    first = compiled_layout.PREAMBLE.count("\n") + 2
    body = "".join(lines[first + len(parameters) :])
    header = lines[:first]
    types = {dtype: spelling for spelling, dtype in compiled_layout.TYPES.items()}
    dtypes = {name: dtype for name, dtype, _ in parameters}
    if OFFSETS in source:
        raise ValueError("Compiled offset table name already in use")
    # Require exactly one MLX read of every packed input, including the
    # first one, whose original storage is now followed by other inputs.
    uses = Counter(re.findall(r"\b[A-Z]+\b", body))
    strided = compiled_layout.variant(entry).startswith("strided")
    vectors = compiled_layout.strided_inputs(source)
    removed = set()
    for names in selected:
        for name in names:
            prefix = f"  {types[dtypes[name]]} tmp_{name} = {name}["
            if strided:
                index = f"index_{name}" if name in vectors else "0"
            else:
                index = "0" if f"{prefix}0];" in body else "index"
            load = f"{prefix}{index}];"
            if uses[name] != 1 or f"\n{load}\n" not in body:
                raise ValueError("Compiled input does not have one recognized load")
            if name == names[0]:
                continue
            offset = f"{OFFSETS}[{len(removed)}]"
            address = offset if index == "0" else f"{offset} + {index}"
            body = body.replace(
                load, load.replace(f"{name}[{index}]", f"{names[0]}[{address}]")
            )
            removed.add(name)
    slot = 0
    for i, (name, _, _) in enumerate(parameters):
        if name not in removed:
            header.append(lines[first + i].replace(f"buffer({i})", f"buffer({slot})"))
            slot += 1
    header.append(f"    device const uint32_t* {OFFSETS} [[buffer({slot})]],\n")
    return "".join(header) + body


def uploads(target, parameters, values):
    """Join logical input words without modifying the per-operand trace."""
    selected = groups(target, parameters)
    if not selected:
        return values
    result = dict(values)
    offsets = []
    for names in selected:
        words = list(result[names[0]])
        for name in names[1:]:
            offsets.append(len(words))
            if len(words) + len(result[name]) > compiled_layout.MAX_ELEMENTS:
                raise ValueError("Packed compiled input exceeds the index range")
            words.extend(result.pop(name))
        result[names[0]] = words
    result[OFFSETS] = offsets
    return result
