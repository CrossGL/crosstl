"""Pack like-typed arrays of wide MLX tapes for OpenGL's per-stage block limit.

MLX can fuse 24 arrays. Mesa exposes 16 compute storage blocks, including
the outputs and shape buffers. Keep the tape and its logical arguments
intact, sharing a physical buffer only within each type and access mode.
Offsets are in elements, so the same package works for different extents.
"""

import math
import re
from collections import Counter

from demos.integrations.mlx.portable_host import compiled_layout
from demos.integrations.mlx.portable_host.element_storage import GUARD_COUNT

BLOCKS = 16
OFFSETS = "crosstl_offsets"


def groups(target, parameters):
    """Designate the first array of each group as its physical binding."""
    if target != "opengl" or len(parameters) <= BLOCKS:
        return ()
    by_type = {}
    for name, dtype, output in parameters:
        # Stride, count and shape parameters are separate from device inputs.
        if name.isupper():
            by_type.setdefault((dtype, output), []).append(name)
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


def output_groups(target, parameters):
    """Map each physical destination to its logical outputs in memory order."""
    outputs = {name: (name,) for name, _, output in parameters if output}
    for names in groups(target, parameters):
        if names[0] in outputs:
            outputs[names[0]] = names
            for name in names[1:]:
                del outputs[name]
    return outputs


def translation_source(target, entry, source):
    """Lower only the buffer declarations and exact accesses emitted by build_kernel."""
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
    # Require exactly one recognized access to every packed array,
    # including the first, which now shares its binding with others.
    outputs = {name for name, _, output in parameters if output}
    uses = Counter(re.findall(r"\b[A-Z]+\b", body))
    strided = compiled_layout.variant(entry).startswith("strided")
    vectors = compiled_layout.strided_inputs(source)
    removed = set()
    for names in selected:
        for name in names:
            if name in outputs:
                store = f"  {name}[index] = tmp_{name};"
                if uses[name] != 1 or f"\n{store}\n" not in body:
                    raise ValueError(
                        "Compiled output does not have one recognized store"
                    )
                if name != names[0]:
                    address = f"{OFFSETS}[{len(removed)}] + index"
                    body = body.replace(store, f"  {names[0]}[{address}] = tmp_{name};")
                    removed.add(name)
                continue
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
    outputs = {name for name, _, output in parameters if output}
    for names in selected:
        if names[0] in outputs:
            # All destinations have the same validated logical extent.
            # The tail between consecutive outputs belongs to the first.
            shape = values["size"] if "size" in values else values["output_shape"]
            stride = math.prod(shape) + GUARD_COUNT
            if stride * len(names) > compiled_layout.MAX_ELEMENTS:
                raise ValueError("Packed compiled output exceeds the index range")
            offsets.extend(i * stride for i in range(1, len(names)))
            continue
        words = list(result[names[0]])
        for name in names[1:]:
            offsets.append(len(words))
            if len(words) + len(result[name]) > compiled_layout.MAX_ELEMENTS:
                raise ValueError("Packed compiled input exceeds the index range")
            words.extend(result.pop(name))
        result[names[0]] = words
    result[OFFSETS] = offsets
    return result
