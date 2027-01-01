"""An unbounded HLSL SRV array with exactly two reachable descriptors.

Only the descriptor table has a fixed length. The source and the compiled
array remain unbounded, and dispatch requires a matching proof in the DXIL.
"""

import re

from .interface import InterfaceChanged


def table_bindings(buffers, extras, slot):
    """Give the host one sampler and two contiguous views of the selected array."""
    textures = [item for item in extras if item["type"] == "Texture2D"]
    samplers = [item for item in extras if item["type"] == "SamplerState"]
    if (
        slot not in (2, 4)
        or set(buffers) != {0, 1}
        or any(
            item["type"] != "RWStructuredBuffer"
            or item["element"] != "float"
            or item["count"] is not None
            for item in buffers.values()
        )
        or len(extras) != 2
        or len(textures) != 1
        or len(samplers) != 1
        or textures[0]["register"] != "t"
        or textures[0]["slot"] != slot
        or textures[0]["element"] not in (None, "float4")
        or textures[0]["count"] != ""
        or samplers[0]["register"] != "s"
        or samplers[0]["slot"] != 0
        or samplers[0]["count"] is not None
    ):
        raise InterfaceChanged(
            f"Expected an unsized Texture2D array at t{slot} and one sampler at s0"
        )
    return [samplers[0], dict(textures[0], count="2")]


def reflected_slot(listing: str) -> int | None:
    """Trace the sole sampled descriptor to a uniform, masked load of input word zero.

    The resource table alone cannot prove how far a dynamic access reaches.
    Decline unknown handle forms and additional SRV accesses before dispatch.
    """
    bindings = re.findall(
        r"^;\s+\S+\s+texture\s+f32\s+2d\s+T\d+\s+t([24])\s*unbounded\s*$",
        listing,
        re.M,
    )
    if len(bindings) != 1 or listing.count("define void @") != 1:
        return None
    slot = int(bindings[0])
    calls = re.findall(r"\bcall\s+\S+\s+@dx\.op\.(\w+)", listing)
    if (
        calls.count("createHandleFromBinding") != 4
        or calls.count("sampleLevel") != 1
        or set(calls)
        != {
            "createHandleFromBinding",
            "annotateHandle",
            "threadId",
            "rawBufferLoad",
            "rawBufferStore",
            "sampleLevel",
        }
    ):
        return None
    # Shader model 6.6 encodes each handle's lower and upper register, space, resource class and absolute index.
    handles = re.findall(
        r"(%\d+) = call %dx\.types\.Handle @dx\.op\.createHandleFromBinding"
        r"\(i32 217, %dx\.types\.ResBind \{ i32 (\d+), i32 (-?\d+), i32 0, i8 (\d+) \}, "
        r"i32 (%?\d+), i1 false\)",
        listing,
    )
    fixed = {("0", "0", "1", "0"), ("1", "1", "1", "1"), ("0", "0", "3", "0")}
    if len(handles) != 4 or not fixed.issubset({h[1:] for h in handles}):
        return None
    srv = [h for h in handles if h[1:4] == (str(slot), "-1", "0")]
    if len(srv) != 1:
        return None
    inputs = next(h[0] for h in handles if h[1:] == ("0", "0", "1", "0"))
    definitions = dict(re.findall(r"^\s*(%\d+) = ([^;\r\n]+)", listing, re.M))

    def operand(name, pattern):
        match = re.fullmatch(pattern, definitions.get(name, "").strip())
        return match[1] if match else ""

    index = operand(srv[0][-1], rf"add i32 (%\d+), {slot}")
    # Reversing the two descriptors is safe to run and must fail the value comparison.
    index = operand(index, r"xor i32 (%\d+), 1") or index
    converted = operand(index, r"and i32 (%\d+), 1")
    value = operand(converted, r"fpto[su]i float (%\d+) to i32")
    load = operand(value, r"extractvalue %dx\.types\.ResRet\.f32 (%\d+), 0")
    handle = operand(
        load,
        r"call %dx\.types\.ResRet\.f32 @dx\.op\.rawBufferLoad\.f32"
        r"\(i32 139, %dx\.types\.Handle (%\d+), i32 0, i32 0, i8 1, i32 4\)",
    )
    origin = operand(
        handle,
        r"call %dx\.types\.Handle @dx\.op\.annotateHandle\(i32 216, %dx\.types\.Handle (%\d+), .+\)",
    )
    return slot if origin == inputs else None
