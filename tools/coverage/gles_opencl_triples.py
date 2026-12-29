"""Storage arrays with a three-component vector followed by a scalar."""

from __future__ import annotations

import re

NAMES = {"struct-buffer-packing": "Packed", "struct-buffer-metal-vector": "Aligned"}


def width(name, from_es):
    # OpenCL float3 has the size and alignment of float4. In std430 the
    # scalar can follow the three components, unless pad0 occupies that slot.
    return 4 if from_es and NAMES[name] == "Packed" else 8


def expected(x, name, from_es):
    import numpy as np

    from .execution import _UNWRITTEN

    b = x * 3
    fields = np.column_stack((x, 1 + b * 0.5, x * 2, b)).view(np.uint32)
    if from_es and width(name, True) == 8:
        # Here padding is part of the shader's explicit interface. An
        # accidental write to any of those named scalars must be visible.
        full = np.full((len(x), 8), _UNWRITTEN, np.uint32)
        full[:, (0, 1, 2, 4)] = fields
        return full.ravel()
    return fields.ravel()


def defined(words):
    # Both OpenCL source layouts have unnamed padding after the third
    # component and at the end of the struct. Neither value is specified.
    # This projection runs only after checking the full eight-word stride,
    # the immutable inputs and the eight guards following the final record.
    return words.reshape(-1, 8)[:, (0, 1, 2, 4)].ravel()


def declarations(output, *, cl, native):
    if cl and native:
        yield f"typedef struct {{ float3 a; float b; }} {output};"
        return
    if cl:
        yield "typedef struct cgl_packed_float3 { float x, y, z; } cgl_packed_float3;"
        yield "cgl_packed_float3 cgl_pack_float3(float3 v);"
        yield (
            "cgl_packed_float3 cgl_pack_float3(float3 v) { "
            "cgl_packed_float3 p = {v.x, v.y, v.z}; return p; }"
        )
    fields = "float b;"
    if (cl or native) and output == "Aligned":
        fields = "float pad0; float b; float pad1; float pad2; float pad3;"
    if cl:
        yield f"typedef struct {output} {{ cgl_packed_float3 a; {fields} }} {output};"
    else:
        yield f"struct {output} {{ vec3 a; {fields} }};"


_STORE = "cgl_outp_store_vec3"


def store_helper():
    header = f"void {_STORE}(uint base, vec3 value)"
    stores = " ".join(
        f"outp[(base + {index}u)] = floatBitsToUint(value[{index}]);"
        for index in range(3)
    )
    return f"{header}; {header} {{ {stores} }}"


def bounded_outputs(body):
    """Inspect raw ES addresses without modifying the dispatched program."""
    # All stores and subsequent reads must share one base. A uniformly
    # displaced base is safe because one entire record fits in the guard.
    index = "i + 1u" if "uint(i + 1u)" in body else "i"
    base = re.escape(f"(uint({index}) * 8u)")
    normalized = re.sub(rf"\b{_STORE}\({base}, ", "vec3(", body)
    normalized = re.sub(rf"\boutp\[(?:{base}|\({base} \+ [0-7]u\))\]", "r", normalized)
    if re.search(r"\boutp\b|\bcgl_outp_store_vec3\b", normalized):
        return None
    return normalized
