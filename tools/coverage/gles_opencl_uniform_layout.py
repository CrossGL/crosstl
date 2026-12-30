"""Bound storage and by-value accesses before submitting a uniform probe."""

from __future__ import annotations

import re

from . import gles_opencl_buffers, webgl_uniforms

# OpenCL kernel arguments are passed by value, so the declarations must
# match the host allocation. SPIR-V metadata does not describe that ABI.
_CL = {
    "uniform-buffer": "float scale;",
    "uniform-in-helper": "float scale;",
    "uniform-array": "float4 w[4];",
    "uniform-bool": "uint b0; float x; uint b1; float y;",
    "uniform-cbuffer-vector": (
        "float a; float b0; float b1; float b2; float c; float d; float2 g;"
    ),
    "uniform-integer": "int n0; int n1; int n2; int n3;",
    "uniform-integer-vector": "int4 iv; uint4 uv;",
    "uniform-members": "float w0; float w1; float w2; float w3;",
    "uniform-metal-vector": "float3 a; float b; float c; float2 g;",
    "uniform-std140-array": "float4 e[2]; float d;",
    "uniform-std140-vector": (
        "float a; float pad0; float pad1; float pad2; float b0; float b1; float b2; float c; float d; float pad3; float2 g;"
    ),
    "uniform-struct": "Light light; float4 tint;",
    "uniform-struct-array": "Light lights[2];",
    "uniform-struct-copy": "float4 tint; Light light;",
    "uniform-unsigned": "uint u0; uint u1; uint u2; uint u3;",
    "uniform-vector": "float4 v;",
    "uniform-vector-array": "float4 v[2];",
    "uniform-vector-packing": "float3 a; float b;",
}
_PACKED = {
    "uniform-metal-vector": (
        "cgl_packed_float3 a; float pad0; float b; float c; float2 g;"
    ),
    "uniform-std140-vector": (
        "float a; uint cgl_pad1[3]; cgl_packed_float3 b; float c; float d; float2 g;"
    ),
    "uniform-vector-packing": "cgl_packed_float3 a; float b;",
}
_ARRAYS = {
    "uniform-array": ("w", 4),
    "uniform-std140-array": ("e", 2),
    "uniform-vector-array": ("v", 2),
    "uniform-struct-array": ("lights", 2),
}


def _bounded(body, name, buffers):
    body = " ".join(body.removesuffix("}").split())
    inputs, out = buffers[:-1], buffers[-1]
    if name in _ARRAYS:
        member, count = _ARRAYS[name]
        indices = [str(i) for i in range(count)]
        if len(inputs) == 2:
            raw = f"{inputs[1]}[i] & {count - 1}"
            prefix = re.match(
                rf"int k = (?:{re.escape(raw)}|\({re.escape(raw)}\)); ", body
            )
            if not prefix:
                return False
            body = body[prefix.end() :]
            indices.append("k")
            if count == 2:
                indices.extend(("1 - k", "(1 - k)", "as_int((1u - as_uint(k)))"))
        for index in indices:
            body = re.sub(rf"\b{member}\[{re.escape(index)}\]", "element", body)
    for key in inputs:
        body = re.sub(rf"\b{key}\[i\]", "value", body)
    offset = "i + 1u" if f"{out}[i + 1u]" in body else "i"
    body = re.sub(rf"\b{out}\[{re.escape(offset)}\]", "output", body)
    if name == "uniform-integer":
        body = body.replace(" / 1000000", "")
    # No address escapes, other indices, additional calls or control flow.
    if re.search(
        r"[\[\]{}#/\\&]|\b(?:k|i|for|while|do|goto|return)\b|\b(?:float|u?int)\d*\s*\*",
        body.replace("&&", ""),
    ):
        return False
    if any(re.search(rf"(?<!\.)\b{key}\b", body) for key in buffers):
        return False
    calls = set(re.findall(r"\b\w+\s*(?=\()", body))
    return calls <= {
        "as_int",
        "as_uint",
        "scaled",
        "float",
        "vec3",
        "crossgl_select_bits_float",
    }


def _types(name, native):
    types = []
    if name.startswith("uniform-struct"):
        tag = "" if native else " Light"
        types.append(f"typedef struct{tag} {{ float4 color; float4 dir; }} Light;")
    if not native and name in _PACKED:
        types.append(
            "typedef struct cgl_packed_float3 { float x, y, z; } cgl_packed_float3;"
        )
    fields = _CL[name] if native else _PACKED.get(name, _CL[name])
    if native and name in {"uniform-buffer", "uniform-in-helper", "uniform-vector"}:
        argument = "const " + fields[:-1]
    elif native:
        types.append(f"typedef struct {{ {fields} }} Params;")
        argument = "const Params params"
    else:
        types.append(f"typedef struct Params_t {{ {fields} }} Params_t;")
        argument = "Params_t Params_values"
    if name == "uniform-in-helper":
        if native:
            types.append(
                "float scaled(float scale, float x) { return x * scale + 1.0f; }"
            )
        else:
            header = "float scaled(float x, Params_t Params_values)"
            types.append(
                f"{header}; {header} {{ return (x * Params_values.scale) + 1.0f; }}"
            )
    return types, argument


def kernel(source, name, *, native):
    types, argument = _types(name, native)
    keys = (*webgl_uniforms.inputs(name), "outp")
    if native:
        buffers = keys
        entry, index = "probe", "get_global_id(0)"
    else:
        source = source.removeprefix("// Generated by CrossTL: OpenCL C 3.0\n")
        suffix = "_2" if name in {"uniform-bool", "uniform-cbuffer-vector"} else ""
        buffers = tuple(f"b{i}{suffix}" for i in range(len(keys)))
        entry, index = "compute_main", "((uint)(get_global_id(0)))"
    params = [
        f"__global {gles_opencl_buffers._type(key)}* {buffer}"
        for key, buffer in zip(keys, buffers)
    ]
    params.append(argument)
    header = f"__kernel __attribute__((reqd_work_group_size(1, 1, 1))) void {entry}({', '.join(params)}) {{"
    head, found, body = source.strip().partition(f"uint i = {index};")
    return bool(
        found
        and " ".join(head.split()) == " ".join([*types, header])
        and _bounded(body, name, buffers)
    )


def binding(name, native):
    return 3 if native else len(webgl_uniforms.inputs(name)) + 1


_UNIFORM = re.compile(r"layout\(std140, binding = (\d+)\) uniform (\w+) \{")


def _safe_header(head, name, registers):
    # Exclude extra resources and storage accesses hidden in a helper or
    # preprocessor branch before main. Uniform blocks themselves are also
    # reflected after linking for the exact binding and byte count.
    text = gles_opencl_buffers._BLOCK.sub("", head)
    text = _UNIFORM.sub("", text).split("\n", 1)[1]
    size = "layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;"
    if text.count(size) != 1:
        return False
    text = text.replace(size, "")
    if name in _ARRAYS:
        member, count = _ARRAYS[name]
        declaration = rf"\b{member}\[{count}\];"
        text, declarations = re.subn(declaration, "", text)
        if declarations != 1:
            return False
    if registers:
        declaration = "uvec4 crossgl_cbuffer_registers[2];"
        if text.count(declaration) != 1:
            return False
        text = text.replace(declaration, "")
        text = re.sub(r"\bcrossgl_cbuffer_registers\[[01]\]", "", text)
    return not re.search(
        r"[#\[\]]|\b(?:layout|buffer|uniform|shared|fin|iin|outp|for|do|while)\b",
        text,
    )


def es(source, name, *, native):
    """Return False for a changed binding and None for unproven access bounds."""
    head, found, body = source.strip().partition("void main() {")
    if not found or not head.startswith(
        "#version 320 es\n" if native else "#version 310 es\n"
    ):
        return None
    blocks = gles_opencl_buffers._BLOCK.findall(head)
    uniforms = _UNIFORM.findall(head)
    registers = not native and name in {
        "uniform-vector-packing",
        "uniform-metal-vector",
    }
    if len(uniforms) != 1 or not _safe_header(head, name, registers):
        return None
    keys = (*webgl_uniforms.inputs(name), "outp")
    expected = [
        (str(i), "", gles_opencl_buffers._type(key), key) for i, key in enumerate(keys)
    ]
    if sorted(b[1:] for b in blocks) != sorted(b[1:] for b in expected):
        return None
    setup, found, tail = body.partition("uint i = gl_GlobalInvocationID.x;")
    if not found or setup.strip() != (
        "crossgl_load_probe_Args();" if registers else ""
    ):
        return None
    if not _bounded(tail, name, keys):
        return None
    return sorted(blocks) == expected and int(uniforms[0][0]) == binding(name, native)
