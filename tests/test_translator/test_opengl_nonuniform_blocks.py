"""Block array elements that differ between invocations, in GLSL that OpenGL and Vulkan compile.

See :mod:`crosstl.translator.semantics.opengl_nonuniform_blocks`.
"""

import re
import shutil
import struct
import subprocess

import pytest

import crosstl

HLSL = """
RWStructuredBuffer<uint> many[4] : register(u0);
RWStructuredBuffer<uint> outs : register(u4);
[numthreads(8, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x, k = id.x & 3, value = 0;
    BODY
    outs[i] = value;
}
"""
GLSL = """#version 450
#extension GL_EXT_nonuniform_qualifier : require
layout(local_size_x = 8) in;
layout(std430, binding = 0) buffer Many { uint count; uint data[7]; } many[4];
layout(std430, binding = 4) buffer Outs { uint outs[8]; };
void main() {
    uint i = gl_GlobalInvocationID.x, k = i & 3, value = 0;
    BODY
    outs[i] = value;
}
"""
MANY = [[100 * buffer + word for word in range(8)] for buffer in range(4)]


def _written(change):
    """``many`` after ``change(buffer, invocation, words)`` ran for every invocation on the buffer that it chooses."""
    many = [list(words) for words in MANY]
    for i in range(8):
        change(many[i & 3], i)
    return many


def _set(index, value):
    def change(words, i):
        words[index(i)] = value(words, i)

    return change


# Name -> (source, body, the values of ``outs``, the contents of ``many``).
CASES = {
    "read": (
        HLSL,
        "value = many[NonUniformResourceIndex(k)][i] + 1;",
        [100 * (i & 3) + i + 1 for i in range(8)],
        MANY,
    ),
    "read in a condition": (
        HLSL,
        "while (many[NonUniformResourceIndex(k)][value] < 100 * k + 5) { value++; }",
        [5] * 8,
        MANY,
    ),
    "write": (
        HLSL,
        "many[NonUniformResourceIndex(k)][i] = i + 7;",
        [0] * 8,
        _written(_set(lambda i: i, lambda words, i: i + 7)),
    ),
    "compound assignment": (
        HLSL,
        "many[NonUniformResourceIndex(k)][i] += many[NonUniformResourceIndex(3 - k)][(3 - k) ^ 1];",
        [0] * 8,
        _written(
            _set(
                lambda i: i,
                lambda words, i: words[i] + MANY[3 - (i & 3)][(3 - (i & 3)) ^ 1],
            )
        ),
    ),
    "atomic": (
        HLSL,
        "InterlockedAdd(many[NonUniformResourceIndex(k)][i], 5, value);",
        [100 * (i & 3) + i for i in range(8)],
        _written(_set(lambda i: i, lambda words, i: words[i] + 5)),
    ),
    "block member": (
        GLSL,
        "value = many[nonuniformEXT(k)].count + many[nonuniformEXT(k)].data[1];",
        [200 * (i & 3) + 2 for i in range(8)],
        MANY,
    ),
    "value of an atomic": (
        GLSL,
        "value = 1 + atomicAdd(many[nonuniformEXT(k)].data[i - (i >> 2)], 5);",
        [100 * (i & 3) + i - (i >> 2) + 2 for i in range(8)],
        _written(
            _set(
                lambda i: i - (i >> 2) + 1, lambda words, i: words[i - (i >> 2) + 1] + 5
            )
        ),
    ),
}


def _translate(tmp_path, source, body, backend="opengl", suffix=None):
    suffix = suffix or (".comp" if "#version" in source else ".hlsl")
    path = tmp_path / f"kernel{suffix}"
    path.write_text(source.replace("BODY", body), encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _compile_for_vulkan(tmp_path, code):
    if shutil.which("glslangValidator") is None:
        return
    shader = tmp_path / "out.comp"
    shader.write_text(code, encoding="utf-8")
    output = str(tmp_path / "out.spv")
    result = subprocess.run(
        ["glslangValidator", "-V", "-H", "-o", output, str(shader)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + code
    assert "NonUniform" in result.stdout


def _run(code, first=0, outs=4):
    """``outs`` and the four buffers from the binding ``first`` on after eight invocations of ``code``."""
    moderngl = pytest.importorskip("moderngl")
    try:
        context = moderngl.create_standalone_context(backend="egl")
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"no OpenGL context: {error}")
    try:
        if context.version_code < 450:
            pytest.skip("the driver's OpenGL is older than the output's")
        program = context.compute_shader(code)
        buffers = [
            context.buffer(struct.pack("<8I", *words)) for words in [*MANY, [0] * 8]
        ]
        for binding, buffer in zip([*range(first, first + 4), outs], buffers):
            buffer.bind_to_storage_buffer(binding)
        program.run(1)
        context.memory_barrier()
        read = [list(struct.unpack("<8I", buffer.read())) for buffer in buffers]
    finally:
        context.release()
    return read[4], read[:4]


@pytest.mark.parametrize("name", sorted(CASES))
def test_each_invocation_uses_its_own_buffer(tmp_path, name):
    source, body, values, many = CASES[name]
    code = _translate(tmp_path, source, body)
    opengl = re.sub(r"#ifdef VULKAN\n.*?#(?:else|endif)\n", "", code, flags=re.S)
    assert "nonuniformEXT(" not in opengl.replace("#define nonuniformEXT(", "")
    _compile_for_vulkan(tmp_path, code)
    assert _run(code) == (values, many)


def test_an_index_that_no_invocation_changes_stays(tmp_path):
    body = "for (uint n = 0; n < 4; n++) value += many[NonUniformResourceIndex(n)][0]; value += many[outs[0]][0];"
    code = _translate(tmp_path, HLSL, body)
    assert "cgl_element" not in code
    assert _run(code)[0] == [600] * 8


RECORDS = """
struct Pair { uint a; float2 b; };
struct Row { float4 a; };
StructuredBuffer<Pair> pairs[2] : register(t0);
ByteAddressBuffer raw[2] : register(t4);
RWByteAddressBuffer moved[2] : register(u8);
ConstantBuffer<Row> rows[3] : register(b0);
RWStructuredBuffer<uint> outs : register(u12);
uint second(uint at, uint i) { return raw[at].Load(4 * i); }
[numthreads(8, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x, k = id.x & 1;
    Pair p = pairs[NonUniformResourceIndex(k)][i];
    uint n, stride, old;
    pairs[NonUniformResourceIndex(k)].GetDimensions(n, stride);
    outs[i] = p.a + uint(p.b.y + rows[NonUniformResourceIndex(i % 3)].a.z) + n;
    outs[i] += raw[NonUniformResourceIndex(k)].Load4(16 * i).y + second(NonUniformResourceIndex(k), i);
    moved[NonUniformResourceIndex(k)].InterlockedAdd(4 * i, 1, old);
    moved[NonUniformResourceIndex(k)].Store2(64, uint2(old, 1));
}
"""


@pytest.mark.parametrize("backend", ["opengl", "gles"])
def test_records_byte_buffers_and_constant_buffers(tmp_path, backend):
    code = _translate(tmp_path, RECORDS, "", backend)
    if backend == "gles":
        indices = re.findall(r"\b(?:pairs|raw|moved|rows)\[(\w+)\]\.", code)
        assert indices and all(index.isdigit() for index in indices), code
        return
    _compile_for_vulkan(tmp_path, code)
    opengl = re.sub(r"#ifdef VULKAN\n.*?#(?:else|endif)\n", "", code, flags=re.S)
    indices = set(re.findall(r"\b(?:pairs|raw|moved|rows)\[(.+?)\]\.", opengl))
    assert indices == {"0", "candidate", "cgl_candidate1", "cgl_candidate2"}
