"""``narrow_buffer_layout="source"``: storage buffers keep the source's 8- and 16-bit values.

GLSL, SPIR-V and WGSL output widens ``uchar``, ``short`` and ``half`` to 32 bits by default and HLSL output ``uchar``, so a struct of 8
bytes is read as a longer one. With the setting the output reads the source program's bytes. The kernels run on Mesa's
Vulkan driver, on bytes that numpy lays out by the C rules.
"""

import re
import shutil
import subprocess

import numpy as np
import pytest

import crosstl
from crosstl._crosstl import main
from crosstl.project import ProjectConfig, translate_project
from crosstl.project.directx_toolchain import dxc_compiler_arguments_for_source
from crosstl.translator.semantics.narrow_storage import NarrowBufferLayoutError
from crosstl.translator.semantics.structured_layouts import (
    StructuredLayoutUnsupportedError,
)
from crosstl.translator.semantics.wide_integers import WideIntegerUnsupportedError
from tests.conformance.runtimes import provision
from tools.coverage import execution, lowering

COUNT = 8
PIXEL = np.dtype([("a", "u1"), ("b", "u1"), ("c", "<u2"), ("d", "<u4")])

METAL = """#include <metal_stdlib>
using namespace metal;
"""
C_KERNEL = "o[i] = p[i].a + p[i].b * 256u + p[i].c + p[i].d; p[i].b = (unsigned char)(300 + i); p[i].c += 65535;"
MIXED = {
    "metal": METAL + """struct P { uchar a; uchar b; ushort c; uint d; };
kernel void k(device P* p [[buffer(0)]], device uint* o [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    o[i] = p[i].a + p[i].b * 256u + p[i].c + p[i].d; p[i].b = uchar(300 + i); p[i].c += 65535;
}""",
    "cu": (
        """struct P { unsigned char a; unsigned char b; unsigned short c; unsigned int d; };
extern "C" __global__ void k(P* p, unsigned int* o) { int i = blockIdx.x; %s }"""
        % C_KERNEL
    ),
    "cl": (
        """typedef struct { uchar a; uchar b; ushort c; uint d; } P;
kernel void k(global P* p, global uint* o) { size_t i = get_global_id(0); %s }"""
        % C_KERNEL
    ),
}


def _translate(tmp_path, source, suffix, backend="opengl", layout="source"):
    path = tmp_path / f"kernel.{suffix}"
    path.write_text(source)
    return crosstl.translate(
        str(path), backend=backend, format_output=False, narrow_buffer_layout=layout
    )


@pytest.fixture(params=["opengl", "directx", "vulkan", "wgsl"])
def backend(request):
    return request.param


def _tool(name):
    tool = shutil.which(name)
    if tool is None:
        pytest.skip(f"{name} is not installed")
    return tool


def _compile(command):
    built = subprocess.run(command, capture_output=True, text=True)
    assert built.returncode == 0, built.stdout + built.stderr


def _spirv(tmp_path, code, backend):
    binary = tmp_path / "out.spv"
    if backend == "opengl":
        source = tmp_path / "out.comp"
        source.write_text(code)
        command = [_tool("glslangValidator"), "-V", "--target-env", "vulkan1.1"]
        _compile([*command, "-S", "comp", str(source), "-o", str(binary)])
        return binary
    if backend in ("vulkan", "wgsl"):
        if not shutil.which("spirv-as") or not (
            backend == "vulkan" or lowering.can_lower(backend)
        ):
            pytest.skip(f"the {backend} compiler or spirv-as is not installed")
        assembly = tmp_path / "out.spvasm"
        text = code if backend == "vulkan" else execution.as_spirv(backend, code)
        assert text, code
        assembly.write_text(text)
        environment = ["--target-env", "vulkan1.1"]
        _compile(["spirv-as", *environment, str(assembly), "-o", str(binary)])
        return binary
    source = tmp_path / "out.hlsl"
    source.write_text(code)
    command = [_tool("dxc"), "-T", "cs_6_2", "-E", "CSMain", "-WX", str(source)]
    command += dxc_compiler_arguments_for_source(code)
    # The size of a CUDA block is the host's choice.
    command += [f"-DCROSSGL_WORKGROUP_SIZE_{axis}=1" for axis in "XYZ"]
    _compile([*command, "-Fo", str(tmp_path / "out.dxil")])
    _compile(
        [*command, "-spirv", "-fspv-target-env=vulkan1.1", "-fvk-use-dx-layout"]
        + ["-Fo", str(binary)]
    )
    return binary


def _run(tmp_path, code, *arrays, backend="opengl"):
    """The buffers at bindings 0, 1, ... after ``COUNT`` invocations of ``code``."""
    binary = _spirv(tmp_path, code, backend)
    entry = {"opengl": "main", "directx": "CSMain"}.get(backend)
    if entry is None:
        assembly = (tmp_path / "out.spvasm").read_text()
        (entry,) = re.findall(r'OpEntryPoint GLCompute %\S+ "([^"]+)"', assembly)
    provisioned = provision("vulkan-lavapipe")
    runner = dict(provisioned.env or {}).get("CROSSTL_CONFORMANCE_VKRUN")
    if not provisioned.available or provisioned.mode != "host" or not runner:
        pytest.skip("no host Vulkan runtime with vkrun")
    files = [tmp_path / f"buffer{index}.bin" for index in range(len(arrays))]
    for path, array in zip(files, arrays):
        data = array.tobytes()
        path.write_bytes(data + bytes(-len(data) % 4))
    ran = subprocess.run(
        [runner, str(binary), entry, str(COUNT), "1", "1"]
        + [f"{index}:inout:{path}" for index, path in enumerate(files)],
        capture_output=True,
        text=True,
        timeout=120,
        env=dict(provisioned.env),
    )
    assert ran.returncode == 0 and ran.stdout.startswith("ok"), ran.stdout + ran.stderr
    return [
        np.frombuffer(path.read_bytes(), array.dtype, count=len(array))
        for path, array in zip(files, arrays)
    ]


def _random(dtype, count=COUNT):
    size = np.dtype(dtype).itemsize * count
    return np.frombuffer(np.random.default_rng(7).bytes(size), dtype).copy()


@pytest.mark.parametrize("suffix", MIXED)
def test_mixed_width_structs_keep_their_bytes(tmp_path, backend, suffix):
    pixels = _random(PIXEL)
    out, results = _run(
        tmp_path,
        _translate(tmp_path, MIXED[suffix], suffix, backend),
        pixels,
        np.zeros(COUNT, "<u4"),
        backend=backend,
    )
    wide = {name: pixels[name].astype(np.uint32) for name in PIXEL.names}
    expected = pixels.copy()
    expected["b"] = (300 + np.arange(COUNT)) & 255
    expected["c"] = pixels["c"] - np.uint16(1)
    np.testing.assert_array_equal(out, expected)
    np.testing.assert_array_equal(
        results, wide["a"] + wide["b"] * 256 + wide["c"] + wide["d"]
    )


def test_unformatted_output_declares_words(tmp_path):
    code = _translate(tmp_path, MIXED["metal"], "metal")
    assert re.search(r"buffer pBuffer \{\s*uint p\[\];", code), code
    assert "bitfieldExtract(uint((p[(uint(i) * 2u)] >> 8u)), 0, 8)" in code, code


def test_elements_that_start_inside_a_word(tmp_path, backend):
    """Neighbouring invocations write bytes of one word, and none of the writes is lost."""
    source = METAL + (
        "struct R { uchar r, g, b; };\n"
        "kernel void k(device R* p [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
        "    R v = p[i]; p[i].g = v.r / 2; p[i].b += 9; p[i].r = uchar(i);\n}"
    )
    dtype = np.dtype([("r", "u1"), ("g", "u1"), ("b", "u1")])
    pixels = _random(dtype)
    (out,) = _run(
        tmp_path,
        _translate(tmp_path, source, "metal", backend),
        pixels,
        backend=backend,
    )
    expected = pixels.copy()
    expected["g"], expected["r"] = pixels["r"] // 2, np.arange(COUNT)
    expected["b"] = pixels["b"] + np.uint8(9)
    np.testing.assert_array_equal(out, expected)


NESTED = METAL + """struct P { uchar a; uchar b; ushort c; uint d; };
struct N { P q[2]; packed_uchar3 v; char t[5]; half h; bool f; short2 s; half4 w; };
ushort third(device P* p, uint i) { return p[i].c; }
void put(device P* p, uint i, P v) { p[i] = v; }
P make(uint k) { P r; r.a = k; r.b = k + 1; r.c = k * 300; r.d = k; return r; }
kernel void k(device P* p [[buffer(0)]], device N* n [[buffer(1)]], device uint* o [[buffer(2)]],
              uint i [[thread_position_in_grid]]) {
    o[i] = third(p, i) + n[i].q[i & 1].c + n[i].v.y + uint(n[i].t[i % 5] + 200);
    put(p, i, make(i));
    n[i].q[1] = make(i + 40);
    n[i].q[0].b++;
    n[i].t[i % 5] = -3;
    n[i].h = n[i].h * 2.0h;
    n[i].f = !n[i].f;
    n[i].s.y -= 7;
    n[i].w.xz = half2(1.5h, -0.25h);
    n[i].v = packed_uchar3(1, 2, 3);
}"""


def test_nested_structs_arrays_vectors_and_helpers(tmp_path, backend):
    nested = np.dtype(
        {
            "names": ["q", "v", "t", "h", "f", "s", "w"],
            "formats": (
                [(PIXEL, 2), ("u1", 3), ("i1", 5), "<f2", "u1", ("<i2", 2)]
                + [("<f2", 4)]
            ),
            "offsets": [0, 16, 19, 24, 26, 28, 32],
            "itemsize": 40,
        }
    )
    pixels, records = _random(PIXEL), _random(nested)
    records["h"] = np.linspace(-3, 3, COUNT)
    records["w"] = 0.5
    records["f"] &= 1
    index = np.arange(COUNT)
    out, after, results = _run(
        tmp_path,
        _translate(tmp_path, NESTED, "metal", backend),
        pixels,
        records,
        np.zeros(COUNT, "<u4"),
        backend=backend,
    )

    def made(k):
        rows = np.zeros(COUNT, PIXEL)
        rows["a"], rows["b"], rows["c"], rows["d"] = k, k + 1, k * 300, k
        return rows

    np.testing.assert_array_equal(out, made(index))
    expected = records.copy()
    expected["q"][:, 0]["b"] += np.uint8(1)
    expected["q"][:, 1] = made(index + 40)
    expected["t"][index, index % 5] = -3
    expected["h"] = records["h"] * np.float16(2)
    expected["f"] = 1 - records["f"]
    expected["s"][:, 1] -= np.int16(7)
    expected["w"][:, 0], expected["w"][:, 2] = 1.5, -0.25
    expected["v"] = (1, 2, 3)
    for name in nested.names:
        np.testing.assert_array_equal(after[name], expected[name], err_msg=name)
    np.testing.assert_array_equal(
        results,
        pixels["c"].astype(np.uint32)
        + records["q"][index, index % 2]["c"]
        + records["v"][:, 1]
        + (records["t"][index, index % 5].astype(np.int32) + 200).astype(np.uint32),
    )


def test_float_matrices_beside_16_bit_members(tmp_path, backend):
    source = """struct M { uint16_t a; float3x3 m; uint16_t b; row_major float2x3 r; };
RWStructuredBuffer<M> p : register(u0); RWStructuredBuffer<float> o : register(u1);
[numthreads(1, 1, 1)] void main(uint3 i : SV_DispatchThreadID) {
    o[i.x] = mul(p[i.x].m, float3(1, 2, 3)).y + p[i.x].r[1][0];
    p[i.x].a += 1; p[i.x].b = p[i.x].a * 2; p[i.x].m[1][2] = 5;
}"""
    layout = np.dtype(
        {
            "names": ["a", "m", "b", "r"],
            "formats": ["<u2", ("<f4", (3, 3)), "<u2", ("<f4", (2, 3))],
            "offsets": [0, 4, 40, 44],
            "itemsize": 68,
        }
    )
    records = np.zeros(COUNT, layout)
    records["a"] = np.arange(COUNT) + 65530
    records["m"] = np.arange(COUNT * 9).reshape(COUNT, 3, 3)
    records["r"] = np.arange(COUNT * 6).reshape(COUNT, 2, 3)
    expected = records.copy()
    expected["a"] += np.uint16(1)
    expected["b"] = expected["a"] * np.uint16(2)
    # A column_major matrix stores its columns, so row 1 is the element 1 of each.
    expected["m"][:, 2, 1] = 5
    results = records["m"][:, :, 1] @ np.array([1, 2, 3], "<f4") + records["r"][:, 1, 0]
    after, found = _run(
        tmp_path,
        _translate(tmp_path, source, "hlsl", backend),
        records,
        np.zeros(COUNT, "<f4"),
        backend=backend,
    )
    for name in layout.names:
        np.testing.assert_array_equal(after[name], expected[name], err_msg=name)
    np.testing.assert_array_equal(found, results)


def test_hlsl_structured_buffers_pack_16_bit_vectors(tmp_path, backend):
    source = """struct P { uint16_t a; int16_t3 c; float16_t h; uint d; };
RWStructuredBuffer<P> p : register(u0); RWStructuredBuffer<uint> o : register(u1);
[numthreads(1, 1, 1)] void main(uint3 i : SV_DispatchThreadID) {
    uint count, stride; p.GetDimensions(count, stride);
    o[i.x] = p[i.x].a + uint(p[i.x].c.z) + p[i.x].d + count * 1000 + stride;
    p[i.x].c.yz = int16_t2(-5, 6); p[i.x].h = (float16_t)(i.x * 0.5);
}"""
    dtype = np.dtype(
        [("a", "<u2"), ("c", "<i2", 3), ("h", "<f2"), ("", "V2"), ("d", "<u4")]
    )
    records = _random(dtype)
    out, results = _run(
        tmp_path,
        _translate(tmp_path, source, "hlsl", backend),
        records,
        np.zeros(COUNT, "<u4"),
        backend=backend,
    )
    expected = records.copy()
    expected["c"][:, 1], expected["c"][:, 2] = -5, 6
    expected["h"] = np.arange(COUNT) * 0.5
    for name in ("a", "c", "h", "d"):
        np.testing.assert_array_equal(out[name], expected[name], err_msg=name)
    total = records["a"] + records["c"][:, 2].astype(np.int32).astype(np.uint32)
    np.testing.assert_array_equal(
        results, (total + records["d"] + COUNT * 1000 + 16).astype(np.uint32)
    )


def test_64_bit_members_beside_narrow_ones(tmp_path, backend):
    source = METAL + (
        "struct W { uchar a; long b; ushort c; ulong2 d; };\n"
        "kernel void k(device W* p [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
        "    p[i].b += p[i].a; p[i].d.y = p[i].d.x + ulong(p[i].c);\n}"
    )
    dtype = np.dtype(
        {
            "names": ["a", "b", "c", "d"],
            "formats": ["u1", "<i8", "<u2", ("<u8", 2)],
            "offsets": [0, 8, 16, 32],
            "itemsize": 48,
        }
    )
    records = _random(dtype)
    if backend == "wgsl":  # It has no vectors of 64-bit integers.
        with pytest.raises(WideIntegerUnsupportedError):
            _translate(tmp_path, source, "metal", backend)
        return
    (out,) = _run(
        tmp_path,
        _translate(tmp_path, source, "metal", backend),
        records,
        backend=backend,
    )
    np.testing.assert_array_equal(out["b"], records["b"] + records["a"])
    np.testing.assert_array_equal(out["d"][:, 1], records["d"][:, 0] + records["c"])
    np.testing.assert_array_equal(out["c"], records["c"])


def test_buffers_of_plain_narrow_values(tmp_path, backend):
    """``uchar*``, ``short2*`` and ``half*`` hold one, four and two bytes for each element."""
    source = METAL + (
        "uchar twice(device const uchar* p, uint i) { return p[i] * 2; }\n"
        "kernel void k(device uchar* a [[buffer(0)]], device short2* b [[buffer(1)]], device half* c [[buffer(2)]],\n"
        "              device float* o [[buffer(3)]], uint i [[thread_position_in_grid]]) {\n"
        "    o[i] = float(a[i]) + float(b[i].y) + float(c[i]); a[i] = twice(a, i); b[i].x = short(i) - 4; c[i] *= 2.0h;\n}"
    )
    narrow, pairs = _random("u1"), _random(np.dtype([("x", "<i2"), ("y", "<i2")]))
    halves = np.linspace(-3, 3, COUNT).astype("<f2")
    a, b, c, results = _run(
        tmp_path,
        _translate(tmp_path, source, "metal", backend),
        narrow,
        pairs,
        halves,
        np.zeros(COUNT, "<f4"),
        backend=backend,
    )
    np.testing.assert_array_equal(a, narrow * np.uint8(2))
    np.testing.assert_array_equal(b["x"], np.arange(COUNT) - 4)
    np.testing.assert_array_equal(b["y"], pairs["y"])
    np.testing.assert_array_equal(c, halves * np.float16(2))
    np.testing.assert_array_equal(results, narrow + pairs["y"].astype("<f4") + halves)


def test_hlsl_keeps_buffers_of_16_bit_values(tmp_path):
    """HLSL has 16-bit types, so only 8-bit numbers and one-byte flags make a buffer one of words."""
    source = METAL + (
        "struct S { half h; packed_half3 p; ushort3 v; };\n"
        "struct F { bool f; ushort c; };\n"
        "kernel void k(device S* s [[buffer(0)]], device F* f [[buffer(1)]], device uchar* b [[buffer(2)]],\n"
        "              uint i [[thread_position_in_grid]]) { s[i].h = 1; f[i].c = 2; b[i] = 3; }"
    )
    code = _translate(tmp_path, source, "metal", "directx")
    assert re.findall(r"RWStructuredBuffer<(\w+)> (\w)", code) == [
        ("__crossgl_half_storage_S_layout", "s"),
        ("uint", "f"),
        ("uint", "b"),
    ]


HALF_MATRICES = (
    METAL + """struct S { half h; packed_half3 g; half2x2 m; ushort3 v; half r[3]; };
kernel void k(device S* p [[buffer(0)]], device float* o [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    S s = p[i];
    o[i] = s.h + s.g.z + s.m[1].x + s.v.z + s.r[2];
    p[i].m[1] *= 2.0h;
    p[i].m[0] += p[i].g.xy;
    p[i].m[0][1] = 9;
    p[i].g.y = s.r[0];
    p[i].v.x += 3;
    p[i].r[i % 3] = 7;
}"""
)


@pytest.mark.parametrize("layout", ["widened", "source"])
def test_hlsl_members_of_halves_and_half_matrices(tmp_path, layout):
    dtype = np.dtype(
        {
            "names": ["h", "g", "m", "v", "r"],
            "formats": ["<f2", ("<f2", 3), ("<f2", (2, 2)), ("<u2", 3), ("<f2", 3)],
            "offsets": [0, 2, 8, 16, 24],
            "itemsize": 32,
        }
    )
    records = np.zeros(COUNT, dtype)
    for scale, name in enumerate(dtype.names, 1):
        values = np.arange(records[name].size) * scale / (1 if name == "v" else 4)
        records[name] = values.reshape(records[name].shape)
    code = _translate(tmp_path, HALF_MATRICES, "metal", "directx", layout)
    after, results = _run(
        tmp_path, code, records, np.zeros(COUNT, "<f4"), backend="directx"
    )
    expected = records.copy()
    expected["m"][:, 1] *= 2
    expected["m"][:, 0] += records["g"][:, :2]
    expected["m"][:, 0, 1] = 9
    expected["g"][:, 1] = records["r"][:, 0]
    expected["v"][:, 0] += 3
    index = np.arange(COUNT)
    expected["r"][index, index % 3] = 7
    for name in dtype.names:
        np.testing.assert_array_equal(after[name], expected[name], err_msg=name)
    total = records["h"] + records["g"][:, 2] + records["m"][:, 1, 0]
    np.testing.assert_array_equal(
        results, total + records["v"][:, 2] + records["r"][:, 2]
    )


def test_a_vector_lane_of_a_padded_buffer_is_stored(tmp_path):
    """The Metal reader's helper that stores one lane takes the buffer with its declared layout."""
    source = METAL + (
        "struct S { float a; float3 b; float2x2 m; };\n"
        "kernel void k(device S* p [[buffer(0)]], uint i [[thread_position_in_grid]]) { p[i].m[i & 1][1] = 2; }"
    )
    dtype = np.dtype(
        {
            "names": ["a", "b", "m"],
            "formats": ["<f4", ("<f4", 3), ("<f4", (2, 2))],
            "offsets": [0, 16, 32],
            "itemsize": 48,
        }
    )
    records = np.zeros(COUNT, dtype)
    records["b"] = 5
    code = _translate(tmp_path, source, "metal", "directx", "widened")
    (after,) = _run(tmp_path, code, records, backend="directx")
    expected = records.copy()
    index = np.arange(COUNT)
    expected["m"][index, index % 2, 1] = 2
    for name in dtype.names:
        np.testing.assert_array_equal(after[name], expected[name], err_msg=name)


def test_the_default_widens(tmp_path):
    """Each narrow value takes 32 bits, the layout the runtime binding manifest reports."""
    code = _translate(tmp_path, MIXED["metal"], "metal", layout="widened")
    assert "P p[]" in code
    path = tmp_path / "kernel.metal"
    assert code == crosstl.translate(str(path), backend="opengl", format_output=False)


def test_the_setting_is_checked(tmp_path):
    with pytest.raises(NarrowBufferLayoutError, match="must be 'widened' or 'source'"):
        _translate(tmp_path, MIXED["metal"], "metal", layout="packed")
    for backend in ("cgl", "metal"):
        with pytest.raises(
            NarrowBufferLayoutError, match="only by the OpenGL, DirectX, SPIR-V"
        ):
            _translate(tmp_path, MIXED["metal"], "metal", backend=backend)


def test_command_line(tmp_path):
    source, output = tmp_path / "kernel.metal", tmp_path / "kernel.glsl"
    source.write_text(MIXED["metal"])
    command = ["translate", str(source), "--backend", "opengl", "--output", str(output)]
    assert main([*command, "--narrow-buffer-layout", "source"]) == 0
    assert re.search(r"uint p\[\];", output.read_text())


def test_project_option(tmp_path):
    (tmp_path / "kernel.metal").write_text(MIXED["metal"])
    options = {
        "metal": {"target_options": {"opengl": {"narrow_buffer_layout": "source"}}}
    }
    config = ProjectConfig(
        root=tmp_path,
        source_roots=(".",),
        include_patterns=("*.metal",),
        targets=("opengl", "directx"),
        output_dir="out",
        source_options=options,
    )
    report = translate_project(config).to_json()
    artifacts = {artifact["target"]: artifact for artifact in report["artifacts"]}
    assert {a["status"] for a in artifacts.values()} == {"translated"}, report
    assert artifacts["opengl"]["provenance"]["narrowBufferLayout"] == "source"
    assert "narrowBufferLayout" not in artifacts["directx"]["provenance"]
    code = (tmp_path / artifacts["opengl"]["path"]).read_text()
    assert re.search(r"uint p\[\];", code)


def test_what_words_cannot_hold_is_refused(tmp_path):
    source = """struct M { uint16_t a; float16_t3x3 m; };
RWStructuredBuffer<M> p : register(u0);
[numthreads(1, 1, 1)] void main(uint3 i : SV_DispatchThreadID) { p[i.x].a = 1; }"""
    with pytest.raises(
        StructuredLayoutUnsupportedError, match="cannot be split into words"
    ):
        _translate(tmp_path, source, "hlsl")
