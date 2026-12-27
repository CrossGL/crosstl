"""Metal import of ``array<T, N>`` member functions and of library receivers in files with struct methods.

``metal::array<T, N>`` declares ``size()``, ``max_size()``, ``empty()``, ``front()``, ``back()`` and ``data()``
(``<metal_array>``). CrossGL imports the array as ``T[N]``, and the importer copied each call verbatim, so HLSL
output had a member reference on ``float [4]`` that DXC rejects. The constant members are now imported as
constants, ``front()`` and ``back()`` as subscripts, and ``data()`` is refused.

A file that defines a struct method runs the struct-method lowering pass over every ``receiver.member(...)`` call.
That pass refused a call whose receiver was declared with a library template it did not know, so ``array``,
``sparse_color``, ``mesh`` and ``patch_control_point`` receivers failed only because the file also had a method, as
in Apple's ModernRenderingWithMetal sample (``sparse_color<vec<xhalf, 4>> v``; ``v.resident()``). The pass now
leaves them to the importer, which lowers each of them.
"""

from __future__ import annotations

import re
import shutil
import struct
import subprocess
import textwrap

import pytest

import crosstl

ARRAY_MEMBERS = textwrap.dedent("""
    #include <metal_stdlib>
    using namespace metal;

    kernel void probe(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
        array<float, 4> a = {1.0, 2.0, 3.0, 4.0};
        a.back() = 8.0;
        float total = 0.0;
        for (uint k = 0; k < a.size(); ++k) {
            total += a[k];
        }
        out[4 * i] = float(a.size()) + float(a.max_size());
        out[4 * i + 1] = a.empty() ? -1.0 : 1.0;
        out[4 * i + 2] = a.front() + a.back();
        out[4 * i + 3] = total;
    }
    """)

ARRAY_DATA = textwrap.dedent("""
    #include <metal_stdlib>
    using namespace metal;

    kernel void probe(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
        array<float, 2> a = {1.0, 2.0};
        thread float* p = a.data();
        out[i] = p[1];
    }
    """)

STRUCT_METHOD = """
    struct Scale {
        float k;
        float apply(float x) const { return k * x; }
    };
"""

SPARSE_WITH_METHOD = textwrap.dedent(f"""
    #include <metal_stdlib>
    using namespace metal;
    typedef half xhalf;
    {STRUCT_METHOD}
    half4 read_material(texture2d<xhalf> texture, float2 uv) {{
        constexpr sampler samp(filter::linear);
        sparse_color<vec<xhalf, 4>> v = texture.sparse_sample(samp, uv);
        if (v.resident())
            return v.value();
        return texture.sample(samp, uv);
    }}

    fragment half4 probe(float4 position [[position]], texture2d<half> albedo [[texture(0)]]) {{
        Scale s;
        s.k = 0.5;
        return read_material(albedo, position.xy * s.apply(1.0));
    }}
    """)

ARRAY_WITH_METHOD = textwrap.dedent(f"""
    #include <metal_stdlib>
    using namespace metal;
    {STRUCT_METHOD}
    kernel void probe(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {{
        array<float, 4> a = {{1.0, 2.0, 3.0, 4.0}};
        Scale s;
        s.k = float(a.size());
        out[i] = s.apply(a[i & 3]);
    }}
    """)

MESH_WITH_METHOD = textwrap.dedent(f"""
    #include <metal_stdlib>
    using namespace metal;
    {STRUCT_METHOD}
    struct Vertex {{ float4 position [[position]]; }};
    using Triangle = metal::mesh<Vertex, void, 3, 1, topology::triangle>;

    [[mesh]] void probe(Triangle output, uint lane [[thread_index_in_threadgroup]]) {{
        Scale s;
        s.k = 0.5;
        output.set_primitive_count(1);
        if (lane < 3) {{
            Vertex v;
            v.position = float4(s.apply(float(lane)), 0.0, 0.0, 1.0);
            output.set_vertex(lane, v);
            output.set_index(lane, lane);
        }}
    }}
    """)


def _translate(tmp_path, source, backend, name="probe.metal"):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _run(command, cwd):
    result = subprocess.run(
        command, capture_output=True, text=True, timeout=180, cwd=cwd
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result


def _compile_metal(tmp_path, code):
    if shutil.which("xcrun") is None:
        return
    source = tmp_path / "translated.metal"
    source.write_text(code, encoding="utf-8")
    result = subprocess.run(
        ["xcrun", "-sdk", "macosx", "metal", "-c", str(source), "-o", "/dev/null"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if "unable to find utility" in result.stderr:
        return
    assert result.returncode == 0, result.stderr + code


def _run_metal(code, words):
    """Dispatch one thread of the translated kernel; return ``words`` floats of buffer 0."""
    Metal = pytest.importorskip("Metal")
    device = Metal.MTLCreateSystemDefaultDevice()
    if device is None:
        pytest.skip("no Metal device")
    library, error = device.newLibraryWithSource_options_error_(code, None, None)
    assert library is not None, error
    entry = re.search(r"kernel void (\w+)\(", code).group(1)
    pipeline, error = device.newComputePipelineStateWithFunction_error_(
        library.newFunctionWithName_(entry), None
    )
    assert pipeline is not None, error
    size = 4 * words
    buffer = device.newBufferWithLength_options_(
        size, Metal.MTLResourceStorageModeShared
    )
    command = device.newCommandQueue().commandBuffer()
    encoder = command.computeCommandEncoder()
    encoder.setComputePipelineState_(pipeline)
    encoder.setBuffer_offset_atIndex_(buffer, 0, 0)
    encoder.dispatchThreads_threadsPerThreadgroup_(
        Metal.MTLSizeMake(1, 1, 1), Metal.MTLSizeMake(1, 1, 1)
    )
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    assert command.error() is None, command.error()
    return list(struct.unpack(f"<{words}f", bytes(buffer.contents().as_buffer(size))))


def test_array_members_import_as_constants_and_subscripts(tmp_path):
    crossgl = _translate(tmp_path, ARRAY_MEMBERS, "cgl")
    flat = " ".join(crossgl.split())
    assert ".size()" not in crossgl and ".max_size()" not in crossgl
    assert ".empty()" not in crossgl and ".front()" not in crossgl
    assert ".back()" not in crossgl
    assert "a[3] = 8.0;" in flat
    assert "k < 4u" in flat
    assert "float(4u) + float(4u)" in flat
    assert "false ? (-1.0) : 1.0" in flat
    assert "a[0] + a[3]" in flat


def test_array_members_compute_what_the_source_computes(tmp_path):
    native = _run_metal(ARRAY_MEMBERS, 4)
    assert native == [8.0, 1.0, 9.0, 14.0]
    metal = _translate(tmp_path, ARRAY_MEMBERS, "metal")
    assert not re.search(r"\.(size|max_size|empty|front|back)\(\)", metal), metal
    _compile_metal(tmp_path, metal)
    assert _run_metal(metal, 4) == native


def test_array_members_reach_hlsl_as_valid_code(tmp_path):
    hlsl = _translate(tmp_path, ARRAY_MEMBERS, "directx")
    assert not re.search(r"\.(size|max_size|empty|front|back)\(\)", hlsl), hlsl
    dxc = shutil.which("dxc")
    if dxc is None:
        pytest.skip("dxc is not installed")
    (tmp_path / "probe.hlsl").write_text(hlsl, encoding="utf-8")
    entry = re.search(r"\]\s*void (\w+)\(", hlsl).group(1)
    _run(
        [dxc, "-T", "cs_6_0", "-E", entry, "probe.hlsl", "-Fo", "probe.dxil"], tmp_path
    )


def test_array_members_reach_glsl_as_valid_code(tmp_path):
    glsl = _translate(tmp_path, ARRAY_MEMBERS, "opengl")
    assert not re.search(r"\.(size|max_size|empty|front|back)\(\)", glsl), glsl
    validator = shutil.which("glslangValidator")
    if validator is None:
        pytest.skip("glslangValidator is not installed")
    path = tmp_path / "probe.comp"
    path.write_text(glsl, encoding="utf-8")
    _run([validator, "-S", "comp", str(path)], tmp_path)


def test_array_data_is_the_pointer_to_the_first_element(tmp_path):
    crossgl = _translate(tmp_path, ARRAY_DATA, "cgl")
    assert "float* p = (&a[0]);" in crossgl
    metal = _translate(tmp_path, ARRAY_DATA, "metal")
    assert re.search(r"thread float ?\* ?p = &a\[0\];", metal)


def test_array_data_keeps_the_address_space(tmp_path):
    source = """
    #include <metal_stdlib>
    using namespace metal;
    struct Sizes { int count; array<int, 5> extent; };
    kernel void probe(constant Sizes& sizes [[buffer(0)]], device int* out [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
        auto extent = sizes.extent.data();
        extent += sizes.count;
        out[i] = extent[i];
    }
    """
    metal = _translate(tmp_path, source, "metal")
    assert re.search(r"constant int ?\* ?extent = &sizes\.extent\[0\];", metal)


@pytest.mark.parametrize(
    "source, expected",
    [
        (SPARSE_WITH_METHOD, "textureResident("),
        (ARRAY_WITH_METHOD, "float(4u)"),
        (MESH_WITH_METHOD, "SetMeshOutputCounts"),
    ],
    ids=["sparse_color", "array", "mesh"],
)
def test_library_receivers_survive_struct_method_lowering(tmp_path, source, expected):
    crossgl = _translate(tmp_path, source, "cgl")
    assert expected in crossgl, crossgl
    assert "Scale__apply" in crossgl or "Scale_apply" in crossgl, crossgl


def test_sparse_receiver_with_struct_method_reaches_hlsl(tmp_path):
    hlsl = _translate(tmp_path, SPARSE_WITH_METHOD, "directx")
    assert "CheckAccessFullyMapped" in hlsl, hlsl
    dxc = shutil.which("dxc")
    if dxc is None:
        pytest.skip("dxc is not installed")
    (tmp_path / "probe.hlsl").write_text(hlsl, encoding="utf-8")
    entry = re.search(r"(\w+)\([^)]*\)\s*:\s*SV_TARGET", hlsl, re.I).group(1)
    _run(
        [
            dxc,
            "-T",
            "ps_6_2",
            "-enable-16bit-types",
            "-E",
            entry,
            "probe.hlsl",
            "-Fo",
            "probe.dxil",
        ],
        tmp_path,
    )


def test_array_receiver_with_struct_method_runs(tmp_path):
    metal = _translate(tmp_path, ARRAY_WITH_METHOD, "metal")
    _compile_metal(tmp_path, metal)
    assert _run_metal(metal, 1) == _run_metal(ARRAY_WITH_METHOD, 1) == [4.0]
