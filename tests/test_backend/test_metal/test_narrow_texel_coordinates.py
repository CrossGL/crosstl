"""16-bit texel coordinates, and a vertex point size in a structure the fragment stage also takes."""

import shutil
import subprocess

import pytest

import crosstl

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"

IMAGES = """
kernel void copy(texture3d<float, access::read_write> t [[texture(0)]],
                 texture2d<float, access::read> r [[texture(1)]],
                 texture2d_array<float, access::write> w [[texture(2)]],
                 uint3 g [[thread_position_in_grid]],
                 ushort2 h [[thread_position_in_threadgroup]]) {
  float4 v = t.read(ushort3(g));
  t.write(v * 2, ushort3(g));
  w.write(r.read(h) + r.read(ushort2(g.xy)), h, ushort(g.z));
}
"""

POINTS = """
struct VOut { float4 position [[position]]; float4 color; float size [[point_size]]; };
vertex VOut vs(uint i [[vertex_id]], constant float4* p [[buffer(0)]]) {
  VOut o; o.position = p[i]; o.color = p[i]; o.size = 4; return o;
}
fragment float4 fs(VOut in [[stage_in]]) { return in.color%s; }
"""


def _translate(tmp_path, source, backend):
    path = tmp_path / "program.metal"
    path.write_text(HEADER + source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _run(command):
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_hlsl_reads_and_writes_texels_at_16_bit_coordinates(tmp_path):
    out = _translate(tmp_path, IMAGES, "directx")

    assert "t[uint16_t3(g)] = " in out
    assert "r[h] + r[uint16_t2(g.xy)]" in out
    if shutil.which("dxc") is None:
        return
    path = tmp_path / "program.hlsl"
    path.write_text(out)
    sizes = [
        part for axis in "XYZ" for part in ("-D", f"CROSSGL_WORKGROUP_SIZE_{axis}=1")
    ]
    _run(
        "dxc -T cs_6_2 -enable-16bit-types -E CSMain".split() + sizes + [str(path)],
    )


def test_hlsl_refuses_a_floating_point_texel_coordinate(tmp_path):
    path = tmp_path / "program.cgl"
    path.write_text("""
shader S {
    image2D t @binding(0);
    compute {
        layout(local_size_x = 1) in;
        void main() { imageStore(t, f16vec2(1.0), vec4(0.0)); }
    }
}
""")
    with pytest.raises(ValueError, match="integer coordinate"):
        crosstl.translate(str(path), backend="directx", format_output=False)


def test_spirv_leaves_out_a_point_size_no_fragment_reads(tmp_path):
    out = _translate(tmp_path, POINTS % "", "vulkan")

    assert out.count("BuiltIn PointSize") == 1
    if shutil.which("spirv-as") is None or shutil.which("spirv-val") is None:
        return
    source, module = tmp_path / "program.spvasm", tmp_path / "program.spv"
    source.write_text(out)
    target = ["--target-env", "vulkan1.1"]
    _run(["spirv-as", *target, str(source), "-o", str(module)])
    _run(["spirv-val", *target, str(module)])


def test_spirv_refuses_a_point_size_a_fragment_reads(tmp_path):
    with pytest.raises(ValueError, match="PointSize"):
        _translate(tmp_path, POINTS % " * in.size", "vulkan")
