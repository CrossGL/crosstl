"""An unmarked array of structured buffers holds std430 elements, like a single buffer."""

import shutil
import subprocess

import pytest

import crosstl

SOURCE = """
shader Arrays {
    struct Item { float a; vec3 b; }
    StructuredBuffer<vec3> single;
    StructuredBuffer<vec3> points[2];
    StructuredBuffer<Item> items[2];
    RWStructuredBuffer<vec3> outputs[3];
    RWStructuredBuffer<float> result;
    float third(StructuredBuffer<vec3> v, uint i) { return v[i].z; }
    vec3 pick(StructuredBuffer<vec3> v[2], uint i) { return v[1][i]; }
    void fill(RWStructuredBuffer<vec3> w[3], uint k, uint i) {
        w[k][i] = vec3(1.0, 2.0, 3.0);
        w[2][i] = vec3(4.0, 5.0, 6.0);
        w[0][i].y = 7.0;
    }
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            result[0] = single[1].y + points[1][1].y;
            result[1] = items[1][i].b.y;
            result[2] = third(points[i], 1u) + pick(points, 1u).x;
            result[3] = float(points[1].length());
            fill(outputs, 1u, i);
        }
    }
}
"""


def translate(tmp_path, backend):
    source = tmp_path / "arrays.cgl"
    source.write_text(SOURCE)
    return crosstl.translate(str(source), backend=backend, format_output=False)


def test_hlsl_reads_arrays_of_buffers_at_std430_offsets(tmp_path):
    code = translate(tmp_path, "directx")
    assert "struct vec3_stride16 {\n    float3 value;\n    uint padding0;\n};" in code
    assert "\nStructuredBuffer<vec3_stride16> points[2]" in code
    assert "points[1][1].value.y" in code
    # Item is 32 bytes with b at byte 16.
    assert (
        "    float a;\n    uint padding0[3];\n    float3 b;\n    uint padding1;" in code
    )
    assert "\nStructuredBuffer<Item_layout> items[2]" in code
    assert "third(points[i], 1u)" in code
    assert "float3 pick(StructuredBuffer<vec3_stride16> v[2], uint i)" in code
    assert "w[k][i].value = float3(1.0, 2.0, 3.0);" in code
    assert "w[0][i].value.y = 7.0;" in code
    if shutil.which("dxc") is None:
        pytest.skip("dxc is not installed")
    output = tmp_path / "arrays.hlsl"
    output.write_text(code)
    compiled = subprocess.run(
        ["dxc", "-T", "cs_6_0", "-E", "CSMain", str(output)],
        capture_output=True,
        text=True,
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
