"""HLSL keeps bfloat16 vectors and structures in 16-bit buffer elements (issue 1488)."""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.semantics.sizeof_values import bfloat_lanes

STRUCTURES = """
struct Inner { bfloat3 n; bfloat w[3]; };
struct Item { bfloat a; ushort u; bfloat2 v; Inner in[2]; int k; };
bfloat scale(bfloat x, Item s) { return x * s.a + s.in[1].w[2]; }
void bump(device Item& s, bfloat x) { s.a += x; s.in[0].n.y = x; }
kernel void run(device Item* s [[buffer(0)]], const device Item* r [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
  threadgroup Item group[2]; threadgroup Item one; threadgroup bfloat3 lanes[2];
  Item l = r[i];
  l.a *= 2.0f; l.in[1].w[i & 1] = bfloat(3);
  s[i] = l;
  s[i].a += bfloat(1);
  s[i].in[1].w[2] -= 0.5f;
  s[i].v *= bfloat2(2);
  --s[i].in[0].w[1];
  bump(s[i], scale(l.a, s[i]));
  group[0] = l; one = l; lanes[1] = l.in[0].n;
  group[0].a += bfloat(2); one.v += bfloat2(1); lanes[1].x += bfloat(1);
  s[i].a = group[0].a + lanes[1].z + one.v.y;
  if (s[i].a > bfloat(0)) s[i].u = as_type<ushort>(s[i].a);
  s[i].in[0].n = bfloat3(float3(s[i].in[0].n) * 2);
}
"""

VECTORS = """
kernel void run(device bfloat4* q [[buffer(0)]], constant bfloat3& k [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
  q[i] += bfloat4(k, 1);
  q[i + 1] = q[i];
  ++q[i];
  q[i].x = q[i].y;
}
"""

PROGRAMS = {"structures": STRUCTURES, "vectors": VECTORS}


def _hlsl(tmp_path, source):
    path = tmp_path / "shader.metal"
    path.write_text("#include <metal_stdlib>\nusing namespace metal;\n" + source)
    return crosstl.translate(str(path), backend="directx", format_output=False)


@pytest.mark.parametrize("program", list(PROGRAMS))
def test_programs_compile_with_dxc(tmp_path, program):
    compiler = shutil.which("dxc")
    if compiler is None:
        pytest.skip("dxc is not installed")
    shader = tmp_path / "out.hlsl"
    shader.write_text(_hlsl(tmp_path, PROGRAMS[program]))
    size = [f"-DCROSSGL_WORKGROUP_SIZE_{axis}=1" for axis in "XYZ"]
    completed = subprocess.run(
        [compiler, "-T", "cs_6_2", "-E", "CSMain", "-enable-16bit-types", "-WX"]
        + [*size, str(shader)],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_a_structure_is_stored_in_16_bit_members(tmp_path):
    output = _hlsl(tmp_path, STRUCTURES)
    # The registers hold the bits in a uint, the buffer in a uint16_t.
    assert re.search(r"struct Item \{\s*uint a;\s*uint16_t u;\s*uint2 v;", output)
    stored = re.search(r"struct (\w*storage_Item\w*) \{([^}]*)\}", output)
    assert re.search(
        r"uint16_t a;\s*uint16_t u;\s*uint16_t2 v;", stored.group(2)
    ), stored.group(2)
    assert f"RWStructuredBuffer<{stored.group(1)}> s" in output
    # A Metal three-lane vector takes four lanes.
    assert re.search(r"uint16_t3 n;\s*uint16_t \w+;\s*uint16_t w\[3\];", output)


def test_an_update_of_storage_rounds_to_bfloat(tmp_path):
    output = _hlsl(tmp_path, STRUCTURES)
    assert re.search(
        r"s\[uint\(i\)\]\.a = uint16_t\(__crossgl_bfloat16_from_float\(.*"
        r"__crossgl_bfloat16_to_float\(uint\(s\[uint\(i\)\]\.a\)\) \+",
        output,
    )


def test_a_vector_buffer_and_a_vector_constant_are_16_bit(tmp_path):
    output = _hlsl(tmp_path, VECTORS)
    assert "RWStructuredBuffer<uint16_t4> q" in output
    assert re.search(r"cbuffer \w+ : register\(b1\) \{\s*uint16_t3 \w+;", output)


@pytest.mark.parametrize(
    "spelling, lanes",
    [
        ("bfloat", 1),
        ("bfloat16_t", 1),
        ("bfloat3", 3),
        ("bfloat16vec4", 4),
        ("vec2<bfloat16>", 2),
        ("half", None),
        ("bfloat5", None),
    ],
)
def test_the_lanes_of_a_type(spelling, lanes):
    assert bfloat_lanes(spelling) == lanes
