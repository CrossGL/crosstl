"""Buffers whose elements Mojo and rust-gpu lay out differently, and that hold 8-, 16- or 64-bit values."""

import struct

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tools.coverage import validators

MATERIALS = """
enum class Kind : unsigned char { matte, metal, glass };
struct Material { float3 albedo; float rough; float ior; Kind kind; short id; };
__device__ float weight(const Material* m, int i) { return m[i].kind == Kind::metal ? 1.f : 2.f; }
__global__ void run(const Material* m, float* o, Material* w) {
    int i = threadIdx.x;
    o[i] = m[i].albedo.y * m[i].ior + weight(m, i) + m[i].id;
    Material c = m[i];
    c.rough = 9.f;
    w[i] = c;
    w[i].id = -3;
    w[i].kind = Kind::glass;
}
"""

WIDE = """
struct Entry { float3 position; float mass; long long key; };
__global__ void run(const Entry* e, float* o) {
    o[threadIdx.x] = e[threadIdx.x].position.y + (float)e[threadIdx.x].key;
}
"""


def _words(*materials):
    data = b"".join(struct.pack("<5fBxh", *material) for material in materials)
    return list(struct.unpack(f"<{len(data) // 4}I", data))


@pytest.mark.parametrize("target", ["rust", "mojo"])
@pytest.mark.parametrize("source", [MATERIALS, WIDE], ids=["narrow", "wide"])
def test_the_elements_become_words(tmp_path, source, target):
    path = tmp_path / "kernel.cu"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "&[u32]" in code or "UnsafePointer[UInt32, MutAnyOrigin]" in code
    if validators.available(target):
        result = validators.validate(target, code, "compute")
        assert result.accepted, result.log


@pytest.mark.parametrize("target", ["rust", "opengl", "vulkan"])
def test_the_values_keep_their_bytes(tmp_path, target):
    materials = _words((1, 2, 3, 4, 5, 1, 7), (2, 4, 6, 8, 10, 0, -9))
    options = {} if target == "rust" else {"narrow_buffer_layout": "source"}
    _read, values, written = kernel_values(
        tmp_path,
        MATERIALS,
        target,
        [("I", materials), ("f", [0.0] * 2), ("I", [0xFFFFFFFF] * 12)],
        1,
        suffix=".cu",
        source_options={"threadgroup_size": [2, 1, 1]},
        **options,
    )
    assert list(values) == [18.0, 33.0]
    expected = _words((1, 2, 3, 9, 5, 2, -3), (2, 4, 6, 9, 10, 2, -3))
    for index in (5, 11):
        expected[index] |= 0xFF00  # the byte of padding keeps what the buffer held
    assert [value & 0xFFFFFFFF for value in written] == expected


def test_a_layout_the_target_has_stays_a_structure(tmp_path):
    source = "struct P { float a; unsigned char b; };\n__global__ void run(P* p) { p[0].a = p[1].b; }"
    path = tmp_path / "kernel.cu"
    path.write_text(source)
    for target, text in (
        ("rust", "p: &mut [P]"),
        ("mojo", "p: UnsafePointer[P, MutAnyOrigin]"),
    ):
        code = crosstl.translate(str(path), backend=target, format_output=False)
        assert text in code
