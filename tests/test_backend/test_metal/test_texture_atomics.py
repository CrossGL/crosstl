"""Atomic operations on the texels of Metal textures, and ``texture.fence()``."""

import re

import pytest

import crosstl
from crosstl.backend.import_refusals import MetalImportRefused
from tools.coverage import validators

TARGETS = ("vulkan", "directx", "opengl", "slang")
LANGUAGES = {"vulkan": "spirv", "directx": "hlsl", "opengl": "glsl"}

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"

HELPERS = HEADER + """
constant uint kSlots = 4;
static uint claim(texture2d<uint, access::read_write> t, uint2 p, uint n) {
  return t.atomic_fetch_add(p, uint4(n)).x;
}
static bool raise(texture2d_array<int, access::read_write> t, uint2 p, uint layer, int value) {
  int4 expected = t.atomic_load(p, layer);
  bool stored = false;
  for (uint i = 0; i < 8 && !stored; i++) {
    stored = t.atomic_compare_exchange_weak(p, layer, &expected, int4(max(expected.x, value)));
  }
  return stored;
}
kernel void count(texture2d<uint, access::read_write> t [[texture(0)]],
                  texture2d_array<int, access::read_write> a [[texture(1)]],
                  array<texture3d<uint, access::read_write>, kSlots> v [[texture(2)]],
                  texture_buffer<uint, access::read_write> b [[texture(6)]],
                  device uint* o [[buffer(0)]], uint3 g [[thread_position_in_grid]]) {
  uint n = claim(t, g.xy, 3);
  bool stored = raise(a, g.xy, g.z, int(n));
  uint4 old = v[g.x % kSlots].atomic_exchange(g, uint4(n));
  v[1].atomic_fetch_or(g, uint4(1));
  b.atomic_store(uint4(n), g.x);
  b.fence();
  o[0] = b.atomic_load(g.x).x + old.x + old.y + old.w + uint(stored);
  t.atomic_fetch_sub(g.xy, uint4(2));
  t.fence();
  o[1] = t.read(g.xy).x;
}
"""


def translated(tmp_path, source, target, **options):
    path = tmp_path / "program.metal"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), target, format_output=False, **options)


def check_compiles(code, target, stage="compute"):
    language = LANGUAGES.get(target, target)
    if not validators.available(language):
        pytest.skip(f"no compiler for {target}")
    verdict = validators.validate(language, code, stage)
    assert verdict.accepted, verdict.log


@pytest.mark.parametrize("target", TARGETS)
def test_atomics_in_helpers_arrays_and_loops_compile(tmp_path, target):
    check_compiles(translated(tmp_path, HELPERS, target), target)


PLACES = {
    "texture1d": "g.x",
    "texture1d_array": "g.x, g.y",
    "texture2d": "g.xy",
    "texture2d_array": "g.xy, g.z",
    "texture3d": "g",
    "texture_buffer": "g.x",
}


@pytest.mark.parametrize("shape", sorted(PLACES))
@pytest.mark.parametrize("target", TARGETS)
def test_every_operation_compiles(tmp_path, target, shape):
    place = PLACES[shape]
    lines = [
        f"r += t.atomic_{name}({place}, int4(int(g.y)));"
        for name in (
            "fetch_add",
            "fetch_sub",
            "fetch_and",
            "fetch_or",
            "fetch_xor",
            "fetch_min",
            "fetch_max",
            "exchange",
        )
    ]
    source = (
        HEADER
        + f"kernel void f({shape}<int, access::read_write> t [[texture(0)]], device int4* o [[buffer(0)]],\n"
        "  uint3 g [[thread_position_in_grid]]) {\n"
        f"  int4 r = t.atomic_load({place});\n  "
        + "\n  ".join(lines)
        + f"\n  if (t.atomic_compare_exchange_weak({place}, &r, int4(5))) t.atomic_store(r, {place});\n"
        "  o[0] = r;\n}\n"
    )
    check_compiles(translated(tmp_path, source, target), target)


def test_the_format_follows_the_texture_through_calls(tmp_path):
    code = translated(tmp_path, HELPERS, "cgl")
    assert re.search(r"count\(uimage2D t @texture\(0\) @readwrite @r32ui,", code)
    assert "iimage2DArray a @texture(1) @readwrite @r32i" in code
    assert "uint claim(uimage2D t @readwrite @r32ui" in code


def test_an_operation_returns_four_components(tmp_path):
    source = HEADER + """
kernel void f(texture2d<uint, access::read_write> t [[texture(0)]], device uint4* o [[buffer(0)]],
              uint2 g [[thread_position_in_grid]]) {
  o[0] = t.atomic_fetch_max(g, o[1]);
  o[2].x = t.atomic_fetch_sub(g, 2u).x;
}
"""
    code = translated(tmp_path, source, "cgl")
    assert "uvec4(imageAtomicMax(t, g, buffer_load(o, 1).x), 0, 0, 1)" in code
    assert "o[2].x = imageAtomicAdd(t, g, (0u - 2u))" in code


def test_a_fence_orders_nothing_the_other_languages_leave_open(tmp_path):
    source = HEADER + """
kernel void f(texture2d<uint, access::read_write> t [[texture(0)]], device uint* o [[buffer(0)]],
              uint2 g [[thread_position_in_grid]]) {
  t.write(t.read(g) + 1, g);
  t.fence();
  o[0] = t.read(g).x;
}
"""
    assert "fence" not in translated(tmp_path, source, "cgl")
    metal = translated(tmp_path, source, "metal")
    assert metal.count("t.fence();") == 1
    assert metal.index("t.write(") < metal.index("t.fence();") < metal.index("o[0] =")


def test_sixty_four_bit_minimum_is_refused(tmp_path):
    source = HEADER + """
kernel void f(texture2d<uint, access::read_write> t [[texture(0)]], uint2 g [[thread_position_in_grid]]) {
  t.atomic_min(g, ulong4(3));
}
"""
    with pytest.raises(MetalImportRefused, match="atomic_min"):
        translated(tmp_path, source, "vulkan")
