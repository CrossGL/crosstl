"""Buffers read and written as another element type through a pointer that a structure holds (#2167)."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

import crosstl

RUN = """
import json, moderngl, struct, sys
shader, words, size = json.load(sys.stdin)
context = moderngl.create_standalone_context(require=430, backend="egl")
source = context.buffer(struct.pack(f"{len(words)}I", *words))
result = context.buffer(struct.pack(f"{size}I", *[0xDEADBEEF] * size))
source.bind_to_storage_buffer(0)
result.bind_to_storage_buffer(1)
context.compute_shader(shader).run(1)
print(json.dumps(struct.unpack(f"{size}I", result.read())))
"""
GUARD = 0xDEADBEEF
WORDS = [0x3F800000 + i for i in range(32)]
# NaN, infinity, a negative zero and a subnormal value, which only integers move.
WORDS[8:12] = WORDS[16:20] = [0x7FC01234, 0xFF800000, 0x80000000, 1]
KERNEL = """#include <metal_stdlib>
using namespace metal;
struct Cursor {{ const device uint* input; device uint* output; }};
struct Outer {{ int stride; Cursor cursor; }};
static uint{n} fetch(thread const Outer& o, int row) {{
    return reinterpret_cast<const device uint{n}*>(&o.cursor.input[row * o.stride])[1];
}}
kernel void views(const device uint* inputs [[buffer(0)]], device uint* results [[buffer(1)]]) {{
    Outer o;
    o.stride = {n};
    o.cursor.input = inputs + {n};
    o.cursor.output = results;
    Cursor copy = o.cursor;
    copy.output += {n};
    device float{n}* floats = reinterpret_cast<device float{n}*>(copy.output);
    floats[0] = reinterpret_cast<const device float{n}*>(inputs)[0];
    reinterpret_cast<device uint{n}*>(&copy.output[{n}])[1] = fetch(o, 2);
}}
"""
LOADER = """#include <metal_stdlib>
using namespace metal;
template <typename T, int W, int N>
struct Loader {
    struct alignas(8) Row { uint8_t v[sizeof(T) * W]; };
    const int stride; const device T* source; threadgroup T* tile;
    Loader(const device T* s, int l, threadgroup T* t) : stride(l), source(s), tile(t) {}
    void load() const {
        for (int i = 0; i < N; i++)
            *((threadgroup Row*)(&tile[i * W])) = *((const device Row*)(&source[i * stride]));
    }
    void next() { source += 2; }
};
[[max_total_threads_per_threadgroup(1)]]
kernel void loads(const device uint* inputs [[buffer(0)]], device uint* results [[buffer(1)]]) {
    threadgroup uint tile[8];
    Loader<uint, 4, 2> loader(inputs, 6, tile);
    loader.next();
    loader.load();
    for (int i = 0; i < 8; i++) results[i] = tile[i];
}
"""


def _translate(tmp_path, source, target):
    path = tmp_path / "kernel.metal"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), target, format_output=False)


def _run(code, size):
    version, rest = code.split("\n", 1)
    macros = [f"#define CROSSGL_WORKGROUP_SIZE_{axis} 1" for axis in "XYZ"]
    ran = subprocess.run(
        [sys.executable, "-c", RUN],
        input=json.dumps(["\n".join([version, *macros, rest]), WORDS, size]),
        capture_output=True,
        text=True,
    )
    if "ModuleNotFoundError" in ran.stderr or "create_standalone" in ran.stderr:
        pytest.skip("no OpenGL 4.3 context")
    assert ran.returncode == 0, ran.stderr + code
    return json.loads(ran.stdout)


@pytest.mark.parametrize("lanes", [2, 4])
def test_a_view_of_a_pointer_member_keeps_its_offset_and_bits(tmp_path, lanes):
    code = _translate(tmp_path, KERNEL.format(n=lanes), "opengl")
    expected = [GUARD] * (6 * lanes)
    expected[lanes : 2 * lanes] = WORDS[:lanes]
    expected[3 * lanes : 4 * lanes] = WORDS[4 * lanes : 5 * lanes]
    assert _run(code, len(expected)) == expected


def test_a_record_copy_from_a_pointer_member_moves_whole_rows(tmp_path):
    code = _translate(tmp_path, LOADER, "opengl")
    assert _run(code, 10) == [*WORDS[2:6], *WORDS[8:12], GUARD, GUARD]


@pytest.mark.parametrize("target", ["directx", "metal", "vulkan", "wgsl"])
def test_other_targets_write_the_views(tmp_path, target):
    assert _translate(tmp_path, KERNEL.format(n=2), target)
