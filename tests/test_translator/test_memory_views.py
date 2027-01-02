"""Pointers to another element type than their buffer's read and write the bytes they do in C (#4429, #5483).

``(device ushort*)words`` steps by two bytes through a buffer of ``uint``, and ``(device float*)(bytes + n)`` reads
the ``float`` at byte ``n`` of a buffer of ``char``. ``semantics.memory_views`` writes such accesses on the buffer's
32-bit words for Slang, WGSL and SPIR-V, and for the programs that the HLSL and GLSL generators refuse.
"""

from __future__ import annotations

import re
import shutil
import struct
import subprocess

import pytest

import crosstl
from crosstl.project import ProjectConfig, translate_project
from crosstl.translator.codegen.directx_values import (
    DirectXPrivatePointerParameterError,
)
from crosstl.translator.codegen.opengl_values import OpenGLPrivatePointerParameterError
from crosstl.translator.codegen.pointer_reinterpret import PointerReinterpretationError
from crosstl.translator.codegen.resource_aggregates import ResourceAggregateError
from tests.conformance.runtimes import provision
from tests.kernel_value_helpers import link_workgroup_tile, vulkan_environment
from tools.coverage import execution, lowering

from .test_memory_pointers import _buffer_arguments

TARGETS = ("vulkan", "wgsl", "slang", "directx", "opengl")
LANGUAGES = {"directx": "hlsl", "opengl": "glsl"}
# HLSL and GLSL output raise the refusal of their generator.
REFUSALS = (
    PointerReinterpretationError,
    DirectXPrivatePointerParameterError,
    OpenGLPrivatePointerParameterError,
)
KERNEL = """#include <metal_stdlib>
using namespace metal;

struct Record { float3 position; packed_float3 normal; half weight; uchar tags[2]; };

static float total(device const float* values, int count) {
  float sum = 0;
  for (device const float* end = values + count; values < end; ++values) sum += *values;
  return sum;
}
static int pick(device const short* values, int index) { return values[index]; }

kernel void run(device const uint* words [[buffer(0)]],
                device const char* bytes [[buffer(1)]],
                device char* dst [[buffer(2)]],
                device float* out [[buffer(3)]],
                uint i [[thread_position_in_grid]]) {
  // Views of 32-bit words.
  out[0] = pick((device const short*)words, 3);
  out[1] = pick((device const short*)(words + 1), 1);
  out[2] = ((device const float*)words)[2];
  out[3] = ((device const uchar*)words)[5];
  out[4] = ((device const half*)words)[7];
  // Views of bytes at a computed offset.
  device const char* row = bytes + 8;
  out[5] = total((device const float*)row, 3);
  out[6] = total((device const float*)(row + 4), 2);
  out[7] = bytes[1];
  out[8] = ((device const float4*)bytes)[1].z;
  // Stores of every width, next to values that have to stay.
  device ushort* shorts = (device ushort*)(dst + 4);
  shorts[1] = 0xBEEF;
  dst[1] = -2;
  *(device half*)(dst + 8) = 1.5h;
  ((device half2*)dst)[3] = half2(0.5h, -2.0h);
  shorts += 7;
  *shorts++ += 3;
  *shorts = shorts[-1];
  device float* floats = (device float*)dst;
  floats[6] = 0.25f;
  floats[6] *= 3.0f;
  ((device float4*)dst)[2].yw = float2(7.0f, 9.0f);
  atomic_fetch_add_explicit((device atomic_uint*)dst + 12, 5u, memory_order_relaxed);
  // A structure with a padded and a packed vector and narrow members.
  device Record& record = *(device Record*)(dst + 64);
  record.position.y = 4.0f;
  record.normal = float3(1.0f, 2.0f, 3.0f);
  record.weight = 6.0h;
  record.tags[1] = 200;
  Record copy = *(device Record*)(dst + 64);
  out[9] = copy.normal.z + copy.position.y * 10.0f + float(copy.weight) * 100.0f + float(copy.tags[1]) * 1000.0f;
  // Local and pointer differences.
  float x = 1.5f;
  out[10] = float(*(thread uint*)&x >> 20);
  out[11] = float((device const float*)(row + 12) - (device const float*)row);
}
"""
WORDS = [0x00010002, 0xFFFD8004, 0x40490FDB, 0x3E00C500, 7, 8]
BYTES = struct.pack("<2b6x8f", 3, -5, *[float(v) for v in range(1, 9)])
DESTINATION = bytes(range(1, 161))


def _half(value):
    return struct.pack("<e", value)


def _expected():
    """``dst`` and ``out`` after the kernel, computed on the bytes."""
    words, data = struct.pack("<6I", *WORDS), bytearray(DESTINATION)

    def store(offset, raw):
        data[offset : offset + len(raw)] = raw

    out = [
        struct.unpack_from("<h", words, 6)[0],
        struct.unpack_from("<h", words, 6)[0],
        struct.unpack_from("<f", words, 8)[0],
        words[5],
        struct.unpack_from("<e", words, 14)[0],
        1.0 + 2.0 + 3.0,
        2.0 + 3.0,
        -5,
        struct.unpack_from("<f", BYTES, 24)[0],
    ]
    store(6, struct.pack("<H", 0xBEEF))
    store(1, struct.pack("<b", -2))
    store(8, _half(1.5))
    store(12, _half(0.5) + _half(-2.0))
    bumped = (struct.unpack_from("<H", data, 18)[0] + 3) & 0xFFFF
    store(18, struct.pack("<HH", bumped, bumped))
    store(24, struct.pack("<f", 0.75))
    store(36, struct.pack("<f", 7.0))
    store(44, struct.pack("<f", 9.0))
    store(48, struct.pack("<I", struct.unpack_from("<I", data, 48)[0] + 5))
    store(64 + 4, struct.pack("<f", 4.0))
    store(64 + 16, struct.pack("<3f", 1.0, 2.0, 3.0))
    store(64 + 28, _half(6.0))
    store(64 + 31, bytes([200]))
    out += [
        3.0 + 40.0 + 600.0 + 200000.0,
        struct.unpack("<I", struct.pack("<f", 1.5))[0] >> 20,
        3.0,
    ]
    return bytes(data), out


def _translate(tmp_path, source, target, suffix=".metal"):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def _assembly(target, code):
    return (
        code
        if target == "vulkan"
        else execution.as_spirv(LANGUAGES.get(target, target), code)
    )


def _vulkan_runtime():
    for runtime in ("vulkan-lavapipe", "vulkan-moltenvk"):
        provisioned = provision(runtime)
        if provisioned.available and provisioned.mode == "host":
            env = dict(provisioned.env)
            if env.get("CROSSTL_CONFORMANCE_VKRUN"):
                return env
    return None


def _run(tmp_path, env, assembly, buffers):
    """The bytes of ``buffers`` after one invocation of the last entry point of the compute ``assembly``."""
    source, binary = tmp_path / "out.spvasm", tmp_path / "out.spv"
    source.write_text(assembly)
    subprocess.run(["spirv-as", str(source), "-o", str(binary)], check=True)
    files = [tmp_path / f"buffer{index}.bin" for index in range(len(buffers))]
    for path, data in zip(files, buffers):
        path.write_bytes(data)
    entries = re.findall(r'OpEntryPoint GLCompute %\S+ "([^"]+)"', assembly)
    assert entries, assembly
    entry = entries[-1]
    ran = subprocess.run(
        [
            env["CROSSTL_CONFORMANCE_VKRUN"],
            str(binary),
            entry,
            *("1", "1", "1"),
            *_buffer_arguments(assembly, files),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        env=vulkan_environment(env),
    )
    assert ran.returncode == 0 and ran.stdout.startswith("ok"), ran.stdout + ran.stderr
    return [path.read_bytes() for path in files]


@pytest.mark.parametrize("target", TARGETS)
def test_views_reach_the_bytes_they_reach_in_c(tmp_path, target):
    code = _translate(tmp_path, KERNEL, target)
    if not shutil.which("spirv-as") or not (
        target == "vulkan" or lowering.can_lower(LANGUAGES.get(target, target))
    ):
        pytest.skip(f"the {target} compiler or spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    assembly = _assembly(target, code)
    assert assembly, code
    buffers = [struct.pack("<6I", *WORDS), BYTES, DESTINATION, bytes(48)]
    words, data, written, out = _run(tmp_path, env, assembly, buffers)
    expected, numbers = _expected()
    assert (words, data) == tuple(buffers[:2])
    assert list(struct.unpack("<12f", out)) == pytest.approx(numbers)
    assert {
        k: (a, b) for k, (a, b) in enumerate(zip(written, expected)) if a != b
    } == {}


CROSSGL = """shader Views {{
    compute {{
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer uint* words;
        buffer uint* other;
        buffer uint* outp;
        uint second(uint16_t* v) {{ return uint(v[1]); }}
        int count(uint16_t* v) {{ return v.length(); }}
        void main() {{ {body} }}
    }}
}}
"""


def _results(tmp_path, target, source, suffix, buffers):
    """The words of ``buffers`` after the kernel, or a skip where it cannot run here."""
    code = _translate(tmp_path, source, target, suffix)
    if not shutil.which("spirv-as") or not (
        target == "vulkan" or lowering.can_lower(LANGUAGES.get(target, target))
    ):
        pytest.skip(f"the {target} compiler or spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    assembly = _assembly(target, code)
    assert assembly, code
    if target == "wgsl" and "OpTypePointer Workgroup" in assembly:
        assembly = link_workgroup_tile(tmp_path, assembly)
    packed = [struct.pack(f"<{len(b)}I", *b) for b in buffers]
    return [
        list(struct.unpack(f"<{len(data) // 4}I", data))
        for data in _run(tmp_path, env, assembly, packed)
    ]


@pytest.mark.parametrize("target", TARGETS)
def test_views_of_two_buffers_and_their_lengths(tmp_path, target):
    body = """
        outp[0] = second((uint16_t*)words);
        outp[1] = second((uint16_t*)other) + second((uint16_t*)(words + 1));
        outp[2] = uint(count((uint16_t*)words));
        outp[3] = uint(count((uint16_t*)(words + 2)));
        outp[4] = uint(((float*)words).length());
        uint* back = (uint*)(uint16_t*)words;
        outp[5] = back[2];
        uint local[4];
        float* f = (float*)local;
        f[2] = 1.0;
        outp[6] = local[2];
    """
    buffers = [[0x00020001, 0x00040003, 5, 6], [0x00080007, 0, 0, 0], [0] * 8]
    _words, _other, outp = _results(
        tmp_path, target, CROSSGL.format(body=body), ".cgl", buffers
    )
    assert outp == [2, 8 + 4, 8, 4, 4, 5, 0x3F800000, 0]


@pytest.mark.parametrize("target", TARGETS)
def test_atomics_on_a_view_of_one_of_two_buffers(tmp_path, target):
    body = """
        uint* p = (uint*)(uint16_t*)words;
        if (outp[1] == 1u) { p = (uint*)(uint16_t*)other; }
        outp[0] = atomicAdd(p[1], 3u);
    """
    buffers = [[1, 2], [5, 6], [0, 1]]
    words, other, outp = _results(
        tmp_path, target, CROSSGL.format(body=body), ".cgl", buffers
    )
    assert (words, other, outp) == ([1, 2], [5, 9], [6, 1])


@pytest.mark.parametrize("target", TARGETS)
def test_an_entry_point_moves_its_own_buffer_parameters(tmp_path, target):
    source = """#include <metal_stdlib>
using namespace metal;
kernel void run(device const char* src [[buffer(0)]], device uint* dst [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
  src += 4;
  dst++;
  *dst++ = ((device const uint*)src)[i];
  dst[0] = *(device const ushort*)(src + 6);
}
"""
    buffers = [[1, 2, 0x00040003], [9, 9, 9, 9]]
    _src, dst = _results(tmp_path, target, source, ".metal", buffers)
    assert dst == [9, 2, 4, 9]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "body",
    [
        # A write through a 64-bit view that moves over a local array.
        "uint local[4]; uint64_t* p = (uint64_t*)local; p++; p[0] = uint64_t(words[0]); outp[0] = local[3];",
    ],
)
def test_untraced_views_are_refused(tmp_path, target, body):
    with pytest.raises(REFUSALS):
        _translate(tmp_path, CROSSGL.format(body=body), target, ".cgl")


@pytest.mark.parametrize("target", TARGETS)
def test_a_view_of_vectors_that_may_be_packed_is_refused(tmp_path, target):
    # The member's type in CrossGL does not say whether the elements are 12 or 16 bytes apart.
    source = """#include <metal_stdlib>
using namespace metal;
struct Target { device packed_float3* at; };
void put(Target to) { to.at[1] = packed_float3(1.0f); }
kernel void run(device float* data [[buffer(0)]]) {
  Target to;
  to.at = (device packed_float3*)data;
  put(to);
}
"""
    with pytest.raises((PointerReinterpretationError, ResourceAggregateError)):
        _translate(tmp_path, source, target)


@pytest.mark.parametrize("target", TARGETS)
def test_a_function_given_a_view_of_packed_vectors_steps_twelve_bytes(tmp_path, target):
    source = """#include <metal_stdlib>
using namespace metal;
void put(device packed_float3* p) { p[1] = packed_float3(1.0f, 2.0f, 4.0f); }
kernel void run(device float* data [[buffer(0)]]) {
  put((device packed_float3*)data);
}
"""
    one, two, four = 0x3F800000, 0x40000000, 0x40800000
    (data,) = _results(tmp_path, target, source, ".metal", [[7] * 8])
    assert data == [7, 7, 7, one, two, four, 7, 7]


@pytest.mark.parametrize("target", TARGETS)
def test_a_view_of_packed_vectors_steps_twelve_bytes(tmp_path, target):
    source = """#include <metal_stdlib>
using namespace metal;
kernel void run(device float* data [[buffer(0)]]) {
  ((device packed_float3*)data)[1] = packed_float3(1.0f, 2.0f, 4.0f);
}
"""
    text = _translate(tmp_path, source, target)
    if target != "vulkan":
        # Element 1 begins at the fourth float, after the three of element 0.
        stores = re.findall(r"data\[(?:uint)?\(*(3[^\]]*?)\)*\] = \w+\.(\w)", text)
        assert stores == [("3", "x"), ("3 + 1", "y"), ("3 + 2", "z")]


@pytest.mark.parametrize("target", TARGETS)
def test_a_dereferenced_sum_needs_no_pointer_variable(tmp_path, target):
    source = """#include <metal_stdlib>
using namespace metal;
struct Pair { uint a; uint b; };
kernel void run(device const Pair* pairs [[buffer(0)]], device uint* dst [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
  threadgroup uint shared[4];
  uint local[3];
  local[1] = 20;
  shared[2] = 300;
  *dst = (pairs + 1)->b + (*(pairs + i)).a;
  *(dst + 1) = *(local + 1) + *(shared + 2);
  (dst + 2)[i] = pairs->b;
  *(&dst[3]) += 5;
}
"""
    buffers = [[1, 2, 3, 4], [0, 0, 0, 7]]
    _pairs, dst = _results(tmp_path, target, source, ".metal", buffers)
    assert dst == [4 + 1, 320, 2, 12]


@pytest.mark.parametrize("target", ("vulkan", "wgsl", "directx", "opengl"))
def test_half_matrices_are_columns_of_two_byte_scalars(tmp_path, target):
    source = """#include <metal_stdlib>
using namespace metal;
kernel void run(device const char* src [[buffer(0)]], device char* dst [[buffer(1)]],
                device float* out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  device const half4x4* m = (device const half4x4*)(src + 8);
  float4x4 whole = float4x4(m[i]);
  out[0] = whole[1][2];
  out[1] = m[0][2].y;
  *(device half2x2*)dst = half2x2(m[0][3].xy, m[0][3].zw);
}
"""
    halves = [float(k) / 4 for k in range(-4, 12)]
    data = bytes(8) + struct.pack("<16e", *halves)
    buffers = [list(struct.unpack("<10I", data)), [0] * 3, [0] * 2]
    _src, dst, out = _results(tmp_path, target, source, ".metal", buffers)
    assert struct.unpack("<2f", struct.pack("<2I", *out)) == (halves[6], halves[9])
    assert struct.pack("<3I", *dst) == struct.pack("<4e", *halves[12:]) + bytes(4)


@pytest.mark.parametrize("target", ("vulkan", "wgsl", "slang", "opengl"))
def test_a_pointer_may_share_its_name_with_other_variables(tmp_path, target):
    source = """#include <metal_stdlib>
using namespace metal;
uint total(device const uint* k, uint count) {
  uint sum = 0;
  for (uint n = 0; n < count; ++n) { sum += k[n]; }
  for (short k = 0; k < 2; ++k) { sum += uint(k) * 100; }
  return sum + *k;
}
kernel void run(device const uint* src [[buffer(0)]], device uint* dst [[buffer(1)]]) {
  { device const ushort* p = (device const ushort*)src; dst[0] = p[1]; }
  { device const uint* p = src + 1; dst[1] = total(p, 2); }
}
"""
    buffers = [[0x00070000, 5, 6], [0, 0]]
    _src, dst = _results(tmp_path, target, source, ".metal", buffers)
    assert dst == [7, 5 + 6 + 100 + 5]


@pytest.mark.parametrize("target", TARGETS)
def test_vectors_of_narrow_integers_share_the_words(tmp_path, target):
    source = """#include <metal_stdlib>
using namespace metal;
kernel void run(device const uint* src [[buffer(0)]], device uint* dst [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
  device const uchar4* bytes = (device const uchar4*)src;
  dst[0] = uint(bytes[1].w) + 1000 * uint(bytes[2].x);
  dst[1] = uint(-int(((device const short2*)src)[i].y));
  ((device uchar4*)dst)[2] = bytes[0].wzyx;
  ((device short2*)dst)[3].x = -2;
  ((device ushort4*)(dst + 4))[i].zw += ushort2(1, 2);
  threadgroup uint shared[2];
  shared[1] = src[1];
  dst[6] = uint(((threadgroup uchar4*)shared)[i + 1].y);
}
"""
    buffers = [
        [0xFFFD0201, 0x08070605, 0x0C0B0A09],
        [0, 0, 0, 0x00050005, 7, 0xFFFF, 0],
    ]
    _src, dst = _results(tmp_path, target, source, ".metal", buffers)
    assert dst == [8 + 9000, 3, 0x0102FDFF, 0x0005FFFE, 7, 0x00020000, 6]


@pytest.mark.parametrize("target", TARGETS)
def test_a_view_passed_to_a_parameter_that_writes_it_is_copied_back(tmp_path, target):
    body = """
        swap2(((uint16_t*)words)[1], ((uint16_t*)words)[2]);
        outp[0] = words[0];
        outp[1] = words[1];
    """
    buffers = [[0x00020001, 0x00040003, 5, 6], [0] * 4, [0] * 8]
    source = CROSSGL.format(body=body).replace(
        "compute {",
        "void swap2(inout uint16_t a, inout uint16_t b) { uint16_t c = a; a = b; b = c; }\n    compute {",
        1,
    )
    words, _other, outp = _results(tmp_path, target, source, ".cgl", buffers)
    assert words == [0x00030001, 0x00040002, 5, 6]
    assert outp[:2] == words[:2]


@pytest.mark.parametrize("target", TARGETS)
def test_integer_atomics_on_a_buffer_of_floats(tmp_path, target):
    source = """#include <metal_stdlib>
using namespace metal;
kernel void run(device float* data [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  atomic_fetch_add_explicit((device atomic_uint*)data + 1, 3, memory_order_relaxed);
  data[2] = data[0] * 2.0f;
}
"""
    (data,) = _results(tmp_path, target, source, ".metal", [[0x3F800000, 4, 0]])
    assert data == [0x3F800000, 7, 0x40000000]


@pytest.mark.parametrize("target", LANGUAGES)
def test_the_generators_keep_the_views_they_write(tmp_path, target):
    source = """#include <metal_stdlib>
using namespace metal;
kernel void run(device const uint* words [[buffer(0)]], device float* dst [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
  dst[i] = ((device const float*)words)[i];
}
"""
    code = _translate(tmp_path, source, target)
    cast = {"directx": "asfloat", "opengl": "uintBitsToFloat"}[target]
    assert f"{cast}(words[" in code
    assert "cgl_load" not in code


POINTER_ARRAY_PLACES = """#include <metal_stdlib>
using namespace metal;
kernel void fuse(device float* out [[buffer(0)]], device const char* bytes [[buffer(1)]],
                 device const float* plain [[buffer(2)]]) {
    device const float* rows[3];
    for (short j = 0; j < 3; ++j) {
        rows[j] = (device const float*)(bytes + 8 * j);
    }
    device const float* parts[2] = {plain, plain + 2};
    float local[4] = {1.0, 2.0, 3.0, 4.0};
    thread float* moved[2];
    moved[0] = local;
    moved[1] = &local[2];
    moved[1][1] = 7.0;
    for (short j = 0; j < 3; ++j) {
        out[j] = rows[j][1] + *parts[j & 1] + parts[j & 1][1];
    }
    out[3] = local[3] + *moved[0];
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_an_array_of_pointers_is_an_array_of_indices(tmp_path, target):
    def words(*values):
        return list(
            struct.unpack(f"<{len(values)}I", struct.pack(f"<{len(values)}f", *values))
        )

    buffers = [[0] * 4, words(0, 10, 0, 20, 0, 30), words(1, 2, 3, 4)]
    written = _results(tmp_path, target, POINTER_ARRAY_PLACES, ".metal", buffers)
    assert written[0] == words(13, 27, 33, 8)


@pytest.mark.parametrize("target", ["vulkan", "wgsl", "slang"])
def test_an_element_of_a_pointer_in_an_array(tmp_path, target):
    source = """#include <metal_stdlib>
using namespace metal;
kernel void k(device int* o [[buffer(0)]], device const int* b [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
    device const int* r[4];
    for (int j = 0; j < 4; j++) r[j] = b + j * 2;
    o[0] = r[(i + 3) % 4][i + 1];
    o[1] = r[2][i];
    for (int j = 0; j < 4; j++) o[2] += r[j][1];
}
"""
    written = _results(tmp_path, target, source, ".metal", [[0] * 3, list(range(8))])
    assert written[0] == [7, 4, 1 + 3 + 5 + 7]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "body",
    (
        "p[0] = a; p[1] = a; device const float* q = p[0]++; out[0] = *q;",
        "float x[2] = {1.0, 2.0}; p[0] = a; p[1] = x; out[0] = *p[i & 1];",
    ),
)
def test_untraced_arrays_of_pointers_are_refused(tmp_path, target, body):
    source = (
        "#include <metal_stdlib>\nusing namespace metal;\nkernel void k(device float* out [[buffer(0)]], "
        "device const float* a [[buffer(1)]], uint i [[thread_position_in_grid]]) {"
        f" device const float* p[2]; {body} }}\n"
    )
    with pytest.raises(ValueError):
        _translate(tmp_path, source, target)


MOVED_ELEMENTS = """#include <metal_stdlib>
using namespace metal;
kernel void k(device const char* a [[buffer(0)]], device const char* b [[buffer(1)]],
              device uint* out [[buffer(2)]]) {
    device const uint2* rows[2];
    for (int j = 0; j < 2; ++j) { rows[j] = (device const uint2*)(a + j * 8); }
    for (int step = 0; step < 2; ++step) {
        if (step == 1) {
            a = b + 8;
            for (int j = 0; j < 2; ++j) { rows[j] = (device const uint2*)((device const uint*)a + j); }
        }
        for (int j = 0; j < 2; ++j) {
            out[step * 4 + j] = rows[j][0].y;
            rows[j] += 2;
            rows[j]++;
            --rows[j];
            rows[j] -= 1;
            out[step * 4 + 2 + j] = rows[j]->x;
        }
    }
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_elements_of_an_array_of_pointers_move_between_buffers(tmp_path, target):
    buffers = [list(range(10, 18)), list(range(20, 28)), [0] * 8]
    written = _results(tmp_path, target, MOVED_ELEMENTS, ".metal", buffers)
    assert written[2] == [11, 13, 12, 14, 23, 24, 24, 25]


MOVED_PARAMETERS = """#include <metal_stdlib>
using namespace metal;
void sum(device const char* a, device const char* b, device const char* c, device uint* out) {
    for (int step = 0; step < 3; ++step) {
        if (step == 2) { a = c + 4; b = a + 4; }
        out[step] = ((device const uint*)a)[step] + ((device const uint*)b)[0];
        a += 4;
    }
}
kernel void k(device const char* a [[buffer(0)]], device const char* b [[buffer(1)]],
              device const char* c [[buffer(2)]], device uint* out [[buffer(3)]]) {
    sum(a, b, c, out);
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_a_function_points_its_parameters_into_another_buffer(tmp_path, target):
    buffers = [list(range(1, 9)), [100, 200], list(range(1000, 1008)), [0] * 3]
    written = _results(tmp_path, target, MOVED_PARAMETERS, ".metal", buffers)
    assert written[3] == [1 + 100, 3 + 100, 1003 + 1002]


POINTER_CHOICES = """#include <metal_stdlib>
using namespace metal;
float at(device const float* p, int i) { return p[i]; }
kernel void k(device float* out [[buffer(0)]], device const char* a [[buffer(1)]],
              device const char* b [[buffer(2)]], device float* other [[buffer(3)]],
              device const int* flags [[buffer(4)]]) {
    device const float* p = flags[0] ? (device const float*)a : (device const float*)b + 1;
    device const float* m = flags[1] ? (device const float*)(b + 4) : nullptr;
    device const float* none = flags[0] ? nullptr : p;
    device const float* x;
    if (flags[2] > 2) { x = (device const float*)(a + 8); } else { x = (device const float*)b; }
    device float* w = flags[0] ? other : out + 4;
    out[0] = p[1] + at(p, 2) + at(x, 0);
    out[1] = (m ? m[1] : 0.5) + (none == nullptr ? 100.0 : *none);
    if (!m) { out[2] = -1.0; }
    if (m != nullptr) { out[2] = *m; }
    w[1] = 5.0;
    w[1] += 2.0;
    p = flags[1] ? x : p;
    p++;
    out[3] = *p;
}
"""


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("flags", ((1, 0, 3), (0, 1, 1)))
def test_a_pointer_into_one_of_several_buffers(tmp_path, target, flags):
    def words(*values):
        packed = struct.pack(f"<{len(values)}f", *values)
        return list(struct.unpack(f"<{len(values)}I", packed))

    buffers = [[0] * 6, words(1, 2, 3, 4), words(10, 20, 30, 40), [0] * 2, list(flags)]
    written = _results(tmp_path, target, POINTER_CHOICES, ".metal", buffers)
    if flags[0]:
        assert written[0] == words(2 + 3 + 3, 100.5, -1, 2, 0, 0)
        assert written[3] == words(0, 7)
    else:
        assert written[0] == words(30 + 40 + 10, 30 + 20, 20, 20, 0, 7)
        assert written[3] == words(0, 0)


def test_two_kernels_with_buffers_of_the_same_names_read_their_own(tmp_path):
    source = """#include <metal_stdlib>
using namespace metal;
kernel void first(device float* out [[buffer(0)]], device const char* a [[buffer(1)]],
                  device const char* b [[buffer(2)]], device const int* pick [[buffer(3)]]) {
    device const float* p = (device const float*)a;
    if (pick[0] > 0) { p = (device const float*)b; }
    out[0] = p[0];
}
kernel void second(device float* out [[buffer(0)]], device const char* a [[buffer(2)]],
                   device const char* b [[buffer(1)]], device const int* pick [[buffer(3)]]) {
    device const float* p = (device const float*)a;
    if (pick[0] > 0) { p = (device const float*)b; }
    out[0] = p[1];
}
"""
    env = _vulkan_runtime()
    code = _translate(tmp_path, source, "vulkan", ".metal")
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    # Leave the second entry point alone.
    names = re.findall(r"OpEntryPoint GLCompute (%\S+)", code)
    lines = [
        line
        for line in code.splitlines()
        if not re.match(
            rf"\s*(OpEntryPoint GLCompute|OpExecutionMode) {names[0]}\b", line
        )
    ]
    buffers = [struct.pack("<2f", *pair) for pair in ((0, 0), (1, 2), (3, 4))]
    for pick, value in ((0, 4.0), (1, 2.0)):
        written = _run(
            tmp_path,
            env,
            "\n".join(lines),
            [*buffers, struct.pack("<2i", pick, 0)],
        )
        assert struct.unpack("<2f", written[0]) == (value, 0.0)


@pytest.mark.parametrize("target", TARGETS)
def test_the_identity_of_two_buffers_is_refused(tmp_path, target):
    body = (
        "uint16_t* p = (uint16_t*)words; if (words != other) { outp[0] = uint(p[0]); }"
    )
    with pytest.raises(PointerReinterpretationError, match="the same buffer"):
        _translate(tmp_path, CROSSGL.format(body=body), target, ".cgl")


SEVERAL_FORMS = """
        uint16_t* p = (uint16_t*)words;
        p = (uint16_t*)other;
        outp[0] = uint(p[1]);
        outp[1] = second(outp[1] > 1u ? (uint16_t*)words : (uint16_t*)other);
        uint* q = words;
        if (q) { outp[2] = q[1]; }
        uint* rows[2];
        rows[0] = words;
        rows[1] = other;
        outp[3] = rows[1][0] + rows[0][2];
"""


@pytest.mark.parametrize("target", TARGETS)
def test_pointer_variables_assigned_two_buffers(tmp_path, target):
    buffers = [[0x00020001, 0x00040003, 5, 6], [0x00080007, 0, 0, 0], [0, 9, 0, 0]]
    source = CROSSGL.format(body=SEVERAL_FORMS)
    *_read, outp = _results(tmp_path, target, source, ".cgl", buffers)
    assert outp == [8, 2, 0x00040003, 0x00080007 + 5]


UNION_BLOCKS = """#include <metal_stdlib>
using namespace metal;
typedef struct {
    union { struct { half d; half m; }; half2 dm; };
    uint8_t qs[4];
} block;
float scaled(device const block* b, int i) { return b[i].d * float(b[i].qs[i]) + b[i].dm.y; }
kernel void k(device const char* src [[buffer(0)]], device float* out [[buffer(1)]],
              device char* dst [[buffer(2)]]) {
    device const block* blocks = (device const block*)(src + 4);
    out[0] = scaled(blocks, 0);
    out[1] = scaled(blocks, 1);
    device block* copies = (device block*)dst;
    copies[1] = blocks[0];
    device const block* chosen = out[0] > 0 ? blocks : (device const block*)dst;
    copies[0] = chosen[1];
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_members_of_a_union_are_read_and_copied_as_bytes(tmp_path, target):
    data = struct.pack(
        "<4x2e4B2e4B", 0.5, 1.5, 10, 20, 30, 40, -2, 0.25, 50, 60, 70, 80
    )
    words = list(struct.unpack("<5I", data))
    buffers = [words, [0, 0], [0] * 5]
    _src, out, copies = _results(tmp_path, target, UNION_BLOCKS, ".metal", buffers)
    assert copies == [words[3], words[4], words[1], words[2], 0]
    assert struct.unpack("<2f", struct.pack("<2I", *out)) == (6.5, -119.75)


LOCAL_PARTS = """#include <metal_stdlib>
using namespace metal;
uint picked(device const uint* src, int i) {
    const uint word = src[i];
    thread const uchar* bytes = (thread const uchar*)&word;
    return bytes[i] + bytes[3];
}
kernel void k(device const uint* src [[buffer(0)]], device int* out [[buffer(1)]]) {
    out[0] = picked(src, 0);
    out[1] = picked(src, 1);
    float values[2] = { 1.0f, as_type<float>(src[0]) };
    thread const short* parts = (thread const short*)values;
    out[2] = parts[2];
    out[3] = parts[src[2]];
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_parts_of_local_words(tmp_path, target):
    buffers = [[0x40FF2001, 0x06050403, 3], [0] * 4]
    _src, out = _results(tmp_path, target, LOCAL_PARTS, ".metal", buffers)
    assert out == [1 + 0x40, 4 + 6, 0x2001, 0x40FF]


LOCAL_UNIONS = """#include <metal_stdlib>
using namespace metal;
typedef union { half f16; ushort u16; } Scale;
typedef union { float f; struct { ushort lo; ushort hi; } p; uchar b[4]; half2 h; } Bits;
kernel void k(device const uint* src [[buffer(0)]], device float* out [[buffer(1)]]) {
    Scale scale;
    scale.u16 = ushort(src[0]);
    out[0] = scale.f16;
    Bits bits;
    bits.f = as_type<float>(src[1]);
    bits.p.hi = 0x4000;
    bits.b[src[2]] = 7;
    out[1] = bits.p.lo;
    out[2] = bits.f;
    bits.h = half2(-1.5h, scale.f16);
    bits.h.y += 1.0h;
    out[3] = bits.h.x + bits.h.y;
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_local_unions_of_small_types_are_words(tmp_path, target):
    buffers = [[0x3400, 0x12345678, 1], [0] * 4]
    _src, out = _results(tmp_path, target, LOCAL_UNIONS, ".metal", buffers)
    values = struct.unpack("<4f", struct.pack("<4I", *out))
    expected = struct.unpack("<f", struct.pack("<I", 0x40000778))[0]
    assert values == (0.25, 0x0778, expected, -0.25)


ENTRIES = """#include <metal_stdlib>
using namespace metal;
static ushort second(device const ushort* p) { return p[1]; }
kernel void plain(device const uint* words [[buffer(0)]], device float* out [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
  out[i] = ((device const float*)words)[i];
}
kernel void viewed(device const uint* words [[buffer(0)]], device float* out [[buffer(1)]],
                   uint i [[thread_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
  device const uchar4* bytes = (device const uchar4*)(words + 1);
  out[i] = float(bytes[lane].z) + float(second((device const ushort*)words));
}
"""


TWO_CHOOSERS = """#include <metal_stdlib>
using namespace metal;
kernel void first(device const uint* a [[buffer(0)]], device const uint* b [[buffer(1)]],
                  device float* out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  device const uchar* p = i % 2 ? (device const uchar*)a : (device const uchar*)b;
  out[i] = ((device const float*)p)[i];
}
kernel void second(device const uint* b [[buffer(0)]], device const uint* a [[buffer(1)]],
                   device float* out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  device const uchar* p = (device const uchar*)b;
  if (i % 2) { p = (device const uchar*)a; }
  out[0] = ((device const float*)p)[i];
}
"""


@pytest.mark.parametrize("target", ["vulkan", "wgsl"])
def test_the_pointers_of_two_kernels_point_into_their_own_buffers(tmp_path, target):
    """``second`` binds its buffers the other way round, and once read those of ``first``."""
    buffers = [[1, 0], [2, 0], [0, 0]]
    out = _results(tmp_path, target, TWO_CHOOSERS, ".metal", buffers)[2]
    assert out == [1, 0]


@pytest.mark.parametrize("target", LANGUAGES)
def test_only_the_entry_points_that_need_words_get_them(tmp_path, target):
    path = tmp_path / "kernels.metal"
    path.write_text(ENTRIES)
    codes = crosstl.translate_entries(
        str(path), backend=target, entry_points=["plain", "viewed"], format_output=False
    )
    assert "cgl_load" in codes["viewed"]
    cast = {"directx": "asfloat", "opengl": "uintBitsToFloat"}[target]
    assert f"{cast}(" in codes["plain"]


@pytest.mark.parametrize("target", LANGUAGES)
# HLSL and GLSL cap the last dimension at 64, so a project declares (1, 2, 256) as (512, 1, 1).
@pytest.mark.parametrize(
    "size,declared", [((8, 2, 1), [8, 2, 1]), ((1, 2, 256), [512, 1, 1])]
)
def test_a_project_keeps_the_workgroup_size_of_a_kernel_with_views(
    tmp_path, target, size, declared
):
    (tmp_path / "kernels.metal").write_text(ENTRIES)
    config = ProjectConfig(
        root=tmp_path,
        targets=(target,),
        output_dir="out",
        entry_points={"kernels.metal": ("plain", "viewed")},
        workgroup_size=size,
    )
    payload = translate_project(config, format_output=False).to_json()
    assert payload["summary"]["failedCount"] == 0, payload["diagnostics"]
    found = {}
    for artifact in payload["artifacts"]:
        code = (tmp_path / artifact["path"]).read_text()
        size = re.search(
            r"numthreads\((\d+), (\d+), (\d+)\)"
            r"|local_size_x = (\d+), local_size_y = (\d+), local_size_z = (\d+)",
            code,
        )
        found["viewed" in artifact["path"]] = (
            [int(part) for part in size.groups() if part],
            "cgl_load" in code,
        )
    assert found == {False: (declared, False), True: (declared, True)}


STORED_VIEW = """#include <metal_stdlib>
using namespace metal;
kernel void run(device {memory}* dst [[buffer(0)]], uint i [[thread_position_in_grid]]) {{
  {body}
}}
"""


@pytest.mark.parametrize(
    "memory, body, stored",
    [
        # Views of 32-bit scalars and of a buffer's own narrow scalars stay on the declared elements.
        ("uint", "((device float*)dst)[1] = 2.0f;", "dst[int((((1 * 4)) / 4))] = "),
        ("half", "dst[0] = ((device half4*)dst)[1].y;", "dst[0] = "),
        # Another view of a narrow buffer needs its words.
        ("half", "((device float*)dst)[1] = 2.0f;", "dst[1u] = floatBitsToUint("),
        ("uchar", "((device uint*)dst)[1] = 2u;", "dst[1u] = 2u;"),
    ],
)
def test_glsl_keeps_the_views_its_generator_writes(tmp_path, memory, body, stored):
    code = _translate(tmp_path, STORED_VIEW.format(memory=memory, body=body), "glsl")
    assert stored in code


@pytest.mark.parametrize("target", TARGETS)
def test_records_of_an_array_and_a_scalar_are_read_from_words(tmp_path, target):
    source = """#include <metal_stdlib>
using namespace metal;
struct Block { uint words[2]; float trailing; };
kernel void run(device const uint* src [[buffer(0)]], device uint* dst [[buffer(1)]]) {
  Block block = *(device const Block*)(src + 1);
  dst[0] = block.words[1] + uint(block.trailing);
}
"""
    buffers = [[1, 2, 3, 0x40A00000], [0, 9]]
    _src, dst = _results(tmp_path, target, source, ".metal", buffers)
    assert dst == [8, 9]


@pytest.mark.parametrize("target", ["directx", "opengl"])
def test_views_and_narrow_buffers_share_the_source_layout(tmp_path, target):
    """``narrow_buffer_layout="source"`` keeps the bytes of the buffers that views read and of the others."""
    source = tmp_path / "kernel.metal"
    source.write_text("""#include <metal_stdlib>
using namespace metal;
struct Pair { uchar tag; ushort count; };
kernel void run(device const uchar* raw [[buffer(0)]], device Pair* pairs [[buffer(1)]],
                device float* out [[buffer(2)]]) {
  out[0] = ((device const float*)(raw + 4))[1];
  out[1] = ((device const half4x4*)(raw + 16))[0][1][2];
  out[2] = raw[3] + pairs[1].count;
  pairs[0].tag = 9;
}
""")
    code = crosstl.translate(
        str(source),
        backend=target,
        format_output=False,
        narrow_buffer_layout="source",
    )
    declared = "{0}[]" if target == "opengl" else "StructuredBuffer<uint> {0}"
    assert all(declared.format(name) in code for name in ("raw", "pairs"))
    if not shutil.which("spirv-as") or not lowering.can_lower(LANGUAGES[target]):
        pytest.skip(f"the {target} compiler or spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    raw = struct.pack("<4B3f16e", 1, 2, 3, 4, 0.0, 2.5, 0.0, *range(16))
    pairs = struct.pack("<BxHBxH", 1, 2, 3, 500)
    _raw, pairs, out = _run(
        tmp_path, env, _assembly(target, code), [raw, pairs, bytes(12)]
    )
    assert struct.unpack("<3f", out) == (2.5, 6.0, 504.0)
    assert struct.unpack("<BxHBxH", pairs) == (9, 2, 3, 500)


POINTER_ARRAYS = """#include <metal_stdlib>
using namespace metal;
kernel void run(device const char* src [[buffer(0)]], device uint* dst [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
  device const uint* rows[3];
  device const ushort* halves[2];
  for (int j = 0; j < 3; ++j) rows[j] = (device const uint*)(src + 8 * (2 - j) + 4 * i);
  halves[0] = (device const ushort*)src;
  halves[1] = (device const ushort*)(src + 12 - 2);
  const device float* floats[1];
  floats[0] = (const device float*)(src + 20);
  for (int j = 0; j < 3; ++j) dst[j] = rows[j][1];
  dst[3] = *rows[1] + (rows[2] + 1)[0];
  dst[4] = halves[0][2] + halves[1][0] * 100 + as_type<uint>(floats[0][0]);
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_arrays_of_pointers_into_one_buffer(tmp_path, target):
    buffers = [[10, 11, 12, 13, 14, 15], [0] * 5]
    buffers[0][2] = 7 << 16
    _src, dst = _results(tmp_path, target, POINTER_ARRAYS, ".metal", buffers)
    assert dst == [15, 13, 11, (7 << 16) + 11, 11 + 700 + 15]


@pytest.mark.parametrize("target", TARGETS)
def test_arrays_of_pointers_into_two_buffers(tmp_path, target):
    source = POINTER_ARRAYS.replace(
        "(device const ushort*)(src + 12 - 2)", "(device const ushort*)dst"
    )
    buffers = [[10, 11, 12, 13, 14, 15], [0] * 5]
    buffers[0][2] = 7 << 16
    _src, dst = _results(tmp_path, target, source, ".metal", buffers)
    assert dst == [15, 13, 11, (7 << 16) + 11, 11 + 15 * 100 + 15]


@pytest.mark.parametrize("target", TARGETS)
def test_the_value_of_a_write_through_a_view(tmp_path, target):
    body = """
        float* f = (float*)words;
        uint* back = (uint*)f;
        outp[0] = back[0]++;
        outp[1] = ++back[0];
        outp[2] = (back[1] = 9u) + 1u;
        outp[3] = back[0];
    """
    buffers = [[5, 6, 0, 0], [0] * 4, [0] * 4]
    _words, _other, outp = _results(
        tmp_path, target, CROSSGL.format(body=body), ".cgl", buffers
    )
    assert outp == [5, 7, 10, 7]


@pytest.mark.parametrize("target", TARGETS)
def test_views_of_structures_with_typedef_members(tmp_path, target):
    source = """#include <metal_stdlib>
using namespace metal;
typedef half scale_t;
typedef uchar code_t;
typedef struct { scale_t d; code_t codes[2]; } block;
kernel void run(device const uchar* data [[buffer(0)]], device float* out [[buffer(1)]]) {
  device const block* blocks = (device const block*)(data + 4);
  for (int i = 0; i < 2; ++i) out[i] = blocks[i].d * float(blocks[i].codes[1]);
}
"""
    data = struct.unpack("<3I", struct.pack("<IeBBeBB", 0, 0.5, 9, 6, 2.0, 9, 7))
    _data, out = _results(tmp_path, target, source, ".metal", [list(data), [0, 0]])
    assert struct.unpack("<2f", struct.pack("<2I", *out)) == (3.0, 14.0)


@pytest.mark.parametrize("target", TARGETS)
def test_math_constants_are_floats_beside_halves(tmp_path, target):
    source = """#include <metal_stdlib>
using namespace metal;
kernel void run(device float* values [[buffer(0)]]) {
  half x = half(values[0]);
  values[0] = x * M_SQRT1_2_F;
}
"""
    ((product,),) = _results(tmp_path, target, source, ".metal", [[0x40000000]])
    assert product == 0x3FB504F3


@pytest.mark.parametrize("target", TARGETS)
def test_a_pointer_to_a_member_moves_from_record_to_record(tmp_path, target):
    """llama.cpp reads the scale of each block of a row through one pointer that it steps by the row's bytes."""
    source = """#include <metal_stdlib>
using namespace metal;
typedef half scale_t;
struct Block {
    uchar low[2];
    uchar bits[2];
    union {
        struct { scale_t d; scale_t m; };
        half2 both;
    };
};
kernel void run(device const char* rows [[buffer(0)]], device float* out [[buffer(1)]]) {
    device const Block* blocks = (device const Block*)rows + 1;
    device const half* scale = &blocks[0].d;
    device const uchar* bits = blocks[0].bits + 1;
    out[0] = scale[0] + float(bits[0]);
    out[1] = blocks[0].m;
    scale += 4;
    bits += 8;
    out[2] = scale[0] + float(bits[0]);
    out[3] = scale[1];
    out[4] = *(&blocks[0].m + 4);
}
"""
    one, two, three, four = 0x3C00, 0x4000, 0x4200, 0x4400
    words = [0, 0, 5 << 24, two << 16 | one, 9 << 24, four << 16 | three]
    _, out = _results(tmp_path, target, source, ".metal", [words, [0] * 5])
    assert out == [
        struct.unpack("<I", struct.pack("<f", value))[0]
        for value in (6.0, 2.0, 12.0, 4.0, 4.0)
    ]


@pytest.mark.parametrize("target", TARGETS)
def test_a_private_array_of_small_elements_is_read_as_another_type(tmp_path, target):
    """llama.cpp packs scales into four private shorts and reads them as eight bytes."""
    source = """#include <metal_stdlib>
using namespace metal;
kernel void run(device const uint* in [[buffer(0)]], device uint* out [[buffer(1)]],
                device float* sums [[buffer(2)]]) {
    ushort scales[4];
    thread const uchar* bytes = (thread const uchar*)scales;
    for (int k = 0; k < 4; ++k) {
        scales[k] = in[k] & 0x3f3f;
    }
    out[0] = bytes[0] + 256 * bytes[1] + bytes[in[4]] * bytes[7];
    uchar given[6] = {1, 2, 3, 4, 5, uchar(in[4])};
    out[1] = *(thread const uint*)given;
    given[5] += 1;
    out[2] = ((thread const ushort*)given)[2];
    float4 values = float4(1.0, 2.0, 3.0, 4.0);
    thread float* lanes = (thread float*)&values;
    lanes[in[4] - 1] = 10.0;
    sums[0] = dot(values, float4(1.0));
    uint4 pairs[2] = {uint4(1, 2, 3, 4), uint4(5, 6, 7, 8)};
    thread uint* flat = (thread uint*)pairs;
    flat[in[4] + 2] = 20;
    out[3] = pairs[in[4] - 2].x + pairs[1].y;
}
"""
    words = [0xFFC4, 0xFF05, 0xFF03, 0x0A07, 3]
    _, out, sums = _results(tmp_path, target, source, ".metal", [words, [0] * 4, [0]])
    packed = struct.pack("<4H", *(word & 0x3F3F for word in words[:4]))
    assert out == [
        packed[0] + 256 * packed[1] + packed[3] * packed[7],
        0x04030201,
        5 | 4 << 8,
        5 + 20,
    ]
    assert struct.unpack("<f", struct.pack("<I", sums[0])) == (17.0,)


@pytest.mark.parametrize("target", TARGETS)
def test_a_pointer_to_a_component_reaches_the_next_ones(tmp_path, target):
    source = """#include <metal_stdlib>
using namespace metal;
struct Record { float4 color; float2 uv; };
kernel void run(device Record* data [[buffer(0)]], device float* out [[buffer(1)]]) {
    device float* green = &data[1].color.y;
    *green = 2.0f;
    out[0] = green[1] + green[2] * 10.0f;
    thread float4 kept = data[1].color;
    thread float* lane = &kept.x;
    *lane += 1.0f;
    lane[3] = 5.0f;
    out[1] = kept.x + kept.y * 10.0f + kept.w * 100.0f;
}
"""

    def words(*values):
        return list(
            struct.unpack(f"<{len(values)}I", struct.pack(f"<{len(values)}f", *values))
        )

    record = words(1.0, 0.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0)
    data, out = _results(
        tmp_path, target, source, ".metal", [[0] * 8 + record, [0] * 2]
    )
    assert data[8:12] == words(1.0, 2.0, 3.0, 4.0)
    assert out == words(43.0, 522.0)
