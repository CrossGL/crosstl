"""bfloat16 arithmetic and storage in WGSL and Slang output, which have no such type to compute in."""

from __future__ import annotations

import struct

import pytest

import crosstl
from tests.test_translator.test_memory_views import _results

KERNEL = """#include <metal_stdlib>
using namespace metal;
struct Pair { bfloat a; bfloat b; };
static bfloat twice(bfloat v) { return v + v; }
static void add_to(device bfloat& to, bfloat v) { to += v; }
template <typename T> static T blend(T a, T b, T t) { return a * (T(1) - t) + b * t; }
kernel void run(device bfloat* x [[buffer(0)]], device float* o [[buffer(1)]], constant bfloat& k [[buffer(2)]],
                uint i [[thread_position_in_grid]]) {
  bfloat a = x[0], b = x[1];
  o[0] = float(a + b);
  o[1] = float(a * b);
  o[2] = float(a / b);
  o[3] = float(a - b * k);
  a += 0.3f;
  o[4] = float(a);
  o[5] = float(sqrt(b));
  o[6] = float(twice(b)) + 0.1f;
  Pair p = {a, bfloat(0.1f)};
  p.b *= p.a;
  o[7] = float(p.b);
  bfloat many[3] = {a, b, bfloat(3)};
  many[1]++;
  o[8] = float(many[i + 1]);
  bfloat3 v = bfloat3(a, b, 1.1bf);
  o[9] = float(dot(float3(v), float3(1)));
  o[10] = float(as_type<ushort>(b));
  o[11] = float(as_type<bfloat>(ushort(0x4049)));
  half h = half(b);
  o[12] = float(h * 3.0h);
  o[13] = float(bfloat(12345678));
  o[14] = b > a ? 1.0f : 2.0f;
  o[15] = float(blend(a, b, bfloat(0.25)));
  x[2] = bfloat(1.0f / 3.0f);
  x[3] = x[2] + x[0];
  x[3] -= bfloat(1);
  add_to(x[4], b);
}
"""


def _bits(value):
    word = struct.unpack("<I", struct.pack("<f", value))[0]
    return (word + 0x7FFF + ((word >> 16) & 1)) >> 16


def _round(value):
    return struct.unpack("<f", struct.pack("<I", _bits(value) << 16))[0]


A, B, K = _round(1.7), _round(2.3), _round(0.7)
A2 = _round(A + _round(0.3))


def _expected():
    r = _round
    third = r(1 / 3)
    outputs = [
        r(A + B),
        r(A * B),
        r(A / B),
        r(A - r(B * K)),
        A2,
        r(B**0.5),
        r(B + B) + 0.1,
        r(r(0.1) * A2),
        r(B + 1),
        A2 + B + r(1.1),
        float(_bits(B)),
        3.140625,
        r(B) * 3.0,
        r(12345678.0),
        1.0 if B > A2 else 2.0,
        r(r(A2 * r(1 - 0.25)) + r(B * 0.25)),
    ]
    return outputs, [A, B, third, r(r(third + A) - 1), r(0.5 + B)]


@pytest.mark.parametrize("target", ["vulkan", "wgsl", "slang"])
def test_bfloat16_operations_round_once(tmp_path, target):
    outputs, stored = _expected()
    values = [A, B, 0.0, 0.0, 0.5]
    if target == "wgsl":
        words = [struct.unpack("<I", struct.pack("<f", v))[0] for v in values]
        uniform = [struct.unpack("<I", struct.pack("<f", K))[0], 0, 0, 0]
    else:
        halves = [_bits(v) for v in values] + [0]
        words = [halves[n] | halves[n + 1] << 16 for n in (0, 2, 4)]
        uniform = [_bits(K), 0, 0, 0]
    memory, results, _ = _results(
        tmp_path, target, KERNEL, ".metal", [words, [0] * 16, uniform]
    )
    read = [struct.unpack("<f", struct.pack("<I", word))[0] for word in results]
    assert read == pytest.approx(outputs, rel=1e-6)
    if target == "wgsl":
        kept = [struct.unpack("<f", struct.pack("<I", word))[0] for word in memory]
    else:
        halves = [half for word in memory for half in (word & 0xFFFF, word >> 16)][:5]
        kept = [struct.unpack("<f", struct.pack("<I", h << 16))[0] for h in halves]
    assert kept == stored


def test_a_structure_with_bfloat16_members_in_slang_memory_is_refused(tmp_path):
    path = tmp_path / "s.metal"
    path.write_text("""#include <metal_stdlib>
using namespace metal;
struct Pair { bfloat a; bfloat b; };
kernel void run(device Pair* x [[buffer(0)]]) { x[0].a = x[1].b; }
""")
    with pytest.raises(Exception) as error:
        crosstl.translate(str(path), backend="slang", format_output=False)
    assert error.value.project_diagnostic_code.endswith("slang-bfloat16-unsupported")
