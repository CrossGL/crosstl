"""Vectors of more than four elements, from HLSL (Shader Model 6.9), GLSL and SPIR-V."""

import math
import shutil
import struct
import subprocess

import pytest

import crosstl
from crosstl.backend.import_refusals import SlangImportRefused
from crosstl.translator.semantics.cooperative_vectors import (
    CooperativeVectorUnsupportedError,
)
from tests.test_translator.test_memory_views import _results

TARGETS = ["vulkan", "opengl", "directx", "wgsl", "slang"]
HLSL = """RWByteAddressBuffer o : register(u0);
RWStructuredBuffer<vector<float, 6> > s : register(u1);
%s
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { %s }
"""
GLSL = """#version 460
#extension GL_EXT_long_vector : require
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer B { float d[]; } b;
const uint N = 5;
vector<float, 6> twice(vector<float, 6> v) { return v * 2.0; }
void main() {
  vector<float, 6> a = vector<float, 6>(1.0);
  for (uint i = 0; i < a.length(); ++i) a[i] = b.d[i];
  vector<float, N> c = vector<float, N>(1, 2, 3, 4, 5);
  vector<bool, 6> m = greaterThan(a, vector<float, 6>(2.0));
  a = mix(sqrt(abs(a)), twice(a), m);
  if (any(m)) a += dot(a, a);
  for (uint i = 0; i < 6; ++i) b.d[i] = a[i] + c[i % 5];
}
"""


def _words(*items):
    return list(
        struct.unpack(f"<{len(items)}I", struct.pack(f"<{len(items)}f", *items))
    )


def _floats(words):
    return list(
        struct.unpack(f"<{len(words)}f", struct.pack(f"<{len(words)}I", *words))
    )


def _hlsl(tmp_path, target, body, declarations="", memory=(), records=()):
    memory = (list(memory) + [0] * 64)[:64]
    records = (_words(*records) + [0] * 12)[:12]
    source = HLSL % (declarations, body)
    return _results(tmp_path, target, source, ".hlsl", [memory, records])


@pytest.mark.parametrize("target", TARGETS)
def test_hlsl_operators_and_functions(tmp_path, target):
    body = """
    vector<float, 8> a = o.Load<vector<float, 8> >(0);
    vector<float, 8> b = 2.0;
    vector<float, 8> c = sqrt(abs(a * b)) + max(a, b);
    c[id.x + 1] += dot(a, b);
    vector<bool, 8> m = c > a + 3;
    c = select(m, a, c);
    if (any(m) && !all(m)) c += 1;
    c = c - b * 0.5;
    o.Store<vector<float, 8> >(32, c);
    o.Store(64, change(s[0]));
    s[1] = lerp(s[0], 1.0, 0.25);
    """
    declarations = "vector<float, 6> change(vector<float, 6> v) { v[2] = -v[2]; return clamp(v, -2.0, 2.0); }"
    a = [0.5, -1.0, 2.0, 3.0, -4.0, 8.0, 0.0, 1.0]
    record = [1, 2, 3, 4, -5, 0.5]
    memory, records = _hlsl(
        tmp_path, target, body, declarations, _words(*a), records=record
    )
    c = [math.sqrt(abs(x * 2)) + max(x, 2) for x in a]
    c[1] += sum(x * 2 for x in a)
    mask = [y > x + 3 for x, y in zip(a, c)]
    assert any(mask) and not all(mask)
    c = [(x if m else y) + 1 - 1 for x, y, m in zip(a, c, mask)]
    assert _floats(memory[8:16]) == pytest.approx(c, rel=1e-5)
    assert _floats(memory[16:22]) == [1, 2, -2, 2, -2, 0.5]
    assert memory[22] == 0
    assert _floats(records[6:]) == [x * 0.75 + 0.25 for x in record]


@pytest.mark.parametrize("target", TARGETS)
def test_hlsl_integers_and_their_bits(tmp_path, target):
    body = """
    vector<uint, 5> a = o.Load<vector<uint, 5> >(0);
    vector<int, 5> b = (vector<int, 5>)a;
    a = (a << 3) ^ (a >> 1) | 1;
    vector<float, 5> f = asfloat(a + 0x3f800000);
    o.Store(20, a);
    o.Store(40, abs(b - 9));
    o.Store(60, asuint(f));
    vector<float, 5> g = { 1, 2, 3, 4, 5 };
    o.Store(80, g + (vector<float, 5>)b);
    """
    a = [1, 2, 7, 100, 65535]
    memory, _ = _hlsl(tmp_path, target, body, memory=a)
    changed = [((x << 3) ^ (x >> 1)) | 1 for x in a]
    assert memory[5:10] == changed
    assert memory[10:15] == [abs(x - 9) for x in a]
    assert memory[15:20] == [x + 0x3F800000 for x in changed]
    assert _floats(memory[20:25]) == [x + i + 1 for i, x in enumerate(a)]


def _glsl_values(given):
    mask = [x > 2 for x in given]
    a = [2 * x if m else math.sqrt(abs(x)) for x, m in zip(given, mask)]
    total = sum(x * x for x in a)
    return [x + total + [1, 2, 3, 4, 5, 1][i] for i, x in enumerate(a)]


@pytest.mark.parametrize("target", TARGETS)
def test_glsl(tmp_path, target):
    given = [1.0, -4.0, 2.5, 3.0, 9.0, 0.25]
    (words,) = _results(tmp_path, target, GLSL, ".comp", [_words(*given, 0, 0)])
    assert _floats(words[:6]) == pytest.approx(_glsl_values(given), rel=1e-5)


@pytest.mark.parametrize("target", TARGETS)
def test_spirv(tmp_path, target):
    compiler, disassembler = shutil.which("glslang"), shutil.which("spirv-dis")
    if not (compiler and disassembler):
        pytest.skip("glslang or spirv-dis is not installed")
    source, module = tmp_path / "v.comp", tmp_path / "v.spv"
    source.write_text(GLSL)
    made = subprocess.run(
        [compiler, "-V", "--target-env", "vulkan1.3", str(source), "-o", str(module)],
        capture_output=True,
        text=True,
    )
    if made.returncode:
        pytest.skip(f"glslang has no long vectors: {made.stdout[:200]}")
    text = subprocess.run(
        [disassembler, "--raw-id", str(module)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    given = [1.0, -4.0, 2.5, 3.0, 9.0, 0.25]
    (words,) = _results(tmp_path, target, text, ".spvasm", [_words(*given, 0, 0)])
    assert _floats(words[:6]) == pytest.approx(_glsl_values(given), rel=1e-5)


@pytest.mark.parametrize(
    "body, said",
    [
        ("vector<float, 8> a = 1.0; a = normalize(a);", "the function 'normalize'"),
        (
            "vector<float, 8> a = 1.0; vector<float, 6> b = 1.0; a = a + (vector<float, 8>)b;",
            "another length",
        ),
    ],
)
def test_what_long_vectors_lack_is_refused(tmp_path, body, said):
    path = tmp_path / "s.hlsl"
    path.write_text(HLSL % ("", body))
    with pytest.raises(CooperativeVectorUnsupportedError, match=said):
        crosstl.translate(str(path), backend="wgsl")


def test_slang_has_no_long_vectors(tmp_path):
    path = tmp_path / "s.slang"
    path.write_text(
        "RWStructuredBuffer<float> o;\n[numthreads(1, 1, 1)] void main() { vector<float, 6> a = 1; o[0] = a[5]; }"
    )
    with pytest.raises(SlangImportRefused, match="1 to 4 components"):
        crosstl.translate(str(path), backend="wgsl")
