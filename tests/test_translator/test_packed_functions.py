"""Half conversions, packed dot products and ``infinity()`` reach the languages that have no such function."""

import re
import struct

import pytest

import crosstl
from crosstl.translator.semantics import packed_functions
from tests.test_translator.test_memory_views import _results

TARGETS = ["vulkan", "wgsl", "slang", "opengl", "directx", "metal"]
TARGETS += ["cuda", "hip", "opencl", "rust", "mojo"]
NAMES = "f32tof16|f16tof32|packHalf2x16|unpackHalf2x16|infinity"
PACKED = "dot4add_i8packed|dot4add_u8packed|dot4I8Packed"
CROSSGL = """
shader S {
    compute {
        layout(local_size_x = 1) in;
        buffer uint* words;
        buffer uint* outp;
        void main() {
            float x = asfloat(words[0]);
            float y = asfloat(words[1]);
            %s
        }
    }
}
"""
HALVES = """
            uvec2 two = f32tof16(vec2(x, y));
            vec3 back = f16tof32(uvec3(two, words[2]));
            outp[0] = f32tof16(x);
            outp[1] = two.y;
            outp[2] = packHalf2x16(vec2(x, y));
            vec2 pair = unpackHalf2x16(words[2]);
            outp[3] = asuint(back.x);
            outp[4] = asuint(back.z);
            outp[5] = asuint(pair.x);
            outp[6] = asuint(pair.y);
            outp[7] = asuint(infinity());
"""
DOTS = """
            outp[0] = uint(dot4add_i8packed(words[0], words[1], -7));
            outp[1] = dot4add_u8packed(words[0], words[1], 9u);
"""
FLOATS = [
    0.0,
    -0.0,
    1.0,
    -1.5,
    0.1,
    65504.0,
    65519.0,
    -70000.0,
    6e-8,
    3e-5,
    1.00048828125,
]
CUDA = """
__global__ void k(const int* a, const unsigned int* b, int* o, unsigned int* u) {
    int i = threadIdx.x;
    o[i] = __dp4a(a[i], a[i + 1], o[i]);
    u[i] = __dp4a(b[i], b[i + 1], u[i]);
}
"""


def _word(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _half(value):
    try:
        return struct.unpack("<H", struct.pack("<e", value))[0]
    except OverflowError:
        return 0xFC00 if value < 0 else 0x7C00


def _widened(bits):
    return _word(struct.unpack("<e", struct.pack("<H", bits))[0])


def _translate(tmp_path, source, target, suffix=".cgl"):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def _check_halves(tmp_path, target, x, y, packed):
    words = [_word(x), _word(y), packed]
    _words, outp = _results(
        tmp_path, target, CROSSGL % HALVES, ".cgl", [words, [0] * 8]
    )
    low, high = _half(x), _half(y)
    assert outp == [
        low,
        high,
        low | high << 16,
        _widened(low),
        _widened(packed & 0xFFFF),
        _widened(packed & 0xFFFF),
        _widened(packed >> 16),
        0x7F800000,
    ]


@pytest.mark.parametrize("x, y", list(zip(FLOATS, FLOATS[1:])))
def test_half_values(tmp_path, x, y):
    _check_halves(tmp_path, "vulkan", x, y, _half(y) | _half(x) << 16)


@pytest.mark.parametrize("x, y", list(zip(FLOATS, FLOATS[1:])))
def test_half_values_from_integer_operations(tmp_path, monkeypatch, x, y):
    # What CUDA, HIP, OpenCL C and Mojo run, on a target that can be run here.
    monkeypatch.setattr(packed_functions, "_PACKS_HALF", frozenset())
    for name in ("packHalf2x16", "unpackHalf2x16"):
        monkeypatch.setitem(packed_functions._WITHOUT, name, {"vulkan"})
    _check_halves(tmp_path, "vulkan", x, y, _half(y) | _half(x) << 16)


@pytest.mark.parametrize("target", ["vulkan", "slang"])
@pytest.mark.parametrize(
    "a, b", [(0x7F80FF01, 0x80807F02), (0, 0xFFFFFFFF), (0xFFFFFFFF, 0xFFFFFFFF)]
)
def test_packed_dot_values(tmp_path, target, a, b):
    _words, outp = _results(tmp_path, target, CROSSGL % DOTS, ".cgl", [[a, b], [0, 0]])
    signed, unsigned = (
        [struct.unpack(f"<4{kind}", struct.pack("<I", word)) for word in (a, b)]
        for kind in "bB"
    )
    total = sum(x * y for x, y in zip(*signed)) - 7
    assert outp == [total & 0xFFFFFFFF, sum(x * y for x, y in zip(*unsigned)) + 9]


@pytest.mark.parametrize("target", ["cuda", "hip", "opencl", "rust", "mojo", "metal"])
def test_no_call_of_a_missing_function(tmp_path, target):
    code = _translate(tmp_path, CROSSGL % (HALVES + DOTS), target)
    missing = f"{NAMES}|{PACKED}"
    if target in {"metal", "rust"}:
        missing = "f32tof16|f16tof32|infinity|dot4add_i8packed|dot4add_u8packed"
    assert not re.findall(rf"(?<![\w]){{0}}\b(?:{missing})\(", code)


@pytest.mark.parametrize("target", TARGETS)
def test_the_operands_of_dp4a_choose_its_signedness(tmp_path, target):
    code = _translate(tmp_path, CUDA, target, ".cu")
    if target == "cuda":
        assert code.count("__dp4a(") == 2
        return
    assert "__dp4a" not in code
    if target in {"hip", "opencl", "rust", "mojo"}:
        assert len(re.findall(r"cgl_packed_dot4add_[iu]8packed\(.*\+ ?1", code)) == 2


def test_a_function_of_the_program_keeps_its_name(tmp_path):
    source = (CROSSGL % "outp[0] = f32tof16(x);").replace(
        "shader S {", "shader S {\n    uint f32tof16(float v) { return uint(v); }"
    )
    assert "cgl_packed_" not in _translate(tmp_path, source, "hip")
