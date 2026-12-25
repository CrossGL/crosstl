"""64-bit integers as pairs of 32-bit words in WGSL and GLSL ES output, which have no 64-bit integer type."""

from __future__ import annotations

import re
import shutil
import struct
import subprocess

import pytest

import crosstl
from crosstl.translator.semantics.wide_integers import WideIntegerUnsupportedError
from tests.conformance.runtimes import provision
from tools.coverage import execution, lowering

MASK = (1 << 64) - 1


def _signed(value):
    value &= MASK
    return value - (1 << 64) if value >> 63 else value


def _quotient(a, b):
    quotient = abs(a) // abs(b)
    return -quotient if (a < 0) != (b < 0) else quotient


def _bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


# expression of the unsigned a and b, and the signed s and t of the same bits -> its value
EXPRESSIONS = {
    "a + b": lambda a, b, s, t: a + b,
    "a - b": lambda a, b, s, t: a - b,
    "a * b": lambda a, b, s, t: a * b,
    "a / b": lambda a, b, s, t: a // b,
    "a % b": lambda a, b, s, t: a % b,
    "s / t": lambda a, b, s, t: _quotient(s, t),
    "s % t": lambda a, b, s, t: s - _quotient(s, t) * t,
    "a & b": lambda a, b, s, t: a & b,
    "a | 5": lambda a, b, s, t: a | 5,
    "a ^ ~b": lambda a, b, s, t: a ^ ~b,
    "-s": lambda a, b, s, t: -s,
    "a << n": lambda a, b, s, t: a << 37,
    "a >> 3": lambda a, b, s, t: a >> 3,
    "s >> n": lambda a, b, s, t: s >> 37,
    "a < b ? 1 : 2": lambda a, b, s, t: 1 if a < b else 2,
    "s < t ? 1 : 2": lambda a, b, s, t: 1 if s < t else 2,
    "s >= n ? a : b": lambda a, b, s, t: a if s >= 37 else b,
    "a == b ? 1 : 0": lambda a, b, s, t: int(a == b),
    "min(a, b)": lambda a, b, s, t: min(a, b),
    "max(s, t)": lambda a, b, s, t: max(s, t),
    "abs(s)": lambda a, b, s, t: abs(s),
    "clamp(s, long(-7), long(9))": lambda a, b, s, t: max(-7, min(s, 9)),
    "popcount(a)": lambda a, b, s, t: bin(a).count("1"),
    "uint(a) + 1u": lambda a, b, s, t: (a + 1) & 0xFFFFFFFF,
    "long(int(a))": lambda a, b, s, t: (a & 0xFFFFFFFF) - (((a >> 31) & 1) << 32),
    "as_type<uint>(float(a))": lambda a, b, s, t: _bits(float(a)),
    "as_type<uint>(float(s))": lambda a, b, s, t: _bits(float(s)),
    "(!a || a && b) ? 3 : 4": lambda a, b, s, t: 3,
    "0x100000001ul * 3 - 7l": lambda a, b, s, t: 0x100000001 * 3 - 7,
    "long(-6.75f * 1e12f)": lambda a, b, s, t: int(
        struct.unpack("<f", struct.pack("<f", -6.75e12))[0]
    ),
}
VALUES = (
    (0x0123456789ABCDEF, 0x00000000FFFFFFFF),
    (0xFFFFFFFFFFFFFFF9, 0x0000000000000002),
    (0x8000000180000001, 0x0000000300000005),
    (0x0000000000000025, 0xFFFFFFFFFFFFFFDB),
    (0x00000000FFFFFFFF, 0x00000000FFFFFFFF),
)


def _vulkan():
    for runtime in ("vulkan-lavapipe", "vulkan-moltenvk"):
        provisioned = provision(runtime)
        if provisioned.available and provisioned.mode == "host":
            env = dict(provisioned.env)
            if env.get("CROSSTL_CONFORMANCE_VKRUN"):
                return env
    return None


def _translate(tmp_path, source, suffix=".metal", target="wgsl"):
    path = tmp_path / f"in{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), target, format_output=False)


def _run_es(code, *buffers):
    """Run GLSL ES on an OpenGL driver, which accepts it with GL_ARB_ES3_1_compatibility."""
    moderngl = pytest.importorskip("moderngl")
    try:
        context = moderngl.create_standalone_context(backend="egl")
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"no OpenGL context: {error}")
    try:
        if "GL_ARB_ES3_1_compatibility" not in context.extensions:
            pytest.skip("the driver compiles no GLSL ES compute shader")
        program = context.compute_shader(code)
        bound = []
        for binding, (kind, data) in enumerate(buffers):
            bound.append(context.buffer(data))
            if kind == "uniform":
                bound[-1].bind_to_uniform_block(binding)
            else:
                bound[-1].bind_to_storage_buffer(binding)
        program.run()
        return bound[0].read()
    finally:
        context.release()


def _run(tmp_path, code, *buffers):
    if code.startswith("#version"):
        return _run_es(code, *buffers)
    if not shutil.which("spirv-as") or not lowering.can_lower("wgsl"):
        pytest.skip("naga or spirv-as is not installed")
    env = _vulkan()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    assembly = execution.as_spirv("wgsl", code)
    assert assembly, code
    text, binary = tmp_path / "out.spvasm", tmp_path / "out.spv"
    text.write_text(assembly, encoding="utf-8")
    subprocess.run(["spirv-as", str(text), "-o", str(binary)], check=True)
    entry = re.search(r'OpEntryPoint GLCompute %\S+ "([^"]+)"', assembly).group(1)
    command = [env["CROSSTL_CONFORMANCE_VKRUN"], str(binary), entry, "1", "1", "1"]
    files = []
    for binding, (kind, data) in enumerate(buffers):
        files.append(tmp_path / f"buffer{binding}.bin")
        files[-1].write_bytes(data)
        command.append(f"{binding}:{kind}:{files[-1]}")
    ran = subprocess.run(command, capture_output=True, text=True, timeout=120, env=env)
    assert ran.returncode == 0 and ran.stdout.startswith("ok"), ran.stdout + ran.stderr
    return files[0].read_bytes()


@pytest.mark.parametrize("target", ("wgsl", "gles"))
def test_the_operations_compute_the_64_bit_values(tmp_path, target):
    count = len(EXPRESSIONS)
    body = "".join(
        f"        out[i * {count} + {index}] = ulong({text});\n"
        for index, text in enumerate(EXPRESSIONS)
    )
    code = _translate(
        tmp_path,
        f"""#include <metal_stdlib>
using namespace metal;
kernel void k(device ulong* out [[buffer(0)]], device const ulong* in [[buffer(1)]],
              constant int& n [[buffer(2)]]) {{
    for (ulong i = 0; i < {len(VALUES)}; ++i) {{
        ulong a = in[i * 2], b = in[2 * i + 1];
        long s = long(a), t = long(b);
{body}    }}
}}
""",
        target=target,
    )
    data = b"".join(struct.pack("<2Q", *pair) for pair in VALUES)
    out = _run(
        tmp_path,
        code,
        ("inout", bytes(8 * count * len(VALUES))),
        ("in", data),
        ("uniform", struct.pack("<i12x", 37)),
    )
    results = iter(struct.unpack(f"<{count * len(VALUES)}Q", out))
    wrong = [
        f"{text} for {a:#x}, {b:#x}: {got:#x}, not {expected & MASK:#x}"
        for a, b in VALUES
        for (text, function), got in zip(EXPRESSIONS.items(), results)
        for expected in (function(a, b, _signed(a), _signed(b)),)
        if got != expected & MASK
    ]
    assert not wrong, "\n".join(wrong)


@pytest.mark.parametrize("target", ("wgsl", "gles"))
def test_structures_functions_and_constants_hold_them(tmp_path, target):
    code = _translate(
        tmp_path,
        """#include <metal_stdlib>
using namespace metal;
constant ulong BIG = 0x100000000ul * 3 + 1;
struct Args { int n; ulong step; long back; };
struct Pair { long left; uint right; };
ulong scaled(ulong x, int by) { return x * by; }
void grow(thread ulong& x) { x += BIG; x++; }
Pair pair(long a) { Pair p = { a, uint(a) }; return p; }
kernel void k(device ulong* out [[buffer(0)]], constant Args& args [[buffer(1)]]) {
    ulong x = scaled(args.step, args.n);
    out[0] = x;
    grow(x);
    out[args.step - args.step + 1] = x;
    Pair p = pair(args.back);
    out[2] = p.left;
    out[3] = p.right;
    ulong table[2] = { 7, args.step };
    table[0] <<= 33;
    out[4] = table[0] + table[args.n - 2];
}
""",
        target=target,
    )
    step, back = 0x1_2345_6789, -5
    block = struct.pack("<i4xQq", 3, step, back)
    out = _run(tmp_path, code, ("inout", bytes(40)), ("uniform", block))
    expected = [step * 3, step * 3 + 0x3_0000_0002, back & MASK, back & 0xFFFFFFFF]
    assert list(struct.unpack("<5Q", out)) == [*expected, (7 << 33) + step]


@pytest.mark.parametrize("target", ("wgsl", "gles"))
def test_the_words_of_an_integer_are_its_bytes(tmp_path, target):
    code = _translate(
        tmp_path,
        """#include <metal_stdlib>
using namespace metal;
kernel void k(device ulong* out [[buffer(0)]], device const ulong* in [[buffer(1)]]) {
    uint2 words = as_type<uint2>(in[0]);
    int2 back = as_type<int2>(in[0]);
    out[0] = as_type<ulong>(words.yx);
    out[1] = as_type<ulong>(back) + 1;
    out[2] = as_type<ulong>(as_type<long>(in[0]) >> 4);
}
""",
        target=target,
    )
    value = 0xFEDCBA9876543210
    out = _run(
        tmp_path, code, ("inout", bytes(24)), ("inout", struct.pack("<Q", value))
    )
    expected = [0x76543210FEDCBA98, value + 1, 0xFFEDCBA987654321]
    assert list(struct.unpack("<3Q", out)) == expected


CUDA = """__global__ void k(long long* out, unsigned long long* in) {
    out[0] = llmin((long long)in[0], (long long)in[1]);
    out[1] = __umul64hi(in[0], in[1]);
    out[2] = __mul64hi((long long)in[0], (long long)in[1]);
    out[3] = llroundf(-2.5f);
    out[4] = llrintf(2.5f);
    out[5] = __ffsll((long long)in[2]);
    out[6] = __brevll(in[2]);
}
"""


@pytest.mark.parametrize("target", ("wgsl", "gles"))
def test_the_library_functions_that_take_them(tmp_path, target):
    a, b, c = 0xFFFFFFFF00000003, 0x123456789ABCDEF0, 1 << 40
    out = _run(
        tmp_path,
        _translate(tmp_path, CUDA, ".cu", target),
        ("inout", bytes(56)),
        ("inout", struct.pack("<3Q", a, b, c)),
    )
    expected = [_signed(a), a * b >> 64, _signed(a) * b >> 64, -3, 2, 41, 1 << 23]
    assert [v & MASK for v in struct.unpack("<7q", out)] == [v & MASK for v in expected]


@pytest.mark.parametrize(
    ("body", "message"),
    (
        ("ulong x = 1; uint y = uint(x++);", "the value of '\\+\\+'"),
        ("ulong x = in[0]; uint y = uint(x = 3);", None),
    ),
)
def test_values_of_steps_are_refused_or_written(tmp_path, body, message):
    source = (
        "#include <metal_stdlib>\nusing namespace metal;\n"
        "kernel void k(device uint* out [[buffer(0)]], device const ulong* in [[buffer(1)]]) "
        f"{{ {body} out[0] = y; }}\n"
    )
    if message is None:
        assert "vec2<u32>" in _translate(tmp_path, source)
        return
    with pytest.raises(WideIntegerUnsupportedError, match=message):
        _translate(tmp_path, source)


@pytest.mark.parametrize("target", ("vulkan", "slang"))
def test_other_targets_keep_their_64_bit_integers(tmp_path, target):
    path = tmp_path / "in.metal"
    path.write_text(
        "#include <metal_stdlib>\nusing namespace metal;\n"
        "kernel void k(device ulong* out [[buffer(0)]]) { out[0] = out[1] * 3; }\n",
        encoding="utf-8",
    )
    assert "cgl_wide" not in crosstl.translate(str(path), target, format_output=False)
