"""SPIR-V, WGSL and Slang output of a union with a byte view (``union { uint2 val; uchar4 bytes[2]; }``).

The storage lowering (:mod:`crosstl.translator.codegen.spirv_union_storage`) keeps one ``uvec2`` and reads each
``u8vec4`` of the byte view as the four bytes of one storage word, least significant first. A write of a whole
``u8vec4`` packs it into the word, and a write of one lane, including the Metal importer's
``CrossGLMetalVectorIndex_u8vec4_set`` helper, replaces one byte. Narrow-integer legalization keeps the union's
members at their declared width, so the word count is the view's, not that of a widened ``ivec4[2]``.
"""

from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.spirv_union_storage import UnionLayoutError
from tests.test_translator.test_memory_views import _results, _run, _vulkan_runtime
from tools.coverage import execution

REQUIRE_ENV = "CROSSTL_REQUIRE_UNION_BYTE_EXECUTION"
TARGETS = ("vulkan", "wgsl", "slang")
INVOCATIONS = 8
WORDS = 6

# The shape of MLX's random.metal: a union written through its words and read through its bytes.
METAL = """#include <metal_stdlib>
using namespace metal;

union rbits {
  uint2 val;
  uchar4 bytes[2];
};

rbits make(uint2 x) {
  rbits v;
  v.val.x = x.x;
  v.val.y = x.y;
  return v;
}

kernel void k(device uint* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  rbits v = make(uint2(0x04030201u * (i + 1u), 0x80706050u + i));
  uint acc = 0u;
  for (int j = 0; j < 4; ++j) {
    acc = acc * 7u + uint(v.bytes[1][j]);
  }
  v.bytes[1][0] = uchar(7);
  v.bytes[0][i & 3u] = uchar(200u + i);
  uchar4 c = v.bytes[0];
  out[i * 6u + 0u] = v.val.x;
  out[i * 6u + 1u] = v.val.y;
  out[i * 6u + 2u] = acc;
  out[i * 6u + 3u] = uint(c.x) + uint(c.w) * 256u;
  v.bytes[1] = uchar4(uchar(i), 2, 3, 250);
  out[i * 6u + 4u] = v.val.y;
  v.bytes[0] = c.wzyx;
  out[i * 6u + 5u] = v.val.x;
}
"""


def expected_words():
    """What the Metal kernel stores, one little-endian union per invocation."""

    def word(lanes):
        return int.from_bytes(bytes(lanes), "little")

    words = []
    for i in range(INVOCATIONS):
        first = (0x04030201 * (i + 1)) & 0xFFFFFFFF
        second = (0x80706050 + i) & 0xFFFFFFFF
        lanes = [list(first.to_bytes(4, "little")), list(second.to_bytes(4, "little"))]
        acc = 0
        for value in lanes[1]:
            acc = (acc * 7 + value) & 0xFFFFFFFF
        lanes[1][0] = 7
        lanes[0][i & 3] = (200 + i) & 0xFF
        copy = list(lanes[0])
        row = [word(lanes[0]), word(lanes[1]), acc, copy[0] + copy[3] * 256]
        lanes[1] = [i & 0xFF, 2, 3, 250]
        row.append(word(lanes[1]))
        row.append(word(copy[::-1]))
        words += row
    return words


def translate(tmp_path, source, backend, suffix=".metal"):
    path = tmp_path / f"union{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def run_tool(command):
    result = subprocess.run(command, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    return result


def spirv_binary(tmp_path, code):
    """Assemble and validate SPIR-V assembly; skip when SPIRV-Tools is missing."""
    if not (shutil.which("spirv-as") and shutil.which("spirv-val")):
        pytest.skip("SPIRV-Tools is not installed")
    source, binary = tmp_path / "union.spvasm", tmp_path / "union.spv"
    source.write_text(code, encoding="utf-8")
    run_tool(["spirv-as", "--target-env", "vulkan1.1", str(source), "-o", str(binary)])
    run_tool(["spirv-val", "--target-env", "vulkan1.1", str(binary)])
    return binary


def wgsl_binary(tmp_path, code):
    """Validate WGSL with naga and convert it to SPIR-V; skip when naga is missing."""
    naga = shutil.which("naga")
    if naga is None:
        pytest.skip("naga is not installed")
    source, binary = tmp_path / "union.wgsl", tmp_path / "union-wgsl.spv"
    source.write_text(code, encoding="utf-8")
    run_tool([naga, str(source), str(binary)])
    return binary


def slang_binary(tmp_path, code):
    """Compile Slang to SPIR-V with slangc and validate it; skip when slangc is missing."""
    slangc = shutil.which("slangc")
    if slangc is None:
        pytest.skip("slangc is not installed")
    source, binary = tmp_path / "union.slang", tmp_path / "union-slang.spv"
    source.write_text(code, encoding="utf-8")
    run_tool([slangc, str(source), "-target", "spirv", "-o", str(binary)])
    if shutil.which("spirv-val"):
        run_tool(["spirv-val", "--target-env", "vulkan1.2", str(binary)])
    return binary


BINARIES = {"vulkan": spirv_binary, "wgsl": wgsl_binary, "slang": slang_binary}


def vulkan_runtime():
    """A host Vulkan runtime and ``vkrun``, or ``None``: lavapipe, else MoltenVK or KosmicKrisp."""
    try:
        from tests.conformance.runtimes import provision
    except ImportError:
        return None
    for runtime in ("vulkan-lavapipe", "vulkan-moltenvk", "vulkan-kosmickrisp"):
        try:
            provisioned = provision(runtime)
        except Exception:
            continue
        if provisioned.available and provisioned.mode == "host":
            env = dict(provisioned.env)
            if env.get("CROSSTL_CONFORMANCE_VKRUN"):
                return env
    return None


@pytest.mark.parametrize("backend", TARGETS)
def test_byte_view_lowers_to_the_storage_words(backend, tmp_path):
    code = translate(tmp_path, METAL, backend)
    assert "CrossGLUnionStorage" in code
    if backend == "vulkan":
        members = re.findall(r'OpMemberName %\w+ \d+ "(\w+)"', code)
        assert "CrossGLUnionStorage" in members
        assert not {"val", "bytes"} & set(members)
    else:
        # Each u8vec4 is the four bytes of one word, from the least significant up.
        assert "255u" in code and "24u" in code
        assert ".bytes" not in code and ".val" not in code
    BINARIES[backend](tmp_path, code)


@pytest.mark.parametrize("backend", TARGETS)
def test_byte_view_computes_what_the_metal_kernel_computes(backend, tmp_path):
    env = vulkan_runtime()
    if env is None:
        if os.environ.get(REQUIRE_ENV) == "1":
            pytest.fail(
                f"{REQUIRE_ENV}=1 but no host Vulkan runtime with vkrun is available"
            )
        pytest.skip(f"no host Vulkan runtime; set {REQUIRE_ENV}=1 to require one")
    binary = BINARIES[backend](tmp_path, translate(tmp_path, METAL, backend))
    disassembled = run_tool(["spirv-dis", str(binary)]).stdout
    entry = re.search(r'OpEntryPoint GLCompute %\w+ "(\w+)"', disassembled).group(1)
    result_path = tmp_path / "result.bin"
    result_path.write_bytes(bytes(4 * WORDS * INVOCATIONS))
    command = [
        env["CROSSTL_CONFORMANCE_VKRUN"],
        str(binary),
        entry,
        str(INVOCATIONS),
        "1",
        "1",
        f"0:inout:{result_path}",
    ]
    result = subprocess.run(
        command, capture_output=True, text=True, timeout=120, env={**os.environ, **env}
    )
    assert result.returncode == 0, result.stdout + result.stderr
    count = WORDS * INVOCATIONS
    assert (
        list(struct.unpack(f"<{count}I", result_path.read_bytes())) == expected_words()
    )


def crossgl(body, *, helpers="", lanes="u8vec4"):
    return f"""shader s {{
    @union_layout(8, 8, little_endian, metal)
    struct Bits {{
        @union_member_layout(0, 8, 8) uvec2 words;
        @union_member_layout(0, 8, 4) {lanes}[2] bytes;
    }}
    {helpers}
    compute {{
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer uint* outp;
        void main() {{
            uint idx = gl_GlobalInvocationID.x;
            Bits b;
            b.words = uvec2(idx, idx + 1u);
            {body}
            outp[idx] = b.words.y;
        }}
    }}
}}
"""


# Statements on the union (words 0 and 1), the helper they call, and the values of ``words.y`` and ``outp[1]`` after.
LANE_WRITES = {
    "lane": (
        "b.bytes[1].z = uint8(7); b.bytes[0][(idx + 1u) & 3u] = uint8(5);",
        "",
        [1 | 7 << 16, 5 << 8],
    ),
    "called-view": (
        "b.bytes[0] = next_bytes(idx);",
        "u8vec4 next_bytes(uint i) { return u8vec4(1, 2, 3, uint8(i + 200u)); }",
        [1, 1 | 2 << 8 | 3 << 16 | 200 << 24],
    ),
    "called-lane": (
        "b.bytes[1][pick(idx)] = uint8(9);",
        "uint pick(uint i) { return (i + 3u) & 3u; }",
        [1 | 9 << 24, 0],
    ),
    "swizzle": ("b.bytes[1].xy = u8vec2(4, 2);", "", [4 | 2 << 8, 0]),
    "update": ("b.bytes[1].x++;", "", [2, 0]),
    "compound": ("b.bytes[1].x += uint8(255);", "", [0, 0]),
    "wrapped": (
        "b.words = uvec2(0u, 0xFFF0FEFFu); b.bytes[1].x++; b.bytes[1].y += uint8(5); "
        "b.bytes[1][idx + 2u] *= uint8(3); b.bytes[1].x--;",
        "",
        [0xFFD003FF, 0],
    ),
}


@pytest.mark.parametrize("backend", TARGETS)
@pytest.mark.parametrize("form", LANE_WRITES)
def test_lane_writes_replace_one_byte_of_the_word(backend, form, tmp_path):
    body, helpers, expected = LANE_WRITES[form]
    source = crossgl(f"{body} outp[idx + 1u] = b.words.x;", helpers=helpers)
    code = translate(tmp_path, source, backend, suffix=".cgl")
    BINARIES[backend](tmp_path, code)
    assert _results(tmp_path, backend, source, ".cgl", [[7, 7]]) == [expected]


@pytest.mark.parametrize("backend", TARGETS)
def test_a_signed_lane_extends_its_sign(backend, tmp_path):
    body = "b.words.y = 0xFEu; outp[idx + 1u] = uint(b.bytes[1].x);"
    source = crossgl(body, lanes="i8vec4")
    code = translate(tmp_path, source, backend, suffix=".cgl")
    BINARIES[backend](tmp_path, code)
    assert _results(tmp_path, backend, source, ".cgl", [[7, 7]]) == [[0xFE, 0xFFFFFFFE]]


REFUSALS = {
    "whole-array-view-unsupported": (
        "u8vec4 copy[2] = b.bytes; outp[idx + 1u] = uint(copy[0].x);"
    ),
    # The word that holds the byte is written, so the byte is not the value of the expression. SPIR-V and WGSL output
    # write an update as an assignment first.
    "interpreted-assignment-value-unsupported": (
        "uint8 r = (b.bytes[1].y = uint8(3)); outp[idx + 1u] = uint(r);"
    ),
}


@pytest.mark.parametrize("backend", TARGETS)
@pytest.mark.parametrize("reason", REFUSALS)
def test_byte_views_without_an_exact_lowering_are_refused(backend, reason, tmp_path):
    with pytest.raises(UnionLayoutError) as caught:
        translate(tmp_path, crossgl(REFUSALS[reason]), backend, suffix=".cgl")
    error = caught.value
    if reason == "interpreted-update-unsupported" and backend != "slang":
        reason = "interpreted-assignment-value-unsupported"
    assert error.reason == reason
    assert error.union_name == "Bits"
    assert error.project_diagnostic_code == (
        f"project.translate.{backend}-union-layout-unsupported"
    )


@pytest.mark.parametrize("backend", TARGETS)
def test_the_value_of_a_lane_update_is_refused(tmp_path, backend):
    body = "uint8 r = b.bytes[1].x++; outp[idx + 1u] = uint(r);"
    with pytest.raises(UnionLayoutError):
        translate(tmp_path, crossgl(body), backend, ".cgl")


UPDATES = """
    b.words = uvec2(0u, 0xFFF0FEFFu);
    b.bytes[1].x++;
    b.bytes[1].y += uint8(5);
    b.bytes[1][idx + 2u] *= uint8(3);
    b.bytes[1].x--;
"""


@pytest.mark.parametrize("backend", TARGETS)
def test_updates_of_a_lane_wrap_and_keep_the_other_bytes(backend, tmp_path):
    runtime = _vulkan_runtime()
    if runtime is None:
        pytest.skip("requires a Vulkan driver")
    code = translate(tmp_path, crossgl(UPDATES), backend, ".cgl")
    module = code if backend == "vulkan" else execution.as_spirv(backend, code)
    if module is None:
        pytest.skip(f"requires a {backend} compiler")
    (output,) = _run(tmp_path, runtime, module, [bytes(4)])
    assert struct.unpack("<I", output) == (0xFFD003FF,)
