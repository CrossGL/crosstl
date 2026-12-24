"""Hints to unroll a loop, or not to, between CrossGL and the languages that have them."""

import re
import shutil

import pytest

import crosstl
from crosstl.translator.loop_controls import pragma_loop_attribute
from tests.test_translator.test_slang_value_resizes import compile_slang, run_tool
from tools.coverage import validators

SOURCE = """shader Hints {
    const int COUNT = 4;
    compute {
        layout(local_size_x = 1) in;
        RWStructuredBuffer<float> f @binding(0);
        void main() {
            float s = 0.0;
            @unroll for (int a = 0; a < COUNT; a++) { s += f[a]; }
            @unroll(2) for (int b = 8; b > 0; b -= 2) { s *= f[b]; }
            @loop for (int c = 0; c < 4; ++c) { s += 1.0; }
            @unroll while (s < 5.0) { s += 2.0; }
            @loop do { s += 1.0; } while (s < 9.0);
            for (int d = 0; d < 4; ++d) { s += 1.0; }
            f[0] = s;
        }
    }
}"""


def _translate(tmp_path, source, backend, name="hints.cgl"):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _hints(code):
    """Each loop's hint and first word, in order; ``None`` for a loop without a hint."""
    return [
        (hint.strip() or None, word)
        for hint, word in re.findall(
            r"^[ \t]*((?:#pragma[^\n]*\n[ \t]*|\[\w+\]\s*|@\w+(?:\(\d+\))? )?)(for|while|do)\b(?![^\n]*;$)",
            code,
            re.MULTILINE,
        )
    ]


WORDS = ("for", "for", "for", "while", "do", "for")
CLANG = "#pragma clang loop "
SPELLINGS = {
    "metal": [
        CLANG + "unroll(full)",
        CLANG + "unroll_count(2)",
        CLANG + "unroll(disable)",
        CLANG + "unroll(full)",
        CLANG + "unroll(disable)",
        None,
    ],
    # DXC and Slang refuse to unroll the while loop, whose number of turns is unknown.
    "directx": ["[unroll]", "[unroll]", "[loop]", None, "[loop]", None],
    "cuda": [
        "#pragma unroll",
        "#pragma unroll 2",
        "#pragma unroll 1",
        "#pragma unroll",
        "#pragma unroll 1",
        None,
    ],
    "opengl": [None] * 6,
}
SPELLINGS["slang"] = [None, *SPELLINGS["directx"][1:]]
SPELLINGS["hip"] = SPELLINGS["cuda"]


@pytest.mark.parametrize("backend", SPELLINGS)
def test_each_target_has_its_spelling(tmp_path, backend):
    code = _translate(tmp_path, SOURCE, backend)
    assert _hints(code) == list(zip(SPELLINGS[backend], WORDS)), code


def test_spirv_loop_controls(tmp_path):
    code = _translate(tmp_path, SOURCE, "vulkan")
    assert re.findall(r"OpLoopMerge %\w+ %\w+ (\w+)", code) == [
        "Unroll",
        "Unroll",
        "DontUnroll",
        "Unroll",
        "DontUnroll",
        "None",
    ]


def test_directx_compiles(tmp_path):
    dxc = shutil.which("dxc")
    if dxc is None:
        pytest.skip("dxc is not installed")
    path = tmp_path / "hints.hlsl"
    path.write_text(_translate(tmp_path, SOURCE, "directx"), encoding="utf-8")
    run_tool([dxc, "-T", "cs_6_0", "-E", "CSMain", str(path)])


def test_slang_compiles(tmp_path):
    compile_slang(tmp_path, _translate(tmp_path, SOURCE, "slang"))


@pytest.mark.parametrize("backend", ("opengl", "wgsl", "vulkan", "opencl"))
def test_other_targets_compile(tmp_path, backend):
    language = {"opengl": "glsl", "vulkan": "spirv"}.get(backend, backend)
    code = _translate(tmp_path, SOURCE, backend)
    if not validators.available(language):
        pytest.skip(f"no {language} compiler is installed")
    verdict = validators.validate(language, code)
    assert verdict.accepted, verdict.log


@pytest.mark.parametrize(
    "loop",
    (
        "for (int i = 0; i < n; i++) { s += 1.0; }",
        "for (int i = 0; i < 4; i++) { s += 1.0; i += 1; }",
        "for (int i = 0; i > -4; i++) { s += 1.0; if (s > 9.0) { break; } }",
        "for (int i = 0; i < 5000; i++) { s += 1.0; }",
        "for (int i = 0; i < 4; i *= 2) { s += 1.0; if (s > 9.0) { break; } }",
        "for (int i = 0; s < 9.0; i++) { s += 1.0; }",
    ),
)
def test_hlsl_does_not_unroll_an_unknown_count(tmp_path, loop):
    source = SOURCE[: SOURCE.index("@unroll")] + f"int n = int(f[1]); @unroll {loop}"
    code = _translate(tmp_path, source + " f[0] = s; } } }", "directx")
    assert _hints(code) == [(None, "for")]


METAL = """#include <metal_stdlib>
using namespace metal;
#define UNROLL _Pragma("clang loop unroll(full)")
template <typename T> T twice(T v) {
    UNROLL
    for (int i = 0; i < 1; i++) { v += v; }
    return v;
}
kernel void sum(device float* f [[buffer(0)]]) {
    float s = 0;
    UNROLL for (int i = 0; i < 4; ++i) s += f[i];
    if (s > 1)
#pragma clang loop unroll_count(4)
        for (int i = 0; i < 8; ++i) { s += 1; }
    #pragma unroll 2
    while (s < 3) { s += 1; }
    #pragma clang loop unroll(disable) // keep it small
    do { s += 1; } while (s < 4);
    #pragma nounroll
    #pragma clang loop vectorize(enable)
    for (int i = 0; i < 4; ++i) { s += f[i]; }
    #pragma clang loop vectorize(enable)
    for (int i = 0; i < 4; ++i) { s += f[i]; }
    f[0] = twice<float>(s);
}"""
HLSL = """RWStructuredBuffer<float> f;
[numthreads(1, 1, 1)] void main() {
    float s = 0;
    [unroll] for (int i = 0; i < 4; i++) s += f[i];
    [unroll(4)] for (int i = 0; i < 3; i++) { s += f[i]; }
    [loop] while (s < 3) { s += 1; }
    [fastopt] for (int k = 0; k < 4; k++) { s += f[k]; }
    f[0] = s;
}"""
SLANG = HLSL.replace("[numthreads", '[shader("compute")] [numthreads').replace(
    "[unroll(4)]", "[ForceUnroll(4)]"
)
GLSL = """#version 450
#extension GL_EXT_control_flow_attributes : enable
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer B { float f[]; };
void main() {
    float s = 0.0;
    [[unroll]] for (int i = 0; i < 4; i++) s += f[i];
    [[dont_unroll]] while (s < 3.0) { s += 1.0; }
    for (int i = 0; i < 4; i++) s += f[i];
    f[0] = s;
}"""
CUDA = """__global__ void sum(float* f) {
    float s = 0;
#pragma unroll 4
    for (int i = 0; i < 4; i++) s += f[i];
#pragma unroll 1
    for (int i = 0; i < 4; i++) s += f[i];
#pragma unroll
    while (s < 3.0f) { s += 1.0f; }
    for (int i = 0; i < 4; i++) s += f[i];
    f[0] = s;
}"""
IMPORTS = {
    "hints.metal": (
        METAL,
        ["@unroll", "@unroll(4)", "@unroll(2)", "@loop", "@loop", None, "@unroll"],
    ),
    "hints.hlsl": (HLSL, ["@unroll", "@unroll(4)", "@loop", None]),
    "hints.slang": (SLANG, ["@unroll", "@unroll(4)", "@loop", None]),
    "hints.comp": (GLSL, ["@unroll", "@loop", None]),
    "hints.cu": (CUDA, ["@unroll(4)", "@loop", "@unroll", None]),
    "hints.hip": (CUDA, ["@unroll(4)", "@loop", "@unroll", None]),
}


@pytest.mark.parametrize("name", IMPORTS)
def test_imports(tmp_path, name):
    source, expected = IMPORTS[name]
    code = _translate(tmp_path, source, "cgl", name)
    assert [hint for hint, _ in _hints(code)] == expected, code
    assert _hints(_translate(tmp_path, code, "metal"))


def test_spirv_import(tmp_path):
    tools = [shutil.which(tool) for tool in ("glslangValidator", "spirv-dis")]
    if None in tools:
        pytest.skip("glslangValidator and spirv-dis are not installed")
    source, binary = tmp_path / "hints.comp", tmp_path / "hints.spv"
    source.write_text(GLSL, encoding="utf-8")
    run_tool([tools[0], "-V", str(source), "-o", str(binary)])
    text = run_tool([tools[1], str(binary)]).stdout
    code = _translate(tmp_path, text, "cgl", "hints.spvasm")
    assert [hint for hint, _ in _hints(code)] == ["@unroll", "@loop", None], code
    partial = text.replace(" Unroll", " PartialCount 4", 1)
    code = _translate(tmp_path, partial, "cgl", "partial.spvasm")
    assert _hints(code)[0][0] == "@unroll(4)"


def test_metal_round_trip_keeps_every_hint(tmp_path):
    code = _translate(tmp_path, METAL, "metal", "hints.metal")
    hints = [hint for hint, _ in _hints(code)]
    assert sorted(filter(None, hints)) == sorted(
        [CLANG + "unroll(full)"] * 2
        + [CLANG + "unroll(disable)"] * 2
        + [CLANG + "unroll_count(2)", CLANG + "unroll_count(4)"]
    )


@pytest.mark.parametrize(
    "text, attribute",
    (
        ("clang loop unroll(enable)", "@unroll "),
        ("clang loop vectorize(enable) unroll_count(8)", "@unroll(8) "),
        ("unroll(3)", "@unroll(3) "),
        ("unroll 1", "@loop "),
        ("clang loop unroll_count(N)", None),
        ("clang loop vectorize(enable)", None),
        ("clang fp contract(off)", None),
        ("unroll_and_jam", None),
    ),
)
def test_pragma_texts(text, attribute):
    assert pragma_loop_attribute(text) == attribute
