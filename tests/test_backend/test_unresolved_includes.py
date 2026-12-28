"""An ``#include`` an importer cannot follow is refused, never dropped (#4340)."""

import pytest

import crosstl
from crosstl.translator.preprocessor.engine import PreprocessorError

HLSL = """RWStructuredBuffer<float> o;
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { o[id.x] = %s; }
"""
PROGRAMS = {
    "k.metal": (
        """using namespace metal;
kernel void k(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = %s; }
"""
    ),
    "k.hlsl": HLSL,
    "k.slang": HLSL.replace("[numthreads", '[shader("compute")]\n[numthreads'),
    "k.cu": "__global__ void k(float* o) { o[threadIdx.x] = %s; }\n",
    "k.hip": "__global__ void k(float* o) { o[threadIdx.x] = %s; }\n",
    "k.cl": "__kernel void k(__global float* o) { o[get_global_id(0)] = %s; }\n",
}
HEADER = "#define SCALE 3.0f\nfloat twice(float x) { return x * 2.0f; }\n"


def translate(folder, name, directives, value="1.0f", **options):
    path = folder / name
    path.write_text(directives + "\n" + PROGRAMS[name] % value)
    return crosstl.translate(str(path), backend="cgl", format_output=False, **options)


@pytest.mark.parametrize("name", PROGRAMS)
def test_missing_quoted_header_is_refused(tmp_path, name):
    with pytest.raises(PreprocessorError) as refusal:
        translate(tmp_path, name, '// a comment\n#include "absent.h"')
    error = refusal.value
    assert error.reason == "'absent.h' file not found"
    assert error.code == "project.translate.preprocessor-include-not-found"
    assert (error.span.file, error.span.line) == (str(tmp_path / name), 2)


def test_refusal_names_the_header_that_holds_the_directive(tmp_path):
    outer = tmp_path / "outer.h"
    outer.write_text('#pragma once\n\n#include "absent.h"\n')
    with pytest.raises(PreprocessorError, match="'absent.h' file not found") as refusal:
        translate(tmp_path, "k.cu", '#include "outer.h"')
    assert (refusal.value.span.file, refusal.value.span.line) == (str(outer), 3)


@pytest.mark.parametrize("name", PROGRAMS)
def test_header_named_by_a_macro_is_read(tmp_path, name):
    (tmp_path / "config.h").write_text(HEADER)
    directives = '#define CONFIG "config.h"\n#include CONFIG // settings'
    output = translate(tmp_path, name, directives, "twice(SCALE)")
    assert "twice(float x)" in output or "twice(f32 x)" in output
    assert "SCALE" not in output


def test_missing_header_named_by_a_macro_is_refused(tmp_path):
    with pytest.raises(PreprocessorError, match="'absent.h' file not found"):
        translate(tmp_path, "k.cu", '#define CONFIG "absent.h"\n#include CONFIG')


@pytest.mark.parametrize("operand", ["", "CONFIG", '""', '"open.h'])
def test_operand_that_names_no_header_is_refused(tmp_path, operand):
    with pytest.raises(PreprocessorError, match="#include expects") as refusal:
        translate(tmp_path, "k.cu", f"#include {operand}")
    assert (
        refusal.value.code == "project.translate.preprocessor-invalid-directive"
    ), operand


def test_header_on_the_include_path_is_read(tmp_path):
    folder = tmp_path / "include"
    folder.mkdir()
    (folder / "config.h").write_text(HEADER)
    output = translate(
        tmp_path,
        "k.cu",
        '#include "config.h"',
        "twice(SCALE)",
        include_paths=[str(folder)],
    )
    assert "SCALE" not in output


def test_directive_in_a_skipped_group_is_not_followed(tmp_path):
    directives = '#if 0\n#include "absent.h"\n#include ABSENT\n#endif'
    assert "absent" not in translate(tmp_path, "k.cu", directives)


@pytest.mark.parametrize(
    "name, header",
    [
        ("k.cu", "cuda_runtime.h"),
        ("k.cu", "math.h"),
        ("k.hip", "hip/hip_runtime.h"),
        ("k.metal", "metal_stdlib"),
        ("k.metal", "simd/simd.h"),
        ("k.cl", "opencl-c.h"),
        ("k.hlsl", "dx/linalg.h"),
    ],
)
def test_quoted_toolkit_header_reads_like_a_system_one(tmp_path, name, header):
    quoted = translate(tmp_path, name, f'#include "{header}"')
    assert quoted == translate(tmp_path, name, f"#include <{header}>")


def test_own_header_with_a_toolkit_prefix_is_still_refused(tmp_path):
    with pytest.raises(PreprocessorError, match="'cuda_helpers.h' file not found"):
        translate(tmp_path, "k.cu", '#include "cuda_helpers.h"')
