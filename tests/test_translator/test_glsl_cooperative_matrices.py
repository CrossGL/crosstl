"""GLSL's and SPIR-V's cooperative matrices, run on Vulkan and compared with the products computed here."""

import shutil
import struct
import subprocess

import pytest

import crosstl
from crosstl.backend.GLSL.cooperative_matrix_import import GlslCooperativeMatrixError
from crosstl.backend.SPIRV.assembly_validation import SpirvInvalidModuleError
from crosstl.backend.SPIRV.ray_tracing_import import SpirvInstructionUnsupportedError
from crosstl.translator.semantics.subgroup_matrices import (
    SubgroupMatrixUnsupportedError,
)

from .test_memory_views import _results

TARGETS = ["vulkan", "opengl", "directx", "slang", "wgsl"]
HEAD = """#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
layout(local_size_x = 8) in;
layout(set = 0, binding = 0) buffer A {{ {type} a[]; }};
layout(set = 0, binding = 1) buffer B {{ {type} b[]; }};
const int N = 2;
const int K = N * 2;
#define MATRIX(R, C, USE) coopmat<{type}, gl_ScopeSubgroup, R, C, gl_MatrixUse##USE>
#define SCALAR {type}
"""
BODY = """
MATRIX(N, 3, Accumulator) twice(MATRIX(N, 3, Accumulator) m) { return m + m; }
void main() {
    MATRIX(N, K, A) x;
    MATRIX(4, 3, B) y;
    coopMatLoad(x, a, 1, 5, gl_CooperativeMatrixLayoutRowMajor);
    coopMatLoad(y, a, 11, 4, gl_CooperativeMatrixLayoutColumnMajor);
    MATRIX(N, 3, Accumulator) z = coopMatMulAdd(x, y, MATRIX(N, 3, Accumulator)(1));
    z = -twice(z) * SCALAR(3) - z;
    for (int i = 0; i < z.length(); ++i) {
        z[i] = z[i] + 5;
    }
    z *= SCALAR(2);
    z += z / MATRIX(N, 3, Accumulator)(2);
    coopMatStore(z, b, 2, 4, gl_CooperativeMatrixLayoutRowMajor);
    coopMatStore(z, b, 10, 2, gl_CooperativeMatrixLayoutColumnMajor);
}
"""
VALUES = [(7 * k) % 11 - 4 for k in range(24)]
CONVERTED = HEAD.format(type="float") + """
void main() {
    coopmat<float, gl_ScopeSubgroup, 2, 2, gl_MatrixUseA> x;
    coopMatLoad(x, a, 0, 2, gl_CooperativeMatrixLayoutRowMajor);
    coopmat<int, gl_ScopeSubgroup, 2, 2, gl_MatrixUseA> whole = coopmat<int, gl_ScopeSubgroup, 2, 2, gl_MatrixUseA>(x);
    x = coopmat<float, gl_ScopeSubgroup, 2, 2, gl_MatrixUseA>(whole);
    coopMatStore(x, b, 0, 2, gl_CooperativeMatrixLayoutRowMajor);
}
"""


def _expected():
    x = [VALUES[1 + 5 * row : 5 + 5 * row] for row in range(2)]
    y = [[VALUES[11 + 4 * column + row] for column in range(3)] for row in range(4)]
    stored = [0] * 16
    for row in range(2):
        for column in range(3):
            value = 1 + sum(x[row][k] * y[k][column] for k in range(4))
            value = (-7 * value + 5) * 3
            stored[2 + 4 * row + column] = value
            stored[10 + 2 * column + row] = value
    return stored


def _words(element, values):
    code = "f" if element == "float" else "i"
    packed = struct.pack(f"<{len(values)}{code}", *values)
    return list(struct.unpack(f"<{len(values)}I", packed))


def _values(element, words):
    code = "f" if element == "float" else "i"
    return list(
        struct.unpack(f"<{len(words)}{code}", struct.pack(f"<{len(words)}I", *words))
    )


def _assembly(tmp_path, source):
    """``source`` compiled to SPIR-V assembly by glslang."""
    if not shutil.which("glslangValidator") or not shutil.which("spirv-dis"):
        pytest.skip("glslangValidator or spirv-dis is not installed")
    path, binary = tmp_path / "source.comp", tmp_path / "source.spv"
    path.write_text(source)
    ran = subprocess.run(
        ["glslangValidator", "--target-env", "vulkan1.3", path, "-o", binary],
        capture_output=True,
        text=True,
    )
    if ran.returncode and "coopmat" in ran.stdout:
        pytest.skip("this glslangValidator does not know cooperative matrices")
    assert ran.returncode == 0, ran.stdout
    return subprocess.run(
        ["spirv-dis", binary], check=True, capture_output=True, text=True
    ).stdout


def _source(tmp_path, reader, text):
    if reader == "spirv":
        return _assembly(tmp_path, text), ".spvasm"
    return text, ".comp"


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("reader", ["glsl", "spirv"])
@pytest.mark.parametrize("element", ["float", "int"])
def test_products_and_elements(tmp_path, element, reader, target):
    source, suffix = _source(tmp_path, reader, HEAD.format(type=element) + BODY)
    buffers = [_words(element, VALUES), [0] * 16]
    _, stored = _results(tmp_path, target, source, suffix, buffers)
    assert _values(element, stored) == _expected()


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("reader", ["glsl", "spirv"])
def test_a_conversion_rounds_each_element(tmp_path, reader, target):
    source, suffix = _source(tmp_path, reader, CONVERTED)
    buffers = [_words("float", [1.75, -2.5, 3.0, 0.25]), [0] * 4]
    _, stored = _results(tmp_path, target, source, suffix, buffers)
    assert _values("float", stored) == [1.0, -2.0, 3.0, 0.0]


@pytest.mark.parametrize("target", ["cuda", "hip", "opencl", "rust", "mojo"])
def test_other_targets_have_no_matrix_left(tmp_path, target):
    path = tmp_path / "shader.comp"
    path.write_text(HEAD.format(type="float") + BODY)
    text = crosstl.translate(str(path), target, format_output=False)
    assert "cooperative" not in text.lower()


@pytest.mark.parametrize("reader", ["glsl", "spirv"])
def test_metal_keeps_its_own_matrices(tmp_path, reader):
    body = """
void main() {
    MATRIX(8, 8, A) x;
    MATRIX(8, 8, B) y;
    coopMatLoad(x, a, 0, 8, gl_CooperativeMatrixLayoutRowMajor);
    coopMatLoad(y, a, 64, 8, gl_CooperativeMatrixLayoutColumnMajor);
    MATRIX(8, 8, Accumulator) z = MATRIX(8, 8, Accumulator)(1.0);
    z = coopMatMulAdd(x, y, z);
    coopMatStore(z, b, 0, 8, gl_CooperativeMatrixLayoutRowMajor);
}
"""
    text, suffix = _source(tmp_path, reader, HEAD.format(type="float") + body)
    path = tmp_path / f"shader{suffix}"
    path.write_text(text)
    metal = crosstl.translate(str(path), "metal", format_output=False)
    assert "simdgroup_multiply_accumulate(z, x, y, z)" in metal
    assert metal.count("simdgroup_load(") == 2
    assert "8, 0, true)" in metal
    assert "make_filled_simdgroup_matrix<float, 8, 8>(1.0)" in metal


@pytest.mark.parametrize(
    "statement, reason",
    [
        (
            "coopmat<float, gl_ScopeWorkgroup, 2, 2, gl_MatrixUseA> x;",
            "not shared by a subgroup",
        ),
        (
            "coopmat<float, gl_ScopeSubgroup, SIZE, 2, gl_MatrixUseA> x;",
            "not a constant",
        ),
        (
            "coopmat<int, gl_ScopeSubgroup, 2, 2, gl_MatrixUseA> x;"
            "coopMatLoad(x, a, 0, 2, gl_CooperativeMatrixLayoutRowMajor);",
            "whose elements are not those",
        ),
    ],
)
def test_what_has_no_form_is_refused(tmp_path, statement, reason):
    path = tmp_path / "shader.comp"
    size = "layout(constant_id = 0) const int SIZE = 2;\n"
    path.write_text(
        HEAD.format(type="float") + size + "void main() { " + statement + " }"
    )
    with pytest.raises(GlslCooperativeMatrixError, match=reason):
        crosstl.translate(str(path), "vulkan")


def test_a_sum_over_the_lanes_of_their_elements_is_refused(tmp_path):
    path = tmp_path / "shader.comp"
    head = "#extension GL_KHR_shader_subgroup_arithmetic : require\n"
    path.write_text(
        HEAD.format(type="float").replace("layout(local", head + "layout(local", 1)
        + """
void main() {
    MATRIX(2, 2, A) x = MATRIX(2, 2, A)(1.0);
    float sum = 0.0;
    for (int i = 0; i < x.length(); ++i) sum += x[i];
    b[0] = subgroupAdd(sum);
}
"""
    )
    with pytest.raises(SubgroupMatrixUnsupportedError, match="WaveActiveSum"):
        crosstl.translate(str(path), "vulkan")


@pytest.mark.parametrize(
    "kept,error,reason",
    [
        (
            "KHR",
            SpirvInvalidModuleError,
            r"OpTypeCooperativeMatrixKHR .*needs at least 5 operands, got 4",
        ),
        (
            "NV",
            SpirvInstructionUnsupportedError,
            r"OpTypeCooperativeMatrixNV .*has 5 operands instead of 4",
        ),
    ],
)
def test_a_type_with_the_other_extensions_operands_is_refused(
    tmp_path, kept, error, reason
):
    text = _assembly(tmp_path, CONVERTED)
    lines = []
    for line in text.splitlines():
        if "OpTypeCooperativeMatrixKHR" in line:
            line = line.rsplit(" ", 1)[0] if kept == "KHR" else line
            line = line.replace("MatrixKHR", f"Matrix{kept}")
        lines.append(line)
    path = tmp_path / "shader.spvasm"
    path.write_text("\n".join(lines))
    with pytest.raises(error, match=reason):
        crosstl.translate(str(path), "vulkan")
