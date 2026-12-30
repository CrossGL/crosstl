"""Precise evaluation on CUDA, HIP, WGSL, Rust and Mojo (crosstl/translator/codegen/precise_evaluation.py).

CUDA emits every floating multiply of a precisely evaluated function as ``__fmul_rn``, ``__dmul_rn`` or
``__hmul_rn``, which nvcc never merges into a multiply-add. HIP starts the function, and each vector helper it calls,
with ``#pragma clang fp contract(off)``. Rust writes each operation as a SPIR-V instruction with the ``NoContraction``
decoration (crosstl/translator/codegen/rust_precise_arithmetic.py). WGSL passes the result of each operation through an
integer operation (crosstl/translator/codegen/wgsl_precise_arithmetic.py). Mojo cannot keep the evaluation order and
refuses.
"""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.precise_evaluation import (
    PreciseEvaluationUnsupportedError,
)
from tools.coverage import execution, lowering

PRECISE_KERNEL = """@compute
@precise
@workgroup_size(64, 1, 1)
fn k(
    @group(0) @binding(0) var<storage, read_write> a: array<vec4<f32>>,
    @group(0) @binding(1) var<storage, read_write> o: array<f32>
) {
    var i: i32 = gl_GlobalInvocationID.x;
    var acc: f32 = 1.0f;
    acc *= a[i].x;
    acc += a[i].y * a[i].z;
    var v: vec4<f32> = a[i] * a[i + 1] + a[i + 2];
    v *= 2.0f;
    var d: f64 = f64(acc) * f64(acc) - 1.0;
    o[i] = acc + v.x + f32(d);
}
"""

CONTRACTED_KERNEL = PRECISE_KERNEL.replace("@precise\n", "")

SCALAR_KERNEL = """@compute
@precise
@workgroup_size(64, 1, 1)
fn k(
    @group(0) @binding(0) var<storage, read_write> a: array<f32>,
    @group(0) @binding(1) var<storage, read_write> o: array<f32>
) {
    var i: i32 = gl_GlobalInvocationID.x;
    var acc: f32 = 0.0f;
    acc = acc + a[i] * a[i + 2];
    o[i] = a[i] * a[i] - acc;
}
"""

HALF_KERNEL = """@compute
@precise
@workgroup_size(64, 1, 1)
fn k(
    @group(0) @binding(0) var<storage, read_write> a: array<f16>,
    @group(0) @binding(1) var<storage, read_write> o: array<f16>
) {
    var i: i32 = gl_GlobalInvocationID.x;
    o[i] = a[i] * a[i + 1] + a[i + 2];
}
"""

MATRIX_KERNEL = """@compute
@precise
@workgroup_size(64, 1, 1)
fn k(
    @group(0) @binding(0) var<storage, read_write> a: array<mat4>,
    @group(0) @binding(1) var<storage, read_write> o: array<vec4>
) {
    var i: i32 = gl_GlobalInvocationID.x;
    o[i] = a[i] * o[i + 1];
}
"""

SIDE_EFFECT_TARGET_KERNEL = """@compute
@precise
@workgroup_size(64, 1, 1)
fn k(
    @group(0) @binding(0) var<storage, read_write> a: array<f32>,
    @group(0) @binding(1) var<storage, read_write> o: array<f32>
) {
    var i: i32 = gl_GlobalInvocationID.x;
    var j: i32 = i;
    o[j++] *= a[i];
}
"""

VECTOR_KERNEL = """@compute
@precise
@workgroup_size(64, 1, 1)
fn k(@group(0) @binding(0) var<storage, read_write> a: array<vec4<f32>>) {
    var i: i32 = gl_GlobalInvocationID.x;
    a[i] = a[i] * 2.0f + a[i + 1] / a[i + 2];
}
"""

# An HLSL ``precise`` local makes its function evaluate precisely.
PRECISE_LOCAL_SHADER = """shader main {
    float g(float a, float b) {
        return (a * b) + 1.0;
    }
    compute {
    @ numthreads(64, 1, 1)
    void main(uvec3 id @ gl_GlobalInvocationID) {
        float y = 2.0 * 3.0;
        precise float x = y * y + 1.0;
    }
    }
}
"""


def translate(tmp_path, source, backend):
    path = tmp_path / "k.cgl"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def function_text(code, name):
    start = re.search(rf"\b{name}\(", code).start()
    end = code.index("\n}\n", start)
    return code[start:end]


def test_cuda_precise_function_multiplies_without_contraction(tmp_path):
    cuda = translate(tmp_path, PRECISE_KERNEL, "cuda")
    body = function_text(cuda, "k")
    assert "acc = __fmul_rn(acc, a[i].x);" in body
    assert "acc += __fmul_rn(a[i].y, a[i].z);" in body
    assert "__dmul_rn(static_cast<double>(acc), static_cast<double>(acc))" in body
    assert "cgl_float4_mul_precise(a[i], a[(i + 1)])" in body
    assert "v = cgl_float4_mul_scalar_precise(v, 2.0f)" in body
    helper = function_text(cuda, "cgl_float4_mul_precise")
    assert helper.count("__fmul_rn(") == 4
    # A plain floating multiply would let nvcc fuse it with the following add; the index computation is integral.
    assert not re.search(
        r"[\w\]\)] \* [\w(]", body.replace("blockIdx.x * blockDim.x", "")
    )


def test_cuda_function_that_is_not_precise_is_unchanged(tmp_path):
    cuda = translate(tmp_path, CONTRACTED_KERNEL, "cuda")
    assert "__fmul_rn" not in cuda
    assert "__dmul_rn" not in cuda
    assert "_precise" not in cuda
    assert "acc *= a[i].x;" in cuda


def test_cuda_precise_half_multiply_uses_hmul_rn(tmp_path):
    cuda = translate(tmp_path, HALF_KERNEL, "cuda")
    assert "o[i] = (__hmul_rn(a[i], a[(i + 1)]) + a[(i + 2)]);" in cuda


def test_cuda_precise_local_makes_its_function_precise(tmp_path):
    cuda = translate(tmp_path, PRECISE_LOCAL_SHADER, "cuda")
    assert "__fmul_rn(y, y)" in function_text(cuda, "compute_main")
    # ``g`` declares nothing precise.
    assert "__fmul_rn" not in function_text(cuda, "g")


@pytest.mark.parametrize(
    ("backend", "error"),
    [
        ("cuda", "CudaLoweringRefused"),
        ("hip", "HipLoweringRefused"),
    ],
)
def test_precise_matrix_arithmetic_is_refused(tmp_path, backend, error):
    with pytest.raises(Exception) as caught:
        translate(tmp_path, MATRIX_KERNEL, backend)
    assert type(caught.value).__name__ == error
    assert "precise '*' on mat4x4" in str(caught.value)
    assert "no uncontracted form" in str(caught.value)


def test_hip_precise_half_arithmetic_is_refused(tmp_path):
    with pytest.raises(Exception) as caught:
        translate(tmp_path, HALF_KERNEL, "hip")
    assert type(caught.value).__name__ == "HipLoweringRefused"
    assert "precise '*' on f16 and f16" in str(caught.value)


def test_cuda_precise_multiply_assignment_evaluates_its_target_once(tmp_path):
    cuda = translate(tmp_path, SIDE_EFFECT_TARGET_KERNEL, "cuda")
    assert cuda.count("j++") == 1
    assert "o[cgl_index_0] = __fmul_rn(o[cgl_index_0], cgl_assigned_0);" in cuda


def test_hip_precise_function_disables_contraction_for_its_body(tmp_path):
    hip = translate(tmp_path, PRECISE_KERNEL, "hip")
    body = function_text(hip, "k")
    assert re.match(r"k\([^)]*\)\n\{\n\s*#pragma clang fp contract\(off\)\n", body)
    assert (
        "cgl_float4_add_precise(cgl_float4_mul_precise(a[i], a[(i + 1)]), a[(i + 2)])"
        in body
    )
    for helper in ("cgl_float4_mul_precise", "cgl_float4_add_precise"):
        assert re.match(
            rf"{helper}\([^)]*\)\n\{{\n\s*#pragma clang fp contract\(off\)\n",
            function_text(hip, helper),
        )
    # The side-effecting ``*=`` needs no rewrite: the pragma covers it.
    side_effect = translate(tmp_path, SIDE_EFFECT_TARGET_KERNEL, "hip")
    assert "o[j++] *= a[i];" in side_effect


def test_hip_function_that_is_not_precise_is_unchanged(tmp_path):
    hip = translate(tmp_path, CONTRACTED_KERNEL, "hip")
    assert "fp contract" not in hip
    assert "_precise" not in hip


@pytest.mark.parametrize(
    ("backend", "label", "reason"),
    [
        ("mojo", "Mojo", "no control over floating-point contraction"),
    ],
)
def test_targets_without_precise_evaluation_refuse_it(tmp_path, backend, label, reason):
    with pytest.raises(PreciseEvaluationUnsupportedError) as caught:
        translate(tmp_path, SCALAR_KERNEL, backend)
    error = caught.value
    assert error.code == "project.translate.precise-evaluation-unsupported"
    assert error.missing_capabilities == (f"{backend}.precise-evaluation",)
    assert error.constructs == ("function k",)
    assert str(error).startswith(f"{label} cannot evaluate")
    assert reason in str(error)
    # Without the marker the same program translates.
    assert translate(tmp_path, SCALAR_KERNEL.replace("@precise\n", ""), backend)


def test_rust_precise_operations_call_the_decorated_instructions(tmp_path):
    rust = translate(tmp_path, PRECISE_KERNEL, "rust")
    kernel = function_text(rust, "k")
    assert "__cgl_precise_add_f32(acc, __cgl_precise_mul_f32(" in kernel
    assert "__cgl_precise_add_f32x4(__cgl_precise_mul_f32x4(" in kernel
    assert "Vec4::new(2.0, 2.0, 2.0, 2.0)" in kernel
    assert "__cgl_precise_sub_f64(__cgl_precise_mul_f64(" in kernel
    # Integer arithmetic, such as the index, has nothing to contract.
    assert "(i + 1)" in kernel
    assert not re.search(r"[*/-]=? |\+= ", kernel.split("{", 1)[1]), kernel
    assert "cgl_precise" not in translate(tmp_path, CONTRACTED_KERNEL, "rust")


@pytest.mark.skipif(not lowering.can_lower("rust"), reason="rust-gpu is not installed")
def test_rust_gpu_decorates_every_precise_operation(tmp_path):
    assembly = execution.as_spirv("rust", translate(tmp_path, PRECISE_KERNEL, "rust"))
    operations = re.findall(r"(%\S+) = OpF(?:Mul|Add|Sub|Div) ", assembly)
    decorated = re.findall(r"OpDecorate (%\S+) NoContraction", assembly)
    assert len(operations) == 10
    assert sorted(operations) == sorted(decorated)


@pytest.mark.parametrize(
    "statement",
    [
        "var m: mat2 = mat2(1.0f); o[i] = (m * m)[0].x;",
        "var h: f16 = f16(a[i]); o[i] = f32(h * h);",
        "o[i] = a[i] % 2.0f;",
        "o[i] = a[i]; o[i]++;",
    ],
)
def test_rust_refuses_a_precise_operation_without_a_decorated_instruction(
    tmp_path, statement
):
    source = SCALAR_KERNEL.replace("o[i] = a[i] * a[i] - acc;", statement)
    with pytest.raises(PreciseEvaluationUnsupportedError) as caught:
        translate(tmp_path, source, "rust")
    assert caught.value.missing_capabilities == ("rust.precise-evaluation",)


@pytest.mark.parametrize("source", [SCALAR_KERNEL, HALF_KERNEL, VECTOR_KERNEL])
def test_wgsl_guards_every_precise_operation(tmp_path, source):
    wgsl = translate(tmp_path, source, "wgsl")
    guard = re.compile(r"fn cgl_precise_\w+\(.*?\n\}\n", re.DOTALL)
    assert guard.search(wgsl)
    for function in guard.findall(wgsl):
        # The result's bits pass an integer operation that leaves them as they are.
        assert "((odd * odd) & " in function
        assert len(re.findall(r"left(?:\))? [-+*/] ", function)) == 1
    rest = guard.sub("", wgsl)
    # The index of an element is the only other sum, and it counts.
    assert not re.findall(r"[^/\n] [-+*/] (?![12]\)?\])", rest), rest
    if lowering.can_lower("wgsl"):
        assert execution.as_spirv("wgsl", wgsl)


def test_a_precise_local_guards_its_function_in_wgsl(tmp_path):
    wgsl = translate(tmp_path, PRECISE_LOCAL_SHADER, "wgsl")
    assert re.search(
        r"var x: f32 = cgl_precise_add_\w+\(cgl_precise_mul_\w+\(y, y\), 1.0\);", wgsl
    )
    assert "return ((a * b) + 1.0);" in wgsl


@pytest.mark.parametrize(
    "statement",
    [
        "var m: mat2 = mat2(1.0f); o[i] = (m * m)[0].x;",
        "o[i] = a[i] % 2.0f;",
        "o[i] = a[i]; o[i]++;",
    ],
)
def test_wgsl_refuses_a_precise_operation_it_cannot_guard(tmp_path, statement):
    source = SCALAR_KERNEL.replace("o[i] = a[i] * a[i] - acc;", statement)
    with pytest.raises(PreciseEvaluationUnsupportedError) as caught:
        translate(tmp_path, source, "wgsl")
    assert caught.value.missing_capabilities == ("wgsl.precise-evaluation",)
    assert "WGSL section 15.7.5" in str(caught.value)


@pytest.mark.parametrize(
    ("backend", "function"),
    [("rust", "__cgl_precise_mul_f32"), ("wgsl", "cgl_precise_mul_f32_")],
)
def test_a_precise_assignment_evaluates_its_subscript_once(tmp_path, backend, function):
    source = SCALAR_KERNEL.replace("o[i] = a[i] * a[i] - acc;", "a[i++] *= 2.0f;")
    code = translate(tmp_path, source, backend)
    assert code.count("i += 1;") == 1
    assert re.search(rf"a\[(index_0.*)\] = {function}\(a\[\1\], 2.0\);", code)


def test_nvcc_emits_no_multiply_add_for_a_precise_function(tmp_path):
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        pytest.skip("nvcc is not installed")
    for source, fused in (
        (SCALAR_KERNEL, False),
        (SCALAR_KERNEL.replace("@precise\n", ""), True),
    ):
        cuda_path = tmp_path / "k.cu"
        cuda_path.write_text(translate(tmp_path, source, "cuda"))
        ptx_path = tmp_path / "k.ptx"
        subprocess.run(
            [nvcc, "-arch=sm_80", "-O3", "-ptx", str(cuda_path), "-o", str(ptx_path)],
            check=True,
            capture_output=True,
        )
        ptx = ptx_path.read_text()
        assert ("fma.rn.f32" in ptx) is fused
        if not fused:
            assert "mul.rn.f32" in ptx
