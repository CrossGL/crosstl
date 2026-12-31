"""Imported scalar type names cannot capture source functions and vice versa."""

import pytest

import crosstl


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize(
    "declaration,call,forwarded",
    [
        ("__device__ int f64(int x)", "f64(5)", "f64__(5)"),
        ("__device__ int f64(int x)", "::f64(5)", "f64__(5)"),
        (
            "template<class T> __device__ int f64(T x)",
            "f64<int>(5)",
            "f64__<i32>(5)",
        ),
    ],
)
def test_numeric_casts_and_user_functions(
    tmp_path, suffix, declaration, call, forwarded
):
    path = tmp_path / f"names.{suffix}"
    path.write_text(f"""
        __device__ int f64_(int i) {{ return i + 2; }}
        {declaration} {{ return x + 1; }}
        __device__ int u64(int i) {{ return i - 1; }}
        extern "C" __global__ void k(const double *a, double *out) {{
            out[0] = (double)(float)a[0];
            out[1] = {call} + f64_(6) + u64(7);
            out[2] = __dadd_rn(a[0], __dmul_rn(a[1], a[2]));
        }}
        """)
    code = crosstl.translate(str(path), "cgl", format_output=False)
    assert "i32 f64__(" in code and "i32 f64_(" in code
    assert f"(({forwarded} + f64_(6)) + u64_(7))" in code
    assert "out[0] = f64(f32(a[0]));" in code
    shader = crosstl.translate(str(path), "metal", format_output=False)
    assert "out[0] = cgl_double_from_float(cgl_double_to_float(a[0]));" in shader
    assert "out[2] = cgl_double_add(a[0], cgl_double_mul(a[1], a[2]));" in shader


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_keep_selected_kernel_spelling(tmp_path, suffix):
    path = tmp_path / f"kernel.{suffix}"
    path.write_text('extern "C" __global__ void f64(int* out) { out[0] = 1; }')
    code = crosstl.translate(str(path), "metal", entry_point="f64", format_output=False)
    assert "void f64(" in code or "void kernel_f64(" in code
