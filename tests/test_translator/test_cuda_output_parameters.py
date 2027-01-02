"""CUDA and HIP output declare CrossGL ``out`` and ``inout`` parameters as C++ references (issue #3159).

Both emitters wrote ``void setx(inout float x)`` as ``void setx(float x)``, so the callee's writes never reached the
caller. They now write ``float& x``, and ``float (&v)[2]`` for an array. A reference binds the caller's object where
CrossGL copies in and out, so a call that passes one variable to an ``out``/``inout`` parameter and to another
parameter that reaches the caller copies the arguments into locals and back, as does a call that passes a matrix
column, a swizzle or a value of another type.
"""

import pytest

import crosstl
from crosstl.translator.codegen.c_reference_parameters import reference_declarator
from crosstl.translator.codegen.cuda_refusals import CudaLoweringRefused
from crosstl.translator.codegen.hip_refusals import HipLoweringRefused
from tools.coverage import validators

from .test_cuda_hip_matrix_helpers import run_on_host

DIRECTIONS = """
shader main {
    struct Pair { float a; float b; }
    buffer float* results;
    void setx(inout float x) { x = x + 5.0; }
    void sety(out float y) { y = 5.0; }
    void setv(inout vec2 v) { v.y = 3.0; }
    void setp(out Pair p) { p.a = 1.0; p.b = 2.0; }
    void sets(inout float v[2]) { v[0] = 5.0; }
    float keep(float x) { x = 9.0; return x; }
    compute {
    @ numthreads(1, 1, 1)
    void main() {
        float a = 1.0;
        float b;
        vec2 w = vec2(0.0);
        Pair p;
        float c[2];
        c[0] = 1.0;
        c[1] = 2.0;
        setx(a);
        sety(b);
        setv(w);
        setp(p);
        sets(c);
        results[0] = a + b + w.y + p.b + c[0] + keep(a);
    }
    }
}
"""

REFUSED = {"cuda": CudaLoweringRefused, "hip": HipLoweringRefused}


def _translate(tmp_path, source, backend):
    path = tmp_path / "params.cgl"
    path.write_text(source)
    return " ".join(
        crosstl.translate(str(path), backend=backend, format_output=False).split()
    )


@pytest.mark.parametrize(
    ("declarator", "name", "expected"),
    [
        ("float x", "x", "float& x"),
        ("float v[2]", "v", "float (&v)[2]"),
        ("int g[2][3]", "g", "int (&g)[2][3]"),
        ("const Pair p", "p", "const Pair& p"),
        ("float& x", "x", "float& x"),
        ("float x", "y", "float x"),
    ],
)
def test_reference_declarator(declarator, name, expected):
    assert reference_declarator(declarator, name) == expected


def _validates(backend, code):
    if not validators.missing(backend):
        verdict = validators.validate(backend, code, "compute")
        assert verdict.accepted, verdict.log + code


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_out_and_inout_parameters_are_references(tmp_path, backend):
    code = _translate(tmp_path, DIRECTIONS, backend)
    assert "void setx(float& x)" in code
    assert "void sety(float& y)" in code
    assert "void setv(float2& v)" in code
    assert "void setp(Pair& p)" in code
    assert "void sets(float (&v)[2])" in code
    # A value parameter stays a copy.
    assert "float keep(float x)" in code
    assert "setx(a);" in code


@pytest.mark.parametrize("backend", ["cuda", "hip"])
@pytest.mark.parametrize(
    ("signature", "call", "copied"),
    [
        (
            "void two(inout float x, inout float y)",
            "two(a, a);",
            "float cgl_out_0 = a; float cgl_out_1 = a; two(cgl_out_0, cgl_out_1); a = cgl_out_0; a = cgl_out_1;",
        ),
        (
            "void two(inout float x, out float y)",
            "two(v.x, v.y);",
            "float cgl_out_0 = v.x; float cgl_out_1; two(cgl_out_0, cgl_out_1); v.x = cgl_out_0; v.y = cgl_out_1;",
        ),
        (
            "void two(inout float x, float y[2])",
            "two(c[0], c);",
            "float cgl_out_0 = c[0]; two(cgl_out_0, c); c[0] = cgl_out_0;",
        ),
    ],
)
def test_overlapping_output_arguments_are_copied(
    tmp_path, backend, signature, call, copied
):
    source = f"""
    shader main {{
        buffer float* results;
        {signature} {{ x = x + 1.0; }}
        compute {{
        @ numthreads(1, 1, 1)
        void main() {{
            float a = 1.0;
            vec2 v = vec2(1.0);
            float c[2];
            c[0] = 1.0;
            c[1] = 2.0;
            {call}
            results[0] = a + v.x + c[0];
        }}
        }}
    }}
    """
    code = _translate(tmp_path, source, backend)
    assert f"[&]() {{ {copied} }}();" in code
    _validates(backend, code)


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_an_output_and_a_value_copy_of_one_variable_translate(tmp_path, backend):
    source = """
    shader main {
        buffer float* results;
        void mix2(inout float x, float y) { x = x + y; }
        compute {
        @ numthreads(1, 1, 1)
        void main() { float a = 1.0; mix2(a, a); results[0] = a; }
        }
    }
    """
    code = _translate(tmp_path, source, backend)
    assert "void mix2(float& x, float y)" in code
    assert "mix2(a, a);" in code


GENERIC_CALLS = """
shader main {{
    buffer float* results;
    void bump<T>(inout T value, T step) {{ value = value + step; }}
    void both<T>(inout T x, inout T y) {{ x = x + y; }}
    void inc<T>(inout T value) {{ value = value + T(1.0); }}
    void inc<T>(inout T value, T step) {{ value = value + step; }}
    void twice<T>(inout T x) {{ both<T>(x, x); }}
    compute {{
    @ numthreads(1, 1, 1)
    void main() {{
        vec4 v = vec4(1.0);
        vec2 w = vec2(1.0);
        float a = 1.0;
        {call}
        results[0] = v.x + w.x + a;
    }}
    }}
}}
"""


@pytest.mark.parametrize("backend", ["cuda", "hip"])
@pytest.mark.parametrize(
    ("call", "copied"),
    [
        ("bump<vec2>(v.xy, vec2(1.0));", "bump_vec2(cgl_out_0, "),
        ("both<float>(a, a);", "both_float(cgl_out_0, cgl_out_1);"),
        # Deduced type arguments, an overload, and a call in a specialized body.
        ("bump(v.xy, vec2(1.0));", "bump_vec2(cgl_out_0, "),
        ("both(a, a);", "both_float(cgl_out_0, cgl_out_1);"),
        ("inc<vec2>(v.zw, w);", "inc_vec2(cgl_out_0, w);"),
        ("twice<float>(a);", "both_float(cgl_out_0, cgl_out_1); x = cgl_out_0;"),
    ],
)
def test_generic_callees_get_copies_of_unbindable_arguments(
    tmp_path, backend, call, copied
):
    code = _translate(tmp_path, GENERIC_CALLS.format(call=call), backend)
    assert copied in code
    _validates(backend, code)


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_generic_callees_with_bindable_arguments_translate(tmp_path, backend):
    code = _translate(
        tmp_path,
        GENERIC_CALLS.format(call="bump<vec2>(w, vec2(1.0)); bump<float>(v.x, a);"),
        backend,
    )
    assert "bump_vec2(w, " in code
    assert "bump_float(v.x, a);" in code


@pytest.mark.parametrize("backend", ["cuda", "hip"])
@pytest.mark.parametrize(
    ("signature", "call", "copied"),
    [
        (
            "void count(out int k)",
            "count(f);",
            "int cgl_out_0; count(cgl_out_0); f = float(cgl_out_0);",
        ),
        (
            "void count(inout float k)",
            "count(n);",
            "float cgl_out_0 = float(n); count(cgl_out_0); n = int(cgl_out_0);",
        ),
    ],
)
def test_output_arguments_of_another_type_are_converted(
    tmp_path, backend, signature, call, copied
):
    # Issue #3197: a C++ reference binds only an object of its own type.
    source = f"""
    shader main {{
        buffer float* results;
        {signature} {{ k = k + 3; }}
        compute {{
        @ numthreads(1, 1, 1)
        void main() {{
            float f = 0.0;
            int n = 1;
            {call}
            results[0] = f + float(n);
        }}
        }}
    }}
    """
    code = _translate(tmp_path, source, backend)
    assert copied in code
    _validates(backend, code)


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_output_argument_types_of_overloads_and_generics_are_not_compared(
    tmp_path, backend
):
    # The function index keeps one overload per name, and a generic ``T`` is
    # deduced from the call, so neither is compared with the argument's type.
    source = """
    shader main {
        buffer float* results;
        void inc(inout float value) { value = value + 1.0; }
        void inc(inout int value) { value = value + 1; }
        void bump<T>(inout T value) { value = value + T(1.0); }
        compute {
        @ numthreads(1, 1, 1)
        void main() {
            float f = 1.0;
            int n = 1;
            inc(f);
            inc(n);
            bump(f);
            results[0] = f + float(n);
        }
        }
    }
    """
    _translate(tmp_path, source, backend)


PATHS = """#version 460
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer A { float x[]; };
layout(std430, binding = 1) buffer B { float o[]; };
void add(inout vec2 v, float s) { v += s; }
float take(inout vec2 v, out float w) { v *= 2.0; w = v.x; return v.y; }
int next(inout int i) { return i++; }
void main() {
  mat2 m = mat2(x[0], x[1], x[2], x[3]);
  add(m[1], 3.0);
  int i = 0;
  float w;
  float r = take(m[next(i)], w);
  vec4 v = vec4(1.0, 2.0, 3.0, 4.0);
  add(v.zx, 0.5);
  while (take(v.yw, w) < 40.0) { r += 1.0; }
  o[0] = m[0].x + m[1].y + r + w + v.x;
}
"""


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_columns_and_swizzles_are_copied_where_the_call_stands(tmp_path, backend):
    path = tmp_path / "paths.comp"
    path.write_text(PATHS, encoding="utf-8")
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    assert "add(cgl_out_0, 3.0f); m[1] = " in code
    # The index is evaluated once, for the read and the write.
    assert code.count("next(i)") == 1
    assert "const auto cgl_index_0 = next(i);" in code
    assert "auto cgl_value = take(cgl_out_1, w); m[cgl_index_0] = " in code
    assert "while (([&]() {" in code
    _validates(backend, code)


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_metal_references_to_one_variable_stay_references(tmp_path, backend):
    path = tmp_path / "alias.metal"
    path.write_text(
        """#include <metal_stdlib>
using namespace metal;
void two(thread float& a, thread float& b) { a += 1.0f; b += a; }
kernel void probe(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  float q = o[i];
  two(q, q);
  o[i] = q;
}
""",
        encoding="utf-8",
    )
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    assert "two(q, q);" in code
    _validates(backend, code)


@pytest.mark.parametrize(("suffix", "backend"), [(".cu", "cuda"), (".hip", "hip")])
@pytest.mark.parametrize(
    ("setup", "call"),
    [
        ("auto* p = i++ ? &a[1] : &a[0];", "p->next()"),
        ("auto p = true ? a : nullptr;", "p[i++].next()"),
    ],
)
def test_a_method_updates_the_inferred_pointee_once(
    tmp_path, suffix, backend, setup, call
):
    source = tmp_path / ("counter" + suffix)
    source.write_text(
        """
        struct Counter {
            int n;
            __device__ int next() { return ++n; }
            __device__ int next() const { return n + 4; }
        };
        extern "C" __global__ void count(int* result) {
            Counter a[2] = {{1}, {3}};
            int i = 0;
            SETUP
            int value = CALL;
            result[0] = 1000 * i + 100 * value + 10 * a[0].n + a[1].n;
        }
        """.replace("SETUP", setup).replace("CALL", call),
        encoding="utf-8",
    )
    code = crosstl.translate(str(source), backend=backend, format_output=False)
    assert " = auto(" not in code
    _validates(backend, code)
    host = """
        float* o;
        void compute_main() {
            int result[1] = {};
            count(result);
            o[0] = result[0];
        }
    """
    assert run_on_host(tmp_path, code + host, {"o": [-1]})["o"] == [1223]
