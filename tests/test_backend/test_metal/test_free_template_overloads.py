"""Calls of free function templates that share a name and all deduce their arguments.

MLX and ggml overload helpers on the address space of a pointer and on the type of a function given as a template
argument. Deduction alone accepts every overload, so the calls used to stay unresolved and the program was refused.
"""

import shutil
import textwrap

import pytest

import crosstl
from crosstl.project.pipeline import (
    MetalSourceMaterializationError,
    materialize_metal_source_for_target,
)
from tests.test_translator.test_slang_value_resizes import run_compute, run_tool


def _kernel(helpers, body, parameters=""):
    return textwrap.dedent("""
        #include <metal_stdlib>
        using namespace metal;
        {helpers}
        kernel void k(device float *out [[buffer(0)]],
                      device const float *data [[buffer(1)]],
                      constant const float *fixed [[buffer(2)]],
                      constant int &n [[buffer(3)]],{parameters}
                      uint i [[thread_position_in_grid]]) {{
          {body}
        }}
        """).format(helpers=helpers, body=body, parameters=parameters)


def _translate(tmp_path, source, target):
    path = tmp_path / "k.metal"
    path.write_text(source)
    return crosstl.translate(str(path), target)


def _run(tmp_path, source):
    if shutil.which("glslang") is None:
        pytest.skip("glslang is not installed")
    glsl = tmp_path / "k.comp"
    glsl.write_text(_translate(tmp_path, source, "opengl"))
    binary = tmp_path / "k.spv"
    run_tool(
        ["glslang", "--target-env", "vulkan1.2", "-e", "main", str(glsl), "-o", binary]
    )
    buffers = [
        ("f", [0.0] * 4),
        ("f", [1.0, 2.0, 3.0, 4.0]),
        ("f", [10.0, 20.0, 30.0, 40.0]),
        ("i", [2, 0, 0, 0]),
    ]
    return run_compute(tmp_path, binary, buffers)[0]


ADDRESS_SPACES = """
template <typename T> T pick(uint i, device const T *v, int n) { return v[i] * n; }
template <typename T> T pick(uint i, constant const T *v, int n) { return v[i] + n; }
"""


def test_the_address_space_of_a_pointer_selects_the_overload(tmp_path):
    source = _kernel(ADDRESS_SPACES, "out[i] = pick(i, data, n) + pick(i, fixed, n);")

    hlsl = _translate(tmp_path, source, "directx")

    assert hlsl.count("* n)") == 1 and hlsl.count("+ n)") == 1
    assert _run(tmp_path, source) == [14.0, 26.0, 38.0, 50.0]


@pytest.mark.parametrize(
    "helpers,call,expected",
    [
        (
            "template <typename T> T f(T a, uint b) { return a + b; }\n"
            "template <typename T> T f(T a, uint3 b) { return a - b.y; }",
            "f(data[i], i)",
            [1.0, 3.0, 5.0, 7.0],
        ),
        (
            "template <typename T> T f(thread T &a) { return a * 2; }\n"
            "template <typename T> T f(device T &a) { return a * 3; }",
            "f(out[i]) + f(local)",
            [2.0, 4.0, 6.0, 8.0],
        ),
        (
            "template <typename T> T f(device T *a) { return a[0] * 2; }\n"
            "template <typename T> T f(device const T *a) { return a[0] * 3; }",
            "f(out + i) + f(data + i)",
            [3.0, 6.0, 9.0, 12.0],
        ),
    ],
    ids=["exact-type", "reference-space", "pointee-const"],
)
def test_the_better_conversion_selects_the_overload(tmp_path, helpers, call, expected):
    source = _kernel(helpers, f"float local = data[i]; out[i] = {call};")

    assert _run(tmp_path, source) == expected


FUNCTION_TYPES = """
void add(device const float *a, device float *b, int n, uint i) { b[i] = a[i] + n; }
void negate_all(device const float *a, device float *b) { b[0] = -a[0]; }
template <typename T>
void scale(device const float *a, device float *b, int n, uint i) { b[i] = T(a[i]) * n; }

typedef void (indexed_t)(device const float *a, device float *b, int n, uint i);
typedef void (first_t)(device const float *, device float *);

template <indexed_t impl>
void run(device const float *a, device float *b, int n, uint i) { impl(a, b, n, i); }
template <first_t impl>
void run(device const float *a, device float *b, int n, uint i) { impl(a + i, b + i); }
"""


@pytest.mark.parametrize(
    "argument,expected",
    [
        ("add", [3.0, 4.0, 5.0, 6.0]),
        ("scale<float>", [2.0, 4.0, 6.0, 8.0]),
        ("negate_all", [-1.0, -2.0, -3.0, -4.0]),
    ],
)
def test_the_type_of_a_function_argument_selects_the_overload(
    tmp_path, argument, expected
):
    source = _kernel(FUNCTION_TYPES, f"run<{argument}>(data, out, n, i);")

    assert _run(tmp_path, source) == expected


def test_a_parameter_left_out_of_a_function_argument_is_deduced(tmp_path):
    # ``scaled<float>`` leaves out ``A``, which the type of ``impl`` gives, as llama.cpp's ``mul_mv.metal`` does.
    helpers = """
    struct Args { int n; };
    template <typename T, typename A>
    void scaled(A args, device const float *a, device T *b, uint i) { b[i] = T(a[i]) * args.n; }
    template <typename T, typename A>
    void moved(A args, device const float *a, device T *b, float by, uint i) { b[i] = T(a[i]) + by; }

    typedef void (scaled_t)(Args args, device const float *a, device float *b, uint i);
    typedef void (moved_t)(Args args, device const float *a, device float *b, float by, uint i);

    template <scaled_t impl>
    void run(Args args, device const float *a, device float *b, uint i) { impl(args, a, b, i); }
    template <moved_t impl>
    void run(Args args, device const float *a, device float *b, uint i) { impl(args, a, b, 10.0f, i); }
    """
    call = "Args args = {{n}}; run<{}<float>>(args, data, out, i);"

    for argument, expected in (
        ("scaled", [2.0, 4.0, 6.0, 8.0]),
        ("moved", [11.0, 12.0, 13.0, 14.0]),
    ):
        assert _run(tmp_path, _kernel(helpers, call.format(argument))) == expected


def test_a_called_function_is_a_template_argument_too(tmp_path):
    # The call gives ``add`` a binding in its own scope, which is no missing constant.
    source = _kernel(FUNCTION_TYPES, "add(data, out, 1, i); run<add>(data, out, n, i);")

    assert _run(tmp_path, source) == [3.0, 4.0, 5.0, 6.0]


def test_any_pointer_converts_to_a_void_pointer(tmp_path):
    source = _kernel(
        "template <typename T> void f(device const void *a, device T *b, T c) { *b = c; }",
        "f(data, out + i, data[i]);",
    )

    path = tmp_path / "k.metal"
    path.write_text(source)
    materialized = materialize_metal_source_for_target(
        source=source, file_path=str(path), target="directx"
    )
    assert "f_float(data, out + i, data[i])" in materialized.text


def test_overloads_that_convert_different_arguments_stay_refused(tmp_path):
    source = _kernel(
        "template <typename T> T f(T a, int b, uint c) { return a; }\n"
        "template <typename T> T f(T a, uint b, int c) { return -a; }",
        "out[i] = f(data[i], i, i);",
    )

    with pytest.raises(MetalSourceMaterializationError, match="f missing T"):
        _translate(tmp_path, source, "directx")


def test_value_template_parameters_skip_function_type_searches(monkeypatch):
    from crosstl.backend.Metal import free_template_overloads as overloads
    from crosstl.backend.Metal.preprocessor import MetalPreprocessor

    preprocessor = MetalPreprocessor()
    source = "typedef void (integer)(float value); using boolean = int (*)(int);"
    searched = []
    search = overloads.re.search

    def record(pattern, text, *args, **kwargs):
        if text is source:
            searched.append(pattern)
        return search(pattern, text, *args, **kwargs)

    monkeypatch.setattr(overloads.re, "search", record)
    for name in ("int", "bool", "short", "long", "char", "float", "double"):
        assert overloads._function_type_parameters(preprocessor, name, source) is None
    assert not searched
    for name in ("integer", "boolean"):
        assert overloads._function_type_parameters(preprocessor, name, source)
