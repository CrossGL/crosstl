"""Functions of a Metal program whose names mean something else too: another namespace's function, or a CrossGL type."""

import pytest

import crosstl
from crosstl.backend.Metal.function_homonyms import distinct_function_homonyms
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

HEAD = "#include <metal_stdlib>\nusing namespace metal;\n"
SCALE = "float scale(float x) { return x * 2; }\n"
LIBRARY = "namespace lib { template <typename T> T scale(T x) { return x * 3; } }\n"


def _values(tmp_path, target, functions, statements, count):
    source = (
        f"{HEAD}{functions}"
        "kernel void run(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
        f"{statements}\n}}\n"
    )
    return list(kernel_values(tmp_path, source, target, [("f", [1.0] * count)], 1)[0])


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_call_means_the_function_of_its_own_namespace(target, tmp_path):
    functions = SCALE + """namespace lib {
template <typename T> T scale(T x) { return x * 3; }
template <typename T, int N> vec<T, N> scale(vec<T, N> x) { return x * 4; }
template <typename T> T scale(device T* x) { return *x * 5; }
int scale(int x) { return 9; }
float inside(float x) { return scale(x); }
}
"""
    statements = """float a = o[0];
    o[1] = lib::scale(a);
    o[2] = lib::scale(float2(1)).x;
    o[3] = lib::scale(int(i));
    o[4] = lib::scale(1u);
    o[5] = lib::scale(o + 5);
    o[6] = lib::inside(1);
    o[7] = ::scale(1.0f);
    o[0] = scale(a);"""
    assert _values(tmp_path, target, functions, statements, 8) == [
        *(2, 3, 4, 9, 3, 5, 3, 2),
    ]


# Constructors that a shader brought from GLSL keeps as functions of its own.
PORTED = """float3 vec3(float x) { return float3(x) * 10; }
float3 vec3(float x, float y, float z) { return float3(x, y, z); }
float2x2 mat2(float a, float b, float c, float d) { return float2x2(d, c, b, a); }
template <typename T> float ivec2(T x) { return x + 7; }
float float16(float x) { return x + 100; }
float Texture2D(float x) { return x + 200; }
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_function_named_like_a_type_is_called(target, tmp_path):
    statements = """o[0] = vec3(2).y;
    o[1] = vec3(1, 2, 3).z;
    o[2] = mat2(1, 2, 3, 4)[0][0];
    o[3] = ivec2(1.5f);
    o[4] = float16(1);
    o[5] = Texture2D(1);"""
    assert _values(tmp_path, target, PORTED, statements, 6) == [
        *(20, 3, 4, 8.5, 101, 201),
    ]


def test_a_function_named_like_a_type_keeps_its_name_in_metal(tmp_path):
    path = tmp_path / "ported.metal"
    path.write_text(
        HEAD
        + "float vec3(float x) { return x; }\nfloat vec3_(float x) { return x * 2; }\n"
        "kernel void run(device float* o [[buffer(0)]]) { o[0] = vec3(o[1]) + vec3_(o[2]); }\n"
    )
    crossgl = crosstl.translate(str(path), backend="crossgl", format_output=False)
    assert "vec3__(" in crossgl and "vec3_(" in crossgl and " vec3(" not in crossgl


def test_only_the_functions_of_a_named_namespace_are_renamed():
    code = SCALE + LIBRARY + "void f() { scale(1); lib::scale(2); ::scale(3); }\n"
    assert distinct_function_homonyms(code) == (
        SCALE
        + LIBRARY.replace("scale(T", "lib_scale(T")
        + "void f() { scale(1); lib::lib_scale(2); ::scale(3); }\n"
    )


def test_a_using_directive_brings_the_functions_of_a_namespace():
    code = (
        "namespace a { template <typename T> T one(T x) { return x; } }\n"
        "namespace b { template <typename T> T one(T x) { return x; } }\n"
        "void f() { using namespace a; one(1); }\n"
        "void g() { using namespace b; one(1); }\n"
    )
    renamed = distinct_function_homonyms(code)
    assert "using namespace a; a_one(1)" in renamed
    assert "using namespace b; b_one(1)" in renamed


@pytest.mark.parametrize(
    "code",
    [
        # One namespace only.
        LIBRARY + "void f() { lib::scale(1); }\n",
        # No template: such functions are told apart later.
        SCALE + "namespace lib { float scale(float x) { return x; } }\n",
        # The host knows an entry point by its name.
        LIBRARY + "kernel void scale(device float* o [[buffer(0)]]) { o[0] = 1; }\n",
        # The type of an argument can choose the namespace.
        SCALE
        + "namespace lib { struct Mass { float w; }; template <typename T> T scale(T x) { return x; } }\n"
        + "float f(lib::Mass m) { return scale(m).w; }\n",
        # Named as a value.
        SCALE + LIBRARY + "void f() { apply(scale, 1); apply(lib::scale<int>, 2); }\n",
        # A member of a structure.
        "struct S { template <typename T> T scale(T x) { return x; } };\n" + SCALE,
    ],
)
def test_names_that_the_text_does_not_tell_apart_stay(code):
    assert distinct_function_homonyms(code) == code
