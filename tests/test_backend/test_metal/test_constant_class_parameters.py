"""Parameters whose type is a constant, `Int<4> stride`, are read as the value that the type names."""

import re

import pytest

import crosstl

PRELUDE = """#include <metal_stdlib>
using namespace metal;
template <{head} T, T v> struct {name} {{
  static constexpr constant T value = v;
  using value_type = T;
  METAL_FUNC constexpr operator value_type() const {suffix} {{ return value; }}
}};
template <int v> using Int = {name}<int, v>;
"""
LOAD = """
template <typename T> struct Frag {
  template <typename S, typename X, typename Y>
  METAL_FUNC static constexpr void load(thread T& d, S src, X step_x, Y step_y) {
    src += 2 * step_x + 3 * step_y;
    for (short i = 0; i < 2; i++) { src += step_y; d += src[0]; }
    src -= (step_y);
    d += src[step_x] + T(step_y);
  }
};
kernel void k(const device float* a [[buffer(0)]], device float* o [[buffer(1)]], constant int& n [[buffer(2)]]) {
  float d = 0;
  Frag<float>::load(d, a, n, Int<1>{});
  Frag<float>::load(d, a, Int<4>{}, Int<-3>{});
  o[0] = d;
}
"""


def translate(tmp_path, source, backend="metal"):
    path = tmp_path / "program.metal"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize(
    "head, name, suffix",
    [
        ("typename", "integral_constant", "thread noexcept"),
        ("class", "fixed_number", ""),
    ],
)
def test_offsets_subscripts_and_casts_read_the_value(tmp_path, head, name, suffix):
    prelude = PRELUDE.format(head=head, name=name, suffix=suffix)
    code = translate(tmp_path, prelude + LOAD)
    # The sum of two products of integers may name its type.
    offsets = re.sub(r"\bint\(([^()]*)\)", r"\1", code)
    assert "src += 2 * step_x + 3 * 1;" in offsets
    assert "src += 2 * 4 + 3 * -3;" in offsets
    assert "src += -3;" in code
    assert "src[4]" in code
    assert "float(-3)" in code
    # The structures of 4 and -3 have their own names.
    assert "integral_constant_int_negative_3 step_y" in code.replace(
        "fixed_number", "integral_constant"
    )


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl", "slang"])
def test_other_targets_compute_with_the_value(tmp_path, target):
    prelude = PRELUDE.format(head="typename", name="integral_constant", suffix="")
    assert translate(tmp_path, prelude + LOAD, target)


def test_a_local_that_hides_the_parameter_keeps_its_own_value(tmp_path):
    prelude = PRELUDE.format(head="typename", name="integral_constant", suffix="")
    code = translate(
        tmp_path,
        prelude + """
int twice(Int<4> step, int n) { { int step = n; n = 2 * step; } return n; }
kernel void k(device int* o [[buffer(0)]]) { o[0] = twice(Int<4>{}, o[1]); }
""",
    )
    assert "n = 2 * step;" in code


def nested_constant():
    prelude = PRELUDE.format(
        head="typename", name="integral_constant", suffix="thread noexcept"
    )
    return prelude.replace(
        "template <typename", "namespace lib { namespace tile {\ntemplate <typename"
    )


MEMBER = """
template <typename T> struct Output {
    template <typename Step>
    METAL_FUNC static void write(device T* dst, Step step) {
        dst[step * 2] = T(7);
    }
    METAL_FUNC void run(device T* dst) const thread {
        Output<T>::write(dst, Int<3>{});
    }
};
} }
"""
KERNEL = """
kernel void go(device float* dst [[buffer(0)]]) {
    lib::tile::Output<float> x;
    x.run(dst);
}
"""


@pytest.mark.parametrize(
    "other",
    [
        "",
        "template <int I> using Int = float;",
        "namespace other { template <int I> using Int = uint; }",
    ],
)
def test_member_helper_retains_the_class_namespace(tmp_path, other):
    source = nested_constant().replace("namespace lib", other + "\nnamespace lib")
    code = translate(tmp_path, source + MEMBER + KERNEL)
    assert "integral_constant_int_3 step" in code
    assert "dst[3 * 2] = float(7);" in code
    assert "Int<" not in code


def test_nested_constant_does_not_replace_a_runtime_float(tmp_path):
    source = nested_constant().replace(
        "namespace lib", "template <int I> using Int = float;\nnamespace lib"
    )
    source += MEMBER + "float plain(Int<3> arg) { return arg + 1.0f; }\n"
    source += KERNEL.replace("x.run(dst);", "x.run(dst); dst[7] = plain(dst[0]);")
    code = translate(tmp_path, source)
    assert "float plain(float arg)" in code
    assert "return arg + 1.0;" in code
    assert "dst[3 * 2]" in code


def test_qualified_names_imports_and_shadowing_in_parameter_lookup():
    from crosstl.backend.Metal.preprocessor import MetalPreprocessor

    source = nested_constant() + """} }
namespace other {
    template <typename T, T v> struct integral_constant { T field; };
    template <int v> using Int = integral_constant<int, v>;
    int plain(Int<4> s) { return s + 1; }
}
int qualified(lib::tile::Int<5> s) { return s + 2; }
int direct(::lib::tile::Int<6> s) { return s + 3; }
using namespace lib::tile;
int imported(Int<7> s) { return s + 4; }
"""
    code = MetalPreprocessor().preprocess(source)
    assert "return s + 1;" in code
    assert "return 5 + 2;" in code
    assert "return 6 + 3;" in code
    assert "return 7 + 4;" in code


def test_member_namespace_does_not_survive_reusing_a_preprocessor():
    from crosstl.backend.Metal.preprocessor import MetalPreprocessor

    preprocessor = MetalPreprocessor()
    preprocessor.preprocess(nested_constant() + MEMBER + KERNEL)
    assert (
        preprocessor.lowered_member_namespaces["Output_float__write__Int_3"]
        == "lib::tile"
    )
    preprocessor.preprocess("float plain(float x) { return x; }")
    assert not preprocessor.lowered_member_namespaces


def test_direct_class_argument_keeps_its_conversion(tmp_path):
    # The preprocessor materializes a direct class instantiation and the
    # generator calls its conversion operator at the arithmetic use.
    code = translate(
        tmp_path,
        nested_constant() + """} }
int direct(::lib::tile::integral_constant<int, 6> s) { return s + 3; }
kernel void go(device int* dst [[buffer(0)]]) {
    dst[0] = direct(::lib::tile::integral_constant<int, 6>{});
}
""",
    )
    assert "return 6;" in code
    assert "return integral_constant_int_6__operator_value_type(s) + 3;" in code


@pytest.mark.parametrize(
    "declaration",
    ["using lib::tile::Int;", "using ::lib::tile::Int;", "using namespace lib::tile;"],
)
def test_imported_constant_keeps_its_conversion(tmp_path, declaration):
    source = nested_constant() + "} }\n" + declaration + """
int read(Int<6> x) { return x + 3; }
kernel void go(device int* dst [[buffer(0)]]) { dst[0] = read(Int<6>{}); }
"""
    assert "return 6 + 3;" in translate(tmp_path, source)


def test_inner_using_declaration_does_not_change_a_global_alias():
    from crosstl.backend.Metal.preprocessor import MetalPreprocessor

    source = nested_constant() + """} }
template <int I> using Int = float;
namespace local { using lib::tile::Int; }
namespace local { int read(Int<7> x) { return x + 5; } }
float other(Int<7> x) { return x + 3.0f; }
"""
    code = MetalPreprocessor().preprocess(source)
    assert "return 7 + 5;" in code
    assert "return x + 3.0f;" in code
