"""A Metal capture can change the helper's parameter type without changing decltype in its body."""

import pytest

from crosstl.backend.Metal.local_lambdas import lift_local_lambdas
from crosstl.backend.Metal.preprocessor import MetalPreprocessor
from tests.kernel_value_helpers import kernel_values

_UPDATE = """template <typename T> struct Tile { using elem_type = T; T el; };
template <typename T> uint width(uint x) { return x + sizeof(T); }
kernel void visit(device uint* out [[buffer(0)]]) {
    Tile<float> tile;
    auto update = [&](uint x) __attribute__((always_inline)) {
        tile.el = 2.0f;
        out[0] = width<typename decltype(tile)::elem_type>(x);
    };
    update(3u);
    out[1] = uint(tile.el);
}
"""


@pytest.mark.parametrize(
    "attribute",
    ["", "__attribute__((always_inline))", "__attribute__ (( always_inline ))"],
)
def test_decltype_uses_the_captured_value_type_before_lifting(attribute):
    source = _UPDATE.replace("__attribute__((always_inline))", attribute)
    lowered = lift_local_lambdas(MetalPreprocessor(), source)
    assert "thread Tile<float>& tile" in lowered
    assert "width<typename Tile<float>::elem_type>(x)" in lowered
    assert "update_lambda(3u, tile, out)" in lowered
    assert "decltype(tile)" not in lowered


@pytest.mark.parametrize(
    "target", ["vulkan", "opengl", "directx", "slang", "wgsl", "rust"]
)
def test_both_the_specialization_and_the_record_update_reach_the_caller(
    tmp_path, target
):
    (values,) = kernel_values(tmp_path, _UPDATE, target, [("I", [99, 99, 12, 97])], 1)
    assert values == [7, 2, 12, 97]


def _lift(body, before="float v = 1.0f;", parameters="uint n", capture="&"):
    source = f"""
    void run() {{
        {before}
        auto check = [{capture}]({parameters}) {{ {body} }};
        check(1u);
    }}
    """
    return lift_local_lambdas(MetalPreprocessor(), source)


def test_a_name_used_only_in_decltype_needs_no_storage_parameter():
    lowered = _lift("use<decltype(v)>(n); /* decltype(v) */")
    assert "check_lambda(uint n)" in lowered
    assert "use<float>(n); /* decltype(v) */" in lowered


def test_block_shadowing_only_changes_uses_inside_that_block():
    lowered = _lift("{ half v = 0; use<decltype(v)>(n); } use<decltype(v)>(n);")
    assert "use<half>(n); } use<float>(n);" in lowered


@pytest.mark.parametrize(
    "before",
    ["float v[2];", "float* v;", "const float v = 1.0f;", "thread float& v = other;"],
)
def test_incomplete_or_qualified_types_do_not_become_plain_values(before):
    assert "use<decltype(v)>" in _lift("use<decltype(v)>(n);", before)


def test_decltype_of_a_parameter_or_an_init_capture_does_not_use_the_outer_type():
    assert "use<uint>(v)" in _lift("use<decltype(v)>(v);", parameters="uint v")
    assert "use<uint>(n)" in _lift("use<decltype(v)>(n);", capture="v = 2u")


def test_parenthesized_value_and_shadowed_type_alias_keep_their_meaning():
    assert "use<decltype((v))>" in _lift("use<decltype((v))>(n);")
    assert "use<decltype(v)>" in _lift(
        "using T = half; use<decltype(v)>(n);", before="using T = float; T v;"
    )


def test_an_unrecognized_attribute_is_not_stripped():
    source = _UPDATE.replace("always_inline", "unknown_attribute")
    lowered = lift_local_lambdas(MetalPreprocessor(), source)
    assert "[&](uint x) __attribute__((unknown_attribute)) {" in lowered


@pytest.mark.parametrize(
    "head",
    [
        "[&](uint v) __attribute__((unused))",
        "[v = 2u](uint n) mutable __attribute__((aligned(8)))",
        "[&](uint v) __attribute__((always_inline)) __attribute__((unused))",
    ],
)
def test_an_unrecognized_lambda_attribute_still_delimits_a_scope(head):
    source = f"""void f() {{
    float v = 1;
    auto use = {head} {{ emit<decltype(v)>(v); }};
    use(2u);
}}
"""
    assert lift_local_lambdas(MetalPreprocessor(), source) == source
