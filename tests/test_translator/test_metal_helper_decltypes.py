"""Metal helper specializations cannot refer to a variable in the caller's body."""

import pytest

import crosstl
from crosstl.backend.Metal.crossgl_codegen.support import (
    MetalStaticConstantResolutionError,
)
from crosstl.backend.Metal.preprocessor import (
    MetalPreprocessor,
    MetalTemplateSpecializationError,
)
from crosstl.project.pipeline import _materialize_plain_template_helper_calls
from tests.kernel_value_helpers import kernel_values

_SHADER = """
template <typename T, int M, int N>
struct Tile { using elem_type = T; T data[M*N]; };
template <typename T> uint kind(uint x) { return sizeof(T) + x; }
template <typename T> uint kind(uint x, uint y) { return sizeof(T) + x + y; }
template <typename U> uint nested(U x) {
    Tile<U, 1, 2> a, b;
    return kind<typename decltype(b)::elem_type>(1u, 2u);
}
[[kernel]] void launch(device uint* out [[buffer(0)]]) {
    Tile<float, 1, 2> a, b;
    out[0] = kind<typename decltype(a)::elem_type>(1u);
    {
        Tile<half, 1, 1> b, c;
        out[1] = kind<typename decltype(b)::elem_type>(1u);
    }
    out[2] = kind<typename decltype(b)::elem_type>(1u);
    out[3] = nested(1u);
}
"""
_CAPTURED = _SHADER.replace("out[0] =", "using First = decltype(b); out[0] =").replace(
    "out[1] = kind<typename decltype(b)",
    "using Saved = First; out[1] = kind<typename Saved",
)
_ALIASED = (
    _SHADER.replace(
        "Tile<float, 1, 2> a, b;", "using Default = Tile<float, 1, 2>; Default a, b;"
    )
    .replace(
        "Tile<half, 1, 1> b, c;", "using Default = Tile<half, 1, 1>; Default b, c;"
    )
    .replace("out[1] = kind<typename decltype(b)", "out[1] = kind<typename decltype(a)")
)


@pytest.mark.parametrize(
    "shader,inner", [(_SHADER, "half"), (_CAPTURED, "float"), (_ALIASED, "float")]
)
def test_template_arguments_use_the_variable_and_alias_declaration_scopes(
    shader, inner
):
    materialized, records, _, _ = _materialize_plain_template_helper_calls(
        MetalPreprocessor(), shader
    )
    types = [r["parameters"]["T"] for r in records if r["name"] == "kind"]
    assert types.count("Tile<float,1,2>::elem_type") == 1
    assert types.count("Tile<half,1,1>::elem_type") == int(inner == "half")
    assert types.count("Tile<uint,1,2>::elem_type") == 1
    assert not any("decltype" in arg for arg in types)
    assert f"out[1] = kind_Tile_{inner}_" in materialized
    assert "out[2] = kind_Tile_float_" in materialized


@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl"])
@pytest.mark.parametrize("shader,inner", [(_SHADER, 3), (_CAPTURED, 5)])
def test_overloaded_helpers_use_the_local_types_in_generated_code(
    tmp_path, target, shader, inner
):
    (values,) = kernel_values(
        tmp_path, shader, target, [("I", [99, 99, 99, 99, 77, 88])], 1
    )
    assert [*values] == [5, inner, 5, 7, 77, 88]


@pytest.mark.parametrize(
    "shader, error",
    [
        (
            _SHADER.replace("Tile<float, 1, 2> a, b;", "Tile<float, 1, 2> b;").replace(
                "out[2]", "Tile<uint, 1, 1> a; out[2]"
            ),
            MetalStaticConstantResolutionError,
        ),
        (
            _SHADER.replace(" a, b;", " a; { Tile<float, 1, 1> b; }"),
            MetalStaticConstantResolutionError,
        ),
        (
            _SHADER.replace("decltype(a)", "decltype((a))"),
            MetalTemplateSpecializationError,
        ),
        (_SHADER.replace(" a, b;", " a, b[2];"), MetalTemplateSpecializationError),
    ],
)
def test_unknown_or_non_value_types_are_not_guessed(tmp_path, shader, error):
    path = tmp_path / "unknown.metal"
    path.write_text(shader, encoding="utf-8")
    with pytest.raises(error, match="decltype"):
        crosstl.translate(str(path), backend="directx", format_output=False)
