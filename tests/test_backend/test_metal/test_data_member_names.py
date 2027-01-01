"""Metal member names survive generated types, arrays and references."""

import pytest

from crosstl.backend.Metal.preprocessor import MetalPreprocessor


@pytest.mark.parametrize(
    "declaration, name",
    [
        ("const device T* _source2 [[buffer(4)]]", "_source2"),
        ("thread T ( & lanes8 )[8] [[attribute(0)]]", "lanes8"),
        ("static constexpr int kN = (3 + 1)", "kN"),
        ("float m[4][3]", "m"),
        ("thread T (*pointer)[3]", None),
        ("T (&values0) [2][4]", "values0"),
        ("float a9_1", "a9_1"),
        ("int 9_label", "_label"),
        ("int 99", None),
        ("int πcolumn", "column"),
        ("struct", None),
        ("void", None),
        ("float f()", None),
        ("", None),
    ],
)
def test_data_member_suffix(declaration, name):
    assert MetalPreprocessor()._declared_data_member_name(declaration) == name


def test_member_after_a_long_specialization_name():
    pp = MetalPreprocessor()
    specialized = "Tile_" + "float4_16x32_" * 256
    assert pp._declared_data_member_name(f"thread {specialized}& state") == "state"
    assert pp._declared_data_member_name(f"{specialized}*") is None
    prototype = f"{specialized} read4(uint row) const"
    assert pp._declaration_is_method_prototype(prototype)
    assert pp._struct_member_prototype_name(prototype) == "read4"


@pytest.mark.parametrize(
    "declaration, name",
    [
        ("~Tile()", "~Tile"),
        ("float operator()(int i) const", "operator()"),
        ("float operator+(Tile b)", None),
        ("template<typename T> T get_2(T a)", "get_2"),
    ],
)
def test_method_names_keep_operator_and_destructor_rules(declaration, name):
    assert MetalPreprocessor()._struct_member_prototype_name(declaration) == name
