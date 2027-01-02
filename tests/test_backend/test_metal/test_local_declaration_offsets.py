"""Metal declarations keep their source position through the local type and extent passes."""

import pytest

from crosstl.backend.Metal.preprocessor import MetalPreprocessor


@pytest.mark.parametrize("before", ["/*float v[Width];*/", "//float v[Width];\n"])
def test_array_extent_is_substituted_after_a_comment(before):
    processor = MetalPreprocessor()
    processor._materialized_function_names.add("pick")
    start = "void pick() { constexpr int Width = 4;" + before
    code = start + "float v[Width]; }"
    assert (
        processor._substitute_local_integral_constant_array_extents(code)
        == start + "float v[4]; }"
    )


def test_matching_text_in_a_loop_condition_is_not_a_declaration():
    processor = MetalPreprocessor()
    processor._materialized_function_names.add("pick")
    start = (
        "void pick() { constexpr int Width = 4;"
        'for (int i = 0; i < sizeof("float v[Width]"); ++i) {'
    )
    body = "float v[Width];"
    code = start + body + "} }"
    result = processor._substitute_local_integral_constant_array_extents(code)
    assert result == start + "float v[4];} }"


def test_shadow_starts_in_the_loop_body():
    processor = MetalPreprocessor()
    header = 'for (; sizeof("float val") > 0;) {'
    code = header + "float val; break;}"
    assert processor._local_variable_shadow_scopes(code)["val"] == [
        (code.rindex("val"), len(header), code.index("}"))
    ]


def test_only_the_declaration_uses_the_nested_alias():
    processor = MetalPreprocessor()
    (definition,) = processor._find_concrete_struct_definitions(
        "struct S {using Item = float; Item val;};"
    )
    assert (
        processor._canonicalize_struct_scoped_local_declarations(
            "/*Item v;*/Item v;", definition, None
        )
        == "/*Item v;*/float v;"
    )
