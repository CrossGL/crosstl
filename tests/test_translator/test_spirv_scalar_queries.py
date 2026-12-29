"""Scalar type queries avoid running vector, matrix and resource parsers."""

import pytest

from crosstl.translator.codegen import spirv_builtin_calls
from crosstl.translator.codegen.SPIRV_codegen import VulkanSPIRVCodeGen
from crosstl.translator.codegen.spirv_exact_lookups import SPIRV_SCALAR_ALIASES
from crosstl.translator.codegen.spirv_values import UnsupportedSPIRVFeatureError


def test_scalar_queries_do_not_probe_aggregate_spellings(monkeypatch):
    generator = VulkanSPIRVCodeGen()
    names = {"bool", "bfloat", "bfloat16", "bfloat16_t"}
    names.update(SPIRV_SCALAR_ALIASES)
    names.update(SPIRV_SCALAR_ALIASES.values())
    monkeypatch.setattr(spirv_builtin_calls, "re", None)
    for name in sorted(names):
        assert generator.normalize_generic_vector_type(name) == name
        assert generator.vector_component_type_and_count(name) is None
        assert generator.normalize_hlsl_matrix_type(name) == name
        assert generator.normalize_resource_type_name(name) == name


@pytest.mark.parametrize(
    "text, normalized, components",
    (
        (" int ", "int", None),
        ("int2", "ivec2", ("int", 2)),
        ("int64_t4", "v4i64", ("i64", 4)),
        ("u8vec2", "uvec2", ("uint", 2)),
        ("vec<half, 3>", "vec3", ("float", 3)),
        ("::metal::vec< uint, (4)>", "uvec4", ("uint", 4)),
        ("bfloat16_t3", "v3bfloat16", ("bfloat16", 3)),
        ("integer2", "integer2", None),
    ),
)
def test_vector_spelling_still_needs_a_complete_match(text, normalized, components):
    generator = VulkanSPIRVCodeGen()
    assert generator.normalize_generic_vector_type(text) == normalized
    assert generator.vector_component_type_and_count(text) == components


def test_vector_width_and_other_type_grammars():
    generator = VulkanSPIRVCodeGen()
    with pytest.raises(UnsupportedSPIRVFeatureError, match="unsupported width"):
        generator.vector_component_type_and_count("vec<int, 5>")
    with pytest.raises(UnsupportedSPIRVFeatureError, match="concrete"):
        generator.vector_component_type_and_count("vec<int, N>")
    assert generator.normalize_hlsl_matrix_type("float3x4") == "mat4x3"
    assert generator.normalize_resource_type_name("Texture2D") == "sampler2D"
