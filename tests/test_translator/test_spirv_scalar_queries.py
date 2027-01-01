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
    monkeypatch.setattr(generator, "input_attachment_type_info", None)
    for name in sorted(names):
        assert generator.normalize_generic_vector_type(name) == name
        assert generator.vector_component_type_and_count(name) is None
        assert generator.normalize_hlsl_matrix_type(name) == name
        assert generator.normalize_resource_type_name(name) == name
        assert generator.resource_type_info(name) is None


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


def test_fixed_width_vectors_skip_type_grammars(monkeypatch):
    generator = VulkanSPIRVCodeGen()
    prefixes = {
        "float": "vec",
        "double": "dvec",
        "int": "ivec",
        "uint": "uvec",
        "bool": "bvec",
    }
    monkeypatch.setattr(spirv_builtin_calls, "re", None)
    monkeypatch.setattr(generator, "input_attachment_type_info", None)
    for width in (2, 3, 4):
        names = {prefix + str(width): value for value, prefix in prefixes.items()}
        for value in (*prefixes, "i64", "u64", "bfloat16"):
            names[f"v{width}{value}"] = value
        for name, value in names.items():
            assert generator.normalize_generic_vector_type(name) == name
            assert generator.normalize_hlsl_matrix_type(name) == name
            assert generator.normalize_resource_type_name(name) == name
            assert generator.vector_component_type_and_count(name) == (value, width)
            assert generator.resource_type_info(name) is None


def test_near_matches_and_other_widths_still_take_their_own_paths():
    generator = VulkanSPIRVCodeGen()
    assert generator.vector_component_type_and_count("vec16") == ("float", 16)
    assert generator.vector_component_type_and_count("ivec0") == ("int", 0)
    assert generator.vector_component_type_and_count("v8float") is None
    assert generator.vector_component_type_and_count("v4floats") is None
    assert generator.vector_component_type_and_count("uvec4x") is None
    assert generator.vector_component_type_and_count(" v2 float ") == ("float", 2)
    assert generator.vector_component_type_and_count("::metal::vec<uint,3>") == (
        "uint",
        3,
    )
    assert generator.resource_type_info("RWTexture2D<uint4>")["kind"] == "storage_image"
    assert generator.resource_type_info("AccelerationStructure") == {
        "kind": "acceleration_structure"
    }
