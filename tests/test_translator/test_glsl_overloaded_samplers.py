"""A GLSL overload can drop a separate sampler without dropping another overload's value."""

from types import SimpleNamespace

import pytest

import crosstl
from crosstl.translator.ast import FunctionNode, ParameterNode
from crosstl.translator.codegen.GLSL_codegen import GLSLCodeGen
from tests.kernel_value_helpers import run_code
from tools.coverage import validators


def _translate(tmp_path, source, target):
    path = tmp_path / "overloads.hlsl"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", ["opengl", "gles"])
@pytest.mark.parametrize("name", ["readColor", "sample"])
@pytest.mark.parametrize("reverse", [False, True])
def test_only_the_texture_overload_drops_its_sampler(tmp_path, target, name, reverse):
    helpers = [
        f"float4 {name}(Texture2D<float4> t, SamplerState s, float2 uv) "
        "{ return t.SampleLevel(s, uv, 0); }",
        f"float4 {name}(float x, float2 uv) {{ return float4(x, uv, x); }}",
    ]
    if reverse:
        helpers.reverse()
    source = (
        "Texture2D<float4> tex : register(t0); SamplerState smp : register(s0);\n"
        + "\n".join(helpers)
        + "\nfloat4 main(float2 uv : TEXCOORD0) : SV_Target {"
        + f" return {name}(tex, smp, uv) + {name}(0.25, uv); }}"
    )
    code = _translate(tmp_path, source, target)
    emitted = "sample_" if name == "sample" else name
    assert f"{emitted}(tex, uv)" in code
    assert f"{emitted}(0.25, uv)" in code
    language = "glsl" if target == "opengl" else "gles"
    if validators.available(language):
        verdict = validators.validate(language, code, "fragment")
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize("target", ["opengl", "gles"])
def test_an_argument_with_a_side_effect_cannot_disappear(tmp_path, target):
    source = """
        float readColor(Texture2D<float4> t, SamplerState s, float2 uv) {
            return t.SampleLevel(s, uv, 0).x;
        }
        float readColor(float x, float y) { return x + y; }
        float readColor(float x) { return x - 1; }
        RWStructuredBuffer<float> result : register(u0);
        [numthreads(1, 1, 1)]
        void main() {
            float x = result[0], y = result[1];
            result[2] = readColor(x, y++);
            result[1] = y;
        }
    """
    code = _translate(tmp_path, source, target)
    assert code.count("y++") == 1
    buffers = [("f", [4, 9, 55, 123])]
    actual = run_code(tmp_path, "glsl", code, buffers, 1)
    assert list(actual[0]) == [4, 10, 13, 123]


def test_parameter_matching_uses_the_resolved_names_types_and_qualifiers():
    generator = GLSLCodeGen()
    generator.function_sampler_parameter_indices["read"] = {0}
    generator.function_parameter_names["read"] = ["s", "other", "x"]
    generator.preserved_sampler_parameters = {"read": {"keep"}}
    parameters = [
        ("value", "uint", ("inout",)),
        ("s", "sampler", ()),
        ("keep", "SamplerComparisonState", ()),
    ]
    pairs = generator.function_call_argument_pairs("read", ["v", "p"], parameters)
    assert pairs == [
        ("v", "value", "uint", ("inout",)),
        ("p", "keep", "SamplerComparisonState", ()),
    ]
    assert generator.filter_sampler_arguments(
        "read", ["v", "discard", "p"], parameters
    ) == ["v", "p"]
    assert generator.filter_sampler_arguments("read", ["discard", "v", "p"]) == [
        "v",
        "p",
    ]


def test_target_metadata_ignores_other_declarations_reachable_through_a_parent():
    first = FunctionNode("read", "void", [ParameterNode("s", "sampler")])
    second = FunctionNode("read", "void", [ParameterNode("x", "float")])
    second.parent = SimpleNamespace(functions=[first, second])
    generator = GLSLCodeGen()
    generator.register_glsl_function_target_metadata("read_value", second)
    assert generator.skipped_function_parameter_indices("read_value") == set()
    generator.register_glsl_function_target_metadata("read_tex", first)
    assert generator.skipped_function_parameter_indices("read_tex") == {0}
