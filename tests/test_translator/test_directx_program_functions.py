"""The DirectX generator walks a program for its function list once per analysis phase, and walks again when a
container that holds functions changes."""

import pytest

import crosstl
from crosstl.translator import ast as A
from crosstl.translator.codegen import directx_codegen as directx
from crosstl.translator.codegen.ast_walk import walk_ast_values
from crosstl.translator.codegen.directx_codegen import HLSLCodeGen
from crosstl.translator.codegen.hlsl_program_functions import HlslProgramFunctions

SAMPLED = """
shader Sampled {
    struct FragmentInput { vec2 uv; }
    struct FragmentOutput { vec4 color; }
    float scale(float v) { return v * 2.0; }
    vec4 shade(sampler2D map, vec2 uv) { return texture(map, uv) * scale(0.5); }
    vec4 shadeShadow(sampler2DShadow map, vec3 uvz) { return vec4(texture(map, uvz)); }
    fragment {
        uniform sampler2D albedoMap;
        uniform sampler2D detailMap;
        uniform sampler2DShadow shadowMap;
        vec4 tint(vec4 c) { return c * 0.5; }
        FragmentOutput main(FragmentInput input) {
            FragmentOutput output;
            vec4 lit = tint(shade(albedoMap, input.uv)) + texture(detailMap, input.uv);
            output.color = lit * shadeShadow(shadowMap, vec3(input.uv, 0.5));
            return output;
        }
    }
}
"""

COMPUTE = """
shader Kernels {
    RWStructuredBuffer<float> values;
    float twice(float v) { return v * 2.0; }
    compute {
        layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
        float offset(float v) { return v + 1.0; }
        void main() {
            uint id = gl_GlobalInvocationID.x;
            values[id] = offset(twice(values[id]));
        }
    }
}
"""


def _function(name, body=None):
    return A.FunctionNode(name, "void", [], body or [])


def _program():
    stage = A.StageNode("fragment", _function("main"), local_functions=[_function("t")])
    return A.ShaderNode(
        "P",
        None,
        stages={"fragment": stage},
        functions=[_function("f"), _function("g")],
    )


def _render(source, monkeypatch, keep):
    """Render ``source``, counting whole-program walks made by ``collect_functions``."""
    walks = []
    collect = HLSLCodeGen.collect_functions

    def counting(self, root):
        if isinstance(root, A.ShaderNode):
            kept = self.hlsl_program_functions
            if kept is None or kept.lookup(root) is None:
                walks.append(root)
        return collect(self, root)

    with monkeypatch.context() as patch:
        patch.setattr(HLSLCodeGen, "collect_functions", counting)
        if not keep:
            patch.setattr(HlslProgramFunctions, "lookup", lambda self, root: None)
        generator = HLSLCodeGen()
        code = generator.generate(crosstl.translator.parse(source))
    assert generator.hlsl_program_functions is None
    return code, len(walks)


@pytest.mark.parametrize("source", [SAMPLED, COMPUTE], ids=["sampled", "compute"])
def test_kept_list_renders_the_same_code_with_fewer_walks(source, monkeypatch):
    kept_code, kept_walks = _render(source, monkeypatch, keep=True)
    walked_code, walked_walks = _render(source, monkeypatch, keep=False)
    assert kept_code == walked_code
    assert kept_walks < walked_walks
    assert walked_walks - kept_walks >= 10


def test_kept_list_answers_only_for_its_root_with_a_new_list():
    root = _program()
    functions = HLSLCodeGen().collect_functions(root)
    assert sorted(f.name for f in functions) == ["f", "g", "main", "t"]
    kept = HlslProgramFunctions(root, functions)
    first = kept.lookup(root)
    assert first == functions and first is not functions
    first.append(_function("caller_added"))
    assert kept.lookup(root) == functions
    assert kept.lookup(_program()) is None


@pytest.mark.parametrize(
    "change",
    [
        "append_function",
        "replace_function_list",
        "remove_stage_function",
        "replace_stage",
        "add_stage",
        "add_struct",
    ],
)
def test_a_changed_function_container_makes_the_generator_walk_again(change):
    root = _program()
    generator = HLSLCodeGen()
    generator.hlsl_program_functions = HlslProgramFunctions(
        root, generator.collect_functions(root)
    )
    stage = root.stages["fragment"]
    if change == "append_function":
        root.functions.append(_function("h"))
    elif change == "replace_function_list":
        root.functions = [_function("f"), _function("g")]
    elif change == "remove_stage_function":
        stage.local_functions.pop()
    elif change == "replace_stage":
        root.stages.replace_stage(
            "fragment", 0, A.StageNode("fragment", _function("main"))
        )
    elif change == "add_stage":
        root.stages.append("fragment", A.StageNode("fragment", _function("other")))
    else:
        root.structs.append(A.StructNode("S", []))
    assert generator.hlsl_program_functions.lookup(root) is None
    expected = list(walk_ast_values(root))
    assert list(generator.walk_ast(root)) == expected
    walked = [id(node) for node in expected if isinstance(node, A.FunctionNode)]
    assert [id(f) for f in generator.collect_functions(root)] == walked


def test_an_error_inside_the_analysis_phase_drops_the_kept_list(monkeypatch):
    class Stop(Exception):
        pass

    def stop(self, ast):
        assert self.hlsl_program_functions is not None
        raise Stop

    monkeypatch.setattr(HLSLCodeGen, "validate_explicit_sampler_role_conflicts", stop)
    generator = HLSLCodeGen()
    with pytest.raises(Stop):
        generator.generate(crosstl.translator.parse(SAMPLED))
    assert generator.hlsl_program_functions is None


def test_emission_runs_without_a_kept_list(monkeypatch):
    generator = HLSLCodeGen()
    seen = []
    license_comments = directx.source_license_comments

    def recording(ast, backend):
        seen.append(generator.hlsl_program_functions)
        return license_comments(ast, backend)

    monkeypatch.setattr(directx, "source_license_comments", recording)
    generator.generate(crosstl.translator.parse(SAMPLED))
    assert seen == [None]


def test_subgroup_retry_analyzes_the_rewritten_body_each_time(monkeypatch):
    from tests.test_translator.test_subgroup_early_exits import (
        ACTIVE,
        EXIT,
        REDUCE,
        STORE,
        _source,
    )

    generator = HLSLCodeGen(
        software_subgroup_width=32, relative_wave_shuffle_out_of_range="self"
    )
    shader = crosstl.translator.parse(_source(f"{EXIT} {REDUCE} {STORE}"))
    original = generator.hlsl_mapped_overload_reserved_names
    attempts = []

    def inspect(ast):
        kept = generator.hlsl_program_functions
        assert kept.root is ast
        assert list(generator.walk_ast(ast)) == list(walk_ast_values(ast))
        attempts.append(kept)
        return original(ast)

    monkeypatch.setattr(generator, "hlsl_mapped_overload_reserved_names", inspect)
    expected = generator.generate_stage(shader, "compute")
    assert ACTIVE.search(expected)
    assert len(attempts) == 2
    assert generator.hlsl_program_functions is None
    assert generator.generate_stage(shader, "compute") == expected
    assert len(set(attempts)) == 4


def test_glsl_limit_references_are_read_once_per_program(monkeypatch):
    generator = HLSLCodeGen()
    scans = []
    collect = generator.referenced_hlsl_glsl_builtin_int_constants

    def record(ast):
        limits = collect(ast)
        scans.append(limits.copy())
        return limits

    monkeypatch.setattr(generator, "referenced_hlsl_glsl_builtin_int_constants", record)
    uses_limit = COMPUTE.replace("v * 2.0", "v * float(gl_MaxImageUnits)")
    first = generator.generate(crosstl.translator.parse(uses_limit))
    second = generator.generate(crosstl.translator.parse(COMPUTE))
    assert first.count("static const int gl_MaxImageUnits = 8;") == 1
    assert "gl_MaxImageUnits" not in second
    assert scans == [{"gl_MaxImageUnits": 8}, {}]


@pytest.mark.parametrize(
    ("source", "function"), [(COMPUTE, "twice("), (SAMPLED, "shade(")]
)
def test_without_storage_image_parameters_no_texel_call_site_walk(
    source, function, monkeypatch
):
    from crosstl.translator.codegen import storage_parameter_texels as texels

    walks = []
    original = texels.walk_ast_values

    def record(root):
        walks.append(root)
        return original(root)

    def unexpected_join(*args, **kwargs):
        pytest.fail("no storage image parameters to connect")

    monkeypatch.setattr(
        texels.StorageParameterTexels, "_join_call_sites", unexpected_join
    )
    monkeypatch.setattr(texels, "walk_ast_values", record)
    generator = HLSLCodeGen()
    assert function in generator.generate(crosstl.translator.parse(source))
    assert not walks


def test_sampler_roles_need_a_sampling_call(monkeypatch):
    generator = HLSLCodeGen()
    expected = HLSLCodeGen().generate(crosstl.translator.parse(COMPUTE))
    source = SAMPLED.replace("texture(map, uvz)", "textureCompare(map, uvz.xy, uvz.z)")
    sampled = generator.generate(crosstl.translator.parse(source))
    assert "SamplerComparisonState" in sampled

    def unexpected_scan(*args):
        pytest.fail("a scalar compute shader has no sampler roles to infer")

    with monkeypatch.context() as patch:
        for name in (
            "collect_comparison_sampler_parameters",
            "collect_regular_sampler_parameters",
            "collect_implicit_texture_sampler_parameters",
            "collect_comparison_resources",
            "validate_explicit_sampler_role_conflicts",
        ):
            patch.setattr(generator, name, unexpected_scan)
        assert generator.generate(crosstl.translator.parse(COMPUTE)) == expected
        assert not generator.implicit_texture_sampler_parameters
        assert not generator.comparison_sampler_parameters
        assert not generator.regular_sampler_parameters

    assert generator.generate(crosstl.translator.parse(source)) == sampled


def test_unused_stage_and_fragment_arguments_need_no_call_graph(monkeypatch):
    generator = HLSLCodeGen()
    root = crosstl.translator.parse(COMPUTE)
    generator.function_return_types = {"twice": "float"}

    def unexpected(func):
        pytest.fail(f"looked for calls in {func.name} without any arguments to forward")

    monkeypatch.setattr(generator, "hlsl_called_function_names", unexpected)
    assert generator.collect_hlsl_function_stage_parameter_dependencies(root) == {}
    assert generator.collect_hlsl_function_fragment_builtin_dependencies(root) == {}


def test_helper_cycles_forward_stage_arguments_and_fragment_builtins():
    root = crosstl.translator.parse("""
        shader Nested {
            fragment {
                float viaA() { return viaB() + gl_FragCoord.x; }
                float viaB() { return viaA() + uv.x; }
                float separate() { return 0.0; }
                vec4 main(vec2 uv) { return vec4(viaB() + separate()); }
            }
        }
    """)
    generator = HLSLCodeGen()
    generator.function_return_types = {
        "main": "vec4",
        "viaA": "float",
        "viaB": "float",
        "separate": "float",
    }
    stage = generator.collect_hlsl_function_stage_parameter_dependencies(root)
    fragment = generator.collect_hlsl_function_fragment_builtin_dependencies(root)
    assert {name: [p.name for p in params] for name, params in stage.items()} == {
        "viaA": ["uv"],
        "viaB": ["uv"],
        "main": ["uv"],
    }
    assert fragment == {
        "viaA": ["gl_FragCoord"],
        "viaB": ["gl_FragCoord"],
        "main": ["gl_FragCoord"],
    }
