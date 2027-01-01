"""Fixed sampler state on Direct3D and Vulkan: a bound sampler plus a ``crosstl-fixed-samplers`` record.

Direct3D and Vulkan fix sampler state in host objects that the shader names through a binding: a static sampler or
sampler descriptor at a ``SamplerState`` register, or an immutable sampler or sampler descriptor at a Vulkan sampler
binding. A Metal ``constexpr sampler`` therefore becomes such a sampler, and the artifact records the state the host
must give it. See :mod:`crosstl.translator.semantics.fixed_samplers`.
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen import fixed_sampler_contracts
from crosstl.translator.codegen.fixed_sampler_contracts import (
    parse_fixed_sampler_contract,
)
from crosstl.translator.codegen.GLSL_codegen import GLSLCodeGen
from crosstl.translator.semantics.fixed_samplers import (
    FixedSamplerCoordinatesUnsupportedError,
)
from crosstl.translator.semantics.sampler_states import (
    FixedSamplerStateUnsupportedError,
)
from tools.coverage import validators

SAMPLERS = """#include <metal_stdlib>
using namespace metal;
constexpr sampler linearRepeat(coord::normalized, s_address::repeat,
                               t_address::mirrored_repeat, filter::linear,
                               mip_filter::linear, max_anisotropy(8),
                               lod_clamp(0.0f, 4.0f));
struct VOut { float4 position [[position]]; float2 uv; };
fragment float4 shade(VOut in [[stage_in]], texture2d<float> tex [[texture(0)]],
                      depth2d<float> depth [[texture(1)]],
                      sampler user [[sampler(0)]]) {
    constexpr sampler fallback;
    constexpr sampler compare(compare_func::less, address::clamp_to_border,
                              border_color::opaque_white);
    float4 color = tex.sample(linearRepeat, in.uv) + tex.sample(fallback, in.uv);
    float lit = depth.sample_compare(compare, in.uv, 0.5);
    return color * lit + tex.sample(sampler(metal::filter::nearest), in.uv)
           + tex.sample(user, in.uv);
}
"""

SHADOWED = """#include <metal_stdlib>
using namespace metal;
float4 blurred(texture2d<float> tex, float2 uv) {
    constexpr sampler s(filter::linear);
    return tex.sample(s, uv);
}
fragment float4 shade(float4 position [[position]], texture2d<float> tex [[texture(0)]]) {
    constexpr sampler s(filter::nearest, address::repeat);
    float2 uv = position.xy / 64.0;
    return tex.sample(s, uv) + blurred(tex, uv);
}
"""

MIXED = """#include <metal_stdlib>
using namespace metal;
fragment float4 shade(float4 position [[position]], texture2d<float> tex [[texture(0)]],
                      texture2d<float> second [[texture(1)]], sampler user [[sampler(0)]]) {
    constexpr sampler s(filter::linear);
    float2 uv = position.xy / 64.0;
    return tex.sample(user, uv) + SAMPLE_SECOND;
}
"""

PIXEL = """#include <metal_stdlib>
using namespace metal;
fragment float4 shade(float4 position [[position]], texture2d<float> tex [[texture(0)]]) {
    constexpr sampler s(coord::pixel);
    return tex.sample(s, position.xy);
}
"""


def _translate(tmp_path, source, backend):
    path = tmp_path / "shader.metal"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend)


def _records(artifact):
    return {record["name"]: record for record in parse_fixed_sampler_contract(artifact)}


def _compile_hlsl(tmp_path, hlsl):
    dxc = shutil.which("dxc")
    if dxc is None:
        return
    entry = re.search(r"(\w+)\([^)]*\)\s*:\s*SV_TARGET", hlsl, re.I).group(1)
    path = tmp_path / "shader.hlsl"
    path.write_text(hlsl, encoding="utf-8")
    result = subprocess.run(
        [dxc, "-T", "ps_6_0", "-E", entry, str(path)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, (result.stdout + result.stderr)[-2000:]


def _assemble(tmp_path, spirv):
    spirv_as, spirv_val = shutil.which("spirv-as"), shutil.which("spirv-val")
    if spirv_as is None or spirv_val is None:
        return None
    assembly, module = tmp_path / "shader.spvasm", tmp_path / "shader.spv"
    assembly.write_text(spirv, encoding="utf-8")
    for command in (
        [spirv_as, "--target-env", "vulkan1.1", str(assembly), "-o", str(module)],
        [spirv_val, "--target-env", "vulkan1.1", str(module)],
    ):
        completed = subprocess.run(command, capture_output=True, text=True)
        assert completed.returncode == 0, completed.stdout + completed.stderr
    return module


def _spirv_bindings(spirv):
    names = dict(re.findall(r'OpName (%\w+) "(\w+)"', spirv))
    slots = {}
    for variable, decoration, value in re.findall(
        r"OpDecorate (%\w+) (DescriptorSet|Binding) (\d+)", spirv
    ):
        slots.setdefault(names.get(variable, variable), {})[decoration] = int(value)
    return slots


@pytest.mark.parametrize(
    "target", ["opengl", "gles", "vulkan", "directx", "slang", "wgsl"]
)
def test_no_sampler_state_needs_no_search_for_readers(tmp_path, monkeypatch, target):
    def unexpected(*args, **kwargs):
        pytest.fail("looked for readers of an empty sampler table")

    monkeypatch.setattr(fixed_sampler_contracts, "_referenced_names", unexpected)
    monkeypatch.setattr(GLSLCodeGen, "stage_function_names", unexpected)
    source = """#include <metal_stdlib>
using namespace metal;
int add(int value) { return value + 11; }
kernel void run(device int* data [[buffer(0)]]) { data[1] = add(data[0]); }
"""
    code = _translate(tmp_path, source, target)
    assert code and not _records(code)


def test_hlsl_binds_each_fixed_sampler_to_the_next_free_register(tmp_path):
    hlsl = _translate(tmp_path, SAMPLERS, "directx")
    records = _records(hlsl)

    assert hlsl.startswith("// crosstl-fixed-samplers: ")
    assert set(records) == {
        "linearRepeat",
        "fallback",
        "compare",
        "crosstl_fixed_sampler_0",
    }
    # The sampler the host already binds keeps register s0; the fixed ones follow it.
    assert re.search(r"SamplerState user : register\(s0\);", hlsl)
    registers = {name: record["register"] for name, record in records.items()}
    assert sorted(registers.values()) == ["s1", "s2", "s3", "s4"]
    for name, register in registers.items():
        kind = "SamplerComparisonState" if name == "compare" else "SamplerState"
        assert re.search(rf"{kind} {name} : register\({register}\);", hlsl), name
    assert "depth.SampleCmp(compare, in_.uv, 0.5)" in hlsl
    assert "tex.Sample(crosstl_fixed_sampler_0, in_.uv)" in hlsl
    assert "sampler(" not in hlsl.split("\n", 1)[1]
    _compile_hlsl(tmp_path, hlsl)


def test_records_carry_every_parameter_of_the_source_state(tmp_path):
    records = _records(_translate(tmp_path, SAMPLERS, "directx"))

    linear = records["linearRepeat"]["state"]
    assert (linear["s_address"], linear["t_address"]) == ("repeat", "mirrored_repeat")
    assert (linear["mag_filter"], linear["min_filter"], linear["mip_filter"]) == (
        "linear",
        "linear",
        "linear",
    )
    assert linear["max_anisotropy"] == 8
    assert linear["lod_clamp"] == [0.0, 4.0]
    compare = records["compare"]["state"]
    assert compare["compare_func"] == "less"
    assert compare["border_color"] == "opaque_white"
    assert {compare[f"{axis}_address"] for axis in "str"} == {"clamp_to_border"}
    default = records["fallback"]["state"]
    assert (default["mag_filter"], default["mip_filter"], default["s_address"]) == (
        "nearest",
        "none",
        "clamp_to_edge",
    )
    assert records["crosstl_fixed_sampler_0"]["state"]["mag_filter"] == "nearest"


def test_spirv_puts_fixed_samplers_in_their_own_descriptor_set(tmp_path):
    spirv = _translate(tmp_path, SAMPLERS, "vulkan")
    records = _records(spirv)
    slots = _spirv_bindings(spirv)

    assert len(records) == 4
    assert sorted(
        (record["set"], record["binding"]) for record in records.values()
    ) == [(1, 0), (1, 1), (1, 2), (1, 3)]
    for name, record in records.items():
        assert slots[name] == {"DescriptorSet": 1, "Binding": record["binding"]}
    # The resources of the source keep set 0.
    for name in ("tex", "depth", "user"):
        assert slots[name].get("DescriptorSet", 0) == 0
    module = _assemble(tmp_path, spirv)
    if module is not None and shutil.which("spirv-dis"):
        disassembled = subprocess.run(
            ["spirv-dis", str(module)], capture_output=True, text=True, check=True
        ).stdout
        # The record is a debug instruction, so it survives assembly.
        assert _records(disassembled) == records


def test_fixed_samplers_leave_the_other_bindings_where_they_were(tmp_path):
    fixed = MIXED.replace("SAMPLE_SECOND", "second.sample(s, uv)")
    bound = MIXED.replace("SAMPLE_SECOND", "second.sample(user, uv)")
    hlsl = _translate(tmp_path, fixed, "directx")
    pattern = r"(\w+) (tex|second|user) : register\((\w+)\)"
    assert re.findall(pattern, hlsl) == re.findall(
        pattern, _translate(tmp_path, bound, "directx")
    )
    assert [r["register"] for r in parse_fixed_sampler_contract(hlsl)] == ["s1"]
    spirv = _spirv_bindings(_translate(tmp_path, fixed, "vulkan"))
    plain = _spirv_bindings(_translate(tmp_path, bound, "vulkan"))
    for name in ("tex", "second", "user"):
        assert spirv[name] == plain[name], name


def test_same_named_local_samplers_get_distinct_bindings(tmp_path):
    for backend in ("directx", "vulkan"):
        artifact = _translate(tmp_path, SHADOWED, backend)
        records = parse_fixed_sampler_contract(artifact)
        filters = sorted(record["state"]["mag_filter"] for record in records)
        assert filters == ["linear", "nearest"], backend
        names = [record["name"] for record in records]
        assert len(set(names)) == 2, names
        if backend == "directx":
            by_filter = {r["state"]["mag_filter"]: r["name"] for r in records}
            helper = hlsl_function(artifact, "blurred")
            assert f"tex.Sample({by_filter['linear']}, uv)" in helper
            assert by_filter["nearest"] not in helper
            _compile_hlsl(tmp_path, artifact)
        else:
            _assemble(tmp_path, artifact)


def hlsl_function(hlsl, name):
    start = re.search(rf"\b{name}\([^;{{]*\)\s*{{", hlsl)
    assert start, hlsl
    depth, index = 0, start.end() - 1
    for index in range(start.end() - 1, len(hlsl)):
        depth += {"{": 1, "}": -1}.get(hlsl[index], 0)
        if depth == 0:
            break
    return hlsl[start.start() : index + 1]


@pytest.mark.parametrize("backend", ["directx", "vulkan"])
def test_pixel_coordinates_in_a_helper_are_refused(tmp_path, backend):
    helper = "static float4 read(texture2d<float> t, sampler s, float2 p) { return t.sample(s, p); }\n"
    source = PIXEL.replace(
        "using namespace metal;", "using namespace metal;\n" + helper
    )
    source = source.replace("tex.sample(", "read(tex, ")
    with pytest.raises(FixedSamplerCoordinatesUnsupportedError) as raised:
        _translate(tmp_path, source, backend)
    assert (
        raised.value.project_diagnostic_code
        == f"project.translate.{backend}-unnormalized-sampler-coordinates-unsupported"
    )


def test_a_sample_at_pixel_coordinates_is_a_fetch(tmp_path):
    hlsl = _translate(tmp_path, PIXEL, "directx")
    assert "tex.Load(" in hlsl
    assert "SamplerState" not in hlsl
    _compile_hlsl(tmp_path, hlsl)
    _assemble(tmp_path, _translate(tmp_path, PIXEL, "vulkan"))


def _validate_glsl(tmp_path, glsl):
    validator = shutil.which("glslangValidator")
    if validator is None:
        return
    shader = tmp_path / "shader.frag"
    shader.write_text(glsl, encoding="utf-8")
    completed = subprocess.run([validator, str(shader)], capture_output=True, text=True)
    assert completed.returncode == 0, completed.stdout + completed.stderr


def _opengl_compilation(glsl):
    """The lines an OpenGL compilation, which does not define VULKAN, keeps.

    The ``#ifdef VULKAN`` / ``#ifndef VULKAN`` sections the generator writes for Vulkan's separate textures and
    samplers are resolved, and ``CROSSGL_SAMPLED(vulkan, opengl)`` is replaced by ``opengl``.
    """
    kept, stack = [], []
    for line in glsl.splitlines():
        directive = line.strip()
        if directive in ("#ifdef VULKAN", "#ifndef VULKAN"):
            stack.append(directive == "#ifndef VULKAN")
            continue
        if directive.startswith("#if"):
            stack.append(None)
        elif directive == "#else" and stack and stack[-1] is not None:
            stack[-1] = not stack[-1]
            continue
        elif directive == "#endif" and stack:
            if stack.pop() is not None:
                continue
        if all(active is not False for active in stack):
            kept.append(line)
    opengl = "\n".join(kept)
    return re.sub(r"CROSSGL_SAMPLED\(\s*\w+\([^()]*\),\s*(\w+)\s*\)", r"\1", opengl)


def test_opengl_names_the_combined_uniforms_of_each_fixed_sampler(tmp_path):
    glsl = _translate(tmp_path, SAMPLERS, "opengl")
    sampled = _opengl_compilation(glsl)
    records = _records(glsl)
    units = dict(re.findall(r"layout\(binding = (\d+)\) uniform \w+ (\w+);", sampled))
    units = {name: int(unit) for unit, name in units.items()}

    assert set(records) == {
        "linearRepeat",
        "fallback",
        "compare",
        "crosstl_fixed_sampler_0",
    }
    for name, record in records.items():
        assert record["uniforms"], name
        for uniform in record["uniforms"]:
            # Each uniform is declared with the unit its record names, and sampled in the shader.
            assert units[uniform["uniform"]] == uniform["unit"], (name, uniform)
            assert f"texture({uniform['uniform']}," in sampled
    assert [u["texture"] for u in records["compare"]["uniforms"]] == ["depth"]
    assert records["compare"]["state"]["compare_func"] == "less"
    # The texture read through three sampler states takes one uniform per state.
    tex_uniforms = {
        uniform["uniform"]
        for name in ("linearRepeat", "fallback", "crosstl_fixed_sampler_0")
        for uniform in records[name]["uniforms"]
    }
    assert len(tex_uniforms) == 3
    _validate_glsl(tmp_path, glsl)


def test_opengl_fixed_sampler_in_a_helper_reaches_the_callers_uniform(tmp_path):
    glsl = _translate(tmp_path, SHADOWED, "opengl")
    records = parse_fixed_sampler_contract(glsl)
    assert sorted(r["state"]["mag_filter"] for r in records) == ["linear", "nearest"]
    assert all(record["uniforms"] for record in records)
    _validate_glsl(tmp_path, glsl)


def test_gles_keeps_version_first_above_the_fixed_sampler_record(tmp_path):
    # GLSL ES admits nothing before #version, not even a comment (GLSL ES 3.00/3.10, 3.4).
    glsl = _translate(tmp_path, SHADOWED, "gles")
    first, second = glsl.splitlines()[:2]
    assert re.fullmatch(r"#version \d+ es", first)
    assert second.startswith("// crosstl-fixed-samplers: ")
    assert sorted(
        r["state"]["mag_filter"] for r in parse_fixed_sampler_contract(glsl)
    ) == [
        "linear",
        "nearest",
    ]
    _validate_glsl(tmp_path, glsl)


def test_webgl_binds_a_sampler_without_a_border(tmp_path):
    border = "mip_filter::linear, address::clamp_to_border"
    with pytest.raises(FixedSamplerStateUnsupportedError, match="address no border"):
        source = SAMPLERS.replace(
            "compare_func::less, address::clamp_to_border", border
        )
        _translate(
            tmp_path,
            source.replace(
                "sample_compare(compare, in.uv, 0.5)", "sample(compare, in.uv)"
            ),
            "webgl",
        )
    # The comparison reads one texel of level 0, or the border's value, so it needs no sampler with a border.
    webgl = _translate(tmp_path, SAMPLERS, "webgl")
    assert re.search(r"texelFetch\(\s*depth,", webgl)
    states = {
        uniform["uniform"]: record["state"]
        for record in parse_fixed_sampler_contract(webgl)
        for uniform in record["uniforms"]
    }
    assert "mirrored_repeat" in {
        value for state in states.values() for value in map(str, state.values())
    }
    for uniform in states:
        assert re.search(rf"uniform \w+ {uniform};", webgl)
    _validate_glsl(tmp_path, webgl)


KEYWORD_NAMED_SAMPLER = """#include <metal_stdlib>
using namespace metal;
constexpr sampler linear(filter::linear);
struct VOut { float4 position [[position]]; float2 uv; };
fragment float4 shade(VOut in [[stage_in]], texture2d<float> colour [[texture(0)]]) {
    return colour.sample(linear, in.uv);
}
"""


def test_hlsl_keeps_the_record_of_a_sampler_renamed_from_a_keyword(tmp_path):
    # `linear` is an HLSL interpolation modifier, so the sampler is renamed;
    # its record must name the declaration the host binds.
    hlsl = _translate(tmp_path, KEYWORD_NAMED_SAMPLER, "directx")
    records = _records(hlsl)
    assert set(records) == {"linear_"}
    assert re.search(r"SamplerState linear_ : register\(s0\);", hlsl), hlsl
    assert records["linear_"]["register"] == "s0"
    assert records["linear_"]["state"]["mag_filter"] == "linear"


UNUSED = """#include <metal_stdlib>
using namespace metal;
static float shadow(depth2d<float> map, float2 uv, float z) {
    constexpr sampler less(filter::linear, compare_func::less);
    return map.sample_compare(less, uv, z);
}
fragment float4 shade(float4 position [[position]], texture2d<float> tex [[texture(0)]]) {
    constexpr sampler s(filter::linear);
    return tex.sample(s, position.xy);
}
"""


@pytest.mark.parametrize("target", ["opengl", "gles"])
def test_glsl_needs_no_state_for_a_sampler_of_an_unused_function(tmp_path, target):
    path = tmp_path / "unused.metal"
    path.write_text(UNUSED, encoding="utf-8")
    code = crosstl.translate(str(path), target, format_output=False)
    (record,) = parse_fixed_sampler_contract(code)
    assert record["name"] == "s"
    assert [uniform["uniform"] for uniform in record["uniforms"]] == ["tex"]


def _accepted(language, code):
    if validators.available(language):
        verdict = validators.validate(language, code, "fragment")
        assert verdict.accepted, verdict.log


def test_wgsl_binds_each_fixed_sampler_after_the_other_resources(tmp_path):
    source = SAMPLERS.replace("address::clamp_to_border", "address::repeat")
    code = _translate(tmp_path, source.replace("fallback", "filter"), "wgsl")
    records = _records(code)
    assert list(records) == [
        "linearRepeat",
        "filter_",
        "compare",
        "crosstl_fixed_sampler_0",
    ]
    for name, record in records.items():
        kind = "sampler_comparison" if name == "compare" else "sampler"
        place = f"@group({record['group']}) @binding({record['binding']})"
        assert f"{place}\nvar {name}: {kind};" in code
    assert records["linearRepeat"]["state"]["max_anisotropy"] == 8
    assert "@group(0) @binding(2)\nvar user: sampler;" in code
    _accepted("wgsl", code)


def test_slang_binds_each_fixed_sampler_for_both_apis(tmp_path):
    code = _translate(tmp_path, SAMPLERS, "slang")
    records = _records(code)
    assert [record["register"] for record in records.values()] == [
        "s1",
        "s2",
        "s3",
        "s4",
    ]
    for name, record in records.items():
        kind = "SamplerComparisonState" if name == "compare" else "SamplerState"
        place = f"[[vk::binding({record['binding']}, {record['set']})]]"
        assert f"{place} {kind} {name} : register({record['register']})" in code
    assert "SamplerState user : register(s0)" in code
    _accepted("slang", code)


def test_a_wgsl_helper_with_a_sampler_of_its_own_takes_no_other(tmp_path):
    code = _translate(tmp_path, SHADOWED, "wgsl")
    assert "fn blurred(tex: texture_2d<f32>, uv: vec2<f32>)" in code
    assert "tex_sampler" not in code
    assert len(_records(code)) == 2
    _accepted("wgsl", code)


def test_wgsl_helpers_keep_the_samplers_they_read_through(tmp_path):
    source = """#version 450
layout(binding = 0) uniform sampler2D a;
layout(binding = 1) uniform texture2D b;
layout(binding = 2) uniform sampler s;
layout(binding = 3) uniform sampler2D c;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 o;
vec4 sampled(sampler2D t, vec2 p) { return texture(t, p); }
vec4 passed(sampler2D t, vec2 p) { return sampled(t, p) * texelFetch(t, ivec2(0), 0); }
vec4 explicit_(texture2D t, sampler z, vec2 p) { return texture(sampler2D(t, z), p); }
vec4 fetched(sampler2D t) { return texelFetch(t, ivec2(0), 0); }
void main() { o = passed(a, uv) + explicit_(b, s, uv) + fetched(c); }
"""
    path = tmp_path / "shader.frag"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend="wgsl", format_output=False)
    assert "passed(a, a_sampler, " in code
    assert "explicit_(b, s, " in code
    assert "fetched(c)" in code
    assert "b_sampler" not in code and "c_sampler" not in code
    _accepted("wgsl", code)


@pytest.mark.parametrize("target", ["wgsl", "slang"])
def test_reads_no_host_sampler_makes_are_fetches(tmp_path, target):
    source = """#include <metal_stdlib>
using namespace metal;
constexpr sampler pixels(coord::pixel, filter::linear);
fragment float4 shade(float4 at [[position]], texture2d<uint> ids [[texture(0)]],
                      texture2d<float> tex [[texture(1)]]) {
    constexpr sampler nearest;
    return float4(ids.sample(nearest, at.xy)) + tex.sample(pixels, at.xy);
}
"""
    code = _translate(tmp_path, source, target)
    assert "crosstl-fixed-samplers" not in code
    _accepted(target, code)


def test_a_border_in_wgsl_is_fetched_or_refused(tmp_path):
    code = _translate(tmp_path, SAMPLERS, "wgsl")
    assert "compare" not in _records(code)
    _accepted("wgsl", code)
    filtered = "compare_func::less, mip_filter::linear, address::clamp_to_border"
    source = SAMPLERS.replace("compare_func::less, address::clamp_to_border", filtered)
    with pytest.raises(FixedSamplerStateUnsupportedError, match="WebGPU samplers"):
        _translate(tmp_path, source, "wgsl")
