"""Metal's tables of functions, ``visible_function_table<Shade>``: the types of their functions, and calls by number."""

import json
import re

import pytest

import crosstl
from crosstl.project import (
    build_runtime_artifact_manifest,
    load_project_config,
    translate_project,
)
from crosstl.project.host_reflection import reflect_target_host_interface
from crosstl.translator.semantics.function_table_calls import FunctionTableCallError
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tests.metal_compiler import compile_where_available
from tools.coverage import validators

HEAD = "#include <metal_stdlib>\nusing namespace metal;\n"

SHADERS = HEAD + """
struct Light { uint index; float3 color; };
struct Hits { uint count; };
using Shade = float3(Light, float3, thread Hits&);
typedef float Reduce(const device float* values, uint n);

[[visible]] float3 flat_shade(Light l, float3 n, thread Hits& h) { h.count += 1; return l.color; }
[[visible]] float3 round_shade(Light l, float3 n, thread Hits& h) { h.count += 10; return l.color * n.x; }
[[visible]] float total(const device float* values, uint n) {
    float s = 0; for (uint i = 0; i < n; i++) s += values[i]; return s;
}
[[visible]] float3 dark_shade(Light l, float3 n, thread Hits& h) { h.count += 100; return n; }
[[visible]] float greatest(const device float* values, uint n) {
    float s = values[0]; for (uint i = 1; i < n; i++) s = max(s, values[i]); return s;
}

float3 shade(visible_function_table<Shade> shaders, Light l, thread Hits& h) {
    [[function_groups("lighting")]] return shaders[l.index](l, float3(2, 3, 4), h);
}

kernel void k(visible_function_table<Shade> shaders [[buffer(0)]],
              visible_function_table<Reduce> reduce [[buffer(1)]],
              const device float* values [[buffer(2)]], device float* o [[buffer(3)]],
              uint i [[thread_position_in_grid]]) {
    Light l; l.index = i % 3; l.color = float3(values[i], 1, 2);
    Hits h; h.count = 0;
    float3 lit = shade(shaders, l, h);
    auto sum = reduce[i & 1](values + 1, 3);
    o[i] = lit.x + 10 * lit.z + 1000 * sum + 100000 * float(h.count);
    if (shaders.size() > 2 && shaders[i] == nullptr) o[i] = -1;
}
"""

VALUES = [1.0, 2.0, 5.0, 3.0]
# The host's numbers: dark, flat, round (3, 1, 2) and an empty place; the greatest, then the total (2, 1).
BUFFERS = [("I", [3, 1, 2, 0]), ("I", [2, 1]), ("f", VALUES), ("f", [0.0] * 4)]

TABLES = [
    {
        "entryPoint": "k",
        "name": "shaders",
        "functions": ["flat_shade", "round_shade", "dark_shade"],
    },
    {"entryPoint": "k", "name": "reduce", "functions": ["total", "greatest"]},
]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_number_chooses_the_function(tmp_path, target):
    result = kernel_values(tmp_path, SHADERS, target, BUFFERS, 4)[3]
    dark = 2 + 40 + 1000 * 5 + 100000 * 100
    flat = 2 + 20 + 1000 * 10 + 100000 * 1
    rounded = 10 + 40 + 1000 * 5 + 100000 * 10
    assert result == [dark, flat, rounded, -1]


def translated(tmp_path, source, target, **options):
    path = tmp_path / "k.metal"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False, **options)


def flat(code):
    return re.sub(r"\s+", " ", code).replace(" &", "&").replace(" *", "*")


def test_crossgl_lists_the_types_behind_the_name(tmp_path):
    code = translated(tmp_path, SHADERS, "cgl")
    assert (
        "visible_function_table<vec3, Light, vec3, inout thread Hits> shaders" in code
    )
    assert "visible_function_table<float, const device float*, uint> reduce" in code


def test_metal_output_states_the_signature(tmp_path):
    code = translated(tmp_path, SHADERS, "metal")
    shade = "visible_function_table<float3(Light, float3, thread Hits&)> shaders"
    assert flat(code).count(shade) == 2
    reduce = "visible_function_table<float(const device float*, uint)> reduce"
    assert reduce in flat(code)
    assert "shaders[l.index](l, float3(2, 3, 4), h)" in code
    assert "float sum = reduce[i & 1](values + 1, 3)" in code
    assert "shaders.size() > 2 && shaders[i] == nullptr" in code
    assert "crosstl-function-tables" not in code
    compile_where_available(tmp_path, code)


@pytest.mark.parametrize(
    "target, comment",
    [("directx", "//"), ("opengl", "//"), ("vulkan", ";"), ("mojo", "#")],
)
def test_the_first_line_names_the_functions(tmp_path, target, comment):
    line = translated(tmp_path, SHADERS, target).splitlines()[0]
    start = f"{comment} crosstl-function-tables: "
    assert line.startswith(start)
    assert json.loads(line[len(start) :])["tables"] == TABLES


def test_the_reflection_names_the_functions(tmp_path):
    path = tmp_path / "k.hlsl"
    path.write_text(translated(tmp_path, SHADERS, "directx"))
    record = reflect_target_host_interface(path, target="directx")
    assert record["functionTables"] == TABLES
    path.write_text(path.read_text().replace('"name":"reduce"', '"name":7'))
    record = reflect_target_host_interface(path, target="directx")
    assert record["diagnosticRecords"][0]["details"]["contract"] == "function-tables"


KINDS = HEAD + """
[[visible]] void set(device float* o, uint i) { o[i] = 3; }
[[visible]] void add(device float* o, uint i) { o[i] += 5; }
[[visible]] half2 seven() { return half2(7, 1); }
[[visible]] half2 nine() { return half2(9, 2); }
[[visible]] bool late(uint i) { return i > 1; }
kernel void k(visible_function_table<void(device float*, uint)> write [[buffer(0)]],
              visible_function_table<half2()> number [[buffer(1)]],
              visible_function_table<bool(uint)> test [[buffer(2)]],
              device float* o [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    write[i & 1](o, i);
    auto n = number[i >> 1]();
    if (test[0](i) && !is_null_visible_function_table(test)) o[i] += 10 * dot(n, n);
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_functions_without_result_or_parameters(tmp_path, target):
    buffers = [("I", [1, 2]), ("I", [1, 2]), ("I", [1]), ("f", [1.0] * 4)]
    result = kernel_values(tmp_path, KINDS, target, buffers, 4)[3]
    assert result == [3, 6, 3 + 10 * 85, 6 + 10 * 85]


def test_metal_output_of_functions_without_result_or_parameters(tmp_path):
    code = flat(translated(tmp_path, KINDS, "metal"))
    assert "visible_function_table<void(device float*, uint)> write" in code
    assert "visible_function_table<half2()> number" in code
    compile_where_available(tmp_path, translated(tmp_path, KINDS, "metal"))


TYPES = HEAD + """
struct Pay { float x; };
[[visible]] float read(const thread Pay& p, array<float, 3> a, texture2d<float> t, sampler s) {
    return p.x + a[1] + t.sample(s, float2(0)).x;
}
[[visible]] void write(threadgroup float* g, device atomic_uint* a, constant Pay& c, ushort u, float3x3 m) {
    g[0] = m[1].x + c.x + u; atomic_fetch_add_explicit(a, u, memory_order_relaxed);
}
using Read = float(const thread Pay&, array<float, 3>, texture2d<float>, sampler);
kernel void k(visible_function_table<Read> reads [[buffer(0)]],
              visible_function_table<void(threadgroup float*, device atomic_uint*, constant Pay&, ushort, float3x3)>
                  writes [[buffer(1)]],
              device float* o [[buffer(2)]], device atomic_uint* n [[buffer(3)]], constant Pay& c [[buffer(4)]],
              texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]], uint i [[thread_position_in_grid]]) {
    threadgroup float cell[2];
    Pay p; p.x = i; array<float, 3> three = {1, 2, 3};
    o[i] = reads[0](p, three, t, s);
    writes[0](cell, n, c, 3, float3x3(1));
}
"""


def test_every_kind_of_parameter_has_the_functions_own_form(tmp_path):
    """The signature repeats the declaration of the function that the host puts in the table."""
    code = translated(tmp_path, TYPES, "metal")
    compile_where_available(tmp_path, code)
    code = flat(code)
    for name in ("read", "write"):
        parameters = re.search(
            rf"\b{name}\(([^)]*(?:\(&\w*\)[^)]*)?)\) \{{", code
        ).group(1)
        types = re.sub(r"\s*\b(?:p|a|t|s|g|c|u|m)\b(?=,|$|\[)", "", parameters)
        assert f"({types})> {name}s" in code


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl", "slang"])
def test_a_table_that_no_function_fits_is_refused(tmp_path, target):
    source = SHADERS.replace(
        "Reduce> reduce", "float(const device float*, int)> reduce"
    )
    with pytest.raises(FunctionTableCallError, match=r"no \[\[visible\]\] function"):
        translated(tmp_path, source, target)


TWO = HEAD + """
[[visible]] int inc(int a) { return a + 1; }
[[visible]] int twice(int a) { return a * 2; }
[[visible]] float half_of(float a) { return a / 2; }
kernel void ints(visible_function_table<int(int)> ops [[buffer(0)]], device int* o [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) { o[i] = ops[i](o[i]); }
kernel void floats(visible_function_table<float(float)> ops [[buffer(0)]], device float* o [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) { o[i] = ops[i](o[i]); }
"""


@pytest.mark.parametrize(
    "entry, functions", [("ints", ["inc", "twice"]), ("floats", ["half_of"])]
)
def test_each_kernel_records_its_own_table(tmp_path, entry, functions):
    code = translated(tmp_path, TWO, "opengl", entry_point=entry)
    record = json.loads(code.splitlines()[0].partition(": ")[2])
    assert record["tables"] == [
        {"entryPoint": entry, "name": "ops", "functions": functions}
    ]


def test_one_kernel_keeps_the_functions_of_its_table(tmp_path):
    """No code names them, so the selected kernel's other declarations leave no trace of them."""
    code = translated(tmp_path, TWO, "metal", entry_point="ints")
    assert "[[visible]] int inc(int a)" in code
    assert "[[visible]] int twice(int a)" in code
    assert "floats" not in code
    assert "visible_function_table<int(int)> ops" in code
    compile_where_available(tmp_path, code)


NESTED = HEAD + """
using Outer = float(visible_function_table<float(float)>, float);
float early(visible_function_table<Outer> o, visible_function_table<float(float)> t, uint i, float x) {
    return o[i](t, x) + 1;
}
[[visible]] float both(visible_function_table<float(float)> t, float x) { return t[0](x) + t[1](x); }
[[visible]] float last(visible_function_table<float(float)> t, float x) { return t[2](x); }
[[visible]] float half_of(float x) { return x / 2; }
[[visible]] float twice(float x) { return x * 2; }
kernel void k(visible_function_table<Outer> outer [[buffer(0)]],
              visible_function_table<float(float)> inner [[buffer(1)]],
              device float* o [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    o[i] = early(outer, inner, i, o[i]);
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_function_of_a_table_calls_through_another(tmp_path, target):
    buffers = [("I", [2, 1]), ("I", [1, 1, 2]), ("f", [8.0, 3.0])]
    result = kernel_values(tmp_path, NESTED, target, buffers, 2)[2]
    assert result == [8 * 2 + 1, 1.5 + 1.5 + 1]


STAGES = HEAD + """
struct V { float4 p [[position]]; float2 uv; uint material [[flat]]; };
[[visible]] float2 corner(uint i) { return float2(i & 1, i >> 1); }
[[visible]] float4 brick(float2 uv, texture2d<float> t, sampler s) { return t.sample(s, uv); }
[[visible]] float4 glass(float2 uv, texture2d<float> t, sampler s) { return float4(uv, 0, 1); }
vertex V v(uint i [[vertex_id]], visible_function_table<float2(uint)> places [[buffer(0)]]) {
    V o; o.uv = places[0](i); o.p = float4(o.uv, 0, 1); o.material = i & 1; return o;
}
fragment float4 f(V in [[stage_in]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]],
                  visible_function_table<float4(float2, texture2d<float>, sampler)> materials [[buffer(1)]]) {
    return materials[in.material](in.uv, t, s);
}
"""


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl", "slang"])
def test_graphics_stages_call_through_tables(tmp_path, target):
    code = translated(tmp_path, STAGES, target)
    record = json.loads(code.splitlines()[0].partition(": ")[2])
    assert record["tables"] == [
        {"entryPoint": "v", "name": "places", "functions": ["corner"]},
        {"entryPoint": "f", "name": "materials", "functions": ["brick", "glass"]},
    ]
    if target == "directx" and validators.available("hlsl"):
        for stage in ("vertex", "fragment"):
            verdict = validators.validate("hlsl", code, stage=stage)
            assert verdict.accepted, verdict.log


def test_parameters_may_be_called_read_and_write(tmp_path):
    """Before ``[[buffer(0)]]`` these words are names, though they give a texture's access elsewhere."""
    source = f"""{HEAD}
kernel void k(device float* write [[buffer(0)]], constant float& read [[buffer(1)]],
              uint sample [[thread_position_in_grid]]) {{
    write[sample] = read;
}}
"""
    for target in ("cgl", "metal", "vulkan"):
        translated(tmp_path, source, target)
    code = flat(translated(tmp_path, source, "metal"))
    assert (
        "device float* write [[buffer(0)]], constant float& read [[buffer(1)]]" in code
    )


@pytest.mark.parametrize(
    "target", ["directx", "opengl", "vulkan", "wgsl", "slang", "metal"]
)
def test_a_function_of_a_table_that_calls_itself_is_refused(tmp_path, target):
    """The kernel does not name the function, so that its loss would go unnoticed."""
    source = f"""{HEAD}
[[visible]] float half_of(float x, uint d) {{ return x / 2; }}
[[visible]] float again(float x, uint d) {{ return d == 0 ? x : again(x * 2, d - 1); }}
kernel void k(visible_function_table<float(float, uint)> t [[buffer(0)]], device float* o [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {{ o[i] = t[i](o[i], 1); }}
"""
    with pytest.raises(Exception, match="(?i)recursi"):
        translated(tmp_path, source, target)


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl", "slang"])
@pytest.mark.parametrize(
    "declaration, call",
    [
        ("constant Tables& all [[buffer(0)]]", "all.t[i](i)"),
        (
            "array<visible_function_table<float(uint)>, 2> all [[buffer(0)]]",
            "all[1][i](i)",
        ),
        ("constant Tables& all [[buffer(0)]]", "call(i, all.t)"),
    ],
    ids=["structure", "array", "argument"],
)
def test_a_table_in_a_structure_or_an_array_is_refused(
    tmp_path, target, declaration, call
):
    source = f"""{HEAD}
struct Tables {{ visible_function_table<float(uint)> t [[id(0)]]; }};
[[visible]] float leaf(uint l) {{ return l; }}
float call(uint i, visible_function_table<float(uint)> t) {{ return t[i](i); }}
kernel void k({declaration}, device float* o [[buffer(2)]], uint i [[thread_position_in_grid]]) {{
    o[i] = {call};
}}
"""
    with pytest.raises(FunctionTableCallError, match="a buffer of its own"):
        translated(tmp_path, source, target)


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl", "slang"])
def test_a_structure_with_a_table_that_nothing_uses_is_left_out(tmp_path, target):
    unused = "struct Unused { visible_function_table<float(uint)> t; };\n"
    source = SHADERS.replace("struct Light", unused + "struct Light", 1)
    assert "Unused" not in translated(tmp_path, source, target)


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
def test_a_project_reports_the_functions(tmp_path, target):
    (tmp_path / "k.metal").write_text(TWO)
    (tmp_path / "crosstl.toml").write_text(
        f'[project]\nsource_roots = ["."]\ntargets = ["{target}"]\noutput_dir = "out"\n'
    )
    report = translate_project(load_project_config(tmp_path), format_output=False)
    report.write_json(tmp_path / "report.json")
    manifest = build_runtime_artifact_manifest(tmp_path / "report.json")
    assert manifest["success"], manifest["diagnostics"]
    tables = [
        table
        for artifact in manifest["artifacts"]
        for table in artifact["hostInterface"]["functionTables"]
    ]
    assert tables == [
        {"entryPoint": "ints", "name": "ops", "functions": ["inc", "twice"]},
        {"entryPoint": "floats", "name": "ops", "functions": ["half_of"]},
    ]
