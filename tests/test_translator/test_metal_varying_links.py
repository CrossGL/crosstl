"""Metal links a fragment input to the vertex output of its name or ``[[user(KEY)]]``, wherever the structures put it.

The other targets link by location. A member without one took the next location of its own structure, so a fragment
function whose structure orders its members differently, or omits one, read another member's values. See
:mod:`crosstl.translator.semantics.stage_varying_links`.
"""

import re
import struct
import subprocess

import pytest

import crosstl
from crosstl.translator.semantics import stage_varying_links
from tests.conformance import toolchains
from tests.kernel_value_helpers import vulkan_environment
from tests.test_translator.test_memory_pointers import _vulkan_runtime

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
VERTEX = """
vertex Out vs(uint i [[vertex_id]]) {
    const int2 corners[12] = {
        int2(0, 0), int2(1, 0), int2(0, 1), int2(0, 1), int2(1, 0), int2(1, 1),
        int2(1, 0), int2(1, 1), int2(2, 0), int2(2, 0), int2(1, 1), int2(2, 1)};
    Out o;
    o.uv = float2(corners[i]) * float2(0.5, 1.0);
    o.p = float4(o.uv * 2.0 - 1.0, 0.25, 1.0);
    o.normal = float3(o.uv.x + 10.0, o.uv.y + 20.0, 30.0);
    o.which = 7;
    o.shade = o.uv.x * 0.5 + 40.0;
    o.turn = float3x2(float2(50, 51), float2(52, 53), float2(54, 55));
    return o;
}
"""
BY_NAME = """
struct Out {
    float4 p [[position]]; float2 uv; float3 normal; int which [[flat]]; float3x2 turn; float shade;
};
struct In { float shade; float3 normal; float4 p [[position]]; float2 uv; };
struct Few { int which [[flat]]; float3x2 turn; };
"""
BY_KEY = """
struct Out {
    float4 p [[position]]; float2 uv [[user(place)]]; float3 normal [[user(locn5)]]; int which [[user(k), flat]];
    float3x2 turn; float shade [[user(shade)]];
};
struct In {
    float gray [[user(shade)]]; float3 up [[user(locn5)]]; float4 p [[position]]; float2 st [[user(place)]];
};
struct Few { int number [[user(k), flat]]; float3x2 turn; };
"""
FRAGMENTS = """
fragment float4 fs(In in [[stage_in]]) { return float4(in.uv, in.normal.y, in.shade); }
fragment float4 few(Few in [[stage_in]]) {
    return float4(in.which, in.turn[0].y, in.turn[1].x, in.turn[2].y);
}
"""
FORMS = {
    "name": HEADER + BY_NAME + VERTEX + FRAGMENTS,
    "key": (
        HEADER
        + BY_KEY
        + VERTEX
        + FRAGMENTS.replace("in.uv", "in.st")
        .replace("in.normal", "in.up")
        .replace("in.shade", "in.gray")
        .replace("in.which", "in.number")
    ),
}
TARGETS = ("vulkan", "opengl", "wgsl", "directx", "slang")
PIXELS = {
    "fs": lambda u, v: (u, v, v + 20.0, u * 0.5 + 40.0),
    "few": lambda u, v: (7.0, 51.0, 52.0, 55.0),
}


def _translated(tmp_path, source, target, entry_point=None):
    path = tmp_path / "shader.metal"
    path.write_text(source)
    return crosstl.translate(
        str(path), target, format_output=False, entry_point=entry_point
    )


def _run(name, *arguments):
    tool = toolchains.tool(name)
    if not tool.available:
        pytest.skip(tool.reason)
    result = subprocess.run(
        [*map(str, tool.command), *map(str, arguments)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _spirv(tmp_path, source, target, stage, entry):
    """The path of the SPIR-V of one stage of ``source``, whose entry point is called ``main``."""
    whole = target in ("directx", "opengl")
    code = _translated(tmp_path, source, target, None if whole else entry)
    module, text = tmp_path / f"{entry}.spv", tmp_path / f"{entry}.spvasm"
    if target == "vulkan":
        text.write_text(code)
    else:
        suffix = {"opengl": "glsl", "directx": "hlsl"}.get(target, target)
        written = tmp_path / f"{entry}.{suffix}"
        written.write_text(code)
        if target == "opengl":
            kind = {"vertex": "vert", "fragment": "frag"}[stage]
            index = "-Dgl_VertexID=gl_VertexIndex"
            _run("glslangValidator", "-V", index, "-S", kind, written, "-o", module)
        elif target == "directx":
            profile = {"vertex": "vs_6_0", "fragment": "ps_6_0"}[stage]
            # Direct3D links by semantic, DXC's SPIR-V by the order of the members.
            linked = r"[[vk::location(\2)]] \1"
            written.write_text(re.sub(r"(\S.*: TEXCOORD(\d+);)", linked, code))
            names = re.findall(r"^\S+ ((?:VS|PS)Main\w*)\(", code, re.M)
            name = next(name for name in names if name[:2].lower() == profile[:2])
            _run("dxc", "-spirv", "-T", profile, "-E", name, written, "-Fo", module)
        elif target == "slang":
            arguments = ("-target", "spirv", "-entry", entry, "-stage", stage)
            _run("slangc", written, *arguments, "-o", module)
        else:
            _run("naga", written, module)
        _run("spirv-dis", module, "-o", text)
    named = re.sub(r'(OpEntryPoint \w+ %\S+ )"[^"]*"', r'\1"main"', text.read_text())
    text.write_text(named)
    _run("spirv-as", "--target-env", "vulkan1.1", text, "-o", module)
    _run("spirv-val", "--target-env", "vulkan1.1", module)
    return module


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("fragment", sorted(PIXELS))
@pytest.mark.parametrize("form", sorted(FORMS))
def test_fragments_read_the_members_metal_links(tmp_path, form, fragment, target):
    environment = _vulkan_runtime()
    if environment is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    source = FORMS[form]
    if target in ("opengl", "directx"):  # GLSL has one fragment function in a program.
        parts = source.split("fragment float4 ")
        source = parts[0] + "".join(
            f"fragment float4 {part}"
            for part in parts[1:]
            if part.startswith(f"{fragment}(")
        )
    modules = [
        _spirv(tmp_path, source, target, "vertex", "vs"),
        _spirv(tmp_path, source, target, "fragment", fragment),
    ]
    image = tmp_path / "pixels.bin"
    result = subprocess.run(
        [environment["CROSSTL_CONFORMANCE_VKRUN"], "--draw", *modules, "main", image],
        env=vulkan_environment(environment),
        capture_output=True,
        text=True,
    )
    assert result.stdout.startswith("ok"), result.stdout + result.stderr
    # naga turns the image over: WebGPU's y axis points up.
    rows = range(3, -1, -1) if target == "wgsl" else range(4)
    expected = [
        value
        for y in rows
        for x in range(4)
        for value in PIXELS[fragment]((x + 0.5) / 4, (y + 0.5) / 4)
    ]
    pixels = struct.unpack("<64f", image.read_bytes())
    assert pixels == pytest.approx(expected, abs=1e-4)


MESH = """
struct Corner {{ float4 position [[position]]; {corner} }};
struct Face {{ {face} }};
{inputs}
[[mesh]] void grid(mesh<Corner, Face, 3, 1, topology::triangle> output, uint i [[thread_index_in_threadgroup]]) {{
    output.set_primitive_count(1);
    Corner corner;
    corner.position = float4(i & 1, i >> 1, 0, 1);
    corner.{second} = float2(i);
    corner.normal = float3(i);
    output.set_vertex(i, corner);
    output.set_index(i, i);
    Face face;
    face.shade = 1;
    face.color = 1;
    output.set_primitive(0, face);
}}
fragment float4 pixel(Inputs in [[stage_in]]) {{ return {value}; }}
"""
NESTED = MESH.format(
    corner="float3 normal; float2 uv;",
    face="float4 color; float shade;",
    inputs="struct Inputs { Face face; Corner corner; };",
    second="uv",
    value="float4(in.corner.normal, in.corner.uv.x) * in.face.color + in.face.shade",
)
ONLY_FACE = NESTED.replace("Face face; Corner corner;", "Face face;").replace(
    "float4(in.corner.normal, in.corner.uv.x) * ", ""
)
KEYED = MESH.format(
    corner="float3 normal [[user(locn4)]]; float2 uv [[user(locn1_2)]];",
    face="float4 color [[user(locn2)]]; float shade [[user(gain)]];",
    inputs="struct Inputs { float gain [[user(gain)]]; float3 n [[user(locn4)]]; float2 t [[user(locn1_2)]]; };",
    second="uv",
    value="float4(in.n, in.t.x) + in.gain",
)


def _spirv_locations(code, direction):
    """The last word of each user varying's name, with its location and component."""
    names = dict(re.findall(r'^OpName (%\S+) "(\w+)"', code, re.M))
    locations = dict(re.findall(r"^OpDecorate (%\S+) Location (\d+)", code, re.M))
    components = dict(re.findall(r"^OpDecorate (%\S+) Component (\d+)", code, re.M))
    variables = re.findall(rf"^(%\S+) = OpVariable %\S+ {direction}\b", code, re.M)
    return {
        names[variable].rsplit("_", 1)[-1]: (
            int(locations[variable]),
            int(components.get(variable, 0)),
        )
        for variable in variables
        if variable in locations
    }


@pytest.mark.parametrize(
    ("source", "written", "read"),
    [
        (
            NESTED,
            {"normal": (0, 0), "uv": (1, 0), "color": (2, 0), "shade": (3, 0)},
            {"normal": (0, 0), "uv": (1, 0), "color": (2, 0), "shade": (3, 0)},
        ),
        (
            ONLY_FACE,
            {"normal": (0, 0), "uv": (1, 0), "color": (2, 0), "shade": (3, 0)},
            {"color": (2, 0), "shade": (3, 0)},
        ),
        (
            KEYED,
            {"normal": (4, 0), "uv": (1, 2), "color": (2, 0), "shade": (0, 0)},
            {"gain": (0, 0), "n": (4, 0), "t": (1, 2)},
        ),
    ],
    ids=["nested", "only-face", "keyed"],
)
def test_fragments_read_the_members_of_mesh_outputs(tmp_path, source, written, read):
    source = HEADER + source
    for entry, direction, expected in (
        ("grid", "Output", written),
        ("pixel", "Input", read),
    ):
        code = _translated(tmp_path, source, "vulkan", entry)
        assert _spirv_locations(code, direction) == expected
    code = _translated(tmp_path, source, "directx")
    found = {}
    for name, location in re.findall(r"(\w+): TEXCOORD(\d+);", code):
        found.setdefault(name, set()).add(int(location))
    # A value that starts inside of a location becomes part of a vector for all of it.
    places = {
        f"cgl_location_{location}" if component else name: {location}
        for name, (location, component) in {**written, **read}.items()
    }
    assert found == places
    code = _translated(tmp_path, source, "wgsl")
    for location, name in re.findall(r"@location\((\d+)\) (\w+): \w+[<,]", code):
        assert {int(location)} == places[name]


def test_programs_whose_stages_agree_state_no_location(tmp_path):
    source = HEADER + BY_NAME.replace("float shade; float3 normal; ", "") + VERTEX
    source += "fragment float4 fs(Out in [[stage_in]]) { return float4(in.uv, in.normal.y, in.shade); }"
    code = _translated(tmp_path, source, "slang")
    assert "vk::location" not in code


def test_a_key_is_a_slang_semantic(tmp_path):
    source = HEADER + BY_KEY.replace("locn5", "up") + VERTEX
    code = _translated(tmp_path, source, "slang")
    assert re.search(r"float2 uv : place;", code), code
    assert re.search(r"float3 normal : up;", code), code
    assert ": user" not in code


CROSSGL = """
shader linked {
    struct Written { vec4 position @gl_Position; vec2 uv; vec3 normal; mat3 turn; float shade; };
    struct Read { float shade; vec3 normal; };
    vertex {
        Written main(uint i @gl_VertexID) {
            Written o;
            o.position = vec4(float(i));
            o.uv = vec2(1.0);
            o.normal = vec3(2.0);
            o.turn = mat3(1.0);
            o.shade = 3.0;
            return o;
        }
    }
    fragment { vec4 main(Read i) @gl_FragColor { return vec4(i.normal, i.shade); } }
}
"""


def _crossgl(tmp_path, source, target):
    path = tmp_path / "shader.cgl"
    path.write_text(source)
    return crosstl.translate(str(path), target, format_output=False)


def test_crossgl_links_by_name_too(tmp_path):
    code = _crossgl(tmp_path, CROSSGL, "wgsl")
    found = {}
    for location, name in re.findall(r"@location\((\d+)\) (\w+):", code):
        found.setdefault(name, set()).add(int(location))
    assert {name: found[name] for name in ("uv", "normal", "shade")} == {
        "uv": {0},
        "normal": {1},
        "shade": {5},
    }


@pytest.mark.parametrize("graphics", [False, True])
def test_a_compute_selection_only_looks_up_varying_structs_for_graphics(
    tmp_path, monkeypatch, graphics
):
    kernels = """
        int inc(int x) { return x + 1; }
        compute { @stage_entry void first() { int x = inc(41); } }
        compute { @stage_entry void other() { int x = inc(19); } }
        compute { @stage_entry void more() { int x = inc(3); } }
    """
    source = CROSSGL if graphics else "shader linked {}"
    path = tmp_path / "mixed.cgl"
    path.write_text(source.replace("shader linked {", "shader linked {" + kernels))
    scans = []
    find = stage_varying_links.iter_structs

    def count(program):
        scans.append(program)
        return find(program)

    monkeypatch.setattr(stage_varying_links, "iter_structs", count)
    code = crosstl.translate(
        str(path), "wgsl", entry_point="first", format_output=False
    )
    assert "inc(41)" in code and "inc(19)" not in code and "inc(3)" not in code
    if graphics:
        assert len(scans) <= 2
        for name, location in (("normal", 1), ("shade", 5)):
            assert len(re.findall(rf"@location\({location}\) {name}:", code)) == 2
    else:
        assert not scans


def test_semantics_and_vertex_inputs_keep_their_locations(tmp_path):
    source = CROSSGL.replace("float shade; }", "float shade @TexCoord1; }")
    source = source.replace(
        "float shade; vec3 normal;", "vec3 normal; float gain @TexCoord1;"
    )
    source = source.replace("i.shade", "i.gain")
    code = _crossgl(tmp_path, source, "wgsl")
    assert re.findall(r"@location\((\d+)\) (?:shade|gain):", code) == ["6", "6"]
    # The host binds the members of a structure that is a vertex input as well.
    source = CROSSGL.replace("uint i @gl_VertexID", "Written w, uint i @gl_VertexID")
    code = _crossgl(tmp_path, source, "wgsl")
    assert re.findall(r"@location\((\d+)\) shade:", code) == ["6", "5", "5"]


IMPLIED = """
shader Implied {
    struct VOut { vec4 clip_position; vec3 a; vec2 uv; };
    struct FIn { vec2 uv; };
    vertex {
        VOut main(uint i @ gl_VertexID) {
            VOut o; o.clip_position = vec4(float(i)); o.a = vec3(1.0); o.uv = vec2(2.0); return o;
        }
    }
    fragment { vec4 main(FIn v) @ gl_FragColor { return vec4(v.uv, 0.0, 1.0); } }
}
"""


def test_a_position_known_by_its_name_stays_one(tmp_path):
    code = _crossgl(tmp_path, IMPLIED, "wgsl")
    assert "@builtin(position) clip_position: vec4<f32>" in code
    assert re.findall(r"@location\((\d)\) (\w+):", code)[:3] == [
        ("0", "a"),
        ("1", "uv"),
        ("1", "uv"),
    ]
    assert "gl_Position = " in _crossgl(tmp_path, IMPLIED, "opengl")
    assert "BuiltIn Position" in _crossgl(tmp_path, IMPLIED, "vulkan")


GEOMETRY = """
shader linked {
    struct V { vec4 position @ gl_Position; vec2 a; vec3 b; };
    struct G { vec3 b; vec4 position @ gl_Position; };
    struct P { vec3 b; };
    vertex { V main(uint i @ gl_VertexID) { V o; o.position = vec4(0.0); o.a = vec2(1.0); o.b = vec3(2.0); return o; } }
    geometry {
        @ maxvertexcount(3)
        void main(triangle V v[3], inout TriangleStream<G> s) {
            for (int i = 0; i < 3; i++) { G g; g.b = v[i].b; g.position = v[i].position; s.Append(g); }
        }
    }
    fragment { vec4 main(P p) @ gl_FragColor { return vec4(p.b, 1.0); } }
}
"""


def test_a_geometry_stage_links_the_stages_around_it(tmp_path):
    """The fragment stage reads what the geometry stage writes, not the vertex stage's member of the same name."""
    source = tmp_path / "linked.cgl"
    source.write_text(GEOMETRY)
    program = crosstl.translate(str(source), "vulkan")
    written = re.findall(r"OpDecorate (%\S+) Location (\d+)", program)
    stages = re.findall(r"OpEntryPoint (\w+) \S+ \"[^\"]*\" (.*)", program)
    located = {
        stage: sorted(int(n) for name, n in written if name in names.split())
        for stage, names in stages
    }
    # Each of ``a`` and ``b`` has one location in the program. The colour of the fragment stage is at 0.
    assert located == {"Vertex": [0, 1], "Geometry": [1, 1], "Fragment": [0, 1]}
