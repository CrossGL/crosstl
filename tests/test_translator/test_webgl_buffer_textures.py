"""WebGL output reads storage buffers from textures of 32-bit words, and holds 64-bit integers in two words."""

import json
import os
import struct
import subprocess
import sys

import pytest

import crosstl
from crosstl.translator.codegen.glsl_refusals import WebGLLoweringRefused
from tests.conformance import runtimes
from tests.test_translator.test_wide_integers import EXPRESSIONS, VALUES
from tools.coverage import validators

HEAD = "#include <metal_stdlib>\nusing namespace metal;\n"
ROWS = HEAD + """
struct Row { packed_float3 a; uchar4 b; half2 c; short2 d; bool e; float3 f; int g; float2x2 m; ushort h[3]; };
static float2 middle(const device Row* rows, uint i) { return rows[i].f.yz; }
fragment float4 fs(float4 p [[position]], const device Row* rows [[buffer(0)]], constant float* scale [[buffer(1)]],
                   const device packed_uchar3* bytes [[buffer(2)]], constant uint& part [[buffer(3)]]) {
    uint i = uint(p.x);
    const device Row* row = rows + i;
    float4 r = float4(float3(row->a), scale[i]);
    if (part == 1u) { r = float4(row->b); }
    if (part == 2u) { r = float4(float2(row->c), float2(row->d)); }
    if (part == 3u) { r = float4(row->e ? 1.0 : 0.0, row->f.x, middle(rows, i)); }
    if (part == 4u) { r = float4(row->g, row->m[1], row->h[i % 3u]); }
    if (part == 5u) { r = float4(float3(uchar3(bytes[i])), row->m[i % 2u].y); }
    return r;
}
"""
VERTICES = HEAD + """
struct Vertex { packed_float3 position; uchar4 colour; float2 uv; };
struct Instance { float4x4 model; float3 tint; };
struct Out { float4 position [[position]]; float4 colour; float2 uv; };
constexpr sampler linear(filter::linear, mip_filter::linear, address::repeat);
vertex Out vs(uint id [[vertex_id]], uint copy [[instance_id]], device Vertex* vertices [[buffer(0)]],
              constant Instance* instances [[buffer(1)]]) {
    Out o;
    Vertex v = vertices[id];
    o.position = instances[copy].model * float4(float3(v.position), 1);
    o.colour = float4(v.colour) / 255.0 * float4(instances[copy].tint, 1);
    o.uv = (o.position.xy + 1) * v.uv;
    return o;
}
fragment float4 fs(Out in [[stage_in]], texture2d<float> t [[texture(0)]]) { return t.sample(linear, in.uv) * in.colour; }
"""
# Draws one row of pixels with a fragment shader, and prints the 32-bit words of their colours.
RUN = """
import json, moderngl, struct, sys
job = json.load(sys.stdin)
context = moderngl.create_standalone_context(require=430, backend="egl")
VERTEX = '''#version 300 es
void main() { gl_Position = vec4(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0, 0.0, 1.0); }
'''
program = context.program(vertex_shader=VERTEX, fragment_shader=job["code"])
kept = []
for unit, (name, data) in enumerate(job["buffers"].items()):
    words, width = bytes.fromhex(data), job["width"]
    height = (len(words) // 4 + width - 1) // width
    texture = context.texture((width, height), 1, words.ljust(4 * width * height, bytes(1)), dtype="u4")
    texture.filter = (moderngl.NEAREST, moderngl.NEAREST)
    texture.use(unit)
    program[name].value = unit
    kept.append(texture)
for name, value in job.get("blocks", {}).items():
    block = context.buffer(struct.pack("4I", value, 0, 0, 0))
    block.bind_to_uniform_block(0)
    program[name].binding = 0
    kept.append(block)
for name, value in job.get("lengths", {}).items():
    program[name].value = value
target = context.framebuffer([context.renderbuffer((job["pixels"], 1), 4, dtype=job["format"])])
target.use()
context.vertex_array(program, []).render(moderngl.TRIANGLES, 3)
print(target.read(components=4, dtype=job["format"]).hex())
"""


def translate(tmp_path, source, name="probe.metal", **options):
    path = tmp_path / name
    path.write_text(source)
    return crosstl.translate(str(path), backend="webgl", format_output=False, **options)


def header(code):
    prefix = "// crosstl-buffer-textures: "
    lines = [line for line in code.splitlines() if line.startswith(prefix)]
    if not lines:
        return []
    record = json.loads(lines[0][len(prefix) :])
    assert record["format"] == "R32UI" and record["schemaVersion"] == 1
    return record["textures"]


def records(code):
    """The stride of each uniform."""
    return {item["uniform"]: item["stride"] for item in header(code)}


def contract(code):
    """The buffer of each uniform."""
    return {item["uniform"]: item["buffer"] for item in header(code)}


def accepted(code, stage="fragment"):
    if validators.available("webgl"):
        verdict = validators.validate("webgl", code, stage)
        assert verdict.accepted, verdict.log + code


def draw(job):
    runtime = runtimes.provision("opengl-llvmpipe")
    if not runtime.available or runtime.mode != "host":
        pytest.skip(runtime.reason or "Mesa llvmpipe with moderngl is not available")
    result = subprocess.run(
        [sys.executable, "-c", RUN],
        input=json.dumps(job),
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, **dict(runtime.env)},
    )
    assert result.returncode == 0, result.stderr + job["code"]
    return bytes.fromhex(result.stdout)


def rows(count):
    """The bytes of ``count`` rows in Metal's layout, and their values by part."""
    data, values = b"", {part: [] for part in range(6)}
    scale = [0.5 * i - 1 for i in range(count)]
    packed = [((7 * i) % 256, 255 - i, 3 * i) for i in range(count)]
    for i in range(count):
        a, b = (i + 0.5, -i, 3.25 * i), (i, 200 + i, 255, 0)
        c, d = (0.5 * i, -2.0), (-i - 1, 32767 - i)
        f, g, m = (i, 2.5, -1.5 * i), -100000 * i, (1.0, i, 7.5, -i)
        h = (65535, i, 300 + i)
        row = struct.pack("<3f4B2e2h?", *a, *b, *c, *d, i % 2 == 1).ljust(32, b"\xaa")
        row += struct.pack("<3f4xi4x4f3H", *f, g, *m, *h)
        data += row.ljust(80, b"\xaa")
        values[0].append((*a, scale[i]))
        values[1].append(b)
        values[2].append((*c, *d))
        values[3].append((i % 2, f[0], f[1], f[2]))
        values[4].append((g, m[2], m[3], h[i % 3]))
        values[5].append((*packed[i], m[2 * (i % 2) + 1]))
    return data, scale, packed, values


@pytest.mark.parametrize("width", (5, 64))
def test_every_member_is_read_at_the_bytes_of_the_source(tmp_path, width):
    code = translate(tmp_path, ROWS)
    assert records(code) == {"bytes": 3, "rows": 80, "scale": 4}
    accepted(code)
    count = 12
    data, scale, packed, values = rows(count)
    block = next(
        line.split()[2]
        for line in code.splitlines()
        if line.startswith("layout(std140) uniform")
    )
    job = {
        "code": code,
        "width": width,
        "pixels": count,
        "format": "f4",
        "buffers": {
            "rows": data.hex(),
            "scale": struct.pack(f"<{count}f", *scale).hex(),
            "bytes": b"".join(bytes(item) for item in packed).ljust(36).hex(),
        },
    }
    for part, expected in values.items():
        drawn = draw({**job, "blocks": {block: part}})
        found = list(struct.iter_unpack("<4f", drawn))
        assert found == [tuple(map(float, row)) for row in expected], part


def test_a_vertex_function_reads_its_vertices(tmp_path):
    code = translate(tmp_path, VERTICES)
    assert records(code) == {"instances": 80, "vertices": 24}
    assert "crosstl-fixed-samplers" in code
    for stage in ("vertex", "fragment"):
        accepted(translate(tmp_path, VERTICES, entry_point=stage[0] + "s"), stage)
    fragment = translate(tmp_path, VERTICES, entry_point="fs")
    assert records(fragment) == {} and "crossgl_buffer_word" not in fragment


def test_hlsl_and_glsl_buffers(tmp_path):
    hlsl = """
struct Light { float3 position; float radius; uint kind; };
StructuredBuffer<Light> lights : register(t0); ByteAddressBuffer raw : register(t1);
float4 main(float4 p : SV_Position, nointerpolation uint i : INDEX) : SV_Target {
    return float4(lights[i].position, lights[i].radius) * lights[i + 1].kind + raw.Load(4 * i);
}
"""
    code = translate(tmp_path, hlsl, "probe.hlsl")
    assert records(code) == {"lights": 20, "raw": 4}
    accepted(code)


def test_glsl_blocks(tmp_path):
    glsl = """#version 450
struct Light { vec3 place; float radius; ivec2 kind; };
layout(std430, binding = 0) readonly buffer Lights { Light lights[]; };
layout(std430, binding = 1) readonly buffer Mixed { uint count; vec4 base; float weight[]; } mixed_;
layout(std430, binding = 2) buffer Plain { vec4 v[]; } plain;
layout(location = 0) out vec4 colour;
void main() {
    int i = int(gl_FragCoord.x);
    colour = vec4(lights[i].place, lights[i].kind.y) + mixed_.base * mixed_.weight[i] + plain.v[i] + mixed_.count;
}
"""
    code = translate(tmp_path, glsl, "probe.frag")
    strides = records(code)
    assert sorted(strides.values()) == [4, 16, 32, 32]
    accepted(code)
    count = 3
    lights = b"".join(
        struct.pack("<4f2i8x", i, 2 * i, 3 * i, -1.0, 7, 10 * i) for i in range(count)
    )
    mixed = struct.pack("<I12x4f3f", 5, 1.0, 2.0, 3.0, 4.0, 0.5, 1.5, -2.0)
    plain = struct.pack("<12f", *range(12))
    data = {"plain": plain, "mixed_": mixed}
    drawn = draw(
        {
            "code": code,
            "width": 4,
            "pixels": count,
            "format": "f4",
            "buffers": {
                name: data.get(contract(code)[name], lights).hex() for name in strides
            },
        }
    )
    expected = [
        tuple(
            float(place + base * weight + 4 * i + lane + 5)
            for lane, (place, base) in enumerate(
                zip((i, 2 * i, 3 * i, 10 * i), (1, 2, 3, 4))
            )
        )
        for i, weight in enumerate((0.5, 1.5, -2.0))
    ]
    assert list(struct.iter_unpack("<4f", drawn)) == expected


def test_the_host_gives_the_length_of_a_buffer(tmp_path):
    glsl = """#version 450
struct Light { vec4 place; vec3 colour; float radius; };
layout(std140, binding = 3) readonly buffer Lights { Light lights[]; };
layout(std430, binding = 1) readonly buffer Tail { vec2 first; float w[]; } tail;
layout(location = 0) out vec4 colour;
void main() {
    colour = vec4(lights.length(), tail.w.length(), 0, tail.first.y);
    for (int i = 0; i < lights.length(); ++i) colour.z += lights[i].radius;
}
"""
    code = translate(tmp_path, glsl, "probe.frag")
    accepted(code)
    data = {32: struct.pack("<24f", *range(24)), 8: struct.pack("<5f", 1, 2, 3, 4, 5)}
    data[4] = data[8]
    # Only the length of the tail is read, so it has no texture.
    textures = {item["uniform"]: item for item in header(code) if "uniform" in item}
    assert {item["stride"] for item in header(code)} == {32, 8, 4}
    drawn = draw(
        {
            "code": code,
            "width": 7,
            "pixels": 1,
            "format": "f4",
            "buffers": {
                name: data[item["stride"]].hex() for name, item in textures.items()
            },
            "lengths": {
                item["length"]: len(data[item["stride"]]) // item["stride"]
                for item in header(code)
                if "length" in item
            },
        }
    )
    assert struct.unpack("<4f", drawn) == (3.0, 3.0, 7.0 + 15.0 + 23.0, 2.0)


def test_hlsl_dimensions(tmp_path):
    hlsl = """
StructuredBuffer<float4> lights : register(t0);
float4 main(float4 p : SV_Position) : SV_Target {
    uint n, s;
    lights.GetDimensions(n, s);
    return lights[n - 1] * s;
}
"""
    code = translate(tmp_path, hlsl, "probe.hlsl")
    assert header(code)[0]["length"] == "lights_length"
    assert "uniform uint lights_length;" in code and "n = lights_length;" in code
    assert "cgl_rule_udiv" not in code
    accepted(code)


def test_a_std140_block_with_another_layout_is_refused(tmp_path):
    glsl = """#version 450
layout(std140, binding = 0) readonly buffer B { float v[]; };
layout(location = 0) out vec4 colour;
void main() { colour = vec4(v[1]); }
"""
    with pytest.raises(WebGLLoweringRefused, match="buffer block resource"):
        translate(tmp_path, glsl, "probe.frag")


@pytest.mark.parametrize(
    "source",
    (
        "fragment float4 f(float4 p [[position]], device float4* b [[buffer(0)]]) { b[1] = p; return b[0]; }",
        "fragment float4 f(float4 p [[position]], device atomic_uint* b [[buffer(0)]]) "
        "{ return atomic_fetch_add_explicit(b, 1u, memory_order_relaxed); }",
    ),
)
def test_a_written_buffer_is_refused(tmp_path, source):
    with pytest.raises(WebGLLoweringRefused, match="storage buffer resource 'b'"):
        translate(tmp_path, HEAD + source)


def test_64_bit_integers(tmp_path):
    count = len(EXPRESSIONS)
    body = "".join(
        f"    if (at == {index}u) {{ r = ulong({text}); }}\n"
        for index, text in enumerate(EXPRESSIONS)
    )
    source = f"""{HEAD}
constant ulong pairs = sizeof(ulong4) / sizeof(ulong2);
constant ulong step = pairs * 1;
fragment uint4 fs(float4 p [[position]], const device ulong* in [[buffer(0)]]) {{
    uint pixel = uint(p.x);
    uint at = pixel % {count}u;
    ulong a = in[pixel / {count}u * step];
    ulong b = in[pixel / {count}u * 2u + 1u];
    long s = long(a);
    long t = long(b);
    uint n = 37;
    ulong r = 0;
{body}    return uint4(uint(r), uint(r >> 32), 0u, 0u);
}}
"""
    code = translate(tmp_path, source)
    accepted(code)
    words = struct.pack(f"<{2 * len(VALUES)}Q", *(v for pair in VALUES for v in pair))
    drawn = draw(
        {
            "code": code,
            "width": 3,
            "pixels": count * len(VALUES),
            "format": "u4",
            "buffers": {"in_": words.hex()},
        }
    )
    found = [low for low, _zero in struct.iter_unpack("<QQ", drawn)]
    signed = [v - (1 << 64) if v >> 63 else v for pair in VALUES for v in pair]
    for case, (a, b) in enumerate(VALUES):
        s, t = signed[2 * case : 2 * case + 2]
        for index, (text, expected) in enumerate(EXPRESSIONS.items()):
            wanted = expected(a, b, s, t) & ((1 << 64) - 1)
            assert found[case * count + index] == wanted, (text, hex(a), hex(b))


def test_wgsl_constants_computed_from_sizes_and_other_constants(tmp_path):
    source = f"""{HEAD}
constant float2 table[] = {{ {{1, 2}}, {{3, 4}}, {{5, 6}} }};
constant size_t length = sizeof(table) / sizeof(table[0]);
constant size_t all = length * 2 - 1;
fragment float4 fs(float4 p [[position]]) {{
    float4 r = 0;
    for (uint i = 0; i < length; ++i) {{ r.xy += table[i]; }}
    return r + float(all);
}}
"""
    path = tmp_path / "probe.metal"
    path.write_text(source)
    wgsl = crosstl.translate(str(path), backend="wgsl", format_output=False)
    assert "const length_: vec2<u32> = vec2<u32>(3u, 0u);" in wgsl.replace(
        "const length:", "const length_:"
    )
    assert "vec2<u32>(5u, 0u);" in wgsl


@pytest.mark.parametrize("backend", ("opengl", "webgl"))
def test_an_output_keeps_the_type_of_its_members(tmp_path, backend):
    # Two structures have a member called position, of different types.
    source = f"""{HEAD}
struct Vertex {{ float2 position; }};
struct Out {{ float4 position [[position]]; float2 uv; }};
vertex Out vs(const device Vertex* v [[buffer(0)]], uint id [[vertex_id]]) {{
    Out o;
    o.position = float4(v[id].position, 0, 1);
    o.uv = (o.position.xy + 1) * .5;
    return o;
}}
"""
    path = tmp_path / "probe.metal"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    one = {"opengl": "1", "webgl": "1.0"}[backend]
    assert f"uv = ((gl_Position.xy + {one}) * 0.5);" in code
