"""Geometry shaders in Metal output, which runs them as mesh functions.

A mesh threadgroup of one thread runs the shader once for one input primitive. It reads the primitive's vertices from
the buffer ``<entry>_input_points`` and writes the strips that the shader appends as a mesh.
"""

import re

import pytest

import crosstl
from crosstl.translator.codegen.metal_codegen import MetalCodeGen
from crosstl.translator.codegen.metal_geometry_stages import MetalGeometryError
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from crosstl.translator.semantics.hlsl_geometry_streams import (
    HlslGeometryStreamUnsupportedError,
)
from tests.metal_compiler import compile_where_available


def translate(tmp_path, source, name="shader.hlsl"):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    compile_where_available(tmp_path, code)
    return re.sub(r"\s+", " ", re.sub(r"\s*([*&])\s*", r"\1 ", code))


LAYERS = """
struct In { float4 pos : SV_Position; float3 n : NORMAL; };
struct Out { float4 pos : SV_Position; float3 n : NORMAL; uint face : SV_RenderTargetArrayIndex; };
cbuffer Faces : register(b0) { float4x4 views[6]; };
void emit(inout TriangleStream<Out> stream, In v, uint face) {
    Out o;
    o.pos = mul(views[face], v.pos);
    o.n = v.n;
    o.face = face;
    stream.Append(o);
}
[instance(6)]
[maxvertexcount(3)]
void main(triangle In input[3], uint face : SV_GSInstanceID, uint id : SV_PrimitiveID,
          inout TriangleStream<Out> stream) {
    if (id > 7)
        return;
    for (int i = 0; i < 3; i++)
        emit(stream, input[i], face);
}
"""


def test_a_mesh_threadgroup_runs_the_shader_for_one_primitive(tmp_path):
    code = translate(tmp_path, LAYERS)

    assert "[[mesh, max_total_threads_per_threadgroup(1)]] void geometry_main(" in code
    assert "uint3 group [[threadgroup_position_in_grid]]" in code
    assert "const device In* geometry_main_input_points [[buffer(1)]]" in code
    assert (
        "mesh<geometry_main_Vertex, geometry_main_Primitive, 3, 1, topology::triangle>"
        in code
    )
    # The layer belongs to a primitive, and the vertices keep the semantics that a fragment function reads.
    assert (
        "struct geometry_main_Vertex { float4 pos [[position]]; float3 n [[user(NORMAL0)]]; };"
        in code
    )
    assert (
        "struct geometry_main_Primitive { uint face [[render_target_array_index]]; };"
        in code
    )
    assert "struct In { float4 pos; float3 n; };" in code
    # The shader's instance and the primitive are the threadgroup's place.
    assert "geometry_main_invocation(points, group.x, group.y, strip, " in code
    # Functions that take the stream append to the strip, which the function that they call precedes.
    assert "void emit(thread geometry_main_Strip& stream, In v, uint face," in code
    assert code.index("void geometry_main_append(") < code.index("void emit(")


def test_points_get_a_size_and_the_other_topologies_none(tmp_path):
    source = """
struct V { float4 pos : SV_Position; float size : PSIZE; };
[maxvertexcount(2)]
void main(point V input[1], inout KIND<V> stream) { stream.Append(input[0]); stream.Append(input[0]); }
"""
    points = translate(tmp_path, source.replace("KIND", "PointStream"))
    lines = translate(tmp_path, source.replace("KIND", "LineStream"))

    assert "topology::point>" in points and "topology::line>" in lines
    assert points.count("[[point_size]]") == 1
    assert "[[point_size]]" not in lines


GLSL = """#version 450
layout(lines) in;
layout(line_strip, max_vertices = 4) out;
layout(location = 3) in vec2 second[];
layout(location = 1) in vec3 first[];
layout(location = 0) out vec3 colour;
void main() {
    for (int i = 0; i < gl_in.length(); ++i) {
        gl_Position = gl_in[i].gl_Position;
        gl_PointSize = gl_in[i].gl_PointSize;
        gl_Layer = gl_PrimitiveIDIn;
        colour = first[i] + second[i].xyx;
        EmitVertex();
    }
    EndPrimitive();
}
"""


def test_glsl_inputs_lie_by_location_in_the_buffer(tmp_path):
    code = translate(tmp_path, GLSL, "shader.geom")

    # The order of the buffers of Metal's tessellation kernels: by location, then the size and the position.
    assert re.search(
        r"struct GeometryInput \{ float3 first; float2 second; float \w+; float4 position; \};",
        code,
    ), code
    assert "float3 colour [[user(locn0)]];" in code
    assert "uint layer [[render_target_array_index]];" in code


STAGES = """
struct V { float4 pos : SV_Position; float4 colour : COLOR; };
[shader("vertex")] V VSMain(float4 p : POSITION) { V v; v.pos = p; v.colour = p; return v; }
[shader("geometry")] [maxvertexcount(4)]
void Dots(point V input[1], inout PointStream<V> stream) { stream.Append(input[0]); }
[shader("geometry")] [maxvertexcount(3)]
void Faces(triangle V input[3], inout TriangleStream<V> stream) {
    for (int i = 0; i < 3; i++) stream.Append(input[i]);
}
[shader("pixel")] float4 PSMain(V v) : SV_Target { return v.colour; }
"""


VIEWS = """#version 460
#extension GL_EXT_multiview : require
layout(points, invocations = 2) in;
layout(points, max_vertices = 1) out;
layout(location = 0) out vec4 parts[2][2];
float eye() { return float(gl_ViewIndex) * 0.1; }
void main() {
    parts[0][0] = parts[0][1] = parts[1][0] = vec4(1.0);
    parts[1][1] = vec4(gl_InvocationID);
    gl_Position = gl_in[0].gl_Position + vec4(eye(), 0.0, 0.0, 0.0);
    EmitVertex();
}
"""


def test_the_view_and_arrays_of_arrays(tmp_path):
    code = translate(tmp_path, VIEWS, "shader.geom")

    assert "uint view [[amplification_id]]" in code
    assert "float eye(uint viewIndex) { return float(int(viewIndex))* 0.1; }" in code
    # An output of a mesh is a vector.
    for index, part in enumerate(("0_0", "0_1", "1_0", "1_1")):
        assert f"float4 parts_{part} [[user(locn{index})]];" in code


LOOSE = """
shader Loose {
    struct Corner { vec4 position @ gl_Position; };
    struct Out { vec4 position @ gl_Position; float copy; };
    geometry {
        void main(triangle Corner input[3], inout TriangleStream<Out> stream, uint run @ gl_InvocationID)
            @maxvertexcount(3) {
            for (int i = 0; i < 3; i++) {
                Out o;
                o.position = input[i].position;
                o.copy = float(gl_InvocationID) + float(gl_PrimitiveIDIn);
                stream.Append(o);
            }
        }
    }
}
"""


def test_glsls_names_of_the_inputs_beside_a_stream(tmp_path):
    code = translate(tmp_path, LOOSE, "shader.cgl")

    assert "o.copy = float(run) + float(PrimitiveIDIn);" in code
    assert "geometry_main_invocation(points, strip, group.x, int(group.y));" in code


def test_a_function_that_reads_an_input_by_name_is_refused(tmp_path):
    source = LOOSE.replace(
        "        void main(",
        "        float run_of() { return float(gl_InvocationID); }\n        void main(",
    ).replace("float(gl_InvocationID) +", "run_of() +")
    with pytest.raises(MetalGeometryError) as raised:
        translate(tmp_path, source, "shader.cgl")
    assert raised.value.reason_code == "stage-input"


def test_a_library_keeps_each_of_its_geometry_shaders(tmp_path):
    code = translate(tmp_path, STAGES)

    assert re.search(r"\]\] void Dots\(", code) and re.search(
        r"\]\] void Faces\(", code
    )
    assert "vertex V VSMain(" in code and "fragment float4 PSMain(" in code
    # The vertex function's structure serves as the mesh's too.
    assert "mesh<V, void, 3, 1, topology::triangle>" in code


def test_crossgl_in_the_glsl_form_needs_no_other_pass():
    program = """
shader Pass {
    in vec3 inColor @location(0)[];
    out vec3 outColor @location(0);
    geometry {
        layout(points) in;
        layout(points, max_vertices = 1) out;
        void main() {
            outColor = inColor[0];
            gl_Position = gl_in[0].gl_Position;
            EmitVertex();
        }
    }
}
"""
    ast = Parser(Lexer(program).get_tokens()).parse()
    assert "mesh<geometry_main_Vertex, void, 1, 1," in MetalCodeGen().generate(ast)


STREAM = """
struct V {{ float4 pos : {position}; }};
[maxvertexcount({count})]
void main(triangle V input[3], inout TriangleStream<V> stream) {{ stream.Append(input[0]); }}
"""
SHARED = """
struct V { float4 pos : SV_Position; };
void emit(inout PointStream<V> s, V v) { s.Append(v); }
[shader("geometry")] [maxvertexcount(4)] void A(point V i[1], inout PointStream<V> s) { emit(s, i[0]); }
[shader("geometry")] [maxvertexcount(2)] void B(point V i[1], inout PointStream<V> s) { emit(s, i[0]); }
"""
SEVERAL = """
struct V { float4 pos : SV_Position; };
struct W { float4 at : POSITION; };
[maxvertexcount(2)]
void main(point V i[1], inout PointStream<V> s, inout PointStream<W> t) {
    W w; w.at = i[0].pos; s.Append(i[0]); t.Append(w);
}
"""


@pytest.mark.parametrize(
    ("source", "reason"),
    [
        (STREAM.format(position="SV_Position", count=300), "vertex-count"),
        (STREAM.format(position="POSITION", count=3), "position"),
        (SHARED, "shared-stream-function"),
        (SEVERAL, "multiple-streams"),
    ],
)
def test_what_one_mesh_cannot_hold_is_refused(tmp_path, source, reason):
    with pytest.raises(MetalGeometryError) as raised:
        translate(tmp_path, source)
    assert raised.value.reason_code == reason
    assert raised.value.code == "project.translate.metal-geometry-unsupported"
    assert "mesh function" in str(raised.value)


def test_a_glsl_form_that_cannot_be_read_is_refused_for_metal(tmp_path):
    source = GLSL.replace("gl_in[i].gl_PointSize", "gl_in[i].gl_Position.x").replace(
        "void main() {", "void main() { vec3 all[] = first;"
    )
    source = source.replace("max_vertices = 4", "max_vertices = 4, stream = 1")
    with pytest.raises(HlslGeometryStreamUnsupportedError) as raised:
        translate(tmp_path, source, "shader.geom")
    assert raised.value.target == "metal"
    assert raised.value.code == "project.translate.metal-geometry-stream-unsupported"
    assert "mesh function" in str(raised.value)
