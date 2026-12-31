"""HLSL's Process*TessFactors* functions in targets without them."""

import math
import struct

import pytest

import crosstl
from crosstl.translator import ast as A
from crosstl.translator import parse
from crosstl.translator.refusals import TargetRefusal
from crosstl.translator.semantics import apply_rule_carrying, tessellation_factors
from tests.test_translator.test_memory_views import _results
from tools.coverage import validators

LANGUAGES = {"opengl": "glsl", "vulkan": "spirv"}
HULL = """struct V { float4 p : POSITION; };
struct C { float e[4] : SV_TessFactor; float i[2] : SV_InsideTessFactor; };
C pc(InputPatch<V, 4> ip) {
    C c; float4 edges; float2 inside, exact; float one, two; float3 three;
    float4 raw = float4(ip[0].p.x, 2, 3, 4);
    ProcessQuadTessFactorsMin(raw, 0.5, edges, inside, exact);
    Process2DQuadTessFactorsAvg(raw, float2(0.5, 1), edges, inside, exact);
    ProcessTriTessFactorsMax(raw.xyz, 0.5, three, one, two);
    ProcessIsolineTessFactors(one, two, one, two);
    c.e[0] = edges.x; c.e[1] = one; c.e[2] = two; c.e[3] = three.z; c.i[0] = inside.x; c.i[1] = exact.y;
    return c;
}
[domain("quad")][partitioning("PARTITIONING")][outputtopology("triangle_cw")][outputcontrolpoints(4)]
[patchconstantfunc("pc")] V main(InputPatch<V, 4> ip, uint i : SV_OutputControlPointID) { return ip[i]; }
"""


@pytest.mark.parametrize("partitioning", sorted(tessellation_factors._RANGES))
@pytest.mark.parametrize("target", ["opengl", "vulkan", "metal"])
def test_a_hull_shader_corrects_its_factors(tmp_path, target, partitioning):
    if (target, partitioning) == ("vulkan", "pow2"):
        pytest.skip("Vulkan has no spacing in powers of two")
    path = tmp_path / "hull.hlsl"
    path.write_text(HULL.replace("PARTITIONING", partitioning), encoding="utf-8")
    code = crosstl.translate(str(path), target)
    language = LANGUAGES.get(target, target)
    if not validators.missing(language):
        result = validators.validate(language, code, "tessellation-control")
        assert result.accepted, result.log + code


def _run(tmp_path, partitioning, name, parameters, call):
    """The edge factors, inside factors and exact inside factors of a ``call``, on Vulkan."""
    texts = [
        *tessellation_factors._shared_texts(partitioning).values(),
        tessellation_factors._definition(name, partitioning),
    ]
    source = "shader main {\n" + "\n".join(texts) + f"""
    RWStructuredBuffer<float> o @binding(0);
    compute {{
        layout(local_size_x = 1) in;
        void main() {{
            {parameters}
            {tessellation_factors._OUT_PREFIX}{name}({call});
            vec4 rest = vec4(inside, exact);
            for (int i = 0; i < 4; i++) {{ o[i] = edges[i]; o[i + 4] = rest[i]; }}
        }}
    }}
}}"""
    (words,) = _results(tmp_path, "vulkan", source, ".cgl", [[0] * 8])
    values = struct.unpack("<8f", struct.pack("<8I", *words))
    assert not any(math.isnan(value) for value in values)
    return list(values[:4]), list(values[4:6]), list(values[6:8])


@pytest.mark.parametrize(
    "partitioning, edges, inside",
    [
        ("integer", [1, 5, 64, 16], 11),
        ("pow2", [1, 8, 64, 16], 16),
        ("fractional_even", [2, 4.5, 64, 16], 10.63125),
        ("fractional_odd", [1, 4.5, 63, 16], 10.63125),
    ],
)
def test_quad_average(tmp_path, partitioning, edges, inside):
    # The average keeps 100 for the third edge: (1 + 4.5 + 100 + 16) / 4 is 30.375, and 0.35 of it 10.63125.
    parameters = (
        "vec4 edges; vec2 inside; vec2 exact; vec4 raw = vec4(-3.0, 4.5, 100.0, 16.0);"
    )
    got = _run(
        tmp_path,
        partitioning,
        "ProcessQuadTessFactorsAvg",
        parameters,
        "raw, 0.35, edges, inside, exact",
    )
    assert got[0] == edges
    assert got[1] == pytest.approx([inside, inside])
    assert got[2] == pytest.approx([10.63125, 10.63125])


def test_the_axes_of_a_quad_stay_equal_below_three(tmp_path):
    # Fractional odd factors: 0.1 of 8 is clamped to 1, below 3, and becomes the unscaled average up to 3.
    parameters = (
        "vec4 edges; vec2 inside; vec2 exact; vec4 raw = vec4(2.0, 2.5, 8.0, 8.0);"
    )
    _edges, inside, _exact = _run(
        tmp_path,
        "fractional_odd",
        "Process2DQuadTessFactorsAvg",
        parameters,
        "raw, vec2(1.0, 0.1), edges, inside, exact",
    )
    # The second axis reaches 3 and the first, 2.25, takes the greater one.
    assert inside == [3.0, 3.0]


def _hull(name, partitioning, *helpers):
    kind = A.ShaderStage.TESSELLATION_CONTROL
    entry = A.FunctionNode(
        name,
        A.PrimitiveType("void"),
        [],
        A.BlockNode([]),
        attributes=[A.AttributeNode("partitioning", [A.IdentifierNode(partitioning)])],
    )
    return A.StageNode(kind, entry, local_functions=list(helpers))


@pytest.mark.parametrize("entries", [("first",), ("first", "second")])
def test_a_shared_hull_helper_rewrites_its_factor_call_once(entries):
    program = parse("""
        shader main {
            float factors(float detail) {
                float level, density;
                ProcessIsolineTessFactors(detail, 1.0, level, density);
                return level;
            }
        }
    """)
    (helper,) = program.functions
    program.functions = []
    (call,) = (n for n in helper.body.walk() if isinstance(n, A.FunctionCallNode))
    for entry in entries:
        hull = _hull(entry, "integer", helper)
        program.stages.append(hull.stage, hull)

    apply_rule_carrying(program, "hlsl", "vulkan")

    expected = tessellation_factors._OUT_PREFIX + "ProcessIsolineTessFactors"
    assert call.function.name == expected
    assert call.name is call.function
    assert [f.name for f in program.functions].count(expected) == 1


def test_two_partitionings_are_refused(tmp_path):
    hull = HULL.replace("PARTITIONING", "integer")
    entry = hull[hull.index("[domain") :].replace("main", "other")
    path = tmp_path / "hull.hlsl"
    source = hull.replace('"integer")', '"integer")][shader("hull")') + entry.replace(
        '"integer")', '"pow2")][shader("hull")'
    )
    path.write_text(source, encoding="utf-8")
    with pytest.raises(TargetRefusal, match="partitionings"):
        crosstl.translate(str(path), "vulkan")
