import re
import shutil
import subprocess
import textwrap

import pytest

from crosstl.backend.DirectX import DirectxCrossGLCodeGen
from crosstl.backend.DirectX.DirectxLexer import HLSLLexer
from crosstl.backend.DirectX.DirectxParser import HLSLParser
from crosstl.backend.import_refusals import DirectXImportRefused
from crosstl.translator.ast import ArrayLiteralNode, ArrayType, ShaderStage
from crosstl.translator.codegen.directx_codegen import (
    DirectXAggregateInitializerError,
    DirectXTextureOffsetError,
)
from crosstl.translator.codegen.directx_codegen import (
    HLSLCodeGen as TranslatorHLSLCodeGen,
)
from crosstl.translator.codegen.GLSL_codegen import GLSLCodeGen
from crosstl.translator.codegen.metal_codegen import (
    MetalCodeGen,
    UnsupportedMetalFeatureError,
)
from crosstl.translator.codegen.SPIRV_codegen import VulkanSPIRVCodeGen
from crosstl.translator.lexer import Lexer as CrossGLLexer
from crosstl.translator.parser import Parser as CrossGLParser
from crosstl.translator.semantics.texture_residency import (
    declare_hlsl_residency_status,
)
from tests.lowering_refusal_helpers import hlsl_import_partial_output
from tests.test_translator.test_project_translation import (
    assert_directx_compute_validates_if_available,
)

VERTEX_PIXEL_HLSL = textwrap.dedent("""
    cbuffer CameraBuffer : register(b0) {
        float4x4 viewProj;
        float3 eyePos;
        float padding;
    };

    Texture2D tex0 : register(t0);
    SamplerState samp0 : register(s0);

    struct VSInput {
        float3 position : POSITION;
        float3 normal : NORMAL;
        float2 uv : TEXCOORD0;
    };

    struct VSOutput {
        float4 position : SV_Position;
        float3 normal : TEXCOORD1;
        float2 uv : TEXCOORD0;
    };

    VSOutput VSMain(VSInput input) {
        VSOutput output;
        output.position = mul(viewProj, float4(input.position, 1.0));
        output.normal = input.normal;
        output.uv = input.uv;
        return output;
    }

    struct PSInput {
        float4 position : SV_Position;
        float3 normal : TEXCOORD1;
        float2 uv : TEXCOORD0;
    };

    struct PSOutput {
        float4 color : SV_Target0;
    };

    float4 Lighting(float3 n, float2 uv) {
        float3 lightDir = normalize(float3(0.0, 1.0, 0.0));
        float ndotl = max(dot(n, lightDir), 0.0);
        float4 texColor = tex0.Sample(samp0, uv);
        return texColor * ndotl;
    }

    PSOutput PSMain(PSInput input) {
        PSOutput output;
        output.color = Lighting(input.normal, input.uv);
        return output;
    }
    """).strip()

COMPUTE_HLSL = textwrap.dedent("""
    RWTexture2D<float4> outputTex : register(u0);

    [numthreads(8, 8, 1)]
    void CSMain(uint3 dtid : SV_DispatchThreadID) {
        outputTex[dtid.xy] = float4(1.0, 0.0, 0.0, 1.0);
    }
    """).strip()

CONSTANTS_HLSL = textwrap.dedent("""
    cbuffer Globals : register(b0) {
        float4 baseColor;
        int lightCount;
    };

    static const float PI = 3.14159;

    struct PSInput {
        float4 position : SV_Position;
    };

    struct PSOutput {
        float4 color : SV_Target0;
    };

    PSOutput PSMain(PSInput input) {
        PSOutput output;
        float factor = PI * float(lightCount);
        output.color = baseColor * factor;
        return output;
    }
    """).strip()

CONTROL_FLOW_SHADER_HLSL = textwrap.dedent("""
    int ControlFlow(int a, int b) {
        int sum = 0;
        for (int i = 0; i < 4; ++i) {
            if (i % 2 == 0) {
                continue;
            } else if (i == 3) {
                break;
            }
            sum += i;
        }

        int j = 0;
        while (j < 3) {
            sum += j;
            j++;
        }

        int k = 0;
        do {
            sum += k;
            k++;
        } while (k < 2);

        switch (a) {
            case 0:
                sum += 1;
                break;
            case 1:
                sum += 2;
                // fallthrough
            default:
                sum += 3;
                break;
        }

        int ternaryVal = (a > b) ? a : b;
        return sum + ternaryVal;
    }

    struct PSInput {
        float4 position : SV_Position;
    };

    struct PSOutput {
        float4 color : SV_Target0;
    };

    PSOutput PSMain(PSInput input) {
        PSOutput output;
        int value = ControlFlow(1, 2);
        float fv = float(value);
        output.color = float4(fv, fv, fv, 1.0);
        return output;
    }
    """).strip()

GEOMETRY_HLSL = textwrap.dedent("""
    struct GSInput {
        float4 pos : SV_Position;
    };
    struct GSOutput {
        float4 pos : SV_Position;
    };

    [maxvertexcount(3)]
    void GSMain(triangle GSInput input[3], inout TriangleStream<GSOutput> triStream) {
        GSOutput outVert;
        outVert.pos = input[0].pos;
        triStream.Append(outVert);
    }
    """).strip()

TESSELLATION_HLSL = textwrap.dedent("""
    struct HSInput {
        float4 pos : SV_Position;
    };
    struct HSOutput {
        float4 pos : SV_Position;
    };
    struct HSConstData {
        float edges[3] : SV_TessFactor;
        float inside : SV_InsideTessFactor;
    };

    [domain(\"tri\")]
    [partitioning(\"fractional_even\")]
    [outputtopology(\"triangle_cw\")]
    [outputcontrolpoints(3)]
    [patchconstantfunc(\"HSConst\")]
    HSOutput HSMain(InputPatch<HSInput, 3> patch, uint id : SV_OutputControlPointID) {
        HSOutput output;
        output.pos = patch[id].pos;
        return output;
    }

    [domain(\"tri\")]
    float4 DSMain(HSConstData data, const OutputPatch<HSOutput, 3> patch, float3 uvw : SV_DomainLocation) : SV_Position {
        return patch[0].pos;
    }
    """).strip()

MESH_TASK_HLSL = textwrap.dedent("""
    [shader(\"amplification\")]
    void ASMain() {
        DispatchMesh(1, 1, 1);
    }

    [shader(\"mesh\")]
    void MSMain() {
        SetMeshOutputCounts(1, 1);
    }
    """).strip()

RAYTRACING_HLSL = textwrap.dedent("""
    RaytracingAccelerationStructure accel : register(t0, space1);

    [shader(\"raygeneration\")]
    void RayGen() {
        TraceRay(accel, 0, 0xFF, 0, 1, 0, float3(0.0, 0.0, 0.0), 0.0, float3(0.0, 0.0, 1.0), 100.0, 0);
    }
    """).strip()

RAY_QUERY_HLSL = textwrap.dedent("""
    RaytracingAccelerationStructure accel : register(t0);

    [shader(\"raygeneration\")]
    void RayGen() {
        RayDesc ray;
        ray.Origin = float3(0.0, 0.0, 0.0);
        ray.TMin = 0.001;
        ray.Direction = float3(0.0, 0.0, 1.0);
        ray.TMax = 100.0;

        RayQuery<RAY_FLAG_NONE> rq;
        rq.TraceRayInline(accel, RAY_FLAG_NONE, 0xFF, ray);
        while (rq.Proceed()) {
            if (rq.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
                rq.CommitNonOpaqueTriangleHit();
            }
        }

        uint status = rq.CommittedStatus();
        float t = rq.CommittedRayT();
    }
    """).strip()

TEXTURE_SAMPLE_HLSL = textwrap.dedent("""
    Texture2D tex : register(t0);
    SamplerState samp : register(s0);
    float4 PSMain(float2 uv : TEXCOORD0) : SV_Target0 {
        return tex.Sample(samp, uv);
    }
    """).strip()

SAMPLER_STATE_BLOCK_HLSL = textwrap.dedent("""
    Texture2D tex : register(t0);
    SamplerState MeshTextureSampler
    {
        Filter = MIN_MAG_MIP_LINEAR;
        AddressU = Wrap;
        AddressV = Wrap;
    };

    float4 PSMain(float2 uv : TEXCOORD0) : SV_Target0 {
        return tex.Sample(MeshTextureSampler, uv);
    }
    """).strip()

REGISTER_BINDINGS_HLSL = textwrap.dedent("""
    cbuffer FrameData : register(b0, space1) {
        float4x4 viewProj : packoffset(c0);
    };
    Texture2D tex0 : register(t0, space2);
    SamplerState samp0 : register(s0, space2);
    float4 main(float2 uv : TEXCOORD0) : SV_Target0 {
        return tex0.Sample(samp0, uv);
    }
    """).strip()

NUMTHREADS_HLSL = textwrap.dedent("""
    [numthreads(8, 8, 1)]
    void CSMain(uint3 dtid : SV_DispatchThreadID) {
    }
    """).strip()

ENUM_TYPEDEF_HLSL = textwrap.dedent("""
    enum BlendMode {
        BlendOpaque = 0,
        BlendAdd = 1,
    };
    typedef float4 Color;
    Color main(Color input) : SV_Target0 {
        return input;
    }
    """).strip()

ATTRIBUTE_HLSL = textwrap.dedent("""
    struct HSInput { float4 pos : SV_Position; };
    struct HSOutput { float4 pos : SV_Position; };
    [domain(\"tri\")]
    [partitioning(\"fractional_even\")]
    [outputtopology(\"triangle_cw\")]
    [outputcontrolpoints(3)]
    [patchconstantfunc(\"HSConst\")]
    HSOutput HSMain(InputPatch<HSInput, 3> patch, uint id : SV_OutputControlPointID) {
        HSOutput output;
        return output;
    }

    [earlydepthstencil]
    float4 PSMain(float4 pos : SV_Position) : SV_Target0 {
        return pos;
    }
    """).strip()

EXTRA_ATTRIBUTES_HLSL = textwrap.dedent("""
    [unroll]
    [loop]
    [branch]
    [flatten]
    [maxtessfactor(8)]
    [instance(2)]
    [fastopt]
    [allow_uav_condition]
    void AttrMain() { }
    """).strip()

INTERLOCKED_HLSL = textwrap.dedent("""
    RWStructuredBuffer<int> buffer : register(u0);
    void main() {
        int original;
        InterlockedAdd(buffer[0], 1, original);
    }
    """).strip()

BUFFER_OPS_HLSL = textwrap.dedent("""
    StructuredBuffer<int> buffer : register(t0);
    void main() {
        int v = buffer.Load(0);
    }
    """).strip()

BYTE_ADDRESS_VECTOR_OPS_HLSL = textwrap.dedent("""
    ByteAddressBuffer rawInput : register(t3);
    RWByteAddressBuffer rawOutput : register(u4);

    uint4 main(uint offset : TEXCOORD0) : SV_Target0 {
        uint scalar = rawInput.Load<uint>(offset + 48u);
        uint2 pair = rawInput.Load2(offset);
        uint3 triple = rawOutput.Load3(offset + 16u);
        uint4 quad = rawOutput.Load4(offset + 32u);
        rawOutput.Store<uint>(offset + 48u, scalar);
        rawOutput.Store2(offset, pair);
        rawOutput.Store3(offset + 16u, triple);
        rawOutput.Store4(offset + 32u, quad);
        return quad;
    }
    """).strip()

WAVE_OPS_HLSL = textwrap.dedent("""
    uint main(uint value) : SV_Target0 {
        bool predicate = value != 0u;
        uint lane = WaveGetLaneIndex();
        uint laneCount = WaveGetLaneCount();
        bool first = WaveIsFirstLane();
        uint sum = WaveActiveSum(value);
        uint product = WaveActiveProduct(value);
        uint minimum = WaveActiveMin(value);
        uint maximum = WaveActiveMax(value);
        bool allTrue = WaveActiveAllTrue(predicate);
        bool anyTrue = WaveActiveAnyTrue(predicate);
        bool allEqual = WaveActiveAllEqual(value);
        uint4 ballot = WaveActiveBallot(predicate);
        uint countBits = WaveActiveCountBits(predicate);
        uint laneValue = WaveReadLaneAt(value, 0u);
        uint firstValue = WaveReadLaneFirst(value);
        uint prefixSum = WavePrefixSum(value);
        uint prefixProduct = WavePrefixProduct(value);
        uint prefixCount = WavePrefixCountBits(predicate);
        uint4 matchMask = WaveMatch(value);
        uint multiSum = WaveMultiPrefixSum(value, ballot);
        uint multiCount = WaveMultiPrefixCountBits(predicate, ballot);
        uint multiProduct = WaveMultiPrefixProduct(value, ballot);
        uint multiAnd = WaveMultiPrefixBitAnd(value, ballot);
        uint multiOr = WaveMultiPrefixBitOr(value, ballot);
        uint multiXor = WaveMultiPrefixBitXor(value, ballot);
        uint quadX = QuadReadAcrossX(value);
        uint quadY = QuadReadAcrossY(value);
        uint quadDiag = QuadReadAcrossDiagonal(value);
        uint quadLane = QuadReadLaneAt(value, 2u);
        bool quadAny = QuadAny(predicate);
        bool quadAll = QuadAll(predicate);
        return lane + laneCount + sum + product + minimum + maximum + laneValue
            + firstValue + prefixSum + prefixProduct + matchMask.x + multiSum
            + multiCount + multiProduct + multiAnd + multiOr + multiXor
            + quadX + quadY + quadDiag + quadLane + ballot.x + countBits
            + prefixCount + (first ? 1u : 0u) + (allTrue ? 1u : 0u)
            + (anyTrue ? 1u : 0u) + (allEqual ? 1u : 0u)
            + (quadAny ? 1u : 0u) + (quadAll ? 1u : 0u);
    }
    """).strip()

RESOURCE_ARRAYS_HLSL = textwrap.dedent("""
    Texture2D textures[4] : register(t0, space1);
    SamplerState samplers[4] : register(s0, space1);
    float4 main(float2 uv : TEXCOORD0) : SV_Target0 {
        return textures[0].Sample(samplers[0], uv);
    }
    """).strip()

RW_TEXTURE_ARRAY_HLSL = textwrap.dedent("""
    RWTexture1DArray rwTex[2] : register(u0);
    void main() { }
    """).strip()

RAY_STAGES_HLSL = textwrap.dedent("""
    [shader(\"intersection\")]
    void IsMain() { }
    [shader(\"closesthit\")]
    void ChMain() { }
    [shader(\"anyhit\")]
    void AhMain() { }
    [shader(\"miss\")]
    void MsMain() { }
    [shader(\"callable\")]
    void ClMain() { }
    """).strip()

TEXTURE_METHODS_HLSL = textwrap.dedent("""
    Texture2D tex : register(t0);
    SamplerState samp : register(s0);
    float4 main(float2 uv : TEXCOORD0) : SV_Target0 {
        float4 a = tex.SampleLevel(samp, uv, 0.0);
        float4 b = tex.SampleCmp(samp, uv, 0.5);
        float4 c = tex.Gather(samp, uv);
        return a + b + c;
    }
    """).strip()

MS_TEXTURE_HLSL = textwrap.dedent("""
    Texture2DMS<float4> texMs : register(t0);
    float4 main() : SV_Target0 {
        return texMs.Load(int2(0, 0), 0);
    }
    """).strip()

MATH_INTRINSICS_HLSL = textwrap.dedent("""
    float4 main(float4 a : TEXCOORD0, float4 b : TEXCOORD1) : SV_Target0 {
        float d = dot(a.xyz, b.xyz);
        float3 n = normalize(a.xyz);
        float4 m = mul(a, b);
        float4 l = lerp(a, b, 0.5);
        float4 s = saturate(l);
        return float4(d, n.x, m.x, l.x);
    }
    """).strip()

INTERPOLATION_INTRINSICS_HLSL = textwrap.dedent("""
    float4 main(float4 color : COLOR0, uint sampleIndex : SV_SampleIndex) : SV_Target0 {
        int2 snappedOffset = int2(1, -1);
        float4 atSample = EvaluateAttributeAtSample(color, sampleIndex);
        float4 atOffset = EvaluateAttributeSnapped(color, snappedOffset);
        float4 atCentroid = EvaluateAttributeCentroid(color);
        return atSample + atOffset + atCentroid;
    }
    """).strip()

DIMENSIONS_HLSL = textwrap.dedent("""
    Texture2D tex : register(t0);
    StructuredBuffer<int> buf : register(t1);
    void main() {
        uint w;
        uint h;
        tex.GetDimensions(w, h);
        uint len;
        buf.GetDimensions(len);
    }
    """).strip()

PAREN_HLSL = textwrap.dedent("""
    float main(float a : TEXCOORD0, float b : TEXCOORD1, float c : TEXCOORD2) : SV_Target0 {
        return saturate((a - b) / c);
    }
    """).strip()


def assert_hlsl_pixel_shader_compiles_if_available(hlsl, tmp_path):
    """Compile ``hlsl``'s PSMain with DXC to validated DXIL when DXC is on PATH."""
    dxc = shutil.which("dxc")
    if dxc is None:
        return
    path = tmp_path / "pixel.hlsl"
    path.write_text(hlsl, encoding="utf-8")
    result = subprocess.run(
        [dxc, "-T", "ps_6_0", "-E", "PSMain", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def generate_crossgl(code: str, **lexer_options) -> str:
    tokens = HLSLLexer(code, **lexer_options).tokenize()
    ast = HLSLParser(tokens).parse()
    converter = DirectxCrossGLCodeGen.HLSLToCrossGLConverter()
    return converter.generate(ast)


def parse_crossgl(code: str):
    tokens = CrossGLLexer(code).get_tokens()
    parser = CrossGLParser(tokens)
    return parser.parse()


@pytest.mark.parametrize(
    "operator",
    ["+", "-", "*", "/", "%", "&", "|", "^", "<", "<=", ">", ">=", "==", "!="],
)
@pytest.mark.parametrize("reverse", [False, True])
def test_wide_integer_source_rank_is_explicit(operator, reverse):
    left, right = ("b", "a") if reverse else ("a", "b")
    output = generate_crossgl(
        f"int64_t value(int64_t a, uint b) {{ return {left} {operator} {right}; }}"
    )
    assert f"uint64({left}) {operator} uint64({right})" in output
    parse_crossgl(output)


@pytest.mark.parametrize(
    "expression,expected",
    [
        ("(a / b) / c", "(uint64(a) / uint64(b)) / uint64(c)"),
        ("(flag ? a : b) / c", "(flag ? uint64(a) : uint64(b)) / uint64(c)"),
        ("(a >> b) / c", "(a >> b) / c"),
        ("(a / c) / b", "uint64((a / c)) / uint64(b)"),
        ("a / uint(2)", "uint64(a) / uint64(uint(2))"),
        ("a / 3u", "uint64(a) / uint64(3u)"),
        ("a / (3u + int(b))", "uint64(a) / uint64((3u + int(b)))"),
    ],
)
def test_wide_integer_nested_source_rank(expression, expected):
    output = generate_crossgl(
        f"int64_t value(int64_t a, uint b, int64_t c, bool flag) {{ return {expression}; }}"
    )
    assert expected in output
    parse_crossgl(output)


def test_wide_integer_alias_members_calls_and_scopes():
    output = generate_crossgl("""
        typedef int64_t Wide;
        typedef Wide Number;
        struct Values { Number wide; uint narrow; };
        Number select_value(Number a) { return a; }
        uint select_value(uint a) { return a; }
        Number calculate(Values values, uint b) {
            Number a = values.wide;
            if (b > 0) { int64_t b = a; a /= b; }
            for (int64_t b = 1; b < 2; b++) { a /= b; }
            return select_value(a) / select_value(b);
        }
    """)
    assert "uint64(select_value(a)) / uint64(select_value(b))" in output
    assert output.count("a /= b;") == 2
    parse_crossgl(output)


@pytest.mark.parametrize(
    "left,right,common,scalar",
    [
        ("uint2", "int64_t", "u64vec2", "uint64"),
        ("int64_t2", "uint", "u64vec2", "uint64"),
        ("int2", "int64_t", "i64vec2", None),
        ("vector<int64_t, 2>", "uint", "u64vec2", "uint64"),
    ],
)
def test_wide_integer_vector_source_rank(left, right, common, scalar):
    output = generate_crossgl(f"{left} value({left} a, {right} b) {{ return a / b; }}")
    if scalar:
        assert f"{scalar}(b)" in output
    if common != left:
        assert f"{common}(a)" in output
    parse_crossgl(output)


def test_wide_integer_compound_vector_index_evaluated_once():
    output = generate_crossgl("""
        uint2 __crossgl_hlsl_integer_compound(uint2 value) { return value; }
        uint2 value(uint2 data[2], int64_t divisor) {
            uint index = 0;
            uint2 result = (data[index++] /= divisor);
            return result;
        }
    """)
    assert output.count("index++") == 1
    assert "__crossgl_hlsl_integer_compound_(data[index++], divisor)" in output
    assert "target = uvec2(u64vec2(target) / uint64(value));" in output
    parse_crossgl(output)


def test_wide_integer_compound_rejects_unproven_copy_in_alias():
    with pytest.raises(DirectxCrossGLCodeGen.HLSLIntegerConversionError) as failure:
        generate_crossgl("""
            int64_t mutate(inout uint2 target) { target = uint2(2, 3); return 2; }
            uint2 value(uint2 target) { target /= mutate(target); return target; }
        """)
    assert failure.value.reason == "compound-copy-in-alias"


def test_wide_integer_helpers_reset_between_modules():
    converter = DirectxCrossGLCodeGen.HLSLToCrossGLConverter()
    source = "uint2 value(uint2 a, int64_t b) { a /= b; return a; }"
    ast = HLSLParser(HLSLLexer(source).tokenize()).parse()
    assert "__crossgl_hlsl_integer_compound" in converter.generate(ast)
    ast = HLSLParser(HLSLLexer("int value(int a) { return a; }").tokenize()).parse()
    assert "__crossgl_hlsl_integer_compound" not in converter.generate(ast)


def test_wide_integer_unresolved_overload_result_is_diagnostic():
    with pytest.raises(DirectxCrossGLCodeGen.HLSLIntegerConversionError) as failure:
        generate_crossgl("""
            int64_t choose(float a) { return int64_t(a); }
            uint64_t choose(double a) { return uint64_t(a); }
            int64_t value(uint a, uint b) { return choose(a) / b; }
        """)
    assert failure.value.reason == "ambiguous-function-result"


def test_wide_integer_switch_cases_share_a_lexical_scope():
    output = generate_crossgl("""
        int64_t value(int selector, int64_t a, uint b, int64_t v) {
            switch (selector) {
                case 0: uint v; v = b; break;
                case 1: v = b; return a / v;
                default: return 0;
            }
            return a / v;
        }
    """)
    # The `uint v` of the first case hides the parameter in the second one too.
    assert output.index("uint v_1;") < output.index("switch")
    assert "return uint64(a) / uint64(v_1);" in output
    assert "return a / v;" in output
    parse_crossgl(output)


def test_wide_integer_long_sum_keeps_source_conversion_order():
    expression = " + ".join(["a"] * 20 + ["b"] + ["a"] * 20)
    output = generate_crossgl(
        f"int64_t value(int64_t a, uint b) {{ return {expression}; }}"
    )
    assert "uint64(" + " + ".join(["a"] * 20) + ") + uint64(b)" in output
    assert output.count("uint64(a)") == 20
    parse_crossgl(output)


def test_codegen_pointer_parameter_reparse_from_compiler_fixture():
    # Reduced from CrossGL-Compiler StorageBufferPointerHelperParamShader.cgl.
    hlsl = textwrap.dedent("""
        RWStructuredBuffer<float> values : register(u0);

        void writeScalar(float* dst, float value) {
            dst[0] = value;
        }

        [numthreads(1, 1, 1)]
        void CSMain() {
            writeScalar(values, 1.0);
        }
    """).strip()

    crossgl = generate_crossgl(hlsl)

    assert "void writeScalar(float* dst, float value)" in crossgl
    parse_crossgl(crossgl)


def test_hlsl_psize_roundtrips_to_gl_point_size():
    crossgl = generate_crossgl("float pointSize() : PSIZE { return 1.0; }")

    assert "@ gl_PointSize" in crossgl
    assert "@ PointSize" not in crossgl


def test_root_signature_metadata_does_not_become_glsl_return_semantic():
    hlsl = textwrap.dedent("""
            [RootSignature("DescriptorTable(UAV(u0))")]
            [numthreads(8, 8, 1)]
            void CSMain(uint3 tid : SV_DispatchThreadID) {
                uint x = tid.x;
            }
        """).strip()
    crossgl = generate_crossgl(hlsl)

    assert '@ RootSignature("DescriptorTable(UAV(u0))")' in crossgl
    generated = GLSLCodeGen().generate(parse_crossgl(crossgl))

    assert (
        "layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;" in generated
    )
    assert "uint x = gl_GlobalInvocationID.x;" in generated
    assert "RootSignature" not in generated


def test_monogame_style_vertex_semantics_generate_valid_glsl_helpers():
    hlsl = textwrap.dedent("""
        struct VSOutput {
            float4 Position : SV_Position;
            float4 Color : COLOR0;
            float2 TextureCoordinate : TEXCOORD0;
        };

        VSOutput SpriteVertexShader(
            float4 position : POSITION,
            float4 color : COLOR0,
            float2 texCoord : TEXCOORD0
        ) {
            VSOutput output;
            output.Position = position;
            output.Color = color;
            output.TextureCoordinate = texCoord;
            return output;
        }

        float4 SpritePixelShader(VSOutput input) : SV_Target0 {
            return input.Color;
        }
    """).strip()

    generated = GLSLCodeGen().generate(parse_crossgl(generate_crossgl(hlsl)))

    # SpriteVertexShader is the vertex entry: GLSL main reads its attributes and writes the position and varyings.
    assert "layout(location = 0) in vec4 position;" in generated
    assert "layout(location = 5) in vec2 texCoord;" in generated
    assert (
        "void main() {\n    gl_Position = position;\n    Color = color;\n    TextureCoordinate = texCoord;"
        in generated
    )
    assert "vec4 position layout(location = 0)" not in generated
    assert "vec4 color Color0" not in generated
    assert "vec2 texCoord layout(location = 5)" not in generated
    # SpritePixelShader is the fragment entry: GLSL main reads the Color varying and writes the colour output.
    assert ") in vec4 Color;" in generated
    assert "void main() {\n    fragColor = Color;" in generated
    assert "void main() {}" not in generated
    assert "VSOutput input)" not in generated


def monogame_sprite_effect_hlsl():
    return textwrap.dedent("""
        Texture2D Texture : register(t0);
        SamplerState TextureSampler : register(s0);

        float4 SpritePixelShader(
            float4 color : COLOR0,
            float2 texCoord : TEXCOORD0
        ) : SV_Target0 {
            float4 tex = Texture.Sample(TextureSampler, texCoord);
            return tex * color;
        }

        technique SpriteEffect {
            pass P0 {
                PixelShader = compile ps_4_0_level_9_1 SpritePixelShader();
            }
        }
    """).strip()


def test_effect_compile_pixel_shader_marks_named_function_as_stage_entry():
    crossgl = generate_crossgl(monogame_sprite_effect_hlsl())

    assert (
        "vec4 SpritePixelShader(vec4 color @ Color0, vec2 texCoord @ TexCoord0) "
        "@ gl_FragData[0] @ stage_entry"
    ) in crossgl

    shader_ast = parse_crossgl(crossgl)
    fragment_stage = shader_ast.stages[ShaderStage.FRAGMENT]

    assert fragment_stage.entry_point.name == "SpritePixelShader"
    assert fragment_stage.entry_point.body.statements


def test_effect_compile_pixel_shader_wires_opengl_fragment_entry_body():
    generated = GLSLCodeGen().generate(
        parse_crossgl(generate_crossgl(monogame_sprite_effect_hlsl()))
    )

    assert "void main()" in generated
    # An OpenGL compilation reads the combined Texture; a Vulkan one pairs it with TextureSampler.
    assert (
        "vec4 tex = texture(CROSSGL_SAMPLED(sampler2D(Texture, TextureSampler), Texture),"
        " texCoord);"
    ) in generated
    assert "fragColor = (tex * color);" in generated


def test_effect_compile_pixel_shader_wires_metal_fragment_entry_body():
    generated = MetalCodeGen().generate(
        parse_crossgl(generate_crossgl(monogame_sprite_effect_hlsl()))
    )

    assert "fragment float4 SpritePixelShader(" in generated
    assert "float4 tex = Texture.sample(TextureSampler, texCoord);" in generated
    assert "return tex * color;" in generated


def test_effect_compile_pixel_shader_wires_vulkan_fragment_entry_body():
    generated = VulkanSPIRVCodeGen().generate(
        parse_crossgl(generate_crossgl(monogame_sprite_effect_hlsl()))
    )

    assert "OpEntryPoint Fragment" in generated
    assert '"SpritePixelShader"' in generated
    assert "OpImageSampleImplicitLod" in generated
    assert "OpFMul" in generated
    assert "OpReturn\nOpFunctionEnd" in generated


def test_uint_vertex_id_import_uses_glsl_builtin_cast_alias():
    hlsl = textwrap.dedent("""
            void VSMain(in uint VertID : SV_VertexID, out float4 Pos : SV_Position) {
                Pos = float4(float(VertID), 0.0, 0.0, 1.0);
            }
        """).strip()

    # Under a declared zero base vertex SV_VertexID is gl_VertexID; the default, gl_RelativeVertexID, is spelled
    # for each target by the semantic passes (tests/test_translator/test_relative_vertex_ids.py).
    tokens = HLSLLexer(hlsl).tokenize()
    converter = DirectxCrossGLCodeGen.HLSLToCrossGLConverter(zero_base_vertex=True)
    crossgl = converter.generate(HLSLParser(tokens).parse())
    generated = GLSLCodeGen().generate(parse_crossgl(crossgl))

    assert "uint VertID = uint(gl_VertexID);" in generated
    assert "gl_Position = vec4(float(VertID), 0.0, 0.0, 1.0);" in generated


def test_int2_dispatch_thread_id_import_uses_glsl_builtin_cast_alias():
    hlsl = textwrap.dedent("""
            [numthreads(8, 8, 1)]
            void CSMain(int2 tid : SV_DispatchThreadID) {
                int x = tid.x;
            }
        """).strip()

    generated = GLSLCodeGen().generate(parse_crossgl(generate_crossgl(hlsl)))

    assert "ivec2 tid = ivec2(gl_GlobalInvocationID.xy);" in generated
    assert "int x = tid.x;" in generated


def test_codegen_promotes_uvec2_dispatch_thread_id_to_uint3_parameter():
    crossgl = textwrap.dedent("""
        shader main {
            compute {
                void main(uvec2 id @ gl_GlobalInvocationID) {
                    uint row = id.y;
                    uint col = id.x;
                }
            }
        }
    """).strip()

    generated = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))

    assert "uint3 id_dispatchThreadID : SV_DispatchThreadID" in generated
    assert "uint2 id = id_dispatchThreadID.xy;" in generated
    assert "uint row = id.y;" in generated
    assert "uint col = id.x;" in generated
    assert "uint2 id : SV_DispatchThreadID" not in generated


def test_codegen_promotes_scalar_dispatch_thread_id_to_uint3_parameter():
    crossgl = textwrap.dedent("""
        shader main {
            compute {
                void main(uint index @ gl_GlobalInvocationID) {
                    uint value = index;
                }
            }
        }
    """).strip()

    generated = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))

    assert "uint3 index_dispatchThreadID : SV_DispatchThreadID" in generated
    assert "uint index = index_dispatchThreadID.x;" in generated
    assert "uint value = index;" in generated
    assert "uint index : SV_DispatchThreadID" not in generated


def test_codegen_shaderlab_legacy_tex2d_imports_canonical_texture_call():
    shaderlab = textwrap.dedent("""
        Shader "Custom/LegacyTex2D"
        {
            SubShader
            {
                Pass
                {
                    CGPROGRAM
                    sampler2D _MainTex;

                    struct v2f {
                        float4 position : SV_POSITION;
                        float2 uv : TEXCOORD0;
                    };

                    float4 frag(v2f i) : SV_Target
                    {
                        return tex2D(_MainTex, i.uv);
                    }
                    ENDCG
                }
            }
        }
        """).strip()

    crossgl = generate_crossgl(shaderlab)

    assert "sampler2D _MainTex;" in crossgl
    assert "return texture(_MainTex, i.uv);" in crossgl
    assert "tex2D(" not in crossgl

    hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))

    assert "Texture2D _MainTex" in hlsl
    assert "SamplerState _MainTexSampler" in hlsl
    assert "_MainTex.Sample(_MainTexSampler, i.uv)" in hlsl


def test_codegen_shaderlab_without_hlsl_program_blocks_reparse_empty_shader():
    # Reduced from Unity-Built-in-Shaders:
    # DefaultResourcesExtra/Mobile/Mobile-Particle-Add.shader
    shaderlab = textwrap.dedent("""
        Shader "Mobile/Particles/Additive" {
            Properties {
                _MainTex ("Particle Texture", 2D) = "white" {}
            }

            SubShader {
                Pass {
                    SetTexture [_MainTex] {
                        combine texture * primary
                    }
                }
            }
        }
        """).strip()

    crossgl = generate_crossgl(shaderlab)

    assert crossgl == "shader main {\n}\n"
    parse_crossgl(crossgl)


def test_codegen_skips_unexpanded_struct_member_macros_from_unity_builtins():
    hlsl = textwrap.dedent("""
        struct SpeedTreeVB {
            float4 vertex : POSITION;
            UNITY_VERTEX_INPUT_INSTANCE_ID
        };

        struct TerrainInput {
            float4 tc;
            UNITY_FOG_COORDS(0)
        };
        """).strip()

    crossgl = generate_crossgl(hlsl)
    parse_crossgl(crossgl)

    assert "UNITY_VERTEX_INPUT_INSTANCE_ID" not in crossgl
    assert "UNITY_FOG_COORDS" not in crossgl
    assert "vec4 vertex @ Position;" in crossgl
    assert "vec4 tc;" in crossgl


def test_codegen_skips_unexpanded_unity_setup_statement_macros():
    hlsl = textwrap.dedent("""
        struct appdata { float4 vertex : POSITION; };
        struct v2f {
            float4 position : SV_Position;
            UNITY_VERTEX_OUTPUT_STEREO
        };

        v2f vert(appdata v) {
            v2f o;
            UNITY_SETUP_INSTANCE_ID(v);
            UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
            o.position = v.vertex;
            return o;
        }
        """).strip()

    crossgl = generate_crossgl(hlsl)
    parse_crossgl(crossgl)

    assert "UNITY_SETUP_INSTANCE_ID" not in crossgl
    assert "UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO" not in crossgl
    assert "o.position = v.vertex;" in crossgl
    assert "return o;" in crossgl


def test_codegen_legacy_d3d9_fx_sampler_state_binding_imports_bound_texture_call():
    hlsl = textwrap.dedent("""
        texture g_MeshTexture;
        sampler MeshTextureSampler = sampler_state {
            Texture = <g_MeshTexture>;
        };

        float4 PS(float2 uv : TEXCOORD0) : COLOR0 {
            return tex2D(MeshTextureSampler, uv);
        }
        """).strip()

    crossgl = generate_crossgl(hlsl)

    assert "sampler2D g_MeshTexture;" in crossgl
    assert "return texture(g_MeshTexture, uv);" in crossgl
    assert "sampler MeshTextureSampler" not in crossgl
    assert "sampler_state" not in crossgl
    assert "tex2D(" not in crossgl

    regenerated_hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))

    assert "Texture2D g_MeshTexture" in regenerated_hlsl
    assert "SamplerState g_MeshTextureSampler" in regenerated_hlsl
    assert "g_MeshTexture.Sample(g_MeshTextureSampler, uv)" in regenerated_hlsl


def test_codegen_legacy_texcube_from_microsoft_docs_imports_canonical_texture_call():
    # Source: Microsoft Learn "Writing HLSL Shaders in Direct3D 9",
    # Samplers and Texture Objects cube sampling example.
    hlsl = textwrap.dedent("""
        texture tex0;
        samplerCUBE s_CUBE;

        float3 sample_CUBE(float3 tex : TEXCOORD0) : COLOR
        {
          return texCUBE(s_CUBE, tex);
        }
        """).strip()

    crossgl = generate_crossgl(hlsl)

    assert "samplerCube s_CUBE;" in crossgl
    assert "return texture(s_CUBE, tex);" in crossgl
    assert "texCUBE(" not in crossgl
    assert "samplerCUBE" not in crossgl
    parse_crossgl(crossgl)


def test_codegen_shaderlab_fixed_precision_aliases_reparse_and_regenerate_hlsl():
    shaderlab = textwrap.dedent("""
        Shader "Custom/FixedPrecisionAliases"
        {
            SubShader
            {
                Pass
                {
                    CGPROGRAM
                    sampler2D_half _MainTex;
                    sampler2D_float _DetailTex;

                    struct v2f {
                        fixed2 uv : TEXCOORD0;
                        fixed3 tint : COLOR0;
                    };

                    fixed4 frag(v2f i) : SV_Target
                    {
                        fixed alpha = 1.0;
                        fixed2 uv = i.uv;
                        fixed3 tint = i.tint;
                        fixed4 baseColor = tex2D(_MainTex, uv);
                        fixed4 detailColor = tex2D(_DetailTex, uv);
                        return fixed4((baseColor.rgb * tint) + detailColor.rgb, alpha);
                    }
                    ENDCG
                }
            }
        }
        """).strip()

    crossgl = generate_crossgl(shaderlab)

    assert "sampler2D _MainTex;" in crossgl
    assert "sampler2D _DetailTex;" in crossgl
    assert "float alpha = 1.0;" in crossgl
    assert "vec2 uv = i.uv;" in crossgl
    assert "vec3 tint = i.tint;" in crossgl
    assert "vec4 baseColor = texture(_MainTex, uv);" in crossgl
    assert "vec4 detailColor = texture(_DetailTex, uv);" in crossgl
    assert "return vec4((baseColor.rgb * tint) + detailColor.rgb, alpha);" in crossgl
    assert "fixed" not in crossgl
    assert "sampler2D_half" not in crossgl
    assert "sampler2D_float" not in crossgl
    assert "tex2D(" not in crossgl

    hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))

    assert "Texture2D _MainTex" in hlsl
    assert "Texture2D _DetailTex" in hlsl
    assert "SamplerState _MainTexSampler" in hlsl
    assert "SamplerState _DetailTexSampler" in hlsl
    # frag is the pixel entry, so the regenerated HLSL entry holds its body.
    assert "float4 PSMain(" in hlsl
    assert "void PSMain()" not in hlsl
    assert "_MainTex.Sample(_MainTexSampler, uv)" in hlsl
    assert "_DetailTex.Sample(_DetailTexSampler, uv)" in hlsl
    assert "fixed" not in hlsl
    assert "sampler2D_half" not in hlsl
    assert "sampler2D_float" not in hlsl
    assert "tex2D(" not in hlsl


def test_codegen_shaderlab_legacy_tex2d_lod_bias_grad_imports_canonical_calls():
    shaderlab = textwrap.dedent("""
        Shader "Custom/LegacyTex2DVariants"
        {
            SubShader
            {
                Pass
                {
                    CGPROGRAM
                    sampler2D _MainTex;

                    struct v2f {
                        float4 position : SV_POSITION;
                        float2 uv : TEXCOORD0;
                    };

                    float4 frag(v2f i) : SV_Target
                    {
                        float4 lodColor = tex2Dlod(_MainTex, float4(i.uv, 0.0, 2.0));
                        float4 biasColor = tex2Dbias(_MainTex, float4(i.uv.x, i.uv.y, 0.0, 0.5));
                        float4 gradColor = tex2Dgrad(_MainTex, i.uv, float2(1.0, 0.0), float2(0.0, 1.0));
                        return lodColor + biasColor + gradColor;
                    }
                    ENDCG
                }
            }
        }
        """).strip()

    crossgl = generate_crossgl(shaderlab)

    assert "vec4 lodColor = textureLod(_MainTex, i.uv, 2.0);" in crossgl
    assert "vec4 biasColor = texture(_MainTex, vec2(i.uv.x, i.uv.y), 0.5);" in crossgl
    assert (
        "vec4 gradColor = textureGrad(_MainTex, i.uv, vec2(1.0, 0.0), "
        "vec2(0.0, 1.0));" in crossgl
    )
    assert "tex2Dlod(" not in crossgl
    assert "tex2Dbias(" not in crossgl
    assert "tex2Dgrad(" not in crossgl

    ast = parse_crossgl(crossgl)
    hlsl = TranslatorHLSLCodeGen().generate(ast)

    assert "_MainTex.SampleLevel(_MainTexSampler, i.uv, 2.0)" in hlsl
    assert "_MainTex.SampleBias(_MainTexSampler, float2(i.uv.x, i.uv.y), 0.5)" in hlsl
    assert (
        "_MainTex.SampleGrad(_MainTexSampler, i.uv, float2(1.0, 0.0), "
        "float2(0.0, 1.0))" in hlsl
    )


def test_codegen_pragma_once_from_directx_fallback_samples():
    hlsl = textwrap.dedent("""
        #pragma once

        struct RWByteAddressBufferPointer {
            RWByteAddressBuffer buffer;
            uint offsetInBytes;
        };
        """).strip()

    crossgl = generate_crossgl(hlsl)

    assert "#pragma once\n" in crossgl
    assert "#pragma once None" not in crossgl
    assert "#pragma once;" not in crossgl
    assert "struct RWByteAddressBufferPointer" in crossgl
    assert parse_crossgl(crossgl) is not None


def test_codegen_skips_struct_forward_declarations_from_dxc_tests():
    # Sources:
    # microsoft/DirectXShaderCompiler tools/clang/test/SemaHLSL/sizeof-requires-complete-type.hlsl
    # microsoft/DirectXShaderCompiler tools/clang/test/CodeGenDXIL/templates/incomplete-target-in-CanConvert.hlsl
    crossgl = generate_crossgl("""
        struct Payload;
        template<typename T> struct Wrapper;

        struct Payload {
            float value;
        };

        float get(Wrapper<float> o);
        float readPayload(Payload payload) {
            return payload.value;
        }
    """)

    assert crossgl.count("struct Payload") == 1
    assert "struct Wrapper" not in crossgl
    assert "struct Payload {\n        float value;" in crossgl
    parse_crossgl(crossgl)


def test_codegen_skips_struct_member_using_declarations_from_dxc_cpp_style():
    crossgl = generate_crossgl("""
        struct Base {
            float value;
        };

        struct Derived : Base {
            using Base::value;
            float other;
        };

        float readDerived(Derived input) {
            return input.other;
        }
    """)

    assert "using Base::value" not in crossgl
    assert "struct Derived {\n        float value;\n        float other;" in crossgl
    parse_crossgl(crossgl)


def test_codegen_preserves_interpolation_modifiers_as_crossgl_metadata():
    crossgl = generate_crossgl("""
        struct PSInput {
            centroid noperspective float2 uv : TEXCOORD0;
            nointerpolation uint id : TEXCOORD1;
            sample float4 color : COLOR0;
        };

        float4 PSMain(noperspective float4 color : COLOR0) : SV_Target0 {
            return color;
        }
    """)

    assert "vec2 uv @ TexCoord0 @ noperspective @ centroid;" in crossgl
    assert "uint id @ TexCoord1 @ flat;" in crossgl
    assert "vec4 color @ Color0 @ sample;" in crossgl
    assert "vec4 color @ Color0 @ noperspective" in crossgl
    parse_crossgl(crossgl)


def test_codegen_canonicalizes_fragment_barycentric_semantics():
    crossgl = generate_crossgl("""
        float4 PSMain(
            float3 bary : SV_Barycentrics,
            noperspective float3 affineBary : SV_Barycentrics
        ) : SV_Target0 {
            return float4(bary + affineBary, 1.0);
        }
    """)

    assert "vec3 bary @ gl_BaryCoordEXT" in crossgl
    assert "vec3 affineBary @ gl_BaryCoordNoPerspEXT @ noperspective" in crossgl
    assert "@ SV_Barycentrics" not in crossgl
    parse_crossgl(crossgl)

    regenerated_hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))

    assert "float3 bary : SV_Barycentrics" in regenerated_hlsl
    # Index 1: DXC rejects two SV_Barycentrics inputs with the same semantic index.
    assert "noperspective float3 affineBary : SV_Barycentrics1" in regenerated_hlsl
    assert "gl_BaryCoord" not in regenerated_hlsl


def test_codegen_canonicalizes_high_texcoord_interpolation_metadata():
    crossgl = generate_crossgl("""
        struct PSInput {
            linear float2 uv8 : TEXCOORD8;
            centroid linear float2 uv12 : TEXCOORD12;
            sample linear float4 color10 : TEXCOORD10;
            nointerpolation uint id11 : TEXCOORD11;
        };

        float4 PSMain(linear float2 uv9 : TEXCOORD9) : SV_Target0 {
            return float4(uv9, 0.0, 1.0);
        }
    """)

    assert "vec2 uv8 @ TexCoord8 @ smooth;" in crossgl
    assert "vec2 uv12 @ TexCoord12 @ smooth @ centroid;" in crossgl
    assert "vec4 color10 @ TexCoord10 @ smooth @ sample;" in crossgl
    assert "uint id11 @ TexCoord11 @ flat;" in crossgl
    assert "vec2 uv9 @ TexCoord9 @ smooth" in crossgl
    parse_crossgl(crossgl)


def test_codegen_canonicalizes_high_color_interpolation_metadata():
    crossgl = generate_crossgl("""
        struct PSInput {
            sample float4 debugAlbedo : COLOR8;
            nointerpolation uint materialId : COLOR11;
        };

        float4 PSMain(linear float4 packedColor : COLOR9) : SV_Target0 {
            return packedColor;
        }
    """)

    assert "vec4 debugAlbedo @ Color8 @ sample;" in crossgl
    assert "uint materialId @ Color11 @ flat;" in crossgl
    assert "vec4 packedColor @ Color9 @ smooth" in crossgl
    assert "@ COLOR8" not in crossgl
    assert "@ COLOR9" not in crossgl
    assert "@ COLOR11" not in crossgl
    parse_crossgl(crossgl)


def test_codegen_canonicalizes_high_index_vertex_stream_semantics():
    crossgl = generate_crossgl("""
        struct VertexInput {
            float3 normal : NORMAL8;
            float4 tangent : TANGENT9;
            float3 binormal : BINORMAL10;
            uint4 blendIndices : BLENDINDICES11;
            float4 blendWeight : BLENDWEIGHT12;
        };

        [shader("vertex")]
        float4 VSMain(VertexInput input, float4 fallbackWeight : BLENDWEIGHT13) : SV_Position {
            return float4(input.normal, 1.0) + fallbackWeight;
        }
    """)

    assert "vec3 normal @ Normal8;" in crossgl
    assert "vec4 tangent @ Tangent9;" in crossgl
    assert "vec3 binormal @ Binormal10;" in crossgl
    assert "uvec4 blendIndices @ BlendIndices11;" in crossgl
    assert "vec4 blendWeight @ BlendWeight12;" in crossgl
    assert "vec4 fallbackWeight @ BlendWeight13" in crossgl
    assert "@ NORMAL8" not in crossgl
    assert "@ TANGENT9" not in crossgl
    assert "@ BINORMAL10" not in crossgl
    assert "@ BLENDINDICES11" not in crossgl
    assert "@ BLENDWEIGHT12" not in crossgl
    assert "@ BLENDWEIGHT13" not in crossgl
    parse_crossgl(crossgl)


def test_codegen_preserves_contextual_shared_storage_modifier():
    crossgl = generate_crossgl("""
        shared float cachedWeight;
        Texture2D<float> shared : register(t0);

        float4 PSMain(float2 uv : TEXCOORD0) : SV_Target0 {
            return shared.SampleLevel(samplerState, uv, 0.0);
        }
    """)

    assert "shared float cachedWeight;" in crossgl
    assert "texture2D shared;" in crossgl
    assert "shared texture2D shared;" not in crossgl
    parse_crossgl(crossgl)


def test_codegen_clip_intrinsic_imports_to_parseable_crossgl():
    crossgl = generate_crossgl("""
        float4 PSMain(float4 color : COLOR0) : SV_Target {
            clip(color.a < 0.1f ? -1 : 1);
            return color;
        }
    """)

    assert "if ((color.a < 0.1 ? -1 : 1) < 0.0) {" in crossgl
    assert "discard;" in crossgl
    assert "clip(" not in crossgl
    ast = parse_crossgl(crossgl)
    glsl = GLSLCodeGen().generate(ast)
    assert "discard(" not in glsl
    assert "discard;" in glsl


def test_codegen_vector_clip_intrinsic_imports_to_conditional_discard():
    crossgl = generate_crossgl("""
        float4 PSMain(float4 color : COLOR0) : SV_Target {
            clip(color);
            return color;
        }
    """)

    assert "if (any(lessThan(color, vec4(0.0)))) {" in crossgl
    ast = parse_crossgl(crossgl)
    glsl = GLSLCodeGen().generate(ast)
    assert "discard(" not in glsl
    assert "any(lessThan(color, vec4(0.0)))" in glsl


def test_codegen_clip_identifier_from_vkd3d_clip_distance_sample():
    crossgl = generate_crossgl("""
        struct VertexOut {
            float4 position : SV_POSITION;
            float clip : SV_CLIPDISTANCE;
            float cull : SV_CULLDISTANCE1;
        };

        void main(float4 position : POSITION, out VertexOut outputVertex) {
            outputVertex.position = position;
            outputVertex.clip = position.y;
            outputVertex.cull = position.x;
            clip(outputVertex.clip - 0.5f);
        }
    """)

    assert "float clip @ gl_ClipDistance;" in crossgl
    # The semantic index orders the value in the cull distance array.
    assert "float cull @ gl_CullDistance1;" in crossgl
    assert "outputVertex.clip = position.y;" in crossgl
    assert "outputVertex.cull = position.x;" in crossgl
    assert "if ((outputVertex.clip - 0.5) < 0.0) {" in crossgl
    assert "discard;" in crossgl
    parse_crossgl(crossgl)


def test_codegen_mul_intrinsic_imports_to_multiply_expression():
    crossgl = generate_crossgl("""
        float4x4 viewProj;

        float4 VSMain(float3 position : POSITION) : SV_Position {
            return mul(viewProj, float4(position, 1.0));
        }
    """)

    assert "return (viewProj * vec4(position, 1.0));" in crossgl
    assert "*(viewProj" not in crossgl
    assert "mul(" not in crossgl
    parse_crossgl(crossgl)


MIXED_REGISTER_CLASS_HLSL = textwrap.dedent("""
    cbuffer _ : register(b0)
    {
        uint count;
        float scale;
    }

    StructuredBuffer<float> source : register(t0);
    Texture2D<float4> image : register(t1);
    RWStructuredBuffer<float> destination : register(u0);
    RWTexture2D<float4> target : register(u1);

    [NumThreads(64, 1, 1)]
    void Execute(uint3 ThreadIds : SV_DispatchThreadID)
    {
        if (ThreadIds.x < count)
        {
            destination[ThreadIds.x] = source[ThreadIds.x] * scale + image[uint2(ThreadIds.x, 0)].x;
            target[uint2(ThreadIds.x, 0)] = float4(1, 2, 3, 4);
        }
    }
""").strip()


def test_codegen_hlsl_register_classes_share_metal_argument_tables():
    # Reduced from ComputeSharp generated compute shaders, which number each
    # register class from zero (b0, t0, u0) in the same kernel.
    codegen = MetalCodeGen()
    metal = codegen.generate(parse_crossgl(generate_crossgl(MIXED_REGISTER_CLASS_HLSL)))

    assert "constant _& _ [[buffer(0)]]" in metal
    assert "const device float* source [[buffer(1)]]" in metal
    assert "device float* destination [[buffer(2)]]" in metal
    assert "texture2d<float> image [[texture(1)]]" in metal
    assert "texture2d<float, access::read_write> target [[texture(2)]]" in metal
    records = {
        record["register"]: (record["name"], record["namespace"], record["binding"])
        for record in codegen.resource_binding_records()
    }
    assert records == {
        "b0": ("_", "buffer", 0),
        "t0": ("source", "buffer", 1),
        "u0": ("destination", "buffer", 2),
        "t1": ("image", "texture", 1),
        "u1": ("target", "texture", 2),
    }


def test_codegen_hlsl_register_mapping_does_not_depend_on_declaration_order():
    reordered = textwrap.dedent("""
        RWStructuredBuffer<float> destination : register(u0);
        StructuredBuffer<float> source : register(t0);
        cbuffer _ : register(b0) { uint count; }

        [NumThreads(64, 1, 1)]
        void Execute(uint3 ThreadIds : SV_DispatchThreadID)
        {
            if (ThreadIds.x < count) { destination[ThreadIds.x] = source[ThreadIds.x]; }
        }
    """).strip()
    codegen = MetalCodeGen()
    codegen.generate(parse_crossgl(generate_crossgl(reordered)))

    assert {
        record["register"]: record["binding"]
        for record in codegen.resource_binding_records()
    } == {"b0": 0, "t0": 1, "u0": 2}


def test_codegen_hlsl_same_class_register_overlap_is_rejected_for_metal():
    overlapping = textwrap.dedent("""
        StructuredBuffer<float> first : register(t0);
        StructuredBuffer<float> second : register(t0);
        RWStructuredBuffer<float> destination : register(u0);

        [NumThreads(64, 1, 1)]
        void Execute(uint3 ThreadIds : SV_DispatchThreadID)
        {
            destination[ThreadIds.x] = first[ThreadIds.x] + second[ThreadIds.x];
        }
    """).strip()

    with pytest.raises(
        ValueError, match="Conflicting Metal source resource binding for 'second'"
    ):
        MetalCodeGen().generate(parse_crossgl(generate_crossgl(overlapping)))


def test_an_array_may_reach_over_later_registers_for_metal():
    """DXC gives an array one binding in Vulkan, so HLSL for Vulkan puts other resources right after it."""
    source = textwrap.dedent("""
        Texture2D textures[26] : register(t7);
        SamplerState samplers[26] : register(s7);
        StructuredBuffer<float4> vertices : register(t8);
        StructuredBuffer<uint> indices : register(t9);
        RWStructuredBuffer<float4> destination : register(u0);

        [NumThreads(1, 1, 1)]
        void Execute(uint3 id : SV_DispatchThreadID)
        {
            uint n = indices[id.x];
            destination[n] = vertices[n] + textures[3].SampleLevel(samplers[3], float2(0, 0), 0);
        }
    """).strip()
    codegen = MetalCodeGen()
    code = codegen.generate(parse_crossgl(generate_crossgl(source)))
    slots = {r["register"]: r["binding"] for r in codegen.resource_binding_records()}
    assert slots["t8"] != slots["t9"]
    for name, register in (("vertices", "t8"), ("indices", "t9")):
        assert re.search(rf"{name} \[\[buffer\({slots[register]}\)\]\]", code), code


def test_metal_explicit_slots_keep_exact_meaning_next_to_hlsl_registers():
    code = """
    shader ExplicitAndRegisterSlots {
        RWStructuredBuffer<float> exact @buffer(0);
        RWStructuredBuffer<float> registered @register(u0);

        compute {
            void main(uvec3 id @ gl_GlobalInvocationID) {
                exact[id.x] = registered[id.x];
            }
        }
    }
    """
    codegen = MetalCodeGen()
    metal = codegen.generate(parse_crossgl(code))

    assert "device float* exact [[buffer(0)]]" in metal
    assert "device float* registered [[buffer(1)]]" in metal
    records = {record["name"]: record for record in codegen.resource_binding_records()}
    assert records["exact"]["binding"] == 0
    assert records["exact"]["register"] is None
    assert records["registered"]["binding"] == 1
    assert records["registered"]["register"] == "u0"


def test_codegen_hlsl_function_prototypes_are_not_emitted_as_definitions():
    crossgl = generate_crossgl(textwrap.dedent("""
        RWStructuredBuffer<float> values : register(u0);

        float Twice(float value);

        [NumThreads(64, 1, 1)]
        void Execute(uint3 ThreadIds : SV_DispatchThreadID)
        {
            values[ThreadIds.x] = Twice(values[ThreadIds.x]);
        }

        float Twice(float value)
        {
            return value * 2.0;
        }
    """).strip())

    assert crossgl.count("float Twice(float value)") == 1
    metal = MetalCodeGen().generate(parse_crossgl(crossgl))
    assert "return value * 2.0;" in metal
    definitions = [
        line for line in metal.splitlines() if line.startswith("float Twice(")
    ]
    assert len([line for line in definitions if line.rstrip().endswith("{")]) == 1


STRUCT_METHOD_HLSL = textwrap.dedent("""
    struct Counter;
    struct Counter
    {
        int value;
        float scale;
        int AddAndGetSum(int x);
        float Scaled();
        static Counter Create();
        void __ctor__init();
    };

    cbuffer _ : register(b0)
    {
        Counter constants;
    }

    RWStructuredBuffer<Counter> counters : register(u0);
    RWStructuredBuffer<float> results : register(u1);

    int Counter::AddAndGetSum(int x)
    {
        this.value += x;
        return value;
    }

    float Counter::Scaled()
    {
        return value * this.scale;
    }

    static Counter Counter::Create()
    {
        Counter __this = (Counter)0;
        __this.__ctor__init();
        return __this;
    }

    void Counter::__ctor__init()
    {
        value = 42;
        this.scale = 0.5;
    }

    [NumThreads(64, 1, 1)]
    void Execute(uint3 ThreadIds : SV_DispatchThreadID)
    {
        Counter local = Counter::Create();
        results[ThreadIds.x] = counters[ThreadIds.x].AddAndGetSum(1)
            + local.Scaled() + constants.Scaled();
    }
""").strip()


def test_codegen_hlsl_struct_member_functions_lower_to_free_functions():
    # Reduced from ComputeSharp generated shaders, which emit C# instance
    # methods and constructors as HLSL struct member functions.
    crossgl = generate_crossgl(STRUCT_METHOD_HLSL)

    assert "int Counter_AddAndGetSum(inout Counter __this, int x) {" in crossgl
    assert "__this.value += x;" in crossgl
    assert "return __this.value;" in crossgl
    assert "float Counter_Scaled(in Counter __this) {" in crossgl
    assert "return __this.value * __this.scale;" in crossgl
    assert "Counter Counter_Create() {" in crossgl
    assert "Counter __this = Counter(0, 0.0);" in crossgl
    assert "Counter___ctor__init(__this);" in crossgl
    assert "void Counter___ctor__init(inout Counter __this) {" in crossgl
    assert "Counter local = Counter_Create();" in crossgl
    assert "Counter_AddAndGetSum(counters[ThreadIds.x], 1)" in crossgl
    assert "Counter_Scaled(local)" in crossgl
    assert "Counter_Scaled(constants)" in crossgl
    parse_crossgl(crossgl)


def test_metal_copies_buffer_elements_through_reference_parameters():
    metal = MetalCodeGen().generate(parse_crossgl(generate_crossgl(STRUCT_METHOD_HLSL)))

    assert "thread Counter& __this" in metal
    lines = [line.strip() for line in metal.splitlines()]
    copy_in = lines.index("Counter __crossgl_ref1 = counters[ThreadIds.x];")
    call = next(
        index
        for index, line in enumerate(lines)
        if "Counter_AddAndGetSum(__crossgl_ref1, 1)" in line
    )
    copy_out = lines.index("counters[ThreadIds.x] = __crossgl_ref1;")
    assert copy_in < call < copy_out
    assert "Counter_Scaled(_.constants)" in metal


def test_metal_reference_argument_copy_in_a_short_circuit_operand_is_made_in_place():
    hlsl = textwrap.dedent("""
        RWStructuredBuffer<float> values : register(u0);

        bool Bump(inout float value)
        {
            value += 1.0;
            return value > 2.0;
        }

        [NumThreads(64, 1, 1)]
        void Execute(uint3 ThreadIds : SV_DispatchThreadID)
        {
            bool done = ThreadIds.x > 3 && Bump(values[ThreadIds.x]);
            values[0] = done ? 1.0 : 0.0;
        }
    """).strip()

    metal = MetalCodeGen().generate(parse_crossgl(generate_crossgl(hlsl)))
    assert (
        "bool done = ThreadIds.x > 3 && (__crossgl_ref1 = values[ThreadIds.x], "
        "__crossgl_call2 = Bump(__crossgl_ref1), values[ThreadIds.x] = __crossgl_ref1, "
        "__crossgl_call2);"
    ) in metal


def test_metal_unifies_mixed_numeric_builtin_arguments():
    # Reduced from ComputeSharp generated shaders: HLSL converts integer
    # operands implicitly, while Metal overloads are ambiguous for them.
    hlsl = textwrap.dedent("""
        cbuffer _ : register(b0)
        {
            int count;
        }

        RWStructuredBuffer<float> values : register(u0);
        RWStructuredBuffer<int> integers : register(u1);
        static const float Combo = abs(clamp(min(max(3.14, 2), 10), 0, 42));

        [NumThreads(64, 1, 1)]
        void Execute(uint3 ThreadIds : SV_DispatchThreadID)
        {
            values[0] = Combo + sin(2) + pow(2, 3);
            values[1] = clamp(ThreadIds.x, 0, count);
            values[2] = min(values[0], integers[0]);
            values[3] = dot(int2(4, 15), float2(1.0, 1.0));
            integers[1] = dot(int3(1, 2, 3), int3(4, 5, 6));
            values[4] = radians(180.0) + degrees(1);
        }
    """).strip()

    metal = MetalCodeGen().generate(parse_crossgl(generate_crossgl(hlsl)))

    assert "abs(clamp(min(max(3.14, 2.0), 10.0), 0.0, 42.0))" in metal
    assert "sin(2.0)" in metal
    assert "pow(2.0, 3.0)" in metal
    assert "clamp(ThreadIds.x, 0u, uint(_.count))" in metal
    assert "min(values[0], float(integers[0]))" in metal
    assert "dot(float2(int2(4, 15)), float2(1.0, 1.0))" in metal
    assert "__crossgl_integer_dot(int3(1, 2, 3), int3(4, 5, 6))" in metal
    assert "static inline T __crossgl_integer_dot(vec<T, N> a, vec<T, N> b)" in metal
    assert "((180.0) * 0.017453292519943295)" in metal
    assert "((1.0) * 57.29577951308232)" in metal
    assert "radians(" not in metal
    assert "degrees(" not in metal


def test_metal_member_access_keeps_compound_operand_grouping():
    crossgl = generate_crossgl(textwrap.dedent("""
        RWStructuredBuffer<float> values : register(u0);

        [NumThreads(64, 1, 1)]
        void Execute(uint3 ThreadIds : SV_DispatchThreadID)
        {
            float2 uv = float2(values[0], values[1]);
            values[2] = (uv * 2.0 + 1.0).x;
        }
    """).strip())

    metal = MetalCodeGen().generate(parse_crossgl(crossgl))

    assert "(uv * 2.0 + 1.0).x" in metal


def test_codegen_hlsl_program_scope_constants_lower_to_metal_cbuffer():
    # Reduced from MonoGame SpriteEffect.fx constants included through Macros.fxh.
    crossgl = generate_crossgl("""
        #define BEGIN_CONSTANTS
        #define MATRIX_CONSTANTS float4x4 MatrixTransform;
        #define END_CONSTANTS
        BEGIN_CONSTANTS
        MATRIX_CONSTANTS
        END_CONSTANTS

        struct VSInput {
            float4 Position : POSITION0;
            float4 Color : COLOR0;
            float2 TextureCoordinate : TEXCOORD0;
        };

        struct VSOutput {
            float4 Position : SV_Position;
            float4 Color : COLOR0;
            float2 TextureCoordinate : TEXCOORD0;
        };

        VSOutput VSMain(VSInput input) {
            VSOutput output;
            output.Position = mul(input.Position, MatrixTransform);
            output.Color = input.Color;
            output.TextureCoordinate = input.TextureCoordinate;
            return output;
        }
    """)

    assert "@ hlsl_program_constant" in crossgl
    assert "mat4 MatrixTransform;" in crossgl

    metal = MetalCodeGen().generate(parse_crossgl(crossgl))

    assert "unsupported Metal program-scope global initializer" not in metal
    assert "constant float4x4 MatrixTransform" not in metal
    assert "struct HlslProgramConstants" in metal
    assert "float4x4 MatrixTransform;" in metal
    assert "constant HlslProgramConstants& hlslProgramConstants [[buffer(0)]]" in metal
    assert "input.Position * hlslProgramConstants.MatrixTransform" in metal


def test_codegen_mad_intrinsic_from_microsoft_docs_imports_to_arithmetic_expression():
    # Source: Microsoft Learn HLSL mad intrinsic docs.
    # URL: https://learn.microsoft.com/windows/win32/direct3dhlsl/mad
    crossgl = generate_crossgl("""
        float4 main(float4 base : TEXCOORD0, float4 scale : TEXCOORD1, float4 bias : TEXCOORD2) : SV_Target0 {
            float4 adjusted = mad(base + 1.0, scale, bias);
            return adjusted;
        }
    """)

    assert "vec4 adjusted = (((base + 1.0) * scale) + bias);" in crossgl
    assert "mad(" not in crossgl
    ast = parse_crossgl(crossgl)
    glsl = GLSLCodeGen().generate(ast)
    assert "mad(" not in glsl
    assert "((base + 1.0) * scale) + bias" in glsl


def test_codegen_dst_intrinsic_from_microsoft_docs_imports_to_distance_vector_expression():
    # Sources: Microsoft Learn HLSL dst intrinsic and vertex-shader dst instruction.
    # URLs:
    # https://learn.microsoft.com/windows/win32/direct3dhlsl/dst
    # https://learn.microsoft.com/windows/win32/direct3dhlsl/dst---vs
    crossgl = generate_crossgl("""
        float4 main(float4 src0 : TEXCOORD0, float4 src1 : TEXCOORD1) : SV_Target0 {
            float4 distanceVector = dst(src0, src1);
            return distanceVector;
        }
    """)

    assert (
        "vec4 distanceVector = vec4(1.0, src0.y * src1.y, src0.z, src1.w);" in crossgl
    )
    assert "dst(" not in crossgl
    ast = parse_crossgl(crossgl)
    glsl = GLSLCodeGen().generate(ast)
    assert "dst(" not in glsl
    assert "vec4 distanceVector = vec4(1.0, (src0.y * src1.y), src0.z, src1.w);" in glsl


def test_codegen_bit_scan_intrinsics_from_microsoft_docs_reparse():
    # Source: Microsoft Learn HLSL intrinsic functions and firstbitlow docs.
    # URLs:
    # https://learn.microsoft.com/windows/win32/direct3dhlsl/dx-graphics-hlsl-intrinsic-functions
    # https://learn.microsoft.com/windows/win32/direct3dhlsl/firstbitlow
    crossgl = generate_crossgl("""
        uint4 main(uint value : TEXCOORD0) : SV_Target0 {
            uint low = firstbitlow(value);
            uint high = firstbithigh(value);
            uint count = countbits(value);
            uint reversed = reversebits(value);
            return uint4(low, high, count, reversed);
        }
    """)

    assert "uint low = uint(findLSB(value));" in crossgl
    assert "uint high = uint(findMSB(value));" in crossgl
    assert "uint count = uint(bitCount(value));" in crossgl
    assert "uint reversed = bitfieldReverse(value);" in crossgl
    assert "firstbitlow" not in crossgl
    assert "firstbithigh" not in crossgl
    assert "countbits" not in crossgl
    assert "reversebits" not in crossgl
    ast = parse_crossgl(crossgl)
    hlsl = TranslatorHLSLCodeGen().generate(ast)
    assert "uint reversed = reversebits(value);" in hlsl
    assert "reverseBits(" not in hlsl


def test_codegen_derivative_intrinsics_from_microsoft_docs_reparse():
    # Source: Microsoft Learn ddx/ddy docs and DirectX-Specs SM 6.6 derivatives.
    # URLs:
    # https://learn.microsoft.com/windows/win32/direct3dhlsl/dx-graphics-hlsl-ddx
    # https://learn.microsoft.com/windows/win32/direct3dhlsl/dx-graphics-hlsl-ddy
    # https://microsoft.github.io/DirectX-Specs/d3d/HLSL_SM_6_6_Derivatives.html
    crossgl = generate_crossgl("""
        float4 main(float2 uv : TEXCOORD0) : SV_Target0 {
            float fineX = ddx_fine(uv.x);
            float coarseX = ddx_coarse(uv.x);
            float coarseY = ddy_coarse(uv.y);
            float fineY = ddy_fine(uv.y);
            return float4(ddx(uv.x) + coarseX, ddy(uv.y) + fineY, fwidth(fineX), coarseY);
        }
    """)

    assert "float fineX = dFdxFine(uv.x);" in crossgl
    assert "float coarseX = dFdxCoarse(uv.x);" in crossgl
    assert "float coarseY = dFdyCoarse(uv.y);" in crossgl
    assert "float fineY = dFdyFine(uv.y);" in crossgl
    assert (
        "return vec4(dFdx(uv.x) + coarseX, dFdy(uv.y) + fineY, "
        "fwidth(fineX), coarseY);"
    ) in crossgl
    assert "ddx" not in crossgl
    assert "ddy" not in crossgl
    parse_crossgl(crossgl)


def test_codegen_sincos_intrinsic_from_microsoft_docs_reparse():
    # Source: Microsoft Learn HLSL sincos intrinsic.
    # URL: https://learn.microsoft.com/windows/win32/direct3dhlsl/dx-graphics-hlsl-sincos
    crossgl = generate_crossgl("""
        float2 main(float angle : TEXCOORD0) : SV_Target0 {
            float s;
            float c;
            sincos(angle, s, c);
            return float2(s, c);
        }
    """)

    assert "s = sin(angle);" in crossgl
    assert "c = cos(angle);" in crossgl
    assert "sincos(" not in crossgl
    parse_crossgl(crossgl)


def test_codegen_bitcast_intrinsics_from_microsoft_docs_reparse():
    # Source: Microsoft Learn asfloat/asint/asuint docs.
    # URLs:
    # https://learn.microsoft.com/windows/win32/direct3dhlsl/dx-graphics-hlsl-asfloat
    # https://learn.microsoft.com/windows/win32/direct3dhlsl/dx-graphics-hlsl-asint
    # https://learn.microsoft.com/windows/win32/direct3dhlsl/dx-graphics-hlsl-asuint
    crossgl = generate_crossgl("""
        float4 main(uint4 packed : TEXCOORD0, float4 value : TEXCOORD1, int4 signedPacked : TEXCOORD2) : SV_Target0 {
            float4 unpacked = asfloat(packed);
            float4 signedUnpacked = asfloat(signedPacked);
            int4 signedBits = asint(value);
            uint4 unsignedBits = asuint(value);
            return unpacked + signedUnpacked + uintBitsToFloat(unsignedBits) + intBitsToFloat(signedBits);
        }
    """)

    assert "vec4 unpacked = uintBitsToFloat(packed);" in crossgl
    assert "vec4 signedUnpacked = intBitsToFloat(signedPacked);" in crossgl
    assert "ivec4 signedBits = floatBitsToInt(value);" in crossgl
    assert "uvec4 unsignedBits = floatBitsToUint(value);" in crossgl
    assert "asfloat" not in crossgl
    assert "asint" not in crossgl
    assert "asuint" not in crossgl
    parse_crossgl(crossgl)


def test_codegen_asuint_double_out_overload_from_microsoft_docs_reparse():
    # Source: Microsoft Learn asuint(double, out uint, out uint) docs.
    # URL: https://learn.microsoft.com/windows/win32/direct3dhlsl/asuint
    crossgl = generate_crossgl("""
        float4 main(double value : TEXCOORD0) : SV_Target0 {
            uint low;
            uint high;
            asuint(value, low, high);
            return float4(low, high, 0, 1);
        }
    """)

    assert "low = unpackDouble2x32(value).x;" in crossgl
    assert "high = unpackDouble2x32(value).y;" in crossgl
    assert "asuint(" not in crossgl
    parse_crossgl(crossgl)


def test_codegen_user_defined_three_arg_asuint_is_preserved():
    crossgl = generate_crossgl("""
        void asuint(float value, out uint low, out uint high) {
            low = 1;
            high = 2;
        }

        float4 main(float value : TEXCOORD0) : SV_Target0 {
            uint low;
            uint high;
            asuint(value, low, high);
            return float4(low, high, 0, 1);
        }
    """)

    assert "asuint(value, low, high);" in crossgl
    assert "unpackDouble2x32(value)" not in crossgl
    parse_crossgl(crossgl)


def test_codegen_bitcast_intrinsics_infer_resource_load_value_types():
    # Sources: Microsoft Learn asfloat and ByteAddressBuffer::Load docs.
    # URLs:
    # https://learn.microsoft.com/windows/win32/direct3dhlsl/dx-graphics-hlsl-asfloat
    # https://learn.microsoft.com/windows/win32/direct3dhlsl/sm5-object-byteaddressbuffer-load
    crossgl = generate_crossgl("""
        StructuredBuffer<uint4> packedVectors : register(t0);
        ByteAddressBuffer rawData : register(t1);

        float4 main(uint index : TEXCOORD0, uint offset : TEXCOORD1) : SV_Target0 {
            float3 vectorValue = asfloat(packedVectors[index].xyz);
            float scalarValue = asfloat(rawData.Load(offset));
            return float4(vectorValue, scalarValue);
        }
    """)

    assert "vec3 vectorValue = uintBitsToFloat(packedVectors[index].xyz);" in crossgl
    assert (
        "float scalarValue = uintBitsToFloat(buffer_load(rawData, offset));" in crossgl
    )
    assert "asfloat" not in crossgl
    parse_crossgl(crossgl)


def test_codegen_sampler_state_initializer_block_imports_to_crossgl():
    crossgl = generate_crossgl(SAMPLER_STATE_BLOCK_HLSL)

    assert "sampler MeshTextureSampler" in crossgl
    assert "Filter = MIN_MAG_MIP_LINEAR" not in crossgl
    assert "texture(tex, MeshTextureSampler, uv)" in crossgl
    parse_crossgl(crossgl)


def test_codegen_export_function_specifier_imports_to_crossgl():
    crossgl = generate_crossgl("export void LogTraceRayStart() { }")

    assert "void LogTraceRayStart()" in crossgl
    assert "export" not in crossgl
    parse_crossgl(crossgl)


def test_codegen_namespace_block_scoped_call_imports_to_parseable_crossgl():
    crossgl = generate_crossgl("""
        using namespace dx;

        namespace CrossBilateral {
            float Weight(float value) {
                return value;
            }
        }

        float UseWeight(float value) {
            return CrossBilateral::Weight(value);
        }
    """)

    # The namespaced declaration and its qualified call share one flat CrossGL name.
    assert "float CrossBilateral_Weight(float value)" in crossgl
    assert "return CrossBilateral_Weight(value);" in crossgl
    assert "::" not in crossgl
    parse_crossgl(crossgl)


def test_codegen_hlsl_namespace_intrinsics_import_to_parseable_crossgl():
    crossgl = generate_crossgl("""
        float4 main(float4 color : COLOR0) : SV_Target0 {
            float a = hlsl::saturate(color.x);
            float b = ::hlsl::lerp(a, color.y, 0.5);
            return float4(b, a, 0.0, 1.0);
        }
    """)

    assert "hlsl::" not in crossgl
    assert "a = clamp(color.x, 0.0, 1.0);" in crossgl
    assert "b = mix(a, color.y, 0.5);" in crossgl
    parse_crossgl(crossgl)


def test_codegen_array_template_argument_from_dxc_buffer_tests():
    crossgl = generate_crossgl("""
        StructuredBuffer<float[2]> ArrBuf : register(t3);

        float2 main(uint ix0 : IX0) : SV_Target {
            return (float2)ArrBuf.Load(ix0 + 1);
        }
    """)

    assert "StructuredBuffer<float[2]> ArrBuf;" in crossgl
    assert "StructuredBuffer<float, [, 2, ]>" not in crossgl
    parse_crossgl(crossgl)


def test_codegen_anonymous_nested_struct_member_roundtrip():
    hlsl = textwrap.dedent("""
        struct NRCPathState {
            float energy;
            struct {
                float3 origin;
                float pdf;
            } path;
        };
    """)

    crossgl = generate_crossgl(hlsl)

    assert "struct NRCPathState_path {" in crossgl
    assert "vec3 origin;" in crossgl
    assert "float pdf;" in crossgl
    assert "struct NRCPathState {" in crossgl
    assert "NRCPathState_path path;" in crossgl


def test_brace_initializer_declarations_generate_crossgl():
    output = generate_crossgl(textwrap.dedent("""
            struct MyPayload {
                int val;
            };

            struct RayDesc {
                float3 Origin;
                float TMin;
                float3 Direction;
                float TMax;
            };

            void RayGen() {
                float3 origin = float3(0.0, 0.0, 0.0);
                float3 rayDir = float3(0.0, 0.0, 1.0);
                RayDesc myRay = { origin, 0.0f, rayDir, 10000.0f };
                MyPayload payload = { 0 };
            }

            [shader("miss")]
            void Miss(inout MyPayload payload) {
                payload.val = 1;
            }

            [shader("closesthit")]
            void Hit(
                inout MyPayload payload,
                in BuiltInTriangleIntersectionAttributes attr
            ) {
                payload.val = 2;
            }
            """))

    assert "RayDesc myRay = {origin, 0.0, rayDir, 10000.0};" in output
    assert "MyPayload payload = {0};" in output
    assert "void Miss(inout MyPayload payload @ payload) @ stage_entry" in output
    assert "in BuiltInTriangleIntersectionAttributes attr @ hit_attribute" in output
    parse_crossgl(output)


def test_global_static_const_array_initializer_generates_crossgl():
    output = generate_crossgl("static const float Weights[2] = { 0.25f, 0.75f };")

    assert "static const float Weights[2] = {0.25, 0.75};" in output

    shader_ast = parse_crossgl(output)
    weights = shader_ast.global_variables[0]
    assert weights.name == "Weights"
    assert weights.qualifiers == ["static", "const"]
    assert isinstance(weights.var_type, ArrayType)
    assert getattr(weights.var_type.size, "value", None) == 2
    assert isinstance(weights.initial_value, ArrayLiteralNode)
    assert [
        getattr(element, "value", None) for element in weights.initial_value.elements
    ] == [0.25, 0.75]


def test_codegen_global_const_without_static_is_a_host_bound_constant():
    # A const global without static is a $Globals member: DXC loads it from the
    # constant buffer (cbufferLoadLegacy) and ignores its initializer, so CrossGL
    # declares it as a program constant without the initializer.
    output = generate_crossgl("""
        const float ExposureScale = 1.25f;

        float main(float value : TEXCOORD0) : SV_Target0 {
            return value * ExposureScale;
        }
    """)

    lines = {line.strip() for line in output.splitlines()}
    assert "float ExposureScale;" in lines
    assert "@ hlsl_program_constant" in lines
    assert not any("1.25" in line for line in lines)
    parse_crossgl(output)


def test_codegen_precise_entry_return_from_hlsl_variable_syntax_docs():
    # Source: Microsoft Learn HLSL variable syntax recommends marking shader
    # outputs precise on struct fields, output parameters, or entry returns.
    # URL: https://learn.microsoft.com/windows/win32/direct3dhlsl/dx-graphics-hlsl-variable-syntax
    output = generate_crossgl("""
        precise float4 PSMain(float4 color : COLOR0) : SV_Target0 {
            return color;
        }
    """)

    assert "precise vec4 PSMain(vec4 color @ Color0) @ gl_FragData[0]" in output
    parse_crossgl(output)


def test_codegen_precise_entry_return_with_attribute_from_dxc_trig_reparse():
    # Source: microsoft/DirectXShaderCompiler@d6e0ca4a0c25b13ed676c8ba16839c3eb9fcc652
    # tools/clang/test/HLSLFileCheck/hlsl/intrinsics/trig/keep_precise.0.hlsl
    output = generate_crossgl("""
        [RootSignature("")]
        precise float main(float x : A) : SV_Target {
            return tanh(x);
        }
    """)

    assert '@ RootSignature("")' in output
    assert "@ precise" in output
    assert "precise float main" not in output
    assert "float main(float x @ A) @ gl_FragColor" in output
    parse_crossgl(output)


def test_codegen_local_static_const_array_from_dxc_bc6hdecode():
    # Source: microsoft/DirectXShaderCompiler@517dd5eb5d8cbb46c15fc1230acac1d2f4779092
    # tools/clang/test/CodeGenHLSL/Samples/DX11/BC6HDecode.hlsl
    output = generate_crossgl("""
        void generate_palette_unquantized8(int i) {
            static const int aWeight3[] = {0, 9, 18, 27, 37, 46, 55, 64};
            int weight = aWeight3[i];
        }
    """)

    assert "static const int aWeight3[] = {0, 9, 18, 27, 37, 46, 55, 64};" in output

    shader_ast = parse_crossgl(output)
    local_weights = shader_ast.functions[0].body.statements[0]
    assert local_weights.name == "aWeight3"
    assert local_weights.qualifiers == ["static", "const"]
    assert isinstance(local_weights.var_type, ArrayType)
    assert local_weights.var_type.size is None
    assert isinstance(local_weights.initial_value, ArrayLiteralNode)


def test_codegen_local_anonymous_static_const_struct_from_dxc_const_init_list():
    # Source: microsoft/DirectXShaderCompiler@d6e0ca4a0c25b13ed676c8ba16839c3eb9fcc652
    # tools/clang/test/HLSLFileCheck/hlsl/types/boolean/const_init_list_no_crash.hlsl
    output = generate_crossgl("""
        bool main() : OUT {
            static const struct { bool x; } sb = { false };
            return sb.x;
        }
    """)

    assert "struct AnonymousStruct_sb" in output
    assert output.count("static const AnonymousStruct_sb sb = {false};") == 1
    assert "return sb.x;" in output
    parse_crossgl(output)


def test_codegen_sizeof_type_operand_from_dxc_implicit_cast():
    # Source URL: https://github.com/microsoft/DirectXShaderCompiler
    # Commit: 517dd5eb5d8cbb46c15fc1230acac1d2f4779092
    # Path: tools/clang/test/HLSLFileCheck/hlsl/types/cast/implicit-cast-almost-identical.hlsl
    output = generate_crossgl("uint main() : OUT { return abs(sizeof(float)); }")

    assert "return abs(4u);" in output
    assert "sizeof(" not in output
    parse_crossgl(output)


def test_codegen_sizeof_vector_array_operands_from_dxc_unary_sizeof():
    # Source URL: https://github.com/microsoft/DirectXShaderCompiler
    # Commit: 517dd5eb5d8cbb46c15fc1230acac1d2f4779092
    # Path: tools/clang/test/HLSLFileCheck/hlsl/operators/unary/sizeof.hlsl
    output = generate_crossgl(
        """
        AppendStructuredBuffer<int> buf;

        void main() {
            buf.Append(sizeof(int3[2]));
            buf.Append(sizeof(half3[2]));
            buf.Append(sizeof(int64_t3[2]));
        }
    """,
        enable_16bit_types=True,
    )  # The test's RUN line passes -enable-16bit-types: half is 2 bytes.

    assert "buffer_append(buf, 24u);" in output
    assert "buffer_append(buf, 12u);" in output
    assert "buffer_append(buf, 48u);" in output
    assert "sizeof(" not in output
    parse_crossgl(output)


def test_codegen_vertex_fragment_roundtrip():
    output = generate_crossgl(VERTEX_PIXEL_HLSL)
    assert isinstance(output, str)
    assert output.strip()

    lowered = output.lower()
    assert "shader" in lowered
    assert "vertex" in lowered
    assert "fragment" in lowered
    assert "@" in output

    shader_ast = parse_crossgl(output)
    assert ShaderStage.VERTEX in shader_ast.stages
    assert ShaderStage.FRAGMENT in shader_ast.stages
    assert shader_ast.structs

    entry_points = [
        stage.entry_point
        for stage in shader_ast.stages.values()
        if getattr(stage, "entry_point", None)
    ]
    assert entry_points, "Expected entry points for shader stages"


def test_codegen_non_main_stage_entry_struct_interface_from_dxc_d12_sample():
    # Source: microsoft/DirectXShaderCompiler@8ed708842c1ccb24bd914eff03125c837a01be71
    # tools/clang/test/CodeGenHLSL/Samples/D12/d12_multithreading_ps.hlsl
    output = generate_crossgl("""
        struct PSInput {
            float4 position : SV_POSITION;
            float2 uv : TEXCOORD0;
        };

        PSInput VSMain(float3 position : POSITION, float2 uv : TEXCOORD0) {
            PSInput result;
            result.position = float4(position, 1.0f);
            result.uv = uv;
            return result;
        }

        float4 main(PSInput input) : SV_TARGET {
            return float4(input.uv, 0.0f, 1.0f);
        }
    """)

    assert (
        "PSInput VSMain(vec3 position @ Position, vec2 uv @ TexCoord0) @ stage_entry"
        in output
    )

    shader_ast = parse_crossgl(output)
    vertex_stage = shader_ast.stages[ShaderStage.VERTEX]
    fragment_stage = shader_ast.stages[ShaderStage.FRAGMENT]

    assert vertex_stage.entry_point.name == "VSMain"
    assert vertex_stage.entry_point.return_type.name == "PSInput"
    assert fragment_stage.entry_point.name == "main"


def test_codegen_preserves_constants_and_names():
    output = generate_crossgl(CONSTANTS_HLSL)
    assert "baseColor" in output
    assert "lightCount" in output
    assert "PI" in output

    shader_ast = parse_crossgl(output)
    assert ShaderStage.FRAGMENT in shader_ast.stages


def test_codegen_min_precision_vector_and_matrix_types():
    code = textwrap.dedent("""
        struct MinPrecisionData {
            min16float3 hdr : COLOR0;
            min10float2 uv : TEXCOORD0;
            min16float2x3 colorMatrix;
        };

        min16float3 Shade(
            min16float3 color : COLOR0,
            min12int2 offset : TEXCOORD1,
            min16uint4 mask : TEXCOORD2
        ) : SV_Target0 {
            min10float2 localUv = min10float2(0.0, 1.0);
            min16float3 tint = min16float3(color.x, localUv.x, localUv.y);
            return tint;
        }
    """).strip()

    output = generate_crossgl(code)

    assert "f16vec3 hdr @ Color0;" in output
    assert "f16vec2 uv @ TexCoord0;" in output
    # HLSL min16float2x3 has two rows of three: CrossGL f16mat3x2 (ADR 0004).
    assert "f16mat3x2 colorMatrix;" in output
    assert "f16vec3 Shade(" in output
    assert "f16vec3 color @ Color0" in output
    assert "i16vec2 offset @ TexCoord1" in output
    assert "u16vec4 mask @ TexCoord2" in output
    assert "f16vec2 localUv = f16vec2(0.0, 1.0);" in output
    assert "f16vec3 tint = f16vec3(color.x, localUv.x, localUv.y);" in output
    assert "min16float" not in output
    assert "min10float" not in output

    shader_ast = parse_crossgl(output)
    assert ShaderStage.FRAGMENT in shader_ast.stages


def test_codegen_template_style_vector_matrix_types_and_constructors():
    hlsl = textwrap.dedent("""
        struct TemplateTypes {
            vector<float, 3> normal : NORMAL;
            matrix<float, 3, 3> basis;
        };

        vector<double, 4> MakeTemplateVector(
            vector<float, 3> input : TEXCOORD0
        ) : SV_Target0 {
            matrix<float, 2, 3> localBasis;
            vector<float> defaultWidth = vector<float>(1.0, 2.0, 3.0, 4.0);
            return vector<double, 4>(input.x, input.y, input.z, 1.0);
        }
    """).strip()

    output = generate_crossgl(hlsl)

    assert "vec3 normal @ Normal;" in output
    assert "mat3 basis;" in output
    assert "dvec4 MakeTemplateVector(vec3 input @ TexCoord0) @ gl_FragData[0]" in output
    assert "mat3x2 localBasis;" in output
    assert "vec4 defaultWidth = vec4(1.0, 2.0, 3.0, 4.0);" in output
    assert "return dvec4(input.x, input.y, input.z, 1.0);" in output
    assert "vector<" not in output
    assert "matrix<" not in output

    parse_crossgl(output)


def test_codegen_template_vector_constant_expression_dimensions_from_dxc():
    # Source: microsoft/DirectXShaderCompiler@8ed708842c1ccb24bd914eff03125c837a01be71
    # tools/clang/test/SemaHLSL/vector-syntax.hlsl
    hlsl = textwrap.dedent("""
        vector<float, 1+1> literalSize;
        static const int i = 1;
        vector<float, i+i> constSize;

        float4 main() : SV_Target0 {
            return vector<float, 1+1>(1, 2).xyxy;
        }
    """).strip()

    output = generate_crossgl(hlsl)

    assert "vec2 literalSize;" in output
    assert "static const int i = 1;" in output
    assert "vec2 constSize;" in output
    assert "return vec2(1, 2).xyxy;" in output
    assert "vector<float" not in output

    parse_crossgl(output)


def test_codegen_template_method_arguments_closed_by_shift_right_token_from_dxc():
    hlsl = textwrap.dedent("""
        ByteAddressBuffer BAB : register(t0);

        float4 main(uint offset : OFFSET) : SV_Target0 {
            return BAB.Load<vector<float, 4>>(offset);
        }
    """).strip()

    output = generate_crossgl(hlsl)

    # Load<T> moves sizeof(T) bytes as they are: four words, reinterpreted as floats.
    assert "return uintBitsToFloat(buffer_load4(BAB, offset));" in output
    parse_crossgl(output)


def test_codegen_dependent_scoped_template_call_from_dxc_udt_validation():
    # Source: microsoft/DirectXShaderCompiler@d6e0ca4a0c25b13ed676c8ba16839c3eb9fcc652
    # tools/clang/test/HLSLFileCheck/hlsl/template/4771-udt-parameter-validation.hlsl
    hlsl = textwrap.dedent("""
        template<typename T>
        struct Leg {
            static T zero() {
                return (T)0;
            }
        };

        template<class Animal>
        typename Animal::LegType getLegs(Animal A) {
          return A.Legs + Leg<typename Animal::LegType>::zero();
        }

        struct Pup {
          using LegType = int;
          LegType Legs;
        };
    """).strip()

    output = generate_crossgl(hlsl)

    assert "Animal_LegType getLegs(Animal A)" in output
    assert "return A.Legs + Leg<Animal::LegType>::zero();" in output


def test_codegen_hitobject_array_byval_parameter_modifier_macro_from_dxc():
    # microsoft/DirectXShaderCompiler
    # tools/clang/test/CodeGenDXIL/hlsl/objects/HitObject/hitobject-array-byval.hlsl
    hlsl = textwrap.dedent("""
        RWBuffer<uint> output : register(u0, space0);

        void MakeNop(MOD dx::HitObject obj[2]) {
          obj[0] = dx::HitObject::MakeNop();
          obj[1] = dx::HitObject::MakeNop();
        }

        [shader("raygeneration")]
        void RayGen()
        {
          RayDesc ray;
          dx::HitObject obj[2] = {
            dx::HitObject::MakeMiss(0, 0, ray),
            dx::HitObject::MakeMiss(0, 0, ray)
          };

          MakeNop(obj);
          output[0] = obj[0].IsNop();
          output[1] = obj[1].IsNop();
        }
    """).strip()

    output = generate_crossgl(hlsl)

    assert "MOD" not in output
    assert "void MakeNop(in dx::HitObject obj[2])" in output
    assert "dx::HitObject obj[2]" in output
    assert "dx_HitObject" not in output
    parse_crossgl(output)


def test_codegen_template_style_64_bit_integer_vectors_preserve_width():
    hlsl = textwrap.dedent("""
        vector<uint64_t, 4> MakeOffsets(vector<int64_t, 2> delta) {
            vector<uint64_t, 4> offsets = vector<uint64_t, 4>(1ull, 2ull, 3ull, 4ull);
            return offsets;
        }
    """).strip()

    output = generate_crossgl(hlsl)

    assert "u64vec4 MakeOffsets(i64vec2 delta)" in output
    assert (
        "u64vec4 offsets = u64vec4(uint64(1), uint64(2), uint64(3), uint64(4));"
        in output
    )
    assert " vec4 " not in output
    assert "ivec2" not in output

    hlsl_roundtrip = TranslatorHLSLCodeGen().generate(parse_crossgl(output))
    assert "uint64_t4 MakeOffsets(int64_t2 delta)" in hlsl_roundtrip
    assert (
        "uint64_t4 offsets = uint64_t4(uint64_t(1), uint64_t(2), uint64_t(3), uint64_t(4));"
        in hlsl_roundtrip
    )


def test_codegen_fixed_width_vector_alias_constructors_from_hlsl_docs_reparse():
    # Sources:
    # https://learn.microsoft.com/en-us/windows/win32/direct3dhlsl/dx-graphics-hlsl-scalar
    # https://learn.microsoft.com/en-us/windows/win32/direct3dhlsl/dx-graphics-hlsl-vector
    hlsl = textwrap.dedent("""
        float16_t4 MakeHalf(float16_t value : TEXCOORD0) : SV_Target0 {
            float16_t4 halfColor = float16_t4(value, value, value, value);
            int32_t4 signedLanes = int32_t4(1, 2, 3, 4);
            uint32_t2 unsignedPair = uint32_t2(1u, 2u);
            return halfColor + float16_t4(
                signedLanes.x, signedLanes.y, unsignedPair.x, unsignedPair.y
            );
        }
    """).strip()

    output = generate_crossgl(hlsl)

    assert "f16vec4 MakeHalf(float16 value @ TexCoord0) @ gl_FragData[0]" in output
    assert "f16vec4 halfColor = f16vec4(value, value, value, value);" in output
    assert "ivec4 signedLanes = ivec4(1, 2, 3, 4);" in output
    assert "uvec2 unsignedPair = uvec2(1u, 2u);" in output
    assert (
        "return halfColor + f16vec4("
        "signedLanes.x, signedLanes.y, unsignedPair.x, unsignedPair.y);" in output
    )
    assert "float16_t4(" not in output
    assert "int32_t4(" not in output
    assert "uint32_t2(" not in output
    parse_crossgl(output)


def test_codegen_sm66_packed_8bit_aliases_from_dxc_reparse():
    # Reduced from microsoft/DirectXShaderCompiler@d6e0ca4a0c25b13ed676c8ba16839c3eb9fcc652
    # tools/clang/test/CodeGenSPIRV/intrinsics.sm6_6.unpack.hlsl.
    hlsl = textwrap.dedent("""
        float4 main(int16_t4 input1 : Inputs1, int16_t4 input2 : Inputs2) : SV_Target {
          int8_t4_packed signedPacked;
          uint8_t4_packed unsignedPacked;
          int16_t4 up1 = unpack_s8s16(unsignedPacked);
          int32_t4 up3 = unpack_s8s32(unsignedPacked);
          uint16_t4 up5 = unpack_u8u16(signedPacked);
          uint32_t4 up7 = unpack_u8u32(signedPacked);
          return 0.xxxx;
        }
    """).strip()

    output = generate_crossgl(hlsl)

    assert "uint signedPacked;" in output
    assert "uint unsignedPacked;" in output
    assert "i16vec4 up1 = unpack_s8s16(unsignedPacked);" in output
    assert "ivec4 up3 = unpack_s8s32(unsignedPacked);" in output
    assert "u16vec4 up5 = unpack_u8u16(signedPacked);" in output
    assert "uvec4 up7 = unpack_u8u32(signedPacked);" in output
    assert "int8_t4_packed" not in output
    assert "uint8_t4_packed" not in output
    parse_crossgl(output)


def test_codegen_packed_8bit_alias_structured_buffer_element_reparse():
    # int8_t4_packed and uint8_t4_packed are uint aliases, so a structured
    # buffer of them is a structured buffer of uint in CrossGL.
    hlsl = textwrap.dedent("""
        StructuredBuffer<uint8_t4_packed> pin;
        RWStructuredBuffer<int8_t4_packed> pout;
        RWStructuredBuffer<uint> outp;
        [numthreads(1, 1, 1)]
        void main(uint3 id : SV_DispatchThreadID) {
            pout[id.x] = pin[id.x];
            outp[id.x] = pin[id.x];
        }
    """).strip()

    output = generate_crossgl(hlsl)

    assert "StructuredBuffer<uint> pin;" in output
    assert "RWStructuredBuffer<uint> pout;" in output
    assert "int8_t4_packed" not in output
    assert "uint8_t4_packed" not in output
    parse_crossgl(output)


def test_codegen_fixed_width_scalar_aliases_from_hlsl_docs_reparse():
    # Source: https://learn.microsoft.com/en-us/windows/win32/direct3dhlsl/dx-graphics-hlsl-scalar
    hlsl = textwrap.dedent("""
        float32_t Promote(uint32_t seed : TEXCOORD0) : SV_Target0 {
            int32_t local = int32_t(seed);
            return float32_t(local);
        }
    """).strip()

    output = generate_crossgl(hlsl)

    assert "float Promote(uint seed @ TexCoord0) @ gl_FragData[0]" in output
    assert "int local = int(seed);" in output
    assert "return float(local);" in output
    assert "float32_t" not in output
    assert "int32_t" not in output
    assert "uint32_t" not in output
    parse_crossgl(output)


def test_codegen_pre_2018_fixed_width_typedef_names_from_dxc_reparse():
    # Source: microsoft/DirectXShaderCompiler
    # tools/clang/test/HLSLFileCheck/hlsl/types/typedef/typedef_fixed_width_types_pre_2018.hlsl
    hlsl = textwrap.dedent("""
        typedef uint uint16_t;
        typedef int int16_t;
        typedef float float64_t;

        uint16_t unsignedValue;
        int16_t signedValue;
        float64_t floatValue;

        float4 main() : SV_Target {
            return float4(unsignedValue, signedValue, floatValue, 1.0);
        }
    """).strip()

    output = generate_crossgl(hlsl)

    assert "typedef uint uint16_t;" in output
    assert "typedef int int16_t;" in output
    assert "typedef float float64_t;" in output
    assert "uint16 unsignedValue;" in output
    assert "int16 signedValue;" in output
    assert "double floatValue;" in output
    parse_crossgl(output)


def test_codegen_const_incomplete_array_typedef_from_dxc_reparse():
    # Source: microsoft/DirectXShaderCompiler@d6e0ca4a0c25b13ed676c8ba16839c3eb9fcc652
    # tools/clang/test/HLSLFileCheck/hlsl/types/array/incomp_array.hlsl
    output = generate_crossgl("typedef const int inta[];")

    assert "typedef int inta[];" in output
    parse_crossgl(output)


def test_codegen_signedness_prefixed_int1_aliases_from_microsoft_docs_reparse():
    # Sources: Microsoft Learn HLSL vector and scalar type docs.
    # URLs:
    # https://learn.microsoft.com/en-us/windows/win32/direct3dhlsl/dx-graphics-hlsl-vector
    # https://learn.microsoft.com/en-us/windows/win32/direct3dhlsl/dx-graphics-hlsl-scalar
    crossgl = generate_crossgl("""
        uint4 main() : SV_Target0 {
            unsigned int1 unsignedOne = 1;
            signed int1 signedOne = -1;
            return uint4(unsignedOne, uint(signedOne), 0, 1);
        }
    """)

    assert "uint unsignedOne = 1;" in crossgl
    assert "int signedOne = -1;" in crossgl
    assert "unsigned int1" not in crossgl
    assert "signed int1" not in crossgl
    parse_crossgl(crossgl)


def test_codegen_struct_template_methods_semantic_case_from_dxc_spirv():
    # Source: microsoft/DirectXShaderCompiler@517dd5eb5d8cbb46c15fc1230acac1d2f4779092
    # tools/clang/test/CodeGenSPIRV/use.rvalue.for.member-expr.of.array-subscript.hlsl
    hlsl = textwrap.dedent("""
        [[vk::binding(0, 0)]] ByteAddressBuffer babuf[]: register(t0, space0);
        [[vk::binding(0, 0)]] RWByteAddressBuffer rwbuf[]: register(u0, space0);

        struct BufferAccess {
          uint handle;

          template<typename T>
          T load(uint index) {
            return babuf[this.handle].Load<T>(index * sizeof(T));
          }

          template<typename T>
          void store(uint index, T value) {
            return rwbuf[this.handle].Store<T>(index * sizeof(T), value);
          }
        };

        struct Data {
          BufferAccess buf;
          uint a0;
        };

        struct A {
          uint x;
        };

        [[vk::push_constant]] ConstantBuffer<Data> cbuf;

        [numthreads(1, 1, 1)]
        void main(uint tid : SV_DispatchThreadId) {
          A b = cbuf.buf.load<A>(0);
          b.x = 12;
          cbuf.buf.store<A>(0, b);
        }
    """).strip()

    output = generate_crossgl(hlsl)

    assert "@ vk_binding(0, 0)" in output
    assert "ByteAddressBuffer babuf[];" in output
    assert "RWByteAddressBuffer rwbuf[];" in output
    assert "ConstantBuffer<Data> cbuf;" in output
    assert "void main(uint tid @ gl_GlobalInvocationID)" in output
    assert "SV_DispatchThreadId" not in output
    assert "A b = cbuf.buf.load<A>(0);" in output
    assert "cbuf.buf.store<A>(0, b);" in output

    parse_crossgl(output)


def test_codegen_post_name_vk_binding_attributes_on_byte_address_resources():
    hlsl = textwrap.dedent("""
        ByteAddressBuffer inputBytes [[vk::binding(0, 1)]] : register(t0, space1);
        RWByteAddressBuffer outputBytes [[vk::binding(1, 1)]] : register(u0, space1);

        [numthreads(1, 1, 1)]
        void main(uint3 tid : SV_DispatchThreadID) {
            uint offset = tid.x * 4u;
            uint value = inputBytes.Load(offset);
            outputBytes.Store(offset, value);
        }
    """).strip()

    output = generate_crossgl(hlsl)

    assert "@ vk_binding(0, 1)" in output
    assert "@ vk_binding(1, 1)" in output
    assert "@ register(t0, space1)" in output
    assert "@ register(u0, space1)" in output
    assert "ByteAddressBuffer inputBytes;" in output
    assert "RWByteAddressBuffer outputBytes;" in output
    assert "uint value = buffer_load(inputBytes, offset);" in output
    assert "buffer_store(outputBytes, offset, value);" in output
    parse_crossgl(output)


def test_codegen_one_row_matrix_aliases_from_dxc_matrix_syntax():
    # Source: microsoft/DirectXShaderCompiler@517dd5eb5d8cbb46c15fc1230acac1d2f4779092
    # tools/clang/test/SemaHLSL/matrix-syntax.hlsl
    hlsl = textwrap.dedent("""
        void abs_on_demand() {
            float1x2 f12;
            float1x2 result = abs(f12);
            matrix<float, 1, 4> templatedRow;
        }
    """).strip()

    output = generate_crossgl(hlsl)

    assert "vec2 f12;" in output
    assert "vec2 result = abs(f12);" in output
    assert "vec4 templatedRow;" in output
    assert "float1x2" not in output
    assert "matrix<" not in output

    parse_crossgl(output)


def test_codegen_function_array_return_from_dxc_longvec_decls():
    # Source: microsoft/DirectXShaderCompiler@517dd5eb5d8cbb46c15fc1230acac1d2f4779092
    # tools/clang/test/CodeGenDXIL/hlsl/types/longvec-decls.hlsl
    hlsl = textwrap.dedent("""
        vector<float, 4> lv_param_arr_passthru(vector<float, 4> vec[10])[10] {
            return vec;
        }
    """).strip()

    output = generate_crossgl(hlsl)

    assert "vec4[10] lv_param_arr_passthru(in vec4 vec[10])" in output
    assert "return vec;" in output

    shader_ast = parse_crossgl(output)
    func = shader_ast.functions[0]
    assert isinstance(func.return_type, ArrayType)


def test_codegen_compute_roundtrip():
    output = generate_crossgl(COMPUTE_HLSL)
    lowered = output.lower()
    assert "compute" in lowered

    shader_ast = parse_crossgl(output)
    assert ShaderStage.COMPUTE in shader_ast.stages


def test_codegen_control_flow_roundtrip():
    output = generate_crossgl(CONTROL_FLOW_SHADER_HLSL)
    shader_ast = parse_crossgl(output)
    assert ShaderStage.FRAGMENT in shader_ast.stages


def test_codegen_for_loop_multiple_declarators_emit_single_type():
    output = generate_crossgl("""
        float4 main(float2 uv : TEXCOORD0) : SV_Target0 {
            float accum = 0.0;
            for (int left = 0, right = 3; left < right; ++left) {
                accum += uv.x;
            }
            return float4(accum, uv.y, 0.0, 1.0);
        }
    """)

    assert "for (int left = 0, right = 3; left < right; ++left)" in output
    assert "for (int left = 0, int right = 3;" not in output
    regenerated_hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(output))
    assert "for (int left = 0, right = 3; (left < right); ++left)" in (regenerated_hlsl)
    assert "accum += uv.x;" in regenerated_hlsl
    assert "return float4(accum, uv.y, 0.0, 1.0);" in regenerated_hlsl


def test_codegen_geometry_stage():
    output = generate_crossgl(GEOMETRY_HLSL)
    lowered = output.lower()
    assert "geometry" in lowered
    assert "@ maxvertexcount" in lowered


def test_codegen_geometry_primitive_before_direction_from_dxc_spirv():
    # Source: microsoft/DirectXShaderCompiler@517dd5eb5d8cbb46c15fc1230acac1d2f4779092
    # tools/clang/test/CodeGenSPIRV/primitive.point.gs.hlsl
    output = generate_crossgl("""
        struct S { float4 val : VAL; };

        [maxvertexcount(3)]
        void main(point in uint id[1] : VertexID, inout LineStream<S> outData) {
        }
    """)

    assert "geometry {" in output
    assert "@ maxvertexcount(3)" in output
    assert (
        "void main(in point uint id[1] @ VertexID, inout LineStream<S> outData)"
        in output
    )
    parse_crossgl(output)


def test_codegen_tessellation_stages():
    output = generate_crossgl(TESSELLATION_HLSL)
    lowered = output.lower()
    assert "tessellation_control" in lowered
    assert "tessellation_evaluation" in lowered
    parse_crossgl(output)


def test_codegen_tessellation_stage_inference_from_dxc_main_attributes():
    hlsl = textwrap.dedent("""
        struct DSFoo {
            float Edges[4] : SV_TessFactor;
            float Inside[2] : SV_InsideTessFactor;
        };

        struct HSFoo {
            float3 pos : POSITION;
        };

        DSFoo PatchFoo(InputPatch<HSFoo, 16> ip, uint patchID : SV_PrimitiveID) {
            DSFoo output;
            output.Edges[0] = ip[patchID].pos.x;
            output.Inside[0] = ip[patchID].pos.y;
            return output;
        }

        [domain("quad")]
        [partitioning("fractional_odd")]
        [outputtopology("triangle_cw")]
        [outputcontrolpoints(16)]
        [patchconstantfunc("PatchFoo")]
        HSFoo main(InputPatch<HSFoo, 16> patch, uint i : SV_OutputControlPointID) {
            HSFoo output;
            output.pos = patch[i].pos;
            return output;
        }

        [domain("quad")]
        float4 DomainMain(
            OutputPatch<HSFoo, 16> patch,
            DSFoo input,
            float2 uv : SV_DomainLocation
        ) : SV_Position {
            return float4(patch[0].pos, 1.0);
        }
        """)

    output = generate_crossgl(hlsl)

    assert "tessellation_control {" in output
    assert "tessellation_evaluation {" in output
    assert '@domain("quad")' in output
    parse_crossgl(output)


def test_codegen_mesh_task_stages():
    output = generate_crossgl(MESH_TASK_HLSL)
    lowered = output.lower()
    assert "mesh" in lowered
    assert "task" in lowered


def test_codegen_node_shader_attribute_reparses_from_dxc_callgraph():
    # Source: microsoft/DirectXShaderCompiler@d6e0ca4a0c25b13ed676c8ba16839c3eb9fcc652
    # tools/clang/test/HLSLFileCheck/validation/callgraph/deriv-in-nested-fn-node-lib68-launch.hlsl
    code = textwrap.dedent("""
        [noinline] export
        void intermediate() {
        }

        [shader("node")]
        [NodeLaunch("thread")]
        void main() {
            intermediate();
        }
    """).strip()

    crossgl = generate_crossgl(code)

    # [shader("node")] makes main the entry of a CrossGL node stage, and its attributes the node's.
    assert "node {" in crossgl
    assert "shader(" not in crossgl

    shader_ast = parse_crossgl(crossgl)
    main = shader_ast.stages[ShaderStage.NODE].entry_point

    assert main.name == "main"
    assert [
        (attr.name, [arg.value for arg in attr.arguments]) for attr in main.attributes
    ] == [("node_launch", ["thread"])]
    assert [function.name for function in shader_ast.functions] == ["intermediate"]


def test_codegen_pascal_case_mesh_attributes_infer_stage():
    code = textwrap.dedent("""
        struct VertexOut {
            float4 position : SV_Position;
        };

        [NumThreads(128, 1, 1)]
        [OutputTopology("triangle")]
        void main(
            out indices uint3 tris[1],
            out vertices VertexOut verts[1]
        ) {
            SetMeshOutputCounts(1, 1);
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "mesh {" in crossgl
    assert "@ NumThreads(128, 1, 1)" in crossgl
    assert '@ OutputTopology("triangle")' in crossgl
    assert "@ indices out uvec3 tris[1]" in crossgl
    assert "@ vertices out VertexOut verts[1]" in crossgl
    assert "SetMeshOutputCounts(1, 1);" in crossgl

    shader_ast = parse_crossgl(crossgl)
    assert ShaderStage.MESH in shader_ast.stages


def test_codegen_plain_numthreads_dispatch_mesh_main_infers_task_stage():
    code = textwrap.dedent("""
        struct Payload {
            uint meshlet;
        };

        groupshared Payload s_Payload;

        [RootSignature(ROOT_SIG)]
        [NumThreads(32, 1, 1)]
        void main(
            uint gtid : SV_GroupThreadID,
            uint dtid : SV_DispatchThreadID,
            uint gid : SV_GroupID
        ) {
            bool visible = dtid < 4;
            if (visible) {
                s_Payload.meshlet = dtid;
            }

            DispatchMesh(1, 1, 1, s_Payload);
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "task {" in crossgl
    assert "compute {" not in crossgl
    assert "@ NumThreads(32, 1, 1)" in crossgl
    assert "DispatchMesh(1, 1, 1, s_Payload);" in crossgl

    shader_ast = parse_crossgl(crossgl)
    assert ShaderStage.TASK in shader_ast.stages
    assert ShaderStage.COMPUTE not in shader_ast.stages


def test_codegen_mesh_payload_parameters_roundtrip():
    code = textwrap.dedent("""
        struct MeshPayload {
            uint meshlet;
        };

        struct VertexOut {
            float4 position : SV_Position;
        };

        struct PrimitiveOut {
            bool culled : SV_CullPrimitive;
            uint layer : SV_RenderTargetArrayIndex;
        };

        groupshared MeshPayload payload;

        [shader("amplification")]
        [numthreads(1, 1, 1)]
        void ASMain() {
            payload.meshlet = 7u;
            DispatchMesh(1, 1, 1, payload);
        }

        [shader("mesh")]
        [numthreads(32, 1, 1)]
        [outputtopology("triangle")]
        void MSMain(
            in payload MeshPayload payload,
            out vertices VertexOut verts[3],
            out indices uint3 tris[1],
            out primitives PrimitiveOut prims[1]
        ) {
            SetMeshOutputCounts(3, 1);
            verts[0].position = float4(
                float(payload.meshlet), 0.0, 0.0, 1.0
            );
            tris[0] = uint3(0, 1, 2);
            prims[0].culled = false;
            prims[0].layer = 0u;
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "task {" in crossgl
    assert "mesh {" in crossgl
    assert "groupshared MeshPayload payload;" in crossgl
    assert "@ mesh_payload in MeshPayload payload" in crossgl
    assert "@ vertices out VertexOut verts[3]" in crossgl
    assert "@ indices out uvec3 tris[1]" in crossgl
    assert "@ primitives out PrimitiveOut prims[1]" in crossgl
    assert "DispatchMesh(1, 1, 1, payload);" in crossgl
    assert "SetMeshOutputCounts(3, 1);" in crossgl

    hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))

    assert "groupshared MeshPayload payload;" in hlsl
    assert "DispatchMesh(1, 1, 1, payload);" in hlsl
    assert "in payload MeshPayload payload" in hlsl
    assert "out vertices VertexOut verts[3]" in hlsl
    assert "out indices uint3 tris[1]" in hlsl
    assert "out primitives PrimitiveOut prims[1]" in hlsl
    assert ": mesh_payload" not in hlsl


def test_codegen_mesh_dispatch_mesh_id_semantic_roundtrip():
    code = textwrap.dedent("""
        struct VertexOut {
            float4 position : SV_Position;
        };

        [shader("mesh")]
        [numthreads(32, 1, 1)]
        [outputtopology("triangle")]
        void MSMain(
            uint3 dispatchMeshId : SV_DispatchMeshID,
            uint3 groupId : SV_GroupID,
            uint3 groupThreadId : SV_GroupThreadID,
            uint groupIndex : SV_GroupIndex,
            out vertices VertexOut verts[3],
            out indices uint3 tris[1]
        ) {
            SetMeshOutputCounts(3, 1);
            verts[0].position = float4(
                float(dispatchMeshId.x + groupId.x + groupThreadId.x + groupIndex),
                0.0,
                0.0,
                1.0
            );
            tris[0] = uint3(0, 1, 2);
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "uvec3 dispatchMeshId @ mesh_DispatchMeshID" in crossgl
    assert "uvec3 groupId @ gl_WorkGroupID" in crossgl
    assert "uvec3 groupThreadId @ gl_LocalInvocationID" in crossgl
    assert "uint groupIndex @ gl_LocalInvocationIndex" in crossgl

    hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))

    assert "uint3 dispatchMeshId : SV_DispatchMeshID" in hlsl
    assert "uint3 groupId : SV_GroupID" in hlsl
    assert "uint3 groupThreadId : SV_GroupThreadID" in hlsl
    assert "uint groupIndex : SV_GroupIndex" in hlsl
    assert "mesh_DispatchMeshID" not in hlsl
    assert "gl_WorkGroupID" not in hlsl
    assert "gl_LocalInvocationID" not in hlsl
    assert "gl_LocalInvocationIndex" not in hlsl


def test_codegen_mesh_view_id_semantic_roundtrip():
    code = textwrap.dedent("""
        struct VertexOut {
            float4 position : SV_Position;
        };

        [shader("mesh")]
        [numthreads(32, 1, 1)]
        [outputtopology("triangle")]
        void MSMain(
            uint viewId : SV_ViewID,
            out vertices VertexOut verts[3],
            out indices uint3 tris[1]
        ) {
            SetMeshOutputCounts(3, 1);
            verts[0].position = float4(float(viewId), 0.0, 0.0, 1.0);
            tris[0] = uint3(0, 1, 2);
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "uint viewId @ gl_ViewIndex" in crossgl

    hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))

    assert "uint viewId : SV_ViewID" in hlsl
    assert "gl_ViewIndex" not in hlsl


def test_codegen_raytracing_stage():
    output = generate_crossgl(RAYTRACING_HLSL)
    assert "ray_generation" in output.lower()


def test_codegen_rayquery_stage_roundtrip_drops_native_shader_attribute():
    output = generate_crossgl(RAY_QUERY_HLSL)

    assert "ray_generation" in output.lower()
    assert "@ shader" not in output
    # The query keeps its DXR type and flags in CrossGL.
    assert "RayQuery<RAY_FLAG_NONE> rq;" in output
    assert "rq.TraceRayInline(accel, RAY_FLAG_NONE, 255, ray);" in output
    assert "rq.Proceed()" in output
    assert "rq.CommitNonOpaqueTriangleHit();" in output
    assert "uint status = rq.CommittedStatus();" in output
    assert "float t = rq.CommittedRayT();" in output

    shader_ast = parse_crossgl(output)
    assert ShaderStage.RAY_GENERATION in shader_ast.stages


def test_codegen_texture_sample_mapping():
    output = generate_crossgl(TEXTURE_SAMPLE_HLSL)
    assert "texture(tex, samp, uv)" in output
    assert "texture_sample" not in output


def test_codegen_unity_urp_texture_macros_default_to_native_sampling():
    output = generate_crossgl("""
        TEXTURE2D(_BaseMap);
        SAMPLER(sampler_BaseMap);
        struct Varyings { float2 uv : TEXCOORD0; };
        half4 frag(Varyings IN) : SV_Target
        {
            half4 color = SAMPLE_TEXTURE2D(_BaseMap, sampler_BaseMap, IN.uv);
            return color;
        }
    """)

    assert "texture2D _BaseMap;" in output
    assert "sampler sampler_BaseMap;" in output
    assert "texture(_BaseMap, sampler_BaseMap, IN.uv)" in output
    assert "TEXTURE2D" not in output
    assert "SAMPLER(" not in output
    assert "SAMPLE_TEXTURE2D" not in output
    parse_crossgl(output)


def test_codegen_texture2dms_operator_index_from_microsoft_docs():
    # Source: Microsoft Texture2DMS::Operator docs.
    output = generate_crossgl("""
        Texture2DMS<float4> texMs : register(t0);

        float4 main(uint2 pos : TEXCOORD0) : SV_Target0 {
            return texMs[pos];
        }
    """)

    assert "return texelFetch(texMs, pos, 0);" in output
    assert "texMs[pos]" not in output
    parse_crossgl(output)


def test_codegen_texture2dms_sample_operator_from_microsoft_docs():
    # Source: Microsoft Texture2DMS::sample.Operator docs.
    output = generate_crossgl("""
        Texture2DMS<float4, 8> texMs : register(t0);

        float4 main(uint2 pos : TEXCOORD0) : SV_Target0 {
            return texMs.sample[2][pos];
        }
    """)

    assert "return texelFetch(texMs, pos, 2);" in output
    assert "texMs.sample[2][pos]" not in output
    parse_crossgl(output)


def test_codegen_sampled_texture_operator_index_from_microsoft_docs():
    # Source: Microsoft Texture2D::Operator docs. The sampled texture operator
    # reads mip level zero; HLSL Load handles explicit mip levels separately.
    output = generate_crossgl("""
        Texture1D<float4> ramp : register(t0);
        Texture2D<float4> colorMap : register(t1);
        Texture2DArray<float4> layers : register(t2);
        Texture3D<float4> volume : register(t3);
        Texture2D<float4> textures[2] : register(t4);

        float4 main(
            uint x : TEXCOORD0,
            uint2 pixel : TEXCOORD1,
            uint3 pixelLayer : TEXCOORD2,
            uint3 voxel : TEXCOORD3,
            uint slot : TEXCOORD4
        ) : SV_Target0 {
            return ramp[x] + colorMap[pixel] + layers[pixelLayer]
                + volume[voxel] + textures[slot][pixel];
        }
    """)

    assert "texelFetch(ramp, x, 0)" in output
    assert "texelFetch(colorMap, pixel, 0)" in output
    assert "texelFetch(layers, pixelLayer, 0)" in output
    assert "texelFetch(volume, voxel, 0)" in output
    assert "texelFetch(textures[slot], pixel, 0)" in output
    assert "colorMap[pixel]" not in output
    assert "layers[pixelLayer]" not in output
    assert "volume[voxel]" not in output
    assert "textures[slot][pixel]" not in output
    parse_crossgl(output)


def test_codegen_sv_target_index_roundtrips_to_hlsl_semantic():
    output = generate_crossgl("""
        float4 PSMain(float2 uv : TEXCOORD0) : SV_Target1 {
            return float4(uv, 0.0, 1.0);
        }
    """)

    assert "@ gl_FragData[1]" in output

    regenerated_hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(output))

    assert "float4 PSMain(float2 uv : TexCoord0): SV_TARGET1" in regenerated_hlsl
    assert "gl_FragData" not in regenerated_hlsl


def test_codegen_canonicalizes_dynamic_render_target_and_depth_semantics():
    output = generate_crossgl("""
        struct PSOutput {
            float4 color : SV_Target8;
            float depth : SV_DEPTHGREATEREQUAL;
        };

        [shader("fragment")]
        PSOutput PSMain(float2 uv : TEXCOORD0, out float fallbackDepth : SV_DEPTHLESSEQUAL) {
            PSOutput output;
            output.color = float4(uv, 0.0, 1.0);
            output.depth = 1.0;
            fallbackDepth = output.depth;
            return output;
        }
    """)

    assert "vec4 color @ gl_FragData[8];" in output
    # The direction each semantic promises stays as CrossGL's conservative depth layout.
    assert "float depth @ gl_FragDepth @ depth_greater;" in output
    assert "out float fallbackDepth @ gl_FragDepth @ depth_less" in output
    assert "@ SV_Target8" not in output
    assert "@ SV_DEPTHGREATEREQUAL" not in output
    assert "@ SV_DEPTHLESSEQUAL" not in output
    parse_crossgl(output)


def test_codegen_canonicalizes_stencil_ref_semantic():
    output = generate_crossgl("""
        struct PSOutput {
            float4 color : SV_Target0;
            uint stencil : SV_StencilRef;
        };

        [shader("fragment")]
        PSOutput PSMain(float4 position : SV_Position) {
            PSOutput output;
            output.color = float4(1.0, 0.0, 0.0, 1.0);
            output.stencil = 7;
            return output;
        }
    """)

    assert "uint stencil @ gl_FragStencilRefEXT;" in output
    assert "@ SV_StencilRef" not in output
    parse_crossgl(output)

    regenerated_hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(output))

    assert "uint stencil: SV_StencilRef;" in regenerated_hlsl


def test_codegen_fragment_sv_position_parameter_imports_as_frag_coord():
    fragment_output = generate_crossgl("""
        float4 PSMain(float4 pos : SV_Position) : SV_Target0 {
            return float4(pos.xy, 0.0, 1.0);
        }
    """)

    assert "vec4 PSMain(vec4 pos @ gl_FragCoord) @ gl_FragData[0]" in fragment_output
    assert "@ gl_Position" not in fragment_output
    parse_crossgl(fragment_output)

    vertex_output = generate_crossgl("""
        float4 VSMain(float3 position : POSITION) : SV_Position {
            return float4(position, 1.0);
        }
    """)

    assert "vec4 VSMain(vec3 position @ Position) @ gl_Position" in vertex_output
    assert "@ gl_FragCoord" not in vertex_output
    parse_crossgl(vertex_output)


def test_codegen_fragment_sv_coverage_parameter_imports_as_sample_mask_input():
    fragment_output = generate_crossgl("""
        float4 PSMain(uint coverage : SV_Coverage) : SV_Target0 {
            return float4(float(coverage), 0.0, 0.0, 1.0);
        }
    """)

    assert "uint coverage @ gl_SampleMaskIn" in fragment_output
    assert "uint coverage @ gl_SampleMask)" not in fragment_output
    parse_crossgl(fragment_output)

    output_mask = generate_crossgl("""
        uint PSMain() : SV_Coverage {
            return 1u;
        }
    """)

    assert "uint PSMain() @ gl_SampleMask" in output_mask
    assert "@ gl_SampleMaskIn" not in output_mask
    parse_crossgl(output_mask)


def test_codegen_register_bindings_emitted():
    output = generate_crossgl(REGISTER_BINDINGS_HLSL)
    assert "@ register" in output


def test_codegen_numthreads_attribute_emitted():
    output = generate_crossgl(NUMTHREADS_HLSL)
    assert "@ numthreads" in output


def test_codegen_enum_and_typedef():
    output = generate_crossgl(ENUM_TYPEDEF_HLSL)
    assert "enum BlendMode" in output
    assert "typedef vec4 Color;" in output
    parse_crossgl(output)


def test_codegen_using_alias_declarations_from_hlsl_spec():
    hlsl = textwrap.dedent("""
        using Float = float;
        using Color = vector<float, 4>;
        using IndexPair = int[2];

        Color main(Color input) : SV_Target0 {
            Float bias = 0.0;
            IndexPair indices;
            return input + Color(bias, bias, bias, 0.0);
        }
    """)

    output = generate_crossgl(hlsl)

    assert "typedef float Float;" in output
    assert "typedef vec4 Color;" in output
    assert "typedef int IndexPair[2];" in output
    assert "Color main(Color input) @ gl_FragData[0]" in output
    parse_crossgl(output)


def test_codegen_block_scope_typedef_from_dxc_linalg_vectors_reparse():
    hlsl = textwrap.dedent("""
        ByteAddressBuffer BAB : register(t0);

        [numthreads(4, 4, 4)]
        void main(uint ID : SV_GroupID) {
          typedef vector<half, 16> half16;
          half16 srcF16 = BAB.Load<half16>(128);
        }
    """)

    # DXC's linalg tests compile with -enable-16bit-types, so ``half`` has 16 bits.
    output = generate_crossgl(hlsl, enable_16bit_types=True)

    assert "typedef CoopVec<float16,16> half16;" in output
    assert "half16 srcF16 = coopVecLoad<16, float16>(BAB, 128);" in output


def test_codegen_block_scope_type_aliases_stay_typedefs():
    # Reproducer from #3309, extended with block-scope ``typedef`` and ``using``.
    hlsl = textwrap.dedent("""
        RWStructuredBuffer<float> outp : register(u0);
        typedef float real;

        [numthreads(1, 1, 1)]
        void main(uint3 id : SV_DispatchThreadID) {
            typedef float2 pair;
            using count = uint;
            real x = real(outp[id.x]);
            pair p = pair(x, 2.0);
            count n = (count)p.y;
            outp[id.x] = x * p.y + n;
        }
    """)

    output = generate_crossgl(hlsl)

    assert "typedef float real;" in output
    assert "type real" not in output
    assert "        typedef vec2 pair;\n" in output
    assert "        typedef uint count;\n" in output
    assert "real x = real(outp[id.x]);" in output
    assert "pair p = pair(x, 2.0);" in output
    parse_crossgl(output)


def test_codegen_typedef_element_in_template_vector_and_matrix():
    hlsl = textwrap.dedent("""
        typedef float real;
        typedef real real2;
        RWStructuredBuffer<float> outp : register(u0);

        [numthreads(1, 1, 1)]
        void main(uint3 id : SV_DispatchThreadID) {
            vector<real, 2> d = vector<real, 2>(outp[1], 2.0);
            vector<real2, 3> v3 = vector<real2, 3>(outp[1], 2.0, 3.0);
            matrix<real, 2, 2> m = matrix<real, 2, 2>(outp[1], 0.0, 0.0, 1.0);
            real r = outp[2];
            outp[0] = d.x + d.y + v3.z + r + m[0][0];
        }
    """)

    output = generate_crossgl(hlsl)

    assert "typedef float real;" in output
    assert "typedef real real2;" in output
    assert "vec2 d = vec2(outp[1], 2.0);" in output
    assert "vec3 v3 = vec3(outp[1], 2.0, 3.0);" in output
    assert "mat2 m = mat2(outp[1], 0.0, 0.0, 1.0);" in output
    assert "None(" not in output
    parse_crossgl(output)


def test_codegen_unresolvable_template_vector_and_matrix_element_refused():
    vector_hlsl = textwrap.dedent("""
        void main() {
            vector<UnknownScalar, 2> v = vector<UnknownScalar, 2>(1.0, 2.0);
        }
    """)
    with pytest.raises(
        DirectXImportRefused,
        match=r"vector<UnknownScalar, 2> has no CrossGL vector type",
    ):
        generate_crossgl(vector_hlsl)

    matrix_hlsl = textwrap.dedent("""
        void main() {
            matrix<UnknownScalar, 2, 2> m = matrix<UnknownScalar, 2, 2>(1.0, 0.0, 0.0, 1.0);
        }
    """)
    with pytest.raises(
        DirectXImportRefused,
        match=r"matrix<UnknownScalar, 2, 2> has no CrossGL matrix type",
    ):
        generate_crossgl(matrix_hlsl)


def test_codegen_block_scope_class_declarations_from_dxc_spec_reparse():
    # Source: https://github.com/microsoft/DirectXShaderCompiler
    # Commit: 517dd5eb5d8cbb46c15fc1230acac1d2f4779092
    # Path: tools/clang/test/SemaHLSL/spec.hlsl
    hlsl = textwrap.dedent("""
        namespace ns_general {
          void subobjects() {
            class Class { uint field; };
            class SuperClass { Class C; uint field; };

            Class C = { 0 };
            SuperClass SC = { 0, 0 };
          }
        }
    """)

    output = generate_crossgl(hlsl)

    assert "class Class;" not in output
    assert "class SuperClass;" not in output
    assert "Class C = {0};" in output
    assert "SuperClass SC = {0, 0};" in output
    parse_crossgl(output)


def test_codegen_anonymous_struct_array_typedef_from_dxc_codegen_debug_tests():
    hlsl = textwrap.dedent("""
        typedef struct { int a[4]; float2 b[2]; } type[3];

        int main() : OUT {
            type var = (type)0;
            return var[0].a[0];
        }
    """)

    output = generate_crossgl(hlsl)

    assert "typedef AnonymousStruct_type type[3];" in output
    assert "struct AnonymousStruct_type" in output
    parse_crossgl(output)


def test_codegen_directx_samples_alias_and_scoped_types_parse_crossgl():
    hlsl = textwrap.dedent("""
        typedef BuiltInTriangleIntersectionAttributes MyAttributes;

        float GetDistance(
            in float3 position,
            in SignedDistancePrimitive::Enum primitiveType
        ) {
            SignedDistancePrimitive::Enum localPrimitive =
                (SignedDistancePrimitive::Enum) primitiveType;
            return position.x;
        }

        void MyClosestHitShader(inout RayPayload payload, in MyAttributes attr) {
        }
    """)

    output = generate_crossgl(hlsl)

    assert "typedef BuiltInTriangleIntersectionAttributes MyAttributes;" in output
    assert "SignedDistancePrimitive_Enum primitiveType" in output
    assert "SignedDistancePrimitive_Enum localPrimitive" in output
    assert "SignedDistancePrimitive_Enum(primitiveType)" in output
    parse_crossgl(output)


def test_codegen_attributes_emitted():
    output = generate_crossgl(ATTRIBUTE_HLSL)
    lowered = output.lower()
    assert "@domain" in lowered
    assert "@ partitioning" in lowered
    assert "@ outputtopology" in lowered
    assert "@ outputcontrolpoints" in lowered
    assert "@ patchconstantfunc" in lowered
    # [earlydepthstencil] is CrossGL's early_fragment_tests stage layout, not a function attribute.
    assert "layout(early_fragment_tests) in;" in lowered
    assert "@ earlydepthstencil" not in lowered


def test_codegen_extra_attributes_emitted():
    output = generate_crossgl(EXTRA_ATTRIBUTES_HLSL)
    lowered = output.lower()
    assert "@ unroll" in lowered
    assert "@loop" in lowered
    assert "@ branch" in lowered
    assert "@ flatten" in lowered
    assert "@ maxtessfactor" in lowered
    assert "@ instance" in lowered
    assert "@ fastopt" in lowered
    assert "@ allow_uav_condition" in lowered


def test_codegen_cxx11_namespaced_resource_attribute_passthrough():
    hlsl = textwrap.dedent("""
        [[vk::binding(3, 1)]]
        Texture2D<float4> texture2 : register(t0, space0);
        """).strip()

    output = generate_crossgl(hlsl)

    assert "@ vk_binding(3, 1)" in output
    assert "@ register(t0, space0)" in output
    assert "texture2D texture2;" in output


def test_codegen_subpass_input_globals_reparse_crossgl():
    hlsl = textwrap.dedent("""
        [[vk::input_attachment_index(0)]][[vk::binding(0)]] SubpassInput in_color_r;
        [[vk::input_attachment_index(1)]][[vk::binding(1)]] SubpassInput in_color_g;
        [[vk::input_attachment_index(2)]][[vk::binding(2)]] SubpassInput in_color_b;

        float4 main() : SV_TARGET0
        {
            float4 color_r = in_color_r.SubpassLoad();
            float4 color_g = in_color_g.SubpassLoad();
            float4 color_b = in_color_b.SubpassLoad();

            return color_r + color_g + color_b;
        }
        """).strip()

    output = generate_crossgl(hlsl)
    reparsed = parse_crossgl(output)

    assert "@ input_attachment_index(0)" in output
    assert "@ binding(0)" in output
    # A subpass input is an input attachment, not a sampled texture.
    assert "subpassInput in_color_r;" in output
    assert "vec4 color_r = subpassLoad(in_color_r);" in output
    assert reparsed.global_variables[0].name == "in_color_r"
    assert reparsed.global_variables[0].attributes[0].name == "input_attachment_index"


def test_codegen_subpass_input_binding_set_from_dxc_reparse_crossgl():
    # Source: microsoft/DirectXShaderCompiler@d6e0ca4a0c25b13ed676c8ba16839c3eb9fcc652
    # tools/clang/test/CodeGenSPIRV/vk.subpass-input.binding.hlsl
    hlsl = textwrap.dedent("""
        [[vk::input_attachment_index(2), vk::binding(5, 3)]]
        SubpassInput SI2;

        void main() {
        }
        """).strip()

    output = generate_crossgl(hlsl)
    reparsed = parse_crossgl(output)

    assert "@ input_attachment_index(2)" in output
    assert "@ binding(5)" in output
    assert "@ set(3)" in output
    assert "@ binding(5, 3)" not in output
    assert reparsed.global_variables[0].attributes[1].name == "binding"
    assert reparsed.global_variables[0].attributes[2].name == "set"


def test_codegen_cxx11_namespaced_cbuffer_attribute_passthrough():
    hlsl = textwrap.dedent("""
        [[vk::push_constant]]
        cbuffer PushConstants : register(b0, space1) {
            float4 tint : packoffset(c0);
        };
        """).strip()

    output = generate_crossgl(hlsl)

    assert "@ push_constant" in output
    assert "@ register(b0, space1)" in output
    assert "cbuffer PushConstants" in output
    assert "vec4 tint;" in output


def test_codegen_cbuffer_effect_annotation_before_body_reparse():
    hlsl = textwrap.dedent("""
        cbuffer FrameData : register(b0, space1)
        <
            string UIName = "Frame";
            bool Visible = true;
        >
        {
            row_major float4x4 viewProj : packoffset(c0);
            precise float exposure : packoffset(c4.x);
        };
        """).strip()

    output = generate_crossgl(hlsl)

    assert "@ register(b0, space1)" in output
    assert "@ row_major" in output
    assert "@ packoffset(c0)" in output
    assert "@ packoffset(c4.x)" in output
    assert "precise float exposure;" in output
    assert "UIName" not in output
    assert "Visible" not in output
    parse_crossgl(output)


def test_codegen_anonymous_old_style_cbuffer_uses_synthetic_name():
    hlsl = textwrap.dedent("""
        cbuffer : register(b1)
        {
            float4 a;
            int2 b;
        };
        """).strip()

    output = generate_crossgl(hlsl)

    assert "@ register(b1)" in output
    assert "cbuffer AnonymousCBuffer_b1" in output
    assert "vec4 a;" in output
    assert "ivec2 b;" in output


def test_codegen_cbuffer_member_layout_metadata_passthrough():
    hlsl = textwrap.dedent("""
        cbuffer Material : register(b0) {
            row_major float4x4 transform : packoffset(c0);
            float roughness : packoffset(c4.x);
        };
        """).strip()

    output = generate_crossgl(hlsl)

    assert "@ row_major" in output
    assert "@ packoffset(c0)" in output
    assert "@ packoffset(c4.x)" in output
    assert "mat4 transform;" in output
    assert "float roughness;" in output

    shader_ast = parse_crossgl(output)
    cbuffer = shader_ast.cbuffers[0]
    transform, roughness = cbuffer.members
    assert [attr.name for attr in transform.attributes] == [
        "row_major",
        "packoffset",
    ]
    assert transform.attributes[1].arguments[0].name == "c0"
    assert [attr.name for attr in roughness.attributes] == ["packoffset"]
    roughness_offset = roughness.attributes[0].arguments[0]
    assert roughness_offset.object.name == "c4"
    assert roughness_offset.member == "x"

    regenerated_hlsl = TranslatorHLSLCodeGen().generate(shader_ast)
    assert "row_major float4x4 transform : packoffset(c0);" in regenerated_hlsl
    assert "float roughness : packoffset(c4.x);" in regenerated_hlsl


def test_codegen_matrix_layout_qualifiers_from_hlsl_variable_syntax():
    # Source: Microsoft Learn HLSL variable syntax documents row_major and
    # column_major as variable modifiers.
    # URL: https://learn.microsoft.com/windows/win32/direct3dhlsl/dx-graphics-hlsl-variable-syntax
    hlsl = textwrap.dedent("""
        row_major float2x3 g_row;
        column_major float3x2 g_col;

        struct Layouts {
            row_major float4x4 transform;
        };

        float3 UseLayout(row_major float2x3 input, column_major float2x3 fallback) {
            row_major float2x3 local = input;
            return local[0] + fallback[0];
        }
        """).strip()

    output = generate_crossgl(hlsl)

    assert "@ row_major\n    mat3x2 g_row;" in output
    assert "@ column_major\n    mat2x3 g_col;" in output
    assert "@ row_major\n        mat4 transform;" in output
    assert (
        "vec3 UseLayout(@ row_major mat3x2 input, " "@ column_major mat3x2 fallback)"
    ) in output
    assert "@ row_major\n        mat3x2 local = input;" in output
    assert "return transpose(local)[0] + transpose(fallback)[0];" in output

    shader_ast = parse_crossgl(output)
    assert [attr.name for attr in shader_ast.global_variables[0].attributes] == [
        "row_major"
    ]
    assert [attr.name for attr in shader_ast.global_variables[1].attributes] == [
        "column_major"
    ]
    assert [attr.name for attr in shader_ast.structs[0].members[0].attributes] == [
        "row_major"
    ]
    assert [attr.name for attr in shader_ast.functions[0].parameters[0].attributes] == [
        "row_major"
    ]
    assert [attr.name for attr in shader_ast.functions[0].parameters[1].attributes] == [
        "column_major"
    ]
    assert [
        attr.name for attr in shader_ast.functions[0].body.statements[0].attributes
    ] == ["row_major"]


def test_codegen_cbuffer_name_matching_struct_is_renamed_for_crossgl():
    # Source: microsoft/DirectX-Graphics-Samples
    # Libraries/D3D12RaytracingFallback/src/GpuBvh2CopyBindings.h
    hlsl = textwrap.dedent("""
        struct DispatchWidthConstant
        {
            uint DispatchWidth;
        };

        cbuffer DispatchWidthConstant : register(b0)
        {
            DispatchWidthConstant Constants;
        };

        float main() : SV_Target0
        {
            return Constants.DispatchWidth;
        }
        """).strip()

    output = generate_crossgl(hlsl)

    assert "struct DispatchWidthConstant" in output
    assert "@ register(b0)" in output
    assert "cbuffer DispatchWidthConstant_1" in output
    assert "DispatchWidthConstant Constants;" in output
    parse_crossgl(output)


def test_codegen_cbuffer_struct_named_crossgl_keyword_is_renamed():
    # Reduced from microsoft/DirectXShaderCompiler@main
    # tools/clang/test/CodeGenSPIRV/vk.layout.cbuffer.fxc.matrix.struct.hlsl
    hlsl = textwrap.dedent("""
        cbuffer buffer0 {
            struct layout {
                float1x2 foo;
            } bar;
        };

        float4 main(float4 color : COLOR) : SV_Target {
            color.x += bar.foo._12;
            return color;
        }
        """).strip()

    output = generate_crossgl(hlsl)

    assert "struct layout_ {" in output
    assert "layout_ bar;" in output
    assert "layout bar;" not in output
    parse_crossgl(output)


def test_codegen_duplicate_cbuffer_names_are_renamed_for_crossgl():
    # Source: microsoft/DirectX-Graphics-Samples
    # Libraries/D3D12RaytracingFallback/src/FallbackLayerUnitTests/ReadRootConstants.hlsl
    hlsl = textwrap.dedent("""
        cbuffer Constants : register(b0)
        {
            float4 color0;
        }

        cbuffer Constants : register(b1)
        {
            float4 color1;
        }

        cbuffer Constants : register(b2)
        {
            float4 color2;
        }

        float4 main() : SV_Target0
        {
            return color0 + color1 + color2;
        }
        """).strip()

    output = generate_crossgl(hlsl)

    assert "cbuffer Constants {" in output
    assert "cbuffer Constants_1 {" in output
    assert "cbuffer Constants_2 {" in output
    assert "@ register(b0)" in output
    assert "@ register(b1)" in output
    assert "@ register(b2)" in output
    parse_crossgl(output)


def test_codegen_hlsl_tbuffer_roundtrips_with_texture_register():
    hlsl = textwrap.dedent("""
        tbuffer LookupData : register(t3, space2) {
            float4 values[4] : packoffset(c0);
            float scale : packoffset(c4.x);
        };
        """).strip()

    output = generate_crossgl(hlsl)

    assert "@ tbuffer" in output
    assert "@ register(t3, space2)" in output
    assert "cbuffer LookupData" in output
    assert "vec4 values[4];" in output
    assert "@ packoffset(c4.x)" in output

    regenerated_hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(output))

    assert "tbuffer LookupData : register(t3, space2)" in regenerated_hlsl
    assert "float4 values[4] : packoffset(c0);" in regenerated_hlsl
    assert "float scale : packoffset(c4.x);" in regenerated_hlsl


def test_codegen_object_style_constant_and_texture_buffers_roundtrip():
    hlsl = textwrap.dedent("""
        struct FrameConstants {
            float4 tint;
        };

        ConstantBuffer<FrameConstants> frame : register(b2, space1);
        TextureBuffer<FrameConstants> lookup : register(t5, space3);

        float4 main() : SV_Target0 {
            return frame.tint + lookup.tint;
        }
        """).strip()

    output = generate_crossgl(hlsl)

    assert "ConstantBuffer<FrameConstants> frame;" in output
    assert "@ register(b2, space1)" in output
    assert "TextureBuffer<FrameConstants> lookup;" in output
    assert "@ register(t5, space3)" in output

    regenerated_hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(output))

    assert (
        "ConstantBuffer<FrameConstants> frame : register(b2, space1);"
        in regenerated_hlsl
    )
    assert (
        "TextureBuffer<FrameConstants> lookup : register(t5, space3);"
        in regenerated_hlsl
    )
    assert "return (frame.tint + lookup.tint);" in regenerated_hlsl


def test_codegen_resource_binding_aliases_from_microsoft_docs():
    # Source: https://learn.microsoft.com/en-us/windows/win32/direct3d12/resource-binding-in-hlsl
    hlsl = textwrap.dedent("""
        Texture2D terrain[] : register(t8);
        Sampler samp : register(s0);

        struct Data
        {
            UINT index;
            float4 color;
        };

        struct Stuff
        {
            float2 factor;
            UINT drawID;
        };

        ConstantBuffer<Data> myData : register(b0);
        ConstantBuffer<Stuff> myStuff[][3][8] : register(b2, space3);

        float4 main(uint idx : TEXCOORD0, float2 uv : TEXCOORD1) : SV_Target0
        {
            return terrain[idx].Sample(samp, uv) + myData.color;
        }
        """).strip()

    output = generate_crossgl(hlsl)

    assert "sampler samp;" in output
    assert "uint index;" in output
    assert "uint drawID;" in output
    assert "ConstantBuffer<Stuff> myStuff[][3][8];" in output
    assert "Sampler samp" not in output
    assert "UINT index" not in output
    assert "UINT drawID" not in output

    parse_crossgl(output)


def test_codegen_waveops_include_helper_lanes_attribute_passthrough():
    hlsl = textwrap.dedent("""
        [WaveOpsIncludeHelperLanes]
        float4 main(bool predicate : TEXCOORD0) : SV_Target0 {
            return QuadAny(predicate) ? 1.0.xxxx : 0.0.xxxx;
        }
        """).strip()

    output = generate_crossgl(hlsl)

    assert "@ WaveOpsIncludeHelperLanes" in output
    assert "QuadAny(predicate)" in output


def test_codegen_wave_size_attribute_passthrough():
    hlsl = textwrap.dedent("""
        [WaveSize(32)]
        [numthreads(8, 1, 1)]
        void main(uint3 tid : SV_DispatchThreadID) {
        }
        """).strip()

    output = generate_crossgl(hlsl)

    assert "@ WaveSize(32)" in output
    assert "@ numthreads(8, 1, 1)" in output


def test_codegen_is_helper_lane_intrinsic_from_sm66_imports_fragment_builtin():
    # Source: Microsoft DirectX-Specs HLSL Shader Model 6.6, IsHelperLane().
    # URL: https://microsoft.github.io/DirectX-Specs/d3d/HLSL_ShaderModel6_6.html
    crossgl = generate_crossgl("""
        float4 main(float4 color : COLOR0) : SV_Target0 {
            bool helper = IsHelperLane();
            return helper ? float4(0.0) : color;
        }
    """)

    assert "bool helper = gl_HelperInvocation;" in crossgl
    assert "IsHelperLane(" not in crossgl

    glsl = GLSLCodeGen().generate(parse_crossgl(crossgl))
    assert "bool helper = gl_HelperInvocation;" in glsl
    assert "IsHelperLane(" not in glsl


def test_codegen_is_helper_lane_round_trips_to_hlsl():
    # gl_HelperInvocation has no HLSL variable; DXC rejects it as undeclared, so the
    # HLSL generator has to emit the Shader Model 6.6 intrinsic again.
    fragment = generate_crossgl("""
        float4 main(float4 color : COLOR0) : SV_Target0 {
            bool helper = IsHelperLane();
            return helper ? float4(0.0) : color;
        }
    """)
    hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(fragment))
    assert "bool helper = IsHelperLane();" in hlsl
    assert "gl_HelperInvocation" not in hlsl

    compute = generate_crossgl("""
        RWStructuredBuffer<int> outp : register(u1);
        [numthreads(1, 1, 1)]
        void main(uint3 id : SV_DispatchThreadID) {
            bool r = IsHelperLane();
            outp[id.x] = r ? 1 : 0;
        }
    """)
    # Outside pixel shaders IsHelperLane() is false (Shader Model 6.6), which the importer writes as is.
    hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(compute))
    assert "bool r = false;" in hlsl
    assert "IsHelperLane" not in hlsl
    assert "gl_HelperInvocation" not in hlsl


def test_codegen_interlocked_mapping():
    output = generate_crossgl(INTERLOCKED_HLSL)
    assert "atomicAdd" in output


def test_codegen_buffer_method_mapping():
    output = generate_crossgl(BUFFER_OPS_HLSL)
    assert "buffer_load" in output


def test_codegen_byte_address_vector_method_mapping():
    output = generate_crossgl(BYTE_ADDRESS_VECTOR_OPS_HLSL)
    assert "ByteAddressBuffer rawInput;" in output
    assert "RWByteAddressBuffer rawOutput;" in output
    assert "@ register(t3)" in output
    assert "@ register(u4)" in output
    assert "uint scalar = buffer_load(rawInput, offset + 48u);" in output
    assert "uvec2 pair = buffer_load2(rawInput, offset);" in output
    assert "uvec3 triple = buffer_load3(rawOutput, offset + 16u);" in output
    assert "uvec4 quad = buffer_load4(rawOutput, offset + 32u);" in output
    assert "buffer_store(rawOutput, offset + 48u, scalar);" in output
    assert "buffer_store2(rawOutput, offset, pair);" in output
    assert "buffer_store3(rawOutput, offset + 16u, triple);" in output
    assert "buffer_store4(rawOutput, offset + 32u, quad);" in output
    assert ".Load<uint>(" not in output
    assert ".Store<uint>(" not in output
    assert ".Load2(" not in output
    assert ".Store4(" not in output

    regenerated_hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(output))
    assert "ByteAddressBuffer rawInput : register(t3);" in regenerated_hlsl
    assert "RWByteAddressBuffer rawOutput : register(u4);" in regenerated_hlsl
    assert "uint scalar = rawInput.Load((offset + 48u));" in regenerated_hlsl
    assert "uint2 pair = rawInput.Load2(offset);" in regenerated_hlsl
    assert "uint3 triple = rawOutput.Load3((offset + 16u));" in regenerated_hlsl
    assert "uint4 quad = rawOutput.Load4((offset + 32u));" in regenerated_hlsl
    assert "rawOutput.Store((offset + 48u), scalar);" in regenerated_hlsl
    assert "rawOutput.Store2(offset, pair);" in regenerated_hlsl
    assert "rawOutput.Store3((offset + 16u), triple);" in regenerated_hlsl
    assert "rawOutput.Store4((offset + 32u), quad);" in regenerated_hlsl
    assert "buffer_load2(" not in regenerated_hlsl
    assert "buffer_store4(" not in regenerated_hlsl


def test_codegen_rwbyteaddressbuffer_interlocked_add_from_microsoft_docs():
    # Source: Microsoft RWByteAddressBuffer::InterlockedAdd docs.
    code = textwrap.dedent("""
        RWByteAddressBuffer rawBytes : register(u1);

        void main(uint offset : TEXCOORD0) {
            rawBytes.InterlockedAdd(offset, 1u);
            uint original;
            rawBytes.InterlockedAdd(offset + 4u, 2u, original);
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "RWByteAddressBuffer rawBytes;" in crossgl
    assert "@ register(u1)" in crossgl
    assert "atomicAdd(rawBytes, offset, 1u);" in crossgl
    assert "original = atomicAdd(rawBytes, offset + 4u, 2u);" in crossgl
    assert ".InterlockedAdd(" not in crossgl
    parse_crossgl(crossgl)


def test_codegen_rwbyteaddressbuffer_interlocked_family_from_microsoft_docs():
    # Source: Microsoft RWByteAddressBuffer method table and Interlocked docs.
    code = textwrap.dedent("""
        RWByteAddressBuffer rawBytes : register(u1);

        void main(uint offset : TEXCOORD0) {
            uint original;
            rawBytes.InterlockedMax(offset, 5u, original);
            rawBytes.InterlockedCompareExchange(offset + 4u, 3u, 7u, original);
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "RWByteAddressBuffer rawBytes;" in crossgl
    assert "@ register(u1)" in crossgl
    assert "original = atomicMax(rawBytes, offset, 5u);" in crossgl
    assert "original = atomicCompareExchange(rawBytes, offset + 4u, 3u, 7u);" in crossgl
    assert ".InterlockedMax(" not in crossgl
    assert ".InterlockedCompareExchange(" not in crossgl
    parse_crossgl(crossgl)


def test_codegen_byte_address_status_loads_do_not_become_texture_fetches():
    code = textwrap.dedent("""
        ByteAddressBuffer rawInput : register(t0);
        RWByteAddressBuffer rawOutput : register(u0);

        float4 main(uint offset : TEXCOORD0) : SV_Target0 {
            uint status = 0;
            uint scalar = rawInput.Load(offset, status);
            uint2 pair = rawInput.Load2(offset + 8u, status);
            uint4 quad = rawOutput.Load4(offset + 16u, status);
            rawOutput.Store(offset + 4u, scalar);
            bool mapped = CheckAccessFullyMapped(status);
            return mapped ? float4(quad) : float4(pair, scalar, scalar);
        }
    """).strip()

    crossgl, message = hlsl_import_partial_output(generate_crossgl, code)

    assert (
        "DirectX tiled-resource status for Load: CrossGL has no operand for status output"
        in message
    )
    assert (
        "DirectX tiled-resource status for Load2: CrossGL has no operand for status output"
        in message
    )
    assert (
        "DirectX tiled-resource status for Load4: CrossGL has no operand for status output"
        in message
    )
    assert "buffer_load(rawInput, offset)" in crossgl
    assert "buffer_load2(rawInput, offset + 8u)" in crossgl
    assert "buffer_load4(rawOutput, offset + 16u)" in crossgl
    assert "texelFetch(rawInput" not in crossgl
    assert "texelFetch(rawOutput" not in crossgl

    parsed = parse_crossgl(crossgl)
    regenerated_hlsl = TranslatorHLSLCodeGen().generate(parsed)

    assert "uint scalar = rawInput.Load(offset);" in regenerated_hlsl
    assert "uint2 pair = rawInput.Load2((offset + 8u));" in regenerated_hlsl
    assert "uint4 quad = rawOutput.Load4((offset + 16u));" in regenerated_hlsl
    assert "rawOutput.Store((offset + 4u), scalar);" in regenerated_hlsl
    assert "texelFetch(" not in regenerated_hlsl
    assert ", status)" not in regenerated_hlsl


def test_codegen_wave_ops_passthrough():
    output = generate_crossgl(WAVE_OPS_HLSL)
    for intrinsic in [
        "WaveGetLaneIndex()",
        "WaveGetLaneCount()",
        "WaveIsFirstLane()",
        "WaveActiveSum(value)",
        "WaveActiveProduct(value)",
        "WaveActiveMin(value)",
        "WaveActiveMax(value)",
        "WaveActiveAllTrue(predicate)",
        "WaveActiveAnyTrue(predicate)",
        "WaveActiveAllEqual(value)",
        "WaveActiveBallot(predicate)",
        "WaveActiveCountBits(predicate)",
        "WaveReadLaneAt(value, 0u)",
        "WaveReadLaneFirst(value)",
        "WavePrefixSum(value)",
        "WavePrefixProduct(value)",
        "WavePrefixCountBits(predicate)",
        "WaveMatch(value)",
        "WaveMultiPrefixSum(value, ballot)",
        "WaveMultiPrefixCountBits(predicate, ballot)",
        "WaveMultiPrefixProduct(value, ballot)",
        "WaveMultiPrefixBitAnd(value, ballot)",
        "WaveMultiPrefixBitOr(value, ballot)",
        "WaveMultiPrefixBitXor(value, ballot)",
        "QuadReadAcrossX(value)",
        "QuadReadAcrossY(value)",
        "QuadReadAcrossDiagonal(value)",
        "QuadReadLaneAt(value, 2u)",
        "QuadAny(predicate)",
        "QuadAll(predicate)",
    ]:
        assert intrinsic in output
    assert "uvec4 ballot = WaveActiveBallot(predicate);" in output
    assert "uvec4 matchMask = WaveMatch(value);" in output


def test_codegen_barrier_intrinsics_import_to_crossgl_builtins():
    code = textwrap.dedent("""
        [numthreads(1, 1, 1)]
        void CSMain(uint3 tid : SV_DispatchThreadID) {
            uint k = 0;
            GroupMemoryBarrierWithGroupSync();
            k = k + 1;
            GroupMemoryBarrier();
            k = k + 1;
            DeviceMemoryBarrier();
            k = k + 1;
            AllMemoryBarrier();
            k = k + 1;
            DeviceMemoryBarrierWithGroupSync();
            k = k + 1;
            AllMemoryBarrierWithGroupSync();
        }
    """).strip()

    crossgl = generate_crossgl(code)

    # The WithGroupSync barriers that order device memory become fence, execution barrier, fence;
    # DeviceMemoryBarrierWithGroupSync does not order groupshared memory.
    assert crossgl.count("workgroupBarrier();") == 2
    assert crossgl.count("workgroupExecutionBarrier();") == 1
    # GroupMemoryBarrier orders groupshared memory only: CrossGL's memoryBarrierShared.
    assert crossgl.count("memoryBarrierShared();") == 1
    assert "groupMemoryBarrier();" not in crossgl
    assert crossgl.count("deviceMemoryBarrier();") == 3
    assert crossgl.count("allMemoryBarrier();") == 3
    assert "GroupMemoryBarrierWithGroupSync();" not in crossgl
    assert "GroupMemoryBarrier();" not in crossgl
    assert "DeviceMemoryBarrier();" not in crossgl
    assert "AllMemoryBarrier();" not in crossgl
    assert "DeviceMemoryBarrierWithGroupSync();" not in crossgl
    assert "AllMemoryBarrierWithGroupSync();" not in crossgl

    # Each barrier round-trips to itself: the emitter merges the fences around an execution barrier back
    # into the WithGroupSync form.
    regenerated_hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))
    for intrinsic in (
        "GroupMemoryBarrierWithGroupSync();",
        "GroupMemoryBarrier();",
        "DeviceMemoryBarrier();",
        "AllMemoryBarrier();",
        "DeviceMemoryBarrierWithGroupSync();",
        "AllMemoryBarrierWithGroupSync();",
    ):
        assert regenerated_hlsl.count(intrinsic) == 1, intrinsic
    assert "workgroupBarrier();" not in regenerated_hlsl
    assert "groupMemoryBarrier();" not in regenerated_hlsl
    assert "deviceMemoryBarrier();" not in regenerated_hlsl
    assert "allMemoryBarrier();" not in regenerated_hlsl


def test_codegen_resource_arrays_and_spaces():
    output = generate_crossgl(RESOURCE_ARRAYS_HLSL)
    assert "textures[4]" in output
    assert "@ register(t0, space1)" in output


def test_codegen_rw_texture_array_mapping():
    output = generate_crossgl(RW_TEXTURE_ARRAY_HLSL)
    assert "image1darray" in output.lower()


def test_codegen_1d_rw_texture_signedness_mapping():
    code = textwrap.dedent("""
        RWTexture1D<float4> line : register(u0);
        RWTexture1DArray<uint> counters : register(u1);
        RWTexture1D<int> signedLine : register(u2);

        [numthreads(1, 1, 1)]
        void CSMain(uint3 tid : SV_DispatchThreadID) {
            float4 c = line[tid.x];
            uint v = counters[uint2(tid.x, 0)];
            int s = signedLine[tid.x];
        }
    """).strip()

    output = generate_crossgl(code)
    assert "image1D line;" in output
    assert "uimage1DArray counters;" in output
    assert "iimage1D signedLine;" in output

    shader_ast = parse_crossgl(output)
    assert ShaderStage.COMPUTE in shader_ast.stages


def test_codegen_rw_texture_indexing_uses_image_operations():
    code = textwrap.dedent("""
        RWTexture1D<float4> line : register(u0);
        RWTexture1DArray<uint> counters : register(u1);
        RWTexture2D<float4> images[2] : register(u2);

        [numthreads(1, 1, 1)]
        void CSMain(uint3 tid : SV_DispatchThreadID) {
            float4 c = line[tid.x];
            line[tid.x] = c;
            uint v = counters[uint2(tid.x, 0)];
            counters[uint2(tid.x, 0)] += 1u;
            float4 d = images[0][tid.xy];
            images[1][tid.xy] = d;
            uint original;
            InterlockedAdd(counters[uint2(tid.x, 0)], 1u, original);
        }
    """).strip()

    output = generate_crossgl(code)
    assert "vec4 c = imageLoad(line, tid.x);" in output
    assert "imageStore(line, tid.x, c);" in output
    assert "uint v = imageLoad(counters, uvec2(tid.x, 0)).x;" in output
    assert (
        "imageStore(counters, uvec2(tid.x, 0), "
        "uvec4(imageLoad(counters, uvec2(tid.x, 0)).x + 1u, 0u, 0u, 1u));"
    ) in output
    assert "vec4 d = imageLoad(images[0], tid.xy);" in output
    assert "imageStore(images[1], tid.xy, d);" in output
    assert "original = imageAtomicAdd(counters, uvec2(tid.x, 0), 1u);" in output

    shader_ast = parse_crossgl(output)
    assert ShaderStage.COMPUTE in shader_ast.stages
    regenerated_hlsl = TranslatorHLSLCodeGen().generate(shader_ast)
    assert (
        "uint imageAtomicAdd_uimage1DArray("
        "RWTexture1DArray<uint> image, int2 coord, uint value)" in regenerated_hlsl
    )
    assert (
        "original = imageAtomicAdd_uimage1DArray(counters, uint2(tid.x, 0), 1u);"
        in regenerated_hlsl
    )


def test_codegen_preserves_uav_coherency_and_register_space():
    code = textwrap.dedent("""
        globallycoherent RWTexture2D<uint> counters : register(u4, space2);
        RWTexture2D<float4> outImage : register(u5, space2);
        globallycoherent RWStructuredBuffer<int> values : register(u6, space2);

        [numthreads(1, 1, 1)]
        void CSMain(uint3 tid : SV_DispatchThreadID) {
            uint value = counters[tid.xy];
            values.Store(0, int(value));
            outImage[tid.xy] = float4(value, 0, 0, 1);
        }
    """).strip()

    output = generate_crossgl(code)

    assert "@ globallycoherent" in output
    assert "@ register(u4, space2)" in output
    assert "uimage2D counters;" in output
    assert "@ register(u5, space2)" in output
    assert "image2D outImage;" in output
    assert "@ register(u6, space2)" in output
    assert "RWStructuredBuffer<int> values;" in output
    assert "uint value = imageLoad(counters, tid.xy).x;" in output
    assert "buffer_store(values, 0, int(value));" in output
    assert "imageStore(outImage, tid.xy, vec4(value, 0, 0, 1));" in output

    shader_ast = parse_crossgl(output)
    regenerated_hlsl = TranslatorHLSLCodeGen().generate(shader_ast)

    assert (
        "globallycoherent RWTexture2D<uint> counters : register(u4, space2);"
        in regenerated_hlsl
    )
    assert "RWTexture2D<float4> outImage : register(u5, space2);" in regenerated_hlsl
    assert (
        "globallycoherent RWStructuredBuffer<int> values : register(u6, space2);"
        in regenerated_hlsl
    )


def test_codegen_preserves_globallycoherent_uav_parameter_from_hlsl_specs():
    # Source: Microsoft HLSL Specifications proposal 0021, vk cooperative matrix.
    # It declares CoherentStore(globallycoherent RWStructuredBuffer<Type> data, ...).
    code = textwrap.dedent("""
        struct Payload {
            uint value;
        };

        void CoherentStore(
            globallycoherent RWStructuredBuffer<Payload> data,
            uint index
        ) {
            data[index].value = 1u;
        }
    """).strip()

    output = generate_crossgl(code)

    assert (
        "void CoherentStore(@ globallycoherent @ buffer_layout(hlsl_structured) "
        "RWStructuredBuffer<Payload> data, uint index)" in output
    )
    assert "data[index].value = 1u;" in output


def test_codegen_preserves_reordercoherent_uav_from_dxc_dxil_69():
    # Source: microsoft/DirectXShaderCompiler@517dd5eb5d8cbb46c15fc1230acac1d2f4779092
    # tools/clang/test/CodeGenDXIL/hlsl/attributes/reordercoherent_uav.hlsl
    code = textwrap.dedent("""
        reordercoherent RWTexture1D<float4> uav1 : register(u3);

        [shader("raygeneration")]
        void main()
        {
          reordercoherent RWTexture1D<float4> uav3 = uav1;
          uav3[0] = float4(5.0, 0.0, 0.0, 1.0);
        }
    """).strip()

    output = generate_crossgl(code)

    assert "@ reordercoherent" in output
    assert "@ register(u3)" in output
    assert "image1D uav1;" in output
    assert "image1D uav3 = uav1;" in output
    assert "imageStore(uav3, 0, vec4(5.0, 0.0, 0.0, 1.0));" in output

    parse_crossgl(output)


def test_codegen_rasterizer_ordered_resources_roundtrip():
    code = textwrap.dedent("""
        RasterizerOrderedTexture2D<uint> pixelCounts : register(u0, space1);
        RasterizerOrderedTexture2DArray<float4> layers : register(u1);
        RasterizerOrderedBuffer<uint> bins : register(u2);
        RasterizerOrderedStructuredBuffer<int> values : register(u3);
        RasterizerOrderedByteAddressBuffer rawBytes : register(u4);

        [earlydepthstencil]
        float4 PSMain(uint2 pixel : TEXCOORD0, uint layer : TEXCOORD1) : SV_Target0 {
            uint oldCount;
            InterlockedAdd(pixelCounts[pixel], 1u, oldCount);
            layers[uint3(pixel, layer)] = float4(oldCount, 0, 0, 1);
            uint oldBin;
            InterlockedAdd(bins[0], oldCount, oldBin);
            int oldValue;
            InterlockedMax(values[0], int(oldBin), oldValue);
            rawBytes.Store(0, oldBin);
            return layers[uint3(pixel, layer)];
        }
    """).strip()

    output = generate_crossgl(code)

    assert output.count("@ rasterizer_ordered") == 5
    assert "@ register(u0, space1)" in output
    assert "uimage2D pixelCounts;" in output
    assert "image2DArray layers;" in output
    assert "uimageBuffer bins;" in output
    assert "RWStructuredBuffer<int> values;" in output
    assert "RWByteAddressBuffer rawBytes;" in output
    assert "oldCount = imageAtomicAdd(pixelCounts, pixel, 1u);" in output
    assert "imageStore(layers, uvec3(pixel, layer), vec4(oldCount, 0, 0, 1));" in output
    assert "oldBin = imageAtomicAdd(bins, 0, oldCount);" in output
    assert "oldValue = atomicMax(values[0], int(oldBin));" in output
    assert "buffer_store(rawBytes, 0, oldBin);" in output

    regenerated_hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(output))
    assert (
        "RasterizerOrderedTexture2D<uint> pixelCounts : register(u0, space1);"
        in regenerated_hlsl
    )
    assert "RasterizerOrderedTexture2DArray<float4> layers : register(u1);" in (
        regenerated_hlsl
    )
    assert "RasterizerOrderedBuffer<uint> bins : register(u2);" in regenerated_hlsl
    assert (
        "RasterizerOrderedStructuredBuffer<int> values : register(u3);"
        in regenerated_hlsl
    )
    assert (
        "RasterizerOrderedByteAddressBuffer rawBytes : register(u4);"
        in regenerated_hlsl
    )
    assert (
        "uint imageAtomicAdd_uimage2D("
        "RasterizerOrderedTexture2D<uint> image, int2 coord, uint value)"
        in regenerated_hlsl
    )
    assert "RWTexture2D<uint> pixelCounts" not in regenerated_hlsl
    assert "RWTexture2D<uint> image" not in regenerated_hlsl
    assert "RWBuffer<uint> bins : register(u2);" not in regenerated_hlsl


def test_codegen_ray_shader_stages():
    output = generate_crossgl(RAY_STAGES_HLSL)
    lowered = output.lower()
    assert "ray_intersection" in lowered
    assert "ray_closest_hit" in lowered
    assert "ray_any_hit" in lowered
    assert "ray_miss" in lowered
    assert "ray_callable" in lowered
    assert "@ shader" not in output


def test_codegen_texture_method_descriptors():
    converter = DirectxCrossGLCodeGen.HLSLToCrossGLConverter()

    assert converter.texture_method_descriptor("SampleLevel", 3) == {
        "member": "SampleLevel",
        "function": "textureLod",
        "texture_function": "textureLod",
        "buffer_function": None,
        "component": None,
        "usage": "regular",
        "buffer_when_max_args": None,
    }
    assert converter.texture_method_descriptor("SampleCmp", 3)["usage"] == "comparison"
    assert converter.texture_method_descriptor("SampleBias", 3)["function"] == "texture"
    assert (
        converter.texture_method_descriptor("SampleBias", 4)["function"]
        == "textureOffset"
    )
    assert converter.texture_method_descriptor("Sample", 5) == {
        "member": "Sample",
        "function": "textureOffsetClamp",
        "texture_function": "textureOffsetClamp",
        "buffer_function": None,
        "component": None,
        "usage": "regular",
        "buffer_when_max_args": None,
        "drop_trailing_args": 1,
        "dropped_parameters": ["status output"],
    }
    assert (
        converter.texture_method_descriptor("Sample", 4)["function"]
        == "textureOffsetClamp"
    )
    assert (
        converter.texture_method_descriptor("SampleBias", 5)["function"]
        == "textureOffsetClamp"
    )
    assert converter.texture_method_descriptor("SampleBias", 6)[
        "dropped_parameters"
    ] == ["status output"]
    assert (
        converter.texture_method_descriptor("SampleLevel", 5)["function"]
        == "textureLodOffset"
    )
    assert converter.texture_method_descriptor("SampleLevel", 5)[
        "dropped_parameters"
    ] == ["status output"]
    assert (
        converter.texture_method_descriptor("SampleGrad", 6)["function"]
        == "textureGradOffsetClamp"
    )
    assert (
        converter.texture_method_descriptor("SampleGrad", 7)["function"]
        == "textureGradOffsetClamp"
    )
    assert converter.texture_method_descriptor("SampleGrad", 7)[
        "dropped_parameters"
    ] == ["status output"]
    assert (
        converter.texture_method_descriptor("SampleCmp", 4)["function"]
        == "textureCompareOffset"
    )
    assert (
        converter.texture_method_descriptor("SampleCmp", 5)["function"]
        == "textureCompareOffsetClamp"
    )
    assert converter.texture_method_descriptor("SampleCmp", 6)[
        "dropped_parameters"
    ] == ["status output"]
    assert (
        converter.texture_method_descriptor("SampleCmpLevel", 4)["function"]
        == "textureCompareLod"
    )
    assert (
        converter.texture_method_descriptor("SampleCmpLevel", 5)["function"]
        == "textureCompareLodOffset"
    )
    assert converter.texture_method_descriptor("SampleCmpLevel", 6)[
        "dropped_parameters"
    ] == ["status output"]
    assert (
        converter.texture_method_descriptor("SampleCmpGrad", 5)["function"]
        == "textureCompareGrad"
    )
    assert (
        converter.texture_method_descriptor("SampleCmpGrad", 6)["function"]
        == "textureCompareGradOffset"
    )
    assert (
        converter.texture_method_descriptor("SampleCmpGrad", 7)["function"]
        == "textureCompareGradOffsetClamp"
    )
    assert converter.texture_method_descriptor("SampleCmpGrad", 8)[
        "dropped_parameters"
    ] == ["status output"]
    sample_cmp_bias = converter.texture_method_descriptor(
        "SampleCmpBias", 4, "Texture2D<float>"
    )
    # CrossGL's compare forms carry the bias as their last operand (hlsl_texture_operands.py).
    assert sample_cmp_bias["function"] == "textureCompare"
    assert sample_cmp_bias["usage"] == "comparison"
    assert "dropped_parameters" not in sample_cmp_bias
    sample_cmp_bias_offset = converter.texture_method_descriptor(
        "SampleCmpBias", 5, "Texture2DArray<float>"
    )
    assert sample_cmp_bias_offset["function"] == "textureCompareOffset"
    assert "dropped_parameters" not in sample_cmp_bias_offset
    sample_cmp_bias_status = converter.texture_method_descriptor(
        "SampleCmpBias", 7, "Texture2D<float>"
    )
    assert sample_cmp_bias_status["function"] == "textureCompareOffsetClamp"
    assert sample_cmp_bias_status["dropped_parameters"] == ["status output"]
    sample_cmp_bias_cube = converter.texture_method_descriptor(
        "SampleCmpBias", 6, "TextureCube<float>"
    )
    assert sample_cmp_bias_cube["function"] == "textureCompareClamp"
    assert sample_cmp_bias_cube["dropped_parameters"] == ["status output"]
    assert (
        converter.texture_method_descriptor("SampleCmpLevelZero", 4)["function"]
        == "textureCompareLodOffset"
    )
    assert converter.texture_method_descriptor("SampleCmpLevelZero", 5)[
        "dropped_parameters"
    ] == ["status output"]
    assert (
        converter.texture_method_descriptor("Gather", 3)["function"]
        == "textureGatherOffset"
    )
    assert converter.texture_method_descriptor("Gather", 4)["dropped_parameters"] == [
        "status output"
    ]
    assert (
        converter.texture_method_descriptor("GatherCmp", 4)["function"]
        == "textureGatherCompareOffset"
    )
    assert converter.texture_method_descriptor("GatherCmp", 5)[
        "dropped_parameters"
    ] == ["status output"]
    assert (
        converter.texture_method_descriptor("GatherCmpRed", 3)["function"]
        == "textureGatherCompare"
    )
    assert (
        converter.texture_method_descriptor("GatherCmpRed", 4)["function"]
        == "textureGatherCompareOffset"
    )
    assert converter.texture_method_descriptor("GatherCmpRed", 5)[
        "dropped_parameters"
    ] == ["status output"]
    gather_cmp_red_offsets = converter.texture_method_descriptor("GatherCmpRed", 7)
    assert gather_cmp_red_offsets["fallback_expression"] == "vec4(0.0)"
    assert "2D textures only" in gather_cmp_red_offsets["diagnostic_reason"]
    # GatherCmpGreen is CrossGL's compare gather of component 1, its last operand.
    gather_cmp_green = converter.texture_method_descriptor("GatherCmpGreen", 4)
    assert gather_cmp_green["function"] == "textureGatherCompareOffset"
    assert gather_cmp_green["component"] == "1"
    assert "diagnostic_reason" not in gather_cmp_green
    assert converter.texture_method_descriptor("GatherBlue", 2) == {
        "member": "GatherBlue",
        "function": "textureGather",
        "texture_function": "textureGather",
        "buffer_function": None,
        "component": "2",
        "usage": "regular",
        "buffer_when_max_args": None,
    }
    assert (
        converter.texture_method_descriptor("GatherBlue", 3)["function"]
        == "textureGatherOffset"
    )
    gather_blue_offsets = converter.texture_method_descriptor("GatherBlue", 6)
    assert gather_blue_offsets["fallback_expression"] == "vec4(0.0)"
    assert "2D textures only" in gather_blue_offsets["diagnostic_reason"]
    assert converter.texture_method_descriptor("Sample", 3, "TextureCube") == {
        "member": "Sample",
        "function": "textureClamp",
        "texture_function": "textureClamp",
        "buffer_function": None,
        "component": None,
        "usage": "regular",
        "buffer_when_max_args": None,
    }
    assert (
        converter.texture_method_descriptor("SampleLevel", 4, "TextureCube")["function"]
        == "textureLod"
    )
    assert (
        converter.texture_method_descriptor("SampleGrad", 6, "TextureCubeArray")[
            "function"
        ]
        == "textureGradClamp"
    )
    assert (
        converter.texture_method_descriptor("SampleCmp", 5, "TextureCube")["function"]
        == "textureCompareClamp"
    )
    assert (
        converter.texture_method_descriptor("SampleCmpLevel", 5, "TextureCube")[
            "function"
        ]
        == "textureCompareLod"
    )
    assert converter.texture_method_descriptor("SampleCmpGrad", 7, "TextureCubeArray")[
        "dropped_parameters"
    ] == ["status output"]
    assert (
        converter.texture_method_descriptor("Gather", 3, "TextureCubeArray")["function"]
        == "textureGather"
    )
    assert (
        converter.texture_method_descriptor("GatherCmp", 4, "TextureCube")["function"]
        == "textureGatherCompare"
    )
    assert converter.texture_method_descriptor("Load", 1)["function"] == "buffer_load"
    assert converter.texture_method_descriptor("Load", 2)["function"] == "texelFetch"
    assert (
        converter.resource_method_descriptor("Load", 1, "Texture2D")["function"]
        == "texelFetch"
    )
    assert (
        converter.resource_method_descriptor("Load", 2, "Texture2D")["function"]
        == "texelFetchOffset"
    )
    assert converter.resource_method_descriptor("Load", 3, "Texture2D")[
        "dropped_parameters"
    ] == ["status output"]
    assert converter.resource_method_descriptor("Load", 2, "RWTexture2D<float4>") == {
        "member": "Load",
        "function": "imageLoad",
        "texture_function": "texelFetch",
        "buffer_function": "buffer_load",
        "component": None,
        "usage": "regular",
        "buffer_when_max_args": 1,
        "resource_type": "RWTexture2D<float4>",
        "diagnostic_kind": "tiled_resource_status",
        "drop_trailing_args": 1,
        "dropped_parameters": ["status output"],
        "resource": "image",
        "operation": "load",
    }
    assert (
        converter.resource_method_descriptor("Load", 4, "Texture2DMS<float4>")[
            "function"
        ]
        == "texelFetchOffset"
    )
    assert converter.resource_method_descriptor("Load", 4, "Texture2DMS<float4>")[
        "dropped_parameters"
    ] == ["status output"]
    assert converter.resource_method_descriptor("Load", 3, "RWTexture2DMS<float4>")[
        "dropped_parameters"
    ] == ["status output"]
    assert converter.resource_method_descriptor("Load", 3, "RWTexture2DMSArray<uint>")[
        "dropped_parameters"
    ] == ["status output"]
    assert (
        converter.texture_method_descriptor("GetDimensions", 1)["function"]
        == "buffer_dimensions"
    )
    assert (
        converter.texture_method_descriptor("GetDimensions", 2)["function"]
        == "texture_dimensions"
    )
    assert (
        converter.resource_method_descriptor(
            "GetDimensions", 2, "StructuredBuffer<float4>"
        )["function"]
        == "buffer_dimensions"
    )
    assert (
        converter.resource_method_descriptor("GetDimensions", 2, "Texture2D<float4>")[
            "function"
        ]
        == "texture_dimensions"
    )
    assert converter.texture_method_descriptor("Store", 2) is None
    assert converter.resource_method_descriptor("Load", 1)["resource"] == "buffer"
    assert converter.resource_method_descriptor("Load", 2)["resource"] == "texture"
    assert (
        converter.resource_method_descriptor("GetDimensions", 1)["operation"]
        == "dimensions"
    )
    assert converter.texture_method_descriptor("CalculateLevelOfDetail", 2) == {
        "member": "CalculateLevelOfDetail",
        "function": "textureQueryLod",
        "texture_function": "textureQueryLod",
        "buffer_function": None,
        "component": None,
        "usage": "regular",
        "buffer_when_max_args": None,
        "result_component": ".x",
    }
    assert (
        converter.resource_method_descriptor(
            "CalculateLevelOfDetailUnclamped", 2, "Texture2D<float4>"
        )["result_component"]
        == ".y"
    )
    assert (
        converter.resource_method_descriptor(
            "CalculateLevelOfDetail", 2, "Texture2D<float4>"
        )["operation"]
        == "query_lod"
    )
    invalid_lod = converter.resource_method_descriptor(
        "CalculateLevelOfDetail", 2, "Texture2DMS<float4>"
    )
    assert invalid_lod["fallback_expression"] == "0.0"
    assert "unavailable for multisample textures" in invalid_lod["diagnostic_reason"]
    assert converter.texture_method_descriptor("GetSamplePosition", 1) == {
        "member": "GetSamplePosition",
        "function": "textureSamplePosition",
        "texture_function": "textureSamplePosition",
        "buffer_function": None,
        "component": None,
        "usage": "regular",
        "buffer_when_max_args": None,
        "diagnostic_label": "texture sample-position query",
    }
    assert (
        converter.resource_method_descriptor(
            "GetSamplePosition", 1, "Texture2DMSArray<float4>"
        )["operation"]
        == "query_sample_position"
    )
    invalid_sample_position = converter.resource_method_descriptor(
        "GetSamplePosition", 1, "Texture2D<float4>"
    )
    assert invalid_sample_position["fallback_expression"] == "vec2(0.0, 0.0)"
    assert "multisample textures" in invalid_sample_position["diagnostic_reason"]
    assert converter.resource_method_descriptor("Store", 2) == {
        "member": "Store",
        "function": "buffer_store",
        "texture_function": None,
        "buffer_function": "buffer_store",
        "component": None,
        "usage": None,
        "buffer_when_max_args": None,
        "resource": "buffer",
        "operation": "store",
    }
    assert converter.resource_method_descriptor(
        "InterlockedAdd", 3, "RWByteAddressBuffer"
    ) == {
        "member": "InterlockedAdd",
        "function": "atomicAdd",
        "texture_function": None,
        "buffer_function": "atomicAdd",
        "component": None,
        "usage": None,
        "buffer_when_max_args": None,
        "resource": "buffer",
        "operation": "atomic_add",
        "byte_address_atomic": True,
    }
    assert converter.resource_method_descriptor("Append", 1)["operation"] == "append"
    assert converter.resource_method_descriptor("Consume", 0)["operation"] == "consume"


def test_codegen_texture_method_mappings():
    output = generate_crossgl(TEXTURE_METHODS_HLSL)
    assert "texture2D tex;" in output
    assert "texture2DShadow tex;" not in output
    assert "textureLod(tex, samp, uv, 0.0)" in output
    assert "textureCompare(tex, samp, uv, 0.5)" in output
    assert "textureGather(tex, samp, uv)" in output
    assert "texture_sample" not in output
    assert "texture_gather" not in output


def test_codegen_ms_texture_load_mapping():
    output = generate_crossgl(MS_TEXTURE_HLSL)
    assert "texelFetch(texMs, ivec2(0, 0), 0)" in output
    assert "texture_load" not in output


def test_codegen_texture_methods_roundtrip_through_translator_codegen():
    code = textwrap.dedent("""
        Texture2D tex : register(t0);
        SamplerState samp : register(s0);

        float4 main(float2 uv : TEXCOORD0) : SV_Target {
            float4 base = tex.Sample(samp, uv);
            float4 mip = tex.SampleLevel(samp, uv, 1.0);
            float4 grad = tex.SampleGrad(samp, uv, float2(1.0, 0.0), float2(0.0, 1.0));
            float4 gathered = tex.GatherRed(samp, uv);
            return base + mip + grad + gathered;
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "texture2D tex;" in crossgl
    assert "sampler samp;" in crossgl
    assert "texture(tex, samp, uv)" in crossgl
    assert "textureLod(tex, samp, uv, 1.0)" in crossgl
    assert "textureGrad(tex, samp, uv, vec2(1.0, 0.0), vec2(0.0, 1.0))" in crossgl
    assert "textureGather(tex, samp, uv, 0)" in crossgl
    assert "texture_sample" not in crossgl
    assert "texture_gather" not in crossgl

    glsl = GLSLCodeGen().generate(parse_crossgl(crossgl))
    assert "layout(binding = 0) uniform sampler2D tex;" in glsl
    assert "texture(tex, uv)" in glsl
    assert "textureLod(tex, uv, 1.0)" in glsl
    assert "textureGrad(tex, uv, vec2(1.0, 0.0), vec2(0.0, 1.0))" in glsl
    assert "textureGather(tex, uv, 0)" in glsl
    assert "texture_sample" not in glsl


def test_codegen_sample_bias_offset_roundtrip_through_translator_codegen():
    code = textwrap.dedent("""
        Texture2D tex : register(t0);
        SamplerState samp : register(s0);

        float4 main(float2 uv : TEXCOORD0, float bias : TEXCOORD1) : SV_Target {
            float4 biased = tex.SampleBias(samp, uv, bias);
            float4 offsetBiased = tex.SampleBias(samp, uv, bias, int2(1, 0));
            return biased + offsetBiased;
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "texture(tex, samp, uv, bias)" in crossgl
    assert "textureOffset(tex, samp, uv, ivec2(1, 0), bias)" in crossgl
    assert "texture(tex, samp, uv, bias, ivec2(1, 0))" not in crossgl

    shader_ast = parse_crossgl(crossgl)
    hlsl = TranslatorHLSLCodeGen().generate(shader_ast)
    assert "tex.SampleBias(samp, uv, bias)" in hlsl
    assert "tex.SampleBias(samp, uv, bias, int2(1, 0))" in hlsl


def test_codegen_texture_sample_offsets_roundtrip_through_translator_codegen():
    code = textwrap.dedent("""
        Texture2D tex : register(t0);
        SamplerState samp : register(s0);

        float4 main(
            float2 uv : TEXCOORD0,
            float lod : TEXCOORD1,
            float2 ddx : TEXCOORD2,
            float2 ddy : TEXCOORD3,
            int2 offset : TEXCOORD4
        ) : SV_Target {
            float4 plain = tex.Sample(samp, uv, offset);
            float4 mip = tex.SampleLevel(samp, uv, lod, offset);
            float4 grad = tex.SampleGrad(samp, uv, ddx, ddy, offset);
            return plain + mip + grad;
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "textureOffset(tex, samp, uv, offset)" in crossgl
    assert "textureLodOffset(tex, samp, uv, lod, offset)" in crossgl
    assert "textureGradOffset(tex, samp, uv, ddx, ddy, offset)" in crossgl
    assert "texture(tex, samp, uv, offset)" not in crossgl
    assert "textureLod(tex, samp, uv, lod, offset)" not in crossgl
    assert "textureGrad(tex, samp, uv, ddx, ddy, offset)" not in crossgl
    assert ".Sample(" not in crossgl
    assert ".SampleLevel(" not in crossgl
    assert ".SampleGrad(" not in crossgl

    with pytest.raises(DirectXTextureOffsetError) as error:
        TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))

    assert error.value.operation == "textureOffset"
    assert error.value.target_method == "Texture2D.Sample"
    assert error.value.blocking_expression == "offset"
    assert error.value.reason == "runtime-offset-requires-immediate"


def test_codegen_texture_compare_and_gather_offsets_roundtrip_through_translator_codegen():
    code = textwrap.dedent("""
        Texture2D colorMap : register(t0);
        Texture2D<float> shadowMap : register(t1);
        SamplerState linearSampler : register(s0);
        SamplerComparisonState compareSampler : register(s1);

        float4 main(
            float2 uv : TEXCOORD0,
            float depth : TEXCOORD1,
            int2 offset : TEXCOORD2
        ) : SV_Target {
            float cmp = shadowMap.SampleCmp(compareSampler, uv, depth, offset);
            float cmpZero = shadowMap.SampleCmpLevelZero(
                compareSampler, uv, depth, offset
            );
            float4 gather = colorMap.GatherRed(linearSampler, uv, offset);
            float4 gatherAny = colorMap.Gather(linearSampler, uv, offset);
            float4 gatherCmp = shadowMap.GatherCmp(
                compareSampler, uv, depth, offset
            );
            return gather + gatherAny + gatherCmp + float4(cmp + cmpZero);
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert (
        "textureCompareOffset(shadowMap, compareSampler, uv, depth, offset)" in crossgl
    )
    assert "textureGatherOffset(colorMap, linearSampler, uv, offset, 0)" in crossgl
    assert "textureGatherOffset(colorMap, linearSampler, uv, offset)" in crossgl
    assert (
        "textureGatherCompareOffset(shadowMap, compareSampler, uv, depth, offset)"
        in crossgl
    )
    assert "textureCompare(shadowMap, compareSampler, uv, depth, offset)" not in crossgl
    assert "textureGather(colorMap, linearSampler, uv, offset" not in crossgl
    assert ".GatherCmp(" not in crossgl

    with pytest.raises(DirectXTextureOffsetError) as error:
        TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))

    assert error.value.operation == "textureCompareOffset"
    assert error.value.target_method == "Texture2D.SampleCmp"
    assert error.value.blocking_expression == "offset"
    assert error.value.reason == "runtime-offset-requires-immediate"


def test_codegen_texture_gather_compare_red_imports_to_helpers():
    code = textwrap.dedent("""
        Texture2D<float> shadowMap : register(t0);
        Texture2DArray<float> shadowArray : register(t1);
        SamplerComparisonState compareSampler : register(s0);

        float4 main(
            float2 uv : TEXCOORD0,
            float3 uvLayer : TEXCOORD1,
            float depth : TEXCOORD2,
            int2 offset0 : TEXCOORD3,
            int2 offset1 : TEXCOORD4,
            int2 offset2 : TEXCOORD5,
            int2 offset3 : TEXCOORD6,
            uint status : TEXCOORD7
        ) : SV_Target {
            float4 red = shadowMap.GatherCmpRed(compareSampler, uv, depth);
            float4 redOffset = shadowArray.GatherCmpRed(
                compareSampler, uvLayer, depth, offset0
            );
            float4 redStatus = shadowArray.GatherCmpRed(
                compareSampler, uvLayer, depth, offset0, status
            );
            float4 redOffsets = shadowArray.GatherCmpRed(
                compareSampler, uvLayer, depth, offset0, offset1, offset2, offset3
            );
            float4 redOffsetsStatus = shadowArray.GatherCmpRed(
                compareSampler, uvLayer, depth,
                offset0, offset1, offset2, offset3, status
            );
            float4 green = shadowArray.GatherCmpGreen(
                compareSampler, uvLayer, depth, offset0
            );
            return red + redOffset + redStatus + redOffsets + redOffsetsStatus
                + green;
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "texture2DShadow shadowMap;" in crossgl
    assert "texture2DArrayShadow shadowArray;" in crossgl
    assert "textureGatherCompare(shadowMap, compareSampler, uv, depth)" in crossgl
    assert (
        "textureGatherCompareOffset(shadowArray, compareSampler, uvLayer, depth, "
        "offset0)"
    ) in crossgl
    # A Status overload is a residency query. With four offsets it is that of the first gather, as in DXC's output.
    assert (
        "vec4 redStatus = (status = uint(textureResidency(textureGatherCompareOffset(shadowArray, "
        "compareSampler, uvLayer, depth, offset0), crosstl_status_texel_0)), crosstl_status_texel_0);"
    ) in crossgl
    assert (
        "vec4(crosstl_status_texel_1.x, textureGatherCompareOffset(shadowArray, "
        "compareSampler, uvLayer, depth, "
    ) in crossgl
    assert (
        "textureGatherCompareOffset(shadowArray, compareSampler, uvLayer, depth, "
        "offset0).x"
    ) in crossgl
    assert (
        "textureGatherCompareOffset(shadowArray, compareSampler, uvLayer, depth, "
        "offset1).y"
    ) in crossgl
    assert (
        "textureGatherCompareOffset(shadowArray, compareSampler, uvLayer, depth, "
        "offset2).z"
    ) in crossgl
    assert (
        "textureGatherCompareOffset(shadowArray, compareSampler, uvLayer, depth, "
        "offset3).w"
    ) in crossgl
    # GatherCmpGreen gathers component 1, CrossGL's last operand of the compare gather.
    assert (
        "textureGatherCompareOffset(shadowArray, compareSampler, uvLayer, depth, "
        "offset0, 1)"
    ) in crossgl
    assert "takes four offsets" not in crossgl
    assert ".GatherCmpRed(" not in crossgl
    assert ".GatherCmpGreen(" not in crossgl

    parsed = parse_crossgl(crossgl)
    declare_hlsl_residency_status(parsed, "directx")
    hlsl = TranslatorHLSLCodeGen().generate(parsed)
    assert "shadowMap.GatherCmp(compareSampler, uv, depth)" in hlsl
    assert "shadowArray.GatherCmp(compareSampler, uvLayer, depth, offset0)" in hlsl
    assert "shadowArray.GatherCmp(compareSampler, uvLayer, depth, offset0).x" in hlsl
    assert "shadowArray.GatherCmp(compareSampler, uvLayer, depth, offset1).y" in hlsl
    assert "shadowArray.GatherCmp(compareSampler, uvLayer, depth, offset2).z" in hlsl
    assert "shadowArray.GatherCmp(compareSampler, uvLayer, depth, offset3).w" in hlsl
    assert "GatherCmpRed" not in hlsl
    assert "shadowArray.GatherCmpGreen(compareSampler, uvLayer, depth, offset0)" in hlsl


def test_codegen_texture_compare_lod_grad_member_imports_to_helpers():
    code = textwrap.dedent("""
        Texture2D<float> shadowMap : register(t0);
        TextureCube<float> cubeShadow : register(t1);
        SamplerComparisonState compareSampler : register(s0);

        float4 main(
            float2 uv : TEXCOORD0,
            float depth : TEXCOORD1,
            float lod : TEXCOORD2,
            float2 ddx : TEXCOORD3,
            float2 ddy : TEXCOORD4,
            int2 offset : TEXCOORD5,
            uint status : TEXCOORD6,
            float3 direction : TEXCOORD7,
            float3 ddx3 : TEXCOORD8,
            float3 ddy3 : TEXCOORD9
        ) : SV_Target {
            float lodValue = shadowMap.SampleCmpLevel(
                compareSampler, uv, depth, lod
            );
            float lodOffset = shadowMap.SampleCmpLevel(
                compareSampler, uv, depth, lod, offset
            );
            float lodStatus = shadowMap.SampleCmpLevel(
                compareSampler, uv, depth, lod, offset, status
            );
            float gradValue = shadowMap.SampleCmpGrad(
                compareSampler, uv, depth, ddx, ddy
            );
            float gradOffset = shadowMap.SampleCmpGrad(
                compareSampler, uv, depth, ddx, ddy, offset
            );
            float gradStatus = shadowMap.SampleCmpGrad(
                compareSampler, uv, depth, ddx, ddy, offset, 0.0, status
            );
            float cubeLod = cubeShadow.SampleCmpLevel(
                compareSampler, direction, depth, lod, status
            );
            float cubeGrad = cubeShadow.SampleCmpGrad(
                compareSampler, direction, depth, ddx3, ddy3, 0.0, status
            );
            return float4(
                lodValue + lodOffset + lodStatus + gradValue + gradOffset
                + gradStatus + cubeLod + cubeGrad
            );
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "texture2DShadow shadowMap;" in crossgl
    assert "textureCubeShadow cubeShadow;" in crossgl
    assert "textureCompareLod(shadowMap, compareSampler, uv, depth, lod)" in crossgl
    assert (
        "textureCompareLodOffset(shadowMap, compareSampler, uv, depth, lod, offset)"
        in crossgl
    )
    assert "textureCompareGrad(shadowMap, compareSampler, uv, depth, ddx, ddy)" in (
        crossgl
    )
    assert (
        "textureCompareGradOffset("
        "shadowMap, compareSampler, uv, depth, ddx, ddy, offset)" in crossgl
    )
    assert (
        "textureCompareLod(cubeShadow, compareSampler, direction, depth, lod)"
        in crossgl
    )
    assert (
        "textureCompareGradClamp("
        "cubeShadow, compareSampler, direction, depth, ddx3, ddy3, 0.0)" in crossgl
    )
    assert (
        "textureCompareGradOffsetClamp("
        "shadowMap, compareSampler, uv, depth, ddx, ddy, offset, 0.0)" in crossgl
    )
    # The Status overloads are residency queries whose code is stored in ``status``.
    for read in (
        "textureCompareLodOffset(shadowMap, compareSampler, uv, depth, lod, offset)",
        "textureCompareGradOffsetClamp(shadowMap, compareSampler, uv, depth, ddx, ddy, offset, 0.0)",
        "textureCompareLod(cubeShadow, compareSampler, direction, depth, lod)",
        "textureCompareGradClamp(cubeShadow, compareSampler, direction, depth, ddx3, ddy3, 0.0)",
    ):
        assert (
            f"(status = uint(textureResidency({read}, crosstl_status_texel_" in crossgl
        )
    assert ".SampleCmpLevel(" not in crossgl
    assert ".SampleCmpGrad(" not in crossgl

    parsed = parse_crossgl(crossgl)
    declare_hlsl_residency_status(parsed, "directx")
    hlsl = TranslatorHLSLCodeGen().generate(parsed)
    assert "shadowMap.SampleCmpLevel(compareSampler, uv, depth, lod)" in hlsl
    assert "shadowMap.SampleCmpLevel(compareSampler, uv, depth, lod, offset)" in hlsl
    assert "shadowMap.SampleCmpGrad(compareSampler, uv, depth, ddx, ddy)" in hlsl
    assert (
        "shadowMap.SampleCmpGrad(compareSampler, uv, depth, ddx, ddy, offset)" in hlsl
    )
    for read in (
        "shadowMap.SampleCmpLevel(compareSampler, uv, depth, lod, offset, crosstl_residency_status_0)",
        "shadowMap.SampleCmpGrad(compareSampler, uv, depth, ddx, ddy, offset, 0.0, crosstl_residency_status_1)",
        "cubeShadow.SampleCmpLevel(compareSampler, direction, depth, lod, crosstl_residency_status_2)",
        "cubeShadow.SampleCmpGrad(compareSampler, direction, depth, ddx3, ddy3, 0.0, crosstl_residency_status_3)",
    ):
        assert read in hlsl


def test_codegen_texture_compare_bias_member_imports_as_compare_with_diagnostics():
    code = textwrap.dedent("""
        Texture2D<float> shadowMap : register(t0);
        Texture2DArray<float> shadowArray : register(t1);
        TextureCube<float> cubeShadow : register(t2);
        SamplerComparisonState compareSampler : register(s0);

        float4 main(
            float2 uv : TEXCOORD0,
            float3 uvLayer : TEXCOORD1,
            float3 direction : TEXCOORD2,
            float depth : TEXCOORD3,
            float bias : TEXCOORD4,
            int2 offset : TEXCOORD5
        ) : SV_Target {
            float sampled = shadowMap.SampleCmpBias(
                compareSampler, uv, depth, bias
            );
            uint status;
            float offsetSampled = shadowArray.SampleCmpBias(
                compareSampler, uvLayer, depth, bias, offset, 0.0, status
            );
            float cubeSampled = cubeShadow.SampleCmpBias(
                compareSampler, direction, depth, bias, 0.0, status
            );
            return float4(sampled + offsetSampled + cubeSampled);
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "texture2DShadow shadowMap;" in crossgl
    assert "texture2DArrayShadow shadowArray;" in crossgl
    assert "textureCubeShadow cubeShadow;" in crossgl
    # CrossGL's compare forms take the bias last, and the Status overloads become residency queries.
    assert "textureCompare(shadowMap, compareSampler, uv, depth, bias)" in crossgl
    assert (
        "(status = uint(textureResidency(textureCompareOffsetClamp(shadowArray, compareSampler, uvLayer, depth, "
        "offset, 0.0, bias), crosstl_status_texel_0)), crosstl_status_texel_0)"
    ) in crossgl
    assert (
        "(status = uint(textureResidency(textureCompareClamp(cubeShadow, compareSampler, direction, depth, 0.0, "
        "bias), crosstl_status_texel_1)), crosstl_status_texel_1)"
    ) in crossgl
    assert ".SampleCmpBias(" not in crossgl

    parsed = parse_crossgl(crossgl)
    declare_hlsl_residency_status(parsed, "directx")

    with pytest.raises(DirectXTextureOffsetError) as error:
        TranslatorHLSLCodeGen().generate(parsed)

    assert error.value.operation == "textureCompareOffset"
    assert error.value.target_method == "Texture2DArray.SampleCmp"
    assert error.value.blocking_expression == "offset"
    assert error.value.reason == "runtime-offset-requires-immediate"


def test_codegen_texture_status_and_clamp_overloads_import_as_valid_crossgl():
    code = textwrap.dedent("""
        Texture2D colorMap : register(t0);
        Texture2D<float> shadowMap : register(t1);
        SamplerState linearSampler : register(s0);
        SamplerComparisonState compareSampler : register(s1);

        float4 main(
            float2 uv : TEXCOORD0,
            float depth : TEXCOORD1,
            float lod : TEXCOORD2,
            float bias : TEXCOORD3,
            float2 ddx : TEXCOORD4,
            float2 ddy : TEXCOORD5,
            int2 offset : TEXCOORD6,
            uint status : TEXCOORD7
        ) : SV_Target {
            float4 plain = colorMap.Sample(
                linearSampler, uv, offset, 0.0, status
            );
            float4 biased = colorMap.SampleBias(
                linearSampler, uv, bias, offset, 0.0, status
            );
            float4 mip = colorMap.SampleLevel(
                linearSampler, uv, lod, offset, status
            );
            float4 grad = colorMap.SampleGrad(
                linearSampler, uv, ddx, ddy, offset, 0.0, status
            );
            float cmp = shadowMap.SampleCmp(
                compareSampler, uv, depth, offset, 0.0, status
            );
            float cmpZero = shadowMap.SampleCmpLevelZero(
                compareSampler, uv, depth, offset, status
            );
            float4 gather = colorMap.Gather(linearSampler, uv, offset, status);
            float4 gatherRed = colorMap.GatherRed(
                linearSampler, uv, offset, status
            );
            float4 gatherOffsets = colorMap.GatherRed(
                linearSampler, uv, offset, offset, offset, offset, status
            );
            float4 gatherCmp = shadowMap.GatherCmp(
                compareSampler, uv, depth, offset, status
            );
            return (
                plain + biased + mip + grad + gather + gatherRed + gatherOffsets
                + gatherCmp + float4(cmp + cmpZero)
            );
        }
    """).strip()

    crossgl = generate_crossgl(code)

    # Every Status overload is a residency query around the read without Status, whose code is stored in status.
    assert crossgl.count("(status = uint(textureResidency(") == 10
    assert "textureOffsetClamp(colorMap, linearSampler, uv, offset, 0.0)" in crossgl
    assert (
        "textureOffsetClamp(colorMap, linearSampler, uv, offset, 0.0, bias)" in crossgl
    )
    assert "textureLodOffset(colorMap, linearSampler, uv, lod, offset)" in crossgl
    assert (
        "textureGradOffsetClamp(colorMap, linearSampler, uv, ddx, ddy, offset, 0.0)"
        in crossgl
    )
    assert (
        "textureCompareOffsetClamp(shadowMap, compareSampler, uv, depth, offset, 0.0)"
        in crossgl
    )
    assert "textureGatherOffset(colorMap, linearSampler, uv, offset)" in crossgl
    assert "textureGatherOffset(colorMap, linearSampler, uv, offset, 0)" in crossgl
    assert (
        "vec4(crosstl_status_texel_8.x, textureGatherOffset(colorMap, linearSampler, uv, offset, 0).y, "
        in crossgl
    )
    assert (
        "textureGatherCompareOffset(shadowMap, compareSampler, uv, depth, offset)"
        in crossgl
    )
    assert ".Sample(" not in crossgl
    assert ".Gather" not in crossgl

    parsed = parse_crossgl(crossgl)
    declare_hlsl_residency_status(parsed, "directx")
    with pytest.raises(DirectXTextureOffsetError) as error:
        TranslatorHLSLCodeGen().generate(parsed)

    assert error.value.operation == "textureOffset"
    assert error.value.target_method == "Texture2D.Sample"
    assert error.value.blocking_expression == "offset"
    assert error.value.reason == "runtime-offset-requires-immediate"


def test_codegen_cube_texture_status_overloads_do_not_become_offset_calls():
    code = textwrap.dedent("""
        TextureCube cubeMap : register(t0);
        TextureCube<float> cubeShadow : register(t1);
        SamplerState linearSampler : register(s0);
        SamplerComparisonState compareSampler : register(s1);

        float4 main(
            float3 direction : TEXCOORD0,
            float depth : TEXCOORD1,
            float lod : TEXCOORD2,
            float bias : TEXCOORD3,
            float3 ddx : TEXCOORD4,
            float3 ddy : TEXCOORD5,
            uint status : TEXCOORD6
        ) : SV_Target {
            float4 plain = cubeMap.Sample(linearSampler, direction, 0.0, status);
            float4 biased = cubeMap.SampleBias(
                linearSampler, direction, bias, 0.0, status
            );
            float4 mip = cubeMap.SampleLevel(linearSampler, direction, lod, status);
            float4 grad = cubeMap.SampleGrad(
                linearSampler, direction, ddx, ddy, 0.0, status
            );
            float cmp = cubeShadow.SampleCmp(
                compareSampler, direction, depth, 0.0, status
            );
            float cmpZero = cubeShadow.SampleCmpLevelZero(
                compareSampler, direction, depth, status
            );
            float4 gather = cubeMap.Gather(linearSampler, direction, status);
            float4 gatherRed = cubeMap.GatherRed(linearSampler, direction, status);
            float4 gatherCmp = cubeShadow.GatherCmp(
                compareSampler, direction, depth, status
            );
            return (
                plain + biased + mip + grad + gather + gatherRed + gatherCmp
                + float4(cmp + cmpZero)
            );
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert crossgl.count("(status = uint(textureResidency(") == 9
    assert "textureClamp(cubeMap, linearSampler, direction, 0.0)" in crossgl
    assert "textureClamp(cubeMap, linearSampler, direction, 0.0, bias)" in crossgl
    assert "textureLod(cubeMap, linearSampler, direction, lod)" in crossgl
    assert "textureGradClamp(cubeMap, linearSampler, direction, ddx, ddy, 0.0)" in (
        crossgl
    )
    assert (
        "textureCompareClamp(cubeShadow, compareSampler, direction, depth, 0.0)"
        in crossgl
    )
    assert "textureGather(cubeMap, linearSampler, direction)" in crossgl
    assert "textureGather(cubeMap, linearSampler, direction, 0)" in crossgl
    assert (
        "textureGatherCompare(cubeShadow, compareSampler, direction, depth)" in crossgl
    )
    assert "textureOffset(" not in crossgl
    assert "textureLodOffset(" not in crossgl
    assert "textureGradOffset(" not in crossgl
    assert "textureCompareOffset(" not in crossgl
    assert "textureGatherOffset(" not in crossgl
    assert "textureGatherCompareOffset(" not in crossgl

    parsed = parse_crossgl(crossgl)
    declare_hlsl_residency_status(parsed, "directx")
    hlsl = TranslatorHLSLCodeGen().generate(parsed)
    # The reads take their Status overloads again, which cube textures give no offset.
    for index, read in enumerate(
        (
            "cubeMap.Sample(linearSampler, direction, 0.0",
            "cubeMap.SampleBias(linearSampler, direction, bias, 0.0",
            "cubeMap.SampleLevel(linearSampler, direction, lod",
            "cubeMap.SampleGrad(linearSampler, direction, ddx, ddy, 0.0",
            "cubeShadow.SampleCmp(compareSampler, direction, depth, 0.0",
            "cubeShadow.SampleCmpLevelZero(compareSampler, direction, depth",
            "cubeMap.Gather(linearSampler, direction",
            "cubeMap.GatherRed(linearSampler, direction",
            "cubeShadow.GatherCmp(compareSampler, direction, depth",
        )
    ):
        assert f"{read}, crosstl_residency_status_{index})" in hlsl
    assert "int2(0, 0)" not in hlsl


def test_codegen_tiled_resource_status_loads_import_as_residency_queries(tmp_path):
    code = textwrap.dedent("""
        Texture2D colorMap : register(t0);
        Texture2DMS<float4> msMap : register(t1);
        RWTexture2D<float4> outputImage : register(u0);

        float4 main(
            int2 pixel : TEXCOORD0,
            int sampleIndex : TEXCOORD1,
            int2 offset : TEXCOORD2
        ) : SV_Target0 {
            uint status = 0;
            float4 fetched = colorMap.Load(int3(pixel, 0), offset, status);
            float4 stored = outputImage.Load(pixel, status);
            float4 ms = msMap.Load(pixel, sampleIndex, offset, status);
            bool mapped = CheckAccessFullyMapped(status);
            return mapped ? fetched + stored + ms : float4(0.0, 0.0, 0.0, 0.0);
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert (
        "vec4 fetched = (status = uint(textureResidency(texelFetchOffset(colorMap, pixel, 0, offset), "
        "crosstl_status_texel_0)), crosstl_status_texel_0);"
    ) in crossgl
    assert (
        "vec4 stored = (status = uint(textureResidency(imageLoad(outputImage, pixel), "
        "crosstl_status_texel_1)), crosstl_status_texel_1);"
    ) in crossgl
    assert (
        "vec4 ms = (status = uint(textureResidency(texelFetch(msMap, ((pixel) + offset), sampleIndex), "
        "crosstl_status_texel_2)), crosstl_status_texel_2);"
    ) in crossgl
    assert "bool mapped = textureResident(int(status));" in crossgl
    assert ".Load(" not in crossgl
    assert "CheckAccessFullyMapped" not in crossgl

    parsed = parse_crossgl(crossgl)
    declare_hlsl_residency_status(parsed, "directx")
    hlsl = TranslatorHLSLCodeGen().generate(parsed)
    # The offsets move into the locations, and the reads take their Status overloads again.
    assert (
        "colorMap.Load(int3((pixel + offset), 0), int2(0, 0), crosstl_residency_status_0)"
        in hlsl
    )
    assert "outputImage.Load(pixel, crosstl_residency_status_1)" in hlsl
    assert (
        "msMap.Load((pixel + offset), sampleIndex, int2(0, 0), crosstl_residency_status_2)"
        in hlsl
    )
    assert "bool mapped = CheckAccessFullyMapped(uint(int(status)));" in hlsl
    assert_hlsl_pixel_shader_compiles_if_available(hlsl, tmp_path)


def test_codegen_texture_load_mixed_vector_locations_from_texture_array_docs():
    # Source shape: Microsoft Texture2DArray::Load uses a packed integer location.
    code = textwrap.dedent("""
        Texture2DArray<float4> tiles : register(t0);
        Texture3D<float4> volume : register(t1);

        float4 main(
            int2 pixel : TEXCOORD0,
            int layer : TEXCOORD1,
            int z : TEXCOORD2,
            int mip : TEXCOORD3
        ) : SV_Target0 {
            int4 packedTile = int4(pixel, layer, mip);
            float4 fromMixedCtor = tiles.Load(int4(pixel, layer, mip));
            float4 fromPacked = tiles.Load(packedTile);
            float4 fromVolume = volume.Load(int4(pixel, z, mip));
            return fromMixedCtor + fromPacked + fromVolume;
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "fromMixedCtor = texelFetch(tiles, ivec3(pixel, layer), mip);" in crossgl
    assert "fromPacked = texelFetch(tiles, packedTile.xyz, packedTile.w);" in crossgl
    assert "fromVolume = texelFetch(volume, ivec3(pixel, z), mip);" in crossgl
    assert "texelFetch(tiles, ivec4(pixel, layer, mip), 0)" not in crossgl
    assert "texelFetch(volume, ivec4(pixel, z, mip), 0)" not in crossgl
    assert ".Load(" not in crossgl

    hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))
    assert "tiles.Load(int4(int3(pixel, layer), mip))" in hlsl
    assert "tiles.Load(int4(packedTile.xyz, packedTile.w))" in hlsl
    assert "volume.Load(int4(int3(pixel, z), mip))" in hlsl


def test_codegen_sampled_texture_load_reads_a_uint_operand_as_its_offset():
    code = textwrap.dedent("""
        Texture1D ramp : register(t0);
        Texture2D colorMap : register(t1);
        Texture2DArray layers : register(t2);
        Texture3D volume : register(t3);
        Texture2DMS<float4> msMap : register(t4);
        Texture2DMSArray<float4> msLayers : register(t5);

        float4 main(
            int x : TEXCOORD0,
            int2 pixel : TEXCOORD1,
            int3 pixelLayer : TEXCOORD2,
            int3 voxel : TEXCOORD3,
            int lod : TEXCOORD4,
            int sampleIndex : TEXCOORD5
        ) : SV_Target0 {
            uint status = 0;
            float4 line = ramp.Load(int2(x, lod), status);
            float4 color = colorMap.Load(int3(pixel, lod), status);
            float4 layer = layers.Load(int4(pixelLayer, lod), status);
            float4 volumeColor = volume.Load(int4(voxel, lod), status);
            float4 ms = msMap.Load(pixel, sampleIndex, status);
            float4 msLayer = msLayers.Load(pixelLayer, sampleIndex, status);
            bool mapped = CheckAccessFullyMapped(status);
            return mapped ? line + color + layer + volumeColor + ms + msLayer
                : float4(0.0, 0.0, 0.0, 0.0);
        }
    """).strip()

    crossgl = generate_crossgl(code)

    # Sampled textures have no Load(location, Status) overload: DXC reads the uint operand as the offset, which
    # converts to the texture's offset vector (DXC gen_intrin_main.txt, Texture*Methods).
    assert "texelFetchOffset(ramp, x, lod, int(status))" in crossgl
    assert "texelFetchOffset(colorMap, pixel, lod, ivec2(status))" in crossgl
    assert "texelFetchOffset(layers, pixelLayer, lod, ivec2(status))" in crossgl
    assert "texelFetchOffset(volume, voxel, lod, ivec3(status))" in crossgl
    assert "texelFetch(msMap, ((pixel) + ivec2(status)), sampleIndex)" in crossgl
    assert (
        "texelFetch(msLayers, ((pixelLayer) + ivec3(ivec2(status), 0)), sampleIndex)"
        in crossgl
    )
    assert "textureResidency" not in crossgl
    assert ".Load(" not in crossgl

    hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))

    assert "float4 line_ = ramp.Load(int2((x + int(status)), lod));" in hlsl
    assert (
        "float4 color = colorMap.Load(int3((pixel + int2(status, status)), lod));"
        in hlsl
    )
    assert (
        "float4 ms = msMap.Load((pixel + int2(status, status)), sampleIndex);" in hlsl
    )
    assert "texelFetch(" not in hlsl


def test_codegen_multisample_storage_image_status_loads_roundtrip_to_srv_reads(
    tmp_path,
):
    code = textwrap.dedent("""
        RWTexture2DMS<float4> msImage : register(u0);
        RWTexture2DMSArray<uint> counters : register(u1);

        float4 main(
            int2 pixel : TEXCOORD0,
            int3 pixelLayer : TEXCOORD1,
            int sampleIndex : TEXCOORD2
        ) : SV_Target0 {
            uint status = 0;
            float4 color = msImage.Load(pixel, sampleIndex, status);
            uint count = counters.Load(pixelLayer, sampleIndex, status);
            bool mapped = CheckAccessFullyMapped(status);
            return mapped ? color + float4(count, count, count, count) : float4(0.0);
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert (
        "vec4 color = (status = uint(textureResidency(imageLoad(msImage, pixel, sampleIndex), "
        "crosstl_status_texel_0)), crosstl_status_texel_0);"
    ) in crossgl
    assert (
        "uint count = (status = uint(textureResidency(imageLoad(counters, pixelLayer, sampleIndex), "
        "crosstl_status_texel_1)), crosstl_status_texel_1.x);"
    ) in crossgl
    assert "uvec4 crosstl_status_texel_1;" in crossgl
    assert ".Load(" not in crossgl

    parsed = parse_crossgl(crossgl)
    declare_hlsl_residency_status(parsed, "directx")
    hlsl = TranslatorHLSLCodeGen().generate(parsed)

    # The SRV a multisample storage image is read through takes an offset before Status.
    assert "Texture2DMS<float4> msImage : register(t0);" in hlsl
    assert "Texture2DMSArray<uint> counters : register(t1);" in hlsl
    assert (
        "msImage.Load(pixel, sampleIndex, int2(0, 0), crosstl_residency_status_0)"
        in hlsl
    )
    assert (
        "uint4(counters.Load(pixelLayer, sampleIndex, int2(0, 0), "
        "crosstl_residency_status_1), 0u, 0u, 1u)" in hlsl
    )
    assert "RWTexture2DMS" not in hlsl
    assert_hlsl_pixel_shader_compiles_if_available(hlsl, tmp_path)


def test_codegen_resource_array_receivers_use_canonical_calls():
    code = textwrap.dedent("""
        Texture2D textures[2] : register(t0);
        SamplerState samp : register(s0);
        RWTexture2D<float4> images[2] : register(u0);
        RWStructuredBuffer<int> buffers[2] : register(u2);

        float4 main(float2 uv : TEXCOORD0, uint index : TEXCOORD1) : SV_Target0 {
            float4 c = textures[index].Sample(samp, uv);
            images[index][uint2(1, 2)] = c;
            buffers[index].Store(0, 7);
            int v = buffers[index].Load(0);
            return c + images[index][uint2(1, 2)] + float4(v);
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "texture2D textures[2];" in crossgl
    assert "image2D images[2];" in crossgl
    assert "RWStructuredBuffer<int> buffers[2];" in crossgl
    assert "texture(textures[index], samp, uv)" in crossgl
    assert "imageStore(images[index], uvec2(1, 2), c);" in crossgl
    assert "buffer_store(buffers[index], 0, 7);" in crossgl
    assert "buffer_load(buffers[index], 0)" in crossgl
    assert ".Sample(" not in crossgl
    assert ".Store(" not in crossgl

    shader_ast = parse_crossgl(crossgl)
    assert shader_ast is not None

    hlsl = TranslatorHLSLCodeGen().generate(shader_ast)
    assert "RWStructuredBuffer<int> buffers[2] : register(u2);" in hlsl
    assert "buffers[index][0] = 7;" in hlsl
    assert "buffers[index].Store(" not in hlsl
    assert "int v = buffers[index][0];" in hlsl
    assert "buffer_store(" not in hlsl
    assert "buffer_load(" not in hlsl


def test_codegen_resource_array_spaces_roundtrip_for_srv_uav_and_typed_buffers():
    code = textwrap.dedent("""
        Texture2D textures[2] : register(t3, space1);
        SamplerState samplers[2] : register(s5, space1);
        RWTexture2D<float4> images[2] : register(u4, space2);
        RWStructuredBuffer<int> buffers[2] : register(u6, space3);
        RWBuffer<uint> counters[2] : register(u8, space4);

        float4 main(float2 uv : TEXCOORD0, uint index : TEXCOORD1) : SV_Target0 {
            float4 c = textures[index].Sample(samplers[index], uv);
            images[index][uint2(1, 2)] = c;
            buffers[index].Store(0, 7);
            int v = buffers[index].Load(0);
            uint oldValue;
            InterlockedAdd(counters[index][0], 1u, oldValue);
            return c + images[index][uint2(1, 2)] + float4(v + int(oldValue));
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "@ register(t3, space1)" in crossgl
    assert "texture2D textures[2];" in crossgl
    assert "@ register(s5, space1)" in crossgl
    assert "sampler samplers[2];" in crossgl
    assert "@ register(u4, space2)" in crossgl
    assert "image2D images[2];" in crossgl
    assert "@ register(u6, space3)" in crossgl
    assert "RWStructuredBuffer<int> buffers[2];" in crossgl
    assert "@ register(u8, space4)" in crossgl
    assert "uimageBuffer counters[2];" in crossgl
    assert "texture(textures[index], samplers[index], uv)" in crossgl
    assert "imageStore(images[index], uvec2(1, 2), c);" in crossgl
    assert "buffer_store(buffers[index], 0, 7);" in crossgl
    assert "buffer_load(buffers[index], 0)" in crossgl
    assert "oldValue = imageAtomicAdd(counters[index], 0, 1u);" in crossgl

    hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))

    assert "Texture2D textures[2] : register(t3, space1);" in hlsl
    assert "SamplerState samplers[2] : register(s5, space1);" in hlsl
    assert "RWTexture2D<float4> images[2] : register(u4, space2);" in hlsl
    assert "RWStructuredBuffer<int> buffers[2] : register(u6, space3);" in hlsl
    assert "RWBuffer<uint> counters[2] : register(u8, space4);" in hlsl
    assert "textures[index].Sample(samplers[index], uv)" in hlsl
    assert "images[index][uint2(1, 2)] = c;" in hlsl
    assert "buffers[index][0] = 7;" in hlsl
    assert "buffers[index].Store(" not in hlsl
    assert "int v = buffers[index][0];" in hlsl
    assert (
        "oldValue = __crossgl_imageAtomicAdd_RWBuffer_uint(counters[index], 0, 1u);"
        in hlsl
    )
    assert "InterlockedAdd(buffer[coord], value0, original);" in hlsl
    assert "buffer_store(" not in hlsl
    assert "buffer_load(" not in hlsl
    assert "atomicAdd(counters" not in hlsl


def test_codegen_nonuniform_resource_index_descriptor_arrays_roundtrip():
    code = textwrap.dedent("""
        Texture2D<float4> textures[4] : register(t0, space1);
        SamplerState samplers[4] : register(s0, space1);

        float4 main(
            float2 uv : TEXCOORD0,
            uint materialIndex : TEXCOORD1,
            uint samplerIndex : TEXCOORD2
        ) : SV_Target0 {
            uint textureIndex = NonUniformResourceIndex(materialIndex);
            uint samplerSlot = NonUniformResourceIndex(samplerIndex);
            return textures[textureIndex].Sample(samplers[samplerSlot], uv);
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "texture2D textures[4];" in crossgl
    assert "sampler samplers[4];" in crossgl
    assert "uint textureIndex = NonUniformResourceIndex(materialIndex);" in crossgl
    assert "uint samplerSlot = NonUniformResourceIndex(samplerIndex);" in crossgl
    assert "texture(textures[textureIndex], samplers[samplerSlot], uv)" in crossgl
    assert ".Sample(" not in crossgl

    hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))

    assert "Texture2D textures[4] : register(t0, space1);" in hlsl
    assert "SamplerState samplers[4] : register(s0, space1);" in hlsl
    assert "uint textureIndex = NonUniformResourceIndex(materialIndex);" in hlsl
    assert "uint samplerSlot = NonUniformResourceIndex(samplerIndex);" in hlsl
    assert "textures[textureIndex].Sample(samplers[samplerSlot], uv)" in hlsl
    assert "float textureIndex" not in hlsl
    assert "float samplerSlot" not in hlsl


def test_codegen_nonuniform_resource_index_multidimensional_arrays_roundtrip():
    code = textwrap.dedent("""
        Texture2D<float4> textures[][4] : register(t0, space2);
        SamplerState samplers[] : register(s0, space2);

        float4 main(
            float2 uv : TEXCOORD0,
            uint materialIndex : TEXCOORD1,
            uint tileIndex : TEXCOORD2
        ) : SV_Target0 {
            uint nonUniformMaterial = NonUniformResourceIndex(materialIndex);
            uint nonUniformTile = NonUniformResourceIndex(tileIndex);
            return textures[nonUniformMaterial][nonUniformTile].Sample(
                samplers[nonUniformMaterial],
                uv
            );
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "texture2D textures[][4];" in crossgl
    assert "sampler samplers[];" in crossgl
    assert (
        "uint nonUniformMaterial = NonUniformResourceIndex(materialIndex);" in crossgl
    )
    assert "uint nonUniformTile = NonUniformResourceIndex(tileIndex);" in crossgl
    assert (
        "texture(textures[nonUniformMaterial][nonUniformTile], "
        "samplers[nonUniformMaterial], uv)" in crossgl
    )

    hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))

    assert "Texture2D textures[][4] : register(t0, space2);" in hlsl
    assert "SamplerState samplers[] : register(s0, space2);" in hlsl
    assert "uint nonUniformMaterial = NonUniformResourceIndex(materialIndex);" in hlsl
    assert "uint nonUniformTile = NonUniformResourceIndex(tileIndex);" in hlsl
    assert (
        "textures[nonUniformMaterial][nonUniformTile].Sample("
        "samplers[nonUniformMaterial], uv)" in hlsl
    )
    assert "float nonUniformMaterial" not in hlsl
    assert "float nonUniformTile" not in hlsl


def test_codegen_feedback_texture_arrays_preserve_feedback_kind_and_uav_registers():
    code = textwrap.dedent("""
        Texture2D<float4> pairedTextures[2] : register(t0, space9);
        SamplerState linearSampler : register(s0, space9);
        FeedbackTexture2D<SAMPLER_FEEDBACK_MIN_MIP> feedbackMin[2] : register(u0, space9);
        FeedbackTexture2DArray<SAMPLER_FEEDBACK_MIP_REGION_USED> feedbackUsed[] : register(u2, space9);

        void main(float2 uv : TEXCOORD0, uint materialIndex : TEXCOORD1) {
            uint slot = NonUniformResourceIndex(materialIndex);
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "@ register(t0, space9)" in crossgl
    assert "texture2D pairedTextures[2];" in crossgl
    assert "@ register(u0, space9)" in crossgl
    assert "feedbackTexture2D<SAMPLER_FEEDBACK_MIN_MIP> feedbackMin[2];" in crossgl
    assert "@ register(u2, space9)" in crossgl
    assert (
        "feedbackTexture2DArray<SAMPLER_FEEDBACK_MIP_REGION_USED> feedbackUsed[];"
        in crossgl
    )
    assert "uint slot = NonUniformResourceIndex(materialIndex);" in crossgl

    hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))

    assert "Texture2D pairedTextures[2] : register(t0, space9);" in hlsl
    assert "SamplerState linearSampler : register(s0, space9);" in hlsl
    assert (
        "FeedbackTexture2D<SAMPLER_FEEDBACK_MIN_MIP> feedbackMin[2] : "
        "register(u0, space9);" in hlsl
    )
    assert (
        "FeedbackTexture2DArray<SAMPLER_FEEDBACK_MIP_REGION_USED> feedbackUsed[] : "
        "register(u2, space9);" in hlsl
    )
    assert "uint slot = NonUniformResourceIndex(materialIndex);" in hlsl
    assert "feedbackTexture2D" not in hlsl
    assert "feedbackTexture2DArray" not in hlsl


def test_codegen_feedback_texture_write_methods_roundtrip_to_canonical_helpers():
    code = textwrap.dedent("""
        Texture2D<float4> pairedTexture : register(t0, space10);
        Texture2DArray<float4> pairedLayers : register(t1, space10);
        SamplerState pairedSampler : register(s0, space10);
        FeedbackTexture2D<SAMPLER_FEEDBACK_MIN_MIP> feedbackMin[2] : register(u0, space10);
        FeedbackTexture2DArray<SAMPLER_FEEDBACK_MIP_REGION_USED> feedbackUsed[] : register(u2, space10);

        float4 main(float2 uv : TEXCOORD0, float layer : TEXCOORD1, uint feedbackIndex : TEXCOORD2) : SV_Target0 {
            uint slot = NonUniformResourceIndex(feedbackIndex);
            float2 ddxValue = float2(0.25, 0.0);
            float2 ddyValue = float2(0.0, 0.25);
            float3 uvLayer = float3(uv, layer);
            feedbackMin[slot].WriteSamplerFeedback(pairedTexture, pairedSampler, uv);
            feedbackMin[slot].WriteSamplerFeedbackBias(pairedTexture, pairedSampler, uv, 0.5);
            feedbackMin[slot].WriteSamplerFeedbackGrad(pairedTexture, pairedSampler, uv, ddxValue, ddyValue);
            feedbackMin[slot].WriteSamplerFeedbackLevel(pairedTexture, pairedSampler, uv, 2.0);
            feedbackUsed[slot].WriteSamplerFeedbackLevel(pairedLayers, pairedSampler, uvLayer, 1.0);
            return pairedTexture.Sample(pairedSampler, uv);
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert (
        "write_sampler_feedback(feedbackMin[slot], pairedTexture, pairedSampler, uv);"
        in crossgl
    )
    assert (
        "write_sampler_feedback_bias("
        "feedbackMin[slot], pairedTexture, pairedSampler, uv, 0.5);" in crossgl
    )
    assert (
        "write_sampler_feedback_grad("
        "feedbackMin[slot], pairedTexture, pairedSampler, uv, ddxValue, ddyValue);"
        in crossgl
    )
    assert (
        "write_sampler_feedback_level("
        "feedbackMin[slot], pairedTexture, pairedSampler, uv, 2.0);" in crossgl
    )
    assert (
        "write_sampler_feedback_level("
        "feedbackUsed[slot], pairedLayers, pairedSampler, uvLayer, 1.0);" in crossgl
    )
    assert ".WriteSamplerFeedback" not in crossgl

    hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))

    assert (
        "FeedbackTexture2D<SAMPLER_FEEDBACK_MIN_MIP> feedbackMin[2] : "
        "register(u0, space10);" in hlsl
    )
    assert (
        "FeedbackTexture2DArray<SAMPLER_FEEDBACK_MIP_REGION_USED> feedbackUsed[] : "
        "register(u2, space10);" in hlsl
    )
    assert (
        "feedbackMin[slot].WriteSamplerFeedback(pairedTexture, pairedSampler, uv);"
        in hlsl
    )
    assert (
        "feedbackMin[slot].WriteSamplerFeedbackBias("
        "pairedTexture, pairedSampler, uv, 0.5);" in hlsl
    )
    assert (
        "feedbackMin[slot].WriteSamplerFeedbackGrad("
        "pairedTexture, pairedSampler, uv, ddxValue, ddyValue);" in hlsl
    )
    assert (
        "feedbackMin[slot].WriteSamplerFeedbackLevel("
        "pairedTexture, pairedSampler, uv, 2.0);" in hlsl
    )
    assert (
        "feedbackUsed[slot].WriteSamplerFeedbackLevel("
        "pairedLayers, pairedSampler, uvLayer, 1.0);" in hlsl
    )
    assert "write_sampler_feedback" not in hlsl


def test_codegen_nonuniform_resource_index_typed_and_raw_buffer_arrays_roundtrip():
    code = textwrap.dedent("""
        StructuredBuffer<float4> positions[4] : register(t0, space3);
        RWStructuredBuffer<float4> outPositions[4] : register(u0, space3);
        ByteAddressBuffer rawBuffers[4] : register(t4, space3);
        RWByteAddressBuffer rwRawBuffers[4] : register(u4, space3);

        float4 main(
            uint materialIndex : TEXCOORD0,
            uint outputIndex : TEXCOORD1
        ) : SV_Target0 {
            uint src = NonUniformResourceIndex(materialIndex);
            uint dst = NonUniformResourceIndex(outputIndex);
            float4 value = positions[src][0];
            outPositions[dst][0] = value;
            uint raw = rawBuffers[src].Load(0);
            rwRawBuffers[dst].Store(0, raw);
            return value + float4(raw & 1u, 0, 0, 0);
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "StructuredBuffer<float4> positions[4];" in crossgl
    assert "RWStructuredBuffer<float4> outPositions[4];" in crossgl
    assert "ByteAddressBuffer rawBuffers[4];" in crossgl
    assert "RWByteAddressBuffer rwRawBuffers[4];" in crossgl
    assert "uint src = NonUniformResourceIndex(materialIndex);" in crossgl
    assert "uint dst = NonUniformResourceIndex(outputIndex);" in crossgl
    assert "vec4 value = positions[src][0];" in crossgl
    assert "outPositions[dst][0] = value;" in crossgl
    assert "uint raw = buffer_load(rawBuffers[src], 0);" in crossgl
    assert "buffer_store(rwRawBuffers[dst], 0, raw);" in crossgl

    hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))

    assert "StructuredBuffer<float4> positions[4] : register(t0, space3);" in hlsl
    assert "RWStructuredBuffer<float4> outPositions[4] : register(u0, space3);" in hlsl
    assert "ByteAddressBuffer rawBuffers[4] : register(t4, space3);" in hlsl
    assert "RWByteAddressBuffer rwRawBuffers[4] : register(u4, space3);" in hlsl
    assert "uint src = NonUniformResourceIndex(materialIndex);" in hlsl
    assert "uint dst = NonUniformResourceIndex(outputIndex);" in hlsl
    assert "float4 value = positions[src][0];" in hlsl
    assert "outPositions[dst][0] = value;" in hlsl
    assert "uint raw = rawBuffers[src].Load(0);" in hlsl
    assert "rwRawBuffers[dst].Store(0, raw);" in hlsl
    assert "float src" not in hlsl
    assert "float dst" not in hlsl
    assert "buffer_load(" not in hlsl
    assert "buffer_store(" not in hlsl


def test_codegen_nonuniform_resource_index_multidimensional_typed_buffer_arrays_roundtrip():
    code = textwrap.dedent("""
        Buffer<float4> coefficients[][2] : register(t0, space4);
        RWBuffer<uint> counters[] : register(u0, space4);

        float4 main(
            uint materialIndex : TEXCOORD0,
            uint tileIndex : TEXCOORD1
        ) : SV_Target0 {
            uint nonUniformMaterial = NonUniformResourceIndex(materialIndex);
            uint nonUniformTile = NonUniformResourceIndex(tileIndex);
            float4 value = coefficients[nonUniformMaterial][nonUniformTile][0];
            uint oldValue;
            InterlockedAdd(counters[nonUniformMaterial][0], 1u, oldValue);
            return value + float4(oldValue, 0, 0, 0);
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "samplerBuffer coefficients[][2];" in crossgl
    assert "uimageBuffer counters[];" in crossgl
    assert (
        "uint nonUniformMaterial = NonUniformResourceIndex(materialIndex);" in crossgl
    )
    assert "uint nonUniformTile = NonUniformResourceIndex(tileIndex);" in crossgl
    assert (
        "vec4 value = texelFetch(coefficients[nonUniformMaterial][nonUniformTile], 0);"
        in crossgl
    )
    assert "oldValue = imageAtomicAdd(counters[nonUniformMaterial], 0, 1u);" in crossgl

    hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))

    assert "Buffer<float4> coefficients[][2] : register(t0, space4);" in hlsl
    assert "RWBuffer<uint> counters[] : register(u0, space4);" in hlsl
    assert "uint nonUniformMaterial = NonUniformResourceIndex(materialIndex);" in hlsl
    assert "uint nonUniformTile = NonUniformResourceIndex(tileIndex);" in hlsl
    assert (
        "float4 value = coefficients[nonUniformMaterial][nonUniformTile].Load(0);"
        in hlsl
    )
    assert (
        "oldValue = __crossgl_imageAtomicAdd_RWBuffer_uint("
        "counters[nonUniformMaterial], 0, 1u);" in hlsl
    )
    assert "InterlockedAdd(buffer[coord], value0, original);" in hlsl
    assert "float nonUniformMaterial" not in hlsl
    assert "float nonUniformTile" not in hlsl
    assert "atomicAdd(" not in hlsl


def test_codegen_append_consume_structured_buffers_roundtrip():
    code = textwrap.dedent("""
        AppendStructuredBuffer<int> appendValues : register(u1);
        ConsumeStructuredBuffer<int> consumeValues : register(u2);

        void main(uint value : TEXCOORD0) {
            appendValues.Append(int(value));
            int consumed = consumeValues.Consume();
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "AppendStructuredBuffer<int> appendValues;" in crossgl
    assert "ConsumeStructuredBuffer<int> consumeValues;" in crossgl
    assert "buffer_append(appendValues, int(value));" in crossgl
    assert "int consumed = buffer_consume(consumeValues);" in crossgl
    assert ".Append(" not in crossgl
    assert ".Consume(" not in crossgl

    shader_ast = parse_crossgl(crossgl)
    assert shader_ast is not None

    hlsl = TranslatorHLSLCodeGen().generate(shader_ast)
    assert "AppendStructuredBuffer<int> appendValues : register(u1);" in hlsl
    assert "ConsumeStructuredBuffer<int> consumeValues : register(u2);" in hlsl
    assert "appendValues.Append(int(value));" in hlsl
    assert "int consumed = consumeValues.Consume();" in hlsl
    assert "buffer_append(" not in hlsl
    assert "buffer_consume(" not in hlsl


def test_codegen_append_consume_structured_buffer_arrays_roundtrip():
    code = textwrap.dedent("""
        AppendStructuredBuffer<int> appendValues[4] : register(u0, space5);
        ConsumeStructuredBuffer<int> consumeValues[4] : register(u4, space5);

        void main(uint queueIndex : TEXCOORD0, uint value : TEXCOORD1) {
            uint slot = NonUniformResourceIndex(queueIndex);
            appendValues[slot].Append(int(value));
            int consumed = consumeValues[slot].Consume();
            appendValues[slot].Append(consumed + 1);
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "@ register(u0, space5)" in crossgl
    assert "AppendStructuredBuffer<int> appendValues[4];" in crossgl
    assert "@ register(u4, space5)" in crossgl
    assert "ConsumeStructuredBuffer<int> consumeValues[4];" in crossgl
    assert "uint slot = NonUniformResourceIndex(queueIndex);" in crossgl
    assert "buffer_append(appendValues[slot], int(value));" in crossgl
    assert "int consumed = buffer_consume(consumeValues[slot]);" in crossgl
    assert "buffer_append(appendValues[slot], consumed + 1);" in crossgl
    assert ".Append(" not in crossgl
    assert ".Consume(" not in crossgl

    hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))

    assert "AppendStructuredBuffer<int> appendValues[4] : register(u0, space5);" in hlsl
    assert (
        "ConsumeStructuredBuffer<int> consumeValues[4] : register(u4, space5);" in hlsl
    )
    assert "uint slot = NonUniformResourceIndex(queueIndex);" in hlsl
    assert "appendValues[slot].Append(int(value));" in hlsl
    assert "int consumed = consumeValues[slot].Consume();" in hlsl
    assert "appendValues[slot].Append((consumed + 1));" in hlsl
    assert "float slot" not in hlsl
    assert "buffer_append(" not in hlsl
    assert "buffer_consume(" not in hlsl


def test_codegen_append_consume_multidimensional_buffer_arrays_roundtrip():
    code = textwrap.dedent("""
        AppendStructuredBuffer<uint> appendQueues[][2] : register(u0, space6);
        ConsumeStructuredBuffer<uint> consumeQueues[] : register(u8, space6);

        uint main(uint queueIndex : TEXCOORD0, uint laneIndex : TEXCOORD1) : SV_Target0 {
            uint queue = NonUniformResourceIndex(queueIndex);
            uint lane = NonUniformResourceIndex(laneIndex);
            uint consumed = consumeQueues[queue].Consume();
            appendQueues[queue][lane].Append(consumed + lane);
            return consumed;
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "@ register(u0, space6)" in crossgl
    assert "AppendStructuredBuffer<uint> appendQueues[][2];" in crossgl
    assert "@ register(u8, space6)" in crossgl
    assert "ConsumeStructuredBuffer<uint> consumeQueues[];" in crossgl
    assert "uint queue = NonUniformResourceIndex(queueIndex);" in crossgl
    assert "uint lane = NonUniformResourceIndex(laneIndex);" in crossgl
    assert "uint consumed = buffer_consume(consumeQueues[queue]);" in crossgl
    assert "buffer_append(appendQueues[queue][lane], consumed + lane);" in crossgl

    hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))

    # DXC refuses the source: the first array takes every register after u0, u8 included. It moves to its own space.
    assert (
        "AppendStructuredBuffer<uint> appendQueues[][2] : register(u0, space7);" in hlsl
    )
    assert "ConsumeStructuredBuffer<uint> consumeQueues[] : register(u8, space6);" in (
        hlsl
    )
    assert "uint queue = NonUniformResourceIndex(queueIndex);" in hlsl
    assert "uint lane = NonUniformResourceIndex(laneIndex);" in hlsl
    assert "uint consumed = consumeQueues[queue].Consume();" in hlsl
    assert "appendQueues[queue][lane].Append((consumed + lane));" in hlsl
    assert "float queue" not in hlsl
    assert "float lane" not in hlsl
    assert "buffer_append(" not in hlsl
    assert "buffer_consume(" not in hlsl


def test_codegen_rwstructured_buffer_counter_methods_roundtrip():
    code = textwrap.dedent("""
        RWStructuredBuffer<uint> counters[2] : register(u0, space7);

        uint main(uint queueIndex : TEXCOORD0) : SV_Target0 {
            uint slot = NonUniformResourceIndex(queueIndex);
            uint nextIndex = counters[slot].IncrementCounter();
            uint oldIndex = counters[slot].DecrementCounter();
            counters[slot][nextIndex] = oldIndex;
            return nextIndex + oldIndex;
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "@ register(u0, space7)" in crossgl
    assert "RWStructuredBuffer<uint> counters[2];" in crossgl
    assert "uint slot = NonUniformResourceIndex(queueIndex);" in crossgl
    assert "uint nextIndex = buffer_increment_counter(counters[slot]);" in crossgl
    assert "uint oldIndex = buffer_decrement_counter(counters[slot]);" in crossgl
    assert "counters[slot][nextIndex] = oldIndex;" in crossgl
    assert ".IncrementCounter(" not in crossgl
    assert ".DecrementCounter(" not in crossgl

    hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))

    assert "RWStructuredBuffer<uint> counters[2] : register(u0, space7);" in hlsl
    assert "uint slot = NonUniformResourceIndex(queueIndex);" in hlsl
    assert "uint nextIndex = counters[slot].IncrementCounter();" in hlsl
    assert "uint oldIndex = counters[slot].DecrementCounter();" in hlsl
    assert "counters[slot][nextIndex] = oldIndex;" in hlsl
    assert "float nextIndex" not in hlsl
    assert "float oldIndex" not in hlsl
    assert "buffer_increment_counter(" not in hlsl
    assert "buffer_decrement_counter(" not in hlsl


def test_codegen_buffer_get_dimensions_array_receivers_roundtrip():
    code = textwrap.dedent("""
        StructuredBuffer<float4> sourceBuffers[3] : register(t0, space8);
        RWStructuredBuffer<uint> outputBuffers[3] : register(u0, space8);
        ByteAddressBuffer rawInputs[3] : register(t3, space8);
        RWByteAddressBuffer rawOutputs[3] : register(u3, space8);

        uint main(uint bufferIndex : TEXCOORD0) : SV_Target0 {
            uint slot = NonUniformResourceIndex(bufferIndex);
            uint sourceCount;
            uint sourceStride;
            uint outputCount;
            uint outputStride;
            uint rawInputBytes;
            uint rawOutputBytes;
            sourceBuffers[slot].GetDimensions(sourceCount, sourceStride);
            outputBuffers[slot].GetDimensions(outputCount, outputStride);
            rawInputs[slot].GetDimensions(rawInputBytes);
            rawOutputs[slot].GetDimensions(rawOutputBytes);
            return sourceCount + sourceStride + outputCount + outputStride
                + rawInputBytes + rawOutputBytes;
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "StructuredBuffer<float4> sourceBuffers[3];" in crossgl
    assert "RWStructuredBuffer<uint> outputBuffers[3];" in crossgl
    assert "ByteAddressBuffer rawInputs[3];" in crossgl
    assert "RWByteAddressBuffer rawOutputs[3];" in crossgl
    assert "uint slot = NonUniformResourceIndex(bufferIndex);" in crossgl
    assert (
        "buffer_dimensions(sourceBuffers[slot], sourceCount, sourceStride);" in crossgl
    )
    assert (
        "buffer_dimensions(outputBuffers[slot], outputCount, outputStride);" in crossgl
    )
    assert "buffer_dimensions(rawInputs[slot], rawInputBytes);" in crossgl
    assert "buffer_dimensions(rawOutputs[slot], rawOutputBytes);" in crossgl
    assert ".GetDimensions(" not in crossgl

    hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))

    assert "StructuredBuffer<float4> sourceBuffers[3] : register(t0, space8);" in hlsl
    assert "RWStructuredBuffer<uint> outputBuffers[3] : register(u0, space8);" in hlsl
    assert "ByteAddressBuffer rawInputs[3] : register(t3, space8);" in hlsl
    assert "RWByteAddressBuffer rawOutputs[3] : register(u3, space8);" in hlsl
    assert "uint slot = NonUniformResourceIndex(bufferIndex);" in hlsl
    assert "sourceBuffers[slot].GetDimensions(sourceCount, sourceStride);" in hlsl
    assert "outputBuffers[slot].GetDimensions(outputCount, outputStride);" in hlsl
    assert "rawInputs[slot].GetDimensions(rawInputBytes);" in hlsl
    assert "rawOutputs[slot].GetDimensions(rawOutputBytes);" in hlsl
    assert "float slot" not in hlsl
    assert "buffer_dimensions(" not in hlsl


def test_codegen_sample_cmp_infers_shadow_texture_for_translator_roundtrip():
    code = textwrap.dedent("""
        Texture2D<float> shadowMap : register(t0);
        SamplerComparisonState compareSampler : register(s0);

        float4 main(float2 uv : TEXCOORD0, float depth : TEXCOORD1) : SV_Target {
            float sampled = shadowMap.SampleCmpLevelZero(compareSampler, uv, depth);
            return float4(sampled);
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "texture2DShadow shadowMap;" in crossgl
    assert "sampler compareSampler;" in crossgl
    assert "samplerShadow" not in crossgl
    assert "textureCompareLod(shadowMap, compareSampler, uv, depth, 0.0)" in crossgl

    ast = parse_crossgl(crossgl)
    glsl = GLSLCodeGen().generate(ast)
    assert "layout(binding = 0) uniform sampler2DShadow shadowMap;" in glsl
    assert "textureLod(shadowMap, vec3(uv, depth), 0.0)" in glsl
    assert "unsupported GLSL texture compare" not in glsl

    hlsl = TranslatorHLSLCodeGen().generate(ast)
    assert "Texture2D shadowMap" in hlsl
    assert "SamplerComparisonState compareSampler" in hlsl
    assert "shadowMap.SampleCmpLevelZero(compareSampler, uv, depth)" in hlsl


def test_codegen_sample_cmp_infers_shadow_1d_textures_for_translator_roundtrip():
    # Regression test for CrossGL/crosstl #2640 (also #2639, #2641): a
    # Texture1D/Texture1DArray used only with SampleCmp* is imported as a
    # 1D shadow texture, and the HLSL generator must recognise the combined
    # sampler1DShadow/sampler1DArrayShadow resource type.
    code = textwrap.dedent("""
        Texture1D<float> shadowLine : register(t0);
        Texture1DArray<float> shadowLineArray : register(t1);
        SamplerComparisonState compareSampler : register(s0);

        float4 main(float coord : TEXCOORD0, float2 coordLayer : TEXCOORD1, float depth : TEXCOORD2) : SV_Target {
            float a = shadowLine.SampleCmp(compareSampler, coord, depth);
            float b = shadowLineArray.SampleCmpLevelZero(compareSampler, coordLayer, depth);
            return float4(a + b);
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "texture1DShadow shadowLine;" in crossgl
    assert "texture1DArrayShadow shadowLineArray;" in crossgl
    assert "textureCompare(shadowLine, compareSampler, coord, depth)" in crossgl
    assert (
        "textureCompareLod(shadowLineArray, compareSampler, coordLayer, depth, 0.0)"
        in crossgl
    )

    ast = parse_crossgl(crossgl)
    hlsl = TranslatorHLSLCodeGen().generate(ast)
    assert "Texture1D shadowLine" in hlsl
    assert "Texture1DArray shadowLineArray" in hlsl
    assert "SamplerComparisonState compareSampler" in hlsl
    assert "shadowLine.SampleCmp(compareSampler, coord, depth)" in hlsl
    assert (
        "shadowLineArray.SampleCmpLevelZero(compareSampler, coordLayer, depth)" in hlsl
    )


def test_codegen_sample_cmp_1d_shadow_textures_translate_to_glsl_and_metal_refuses():
    # Regression test for CrossGL/crosstl #4428: the HLSL fix in #4421 left
    # GLSL and Metal behind. GLSL must declare sampler1DShadow and
    # sampler1DArrayShadow and emit texture, textureLod and textureGrad with
    # the reference in the coordinate (GLSL 4.60 section 8.9.2; the 1D
    # shadow coordinate is vec3(u, unused, Dref)). Metal has no
    # one-dimensional depth texture, so it refuses with a typed diagnostic
    # naming the type.
    code = textwrap.dedent("""
        Texture1D<float> shadowLine : register(t0);
        Texture1DArray<float> shadowLineArray : register(t1);
        SamplerComparisonState compareSampler : register(s0);

        float lookup(Texture1D<float> t, SamplerComparisonState s, float u, float ref) {
            return t.SampleCmp(s, u, ref);
        }

        float4 main(float coord : TEXCOORD0, float2 coordLayer : TEXCOORD1, float depth : TEXCOORD2, float ddx : TEXCOORD3, float ddy : TEXCOORD4) : SV_Target {
            float a = lookup(shadowLine, compareSampler, coord, depth);
            float b = shadowLine.SampleCmp(compareSampler, coord, depth);
            float c = shadowLineArray.SampleCmpLevelZero(compareSampler, coordLayer, depth);
            float g = shadowLine.SampleCmpGrad(compareSampler, coord, depth, ddx, ddy);
            float h = shadowLineArray.SampleCmpGrad(compareSampler, coordLayer, depth, ddx, ddy);
            return float4(a + b + c + g + h);
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "texture1DShadow shadowLine;" in crossgl
    assert "texture1DArrayShadow shadowLineArray;" in crossgl
    assert "textureCompare(shadowLine, compareSampler, coord, depth)" in crossgl
    assert (
        "textureCompareLod(shadowLineArray, compareSampler, coordLayer, depth, 0.0)"
        in crossgl
    )
    assert (
        "textureCompareGrad(shadowLine, compareSampler, coord, depth, ddx, ddy)"
        in crossgl
    )
    assert (
        "textureCompareGrad(shadowLineArray, compareSampler, coordLayer, depth, ddx, ddy)"
        in crossgl
    )

    ast = parse_crossgl(crossgl)
    glsl = GLSLCodeGen().generate(ast)
    assert "layout(binding = 0) uniform sampler1DShadow shadowLine;" in glsl
    assert "layout(binding = 1) uniform sampler1DArrayShadow shadowLineArray;" in glsl
    assert "texture(shadowLine, vec3(coord, 0.0, depth))" in glsl
    assert "textureLod(shadowLineArray, vec3(coordLayer, depth), 0.0)" in glsl
    assert "textureGrad(shadowLine, vec3(coord, 0.0, depth), ddx, ddy)" in glsl
    assert "textureGrad(shadowLineArray, vec3(coordLayer, depth), ddx, ddy)" in glsl
    assert "lookup(shadowLine, coord, depth)" in glsl
    assert "unsupported GLSL texture compare" not in glsl

    # Metal has no one-dimensional depth texture: the first compare the
    # generator reaches (inside the helper, on its parameter `t`) refuses
    # with a typed diagnostic naming the type.
    with pytest.raises(UnsupportedMetalFeatureError) as exc_info:
        MetalCodeGen().generate(ast)
    assert "one-dimensional depth texture" in str(exc_info.value)
    assert "of type 'sampler1DShadow'" in str(exc_info.value)


def test_codegen_sample_cmp_offsets_on_1d_shadow_textures_translate_to_glsl():
    # GLSL 4.60 section 8.9.2 defines textureOffset and textureLodOffset for
    # sampler1DShadow and sampler1DArrayShadow with an int offset (#4428).
    code = textwrap.dedent("""
        Texture1D<float> shadowLine : register(t0);
        Texture1DArray<float> shadowLineArray : register(t1);
        SamplerComparisonState compareSampler : register(s0);

        float4 main(float coord : TEXCOORD0, float2 coordLayer : TEXCOORD1, float depth : TEXCOORD2) : SV_Target {
            float a = shadowLine.SampleCmp(compareSampler, coord, depth, 1);
            float b = shadowLineArray.SampleCmp(compareSampler, coordLayer, depth, 2);
            float c = shadowLine.SampleCmpLevelZero(compareSampler, coord, depth, 3);
            float d = shadowLineArray.SampleCmpLevelZero(compareSampler, coordLayer, depth, 4);
            return float4(a + b + c + d);
        }
    """).strip()

    glsl = GLSLCodeGen().generate(parse_crossgl(generate_crossgl(code)))

    assert "textureOffset(shadowLine, vec3(coord, 0.0, depth), 1)" in glsl
    assert "textureOffset(shadowLineArray, vec3(coordLayer, depth), 2)" in glsl
    assert "textureLodOffset(shadowLine, vec3(coord, 0.0, depth), 0.0, 3)" in glsl
    assert "textureLodOffset(shadowLineArray, vec3(coordLayer, depth), 0.0, 4)" in glsl
    assert "unsupported GLSL texture compare" not in glsl


def test_codegen_sample_cmp_infers_shadow_arrays_cubes_and_helper_args():
    code = textwrap.dedent("""
        Texture2DArray<float> shadowArray : register(t0);
        TextureCube<float> shadowCube : register(t1);
        Texture2D<float> shadowMap : register(t2);
        SamplerComparisonState compareSampler : register(s0);

        float helper(Texture2D<float> localShadow, SamplerComparisonState localSampler, float2 uv, float depth) {
            return localShadow.SampleCmpLevelZero(localSampler, uv, depth);
        }

        float4 main(float3 uvLayer : TEXCOORD0, float3 direction : TEXCOORD1, float2 uv : TEXCOORD2, float depth : TEXCOORD3) : SV_Target {
            float a = shadowArray.SampleCmpLevelZero(compareSampler, uvLayer, depth);
            float b = shadowCube.SampleCmpLevelZero(compareSampler, direction, depth);
            float c = helper(shadowMap, compareSampler, uv, depth);
            return float4(a + b + c);
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "texture2DArrayShadow shadowArray;" in crossgl
    assert "textureCubeShadow shadowCube;" in crossgl
    assert "texture2DShadow shadowMap;" in crossgl
    assert (
        "float helper(texture2DShadow localShadow, comparison_sampler localSampler"
        in crossgl
    )
    assert (
        "textureCompareLod(shadowArray, compareSampler, uvLayer, depth, 0.0)" in crossgl
    )
    assert (
        "textureCompareLod(shadowCube, compareSampler, direction, depth, 0.0)"
        in crossgl
    )
    assert "helper(shadowMap, compareSampler, uv, depth)" in crossgl

    ast = parse_crossgl(crossgl)
    glsl = GLSLCodeGen().generate(ast)
    assert "layout(binding = 0) uniform sampler2DArrayShadow shadowArray;" in glsl
    assert "layout(binding = 1) uniform samplerCubeShadow shadowCube;" in glsl
    assert "layout(binding = 2) uniform sampler2DShadow shadowMap;" in glsl
    assert (
        "textureGrad(shadowArray, vec4(uvLayer, depth), vec2(0.0), vec2(0.0))" in glsl
    )
    assert (
        "textureGrad(shadowCube, vec4(direction, depth), vec3(0.0), vec3(0.0))" in glsl
    )
    assert "helper(shadowMap, uv, depth)" in glsl
    assert "unsupported GLSL texture compare" not in glsl

    hlsl = TranslatorHLSLCodeGen().generate(ast)
    assert "Texture2DArray shadowArray" in hlsl
    assert "TextureCube shadowCube" in hlsl
    assert "Texture2D shadowMap" in hlsl
    assert "shadowArray.SampleCmpLevelZero(compareSampler, uvLayer, depth)" in hlsl
    assert "shadowCube.SampleCmpLevelZero(compareSampler, direction, depth)" in hlsl
    assert "localShadow.SampleCmpLevelZero(localSampler, uv, depth)" in hlsl

    metal = MetalCodeGen().generate(ast)
    assert "depth2d_array<float> shadowArray" in metal
    assert "depthcube<float> shadowCube" in metal
    assert "depth2d<float> shadowMap" in metal
    assert (
        "shadowArray.sample_compare(compareSampler, uvLayer.xy, uint(rint(clamp(float(uvLayer.z), 0.0, 2047.0))), depth, level(0.0))"
        in metal
    )
    assert (
        "shadowCube.sample_compare(compareSampler, direction, depth, level(0.0))"
        in metal
    )
    assert "localShadow.sample_compare(localSampler, uv, depth, level(0.0))" in metal


def test_codegen_sample_cmp_infers_shadow_struct_members():
    code = textwrap.dedent("""
        struct ResourceBundle {
            Texture2D<float> shadow;
            Texture2D<float4> color;
        };

        ResourceBundle resources;
        SamplerComparisonState compareSampler : register(s0);
        SamplerState linearSampler : register(s1);

        float4 main(float2 uv : TEXCOORD0, float depth : TEXCOORD1) : SV_Target0 {
            float sampled = resources.shadow.SampleCmpLevelZero(
                compareSampler, uv, depth
            );
            float4 color = resources.color.Sample(linearSampler, uv);
            return color + float4(sampled);
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "texture2DShadow shadow;" in crossgl
    assert "texture2D color;" in crossgl
    assert "texture2DShadow color;" not in crossgl
    assert (
        "textureCompareLod(resources.shadow, compareSampler, uv, depth, 0.0)" in crossgl
    )
    assert "texture(resources.color, linearSampler, uv)" in crossgl

    ast = parse_crossgl(crossgl)
    glsl = GLSLCodeGen().generate(ast)
    assert "sampler2DShadow shadow;" in glsl
    assert "sampler2D color;" in glsl
    assert "textureLod(resources.shadow, vec3(uv, depth), 0.0)" in glsl
    assert "texture(resources.color, uv)" in glsl
    assert "unsupported GLSL texture compare" not in glsl

    hlsl = TranslatorHLSLCodeGen().generate(ast)
    assert "Texture2D shadow" in hlsl
    assert "Texture2D color" in hlsl
    assert "resources.shadow.SampleCmpLevelZero(compareSampler, uv, depth)" in hlsl
    assert "resources.color.Sample(linearSampler, uv)" in hlsl
    assert "textureCompare(" not in hlsl


def test_codegen_shadow_struct_member_inference_is_scoped_by_struct_type():
    code = textwrap.dedent("""
        struct ShadowBundle {
            Texture2D<float> texture;
        };

        struct ColorBundle {
            Texture2D<float4> texture;
        };

        ShadowBundle shadowResources;
        ColorBundle colorResources;
        SamplerComparisonState compareSampler : register(s0);
        SamplerState linearSampler : register(s1);

        float4 main(float2 uv : TEXCOORD0, float depth : TEXCOORD1) : SV_Target0 {
            float sampled = shadowResources.texture.SampleCmpLevelZero(
                compareSampler, uv, depth
            );
            float4 color = colorResources.texture.Sample(linearSampler, uv);
            return color + float4(sampled);
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "struct ShadowBundle {\n        texture2DShadow texture;" in crossgl
    assert "struct ColorBundle {\n        texture2D texture;" in crossgl
    assert "struct ColorBundle {\n        texture2DShadow texture;" not in crossgl
    assert (
        "textureCompareLod(shadowResources.texture, compareSampler, uv, depth, 0.0)"
        in (crossgl)
    )
    assert "texture(colorResources.texture, linearSampler, uv)" in crossgl


def test_codegen_sample_cmp_infers_shadow_struct_members_through_helpers():
    code = textwrap.dedent("""
        struct ResourceBundle {
            Texture2D<float> shadow;
            Texture2D<float4> color;
        };

        ResourceBundle resources;
        SamplerComparisonState compareSampler : register(s0);
        SamplerState linearSampler : register(s1);

        float readShadow(
            Texture2D<float> source,
            SamplerComparisonState cmpSampler,
            float2 uv,
            float depth
        ) {
            return source.SampleCmpLevelZero(cmpSampler, uv, depth);
        }

        float readShadowWrapper(
            Texture2D<float> source,
            SamplerComparisonState cmpSampler,
            float2 uv,
            float depth
        ) {
            return readShadow(source, cmpSampler, uv, depth);
        }

        float4 readColor(
            Texture2D<float4> source,
            SamplerState texSampler,
            float2 uv
        ) {
            return source.Sample(texSampler, uv);
        }

        float4 main(float2 uv : TEXCOORD0, float depth : TEXCOORD1) : SV_Target0 {
            float sampled = readShadowWrapper(
                resources.shadow, compareSampler, uv, depth
            );
            float4 color = readColor(resources.color, linearSampler, uv);
            return color + float4(sampled);
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "texture2DShadow shadow;" in crossgl
    assert "texture2D color;" in crossgl
    assert "texture2DShadow color;" not in crossgl
    assert "float readShadow(texture2DShadow source" in crossgl
    assert "float readShadowWrapper(texture2DShadow source" in crossgl
    assert "vec4 readColor(texture2D source" in crossgl
    assert "readShadowWrapper(resources.shadow, compareSampler, uv, depth)" in crossgl
    assert "readColor(resources.color, linearSampler, uv)" in crossgl

    glsl = GLSLCodeGen().generate(parse_crossgl(crossgl))
    assert "sampler2DShadow shadow;" in glsl
    assert "sampler2D color;" in glsl
    assert "readShadowWrapper(resources.shadow, uv, depth)" in glsl
    assert "textureLod(source, vec3(uv, depth), 0.0)" in glsl
    assert "unsupported GLSL texture compare" not in glsl


def test_codegen_sample_cmp_infers_shadow_struct_member_arrays_through_helpers():
    code = textwrap.dedent("""
        struct ResourceBundle {
            Texture2D<float> shadows[2];
            Texture2D<float4> colors[2];
        };

        ResourceBundle resources;
        SamplerComparisonState compareSampler : register(s0);
        SamplerState linearSampler : register(s1);

        float readShadow(
            Texture2D<float> source,
            SamplerComparisonState cmpSampler,
            float2 uv,
            float depth
        ) {
            return source.SampleCmpLevelZero(cmpSampler, uv, depth);
        }

        float4 readColor(
            Texture2D<float4> source,
            SamplerState texSampler,
            float2 uv
        ) {
            return source.Sample(texSampler, uv);
        }

        float4 main(float2 uv : TEXCOORD0, float depth : TEXCOORD1, uint index : TEXCOORD2) : SV_Target0 {
            float sampled = readShadow(
                resources.shadows[index], compareSampler, uv, depth
            );
            float4 color = readColor(resources.colors[index], linearSampler, uv);
            return color + float4(sampled);
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "texture2DShadow shadows[2];" in crossgl
    assert "texture2D colors[2];" in crossgl
    assert "texture2DShadow colors[2];" not in crossgl
    assert "float readShadow(texture2DShadow source" in crossgl
    assert "vec4 readColor(texture2D source" in crossgl
    assert "readShadow(resources.shadows[index], compareSampler, uv, depth)" in crossgl
    assert "readColor(resources.colors[index], linearSampler, uv)" in crossgl

    glsl = GLSLCodeGen().generate(parse_crossgl(crossgl))
    assert "sampler2DShadow shadows[2];" in glsl
    assert "sampler2D colors[2];" in glsl
    assert "readShadow(resources.shadows[index], uv, depth)" in glsl
    assert "textureLod(source, vec3(uv, depth), 0.0)" in glsl
    assert "unsupported GLSL texture compare" not in glsl


def test_codegen_helper_propagation_keeps_mixed_texture_non_shadow():
    code = textwrap.dedent("""
        Texture2D<float4> tex : register(t0);
        SamplerState samp : register(s0);
        SamplerComparisonState compareSampler : register(s1);

        float4 readRegular(Texture2D<float4> regularSource, SamplerState localSampler, float2 uv) {
            return regularSource.Sample(localSampler, uv);
        }

        float readShadow(Texture2D<float> shadowSource, SamplerComparisonState localSampler, float2 uv, float depth) {
            return shadowSource.SampleCmpLevelZero(localSampler, uv, depth);
        }

        float4 main(float2 uv : TEXCOORD0, float depth : TEXCOORD1) : SV_Target {
            return readRegular(tex, samp, uv) + float4(readShadow(tex, compareSampler, uv, depth));
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "texture2D tex;" in crossgl
    assert "texture2DShadow tex;" not in crossgl
    assert "vec4 readRegular(texture2D regularSource, sampler localSampler" in crossgl
    assert (
        "float readShadow(texture2DShadow shadowSource, comparison_sampler localSampler"
        in crossgl
    )
    assert "readRegular(tex, samp, uv)" in crossgl
    assert "readShadow(tex, compareSampler, uv, depth)" in crossgl


def test_codegen_shadow_inference_keeps_parameter_names_scoped():
    code = textwrap.dedent("""
        Texture2D<float> shared : register(t0);
        SamplerComparisonState compareSampler : register(s0);

        float4 readRegular(Texture2D<float4> shared, SamplerState localSampler, float2 uv) {
            return shared.Sample(localSampler, uv);
        }

        float4 main(float2 uv : TEXCOORD0, float depth : TEXCOORD1) : SV_Target {
            float sampled = shared.SampleCmpLevelZero(compareSampler, uv, depth);
            return float4(sampled);
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "texture2DShadow shared;" in crossgl
    assert "vec4 readRegular(texture2D shared_, sampler localSampler" in crossgl
    assert "textureCompareLod(shared, compareSampler, uv, depth, 0.0)" in crossgl
    assert "texture(shared_, localSampler, uv)" in crossgl
    assert parse_crossgl(crossgl) is not None


def test_codegen_sample_cmp_infers_cube_array_shadow_through_nested_wrappers():
    code = textwrap.dedent("""
        TextureCubeArray<float> cubeShadowArray : register(t0);
        SamplerComparisonState compareSampler : register(s0);

        float leaf(TextureCubeArray<float> leafShadow, SamplerComparisonState leafSampler, float4 cubeLayer, float depth) {
            return leafShadow.SampleCmpLevelZero(leafSampler, cubeLayer, depth);
        }

        float wrapper(TextureCubeArray<float> wrappedShadow, SamplerComparisonState wrappedSampler, float4 cubeLayer, float depth) {
            return leaf(wrappedShadow, wrappedSampler, cubeLayer, depth);
        }

        float4 main(float4 cubeLayer : TEXCOORD0, float depth : TEXCOORD1) : SV_Target {
            float sampled = wrapper(cubeShadowArray, compareSampler, cubeLayer, depth);
            return float4(sampled);
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "textureCubeArrayShadow cubeShadowArray;" in crossgl
    assert (
        "float leaf(textureCubeArrayShadow leafShadow, comparison_sampler leafSampler"
        in crossgl
    )
    assert (
        "float wrapper(textureCubeArrayShadow wrappedShadow, comparison_sampler wrappedSampler"
        in crossgl
    )
    assert (
        "textureCompareLod(leafShadow, leafSampler, cubeLayer, depth, 0.0)" in crossgl
    )
    assert "leaf(wrappedShadow, wrappedSampler, cubeLayer, depth)" in crossgl
    assert "wrapper(cubeShadowArray, compareSampler, cubeLayer, depth)" in crossgl

    ast = parse_crossgl(crossgl)
    glsl = GLSLCodeGen().generate(ast)
    assert "layout(binding = 0) uniform samplerCubeArrayShadow cubeShadowArray;" in glsl
    assert (
        "float leaf(samplerCubeArrayShadow leafShadow, vec4 cubeLayer, float depth)"
        in glsl
    )
    assert "#extension GL_EXT_texture_shadow_lod : require" in glsl
    assert "textureLod(leafShadow, cubeLayer, depth, 0.0)" in glsl
    assert "leaf(wrappedShadow, cubeLayer, depth)" in glsl
    assert "wrapper(cubeShadowArray, cubeLayer, depth)" in glsl
    assert "unsupported GLSL texture compare" not in glsl

    hlsl = TranslatorHLSLCodeGen().generate(ast)
    assert "TextureCubeArray cubeShadowArray" in hlsl
    assert (
        "float leaf(TextureCubeArray leafShadow, SamplerComparisonState leafSampler"
        in hlsl
    )
    assert "leafShadow.SampleCmpLevelZero(leafSampler, cubeLayer, depth)" in hlsl
    assert "leaf(wrappedShadow, wrappedSampler, cubeLayer, depth)" in hlsl

    metal = MetalCodeGen().generate(ast)
    assert "depthcube_array<float> cubeShadowArray" in metal
    assert "float leaf(depthcube_array<float> leafShadow, sampler leafSampler" in metal
    assert (
        "leafShadow.sample_compare(leafSampler, cubeLayer.xyz, uint(rint(clamp(float(cubeLayer.w), 0.0, 2047.0))), depth, level(0.0))"
        in metal
    )
    assert "leaf(wrappedShadow, wrappedSampler, cubeLayer, depth)" in metal


def test_codegen_nested_cube_array_helper_mixed_use_stays_non_shadow():
    code = textwrap.dedent("""
        TextureCubeArray<float4> cubeTex : register(t0);
        SamplerState samp : register(s0);
        SamplerComparisonState compareSampler : register(s1);

        float4 regularLeaf(TextureCubeArray<float4> source, SamplerState localSampler, float4 cubeLayer) {
            return source.Sample(localSampler, cubeLayer);
        }

        float4 regularWrapper(TextureCubeArray<float4> source, SamplerState localSampler, float4 cubeLayer) {
            return regularLeaf(source, localSampler, cubeLayer);
        }

        float shadowLeaf(TextureCubeArray<float> source, SamplerComparisonState localSampler, float4 cubeLayer, float depth) {
            return source.SampleCmpLevelZero(localSampler, cubeLayer, depth);
        }

        float shadowWrapper(TextureCubeArray<float> source, SamplerComparisonState localSampler, float4 cubeLayer, float depth) {
            return shadowLeaf(source, localSampler, cubeLayer, depth);
        }

        float4 main(float4 cubeLayer : TEXCOORD0, float depth : TEXCOORD1) : SV_Target {
            return regularWrapper(cubeTex, samp, cubeLayer) + float4(shadowWrapper(cubeTex, compareSampler, cubeLayer, depth));
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "textureCubeArray cubeTex;" in crossgl
    assert "textureCubeArrayShadow cubeTex;" not in crossgl
    assert "vec4 regularLeaf(textureCubeArray source, sampler localSampler" in crossgl
    assert (
        "float shadowLeaf(textureCubeArrayShadow source, comparison_sampler localSampler"
        in crossgl
    )
    assert "regularWrapper(cubeTex, samp, cubeLayer)" in crossgl
    assert "shadowWrapper(cubeTex, compareSampler, cubeLayer, depth)" in crossgl


def test_codegen_math_intrinsics_mapping():
    output = generate_crossgl(MATH_INTRINSICS_HLSL)
    assert "dot" in output
    assert "normalize" in output
    # mul of two vectors is their inner product (DXC lowers it to Dot4).
    assert "vec4 m = dot(a, b);" in output
    assert "mix" in output
    assert "clamp(" in output


def test_codegen_frac_intrinsic_from_microsoft_docs_roundtrips():
    hlsl = textwrap.dedent("""
        float4 main(float4 uvPhase : TEXCOORD0) : SV_Target0 {
            float4 wrapped = frac(uvPhase);
            return wrapped;
        }
    """).strip()

    crossgl = generate_crossgl(hlsl)

    assert "vec4 wrapped = fract(uvPhase);" in crossgl
    assert "frac(" not in crossgl

    regenerated_hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))
    assert "float4 wrapped = frac(uvPhase);" in regenerated_hlsl
    assert "fract(" not in regenerated_hlsl


def test_codegen_rcp_intrinsic_from_microsoft_docs_imports_to_reciprocal_expression():
    # Source: Microsoft Learn rcp intrinsic docs.
    # URL: https://learn.microsoft.com/windows/win32/direct3dhlsl/rcp
    crossgl = generate_crossgl("""
        float4 main(float4 lightFalloff : TEXCOORD0) : SV_Target0 {
            float4 invFalloff = rcp(lightFalloff + 1.0);
            return invFalloff;
        }
    """)

    assert "vec4 invFalloff = (1.0 / (lightFalloff + 1.0));" in crossgl
    assert "rcp(" not in crossgl
    parse_crossgl(crossgl)


def test_codegen_fmod_and_atan2_intrinsics_from_microsoft_docs_import_to_crossgl_names():
    # Sources: Microsoft Learn HLSL intrinsic docs for fmod and atan2.
    # URLs:
    # https://learn.microsoft.com/windows/win32/direct3dhlsl/dx-graphics-hlsl-fmod
    # https://learn.microsoft.com/windows/win32/direct3dhlsl/dx-graphics-hlsl-atan2
    crossgl = generate_crossgl("""
        float4 main(float2 p : TEXCOORD0) : SV_Target0 {
            float wrapped = fmod(p.x, 1.0);
            float angle = atan2(p.y, p.x);
            return float4(wrapped, angle, 0.0, 1.0);
        }
    """)

    # HLSL fmod's result has the sign of x (truncated); CrossGL mod is floored.
    assert "float wrapped = fmod(p.x, 1.0);" in crossgl
    assert "float angle = atan(p.y, p.x);" in crossgl
    assert " mod(" not in crossgl
    assert "atan2(" not in crossgl
    parse_crossgl(crossgl)


def test_codegen_interpolation_intrinsics_roundtrip():
    crossgl = generate_crossgl(INTERPOLATION_INTRINSICS_HLSL)

    assert "interpolateAtSample(color, sampleIndex)" in crossgl
    assert "interpolateAtOffset(color, snappedOffset)" in crossgl
    assert "interpolateAtCentroid(color)" in crossgl
    assert "EvaluateAttribute" not in crossgl

    regenerated_hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))
    assert "EvaluateAttributeAtSample(color, sampleIndex)" in regenerated_hlsl
    assert "EvaluateAttributeSnapped(color, snappedOffset)" in regenerated_hlsl
    assert "EvaluateAttributeCentroid(color)" in regenerated_hlsl
    assert "interpolateAtSample(" not in regenerated_hlsl
    assert "interpolateAtOffset(" not in regenerated_hlsl
    assert "interpolateAtCentroid(" not in regenerated_hlsl


def test_codegen_get_dimensions_mapping():
    output = generate_crossgl(DIMENSIONS_HLSL)
    assert "w = uint(textureSize(tex, 0).x);" in output
    assert "h = uint(textureSize(tex, 0).y);" in output
    assert "texture_dimensions" not in output
    assert "buffer_dimensions" in output

    regenerated_hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(output))
    # StructuredBuffer::GetDimensions has only the (count, stride) overload, so the lone count is assigned.
    assert "len = cgl_buffer_count(buf);" in regenerated_hlsl
    assert "buf.GetDimensions(len);" not in regenerated_hlsl
    assert "texture_dimensions" not in regenerated_hlsl
    assert "buffer_dimensions" not in regenerated_hlsl


def test_codegen_get_dimensions_out_parameters_import_to_queries():
    code = textwrap.dedent("""
        Texture2D<float4> colorMap : register(t0);
        Texture2DArray<float4> layerMap : register(t1);
        Texture2DMS<float4> msMap : register(t2);
        RWTexture3D<float4> volume : register(u0);
        StructuredBuffer<float4> structs : register(t3);

        void main(uint lod : TEXCOORD0) {
            uint baseWidth;
            uint baseHeight;
            uint baseLevels;
            uint arrayWidth;
            uint arrayHeight;
            uint arrayElements;
            uint arrayLevels;
            uint msWidth;
            uint msHeight;
            uint msSamples;
            uint volumeWidth;
            uint volumeHeight;
            uint volumeDepth;
            uint structCount;
            uint stride;
            colorMap.GetDimensions(baseWidth, baseHeight, baseLevels);
            layerMap.GetDimensions(lod, arrayWidth, arrayHeight, arrayElements, arrayLevels);
            msMap.GetDimensions(msWidth, msHeight, msSamples);
            volume.GetDimensions(volumeWidth, volumeHeight, volumeDepth);
            structs.GetDimensions(structCount, stride);
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert ".GetDimensions(" not in crossgl
    assert "texture_dimensions(" not in crossgl
    assert "baseWidth = uint(textureSize(colorMap, 0).x);" in crossgl
    assert "baseHeight = uint(textureSize(colorMap, 0).y);" in crossgl
    assert "baseLevels = uint(textureQueryLevels(colorMap));" in crossgl
    assert "arrayWidth = uint(textureSize(layerMap, lod).x);" in crossgl
    assert "arrayHeight = uint(textureSize(layerMap, lod).y);" in crossgl
    assert "arrayElements = uint(textureSize(layerMap, lod).z);" in crossgl
    assert "arrayLevels = uint(textureQueryLevels(layerMap));" in crossgl
    assert "msWidth = uint(textureSize(msMap).x);" in crossgl
    assert "msHeight = uint(textureSize(msMap).y);" in crossgl
    assert "msSamples = uint(textureSamples(msMap));" in crossgl
    assert "volumeWidth = uint(imageSize(volume).x);" in crossgl
    assert "volumeHeight = uint(imageSize(volume).y);" in crossgl
    assert "volumeDepth = uint(imageSize(volume).z);" in crossgl
    assert "buffer_dimensions(structs, structCount, stride);" in crossgl

    regenerated_hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))
    assert "texture_dimensions(" not in regenerated_hlsl
    assert "buffer_dimensions(" not in regenerated_hlsl
    assert "structs.GetDimensions(structCount, stride);" in regenerated_hlsl
    assert "int textureQueryLevels(Texture2D tex)" in regenerated_hlsl
    assert "int3 textureSize(Texture2DArray tex, int lod)" in regenerated_hlsl
    assert "int2 textureSize(Texture2DMS<float4> tex)" in regenerated_hlsl
    assert "int3 imageSize(RWTexture3D<float4> image)" in regenerated_hlsl


def test_codegen_get_dimensions_edge_overloads_import_to_queries():
    code = textwrap.dedent("""
        Texture1D<float4> lineMap : register(t0);
        Texture1DArray<float4> lineArray : register(t1);
        TextureCube<float4> cubeMap : register(t2);
        TextureCubeArray<float4> cubeArray : register(t3);
        RWTexture1DArray<float4> imageArray : register(u0);
        Texture2DMSArray<float4> msArray : register(t4);
        RWTexture2DMSArray<float4> msImage : register(u1);

        void main(uint lod : TEXCOORD0) {
            uint lineWidth;
            uint lineLevels;
            uint arrayWidth;
            uint arrayElements;
            uint arrayLevels;
            uint cubeWidth;
            uint cubeHeight;
            uint cubeLevels;
            uint cubeArrayWidth;
            uint cubeArrayHeight;
            uint cubeArrayElements;
            uint cubeArrayLevels;
            uint imageWidth;
            uint imageElements;
            uint msWidth;
            uint msHeight;
            uint msElements;
            uint msSamples;
            uint msImageWidth;
            uint msImageHeight;
            uint msImageElements;
            uint msImageSamples;
            lineMap.GetDimensions(lineWidth, lineLevels);
            lineArray.GetDimensions(lod, arrayWidth, arrayElements, arrayLevels);
            cubeMap.GetDimensions(cubeWidth, cubeHeight, cubeLevels);
            cubeArray.GetDimensions(
                lod, cubeArrayWidth, cubeArrayHeight, cubeArrayElements,
                cubeArrayLevels
            );
            imageArray.GetDimensions(imageWidth, imageElements);
            msArray.GetDimensions(msWidth, msHeight, msElements, msSamples);
            msImage.GetDimensions(
                msImageWidth, msImageHeight, msImageElements, msImageSamples
            );
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert ".GetDimensions(" not in crossgl
    assert "texture_dimensions(" not in crossgl
    assert "lineWidth = uint(textureSize(lineMap, 0));" in crossgl
    assert "lineLevels = uint(textureQueryLevels(lineMap));" in crossgl
    assert "arrayWidth = uint(textureSize(lineArray, lod).x);" in crossgl
    assert "arrayElements = uint(textureSize(lineArray, lod).y);" in crossgl
    assert "arrayLevels = uint(textureQueryLevels(lineArray));" in crossgl
    assert "cubeWidth = uint(textureSize(cubeMap, 0).x);" in crossgl
    assert "cubeHeight = uint(textureSize(cubeMap, 0).y);" in crossgl
    assert "cubeLevels = uint(textureQueryLevels(cubeMap));" in crossgl
    assert "cubeArrayWidth = uint(textureSize(cubeArray, lod).x);" in crossgl
    assert "cubeArrayHeight = uint(textureSize(cubeArray, lod).y);" in crossgl
    assert "cubeArrayElements = uint(textureSize(cubeArray, lod).z);" in crossgl
    assert "cubeArrayLevels = uint(textureQueryLevels(cubeArray));" in crossgl
    assert "imageWidth = uint(imageSize(imageArray).x);" in crossgl
    assert "imageElements = uint(imageSize(imageArray).y);" in crossgl
    assert "msWidth = uint(textureSize(msArray).x);" in crossgl
    assert "msHeight = uint(textureSize(msArray).y);" in crossgl
    assert "msElements = uint(textureSize(msArray).z);" in crossgl
    assert "msSamples = uint(textureSamples(msArray));" in crossgl
    assert "msImageWidth = uint(imageSize(msImage).x);" in crossgl
    assert "msImageHeight = uint(imageSize(msImage).y);" in crossgl
    assert "msImageElements = uint(imageSize(msImage).z);" in crossgl
    assert "msImageSamples = uint(textureSamples(msImage));" in crossgl

    regenerated_hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))
    assert "int textureSize(Texture1D tex, int lod)" in regenerated_hlsl
    assert "int2 textureSize(Texture1DArray tex, int lod)" in regenerated_hlsl
    assert "int2 textureSize(TextureCube tex, int lod)" in regenerated_hlsl
    assert "int3 textureSize(TextureCubeArray tex, int lod)" in regenerated_hlsl
    assert "int2 imageSize(RWTexture1DArray<float4> image)" in regenerated_hlsl
    assert "int3 textureSize(Texture2DMSArray<float4> tex)" in regenerated_hlsl
    assert "int3 imageSize(Texture2DMSArray<float4> image)" in regenerated_hlsl
    assert (
        regenerated_hlsl.count("int textureSamples(Texture2DMSArray<float4> tex)") == 1
    )


def test_codegen_get_dimensions_uint_vector_component_outputs_keep_casts():
    code = textwrap.dedent("""
        Texture2D<float4> colorMap : register(t0);
        Texture2DArray<float4> layerMap : register(t1);
        Texture2DMS<float4> msMap : register(t2);
        RWTexture2D<uint> counters : register(u0);

        struct DimensionBundle {
            uint4 color;
            uint4 layers;
            uint4 ms;
            uint2 image;
        };

        void main(uint lod : TEXCOORD0) {
            uint4 colorDims;
            uint4 layerDims;
            uint4 msDims;
            uint2 imageDims;
            DimensionBundle nestedDims;
            colorMap.GetDimensions(colorDims.x, colorDims.y, colorDims.z);
            layerMap.GetDimensions(
                lod, layerDims.x, layerDims.y, layerDims.z, layerDims.w
            );
            msMap.GetDimensions(msDims.x, msDims.y, msDims.z);
            counters.GetDimensions(imageDims.x, imageDims.y);
            colorMap.GetDimensions(
                nestedDims.color.x, nestedDims.color.y, nestedDims.color.z
            );
            layerMap.GetDimensions(
                lod,
                nestedDims.layers.x,
                nestedDims.layers.y,
                nestedDims.layers.z,
                nestedDims.layers.w
            );
            msMap.GetDimensions(
                nestedDims.ms.x, nestedDims.ms.y, nestedDims.ms.z
            );
            counters.GetDimensions(nestedDims.image.x, nestedDims.image.y);
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "colorDims.x = uint(textureSize(colorMap, 0).x);" in crossgl
    assert "colorDims.y = uint(textureSize(colorMap, 0).y);" in crossgl
    assert "colorDims.z = uint(textureQueryLevels(colorMap));" in crossgl
    assert "layerDims.x = uint(textureSize(layerMap, lod).x);" in crossgl
    assert "layerDims.y = uint(textureSize(layerMap, lod).y);" in crossgl
    assert "layerDims.z = uint(textureSize(layerMap, lod).z);" in crossgl
    assert "layerDims.w = uint(textureQueryLevels(layerMap));" in crossgl
    assert "msDims.x = uint(textureSize(msMap).x);" in crossgl
    assert "msDims.y = uint(textureSize(msMap).y);" in crossgl
    assert "msDims.z = uint(textureSamples(msMap));" in crossgl
    assert "imageDims.x = uint(imageSize(counters).x);" in crossgl
    assert "imageDims.y = uint(imageSize(counters).y);" in crossgl
    assert "nestedDims.color.x = uint(textureSize(colorMap, 0).x);" in crossgl
    assert "nestedDims.color.y = uint(textureSize(colorMap, 0).y);" in crossgl
    assert "nestedDims.color.z = uint(textureQueryLevels(colorMap));" in crossgl
    assert "nestedDims.layers.x = uint(textureSize(layerMap, lod).x);" in crossgl
    assert "nestedDims.layers.y = uint(textureSize(layerMap, lod).y);" in crossgl
    assert "nestedDims.layers.z = uint(textureSize(layerMap, lod).z);" in crossgl
    assert "nestedDims.layers.w = uint(textureQueryLevels(layerMap));" in crossgl
    assert "nestedDims.ms.x = uint(textureSize(msMap).x);" in crossgl
    assert "nestedDims.ms.y = uint(textureSize(msMap).y);" in crossgl
    assert "nestedDims.ms.z = uint(textureSamples(msMap));" in crossgl
    assert "nestedDims.image.x = uint(imageSize(counters).x);" in crossgl
    assert "nestedDims.image.y = uint(imageSize(counters).y);" in crossgl


def test_codegen_get_dimensions_unsupported_overload_imports_diagnostic():
    code = textwrap.dedent("""
        Texture2D<float4> colorMap : register(t0);

        void main() {
            uint width;
            uint height;
            uint levels;
            uint extra;
            uint overflow;
            colorMap.GetDimensions(width, height, levels, extra, overflow);
        }
    """).strip()

    crossgl, message = hlsl_import_partial_output(generate_crossgl, code)

    assert ".GetDimensions(" not in crossgl
    assert "DirectX GetDimensions overload for Texture2D with" in message


def test_codegen_texture_lod_query_member_imports_to_texture_query_lod():
    code = textwrap.dedent("""
        Texture2D<float4> colorMap : register(t0);
        SamplerState linearSampler : register(s0);

        float4 main(float2 uv : TEXCOORD0) : SV_Target0 {
            float clamped = colorMap.CalculateLevelOfDetail(linearSampler, uv);
            float unclamped = colorMap.CalculateLevelOfDetailUnclamped(
                linearSampler, uv
            );
            return float4(clamped, unclamped, 0.0, 1.0);
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert ".CalculateLevelOfDetail(" not in crossgl
    assert ".CalculateLevelOfDetailUnclamped(" not in crossgl
    assert "clamped = textureQueryLod(colorMap, linearSampler, uv).x;" in crossgl
    assert "unclamped = textureQueryLod(colorMap, linearSampler, uv).y;" in crossgl

    regenerated_hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))
    assert (
        "float clamped = float2(colorMap.CalculateLevelOfDetail("
        "linearSampler, uv), colorMap.CalculateLevelOfDetailUnclamped(linearSampler, uv)).x;"
        in regenerated_hlsl
    )
    assert (
        "float unclamped = float2(colorMap.CalculateLevelOfDetail("
        "linearSampler, uv), colorMap.CalculateLevelOfDetailUnclamped(linearSampler, uv)).y;"
        in regenerated_hlsl
    )
    assert "textureQueryLod(" not in regenerated_hlsl


def test_codegen_texture_lod_query_invalid_imports_diagnostic():
    code = textwrap.dedent("""
        Texture2D<float4> colorMap : register(t0);
        Texture2DMS<float4> msMap : register(t1);
        SamplerState linearSampler : register(s0);

        float4 main(float2 uv : TEXCOORD0) : SV_Target0 {
            float missingCoord = colorMap.CalculateLevelOfDetail(linearSampler);
            float msLod = msMap.CalculateLevelOfDetail(linearSampler, uv);
            return float4(missingCoord + msLod);
        }
    """).strip()

    crossgl, message = hlsl_import_partial_output(generate_crossgl, code)

    assert ".CalculateLevelOfDetail(" not in crossgl
    assert (
        "DirectX texture LOD query for Texture2D: expected sampler and coordinate arguments"
        in message
    )
    assert (
        "DirectX texture LOD query for Texture2DMS: CalculateLevelOfDetail is unavailable for multisample textures"
        in message
    )
    assert "textureQueryLod(msMap" not in crossgl


def test_codegen_texture_sample_position_member_imports_to_helper():
    code = textwrap.dedent("""
        Texture2DMS<float4> msMap : register(t0);
        Texture2DMSArray<float4> msArray : register(t1);

        float4 main(uint sampleIndex : SV_SampleIndex) : SV_Target0 {
            float2 pos = msMap.GetSamplePosition(sampleIndex);
            float2 arrayPos = msArray.GetSamplePosition(sampleIndex);
            return float4(pos + arrayPos, 0.0, 1.0);
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert ".GetSamplePosition(" not in crossgl
    assert "pos = textureSamplePosition(msMap, sampleIndex);" in crossgl
    assert "arrayPos = textureSamplePosition(msArray, sampleIndex);" in crossgl

    regenerated_hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))
    assert "float2 pos = msMap.GetSamplePosition(sampleIndex);" in regenerated_hlsl
    assert (
        "float2 arrayPos = msArray.GetSamplePosition(sampleIndex);" in regenerated_hlsl
    )
    assert "textureSamplePosition(" not in regenerated_hlsl


def test_codegen_texture_sample_position_rejects_non_integer_sample_index_roundtrip():
    code = textwrap.dedent("""
        Texture2DMS<float4> msMap : register(t0);

        float4 main(float sampleIndex : TEXCOORD0) : SV_Target0 {
            float2 pos = msMap.GetSamplePosition(sampleIndex);
            return float4(pos, 0.0, 1.0);
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "textureSamplePosition(msMap, sampleIndex)" in crossgl
    with pytest.raises(
        ValueError,
        match=(
            "DirectX texture sample-position query operation "
            "'textureSamplePosition' requires a scalar integer sample index "
            "argument: sampleIndex has type float"
        ),
    ):
        TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))


def test_codegen_struct_member_resource_methods_roundtrip_to_hlsl_members():
    code = textwrap.dedent("""
        struct ResourceBundle {
            Texture2D<float4> color;
            Texture2DMS<float4> ms;
            RWTexture2D<float4> image;
        };

        SamplerState linearSampler : register(s0);
        ResourceBundle resources;

        float4 main(float2 uv : TEXCOORD0, int2 pixel : TEXCOORD1, uint sampleIndex : SV_SampleIndex) : SV_Target0 {
            uint width;
            uint height;
            uint levels;
            resources.color.GetDimensions(width, height, levels);
            float lod = resources.color.CalculateLevelOfDetail(linearSampler, uv);
            float2 pos = resources.ms.GetSamplePosition(sampleIndex);
            float4 loaded = resources.image.Load(pixel);
            return resources.color.Sample(linearSampler, uv) + loaded + float4(lod + pos.x + width + height + levels);
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert ".GetDimensions(" not in crossgl
    assert ".CalculateLevelOfDetail(" not in crossgl
    assert ".GetSamplePosition(" not in crossgl
    assert ".Load(" not in crossgl
    assert "width = uint(textureSize(resources.color, 0).x);" in crossgl
    assert "height = uint(textureSize(resources.color, 0).y);" in crossgl
    assert "levels = uint(textureQueryLevels(resources.color));" in crossgl
    assert "lod = textureQueryLod(resources.color, linearSampler, uv).x;" in crossgl
    assert "pos = textureSamplePosition(resources.ms, sampleIndex);" in crossgl
    assert "loaded = imageLoad(resources.image, pixel);" in crossgl
    assert "texture(resources.color, linearSampler, uv)" in crossgl

    regenerated_hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))
    assert "int2 textureSize(Texture2D tex, int lod)" in regenerated_hlsl
    assert "int textureQueryLevels(Texture2D tex)" in regenerated_hlsl
    assert "width = uint(textureSize(resources.color, 0).x);" in regenerated_hlsl
    assert "height = uint(textureSize(resources.color, 0).y);" in regenerated_hlsl
    assert "levels = uint(textureQueryLevels(resources.color));" in regenerated_hlsl
    assert (
        "float lod = float2(resources.color.CalculateLevelOfDetail("
        "linearSampler, uv), resources.color.CalculateLevelOfDetailUnclamped(linearSampler, uv)).x;"
        in regenerated_hlsl
    )
    assert (
        "float2 pos = resources.ms.GetSamplePosition(sampleIndex);" in regenerated_hlsl
    )
    assert "float4 loaded = resources.image[pixel];" in regenerated_hlsl
    assert "resources.color.Sample(linearSampler, uv)" in regenerated_hlsl
    assert "textureSamplePosition(" not in regenerated_hlsl
    assert "unsupported DirectX texture sample-position query" not in regenerated_hlsl


def test_codegen_indexed_struct_member_resource_methods_roundtrip_to_hlsl_members():
    code = textwrap.dedent("""
        struct ResourceBundle {
            Texture2D<float4> color;
            Texture2DMS<float4> ms;
            RWTexture2D<float4> image;
        };

        SamplerState linearSampler : register(s0);
        ResourceBundle resources[2];

        float4 main(float2 uv : TEXCOORD0, int2 pixel : TEXCOORD1, uint layer : TEXCOORD2, uint sampleIndex : SV_SampleIndex) : SV_Target0 {
            uint width;
            uint height;
            uint levels;
            resources[layer].color.GetDimensions(width, height, levels);
            float lod = resources[layer].color.CalculateLevelOfDetail(linearSampler, uv);
            float2 pos = resources[layer].ms.GetSamplePosition(sampleIndex);
            float4 loaded = resources[layer].image.Load(pixel);
            return resources[layer].color.Sample(linearSampler, uv) + loaded + float4(lod + pos.x + width + height + levels);
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert ".GetDimensions(" not in crossgl
    assert ".CalculateLevelOfDetail(" not in crossgl
    assert ".GetSamplePosition(" not in crossgl
    assert ".Load(" not in crossgl
    assert "width = uint(textureSize(resources[layer].color, 0).x);" in crossgl
    assert "height = uint(textureSize(resources[layer].color, 0).y);" in crossgl
    assert "levels = uint(textureQueryLevels(resources[layer].color));" in crossgl
    assert (
        "lod = textureQueryLod(resources[layer].color, linearSampler, uv).x;" in crossgl
    )
    assert "pos = textureSamplePosition(resources[layer].ms, sampleIndex);" in crossgl
    assert "loaded = imageLoad(resources[layer].image, pixel);" in crossgl
    assert "texture(resources[layer].color, linearSampler, uv)" in crossgl

    regenerated_hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))
    assert "ResourceBundle resources[2];" in regenerated_hlsl
    assert "int2 textureSize(Texture2D tex, int lod)" in regenerated_hlsl
    assert "int textureQueryLevels(Texture2D tex)" in regenerated_hlsl
    assert "width = uint(textureSize(resources[layer].color, 0).x);" in regenerated_hlsl
    assert (
        "height = uint(textureSize(resources[layer].color, 0).y);" in regenerated_hlsl
    )
    assert (
        "levels = uint(textureQueryLevels(resources[layer].color));" in regenerated_hlsl
    )
    assert (
        "float lod = float2(resources[layer].color.CalculateLevelOfDetail("
        "linearSampler, uv), resources[layer].color.CalculateLevelOfDetailUnclamped(linearSampler, uv)).x;"
        in regenerated_hlsl
    )
    assert (
        "float2 pos = resources[layer].ms.GetSamplePosition(sampleIndex);"
        in regenerated_hlsl
    )
    assert "float4 loaded = resources[layer].image[pixel];" in regenerated_hlsl
    assert "resources[layer].color.Sample(linearSampler, uv)" in regenerated_hlsl
    assert "textureSamplePosition(" not in regenerated_hlsl
    assert "unsupported DirectX texture sample-position query" not in regenerated_hlsl


def test_codegen_texture_sample_position_invalid_imports_diagnostic():
    code = textwrap.dedent("""
        Texture2D<float4> colorMap : register(t0);
        Texture2DMS<float4> msMap : register(t1);
        RWTexture2DMS<float4> msImage : register(u0);

        float4 main(uint sampleIndex : SV_SampleIndex) : SV_Target0 {
            float2 missingIndex = msMap.GetSamplePosition();
            float2 nonMultisample = colorMap.GetSamplePosition(sampleIndex);
            float2 storageImage = msImage.GetSamplePosition(sampleIndex);
            return float4(missingIndex + nonMultisample + storageImage, 0.0, 1.0);
        }
    """).strip()

    crossgl, message = hlsl_import_partial_output(generate_crossgl, code)

    assert ".GetSamplePosition(" not in crossgl
    assert (
        "DirectX texture sample-position query for Texture2DMS: expected sample-index argument"
        in message
    )
    assert (
        "DirectX texture sample-position query for Texture2D: GetSamplePosition is only available on multisample textures"
        in message
    )
    assert "textureSamplePosition(colorMap" not in crossgl
    # RWTexture2DMS (Shader Model 6.7) has sample positions too; CrossGL's textureSamplePosition takes its image.
    assert "RWTexture2DMS" not in message
    assert "textureSamplePosition(msImage, sampleIndex)" in crossgl


def test_codegen_preserves_parentheses():
    output = generate_crossgl(PAREN_HLSL)
    assert "clamp((a - b) / c, 0.0, 1.0)" in output


def test_codegen_subscripts_computed_values_as_a_whole():
    output = generate_crossgl(textwrap.dedent("""
        RWStructuredBuffer<float> results : register(u0);
        [numthreads(1, 1, 1)]
        void CSMain(uint3 id : SV_DispatchThreadID)
        {
            float4 p = float4(id, 1);
            int2 n = int2(id.xy);
            results[0] = (p * 2.0 + 1.0)[1] + (-p)[2] + (n.x > 0 ? p : p.wzyx)[3];
        }
        """).strip())

    assert "((p * 2.0) + 1.0)[1]" in output
    assert "(-p)[2]" in output
    assert "(n.x > 0 ? p : p.wzyx)[3]" in output
    glsl = GLSLCodeGen().generate(parse_crossgl(output))
    assert "((((p * 2.0) + 1.0)[1] + (-p)[2]) + ((n.x > 0) ? p : p.wzyx)[3])" in glsl


def test_codegen_multiview_and_viewport_semantics():
    code = textwrap.dedent("""
        struct GSInput {
            float4 pos : SV_Position;
        };
        struct GSOutput {
            float4 pos : SV_Position;
            uint view : SV_ViewID;
            uint layer : SV_RenderTargetArrayIndex;
            uint viewport : SV_ViewportArrayIndex;
        };
        [maxvertexcount(1)]
        void GSMain(point GSInput input[1], inout PointStream<GSOutput> stream) {
            GSOutput o;
            o.pos = input[0].pos;
            o.view = 1;
            o.layer = 2;
            o.viewport = 3;
            stream.Append(o);
        }
    """).strip()

    output = generate_crossgl(code)
    for expected in ["gl_ViewIndex", "gl_Layer", "gl_ViewportIndex"]:
        assert expected in output


def test_codegen_case_insensitive_raster_system_semantics_reparse():
    code = textwrap.dedent("""
        struct VSOutput {
            float4 position : sv_position;
            uint view : sv_viewid;
            uint layer : sv_rendertargetarrayindex;
            uint viewport : SV_VIEWPORTARRAYINDEX;
            float clip : sv_clipdistance3;
            float cull : SV_CULLDISTANCE2;
        };

        VSOutput VSMain(float4 position : POSITION) {
            VSOutput output;
            output.position = position;
            output.view = 0;
            output.layer = 1;
            output.viewport = 2;
            output.clip = 1.0;
            output.cull = 0.0;
            return output;
        }
    """).strip()

    output = generate_crossgl(code)

    for expected in [
        "vec4 position @ gl_Position;",
        "uint view @ gl_ViewIndex;",
        "uint layer @ gl_Layer;",
        "uint viewport @ gl_ViewportIndex;",
        "float clip @ gl_ClipDistance3;",
        "float cull @ gl_CullDistance2;",
    ]:
        assert expected in output
    for raw_semantic in [
        "@ sv_position",
        "@ sv_viewid",
        "@ sv_rendertargetarrayindex",
        "@ SV_VIEWPORTARRAYINDEX",
        "@ sv_clipdistance3",
        "@ SV_CULLDISTANCE2",
    ]:
        assert raw_semantic not in output
    parse_crossgl(output)


def test_codegen_interlocked_compare_exchange_mapping():
    code = textwrap.dedent("""
        RWTexture2D<uint> tex : register(u0);
        RWBuffer<uint> buf : register(u1);

        [numthreads(1, 1, 1)]
        void CSMain(uint3 dtid : SV_DispatchThreadID) {
            uint original;
            InterlockedCompareExchange(tex[dtid.xy], 1u, 0u, original);
            InterlockedCompareExchange(buf[dtid.x], 2u, 1u, original);
        }
    """).strip()

    output = generate_crossgl(code)
    assert "original = imageAtomicCompSwap(tex, dtid.xy, 1u, 0u);" in output
    assert "uimageBuffer buf;" in output
    assert "original = imageAtomicCompSwap(buf, dtid.x, 2u, 1u);" in output

    regenerated_hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(output))
    assert "RWBuffer<uint> buf : register(u1);" in regenerated_hlsl
    assert (
        "original = __crossgl_imageAtomicCompSwap_RWBuffer_uint(buf, dtid.x, 2u, 1u);"
        in regenerated_hlsl
    )
    assert (
        "InterlockedCompareExchange(buffer[coord], value0, value1, original);"
        in regenerated_hlsl
    )
    assert "atomicCompareExchange(buf" not in regenerated_hlsl


def test_codegen_byte_address_interlocked_compare_store_roundtrip():
    code = textwrap.dedent("""
        RWByteAddressBuffer rawBytes : register(u4);

        [numthreads(1, 1, 1)]
        void CSMain(uint3 dtid : SV_DispatchThreadID) {
            uint offset = dtid.x * 4u;
            uint compare = 3u;
            rawBytes.InterlockedCompareStore(offset, compare, 7u);
        }
    """).strip()

    crossgl = generate_crossgl(code)

    assert "RWByteAddressBuffer rawBytes;" in crossgl
    assert "@ register(u4)" in crossgl
    # CrossGL spells it as the byte-address compare-exchange whose previous value is unused.
    assert "atomicCompareExchange(rawBytes, offset, compare, 7u);" in crossgl
    assert "InterlockedCompareStore" not in crossgl

    regenerated_hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))
    assert "RWByteAddressBuffer rawBytes : register(u4);" in regenerated_hlsl
    assert "rawBytes.InterlockedCompareStore(offset, compare, 7u);" in regenerated_hlsl
    assert "InterlockedCompareExchange(rawBytes" not in regenerated_hlsl


def test_codegen_interlocked_typed_buffer_resource_array_roundtrip():
    code = textwrap.dedent("""
        RWBuffer<uint> counterBuffers[2] : register(u4);
        RWStructuredBuffer<int> signedValues : register(u6);

        [numthreads(1, 1, 1)]
        void CSMain(uint3 dtid : SV_DispatchThreadID) {
            uint original;
            InterlockedAdd(counterBuffers[1][dtid.x], 1u, original);
            int oldSigned;
            InterlockedMax(signedValues[dtid.x], -1, oldSigned);
        }
    """).strip()

    output = generate_crossgl(code)

    assert "uimageBuffer counterBuffers[2];" in output
    assert "RWStructuredBuffer<int> signedValues;" in output
    assert "original = imageAtomicAdd(counterBuffers[1], dtid.x, 1u);" in output
    assert "oldSigned = atomicMax(signedValues[dtid.x], -1);" in output

    regenerated_hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(output))
    assert "RWBuffer<uint> counterBuffers[2] : register(u4);" in regenerated_hlsl
    assert "RWStructuredBuffer<int> signedValues : register(u6);" in regenerated_hlsl
    assert (
        "original = __crossgl_imageAtomicAdd_RWBuffer_uint(counterBuffers[1], dtid.x, 1u);"
        in regenerated_hlsl
    )
    assert "InterlockedAdd(buffer[coord], value0, original);" in regenerated_hlsl
    assert "InterlockedMax(signedValues[dtid.x], -1, oldSigned);" in regenerated_hlsl
    assert "atomicAdd(counterBuffers" not in regenerated_hlsl
    assert "atomicMax(signedValues" not in regenerated_hlsl


def test_codegen_template_specialized_struct_declarations_reparse_crossgl():
    # Source: microsoft/DirectXShaderCompiler@517dd5eb5d8cbb46c15fc1230acac1d2f4779092
    # tools/clang/test/SemaHLSL/template-implicit-this-sfinae.hlsl
    code = textwrap.dedent("""
        template <typename T>
        struct TemplateValue {
            T value;
        };

        template <> struct TemplateValue<float> {
            float value;
        };

        TemplateValue<float> selected;

        float main() : SV_Target0 {
            return selected.value;
        }
    """).strip()

    output = generate_crossgl(code)

    # The explicit specialization is the concrete structure that ``TemplateValue<float>`` names.
    assert "generic<T> struct TemplateValue {" in output
    assert "struct TemplateValue_float_specialization {" in output
    assert "TemplateValue_float_specialization selected;" in output
    assert "TemplateValue<float>" not in output
    parse_crossgl(output)


def test_codegen_elaborated_template_struct_variable_from_dxc_reparse():
    # Source: microsoft/DirectXShaderCompiler@d6e0ca4a0c25b13ed676c8ba16839c3eb9fcc652
    # tools/clang/test/HLSLFileCheck/hlsl/template/templateStruct.hlsl
    code = textwrap.dedent("""
        template<typename T>
        struct TS {
          T t;
        };

        struct TS<float4> ts;

        float4 main() : SV_Target {
          return ts.t;
        }
    """).strip()

    output = generate_crossgl(code)

    assert "generic<T> struct TS {" in output
    assert "TS<vec4> ts;" in output
    assert "TS<float4>" not in output
    assert "return ts.t;" in output
    parse_crossgl(output)


def test_codegen_dependent_typename_scoped_template_traits_are_evaluated():
    # Source: microsoft/DirectXShaderCompiler@8ed708842c1ccb24bd914eff03125c837a01be71
    # tools/clang/test/SemaHLSL/template-implicit-this-sfinae.hlsl
    code = textwrap.dedent("""
        namespace hlsl {
        template <bool B, typename T> struct enable_if {};
        template <typename T> struct enable_if<true, T> {
            using type = T;
        };
        template <typename T> struct is_arithmetic {
            static const bool value = false;
        };
        template <> struct is_arithmetic<float> {
            static const bool value = true;
        };
        }

        template <typename T>
        struct Wrapper {
            static const bool IsArithmetic = hlsl::is_arithmetic<T>::value;

            template <typename U = T>
            typename hlsl::enable_if<IsArithmetic, U>::type Get() {
                return val;
            }

            T val;
        };

        [numthreads(1, 1, 1)]
        void main() {
            Wrapper<float> wf;
            wf.val = 1.0f;
            float f = wf.Get();
        }
    """).strip()

    # ``enable_if`` and ``is_arithmetic`` are type traits computed through partial and explicit specializations, so
    # the member function template returns ``float``.
    output = generate_crossgl(code)

    assert "float Wrapper_float_Get_float(in Wrapper_float __this)" in output
    assert "float f = Wrapper_float_Get_float(wf);" in output


def test_codegen_upstream_declarations_defaults_and_for_update_sequences():
    code = textwrap.dedent("""
        cbuffer CSConstants : register(b0) {
            uint ViewportWidth, ViewportHeight;
        };

        float4 ToRGBM(float3 rgb, float PeakValue = 255.0 / 16.0) {
            return float4(rgb, PeakValue);
        }

        float main(uint count) : SV_Target0 {
            uint tileLightLoadOffset = 0;
            float sum = 0.0;
            [unroll]
            for (uint n = 0; n < count; n++, tileLightLoadOffset += 4) {
                sum += n;
            }
            return sum;
        }
    """).strip()

    output = generate_crossgl(code)

    assert "uint ViewportWidth;" in output
    assert "uint ViewportHeight;" in output
    assert "vec4 ToRGBM(vec3 rgb, float PeakValue)" in output
    assert "255.0 / 16.0" not in output
    assert "for (uint n = 0; n < count; n++, tileLightLoadOffset += 4)" in output


def test_codegen_unnamed_hlsl_parameters_get_synthetic_crossgl_names():
    code = textwrap.dedent("""
        float4 Rand4(inout uint4 ctx, uint) {
            return float4(ctx);
        }
    """).strip()

    output = generate_crossgl(code)

    assert "uint _param1" in output
    parse_crossgl(output)


def test_codegen_linalg_post_type_attributes_from_dxc_reparse():
    # Source: microsoft/DirectXShaderCompiler@517dd5eb5d8cbb46c15fc1230acac1d2f4779092
    # tools/clang/test/CodeGenDXIL/hlsl/linalg/attr-matrix-type.hlsl
    code = textwrap.dedent("""
        typedef __builtin_LinAlgMatrix [[__LinAlgMatrix_Attributes(ComponentType::F32, 10, 20, MatrixUse::A, MatrixScope::Thread)]] Mat10by20;

        void f2(__builtin_LinAlgMatrix [[__LinAlgMatrix_Attributes(ComponentType::I32, 4, 5, MatrixUse::B, MatrixScope::ThreadGroup)]] mat2) {
            __builtin_LinAlgMatrix [[__LinAlgMatrix_Attributes(ComponentType::I16, 2, 3, MatrixUse::Accumulator, MatrixScope::ThreadGroup)]] mat1;
        }

        Mat10by20 f3() {
            Mat10by20 mat3;
            return mat3;
        }
        """).strip()

    output = generate_crossgl(code)

    assert "typedef __builtin_LinAlgMatrix Mat10by20;" in output
    assert "void f2(__builtin_LinAlgMatrix mat2_)" in output
    assert "__builtin_LinAlgMatrix mat1;" in output
    assert "Mat10by20 f3()" in output
    parse_crossgl(output)


def test_codegen_linalg_using_alias_post_type_attributes_from_dxc_reparse():
    # Source: microsoft/DirectXShaderCompiler
    # tools/clang/test/CodeGenDXIL/hlsl/linalg/matrix-target-type-in-struct.hlsl
    code = textwrap.dedent("""
        using MyHandleT = __builtin_LinAlgMatrix [[__LinAlgMatrix_Attributes(9, 4, 4, 0, 1)]];

        class MyMatrix {
          MyHandleT handle;

          static MyMatrix Splat(float Val) {
            MyMatrix Result;
            __builtin_LinAlg_FillMatrix(Result.handle, Val);
            return Result;
          }
        };

        [numthreads(4, 4, 4)]
        void main() {
          MyMatrix MatA = MyMatrix::Splat(1.0f);
        }
        """).strip()

    output = generate_crossgl(code)

    assert "typedef __builtin_LinAlgMatrix MyHandleT;" in output
    assert "@ numthreads(4, 4, 4)" in output
    # The class imports as a struct whose static method becomes a function.
    assert "struct MyMatrix {" in output
    assert "MyMatrix MyMatrix_Splat(float Val) {" in output
    assert "MyMatrix MatA = MyMatrix_Splat(1.0);" in output
    parse_crossgl(output)


def test_codegen_cbuffer_member_initializers_from_dxc_issue_reparse():
    # Source: microsoft/DirectXShaderCompiler#2380 documents default values on
    # cbuffer members such as array initializers.
    code = textwrap.dedent("""
        cbuffer XX
        {
            float x = 1.0;
            float2 param[2] = {float2(0, 1), float2(2, 3)};
        };

        float4 main() : SV_Target
        {
            return float4(param[0], x, 1.0);
        }
        """).strip()

    output = generate_crossgl(code)

    assert "float x = 1.0;" in output
    assert "vec2 param[2] = {vec2(0, 1), vec2(2, 3)};" in output
    parse_crossgl(output)


def test_codegen_fixed_array_partial_initializers_expand_declared_extent(tmp_path):
    crossgl = textwrap.dedent("""
        shader FixedArrayPartialInitializers {
            float supplied(float value) {
                return value;
            }

            void accept(float values[4]) {}

            float[4] makeValues() {
                return {1.0, 2.0};
            }

            compute {
                void main() {
                    const int BASE = 2;
                    const int WIDTH = BASE * 2;
                    float zeroed[WIDTH] = {0};
                    float partial[WIDTH] = {
                        supplied(1.0),
                        supplied(2.0)
                    };
                    float assigned[WIDTH];
                    assigned = {supplied(3.0), supplied(4.0)};
                    accept({supplied(5.0), supplied(6.0)});
                    float returned = makeValues()[3];
                }
            }
        }
    """).strip()

    hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))

    assert "float zeroed[WIDTH] = {float(0), float(0), float(0), float(0)};" in hlsl
    assert (
        "float partial[WIDTH] = {supplied(1.0), supplied(2.0), "
        "float(0), float(0)};" in hlsl
    )
    assert hlsl.count("supplied(1.0)") == 1
    assert hlsl.count("supplied(2.0)") == 1
    assert "assigned[0] = supplied(3.0);" in hlsl
    assert "assigned[1] = supplied(4.0);" in hlsl
    assert "assigned[2] = float(0);" in hlsl
    assert "assigned[3] = float(0);" in hlsl
    assert hlsl.count("supplied(3.0)") == 1
    assert hlsl.count("supplied(4.0)") == 1
    assert (
        "float __crossgl_array_arg_0[4] = {supplied(5.0), supplied(6.0), "
        "float(0), float(0)};" in hlsl
    )
    assert "accept(__crossgl_array_arg_0);" in hlsl
    assert hlsl.count("supplied(5.0)") == 1
    assert hlsl.count("supplied(6.0)") == 1
    assert "return float4(1.0, 2.0, float(0), float(0));" in hlsl
    assert "= {0};" not in hlsl
    assert_directx_compute_validates_if_available(hlsl, tmp_path)


def test_codegen_fixed_array_partial_initializers_recurse_through_aggregates(
    tmp_path,
):
    crossgl = textwrap.dedent("""
        shader RecursiveFixedArrayInitializers {
            struct Pair {
                float x;
                float y;
            };

            compute {
                void main() {
                    float nested[2][3] = {{1.0}, {2.0, 3.0}};
                    vec2 vectors[3] = {{1.0}, {2.0, 3.0}};
                    mat2 matrices[2] = {{{1.0}, {2.0, 3.0}}};
                    Pair pairs[2] = {{1.0}};
                    Pair zeroPairs[2] = {0};
                    float assignedNested[2][3];
                    assignedNested = {{1.0}, {2.0, 3.0}};
                    vec2 assignedVectors[2];
                    assignedVectors = {{1.0}};
                    Pair assignedPairs[2];
                    assignedPairs = {{1.0}};
                }
            }
        }
    """).strip()

    hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))

    assert (
        "float nested[2][3] = {{1.0, float(0), float(0)}, "
        "{2.0, 3.0, float(0)}};" in hlsl
    )
    assert (
        "float2 vectors[3] = {float2(1.0, float(0)), "
        "float2(2.0, 3.0), (float2)0};" in hlsl
    )
    assert (
        # Nested matrix initializers are columns; HLSL constructors fill rows.
        "float2x2 matrices[2] = {float2x2(1.0, 2.0, float(0), 3.0), "
        "(float2x2)0};" in hlsl
    )
    assert "Pair pairs[2] = {{1.0, float(0)}, (Pair)0};" in hlsl
    assert "Pair zeroPairs[2] = {(Pair)0, (Pair)0};" in hlsl
    assert "assignedNested[0][0] = 1.0;" in hlsl
    assert "assignedNested[0][2] = float(0);" in hlsl
    assert "assignedNested[1][1] = 3.0;" in hlsl
    assert "assignedVectors[0] = float2(1.0, float(0));" in hlsl
    assert "assignedVectors[1] = (float2)0;" in hlsl
    assert "assignedPairs[0].x = 1.0;" in hlsl
    assert "assignedPairs[0].y = float(0);" in hlsl
    assert "assignedPairs[1].x = float(0);" in hlsl
    assert "assignedPairs[1].y = float(0);" in hlsl
    assert_directx_compute_validates_if_available(hlsl, tmp_path)


def test_codegen_global_fixed_array_partial_initializer_uses_declared_type():
    crossgl = textwrap.dedent("""
        shader GlobalFixedArrayInitializer {
            const float weights[4] = {1.0, 2.0};

            compute {
                void main() {}
            }
        }
    """).strip()

    hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))

    assert "static const float weights[4] = {1.0, 2.0, float(0), float(0)};" in hlsl


def test_codegen_fixed_array_partial_initializer_preserves_lifted_atomics():
    crossgl = textwrap.dedent("""
        shader PartialAtomicFixedArrayInitializer {
            RWBuffer<uint> counters @register(u0);

            compute {
                void main(uvec3 tid @gl_GlobalInvocationID) {
                    uint values[4] = {
                        atomicAdd(counters[tid.x], 1u),
                        atomicCompareExchange(counters[tid.x], 2u, 3u)
                    };
                }
            }
        }
    """).strip()

    hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))

    assert hlsl.count("InterlockedAdd(") == 1
    assert hlsl.count("InterlockedCompareExchange(") == 1
    assert (
        "uint values[4] = {__crossgl_atomic_expr_0, "
        "__crossgl_atomic_expr_1, uint(0), uint(0)};" in hlsl
    )


@pytest.mark.parametrize(
    ("source", "reason", "expected_type"),
    [
        pytest.param(
            "float values[2] = {1.0, 2.0, 3.0};",
            "element-count-mismatch",
            "float[2]",
            id="excess-elements",
        ),
        pytest.param(
            "float values[WIDTH] = {0};",
            "array-extent-unresolved",
            "float[WIDTH]",
            id="runtime-extent",
        ),
        pytest.param(
            "float values[] = {1.0};",
            "unsized-array",
            "float[]",
            id="unsized-array",
        ),
    ],
)
def test_codegen_fixed_array_initializer_reports_invalid_shape(
    source,
    reason,
    expected_type,
):
    crossgl = textwrap.dedent(f"""
        shader InvalidFixedArrayInitializer {{
            void makeValues(int WIDTH) {{
                {source}
            }}
        }}
    """).strip()

    with pytest.raises(DirectXAggregateInitializerError) as exc_info:
        TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))

    diagnostic = exc_info.value
    assert diagnostic.project_diagnostic_code == (
        "project.translate.directx-aggregate-initializer-invalid"
    )
    assert diagnostic.missing_capabilities == (
        "directx.aggregate-initializer-lowering",
    )
    assert diagnostic.reason == reason
    assert diagnostic.expected_type == expected_type


def test_codegen_fixed_array_value_initializer_rejects_resource_members():
    crossgl = textwrap.dedent("""
        shader UnsupportedFixedArrayValueInitializer {
            struct ResourceHolder {
                sampler2D texture;
            };

            compute {
                void main() {
                    ResourceHolder values[2] = {0};
                }
            }
        }
    """).strip()

    with pytest.raises(DirectXAggregateInitializerError) as exc_info:
        TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))

    diagnostic = exc_info.value
    assert diagnostic.reason == "value-initialization-unsupported"
    assert diagnostic.expected_type == "Texture2D"


def test_hlsl_import_keeps_dx_hit_object_namespace():
    code = textwrap.dedent("""
        RWStructuredBuffer<uint> outp : register(u0);
        [shader("raygeneration")]
        void main() {
            uint i = 0u;
            dx::HitObject obj;
            uint r = obj.GetHitKind();
            outp[i] = r;
        }
    """)

    crossgl = generate_crossgl(code)

    assert "dx::HitObject obj;" in crossgl
    assert "dx_HitObject" not in crossgl
    hlsl = TranslatorHLSLCodeGen().generate(parse_crossgl(crossgl))
    assert "dx::HitObject obj;" in hlsl


def test_codegen_invalid_hlsl_raises():
    code = "float4 main() : SV_Target0 { float x = 1.0 return float4(x, 0, 0, 1); }"
    with pytest.raises(SyntaxError):
        generate_crossgl(code)


if __name__ == "__main__":
    pytest.main()
