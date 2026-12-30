"""``mul`` of two vectors in HLSL and Slang, and Slang's generic functions over the sizes of vectors and matrices."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tools.coverage import validators

TARGETS = ("vulkan", "directx", "opengl", "wgsl", "slang")

HEADER = """
RWStructuredBuffer<uint> n : register(u0);
RWStructuredBuffer<float> o : register(u1);
"""

# The values are those of slangc's own SPIR-V. The buffer ``n`` holds 0, 1, 2, 3.
VECTOR_PRODUCTS = HEADER + """
struct Edge {
    float3 v;
    float3 w[2];
    float3 get() { return v; }
    float own(float3 k) { return mul(v, k) + mul(this.w[0], k) + mul(get(), k); }
};
static const float3 G = float3(1.0, 1.0, 2.0);
float3 up(float3 x) { return x + 1.0; }
float2 up(float2 x) { return x + 2.0; }
T product<T : __BuiltinFloatingPointType>(vector<T, 3> a, vector<T, 3> b) { return mul(a, b); }
[numthreads(1, 1, 1)]
[shader("compute")]
void main()
{
    float s = float(n[0]);
    float3 k = float3(1, 2, 1) + s;
    float3 h = float3(2, 0, 1) + s;
    float2x3 a = float2x3(1, 2, 3, 4, 5, 6) + s;
    Edge x;
    x.v = k;
    x.w[0] = h;
    x.w[1] = k + h;
    vector<float, 3> z = k;
    let y = k + 1.0;
    o[0] = mul(k, h);
    o[1] = mul(x.v, x.w[1]);
    o[2] = mul(x.get(), x.w[n[1]]);
    o[3] = mul(normalize(float3(0.0, 0.0, 4.0) + s), k);
    o[4] = mul(max(k, 1.5), min(h, k));
    o[5] = mul(cross(k, h), G);
    o[6] = mul(n[1] == 1 ? k : h, -h);
    o[7] = mul(z, y);
    o[8] = mul(asfloat(asuint(k)), h);
    o[9] = mul(a[0], a[n[1]]);
    o[10] = mul(k, h) * 2.0 + mul(3.0, k).y;
    o[11] = mul(select(k > 1.5, k, h), k);
    o[12] = x.own(k);
    o[13] = mul(mul(a, k), mul(a, h));
    o[14] = mul(h.xy, mul(a * a, k));
    o[15] = mul(k.zzx, h.xzz);
    o[16] = product(k, h);
    o[17] = float(mul(int3(k), int3(h)));
    o[18] = mul(k += 1.0, h);
}
"""
VECTOR_VALUES = [3, 9, 9, 1, 3, -5, -3, 10, 3, 32, 12, 7, 15, 320, 36, 4, 3, 3, 6]

SIZES = HEADER + """
T total<T : __BuiltinFloatingPointType, let N : int>(vector<T, N> v)
{
    T sum = T(0.0);
    for (int k = 0; k < N; k++)
        sum += v[k];
    return sum;
}
T product<T : __BuiltinFloatingPointType, let N : int>(vector<T, N> a, vector<T, N> b) { return mul(a, b); }
vector<T, R> image<T : __BuiltinFloatingPointType, let R : int, let C : int>(matrix<T, R, C> m, vector<T, C> v)
{
    return mul(m, v);
}
T trace<T : __BuiltinFloatingPointType, let N : int>(matrix<T, N, N> m)
{
    T sum = T(0);
    for (int k = 0; k < N; k++)
        sum += m[k][k];
    return sum;
}
int count<let N : int>(vector<bool, N> v)
{
    int found = 0;
    for (int k = 0; k < N; k++)
        found += v[k] ? 1 : 0;
    return found;
}
vector<T, N> twice<T : __BuiltinFloatingPointType, let N : int = 3>(vector<T, N> v)
{
    vector<T, N> r = v;
    return r + r;
}
[numthreads(1, 1, 1)]
[shader("compute")]
void main()
{
    float s = float(n[0]);
    float3 k = float3(1, 2, 1) + s;
    float3 h = float3(2, 0, 1) + s;
    float2x3 m = float2x3(1, 2, 3, 4, 5, 6) + s;
    float2 r = image(m, k);
    o[0] = total(k);
    o[1] = total(h.xy);
    o[2] = product(k, h);
    o[3] = product(k.xy, h.yx);
    o[4] = r.x;
    o[5] = r.y;
    o[6] = image(transpose(m), r).z;
    o[7] = trace(float3x3(1, 2, 3, 4, 5, 6, 7, 8, 9) + s);
    o[8] = float(count(k > 1.5));
    o[9] = float(count<2>(h.xy < 1.0));
    o[10] = twice(k).y;
    o[11] = twice<float, 2>(h.xz).x;
    o[12] = twice(half2(h.xz)).x;
}
"""
SIZE_VALUES = [4, 2, 3, 4, 8, 20, 144, 15, 1, 1, 4, 4, 4]


HLSL_PRODUCTS = HEADER + """
struct Base { float3 v; float3 base() { return v * 2.0; } };
struct Edge : Base {
    float3 w[2];
    static float3 up() { return float3(0.0, 1.0, 0.0); }
    float3 get() { return v; }
    float3 get(float k) { return v * k; }
    float2 get(float2 k) { return k; }
    float own(float3 k)
    {
        return mul(get(), k) + 100.0 * mul(this.get(), get(2.0)) + 1000.0 * mul(base(), k) + 10000.0 * mul(up(), k);
    }
};
float3 pick(float3 a) { return a; }
float2 pick(float2 a) { return a; }
[numthreads(1, 1, 1)]
void main()
{
    float s = float(n[0]);
    float3 k = float3(1, 2, 1) + s;
    float3 h = float3(2, 0, 1) + s;
    int3 c = int3(4, 3, 4) + int(n[0]);
    int3x2 a = int3x2(4, 3, -3, 1, -1, 5) + int(n[0]);
    float2x3 b = float2x3(1, 2, 3, 4, 5, 6) + s;
    Edge x;
    x.v = h;
    x.w[0] = k;
    x.w[1] = k + h;
    o[0] = x.own(k);
    o[1] = mul(Edge::up(), k);
    o[2] = mul(pick(k.xy), pick(h.yx));
    o[3] = mul(x.w[n[1]], x.get(3.0));
    o[4] = mul((k * h).zyx, rcp(k));
    o[5] = mul(max(1.0, k).yxx, k.x.xxx);
    o[6] = mul(k * 2.0, h);
    o[7] = mul(float3(c), mul((float3x2)a, b)[n[2]]);
    o[8] = mul(c, (a * 2)[n[1]].xyx);
    o[9] = mul(transpose(a)[1], c);
    o[10] = mul(mul(b, k), mul(b, h));
    o[11] = mul(b[0], b[n[1]]);
}
"""
HLSL_VALUES = [27003, 2, 4, 24, 3, 4, 6, 253, -42, 35, 320, 32]

# Values that are vectors of three components, for vectors ``k`` and ``h`` and a matrix ``m``. Every ``mul`` of one of
# them with ``h`` is a dot product.
VECTORS = """
k.zyx; k.x.xxx; -k; !k; (k * h).zyx; (-k).zyx; (2.0 * k); (k > h); (b ? k : h).xzy; (b ? 1.0 : k); (float3)u; float3(u)
(u << 1); ~u; half3(k); min16float3(k); int16_t3(k); uint64_t3(k); (k = h); (k *= 2.0); max(k, h).xyz; max(1.0, k)
clamp(1.0, k, h); lerp(0.0, k, 0.5); step(0.5, k); float4(k, 1.0).xyz; normalize(k - h); cross(k, h); reflect(k, h)
refract(k, h, 0.5); faceforward(k, h, k); ldexp(k, h); fma(k, h, k); mad(k, h, k); rcp(k); sign(k); asuint(k); asfloat(u)
f16tof32(u); countbits(u); firstbithigh(u); reversebits(u); isnan(k); isfinite(k); select(k > h, k, h); and(k > h, h > k)
WaveReadLaneFirst(k); WaveActiveSum(k); QuadReadAcrossX(k); WaveActiveBallot(true).xyz; m[1]; m[1].zyx; cm[u.x]; ca[1]
mul(m, m)[1]; transpose(m)[1]; (m * 2.0)[1]; (m + m)[1].xyz; m._m00_m01_m02; mul(m, k); mul(k, m); mul(m, k).zyx
mul(k, 2.0); t.SampleLevel(s, k.xy, 0).xyz; t.Load(int3(0, 0, 0)).xyz; t3[uint2(0, 0)]; t.Gather(s, k.xy).xyz
rw[uint2(0, 0)].xyz; tb[0].xyz; tb.Load(0).xyz; sb[0]; sb.Load(0); ba.Load3(0); ba.Load<float3>(0)
"""


def _values(tmp_path, source, target, wanted, suffix=".slang"):
    buffers = [("I", [0, 1, 2, 3]), ("f", [0.0] * len(wanted))]
    return kernel_values(tmp_path, source, target, buffers, 1, suffix=suffix)[1]


@pytest.mark.parametrize("target", TARGETS)
def test_mul_of_two_vectors_is_their_dot_product(tmp_path, target):
    values = _values(tmp_path, VECTOR_PRODUCTS, target, VECTOR_VALUES)
    assert values == VECTOR_VALUES


@pytest.mark.parametrize("target", TARGETS)
def test_mul_of_two_vectors_is_their_dot_product_in_hlsl(tmp_path, target):
    values = _values(tmp_path, HLSL_PRODUCTS, target, HLSL_VALUES, ".hlsl")
    assert values == HLSL_VALUES


@pytest.mark.parametrize("suffix", [".hlsl", ".slang"])
def test_mul_knows_every_kind_of_vector(tmp_path, suffix):
    forms = [form.strip() for form in VECTORS.replace("\n", ";").split(";")]
    forms = [form for form in forms if form]
    stage = '[shader("compute")] ' if suffix == ".slang" else ""
    path = tmp_path / f"forms{suffix}"
    path.write_text(
        "Texture2D<float4> t; Texture2D<float3> t3; RWTexture2D<float4> rw; Buffer<float4> tb;\n"
        "StructuredBuffer<float3> sb; ByteAddressBuffer ba; SamplerState s; RWStructuredBuffer<float> o;\n"
        "cbuffer C { float3 cv; float3x3 cm; float3 ca[2]; };\n"
        f"{stage}[numthreads(1, 1, 1)] void main(uint3 u : SV_DispatchThreadID)\n{{\n"
        "    float3 k = cv; float3 h = cv.zyx; bool b = cv.x > 1.0;\n"
        "    float3x3 m = float3x3(1, 2, 3, 4, 5, 6, 7, 8, 9);\n"
        + "".join(
            f"    o[{i}] = float(mul({form}, h));\n" for i, form in enumerate(forms)
        )
        + "}\n"
    )
    code = crosstl.translate(str(path), "cgl", format_output=False)
    lines = [line for line in code.splitlines() if line.strip().startswith("o[")]
    assert len(lines) == len(forms)
    assert [
        form for form, line in zip(forms, lines) if "= float(dot(" not in line
    ] == []


@pytest.mark.parametrize("target", TARGETS)
def test_generic_functions_take_vectors_and_matrices_of_any_size(tmp_path, target):
    assert _values(tmp_path, SIZES, target, SIZE_VALUES) == SIZE_VALUES


@pytest.mark.parametrize("target", ["metal", "cuda", "hip", "opencl", "rust", "mojo"])
def test_the_other_targets_take_the_products_too(tmp_path, target):
    path = tmp_path / "products.slang"
    path.write_text(SIZES)
    code = crosstl.translate(str(path), target, format_output=False)
    assert "dot" in code
    if target in ("metal", "opencl") and validators.available(target):
        result = validators.validate(target, code, "compute")
        assert result.accepted, result.log


def test_products_in_a_pixel_shader(tmp_path):
    """A texture's sample has the type that the texture names."""
    path = tmp_path / "lit.slang"
    path.write_text(
        "Texture2D<float4> image; Texture2D plain; Texture2D<float> one; SamplerState s;\n"
        '[shader("fragment")] float4 main(float2 uv : TEXCOORD0, float3 n : NORMAL) : SV_Target\n'
        "{\n"
        "    float lit = mul(image.Sample(s, uv).xyz, n) + mul(plain.Load(int3(0, 0, 0)), float4(n, 1.0));\n"
        "    return mul(one.Sample(s, uv), float4(lit, lit, lit, 1.0));\n"
        "}\n"
    )
    code = crosstl.translate(str(path), "cgl", format_output=False)
    assert code.count("dot(") == 2
    if validators.available("glsl"):
        glsl = crosstl.translate(str(path), "opengl", format_output=False)
        result = validators.validate("glsl", glsl, "fragment")
        assert result.accepted, result.log
