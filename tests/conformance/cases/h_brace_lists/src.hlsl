// Hazard H16: an HLSL initializer list gives its scalars in order, whatever its inner braces.
StructuredBuffer<float> src : register(t0);
RWStructuredBuffer<float> dst : register(u1);
struct Pair { float a; float2 b; };
struct Table { Pair rows[2]; int n; };
static const Pair FLAT = { 1.0, 2.0, 3.0 };
static const Table NESTED = { { { 1.0, float2(2.0, 3.0) }, { 4.0, 5.0, 6.0 } }, 7 };
static const Table LINE = { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7 };
Pair make(float x) { Pair p = { x, 2.0 * x, -x }; return p; }
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    float x = src[2 * i], y = src[2 * i + 1];
    Pair flat = { x, y, x + y };
    Pair regrouped = { float2(x, y), x - y };
    Pair braced = { { x, y }, 3.0 };
    Table table = { flat, y, x, 4.0, 9 };
    float2 points[2] = { x, y, y, x };
    float3 mixed = { float2(x, y), 5.0 };
    float2x2 m = { x, y, 3.0, 4.0 };
    Pair made = make(y);
    uint o = 8 * i;
    dst[o] = flat.a + 2.0 * flat.b.x + 4.0 * flat.b.y;
    dst[o + 1] = regrouped.a + 2.0 * regrouped.b.x + 4.0 * regrouped.b.y;
    dst[o + 2] = braced.a + 2.0 * braced.b.x + 4.0 * braced.b.y;
    dst[o + 3] = table.rows[0].b.y + 2.0 * table.rows[1].a + 4.0 * table.rows[1].b.x + 8.0 * table.rows[1].b.y + table.n;
    dst[o + 4] = points[1].x + 2.0 * points[1].y + 4.0 * mixed.x + 8.0 * mixed.y + 16.0 * mixed.z;
    dst[o + 5] = m[0][1] + 2.0 * m[1][0];
    dst[o + 6] = made.a + 2.0 * made.b.x + 4.0 * made.b.y;
    dst[o + 7] = FLAT.b.y + NESTED.rows[1].b.x * x + LINE.rows[1].a * y + NESTED.n + LINE.n;
}
