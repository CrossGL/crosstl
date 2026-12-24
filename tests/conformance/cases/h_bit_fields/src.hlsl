// HLSL 2021 bit-fields fill a 32-bit unit from its lowest bit; one that does not fit starts the next unit, so P is
// 8 bytes: low, mid and flag in the first word (its top 15 bits unused), high and tail in the second. A write keeps
// the low bits of the value and the other fields of the word; a signed field sign-extends when it is read.
struct P {
    uint low : 5;
    uint mid : 11;
    uint flag : 1;
    uint high : 20;
    uint tail : 12;
};
struct S {
    int a : 9;
    int b : 23;
};
struct Q {
    P p;
    uint values[6];
};
StructuredBuffer<P> src : register(t0);
RWStructuredBuffer<Q> dst : register(u1);
S split(uint word) {
    S s;
    s.a = (int)word;
    s.b = (int)(word >> 9);
    s.a -= 100;
    return s;
}
void bump(inout P p) {
    p.low += 29;
    p.tail--;
}
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    P p = src[id.x];
    S s = split(p.high * 4096 + p.tail);
    Q q = (Q)0;
    q.p = p;
    bump(q.p);
    q.p.high ^= 0xfffff;
    q.p.flag = p.low > 15 ? 1 : 0;
    q.values[0] = p.low;
    q.values[1] = p.mid;
    q.values[2] = p.flag + 2 * q.p.flag;
    q.values[3] = asuint((int)s.a);
    q.values[4] = asuint((int)s.b);
    q.values[5] = q.p.low + 32 * q.p.tail;
    dst[id.x] = q;
    dst[id.x].p.mid *= 3;
}
