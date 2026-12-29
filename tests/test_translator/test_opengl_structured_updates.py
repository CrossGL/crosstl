"""Updates of vectors and structures in HLSL's structured buffers, whose layout GLSL blocks cannot declare as it is."""

import pytest

from tests.kernel_value_helpers import kernel_values

TARGETS = ("directx", "vulkan", "opengl", "wgsl", "slang")

DECLARATIONS = """
struct V { float3 pos; float w; float2 uv; bool b; int n; int3 k; bool2 f; };
struct N { float a; V v; };
RWStructuredBuffer<V> s : register(u0);
RWStructuredBuffer<float> o : register(u1);
RWStructuredBuffer<N> m : register(u2);
"""

CASES = {
    "compound": (
        """s[i].pos = float3(1, 2, 3); s[i].w = 0.5;
        s[i].pos += float3(1, 1, 1) * s[i].w; s[i].pos.xy -= 1.0; s[i].pos *= 2;
        o[0] = s[i].pos.x; o[1] = s[i].pos.y; o[2] = s[i].pos.z;""",
        [1.0, 3.0, 7.0],
    ),
    "lanes": (
        """s[i].pos.zx = float2(1, 2); s[i].uv.yx = float2(3, 4); s[i].k.zy += int2(5, 6); s[i].k[0] -= 1;
        o[0] = s[i].pos.x * 10 + s[i].pos.z; o[1] = s[i].uv.x * 10 + s[i].uv.y;
        o[2] = s[i].k.z * 10 + s[i].k.y; o[3] = s[i].k.x; o[4] = s[i].pos.zxy.yx.x; o[5] = s[i].uv.yx[1];""",
        [21.0, 43.0, 56.0, -1.0, 2.0, 4.0],
    ),
    "values": (
        """float2 q = (s[i].uv = float2(3, 4)); o[0] = q.x + (s[i].uv *= 2).y;
        bool c = (s[i].b = o[0] > 1); o[1] = c && s[i].b;
        m[1].v = s[i]; m[1].v.uv *= 2.0; o[2] = m[1].v.uv.y + (m[2].v = m[1].v).uv.x;""",
        [11.0, 1.0, 28.0],
    ),
    "steps": (
        """s[i].k = int3(1, 2, 3); s[i].k++; int3 old = s[i].k--; int3 now = ++s[i].k; --s[i].k.xz;
        o[0] = old.x * 100 + now.y * 10 + s[i].k.z; o[1] = s[i].n++ + s[i].n;""",
        [233.0, 1.0],
    ),
    "integers": (
        """s[i].k = int3(1, 7, 8); s[i].k.yz %= 3; s[i].k.x <<= 2;
        o[0] = s[i].k.x * 100 + s[i].k.y * 10 + s[i].k.z;
        s[i].f = bool2(true, false); s[i].f.x = false; s[i].f.yx = bool2(true, false);
        o[1] = s[i].f.x * 10 + s[i].f.y;""",
        [412.0, 1.0],
    ),
}


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("case", CASES)
def test_updates_of_structured_elements(tmp_path, case, target):
    body, expected = CASES[case]
    source = f"{DECLARATIONS}[numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {{ uint i = id.x; {body} }}"
    buffers = [("I", [0] * 52), ("f", [0.0] * 6), ("I", [0] * 64)]
    options = {"suffix": ".hlsl", "dx_layout": target == "directx"}
    values = kernel_values(tmp_path, source, target, buffers, 1, **options)
    assert values[1][: len(expected)] == expected
