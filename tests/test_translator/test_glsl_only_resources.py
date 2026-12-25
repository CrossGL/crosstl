"""GLSL's own resources and calls (subroutines, atomic counters, rectangle textures, ARB ballots) for other targets."""

import pytest

import crosstl
from crosstl.translator.semantics.atomic_counter_buffers import (
    AtomicCounterUnsupportedError,
)
from crosstl.translator.semantics.subroutines import SubroutineUnsupportedError
from tools.coverage import validators

LANGUAGES = {"opengl": "glsl", "directx": "hlsl", "vulkan": "spirv"}
STAGES = {"comp": "compute", "frag": "fragment"}
SUBROUTINES = """#version 460
subroutine vec4 Shade(vec2 u);
subroutine void Change(inout vec4 c, float k);
layout(location=0) in vec2 u;
layout(location=0) out vec4 c;
subroutine(Shade) vec4 a(vec2 u){ return vec4(u,0,1);}
layout(index=0) subroutine(Shade) vec4 b(vec2 w){ return vec4(0,w,1);}
subroutine(Change) void scale(inout vec4 c, float k){ c*=k; }
subroutine(Change) void add(inout vec4 c, float k){ c+=k; }
layout(location=0) subroutine uniform Shade f;
layout(location=1) subroutine uniform Shade g[2];
subroutine uniform Change ch;
uniform float amount;
void main(){ vec4 r=f(u)+g[1](u*2.0); ch(r, amount); c=r; }
"""
COUNTERS = """#version 460
layout(local_size_x=1) in;
layout(binding=0,offset=4) uniform atomic_uint k;
layout(binding=0) uniform atomic_uint next, many[3];
layout(binding=2) uniform atomic_uint other;
layout(std430,binding=0) buffer A{uint a[];};
void main(){
  int i = int(a[9]);
  a[0]=atomicCounterIncrement(k)+atomicCounterAdd(k,3u);
  a[1]=atomicCounterDecrement(next); atomicCounterDecrement(next);
  a[2]=atomicCounter(many[i])+atomicCounterSubtract(many[1],2u);
  a[3]=atomicCounterMin(other,3u)+atomicCounterMax(other,3u)+atomicCounterAnd(other,3u)+atomicCounterOr(other,3u)+atomicCounterXor(other,3u);
  a[4]=atomicCounterExchange(other,3u)+atomicCounterCompSwap(other,3u,7u);
  memoryBarrierAtomicCounter();
}
"""
COUNTER_PARAMETER = """#version 460
layout(local_size_x=1) in;
layout(binding=3,offset=8) uniform atomic_uint k;
layout(binding=3) uniform atomic_uint m[2];
layout(std430,binding=0) buffer A{uint a[];};
uint bump(atomic_uint c){ return atomicCounterIncrement(c); }
void main(){ a[0]=bump(k)+bump(m[1]); }
"""
RECTANGLES = """#version 460
layout(binding=0) uniform sampler2DRect r;
layout(binding=1) uniform sampler2DRectShadow s;
layout(binding=2) uniform isampler2DRect k[2];
layout(binding=4,rgba8) uniform image2DRect m;
layout(location=0) in vec4 u;
layout(location=0) out vec4 c;
vec4 g(sampler2DRect t, vec2 p){ return texture(t,p); }
void main(){
 c = texture(r,u.xy)+textureProj(r,u.xyz)+textureProj(r,u)+textureOffset(r,u.xy,ivec2(1,2))+textureGrad(r,u.xy,u.zw,u.xy)+textureGather(r,u.xy,1);
 c += vec4(texture(s,u.xyz)+textureProj(s,u)+textureOffset(s,u.xyz,ivec2(1)));
 c += textureGather(s,u.xy,0.5);
 c += texelFetch(r,ivec2(3,4)) + vec4(textureSize(r),0,0) + texelFetchOffset(r,ivec2(1),ivec2(1,0));
 c += vec4(texelFetch(k[1],ivec2(2))) + g(r,u.xy);
 imageStore(m, ivec2(1), c + imageLoad(m,ivec2(0)) + vec4(imageSize(m),0,0));
}
"""
LEGACY_RECTANGLES = """#version 120
uniform sampler2DRect r; uniform sampler2DRectShadow s;
void main(){ gl_FragColor = texture2DRect(r, gl_FragCoord.xy) + texture2DRectProj(r, vec3(1)) + shadow2DRect(s, vec3(1)); }
"""
BALLOT = """#version 460
#extension GL_ARB_shader_ballot : require
#extension GL_ARB_gpu_shader_int64 : require
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Words { uint a[]; };
void main() {
    uint64_t ballot = ballotARB(a[3] > 0u);
    a[0] = readFirstInvocationARB(a[1]) + readInvocationARB(a[2], 1u) + uint(ballot);
    a[1] = gl_SubGroupSizeARB + gl_SubGroupInvocationARB + uint(gl_SubGroupLtMaskARB);
}
"""


def translate(tmp_path, source, target, suffix="comp"):
    path = tmp_path / f"program.{suffix}"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    language = LANGUAGES.get(target, target)
    if validators.available(language):
        verdict = validators.validate(language, code, STAGES[suffix])
        assert verdict.accepted, verdict.log
    return code


@pytest.mark.parametrize("target", ["opengl", "directx", "vulkan", "slang", "metal"])
def test_a_subroutine_uniform_is_a_number_that_selects_the_function(tmp_path, target):
    code = translate(tmp_path, SUBROUTINES, target, "frag")
    if target == "vulkan":
        return
    # ``b`` has index 0, so ``a``, declared before it without one, has index 1 and is the last choice.
    assert "return b(argument0);" in code and "return a(argument0);" in code
    assert code.index("return b(argument0);") < code.index("return a(argument0);")
    assert "if (chosen == 0u)" in code or "if ((chosen == 0u))" in code
    assert "subroutine_Shade(" in code and "subroutine_Change(" in code


def test_a_subroutine_uniform_without_a_function_is_refused(tmp_path):
    source = """#version 460
subroutine vec4 Shade();
subroutine uniform Shade shade;
layout(location = 0) out vec4 c;
void main() { c = shade(); }
"""
    with pytest.raises(SubroutineUnsupportedError, match="no function of that"):
        translate(tmp_path, source, "opengl", "frag")


@pytest.mark.parametrize("target", ["opengl", "directx", "vulkan", "metal"])
def test_atomic_counters_are_words_of_a_buffer(tmp_path, target):
    code = translate(tmp_path, COUNTERS, target)
    if target == "opengl":
        assert "atomicCounterIncrement(k)" in code
    if target == "directx":
        assert "InterlockedAdd(atomicCounters0[1u], 1u" in code
        assert "InterlockedAdd(atomicCounters0[2u], 4294967295u);" in code
        assert "atomicCounters0[(3u + uint(i))]" in code
        assert "InterlockedMin(atomicCounters2[0u], 3u" in code


@pytest.mark.parametrize("target", ["opengl", "directx", "vulkan", "slang", "metal"])
def test_an_atomic_counter_parameter_is_an_index(tmp_path, target):
    code = translate(tmp_path, COUNTER_PARAMETER, target)
    if target == "directx":
        assert "bump(2u)" in code and "bump((3u + uint(1)))" in code


def test_an_atomic_counter_parameter_of_two_buffers_is_refused(tmp_path):
    source = COUNTER_PARAMETER.replace(
        "layout(binding=3) uniform", "layout(binding=4) uniform"
    )
    with pytest.raises(AtomicCounterUnsupportedError, match="several atomic counter"):
        translate(tmp_path, source, "directx")


@pytest.mark.parametrize("target", ["opengl", "directx", "vulkan", "slang", "metal"])
@pytest.mark.parametrize("source", [RECTANGLES, LEGACY_RECTANGLES])
def test_rectangle_textures(tmp_path, source, target):
    code = translate(tmp_path, source, target, "frag")
    if target == "opengl":
        assert "sampler2DRect r;" in code and "textureSize(r, 0)" not in code
    elif target != "vulkan":
        assert "Rect" not in code
    if target == "directx" and source is RECTANGLES:
        # Coordinates in texels, by the texture's size; a fetch takes level 0.
        assert "t.Sample(tSampler, (p / ((float2)(textureSize(t, 0)))))" in code
        assert "r.Load(int3(int2(3, 4), 0))" in code


@pytest.mark.parametrize("target", ["opengl", "directx", "vulkan", "slang"])
def test_arb_ballots(tmp_path, target):
    code = translate(tmp_path, BALLOT, target)
    if target == "opengl":
        assert "subgroupBroadcastFirst(" in code and "gl_SubgroupLtMask.xy" in code
