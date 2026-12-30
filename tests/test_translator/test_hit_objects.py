"""Shader Model 6.9 hit objects: refused with a typed diagnostic for the targets that have none."""

import pytest

import crosstl
from crosstl.translator.semantics import HitObjectUnsupportedError

HLSL_HIT_OBJECT = """RWStructuredBuffer<uint> outp : register(u0);
[shader("raygeneration")]
void main() {
    uint i = 0u;
    dx::HitObject obj;
    uint r = obj.GetHitKind();
    outp[i] = r;
}
"""

# A static method names the type only in the call.
CROSSGL_MAKE_NOP = """
shader HitObjects {
    ray_generation {
        RWStructuredBuffer<uint> outp;
        void main() {
            outp[0] = dx::HitObject::MakeNop().GetHitKind();
        }
    }
}
"""

TARGETS = ["wgsl", "cuda", "hip", "rust", "mojo"]


def _write(tmp_path, name, source):
    path = tmp_path / name
    path.write_text(source)
    return str(path)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "name, source",
    [("hit.hlsl", HLSL_HIT_OBJECT), ("make_nop.cgl", CROSSGL_MAKE_NOP)],
)
def test_hit_objects_are_refused_for_targets_without_them(
    tmp_path, target, name, source
):
    path = _write(tmp_path, name, source)
    with pytest.raises(HitObjectUnsupportedError, match="dx::HitObject") as raised:
        crosstl.translate(path, backend=target)
    assert raised.value.code == f"project.translate.{target}-hit-object-unsupported"


@pytest.mark.parametrize("target", ["opengl", "vulkan"])
def test_a_hit_object_without_a_variable_is_refused(tmp_path, target):
    path = _write(tmp_path, "make_nop.cgl", CROSSGL_MAKE_NOP)
    with pytest.raises(HitObjectUnsupportedError, match="MakeNop") as raised:
        crosstl.translate(path, backend=target)
    assert raised.value.code == f"project.translate.{target}-hit-object-unsupported"


def test_directx_keeps_hit_objects(tmp_path):
    hlsl = crosstl.translate(
        _write(tmp_path, "hit.hlsl", HLSL_HIT_OBJECT), backend="directx"
    )
    assert "dx::HitObject obj;" in hlsl
    hlsl = crosstl.translate(
        _write(tmp_path, "make_nop.cgl", CROSSGL_MAKE_NOP), backend="directx"
    )
    assert "dx::HitObject::MakeNop().GetHitKind()" in hlsl


HLSL_EVERY_FUNCTION = """struct [raypayload] Payload
{
    float3 color : read(caller, closesthit, miss) : write(caller, closesthit, miss);
    float distance : read(caller, closesthit, miss) : write(caller, closesthit, miss);
};
struct Corner { float2 weights; };
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float4> result : register(u0);
dx::HitObject find(RayDesc ray, inout Payload p)
{
    dx::HitObject h = dx::HitObject::TraceRay(scene, RAY_FLAG_NONE, 0xff, 0, 1, 0, ray, p);
    return h;
}
void run(dx::HitObject h, inout Payload p) { dx::HitObject::Invoke(h, p); }
[shader("raygeneration")]
void main()
{
    RayDesc ray = { float3(0, 0, 0), 0, float3(0, 0, 1), 100 };
    Payload p;
    p.color = 0;
    p.distance = 0;
    dx::HitObject none;
    dx::HitObject h = find(ray, p);
    dx::HitObject both[2];
    both[0] = h;
    both[1] = dx::HitObject::MakeMiss(RAY_FLAG_NONE, 1, ray);
    dx::MaybeReorderThread(h, 3, 2);
    if (h.IsHit()) {
        Corner a;
        h.GetAttributes(a);
        p.color = float3(a.weights, h.GetHitKind()) + h.GetObjectRayOrigin() + h.GetObjectRayDirection()
            + mul(h.GetObjectToWorld3x4(), float4(1, 2, 3, 1)) + mul(float4(1, 2, 3, 1), h.GetWorldToObject4x3());
        p.distance = h.GetRayTCurrent() + h.GetRayTMin() + h.GetInstanceIndex() + h.GetInstanceID()
            + h.GetPrimitiveIndex() + h.GetGeometryIndex() + h.GetRayFlags();
        h.SetShaderTableIndex(h.GetShaderTableIndex() + 1);
    }
    run(h, p);
    run(none, p);
    if (both[1].IsMiss() && none.IsNop())
        p.color += both[1].GetWorldRayOrigin() + both[0].GetWorldRayDirection();
    dx::HitObject::Invoke(both[1], p);
    result[DispatchRaysIndex().x] = float4(p.color, p.distance);
}
"""


def test_metal_writes_hit_objects_as_structures(tmp_path):
    metal = crosstl.translate(
        _write(tmp_path, "every.hlsl", HLSL_EVERY_FUNCTION),
        backend="metal",
        format_output=False,
    )
    assert "dx::" not in metal
    assert "CrossGLHitObject both[2];" in metal
    assert "h.state.instance_index" in metal
    # Every hit object starts as an empty one.
    assert "CrossGLHitObject() : state{}, kind(0u), record(0u)" in metal
    nop = crosstl.translate(
        _write(tmp_path, "make_nop.cgl", CROSSGL_MAKE_NOP), backend="metal"
    )
    assert "crossgl_empty_hit().state.hit_kind" in nop


@pytest.mark.parametrize("saved", [False, True])
def test_metal_declares_a_hit_object_without_a_static_call(tmp_path, saved):
    path = _write(tmp_path, "hit.hlsl", HLSL_HIT_OBJECT)
    if saved:
        path = _write(
            tmp_path,
            "hit.cgl",
            crosstl.translate(path, backend="cgl", format_output=False),
        )
    metal = crosstl.translate(path, backend="metal", format_output=False)
    assert "dx::" not in metal
    assert "CrossGLHitObject obj;" in metal
    assert "uint r = obj.state.hit_kind;" in metal


def test_metal_refuses_a_hit_object_without_a_pipeline(tmp_path):
    source = HLSL_HIT_OBJECT.replace(
        '[shader("raygeneration")]', "[numthreads(1,1,1)]"
    ).replace("dx::HitObject obj;", "dx::HitObject obj = dx::HitObject::MakeNop();")
    with pytest.raises(
        HitObjectUnsupportedError, match="ray tracing pipeline"
    ) as raised:
        crosstl.translate(_write(tmp_path, "hit.hlsl", source), backend="metal")
    assert raised.value.code == "project.translate.metal-hit-object-unsupported"


def test_metal_refuses_a_hit_object_of_a_ray_query(tmp_path):
    source = """RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<uint> outp : register(u0);
[shader("raygeneration")]
void main()
{
    RayQuery<RAY_FLAG_NONE> q;
    RayDesc ray = { float3(0, 0, 0), 0, float3(0, 0, 1), 100 };
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    q.Proceed();
    dx::HitObject h = dx::HitObject::FromRayQuery(q);
    outp[0] = h.GetInstanceIndex();
}
"""
    with pytest.raises(HitObjectUnsupportedError, match="FromRayQuery"):
        crosstl.translate(_write(tmp_path, "query.hlsl", source), backend="metal")
