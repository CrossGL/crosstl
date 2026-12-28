"""spirv_std's RayQuery and AccelerationStructure methods in the Rust feature list, and their probes."""

import re
from dataclasses import replace
from unittest.mock import Mock

import pytest

from tools.coverage import execution, lowering, probes, runner, rustgpu, validators
from tools.coverage.features import ray_query
from tools.coverage.model import Result

# An excerpt of spirv-std 0.11's ray_tracing.rs, with the shapes the parser reads: asm! strings that continue on the
# next line after a backslash, an intersection operand defined by an OpConstant, a method without a receiver, a
# generic payload, and doc comments that name other instructions.
RAY_TRACING = r"""
impl AccelerationStructure {
    /// Converts a 64-bit integer into an [`AccelerationStructure`].
    #[spirv_std_macros::gpu_only]
    #[doc(alias = "OpConvertUToAccelerationStructureKHR")]
    #[inline]
    pub unsafe fn from_u64(id: u64) -> AccelerationStructure {
        unsafe {
            let mut result_slot = core::mem::MaybeUninit::uninit();
            asm! {
                "%ret = OpTypeAccelerationStructureKHR",
                "%result = OpConvertUToAccelerationStructureKHR %ret {id}",
                "OpStore {result_slot} %result",
                id = in(reg) id,
                result_slot = in(reg) result_slot.as_mut_ptr(),
            }
            result_slot.assume_init()
        }
    }

    #[spirv_std_macros::gpu_only]
    pub unsafe fn from_vec(id: UVec2) -> AccelerationStructure {
        unsafe { asm!("%result = OpConvertUToAccelerationStructureKHR %ret %id"); }
    }

    #[spirv_std_macros::gpu_only]
    #[doc(alias = "OpTraceRayKHR")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn trace_ray<T>(
        &self,
        ray_flags: RayFlags,
        cull_mask: i32,
        sbt_offset: i32,
        sbt_stride: i32,
        miss_index: i32,
        ray_origin: Vec3,
        ray_tmin: f32,
        ray_direction: Vec3,
        ray_tmax: f32,
        payload: &mut T,
    ) {
        unsafe {
            asm! {
                "%acceleration_structure = OpLoad _ {acceleration_structure}",
                "OpTraceRayKHR \
                %acceleration_structure \
                {ray_flags} \
                {payload}",
                acceleration_structure = in(reg) self,
                ray_flags = in(reg) ray_flags.bits(),
                payload = in(reg) payload,
            }
        }
    }
}

impl RayQuery {
    #[spirv_std_macros::gpu_only]
    #[doc(alias = "OpRayQueryInitializeKHR")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn initialize(
        &mut self,
        acceleration_structure: &AccelerationStructure,
        ray_flags: RayFlags,
        cull_mask: u32,
        ray_origin: Vec3,
        ray_tmin: f32,
        ray_direction: Vec3,
        ray_tmax: f32,
    ) {
        unsafe {
            asm! {
                "%acceleration_structure = OpLoad _ {acceleration_structure}",
                "OpRayQueryInitializeKHR \
                    {ray_query} \
                    %acceleration_structure \
                    {ray_tmax}",
                ray_query = in(reg) self,
                acceleration_structure = in(reg) acceleration_structure,
                ray_tmax = in(reg) ray_tmax,
            }
        }
    }

    /// Allow traversal to proceed. A previous call to [`Self::proceed`] must not have returned `false`.
    #[spirv_std_macros::gpu_only]
    #[doc(alias = "OpRayQueryProceedKHR")]
    #[inline]
    pub unsafe fn proceed(&self) -> bool {
        unsafe {
            let mut result = false;
            asm! {
                "%bool = OpTypeBool",
                "%result = OpRayQueryProceedKHR %bool {ray_query}",
                "OpStore {result} %result",
                ray_query = in(reg) self,
                result = in(reg) &mut result,
            }
            result
        }
    }

    /// Unlike `OpRayQueryGetIntersectionTypeKHR` for the committed intersection, this reads the candidate.
    #[spirv_std_macros::gpu_only]
    #[doc(alias = "OpRayQueryGetIntersectionTypeKHR")]
    #[inline]
    pub unsafe fn get_candidate_intersection_type(&self) -> CandidateIntersection {
        unsafe {
            let result: u32;
            asm! {
                "%u32 = OpTypeInt 32 0",
                "%intersection = OpConstant %u32 0",
                "{result} = OpRayQueryGetIntersectionTypeKHR %u32 {ray_query} %intersection",
                ray_query = in(reg) self,
                result = out(reg) result,
            }
            match result {
                0 => CandidateIntersection::Triangle,
                _ => CandidateIntersection::AABB,
            }
        }
    }

    #[spirv_std_macros::gpu_only]
    #[doc(alias = "OpRayQueryGetIntersectionTKHR")]
    #[inline]
    pub unsafe fn get_committed_intersection_t(&self) -> f32 {
        unsafe {
            let result;
            asm! {
                "%u32 = OpTypeInt 32 0",
                "%intersection = OpConstant %u32 1",
                "{result} = OpRayQueryGetIntersectionTKHR typeof{result} {ray_query} %intersection",
                ray_query = in(reg) self,
                result = out(reg) result,
            }
            result
        }
    }

    #[spirv_std_macros::gpu_only]
    #[doc(alias = "OpRayQueryGetIntersectionCandidateAABBOpaqueKHR")]
    #[inline]
    pub unsafe fn get_intersection_candidate_aabb_opaque(&self) -> bool {
        unsafe {
            let mut result = false;
            asm! {
                "%bool = OpTypeBool",
                "%result = OpRayQueryGetIntersectionCandidateAABBOpaqueKHR %bool {ray_query}",
                "OpStore {result} %result",
                ray_query = in(reg) self,
                result = in(reg) &mut result,
            }
            result
        }
    }

    #[spirv_std_macros::gpu_only]
    #[doc(alias = "OpRayQueryGetIntersectionObjectToWorldKHR")]
    #[inline]
    pub unsafe fn get_committed_intersection_object_to_world(&self) -> Matrix4x3 {
        unsafe {
            let mut result = Default::default();
            asm! {
                "%u32 = OpTypeInt 32 0",
                "%intersection = OpConstant %u32 1",
                "%result = OpRayQueryGetIntersectionObjectToWorldKHR typeof*{result} {ray_query} %intersection",
                "OpStore {result} %result",
                ray_query = in(reg) self,
                result = in(reg) &mut result,
            }
            result
        }
    }

    #[spirv_std_macros::gpu_only]
    #[doc(alias = "OpRayQueryGetIntersectionTriangleVertexPositionsKHR")]
    #[inline]
    pub unsafe fn get_intersection_triangle_vertex_positions(&self) -> [Vec3; 3] {
        unsafe {
            let mut result = Default::default();
            asm! {
                "%u32 = OpTypeInt 32 0",
                "%intersection = OpConstant %u32 0",
                "%result = OpRayQueryGetIntersectionTriangleVertexPositionsKHR typeof*{result} {ray_query} %intersection",
                "OpStore {result} %result",
                ray_query = in(reg) self,
                result = in(reg) &mut result,
            }
            result
        }
    }
}
"""


@pytest.fixture(scope="module")
def features():
    return {feature.name: feature for feature in ray_query.parse(RAY_TRACING)}


def test_ray_tracing_methods_are_named_by_their_type(features):
    assert sorted(features) == [
        "AccelerationStructure::from_u64",
        "AccelerationStructure::from_vec",
        "AccelerationStructure::trace_ray",
        "RayQuery::get_candidate_intersection_type",
        "RayQuery::get_committed_intersection_object_to_world",
        "RayQuery::get_committed_intersection_t",
        "RayQuery::get_intersection_candidate_aabb_opaque",
        "RayQuery::get_intersection_triangle_vertex_positions",
        "RayQuery::initialize",
        "RayQuery::proceed",
    ]
    assert {feature.group for feature in features.values()} == {
        "AccelerationStructure",
        "RayQuery",
    }


def test_each_method_is_the_dxr_method_of_its_instruction_and_intersection(features):
    crossgl = {name: feature.crossgl for name, feature in features.items()}
    assert crossgl == {
        "AccelerationStructure::from_u64": "accelerationStructureEXT",
        "AccelerationStructure::from_vec": "accelerationStructureEXT",
        "AccelerationStructure::trace_ray": "TraceRay",
        "RayQuery::get_candidate_intersection_type": "{}.CandidateType()",
        "RayQuery::get_committed_intersection_object_to_world": (
            "{}.CommittedObjectToWorld()[3]"
        ),
        "RayQuery::get_committed_intersection_t": "{}.CommittedRayT()",
        # DXR asks whether the candidate is non-opaque.
        "RayQuery::get_intersection_candidate_aabb_opaque": (
            "!{}.CandidateProceduralPrimitiveNonOpaque()"
        ),
        "RayQuery::get_intersection_triangle_vertex_positions": (
            "{}.CandidateTriangleVertexPositions({})"
        ),
        "RayQuery::initialize": "{}.TraceRayInline({}, {}, {}, {})",
        "RayQuery::proceed": "{}.Proceed()",
    }


@pytest.mark.parametrize("method", ["from_vec", "from_u64"])
def test_address_conversion_is_consumed_in_both_probes(method, features):
    feature = features["AccelerationStructure::" + method]
    native = probes.build(feature, "rust").source
    assert (
        f"let scene = unsafe {{ spirv_std::ray_tracing::AccelerationStructure::{method}(a0) }};"
        in native
    )
    assert "query.initialize(&scene," in native
    assert "let r: bool = unsafe { query.proceed() };" in native
    assert "outp[i] = if r { 1 } else { 0 };" in native
    crossgl = probes.build(feature, "crossgl").source
    assert (
        "query.TraceRayInline(accelerationStructureEXT(a0), 0u, 255u, ray);" in crossgl
    )
    assert "bool r = query.Proceed();" in crossgl
    assert "outp[i] = r ? 1 : 0;" in crossgl
    for language in ("rust", "crossgl"):
        baseline = probes.build(feature, language, baseline=True).source
        assert (
            "AccelerationStructure::" not in baseline
            and "accelerationStructureEXT(" not in baseline
        )
        assert "query." not in baseline


@pytest.mark.parametrize("method", ["from_vec", "from_u64"])
def test_synthetic_addresses_never_reach_a_device_or_the_execution_cache(
    method, features, monkeypatch
):
    feature = features["AccelerationStructure::" + method]
    source = probes.build(feature, "rust").source
    # The same buffers on a normal feature would be eligible to run.
    result = Result(feature, "input", "supported", sources=(source, source))
    assert execution.executable(replace(result, feature=replace(feature, name="other")))
    assert not execution.executable(result)
    monkeypatch.setattr(
        execution, "_pass", lambda *a, **kw: pytest.fail("submitted to a device")
    )
    cache = Mock()
    monkeypatch.setattr(execution, "_kept", lambda _: cache)
    checks = [
        result,
        replace(result, direction="output"),
        replace(result, direction="pair", into="glsl"),
    ]
    checked, used = execution.run(checks)
    assert not used
    cache.lookup.assert_not_called()
    assert all(
        r.outcome == "supported" and not r.runtime and "synthetic" in r.unrun
        for r in checked
    )
    failure = replace(result, outcome="wrong", detail="compiler rejected the shader")
    assert execution.run([failure])[0] == [failure]


@pytest.mark.skipif(
    not lowering.can_lower("rust"), reason="needs rust-gpu and spirv-dis"
)
@pytest.mark.parametrize("method", ["from_vec", "from_u64"])
def test_address_queries_keep_the_actual_spirv_conversion(features, method):
    feature = features["AccelerationStructure::" + method]
    native = probes.build(feature, "rust")
    crossgl = probes.build(feature, "crossgl")
    for source in (
        native.source,
        runner.translate(native.source, native.suffix, "rust", "rust"),
        runner.translate(crossgl.source, crossgl.suffix, "rust", "cgl"),
    ):
        assembly = execution.as_spirv("rust", source)
        (handle,) = re.findall(
            r"(%\w+) = OpConvertUToAccelerationStructureKHR ", assembly
        )
        (query,) = re.findall(rf"OpRayQueryInitializeKHR (%\w+) {handle} ", assembly)
        assert re.search(rf"OpRayQueryProceedKHR %\w+ {query}\b", assembly)


def test_methods_are_called_on_their_receiver_and_a_constructor_by_its_path(features):
    assert features["RayQuery::proceed"].spelling == "unsafe .proceed"
    assert features["AccelerationStructure::from_u64"].spelling == (
        "unsafe spirv_std::ray_tracing::AccelerationStructure::from_u64"
    )
    trace = features["AccelerationStructure::trace_ray"]
    assert trace.stage == "closest-hit"
    assert trace.signature.params[0].type.opaque == "AccelerationStructure"
    assert trace.signature.params[-1].type.opaque == "udt"
    assert trace.signature.params[-1].direction == "inout"


def test_ray_query_probes_make_the_query_with_spirv_std_macro(features):
    native = probes.build(features["RayQuery::get_candidate_intersection_type"], "rust")
    source = native.source
    assert source.startswith("#![no_std]\n#![feature(asm_experimental_arch)]\n")
    assert "use spirv_std::ray_tracing::RayQuery;" in source
    assert "    spirv_std::ray_query!(let mut a0);" in source
    assert (
        "let r: u32 = (unsafe { a0.get_candidate_intersection_type() }) as u32;"
        in source
    )
    crossgl = probes.build(
        features["RayQuery::get_candidate_intersection_type"], "crossgl"
    ).source
    assert "RayQuery<RAY_FLAG_NONE> a0;" in crossgl
    assert "uint r = a0.CandidateType();" in crossgl


@pytest.mark.parametrize(
    ("intersection", "operand"), [("candidate", 0), ("committed", 1)]
)
def test_object_to_world_reads_the_same_translation_column(intersection, operand):
    from tools.coverage.runner import translate

    # Only change the fixture's object-to-world method and its intersection constant.
    before, method = RAY_TRACING.split("get_committed_intersection_object_to_world")
    name = f"get_{intersection}_intersection_object_to_world"
    method = method.replace("OpConstant %u32 1", f"OpConstant %u32 {operand}", 1)
    found = {f.name: f for f in ray_query.parse(before + name + method)}
    feature = found[f"RayQuery::{name}"]
    native = probes.build(feature, "rust").source
    assert f"let r: Vec3 = (unsafe {{ a0.{name}() }}).w_axis;" in native
    crossgl = probes.build(feature, "crossgl").source
    assert f"vec3 r = a0.{intersection.title()}ObjectToWorld()[3];" in crossgl
    assert "mat3x4" not in crossgl
    generated = translate(crossgl, ".cgl", "rust", "cgl")
    assert f"let r: Vec3 = (unsafe {{ a0.{name}() }}).w_axis;" in generated
    assert "ObjectToWorld" not in probes.build(feature, "crossgl", baseline=True).source


def test_ray_query_results_no_buffer_holds_are_read_as_values(features):
    positions = probes.build(
        features["RayQuery::get_intersection_triangle_vertex_positions"], "rust"
    ).source
    assert (
        "let r: Vec3 = (unsafe { a0.get_intersection_triangle_vertex_positions() })[0];"
        in positions
    )
    crossgl = probes.build(
        features["RayQuery::get_intersection_triangle_vertex_positions"], "crossgl"
    ).source
    assert "vec3 a1[3];\n" in crossgl
    assert "a0.CandidateTriangleVertexPositions(a1);" in crossgl


def test_initialize_takes_an_acceleration_structure_and_a_ray(features):
    initialize = features["RayQuery::initialize"]
    native = probes.build(initialize, "rust").source
    assert "use spirv_std::ray_tracing::AccelerationStructure;" in native
    assert (
        "#[spirv(descriptor_set = 0, binding = 8)] u0: &AccelerationStructure,"
        in native
    )
    assert (
        "unsafe { a0.initialize(u0, spirv_std::ray_tracing::RayFlags::from_bits_retain(a2), a3, a4, a5, a6, a7) };"
        in native
    )
    crossgl = probes.build(initialize, "crossgl").source
    assert "uniform accelerationStructureEXT u0;" in crossgl
    assert "a4.Origin = " in crossgl
    assert "a0.TraceRayInline(u0, a2, a3, a4);" in crossgl


def test_trace_ray_passes_the_closest_hit_shader_payload(features):
    trace = features["AccelerationStructure::trace_ray"]
    native = probes.build(trace, "rust").source
    assert "#[spirv(closest_hit)]" in native
    assert "#[spirv(incoming_ray_payload)] payload: &mut Payload," in native
    assert (
        "u0.trace_ray(spirv_std::ray_tracing::RayFlags::from_bits_retain(a1)," in native
    )
    assert native.rstrip().endswith("a9, payload) };\n    outp[i] = 0;\n}")
    crossgl = probes.build(trace, "crossgl").source
    assert "TraceRay(u0, a1, a2, a3, a4, a5, a6, payload);" in crossgl


def test_rust_gpu_enables_ray_queries_and_their_vertex_positions():
    assert {"RayQueryKHR", "RayQueryPositionFetchKHR"} <= set(rustgpu.CAPABILITIES)
    assert {"SPV_KHR_ray_query", "SPV_KHR_ray_tracing_position_fetch"} <= set(
        rustgpu.EXTENSIONS
    )


@pytest.mark.skipif(
    not validators.available("rust"), reason="rust-gpu is not installed"
)
def test_ray_tracing_probes_compile_with_rust_gpu(features):
    for feature in features.values():
        probe = probes.build(feature, "rust")
        verdict = validators.validate(
            "rust", probe.source, feature.stage, entry=probe.entry
        )
        assert verdict.accepted, (feature.name, verdict.log)
