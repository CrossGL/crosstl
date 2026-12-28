import pytest

from tools.coverage import decorations, lowering, validators
from tools.coverage.model import Feature

SAMPLE = Feature(
    "glsl",
    "graphics",
    "sample-interpolation",
    None,
    group="Decoration.Sample Capability.SampleRateShading",
    stage="fragment",
)
DEPTH = Feature(
    "hlsl",
    "graphics",
    "fragment-depth",
    None,
    group="BuiltIn.FragDepth",
    stage="fragment",
)
DECORATED = (
    "OpCapability Shader\nOpCapability SampleRateShading\n"
    "OpDecorate %uv Location 0\nOpDecorate %uv Sample\n"
)


def test_a_translation_must_keep_each_anchor_of_its_graphics_feature():
    assert decorations.lost(SAMPLE, "spirv", DECORATED) == ""
    assert decorations.lost(SAMPLE, "spirv", DECORATED.replace("Sample\n", "\n")) == (
        "the translation loses Decoration.Sample"
    )
    assert decorations.lost(SAMPLE, "spirv", "OpDecorate %uv Location 0\n") == (
        "the translation loses Decoration.Sample, Capability.SampleRateShading"
    )
    # A decoration may sit on a member of the interface block, and a capability name is matched whole.
    member = "OpCapability SampleRateShading\nOpMemberDecorate %Input 0 Sample\n"
    assert decorations.lost(SAMPLE, "spirv", member) == ""
    assert decorations.lost(
        SAMPLE, "spirv", member.replace(" 0 Sample", " 0 SampleX")
    ) == ("the translation loses Decoration.Sample")
    assert (
        decorations.lost(DEPTH, "spirv", "OpDecorate %depth BuiltIn FragDepth\n") == ""
    )
    assert decorations.lost(DEPTH, "spirv", "OpDecorate %depth Location 1\n") == (
        "the translation loses BuiltIn.FragDepth"
    )


def test_only_graphics_compute_and_resource_features_are_checked():
    loop = Feature("glsl", "control-flow", "for-loop", None, group="OpLoopMerge")
    shift = Feature("glsl", "operator", "vector-shift", None, group="Decoration.Flat")
    assert decorations.lost(loop, "spirv", "") == ""
    assert decorations.lost(shift, "spirv", "") == ""
    # Workgroup memory and barriers are instructions and storage classes, which only running the probe checks.
    shared = Feature(
        "glsl",
        "compute",
        "shared-memory",
        None,
        group="StorageClass.Workgroup OpControlBarrier",
    )
    assert decorations.lost(shared, "spirv", "") == ""
    # A resource keeps only the shape of its image; its buffer decorations are left to running the probe.
    buffer = Feature(
        "glsl",
        "resource",
        "read-only-buffer",
        None,
        group="StorageClass.StorageBuffer Decoration.NonWritable",
    )
    assert decorations.lost(buffer, "spirv", "") == ""


def _texture(name, group):
    return Feature("glsl", "resource", name, None, group=f"OpTypeImage {group}")


def test_a_texture_translation_must_keep_the_shape_of_its_image():
    cube = _texture("texture-cube", "Dim.Cube")
    array = _texture("texture-cube-array", "Dim.Cube")
    line = "%type_cube_image = OpTypeImage %float Cube 2 {arrayed} 0 1 Unknown\n"
    assert decorations.lost(cube, "spirv", line.format(arrayed=0)) == ""
    assert decorations.lost(array, "spirv", line.format(arrayed=1)) == ""
    # An array texture must stay arrayed, and a single texture must not become one.
    assert decorations.lost(array, "spirv", line.format(arrayed=0)) == (
        "the translation loses Dim.Cube"
    )
    assert decorations.lost(cube, "spirv", line.format(arrayed=1)) == (
        "the translation loses Dim.Cube"
    )
    flat = "%7 = OpTypeImage %float 2D 0 0 0 1 Unknown\n"
    assert decorations.lost(cube, "spirv", flat) == "the translation loses Dim.Cube"
    line1d = "OpCapability Sampled1D\n%5 = OpTypeImage %float 1D 0 0 0 1 Unknown\n"
    texture1d = _texture("texture-1d", "Dim.1D Capability.Sampled1D")
    assert decorations.lost(texture1d, "spirv", line1d) == ""
    assert decorations.lost(texture1d, "spirv", line1d.split("\n", 1)[1]) == (
        "the translation loses Capability.Sampled1D"
    )


def test_a_metal_texture_translation_keeps_the_air_type_of_its_shape(monkeypatch):
    air = {"source": ""}
    monkeypatch.setattr(validators, "air", lambda source: air["source"])
    array = _texture("texture-2d-array", "Dim.2D")
    air["source"] = "%struct._texture_2d_array_t = type opaque\n"
    assert decorations.lost(array, "metal", "kernel") == ""
    air["source"] = "%struct._texture_2d_t = type opaque\n"
    assert decorations.lost(array, "metal", "kernel") == (
        "the translation loses Dim.2D"
    )
    # A capability has no AIR type, so a 1D texture is checked for its shape only.
    texture1d = _texture("texture-1d", "Dim.1D Capability.Sampled1D")
    air["source"] = "%struct._texture_1d_t = type opaque\n"
    assert decorations.lost(texture1d, "metal", "kernel") == ""


@pytest.mark.skipif(not validators.command("metal"), reason="Metal is not installed")
@pytest.mark.parametrize(
    ("texture", "read", "air"),
    [
        (
            "texturecube<float>",
            "tex.sample(smp, float3(fin[0]), level(0.0))",
            "texture_cube",
        ),
        (
            "texturecube_array<float>",
            "tex.sample(smp, float3(fin[0]), 1, level(0.0))",
            "texture_cube_array",
        ),
        ("texture_buffer<float>", "tex.read(0u)", "texture_buffer_1d"),
    ],
)
def test_the_metal_compiler_names_each_texture_shape_in_air(texture, read, air):
    source = (
        "#include <metal_stdlib>\nusing namespace metal;\n"
        f"kernel void probe(device float* fin [[buffer(0)]], {texture} tex [[texture(0)]],\n"
        "                  sampler smp [[sampler(0)]]) {\n"
        f"    fin[0] = {read}.x;\n}}\n"
    )
    assert f"%struct._{air}_t = type opaque" in validators.air(source)


def _compute(name, group):
    return Feature("glsl", "compute", name, None, group=group)


def test_a_compute_translation_must_keep_its_built_in():
    # One invocation per workgroup makes the lane index 0, so only the decoration tells it from a constant.
    lane = _compute("subgroup-invocation-id", "BuiltIn.SubgroupLocalInvocationId")
    decorated = (
        "OpDecorate %gl_SubgroupInvocationID BuiltIn SubgroupLocalInvocationId\n"
    )
    assert decorations.lost(lane, "spirv", decorated) == ""
    assert decorations.lost(lane, "spirv", "%float_0 = OpConstant %float 0\n") == (
        "the translation loses BuiltIn.SubgroupLocalInvocationId"
    )


@pytest.mark.parametrize(
    "name, builtin, operand, air",
    [
        (
            "local-invocation-index",
            "LocalInvocationIndex",
            "LocalInvocationId",
            "air.thread_position_in_threadgroup",
        ),
        ("num-subgroups", "NumSubgroups", "SubgroupSize", "air.threads_per_simdgroup"),
    ],
)
def test_mojo_keeps_the_input_to_a_computed_built_in(
    monkeypatch, name, builtin, operand, air
):
    monkeypatch.setattr(validators, "air", lambda source: source)
    feature = _compute(name, f"BuiltIn.{builtin}")
    missing = f"the translation loses BuiltIn.{builtin}"
    computed = f"OpDecorate %input BuiltIn {operand}\n"
    direct = f"OpDecorate %result BuiltIn {builtin}\n"
    assert decorations.lost(feature, "spirv", computed, imported="mojo") == ""
    assert decorations.lost(feature, "spirv", direct, imported="mojo") == ""
    assert decorations.lost(feature, "spirv", computed, imported="metal") == missing
    assert (
        decorations.lost(
            feature, "spirv", "%zero = OpConstant %uint 0\n", imported="mojo"
        )
        == missing
    )
    assert decorations.lost(feature, "metal", f'!"{air}"', imported="mojo") == ""
    assert (
        decorations.lost(
            feature, "metal", '!"air.thread_position_in_grid"', imported="mojo"
        )
        == missing
    )


def test_a_translation_from_cuda_or_hip_need_not_keep_a_built_in_they_compute():
    # CUDA has no variable for the lane index, so its probe computes it from threadIdx and warpSize; HIP reads
    # __lane_id(), so its translation keeps the built-in.
    lane = _compute("subgroup-invocation-id", "BuiltIn.SubgroupLocalInvocationId")
    computed = "%uint_32 = OpConstant %uint 32\nOpUMod %uint %index %uint_32\n"
    assert decorations.lost(lane, "spirv", computed, imported="cuda") == ""
    assert decorations.lost(lane, "spirv", computed, imported="hip") == (
        "the translation loses BuiltIn.SubgroupLocalInvocationId"
    )
    for name, anchor in (
        ("local-invocation-index", "BuiltIn.LocalInvocationIndex"),
        ("num-subgroups", "BuiltIn.NumSubgroups"),
        ("subgroup-id", "BuiltIn.SubgroupId"),
    ):
        feature = _compute(name, anchor)
        for imported in ("cuda", "hip"):
            assert decorations.lost(feature, "spirv", computed, imported=imported) == ""
        assert decorations.lost(feature, "spirv", computed, imported="metal") == (
            f"the translation loses {anchor}"
        )


def test_a_translation_from_cuda_need_not_keep_the_warp_size_it_imports_as_32():
    # CUDA's warpSize is 32 on every compute capability, so the CUDA frontend imports it as that value; HIP's depends
    # on the device, so a translation from HIP keeps the subgroup size.
    size = _compute("subgroup-size", "BuiltIn.SubgroupSize")
    constant = "%float_32 = OpConstant %float 32\n"
    assert decorations.lost(size, "spirv", constant, imported="cuda") == ""
    for imported in ("hip", "metal"):
        assert decorations.lost(size, "spirv", constant, imported=imported) == (
            "the translation loses BuiltIn.SubgroupSize"
        )
    decorated = "OpDecorate %gl_SubgroupSize BuiltIn SubgroupSize\n"
    assert decorations.lost(size, "spirv", decorated, imported="hip") == ""


def test_a_constant_built_in_may_be_written_as_its_value(monkeypatch):
    size = _compute("workgroup-size", "BuiltIn.WorkgroupSize")
    monkeypatch.setattr(lowering, "can_lower", lambda language: True)
    monkeypatch.setattr(
        lowering,
        "lower",
        lambda *args, **kwargs: ("%uint_1 = OpConstant %uint 1\n", ""),
    )
    assert decorations.lost(size, "slang", "outp[i] = float(WorkgroupSize().x);") == ""
    assert decorations.lost(size, "spirv", "%uint_1 = OpConstant %uint 1\n") == ""


def test_a_language_without_the_feature_only_validates_its_translation():
    # HLSL has no workgroup count, so the HLSL that CrossTL writes for an OpenCL C probe cannot keep one.
    count = _compute("num-workgroups", "BuiltIn.NumWorkgroups")
    assert decorations.lost(count, "hlsl", "outp[i] = float(_num_groups.x);") == ""
    assert decorations.lost(count, "spirv", "%uint_1 = OpConstant %uint 1\n") == (
        "the translation loses BuiltIn.NumWorkgroups"
    )


def test_a_metal_compute_translation_keeps_the_air_of_its_built_in(monkeypatch):
    monkeypatch.setattr(validators, "air", lambda source: source)
    groups = _compute("num-subgroups", "BuiltIn.NumSubgroups")
    assert (
        decorations.lost(groups, "metal", '!{!"air.simdgroups_per_threadgroup"}') == ""
    )
    assert decorations.lost(groups, "metal", '!{!"air.thread_position_in_grid"}') == (
        "the translation loses BuiltIn.NumSubgroups"
    )


@pytest.mark.skipif(not validators.command("metal"), reason="Metal is not installed")
def test_the_metal_compiler_records_the_subgroup_attributes_in_air():
    source = (
        "#include <metal_stdlib>\nusing namespace metal;\n"
        "kernel void probe(device float* outp [[buffer(0)]], uint lane [[thread_index_in_simdgroup]]) {\n"
        "    outp[0] = float(lane);\n}\n"
    )
    lane = _compute("subgroup-invocation-id", "BuiltIn.SubgroupLocalInvocationId")
    assert decorations.lost(lane, "metal", source) == ""
    assert decorations.lost(
        lane,
        "metal",
        source.replace(
            "lane [[thread_index_in_simdgroup]]", "lane [[thread_index_in_threadgroup]]"
        ),
    ) == ("the translation loses BuiltIn.SubgroupLocalInvocationId")


def test_a_translation_is_lowered_with_its_entry_point_and_automatic_locations(
    monkeypatch,
):
    calls = []

    def lower(language, source, entry, stage, **options):
        calls.append((language, entry, stage, options))
        return "OpDecorate %depth BuiltIn FragDepth\n", ""

    monkeypatch.setattr(lowering, "can_lower", lambda language: True)
    monkeypatch.setattr(lowering, "lower", lower)
    hlsl = "struct Out { float d : SV_Depth; };\nOut PSMain() { Out o; o.d = 0.5; return o; }\n"
    assert decorations.lost(DEPTH, "hlsl", hlsl) == ""
    assert calls == [
        ("hlsl", "PSMain", "fragment", {"raw_ids": False, "auto_locations": True})
    ]


@pytest.mark.parametrize(
    "can_lower, lowered", [(False, ("", "")), (True, ("", "error: no location"))]
)
def test_a_translation_that_cannot_be_lowered_is_left_to_its_validator(
    monkeypatch, can_lower, lowered
):
    monkeypatch.setattr(lowering, "can_lower", lambda language: can_lower)
    monkeypatch.setattr(lowering, "lower", lambda *args, **kwargs: lowered)
    assert decorations.lost(DEPTH, "hlsl", "float PSMain() : SV_Depth;") == ""


def test_opengl_glsl_is_lowered_with_the_vulkan_names_of_the_vertex_and_instance_index():
    source = "gl_Position = vec4(float(gl_VertexID + gl_InstanceID), 0.0, 0.0, 1.0);"
    assert lowering.vulkan_glsl(source) == (
        "gl_Position = vec4(float(gl_VertexIndex + gl_InstanceIndex), 0.0, 0.0, 1.0);"
    )
    assert lowering.vulkan_glsl("int gl_VertexIDs;") == "int gl_VertexIDs;"


@pytest.mark.skipif(not lowering.can_lower("glsl"), reason="glslang is not installed")
def test_glslang_lowers_an_opengl_vertex_index_read():
    source = (
        "#version 460\nlayout(location = 0) in vec4 position;\nvoid main() {\n"
        "    gl_Position = position + vec4(float(gl_VertexID), 0.0, 0.0, 0.0);\n}\n"
    )
    assembly, log = lowering.lower("glsl", source, stage="vertex", raw_ids=False)
    assert "BuiltIn VertexIndex" in assembly, log


INVARIANT = Feature(
    "metal",
    "graphics",
    "invariant-position",
    None,
    group="Decoration.Invariant",
    stage="vertex",
)


def test_a_metal_translation_must_keep_the_air_attribute_of_each_anchor(monkeypatch):
    air = {"source": ""}
    monkeypatch.setattr(validators, "air", lambda source: air["source"])
    # Without the Metal compiler the translation is only validated.
    assert decorations.lost(INVARIANT, "metal", "vertex") == ""
    air["source"] = '!5 = !{i32 0, !"air.position", !"air.invariant"}\n'
    assert decorations.lost(INVARIANT, "metal", "vertex") == ""
    air["source"] = '!5 = !{i32 0, !"air.position"}\n'
    assert decorations.lost(INVARIANT, "metal", "vertex") == (
        "the translation loses Decoration.Invariant"
    )
    # A capability has no Metal attribute, so only the decoration is checked.
    air["source"] = '!7 = !{i32 1, !"air.sample", !"air.perspective"}\n'
    assert decorations.lost(SAMPLE, "metal", "fragment") == ""
    air["source"] = '!7 = !{i32 1, !"air.sampler"}\n'
    assert decorations.lost(SAMPLE, "metal", "fragment") == (
        "the translation loses Decoration.Sample"
    )


def test_a_metal_coverage_mask_input_has_its_own_air_attribute(monkeypatch):
    # AIR names the coverage mask a fragment function reads apart from the one it writes.
    mask = {
        name: Feature(
            "glsl", "graphics", name, None, group="BuiltIn.SampleMask", stage="fragment"
        )
        for name in ("sample-mask-input", "sample-mask")
    }
    monkeypatch.setattr(validators, "air", lambda source: source)
    read = '!9 = !{i32 1, !"air.sample_mask_in"}\n'
    written = '!9 = !{!"air.sample_mask"}\n'
    assert decorations.lost(mask["sample-mask-input"], "metal", read) == ""
    assert decorations.lost(mask["sample-mask"], "metal", written) == ""
    assert decorations.lost(mask["sample-mask-input"], "metal", written) == (
        "the translation loses BuiltIn.SampleMask"
    )


def test_a_webgl_translation_is_lowered_as_glsl_es_3_10(monkeypatch):
    calls = []

    def lower(language, source, entry, stage, **options):
        calls.append((language, source.splitlines()[0], stage))
        return "OpMemberDecorate %gl_PerVertex 0 Invariant\n", ""

    monkeypatch.setattr(lowering, "can_lower", lambda language: language == "glsl")
    monkeypatch.setattr(lowering, "lower", lower)
    webgl = "#version 300 es\ninvariant gl_Position;\nvoid main() {}\n"
    assert decorations.lost(INVARIANT, "webgl", webgl) == ""
    assert calls == [("glsl", "#version 310 es", "vertex")]


@pytest.mark.skipif(not validators.command("metal"), reason="Metal is not installed")
def test_the_metal_compiler_records_the_invariant_attribute_in_air():
    source = (
        "#include <metal_stdlib>\nusing namespace metal;\n"
        "struct Out { float4 position [[position, invariant]]; };\n"
        "vertex Out probe() { Out out; out.position = float4(1.0); return out; }\n"
    )
    assert decorations.lost(INVARIANT, "metal", source) == ""
    assert decorations.lost(INVARIANT, "metal", source.replace(", invariant", "")) == (
        "the translation loses Decoration.Invariant"
    )


@pytest.mark.skipif(not lowering.can_lower("glsl"), reason="glslang is not installed")
def test_glslang_lowers_a_glsl_es_3_00_vertex_shader():
    source = (
        "#version 300 es\ninvariant gl_Position;\nin vec4 position;\n"
        "void main() {\n    gl_Position = position + vec4(float(gl_VertexID));\n}\n"
    )
    assert decorations.lost(INVARIANT, "webgl", source) == ""
    assert decorations.lost(
        INVARIANT, "webgl", source.replace("invariant gl_Position;\n", "")
    ) == ("the translation loses Decoration.Invariant")


DEVICE_GLOBAL = Feature(
    "opencl", "type", "device-global", None, group="StorageClass.CrossWorkgroup"
)
COPY_LOSS = (
    "the translation loses StorageClass.CrossWorkgroup: it keeps a copy of the shared array per invocation or "
    "per workgroup"
)


@pytest.mark.parametrize(
    "storage, kept",
    [
        ("Private", False),
        ("Function", False),
        ("Workgroup", False),
        ("StorageBuffer", True),
        ("CrossWorkgroup", True),
    ],
)
def test_a_device_global_must_stay_shared_by_every_invocation(storage, kept):
    # Each invocation of the probe touches only its own element, so a copy per invocation or per workgroup computes
    # what the probe computes; only the storage of the array shows that it is no longer shared.
    assembly = f"%acc = OpVariable %_ptr_{storage}__arr_float_uint_64 {storage}\n"
    assert decorations.lost(DEVICE_GLOBAL, "spirv", assembly) == (
        "" if kept else COPY_LOSS
    )


def test_a_cuda_or_hip_device_global_must_stay_a_program_scope_device_variable():
    shared = (
        "__device__ float acc[64] = {1.0f, 2.0f, 4.0f};\n__global__ void probe() {}"
    )
    local = "__global__ void probe(float* outp) {\n    float acc[64] = {1.0f};\n}"
    for language in ("cuda", "hip"):
        feature = Feature(
            language, "type", "device-global", None, group="StorageClass.CrossWorkgroup"
        )
        assert decorations.lost(feature, language, shared) == ""
        assert decorations.lost(feature, language, "static " + shared) == ""
        assert decorations.lost(feature, language, local) == COPY_LOSS
        # Without __device__ a program-scope array lives on the host.
        assert decorations.lost(feature, language, shared[len("__device__ ") :]) == (
            COPY_LOSS
        )


def test_other_features_are_not_checked_for_a_shared_array():
    union = Feature("opencl", "type", "union", None, group="OpTypeStruct")
    assembly = "%acc = OpVariable %_ptr_Private__arr_float_uint_64 Private\n"
    assert decorations.lost(union, "spirv", assembly) == ""


_GLSL_DEVICE_GLOBAL = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) readonly buffer In { float fin[]; };
layout(std430, binding = 1) buffer Out { float outp[]; };
{declaration}
void main() {
    uint i = gl_GlobalInvocationID.x;
    acc[i & 63u] = acc[i & 63u] * 2.0 + fin[i];
    outp[i] = acc[i & 63u];
}
"""


@pytest.mark.skipif(not lowering.can_lower("glsl"), reason="glslang is not installed")
@pytest.mark.parametrize(
    "declaration, kept",
    [
        ("float acc[64];", False),
        ("shared float acc[64];", False),
        ("layout(std430, binding = 2) buffer Acc { float acc[64]; };", True),
    ],
)
def test_glslang_shows_a_private_or_workgroup_copy_of_a_device_global(
    declaration, kept
):
    source = _GLSL_DEVICE_GLOBAL.replace("{declaration}", declaration)
    assert decorations.lost(DEVICE_GLOBAL, "glsl", source) == (
        "" if kept else COPY_LOSS
    )


@pytest.mark.parametrize("array", ["acc", "cgl_device_4_main_acc"])
def test_opencl_device_global_is_a_program_array_and_not_a_kernel_argument(array):
    declaration = f"__global float {array}[64]"
    for suffix in (";", " = {1.f};"):
        assert decorations.lost(DEVICE_GLOBAL, "opencl", declaration + suffix) == ""
    for code in (
        f"kernel void probe(\n{declaration}\n) {{}}",
        f"kernel void probe() {{\nfloat {array}[64];\n}}",
        f"__global float {array}[16];",
        f"__constant float {array}[64] = {{0}};",
    ):
        assert decorations.lost(DEVICE_GLOBAL, "opencl", code) == COPY_LOSS
