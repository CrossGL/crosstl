"""Whether a translated graphics, compute or texture probe keeps the decorations, built-ins, capabilities, execution
modes and image shapes its feature is anchored to.

A graphics probe is validated but never run, so a translation that drops an interpolation qualifier or a built-in
still validates. A compute probe runs with one invocation per workgroup, so a translation that writes a constant in
place of a built-in such as the subgroup invocation index computes what the native probe computes. A translation that
samples a 2D texture where its probe samples a cube or an array texture can still validate, since HLSL truncates the
extra coordinate. Where the target language compiles to SPIR-V, the translation is lowered with the language's
reference compiler and must keep every ``Decoration``, ``BuiltIn``, ``Capability`` and ``ExecutionMode`` anchor of its
feature, the task-payload storage a mesh stage reads, and the storage and calls through which a ray-tracing stage
hands data to another, as each native probe does, except the anchors in
:data:`FOLDED`. A resource feature keeps only its image's
``Dim`` anchor, arrayed when the feature's name ends in ``-array`` and the element of an array of textures when it
begins with ``array-of-`` (:data:`ELEMENTS`), the capability that shape needs, its ``ImageFormat``, a sampler
declared apart from its textures, its push-constant storage and a descriptor set other than the first. GLSL ES 3.00
is lowered as GLSL ES 3.10, the first version glslang compiles for Vulkan. Metal compiles to AIR instead, where a
translation must keep the attribute of each anchor (:data:`AIR`), the call, metadata or qualifier that stands for it
(:data:`AIR_PATTERNS`), or the texture type of its shape (:data:`AIR_TEXTURES`). An anchor the compiler resolves
before it writes SPIR-V is checked in the translation's own declarations instead (:data:`SOURCE`). A translation that
its validator accepts but its compiler does not lower here is only validated.
"""

from __future__ import annotations

import re

from . import lowering, validators
from .features.opencl import DEFAULT_ATOMICS
from .model import (
    OPENCL_EVENT_FUNCTIONS,
    OPENCL_FENCE_ARGUMENTS,
    OPENCL_PIPE_FUNCTIONS,
    OPENCL_POINTER_FUNCTIONS,
    Feature,
)
from .opencl_enqueue import ENQUEUE_SIGNATURES, missing_enqueue_step
from .templates import ABSENT, TEMPLATES

_PATTERNS = {
    "Decoration": r"^\s*Op(?:Member)?Decorate %\w+(?: \d+)? {name}\b",
    "BuiltIn": r"^\s*Op(?:Member)?Decorate %\w+(?: \d+)? BuiltIn {name}\b",
    "Capability": r"^\s*OpCapability {name}\b",
    "ExecutionMode": r"^\s*OpExecutionMode %\w+ {name}\b",
    # An image type's dimension and, after its depth operand, whether it is arrayed.
    "Dim": r"^\s*%\w+ = OpTypeImage %\w+ {name} \d+ {arrayed}\b",
    # A storage image's texel format, the last operand of its type before the access qualifier.
    "ImageFormat": r"^\s*%\w+ = OpTypeImage %\w+ \w+ \d+ \d+ \d+ \d+ {name}\b",
}
_IMAGE_KINDS = frozenset({"Dim", "Capability", "ImageFormat"})
# The instructions that stand for an anchor as well: whether an invocation is a helper is the ``HelperInvocation``
# built-in or, with SPV_EXT_demote_to_helper_invocation, ``OpIsHelperInvocationEXT``, which DXC and slangc emit for
# ``IsHelperLane()``.
_INSTRUCTIONS = {"BuiltIn.HelperInvocation": r"^\s*%\w+ = OpIsHelperInvocationEXT\b"}
# The anchors whose operand must differ from the default as well: glslang, DXC and slangc write ``Invocations 1``
# for every geometry stage, so a translation keeps an instanced stage only with more than one invocation. Every
# tessellation stage decorates its levels ``Patch``, so a translation keeps a per-patch value only when a variable
# with a ``Location`` is ``Patch`` too.
_OPERANDS = {
    "ExecutionMode.Invocations": r"^\s*OpExecutionMode %\w+ Invocations (?!1\b)\d+\b",
    # A mesh stage that reads its task payload declares a variable in task-payload storage.
    "StorageClass.TaskPayloadWorkgroupEXT": (
        r"^\s*%\w+ = OpVariable %\w+ TaskPayloadWorkgroupEXT\b"
    ),
    "Decoration.Patch": (
        r"^\s*OpDecorate (%\w+) Patch\b[\s\S]*^\s*OpDecorate \1 Location\b"
        r"|^\s*OpDecorate (%\w+) Location\b[\s\S]*^\s*OpDecorate \2 Patch\b"
    ),
    # A ray-tracing stage that hands a payload or callable data to another stage, or reads its shader record,
    # declares a variable in that storage class, and calls the instruction that hands the data over. SPIR-V gives
    # these storage classes and OpReportIntersectionKHR the values of their SPV_NV_ray_tracing forerunners, whose
    # names a disassembler built from an older grammar prints.
    **{
        f"StorageClass.{name}KHR": rf"^\s*%\w+ = OpVariable %\w+ {name}(?:KHR|NV)\b"
        for name in ("RayPayload", "CallableData", "ShaderRecordBuffer")
    },
    # A fragment stage whose accesses are ordered opens its interlocked region.
    "OpBeginInvocationInterlockEXT": r"^\s*OpBeginInvocationInterlockEXT\b",
    "OpTraceRayKHR": r"^\s*OpTraceRayKHR\b",
    "OpExecuteCallableKHR": r"^\s*OpExecuteCallableKHR\b",
    "OpReportIntersectionKHR": r"^\s*%\w+ = OpReportIntersection(?:KHR|NV)\b",
    # Attributes an intersection stage reports, or a hit stage reads in place of the triangle's barycentrics, are a
    # structure in hit-attribute storage.
    "StorageClass.HitAttributeKHR": (
        r"^\s*(%\w+) = OpTypeStruct\b[\s\S]*"
        r"^\s*%\w+ = OpTypePointer HitAttribute(?:KHR|NV) \1\s*$"
    ),
    # Push constants are a variable in push-constant storage, and a block bound past the first descriptor set is
    # decorated with that set.
    "StorageClass.PushConstant": r"^\s*%\w+ = OpVariable %\w+ PushConstant\b",
    "Decoration.DescriptorSet": r"^\s*OpDecorate %\w+ DescriptorSet (?!0\b)\d+\b",
    # Textures that share a sampler declare it apart from them.
    "OpTypeSampler": r"^\s*%\w+ = OpTypeSampler\b",
}

# The enumerants SPIR-V shares with an earlier NV extension under one value, which a disassembler built from an older
# grammar names by their NV spelling: ``OutputLinesEXT`` is also ``OutputLinesNV``.
_ALIASES = {"OutputLinesEXT": "OutputLinesNV", "PerPrimitiveEXT": "PerPrimitiveNV"}

# The metadata the Metal compiler writes in AIR for the attribute that carries each anchor: ``[[flat]]`` becomes
# ``!"air.flat"`` and ``[[vertex_id]]`` ``!"air.vertex_id"``. A fragment function's ``[[position]]`` input is the
# fragment coordinate, ``[[color(n)]]`` is a render target at a location, and an argument in a ``raster_order_group``
# is ordered as the pixel-interlocked accesses of SPIR-V are. A capability has no attribute, so a
# Metal translation is not checked for one.
AIR = {
    "BuiltIn.FragCoord": "air.position",
    "BuiltIn.FrontFacing": "air.front_facing",
    "BuiltIn.FragDepth": "air.depth",
    "BuiltIn.VertexIndex": "air.vertex_id",
    "BuiltIn.InstanceIndex": "air.instance_id",
    "BuiltIn.PointSize": "air.point_size",
    "BuiltIn.ClipDistance": "air.clip_distance",
    "BuiltIn.PrimitiveId": "air.primitive_id",
    "BuiltIn.SampleId": "air.sample_id",
    "BuiltIn.SampleMask": "air.sample_mask",
    "BuiltIn.Layer": "air.render_target_array_index",
    "BuiltIn.ViewportIndex": "air.viewport_array_index",
    "BuiltIn.PointCoord": "air.point_coord",
    "Decoration.Flat": "air.flat",
    "Decoration.NoPerspective": "air.no_perspective",
    "Decoration.Centroid": "air.centroid",
    "Decoration.Sample": "air.sample",
    "Decoration.Invariant": "air.invariant",
    "Decoration.Location": "air.render_target",
    "ExecutionMode.EarlyFragmentTests": "early_fragment_tests",
    "ExecutionMode.DepthGreater": "air.greater",
    "ExecutionMode.PixelInterlockOrderedEXT": "air.raster_order_group",
    "BuiltIn.BaseVertex": "air.base_vertex",
    "BuiltIn.BaseInstance": "air.base_instance",
    "BuiltIn.GlobalInvocationId": "air.thread_position_in_grid",
    "BuiltIn.LocalInvocationId": "air.thread_position_in_threadgroup",
    "BuiltIn.WorkgroupId": "air.threadgroup_position_in_grid",
    "BuiltIn.LocalInvocationIndex": "air.thread_index_in_threadgroup",
    "BuiltIn.NumWorkgroups": "air.threadgroups_per_grid",
    "BuiltIn.WorkgroupSize": "air.threads_per_threadgroup",
    "BuiltIn.SubgroupSize": "air.threads_per_simdgroup",
    "BuiltIn.SubgroupLocalInvocationId": "air.thread_index_in_simdgroup",
    "BuiltIn.NumSubgroups": "air.simdgroups_per_threadgroup",
    "BuiltIn.SubgroupId": "air.simdgroup_index_in_threadgroup",
    "BuiltIn.BaryCoordKHR": "air.barycentric_coord",
    "BuiltIn.ViewIndex": "air.amplification_id",
    "BuiltIn.FragStencilRefEXT": "air.stencil",
    "Decoration.Patch": "air.patch_input",
    "Decoration.PerPrimitiveEXT": "air.mesh_primitive_data",
    "BuiltIn.CullPrimitiveEXT": "air.primitive_culled",
    "StorageClass.TaskPayloadWorkgroupEXT": "air.payload",
}
# The attributes that AIR names apart when a fragment function reads them: a ``[[sample_mask]]`` input is
# ``!"air.sample_mask_in"``. A feature whose name ends in ``-input`` reads its built-in.
AIR_INPUTS = {"BuiltIn.SampleMask": "air.sample_mask_in"}
# The anchors that AIR carries otherwise than as an attribute, as patterns of its text: ``simd_is_helper_thread()``
# calls ``@air.simd_is_helper_thread``, each function constant is an entry of ``!air.function_constants``, a
# ``__restrict`` pointer is a ``noalias`` kernel argument, a ``volatile`` one is read and written with volatile loads
# and stores (``@air.store.device_coherent.volatile`` when it is also coherent), a ``coherent(device)`` one through
# the ``device_coherent`` intrinsics, a quad patch is named in the ``!"air.patch"`` metadata of its
# post-tessellation vertex function, and a mesh function's topology in its ``!"air.mesh_type_info"``. An array of textures of unknown length is an argument buffer: a structure type with a
# ``%"struct.metal::texture2d"`` member.
AIR_PATTERNS = {
    "BuiltIn.HelperInvocation": r"@air\.simd_is_helper_thread\(",
    "Decoration.SpecId": r"^!air\.function_constants = ",
    "Decoration.Restrict": r"^define [^\n]*\bnoalias\b",
    "Decoration.Volatile": (
        r"\b(?:load|store) volatile\b|@air\.(?:load|store)\.\w+\.volatile\."
    ),
    "Decoration.Coherent": r"@air\.\w+\.device_coherent\.",
    "ExecutionMode.Quads": r'!"air\.patch", !"quad"',
    "ExecutionMode.OutputPoints": r'!"air\.mesh_type_info",[^\n]*!"air\.point"\}',
    "ExecutionMode.OutputLinesEXT": r'!"air\.mesh_type_info",[^\n]*!"air\.line"\}',
    "Capability.RuntimeDescriptorArray": (
        r'^%struct\.\w+ = type \{[^\n]*%"struct\.metal::texture\w*"'
    ),
}
# An array of textures keeps its images as the elements of one array: ``Texture2D tex[2]`` is an ``OpTypeArray`` of
# images, ``sampler2D tex[2]`` one of sampled images, and Metal's ``array<texture2d<float>, 2>`` an AIR array of
# texture pointers, ``[2 x %struct._texture_2d_t addrspace(1)*]``.
ELEMENTS = (
    r"^\s*(%\w+) = OpTypeImage %\w+ {name} \d+ {arrayed}\b[\s\S]*^\s*(?:%\w+ = OpTypeArray \1\b"
    r"|(%\w+) = OpTypeSampledImage \1\s*$[\s\S]*^\s*%\w+ = OpTypeArray \2\b)"
)
AIR_ELEMENTS = r"\[\d+ x "
# The AIR type of a texture of each dimension: a ``texturecube`` argument is a ``%struct._texture_cube_t``, and an
# arrayed one a ``%struct._texture_cube_array_t``.
AIR_TEXTURES = {
    "Dim.1D": "texture_1d",
    "Dim.2D": "texture_2d",
    "Dim.3D": "texture_3d",
    "Dim.Cube": "texture_cube",
    "Dim.Buffer": "texture_buffer_1d",
}
# DXC writes every output of a geometry stage on stream 0 when it compiles HLSL to SPIR-V, and slangc cannot compile
# a second stream to SPIR-V at all, so an HLSL or Slang translation keeps its streams with a second stream parameter.
_STREAMS = r"\binout\s+PointStream\s*<[^>]*>\s*\w+\s*,[^)]*\binout\s+PointStream\s*<"
# slangc does not decorate a member of a patch-constant structure ``Patch`` unless it is a tessellation level, so a
# Slang translation keeps a per-patch value when the structure that holds the levels has a member with a user
# semantic.
_PATCH_VALUE = (
    r"\bstruct\s+\w+\s*\{(?=[^}]*\bSV_TessFactor\b)[^}]*:\s*(?!SV_)[A-Za-z_]\w*\s*;"
)
# The anchors a language's compiler resolves before it writes SPIR-V, with the declaration that keeps each one in the
# translation itself: naga replaces every pipeline-overridable constant with its value, so a WGSL translation keeps a
# specialization constant when it declares an ``override``. DXC gives a ``RWTexture2D<unorm float4>`` the ``Rgba32f``
# format unless ``[[vk::image_format("rgba8")]]`` names another, so an HLSL translation keeps an 8-bit normalized
# image with either.
_STREAM_ANCHORS = ("Decoration.Stream", "Capability.GeometryStreams")
SOURCE = {
    "wgsl": {"Decoration.SpecId": r"^\s*override\s+\w+"},
    "hlsl": {
        **dict.fromkeys(_STREAM_ANCHORS, _STREAMS),
        "ImageFormat.Rgba8": r'\bunorm\s+float4\b|\[\[vk::image_format\("rgba8"\)\]\]',
    },
    "slang": {
        **dict.fromkeys(_STREAM_ANCHORS, _STREAMS),
        "Decoration.Patch": _PATCH_VALUE,
    },
}
# The built-ins that are constants: GLSL defines ``gl_WorkGroupSize`` as the local size, so a translation may write
# the value itself, as slangc does for ``WorkgroupSize()``.
FOLDED = frozenset({"BuiltIn.WorkgroupSize"})
# The kinds of anchor a language leaves to the host, which a translation imported from it into another language
# cannot carry. No storage-image probe of these languages names an image format: the host gives an OpenCL C image its
# ``cl_image_format`` when it creates it, a Metal texture its ``MTLPixelFormat``, a CUDA or HIP surface the channel
# format of the array it is created on (``cudaCreateSurfaceObject``, ``hipCreateSurfaceObject``), and an HLSL
# ``RWTexture2D`` the format of the unordered-access view bound to it (``D3D12_UNORDERED_ACCESS_VIEW_DESC``); the
# kernel declares only the texel type. So the SPIR-V or HLSL CrossTL writes from such a probe is not checked for a
# format. A translation back into the probe's own language is, since it can spell what the probe spells.
_FORMAT = frozenset({"ImageFormat"})
HOSTED = dict.fromkeys(("opencl", "metal", "cuda", "hip", "hlsl"), _FORMAT)
# The built-ins a language has no variable for, or only a constant for, whose probes compute them from the built-ins
# it has, so no translation imported from them can carry the anchor. CUDA's built-in variables are ``gridDim``,
# ``blockIdx``, ``blockDim``, ``threadIdx`` and ``warpSize`` (CUDA C++ Programming Guide, "Built-in Variables"), so its
# probes compute the flattened thread index, the lane and warp indices and the number of warps
# (:mod:`.templates.subgroups`).
# HIP has the same variables and ``__lane_id()``, which its lane-index probe reads. CUDA's ``warpSize`` is a
# constant too: the warp size is 32 on every compute capability (CUDA C++ Programming Guide, "Compute Capabilities",
# "Technical Specifications per Compute Capability"), so the CUDA frontend imports it as the value 32, and a
# translation from CUDA keeps no subgroup-size built-in. HIP's ``warpSize`` depends on the device (32 or 64), and its
# translation keeps the built-in.
_FLATTENED = frozenset(
    {"BuiltIn.LocalInvocationIndex", "BuiltIn.NumSubgroups", "BuiltIn.SubgroupId"}
)
COMPUTED = {
    "cuda": _FLATTENED | {"BuiltIn.SubgroupLocalInvocationId", "BuiltIn.SubgroupSize"},
    "hip": _FLATTENED,
}
# The Mojo probes flatten thread_idx with block_dim and divide the block size by WARP_SIZE, rounding up.
# Unlike a folded constant, each calculation still needs a built-in that we can check.
_MOJO_INPUTS = {
    "BuiltIn.LocalInvocationIndex": "BuiltIn.LocalInvocationId",
    "BuiltIn.NumSubgroups": "BuiltIn.SubgroupSize",
}
# How :func:`lost` begins, which the bug issue for a translation that drops an anchor recognizes.
LOSES = "the translation loses"
# The anchor of the device-global probe (:mod:`.templates.memory`), whose ``float acc[64]`` every invocation shares.
# Each invocation reads and rewrites only its own element, so a translation that keeps a copy of the array per
# invocation (an HLSL or Slang ``static``, a GLSL or WGSL private global, a local) or per workgroup still compiles and
# computes what the probe computes. Compiled to SPIR-V, such a copy is a Private, Function or Workgroup variable of the
# array's type. CUDA and HIP compile to no SPIR-V here, and keep the shared array when they declare it ``__device__``
# at program scope: a local array compiles too, and a program-scope one without ``__device__`` lives on the host.
# A validated OpenCL C translation must keep the program-scope array too. A kernel argument of
# the same name would change the host interface and transfer ownership of the storage to the caller.
SHARED = "StorageClass.CrossWorkgroup"
_COPIES = r"=\s*OpVariable\s+%_ptr_(?:Private|Function|Workgroup)__arr_float_u?int_64(?:_\d+)?\s"
_DEVICE = r"^[ \t]*(?:static[ \t]+)?__device__[ \t][^;{}()]*\bacc[ \t]*\["
_SHARED_SOURCE = {
    "cuda": _DEVICE,
    "hip": _DEVICE,
    "opencl": (
        r"^[ \t]*(?:static[ \t]+)?(?:__)?global\s+float\s+(?:cgl_device_4_main_)?acc"
        r"\s*\[\s*64\s*\]\s*(?:;|=)"
    ),
}

_ESSL_300 = re.compile(r"\A(\s*#version\s+)300(\s+es\b)")


def _wanted(
    feature: Feature, language: str, imported: str = ""
) -> list[tuple[str, str]]:
    """The anchors of a graphics or compute ``feature`` that the compiled ``language`` shows, as ``(anchor,
    pattern)`` pairs."""
    if feature.category not in ("graphics", "compute", "resource"):
        return []
    # A language that cannot spell the feature has no native probe to match, as HLSL has no workgroup count for the
    # OpenCL C translations it carries, so its translation is only validated.
    if TEMPLATES.get(language, {}).get(feature.name) is ABSENT:
        return []
    # A resource keeps the shape of its image: the dimension, whether it is arrayed, and the capability the shape
    # needs. Its other anchors are the layouts and access of buffers, which running the probe compares.
    kinds = _IMAGE_KINDS if feature.category == "resource" else _PATTERNS
    arrayed = int(feature.name.endswith("-array"))
    elements = feature.name.startswith("array-of-")
    wanted = []
    for anchor in feature.group.split():
        kind, _, name = anchor.partition(".")
        if anchor in FOLDED or (kind not in kinds and anchor not in _OPERANDS):
            continue
        operand = _MOJO_INPUTS.get(anchor) if imported == "mojo" else None
        if language == "metal":
            air = AIR_INPUTS if feature.name.endswith("-input") else {}
            attribute = air.get(anchor, AIR.get(anchor))
            if attribute:
                pattern = rf'!"{re.escape(attribute)}"'
                if operand:
                    pattern += rf'|!"{re.escape(AIR[operand])}"'
                wanted.append((anchor, pattern))
            elif anchor in AIR_PATTERNS:
                wanted.append((anchor, AIR_PATTERNS[anchor]))
            elif anchor in AIR_TEXTURES:
                texture = AIR_TEXTURES[anchor] + ("_array" if arrayed else "")
                prefix = AIR_ELEMENTS if elements else ""
                wanted.append((anchor, rf"{prefix}%struct\._{texture}_t\b"))
        else:
            spelled = re.escape(name)
            if operand:
                spelled = f"(?:{spelled}|{operand.removeprefix('BuiltIn.')})"
            if name in _ALIASES:
                spelled = f"(?:{spelled}|{_ALIASES[name]})"
            pattern = _OPERANDS.get(anchor)
            if not pattern:
                shape = ELEMENTS if elements and kind == "Dim" else _PATTERNS[kind]
                pattern = shape.format(name=spelled, arrayed=arrayed)
            if anchor in _INSTRUCTIONS:
                pattern = f"{pattern}|{_INSTRUCTIONS[anchor]}"
            wanted.append((anchor, pattern))
    return wanted


def _compiled(feature: Feature, language: str, source: str) -> str:
    """``source`` as SPIR-V assembly, or as AIR for Metal; empty when it cannot be compiled here."""
    if language == "spirv":
        return source
    if language == "metal":
        return validators.air(source)
    if language == "webgl":
        language, source = "glsl", _ESSL_300.sub(r"\g<1>310\2", source, count=1)
    if not lowering.can_lower(language):
        return ""
    entry = (
        validators.hlsl_entry(source, feature.stage)
        if language in ("hlsl", "slang")
        else "main"
    )
    assembly, _ = lowering.lower(
        language, source, entry, feature.stage, raw_ids=False, auto_locations=True
    )
    return assembly


def _opencl_code(source):
    return re.sub(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"', " ", source, flags=re.S)


def lost(feature: Feature, language: str, source: str, imported: str = "") -> str:
    """The anchors of ``feature`` that ``source``, a validated translation into ``language``, no longer has.

    Empty when it keeps them all, when ``feature`` has none to check or when ``source`` cannot be compiled here. A
    translation ``imported`` from another language is not checked for the anchors that language leaves to the host
    (:data:`HOSTED`) or has no built-in for (:data:`COMPUTED`).
    """
    if (
        feature.language == language == "opencl"
        and feature.name in OPENCL_EVENT_FUNCTIONS
    ):
        # Saved portable CrossGL expands a transfer into a cooperative loop with a barrier.
        # A native output probe must retain the transfer and wait for completion.
        code = _opencl_code(source)
        if imported == language:
            if not re.search(r"\b(?:work_group_)?barrier\s*\(", code):
                return f"{LOSES} OpenCL C work-group synchronization"
        else:
            transfer = (
                "async_work_group_copy"
                if feature.name == "wait_group_events"
                else feature.name
            )
            for required in (transfer, "wait_group_events"):
                if not re.search(rf"\b{required}\s*\(", code):
                    return f"{LOSES} OpenCL C {required}"
    if (
        feature.language == language == "opencl"
        and feature.name in OPENCL_PIPE_FUNCTIONS
    ):
        code = _opencl_code(source)
        for required in OPENCL_PIPE_FUNCTIONS[feature.name]:
            if not re.search(rf"\b{required}\s*\(", code):
                return f"{LOSES} OpenCL C {required}"
    if feature.language == language == "opencl" and feature.name in ENQUEUE_SIGNATURES:
        missing_step = missing_enqueue_step(feature.name, _opencl_code(source))
        if missing_step:
            return f"{LOSES} OpenCL C {missing_step}"
    if feature.language == language == "opencl" and (
        feature.name in DEFAULT_ATOMICS
        or feature.name in OPENCL_POINTER_FUNCTIONS
        or feature.name == "atomic_work_item_fence"
    ):
        # Readback alone can miss a weakened memory order, a dropped prefetch or
        # a pointer conversion folded to its input. Require the native operation.
        code = _opencl_code(source)
        call = rf"\b{re.escape(feature.name)}\s*\("
        if feature.name == "atomic_work_item_fence":
            call += r"\s*" + r"\s*,\s*".join(OPENCL_FENCE_ARGUMENTS) + r"\s*\)"
        if not re.search(call, code):
            return f"{LOSES} OpenCL C {feature.name}"
    hosted = HOSTED.get(imported, frozenset()) if imported != language else frozenset()
    computed = COMPUTED.get(imported, frozenset())
    wanted = [
        (anchor, pattern)
        for anchor, pattern in _wanted(feature, language, imported)
        if anchor.partition(".")[0] not in hosted and anchor not in computed
    ]
    declared = SOURCE.get(language, {})
    missing = [
        anchor
        for anchor, _ in wanted
        if anchor in declared and not re.search(declared[anchor], source, re.M)
    ]
    wanted = [(anchor, pattern) for anchor, pattern in wanted if anchor not in declared]
    compiled = _compiled(feature, language, source) if wanted else ""
    if compiled:
        missing += [
            anchor
            for anchor, pattern in wanted
            if not re.search(pattern, compiled, re.M)
        ]
    if not missing and copied(feature, language, source):
        return f"{LOSES} {SHARED}: it keeps a copy of the shared array per invocation or per workgroup"
    return f"{LOSES} {', '.join(missing)}" if missing else ""


def copied(feature: Feature, language: str, source: str) -> bool:
    """Whether ``source``, a validated translation of the device-global probe into ``language``, keeps its shared
    array as a copy per invocation or per workgroup (:data:`SHARED`). False for other features and for a translation
    that cannot be compiled here."""
    if SHARED not in feature.group.split():
        return False
    if language in _SHARED_SOURCE:
        return not re.search(_SHARED_SOURCE[language], source, re.M)
    compiled = _compiled(feature, language, source)
    return bool(compiled) and bool(re.search(_COPIES, compiled))
