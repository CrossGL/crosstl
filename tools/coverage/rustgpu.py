"""The rust-gpu build that compiles Rust probes to SPIR-V.

rust-gpu is a rustc codegen backend. ``CROSSTL_COVERAGE_RUST_GPU`` names a rust-gpu checkout in whose root these two
commands have run::

    cargo build --release -p rustc_codegen_spirv
    cargo run --release -p compiletests -- --target-env vulkan1.1,vulkan1.2 lang/core/intrinsics/log10

The first builds the backend. The second runs one of rust-gpu's own compile tests, which builds ``core`` and
``spirv-std`` for each SPIR-V target and writes the targets' specifications. A probe is then compiled the way those
tests compile theirs: one ``rustc`` call against the prebuilt libraries, which takes well under a second.
"""

from __future__ import annotations

import functools
import os
import re
import shutil
import subprocess
from pathlib import Path

TARGET = "spirv-unknown-vulkan1.1"
# With no optional target features, rust-gpu emits Shader and the Vulkan memory
# model only. The draw worker checks support before using these modules.
VERTEX_CORE = "vulkan1.1-vertex-core"
# Rust emits BaseInstance or BaseVertex for relative OpenGL instance IDs
# and DirectX vertex or instance IDs. Compile both halves with those capabilities.
VERTEX_INDEX = "vulkan1.1-vertex-index"
VERTEX_CLIP = "vulkan1.1-vertex-clip"
VERTEX_CULL = "vulkan1.1-vertex-cull"
VERTEX_PROFILES = {
    "vertex": VERTEX_CORE,
    "invariant-position": VERTEX_CORE,
    "point-size": VERTEX_CORE,
    "clip-distance": VERTEX_CLIP,
    "cull-distance": VERTEX_CULL,
    "vertex-index": VERTEX_INDEX,
    "instance-index": VERTEX_INDEX,
    "base-vertex": VERTEX_INDEX,
    "base-instance": VERTEX_INDEX,
    "draw-index": VERTEX_INDEX,
}
VERTEX_FLAGS = {
    VERTEX_CORE: (),
    VERTEX_INDEX: ("-Ctarget-feature=+DrawParameters",),
    VERTEX_CLIP: ("-Ctarget-feature=+ClipDistance",),
    VERTEX_CULL: ("-Ctarget-feature=+CullDistance",),
}
FRAGMENT_CORE = "vulkan1.1-fragment-core"
FRAGMENT_QUERY = "vulkan1.1-fragment-query"
FRAGMENT_PRIMITIVE = "vulkan1.1-fragment-primitive"
FRAGMENT_SAMPLE = "vulkan1.1-fragment-sample"
FRAGMENT_VIEWPORT = "vulkan1.1-fragment-viewport"
FRAGMENT_MULTIVIEW = "vulkan1.1-fragment-multiview"
FRAGMENT_STENCIL = "vulkan1.1-fragment-stencil"
FRAGMENT_DERIVATIVE = "vulkan1.1-fragment-derivative"
FRAGMENT_FLAGS = {
    FRAGMENT_DERIVATIVE: ("-Ctarget-feature=+DerivativeControl",),
    FRAGMENT_CORE: (),
    FRAGMENT_QUERY: ("-Ctarget-feature=+ImageQuery",),
    FRAGMENT_PRIMITIVE: ("-Ctarget-feature=+Geometry",),
    FRAGMENT_SAMPLE: ("-Ctarget-feature=+SampleRateShading",),
    FRAGMENT_VIEWPORT: ("-Ctarget-feature=+MultiViewport",),
    FRAGMENT_MULTIVIEW: ("-Ctarget-feature=+MultiView",),
    FRAGMENT_STENCIL: (
        "-Ctarget-feature=+StencilExportEXT,+ext:SPV_EXT_shader_stencil_export",
    ),
}
FRAGMENT_PROFILES = dict.fromkeys(
    {
        "fragment",
        "fragment-coordinate",
        "fragment-depth",
        "early-fragment-tests",
        "helper-invocation",
        "conservative-depth",
        "point-coordinate",
        "sample-mask",
        "sample-mask-input",
        "front-facing",
        "discard",
        "flat-interpolation",
        "multiple-render-targets",
    },
    FRAGMENT_CORE,
)
FRAGMENT_PROFILES["primitive-id"] = FRAGMENT_PRIMITIVE
FRAGMENT_PROFILES["layer"] = FRAGMENT_PRIMITIVE
FRAGMENT_PROFILES["viewport-index"] = FRAGMENT_VIEWPORT
FRAGMENT_PROFILES["view-index"] = FRAGMENT_MULTIVIEW
FRAGMENT_PROFILES["stencil-export"] = FRAGMENT_STENCIL
FRAGMENT_PROFILES["sample-index"] = FRAGMENT_SAMPLE
# glam's to_euler selects pointers into a temporary vector inside the library. Optimize both probes
# before validation to fold the constant axis selection. rust-gpu does not implement rustc's thin LTO.
OPTIMIZED = "vulkan1.1-opt1"
OPTIMIZED_FLAGS = ("-Copt-level=1", "-Clto=off", "-Ccodegen-units=1")
GEOMETRY_CORE = "vulkan1.1-geometry"
GEOMETRY_PROFILES = dict.fromkeys(
    (
        "geometry",
        "geometry-invocations",
        "geometry-output-line-strip",
        "geometry-output-triangle-strip",
        "geometry-input-lines",
        "geometry-input-triangles",
        "geometry-input-lines-adjacency",
        "geometry-input-triangles-adjacency",
    ),
    GEOMETRY_CORE,
)
# Keep control and evaluation distinct even where their flags coincide.
# The control reader additionally proves every dynamic control-point index.
CONTROL_CORE = "vulkan1.1-tessellation-control-opt1"
CONTROL_PROFILES = dict.fromkeys(
    (
        "tessellation-control",
        "tessellation-patch-vertices",
        "tessellation-control-winding-ccw",
        "tessellation-control-point-mode",
        "tessellation-control-spacing-fractional-odd",
        "tessellation-control-spacing-fractional-even",
    ),
    CONTROL_CORE,
)
# Optimize both sides before validation so rust-gpu can narrow a whole
# [Vec4; 32] load to the two, three or four supplied patch inputs.
EVALUATION_CORE = "vulkan1.1-tessellation-evaluation-opt1"
EVALUATION_PROFILES = dict.fromkeys(
    (
        "tessellation-evaluation",
        "tessellation-level-input",
        "tessellation-winding-cw",
        "tessellation-domain-quads",
        "tessellation-domain-isolines",
        "tessellation-point-mode",
        "tessellation-spacing-fractional-even",
        "tessellation-spacing-fractional-odd",
    ),
    EVALUATION_CORE,
)
# SPV_EXT_mesh_shader requires SPIR-V 1.4. Both halves of a mesh draw
# already target Vulkan 1.2. Declare only the features that host enables.
MESH_CORE = "vulkan1.2-mesh-triangles"
MESH_PROFILES = dict.fromkeys(
    (
        "mesh",
        "mesh-per-primitive-output",
        "mesh-primitive-id",
        "mesh-layer",
        "mesh-viewport-index",
        "mesh-workgroup-id",
        "mesh-task-payload",
        "mesh-cull-primitive",
        "mesh-local-invocation-index",
    ),
    MESH_CORE,
)
MESH_POINTS_LINES = "vulkan1.2-mesh-points-lines"
MESH_PROFILES.update(
    dict.fromkeys(("mesh-output-points", "mesh-output-lines"), MESH_POINTS_LINES)
)
TASK_CORE = "vulkan1.2-task"
TASK_PROFILES = dict.fromkeys(
    ("task", "task-workgroup-id", "task-payload-array", "task-local-invocation-index"),
    TASK_CORE,
)
CALLABLE_CORE = "vulkan1.2-ray-callable-data"
PAYLOAD_CORE = "vulkan1.2-ray-payload"
REPORT_CORE = "vulkan1.2-ray-reported-attributes"
ATTRIBUTES_CORE = "vulkan1.2-ray-custom-attributes"
ANY_HIT_CORE = "vulkan1.2-triangle-any-hit"
CLOSEST_HIT_CORE = "vulkan1.2-triangle-closest-hit"
MISS_CORE = "vulkan1.2-miss"
CALLEE_CORE = "vulkan1.2-callable"
RAY_STAGES = {
    MISS_CORE: "miss",
    CALLEE_CORE: "callable",
    CALLABLE_CORE: "ray-generation",
    PAYLOAD_CORE: "ray-generation",
    REPORT_CORE: "intersection",
    ATTRIBUTES_CORE: "closest-hit",
    ANY_HIT_CORE: "any-hit",
    CLOSEST_HIT_CORE: "closest-hit",
}
RAY_PROFILES = {
    "miss": MISS_CORE,
    "callable": CALLEE_CORE,
    "ray-callable-data": CALLABLE_CORE,
    "ray-payload": PAYLOAD_CORE,
    "ray-reported-attributes": REPORT_CORE,
    "ray-custom-attributes": ATTRIBUTES_CORE,
    "any-hit": ANY_HIT_CORE,
    "closest-hit": CLOSEST_HIT_CORE,
}
DRAW_PROFILES = {
    **RAY_PROFILES,
    **VERTEX_PROFILES,
    **FRAGMENT_PROFILES,
    **GEOMETRY_PROFILES,
    **CONTROL_PROFILES,
    **EVALUATION_PROFILES,
    **MESH_PROFILES,
    **TASK_PROFILES,
}
DRAW_FLAGS = {
    **dict.fromkeys(
        RAY_PROFILES.values(),
        ("-Ctarget-feature=+RayTracingKHR,+ext:SPV_KHR_ray_tracing",),
    ),
    **VERTEX_FLAGS,
    **dict.fromkeys(
        (*MESH_PROFILES.values(), TASK_CORE),
        ("-Ctarget-feature=+MeshShadingEXT,+ext:SPV_EXT_mesh_shader",),
    ),
    **FRAGMENT_FLAGS,
    GEOMETRY_CORE: ("-Ctarget-feature=+Geometry",),
    CONTROL_CORE: ("-Ctarget-feature=+Tessellation", *OPTIMIZED_FLAGS),
    EVALUATION_CORE: ("-Ctarget-feature=+Tessellation", *OPTIMIZED_FLAGS),
}
# Vec3::write_to_slice copies through core::slice. Inline the copy chain and fold its known
# length before rust-gpu sees it. Keep inlining off elsewhere, particularly for format_args.
SLICE_COPY = "vulkan1.1-opt1-mir3-inline-copy"
SLICE_COPY_FLAGS = (
    *OPTIMIZED_FLAGS,
    "-Zmir-opt-level=3",
    "-Zinline-mir=yes",
    "-Zinline-mir-threshold=400",
    "-Zinline-mir-hint-threshold=400",
)
# SPV_EXT_mesh_shader needs SPIR-V 1.4, so mesh and task probes compile for Vulkan 1.2 (SPIR-V 1.5), the environment
# the other languages' mesh probes are validated for (validators.SPIRV_1_4_ENVIRONMENT).
MESH_TARGET = "spirv-unknown-vulkan1.2"
MESH_STAGES = frozenset({"mesh", "task"})
TARGETS = (TARGET, MESH_TARGET)
# The flags spirv-builder passes to every shader crate (rust-gpu's tests/compiletests/src/main.rs, ``rust_flags``).
_FLAGS = (
    "-Zbinary-dep-depinfo",
    "-Csymbol-mangling-version=v0",
    "-Zcrate-attr=feature(register_tool)",
    "-Zcrate-attr=register_tool(rust_gpu)",
    "-Coverflow-checks=off",
    "-Cdebug-assertions=off",
    "-Zinline-mir=off",
    "-Zmir-enable-passes=-GVN",
    "-Zshare-generics=off",
    # Warnings would come before the first error in the log; lints that deny by default still fail the probe.
    "-Awarnings",
)
# The SPIR-V capabilities and extensions a probe may need. A shader crate enables them as target features; the other
# languages' probes get the same operations from their compilers' highest profile.
CAPABILITIES = (
    "Int8",
    "Int16",
    "Int64",
    "Float16",
    "Float64",
    "Int64Atomics",
    "DerivativeControl",
    "DemoteToHelperInvocation",
    "GroupNonUniform",
    "GroupNonUniformVote",
    "GroupNonUniformArithmetic",
    "GroupNonUniformBallot",
    "GroupNonUniformShuffle",
    "GroupNonUniformShuffleRelative",
    "GroupNonUniformClustered",
    "GroupNonUniformQuad",
    "AtomicFloat32AddEXT",
    "AtomicFloat32MinMaxEXT",
    "ShaderClockKHR",
    "VulkanMemoryModelDeviceScope",
    "ClipDistance",
    "CullDistance",
    "DrawParameters",
    "SampleRateShading",
    "SampleMaskPostDepthCoverage",
    "MultiViewport",
    "MultiView",
    "FragmentBarycentricKHR",
    "StencilExportEXT",
    "Sampled1D",
    "SampledBuffer",
    "SampledCubeArray",
    "Image1D",
    "ImageBuffer",
    # Storage image formats outside the Shader capability's set (rg32f, r16f, r8, ...); glslang declares it for GLSL.
    "StorageImageExtendedFormats",
    # A sample count query on a storage image declares a multisampled OpTypeImage.
    "StorageImageMultisample",
    # Storage images without a format qualifier, as Metal and OpenCL C declare them.
    "StorageImageReadWithoutFormat",
    "StorageImageWriteWithoutFormat",
    "ImageQuery",
    "InputAttachment",
    "Geometry",
    "GeometryStreams",
    "Tessellation",
    "RayTracingKHR",
    "RayQueryKHR",
    "RayQueryPositionFetchKHR",
    "RuntimeDescriptorArray",
    # rust-gpu selects between pointers with OpPhi to index a vector or a local array dynamically, as glam's
    # to_euler and an index into a vector do; spirv-val accepts that only with this capability.
    "VariablePointers",
)
EXTENSIONS = (
    "SPV_EXT_demote_to_helper_invocation",
    "SPV_EXT_descriptor_indexing",
    "SPV_KHR_ray_tracing",
    "SPV_KHR_ray_query",
    "SPV_KHR_ray_tracing_position_fetch",
    "SPV_EXT_shader_atomic_float_add",
    "SPV_EXT_shader_atomic_float_min_max",
    "SPV_KHR_shader_clock",
    "SPV_KHR_fragment_shader_barycentric",
    "SPV_EXT_shader_stencil_export",
    "SPV_KHR_post_depth_coverage",
    # debug_printf! writes NonSemantic.DebugPrintf instructions.
    "SPV_KHR_non_semantic_info",
)
MESH_CAPABILITIES = ("MeshShadingEXT",)
MESH_EXTENSIONS = ("SPV_EXT_mesh_shader",)
# The libraries a probe links, as spirv-builder passes them: ``core`` and ``compiler_builtins`` replace the prelude.
_LIBRARIES = (
    ("compiler_builtins", True),
    ("core", True),
    ("spirv-std", False),
)


def root() -> Path | None:
    configured = os.environ.get("CROSSTL_COVERAGE_RUST_GPU")
    return Path(configured) if configured else None


def _toolchain(checkout: Path) -> str:
    """The nightly toolchain the checkout's ``rust-toolchain.toml`` pins."""
    pinned = checkout / "rust-toolchain.toml"
    text = pinned.read_text() if pinned.is_file() else ""
    match = re.search(r'^channel\s*=\s*"([^"]+)"', text, re.M)
    return match.group(1) if match else ""


def _rustc(checkout: Path) -> str:
    override = os.environ.get("CROSSTL_COVERAGE_RUSTC")
    if override:
        return override
    rustup = shutil.which("rustup")
    toolchain = _toolchain(checkout)
    if not rustup or not toolchain:
        return ""
    result = subprocess.run(
        [rustup, "which", "rustc", "--toolchain", toolchain],
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else ""


def _library(build: Path, crate: str) -> Path | None:
    """The one library ``crate`` built under ``build``; None when there is none, or more than one to choose from."""
    stem = "lib" + crate.replace("-", "_") + "-"
    found = [
        path
        for path in build.glob(f"{crate}/*/out/{stem}*")
        if path.suffix in (".rlib", ".so", ".dylib", ".dll")
    ]
    return found[0] if len(found) == 1 else None


def ray_profile(stage: str, profile: str) -> bool:
    """A ray stage can use only its own Vulkan 1.2 profile."""
    return profile in RAY_STAGES and RAY_STAGES[profile] == stage


def target(stage: str, profile: str = "") -> str:
    """The SPIR-V target a probe of ``stage`` compiles for."""
    if ray_profile(stage, profile):
        # Use the existing Vulkan 1.2 libraries. Other ray profiles keep
        # their current target and capability set.
        return MESH_TARGET
    return MESH_TARGET if stage in MESH_STAGES else TARGET


@functools.lru_cache(maxsize=None)
def command(target: str = TARGET) -> tuple[str, ...]:
    """``rustc`` and every flag a probe compiles for ``target`` with but its file name and output directory; ``()``
    without a build that has libraries for every target in :data:`TARGETS`."""
    commands = {name: _command(name) for name in TARGETS}
    return commands[target] if all(commands.values()) else ()


def _command(target: str) -> tuple[str, ...]:
    checkout = root()
    if checkout is None:
        return ()
    built = checkout / "target"
    backend = built / "release" / "librustc_codegen_spirv.so"
    spec = built / "compiletest-target-spec" / f"{target}.json"
    deps = built / "compiletest-deps"
    builds = [deps / target / "debug" / "build", deps / "debug" / "build"]
    if not (backend.is_file() and spec.is_file()):
        return ()
    rustc = _rustc(checkout)
    if not rustc:
        return ()
    externs = []
    for crate, replaces_prelude in _LIBRARIES:
        library = _library(builds[0], crate)
        if library is None:
            return ()
        prefix = "noprelude:" if replaces_prelude else ""
        externs += ["--extern", f"{prefix}{crate.replace('-', '_')}={library}"]
    macros = _library(builds[1], "spirv-std-macros")
    if macros is None:
        return ()
    externs += ["--extern", f"spirv_std_macros={macros}"]
    search = []
    for build in builds:
        search += [f"-Ldependency={out}" for out in sorted(build.glob("*/*/out"))]
    capabilities, extensions = CAPABILITIES, EXTENSIONS
    if target == MESH_TARGET:
        capabilities += MESH_CAPABILITIES
        extensions += MESH_EXTENSIONS
    features = [f"+{name}" for name in capabilities]
    features += [f"+ext:{name}" for name in extensions]
    return (
        rustc,
        f"-Zcodegen-backend={backend}",
        *_FLAGS,
        "-Ctarget-feature=" + ",".join(features),
        *search,
        *externs,
        "--edition=2021",
        "--crate-type=dylib",
        "-Zunstable-options",
        f"--target={spec}",
    )


@functools.lru_cache(maxsize=None)
def version() -> str:
    """``rust-gpu <version> (<rustc version>)``, or an empty string without a usable build."""
    base = command()
    checkout = root()
    if not base or checkout is None:
        return ""
    manifest = (checkout / "Cargo.toml").read_text()
    match = re.search(r'^version\s*=\s*"([^"]+)"', manifest, re.M)
    result = subprocess.run([base[0], "--version"], capture_output=True, text=True)
    rustc = result.stdout.strip() if result.returncode == 0 else ""
    return f"rust-gpu {match.group(1) if match else '?'} ({rustc})"
