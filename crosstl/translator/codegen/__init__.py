"""Public registry helpers for CrossGL target code generation."""

from importlib.util import find_spec

# The semantic passes consult these capabilities and typed refusals
# before choosing a generator. Keep their registration independent of
# which translator a process happens to use first.
from . import (  # noqa: F401
    cuda_refusals,
    glsl_refusals,
    glsl_shadow_lod,
    hip_refusals,
    hlsl_refusals,
    hlsl_work_graph_nodes,
    metal_refusals,
    metal_texture_operands,
    mojo_refusals,
    opencl_refusals,
    opencl_rules,
    opencl_subgroups,
    rust_gpu_images,
    rust_refusals,
    wgsl_foreign_types,
)
from .registry import (
    BACKEND_REGISTRY,
    BackendSpec,
    _BuiltinBackend,
    backend_names,
    get_backend,
    get_backend_extension,
    get_codegen,
    normalize_backend_name,
    register_backend,
    source_backend_names,
    target_backend_names_with_source_frontends,
    target_profiles,
)

_exports = {}


def _builtin(name, module, class_name, **metadata):
    backend = _BuiltinBackend(name, (module, class_name), **metadata)
    _exports[class_name] = backend
    BACKEND_REGISTRY._register(backend)


def __getattr__(name):
    backend = _exports.get(name)
    if backend is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return backend.loaded.codegen_class


def __dir__():
    return sorted(set(globals()) | set(_exports))


_builtin(
    "cuda",
    "cuda_codegen",
    "CudaCodeGen",
    aliases=("cu",),
    file_extensions=(".cu", ".cuh", ".cuda"),
    format_backend="cuda",
)
_builtin(
    "directx",
    "directx_codegen",
    "HLSLCodeGen",
    aliases=("hlsl", "dx"),
    target_aliases=("dx11", "dx12", "d3d11", "d3d12"),
    target_profiles=(
        "directx-11",
        "directx-12",
        "directx-12-draw-bases",
        "hlsl-vulkan",
    ),
    file_extensions=(".hlsl",),
    format_backend="directx",
)
_builtin(
    "opengl",
    "GLSL_codegen",
    "GLSLCodeGen",
    aliases=("glsl", "ogl"),
    # GLSL ES output for OpenGL ES 3.x (glsl_source_directives.GLSL_ES_TARGET_PROFILES).
    target_aliases=("gles", "opengles"),
    target_profiles=("opengl-es",),
    file_extensions=(".glsl",),
    format_backend="opengl",
)
_builtin(
    "hip",
    "hip_codegen",
    "HipCodeGen",
    aliases=("hip",),
    file_extensions=(".hip",),
    format_backend="hip",
)
_builtin(
    "metal",
    "metal_codegen",
    "MetalCodeGen",
    aliases=("msl",),
    file_extensions=(".metal",),
    format_backend="metal",
)
_builtin(
    "mojo",
    "mojo_codegen",
    "MojoCodeGen",
    aliases=("mojo",),
    file_extensions=(".mojo",),
    format_backend="mojo",
)
_builtin(
    "opencl",
    "opencl_codegen",
    "OpenCLCodeGen",
    aliases=("cl", "opencl-c"),
    file_extensions=(".cl",),
)
_builtin(
    "rust",
    "rust_codegen",
    "RustCodeGen",
    aliases=("rust", "rs"),
    file_extensions=(".rs", ".rust"),
    format_backend="rust",
)
_builtin(
    "vulkan",
    "SPIRV_codegen",
    "VulkanSPIRVCodeGen",
    aliases=("spirv", "spv"),
    target_profiles=(
        "vulkan-khr-cooperative-matrix",
        "vulkan-cooperative-matrix",
        "vulkan1.2",
        "vulkan1.3",
    ),
    file_extensions=(".spvasm",),
    format_backend="vulkan",
)
_builtin(
    "webgl",
    "webgl_codegen",
    "WebGLCodeGen",
    aliases=("webgl2", "essl", "glsl-es"),
    file_extensions=(".webgl.glsl",),
    format_backend="opengl",
    source_name="opengl",
)
_builtin(
    "wgsl",
    "wgsl_codegen",
    "WGSLCodeGen",
    aliases=("webgpu",),
    file_extensions=(".wgsl",),
    format_backend="wgsl",
    has_source_frontend=False,
)

# Slang can be left out of minimal installations.
if find_spec(__name__ + ".slang_codegen") is not None:
    from . import slang_refusals  # noqa: F401

    _builtin(
        "slang",
        "slang_codegen",
        "SlangCodeGen",
        aliases=("slang",),
        file_extensions=(".slang",),
        format_backend="slang",
    )

__all__ = [
    "BackendSpec",
    "CudaCodeGen",
    "HLSLCodeGen",
    "GLSLCodeGen",
    "HipCodeGen",
    "MetalCodeGen",
    "MojoCodeGen",
    "RustCodeGen",
    "VulkanSPIRVCodeGen",
    "WebGLCodeGen",
    "WGSLCodeGen",
    "get_backend",
    "get_codegen",
    "get_backend_extension",
    "normalize_backend_name",
    "register_backend",
    "backend_names",
    "source_backend_names",
    "target_backend_names_with_source_frontends",
    "target_profiles",
]

if "SlangCodeGen" in _exports:
    __all__.append("SlangCodeGen")
