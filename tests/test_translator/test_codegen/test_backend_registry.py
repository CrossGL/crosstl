import os
import re
from pathlib import Path

import pytest

import crosstl.translator.codegen as codegen
from crosstl.formatter import CodeFormatter, ShaderLanguage
from crosstl.translator import parse
from crosstl.translator.codegen.lowering_refusals import LoweringRefused
from crosstl.translator.codegen.registry import BackendRegistry, BackendSpec
from crosstl.translator.codegen.SPIRV_codegen import SPIRVBuiltinLoweringError
from crosstl.translator.codegen.stage_refusals import StageUnsupportedError
from crosstl.translator.plugin_loader import discover_backend_plugins
from crosstl.translator.source_registry import (
    BINARY_SPIRV_UNSUPPORTED_MESSAGE,
    CUDA_ARTIFACT_UNSUPPORTED_MESSAGE,
    DIRECTX_BINARY_UNSUPPORTED_MESSAGE,
    HIP_ARTIFACT_UNSUPPORTED_MESSAGE,
    METAL_BINARY_UNSUPPORTED_MESSAGE,
    SOURCE_REGISTRY,
    SPIRV_JSON_UNSUPPORTED_MESSAGE,
    WEBGL_SOURCE_UNSUPPORTED_MESSAGE,
    WGSL_SOURCE_UNSUPPORTED_MESSAGE,
    register_default_sources,
)

SMOKE_SHADER = """
shader main {
    struct VSInput {
        vec2 texCoord @ TEXCOORD0;
    };
    struct VSOutput {
        vec4 position @ gl_Position;
        vec4 color @ COLOR;
    };
    vertex {
        VSOutput main(VSInput input) {
            VSOutput output;
            output.position = vec4(input.texCoord, 0.0, 1.0);
            output.color = vec4(input.texCoord, 0.0, 1.0);
            return output;
        }
    }
    fragment {
        vec4 main(VSOutput input) @ gl_FragColor {
            return input.color;
        }
    }
}
"""

ADVANCED_SMOKE_SHADER = """
shader main {
    struct Payload {
        vec3 color;
    };
    struct VSInput {
        vec3 position @ POSITION;
    };
    struct VSOutput {
        vec4 position @ gl_Position;
    };
    vertex {
        VSOutput main(VSInput input) {
            VSOutput output;
            Payload payload;
            visible_function_table vft;
            indirect_command_buffer icb;
            vft[0](payload);
            icb.reset();
            output.position = vec4(input.position, 1.0);
            return output;
        }
    }
}
"""

# CUDA and HIP declare only __global__ kernels, and OpenCL C only __kernel functions:
# they refuse the graphics stages of SMOKE_SHADER and ADVANCED_SMOKE_SHADER and are
# smoke-tested with a kernel.
KERNEL_ONLY_BACKENDS = frozenset({"cuda", "hip", "opencl"})

KERNEL_SMOKE_SHADER = """
shader main {
    struct Sample {
        vec2 texCoord;
    };
    compute {
        layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
        buffer Sample* samples;
        buffer vec4* colors;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            colors[i] = vec4(samples[i].texCoord, 0.0, 1.0);
        }
    }
}
"""

ADVANCED_KERNEL_SMOKE_SHADER = """
shader main {
    struct Payload {
        vec3 color;
    };
    compute {
        layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
        void main() {
            Payload payload;
            visible_function_table vft;
            indirect_command_buffer icb;
            vft[0](payload);
            icb.reset();
        }
    }
}
"""


def _smoke_shader(backend, graphics_shader, kernel_shader):
    return kernel_shader if backend in KERNEL_ONLY_BACKENDS else graphics_shader


TRANSLATE_API_ROUNDTRIP_BACKENDS = (
    "metal",
    "directx",
    "opengl",
    "cuda",
    "hip",
    "mojo",
    "rust",
    "spirv",
)

REAL_WORLD_TARGET_EXTENSION_BACKENDS = (
    ("cuda", (".cu", ".cuh", ".cuda"), ShaderLanguage.CUDA),
    ("rust", (".rs", ".rust"), ShaderLanguage.RUST),
)

SOURCE_ONLY_BACKEND_DIRS = {"OpenCL"}


class _DummyCodeGen:
    pass


class _ProfileAwareCodeGen:
    def __init__(self, target_profile=None):
        self.target_profile = target_profile


class _ProfileConstructorFailureCodeGen:
    def __init__(self, target_profile=None):
        raise TypeError("internal constructor failure")


def _backend_root():
    return os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..", "crosstl", "backend")
    )


def _backend_dirs():
    backend_root = _backend_root()
    if not os.path.isdir(backend_root):
        return []
    return sorted(
        [
            name
            for name in os.listdir(backend_root)
            if os.path.isdir(os.path.join(backend_root, name))
            and not name.startswith(".")
            and not name.startswith("__")
        ]
    )


def _normalize_backend_dir(name: str) -> str:
    normalized = codegen.normalize_backend_name(name)
    return normalized if normalized else name.strip().lower()


def _backend_test_files():
    test_dir = os.path.dirname(__file__)
    return [
        name
        for name in os.listdir(test_dir)
        if name.startswith("test_") and name.endswith(".py")
    ]


def test_backend_registry_covers_backend_dirs():
    discover_backend_plugins()
    missing = []
    for name in _backend_dirs():
        if name in SOURCE_ONLY_BACKEND_DIRS:
            continue
        normalized = _normalize_backend_dir(name)
        if not codegen.get_backend(normalized):
            missing.append(name)
    assert not missing, f"Unregistered backends: {missing}"


def test_source_registry_covers_backend_dirs():
    register_default_sources()
    discover_backend_plugins()
    source_backend_names = set(codegen.source_backend_names()) | {
        name.lower() for name in SOURCE_ONLY_BACKEND_DIRS
    }
    missing = []
    for name in _backend_dirs():
        normalized = _normalize_backend_dir(name)
        if normalized not in source_backend_names:
            continue
        if not SOURCE_REGISTRY.get(normalized):
            missing.append(name)
    assert not missing, f"Unregistered source backends: {missing}"


def test_backend_registry_tracks_target_only_backends_separately():
    registry = BackendRegistry()
    registry.register(
        BackendSpec(
            name="wgsl",
            codegen_class=_DummyCodeGen,
            aliases=("webgpu",),
            file_extensions=(".wgsl",),
            has_source_frontend=False,
        )
    )

    assert registry.names() == ["wgsl"]
    assert registry.source_backend_names() == []
    assert registry.target_backend_names_with_source_frontends() == []
    assert registry.resolve_name("shader.WGSL") == "wgsl"
    assert registry.get("webgpu").source_registry_name is None


def test_backend_registry_resolves_target_aliases_and_profiles():
    registry = BackendRegistry()
    registry.register(
        BackendSpec(
            name="directx",
            codegen_class=_DummyCodeGen,
            aliases=("hlsl", "dx"),
            target_aliases=("dx11", "dx12", "d3d11", "d3d12"),
            target_profiles=("directx-11", "directx-12"),
            file_extensions=(".hlsl",),
        )
    )

    assert registry.resolve_name("dx11") == "directx"
    assert registry.resolve_name("D3D12") == "directx"
    assert registry.get("dx12").name == "directx"
    assert registry.target_profiles("hlsl") == (
        "directx-11",
        "directx-12",
    )


def test_backend_registry_passes_target_profile_only_to_supporting_codegen():
    registry = BackendRegistry()
    registry.register(
        BackendSpec(
            name="directx",
            codegen_class=_ProfileAwareCodeGen,
            target_aliases=("dx11",),
            target_profiles=("directx-11",),
        )
    )
    registry.register(
        BackendSpec(
            name="plain",
            codegen_class=_DummyCodeGen,
            target_aliases=("plain-profile",),
        )
    )

    assert registry.get_codegen("dx11").target_profile == "dx11"
    assert isinstance(registry.get_codegen("plain-profile"), _DummyCodeGen)


def test_backend_registry_does_not_mask_profile_codegen_constructor_type_errors():
    registry = BackendRegistry()
    registry.register(
        BackendSpec(
            name="directx",
            codegen_class=_ProfileConstructorFailureCodeGen,
            target_aliases=("dx11",),
        )
    )

    with pytest.raises(TypeError, match="internal constructor failure"):
        registry.get_codegen("dx11")


def test_backend_registry_can_map_target_to_differently_named_source_frontend():
    registry = BackendRegistry()
    registry.register(
        BackendSpec(
            name="webgl",
            codegen_class=_DummyCodeGen,
            aliases=("webgl2", "glsl-es"),
            file_extensions=(".webgl.glsl",),
            source_name="opengl",
        )
    )

    assert registry.names() == ["webgl"]
    assert registry.source_backend_names() == ["webgl"]
    assert registry.target_backend_names_with_source_frontends() == ["webgl"]
    assert registry.resolve_name("shader.webgl.glsl") == "webgl"
    assert registry.get("glsl-es").source_registry_name == "opengl"


def test_global_registry_exposes_clear_source_frontend_target_names():
    assert codegen.source_backend_names() == (
        codegen.target_backend_names_with_source_frontends()
    )


def test_directx_target_profile_aliases_are_target_only():
    register_default_sources()

    assert codegen.normalize_backend_name("dx11") == "directx"
    assert codegen.normalize_backend_name("dx12") == "directx"
    assert codegen.normalize_backend_name("d3d11") == "directx"
    assert codegen.normalize_backend_name("d3d12") == "directx"
    assert codegen.target_profiles("directx") == (
        "directx-11",
        "directx-12",
        "directx-12-draw-bases",
        "hlsl-vulkan",
    )
    assert SOURCE_REGISTRY.get("dx11") is None
    assert SOURCE_REGISTRY.get("dx12") is None


def test_vulkan_cooperative_matrix_target_profile_is_advertised_and_enabled():
    target_profile = "vulkan-khr-cooperative-matrix"

    assert codegen.target_profiles("vulkan") == (
        target_profile,
        "vulkan-cooperative-matrix",
        "vulkan1.2",
        "vulkan1.3",
    )
    assert codegen.normalize_backend_name(target_profile) == "vulkan"

    generator = codegen.get_codegen(target_profile)

    assert isinstance(generator, codegen.VulkanSPIRVCodeGen)
    assert generator.target_profile == target_profile
    assert generator.cooperative_matrix_khr_enabled is True


def test_vulkan_cooperative_matrix_target_profile_translate_api(tmp_path):
    import crosstl

    source = tmp_path / "cooperative_matrix.cgl"
    source.write_text(
        """
        shader CooperativeMatrixProfile {
            compute {
                void main() {
                    CooperativeMatrix<
                        float, 8, 8, subgroup, matrix_a, unspecified
                    > tile;
                }
            }
        }
        """,
        encoding="utf-8",
    )

    output = crosstl.translate(
        str(source),
        backend="vulkan-khr-cooperative-matrix",
        format_output=False,
    )

    assert "; Version: 1.3" in output
    assert "OpTypeCooperativeMatrixKHR" in output
    assert 'OpExtension "SPV_KHR_cooperative_matrix"' in output
    assert "OpMemoryModel Logical VulkanKHR" in output


def test_directx_target_profile_alias_translate_api_roundtrip(tmp_path):
    import crosstl

    cgl_file = tmp_path / "test_shader.cgl"
    cgl_file.write_text(SMOKE_SHADER, encoding="utf-8")

    directx_output = crosstl.translate(str(cgl_file), backend="directx")
    dx12_output = crosstl.translate(str(cgl_file), backend="dx12")

    assert dx12_output == directx_output
    assert "VSMain" in dx12_output


def test_directx_dx11_alias_preserves_profile_validation(tmp_path):
    import crosstl

    cgl_file = tmp_path / "wave_shader.cgl"
    cgl_file.write_text(
        """
        shader DxWaveProfile {
            compute {
                uint main(uint value) {
                    return WaveActiveSum(value);
                }
            }
        }
        """,
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match=(
            "DirectX profile dx11 does not support wave intrinsic "
            "'WaveActiveSum'.*Shader Model 6.0"
        ),
    ):
        crosstl.translate(str(cgl_file), backend="dx11", format_output=False)

    dx12_output = crosstl.translate(str(cgl_file), backend="dx12", format_output=False)
    directx_output = crosstl.translate(
        str(cgl_file), backend="directx", format_output=False
    )

    assert "WaveActiveSum(value)" in dx12_output
    assert "WaveActiveSum(value)" in directx_output


@pytest.mark.parametrize(
    "extension",
    (
        ".glsl",
        ".vs",
        ".vsh",
        ".fs",
        ".fsh",
        ".vert",
        ".vertex",
        ".frag",
        ".fragment",
        ".comp",
        ".cs",
        ".csh",
        ".compute",
        ".geom",
        ".gs",
        ".gsh",
        ".geometry",
        ".tesc",
        ".tcs",
        ".tese",
        ".tes",
    ),
)
def test_source_registry_recognizes_glsl_stage_extensions(extension):
    register_default_sources()

    assert SOURCE_REGISTRY.get_by_extension(extension).name == "opengl"
    assert (
        SOURCE_REGISTRY.get_by_extension(f"shader{extension.upper()}").name == "opengl"
    )


@pytest.mark.parametrize("extension", (".rgen.glsl", ".mesh.glsl", ".frag.glsl"))
def test_source_registry_recognizes_compound_glsl_extension_strings(extension):
    register_default_sources()

    assert SOURCE_REGISTRY.get_by_extension(extension).name == "opengl"


@pytest.mark.parametrize("extension", (".hlsl", ".hlsli", ".fx", ".fxh"))
def test_source_registry_recognizes_directx_real_world_extensions(extension):
    register_default_sources()

    assert SOURCE_REGISTRY.get_by_extension(extension).name == "directx"
    assert (
        SOURCE_REGISTRY.get_by_extension(f"shader{extension.upper()}").name == "directx"
    )


@pytest.mark.parametrize("extension", (".slang", ".slangh"))
def test_source_registry_recognizes_slang_real_world_extensions(extension):
    register_default_sources()

    assert SOURCE_REGISTRY.get_by_extension(extension).name == "slang"
    assert (
        SOURCE_REGISTRY.get_by_extension(f"shader{extension.upper()}").name == "slang"
    )


@pytest.mark.parametrize("extension", (".cl", ".opencl"))
def test_source_registry_recognizes_opencl_real_world_extensions(extension):
    register_default_sources()

    assert SOURCE_REGISTRY.get_by_extension(extension).name == "opencl"
    assert (
        SOURCE_REGISTRY.get_by_extension(f"shader{extension.upper()}").name == "opencl"
    )


@pytest.mark.parametrize(
    ("extension", "message"),
    (
        (".spv", BINARY_SPIRV_UNSUPPORTED_MESSAGE),
        (".spirv", BINARY_SPIRV_UNSUPPORTED_MESSAGE),
        (".air", METAL_BINARY_UNSUPPORTED_MESSAGE),
        (".metallib", METAL_BINARY_UNSUPPORTED_MESSAGE),
        (".wesl", WGSL_SOURCE_UNSUPPORTED_MESSAGE),
        (".webgl.glsl", WEBGL_SOURCE_UNSUPPORTED_MESSAGE),
        (".cso", DIRECTX_BINARY_UNSUPPORTED_MESSAGE),
        (".dxbc", DIRECTX_BINARY_UNSUPPORTED_MESSAGE),
        (".dxil", DIRECTX_BINARY_UNSUPPORTED_MESSAGE),
        (".ptx", CUDA_ARTIFACT_UNSUPPORTED_MESSAGE),
        (".cubin", CUDA_ARTIFACT_UNSUPPORTED_MESSAGE),
        (".fatbin", CUDA_ARTIFACT_UNSUPPORTED_MESSAGE),
        (".hsaco", HIP_ARTIFACT_UNSUPPORTED_MESSAGE),
    ),
)
def test_source_registry_known_unsupported_extensions_raise_clear_diagnostic(
    extension, message
):
    register_default_sources()

    with pytest.raises(ValueError, match=re.escape(message)):
        SOURCE_REGISTRY.get_by_extension(f"shader{extension}")


@pytest.mark.parametrize(
    ("filename", "message"),
    (
        ("shader.wgsl.json", WGSL_SOURCE_UNSUPPORTED_MESSAGE),
        ("shader.webgl.glsl", WEBGL_SOURCE_UNSUPPORTED_MESSAGE),
        ("shader.webgl.glsl.json", WEBGL_SOURCE_UNSUPPORTED_MESSAGE),
        ("shader.spv.json", SPIRV_JSON_UNSUPPORTED_MESSAGE),
        ("shader.metallib.json", METAL_BINARY_UNSUPPORTED_MESSAGE),
        ("shader.dxil.json", DIRECTX_BINARY_UNSUPPORTED_MESSAGE),
        ("shader.fatbin.json", CUDA_ARTIFACT_UNSUPPORTED_MESSAGE),
        ("shader.hsaco.json", HIP_ARTIFACT_UNSUPPORTED_MESSAGE),
    ),
)
def test_source_registry_compound_artifact_extensions_raise_clear_diagnostic(
    filename, message
):
    register_default_sources()

    with pytest.raises(ValueError, match=re.escape(message)):
        SOURCE_REGISTRY.get_by_extension(filename)


def test_source_registry_accepts_pathlike_inputs_for_source_and_artifact_inference():
    register_default_sources()

    assert (
        SOURCE_REGISTRY.get_by_extension(Path("shaders") / "deferred.FRAG.GLSL").name
        == "opengl"
    )
    with pytest.raises(ValueError, match=re.escape(BINARY_SPIRV_UNSUPPORTED_MESSAGE)):
        SOURCE_REGISTRY.get_by_extension(Path("build") / "deferred.FRAG.SPV")


@pytest.mark.parametrize("extension", (".metal", ".msl"))
def test_source_registry_recognizes_metal_real_world_extensions(extension):
    register_default_sources()

    assert SOURCE_REGISTRY.get_by_extension(extension).name == "metal"
    assert (
        SOURCE_REGISTRY.get_by_extension(f"shader{extension.upper()}").name == "metal"
    )


@pytest.mark.parametrize(
    ("backend", "extensions", "formatter_language"),
    REAL_WORLD_TARGET_EXTENSION_BACKENDS,
)
def test_target_registry_real_world_extensions_match_source_and_formatter(
    backend, extensions, formatter_language
):
    register_default_sources()
    formatter = CodeFormatter()
    spec = codegen.get_backend(backend)

    assert spec is not None
    assert tuple(spec.file_extensions) == extensions
    assert codegen.get_backend_extension(backend) == extensions[0]

    for extension in extensions:
        assert SOURCE_REGISTRY.get_by_extension(extension).name == backend
        assert formatter.detect_language(f"shader{extension}") == formatter_language


@pytest.mark.parametrize(
    ("backend", "extensions"),
    (
        ("cuda", (".cu", ".cuh", ".cuda")),
        ("directx", (".hlsl",)),
        ("opengl", (".glsl",)),
        ("hip", (".hip",)),
        ("metal", (".metal",)),
        ("mojo", (".mojo",)),
        ("rust", (".rs", ".rust")),
        ("vulkan", (".spvasm",)),
        ("webgl", (".webgl.glsl",)),
        ("wgsl", (".wgsl",)),
    ),
)
def test_target_registry_resolves_file_extension_backend_spellings(backend, extensions):
    for extension in extensions:
        assert codegen.normalize_backend_name(extension) == backend
        assert codegen.normalize_backend_name(f"target{extension.upper()}") == backend
        assert codegen.get_backend(extension).name == backend
        assert (
            codegen.get_codegen(f"target{extension}").__class__
            is codegen.get_codegen(backend).__class__
        )


def test_each_backend_has_codegen_tests():
    backend_files = [name.lower() for name in _backend_test_files()]
    missing = []
    for backend_name in codegen.backend_names():
        spec = codegen.get_backend(backend_name)
        identifiers = {backend_name.lower()}
        if spec:
            identifiers.update(alias.lower() for alias in spec.aliases)
        has_test = any(
            any(identifier in filename for identifier in identifiers)
            for filename in backend_files
        )
        if not has_test:
            missing.append(backend_name)
    assert not missing, f"Missing codegen tests for: {missing}"


@pytest.mark.parametrize("backend", codegen.backend_names())
def test_backend_codegen_smoke(backend):
    ast = parse(_smoke_shader(backend, SMOKE_SHADER, KERNEL_SMOKE_SHADER))
    generator = codegen.get_codegen(backend)
    generated = generator.generate(ast)
    assert isinstance(generated, str)
    assert generated.strip()


# Backends that refuse ADVANCED_SMOKE_SHADER's call through a Metal visible
# function table: Vulkan SPIR-V has no function pointers (SPV_INTEL_function_pointers
# requires the Kernel execution model).
# HLSL, GLSL, CUDA, HIP, Mojo and WGSL have no function tables, so `visible_function_table vft;` must not be copied into their output.
ADVANCED_SMOKE_REFUSALS = {
    "vulkan": (SPIRVBuiltinLoweringError, "no function pointers"),
    # rust-gpu has no function tables or indirect command buffers: the calls through them are refused by name.
    "rust": (LoweringRefused, r"'vft\[0\]' has no rust-gpu lowering"),
    # OpenCL C has no function pointers, so a function table has no spelling there.
    "opencl": (LoweringRefused, "visible_function_table has no OpenCL C spelling"),
    # Slang has no function tables either; its output refuses the foreign type by name instead of copying it.
    "slang": (
        LoweringRefused,
        "the built-in type 'visible_function_table' of another language has no Slang spelling",
    ),
    **{
        backend: (
            LoweringRefused,
            f"the built-in type 'visible_function_table' has no {label} spelling",
        )
        for backend, label in (
            ("directx", "DirectX"),
            ("opengl", "OpenGL"),
            ("webgl", "WebGL"),
            ("cuda", "CUDA"),
            ("hip", "HIP"),
            ("mojo", "Mojo"),
            ("wgsl", "WGSL"),
        )
    },
}


@pytest.mark.parametrize("backend", codegen.backend_names())
def test_backend_codegen_advanced_smoke(backend):
    ast = parse(
        _smoke_shader(backend, ADVANCED_SMOKE_SHADER, ADVANCED_KERNEL_SMOKE_SHADER)
    )
    generator = codegen.get_codegen(backend)
    if backend in ADVANCED_SMOKE_REFUSALS:
        error_type, message = ADVANCED_SMOKE_REFUSALS[backend]
        with pytest.raises(error_type, match=message):
            generator.generate(ast)
        return
    generated = generator.generate(ast)
    assert isinstance(generated, str)
    assert generated.strip()


@pytest.mark.parametrize("backend", codegen.backend_names())
def test_backend_extension_is_available(backend):
    ext = codegen.get_backend_extension(backend)
    assert ext is not None
    assert ext.startswith(".")


@pytest.mark.parametrize("backend", TRANSLATE_API_ROUNDTRIP_BACKENDS)
def test_translate_api_roundtrip(tmp_path, backend):
    """Verify the crosstl.translate() API works end-to-end with a CGL file."""
    import crosstl

    cgl_file = tmp_path / "test_shader.cgl"
    cgl_file.write_text(
        _smoke_shader(backend, SMOKE_SHADER, KERNEL_SMOKE_SHADER), encoding="utf-8"
    )

    output = crosstl.translate(str(cgl_file), backend=backend)
    assert isinstance(output, str)
    assert len(output) > 50, f"{backend} output too small: {len(output)}"


@pytest.mark.parametrize("backend", sorted(KERNEL_ONLY_BACKENDS))
@pytest.mark.parametrize(
    ("shader", "stages"),
    [(SMOKE_SHADER, ("fragment", "vertex")), (ADVANCED_SMOKE_SHADER, ("vertex",))],
)
def test_kernel_only_backends_refuse_graphics_stages(backend, shader, stages):
    with pytest.raises(StageUnsupportedError) as raised:
        codegen.get_codegen(backend).generate(parse(shader))
    assert raised.value.stages == stages
    assert raised.value.missing_capabilities == tuple(
        f"{backend}.stage.{stage}" for stage in stages
    )
