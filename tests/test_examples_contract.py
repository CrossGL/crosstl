import re
import shutil
import subprocess
from pathlib import Path

import pytest

import crosstl
import crosstl.translator
import crosstl.translator.codegen as codegen
from crosstl.translator.diagnostics import TranslationDiagnostic
from tests.stage_entry_helpers import translate_each_entry

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_ROOT = ROOT / "examples"

FULL_BACKEND_EXAMPLES = (
    "advanced/ArrayTest.cgl",
    "compute/ParticleSimulation.cgl",
    "gpu_computing/MatrixMultiplication.cgl",
    "graphics/PerlinNoise.cgl",
    "graphics/SimpleShader.cgl",
)

# Every example except GenericPatternMatching, whose generic functions SPIR-V output refuses until they are
# monomorphized.
VULKAN_EXAMPLES = (
    "advanced/ArrayTest.cgl",
    "compute/ParticleSimulation.cgl",
    "cross_platform/UniversalPBRShader.cgl",
    "gpu_computing/MatrixMultiplication.cgl",
    "graphics/ComplexShader.cgl",
    "graphics/PerlinNoise.cgl",
    "graphics/SimpleShader.cgl",
)

WEBGL_COMPUTE_EXAMPLE_DIAGNOSTICS = (
    ("compute/ParticleSimulation.cgl", "webgl"),
    ("gpu_computing/MatrixMultiplication.cgl", "webgl"),
)
WEBGL_COMPUTE_EXAMPLE_DIAGNOSTIC_CASES = set(WEBGL_COMPUTE_EXAMPLE_DIAGNOSTICS)
# The warp-optimized kernel exchanges values with __shfl_down_sync after a lane-dependent break. WGSL rejects the
# workgroup barrier that emulates a warp shuffle outside uniform control flow (WGSL section 15.2), and its subgroups
# have an implementation-chosen size, so the shuffle is refused with a typed diagnostic.
CUDA_WARP_EXAMPLE_DIAGNOSTICS = (("gpu_computing/MatrixMultiplication.cgl", "wgsl"),)
# Mojo has no lowering of warp shuffles, so the same kernel is refused rather than given a one-lane stand-in.
MOJO_WARP_EXAMPLE_REFUSALS = (("gpu_computing/MatrixMultiplication.cgl", "mojo"),)

# CUDA and HIP declare only __global__ kernels, and OpenCL C only __kernel functions, so every example with a vertex
# or fragment entry is refused there.
KERNEL_ONLY_EXAMPLE_REFUSALS = tuple(
    (relative_path, backend)
    for relative_path in (
        "advanced/ArrayTest.cgl",
        "advanced/GenericPatternMatching.cgl",
        "cross_platform/UniversalPBRShader.cgl",
        "graphics/ComplexShader.cgl",
        "graphics/PerlinNoise.cgl",
        "graphics/SimpleShader.cgl",
    )
    for backend in ("cuda", "hip", "opencl")
)

MOJO_PLACEHOLDER_MARKERS = (
    "# CrossGL builtin placeholders",
    "# CrossGL GPU builtin placeholders",
    "# CrossGL resource placeholders",
    "# CrossGL geometry stream placeholders",
    "# CrossGL tessellation patch placeholders",
    "# CrossGL mesh/task placeholders",
    "# CrossGL synchronization placeholders",
    "# CrossGL wave/subgroup placeholders",
    "# CrossGL ray tracing placeholders",
)
MOJO_PLACEHOLDER_EXAMPLE_CASES = (
    (
        "cross_platform/UniversalPBRShader.cgl",
        "mojo",
        ("# CrossGL resource placeholders",),
    ),
    (
        "graphics/ComplexShader.cgl",
        "mojo",
        ("# CrossGL resource placeholders",),
    ),
)
# Mojo has no global variables, and a storage block declared outside a function is not a kernel argument yet
# (#2338), so Mojo output refuses these examples and names the declaration.
MOJO_MODULE_VARIABLE_EXAMPLE_REFUSALS = (
    ("compute/ParticleSimulation.cgl", "mojo", "particle_buffer: ParticleBuffer"),
)
# Rust output writes rust-gpu kernels and refuses, by construct, what rust-gpu cannot express yet: uniform structs
# whose std140 offsets differ from the #[repr(C)] glam layout, storage blocks declared outside an entry point, buffer
# pointers passed to helpers and warp shuffles.
RUST_EXAMPLE_REFUSALS = (
    (
        "compute/ParticleSimulation.cgl",
        "rust",
        "is not lowered to a rust-gpu entry-point parameter",
    ),
    (
        "gpu_computing/MatrixMultiplication.cgl",
        "rust",
        "'__shfl_down_sync' has no rust-gpu lowering",
    ),
)
# OpenCL C output refuses, by construct, what it has no faithful spelling for yet: a 3-lane vector inside a buffer
# structure, whose OpenCL C float3 takes 16 bytes where the std430 vec3 leaves its last 4 to the next member
# (OpenCL C 3.0 section 6.3.5), and warp shuffles.
OPENCL_EXAMPLE_REFUSALS = (
    (
        "compute/ParticleSimulation.cgl",
        "opencl",
        "holds the 3-lane vector member",
    ),
    (
        "gpu_computing/MatrixMultiplication.cgl",
        "opencl",
        "'__shfl_down_sync' is neither a program function nor an OpenCL C built-in",
    ),
)
MOJO_PLACEHOLDER_EXAMPLE_CASE_KEYS = {
    (relative_path, backend)
    for relative_path, backend, _markers in MOJO_PLACEHOLDER_EXAMPLE_CASES
}
FULL_BACKEND_EXAMPLE_CASES = tuple(
    (relative_path, backend)
    for relative_path in FULL_BACKEND_EXAMPLES
    for backend in codegen.backend_names()
    if (relative_path, backend) not in WEBGL_COMPUTE_EXAMPLE_DIAGNOSTIC_CASES
    and (relative_path, backend) not in CUDA_WARP_EXAMPLE_DIAGNOSTICS
    and (relative_path, backend) not in MOJO_WARP_EXAMPLE_REFUSALS
    and (relative_path, backend) not in MOJO_PLACEHOLDER_EXAMPLE_CASE_KEYS
    and (relative_path, backend)
    not in {(path, name) for path, name, _ in MOJO_MODULE_VARIABLE_EXAMPLE_REFUSALS}
    and (relative_path, backend)
    not in {(path, name) for path, name, _ in RUST_EXAMPLE_REFUSALS}
    and (relative_path, backend)
    not in {(path, name) for path, name, _ in OPENCL_EXAMPLE_REFUSALS}
    and (relative_path, backend) not in KERNEL_ONLY_EXAMPLE_REFUSALS
)

KNOWN_PRIMARY_GRAPHICS_GAPS = ()

PRIMARY_GRAPHICS_FIXED_CASES = (
    ("advanced/GenericPatternMatching.cgl", "directx"),
    ("advanced/GenericPatternMatching.cgl", "metal"),
    ("advanced/GenericPatternMatching.cgl", "opengl"),
    ("advanced/GenericPatternMatching.cgl", "webgl"),
    ("cross_platform/UniversalPBRShader.cgl", "directx"),
    ("cross_platform/UniversalPBRShader.cgl", "metal"),
    ("cross_platform/UniversalPBRShader.cgl", "opengl"),
    ("cross_platform/UniversalPBRShader.cgl", "webgl"),
    ("cross_platform/UniversalPBRShader.cgl", "wgsl"),
    ("graphics/ComplexShader.cgl", "directx"),
    ("graphics/ComplexShader.cgl", "metal"),
    ("graphics/ComplexShader.cgl", "opengl"),
    ("graphics/ComplexShader.cgl", "webgl"),
    ("graphics/ComplexShader.cgl", "wgsl"),
)

ADDITIONAL_FIXED_CASES = (("cross_platform/UniversalPBRShader.cgl", "slang"),)

GENERIC_FUNCTION_UNSUPPORTED_BACKEND_CASES = (
    (
        "advanced/GenericPatternMatching.cgl",
        "mojo",
        "Mojo generic payload enum specializations must be concrete",
    ),
    (
        "advanced/GenericPatternMatching.cgl",
        "slang",
        # The generic structures are specialized; an enum payload of type str is not (#4201).
        "the built-in type 'str' of another language has no Slang spelling",
    ),
)

KNOWN_PRIMARY_GRAPHICS_DIAGNOSTICS = (
    (
        "advanced/GenericPatternMatching.cgl",
        "wgsl",
        ValueError,
        "WGSL target cannot specialize generic struct Option; "
        "member OptionType uses unsupported EnumNode",
    ),
)


def _example_path(relative_path):
    return EXAMPLES_ROOT / relative_path


def _assert_generated_output_has_no_internal_failures(generated):
    assert isinstance(generated, str)
    assert generated.strip()
    assert "Traceback" not in generated
    assert "NotImplemented" not in generated
    assert "<crosstl." not in generated
    assert "MatchNode(" not in generated
    assert "ConstructorNode(" not in generated
    assert "NamedType(" not in generated
    assert "Result_T" not in generated
    assert "Vec3_T" not in generated
    assert "T::zero" not in generated
    assert "T::one" not in generated
    assert "unsupported CUDA match" not in generated
    assert "unsupported HIP match" not in generated
    assert "unsupported Slang match" not in generated


def _assert_generated_output_is_usable(generated):
    _assert_generated_output_has_no_internal_failures(generated)
    for marker in MOJO_PLACEHOLDER_MARKERS:
        assert marker not in generated


@pytest.mark.parametrize("example_path", sorted(EXAMPLES_ROOT.rglob("*.cgl")))
def test_checked_in_examples_parse_as_crossgl(example_path):
    crosstl.translator.parse(example_path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("relative_path", VULKAN_EXAMPLES)
def test_vulkan_example_outputs_validate_with_spirv_tools(tmp_path, relative_path):
    spirv_as = shutil.which("spirv-as")
    spirv_val = shutil.which("spirv-val")
    if spirv_as is None or spirv_val is None:
        pytest.skip("spirv-as and spirv-val are not installed")

    spvasm_path = tmp_path / f"{Path(relative_path).stem}.spvasm"
    spvasm_path.write_text(
        crosstl.translate(
            str(_example_path(relative_path)), backend="vulkan", format_output=False
        ),
        encoding="utf-8",
    )
    binary_path = tmp_path / f"{spvasm_path.stem}.spv"
    assemble = subprocess.run(
        [spirv_as, str(spvasm_path), "-o", str(binary_path)],
        capture_output=True,
        text=True,
    )
    assert assemble.returncode == 0, assemble.stderr

    validate = subprocess.run(
        [spirv_val, str(binary_path)],
        capture_output=True,
        text=True,
    )
    assert validate.returncode == 0, validate.stderr


@pytest.mark.parametrize("relative_path,backend", FULL_BACKEND_EXAMPLE_CASES)
def test_portable_examples_translate_to_all_registered_backends(relative_path, backend):
    # GLSL holds one compute entry per unit, so an example with two kernels is translated per kernel there.
    artifacts = translate_each_entry(
        _example_path(relative_path), backend, format_output=False
    )

    assert artifacts
    for generated in artifacts.values():
        _assert_generated_output_is_usable(generated)


@pytest.mark.parametrize("relative_path,backend", WEBGL_COMPUTE_EXAMPLE_DIAGNOSTICS)
def test_webgl_compute_examples_report_actionable_diagnostics(relative_path, backend):
    with pytest.raises(
        ValueError,
        match="WebGL target does not support shader stage\\(s\\): compute",
    ):
        crosstl.translate(
            str(_example_path(relative_path)), backend=backend, format_output=False
        )


@pytest.mark.parametrize("relative_path,backend", CUDA_WARP_EXAMPLE_DIAGNOSTICS)
def test_cuda_warp_examples_report_typed_refusals(relative_path, backend):
    with pytest.raises(TranslationDiagnostic) as raised:
        crosstl.translate(
            str(_example_path(relative_path)), backend=backend, format_output=False
        )
    assert raised.value.code == (
        f"project.translate.{backend}-cuda-warp-intrinsic-unsupported"
    )


@pytest.mark.parametrize("relative_path,backend", KERNEL_ONLY_EXAMPLE_REFUSALS)
def test_graphics_examples_are_refused_on_kernel_only_targets(relative_path, backend):
    with pytest.raises(TranslationDiagnostic) as raised:
        crosstl.translate(
            str(_example_path(relative_path)), backend=backend, format_output=False
        )
    assert raised.value.code == f"project.translate.{backend}-stage-unsupported"
    assert raised.value.stages == ("fragment", "vertex")


@pytest.mark.parametrize("relative_path,backend", MOJO_WARP_EXAMPLE_REFUSALS)
def test_mojo_warp_examples_report_typed_refusals(relative_path, backend):
    with pytest.raises(TranslationDiagnostic) as raised:
        crosstl.translate(
            str(_example_path(relative_path)), backend=backend, format_output=False
        )
    assert raised.value.code == "project.translate.mojo-refused"
    assert "warp" in str(raised.value)


@pytest.mark.parametrize(
    "relative_path,backend,declaration", MOJO_MODULE_VARIABLE_EXAMPLE_REFUSALS
)
def test_mojo_module_variable_examples_report_typed_refusals(
    relative_path, backend, declaration
):
    with pytest.raises(TranslationDiagnostic) as raised:
        crosstl.translate(
            str(_example_path(relative_path)), backend=backend, format_output=False
        )
    assert raised.value.code == "project.translate.mojo-refused"
    assert f"declared outside a function ({declaration})" in str(raised.value)


@pytest.mark.parametrize("relative_path,backend,construct", RUST_EXAMPLE_REFUSALS)
def test_rust_examples_report_typed_refusals(relative_path, backend, construct):
    with pytest.raises(TranslationDiagnostic) as raised:
        crosstl.translate(
            str(_example_path(relative_path)), backend=backend, format_output=False
        )
    assert raised.value.code == "project.translate.rust-lowering-unsupported"
    assert construct in str(raised.value)


@pytest.mark.parametrize("relative_path,backend,construct", OPENCL_EXAMPLE_REFUSALS)
def test_opencl_examples_report_typed_refusals(relative_path, backend, construct):
    with pytest.raises(TranslationDiagnostic) as raised:
        crosstl.translate(
            str(_example_path(relative_path)), backend=backend, format_output=False
        )
    assert raised.value.code == "project.translate.opencl-lowering-unsupported"
    assert construct in str(raised.value)


@pytest.mark.parametrize(
    "relative_path,backend,expected_markers", MOJO_PLACEHOLDER_EXAMPLE_CASES
)
def test_mojo_placeholder_examples_are_tracked(
    relative_path, backend, expected_markers
):
    generated = crosstl.translate(
        str(_example_path(relative_path)), backend=backend, format_output=False
    )

    _assert_generated_output_has_no_internal_failures(generated)
    for marker in expected_markers:
        assert marker in generated


@pytest.mark.parametrize("relative_path,backend", KNOWN_PRIMARY_GRAPHICS_GAPS)
def test_known_primary_graphics_example_gaps_are_tracked(relative_path, backend):
    generated = crosstl.translate(
        str(_example_path(relative_path)), backend=backend, format_output=False
    )

    _assert_generated_output_is_usable(generated)


@pytest.mark.parametrize("relative_path,backend", PRIMARY_GRAPHICS_FIXED_CASES)
def test_primary_graphics_examples_with_stage_local_resources_translate(
    relative_path, backend
):
    generated = crosstl.translate(
        str(_example_path(relative_path)), backend=backend, format_output=False
    )

    _assert_generated_output_is_usable(generated)
    if relative_path == "advanced/GenericPatternMatching.cgl":
        for marker in (
            "Option_Self",
            "Vec3_T",
            "Result_Vec3_T_MathError",
            "Result_T_MathError",
            "None(",
            ".add(",
            ".mul(",
            "T::one",
            "T::zero",
            "safe_divide(",
        ):
            assert marker not in generated
        assert re.search(r"\bT\b", generated) is None
        assert re.search(r"\bstr\b", generated) is None


@pytest.mark.parametrize("relative_path,backend", ADDITIONAL_FIXED_CASES)
def test_additional_fixed_examples_translate(relative_path, backend):
    generated = crosstl.translate(
        str(_example_path(relative_path)), backend=backend, format_output=False
    )

    _assert_generated_output_is_usable(generated)
    if backend == "slang":
        assert "unsupported Slang match" not in generated


@pytest.mark.parametrize(
    "relative_path,backend,message", GENERIC_FUNCTION_UNSUPPORTED_BACKEND_CASES
)
def test_generic_function_examples_report_backend_diagnostics(
    relative_path, backend, message
):
    with pytest.raises(ValueError, match=re.escape(message)):
        crosstl.translate(
            str(_example_path(relative_path)), backend=backend, format_output=False
        )


@pytest.mark.parametrize(
    "relative_path,backend,exc_type,message", KNOWN_PRIMARY_GRAPHICS_DIAGNOSTICS
)
def test_known_primary_graphics_example_gaps_report_actionable_diagnostics(
    relative_path, backend, exc_type, message
):
    with pytest.raises(exc_type, match=re.escape(message)):
        crosstl.translate(
            str(_example_path(relative_path)), backend=backend, format_output=False
        )
