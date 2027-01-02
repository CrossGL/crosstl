"""Scheduled runtime jobs must actually exercise their selected tests."""

import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github/workflows/full-tests.yml"


def _step(job, name):
    return next(step for step in job["steps"] if step.get("name") == name)


def test_linux_checks_the_webgpu_comparator_after_installing_its_tools():
    path = WORKFLOW.with_name("coverage.yml")
    job = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]["linux"]
    check = _step(job, "Check WGSL validation and WebGPU readbacks")
    for name in ("Install Mesa llvmpipe and lavapipe", "Install naga", "Activate Tint"):
        assert job["steps"].index(_step(job, name)) < job["steps"].index(check)
    assert not check.get("if") and not check.get("continue-on-error")
    assert check["run"].startswith("python -m tools.pytest_required ")
    assert {arg for arg in check["run"].split() if arg.startswith("tests/")} == {
        f"tests/coverage/test_tint.py::{name}"
        for name in (
            "test_tint_requires_the_subgroups_directive",
            "test_election_readback_catches_an_inverted_result",
            "test_workgroup_readback_checks_the_first_lane_and_the_trailing_guard",
            "test_all_wgsl_workgroup_array_probes_run_in_both_directions",
            "test_webgpu_sampling_checks_texels_bias_and_depth",
        )
    }


def test_rust_matrix_installs_both_drivers_and_draws_before_measuring():
    workflow = yaml.safe_load(
        WORKFLOW.with_name("coverage.yml").read_text(encoding="utf-8")
    )
    rust = workflow["jobs"]["rust"]
    steps = rust["steps"]
    vulkan = _step(rust, "Install Mesa lavapipe")
    egl = _step(rust, "Install Mesa llvmpipe for the matrix")
    check = _step(rust, "Check Rust and OpenGL ES viewport readbacks")
    measure = _step(rust, "Measure the translation matrix")
    assert (
        steps.index(vulkan)
        < steps.index(egl)
        < steps.index(check)
        < steps.index(measure)
    )
    assert {"libvulkan-dev", "mesa-vulkan-drivers"} <= set(
        vulkan["with"]["packages"].split()
    )
    assert egl["uses"] == "./.github/actions/apt-install"
    assert {"libegl1", "libegl-mesa0", "libgl1", "libgl1-mesa-dri"} <= set(
        egl["with"]["packages"].split()
    )
    for step in (egl, check):
        assert step["if"] == measure["if"]
        assert not step.get("continue-on-error")
    assert check["env"]["CROSSTL_CONFORMANCE_MESA"] == "host"
    assert check["env"]["CROSSTL_CONFORMANCE_NATIVE"] == "1"
    assert shlex.split(check["run"]) == [
        "python",
        "-m",
        "tools.pytest_required",
        "-q",
        "-rs",
        "tests/coverage/test_gles_viewport_pairs.py::test_rust_and_es_draw_both_viewports",
    ]


def test_rust_triangle_checks_use_the_matrix_toolchain_after_upload():
    workflow = yaml.safe_load(
        WORKFLOW.with_name("coverage.yml").read_text(encoding="utf-8")
    )
    rust = workflow["jobs"]["rust"]
    steps = rust["steps"]
    check = _step(rust, "Check Rust triangle hit stages on lavapipe")
    measure = _step(rust, "Measure the translation matrix")
    upload = next(s for s in steps if s.get("with", {}).get("name") == "coverage-rust")
    assert steps.index(measure) < steps.index(upload) < steps.index(check)
    assert check["if"] == measure["if"]
    assert check["timeout-minutes"] == 3 and not check.get("continue-on-error")
    assert check["env"]["CROSSTL_CONFORMANCE_MESA"] == "host"
    assert check["env"]["CROSSTL_CONFORMANCE_NATIVE"] == "1"
    assert check["run"].split() == [
        "python",
        "-m",
        "tools.pytest_required",
        "-q",
        "-rs",
        "tests/coverage/test_vulkan_rust_triangles.py",
    ]


def test_rust_matrix_runs_the_wgsl_reference_and_checks_a_mutated_translation():
    workflow = yaml.safe_load(
        WORKFLOW.with_name("coverage.yml").read_text(encoding="utf-8")
    )
    linux, rust = (workflow["jobs"][name] for name in ("linux", "rust"))
    steps = rust["steps"]
    measure = _step(rust, "Measure the translation matrix")
    restore = _step(rust, "Restore Tint for the matrix")
    install = _step(rust, "Install Tint for the matrix")
    activate = _step(rust, "Activate Tint for the matrix")
    check = _step(rust, "Check WGSL references for Rust translations")
    upload = next(
        step for step in steps if step.get("with", {}).get("name") == "coverage-rust"
    )
    ordered = [
        _step(rust, "Install naga for the matrix"),
        restore,
        install,
        activate,
        measure,
        upload,
        check,
    ]
    assert sorted(ordered, key=steps.index) == ordered
    condition = (
        "github.event_name == 'schedule' || github.event_name == 'workflow_dispatch'"
    )
    assert all(step["if"] == condition for step in (restore, activate, measure, check))
    assert restore["id"] == "tint"
    assert restore["with"] == _step(linux, "Restore Tint")["with"]
    assert install["if"] == f"({condition}) && steps.tint.outputs.cache-hit != 'true'"
    assert install["run"] == _step(linux, "Install Tint (npm webgpu)")["run"]
    assert activate["run"] == _step(linux, "Activate Tint")["run"]
    assert check["env"]["CROSSTL_CONFORMANCE_MESA"] == "host"
    assert not check.get("continue-on-error")
    assert shlex.split(check["run"]) == [
        "python",
        "-m",
        "tools.pytest_required",
        "-q",
        "-rs",
        "tests/coverage/test_wgsl_reference.py::test_wgsl_barrier_reference_matches_only_the_unmodified_translation[rust]",
    ]


def test_rust_matrix_checks_semantic_ids_and_final_column_after_upload():
    workflow = yaml.safe_load(
        WORKFLOW.with_name("coverage.yml").read_text(encoding="utf-8")
    )
    rust = workflow["jobs"]["rust"]
    steps = rust["steps"]
    check = _step(rust, "Check Rust matrix operations on lavapipe")
    upload = next(
        step for step in steps if step.get("with", {}).get("name") == "coverage-rust"
    )
    for name in (
        "Install pinned glslang and SPIRV-Tools",
        "Install Mesa lavapipe",
        "Install rust-gpu ${{ env.RUST_GPU_VERSION }}",
        "Measure coverage",
    ):
        assert steps.index(_step(rust, name)) < steps.index(upload)
    assert steps.index(upload) < steps.index(check)
    assert (
        check["if"]
        == "github.event_name == 'schedule' || github.event_name == 'workflow_dispatch'"
    )
    assert check["timeout-minutes"] == 3
    assert check["env"]["CROSSTL_CONFORMANCE_MESA"] == "host"
    assert not check.get("continue-on-error")
    assert shlex.split(check["run"]) == [
        "python",
        "-m",
        "tools.pytest_required",
        "-q",
        "-rs",
        "tests/coverage/test_rust_glam.py::test_only_output_addressing_is_removed_from_matrix_semantics",
        "tests/coverage/test_rust_glam.py::test_glam_translation_in_the_last_column_reaches_lavapipe",
    ]


def test_linux_checks_the_interface_and_readback_of_each_spirv_compiler():
    path = WORKFLOW.with_name("coverage.yml")
    job = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]["linux"]
    check = _step(job, "Check SPIR-V interfaces and readbacks on lavapipe")
    for name in (
        "Install pinned Linux DXC",
        "Install pinned glslang and SPIRV-Tools",
        "Install Mesa llvmpipe and lavapipe",
        "Install naga",
        "Activate Tint",
        "Install slangc ${{ env.SLANG_VERSION }}",
    ):
        assert job["steps"].index(_step(job, name)) < job["steps"].index(check)
    assert not check.get("if") and not check.get("continue-on-error")
    assert check["env"]["CROSSTL_CONFORMANCE_MESA"] == "host"
    args = shlex.split(check["run"])
    assert args[:3] == ["python", "-m", "tools.pytest_required"]
    assert {arg for arg in args if arg.startswith("tests/")} == {
        f"tests/coverage/test_execution_runtimes.py::{name}[{language}]"
        for name in (
            "test_the_native_probe_runs_as_the_spirv_its_compiler_writes",
            "test_the_reference_compiler_keeps_the_harness_interface",
        )
        for language in ("hlsl", "slang", "wgsl")
    } | {
        "tests/coverage/test_wgsl_election.py::test_election_rejects_an_inverted_vulkan_result",
        "tests/coverage/test_comparison_masks.py::test_hlsl_wrong_operator_requires_a_good_reference",
    }


def test_each_vendor_checks_the_symbols_in_its_own_module():
    path = WORKFLOW.with_name("coverage.yml")
    job = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]["compute"]
    check = _step(job, "Check compiled kernel and buffer names")
    assert check["if"] == "matrix.backend == 'cuda' || matrix.backend == 'hip'"
    assert check["env"]["BACKEND"] == "${{ matrix.backend }}"
    assert not check.get("continue-on-error")
    legs = {leg["backend"] for leg in job["strategy"]["matrix"]["include"]}
    for target, compiler in (("cuda", "nvcc"), ("hip", "hipcc")):
        assert target in legs
        install = next(s for s in job["steps"] if compiler in s.get("name", ""))
        assert install["if"] == f"matrix.backend == '{target}'"
        assert job["steps"].index(install) < job["steps"].index(check)
    assert "python -m pip install pytest==" in check["run"]
    assert "python -m tools.pytest_required" in check["run"]
    assert (
        '"tests/test_translator/test_cuda_hip_native_runtime.py::'
        'test_the_vendor_compiler_keeps_the_names_that_the_host_needs[$BACKEND]"'
        in check["run"]
    )


def test_optional_frontends_compile_the_original_programs_and_round_trips():
    from tools.coverage.validators import HIP_ARCH

    job = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["frontend-smoke"]
    coverage = yaml.safe_load(
        WORKFLOW.with_name("coverage.yml").read_text(encoding="utf-8")
    )
    vendors = coverage["jobs"]["compute"]["steps"]
    assert job["runs-on"] == "ubuntu-24.04"
    assert job["strategy"]["fail-fast"] is False
    assert job["env"]["HCC_AMDGPU_TARGET"] == HIP_ARCH
    assert job["name"] == "Native frontend (${{ matrix.compiler }})"
    verify = _step(job, "Verify the compiler")
    assert verify["env"]["COMPILER"] == "${{ matrix.compiler }}"
    assert 'command -v "$COMPILER"' in verify["run"]
    assert '"$COMPILER" --version' in verify["run"]
    assert not verify.get("continue-on-error")
    expected = {
        "nvcc": {
            "CUDA/test_nvcc_smoke.py",
            "CUDA/test_parameter_defaults.py::test_the_cuda_round_trip_compiles_with_nvcc",
            "CUDA/test_struct_methods.py::test_the_cuda_round_trip_compiles_with_nvcc",
            "HIP/test_struct_methods.py::test_the_round_trip_compiles[cuda]",
        },
        "hipcc": {
            "HIP/test_hipcc_smoke.py",
            "HIP/test_parameter_defaults.py::test_the_hip_round_trip_compiles_with_hipcc",
            "HIP/test_struct_methods.py::test_the_round_trip_compiles[hip]",
        },
    }
    assert set(job["strategy"]["matrix"]["compiler"]) == set(expected)
    for compiler, tests in expected.items():
        install = next(
            s for s in vendors if s.get("name", "").startswith(f"Install {compiler} ")
        )
        setup = _step(job, install["name"])
        check = _step(job, f"Compile samples with {compiler}")
        steps = job["steps"]
        assert steps.index(setup) < steps.index(verify) < steps.index(check)
        assert setup["uses"] == install["uses"]
        assert setup.get("with") == install.get("with")
        assert setup["if"] == check["if"] == f"matrix.compiler == '{compiler}'"
        assert not setup.get("continue-on-error") and not check.get("continue-on-error")
        args = shlex.split(check["run"])
        assert args[:3] == ["python", "-m", "tools.pytest_required"]
        language = {"nvcc": "cuda", "hipcc": "hip"}[compiler]
        shared = {
            f"CUDA/test_{name}.py::test_the_round_trip_compiles[{language}]"
            for name in ("bit_intrinsics", "block_votes", "pointer_math_import")
        }
        assert {arg for arg in args if arg.startswith("tests/test_backend/")} == {
            f"tests/test_backend/test_{name}" for name in tests | shared
        }
        emitted = [arg for arg in args if arg.startswith("tests/test_translator/")]
        assert len(emitted) == len(set(emitted))
        assert (
            f"tests/test_translator/test_cuda_hip_narrow_vector_names.py::test_{compiler}_accepts_narrow_vectors"
            in emitted
        )
        cube = (
            "tests/test_translator/test_codegen/test_hip_codegen.py::TestHipCodeGen::"
            "test_hip_cube_array_texels_compile_with_separate_layers_and_faces"
        )
        assert (cube in emitted) == (compiler == "hipcc")
        assert all(compiler in selector for selector in emitted if selector != cube)


def test_metal_checks_buffer_strides_and_binary64_on_a_device():
    parity = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"][
        "runtime-parity"
    ]
    assert any(
        row["adapter"] == "metal" for row in parity["strategy"]["matrix"]["include"]
    )
    setup = _step(parity, "Install the Metal Python bindings")
    check = _step(parity, "Check buffer strides and binary64 operations on Metal")
    assert parity["steps"].index(setup) < parity["steps"].index(check)
    for step in (setup, check):
        assert step["if"] == "matrix.adapter == 'metal'"
        assert not step.get("continue-on-error")
    assert "pyobjc-framework-Metal==" in setup["run"]
    command = shlex.split(check["run"])
    assert command[:3] == ["python", "-m", "tools.pytest_required"]
    assert {arg for arg in command if arg.startswith("tests/")} == {
        "tests/test_translator/test_metal_double_addition.py::test_addition_on_metal",
        "tests/test_translator/test_metal_double_word_kernels.py::test_word_kernels_on_metal",
        "tests/test_translator/test_metal_double_word_values.py::test_word_values_on_metal",
        "tests/test_translator/test_metal_double_trig.py::test_sine_and_cosine_on_metal",
        "tests/test_translator/test_metal_double_minmax.py::test_minmax_on_metal",
        "tests/test_translator/test_cuda_qualified_float_arguments.py::test_narrowed_bounds_on_metal",
        "tests/test_translator/test_metal_double_pool.py::test_pool_on_metal",
        "tests/test_translator/test_metal_double_copies.py::test_metal_moves_nan_payloads_subnormals_and_signed_zero",
        "tests/test_translator/test_metal_double_overloads.py::test_metal_selected_overload",
        "tests/test_translator/test_storage_image_overloads.py::test_forwarding_images_compiles_on_metal",
        "tests/test_translator/test_metal_threadgroup_helpers.py::test_shared_tile_values_on_metal",
        "tests/test_translator/test_metal_vector_component_casts.py::test_vector_component_references_on_metal",
        "tests/test_translator/test_metal_reference_overload_types.py::test_reference_overloads_on_metal",
        "tests/test_translator/test_metal_reference_overload_types.py::test_mixed_reference_overloads_on_metal",
        "tests/test_translator/test_metal_double_comparisons.py::test_metal_comparisons",
        "tests/test_backend/test_GLSL/test_tensor_buffers.py::test_read_and_write_dense_tensor_on_metal",
        "tests/test_translator/test_metal_scaled_indices.py::test_scaled_indices_on_metal",
        "tests/test_translator/test_metal_double_padding.py::test_zero_padding_on_metal",
        "tests/test_translator/test_metal_double_conversions.py::test_metal_conversions",
        "tests/test_translator/test_metal_double_conversions.py::test_integer_rounding_and_truncation",
        "tests/test_translator/test_metal_double_half_conversions.py::test_half_conversion_boundaries_on_metal",
        "tests/test_translator/test_metal_integer_reciprocals.py::test_integer_reciprocal_on_metal",
        "tests/test_translator/test_metal_double_float_casts.py::test_fp8_double_boundaries_on_metal",
        "tests/test_translator/test_metal_bound_array_widths.py::test_reverse_six_elements_without_touching_padding",
        "tests/test_translator/test_metal_array_list_assignment.py::test_array_list_assignment_on_metal",
        "tests/test_translator/test_metal_entry_argument_tables.py::test_entry_argument_types_on_metal",
    }


def test_directx_parity_runs_with_the_provisioned_windows_smoke_job():
    jobs = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    parity = jobs["runtime-parity"]
    adapters = parity["strategy"]["matrix"]["include"]
    assert {leg["adapter"] for leg in adapters} == {"metal", "opengl", "vulkan"}
    windows = jobs["directx-native-runtime-smoke"]
    assert windows["name"] == "Direct3D 12 Native Runtime Smoke (Windows)"
    assert windows["runs-on"] == "windows-latest"
    compiler = _step(windows, "Install DirectX Shader Compiler")
    setup = _step(windows, "Install Direct3D runtime dependencies")
    adapter = _step(windows, "Run runtime parity tests")
    smoke = _step(windows, "Run native Direct3D runtime smoke test")
    indices = [
        windows["steps"].index(step) for step in (compiler, setup, adapter, smoke)
    ]
    assert indices == sorted(indices)
    assert "GITHUB_PATH" in compiler["run"]
    assert "directx-runtime" in setup["run"] and "test" in setup["run"]
    for step in (adapter, smoke):
        assert not step.get("if") and not step.get("continue-on-error")
    assert "test_runtime_verification.py" in adapter["run"]
    assert "runtime_parity" in adapter["run"]
    assert "tools.pytest_required" in adapter["run"]
    assert smoke["env"]["CROSSTL_REQUIRE_DIRECTX_SMOKE"] == "1"
    assert "directx_runtime_smoke.py" in smoke["run"]
    assert jobs["result"]["name"] == "Complete Test Suite result"
    assert {"directx-native-runtime-smoke", "runtime-parity"} <= set(
        jobs["result"]["needs"]
    )


def test_missing_adapter_tools_fail_the_scheduled_job(tmp_path):
    jobs = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    parity = jobs["runtime-parity"]
    probe = _step(parity, "Probe runtime parity adapter availability")
    script = probe["run"].partition("python - <<'PY'\n")[2].rpartition("\nPY")[0]
    assert script
    for leg in parity["strategy"]["matrix"]["include"]:
        if leg["adapter"] == "vulkan":
            assert "glslangValidator" in leg["required_tools"].split(",")
        result = subprocess.run(
            [sys.executable, "-c", script],
            env={
                **os.environ,
                "PATH": str(tmp_path),
                "GITHUB_OUTPUT": str(tmp_path / "output"),
                "RUNTIME_PARITY_ADAPTER": leg["adapter"],
                "RUNTIME_PARITY_REQUIRED_TOOLS": leg["required_tools"],
            },
            text=True,
            capture_output=True,
        )
        assert result.returncode != 0
        assert leg["adapter"] in result.stderr
        assert all(name in result.stderr for name in leg["required_tools"].split(","))
    for name in ("Run runtime parity tests", "Run OpenGL compute runtime test"):
        step = _step(parity, name)
        assert "tools.pytest_required" in step["run"]
        assert "available" not in step.get("if", "")


@pytest.mark.parametrize("skip", ["case", "module", "empty", ""])
def test_required_checks_keep_real_passes_and_reject_skips(tmp_path, skip):
    path = tmp_path / "test_adapter.py"
    path.write_text(
        "import pytest\n"
        "def test_control(): pass\n"
        "def test_excluded(): pytest.skip()\n"
        "def test_device():\n"
        + ("    pytest.skip('no adapter')\n" if skip == "case" else "    pass\n"),
        encoding="utf-8",
    )
    paths = [str(path)]
    if skip in ("module", "empty"):
        driver = tmp_path / "test_driver.py"
        driver.write_text(
            (
                "import pytest\npytest.skip('no driver', allow_module_level=True)\n"
                if skip == "module"
                else "def test_excluded(): pass\n"
            ),
            encoding="utf-8",
        )
        paths.append(str(driver))
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.pytest_required",
            "-q",
            *paths,
            "-k",
            "not excluded",
        ],
        cwd=ROOT,
        env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == int(bool(skip))
    if skip:
        missing = "test_device" if skip == "case" else "test_driver.py"
        assert missing in result.stderr
        assert "test_control" not in result.stderr
        assert "test_excluded" not in result.stderr
    else:
        assert "2 passed" in result.stdout


def test_scheduled_linux_coverage_runs_resource_controls_after_upload():
    workflow = yaml.safe_load(
        WORKFLOW.with_name("coverage.yml").read_text(encoding="utf-8")
    )
    job = workflow["jobs"]["linux"]
    check = _step(job, "Check texture, image and counter readbacks on Mesa")
    samplers = _step(job, "Check OpenCL C samplers on PoCL and lavapipe")
    wgsl = _step(job, "Validate WGSL round trips and storage blocks")
    distances = _step(job, "Check closest-hit distances and ray vectors on lavapipe")
    flags = _step(job, "Check incoming ray flags on lavapipe")
    indices = _step(job, "Check closest-hit indices on lavapipe")
    grid = _step(job, "Check ray dispatch coordinates on lavapipe")
    triangles = _step(job, "Check triangle hit stages on lavapipe")
    triangle_io = _step(job, "Check GLSL and SPIR-V triangle stages on lavapipe")
    assert job["steps"].index(check) < job["steps"].index(samplers)
    assert job["steps"].index(samplers) < job["steps"].index(wgsl)
    assert job["steps"].index(wgsl) < job["steps"].index(distances)
    assert job["steps"].index(distances) < job["steps"].index(flags)
    assert job["steps"].index(flags) < job["steps"].index(indices)
    assert job["steps"].index(indices) < job["steps"].index(grid)
    assert job["steps"].index(grid) < job["steps"].index(triangles)
    assert job["steps"].index(triangles) < job["steps"].index(triangle_io)
    before = job["steps"][: job["steps"].index(check)]
    # The HLSL dimension check loads the WGSL arrayLength feature offline.
    assert any(
        step.get("uses") == "./.github/actions/coverage-sources" for step in before
    )
    assert (
        check["env"]["CROSSTL_COVERAGE_CACHE"]
        == _step(job, "Measure coverage")["env"]["CROSSTL_COVERAGE_CACHE"]
    )
    assert any(
        step.get("uses", "").startswith("actions/upload-artifact@")
        and step["with"]["name"] == "coverage-linux"
        for step in before
    )
    for name in (
        "Install pinned Linux DXC",
        "Install pinned glslang and SPIRV-Tools",
        "Install Mesa llvmpipe and lavapipe",
        "Install naga",
    ):
        assert _step(job, name) in before
    install = _step(job, "Install CrossTL")
    assert install in before
    assert "pyopencl==" in install["run"]
    assert "pocl-binary-distribution==" in install["run"]
    for action in ("install-slangc", "install-rust-gpu"):
        provision = next(
            step for step in before if step.get("uses") == f"./.github/actions/{action}"
        )
        assert provision.get("if", check["if"]) == check["if"]
    for step in (
        check,
        samplers,
        wgsl,
        distances,
        flags,
        indices,
        grid,
        triangles,
        triangle_io,
    ):
        assert (
            step["if"]
            == "github.event_name == 'schedule' || github.event_name == 'workflow_dispatch'"
        )
        assert not step.get("continue-on-error")
    for step in (
        check,
        samplers,
        distances,
        flags,
        indices,
        grid,
        triangles,
        triangle_io,
    ):
        assert step["env"]["CROSSTL_CONFORMANCE_NATIVE"] == "1"
        assert step["env"]["CROSSTL_CONFORMANCE_MESA"] == "host"
    required = ["python", "-m", "tools.pytest_required", "-q", "-rs"]
    assert check["run"].split() == [
        *required,
        "tests/conformance/test_glsl_resources.py::test_coverage_compares_resource_reads_on_llvmpipe",
        "tests/conformance/test_glsl_resources.py::test_llvmpipe_compares_storage_writes",
        "tests/conformance/test_vulkan_draw.py::test_lavapipe_draw_reads_every_pixel",
        "tests/coverage/test_vulkan_clip.py::test_clip_checks_both_components_and_depth_on_lavapipe",
        "tests/coverage/test_vulkan_helper_lane.py::test_slang_helper_call_exposes_each_axis_on_lavapipe",
        "tests/coverage/test_vulkan_fragments.py::test_storing_the_clear_color_cannot_pass_as_discard",
        "tests/conformance/test_vulkan_draw.py::test_lavapipe_draw_reads_point_coordinates",
        "tests/conformance/test_vulkan_draw.py::test_lavapipe_draw_keeps_each_sample",
        "tests/conformance/test_vulkan_draw.py::test_lavapipe_draw_routes_both_halves",
        "tests/conformance/test_vulkan_draw.py::test_lavapipe_captures_vertex_positions",
        "tests/conformance/test_vulkan_geometry.py::test_observe_position_of_each_emitted_point",
        "tests/coverage/test_vulkan_geometry.py::test_geometry_positions_match_a_verified_reference",
        "--next-group",
        "-q",
        "-rs",
        "tests/coverage/test_vulkan_emissions.py::test_each_call_writes_both_its_own_pixels_and_feedback",
        "tests/conformance/test_vulkan_patches.py::test_each_patch_has_one_observable_triangle",
        "tests/coverage/test_vulkan_tessellation.py::test_compare_positions_before_clipping",
        "tests/conformance/test_vulkan_patches.py::test_full_input_patch_still_emits_three_points",
        "tests/coverage/test_vulkan_control.py::test_native_patch_values_are_the_first_gate",
        "tests/conformance/test_vulkan_mesh.py::test_mesh_triangle_observes_only_three_front_pixels",
        "tests/coverage/test_vulkan_mesh.py::test_mesh_triangle_requires_verified_pixels",
        "--next-group",
        "-q",
        "-rs",
        "tests/coverage/test_vulkan_hit_kind.py::test_hit_kind_checks_both_reports_and_the_masked_miss",
        "tests/conformance/test_vulkan_resources.py::test_coverage_compares_resource_reads_on_lavapipe",
        "tests/conformance/test_vulkan_resources.py::test_lavapipe_compares_storage_image_sample_counts",
        "tests/conformance/test_vulkan_resources.py::test_lavapipe_compares_storage_writes",
        "tests/conformance/test_vulkan_resources.py::test_wgsl_reads_the_same_row_and_layer_as_hlsl",
        "tests/coverage/test_hlsl_texels.py::test_vulkan_typed_texels_require_a_valid_native_readback",
        "tests/coverage/test_hlsl_buffer_reads.py::test_read_every_typed_texel_on_lavapipe",
        "tests/coverage/test_hlsl_byte_reads.py::test_hlsl_byte_loads_follow_the_supplied_address_on_lavapipe",
        "tests/coverage/test_hlsl_dimensions.py::test_hlsl_buffer_dimensions_on_lavapipe",
        "tests/coverage/test_wgsl_output.py::test_specialization_matches_the_wgsl_result_and_detects_a_changed_sum",
        "--next-group",
        "-q",
        "-rs",
        "tests/coverage/test_wgsl_output.py::test_rust_barrier_rejects_a_wgsl_read_of_the_writers_own_word",
        "tests/test_translator/test_private_view_writes.py",
        "tests/test_translator/test_union_buffer_lane_writes.py::test_concurrent_subword_updates_keep_every_lane_and_guard",
        "tests/test_translator/test_union_shared_byte_writes.py",
        "tests/test_translator/test_barrier_exits.py::test_the_invocations_that_stay_compute_what_they_did",
        "tests/test_translator/test_barrier_exits.py::test_pointers_formed_after_an_early_return_follow_their_index",
        "tests/test_translator/test_barrier_exits.py::test_partial_columns_keep_the_entire_group_at_the_barrier",
    ]
    assert samplers["run"].split() == [
        *required,
        "tests/conformance/test_opencl_sampling.py::test_translated_sampler_reads_match_pocl",
    ]
    assert wgsl["env"]["CROSSTL_REQUIRE_WGSL_VALIDATORS"] == "1"
    assert wgsl["run"].split() == [
        *required,
        "tests/test_backend/test_WGSL/test_importer.py",
        "tests/test_backend/test_WGSL/test_several_entries.py",
        "tests/test_backend/test_WGSL/test_storage_blocks.py",
    ]
    assert distances["timeout-minutes"] == 4
    assert distances["run"].split() == [
        *required,
        "tests/coverage/test_vulkan_hit_distances.py",
        "tests/coverage/test_vulkan_hit_vectors.py",
    ]
    assert flags["timeout-minutes"] == 2
    assert flags["run"].split() == [
        *required,
        "tests/coverage/test_vulkan_hit_flags.py",
    ]
    assert indices["timeout-minutes"] == 4
    assert indices["run"].split() == [
        *required,
        "tests/coverage/test_vulkan_hit_indices.py",
    ]
    assert grid["timeout-minutes"] == 3
    assert grid["run"].split() == [
        *required,
        "tests/coverage/test_vulkan_hit_grid.py",
    ]
    assert triangles["timeout-minutes"] == 3
    assert triangles["run"].split() == [
        *required,
        "tests/coverage/test_vulkan_triangle_hits.py",
    ]
    assert triangle_io["timeout-minutes"] == 3
    assert triangle_io["run"].split() == [
        *required,
        "tests/coverage/test_vulkan_triangle_io.py",
    ]
