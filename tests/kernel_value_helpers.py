"""The values that a compute kernel leaves in its buffers, run from a target's code on lavapipe."""

import os
import shutil
import subprocess

import pytest

import crosstl
from tests.compute_workgroup_layout import implicit_tile_layout

# Each target's language for the tools that compile it to SPIR-V, which SPIR-V output is already.
VALUE_TARGETS = {
    "vulkan": None,
    "directx": "hlsl",
    "opengl": "glsl",
    "wgsl": "wgsl",
    "slang": "slang",
    "rust": "rust",
}


def vulkan_environment(selected):
    """Find private driver libraries and layers without passing the entire parent environment."""
    paths = (
        "LD_LIBRARY_PATH",
        "DYLD_LIBRARY_PATH",
        "DYLD_FALLBACK_LIBRARY_PATH",
        "VK_LAYER_PATH",
        "VK_ADD_LAYER_PATH",
        "VK_INSTANCE_LAYERS",
    )
    return {key: os.environ[key] for key in paths if key in os.environ} | selected


def kernel_values(
    tmp_path,
    source,
    target,
    buffers,
    groups,
    suffix=".metal",
    dx_layout=False,
    **options,
):
    """The contents of ``buffers``, ``(struct format, values)`` each, after ``groups`` workgroups of ``source``.

    ``dx_layout`` gives HLSL output's buffers Direct3D's layout, where DXC otherwise takes Vulkan's. ``options`` go to
    ``crosstl.translate``.
    """
    path = tmp_path / f"kernel{suffix}"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target, format_output=False, **options)
    language = VALUE_TARGETS[target]
    return run_code(tmp_path, language, code, buffers, groups, dx_layout)


def run_code(tmp_path, language, code, buffers, groups, dx_layout=False):
    """The contents of ``buffers`` after ``groups`` workgroups of ``code``, in ``language`` or, without one, SPIR-V."""
    from tests.test_translator.test_memory_pointers import _run, _vulkan_runtime
    from tools.coverage import execution, validators

    tools = ("spirv-as", "dxc", "glslangValidator")
    env = _vulkan_runtime() if all(map(shutil.which, tools)) else None
    if env is None:
        pytest.skip(
            "needs lavapipe and vkrun (CROSSTL_CONFORMANCE_VKRUN), DXC and Tint"
        )
    if language and not validators.available(language):
        pytest.skip(f"needs the {language} compiler")
    assembly = code
    if language:
        diagnostics = []
        assembly = execution.as_spirv(
            language, code, dx_layout=dx_layout, diagnostics=diagnostics
        )
        if not assembly:
            reason = "\n".join(diagnostics) or "no compiler diagnostics"
            pytest.fail(f"{language} produced no SPIR-V: {reason}")
    if language == "wgsl" and "OpTypePointer Workgroup" in assembly:
        assembly = link_workgroup_tile(tmp_path, assembly)
    return _run(tmp_path, env, assembly, buffers, groups)


def link_workgroup_tile(tmp_path, assembly):
    """Check Naga's original SPIR-V first and the linked module under Vulkan rules."""
    from tools.coverage import validators

    linked = implicit_tile_layout(assembly)
    if validator := shutil.which("spirv-val"):
        vulkan = validators.spirv_environment([linked])
        for name, source, flags in (
            ("naga", assembly, []),
            ("linked", linked, ["--target-env", vulkan]),
        ):
            path = tmp_path / f"{name}.spv"
            subprocess.run(
                ["spirv-as", "-o", str(path), "-"], input=source, text=True, check=True
            )
            subprocess.run([validator, *flags, str(path)], check=True)
    return linked
