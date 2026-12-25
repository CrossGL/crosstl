"""The values that a compute kernel leaves in its buffers, run from a target's code on lavapipe."""

import shutil

import pytest

import crosstl

# Each target's language for the tools that compile it to SPIR-V, which SPIR-V output is already.
VALUE_TARGETS = {
    "vulkan": None,
    "directx": "hlsl",
    "opengl": "glsl",
    "wgsl": "wgsl",
    "slang": "slang",
    "rust": "rust",
}


def kernel_values(tmp_path, source, target, buffers, groups, suffix=".metal"):
    """The contents of ``buffers``, ``(struct format, values)`` each, after ``groups`` workgroups of ``source``."""
    path = tmp_path / f"kernel{suffix}"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    return run_code(tmp_path, VALUE_TARGETS[target], code, buffers, groups)


def run_code(tmp_path, language, code, buffers, groups):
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
    assembly = execution.as_spirv(language, code) if language else code
    return _run(tmp_path, env, assembly, buffers, groups)
