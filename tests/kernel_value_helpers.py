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
    from tests.test_translator.test_memory_pointers import _run, _vulkan_runtime
    from tools.coverage import execution, validators

    path = tmp_path / f"kernel{suffix}"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target, format_output=False, **options)
    tools = ("spirv-as", "dxc", "glslangValidator")
    env = _vulkan_runtime() if all(map(shutil.which, tools)) else None
    if env is None:
        pytest.skip(
            "needs lavapipe and vkrun (CROSSTL_CONFORMANCE_VKRUN), DXC and Tint"
        )
    language = VALUE_TARGETS[target]
    if language and not validators.available(language):
        pytest.skip(f"needs the {language} compiler")
    assembly = code
    if language:
        assembly = execution.as_spirv(language, code, dx_layout=dx_layout)
    return _run(tmp_path, env, assembly, buffers, groups)
