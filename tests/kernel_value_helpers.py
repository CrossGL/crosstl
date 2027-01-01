"""The values that a compute kernel leaves in its buffers, run from a target's code on lavapipe."""

import os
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
    return _run(tmp_path, env, assembly, buffers, groups)


def implicit_tile_layout(assembly: str) -> str:
    """Link Naga's fixed local float tiles for the Vulkan pointer test.

    Naga 30 gives even workgroup arrays a buffer stride (gfx-rs/wgpu#7696).
    Vulkan requires implicit layout there. A function-local array can share
    the tile type, but a buffer or aggregate must keep its original layout.
    """
    if "SPV_KHR_workgroup_memory_explicit_layout" in assembly:
        return assembly
    lines = assembly.splitlines(keepends=True)
    floats, arrays, pointers, tiles = set(), {}, {}, set()
    shared, entries = set(), []
    for line in lines:
        words = line.split()
        if words[:1] == ["OpEntryPoint"]:
            entries.append(words[1])
        if len(words) < 4 or words[1] != "=":
            continue
        result, _, opcode, *args = words
        if opcode == "OpTypeFloat" and args == ["32"]:
            floats.add(result)
        elif opcode == "OpTypePointer" and args[0] in {"Function", "Workgroup"}:
            if args[0] == "Workgroup":
                pointers[result] = args[1]
        elif opcode == "OpVariable" and args[1] == "Workgroup":
            tiles.add(args[0])
        elif opcode.startswith("OpType"):
            if opcode == "OpTypeArray":
                arrays[result] = args[0]
            shared.update(args)
    if entries != ["GLCompute"]:
        return assembly
    local = {
        array
        for pointer, array in pointers.items()
        if pointer in tiles and array not in shared and arrays.get(array) in floats
    }
    strides = {("OpDecorate", array, "ArrayStride", "4") for array in local}
    return "".join(line for line in lines if tuple(line.split()) not in strides)
