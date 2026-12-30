"""HLSL Shader Model 6.9 shader execution reordering: kept for Direct3D, lowered for GLSL, SPIR-V and Slang, refused
elsewhere.

``dx::MaybeReorderThread(hint, bits)`` is the reorder overload that takes no hit object, so it names neither
``dx::HitObject`` nor a ``dx::HitObject::`` method, and a hit object refusal would not cover it. The Metal, GLSL,
Slang, CUDA, HIP, Rust and Mojo generators used to copy the call into their output, where the target compiler
rejects it: ``xcrun metal`` reports ``error: use of undeclared identifier 'dx'`` and ``glslangValidator`` reports
``'::' : not supported``. See :mod:`crosstl.translator.semantics.shader_execution_reordering`.
"""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.stage_refusals import StageUnsupportedError
from crosstl.translator.semantics.shader_execution_reordering import (
    ShaderExecutionReorderingUnsupportedError,
)

RAYGEN_REORDER = """RWStructuredBuffer<uint> outp : register(u0);
[shader("raygeneration")]
void main() {
    uint hint = 3u;
    dx::MaybeReorderThread(hint, 2u);
    outp[0] = hint;
}
"""

# The same program written in CrossGL, which spells the intrinsic the way HLSL does.
CROSSGL_REORDER = """
shader Reorder {
    ray_generation {
        RWStructuredBuffer<uint> outp;
        void main() {
            uint hint = 3u;
            dx::MaybeReorderThread(hint, 2u);
            outp[0] = hint;
        }
    }
}
"""

# A reorder call reached through a helper function is refused as well.
RAYGEN_REORDER_IN_HELPER = """RWStructuredBuffer<uint> outp : register(u0);
void ReorderThreads(uint hint) {
    dx::MaybeReorderThread(hint, 2u);
}
[shader("raygeneration")]
void main() {
    ReorderThreads(3u);
    outp[0] = 0u;
}
"""

RAYGEN_PLAIN = """RWStructuredBuffer<uint> outp : register(u0);
[shader("raygeneration")]
void main() {
    uint index = 3u;
    outp[0] = index;
}
"""

TARGETS = ["metal", "opengl", "vulkan", "slang", "cuda", "hip", "rust", "mojo"]
# GLSL lowers the (hint, bits) overload to reorderThreadEXT (test_glsl_invocation_reorder.py), and Metal leaves it out.
LOWERING_TARGETS = {"opengl", "vulkan", "slang", "metal"}
HINT_REFUSING_TARGETS = [t for t in TARGETS if t not in LOWERING_TARGETS]
KERNEL_ONLY_TARGETS = {"cuda", "hip"}


@pytest.mark.parametrize("target", HINT_REFUSING_TARGETS)
@pytest.mark.parametrize(
    ("name", "source"),
    [("reorder.hlsl", RAYGEN_REORDER), ("reorder.cgl", CROSSGL_REORDER)],
)
def test_reorder_calls_are_refused(tmp_path, target, name, source):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")

    with pytest.raises(
        ShaderExecutionReorderingUnsupportedError, match="dx::MaybeReorderThread"
    ) as raised:
        crosstl.translate(str(path), backend=target)

    assert raised.value.code == (
        f"project.translate.{target}-shader-execution-reordering-unsupported"
    )
    assert raised.value.missing_capabilities == (
        f"{target}.shader-execution-reordering",
    )
    assert raised.value.project_diagnostic_code == raised.value.code


def test_a_reorder_call_in_a_helper_function_is_refused(tmp_path):
    path = tmp_path / "reorder.hlsl"
    path.write_text(RAYGEN_REORDER_IN_HELPER, encoding="utf-8")

    with pytest.raises(ShaderExecutionReorderingUnsupportedError):
        crosstl.translate(str(path), backend="rust")


@pytest.mark.parametrize("source", [RAYGEN_REORDER, RAYGEN_REORDER_IN_HELPER])
def test_metal_leaves_the_reorder_call_out(tmp_path, source):
    path = tmp_path / "reorder.hlsl"
    path.write_text(source, encoding="utf-8")

    metal = crosstl.translate(str(path), backend="metal", format_output=False)
    assert "MaybeReorderThread" not in metal
    assert "kernel void" in metal


def test_metal_keeps_what_the_operands_of_a_reorder_call_do(tmp_path):
    path = tmp_path / "reorder.hlsl"
    path.write_text(
        """RWStructuredBuffer<uint> outp : register(u0);
uint count(uint i) { outp[i] = 7; return i; }
uint twice(uint i) { return 2 * i; }
[shader("raygeneration")]
void main() {
    dx::MaybeReorderThread(count(1), 2);
    dx::MaybeReorderThread(twice(1), 2);
}
""",
        encoding="utf-8",
    )
    metal = crosstl.translate(str(path), backend="metal", format_output=False)
    kernel = metal[metal.index("kernel void") :]
    assert "count(1" in kernel
    assert "twice(" not in kernel and "Reorder" not in kernel


@pytest.mark.parametrize("saved", [False, True])
def test_metal_keeps_reorder_effects_in_loop_updates_and_comma_expressions(
    tmp_path, saved
):
    path = tmp_path / "reorder.hlsl"
    path.write_text(
        """RWStructuredBuffer<uint> outp : register(u0);
[shader("raygeneration")]
void main() {
    uint i = 0, sum = 0;
    for (; i < 3; dx::MaybeReorderThread(i++, 1)) sum += i;
    sum += (dx::MaybeReorderThread(i++, 1), i);
    outp[0] = sum;
}
""",
        encoding="utf-8",
    )
    if saved:
        source = crosstl.translate(str(path), backend="cgl", format_output=False)
        path = path.with_suffix(".cgl")
        path.write_text(source, encoding="utf-8")
    metal = crosstl.translate(str(path), backend="metal", format_output=False)
    assert "MaybeReorderThread" not in metal
    assert "for (; i < 3; i++)" in metal
    assert "sum += ((i++), i);" in metal
    assert metal.count("i++") == 2


def test_metal_refuses_a_reorder_call_in_another_stage(tmp_path):
    path = tmp_path / "reorder.hlsl"
    path.write_text(
        """struct P { float t; };
[shader("miss")]
void main(inout P p) { dx::MaybeReorderThread(1, 1); }
""",
        encoding="utf-8",
    )
    with pytest.raises(ShaderExecutionReorderingUnsupportedError):
        crosstl.translate(str(path), backend="metal")


@pytest.mark.parametrize("backend", ["directx", "hlsl", "dx12", "d3d12"])
def test_direct3d_keeps_the_reorder_call(tmp_path, backend):
    path = tmp_path / "reorder.hlsl"
    path.write_text(RAYGEN_REORDER, encoding="utf-8")

    assert "dx::MaybeReorderThread(hint, 2u);" in crosstl.translate(
        str(path), backend=backend
    )


def test_a_ray_stage_without_reordering_still_translates(tmp_path):
    path = tmp_path / "plain.hlsl"
    path.write_text(RAYGEN_PLAIN, encoding="utf-8")

    for target in TARGETS:
        if target in KERNEL_ONLY_TARGETS:
            # CUDA and HIP have no ray-tracing pipeline to run a ray generation entry.
            with pytest.raises(StageUnsupportedError):
                crosstl.translate(str(path), backend=target)
            continue
        assert crosstl.translate(str(path), backend=target).strip()


@pytest.mark.parametrize("source", [RAYGEN_REORDER, RAYGEN_REORDER_IN_HELPER])
def test_spirv_reorders_threads_around_the_hint(tmp_path, source):
    path = tmp_path / "reorder.hlsl"
    path.write_text(source, encoding="utf-8")
    assembly = crosstl.translate(str(path), backend="vulkan")
    assert "OpCapability ShaderInvocationReorderEXT" in assembly
    assert 'OpExtension "SPV_EXT_shader_invocation_reorder"' in assembly
    assert "OpReorderThreadWithHintEXT %" in assembly
    if shutil.which("spirv-as") is None or shutil.which("spirv-val") is None:
        pytest.skip("SPIRV-Tools are not installed")
    listing, module = tmp_path / "reorder.spvasm", tmp_path / "reorder.spv"
    listing.write_text(assembly, encoding="utf-8")
    environment = ["--target-env", "vulkan1.2"]
    for command in (
        ["spirv-as", *environment, str(listing), "-o", str(module)],
        ["spirv-val", *environment, str(module)],
    ):
        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr


def test_slang_writes_and_reads_its_own_name(tmp_path):
    path = tmp_path / "reorder.hlsl"
    path.write_text(RAYGEN_REORDER, encoding="utf-8")
    slang = crosstl.translate(str(path), backend="slang")
    assert "    ReorderThread(hint, 2u);" in slang
    back = tmp_path / "reorder.slang"
    back.write_text(slang, encoding="utf-8")
    assert "dx::MaybeReorderThread(hint, 2u);" in crosstl.translate(
        str(back), backend="directx"
    )


@pytest.mark.parametrize("target", ["vulkan", "slang"])
def test_a_reorder_call_of_another_stage_is_refused(tmp_path, target):
    path = tmp_path / "reorder.cgl"
    path.write_text(
        CROSSGL_REORDER.replace("ray_generation {", "compute {"), encoding="utf-8"
    )
    with pytest.raises(
        ShaderExecutionReorderingUnsupportedError, match="stage|shaders"
    ):
        crosstl.translate(str(path), backend=target)
