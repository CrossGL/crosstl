"""Compute helpers that read the threadgroup size or a SIMD-group value, in Metal output.

GLSL reads ``gl_WorkGroupSize``, ``gl_SubgroupSize``, ``gl_SubgroupInvocationID``, ``gl_SubgroupID`` and
``gl_NumSubgroups`` anywhere in a compute stage, helpers included, and a CUDA ``blockDim`` or cooperative-group
``block.size()`` imports as ``gl_WorkGroupSize``. MSL delivers each only as a kernel parameter
(``[[threads_per_threadgroup]]``, ``[[threads_per_simdgroup]]``, ``[[thread_index_in_simdgroup]]``,
``[[simdgroup_index_in_threadgroup]]``, ``[[simdgroups_per_threadgroup]]``; MSL 4.0 section 5.2.3.6). The Metal
generator bound them in the kernel only: a helper's ``gl_WorkGroupSize`` was written verbatim, an undeclared
identifier, and a helper's SIMD-group value was refused. ``semantics.builtin_input_reads`` now passes them to the
helpers that read them, as it does ``gl_WorkGroupID`` and ``gl_LocalInvocationIndex``.
"""

from __future__ import annotations

import re
import shutil
import struct
import subprocess

import pytest

import crosstl
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from crosstl.translator.semantics.builtin_input_reads import pass_builtin_inputs

WORKGROUP_SIZE = """shader WgSize {
    struct B { uint outp[]; };
    RWStructuredBuffer<B> o @set(0) @binding(0);
    uint flat_id() { return gl_WorkGroupID.x * gl_WorkGroupSize.x + gl_LocalInvocationIndex; }
    compute {
        layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
        void main() {
            o[0].outp[flat_id()] = flat_id() + 1000u * gl_WorkGroupSize.x;
        }
    }
}
"""

# The helper is declared inside the compute block and reaches the size through another helper.
STAGE_HELPER = """shader WgSizeStage {
    struct B { uint outp[]; };
    RWStructuredBuffer<B> o @set(0) @binding(0);
    compute {
        layout(local_size_x = 32, local_size_y = 2, local_size_z = 1) in;
        uint group_threads() { return gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z; }
        uint flat_id() { return gl_WorkGroupID.x * group_threads() + gl_LocalInvocationIndex; }
        void main() {
            o[0].outp[flat_id()] = group_threads();
        }
    }
}
"""

SUBGROUP_VALUES = """shader SubgroupValues {
    struct B { uint outp[]; };
    RWStructuredBuffer<B> o @set(0) @binding(0);
    uint lane() { return gl_SubgroupInvocationID; }
    uint width() { return gl_SubgroupSize; }
    uint group() { return gl_SubgroupID; }
    uint groups() { return gl_NumSubgroups; }
    compute {
        layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            o[0].outp[4u * i] = lane();
            o[0].outp[4u * i + 1u] = width();
            o[0].outp[4u * i + 2u] = group();
            o[0].outp[4u * i + 3u] = groups();
        }
    }
}
"""

COOPERATIVE_BLOCK = """#include <cooperative_groups.h>
namespace cg = cooperative_groups;

__device__ void stage(cg::thread_block& block, float* sh, const float* in) {
    sh[block.thread_rank()] = in[blockIdx.x * block.size() + block.thread_rank()];
    block.sync();
}

__global__ void kern(const float* in, float* out) {
    __shared__ float sh[64];
    cg::thread_block block = cg::this_thread_block();
    stage(block, sh, in);
    unsigned i = blockIdx.x * block.size() + block.thread_rank();
    out[i] = sh[(block.thread_rank() + 1) % block.size()];
}
"""


def _translate(tmp_path, source, suffix, backend="metal"):
    path = tmp_path / f"probe.{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _flat(code):
    return " ".join(code.split())


def _kernel_parameter(code, attribute):
    match = re.search(rf"(\w+)\s+(\w+)\s*\[\[{attribute}\]\]", code)
    assert match is not None, code
    return match.group(1), match.group(2)


def _compile(tmp_path, code):
    if shutil.which("xcrun") is None:
        return
    source = tmp_path / "translated.metal"
    source.write_text(code, encoding="utf-8")
    result = subprocess.run(
        ["xcrun", "-sdk", "macosx", "metal", "-c", str(source), "-o", "/dev/null"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if "unable to find utility" in result.stderr:
        return
    assert result.returncode == 0, result.stderr + code


def _run(code, buffers, threads, group):
    """Dispatch the kernel with ``threads`` threads in groups of ``group``; return each buffer's bytes."""
    Metal = pytest.importorskip("Metal")
    device = Metal.MTLCreateSystemDefaultDevice()
    if device is None:
        pytest.skip("no Metal device")
    options = Metal.MTLCompileOptions.new()
    options.setMathMode_(Metal.MTLMathModeSafe)
    library, error = device.newLibraryWithSource_options_error_(code, options, None)
    assert library is not None, error
    entry = re.search(r"kernel void (\w+)\(", code).group(1)
    pipeline, error = device.newComputePipelineStateWithFunction_error_(
        library.newFunctionWithName_(entry), None
    )
    assert pipeline is not None, error
    indices = {
        name: int(index)
        for name, index in re.findall(r"(\w+)\s*\[\[buffer\((\d+)\)\]\]", code)
    }
    assert set(indices) == set(buffers), code
    shared = Metal.MTLResourceStorageModeShared
    native = {
        name: device.newBufferWithBytes_length_options_(data, len(data), shared)
        for name, data in buffers.items()
    }
    command = device.newCommandQueue().commandBuffer()
    encoder = command.computeCommandEncoder()
    encoder.setComputePipelineState_(pipeline)
    for name, buffer in native.items():
        encoder.setBuffer_offset_atIndex_(buffer, 0, indices[name])
    encoder.dispatchThreads_threadsPerThreadgroup_(
        Metal.MTLSizeMake(*threads), Metal.MTLSizeMake(*group)
    )
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    assert command.error() is None, command.error()
    return (
        {
            name: bytes(buffer.contents().as_buffer(len(buffers[name])))
            for name, buffer in native.items()
        },
        pipeline.threadExecutionWidth(),
    )


def _words(data):
    return list(struct.unpack(f"<{len(data) // 4}I", data))


def test_module_helper_takes_the_threadgroup_size(tmp_path):
    code = _translate(tmp_path, WORKGROUP_SIZE, "cgl")
    size_type, size = _kernel_parameter(code, "threads_per_threadgroup")
    assert size_type == "uint3"
    flat = _flat(code)
    assert not re.search(r"\bgl_WorkGroupSize\b", code), code
    assert re.search(
        r"uint flat_id\([^)]*uint3 (\w+)\) \{ return \w+\.x \* \1\.x", flat
    )
    assert re.search(rf"flat_id\([^()]*\b{size}\)", flat), flat
    _compile(tmp_path, code)
    outputs, _ = _run(code, {"o": bytes(4 * 128)}, (128, 1, 1), (64, 1, 1))
    assert _words(outputs["o"]) == [i + 64000 for i in range(128)]


def test_stage_helpers_pass_the_threadgroup_size_through_calls(tmp_path):
    code = _translate(tmp_path, STAGE_HELPER, "cgl")
    _kernel_parameter(code, "threads_per_threadgroup")
    flat = _flat(code)
    assert not re.search(r"\bgl_WorkGroupSize\b", code), code
    assert re.search(r"uint group_threads\(uint3 \w+\)", flat), flat
    assert re.search(r"uint flat_id\([^)]*uint3 (\w+)\) \{.*group_threads\(\1\)", flat)
    _compile(tmp_path, code)
    outputs, _ = _run(code, {"o": bytes(4 * 128)}, (64, 2, 1), (32, 2, 1))
    assert _words(outputs["o"]) == [64] * 128


def test_helper_reuses_an_explicit_threadgroup_size(tmp_path):
    source = WORKGROUP_SIZE.replace(
        "void main()", "void main(uvec3 size @gl_WorkGroupSize)"
    )
    code = _translate(tmp_path, source, "cgl")
    assert code.count("[[threads_per_threadgroup]]") == 1, code
    assert _kernel_parameter(code, "threads_per_threadgroup") == ("uint3", "size")
    assert re.search(r"\bflat_id\([^()]*\bsize\)", _flat(code)), code
    _compile(tmp_path, code)


def test_helpers_take_simdgroup_values(tmp_path):
    code = _translate(tmp_path, SUBGROUP_VALUES, "cgl")
    for attribute in (
        "thread_index_in_simdgroup",
        "threads_per_simdgroup",
        "simdgroup_index_in_threadgroup",
        "simdgroups_per_threadgroup",
    ):
        assert _kernel_parameter(code, attribute)[0] == "uint"
    flat = _flat(code)
    for helper in ("lane", "width", "group", "groups"):
        assert re.search(rf"uint {helper}\(uint (\w+)\) {{ return \1; }}", flat), flat
    _compile(tmp_path, code)
    outputs, width = _run(code, {"o": bytes(4 * 4 * 128)}, (128, 1, 1), (64, 1, 1))
    words = _words(outputs["o"])
    expected = []
    for i in range(128):
        local = i % 64
        expected += [local % width, width, local // width, -(-64 // width)]
    assert words == expected


def test_cooperative_block_size_in_a_device_function(tmp_path):
    code = _translate(tmp_path, COOPERATIVE_BLOCK, "cu")
    _kernel_parameter(code, "threads_per_threadgroup")
    assert not re.search(r"\bgl_WorkGroupSize\b", code), code
    assert re.search(r"void stage\([^)]*uint3 \w+\)", _flat(code)), code
    _compile(tmp_path, code)
    values = [float(3 * i + 1) for i in range(128)]
    source = struct.pack(f"<{len(values)}f", *values)
    outputs, _ = _run(
        code,
        {"in_": source, "out": bytes(4 * 128)},
        (128, 1, 1),
        (64, 1, 1),
    )
    result = list(struct.unpack("<128f", outputs["out"]))
    expected = [values[(i // 64) * 64 + (i % 64 + 1) % 64] for i in range(128)]
    assert result == expected


@pytest.mark.parametrize("target", ["slang", "rust"])
def test_other_targets_keep_their_own_handling(target):
    """Leave the workgroup-size reads to these targets' generators.

    WGSL's case is in ``test_wgsl_helper_subgroup_builtins.py``.
    """
    program = Parser(Lexer(WORKGROUP_SIZE).get_tokens()).parse()
    pass_builtin_inputs(program, target)
    helper = next(f for f in program.functions if f.name == "flat_id")
    names = [p.name for p in helper.parameters]
    assert not any("WorkGroupSize" in name for name in names), names
