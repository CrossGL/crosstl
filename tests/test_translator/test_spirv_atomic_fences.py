"""SPIR-V output lowers a CrossGL ``atomicThreadFence`` to one ``OpMemoryBarrier``.

The Metal importer writes a sequentially consistent fence over all memory around each Metal atomic function, and the
SPIR-V generator refused every fence, so no Metal atomic reached SPIR-V. ``spirv_atomic_fences`` gives the mapping:
the order becomes ``Acquire``, ``Release`` or ``AcquireRelease`` (``seq_cst`` too, as Vulkan treats it), the memory
flags the storage-class semantics the stage has, and the scope ``Subgroup``, ``Workgroup`` or ``Device``.
"""

import re
import shutil
import subprocess
import textwrap

import pytest

import crosstl
from crosstl.translator.codegen.spirv_values import SPIRVAtomicFenceLoweringError

COMPUTE = """
shader Fence {
    compute {
        layout(local_size_x = 4, local_size_y = 1, local_size_z = 1) in;
        buffer int* outp;
        shared int tile[4];
        void main() {
            uint i = gl_LocalInvocationID.x;
            tile[i] = int(i);
            atomicThreadFence(%s);
            outp[i] = tile[i];
        }
    }
}
"""

FRAGMENT = """
shader Fence {
    fragment {
        vec4 main() @ gl_FragColor {
            atomicThreadFence(%s);
            return vec4(1.0);
        }
    }
}
"""


def translate(tmp_path, source, name="probe.cgl"):
    path = tmp_path / name
    path.write_text(textwrap.dedent(source))
    output = crosstl.translate(str(path), backend="vulkan")
    if shutil.which("spirv-as") and shutil.which("spirv-val"):
        (tmp_path / "out.spvasm").write_text(output)
        for command in (
            ["spirv-as", "--target-env", "vulkan1.1", "out.spvasm", "-o", "out.spv"],
            ["spirv-val", "--target-env", "vulkan1.1", "out.spv"],
        ):
            checked = subprocess.run(
                command, cwd=tmp_path, capture_output=True, text=True
            )
            assert checked.returncode == 0, checked.stdout + checked.stderr
    return output


def barriers(output):
    """The (scope, semantics) constant values of each OpMemoryBarrier, with or without spirv-dis's friendly ids."""
    constants = dict(re.findall(r"(%\S+) = OpConstant %\S+ (\d+)", output))
    return [
        (constants[scope], constants[semantics])
        for scope, semantics in re.findall(r"OpMemoryBarrier (%\S+) (%\S+)", output)
    ]


@pytest.mark.parametrize(
    "operands, scope, semantics",
    [
        # Workgroup; AcquireRelease | WorkgroupMemory | ImageMemory.
        (
            "mem_threadgroup | mem_texture, memory_order_acq_rel, thread_scope_threadgroup",
            "2",
            str(0x8 | 0x100 | 0x800),
        ),
        # The fence the Metal importer writes around an atomic function: Device; AcquireRelease | UniformMemory |
        # WorkgroupMemory | ImageMemory.
        (
            "mem_device | mem_threadgroup | mem_threadgroup_imageblock | mem_texture | mem_object_data, "
            "memory_order_seq_cst, thread_scope_device",
            "1",
            str(0x8 | 0x40 | 0x100 | 0x800),
        ),
        # Subgroup; Acquire | UniformMemory and Release | UniformMemory.
        (
            "mem_device, memory_order_acquire, thread_scope_simdgroup",
            "3",
            str(0x2 | 0x40),
        ),
        ("mem_device, memory_order_release, thread_scope_thread", "3", str(0x4 | 0x40)),
    ],
)
def test_compute_fence_is_one_memory_barrier(tmp_path, operands, scope, semantics):
    output = translate(tmp_path, COMPUTE % operands)
    assert barriers(output) == [(scope, semantics)]
    assert "OpControlBarrier" not in output


@pytest.mark.parametrize(
    "operands",
    [
        "mem_device, memory_order_relaxed, thread_scope_device",
        "mem_none, memory_order_seq_cst, thread_scope_device",
    ],
)
def test_fence_that_orders_nothing_writes_no_barrier(tmp_path, operands):
    output = translate(tmp_path, COMPUTE % operands)
    assert barriers(output) == []


def test_fragment_fence_drops_workgroup_memory_and_scope(tmp_path):
    # A fragment shader has no workgroup memory, and Vulkan allows the Workgroup scope in workgroup stages only.
    output = translate(
        tmp_path,
        FRAGMENT
        % "mem_threadgroup | mem_device, memory_order_seq_cst, thread_scope_threadgroup",
    )
    assert barriers(output) == [("1", str(0x8 | 0x40))]


def test_system_scope_fence_is_refused(tmp_path):
    with pytest.raises(SPIRVAtomicFenceLoweringError, match="system thread scope"):
        translate(
            tmp_path, COMPUTE % "mem_device, memory_order_seq_cst, thread_scope_system"
        )


def test_metal_atomic_function_reaches_spirv(tmp_path):
    output = translate(
        tmp_path,
        """
        #include <metal_stdlib>
        using namespace metal;
        kernel void probe(device atomic_int* counter [[buffer(0)]], device int* outp [[buffer(1)]],
                          uint gid [[thread_position_in_grid]]) {
            outp[gid] = atomic_fetch_add_explicit(counter, 1, memory_order_relaxed);
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        }
        """,
        name="probe.metal",
    )
    assert "OpAtomicIAdd" in output
    assert barriers(output) == [("1", str(0x8 | 0x40))]
