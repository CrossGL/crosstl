"""Keep the device scope of buffer fences and the workgroup scope of image synchronization."""

from __future__ import annotations

import pytest

from crosstl.translator.codegen.opencl_codegen import OpenCLLoweringRefused
from tests.test_translator.test_codegen.test_opencl_codegen import (
    _compiles,
    _kernel,
    _translate,
)

_DEVICE = "CLK_GLOBAL_MEM_FENCE"
_ALL = "CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE"
_RUST = """#![no_std]
use spirv_std::{arch::*, glam::*, spirv, Image};

#[spirv(compute(threads(4)))]
pub fn probe(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] fin: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] outp: &mut [Vec4],
    #[spirv(descriptor_set = 0, binding = 8)] img: &Image!(2D, format=rgba32f, sampled=false),
) {
    let i = id.x as usize;
    let x = i as i32;
    unsafe { img.write(IVec2::new(x, 0), Vec4::splat(fin[i])) };
    BARRIER();
    outp[i] = img.read(IVec2::new((x + 1) & 3, 0));
}
"""


def _storage(body, program=""):
    return _kernel(
        f"""uint i = gl_GlobalInvocationID.x;
            ivec2 pos = ivec2(int(i & 3u), int(i >> 2u));
            imageStore(img, pos, vec4(fin[i]));
            {body}
            outp[i] = imageLoad(img, ivec2(pos.x ^ 1, pos.y));""",
        """layout(rgba32f) uniform image2D img;
            buffer float* fin;
            buffer vec4* outp;""",
        program,
    )


@pytest.mark.parametrize("family,flags", [("all", _ALL), ("device", _DEVICE)])
def test_native_and_combined_image_barriers_publish_to_the_group(
    tmp_path, family, flags
):
    native = _RUST.replace("BARRIER", family + "_memory_barrier_with_group_sync")
    direct = _storage(f"{family.title()}MemoryBarrierWithGroupSync();")
    for source, filename in ((native, "probe.rs"), (direct, "probe.cgl")):
        original = _translate(tmp_path, source, filename)
        code = " ".join(original.split())
        assert "__read_write image2d_t img" in code
        before, after = code.split(
            f"work_group_barrier({flags} | CLK_IMAGE_MEM_FENCE, memory_scope_work_group)"
        )
        fence = f"atomic_work_item_fence({flags}, memory_order_acq_rel, memory_scope_device)"
        assert before.index("write_imagef(") < before.index(fence)
        assert after.index(fence) < after.index("read_imagef(")
        assert code.count("CLK_IMAGE_MEM_FENCE") == 2
        assert (
            "atomic_work_item_fence(CLK_IMAGE_MEM_FENCE, memory_order_acq_rel, memory_scope_work_item)"
            in code
        )
        assert code.count("barrier(") == 1
        _compiles(tmp_path, original)


@pytest.mark.parametrize("family,flags", [("all", _ALL), ("device", _DEVICE)])
def test_memory_only_fences_do_not_introduce_a_rendezvous(tmp_path, family, flags):
    body = f"if (gl_LocalInvocationID.x == 0u) {{ {family}MemoryBarrier(); }}"
    code = _translate(tmp_path, _kernel(body))
    assert (
        f"atomic_work_item_fence({flags}, memory_order_acq_rel, memory_scope_device)"
        in code
    )
    assert "barrier(" not in code
    _compiles(tmp_path, code)


@pytest.mark.parametrize("family,flags", [("All", _ALL), ("Device", _DEVICE)])
def test_combined_barriers_without_images_use_device_scope(tmp_path, family, flags):
    code = _translate(tmp_path, _kernel(f"{family}MemoryBarrierWithGroupSync();"))
    assert f"work_group_barrier({flags}, memory_scope_device)" in code
    assert "CLK_IMAGE_MEM_FENCE" not in code
    _compiles(tmp_path, code)


def test_a_device_collective_does_not_order_unrelated_local_memory(tmp_path):
    code = _translate(
        tmp_path,
        _kernel(
            "deviceMemoryBarrier(); workgroupExecutionBarrier(); deviceMemoryBarrier();"
        ),
    )
    assert (
        code.count(
            "atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acq_rel, memory_scope_device)"
        )
        == 2
    )
    assert "work_group_barrier(0)" in code
    assert "CLK_LOCAL_MEM_FENCE" not in code and "CLK_IMAGE_MEM_FENCE" not in code
    _compiles(tmp_path, code)


@pytest.mark.parametrize(
    "body",
    [
        "allMemoryBarrier();",
        "deviceMemoryBarrier(); workgroupBarrier(); deviceMemoryBarrier();",
        "allMemoryBarrier(); workgroupBarrier(); deviceMemoryBarrier();",
        "allMemoryBarrier(); workgroupBarrier(); outp[i] = vec4(1.0); allMemoryBarrier();",
        "allMemoryBarrier(); workgroupBarrier(0); allMemoryBarrier();",
    ],
)
def test_an_image_fence_cannot_consume_an_unrelated_call(tmp_path, body):
    with pytest.raises(OpenCLLoweringRefused, match="cannot order read-write images"):
        _translate(tmp_path, _storage(body))


def test_a_user_function_is_not_a_builtin_fence(tmp_path):
    source = _storage(
        "allMemoryBarrier(); workgroupBarrier(); allMemoryBarrier();",
        "void allMemoryBarrier() { }",
    )
    code = _translate(tmp_path, source)
    assert code.count("allMemoryBarrier();") == 2
    assert "work_group_barrier(" not in code
    _compiles(tmp_path, code)
