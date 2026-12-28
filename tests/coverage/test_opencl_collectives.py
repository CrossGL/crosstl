"""OpenCL C collective probes run a complete workgroup and restrict uniform arguments."""

import os

import pytest

from tools.coverage import execution, probes, runner
from tools.coverage.features import opencl

HEADER = """
// OpenCL v2.0 s6.13.17 - Sub-groups
#if defined(cl_khr_subgroups)
uint __ovld get_sub_group_size(void);
float __ovld sub_group_reduce_add(float);
void __ovld sub_group_barrier(cl_mem_fence_flags);
#endif
float __ovld sub_group_rotate(float, int);
float __ovld sub_group_clustered_rotate(float, int, uint);
float __ovld sub_group_clustered_reduce_add(float, uint);
float __ovld sub_group_shuffle(float, uint);
uint4 __ovld get_sub_group_ge_mask(void);
// OpenCL v2.0 s6.13.15 - Work-group Functions
float __ovld work_group_reduce_add(float);
float __ovld work_group_broadcast(float, size_t local_id);
"""
CATALOG = {f.name: opencl.counterpart(f, set()) for f in opencl.parse(HEADER)}


def test_no_input_kernels_keep_their_positional_device_signature():
    feature = CATALOG["get_sub_group_size"]
    assert execution.runs("opencl")
    for language in ("opencl", "crossgl"):
        source = probes.build(feature, language).source
        assert "outp" in source and "fin" not in source
    assert "fin" in probes.build(CATALOG["sub_group_reduce_add"], "opencl").source


@pytest.mark.parametrize(
    "name,native,spelled",
    (
        ("sub_group_shuffle", "sub_group_shuffle(a0, 0u)", "subgroupShuffle(a0, 0u)"),
        ("sub_group_rotate", "sub_group_rotate(a0, 1)", "subgroupRotate(a0, 1)"),
        (
            "sub_group_clustered_rotate",
            "sub_group_clustered_rotate(a0, 1, 4u)",
            "subgroupClusteredRotate(a0, 1, 4u)",
        ),
        (
            "sub_group_clustered_reduce_add",
            "sub_group_clustered_reduce_add(a0, 4u)",
            "subgroupClusteredAdd(a0, 4u)",
        ),
        ("get_sub_group_ge_mask", "get_sub_group_ge_mask()", "gl_SubgroupGeMask"),
        ("work_group_reduce_add", "work_group_reduce_add(a0)", "workgroupAdd(a0)"),
        (
            "work_group_broadcast",
            "work_group_broadcast(a0, 1u)",
            "workgroupBroadcast(a0, uint(1u))",
        ),
    ),
)
def test_opencl_collective_probe_shapes(name, native, spelled):
    source = probes.build(CATALOG[name], "opencl").source
    crossgl = probes.build(CATALOG[name], "crossgl").source
    assert f"reqd_work_group_size({execution.THREADS}, 1, 1)" in source
    assert f"local_size_x = {execution.THREADS}," in crossgl
    assert native in source and spelled in crossgl


def test_subgroup_barrier_has_no_fence_argument_in_crossgl():
    feature = CATALOG["sub_group_barrier"]
    assert "subgroupBarrier();" in probes.build(feature, "crossgl").source
    assert (
        "sub_group_barrier(CLK_LOCAL_MEM_FENCE);" in probes.build(
            feature, "opencl"
        ).source
    )


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"),
    reason="requires an OpenCL device supporting workgroup and subgroup operations",
)
def test_collectives_match_the_native_device_and_host():
    import numpy as np

    cl = pytest.importorskip("pyopencl")
    device = next(
        d
        for p in cl.get_platforms()
        for d in p.get_devices()
        if d.available and d.compiler_available
    )
    context = cl.Context([device])
    flags = cl.mem_flags
    size = execution.THREADS
    indices = np.arange(size)
    data = np.arange(1, size + 1, dtype=np.float32)
    values = cl.Buffer(context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=data)

    def evaluate(queue, name, expected=None):
        native = probes.build(CATALOG[name], "opencl")
        crossgl = probes.build(CATALOG[name], "crossgl")
        code = runner.translate(crossgl.source, crossgl.suffix, "opencl", "cgl")
        inputs = [] if name == "get_sub_group_size" else [values]
        dtype = np.uint32 if not inputs else np.float32
        for source, entry in ((native.source, native.entry), (code, "compute_main")):
            program = cl.Program(context, source).build(options=["-cl-std=CL3.0"])
            result = np.empty(size, dtype)
            target = cl.Buffer(context, flags.WRITE_ONLY, result.nbytes)
            cl.Kernel(program, entry)(queue, (size,), (size,), *inputs, target)
            cl.enqueue_copy(queue, result, target).wait()
            if expected is None:
                width = int(result[0])
                assert 1 <= width <= size
                expected = np.minimum(width, size - indices // width * width)
            np.testing.assert_array_equal(result, expected, err_msg=name)
        return expected

    with cl.CommandQueue(context) as queue:
        widths = evaluate(queue, "get_sub_group_size")
        width = int(widths[0])
        evaluate(queue, "sub_group_shuffle", data[indices // width * width])
        evaluate(queue, "work_group_reduce_add", np.full(size, data.sum()))
        evaluate(queue, "work_group_broadcast", np.full(size, data[1]))
