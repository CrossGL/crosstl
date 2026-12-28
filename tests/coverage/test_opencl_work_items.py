"""Compare enqueue-dependent work-item queries with an independent grid on OpenCL."""

import os

import pytest

from tools.coverage import runner

_DIMENSIONAL = (
    "get_global_offset",
    "get_global_id",
    "get_global_size",
    "get_local_id",
    "get_local_size",
    "get_enqueued_local_size",
    "get_group_id",
    "get_num_groups",
)


def _queries():
    yield "get_work_dim()"
    yield "get_global_linear_id()"
    yield "get_local_linear_id()"
    for d in range(3):
        for function in _DIMENSIONAL:
            yield f"{function}({d})"


def _expected(size, local, offset):
    from math import prod

    dim = len(size)
    x, y, _ = size = size + (1,) * (3 - dim)
    lx, ly, _ = local = local + (1,) * (3 - dim)
    offset = offset + (0,) * (3 - dim)
    for i in range(prod(size)):
        pos = (i % x, (i // x) % y, i // (x * y))
        local_id = tuple(p % l for p, l in zip(pos, local))
        linear = local_id[0] + lx * (local_id[1] + ly * local_id[2])
        row = [dim, i, linear]
        for d, (p, n, l, start) in enumerate(zip(pos, size, local, offset)):
            row.extend([start, p + start, n, local_id[d], l, l, p // l, n // l])
        yield row


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires an OpenCL device"
)
def test_opencl_work_items_follow_the_host_grid():
    import numpy as np

    cl = pytest.importorskip("pyopencl")
    device = next(
        d
        for p in cl.get_platforms()
        for d in p.get_devices()
        if d.available and d.compiler_available
    )
    queries = list(_queries())
    body = "size_t i = get_global_linear_id(); if (i >= 32u) return;\n"
    body += "\n".join(
        f"outp[{len(queries)}u * i + {j}u] = {call};" for j, call in enumerate(queries)
    )
    native = "kernel void reference(global ulong* outp) {" + body + "}"
    imported = runner.translate(
        native.replace("void reference", "void imported"), ".cl", "opencl", "opencl"
    )
    source = (
        "@compute @host_workgroup_size fn direct(@group(0) @binding(0) var<storage, read_write> outp: array<u64>) {"
        + body
        + "}"
    )
    generated = runner.translate(source, ".cgl", "opencl", "cgl")
    exported = runner.translate(
        native.replace("void reference", "void exported"), ".cl", "cgl", "opencl"
    )
    roundtrip = runner.translate(exported, ".cgl", "opencl", "cgl")
    ctx = cl.Context([device])
    program = cl.Program(
        ctx, "\n".join((native, imported, generated, roundtrip))
    ).build(options=["-cl-std=CL3.0"])
    # On 64-bit devices a uint temporary silently truncates this legal offset.
    first = (1 << 32) + 7 if device.address_bits == 64 else 7
    grids = [
        ((8,), (4,), (first,)),
        ((6, 4), (3, 2), (7, 5)),
        ((4, 2, 4), (2, 1, 2), (3, 9, 2)),
    ]
    flags = cl.mem_flags
    with cl.CommandQueue(ctx) as queue:
        for entry in ("reference", "imported", "direct", "exported"):
            kernel = cl.Kernel(program, entry)
            for size, local, offset in grids:
                expected = np.full(
                    (33, len(queries)), 0xFFFFFFFFFFFFFFFF, dtype=np.uint64
                )
                rows = list(_expected(size, local, offset))
                expected[: len(rows)] = rows
                actual = np.full_like(expected, 0xFFFFFFFFFFFFFFFF)
                dest = cl.Buffer(
                    ctx, flags.READ_WRITE | flags.COPY_HOST_PTR, hostbuf=actual
                )
                kernel(queue, size, local, dest, global_offset=offset)
                cl.enqueue_copy(queue, actual, dest).wait()
                np.testing.assert_array_equal(
                    actual, expected, err_msg=f"{entry} {size}"
                )
