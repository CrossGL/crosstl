"""PoCL subgroup queries and exchanges on a verified single-subgroup CPU launch."""

from __future__ import annotations

import re
from functools import lru_cache

MISMATCH = "native subgroup result differs from the verified lane layout"
UNAVAILABLE = "cannot verify a single PoCL subgroup with consecutive lane IDs"
_QUERIES = {
    "get_num_sub_groups",
    "get_enqueued_num_sub_groups",
    "get_max_sub_group_size",
    "get_sub_group_size",
    "get_sub_group_id",
    "get_sub_group_local_id",
}
OPERATIONS = {
    "cl_khr_subgroups": _QUERIES | {"sub_group_broadcast"},
    "cl_khr_subgroup_shuffle": {"sub_group_shuffle", "sub_group_shuffle_xor"},
}
_EXCHANGE = re.compile(
    r"sub_group_(?:broadcast|shuffle|shuffle_xor)\(a0, ([0-9]{1,3})u\)"
)


def query(name):
    return name in _QUERIES


def bounded_exchange(result, size):
    # With a power-of-two lane count, XOR with a smaller constant stays in the group.
    match = _EXCHANGE.fullmatch(result)
    return bool(match and size & (size - 1) == 0 and int(match[1]) < size)


def compatible(queue, kernel, size):
    """Check each compiled kernel separately. A previous launch cannot prove its width."""
    import pyopencl as cl

    try:
        props = cl.kernel_sub_group_info
        return (
            kernel.get_sub_group_info(
                queue.device, props.MAX_SUB_GROUP_SIZE_FOR_NDRANGE, [size]
            )
            == size
            and kernel.get_sub_group_info(
                queue.device, props.SUB_GROUP_COUNT_FOR_NDRANGE, [size]
            )
            == 1
        )
    except (AttributeError, cl.Error):
        return False


@lru_cache(maxsize=2)
def _calibrated(queue, size):
    """Check the mapping from work-item IDs to lanes independently of either probe."""
    import numpy as np
    import pyopencl as cl

    layout = f"""__kernel __attribute__((reqd_work_group_size({size}, 1, 1)))
    void layout(__global uint4* lanes) {{
        lanes[get_global_id(0)] = (uint4)(get_sub_group_id(), get_sub_group_local_id(),
                                          get_sub_group_size(), get_num_sub_groups());
    }}"""
    output = np.full((size + 1, 4), 0xFFFFFFFF, np.uint32)
    try:
        program = cl.Program(queue.context, layout).build(options=["-cl-std=CL3.0"])
        kernel = cl.Kernel(program, "layout")
        if not compatible(queue, kernel, size):
            return False
        buffer = cl.Buffer(
            queue.context,
            cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR,
            hostbuf=output,
        )
        kernel(queue, (size,), (size,), buffer)
        cl.enqueue_copy(queue, output, buffer).wait()
    except cl.Error:
        return False
    return _ordered(output, size)


def _ordered(output, size):
    import numpy as np

    return (
        np.all(output[-1] == 0xFFFFFFFF)
        and np.all(output[:-1, 0] == 0)
        and np.array_equal(output[:-1, 1], np.arange(size))
        and np.all(output[:-1, 2] == size)
        and np.all(output[:-1, 3] == 1)
    )


def available(queue, name, size):
    # Both forms of broadcast can use sub_group_shuffle in the translation.
    extensions = queue.device.extensions.split()
    return (
        "cl_khr_subgroups" in extensions
        and (query(name) or "cl_khr_subgroup_shuffle" in extensions)
        and _calibrated(queue, size)
    )


def prepare(name, size):
    import numpy as np

    lanes = np.arange(size, dtype=np.uint32)
    if name == "get_sub_group_local_id":
        return [], lanes
    if query(name):
        value = {
            "get_max_sub_group_size": size,
            "get_sub_group_size": size,
            "get_sub_group_id": 0,
            "get_enqueued_num_sub_groups": 1,
            "get_num_sub_groups": 1,
        }[name]
        return [], np.full(size, value, np.uint32)
    data = (lanes + 1).astype(np.float32)
    expected = (
        data[lanes ^ 1]
        if name == "sub_group_shuffle_xor"
        else np.full_like(data, data[0])
    )
    return [data], expected.view(np.uint32)
