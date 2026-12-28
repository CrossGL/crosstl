"""OpenCL C library calls CrossGL can express directly when targeting OpenCL C.

Keep the names exact and local to this target. A spelling such as native_sin cannot be sent
to an unrelated generator as an implicitly declared function.
"""

# OpenCL C 3.0, sections 6.15.2 and 6.15.5. Both accuracy classes take float, including half_*.
# Keep the portable spellings explicit so a new OpenCL operation cannot
# silently pass through as an undeclared function on other targets.
_REDUCED_PRECISION = {
    "cos": "cos",
    "exp": "exp",
    "exp2": "exp2",
    "exp10": "exp10",
    "log": "log",
    "log2": "log2",
    "log10": "log10",
    "powr": "powr",
    "recip": "rcp",
    "rsqrt": "inversesqrt",
    "sin": "sin",
    "sqrt": "sqrt",
    "tan": "tan",
}
PORTABLE_MATH = {
    f"{prefix}_{op}": portable
    for prefix in ("native", "half")
    for op, portable in _REDUCED_PRECISION.items()
}
PORTABLE_MATH.update(
    fast_distance="distance", fast_length="length", fast_normalize="normalize"
)
# Division is an operator when porting to another target.
APPROXIMATE_MATH = {
    **{
        name: 2 if portable in {"powr", "distance"} else 1
        for name, portable in PORTABLE_MATH.items()
    },
    "native_divide": 2,
    "half_divide": 2,
}
OPENCL_MATH = {
    **APPROXIMATE_MATH,
    "fract": 2,
    "lgamma_r": 2,
    "maxmag": 2,
    "minmag": 2,
    "nan": 1,
    "pown": 2,
    "remquo": 3,
    "rootn": 2,
    "sincos": 2,
}


# (lanes, half storage, alignment to vector size) for the OpenCL C 6.15.7 overloads
# whose vectors fit a CrossGL value. An aligned three-vector occupies four elements.
VECTOR_MEMORY = {}
for _op in ("vload", "vstore"):
    _modes = ("",) if _op == "vload" else ("", "_rte", "_rtn", "_rtp", "_rtz")
    for _width in (1, 2, 3, 4):
        if _width > 1:
            VECTOR_MEMORY[f"{_op}{_width}"] = (_width, False, False)
        for _suffix in _modes:
            _tail = "_half" + (str(_width) if _width > 1 else "") + _suffix
            VECTOR_MEMORY[_op + _tail] = (_width, True, False)
            if _width > 1:
                VECTOR_MEMORY[_op + "a" + _tail] = (_width, True, True)
# OpenCL C 6.15.6 returns signed masks from comparisons, including for double vectors.
OPENCL_COMPARISONS = frozenset(
    "isequal isnotequal isgreater isgreaterequal isless islessequal islessgreater".split()
)
# OpenCL C 6.15.1. The three dimensionless queries take no argument. Every
# result except get_work_dim is the device's size_t, including the linear IDs.
WORK_ITEM_QUERIES = {
    "get_work_dim": 0,
    "get_global_linear_id": 0,
    "get_local_linear_id": 0,
    "get_global_size": 1,
    "get_global_id": 1,
    "get_local_size": 1,
    "get_enqueued_local_size": 1,
    "get_local_id": 1,
    "get_num_groups": 1,
    "get_group_id": 1,
    "get_global_offset": 1,
}
DATA_FUNCTIONS = {"upsample": 2, "shuffle": 2, "shuffle2": 3, "vec_step": 1}
EXTENDED_BITS = {
    "bit_reverse": 1,
    "bitfield_extract_signed": 3,
    "bitfield_extract_unsigned": 3,
    "bitfield_insert": 4,
}
# OpenCL C 6.15.3. The unpacked operands are char4 or uchar4. Packed
# operands are uint words, with the signedness of their bytes in the name.
PACKED_DOTS = {
    f"{operation}_4x8packed_{signs}_{'uint' if signs == 'uu' else 'int'}": signs
    for operation in ("dot", "dot_acc_sat")
    for signs in ("ss", "su", "us", "uu")
}
# Host-defined channel formats are queried directly, independently of the read overload.
IMAGE_FORMAT_QUERIES = frozenset(
    {"get_image_channel_order", "get_image_channel_data_type"}
)
FENCE_FLAGS = frozenset(
    {"CLK_LOCAL_MEM_FENCE", "CLK_GLOBAL_MEM_FENCE", "CLK_IMAGE_MEM_FENCE"}
)
MEMORY_ORDERS = frozenset(
    {
        f"memory_order_{order}"
        for order in ("relaxed", "acquire", "release", "acq_rel", "seq_cst")
    }
)
MEMORY_SCOPES = frozenset(
    {
        f"memory_scope_{scope}"
        for scope in (
            "work_item",
            "work_group",
            "sub_group",
            "device",
            "all_svm_devices",
            "all_devices",
        )
    }
)
# C11 atomics whose non-explicit operation cannot use a relaxed CrossGL atomic.
# The values are argument counts, including the object.
DEFAULT_ATOMICS = {
    "atomic_init": 2,
    "atomic_load": 1,
    "atomic_store": 2,
    "atomic_exchange": 2,
    "atomic_flag_clear": 1,
    "atomic_flag_test_and_set": 1,
    "atomic_compare_exchange_weak": 3,
    "atomic_compare_exchange_strong": 3,
    **{
        f"atomic_fetch_{op}": 2
        for op in ("add", "sub", "max", "min", "or", "and", "xor")
    },
}
# Sections 6.15.10 and 6.15.11 use pointers, including named address spaces.
POINTER_FUNCTIONS = frozenset(
    {"get_fence", "to_global", "to_local", "to_private", "prefetch"}
)
EVENT_FUNCTIONS = frozenset(
    {"async_work_group_copy", "async_work_group_strided_copy", "wait_group_events"}
)
# Enqueue commands and child-kernel queries (OpenCL C 6.15.17).
ENQUEUE_BLOCKS = frozenset(
    {
        "enqueue_kernel",
        "get_kernel_work_group_size",
        "get_kernel_preferred_work_group_size_multiple",
        "get_kernel_sub_group_count_for_ndrange",
        "get_kernel_max_sub_group_size_for_ndrange",
    }
)
ND_RANGE_FUNCTIONS = frozenset({"ndrange_1D", "ndrange_2D", "ndrange_3D"})
ENQUEUE_FUNCTIONS = (
    ENQUEUE_BLOCKS
    | ND_RANGE_FUNCTIONS
    | {
        "get_default_queue",
        "enqueue_marker",
        "create_user_event",
        "is_valid_event",
        "release_event",
        "retain_event",
        "set_user_event_status",
        "capture_event_profiling_info",
    }
)
ENQUEUE_CONSTANTS = frozenset(
    {
        "CL_COMPLETE",
        "CL_RUNNING",
        "CL_SUBMITTED",
        "CL_QUEUED",
        "CLK_NULL_EVENT",
        "CLK_NULL_QUEUE",
        "CLK_SUCCESS",
        "CLK_ENQUEUE_FAILURE",
        "CLK_INVALID_QUEUE",
        "CLK_INVALID_NDRANGE",
        "CLK_INVALID_EVENT_WAIT_LIST",
        "CLK_DEVICE_QUEUE_FULL",
        "CLK_INVALID_ARG_SIZE",
        "CLK_EVENT_ALLOCATION_FAILURE",
        "CLK_OUT_OF_RESOURCES",
        "CLK_PROFILING_COMMAND_EXEC_TIME",
        "CLK_ENQUEUE_FLAGS_NO_WAIT",
        "CLK_ENQUEUE_FLAGS_WAIT_KERNEL",
        "CLK_ENQUEUE_FLAGS_WAIT_WORK_GROUP",
    }
)
# Section 6.15.18. A collective reservation and its commit use the same scope.
PIPE_FUNCTIONS = frozenset(
    {
        "read_pipe",
        "write_pipe",
        "get_pipe_num_packets",
        "get_pipe_max_packets",
        "is_valid_reserve_id",
    }
    | {
        f"{scope}{op}_{access}_pipe"
        for scope in ("", "work_group_", "sub_group_")
        for op in ("reserve", "commit")
        for access in ("read", "write")
    }
)
OPENCL_FUNCTIONS = (
    EVENT_FUNCTIONS
    | ENQUEUE_FUNCTIONS
    | {"opencl_block"}
    | PIPE_FUNCTIONS
    | POINTER_FUNCTIONS
    | IMAGE_FORMAT_QUERIES
    | {f"opencl_{name}" for name in DEFAULT_ATOMICS}
    | frozenset(WORK_ITEM_QUERIES)
    | frozenset(OPENCL_MATH)
    | frozenset(VECTOR_MEMORY)
    | frozenset(DATA_FUNCTIONS)
    | frozenset(EXTENDED_BITS)
    | frozenset(PACKED_DOTS)
    | {"dot_acc_sat"}
    | OPENCL_COMPARISONS
    | {
        "event_t",
        "bitselect",
        "select",
        "opencl_printf",
        "opencl_atomic_work_item_fence",
    }
)
