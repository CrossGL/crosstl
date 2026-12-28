"""Target-specific synchronization operations in MAX's gpu.sync module.

Keep the compile-time operands in CrossGL, ahead of any run-time arguments.
Dropping a barrier id, participant count or copy group would change which
threads or which transfers a kernel waits for.
"""

NAMED_BARRIERS = frozenset({"named_barrier", "named_barrier_arrive"})
BULK_COMMIT = "cp_async_bulk_commit_group"
BULK_WAIT = "cp_async_bulk_wait_group"
NVIDIA_GROUPS = NAMED_BARRIERS | {BULK_COMMIT, BULK_WAIT}

# MAX 26.7.0 max.gpu.sync.sync, _WaitCountArg and AMDScheduleBarrierMask.
AMD_WAIT_LIMITS = {"vmcnt": 63, "expcnt": 7, "lgkmcnt": 15}
AMD_WAIT = frozenset({"s_waitcnt", "s_waitcnt_barrier"})
AMD_SCHEDULE = frozenset({"schedule_barrier", "schedule_group_barrier"})
AMD_MASKS = {
    "NONE": 0,
    **{
        name: 1 << bit
        for bit, name in enumerate(
            (
                "ALL_ALU",
                "VALU",
                "SALU",
                "MFMA",
                "ALL_VMEM",
                "VMEM_READ",
                "VMEM_WRITE",
                "ALL_DS",
                "DS_READ",
                "DS_WRITE",
                "TRANS",
            )
        )
    },
}
# MAX 26.7.0 max.gpu.sync.sync. The first operand is always a pointer
# into workgroup storage. The arrival token occupies a full 64-bit word.
MEMORY_BARRIERS = {
    "async_copy_arrive": ("address",),
    "mbarrier_init": ("shared_mem", "num_threads"),
    "mbarrier_arrive": ("shared_mem",),
    "mbarrier_test_wait": ("shared_mem", "state"),
    "mbarrier_arrive_expect_tx_shared": ("addr", "tx_count"),
    "mbarrier_arrive_expect_tx_relaxed": ("addr", "tx_count"),
    "mbarrier_try_wait_parity_shared": ("addr", "phase", "ticks"),
    "umma_arrive_leader_cta": ("mbar_ptr",),
    "umma_arrive_peer_cta": ("mbar_ptr",),
}
BARRIER_RESULTS = {
    "mbarrier_arrive": "int64_t",
    "mbarrier_test_wait": "bool",
    "mbarrier_arrive_expect_tx_relaxed": "uint64_t",
}
MOJO_SYNC_FUNCTIONS = (
    NVIDIA_GROUPS | AMD_WAIT | AMD_SCHEDULE | frozenset(MEMORY_BARRIERS)
)


def amd_sync_error(name, operands):
    """A reason these operands cannot be encoded as AMD immediate arguments, if any."""
    if name in AMD_WAIT:
        if not operands:
            return None
        if len(operands) != 3:
            return "expected vmcnt, expcnt and lgkmcnt"
        for value, (counter, limit) in zip(operands, AMD_WAIT_LIMITS.items()):
            if value is None or not 0 <= value <= limit:
                return f"{counter} must be constant in the range 0 to {limit}"
        return None
    if name == "schedule_barrier":
        if not operands:
            return None
        if len(operands) != 1:
            return "expected only a scheduling mask"
    elif len(operands) != 3:
        return "expected a scheduling mask, size and sync id"
    if operands[0] is None or not 0 <= operands[0] <= sum(AMD_MASKS.values()):
        return "expected a constant AMD scheduling mask"
    if len(operands) == 3:
        _, size, sync_id = operands
        if size is None or not 1 <= size < 2**31:
            return "expected a positive constant Int32 group size"
        if sync_id is None or not 0 <= sync_id < 2**31:
            return "expected a nonnegative constant Int32 sync id"
    return None


def valid_participants(count):
    """A named barrier counts whole NVIDIA warps in a single thread block."""
    return count is not None and 0 < count <= 1024 and count % 32 == 0


def valid_pending_groups(count):
    """MAX takes the count of outstanding groups as a compile-time Int32."""
    return count is not None and 0 <= count < 2**31
