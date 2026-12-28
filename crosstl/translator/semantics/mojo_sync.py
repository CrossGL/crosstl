"""Target-specific synchronization operations in MAX's gpu.sync module.

Keep the compile-time operands in CrossGL, ahead of any run-time arguments.
Dropping a barrier id, participant count or copy group would change which
threads or which transfers a kernel waits for.
"""

NAMED_BARRIERS = frozenset({"named_barrier", "named_barrier_arrive"})
BULK_COMMIT = "cp_async_bulk_commit_group"
BULK_WAIT = "cp_async_bulk_wait_group"
MOJO_SYNC_FUNCTIONS = NAMED_BARRIERS | {BULK_COMMIT, BULK_WAIT}


def valid_participants(count):
    """A named barrier counts whole NVIDIA warps in a single thread block."""
    return count is not None and 0 < count <= 1024 and count % 32 == 0


def valid_pending_groups(count):
    """MAX takes the count of outstanding groups as a compile-time Int32."""
    return count is not None and 0 <= count < 2**31
