"""MAX's memory barriers, named barriers and scheduling groups: how they are read from max.gpu.sync and probed."""

from dataclasses import replace

import pytest

import crosstl
from tools.coverage import probes, validators
from tools.coverage.execution import THREADS
from tools.coverage.features import mojo
from tools.coverage.model import VOID, Param, Signature, Type

SYNC_INIT = """
from .sync import (
    AMDScheduleBarrierMask,
    async_copy_arrive,
    cp_async_bulk_commit_group,
    cp_async_bulk_wait_group,
    mbarrier_arrive,
    mbarrier_init,
    named_barrier,
    named_barrier_arrive,
    s_waitcnt_barrier,
    schedule_group_barrier,
)
"""

SYNC = """
def named_barrier[
    num_threads: Int32,
](id: Int32 = 0):
    pass


def named_barrier_arrive[num_threads: Int32](id: Int32 = 0):
    pass


def cp_async_bulk_commit_group():
    pass


def s_waitcnt_barrier[
    *,
    vmcnt: UInt32 = _WaitCountArg.MAX_VM_CNT,
    expcnt: UInt32 = _WaitCountArg.MAX_EXP_CNT,
    lgkmcnt: UInt32 = _WaitCountArg.MAX_LGKM_CNT,
]():
    pass


def schedule_group_barrier(
    mask: AMDScheduleBarrierMask, size: Int32, sync_id: Int32
):
    pass


def async_copy_arrive[
    type: AnyType, address_space: AddressSpace, *, noinc: Bool = False
](address: Pointer[mut=True, type, _, address_space=address_space]):
    pass


def mbarrier_init[
    type: AnyType
](
    shared_mem: Pointer[mut=True, type, _, address_space=.SHARED],
    num_threads: Int32,
):
    pass


def mbarrier_arrive[
    type: AnyType
](shared_mem: Pointer[mut=True, type, _, address_space=.SHARED]) -> Int:
    return 0


def cp_async_bulk_wait_group[n: Int32, read: Bool = True]():
    pass
"""


def sync_features(sync=SYNC):
    features = mojo.parse("", "", "", "", "", sync_init=SYNC_INIT, sync=sync)
    return {f.name: f for f in features if f.group == "sync"}


def test_a_barrier_object_is_a_pointer_into_shared_memory():
    features = sync_features()
    shared = Param(Type("uint64"), "workgroup address")
    assert features["mbarrier_init"].signature == Signature(
        VOID, (shared, Param(Type("int")))
    )
    assert features["mbarrier_arrive"].signature == Signature(Type("int64"), (shared,))
    # An address space the call infers takes shared memory too, where MAX's memory barriers live.
    assert features["async_copy_arrive"].signature == Signature(VOID, (shared,))


def test_compile_time_counts_are_given_values():
    features = sync_features()
    # A named barrier waits for a whole number of warps; the id has a default.
    assert features["named_barrier"].spelling == f"named_barrier[num_threads={THREADS}]"
    assert features["named_barrier"].signature == Signature(VOID, ())
    assert features["cp_async_bulk_wait_group"].spelling == (
        "cp_async_bulk_wait_group[n=1]"
    )


def lines(feature, language):
    source = probes.build(feature, language).source
    return [line.strip() for line in source.splitlines()]


@pytest.mark.parametrize("name", ["named_barrier", "named_barrier_arrive"])
def test_all_threads_reach_the_named_barrier(name):
    feature = sync_features()[name]
    source = lines(feature, "crossgl")
    assert f"{name}({THREADS}, 0);" in source
    assert any(f"local_size_x = {THREADS}," in line for line in source)
    assert not any("if (" in line for line in source)


def test_bulk_wait_keeps_its_read_mode():
    wait = sync_features()["cp_async_bulk_wait_group"]
    assert "cp_async_bulk_wait_group(1, true);" in lines(wait, "crossgl")


@pytest.mark.parametrize(
    "name,old,new",
    [
        ("named_barrier", "id: Int32 = 0", "id: Int32 = 2"),
        ("named_barrier_arrive", "id: Int32 = 0", "id: Int32 = 7"),
        ("cp_async_bulk_wait_group", "read: Bool = True", "read: Bool = False"),
    ],
)
def test_new_defaults_do_not_reuse_the_probe(name, old, new):
    feature = sync_features(SYNC.replace(old, new))[name]
    with pytest.raises(probes.NoSpelling, match="parameters or defaults"):
        probes.build(feature, "crossgl")


def test_mojo_allocates_the_barrier_in_shared_memory_and_crossgl_declares_it():
    init = sync_features()["mbarrier_init"]
    source = lines(init, "mojo")
    assert "from std.memory import stack_allocation" in source
    assert "from max.gpu.memory import AddressSpace" in source
    assert (
        "var a0 = stack_allocation[1, UInt64, address_space=AddressSpace.SHARED]()"
        in source
    )
    assert "a0[0] = UInt64(uin[i + 0])" in source
    assert "mbarrier_init(a0, a1)" in source
    source = lines(init, "crossgl")
    assert "shared uint64_t a0;" in source
    assert "a0 = uint64_t(uin[i + 0u]);" in source
    assert "mbarrier_init(&a0, a1);" in source
    # Test the address requirement separately from the dialect's 64-bit type check.
    with pytest.raises(probes.ProbeError, match="no 64-bit integer probe for glsl"):
        probes.build(replace(init, language="glsl"), "glsl")
    narrow = Signature(
        VOID, (Param(Type("uint"), "workgroup address"), Param(Type("int")))
    )
    with pytest.raises(probes.ProbeError, match="no probe passes glsl a pointer"):
        probes.build(replace(init, language="glsl", signature=narrow), "glsl")


def test_default_wait_counts_leave_a_workgroup_execution_barrier(tmp_path):
    barrier = sync_features()["s_waitcnt_barrier"]
    assert barrier.signature == Signature(VOID, ())
    assert "s_waitcnt_barrier()" in lines(barrier, "mojo")
    assert "workgroupExecutionBarrier();" in lines(barrier, "crossgl")
    path = tmp_path / "default_wait.cgl"
    path.write_text(probes.build(barrier, "crossgl").source, encoding="utf-8")
    code = crosstl.translate(str(path), backend="mojo", format_output=False)
    assert "barrier()" in code
    assert "s_waitcnt" not in code


@pytest.mark.parametrize("counter", ["VM", "EXP", "LGKM"])
def test_omitting_a_changed_default_still_waits_for_that_counter(counter):
    sync = SYNC.replace(f"_WaitCountArg.MAX_{counter}_CNT", "0")
    barrier = sync_features(sync)["s_waitcnt_barrier"]
    assert "s_waitcnt_barrier()" in lines(barrier, "mojo")
    with pytest.raises(probes.NoSpelling, match="AMD wait counts"):
        probes.build(barrier, "crossgl")


def test_an_explicit_wait_count_cannot_reuse_the_default_counterpart():
    barrier = replace(
        sync_features()["s_waitcnt_barrier"], spelling="s_waitcnt_barrier[vmcnt=0]"
    )
    assert "s_waitcnt_barrier[vmcnt=0]()" in lines(barrier, "mojo")
    with pytest.raises(probes.NoSpelling, match="explicit AMD wait counts"):
        probes.build(barrier, "crossgl")


def test_a_standalone_wait_has_no_execution_barrier():
    init = SYNC_INIT.replace("s_waitcnt_barrier", "s_waitcnt")
    sync = SYNC.replace("s_waitcnt_barrier", "s_waitcnt")
    features = mojo.parse("", "", "", "", "", sync_init=init, sync=sync)
    wait = next(f for f in features if f.name == "s_waitcnt")
    assert wait.crossgl != "workgroupExecutionBarrier"


def test_scheduling_group_operands_are_immediate_on_both_paths():
    group = sync_features()["schedule_group_barrier"]
    source = lines(group, "mojo")
    assert "from max.gpu.sync import AMDScheduleBarrierMask" in source
    assert "schedule_group_barrier(AMDScheduleBarrierMask.ALL_ALU, 1, 0)" in source
    assert "schedule_group_barrier(1, 1, 0);" in lines(group, "crossgl")


@pytest.mark.skipif(
    not validators.available("mojo"), reason="the Mojo compiler is not installed"
)
@pytest.mark.parametrize("name", sorted(sync_features()))
@pytest.mark.parametrize("baseline", [False, True], ids=["probe", "baseline"])
def test_barrier_probes_are_valid_mojo(name, baseline):
    probe = probes.build(sync_features()[name], "mojo", baseline=baseline)
    verdict = validators.validate("mojo", probe.source, entry=probe.entry)
    assert verdict.accepted, verdict.log
