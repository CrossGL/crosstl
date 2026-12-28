"""Keep OpenCL C work-item fence flags, memory order and scope through translation."""

import pytest

from tools.coverage import decorations, probes, runner
from tools.coverage.features import opencl

HEADER = """
// OpenCL v2.0 s6.13.11 - Atomics Functions
void __ovld atomic_work_item_fence(cl_mem_fence_flags, memory_order, memory_scope);
"""
FENCE = opencl.counterpart(
    next(f for f in opencl.parse(HEADER) if f.name == "atomic_work_item_fence"), set()
)


def test_fence_probe_orders_memory_and_detects_a_weakened_translation():
    probe = probes.build(FENCE, "crossgl")
    native = probes.build(FENCE, "opencl")
    call = "atomic_work_item_fence(CLK_LOCAL_MEM_FENCE, memory_order_acq_rel, memory_scope_work_group)"
    assert call in native.source and f"opencl_{call}" in probe.source
    translated = runner.translate(probe.source, probe.suffix, "opencl", "cgl")
    assert call in translated
    assert not decorations.lost(FENCE, "opencl", translated)
    for old, new in (
        ("CLK_LOCAL_MEM_FENCE", "CLK_GLOBAL_MEM_FENCE"),
        ("memory_order_acq_rel", "memory_order_relaxed"),
        ("memory_scope_work_group", "memory_scope_device"),
        (call, "mem_fence(CLK_LOCAL_MEM_FENCE)"),
    ):
        changed = translated.replace(old, new) + f"\n// {call}"
        assert FENCE.name in decorations.lost(FENCE, "opencl", changed)


@pytest.mark.parametrize(
    "order", ["relaxed", "acquire", "release", "acq_rel", "seq_cst"]
)
@pytest.mark.parametrize(
    "flags,scope",
    [
        ("CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE", "work_group"),
        ("CLK_GLOBAL_MEM_FENCE", "device"),
        ("CLK_IMAGE_MEM_FENCE", "work_item"),
    ],
)
def test_fence_round_trip(flags, order, scope):
    call = (
        f"atomic_work_item_fence({flags}, memory_order_{order}, memory_scope_{scope})"
    )
    source = f"kernel void probe(global int *outp) {{ {call}; outp[0] = 1; }}"
    imported = runner.translate(source, ".cl", "cgl", "opencl")
    assert "opencl_atomic_work_item_fence(" in imported
    for generated in (
        runner.translate(source, ".cl", "opencl", "opencl"),
        runner.translate(imported, ".cgl", "opencl", "cgl"),
    ):
        assert generated.count(call) == 1


@pytest.mark.parametrize(
    "args,reason",
    [
        ("CLK_IMAGE_MEM_FENCE", "3 arguments"),
        ("0, memory_order_acquire, memory_scope_device", "memory flag"),
        (
            "CLK_LOCAL_MEM_FENCE, memory_order_seq_cst, memory_scope_work_item",
            "image fence",
        ),
        ("CLK_LOCAL_MEM_FENCE, order, memory_scope_work_group", "memory order"),
        ("CLK_GLOBAL_MEM_FENCE, memory_order_release, order", "memory scope"),
    ],
)
def test_bad_fence_arguments_are_refused(args, reason):
    source = f"""shader Fence {{
        compute {{
            buffer int* values;
            void main() {{ int order = values[0]; opencl_atomic_work_item_fence({args}); }}
        }}
    }}"""
    with pytest.raises(runner.Refused, match=reason):
        runner.translate(source, ".cgl", "opencl", "cgl")


def test_other_targets_do_not_accept_opencl_memory_constants():
    probe = probes.build(FENCE, "crossgl")
    with pytest.raises(
        runner.Refused, match="opencl_atomic_work_item_fence|CLK_LOCAL_MEM_FENCE"
    ):
        runner.translate(probe.source, probe.suffix, "directx", "cgl")
