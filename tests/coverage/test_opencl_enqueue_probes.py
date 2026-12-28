"""Check that the child runs on its device queue and that completion events keep their lifetime."""

from dataclasses import replace

import pytest

from tools.coverage import decorations, probes, runner, validators
from tools.coverage.features import opencl
from tools.coverage.model import VOID, Feature, Signature
from tools.coverage.opencl_enqueue import ENQUEUE_SIGNATURES


def _feature(name):
    feature = Feature(
        "opencl", "function", name, ENQUEUE_SIGNATURES[name], "enqueue-kernels"
    )
    return opencl.counterpart(feature, set())


def _round_trip(source):
    saved = runner.translate(source, ".cl", "cgl", "opencl")
    return (
        runner.translate(saved, ".cgl", "opencl", "cgl"),
        runner.translate(source, ".cl", "opencl", "opencl"),
    )


@pytest.mark.parametrize("name", sorted(ENQUEUE_SIGNATURES))
def test_opencl_device_enqueue_keeps_calls_and_captured_writes(name):
    feature = _feature(name)
    native = probes.build(feature, "opencl")
    crossgl = probes.build(feature, "crossgl")
    assert native.reads == crossgl.reads
    for language in ("opencl", "crossgl"):
        assert name + "(" not in probes.build(feature, language, baseline=True).source
        with pytest.raises(probes.ProbeError, match="overload"):
            probes.build(replace(feature, signature=Signature(VOID, ())), language)
    generated = runner.translate(crossgl.source, ".cgl", "opencl", "cgl")
    for code in (native.source, generated, *_round_trip(native.source)):
        assert not decorations.lost(feature, "opencl", code)
        mutant = code.replace(name + "(", "missing(") + f"\n// {name}("
        assert name in decorations.lost(feature, "opencl", mutant)
        if "child_data" in native.source:
            changed = code.replace("child_data[i]", "other[i]")
            assert "child kernel" in decorations.lost(feature, "opencl", changed)
            assert (
                code.index("^{") < code.index("child_data[i]") < code.index("outp[i] =")
            )
        if name == "retain_event":
            assert code.count("release_event(") == 2
            leaked = code.replace("release_event(", "lost(", 1)
            assert "release_event" in decorations.lost(feature, "opencl", leaked)
            assert code.index("is_valid_event(") < code.index("retain_event(")
        if name == "capture_event_profiling_info":
            assert "__global ulong* ticks" in code
            assert "create_user_event" not in code
            assert (
                code.index("enqueue_kernel(")
                < code.index("if (result == CLK_SUCCESS)")
                < code.index("capture_event_profiling_info(")
                < code.index("release_event(")
            )
    if validators.available("opencl"):
        for run in runner.run_output, runner.run_input:
            result = run(feature, "opencl")
            assert result.outcome == "supported", result.detail


@pytest.mark.parametrize(
    "block", ["^{child(data, i);}", "^(void){data[i] = 1; child(data, i);}"]
)
def test_child_keeps_captures_and_a_call_that_returns_void(block):
    source = """
    void child(global int* data, uint i) { data[i] += 3; }
    kernel void run(global int* data, global int* outp) {
        uint i = get_global_id(0);
        queue_t q = get_default_queue();
        size_t sizes[2] = {1, 1};
        ndrange_t grid = ndrange_2D(sizes, sizes, sizes);
        int result = -1;
        if (q != 0) {
            clk_event_t event = CLK_NULL_EVENT;
            result = enqueue_kernel(q, CLK_ENQUEUE_FLAGS_WAIT_KERNEL, grid, 0u, 0, &event, BLOCK);
            if (result == CLK_SUCCESS) { release_event(event); }
        }
        outp[i] = result;
    }""".replace("BLOCK", block)
    for code in _round_trip(source):
        assert "ndrange_2D(sizes, sizes, sizes)" in code
        assert "size_t sizes[2]" in code
        assert (
            code.index("enqueue_kernel(")
            < code.index("^{")
            < code.index("child(data, i);")
        )
        if "data[i] = 1" in block:
            assert (
                code.index("^{")
                < code.index("data[i] = 1")
                < code.index("child(data, i);")
            )
        if validators.available("opencl"):
            result = validators.validate("opencl", code)
            assert result.accepted, result.log


@pytest.mark.parametrize(
    "statement, reason",
    [
        ("get_default_queue(1);", "no overload"),
        ("is_valid_event(1);", "clk_event_t"),
        ("release_event(q);", "clk_event_t"),
        ("set_user_event_status(e, 1.0);", "integer scalar"),
        (
            "capture_event_profiling_info(e, CLK_PROFILING_COMMAND_EXEC_TIME, &i);",
            "writable global",
        ),
        ("ndrange_1D(1.5);", "integer scalar"),
        ("ndrange_2D(i);", "size_t"),
        ("size_t s[2]; ndrange_3D(s);", "3 size_t"),
        ("enqueue_marker(q, 1u, 0, &e);", "missing"),
        ("enqueue_marker(q, 2u, &e, &e);", "length"),
        ("enqueue_marker(q, 0u, 0, 0);", "missing"),
        ("enqueue_marker(q, 1u, &i, &e);", "clk_event_t"),
        ("clk_event_t list[2]; enqueue_marker(q, 3u, list, &e);", "length"),
        ("enqueue_kernel(q, 0, ndrange_1D(1), 0);", "child kernel"),
        ("get_kernel_work_group_size(opencl_block(3));", "calls and array writes"),
        ("get_kernel_sub_group_count_for_ndrange(e, opencl_block());", "ndrange_t"),
        (
            "get_kernel_work_group_size(opencl_block(is_valid_event(bad())));",
            "returns void",
        ),
    ],
)
def test_invalid_device_queue_calls_are_refused(statement, reason):
    source = f"""shader Probe {{
        void bad() {{}}
        compute {{ void main() {{
            queue_t q = get_default_queue();
            clk_event_t e = CLK_NULL_EVENT;
            int i = 0;
            {statement}
        }} }}
    }}"""
    with pytest.raises(runner.Refused, match=reason):
        runner.translate(source, ".cgl", "opencl", "cgl")


def test_block_arguments_and_declarations_are_not_silently_dropped():
    for block in ("^(local void* data){}", "^{int x = 3;}"):
        with pytest.raises(runner.Refused, match="child"):
            runner.translate(
                "kernel void k(global uint* outp){outp[0]=get_kernel_work_group_size("
                + block
                + ");}",
                ".cl",
                "opencl",
                "opencl",
            )


def test_ordinary_void_arguments_and_user_defined_names_remain_distinct():
    source = """shader Probe {
        void helper() {}
        uint opencl_block(int a) {return uint(a);}
        compute {void main() {uint x = opencl_block(helper());}}
    }"""
    with pytest.raises(runner.Refused, match="returns void"):
        runner.translate(source, ".cgl", "opencl", "cgl")
    program = """uint retain_event(uint x) { return x+1u; }
        kernel void k(global uint* x) { x[0]=retain_event(x[0]); }"""
    for code in _round_trip(program):
        assert "uint retain_event_(uint x)" in code and "retain_event_(x[0])" in code
