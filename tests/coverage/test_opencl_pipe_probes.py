"""Exercise packet types, directions and matching reservations across OpenCL C translations."""

from dataclasses import replace

import pytest

from tools.coverage import decorations, probes, runner, validators
from tools.coverage.features import opencl
from tools.coverage.model import OPENCL_PIPE_FUNCTIONS, VOID, Feature, Signature


def _feature(name):
    signature = (
        opencl._signature("bool", "reserve_id_t")
        if name == "is_valid_reserve_id"
        else opencl.specified(name)
    )
    return opencl.counterpart(
        Feature("opencl", "function", name, signature, "pipe"), set()
    )


def _translations(native):
    imported = runner.translate(native, ".cl", "cgl", "opencl")
    return (
        runner.translate(native, ".cl", "opencl", "opencl"),
        runner.translate(imported, ".cgl", "opencl", "cgl"),
    )


@pytest.mark.parametrize("name", sorted(OPENCL_PIPE_FUNCTIONS))
def test_opencl_pipe_probes_keep_access_and_pair_every_reservation(name):
    feature = _feature(name)
    native = probes.build(feature, "opencl")
    crossgl = probes.build(feature, "crossgl")
    assert native.reads == crossgl.reads
    for lang in ("opencl", "crossgl"):
        assert name + "(" not in probes.build(feature, lang, baseline=True).source
        with pytest.raises(probes.ProbeError, match="overload"):
            probes.build(replace(feature, signature=Signature(VOID, ())), lang)

    mode = "write" if name.endswith("write_pipe") else "read"
    assert f"opencl_{mode}_pipe<int>" in crossgl.source
    generated = runner.translate(crossgl.source, ".cgl", "opencl", "cgl")
    for code in (native.source, generated, *_translations(native.source)):
        assert f"{mode}_only pipe int" in code
        assert not decorations.lost(feature, "opencl", code)
        if "reserve" in name or "commit" in name:
            prefix = next(
                (s for s in ("work_group_", "sub_group_") if name.startswith(s)), ""
            )
            start = code.index(f"{prefix}reserve_{mode}_pipe(")
            check = code.index("if (is_valid_reserve_id(")
            move = code.index(f"status = {mode}_pipe(")
            end = code.index(f"{prefix}commit_{mode}_pipe(")
            assert start < check < move < end
            assert ", 0u, " in code[move:end] and ", 1u)" in code[start:check]
        assert "outp[i] =" in code
        for call in OPENCL_PIPE_FUNCTIONS[name]:
            mutant = code.replace(call + "(", "absent(") + f"\n// {call}("
            assert call in decorations.lost(
                feature, "opencl", mutant, imported="opencl"
            )
    if validators.available("opencl"):
        for run in (runner.run_input, runner.run_output):
            result = run(feature, "opencl")
            assert result.outcome == "supported", result.detail


@pytest.mark.parametrize(
    "source, expected",
    [
        (
            "void take(pipe int p, global int* dst) { read_pipe(p, dst); }"
            "kernel void k(pipe int p, global int* x) { take(p,x); }",
            "void take(read_only pipe int p, __global int* dst)",
        ),
        (
            "kernel void k(__write_only pipe float4 p, global float4* x) { write_pipe(p, x); }",
            "write_only pipe float4 p",
        ),
        (
            "typedef pipe int packets;"
            "kernel void k(packets p, global int* x) { read_pipe(p, x); }",
            "read_only pipe int p",
        ),
        (
            "typedef struct {int i; float f;} P;"
            "kernel void k(write_only pipe P p, global const P* x) { write_pipe(p, x); }",
            "write_only pipe P p",
        ),
        (
            "kernel void k(write_only pipe int p, global uint* x) { x[0]=get_pipe_num_packets(p); }",
            "get_pipe_num_packets(p)",
        ),
        (
            "kernel void k(global int* x) { reserve_id_t r=CLK_NULL_RESERVE_ID; x[0]=is_valid_reserve_id(r); }",
            "reserve_id_t r = CLK_NULL_RESERVE_ID",
        ),
    ],
)
def test_packet_types_helpers_typedefs_and_invalid_reservation_constant(
    source, expected
):
    for code in _translations(source):
        assert expected in code
        if validators.available("opencl"):
            result = validators.validate("opencl", code)
            assert result.accepted, result.log


def test_pipe_names_do_not_capture_program_functions():
    code = """shader Probe {
        int read_pipe(int x) { return x + 1; }
        buffer int* dst;
        compute { void main() { dst[0] = read_pipe(4); } }
    }"""
    result = runner.translate(code, ".cgl", "opencl", "cgl")
    assert "int read_pipe_(int x)" in result and "read_pipe_(4)" in result


@pytest.mark.parametrize(
    "statement, reason",
    [
        ("write_pipe(p, &v);", "write_only"),
        ("read_pipe(q, &v);", "read_only"),
        ("read_pipe(p, v);", "packet type"),
        ("float f; read_pipe(p, &f);", "packet type"),
        ("read_pipe(p, &src[0]);", "writable"),
        ("commit_read_pipe(p, 1u);", "reservation"),
        ("reserve_read_pipe(p, 2.5);", "integer scalar"),
        ("read_pipe(p, r, 1.0, &v);", "integer scalar"),
        ("read_pipe(p, r, &v);", "no overload"),
        ("write_pipe(q, v, 0u, &v);", "reservation"),
        ("get_pipe_num_packets(v);", "needs a pipe"),
        ("is_valid_reserve_id(0u);", "reservation"),
        ("is_valid_reserve_id();", "needs a reservation"),
        ("opencl_read_pipe<int> z;", "local"),
        ("opencl_read_pipe<int> z[2];", "array or pointer"),
    ],
)
def test_invalid_pipe_argument_is_refused(statement, reason):
    probe = f"""@compute @workgroup_size(1, 1, 1)
        fn run(opencl_read_pipe<int> p, opencl_write_pipe<int> q,
               @group(0) @binding(0) var<storage, read> src: array<int>) {{
            int v = 1;
            reserve_id_t r = CLK_NULL_RESERVE_ID;
            {statement}
        }}"""
    with pytest.raises(runner.Refused, match=reason):
        runner.translate(probe, ".cgl", "opencl", "cgl")


def test_invalid_access_and_unsupported_targets_fail_closed():
    probe = "kernel void k(read_write pipe int p, global int *x) { read_pipe(p,x); }"
    with pytest.raises(runner.Refused, match="read_only or write_only"):
        runner.translate(probe, ".cl", "opencl", "opencl")
    saved = runner.translate(
        probe.replace("read_write", "read_only"), ".cl", "cgl", "opencl"
    )
    with pytest.raises(runner.Refused, match="function .read_pipe. is not declared"):
        runner.translate(saved, ".cgl", "directx", "cgl")
