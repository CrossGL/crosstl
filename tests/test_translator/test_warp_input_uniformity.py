"""Uniform workgroup inputs when CUDA shuffles lower to shared memory in HLSL."""

import pytest

import crosstl
from crosstl.translator import parse
from crosstl.translator.semantics.warp import (
    CudaWarpIntrinsicUnsupportedError,
    WarpLegalizer,
)
from crosstl.translator.semantics.warp_barrier_checks import check_warp_barriers
from tests.kernel_value_helpers import run_code


def _translate(tmp_path, rounds):
    path = tmp_path / "exchange.cu"
    path.write_text(f"""
        __device__ unsigned count(unsigned index) {{ return index + 1u; }}
        __device__ unsigned block() {{ return blockIdx.x; }}
        extern "C" __global__ void exchange(const int* src, int* dst) {{
            unsigned i = threadIdx.x + blockIdx.x * blockDim.x;
            int v = src[i];
            for (unsigned j = 0; j < {rounds}; ++j) {{
                v = __shfl_xor_sync(0xffffffffu, v, 1);
            }}
            dst[i] = v;
        }}
    """)
    return crosstl.translate(
        str(path),
        backend="directx",
        format_output=False,
        source_options={"threadgroup_size": [64, 1, 1]},
    )


def test_workgroup_id_can_control_a_loop_through_a_helper(tmp_path):
    code = _translate(tmp_path, "count(block())")
    assert "SV_GroupID" in code
    assert "GroupMemoryBarrierWithGroupSync" in code


def test_two_warps_exchange_once_in_the_first_group_and_twice_in_the_next(tmp_path):
    code = _translate(tmp_path, "count(block())")
    _, out = run_code(
        tmp_path, "hlsl", code, [("i", list(range(128))), ("i", [-77] * 129)], 2
    )
    assert out == [i ^ 1 for i in range(64)] + list(range(64, 128)) + [-77]


@pytest.mark.parametrize(
    "rounds", ["count(threadIdx.x)", "count(block() + threadIdx.x)"]
)
def test_varying_helper_arguments_still_refuse_the_shuffle(tmp_path, rounds):
    with pytest.raises(CudaWarpIntrinsicUnsupportedError) as raised:
        _translate(tmp_path, rounds)
    assert raised.value.reason_code == "non-uniform-control-flow"


_LOOP = """
    for (uint j = 0u; j <= group.x; j++) {
        v = __shfl_xor_sync(0xFFFFFFFF, v, 1);
    }
"""


def _entry(name, semantic, body=_LOOP):
    return f"""
        compute {name} {{
            layout(local_size_x = 64) in;
            void main(uint3 group @{semantic}) {{
                int v = 0;
                {body}
            }}
        }}
    """


def _check(stages):
    shader = parse("shader WarpInputs {" + stages + "}")
    assert WarpLegalizer(shader, "directx").run()
    check_warp_barriers(shader, "directx")


@pytest.mark.parametrize(
    "stages",
    [
        _entry("a", "SV_GroupID") + _entry("b", "SV_GroupThreadID"),
        "uniform uint3 group;" + _entry("b", "SV_DispatchThreadID"),
        _entry(
            "a",
            "SV_GroupID",
            "if (true) { uint3 group = gl_LocalInvocationID;" + _LOOP + "}",
        ),
        _entry(
            "a",
            "SV_GroupThreadID",
            "if (true) { uint3 group = gl_WorkGroupID; }" + _LOOP,
        ),
        _entry("a", "SV_GroupID", _LOOP.replace("group.x", "SV_GroupID.x")),
    ],
    ids=["prior-entry", "global", "shadowing-local", "expired-local", "bare-semantic"],
)
def test_only_the_resolved_group_input_is_uniform(stages):
    with pytest.raises(CudaWarpIntrinsicUnsupportedError) as raised:
        _check(stages)
    assert raised.value.reason_code == "non-uniform-control-flow"


def test_local_shadows_a_varying_parameter():
    body = "if (true) { uint3 group = gl_WorkGroupID;" + _LOOP + "}"
    _check(_entry("a", "SV_GroupThreadID", body))


_READ_ONLY_CONDITIONS = """
__global__ void exchange(const int* __restrict__ bounds, int* dst, int n) {
    int v = threadIdx.x;
    int skipped = 0;
    if (bounds[blockIdx.x + 1] > bounds[blockIdx.x]) {
        for (int j = 0; j < bounds[blockIdx.x + 1]; ++j) {
            for (int i = 0; i < 4; ++i) {
                if (i == (int)threadIdx.x) { continue; }
                if (i > (int)threadIdx.x + 1) { break; }
                ++skipped;
            }
            switch (threadIdx.x) { case 0: skipped += 1; break; default: break; }
            v = __shfl_sync(0xffffffffu, v, 3) + 1;
        }
    }
    dst[blockIdx.x * 64 + threadIdx.x] = v + 100 * skipped;
}
"""


def test_a_read_only_buffer_and_jumps_inside_a_turn_keep_the_lanes_together(tmp_path):
    path = tmp_path / "bounds.cu"
    path.write_text(_READ_ONLY_CONDITIONS)
    options = {"threadgroup_size": [64, 1, 1]}
    codes = {
        target: crosstl.translate(
            str(path), backend=target, format_output=False, source_options=options
        )
        for target in ("directx", "wgsl", "metal")
    }
    # The first block has two turns, and the second one, whose bounds are equal, none.
    turns = [2, 0]
    expected = []
    for block in range(2):
        for lane in range(64):
            counted = sum(i != lane for i in range(min(4, lane + 2))) + (lane == 0)
            value = lane if not turns[block] else lane // 32 * 32 + 3 + turns[block]
            expected.append(value + 100 * counted * turns[block])
    buffers = [("i", [0, 2, 2]), ("i", [0] * 128), ("i", [0])]
    _, out, _ = run_code(tmp_path, "hlsl", codes["directx"], buffers, 2)
    assert out == expected


def test_a_written_buffer_still_divides_the_lanes(tmp_path):
    path = tmp_path / "bounds.cu"
    path.write_text(_READ_ONLY_CONDITIONS.replace("const int* __restrict__", "int*"))
    with pytest.raises(CudaWarpIntrinsicUnsupportedError) as raised:
        crosstl.translate(
            str(path),
            backend="directx",
            source_options={"threadgroup_size": [64, 1, 1]},
        )
    assert raised.value.reason_code == "non-uniform-control-flow"


@pytest.mark.parametrize(
    "jump",
    ["continue;", "return;", "if (skipped) break; v = __shfl_sync(0xffffffffu, v, 1);"],
)
def test_a_jump_out_of_a_switch_past_the_shuffle_is_refused(tmp_path, jump):
    path = tmp_path / "switch.cu"
    path.write_text(f"""
        __global__ void exchange(int* dst, int n) {{
            int v = threadIdx.x, skipped = threadIdx.x & 1;
            for (int j = 0; j < n; ++j) {{
                switch (n + j) {{
                    case 0: if (skipped) {{ {jump} }} break;
                    default: break;
                }}
                v = __shfl_sync(0xffffffffu, v, 3);
            }}
            dst[threadIdx.x] = v;
        }}
    """)
    with pytest.raises(CudaWarpIntrinsicUnsupportedError) as raised:
        crosstl.translate(
            str(path), backend="wgsl", source_options={"threadgroup_size": [64, 1, 1]}
        )
    assert raised.value.reason_code == "non-uniform-control-flow"
