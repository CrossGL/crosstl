"""Compute inputs named by the stage are values supplied by the dispatch, including in helpers."""

import re

import pytest

from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from crosstl.translator.semantics import ComputeInputParameterError
from crosstl.translator.semantics.compute_input_parameters import (
    bind_compute_input_aliases,
)
from tests.kernel_value_helpers import kernel_values

from .test_compute_input_parameters import compiles, translate
from .test_helper_stage_builtin_inputs import _validate

IDS = """shader IDs {
    buffer uint* outp;
    compute {
        layout(local_size_x = 4, local_size_y = 1, local_size_z = 1) in;
        uint3 gid @input @gl_GlobalInvocationID;
        uint3 lid @input @gl_LocalInvocationID;
        uint3 block_id @input @gl_WorkGroupID;
        uint lane @input @gl_LocalInvocationIndex;
        void main() {
            uint i = gl_WorkGroupID.x * 4u + gl_LocalInvocationIndex;
            outp[i] = helper() + 1000u * lane;
        }
    }
    uint helper() { return gid[0] + 10u * lid.x + 100u * block_id.x; }
}"""

SHADOWS = """shader Names {
    buffer uint* outp;
    compute {
        layout(local_size_x = 4, local_size_y = 1, local_size_z = 1) in;
        int2 gid @input @gl_GlobalInvocationID;
        void main(uint x @gl_GlobalInvocationID) { outp[x] = helper(); }
    }
    struct Data { uint gid; };
    T gid<T>(T x) { return x + x; }
    uint offset(uint gid) { return gid + 9u; }
    uint helper() {
        Data data;
        data.gid = gid<uint>(3u);
        uint v = uint(gid.x + gid.y);
        if (v > 2u) {
            uint gid = 7u;
            v += offset(gid);
        }
        return v + data.gid;
    }
}"""


@pytest.mark.parametrize("target", ["directx", "slang", "wgsl", "metal", "cuda", "hip"])
def test_each_value_is_bound_once(tmp_path, target):
    code = translate(tmp_path, IDS, target, ".cgl")
    assert not re.search(r"\b(gid|lid|block_id|lane)\b", code), code
    if target in {"cuda", "hip"}:
        assert "blockIdx.x" in code and "threadIdx.x" in code and "blockDim.x" in code
        if target == "cuda":
            compiles(tmp_path, code, "out.cu", "nvcc", "--ptx")
        else:
            compiles(
                tmp_path, code, "out.hip", "hipcc", "--offload-arch=gfx1100", "--genco"
            )
    else:
        dispatch_input = {
            "metal": "[[thread_position_in_grid]]",
            "wgsl": "@builtin(global_invocation_id)",
            "directx": "SV_DispatchThreadID",
            "slang": "SV_DispatchThreadID",
        }
        assert code.count(dispatch_input[target]) == 1, code
        _validate(tmp_path, target, code, "cs")


@pytest.mark.parametrize("target", ["directx", "slang", "wgsl"])
@pytest.mark.parametrize("source", [IDS, SHADOWS], ids=["ids", "shadows"])
def test_two_workgroups_read_the_dispatch_inputs(tmp_path, target, source):
    (outp,) = kernel_values(
        tmp_path, source, target, [("I", [9012] * 10)], 2, suffix=".cgl"
    )
    if source == IDS:
        expected = [i + 1010 * (i % 4) + 100 * (i // 4) for i in range(8)]
    else:
        expected = [i + 6 + (16 if i > 2 else 0) for i in range(8)]
    assert outp == [*expected, 9012, 9012]


@pytest.mark.parametrize(
    "declaration",
    [
        "float3 gid @input @gl_GlobalInvocationID;",
        "uint3 gid @input @gl_GlobalInvocationID; uint3 gid @input @gl_LocalInvocationID;",
        "uint3 gid @input @gl_GlobalInvocationID; uint3 gl_GlobalInvocationID;",
    ],
)
def test_conflicting_or_incompatible_declarations_are_refused(tmp_path, declaration):
    source = IDS.replace("uint3 gid @input @gl_GlobalInvocationID;", declaration)
    with pytest.raises(ComputeInputParameterError):
        translate(tmp_path, source, "metal", ".cgl")


def test_a_shared_helper_cannot_choose_between_two_different_inputs():
    source = """shader Shared {
        uint index() { return id.x; }
        compute { uint3 id @input @gl_GlobalInvocationID; void main(){ uint i = index(); } }
        compute { uint3 id @input @gl_LocalInvocationID; void main(){ uint i = index(); } }
    }"""
    with pytest.raises(ComputeInputParameterError, match="shared helper index"):
        bind_compute_input_aliases(Parser(Lexer(source).tokens).parse(), "metal")


def test_a_local_cannot_capture_the_alias_when_it_becomes_a_builtin(tmp_path):
    source = IDS.replace(
        "return gid[0]", "uint3 gl_GlobalInvocationID = uint3(9u); return gid[0]"
    )
    with pytest.raises(ComputeInputParameterError, match="gl_GlobalInvocationID"):
        translate(tmp_path, source, "directx", ".cgl")
