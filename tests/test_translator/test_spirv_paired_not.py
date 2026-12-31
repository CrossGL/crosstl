"""Paired negations reuse Boolean values and still evaluate their operand."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import run_code

NULLABLE = """
extern "C" __global__ void truth(const float *src, unsigned *out, const unsigned *ids) {
    unsigned i = threadIdx.x;
    out[i] = !!src[i] ? 1u : 0u;
    if (!ids) {
        out[i + 8] = !!i;
        return;
    }
    out[i + 8] = !!ids[i];
}
"""

EFFECTS = """
shader P {
    RWStructuredBuffer<int> outp;
    compute {
        layout(local_size_x = 8) in;
        void main() {
            int id = int(gl_LocalInvocationID.x);
            int i = 1;
            bool b = !!(i++ > 0);
            outp[id] = b ? i : -1;
            outp[8 + id] = !!id ? 1 : 0;
            outp[16 + id] = !!!(id > 2) ? 2 : 0;
            bvec2 q = !!bvec2(id > 2, id > 5);
            outp[24 + id] = (q.x ? 1 : 0) + (q.y ? 2 : 0);
        }
    }
}
"""


def _assembly(tmp_path, suffix):
    file = tmp_path / ("truth" + suffix)
    kernel = suffix != ".cgl"
    file.write_text(NULLABLE if kernel else EFFECTS)
    options = {"threadgroup_size": [8, 1, 1]} if kernel else {}
    return crosstl.translate(
        str(file), backend="vulkan", format_output=False, source_options=options
    )


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_null_branch_uses_the_specialization_constant(tmp_path, suffix):
    code = _assembly(tmp_path, suffix)
    flag = re.search(r'OpName (%\d+) "truth_ids_is_null"', code)
    assert flag
    assert f"OpBranchConditional {flag[1]} " in code
    assert "OpLogicalNot " not in code
    assert "OpFUnordNotEqual " in code
    assert "OpINotEqual " in code


def test_three_negations_leave_one_and_pairs_leave_none(tmp_path):
    code = _assembly(tmp_path, ".cgl")
    assert code.count("OpLogicalNot ") == 1
    assert "OpINotEqual " in code


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_float_and_integer_truth_values(tmp_path, suffix):
    code = _assembly(tmp_path, suffix)
    # Preserve both zero signs and the input bits of NaNs and infinities.
    bits = [
        0,
        0x80000000,
        0x3F800000,
        0xBF800000,
        0x7F800000,
        0xFF800000,
        0x7FC00042,
        0xFFC00021,
    ]
    ids = [1, 0, 3, 0x80000000, 0, 4, 0xFFFFFFFF, 0]
    guard = 0xABCDEF01
    buffers = [("I", bits), ("I", [guard] * 19), ("I", ids)]
    source, out, indices = run_code(tmp_path, None, code, buffers, 1)
    assert source == bits and indices == ids
    assert out[:8] == [0, 0, 1, 1, 1, 1, 1, 1]
    assert out[8:16] == [int(i != 0) for i in ids]
    assert out[16:] == [guard] * 3


def test_the_increment_runs_once_and_vector_lanes_keep_their_values(tmp_path):
    code = _assembly(tmp_path, ".cgl")
    (out,) = run_code(tmp_path, None, code, [("i", [-7] * 33)], 1)
    assert out[:8] == [2] * 8
    assert out[8:16] == [0] + [1] * 7
    assert out[16:24] == [2] * 3 + [0] * 5
    assert out[24:32] == [0] * 3 + [1] * 3 + [3] * 2
    assert out[32] == -7
