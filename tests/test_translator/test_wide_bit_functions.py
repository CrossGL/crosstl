"""Bit counts, first and last set bits and bit reversal of 64-bit integers, on targets that have 32-bit forms only."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

VALUES = (0, 1, 1 << 40, 0x9ABC000100F01230, (1 << 64) - 1, 1 << 63, 0x7FFFFFFF00000000)
SOURCE = """shader Bits {
    RWStructuredBuffer<uint64_t> values @binding(0);
    RWStructuredBuffer<int> counts @binding(1);
    RWStructuredBuffer<uint64_t> reversed @binding(2);
    compute {
        layout(local_size_x = 1) in;
        void main() {
            uint i = gl_WorkGroupID.x;
            uint64_t x = values[i];
            counts[i * 6u] = int(bitCount(x));
            counts[i * 6u + 1u] = int(findLSB(x));
            counts[i * 6u + 2u] = int(findMSB(x));
            counts[i * 6u + 3u] = int(findMSB(int64_t(x)));
            u64vec2 pair = u64vec2(x, x >> 1u);
            ivec2 last = ivec2(findLSB(pair));
            counts[i * 6u + 4u] = last.x;
            counts[i * 6u + 5u] = last.y;
            reversed[i] = bitfieldReverse(x);
        }
    }
}
"""


def _lowest(x):
    return (x & -x).bit_length() - 1


@pytest.mark.parametrize("target", ("vulkan", "opengl"))
def test_values_of_64_bit_functions(tmp_path, target):
    count = len(VALUES)
    buffers = [("Q", list(VALUES)), ("i", [0] * (6 * count)), ("Q", [0] * count)]
    _, counts, reversed_ = kernel_values(
        tmp_path, SOURCE, target, buffers, count, ".cgl"
    )
    for place, x in enumerate(VALUES):
        signed = (1 << 64) - 1 - x if x >> 63 else x
        assert counts[place * 6 : place * 6 + 6] == [
            x.bit_count(),
            _lowest(x),
            x.bit_length() - 1,
            signed.bit_length() - 1,
            _lowest(x),
            _lowest(x >> 1),
        ]
        assert reversed_[place] == int(f"{x:064b}"[::-1], 2)


@pytest.mark.parametrize("target", ("metal", "rust", "mojo", "opencl"))
def test_targets_without_64_bit_forms_get_a_definition(tmp_path, target):
    path = tmp_path / "bits.cgl"
    path.write_text(SOURCE)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "cgl_rule_builtin_findMSB_64_u64(" in code
    assert "cgl_rule_builtin_bitfieldReverse_64_u64(" in code
