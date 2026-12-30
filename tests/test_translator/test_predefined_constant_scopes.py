"""A local use of the name of a predefined value hides it only within its scope."""

import math
import struct

import pytest

from tests.kernel_value_helpers import kernel_values


def test_parameters_locals_and_fields_hide_only_the_uses_they_bind(tmp_path):
    source = """shader Sample {
        struct Limits { float FLT_MAX; };
        float user(float INFINITY) { return INFINITY; }
        float local(float v) { float NAN = v; return NAN; }
        float limit() { return INFINITY; }
        compute {
            layout(local_size_x = 1) in;
            RWStructuredBuffer<float> values @binding(0);
            void main() {
                values[0] = user(values[10]);
                values[1] = INFINITY;
                values[2] = local(values[11]);
                values[3] = NAN;
                Limits sample;
                sample.FLT_MAX = values[12];
                values[4] = sample.FLT_MAX;
                values[5] = FLT_MAX;
                values[6] = M_PI_F;
                float M_PI_F = values[13];
                values[7] = M_PI_F;
                float INFINITY = values[14];
                values[8] = limit();
                values[9] = INFINITY;
            }
        }
    }"""
    initial = [0] * 10 + [17, 23, 31, 37, 41, 43]
    (out,) = kernel_values(tmp_path, source, "wgsl", [("f", initial)], 1, suffix=".cgl")
    (pi,) = struct.unpack("f", struct.pack("f", math.pi))
    assert list(out[:3]) == [17, math.inf, 23]
    assert math.isnan(out[3])
    assert list(out[4:10]) == [
        31,
        float.fromhex("0x1.fffffep+127"),
        pi,
        37,
        math.inf,
        41,
    ]
    assert list(out[10:]) == initial[10:]


@pytest.mark.parametrize("target", ["wgsl", "vulkan", "directx", "opengl", "slang"])
def test_a_local_integer_limit_leaves_other_blocks_and_module_initializers_alone(
    tmp_path, target
):
    source = """shader Sample {
        const int bits = CHAR_BIT;
        const int UCHAR_MAX = 19;
        compute {
            layout(local_size_x = 1) in;
            RWStructuredBuffer<int> values @binding(0);
            void main() {
                values[0] = CHAR_BIT;
                if (values[5] > 0) {
                    int CHAR_BIT = values[5];
                    values[1] = CHAR_BIT;
                }
                values[2] = CHAR_BIT;
                values[3] = bits;
                values[4] = UCHAR_MAX;
            }
        }
    }"""
    (out,) = kernel_values(
        tmp_path, source, target, [("i", [0] * 5 + [23, 31])], 1, suffix=".cgl"
    )
    assert list(out) == [8, 23, 8, 8, 19, 23, 31]
