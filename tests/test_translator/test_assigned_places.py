"""Uses of what an assignment changed: ``(x += 2) *= 3``, ``grow(x = 4)`` and ``thread float& r = (x = 9);``.

An assignment and a prefix increment give the object itself in CrossGL and C++. Targets give its value or nothing, so
the change becomes a statement of its own, or the left side of a comma, before the use of the object.
"""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

METAL = "#include <metal_stdlib>\nusing namespace metal;\n"
KERNEL = (
    "kernel void main0(device const float* in [[buffer(0)]], device float* out [[buffer(1)]],"
    " uint i [[thread_position_in_grid]])"
)
# Each program and what it leaves in the second buffer, where element ``k`` of the first is ``k + 5``.
CASES = {
    "crossgl": (
        """
shader main {
    float bump(inout float v) { v += 1.0; return v; }
    struct S { float a; float b; }
    compute {
        @ stage_entry
        void main0(StructuredBuffer<float> in_ @buffer(0), RWStructuredBuffer<float> out_ @buffer(1), uint i @gl_GlobalInvocationID) {
            float x = in_[0];
            (x += 2.0f) *= 3.0f;
            out_[2] = x;
            bump(x = 4.0f);
            out_[3] = x;
            ++(x += 1.0f);
            out_[4] = x;
            vec3 q = vec3(1.0);
            (q += 1.0f).x = 7.0f;
            (out_[1] = 3.0f) *= 2.0f;
            thread float& r = (x = 9.0f);
            r += 1.0;
            out_[5] = x;
            bump(++x);
            float y = 1.0 + bump(x += 1.0);
            out_[0] = y + q.x;
            float v[3];
            int k = 0;
            (v[k++] = 2.0) *= 3.0;
            out_[6] = v[0] + k;
            y = bump(x -= 5.0);
            out_[7] = y;
            for (int j = 0; j < 2; (j += 1) *= 1) { ((y += 1.0) *= 2.0) -= 3.0; }
            out_[8] = y;
        }
    }
}
""",
        [22, 6, 21, 5, 7, 10, 7, 10, 37],
    ),
    "increments in subscripts": (
        """
shader main {
    compute {
        @ stage_entry
        void main0(StructuredBuffer<float> in_ @buffer(0), RWStructuredBuffer<float> out_ @buffer(1), uint i @gl_GlobalInvocationID) {
            int k = int(in_[0]) - 3;
            float a[6];
            for (int j = 0; j < 6; j++) { a[j] = float(j); }
            out_[0] = a[1 + (k++ - 1)];
            out_[1] = a[2 * k++ - 3];
            out_[2] = a[7 - --k];
            int m = 1 + k--;
            out_[3] = float(m);
            out_[4] = float(k);
        }
    }
}
""",
        [2, 3, 4, 4, 2],
    ),
    "metal": (
        METAL + """
void bump(thread float &v) { v += 1.0f; }
KERNEL {
  float x = in[0];
  (x += 2.0f) *= 3.0f;
  out[0] = x;
  int k = 0;
  float v[3] = {1.0f, 2.0f, 3.0f};
  (v[k++] += 1.0f) *= 2.0f;
  out[1] = v[0] + 10 * v[1] + 100 * k;
  bump(x = 4.0f);
  out[2] = x;
  ++(x += 1.0f);
  out[3] = x;
  (x = 2.0f) += 3.0f;
  out[4] = x;
  out[5] = 0.0f;
  (out[6] = 3.0f) *= 2.0f;
  thread float &r = (x = 9.0f);
  r += 1.0f;
  out[7] = x;
}
""",
        [21, 124, 5, 7, 5, 0, 6, 10],
    ),
    "a member": (
        METAL + """
void bump(thread float &v) { v += 1.0f; }
KERNEL {
  out[1] = 0.0f;
  float3 q = float3(in[0]);
  (q += 1.0f).x = 7.0f;
  out[0] = q.x + q.y;
}
""",
        [13, 0],
    ),
    "elements of a buffer": (
        METAL + """
void bump(thread float &v) { v += 1.0f; }
KERNEL {
  out[1] = 0.0f;
  float x = out[0] = in[0];
  float y;
  y = out[1] = x + 1.0f;
  out[0] += y;
}
""",
        [11, 6],
    ),
    "an address": (
        METAL + """
void bump(thread float &v) { v += 1.0f; }
KERNEL {
  out[1] = 0.0f;
  float x = in[0];
  thread float *p = &(x = 3.0f);
  *p += 1.0f;
  out[0] = x;
}
""",
        [4, 0],
    ),
    "increments": (
        METAL + """
void bump(thread float &v) { v += 1.0f; }
KERNEL {
  out[1] = 0.0f;
  float x = in[0];
  bump(++x);
  out[0] = x;
  bump(x += 2.0f);
  out[1] = x;
}
""",
        [7, 10],
    ),
}


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("case", CASES)
def test_values(tmp_path, target, case):
    source, expected = CASES[case]
    suffix = ".metal" if source.startswith(METAL) else ".cgl"
    buffers = [("f", [k + 5 for k in range(16)]), ("f", [0] * len(expected))]
    values = kernel_values(
        tmp_path, source.replace("KERNEL", KERNEL), target, buffers, 1, suffix=suffix
    )
    assert values[1] == expected
