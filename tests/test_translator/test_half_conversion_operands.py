"""Converting or rearranging the lanes of a pair evaluates its argument once."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

_KERNEL = """
extern "C" __global__ void probe(unsigned int *count, float *outp) {
    __half2 a = __float2half2_rn(float(atomicAdd(&count[0], 1u)));
    __half2 b = __half2half2(__float2half_rn(float(atomicAdd(&count[1], 1u))));
    __half2 c = __low2half2(__floats2half2_rn(float(atomicAdd(&count[2], 1u)), 77.0f));
    __half2 d = __high2half2(__floats2half2_rn(77.0f, float(atomicAdd(&count[3], 1u))));
    __half2 e = __lowhigh2highlow(__floats2half2_rn(float(atomicAdd(&count[4], 1u)), 77.0f));
    float2 f = __half22float2(__floats2half2_rn(float(atomicAdd(&count[5], 1u)), 77.0f));
    __half2 g = __float22half2_rn(make_float2(float(atomicAdd(&count[6], 1u)), 77.0f));
    __half2 h = __low2half2(__floats2half2_rn(88.0f, float(atomicAdd(&count[7], 1u))));
    outp[0] = __low2float(a); outp[1] = __high2float(a);
    outp[2] = __low2float(b); outp[3] = __high2float(b);
    outp[4] = __low2float(c); outp[5] = __high2float(c);
    outp[6] = __low2float(d); outp[7] = __high2float(d);
    outp[8] = __low2float(e); outp[9] = __high2float(e);
    outp[10] = f.x; outp[11] = f.y;
    outp[12] = __low2float(g); outp[13] = __high2float(g);
    outp[14] = __low2float(h); outp[15] = __high2float(h);
}
"""

_HEADERS = {
    ".cu": "#include <cuda_fp16.h>",
    ".hip": "#include <hip/hip_runtime.h>\n#include <hip/hip_fp16.h>",
}


@pytest.mark.parametrize("suffix", _HEADERS)
def test_each_pair_conversion_keeps_one_atomic_call(tmp_path, suffix):
    path = tmp_path / ("probe" + suffix)
    path.write_text(_HEADERS[suffix] + _KERNEL)
    hub = crosstl.translate(
        str(path),
        backend="cgl",
        format_output=False,
        source_options={"threadgroup_size": 1},
    )
    for i in range(8):
        assert hub.count(f"atomicAdd(count[{i}], 1u)") == 1


@pytest.mark.parametrize("suffix", _HEADERS)
def test_pair_conversion_keeps_the_programs_helper_and_buffer_names(tmp_path, suffix):
    path = tmp_path / ("probe" + suffix)
    path.write_text(_HEADERS[suffix] + """
__device__ float cgl_float2half2_rn_(unsigned int v) { return float(v) + 0.5f; }
extern "C" __global__ void probe(float *cgl_pair_operand_) {
    unsigned int i = 3u;
    __half2 a = ::__float2half2_rn(cgl_float2half2_rn_(i++));
    cgl_pair_operand_[0] = __low2float(a);
    cgl_pair_operand_[1] = float(i);
}
""")
    hub = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert "f32 cgl_float2half2_rn_(" in hub
    assert "vec2<f16> cgl_float2half2_rn_(" not in hub
    assert "f32 cgl_pair_operand_)" not in hub
    assert hub.count("i++") == 1


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("suffix", _HEADERS)
def test_each_pair_uses_the_original_counter_once(tmp_path, target, suffix):
    initial = [11, 18, 25, 32, 39, 46, 53, 60]
    # The last conversion discards the high lane, but still has to increment
    # its counter. The guard after each buffer must stay untouched.
    expected = [11, 11, 18, 18, 25, 25, 32, 32, 77, 39, 46, 77, 53, 77, 88, 88]
    counters, pairs = kernel_values(
        tmp_path,
        _HEADERS[suffix] + _KERNEL,
        target,
        [("I", initial + [0xBADCAFE]), ("f", [-33.25] * (len(expected) + 1))],
        1,
        suffix=suffix,
        source_options={"threadgroup_size": 1},
    )
    assert counters == [x + 1 for x in initial] + [0xBADCAFE]
    assert pairs == expected + [-33.25]
