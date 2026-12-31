"""A lambda can move a captured pointer to constant data."""

import pytest

import crosstl
from tests.test_translator.test_cuda_hip_matrix_helpers import run_on_host


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("parameter", ["const short*&", "short const * &", "short*&"])
@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_reference_can_advance_a_capture(tmp_path, suffix, target, parameter):
    pointer = "const short*" if "const" in parameter else "short*"
    source = f"""
    __device__ void advance({parameter} ptr) {{ ++ptr; }}
    __device__ int read_second({pointer} p) {{
        auto move = [&]() {{ advance(p); }};
        int first = p[0];
        move();
        return 10 * first + p[0];
    }}
    extern "C" __global__ void select_second(float* outp) {{
        short a[3] = {{1, 2, 3}};
        outp[0] = read_second(a);
    }}
    """
    path = tmp_path / f"pointer{suffix}"
    path.write_text(source)
    code = crosstl.translate(path, backend=target, format_output=False)
    code += "\nfloat* outputData;\nvoid compute_main() { select_second(outputData); }\n"
    assert run_on_host(tmp_path, code, {"outputData": [-1]})["outputData"] == [12]


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_reference_to_a_constant_pointer_keeps_the_capture_read_only(tmp_path, suffix):
    path = tmp_path / f"read{suffix}"
    path.write_text("""
        __device__ int read(short* const& p) { return p[0]; }
        __device__ int first(short* p) {
            auto get = [&]() { return read(p); };
            return get();
        }
        extern "C" __global__ void sample_value(float* outp) {
            short a[3] = {1, 2, 3};
            outp[0] = first(a);
        }
    """)
    code = crosstl.translate(path, backend="cuda", format_output=False)
    assert "first_get(short* p)" in code
    code += "\nfloat* outputData;\nvoid compute_main() { sample_value(outputData); }\n"
    assert run_on_host(tmp_path, code, {"outputData": [-1]})["outputData"] == [1]
