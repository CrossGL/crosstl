"""A call to an undeclared ``__name`` that a target has no lowering for is refused, not copied into the output."""

import pytest

import crosstl
from crosstl.translator.semantics.declared_functions import UndeclaredFunctionError

TARGETS = ("metal", "directx", "slang", "wgsl", "mojo")

CROSSGL = """
shader Probe {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* source;
        buffer float* result;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            result[i] = __made_up_fn(source[i], 0.1);
        }
    }
}
"""
DECLARED = """
shader Probe {
    float __twice(float x) { return x * 2.0; }
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* source;
        buffer float* result;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            result[i] = __twice(source[i]);
        }
    }
}
"""
CUDA = """
extern "C" __global__ void probe(const unsigned int* source, unsigned int* result) {
    unsigned int i = threadIdx.x;
    result[i] = %s;
}
"""


def translate(tmp_path, name, text, backend):
    source = tmp_path / name
    source.write_text(text)
    return crosstl.translate(str(source), backend=backend, format_output=False)


@pytest.mark.parametrize("backend", TARGETS)
def test_unknown_reserved_calls_are_refused(tmp_path, backend):
    with pytest.raises(UndeclaredFunctionError, match="__made_up_fn") as error:
        translate(tmp_path, "probe.cgl", CROSSGL, backend)
    assert error.value.function_name == "__made_up_fn"


@pytest.mark.parametrize("backend", TARGETS)
def test_cuda_intrinsics_without_a_lowering_are_refused(tmp_path, backend):
    with pytest.raises(UndeclaredFunctionError, match="__umulhi"):
        translate(tmp_path, "probe.cu", CUDA % "__umulhi(source[i], 7u)", backend)


@pytest.mark.parametrize(
    "backend, spelling",
    [
        ("metal", "reverse_bits(source[i])"),
        ("directx", "reversebits(source[i])"),
        ("slang", "reversebits(source[i])"),
        ("wgsl", "reverseBits(source[i])"),
        ("mojo", "bit_reverse("),
    ],
)
def test_lowered_intrinsics_still_translate(tmp_path, backend, spelling):
    code = translate(tmp_path, "probe.cu", CUDA % "__brev(source[i])", backend)
    assert spelling in code


@pytest.mark.parametrize("backend", ["metal", "directx", "slang", "wgsl"])
def test_declared_reserved_functions_still_translate(tmp_path, backend):
    assert "twice" in translate(tmp_path, "probe.cgl", DECLARED, backend)
