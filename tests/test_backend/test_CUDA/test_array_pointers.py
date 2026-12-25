"""Parameters that point to arrays, ``float (*rows)[3]``, in CUDA, HIP and OpenCL C sources."""

import pytest

import crosstl
from crosstl.backend.CUDA.array_pointers import ArrayPointerUnsupportedError
from tests.kernel_value_helpers import kernel_values

BODY = """float read(float (*rows)[3], int i) {
    return rows[i][1] + (*rows)[2] * 10.0f + (*(rows + 1))[0] * 100.0f;
}
void write(float (*rows)[3], int i) { rows[i][2] = 7.0f; (*rows)[0] = 9.0f; }
float pass(float (*rows)[3]) { write(rows, 1); return read(rows, 1); }
"""
KERNEL = """void k(GLOBAL float* o) {
    float m[2][3] = {{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}};
    o[0] = pass(m);
    o[1] = m[1][2];
    o[2] = m[0][0];
}
"""
SOURCES = {
    "cu": (
        BODY.replace("float read", "__device__ float read")
        .replace("void write", "__device__ void write")
        .replace("float pass", "__device__ float pass")
        + 'extern "C" __global__ '
        + KERNEL.replace("GLOBAL ", "")
    ),
    "cl": BODY + "__kernel " + KERNEL.replace("GLOBAL", "__global"),
}
SOURCES["hip"] = SOURCES["cu"]


def _translate(tmp_path, source, target, suffix):
    path = tmp_path / f"kernel.{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("suffix", SOURCES)
@pytest.mark.parametrize(
    "target", ["cuda", "hip", "opencl", "metal", "slang", "rust", "mojo", "wgsl"]
)
def test_the_parameter_is_an_array_of_rows(tmp_path, target, suffix):
    code = _translate(tmp_path, SOURCES[suffix], target, suffix)
    assert (target == "wgsl" or "ptr<" not in code) and "* rows[" not in code


@pytest.mark.parametrize("suffix", SOURCES)
@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl"])
def test_reads_and_writes_reach_the_rows(tmp_path, target, suffix):
    written = kernel_values(
        tmp_path, SOURCES[suffix], target, [("f", [0.0] * 3)], 1, suffix=f".{suffix}"
    )
    assert list(written[0]) == [435.0, 7.0, 9.0]


@pytest.mark.parametrize("suffix", SOURCES)
@pytest.mark.parametrize(
    "use", ["rows++;", "rows += 1;", "float (*kept)[3] = rows; (*kept)[0] = 1.0f;"]
)
def test_a_pointer_that_moves_or_is_kept_is_refused(tmp_path, use, suffix):
    source = SOURCES[suffix].replace("rows[i][2] = 7.0f;", use)
    with pytest.raises((ArrayPointerUnsupportedError, SyntaxError)):
        _translate(tmp_path, source, "opengl", suffix)
