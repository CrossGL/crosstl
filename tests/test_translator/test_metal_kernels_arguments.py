"""Metal output of kernels in one file whose arguments share a name but not a type."""

import pytest

import crosstl

VIEWS = """
struct Pair { int a; int b; };
__device__ int sum(const Pair* p, int i) { return p[i].a + p[i].b; }
__device__ void put(Pair* p, int i, int v) { p[i].a = v; p[i].b = -v; }
extern "C" __global__ void read_pairs(const void* y, int* out) {
    int i = threadIdx.x;
    out[i] = sum((const Pair*)y, i);
}
extern "C" __global__ void write_pairs(void* y, const int* in) {
    int i = threadIdx.x;
    put((Pair*)y, i, in[i]);
}
"""

BUFFER_AND_NUMBER = """
__device__ int first(const int* p) { return p[0] + p[1]; }
extern "C" __global__ void from_buffer(const int* table, int* out) {
    const int* p = table + threadIdx.x;
    out[threadIdx.x] = first(p);
}
extern "C" __global__ void from_number(int table, int* out) {
    int two[2] = {table, 1};
    out[threadIdx.x] = first(two);
}
"""


def _metal(tmp_path, source, **options):
    from tools.coverage import validators

    path = tmp_path / "kernels.cu"
    path.write_text(source)
    code = crosstl.translate(str(path), backend="metal", format_output=False, **options)
    if validators.available("metal"):
        result = validators.validate("metal", code, "compute")
        assert result.accepted, result.log
    return code


def _kernel(code, name):
    """The text of kernel ``name`` without its other kernels."""
    return code.split(f"kernel_{name}(")[1].split("\nkernel ")[0]


@pytest.mark.parametrize("reversed_order", [False, True])
def test_a_view_is_const_where_its_own_kernels_argument_is(tmp_path, reversed_order):
    source = VIEWS
    if reversed_order:
        start, reads, writes = source.partition('extern "C" __global__ void read')
        reads, mark, writes = (reads + writes).partition(
            'extern "C" __global__ void write'
        )
        source = start + mark + writes + reads
    code = _metal(tmp_path, source)
    reads = _kernel(code, "read_pairs")
    writes = _kernel(code, "write_pairs")
    assert "const device void* y" in reads
    assert "reinterpret_cast<const device Pair*>(y" in reads
    assert "const device void* y" not in writes
    assert "reinterpret_cast<device Pair*>(y" in writes


def test_a_number_has_the_name_of_another_kernels_buffer(tmp_path):
    code = _metal(tmp_path, BUFFER_AND_NUMBER)
    buffer = _kernel(code, "from_buffer")
    assert "const device int* p = table + " in buffer
    number = _kernel(code, "from_number")
    assert "int two[2] = {from_number_Args.from_number_table, 1}" in number
    assert "first_const_device(p)" in buffer
    assert "first_thread(two)" in number


@pytest.mark.parametrize("name", ["from_buffer", "from_number"])
def test_each_kernel_alone_keeps_its_names(tmp_path, name):
    code = _metal(tmp_path, BUFFER_AND_NUMBER, entry_point=name)
    assert f"kernel_{name}(" in code
    assert "from_number_table" not in code
