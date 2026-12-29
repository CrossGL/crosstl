"""A fixed threadgroup array parameter borrows its caller's physical storage."""

import shutil
import subprocess

import pytest

import crosstl

SOURCE = """
#include <metal_stdlib>
using namespace metal;

template <typename T, int N>
struct Share {
    threadgroup T *shared;
    Share(threadgroup T data[N]) { this->shared = data; }
    T read(uint tid) { return shared[tid]; }
};
kernel void rotate(device ELEMENT *values [[buffer(0)]],
                   uint tid [[thread_index_in_threadgroup]]) {
    threadgroup ELEMENT tmp[8];
    tmp[tid] = values[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Share<ELEMENT, 8> tile(tmp);
    values[tid] = tile.read((tid + 1) % 8);
}
"""


def _emit(tmp_path, element):
    source = tmp_path / "rotate.metal"
    source.write_text(SOURCE.replace("ELEMENT", element), encoding="utf-8")
    return crosstl.translate(str(source), "metal", format_output=False)


@pytest.mark.parametrize(
    "element,native",
    [
        ("char", "char"),
        ("uint8_t", "uchar"),
        ("int16_t", "short"),
        ("ushort", "ushort"),
        ("uchar2", "uchar2"),
        ("short4", "short4"),
        ("uint", "uint"),
        ("float", "float"),
    ],
)
def test_threadgroup_array_matches_the_field_and_the_call(tmp_path, element, native):
    code = _emit(tmp_path, element)
    assert f"threadgroup {native} tmp[8];" in code
    assert f"threadgroup {native} data[8]" in code
    assert f"threadgroup {native}* shared;" in code
    assert "crosstl_ctor_value.shared = data;" in code
    assert "threadgroup_barrier(mem_flags::mem_threadgroup);" in code


@pytest.mark.parametrize("element", ["uchar", "ushort2"])
def test_threadgroup_array_constructor_compiles_on_metal(tmp_path, element):
    if not shutil.which("xcrun"):
        pytest.skip("xcrun is not installed")
    if subprocess.run(
        ["xcrun", "-sdk", "macosx", "--find", "metal"], capture_output=True
    ).returncode:
        pytest.skip("the Metal compiler is not installed")
    source = tmp_path / "generated.metal"
    source.write_text(_emit(tmp_path, element), encoding="utf-8")
    subprocess.run(
        [
            "xcrun",
            "-sdk",
            "macosx",
            "metal",
            "-c",
            str(source),
            "-o",
            str(tmp_path / "rotate.air"),
        ],
        check=True,
        timeout=120,
    )
