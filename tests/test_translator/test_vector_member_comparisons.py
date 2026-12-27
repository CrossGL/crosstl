"""Vector members on both sides of ``<`` and ``>`` compare; they open no template arguments."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values


@pytest.mark.parametrize(
    "suffix, qualifier",
    [(".cu", "__global__ void k(int* o)"), (".hip", "__global__ void k(int* o)")],
)
def test_members_compare(tmp_path, suffix, qualifier):
    source = (
        f"{qualifier} {{ int4 q = make_int4(o[1], o[2], o[3], o[4]);"
        " o[0] = ((q).w < (q).z ? (q.x ^ q.y) : q.x) > (q.y * 2) ? 5 : 6; }"
    )
    values = kernel_values(
        tmp_path,
        source,
        "vulkan",
        [("i", [0, 9, 2, 4, 3])],
        1,
        suffix=suffix,
        source_options={"threadgroup_size": [1, 1, 1]},
    )
    assert values[0][0] == 5


def test_rust_shifts_a_vector_by_a_literal_of_its_lanes(tmp_path):
    """rust-gpu builds an invalid vector from the shift of a ``UVec4`` by an ``i32``."""
    path = tmp_path / "k.cu"
    path.write_text(
        "__device__ uint4 operator>>(uint4 a, unsigned s)"
        " { return make_uint4(a.x >> s, a.y >> s, a.z >> s, a.w >> s); }"
        "__global__ void k(unsigned* o) { uint4 r = make_uint4(o[1], 2, 3, 4);"
        " uint4 z = r >> 1u; o[0] = z.x + z.w; }"
    )
    assert "(r >> 1u32)" in crosstl.translate(str(path), backend="rust")
