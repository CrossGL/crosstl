"""Overlapping CUDA union views share bytes in an OpenCL C buffer."""

import pytest

import crosstl
from crosstl.translator.codegen.opencl_codegen import OpenCLCodeGen
from crosstl.translator.codegen.opencl_refusals import OpenCLLoweringRefused
from tests.test_translator.test_cuda_native_unions import (
    BITS,
    CONSTRUCTORS,
    NESTED,
    PUN,
    _program,
)

SOURCE = """
struct Block {
    union { unsigned raw; unsigned short halves[2]; unsigned char bytes[4]; };
    unsigned tail;
};
extern "C" __global__ void layer(Block *p) {
    p[1].halves[0] = 0x3377u;
    p[1].bytes[3] = 0x55u;
    p[1].tail = p[1].raw;
}
"""


def _translate(tmp_path, source, suffix="cu", target="opencl"):
    path = tmp_path / f"layer.{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_overlapping_fields_keep_their_union_through_crossgl(tmp_path, suffix):
    hub = _translate(tmp_path, SOURCE, suffix, "cgl")
    assert "@union_layout(4, 4, little_endian," in hub
    for kernel in (
        _translate(tmp_path, SOURCE, suffix),
        _translate(tmp_path, hub, "cgl"),
    ):
        assert "typedef union Block_cgl_union0_type {" in kernel
        assert "typedef struct Block {" in kernel
        assert "__ENDIAN_LITTLE__" in kernel


def test_mutate_second_union_through_two_views_on_opencl(tmp_path):
    cl = pytest.importorskip("pyopencl")
    import numpy as np

    from tools.coverage.opencl_compute import _cpu_queue

    try:
        queue = _cpu_queue(cl)
    except cl.Error as error:
        if error.code != cl.status_code.PLATFORM_NOT_FOUND_KHR:
            raise
        pytest.skip("no OpenCL platform available")
    if queue is None:
        pytest.skip("requires a PoCL CPU device")
    kernel = _translate(tmp_path, SOURCE)
    program = cl.Program(queue.context, kernel).build(options=["-cl-std=CL3.0"])
    # Leave room for the incorrect sequential layout as well. Every word
    # outside the second block must retain its initial value.
    words = np.array([1, 2, 0xAABBCCDD, 4, 5, 6, 7, 8, 9, 10], dtype=np.uint32)
    flags = cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR
    buffer = cl.Buffer(queue.context, flags, hostbuf=words)
    program.layer(queue, (1,), (1,), buffer)
    cl.enqueue_copy(queue, words, buffer).wait()
    assert words.tolist() == [1, 2, 0x55BB3377, 0x55BB3377, 5, 6, 7, 8, 9, 10]


def _emit(structures, body=PUN):
    return OpenCLCodeGen().generate(
        crosstl.translator.parse(_program(structures, body))
    )


def test_nested_union_extents_and_alignment():
    code = _emit(NESTED, "Outer o; o.inner.pair.a = inp[i]; out_[i] = o.all.x;")
    assert "typedef struct Pair {" in code
    assert "typedef union Inner {" in code
    assert "typedef union Outer {" in code
    aligned = BITS.format(abi="cuda").replace("(4, 4,", "(16, 16,")
    assert "union __attribute__((aligned(16))) Bits {" in _emit(aligned)


def test_only_the_selected_member_is_initialized():
    code = _emit(BITS.format(abi="cuda"), CONSTRUCTORS + "Bits named = Bits{u: 8u};")
    assert "Bits zero = ((Bits){0});" in code
    assert "Bits one = ((Bits){inp[i]});" in code
    assert "Bits copy = one;" in code
    assert "Bits named = ((Bits){.u = 8u});" in code


@pytest.mark.parametrize("expression", ["Bits(1.0, 2u)", "Bits{f: 1.0, u: 2u}"])
def test_multiple_union_initializers_are_refused(expression):
    with pytest.raises(OpenCLLoweringRefused, match="only one member"):
        _emit(BITS.format(abi="cuda"), f"Bits b = {expression}; out_[i] = b.u;")


@pytest.mark.parametrize(
    ("before", "after", "message"),
    [
        ("little_endian", "big_endian", "little-endian"),
        ("(0, 4, 4)", "(1, 4, 4)", "Bits.f"),
        ("(0, 4, 4)", "(0, 2, 4)", "Bits.f"),
        ("(0, 4, 4)", "(0, 4, 2)", "Bits.f"),
        ("@union_member_layout(0, 4, 4)", "", "Bits.f"),
        ("(4, 4,", "(8, 4,", "size and alignment"),
        ("(4, 4,", "(4, 2,", "size and alignment"),
        ("(4, 4,", "(4, 3,", "invalid size or alignment"),
    ],
)
def test_unrepresentable_union_layout_is_refused(before, after, message):
    with pytest.raises(OpenCLLoweringRefused, match=message):
        _emit(BITS.format(abi="cuda").replace(before, after, 1))


def test_an_ordinary_structure_needs_no_endian_guard():
    kernel = _emit(
        "struct Pair { float x; uint y; }", "Pair p; p.y = i; out_[i] = p.y;"
    )
    assert "__ENDIAN_LITTLE__" not in kernel
    assert "typedef struct Pair {" in kernel


def test_the_copy_argument_can_be_a_member_or_array_element():
    declarations = BITS.format(abi="cuda") + "struct Box { Bits bits; }"
    code = _emit(
        declarations,
        """
        Box box;
        box.bits.u = 23u;
        Bits arr[2];
        arr[1] = Bits(box.bits);
        Bits copy = Bits(arr[1]);
        out_[i] = copy.u;
    """,
    )
    assert "arr[1] = box.bits;" in code
    assert "Bits copy = arr[1];" in code


def test_an_array_first_member_keeps_its_element_initializer():
    declarations = """
        @union_layout(8, 4, little_endian, cuda)
        struct Words {
            @union_member_layout(0, 8, 4) uint a[2];
            @union_member_layout(0, 4, 4) uint first;
        }
    """
    code = _emit(declarations, "Words pair = Words({5u, 8u}); out_[i] = pair.first;")
    assert "Words pair = ((Words){{5u, 8u}});" in code
