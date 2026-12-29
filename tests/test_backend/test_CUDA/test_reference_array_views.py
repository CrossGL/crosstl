"""A pointer to an array member of a C++ reference still reaches the caller."""

import pytest

import crosstl
from crosstl.backend.CUDA.CudaCrossGLCodeGen import CudaToCrossGLConverter
from crosstl.backend.CUDA.CudaLexer import CudaLexer
from crosstl.backend.CUDA.CudaParser import CudaParser
from crosstl.backend.CUDA.deduced_types import DeducedTypes
from crosstl.backend.CUDA.reference_parameters import ReferenceParameterError
from crosstl.backend.CUDA.template_instances import TypeReader
from tests.kernel_value_helpers import kernel_values

RECORDS = """
struct Tile { int x[4]; };
struct Block { Tile tile; };
"""

EXPLICIT = """
__device__ void first(Tile &t) {
    int *p = (int *)t.x;
    p[0] += 99;
}
__device__ void second(Tile &t) {
    int *p = t.x;
    int *q = p;
    *(q + 1) = 55;
}
__device__ void third(int (&v)[4]) {
    int *p = v + 2;
    p[0] = 77;
}
__device__ void set_last(int *p) { p[3] = 17; }
__device__ void fourth(Block &s) { set_last(s.tile.x); }
"""

INFERRED = """
__device__ void first(Tile &t) { auto saved = t.x; saved[0] += 99; }
__device__ void second(Tile &t) { const auto saved = t.x; saved[1] = 55; }
__device__ void third(int (&v)[4]) { auto p = v + 2; *p = 77; }
__device__ void fourth(Block &s) { auto &r = s.tile.x; r[3] = 17; }
"""

KERNEL = """
__device__ void relay(Block &s) {
    first(s.tile);
    second(s.tile);
    third(s.tile.x);
    fourth(s);
}
__global__ void k(int *out) {
    Block s;
    int i = int(threadIdx.x);
    s.tile.x[0] = i;
    s.tile.x[1] = 11;
    s.tile.x[2] = 22;
    s.tile.x[3] = 33;
    relay(s);
    for (int j = 0; j < 4; ++j) out[4*i+j] = s.tile.x[j];
}
"""


def _import(tmp_path, suffix, source):
    path = tmp_path / f"array_view.{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend="cgl", format_output=False)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize("helpers", [EXPLICIT, INFERRED], ids=["explicit", "inferred"])
def test_writes_follow_pointer_views_and_forwarded_references(
    tmp_path, suffix, helpers
):
    code = _import(tmp_path, suffix, RECORDS + helpers + KERNEL)
    for name in ["first", "second"]:
        assert f"void {name}(inout Tile t)" in code
    assert "void third(inout array<i32, 4> v)" in code
    assert "void fourth(inout Block s)" in code
    assert "void relay(inout Block s)" in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize("target", ["vulkan", "opengl", "directx", "wgsl"])
@pytest.mark.parametrize("helpers", [EXPLICIT, INFERRED], ids=["explicit", "inferred"])
def test_array_view_writes_reach_the_caller(tmp_path, suffix, target, helpers):
    lanes = 64
    guard = [-7169] * 4
    (out,) = kernel_values(
        tmp_path,
        RECORDS + helpers + KERNEL,
        target,
        [("i", [-1] * (4 * lanes) + guard)],
        1,
        suffix=f".{suffix}",
        source_options={"threadgroup_size": [lanes, 1, 1]},
    )
    expected = [word for i in range(lanes) for word in (i + 99, 55, 77, 17)]
    assert list(out) == expected + guard


def test_array_deduction_keeps_pointer_and_element_constness_separate():
    source = RECORDS + """
__device__ void check(Tile &t, const Tile &c, int *data) {
    auto a = t.x;
    const auto b = t.x;
    const auto *p = t.x;
    auto q = c.x;
    const auto r = c.x;
    auto &s = t.x;
    auto distance = t.x - c.x;
    auto *existing = data;
    const auto *readonly = data;
    auto *mutable_array = t.x;
    auto *continued = mutable_array;
    auto *const_array = c.x;
    const auto *cast_array = (int *)t.x;
}
"""
    tree = CudaParser(CudaLexer(source).tokenize()).parse()
    DeducedTypes(TypeReader(tree), CudaToCrossGLConverter.parsed_functions).run(tree)
    assert [var.vtype for var in tree.functions[0].body] == [
        "int *",
        "int * const",
        "const int *",
        "const int *",
        "const int * const",
        "auto &",
        "auto",
        "auto *",
        "const auto *",
        "int *",
        "int *",
        "const int *",
        "const int *",
    ]


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_reads_and_writes_to_external_storage_do_not_mutate_the_record(
    tmp_path, suffix
):
    source = """
struct Tile { int x[4]; };
struct View { int *x; };
__device__ int read(Tile &t) { int *p = t.x; return p[0]; }
__device__ int inspect(const int *p) { return p[1]; }
__device__ int use(Tile &t) { return inspect(t.x); }
__device__ int inferred(Tile &t) { const auto *p = t.x; return p[1]; }
__device__ void put(View &v) { int *p = v.x; p[0] = 42; }
__global__ void k(int *out) {
    Tile t;
    t.x[0] = 7;
    t.x[1] = 9;
    View v;
    v.x = out;
    put(v);
    out[1] = read(t) + use(t) + inferred(t);
}
"""
    code = _import(tmp_path, suffix, source)
    assert "i32 read(Tile t)" in code and "i32 use(Tile t)" in code
    assert "i32 inferred(Tile t)" in code
    assert "void put(View v)" in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize("alias", ["a.x", "saved"])
def test_copy_back_cannot_hide_a_write_from_an_alias(tmp_path, suffix, alias):
    save = "const int *saved = a.x;" if alias == "saved" else ""
    source = """
struct Tile { int x[4]; };
__device__ int change(Tile &t, const int *other) {
    int *p = t.x;
    p[0] = 55;
    return other[0];
}
__global__ void k(int *out) {
    Tile a;
    a.x[0] = 7;
    SAVE
    out[0] = change(a, ALIAS);
}
"""
    with pytest.raises(ReferenceParameterError, match="argument 1 of 'change'"):
        _import(tmp_path, suffix, source.replace("SAVE", save).replace("ALIAS", alias))


ALIASED = """
struct Box { int data[4]; };
__device__ void store(int *d, int value) { d[0] = value; }
__device__ int run(Box *c, Box &other) {
    store(c->data, 12);
    store(other.data, c->data[0] + 7);
    return c->data[0];
}
__global__ void k(int *out) {
    Box s;
    Box t;
    int i = int(threadIdx.x);
    s.data[0] = i;
    t.data[0] = -i;
    int a = run(&t, s);
    out[4*i] = a;
    out[4*i+1] = s.data[0];
    int b = run(&s, s);
    out[4*i+2] = b;
    out[4*i+3] = s.data[0];
}
"""


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize("target", ["vulkan", "opengl", "directx", "wgsl"])
def test_record_pointer_observes_the_write_before_return(tmp_path, suffix, target):
    guard = [-127] * 4
    (out,) = kernel_values(
        tmp_path,
        ALIASED,
        target,
        [("i", [-1] * 256 + guard)],
        1,
        suffix=f".{suffix}",
        source_options={"threadgroup_size": [64, 1, 1]},
    )
    # Distinct records then two names for one record. Copy-back happens
    # too late to change the value returned by the second call.
    assert list(out) == [12, 19, 19, 19] * 64 + guard


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize(
    "before,after",
    [
        ("Box s;", "auto saved = run; Box s;"),
        ("store(c->data, 12);", "Box copy = other; store(c->data, 12);"),
        ("Box t;", "Box t; Box u; run(&t, u);"),
    ],
)
def test_a_record_pointer_requires_direct_calls_and_array_uses(
    tmp_path, suffix, before, after
):
    with pytest.raises(ReferenceParameterError, match="argument 2 of 'run'"):
        _import(tmp_path, suffix, ALIASED.replace(before, after))
