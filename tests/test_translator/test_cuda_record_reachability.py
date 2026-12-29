"""Only a proven exact record-reference call can retain just one device overload."""

import pytest

import crosstl
from crosstl.backend.CUDA.CudaAst import CudaAsmNode
from crosstl.backend.CUDA.CudaLexer import CudaLexer
from crosstl.backend.CUDA.CudaParser import CudaParser
from crosstl.backend.CUDA.reference_parameters import ReferenceParameterError
from crosstl.backend.CUDA.unreferenced_functions import drop_unreferenced_functions
from tests.kernel_value_helpers import kernel_values

SOURCE = """
template<int R, int C, typename T> struct Tile { T v; };
static __device__ void combine(Tile<16, 8, int>& out, const Tile<16, 8, int>& a, const Tile<8, 8, int>& b) {
    out.v = a.v * 2 + b.v;
}
template<int C, int K, typename T> static __device__ void combine(Tile<32, C, T>& out, const Tile<32, K, T>& a, const Tile<C, K, T>& b) {
    Tile<16, C, T>* d = reinterpret_cast<Tile<16, C, T>*>(&out);
    const Tile<16, K, T>* x = reinterpret_cast<const Tile<16, K, T>*>(&a);
    combine(d[0], x[0], b);
}
__global__ void eval(int* buf) {
    using A = Tile<16, 8, int>;
    using B = Tile<8, 8, int>;
    A a[2];
    A out;
    B b;
    a[0].v = 6;
    b.v = 7;
    combine(out, a[0], b);
    buf[0] = out.v;
}
"""


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("target", ["opengl", "directx", "vulkan", "wgsl"])
def test_an_unused_overload_cannot_invalidate_a_local_reference(
    tmp_path, suffix, target
):
    values = kernel_values(tmp_path, SOURCE, target, [("i", [0])], 1, suffix=suffix)
    assert list(values[0]) == [19]


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_a_reachable_reinterpretation_still_requires_real_aliases(tmp_path, suffix):
    source = SOURCE.replace("using A = Tile<16", "using A = Tile<32")
    path = tmp_path / f"live{suffix}"
    path.write_text(source)
    with pytest.raises(ReferenceParameterError, match="combine"):
        crosstl.translate(str(path), backend="cgl", format_output=False)


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_an_exact_non_template_beats_an_equally_good_template(tmp_path, suffix):
    source = """
    template<int N> struct Tile { int n; };
    static __device__ int tag(const Tile<4>& t) { return 100 + t.n; }
    template<int N> static __device__ int tag(const Tile<N>& t) { return N + t.n; }
    __global__ void eval(int* out) {
        Tile<4> a; a.n = 1;
        Tile<5> b; b.n = 2;
        out[0] = tag(a);
        out[1] = tag(b);
    }
    """
    values = kernel_values(
        tmp_path, source, "vulkan", [("i", [0] * 2)], 1, suffix=suffix
    )
    assert list(values[0]) == [101, 7]


OVERLOADS = """
struct A { int n; };
struct B { int n; };
static __device__ int mma(const A& a) { return a.n; }
static __device__ int mma(const B& b) { return b.n + 1; }
__global__ void eval(int* out, A* data) {
    A a; B b;
    out[0] = mma(a);
}
"""


TYPED = OVERLOADS.replace(
    "__global__",
    """typedef int (*Reader)(const A&);
    static __device__ int use(Reader f, const A& a) { return f(a); }
    __global__""",
)


def remaining(source, ptx=None):
    program = CudaParser(CudaLexer(source).tokenize()).parse()
    if ptx:
        program.kernels[0].body.append(CudaAsmNode(ptx))
    drop_unreferenced_functions(program)
    return [item for item in program.functions if item.name == "mma"]


def test_an_assembly_mnemonic_is_not_a_call_but_operands_still_name_functions():
    assert (
        len(
            remaining(
                OVERLOADS,
                '"mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"',
            )
        )
        == 1
    )
    assert len(remaining(OVERLOADS, '"call.uni mma, (%0);"')) == 2


@pytest.mark.parametrize(
    "source",
    [
        OVERLOADS.replace("mma(a);", "mma(a) + mma(b);"),
        TYPED.replace("mma(a);", "mma(a); Reader ptr = &mma;"),
        OVERLOADS.replace("mma(a);", "mma(data[0]);"),
        OVERLOADS.replace("const B& b", "A& b").replace("b.n + 1", "b.n + 2"),
        OVERLOADS.replace("const B& b", "B b"),
        TYPED.replace("mma(a);", "mma(a) + use(mma, a);"),
    ],
)
def test_other_calls_escapes_and_unknown_ranks_keep_the_overloads(source):
    assert len(remaining(source)) == 2
