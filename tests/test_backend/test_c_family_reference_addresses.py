"""A CUDA or HIP function that returns &s for a const reference s returns the address the caller passed."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tests.test_translator.test_cuda_hip_matrix_helpers import run_on_host

PROGRAM = """
struct Cell { int n; };
__device__ const Cell* view(const Cell& s) { return &s; }
__global__ void addresses(float* out) {
    Cell a{3};
    Cell b{5};
    BODY
}
"""
CALL = """
float* result;
void compute_main() { addresses(result); }
"""


@pytest.mark.parametrize(("suffix", "backend"), [(".cu", "cuda"), (".hip", "hip")])
@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (
            """
            auto* p = true ? view(a) : nullptr;
            auto q = false ? &a : view(b);
            out[0] = p->n;
            a.n = 11;
            b.n = 17;
            out[1] = p->n;
            out[2] = q->n;
            """,
            [3, 11, 17],
        ),
        (
            """
            Cell entries[2] = {{2}, {5}};
            int i = 0;
            auto p = view(entries[i++]);
            entries[0].n = 13;
            out[0] = i;
            out[1] = p->n;
            out[2] = entries[1].n;
            """,
            [1, 13, 5],
        ),
        (
            """
            const Cell c{19};
            out[0] = view(c)->n;
            out[1] = view(Cell{23})->n;
            auto q = view(b);
            b.n = 29;
            out[2] = q->n;
            """,
            [19, 23, 29],
        ),
    ],
)
def test_read_the_callers_object(tmp_path, suffix, backend, body, expected):
    source = tmp_path / ("address" + suffix)
    original = PROGRAM.replace("BODY", body)
    source.write_text(original, encoding="utf-8")
    code = crosstl.translate(str(source), backend=backend, format_output=False)
    for kernel in (original, code):
        assert (
            run_on_host(tmp_path, kernel + CALL, {"result": [-1] * 3})["result"]
            == expected
        )


@pytest.mark.parametrize(("suffix", "backend"), [(".cu", "cuda"), (".hip", "hip")])
def test_a_mutable_reference_and_a_pointer_field_still_share_the_cell(
    tmp_path, suffix, backend
):
    source = tmp_path / ("address" + suffix)
    source.write_text(
        """
        struct Cell { int n; };
        struct Box { Cell* value; };
        __device__ Cell* edit(Cell& s) { return &s; }
        __device__ const Cell* view(const Box& box) { return box.value; }
        __global__ void addresses(float* out) {
            Cell a{3};
            Box box{&a};
            auto p = view(box);
            auto q = edit(a);
            q->n = 23;
            out[0] = a.n;
            out[1] = p->n;
        }
        """,
        encoding="utf-8",
    )
    code = crosstl.translate(str(source), backend=backend, format_output=False)
    assert run_on_host(tmp_path, code + CALL, {"result": [-1, -1]})["result"] == [
        23,
        23,
    ]


OBSERVE = """
struct Cell { int n; };
struct Box { Cell inner; };
__device__ const Cell* view(const Cell& s) { return &s; }
__global__ void observe(int* values) {
    Cell a{3};
    Box b{{7}};
    Cell rows[2] = {{2}, {9}};
    int i = 0;
    const Cell* p = view(a);
    const Cell* q = view(b.inner);
    const Cell* r = view(rows[i++]);
    values[0] = p->n;
    a.n = 13;
    b.inner.n = 17;
    rows[0].n = 19;
    values[1] = p->n;
    values[2] = q->n;
    values[3] = r->n;
    values[4] = i;
}
"""


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize(
    "bindings",
    [
        ("const Cell*",) * 3,
        ("auto", "auto*", "auto"),
        ("const auto", "auto* const", "const auto*"),
    ],
    ids=["declared", "deduced", "deduced-const"],
)
def test_a_returned_address_still_names_the_variable_member_or_element(
    tmp_path, suffix, target, bindings
):
    source = OBSERVE
    for name, spelling in zip("pqr", bindings):
        source = source.replace(f"const Cell* {name}", f"{spelling} {name}")
    buffers = [("i", [-1] * 5 + [91])]
    (values,) = kernel_values(tmp_path, source, target, buffers, 1, suffix=suffix)
    assert values == [3, 13, 17, 19, 1, 91]


@pytest.mark.parametrize(("suffix", "backend"), [(".cu", "cuda"), (".hip", "hip")])
def test_forwarded_addresses_distinguish_the_argument_from_a_pointer_in_it(
    tmp_path, suffix, backend
):
    original = """
    struct Cell { int n; };
    struct Box { const Cell* stored; };
    __device__ const Cell* view(const Cell& s) { return &s; }
    __device__ const Cell* relay(const Cell& v) { return view(v); }
    __device__ const Cell* other(const Cell& w) { return view(w); }
    __device__ const Cell* from_box(const Box& b) { return b.stored; }
    __device__ const Cell* unpack(const Box& b) { return from_box(b); }
    __device__ const unsigned* number(const unsigned& n) { return &n; }
    __device__ const unsigned* forward_number(const unsigned& v) { return number(v); }
    __global__ void addresses(float* out) {
        Cell a{3};
        Box box{&a};
        unsigned n = 5;
        auto p = relay(a);
        auto q = other(a);
        auto r = unpack(box);
        auto s = forward_number(n);
        int i = 7;
        int old = relay(Cell{++i})->n;
        a.n = 13;
        n = 17;
        out[0] = p->n;
        out[1] = q->n;
        out[2] = r->n;
        out[3] = *s;
        out[4] = old;
        out[5] = i;
    }
    """
    source = tmp_path / ("forward" + suffix)
    source.write_text(original, encoding="utf-8")
    code = crosstl.translate(str(source), backend=backend, format_output=False)
    for kernel in (original, code):
        assert run_on_host(tmp_path, kernel + CALL, {"result": [-1] * 6})["result"] == [
            13,
            13,
            13,
            17,
            8,
            8,
        ]


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_chain_of_const_references_keeps_the_same_address(tmp_path, suffix, target):
    helpers = """
    __device__ const Cell* relay(const Cell& v) { return view(v); }
    __device__ const Cell* again(const Cell& w) { return relay(w); }
    """
    source = (
        OBSERVE.replace("__global__", helpers + "__global__")
        .replace("const Cell* p = view", "auto p = relay")
        .replace("const Cell* r = view", "auto* r = again")
    )
    (values,) = kernel_values(
        tmp_path, source, target, [("i", [-1] * 5 + [91])], 1, suffix=suffix
    )
    assert values == [3, 13, 17, 19, 1, 91]


@pytest.mark.parametrize(("suffix", "backend"), [(".cu", "cuda"), (".hip", "hip")])
def test_read_a_converted_scalar_before_its_lifetime_ends(tmp_path, suffix, backend):
    original = """
    __device__ const int* view(const int& x) { return &x; }
    __device__ const int* relay(const int& x) { return view(x); }
    __device__ const unsigned char* low(const unsigned char& x) { return &x; }
    __global__ void addresses(float* out) {
        short n = 7;
        int count = 3;
        int old = *view(count++);
        out[0] = *view(42.875f);
        out[1] = *relay(-3.875f);
        out[2] = *view(n);
        out[3] = old;
        out[4] = count;
        out[5] = *low(0x12345u);
    }
    """
    source = tmp_path / ("temporary" + suffix)
    source.write_text(original, encoding="utf-8")
    code = crosstl.translate(str(source), backend=backend, format_output=False)
    for kernel in (original, code):
        assert run_on_host(tmp_path, kernel + CALL, {"result": [-1] * 6})["result"] == [
            42,
            -3,
            7,
            3,
            4,
            69,
        ]


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_immediate_reads_and_a_pointer_kept_for_later(tmp_path, suffix, target):
    source = """
    __device__ const int* get(const int& x) { return &x; }
    __global__ void steps(int* out) {
        int value = 11;
        auto p = get(value);
        float numbers[2] = {7.875f, 5.5f};
        int i = 0;
        out[0] = *get(42);
        int a = *get(numbers[i++]);
        out[1] = a;
        out[2] = i;
        int b = *get(-2.75f);
        out[3] = 10 + b;
        value = 23;
        out[4] = *p;
    }
    """
    (values,) = kernel_values(
        tmp_path, source, target, [("i", [-1] * 5 + [91])], 1, suffix=suffix
    )
    assert values == [42, 7, 1, 8, 23, 91]


@pytest.mark.parametrize(("suffix", "backend"), [(".cu", "cuda"), (".hip", "hip")])
def test_reference_reads_in_conditions_and_under_address_of(tmp_path, suffix, backend):
    original = """
    __device__ const int* get(const int& n) { return &n; }
    __global__ void addresses(float* out) {
        int value = 3;
        const int* p = &*get(value);
        value = 23;
        int count = 7;
        if (*get(0.75f))
            count = 0;
        out[0] = *p;
        out[1] = count;
        out[2] = !*get(0.5f);
        out[3] = *get(4.875f) == 4;
    }
    """
    source = tmp_path / ("conditions" + suffix)
    source.write_text(original, encoding="utf-8")
    code = crosstl.translate(str(source), backend=backend, format_output=False)
    for kernel in (original, code):
        assert run_on_host(tmp_path, kernel + CALL, {"result": [-1] * 4})["result"] == [
            23,
            7,
            1,
            1,
        ]


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_scalar_reference_reads_in_arithmetic(tmp_path, suffix, target):
    source = """
    __device__ const int* get(const int& x) { return &x; }
    __device__ int whole(float x) { return *get(x); }
    __global__ void values(int* out, const float* a) {
        int i = 3;
        int value = 9;
        auto p = get(value);
        out[0] = *get(a[0]) - *get(a[1]);
        out[1] = 10 + -*get(a[1]);
        out[2] = 1 << *get(a[2]);
        out[3] = *get(i++) * 10;
        out[4] = i;
        out[5] = whole(a[0]);
        out[6] = *get(a[3]) ? 7 : 9;
        out[7] = *get(a[4]) == 4 ? 11 : 13;
        out[8] = (unsigned)*get(a[5]);
        value = 23;
        out[9] = *p;
    }
    """
    inputs = [7.5, 2.75, 3.125, 1.75, 4.875, 6.5]
    buffers = [("i", [-1] * 10 + [91]), ("f", inputs.copy())]
    values, after = kernel_values(tmp_path, source, target, buffers, 1, suffix=suffix)
    assert values == [5, 8, 8, 30, 4, 7, 7, 11, 6, 23, 91]
    assert after == inputs
