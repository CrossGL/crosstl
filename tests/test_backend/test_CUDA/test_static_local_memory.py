"""``static`` device variables declared inside CUDA and HIP functions."""

import re

import pytest

import crosstl
from crosstl.backend.CUDA.object_writes import _Uses
from tests.test_translator.test_cuda_hip_matrix_helpers import run_on_host
from tools.coverage import validators

HIP_INCLUDE = "#include <hip/hip_runtime.h>\n"

SHARED_COUNTERS = """
__device__ int bump(int by) { static __device__ int hits; return atomicAdd(&hits, by); }
__device__ int other(int by) { static __device__ int hits; hits += by; return hits; }
extern "C" __global__ void k(int* out) {
    static __device__ int total[2];
    int i = threadIdx.x;
    atomicAdd(&total[i & 1], 1);
    out[i] = bump(2) + other(i);
}
"""

CONSTANT_TABLE = """
extern "C" __global__ void first(float* out) {
    static __constant__ float t[] = {1.0f, 2.0f, 3.0f, 4.0f};
    static __constant__ int zeros[2];
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = t[i % 4] + zeros[i % 2];
}
extern "C" __global__ void second(const float* in, float* out) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = in[i];
}
"""

REDECLARED = """
extern "C" __global__ void k(int* out) {
    { static __device__ int hits; out[0] = hits; }
    { static __device__ int hits; out[1] = hits; }
}
"""

BESIDE_A_LOCAL = """
extern "C" __global__ void k(int* out) {
    { static __device__ int hits; out[0] = hits; }
    { int hits = 3; out[1] = hits; }
}
"""

IN_A_TEMPLATE = """
template <typename T> __device__ T last(T value) {
    static __device__ T kept;
    T before = kept;
    kept = value;
    return before;
}
extern "C" __global__ void k(int* out, float* f) { out[0] = last<int>(1); f[0] = last<float>(2.0f); }
"""


@pytest.fixture(params=["cu", "hip"])
def translate(request, tmp_path):
    def run(source, target="cgl"):
        path = tmp_path / f"kernel.{request.param}"
        path.write_text((HIP_INCLUDE if request.param == "hip" else "") + source)
        return crosstl.translate(str(path), backend=target, format_output=False)

    return run


def compiles(name, code):
    if not validators.available(name):
        return
    verdict = validators.validate(name, code, "compute")
    assert verdict.accepted, verdict.log


def test_a_static_device_variable_is_one_variable_of_the_program(translate):
    code = translate(SHARED_COUNTERS)
    assert "var<storage, read_write> bump_hits: i32;" in code
    assert "var<storage, read_write> other_hits: i32;" in code
    assert "var<storage, read_write> total: array<i32, 2>;" in code
    assert "atomicAdd(bump_hits, by)" in code
    assert "other_hits += by;" in code
    assert "var hits" not in code


@pytest.mark.parametrize("target", ["glsl", "hlsl", "metal", "wgsl", "cuda", "hip"])
def test_every_invocation_shares_it_in_the_output(translate, target):
    code = translate(SHARED_COUNTERS, target)
    assert code.count("int hits;") == 0
    if target != "metal":
        compiles(target, code)


def test_a_static_constant_is_a_constant_of_its_function(translate):
    code = translate(CONSTANT_TABLE)
    assert "let t: array<f32, 4> = {1.0f, 2.0f, 3.0f, 4.0f};" in code
    assert "let zeros: array<i32, 2> = {0, 0};" in code
    assert "var<uniform>" not in code
    assert code.count("@binding(0)") == 2
    assert code.count("@binding(1)") == 1


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_the_constant_compiles_as_cuda_and_hip(translate, target):
    code = translate(CONSTANT_TABLE, target)
    assert "__constant__" not in code
    compiles(target, code)


@pytest.mark.parametrize(
    "source, message",
    [
        (REDECLARED, "declared more than once"),
        (IN_A_TEMPLATE, "one variable for each instance"),
    ],
)
def test_a_declaration_without_one_storage_is_refused(translate, source, message):
    with pytest.raises(Exception, match=message) as refused:
        translate(source)
    assert getattr(refused.value, "code", None)


def test_a_local_of_another_block_has_a_name_of_its_own(translate):
    code = translate(BESIDE_A_LOCAL)
    assert "var<storage, read_write> hits: i32;" in code
    assert "out[0] = hits;" in code
    local = re.search(r"var (\w+): i32 = 3;", code).group(1)
    assert local != "hits" and f"out[1] = {local};" in code


HOST_FILLED_TABLE = """
#include <cuda_runtime.h>
__device__ float lut[4];
__global__ void k(float* values) {
    int i = threadIdx.x;
    values[i] = lut[i % 4];
}
"""


def test_the_host_can_fill_a_device_array_of_the_program(translate):
    assert "var<storage, read_write> lut: array<f32, 4>;" in translate(
        HOST_FILLED_TABLE
    )
    code = translate(HOST_FILLED_TABLE, "metal")
    assert "device float" in code and "lut [[buffer(" in code.replace("(&lut)", "lut")
    assert "constant float lut" not in code


def in_a_kernel(body):
    return f'extern "C" __global__ void k(int* out) {{ {body} }}'


@pytest.mark.parametrize(
    "body",
    [
        "static int hits = 3; out[0] = hits++;",
        "static int hits = 3; --hits; out[0] = hits;",
        "static int hits = 3; hits += out[1]; out[0] = hits;",
        "static int hits; out[0] = hits;",
        "static int hits = 3; atomicAdd(&hits, 1);",
        "static int hits = 3; int& all = hits; all = 4;",
        "static int hits = 3; int* all = &hits; *all = 4;",
        "static int hits[2] = {3, 4}; hits[out[1]] = 5;",
        "static int hits[2] = {3, 4}; *(hits + 1) = 5;",
        "static int hits[2] = {3, 4}; int* all = hits; all[0] = 5;",
        "static int hits[2] = {3, 4}; int* all; all = hits + 1; all[0] = 5;",
        "static int hits = 3; auto add = [&](int by) { hits += by; }; add(2);",
        "if (out[1]) { static int hits = 3; hits++; }",
    ],
)
def test_a_static_variable_without_a_memory_space_is_a_device_variable(translate, body):
    """A static variable of device code is in ``__device__`` memory when it names no memory space."""
    code = translate(in_a_kernel(body))
    assert code == translate(
        in_a_kernel(body.replace("static int", "static __device__ int"))
    )
    assert re.search(r"var<(device|storage, read_write)> (k_)?hits: ", code)


@pytest.mark.parametrize(
    "body",
    [
        "static int step = 3; out[0] = step + out[1];",
        "static int step[2] = {3, 4}; out[0] = step[out[1]];",
        "static const int step = 3; out[0] = step;",
        "static const int step[2] = {3, 4}; out[0] = step[out[1]];",
        "static constexpr int step = 3; out[0] = max(step, out[1]);",
    ],
)
def test_a_static_variable_that_is_only_read_stays_in_its_function(translate, body):
    code = translate(in_a_kernel(body))
    assert not re.search(r"var<.*> step", code)
    assert re.search(r"(var|let) step: ", code)
    assert "step" in translate(in_a_kernel(body), "metal")


def test_functions_with_equal_names_for_their_static_variables_keep_them_apart(
    translate,
):
    code = translate("""
__device__ int first() { static int hits = 0; return ++hits; }
__device__ int second() { static int hits = 5; return ++hits; }
extern "C" __global__ void k(int* out) { out[0] = first() + second(); }
""")
    assert "var<device> first_hits: i32 = 0;" in code
    assert "var<device> second_hits: i32 = 5;" in code


def test_a_static_variable_of_a_host_function_is_no_device_variable(translate):
    code = translate("""
extern "C" __global__ void k(int* out) { out[0] = 1; }
int runs() { static int count = 0; return ++count; }
""")
    assert not re.search(r"var<.*> count", code)


def test_a_loop_outside_functions_is_no_function(tmp_path):
    # A fragment that another file includes in its kernel.
    path = tmp_path / "fragment.cl"
    path.write_text("for (int i = 0; i < 4; i++) { static int n = 1; n++; }\n")
    crosstl.translate(str(path), backend="cgl", format_output=False)


def test_metal_refuses_a_counter_it_has_no_memory_for(translate):
    with pytest.raises(Exception, match="one object shared by every invocation"):
        translate(in_a_kernel("static int hits = 3; out[0] = hits++;"), "metal")


HELPERS = """
struct P { int n; int v[2]; };
struct M { int a; __device__ void add(int x) { a += x; } };
__device__ int plus(int x) { return x + 1; }
__device__ int read(const int& x) { return x + 1; }
__device__ int read_again(int& x) { return read(x) + x; }
__device__ int deep(const int& x) { return x > 8 ? deep(x) : x; }
__device__ int sum(const int* w) { return w[0] + *w + w[1]; }
__device__ int total(int w[2]) { int t = 0; for (int i = 0; i < 2; i++) t += w[i]; return t; }
__device__ int n_of(P p) { return p.n; }
template <typename T> __device__ T same(T x) { return x; }
__device__ void write(int& x) { x++; }
__device__ void write_deep(int& x) { write(x); }
__device__ void write_member(P& p) { p.n++; }
__device__ int write_cast(const int& x) { return const_cast<int&>(x)++; }
__device__ int write_first(int* w) { w[0]++; return w[0]; }
__device__ int write_alias(int* w) { int* q = w; return ++q[1]; }
__device__ int* first(int* w) { return w; }
__device__ int& itself(int& x) { return x; }
template <typename T> __device__ void write_any(T& x) { x++; }
__device__ int overloaded(int x) { return x; }
__device__ int overloaded(float& x) { x++; return 1; }
"""
ALIASES = """
using Value = int;
using Ref = int&;
using Again = Ref;
typedef const int& Reading;
typedef int* Pointer;
typedef int Two[2];
template <typename T> using RefTo = T&;
struct Types { using Ref = int&; };
struct Holder { Ref r; };
__device__ int by_value(Value x) { return x++; }
__device__ int by_reading(Reading x) { return x + 1; }
__device__ int by_ref(Ref x) { return x++; }
__device__ int by_again(Again x) { return x++; }
__device__ int by_template(RefTo<int> x) { return x++; }
__device__ int by_member(Types::Ref x) { return x++; }
__device__ int by_pointer(Pointer x) { return x[0]++; }
__device__ Ref ref_to(int& x) { return x; }
"""
SCALAR = "static int s = 7; "
ARRAY = "static int s[2] = {3, 4}; "
TABLE = "static int s[2][2] = {{3, 4}, {5, 6}}; "
RECORD = "static P s = {7, {1, 2}}; "


@pytest.mark.parametrize(
    "body",
    [
        SCALAR + "return plus(s);",
        SCALAR + "return read(s);",
        SCALAR + "return read_again(s);",
        SCALAR + "return deep(s);",
        SCALAR + "return same(s);",
        SCALAR + "return max(s, 2);",
        SCALAR + "return make_int2(s, 1).x;",
        SCALAR + "return s ? plus((int)s) : plus(s * 2);",
        SCALAR + "const int& r = s; return r + 1;",
        SCALAR + "int a[9]; a[s] = 9; return a[s];",
        SCALAR + "int a[9]; s[a] = 9; return s[a];",
        ARRAY + "int a[9]; a[s[0]]++; return a[1[s]];",
        ARRAY + "int b[2] = {7, 9}; const int* p = s + 1; return b[p - s]++;",
        ARRAY + "int b[2] = {7, 9}; const int* p = s + 1; return b[s + 1 - p]++;",
        ARRAY + "int b[2] = {7, 9}; const int* p = s; return b[1 + (p - s)]++;",
        ARRAY + "int b[2] = {7, 9}; const int* p = s; return (b + (p - s))[1]++;",
        ARRAY + "int b[2] = {7, 9}; auto p = s + 1; return b[p - s]++;",
        ARRAY + "int b[2] = {7, 9}; auto p = s + 1; return b[s - p + 1]++;",
        ARRAY + "int b[2] = {7, 9}; const int* p = s; return b[p == s]++;",
        ARRAY + "int b[2] = {7, 9}; const int* p = s; return b[s < p]++;",
        ARRAY + "int b[2] = {7, 9}; const int* p = s; return b[p && s]++;",
        ARRAY + "int b[2] = {7, 9}; const int* p = s; return b[!s]++;",
        ARRAY + "int b[2] = {7, 9}; const int* p = s; return (p - s)[b]++;",
        ARRAY + "int b[2] = {7, 9}; const int* p = s; b[p - s] = 5; return b[0];",
        SCALAR + "int a = 1; auto b = 3 - a; return s + b;",
        SCALAR + "auto b = 3 - s; auto c = b - s; return c - b;",
        ARRAY + "int b[2] = {7, 9}; auto p = s + 1; auto d = p - s; return b[d]++;",
        ARRAY
        + "int b[2] = {7, 9}; const int* p = s; auto q = p; auto d = q - s; auto e = d + 1; return b[e]++;",
        ARRAY + "int b[2] = {7, 9}; auto p = s; auto q = p + 1; return b[q - p]++;",
        ARRAY + "int b[2] = {7, 9}; auto p = &b[1]; auto d = p - b; return b[d]++;",
        ARRAY + "int x = 0; x = s[1] + 1; return plus(s[0]) + x;",
        ARRAY + "return sum(s) + total(s);",
        ARRAY + "const int* q = s; return q[1];",
        ARRAY + "int t = 0; for (int x : s) t += x; return t;",
        TABLE + "return plus(s[1][0]);",
        RECORD + "int x = 0; x = s.n; return plus(s.n) + s.v[1] + x;",
        RECORD + "return n_of(s);",
        "static float3 s = {1, 2, 3}; float x = s.x; return plus((int)s.z) + x;",
        "static float s = 4; return (int)sqrtf(s);",
        SCALAR + "return by_value(s);",
        SCALAR + "return by_reading(s);",
        SCALAR + "Value p = s; return p++;",
        SCALAR + "typedef int Mine; Mine p = s; return p++;",
        "static Value s = 7; return by_value(s);",
        "static Two s = {3, 4}; return by_value(s[1]);",
    ],
)
def test_a_call_that_cannot_change_a_static_variable_leaves_it_in_its_function(
    translate, body
):
    source = f"{HELPERS}{ALIASES}__device__ int step() {{ {body} }}\n"
    code = translate(source + in_a_kernel("out[0] = step();"))
    assert not re.search(r"var<.*> (step_)?s: ", code)
    assert re.search(r"(var|let) s: ", code)


@pytest.mark.parametrize(
    "body",
    [
        SCALAR + "return ((int&)s)++;",
        SCALAR + "int& p = (int&)s; return p++;",
        SCALAR + "return ++static_cast<int&>(s);",
        SCALAR + "return const_cast<int&>(s)++;",
        SCALAR + "reinterpret_cast<unsigned&>(s) += 1; return s;",
        SCALAR + "int a = 0; return (a, s)++;",
        SCALAR + "write(s); return s;",
        SCALAR + "write_deep(s); return s;",
        SCALAR + "write_any(s); return s;",
        SCALAR + "return write_cast(s);",
        SCALAR + "itself(s)++; return s;",
        SCALAR + "auto& r = s; r++; return s;",
        SCALAR + "auto g = [](int& x) { x++; }; g(s); return s;",
        ARRAY + "return s[0]++;",
        ARRAY + "return 0[s]++;",
        ARRAY + "int i = 1; i[s] += 2; return i[s];",
        ARRAY + "return 0[s + 1]++;",
        ARRAY + "return 0[1 + s]++;",
        ARRAY + "int i = 1; return i[s + 1 - i]++;",
        ARRAY + "int b[2] = {7, 9}; return (b - b)[s]++;",
        ARRAY + "const int* p = s + 1; return (p - s)[s]++;",
        ARRAY + "int* p = s + 1; return (p - 1)[0]++;",
        ARRAY + "auto p = s + 1; auto d = p - s; return (p - d)[0]++;",
        ARRAY + "auto i = 1; auto d = 2 - i; return (s + d)[0]++;",
        ARRAY
        + "int* q = s + 1; { int* i = s; { auto i = q - s; return (q - i)[0]++; } }",
        ARRAY
        + "int b[2] = {1, 2}; int* j = b; { int j = 1; } auto d = &b[1] - j; return (s + 1 - d)[0]++;",
        ARRAY + "int i = 1; { auto i = s + 1; } auto d = 1 - i; return (s + d)[0]++;",
        ARRAY + "int* p = &1[s]; return p[0]++;",
        TABLE + "return 1[0[s]]++;",
        ARRAY + "return write_first(s);",
        ARRAY + "return write_first(s + 1);",
        ARRAY + "return write_alias(s);",
        ARRAY + "write(s[1]); return s[1];",
        ARRAY + "first(s)[0]++; return s[0];",
        ARRAY + "auto q = s; q[1]++; return s[1];",
        ARRAY + "for (int& x : s) x++; return s[0];",
        ARRAY + "return atomicAdd(s, 1);",
        TABLE + "return write_first(s[1]);",
        RECORD + "return write_first(s.v);",
        RECORD + "write_member(s); return s.n;",
        "static M s = {7}; s.add(1); return s.a;",
        "static float3 s = {1, 2, 3}; float& r = s.x; r += 1; return (int)s.x;",
        "static float s = 7; overloaded(s); return (int)s;",
        SCALAR + "return by_ref(s);",
        SCALAR + "return by_again(s);",
        SCALAR + "return by_template(s);",
        SCALAR + "return by_member(s);",
        SCALAR + "typedef int& Mine; Mine p = s; return p++;",
        SCALAR + "using Mine = int&; Mine p = s; return p++;",
        SCALAR + "Ref p = s; return p++;",
        SCALAR + "return ((Ref)s)++;",
        SCALAR + "return static_cast<Ref>(s)++;",
        SCALAR + "decltype((s)) p = s; return p++;",
        SCALAR + "ref_to(s)++; return s;",
        ARRAY + "return by_pointer(s);",
        ARRAY + "Pointer p = s; return p[0]++;",
        ARRAY + "for (Ref x : s) x++; return s[0];",
        "static Two s = {3, 4}; return by_pointer(s);",
        "static Two s = {3, 4}; return by_ref(s[1]);",
    ],
)
def test_a_static_variable_that_another_name_changes_is_a_device_variable(
    translate, body
):
    source = f"{HELPERS}{ALIASES}__device__ int step() {{ {body} }}\n"
    code = translate(source + in_a_kernel("out[0] = step();"))
    assert re.search(r"var<(device|storage, read_write)> (step_)?s: ", code)


@pytest.mark.parametrize(
    "body",
    [
        "Holder h{s}; return h.r++;",
        "Holder h = {s}; return h.r++;",
        "Outer h{{s}, 1}; return h.inner.r++;",
        "return step_of({s});",
        "return step_of(Holder{s});",
    ],
)
def test_a_reference_member_can_change_a_static_variable(tmp_path, body):
    source = (
        "using Ref = int&;\nstruct Holder { Ref r; };\nstruct Outer { Holder inner; int n; };\n"
        "__device__ int step_of(Holder h) { return h.r++; }\n"
        f"__device__ int step() {{ {SCALAR}{body} }}\n"
    )
    path = tmp_path / "kernel.cu"
    path.write_text(source + in_a_kernel("out[0] = step();"), encoding="utf-8")
    code = crosstl.translate(str(path), backend="cuda", format_output=False)
    assert re.search(r"__device__ int (step_)?s = 7;", code)


@pytest.mark.parametrize("target", ["cuda", "hip"])
@pytest.mark.parametrize(
    "body, expected",
    [
        ("static int hits = 7; return ((int&)hits)++;", [7, 8]),
        ("static int hits = 7; int& p = (int&)hits; return p++;", [7, 8]),
        ("static int hits[2] = {7, 9}; return hits[0]++;", [7, 8]),
        ("static int hits[2] = {7, 9}; return 0[hits]++;", [7, 8]),
        ("static int hits[2] = {1, 9}; int a[2] = {7, 9}; return 0[a]++;", [7, 7]),
        (
            "static int hits[2] = {0, 1}; int b[2] = {7, 9}; const int* p = hits + 1; return b[p - hits]++;",
            [9, 9],
        ),
        ("static int hits = 7; int a = 1; auto b = 3 - a; return hits + b;", [9, 9]),
        (
            "static int hits[2] = {0, 1}; int b[2] = {7, 9}; const int* p = hits + 1; auto d = p - hits; return b[d]++;",
            [9, 9],
        ),
        (
            "static int hits[2] = {7, 9}; auto p = hits + 1; auto d = p - hits; return (p - d)[0]++;",
            [7, 8],
        ),
        ("static int hits = 7; return plus(hits);", [8, 8]),
        ("static int hits = 7; return by_ref(hits);", [7, 8]),
        ("static int hits = 7; typedef int& Mine; Mine p = hits; return p++;", [7, 8]),
        ("static Two hits = {7, 1}; return by_pointer(hits);", [7, 8]),
        ("static int hits = 7; return by_value(hits);", [7, 7]),
    ],
)
def test_the_second_call_sees_what_the_first_one_wrote(
    tmp_path, translate, target, body, expected
):
    source = f"{HELPERS}{ALIASES}__device__ int step() {{ {body} }}\n"
    code = translate(source + in_a_kernel("out[0] = step(); out[1] = step();"), target)
    caller = (
        "float* o; void compute_main() { int v[2]; k(v); o[0] = v[0]; o[1] = v[1]; }"
    )
    assert run_on_host(tmp_path, f"{code}\n{caller}", {"o": [0, 0]})["o"] == expected


@pytest.mark.parametrize(
    "returned",
    ["return b[cursor - hits]++;", "auto d = cursor - hits; return b[d]++;"],
)
def test_a_distance_between_pointers_needs_no_device_memory(translate, returned):
    source = """
__device__ int step() {
    static int hits[2] = {0, 1};
    int b[2] = {7, 9};
    const int *cursor = hits + 1;
    RETURNED
}
""".replace("RETURNED", returned)
    code = translate(source + in_a_kernel("out[0] = step();"), "metal")
    assert re.search(r"^ +int b\[2\]", code, re.M)


@pytest.mark.parametrize(
    "wrapped", ["3 - (%s)", "(a ? 3 - (%s) : a)", "a + (3 - (%s))"]
)
def test_a_nested_expression_is_looked_up_once(translate, monkeypatch, wrapped):
    calls = []
    for name in ("_part", "_is_pointer"):
        original = getattr(_Uses, name)

        def counted(self, expression, original=original):
            calls.append(expression)
            return original(self, expression)

        monkeypatch.setattr(_Uses, name, counted)

    def visits(depth):
        value = "a"
        for _ in range(depth):
            value = wrapped % value
        calls.clear()
        body = f"static int s = 7; int a = 1; auto b = {value}; return s + b;"
        source = f"__device__ int step() {{ {body} }}\n"
        translate(source + in_a_kernel("out[0] = step();"), "cuda")
        return len(calls)

    # A program that was translated before may come from a cache.
    first, second, third = visits(8), visits(16), visits(24)
    assert third - second == second - first > 0


@pytest.mark.parametrize("target", ["opengl", "metal", "directx", "spirv"])
def test_a_static_variable_passed_by_value_needs_no_device_memory(translate, target):
    source = """
__device__ int plus(int x) { return x + 1; }
__device__ int step() { static int hits = 7; return plus(hits); }
"""
    assert translate(source + in_a_kernel("out[0] = step();"), target)


@pytest.mark.parametrize("target", ["cuda", "hip"])
@pytest.mark.parametrize(
    "outside, body, expected",
    [
        (
            "__device__ void q() { using T = int&; }",
            "using T = int; T t = s; return t++;",
            [7, 7],
        ),
        (
            "__device__ void q() { using T = int; }",
            "using T = int&; T t = s; return t++;",
            [7, 8],
        ),
        ("using T = int&;", "using T = int; T t = s; return t++;", [7, 7]),
        ("using T = int;", "using T = int&; T t = s; return t++;", [7, 8]),
        ("using T = int&;", "{ using T = int; T t = s; t++; } return s;", [7, 7]),
        ("using T = int;", "{ using T = int&; } T t = s; return t++;", [7, 7]),
        (
            "using T = int;",
            "using U = T; { using T = int&; U t = s; t++; } return s;",
            [7, 7],
        ),
        ("using T = int;", "T t = s; using T = int&; return t++;", [7, 7]),
        (
            "struct A { using T = int&; }; struct B { using T = int; };",
            "B::T t = s; return t++;",
            [7, 7],
        ),
        (
            "struct A { using T = int; }; struct B { using T = int&; };",
            "B::T t = s; return t++;",
            [7, 8],
        ),
        (
            "using T = int; __device__ int f(T x) { return x++; }",
            "using T = int&; return f(s);",
            [7, 7],
        ),
    ],
)
def test_an_alias_is_the_one_in_scope(
    tmp_path, translate, target, outside, body, expected
):
    source = f"{outside}\n__device__ int step() {{ static int s = 7; {body} }}\n"
    code = translate(source + in_a_kernel("out[0] = step(); out[1] = step();"), target)
    caller = (
        "float* o; void compute_main() { int v[2]; k(v); o[0] = v[0]; o[1] = v[1]; }"
    )
    assert run_on_host(tmp_path, f"{code}\n{caller}", {"o": [0, 0]})["o"] == expected


def test_an_alias_of_another_function_does_not_move_the_variable(translate):
    source = """
__device__ void q() { using T = int&; }
__device__ int step() { static int hits = 7; using T = int; T t = hits; return t++; }
"""
    assert translate(source + in_a_kernel("out[0] = step();"), "metal")


@pytest.mark.parametrize(
    "outside, body",
    [
        ("using T = int&;", "using U = T; { using T = int; U t = s; t++; } return s;"),
        ("using T = int&;", "{ using T = int; } T t = s; return t++;"),
        ("using T = int;", "{ using T = int&; T t = s; t++; } T u = s; return u++;"),
        (
            "using T = int&; __device__ int f(T x) { return x++; }",
            "using T = int; return f(s);",
        ),
    ],
)
def test_a_reference_alias_in_scope_moves_the_variable(translate, outside, body):
    # The importers themselves mix up some of these aliases, so the values are not compared.
    source = f"{outside}\n__device__ int step() {{ static int s = 7; {body} }}\n"
    code = translate(source + in_a_kernel("out[0] = step();"))
    assert re.search(r"var<(device|storage, read_write)> (step_)?s: ", code)
