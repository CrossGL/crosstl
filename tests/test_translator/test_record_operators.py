"""Operators, constructors and returned references of CUDA and HIP structures: the values that C++ computes."""

import pytest

import crosstl
from crosstl.backend.CUDA.record_operators import lower_record_operators
from crosstl.backend.CUDA.record_types import RecordTypes, best_overload
from tests.kernel_value_helpers import kernel_values
from tools.coverage import validators

# Name -> structures, a function, the kernel's body and what it writes for the input 3, 5, 7.
PROGRAMS = {
    "default constructor": (
        "class State { public: int value; State(): value(7) {} };",
        "",
        "State state; output[0]=state.value;",
        [7],
    ),
    "constructor of one value": (
        "class State { public: int value; State(int v): value(v*2) {} };",
        "",
        "State state(input[0]); output[0]=state.value;",
        [6],
    ),
    "default member value": (
        "struct State { int value=11; };",
        "",
        "State state; output[0]=state.value;",
        [11],
    ),
    "free operator": (
        "struct State { int value; };",
        "int operator+(const State& left, const State& right) { return left.value+right.value+1; }",
        "State left{input[0]}; State right{input[1]}; output[0]=left+right;",
        [9],
    ),
    "comparison that is not of the members": (
        "struct State { int value; };",
        "bool operator==(const State& left, const State& right) { return left.value+1==right.value; }",
        "State left{input[0]}; State right{input[1]}; output[0]=(left==right) ? 1 : 0;",
        [0],
    ),
    "member compound assignment": (
        "struct State { int value; State& operator+=(const State& other) { value+=other.value+1; return *this; } };",
        "",
        "State left{input[0]}; State right{input[1]}; left+=right; output[0]=left.value;",
        [9],
    ),
    "free compound assignment": (
        "struct State { int value; };",
        "State& operator+=(State& left, const State& right) { left.value+=right.value+1; return left; }",
        "State left{input[0]}; State right{input[1]}; left+=right; output[0]=left.value;",
        [9],
    ),
    "element reference": (
        "struct State { int values[2]; int& operator[](int index) { return values[index]; } };",
        "",
        "State state{{input[0],input[1]}}; state[0]+=4; output[0]=state[input[2]&1]; output[1]=state[0];",
        [5, 7],
    ),
    "element value": (
        "struct State { int values[2]; int operator[](int index) const { return values[index]+1; } };",
        "",
        "const State state{{input[0],input[1]}}; output[0]=state[input[2]&1];",
        [6],
    ),
    "call operator": (
        "struct State { int value; int operator()(int extra) const { return value+extra+1; } };",
        "",
        "State state{input[0]}; output[0]=state(input[1]);",
        [9],
    ),
    "assignment operator": (
        "struct State { int value; State& operator=(const State& other) { value=other.value+1; return *this; } };",
        "",
        "State left{1}; State right{2}; left=right; output[0]=left.value;",
        [3],
    ),
    "operator with a number": (
        "struct State { int value; int operator+(int other) const { return value+other+1; } };",
        "",
        "State state{1}; output[0]=state+1;",
        [3],
    ),
    "constructor of a member": (
        "class Inner { public: int value; Inner(): value(9) {} }; struct Outer { Inner item; };",
        "",
        "Outer state; output[0]=state.item.value;",
        [9],
    ),
    "default value after a brace list": (
        "struct State { int left; int right=9; };",
        "",
        "State state{1}; output[0]=state.right;",
        [9],
    ),
    "returned reference": (
        "struct State { int value; };",
        "State& identity(State& state) { return state; }",
        "State state{input[0]}; State& alias=identity(state); alias.value+=input[1]; output[0]=state.value;",
        [8],
    ),
    "chained statement": (
        "struct V { int x; V& add(int a) { x += a; return *this; } V& twice() { x *= 2; return *this; } };",
        "",
        "V v{input[0]}; v.add(1).twice(); output[0]=v.x;",
        [8],
    ),
    "chained value": (
        "struct V { int x; V& add(int a) { x += a; return *this; } };",
        "",
        "V v{input[0]}; V w = v.add(1); output[0]=v.x+w.x;",
        [8],
    ),
    "implicit conversion": (
        "struct V { int x, y; V(int a) : x(a), y(1) {} V(int a, int b) : x(a), y(b) {} V operator*(const V& o) const { return V(x*o.x, y*o.y); } };",
        "V make(int a) { return a; }",
        "V v = input[0]; V w = v * 2 * V{1, 5}; w = make(4) * w; output[0]=w.x; output[1]=w.y;",
        [24, 5],
    ),
    "iterator": (
        "struct It { int i; It& operator++() { ++i; return *this; } It operator++(int) { It t = *this; ++i; return t; } int operator*() const { return i * 10; } bool operator!=(const It& o) const { return i != o.i; } };",
        "",
        "int s = 0; It e{4}; for (It it{0}; it != e; ++it) s += *it; It p{1}; It q = p++; output[0]=s; output[1]=q.i*10+p.i;",
        [60, 12],
    ),
    "array member and early return": (
        "struct V { int m[3]; int n; V() : m{1, 2}, n(4) {} V(int a) : m{a, a, a} { n = a; if (a > 2) return; n = 0; } };",
        "",
        "V v; V w(input[0]); output[0]=v.m[0]+v.m[1]+v.m[2]+v.n; output[1]=w.m[2]*10+w.n;",
        [7, 33],
    ),
    "default arguments": (
        "struct V { int x; int y; V(int a = 5, int b = 6) : x(a), y(b) {} };",
        "",
        "V v; V w(1); output[0]=v.x*10+v.y; output[1]=w.x*10+w.y;",
        [56, 16],
    ),
    "friend": (
        "struct V { int x; friend V operator-(V a, V b) { V r; r.x = a.x - b.x; return r; } };",
        "",
        "V v{input[0]}; V w{1}; output[0]=(v-w).x;",
        [2],
    ),
    "unary operators and overloads": (
        "struct V { int x; V operator-() const { V r; r.x = -x; return r; } bool operator!() const { return x == 0; } int operator-(const V& o) const { return x - o.x; } };",
        "",
        "V v{input[0]}; output[0]=(-v).x; output[1]=(!v ? 1 : 0) + (v - -v);",
        [-3, 6],
    ),
    "elements of an array": (
        "struct V { int x; V(int a) : x(a + 1) {} };",
        "",
        "V v[2] = {V(1), 2}; output[0]=v[0].x*10+v[1].x;",
        [23],
    ),
    "operators on elements": (
        "struct V { int x; V& operator+=(int o) { x += o; return *this; } };",
        "",
        "V v[2]; v[1].x = 1; v[1] += 5; v[0] = v[1]; output[0] = v[0].x;",
        [6],
    ),
    "members with constructors": (
        "struct C { int re, im; C(int r, int i) : re(r), im(i) {} C operator+(const C& o) const { return C(re + o.re, im + o.im); } }; struct P { C a; C b; C sum() const { return a + b; } };",
        "",
        "P p{C(1,2), C(input[0],4)}; C c = p.sum(); output[0]=c.re; output[1]=c.im;",
        [4, 6],
    ),
}
SOURCE = """{records}
{function}
__global__ void probe(const int* input, int* output) {{
    {body}
}}
"""


def source_of(name):
    records, function, body, expected = PROGRAMS[name]
    function = function and f"__device__ {function}"
    return SOURCE.format(records=records, function=function, body=body), expected


def translate(tmp_path, source, target, suffix="cu"):
    path = tmp_path / f"program.{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl"])
@pytest.mark.parametrize("name", PROGRAMS)
def test_the_kernel_writes_what_cpp_computes(tmp_path, name, target, suffix):
    if (name, target) == ("iterator", "wgsl"):
        pytest.skip(
            "WGSL refuses a call that changes its operand in the update of a loop"
        )
    source, expected = source_of(name)
    buffers = [("i", [3, 5, 7, 0]), ("i", [0, 0])]
    written = kernel_values(tmp_path, source, target, buffers, 1, suffix=f".{suffix}")
    assert list(written[1])[: len(expected)] == expected


@pytest.mark.parametrize(
    "target", ["cuda", "hip", "opencl", "rust", "mojo", "slang", "metal"]
)
@pytest.mark.parametrize("name", PROGRAMS)
def test_the_translation_compiles(tmp_path, name, target):
    code = translate(tmp_path, source_of(name)[0], target)
    if validators.available(target):
        verdict = validators.validate(target, code, "compute")
        assert verdict.accepted, verdict.log


VECTOR = """
__device__ float3 operator+(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ float3 operator*(float3 a, float3 b) { return make_float3(a.x * b.x - 1, a.y * b.y, a.z * b.z); }
__global__ void k(float3* a) { a[0] = a[1] + a[2] * a[3]; }
"""


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_a_vector_operator_is_called_unless_it_works_on_each_component(
    tmp_path, suffix
):
    code = translate(tmp_path, VECTOR, "cgl", suffix)
    assert "(a[1] + float3_multiply(a[2], a[3]))" in code


def test_an_aggregate_constructor_stays_an_initialization(tmp_path):
    source = """struct V { float x; int n; __device__ V(float a, int b) : x(a), n(b) {} };
__global__ void k(float* a) { V v(a[0], 2); a[1] = v.x * v.n; }"""
    code = translate(tmp_path, source, "cgl")
    assert "V_make" not in code and "V(a[0], 2)" in code


@pytest.mark.parametrize(
    "records, body, reason",
    [
        (
            "struct V { int x; V& pick(V& o, int i) { if (i) return *this; return o; } };",
            "V a{1}; V b{2}; a.pick(b, input[0]).x = 4; output[0] = a.x;",
            "writes through the reference",
        ),
        (
            "struct V { int x; V operator+(int o) const { return {x + o}; } };",
            "V a{1}; V b{2}; V c = a + b;",
            "uses '\\+'",
        ),
        (
            "struct V { int x; V() : x(1) {} };",
            "V v[2]; output[0] = v[1].x;",
            "declares an array",
        ),
        (
            "struct V { int x; V(int a) : x(a * 2) {} V(const V& o) : x(o.x + 1) {} };",
            "V v(1); V w = v; output[0] = w.x;",
            "copy constructor",
        ),
    ],
)
def test_what_has_no_form_is_refused(tmp_path, records, body, reason):
    source = SOURCE.format(records=records, function="", body=body)
    with pytest.raises(ValueError, match=reason):
        translate(tmp_path, source, "cgl")


def test_a_program_without_structures_is_left_alone():
    class Program:
        structs = []
        functions = []

    assert lower_record_operators(Program(), pytest.fail) is False
    assert best_overload(RecordTypes(Program()), [], []) is None


CONVERSIONS = """
struct Q { short raw; __device__ Q(float f) : raw((short)(f * 16)) {} __device__ operator float() const { return raw / 16.0f; } };
struct Flag { int v; __device__ explicit operator bool() const { return v > 2; } };
struct Ix { int v; __device__ operator int() const { return v & 1; } };
__device__ float half_of(float x) { return x * 0.5f; }
__device__ float back(Q q) { return q; }
__global__ void k(const int* input, int* output) {
  Q q(2.5f); Flag f{input[0]}; Ix ix{input[1]}; float z = q; int a = 0;
  if (f) a += 1; for (int j = 0; j < 3 && f; ++j) a += 10; a += f ? 100 : 0; if (!f) a = -1; else if (ix) a += 1000;
  switch (ix) { case 1: a += 10000; break; default: a = 0; }
  output[0] = a; int t[2] = {4, 6}; z += q; z = z + q * 2.0f; z = fmaxf(q, z) + half_of(q) + back(q) + (float)q + float(q); z *= q;
  output[1] = (int)(z * 4) + t[ix];
}
"""


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl", "rust"])
def test_objects_convert_where_a_value_is_needed(tmp_path, target, suffix):
    """The values are those of g++ for the same functions."""
    for given, expected in (
        ([3, 5], [11131, 193]),
        ([1, 3], [9999, 193]),
        ([2, 4], [0, 191]),
    ):
        buffers = [("i", given), ("i", [0, 0])]
        written = kernel_values(
            tmp_path, CONVERSIONS, target, buffers, 1, suffix=f".{suffix}"
        )
        assert written[1] == expected


@pytest.mark.parametrize("target", ["cuda", "hip", "opencl", "mojo", "slang", "metal"])
def test_conversion_functions_compile(tmp_path, target):
    code = translate(tmp_path, CONVERSIONS, target)
    if validators.available(target):
        verdict = validators.validate(target, code, "compute")
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_an_ambiguous_conversion_is_refused(tmp_path, suffix):
    records = (
        "struct V { int x; operator int() const { return x; } "
        "operator float() const { return x; } };"
    )
    source = SOURCE.format(
        records=records, function="", body="V v{1}; output[0] = v * 2.0;"
    )
    with pytest.raises(ValueError, match="several conversion functions|conversion"):
        translate(tmp_path, source, "cgl", suffix)
