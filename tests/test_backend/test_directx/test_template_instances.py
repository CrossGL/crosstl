"""HLSL 2021 templates that CrossGL generics cannot express are instantiated by the importer."""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.backend.import_refusals import DirectXImportRefused

SHADER = """
RWStructuredBuffer<float> o : register(u0);
RWStructuredBuffer<uint> u : register(u1);
{declarations}
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {{ {body} }}
"""

PROGRAMS = {
    "alias-templates": (
        "template<typename T, int N> using VN = vector<T, N>; template<typename T> using M2 = matrix<T, 2, 2>;"
        "template<typename T, int N> using Arr = T[N];",
        "VN<float, 3> v = {1, 2, 3}; M2<float> m = {1, 2, 3, 4}; Arr<float, 2> a = {5, 6};"
        "o[0] = v.z + m[1][0] + a[1];",
        ["float3 v", "float2x2 m", "float a[2]"],
    ),
    "vector-and-matrix-sizes": (
        "template<typename T, int N> T sum(vector<T, N> v) { T s = (T)0; for (int i = 0; i < N; i++) s += v[i];"
        " return s; }"
        "template<typename T, int R, int C> T last(matrix<T, R, C> m) { return m[R - 1][C - 1]; }",
        "o[0] = sum<float, 3>(float3(1, 2, 3)) + sum(float2(1, 2) * 2); u[0] = sum(uint4(1, 2, 3, 4));"
        "o[1] = last((float2x3)4);",
        [
            "float sum_float_3(float3 v)",
            "uint sum_uint_4(uint4 v)",
            "float last_float_2_3(",
        ],
    ),
    "static-members": (
        "template<typename T> struct P { T a; static P<T> make(T x) { P<T> p; p.a = x; return p; }"
        " P operator+(P r) { return make(a + r.a); } };"
        "template<int N> struct K { static const int value = N * 2; };",
        "P<float> p = P<float>::make(3) + P<float>::make(4); o[0] = p.a; u[0] = K<3>::value;",
        ["struct P_float"],
    ),
    "policies": (
        "struct Add { static uint id() { return 0; } static uint apply(uint a, uint b) { return a + b; } };"
        "struct Mul { static uint id() { return 1; } static uint apply(uint a, uint b) { return a * b; } };"
        "template<typename Op, int N> uint reduce(uint a[N]) { uint r = Op::id();"
        " for (int i = 0; i < N; i++) r = Op::apply(r, a[i]); return r; }",
        "uint a[3] = {2, 3, 4}; u[0] = reduce<Add, 3>(a); u[1] = reduce<Mul>(a);",
        ["reduce_Add_3(a)", "reduce_Mul_3(a)"],
    ),
    "partial-specializations": (
        "template<typename T> struct Size { static const uint n = 1; };"
        "template<typename T, int N> struct Size<vector<T, N> > { static const uint n = N; };"
        "template<typename T> struct Size<vector<T, 2> > { static const uint n = 20; };"
        "template<typename T> uint size(T v) { return Size<T>::n; }",
        "u[0] = size(1.0f); u[1] = size(float2(1, 2)); u[2] = size(uint3(1, 2, 3));",
        ["size_uint3(uint3 v)"],
    ),
    "recursion": (
        "template<int N> struct F { enum { value = N * F<N - 1>::value }; };"
        "template<> struct F<0> { enum { value = 1 }; };",
        "u[0] = F<5>::value;",
        [],
    ),
    "member-types": (
        "template<typename T> struct Wide { using type = float; };"
        "template<> struct Wide<uint> { using type = uint2; };"
        "template<typename T> struct H { using E = typename Wide<T>::type; E e; E get() { E k = e; return k; } };",
        "H<uint> h; h.e = uint2(3, 4); u[0] = h.get().y; Wide<float>::type z = 2; o[0] = z;",
        ["uint2 e;"],
    ),
    "member-function-templates": (
        "template<typename T> struct A { T x; template<typename U> U as(U k) { return (U)x + k; } };",
        "A<float> a; a.x = 2.7; u[0] = a.as<uint>(1); o[0] = a.as(1.5f);",
        ["uint A_float_as_uint(", "float A_float_as_float("],
    ),
    "bases": (
        "template<typename T> struct B { T x; T twice() { return x + x; } };"
        "template<typename T, int N> struct D : B<T> { T y[N]; T all() { T s = this.twice();"
        " for (int i = 0; i < N; i++) s += y[i]; return s; } };",
        "D<uint, 2> d; d.x = 4; d.y[0] = 1; d.y[1] = 2; u[0] = d.all();",
        ["struct D_uint_2"],
    ),
    "specializations-of-a-declaration": (
        "template<typename T> T one(); template<> float one<float>() { return 1.5; }"
        "template<> uint one<uint>() { return 3; }",
        "o[0] = one<float>(); u[0] = one<uint>();",
        ["float one_float()", "uint one_uint()"],
    ),
    "value-expressions": (
        "static const int G = 7; template<typename T, int N> struct A { T a[N]; };"
        "template<int N, bool B> struct Q { static int get() { return B ? N : -N; } };",
        "A<int, G - 4> x; x.a[2] = 5; u[0] = x.a[2] + Q<-4, (5 > 3)>::get() + Q<7, false>::get();",
        ["int a[3];"],
    ),
    "overloads-and-namespaces": (
        "namespace m { uint k(float a) { return 1; } template<typename T, int N> uint k(vector<T, N> a) { return N; }"
        " template<typename T, int N, int M> uint k(matrix<T, N, M> a) { return N * 10 + M; } }",
        "u[0] = m::k(1.0f); u[1] = m::k(float2(1, 2)); u[2] = m::k((float3x2)1);",
        [],
    ),
    "aliases-in-nested-structures": (
        "struct Outer { using Real = float; Real r; struct Inner { using Word = uint; Word w; } inner; };"
        " typedef struct { using Half = int; Half h; } Other;",
        "Outer o; o.r = 2; o.inner.w = 3; Other q; q.h = 4; u[0] = o.inner.w + (uint)o.r + q.h;",
        [],
    ),
    "resources": (
        "template<typename T> struct Item { T x; T y; static Item<T> unit() { Item<T> a; a.x = (T)1; a.y = (T)2;"
        " return a; } };"
        "RWStructuredBuffer<Item<uint> > items : register(u2);"
        "template<typename T> void put(RWStructuredBuffer<Item<T> > b, uint i, Item<T> v) { b[i] = v; }",
        "put(items, 1, Item<uint>::unit()); u[0] = items[1].y;",
        ["RWStructuredBuffer<Item_uint> items"],
    ),
}


def _write(tmp_path, declarations, body):
    path = tmp_path / "shader.hlsl"
    path.write_text(SHADER.format(declarations=declarations, body=body))
    return path


@pytest.mark.parametrize("name", PROGRAMS)
def test_instances_are_named_after_their_arguments(tmp_path, name):
    declarations, body, expected = PROGRAMS[name]
    path = _write(tmp_path, declarations, body)

    output = crosstl.translate(str(path), backend="directx", format_output=False)

    for text in expected:
        assert text in output


def _stores(dxc, path, entry):
    """The values the shader stores, as DXC folds them."""
    command = [dxc, "-HV", "2021", "-T", "cs_6_6", "-E", entry, str(path)]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    stores = re.findall(
        r"call void @dx\.op\.\w*[bB]ufferStore\.\w+\(([^)]*)\)", result.stdout
    )
    # The handle's number depends on the order of the declarations.
    return sorted(re.sub(r"%dx\.types\.Handle %\w+", "", store) for store in stores)


@pytest.mark.parametrize("name", PROGRAMS)
def test_instances_store_what_the_source_stores(tmp_path, name):
    dxc = shutil.which("dxc")
    if dxc is None:
        pytest.skip("dxc is not installed")
    path = _write(tmp_path, *PROGRAMS[name][:2])
    output = tmp_path / "out.hlsl"
    output.write_text(
        crosstl.translate(str(path), backend="directx", format_output=False)
    )

    assert _stores(dxc, output, "CSMain") == _stores(dxc, path, "main")


@pytest.mark.parametrize(
    ("declarations", "body", "reason"),
    [
        (
            "template<typename T, int N> T first(vector<T, N> v); ",
            "o[0] = first(float2(1, 2));",
            "'first' has no definition for <float, 2>",
        ),
        (
            "template<typename T, int N> vector<T, N> splat(float v) { return (vector<T, N>)v; }",
            "o[0] = splat(1.0f).x;",
            "call of function template 'splat' does not determine its template arguments",
        ),
        (
            "template<typename T> using V2 = vector<T, 2>; template<typename T, typename U> struct P { V2<T> a; U b; };",
            "P<float> p; o[0] = p.a.x;",
            "'P' is used without all its arguments",
        ),
    ],
)
def test_uses_that_select_no_instance_are_refused(tmp_path, declarations, body, reason):
    path = _write(tmp_path, declarations, body)

    with pytest.raises(DirectXImportRefused, match=reason):
        crosstl.translate(str(path), backend="cgl")


def test_methods_are_called_through_a_type_alias(tmp_path):
    path = _write(
        tmp_path,
        "struct V { float3 v; V twice() { V q; q.v = v * 2; return q; } float x() { return v.x; } };"
        "typedef V W; using X = W; RWStructuredBuffer<X> items : register(u2);",
        "W a; a.v = 1; X b[2]; b[1] = a; o[0] = a.twice().x() + b[1].twice().twice().x() + items[1].twice().x();",
    )

    output = crosstl.translate(str(path), backend="cgl")

    assert "V_x(V_twice(a)) + V_x(V_twice(V_twice(b[1])))" in output
    assert "V_x(V_twice(items[1]))" in output


def test_a_method_assigns_whole_elements_of_array_members(tmp_path):
    # The element was taken for the array's element type's component, and ``v`` was truncated to ``v.x``.
    path = _write(
        tmp_path,
        "struct S { float2 a[4]; float2x2 m[2]; void set(int i, float2 v) { a[i] = v; m[i][1] = v;"
        " m[1][0][i] = v.y; } };",
        "S s; s.set(1, float2(1, 2)); o[0] = s.a[1].y + s.m[1][1].y + s.m[1][0].y;",
    )

    output = crosstl.translate(str(path), backend="cgl")

    assert "__this.a[i] = v;" in output
    assert "transpose(__this.m)" not in output
