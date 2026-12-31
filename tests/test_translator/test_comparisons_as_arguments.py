"""``f(a < b, c > (d))`` passes two comparisons where ``a`` is a variable, and calls a template where it names one."""

import pytest

import crosstl
from crosstl.translator.declared_values import names_a_value
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

BODY = """
    int a = o[0], b = o[1], c = o[2]; int d = o[3];
    float2 q = float2(a, b); float2 r = float2(c, d);
    Range p; p.low = q; p.length = 2.0;
    o[4] = both(a < b, c > (d));
    o[5] = both(q.x < r.x, q.y > (r.y - 2.0));
    o[6] = both(p.length < q.x, p.low.y > (q.x));
    bool2 m = bool2(a < d, b > (c - 1));
    o[7] = both(m.x, m.y);
"""
HELPERS = """
struct Range { float2 low; float length; };
int both(bool x, bool y) { return (x ? 1 : 0) + (y ? 2 : 0); }
"""
HLSL = f"""
RWStructuredBuffer<int> o : register(u1);
{HELPERS}
template<typename T, typename U> T pick(T x, U y) {{ return x; }}
[numthreads(1, 1, 1)] void main() {{
{BODY}
    o[8] = pick<int, float>(b, q.y) + int(vector<float, 2>(3, 4).y);
}}
"""
SLANG = f"""
[[vk::binding(0)]] RWStructuredBuffer<int> o;
{HELPERS}
T pick<T, U>(T x, U y) {{ return x; }}
[shader("compute")] [numthreads(1, 1, 1)] void main() {{
{BODY}
    o[8] = pick<int, float>(b, q.y) + int(vector<float, 2>(3, 4).y);
}}
"""
CROSSGL = f"""
shader Comparisons {{
    RWStructuredBuffer<int> o;
    {HELPERS}
    generic<T, U> T pick(T x, U y) {{ return x; }}
    compute {{
        void main() {{
{BODY.replace("int a = o[0], b = o[1], c = o[2];", "int a = o[0]; int b = o[1]; int c = o[2];")}
            o[8] = pick<int, float>(b, q.y) + 4;
        }}
    }}
}}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize(
    "suffix, source", [(".hlsl", HLSL), (".slang", SLANG), (".cgl", CROSSGL)]
)
def test_comparisons_and_templates_give_the_values_of_the_source(
    tmp_path, target, suffix, source
):
    a, b, c, d = 3, 5, 4, 7
    (values,) = kernel_values(
        tmp_path,
        source,
        target,
        [("i", [a, b, c, d] + [0] * 6)],
        1,
        suffix=suffix,
        dx_layout=target == "directx",
    )
    both = [
        (a < b) + 2 * (c > d),
        (a < c) + 2 * (b > d - 2),
        (2 < a) + 2 * (b > a),
        (a < d) + 2 * (b > c - 1),
    ]
    assert values[4:] == [*both, b + 4, 0]


def test_a_template_with_the_name_of_a_variable_elsewhere_is_called(tmp_path):
    path = tmp_path / "names.hlsl"
    path.write_text("""
RWStructuredBuffer<int> o;
int other(int pick) { return pick + 1; }
template<typename T, typename U> T pick(U x) { return T(x); }
[numthreads(1, 1, 1)] void main() { o[0] = pick<int, float>(1.5) + other(2); }
""")
    assert "pick" in crosstl.translate(str(path), backend="directx")


@pytest.mark.parametrize(
    "text, expected",
    [
        ("int f ( 1 , 2 ) , a = 1 ; g ( @ a < b", True),
        ("void m ( vector < float , 2 > v , int a ) { g ( @ a < b", True),
        ("void m ( int a ) : SV_Target { } void n ( ) { g ( @ a < b", False),
        ("for ( int i = 0 , n = 5 ; i < 3 ; ) { g ( @ n < b", True),
        ("for ( int n = 5 ; ; ) { } g ( @ n < b", False),
        ("vector < float , 2 > v = x ; g ( @ v < b", True),
        ("struct Foo ; g ( @ Foo < b", False),
        ("return a ; g ( @ a < b", False),
        ("func h ( a : int ) { g ( @ a < b", True),
        ("let a : int = 1 , q = 2 ; g ( @ q < b", True),
        ("int [ 3 ] a ; g ( @ a < b", True),
        ("float * a ; g ( @ a < b", True),
        ("g ( v . @ xy < b", True),
        ("struct S { float size ; } ; g ( s . @ size < b", True),
        ("g ( buffer . @ Load < b", False),
        ("g ( @ vector < float", False),
    ],
)
def test_declarations_are_found_in_the_tokens(text, expected):
    before, after = text.split("@ ")
    tokens = [("TEXT", word) for word in (before + after).split()]
    assert names_a_value(tokens, len(before.split())) is expected
