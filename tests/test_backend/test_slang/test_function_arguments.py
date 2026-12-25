"""Slang functions that take functions: ``IFunc<R, A>``, ``functype`` and function expressions as arguments.

The expected values are those the SPIR-V of Slang's own compiler gives.
"""

import pytest

import crosstl
from crosstl.backend.import_refusals import SlangImportRefused
from tests.test_translator.test_memory_views import _results

FUNCTIONS = """struct Adder : IFunc<int, int, int> { int bias; int operator()(int a, int b) { return a + b + bias; } }
int twice(int x) { return 2 * x; }
int apply<F : IFunc<int, int>>(F f, int x) { return f(x) + 1; }
int high(functype (int) -> int f, int x) { return f(f(x)); }
T both<T>(IFunc<T, T, T> op, T a, T b) { return op(op(a, b), b); }
R mapped<R, A, F : IFunc<R, A>>(F f, A a) { return f(a); }
int nested<F : IFunc<int, int>>(F f, int x) { return apply(f, x) * 10 + high(twice, x); }
RWStructuredBuffer<int> o;
[shader("compute")][numthreads(1,1,1)] void main(uint3 t : SV_DispatchThreadID) {
  int c = 3 + int(t.x); int d = 7;
  let g = (int y) => y * c;
  c = 100;
  o[0] = apply(g, 5); o[1] = apply((int y) => y - d, 5); o[2] = high(twice, 3);
  Adder a = { 10 }; o[3] = both(a, 1, 2); o[4] = int(both((float x, float y) => x * y, 1.5, 2.0));
  o[5] = mapped((int x) => x * 3, 14); o[6] = nested(g, 2); o[7] = nested((int k) => { int s = 0; for (int i = 0; i < k; i++) { if (i == 1) continue; s += i + d; } return s; }, 4);
  o[8] = g(2);
}
"""

METHODS_AND_ALIASES = """interface IOp { int run(int x); }
struct Scale : IOp { int k; int run(int x) { int j = 1; return use((int q) => k * x + j * q) - 9; }
  int fold(IFunc<int, int, int> f, int n) { int r = k; for (int i = 0; i < n; i++) r = f(r, i); return r; } }
void each3(IFunc<void, int> f) { f(1); f(2); f(3); }
void fill<F : IFunc<float2, float2>>(F f, inout float2 v) { v = f(v); }
T pick<T, let N : int>(IFunc<bool, T> f, T values[N], T other) { for (int i = 0; i < N; i++) if (f(values[i])) return values[i]; return other; }
int twice(int x) { return 2 * x; }
int plain(int a, int b) { return a - b; }
int kind(functype(int) -> int f) { return f(1); }
int kind(int v) { return 2 * v; }
typealias Unary = IFunc<int, int>;
int use(Unary f) { return f(9); }
RWStructuredBuffer<int> o;
static int seed = 4;
[shader("compute")][numthreads(1,1,1)] void main(uint3 t : SV_DispatchThreadID) {
  Scale s = { 2 };
  o[0] = s.fold((int a, int b) => a * 3 + b, 3);
  o[1] = s.fold((int a, int b) => plain(a, b), 4);
  float2 v = float2(1, 2); float2 w = float2(3, 4);
  fill((float2 q) => q * w + v, v); o[2] = int(v.x); o[3] = int(v.y);
  int a[3] = { 1, 5, 7 }; int lim = 4 + int(t.x);
  o[4] = pick((int q) => q > lim, a, -1);
  o[5] = use((int q) => s.run(q));
  o[6] = use((int q) => q + seed);
  each3((int q) => { o[8 + q] = q * lim; });
  let get = () => 42; o[14] = get() + kind(twice); o[15] = kind(30);
  if (use((int q) => q / 3) == 3) o[7] = 1;
  for (int i = 0; i < 2; i++) o[12 + i] = use((int q) => q + i);
}
"""

VALUES = {
    "functions": (FUNCTIONS, [16, -1, 12, 25, 6, 42, 78, 286, 6]),
    "methods": (
        METHODS_AND_ALIASES,
        [59, -4, 4, 10, 5, 18, 13, 1, None, 4, 8, 12, 9, 10, 44, 60],
    ),
}


@pytest.mark.parametrize("target", ["spirv", "wgsl", "opengl", "directx", "slang"])
@pytest.mark.parametrize("name", VALUES)
def test_passed_functions_match_slangc(tmp_path, name, target):
    program, expected = VALUES[name]
    words, *_ = _results(tmp_path, target, program, ".slang", [[0] * 16])
    values = [word - (word >> 31 << 32) for word in words]
    assert [
        None if wanted is None else value for value, wanted in zip(values, expected)
    ] == expected


ENTRY = """RWStructuredBuffer<int> o;
int apply(IFunc<int, int> f, int x) { return f(x); }
int twice(int x) { return 2 * x; }
int twice(uint x) { return 3 * int(x); }
struct S { int k; int run() { return apply((int x) => x * this.k, 2); } }
[shader("compute")][numthreads(1, 1, 1)] void main() { BODY }
"""


@pytest.mark.parametrize(
    "body, reason",
    [
        ("S s = { 1 }; o[0] = s.run();", "that names its object"),
        ("o[0] = apply(twice, 1);", "the overloaded function 'twice'"),
        ("o[0] = apply((int x, int y) => x, 1);", "generic arguments"),
    ],
)
def test_functions_without_a_translation_are_refused(tmp_path, body, reason):
    source = tmp_path / "functions.slang"
    text = ENTRY.replace("BODY", body)
    if "s.run" not in body:
        text = "\n".join(line for line in text.splitlines() if "struct S" not in line)
    source.write_text(text)
    with pytest.raises(SlangImportRefused, match=reason):
        crosstl.translate(str(source), backend="cgl")
