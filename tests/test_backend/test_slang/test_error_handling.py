"""Slang's ``throws``, ``try``, ``throw``, ``do { } catch`` and ``defer`` in languages without them.

The expected values are those the SPIR-V of Slang's own compiler gives on the same buffers.
"""

import struct

import pytest

import crosstl
from crosstl.backend.import_refusals import SlangImportRefused
from tests.test_translator.test_memory_views import _results

ERRORS = """enum ErrA { Bad = 3, Worse = 5 }
enum ErrB { Odd = 7 }
RWStructuredBuffer<int> o;
static int count = 0;
int a(int n) throws ErrA { count++; if (n > 6) throw ErrA.Worse; if (n > 4) throw ErrA.Bad; return n * 2; }
int b(int n) throws ErrB { count += 10; if (n % 2 == 1) throw ErrB.Odd; return n + 100; }
void c(int n) throws ErrA { if (n == 2) throw ErrA.Bad; count += 1000; }
int through(int n) throws ErrA { let x = try a(n) + 1; try c(n); return x; }
T twice<T : IInteger>(T v) throws ErrA { if (v > T(5)) throw ErrA.Worse; return v + v; }
struct S { int k; int m(int n) throws ErrB { if (n == k) throw ErrB.Odd; return n - k; } [mutating] void set(int n) throws ErrA { if (n > 5) throw ErrA.Bad; k = n; } }
int run(int n) {
  do { return try a(n) + count + try b(n); }
  catch (e: ErrA) { return -int(e); }
  catch (ErrB e) { return -int(e) * 10; }
}
int loops(int n) {
  int s = 0;
  for (int i = 0; i < 9; i++) {
    defer { s += 1; }
    do {
      if (i == n) continue;
      for (int j = 0; j < 3; j++) { s += try a(i + j) * 10; }
      switch (i) { case 6: break; default: s += 5; }
      if (i == 7) break;
    } catch (e: ErrA) { s += 10000 * int(e); if (e == ErrA.Worse) break; }
  }
  return s;
}
int deferred(int n) { int s = n; defer { count += s; s = 0; } { defer count += 7; if (n > 3) return s * 3; s++; } return s; }
[shader("compute")][numthreads(1,1,1)] void main(uint3 t : SV_DispatchThreadID) {
  for (int i = 0; i < 9; i++) o[i] = run(i);
  for (int i = 0; i < 9; i++) o[10 + i] = loops(i);
  S s = {4};
  for (int i = 0; i < 9; i++) { int r = 0; do { do { r = try through(i); r += try twice<int>(i); try s.set(i); r += try s.m(i + (i == 3 ? 1 : 0)) * 100; } catch (e: ErrB) { r = 77; } } catch { r = -r - 1; } o[20 + i] = r; }
  o[30] = count;
  for (int i = 0; i < 9; i++) o[31 + i] = deferred(i);
  o[40] = count;
  if (count > 0) { do { if (try a(2) == 4) o[41] = 1; else if (try a(9) == 1) o[41] = 2; } catch { } }
}
"""

ERROR_VALUES = [
    101,
    -70,
    129,
    -70,
    157,
    -3,
    -3,
    -5,
    -5,
    0,
    170538,
    170478,
    170418,
    140463,
    140523,
    140603,
    140603,
    170604,
    170603,
    0,
    77,
    77,
    -1,
    113,
    77,
    -1,
    -1,
    -1,
    -1,
    0,
    4205,
    1,
    2,
    3,
    4,
    12,
    15,
    18,
    21,
    24,
    4308,
    1,
]

DEFERS = """RWStructuredBuffer<int> o;
[shader("compute")][numthreads(1, 1, 1)] void main() {
    for (int i = 0; i < 3; i++) { defer { o[0] += 1; } if (i == 1) break; o[1] += 1; }
    for (int i = 0; i < 3; i++) { defer { o[2] += 1; } if (i == 1) continue; o[3] += 1; }
    outer: for (int i = 0; i < 3; i++) {
        defer o[4] += 1;
        for (int j = 0; j < 3; j++) { defer { o[5] += 1; o[6] = o[6] * 10 + 1; } defer o[6] = o[6] * 10 + 2; if (i + j == 2) break outer; }
    }
}
"""

DEFER_VALUES = [2, 1, 3, 2, 1, 3, 212121]


@pytest.mark.parametrize("target", ["spirv", "wgsl", "opengl", "directx"])
@pytest.mark.parametrize(
    "source, expected", [(ERRORS, ERROR_VALUES), (DEFERS, DEFER_VALUES)]
)
def test_errors_and_defers_match_slangc(tmp_path, target, source, expected):
    words, *_ = _results(tmp_path, target, source, ".slang", [[0] * 64])
    values = struct.unpack(f"<{len(words)}i", struct.pack(f"<{len(words)}I", *words))
    assert list(values[: len(expected)]) == expected


@pytest.mark.parametrize("target", ["metal", "slang", "cuda", "hip", "cgl"])
def test_errors_translate(tmp_path, target):
    source = tmp_path / "errors.slang"
    source.write_text(ERRORS)
    text = crosstl.translate(str(source), backend=target, format_output=False)
    assert "failed" in text and "throw" not in text and "catch" not in text


SIGNATURES = """enum E { Bad }
int f(int a) throws E { if (a > 3) throw E.Bad; return a; }
RWStructuredBuffer<int> o;
"""


@pytest.mark.parametrize(
    "body, message",
    [
        ("while (try f(o[0]) > 1) { }", "condition or update of a loop"),
        ("o[0] = o[1] > 0 && try f(1) > 0 ? 1 : 0;", "runs only for some values"),
        ("defer { throw E.Bad; }", "throws or catches"),
        ("int x = try f(1);", "no handler or 'throws' clause"),
        ("for (int i = 0; i < 2; i++) { defer { break; } }", "leaves its scope"),
        ("int x = 1; defer { o[0] = x; } { int x = 2; return; }", "declares again"),
    ],
)
def test_what_cannot_be_moved_is_refused(tmp_path, body, message):
    source = tmp_path / "refused.slang"
    source.write_text(
        SIGNATURES
        + '[shader("compute")][numthreads(1, 1, 1)] void main() { '
        + body
        + " }"
    )
    with pytest.raises(SlangImportRefused, match=message):
        crosstl.translate(str(source), backend="cgl")


def test_the_words_stay_names(tmp_path):
    source = tmp_path / "names.slang"
    source.write_text(
        "RWStructuredBuffer<int> o;\nint try_(int a) { return a; }\n"
        '[shader("compute")][numthreads(1, 1, 1)] void main() '
        "{ int throws = 1; int catch = 2; o[0] = try_(throws + catch); }"
    )
    assert "throws" in crosstl.translate(str(source), backend="cgl")
