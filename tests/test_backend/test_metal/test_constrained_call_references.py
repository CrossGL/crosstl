"""Only functions that call a constrained template have the types of their variables read."""

import re
from types import SimpleNamespace

import crosstl
from crosstl.backend.Metal.constrained_call_references import spans_without_calls
from crosstl.backend.Metal.preprocessor import MetalPreprocessor

CODE = "T{aa} f{bb} g{c!} S{ I{ii} m{dd} } h{ee}"


def span(text):
    start = CODE.index(text)
    return start, start + len(text)


def test_bodies_without_calls_are_left_out():
    calls = [SimpleNamespace(span=span("c!"))]
    structs = [
        SimpleNamespace(span=span("I{ii}")),
        SimpleNamespace(span=span("S{ I{ii} m{dd} }")),
    ]
    bodies = [span(text) for text in ("{bb}", "{c!}", "{dd}", "{ee}")]
    unread = spans_without_calls(calls, bodies, [span("{aa}")], structs)
    # The body of a method stays, also after a nested structure.
    assert [CODE[start:end] for start, end in unread] == ["{aa}", "{bb}", "{ee}"]


LIBRARY = """
#include <metal_stdlib>
using namespace metal;
template <typename T, enable_if_t<is_floating_point_v<T>, bool> = true>
T half_of(T x) { return x / 2; }
template <typename T, enable_if_t<is_integral_v<T>, bool> = true>
T half_of(T x) { return x >> 1; }
"""
KERNEL = """
struct Pair { float a; int b; float sum() const { float s = a; return half_of(s) + half_of(b); } };
kernel void k(device const float* a [[buffer(0)]], device float* o [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
  float x = a[i];
  int n = int(x) + 1;
  Pair pair{x, n};
  o[i] = half_of(x) + float(half_of(n)) + pair.sum();
}
"""


def helpers(count):
    return "".join(
        f"float helper{i}(float x, int n) {{ int s = n + {i}; return x * s; }}\n"
        for i in range(count)
    )


def test_other_functions_of_a_library_are_not_read(monkeypatch):
    """The bodies that take part in the types do not grow with the helpers that call no such template."""
    read = []
    context = MetalPreprocessor._reachability_type_context

    def recorded(self, code, excluded, *arguments):
        kept = list(code)
        for start, end in excluded:
            kept[start:end] = " " * (end - start)
        read.append(len(re.findall(r"\\bint s\\b", "".join(kept))))
        return context(self, code, excluded, *arguments)

    monkeypatch.setattr(MetalPreprocessor, "_reachability_type_context", recorded)
    code = MetalPreprocessor().preprocess(LIBRARY + helpers(40) + KERNEL)
    assert read and "half_of" in code
    assert min(read) == 0


def test_the_output_does_not_depend_on_them(tmp_path):
    texts = []
    for name, extra in (("a", ""), ("b", helpers(3))):
        path = tmp_path / f"{name}.metal"
        path.write_text(LIBRARY + extra + KERNEL)
        texts.append(
            crosstl.translate(str(path), backend="opengl", format_output=False)
        )
    kernels = [text[text.index("void main") :] for text in texts]
    assert kernels[0] == kernels[1]
    assert "half_of" in kernels[0]
