"""Which refusals of a generator are worth a second translation, with the pointers of the program written on words."""

import importlib

import pytest

import crosstl
from crosstl.translator.ast import ShaderNode
from crosstl.translator.codegen.directx_values import (
    DirectXContextualConversionError,
    DirectXPrivatePointerParameterError,
)
from crosstl.translator.codegen.resource_array_bounds import (
    ResourceArrayIndexUnboundedError,
)
from crosstl.translator.semantics.memory_pointers import WORD_VIEWS
from crosstl.translator.semantics.word_view_fallback import generate_or_view_words

CHOSEN = """
kernel void walk(global float *a, global float *b, global float *out, int n) {
    global float *p = n > 3 ? a : b;
    global int *q = (global int *)p;
    out[0] = (float)q[n];
}
"""


@pytest.fixture
def translations(monkeypatch):
    """The programs that the generator was given."""
    given = []

    def counted(program, generate, reimport):
        def run(tree):
            given.append(tree)
            return generate(tree)

        return generate_or_view_words(program, run, reimport)

    module = importlib.import_module("crosstl._crosstl")
    monkeypatch.setattr(module, "generate_or_view_words", counted)
    return given


def _translate(tmp_path, source, suffix):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="directx", format_output=False)


def test_a_refused_pointer_is_translated_again(translations, tmp_path):
    assert "cgl_load_int_a_or_b(" in _translate(tmp_path, CHOSEN, ".cl")
    assert len(translations) == 2


def test_a_refused_half_is_not_translated_again():
    def generate(_program):
        raise DirectXContextualConversionError(
            "no form", source_type="double", target_type="half", reason="half-shadowed"
        )

    program = ShaderNode("k", None)
    program.annotations[WORD_VIEWS] = False
    with pytest.raises(DirectXContextualConversionError):
        generate_or_view_words(program, generate, lambda: pytest.fail("imported"))


UNTYPED = """
__device__ bool aligned(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0; }
__device__ bool both(const float* a, const void* b) { return aligned(a) && aligned(b); }
extern "C" __global__ void k(const float* in, float* out) {
  int i = threadIdx.x;
  if (CONDITION) out[i] = in[i];
}
"""


@pytest.mark.parametrize("target", ["directx", "opengl"])
@pytest.mark.parametrize(
    "condition, words",
    [("aligned(in)", True), ("both(in, out)", True), ("i > 2", False)],
)
def test_a_pointer_passed_without_its_type_takes_words_at_once(
    translations, tmp_path, target, condition, words
):
    path = tmp_path / "k.cu"
    path.write_text(UNTYPED.replace("CONDITION", condition))
    crosstl.translate(str(path), backend=target, format_output=False)
    assert [tree.annotations.get(WORD_VIEWS) for tree in translations] == [words]


# PyTorch's indexing reports an index out of range, which only the second form can write.
TABLES = """#include <metal_stdlib>
using namespace metal;
struct Messages { atomic<uint> count; uint line[4]; };
struct Table { device const int* at; };
static void report(device Messages* msgs, constant const char* text, int line) {
  const auto idx = atomic_fetch_add_explicit(&msgs->count, 1, memory_order_relaxed);
  if (idx < 4) { msgs->line[idx] = line + text[0]; }
}
uint find(constant Table* tables, constant Table* others, constant int* sizes, uint n, uint o, thread bool& error, device Messages* errors) {
  uint rc = 0;
  for (uint i = 0; i < n; i++) {
    auto idx = tables[i].at[o] + others[i].at[o];
    if (idx < 0) { report(errors, "negative", i); error = true; break; }
    rc += idx * sizes[i];
  }
  return rc;
}
kernel void k(device int* out [[buffer(0)]], constant Table* tables [[buffer(1)]], constant Table* others [[buffer(5)]], constant int* sizes [[buffer(2)]], constant uint& n [[buffer(3)]], device Messages* errors [[buffer(4)]],
              uint i [[thread_position_in_grid]]) {
  bool error = false;
  auto rc = find(tables, others, sizes, n, i, error, errors);
  if (error) { out[i] = 0; return; }
  out[i] = rc;
}
"""


def test_the_missing_lengths_of_arrays_of_buffers_are_the_reported_refusal(
    translations, tmp_path
):
    path = tmp_path / "k.metal"
    path.write_text(TABLES)
    with pytest.raises(
        ResourceArrayIndexUnboundedError, match="unsized resource array"
    ):
        crosstl.translate(str(path), backend="opengl", format_output=False)
    assert len(translations) == 2


@pytest.mark.parametrize(
    ("reason", "reported"),
    [
        ("view-out-of-bounds", "requires elements 0 through 27"),
        ("unprovable-view-offset", "needs a range"),
    ],
)
def test_a_pointer_that_leaves_its_array_is_the_reported_refusal(reason, reported):
    """One kernel of a file needs the second form, and another one reads past its own array."""
    first = DirectXPrivatePointerParameterError("a copy needs a range", reason="copy")
    second = DirectXPrivatePointerParameterError(
        "'total.x' requires elements 0 through 27", reason=reason
    )
    program, again = ShaderNode("k", None), ShaderNode("k", None)
    program.annotations[WORD_VIEWS] = False

    def generate(tree):
        raise first if tree is program else second

    with pytest.raises(DirectXPrivatePointerParameterError, match=reported):
        generate_or_view_words(program, generate, lambda: again)


HELD = """#include <metal_stdlib>
using namespace metal;
struct Row { const device float* at; device float* out; };
kernel void first(const device float* a [[buffer(0)]], device float* out [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
  Row row{a + 1, out};
  row.out[i] = row.at[i];
}
kernel void second(const device float* a [[buffer(0)]], device float* out [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
  Row row{a, out + 2};
  row.out[i] = row.at[i];
}
"""


@pytest.mark.parametrize(
    "source, words",
    [(HELD, [True]), (HELD[: HELD.index("kernel void second")], [False])],
    ids=["two-kernels", "one-kernel"],
)
def test_pointers_in_structures_of_several_kernels_take_words_at_once(
    translations, tmp_path, source, words
):
    """HLSL output writes such pointers itself for one kernel only, so the first form of two would be refused."""
    output = _translate(tmp_path, source, ".metal")
    assert [tree.annotations.get(WORD_VIEWS) for tree in translations] == words
    assert "void first(" in output or "CSMain" in output


@pytest.mark.parametrize("target", ["directx", "opengl"])
def test_generated_union_lane_views_take_words_at_once(translations, tmp_path, target):
    path = tmp_path / "write.cu"
    path.write_text("""
        union Bits { unsigned word; unsigned short halves[2]; };
        __global__ void write_lanes(Bits *out) {
            unsigned i = threadIdx.x;
            out[i / 2].halves[i & 1] = (unsigned short)i;
        }
    """)
    crosstl.translate(str(path), backend=target, format_output=False)
    assert [tree.annotations.get(WORD_VIEWS) for tree in translations] == [True]
