"""Which refusals of a generator are worth a second translation, with the pointers of the program written on words."""

import importlib

import pytest

import crosstl
from crosstl.translator.ast import ShaderNode
from crosstl.translator.codegen.directx_values import DirectXContextualConversionError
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
