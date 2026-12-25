"""Which refusals of a generator are worth a second translation, with the pointers of the program written on words."""

import importlib

import pytest

import crosstl
from crosstl.translator.semantics.word_view_fallback import generate_or_view_words

NARROWED = """#include <cuda_fp16.h>
__global__ void narrow(double *in, __half *out, int *words) {
    out[0] = __half(in[0]);
    float *floats = reinterpret_cast<float *>(words);
    floats[1] = 2.0f;
}
"""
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


def test_a_refused_half_is_not_translated_again(translations, tmp_path):
    with pytest.raises(ValueError, match="double-to-half conversion"):
        _translate(tmp_path, NARROWED, ".cu")
    assert len(translations) == 1
