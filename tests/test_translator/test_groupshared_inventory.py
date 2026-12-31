"""Workgroup word packing only needs rewrite locations for possible views."""

import pytest

from crosstl.translator import parse
from crosstl.translator.codegen import glsl_groupshared_word_views as glsl
from crosstl.translator.codegen import hlsl_groupshared_word_views as hlsl


@pytest.mark.parametrize(
    "backend, lower",
    [
        (glsl, glsl.lower_glsl_groupshared_word_views),
        (hlsl, hlsl.lower_groupshared_word_views),
    ],
)
@pytest.mark.parametrize("shared", ["", "threadgroup uint[32] scratch;"])
def test_no_rewrite_locations_without_views(monkeypatch, backend, lower, shared):
    source = """
        shader main {
            uint plus_one(uint x) { return x + 1u; }
            compute {
                void main(RWStructuredBuffer<uint> result @buffer(0)) {
                    SHARED
                    buffer_store(result, 0, plus_one(3u));
                }
            }
        }
    """
    program = parse(source.replace("SHARED", shared))

    def unexpected_walk(function):
        pytest.fail("A small array with no view needs no rewrite locations")

    monkeypatch.setattr(backend, "_sites", unexpected_walk)
    assert lower(program) is program
