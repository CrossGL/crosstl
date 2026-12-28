"""The words read before the first pass, which decide whether the passes for a construct run at all."""

import pytest

from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from crosstl.translator.semantics import RuleReport
from crosstl.translator.semantics.program_words import (
    ATOMIC_WORDS,
    TEXTURE_WORDS,
    WAVE_WORDS,
    program_words,
)


def _words(body, globals_="", stage="compute"):
    source = f"""
    shader words {{
        {globals_}
        {stage} {{
            layout(local_size_x = 4) in;
            void main() {{ {body} }}
        }}
    }}
    """
    return program_words(Parser(Lexer(source).tokens).parse())


BUFFER = "RWStructuredBuffer<uint> values @binding(0);"


@pytest.mark.parametrize(
    "body, declared, parts",
    [
        ("values[0] = WaveActiveSum(values[1]);", BUFFER, WAVE_WORDS),
        ("values[0] = gl_SubgroupSize;", BUFFER, WAVE_WORDS),
        ("atomicAdd(values[0], 1u);", BUFFER, ATOMIC_WORDS),
        (
            "values[0] = uint(textureLod(image0, sampler0, vec2(0.5), 0.0).x);",
            BUFFER + "sampler2D image0 @binding(1); sampler sampler0 @binding(2);",
            TEXTURE_WORDS,
        ),
    ],
)
def test_a_used_construct_is_among_the_words(body, declared, parts):
    assert _words(body, declared).any_containing(*parts)


def test_a_program_without_these_constructs_names_none():
    words = _words("values[0] = values[1] + 2u;", BUFFER)
    for parts in (WAVE_WORDS, ATOMIC_WORDS, TEXTURE_WORDS):
        assert not words.any_containing(*parts)


def test_names_stages_and_types_are_words():
    words = _words("uint total = values[0]; values[1] = total;", BUFFER)
    assert words.any_of({"total"})
    assert words.any_of({"RWStructuredBuffer"})
    assert words.any_of({"compute"})
    assert not words.any_of({"tot", "node"})


def test_every_pass_runs_when_the_words_were_not_read():
    report = RuleReport(source="metal", target="wgsl")
    assert report.may_use({"anything"})
    assert report.may_use_part("anything")
