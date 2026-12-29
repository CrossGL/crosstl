"""Buffer layout decisions are local to each helper and each texture rewrite attempt."""

import pytest

from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from crosstl.translator.semantics import structured_layouts
from crosstl.translator.semantics.webgl_buffer_textures import (
    buffer_texture_records,
    read_buffers_from_textures,
)


def _parse(source):
    return Parser(Lexer(source).get_tokens()).parse()


def test_glsl_words_follow_a_passed_buffer_but_not_a_shadowed_one():
    program = _parse("""
        shader Helpers {
            struct Sample { float a; vec3 b; };
            StructuredBuffer<Sample> items @buffer_layout(hlsl_structured);
            StructuredBuffer<Sample> other @buffer_layout(hlsl_structured);
            float read_data(@buffer_layout(hlsl_structured) StructuredBuffer<Sample> src, float other) {
                return src[0].a + other;
            }
            float sum_items(uint index) {
                return read_data(items, other[index].b.x);
            }
        }
    """)
    assert structured_layouts.legalize_structured_layouts(program, "opengl") == 2
    items, other = program.global_variables
    helper = next(f for f in program.functions if f.name == "read_data")
    assert items.var_type.generic_args[0].name == "uint"
    assert helper.parameters[0].param_type.generic_args[0].name == "uint"
    assert other.var_type.generic_args[0].name == "Sample"
    assert helper.body.statements[0].value.right.name == "other"


@pytest.mark.parametrize("asks_length", [False, True])
def test_texture_retry_changes_the_program_only_on_success(monkeypatch, asks_length):
    def unused_scan(*args):
        pytest.fail("a texture plan does not need GLSL struct argument discovery")

    monkeypatch.setattr(structured_layouts, "_passed_names", unused_scan)
    # A local pointer requires the second attempt. A parameter texture
    # cannot supply a length, even after that pointer becomes an index.
    program = _parse("""
        shader Indexed {
            struct Sample { float a; vec3 b; };
            fragment {
                @stage_entry
                vec4 fs(vec4 p @gl_FragCoord, @buffer_layout(metal) StructuredBuffer<Sample> items @buffer(0)) {
                    const device Sample* row = items + uint(p.x);
                    return vec4((*row).a%s);
                }
            }
        }
    """ % (" + items.length()" if asks_length else ""))
    original = next(iter(program.stages.values())).entry_point
    row = original.body.statements[0]
    read_buffers_from_textures(program, "metal", "webgl")
    entry = next(iter(program.stages.values())).entry_point
    assert original.parameters[1].param_type.name == "StructuredBuffer"
    assert original.body.statements[0] is row
    assert row.name == "row" and row.initial_value.operator == "+"
    if asks_length:
        assert entry is original
        assert not buffer_texture_records(program)
    else:
        assert entry is not original
        assert entry.parameters[1].param_type.name == "usampler2D"
        assert buffer_texture_records(program)
