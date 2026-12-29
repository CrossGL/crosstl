"""Avoid rebuilding GLSL binding maps when a function has no relevant calls."""

import pytest

from crosstl.translator import parse
from crosstl.translator.codegen.GLSL_codegen import GLSLCodeGen


def _program(statements):
    return parse("""
        shader Read {
            void bump(float values[1]) { values[0] += 1.0; }
            compute {
                layout(local_size_x = 1) in;
                buffer float* src;
                buffer float* dst;
                void main(uint3 gid @ gl_GlobalInvocationID) {
                    BODY
                    dst[gid.x] = src[gid.x];
                }
            }
        }
        """.replace("BODY", statements))


def _entry(program):
    return next(iter(program.stages.values())).entry_point


def _unexpected(*args, **kwargs):
    pytest.fail("no local scalar address or storage pointer offset needs this scan")


def test_ordinary_calls_do_not_build_scalar_view_bindings(monkeypatch):
    function = _entry(_program("float x = max(src[0], 1.0);"))
    generator = GLSLCodeGen()
    monkeypatch.setattr(
        generator, "glsl_scalar_array_view_lexical_bindings", _unexpected
    )
    assert generator.glsl_scalar_array_view_locals(function) == {}


def test_element_writes_and_local_steps_do_not_move_storage_roots(monkeypatch):
    function = _entry(_program("int i = 0; ++i; dst[i] = max(src[i], 0.0);"))
    generator = GLSLCodeGen()
    generator.current_glsl_storage_pointer_aliases = {"src": {}, "dst": {}}
    generator.glsl_resource_specialized_source_names = set()
    monkeypatch.setattr(
        generator, "glsl_scalar_array_view_lexical_bindings", _unexpected
    )
    monkeypatch.setattr(generator, "walk_glsl_reachable_ast", _unexpected)
    assert (
        generator.generate_glsl_mutable_storage_pointer_root_declarations(function, 1)
        == ""
    )


@pytest.mark.parametrize("step", ["src += 1;", "src++;", "++src;", "src--;", "--src;"])
def test_only_reachable_steps_create_offsets(step):
    generator = GLSLCodeGen()
    plain = generator.generate(_program(""))
    assert "src_offset" not in plain
    live = generator.generate(_program(step))
    assert live.count("int src_offset = int(0);") == 1
    assert "src[(src_offset + int(gl_GlobalInvocationID.x))]" in live
    dead = generator.generate(_program("if (false) { " + step + " }"))
    assert "src_offset" not in dead


def test_a_later_scalar_address_still_writes_back_to_its_local():
    generator = GLSLCodeGen()
    program = _program("float value = 1.0;")
    assert "float value = 1.0;" in generator.generate(program)
    changed = _program("float value = 1.0; bump(&value); dst[1] = value;")
    _entry(program).body = _entry(changed).body
    emitted = generator.generate(program)
    assert "void bump(inout float values[1])" in emitted
    assert "float value[1] = float[1](1.0);" in emitted
    assert "bump(value);" in emitted
    assert "dst[1] = value[0];" in emitted
