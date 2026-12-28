"""Ordinary helper calls need no structural index of resource specializations."""

import pytest

import crosstl.translator
from crosstl.translator.codegen.GLSL_codegen import GLSLCodeGen


def test_skip_call_index_for_scalar_helpers(monkeypatch):
    program = crosstl.translator.parse("""
        shader ScalarCalls {
            float twice(float x) { return x + x; }
            compute {
                @stage_entry
                void main() {
                    float value = twice(twice(2.0));
                }
            }
        }
        """)
    generator = GLSLCodeGen()

    def unexpected_index(function):
        pytest.fail(
            f"indexed calls in {function.name} without a resource specialization"
        )

    monkeypatch.setattr(
        generator, "glsl_resource_function_call_semantic_locations", unexpected_index
    )
    assert "twice(twice(" in generator.generate(program)
