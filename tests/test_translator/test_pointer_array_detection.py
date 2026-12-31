"""Only declarations of arrays of pointers need the cross-function analysis."""

import pytest

from crosstl.translator import ast as A
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from crosstl.translator.semantics import memory_pointer_arrays as arrays
from crosstl.translator.semantics.type_aliases import resolve_type_aliases


def _program(source):
    program = Parser(Lexer("shader P {" + source + "}").get_tokens()).parse()
    resolve_type_aliases(program, "opengl", keep=False)
    return program


def test_ordinary_arrays_and_pointers_do_not_need_store_analysis(monkeypatch):
    program = _program(
        "void load(float* src, float other[2]) { float rows[3][2]; float* p = src; }"
    )

    def unexpected(functions):
        pytest.fail("no parameter or local is an array of pointers")

    monkeypatch.setattr(arrays, "_stored_parameters", unexpected)
    arrays.index_pointer_arrays(program)


def test_generic_pointer_array_parameter_alone_needs_store_analysis(monkeypatch):
    program = _program("generic<T> void load(T* rows[2]) { rows[0] += 1; }")
    stored = set()
    original = arrays._stored_parameters

    def record(functions):
        stored.update(original(functions))
        return stored

    monkeypatch.setattr(arrays, "_stored_parameters", record)
    arrays.index_pointer_arrays(program)
    # The function's name and its number of parameters, then the parameter's position.
    assert stored == {("load", 1, 0)}


def test_pointer_alias_in_a_nested_stage_local_declaration_is_lowered():
    program = _program("""
        typedef float* Row;
        compute {
            void load(float* src, bool take) {
                if (take) {
                    Row rows[2][3];
                    rows[0][1] = src + 2;
                    float v = rows[0][1][0];
                }
            }
            void main() {}
        }
        """)
    arrays.index_pointer_arrays(program)
    function = program.stages[A.ShaderStage.COMPUTE].local_functions[0]
    offsets = function.body.statements[0].then_branch.statements[0]
    assert offsets.name == "rows_at"
    assert offsets.var_type.element_type.element_type.name == "int"
