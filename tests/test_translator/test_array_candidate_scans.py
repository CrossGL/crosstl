"""Which programs require pointer analysis for nested or shared arrays."""

import pytest

from crosstl.translator import ast as A
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from crosstl.translator.semantics import flat_arrays, group_arrays


def test_one_flat_group_array_needs_neither_pointer_scan(monkeypatch):
    source = """
    shader One {
        void write(float v) {
            workgroup float a[2];
            a[0] = v;
        }
    }
    """
    program = Parser(Lexer(source).tokens).parse()

    def unexpected(function):
        pytest.fail(f"unnecessary pointer scan of {function.name}")

    monkeypatch.setattr(flat_arrays, "_pointers", unexpected)
    monkeypatch.setattr(group_arrays, "_casts_to_records", unexpected)
    flat_arrays.flatten_walked_arrays(program, "directx")
    group_arrays.join_group_arrays(program, "directx")


@pytest.mark.parametrize("record_cast", [False, True])
def test_a_record_pointer_in_a_later_function_protects_earlier_arrays(record_cast):
    source = """
    shader Choice {
        struct Record { float x; };
        void pair(bool pick) {
            workgroup float a[2];
            workgroup float b[2];
            workgroup float* p = pick ? a : b;
            p[0] = 2.0;
        }
        void late(workgroup float* raw) {}
    }
    """
    program = Parser(Lexer(source).tokens).parse()
    pair, late = program.functions
    if record_cast:
        pointer = A.PointerType(A.NamedType("Record"), address_space="workgroup")
        cast = A.PointerReinterpretNode(A.IdentifierNode("raw"), pointer)
        late.body.statements.append(A.ExpressionStatementNode(cast))
    group_arrays.join_group_arrays(program, "directx")
    names = [
        node.name
        for node in pair.body.statements
        if isinstance(node, A.VariableNode) and isinstance(node.var_type, A.ArrayType)
    ]
    assert names == (["a", "b"] if record_cast else ["a_b"])
