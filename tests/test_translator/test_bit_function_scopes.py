"""Bit functions use the scopes of just the bodies and initializers that call them."""

from crosstl.translator import ast as A
from crosstl.translator import parse
from crosstl.translator.semantics.bit_functions import BitFunctions
from crosstl.translator.semantics.hub_types import call_name


def test_bit_calls_are_selected_by_function_identity_across_scopes(monkeypatch):
    program = parse("""shader Test {
        const uint pop = countbits(7u);
        uint firstbithigh(uint x) { return x; }
        uint idle(uint x) { return firstbithigh(x); }
        uint helper(float x) { return 1u; }
        uint helper(uint x) { return firstbitlow(x); }
        compute {
            uint copy(uint x) { return x; }
            uint count(uint p) { return countbits(p); }
            @stage_entry void run() { uint n = reversebits(7u); }
        }
    }""")
    visited = []
    original = BitFunctions.function

    def visit(self, function):
        visited.append(function)
        return original(self, function)

    monkeypatch.setattr(BitFunctions, "function", visit)
    BitFunctions(program, "cgl", "opengl").run()
    stage = next(iter(program.stages.values()))
    assert visited == [
        program.functions[-1],
        stage.local_functions[-1],
        stage.entry_point,
    ]
    calls = [call_name(n) for n in program.walk() if isinstance(n, A.FunctionCallNode)]
    assert calls.count("bitCount") == 2
    assert calls.count("findLSB") == 1
    assert calls.count("bitfieldReverse") == 1
    assert "firstbithigh" in calls


def test_bit_call_in_a_global_initializer_without_a_calling_function():
    program = parse("""shader Test {
        const uint pop = countbits(7u);
        uint value() { return pop; }
    }""")
    BitFunctions(program, "cgl", "opengl").run()
    result = program.constants[0].value
    assert call_name(result) == "uint"
    assert call_name(result.arguments[0]) == "bitCount"
