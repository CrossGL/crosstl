"""Call-site interval proofs reuse overloads and preserve indirect writes."""

from collections import Counter

from crosstl.translator import parse
from crosstl.translator.codegen.GLSL_codegen import GLSLCodeGen


def test_no_aggregate_owner_needs_no_argument_type_queries(monkeypatch):
    program = parse("""shader Calls {
        void consume(int x, int y, int z) {}
        void run() { consume(1, 2, 3); }
    }""")
    generator = GLSLCodeGen()
    consume, run = program.functions
    generator.function_definitions[consume.name] = consume
    seen = []
    source_type = generator.glsl_source_expression_type

    def record(node):
        seen.append(node)
        return source_type(node)

    monkeypatch.setattr(generator, "glsl_source_expression_type", record)
    generator.annotate_glsl_control_flow_intervals(run)
    assert seen == []


def test_overloads_are_looked_up_once_per_call_and_nested_writes_clear_bounds():
    program = parse("""shader Calls {
        int mutate(inout int x, int amount) { x += amount; return x; }
        void consume(int x, int y, int z) {}
        void run() {
            int n = 5;
            int outer = 4;
            consume(1, 2, 3);
            consume(n, 2, 3);
            int before = n;
            unknown(mutate(n, 2), 3, 4);
            int after = n;
            for (int i = 0; i < 2; ++i) { other(mutate(outer, i), 6); }
            int last = outer;
        }
    }""")
    calls = Counter()

    class Overloads(dict):
        def get(self, key, default=None):
            calls[key] += 1
            return super().get(key, default)

    generator = GLSLCodeGen()
    mutate, consume, run = program.functions
    generator.glsl_function_overloads_by_name = Overloads(consume=[consume])
    # The mutating helper is only in the fallback table.
    generator.function_definitions[mutate.name] = mutate
    generator.annotate_glsl_control_flow_intervals(run)
    bounds = {
        node.name: node._glsl_control_flow_intervals
        for node in run.body.statements
        if getattr(node, "name", None)
    }
    assert calls["consume"] == 2
    assert bounds["before"]["n"] == (5, 5)
    assert "n" not in bounds["after"]
    assert bounds["after"]["outer"] == (4, 4)
    assert "outer" not in bounds["last"]
