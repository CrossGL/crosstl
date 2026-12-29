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


def test_nested_loops_share_call_lookups_only_for_the_current_proof():
    program = parse("""shader Calls {
        int mutate(inout int x, int amount) { x += amount; return x; }
        void consume(int x, int y) {}
        void run() {
            int n = 5;
            int keep = 4;
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 3; ++j) {
                    consume(mutate(n, j), i);
                }
                int current = i;
            }
            int after = n;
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
    current = run.body.statements[2].body.statements[-1]
    after = run.body.statements[-1]

    generator.annotate_glsl_control_flow_intervals(run)
    assert calls["consume"] == 1
    assert after._glsl_control_flow_intervals["n"] == (5, 5)

    # Reuse both the tree and the generator with a newly visible helper.
    generator.function_definitions[mutate.name] = mutate
    generator.annotate_glsl_control_flow_intervals(run)
    assert calls["consume"] == 2
    assert "n" not in current._glsl_control_flow_intervals
    assert current._glsl_control_flow_intervals["i"] == (0, 3)
    assert "n" not in after._glsl_control_flow_intervals
    assert after._glsl_control_flow_intervals["keep"] == (4, 4)


def test_reused_write_targets_respect_shadowed_loop_counters():
    (run,) = parse("""shader Calls {
        void run() {
            int i = 9;
            for (int i = 0; i < 4; ++i) {
                for (int i = 0; i < 3; ++i) {
                    int inner = i;
                }
                int current = i;
            }
            int after = i;
        }
    }""").functions
    generator = GLSLCodeGen()
    generator.annotate_glsl_control_flow_intervals(run)
    outer, after = run.body.statements[1:]
    inner, current = outer.body.statements
    assert inner.body.statements[0]._glsl_control_flow_intervals["i"] == (0, 2)
    assert current._glsl_control_flow_intervals["i"] == (0, 3)
    assert after._glsl_control_flow_intervals["i"] == (9, 9)


def test_unbounded_loop_skips_aggregate_replay_queries(monkeypatch):
    (run,) = parse("""shader Calls {
        void run(int end) {
            int sum = 0;
            for (int i = 0; i < end; ++i) { sum += i; }
            int after = sum;
        }
    }""").functions
    generator = GLSLCodeGen()
    queries = []
    member_types = generator.glsl_struct_member_types

    def record(name):
        queries.append(name)
        return member_types(name)

    monkeypatch.setattr(generator, "glsl_struct_member_types", record)
    generator.annotate_glsl_control_flow_intervals(run)
    assert queries == []
    assert "sum" not in run.body.statements[-1]._glsl_control_flow_intervals
