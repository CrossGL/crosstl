"""Call-site interval proofs reuse overloads and preserve indirect writes."""

from collections import Counter

import pytest

from crosstl.translator import parse
from crosstl.translator.codegen.GLSL_codegen import (
    GLSLCodeGen,
    OpenGLWorkgroupPointerError,
)
from crosstl.translator.codegen.glsl_interval_updates import (
    discard_overlapping_intervals,
    merge_intervals,
)
from tests.test_translator.test_memory_views import _results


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


CALLS = """shader Calls {
    uint bounded(uint x) { return x & 3u; }
    uint add(uint x, uint y) { return x + y; }
    uint update(threadgroup uint* values, threadgroup uint* extra, uint index) {
        values[index] = add(extra[index], 1u);
        return values[index];
    }
    compute {
        layout(local_size_x = 4, local_size_y = 1, local_size_z = 1) in;
        buffer uint* output_;
        void main(uint lid @ gl_LocalInvocationIndex) {
            threadgroup uint storage[16];
            threadgroup uint* tile = storage + 12u;
            threadgroup uint* left = storage + 4u;
            left[lid] = lid;
            uint observed = update(tile, left, bounded(lid));
            output_[lid] = add(observed, 1u);
        }
    }
}"""


def test_only_bound_resources_request_specialization_intervals(monkeypatch):
    generator = GLSLCodeGen()
    intervals = generator.glsl_workgroup_call_parameter_intervals
    queries = []

    def record(callee, args):
        proved = intervals(callee, args)
        queries.append((callee.name, proved.copy()))
        return proved

    monkeypatch.setattr(generator, "glsl_workgroup_call_parameter_intervals", record)
    generator.generate(parse(CALLS))
    # The scalar helpers still participate in proving the index, but neither
    # has a resource binding that could use a separate specialization proof.
    assert queries
    assert all(query == ("update", {"index": (0, 3)}) for query in queries)


@pytest.mark.parametrize(
    "pointers, parameter", [("tile, left", "values"), ("left, tile", "extra")]
)
def test_workgroup_alias_still_rejects_an_out_of_bounds_argument(pointers, parameter):
    source = CALLS.replace("tile, left", pointers)
    source = source.replace("bounded(lid)", "bounded(lid) + 1u")
    with pytest.raises(OpenGLWorkgroupPointerError) as caught:
        GLSLCodeGen().generate(parse(source))
    assert caught.value.reason == "view-out-of-bounds"
    assert caught.value.parameter_name == parameter


def test_scalar_calls_keep_their_operands_on_both_sides_of_a_shared_write(tmp_path):
    guard = 0xA5A5A5A5
    (result,) = _results(tmp_path, "opengl", CALLS, ".cgl", [[guard] * 6])
    assert result == [2, 3, 4, 5, guard, guard]


def test_one_write_summary_per_overload_and_proof(monkeypatch):
    program = parse("""shader Calls {
        void update(inout int a, inout int b) { a += 1; }
        void update(inout float a, inout float b) { a += 1.0; }
        void run() {
            int x = 1;
            int y = 2;
            int z = 3;
            update(x, y);
            update(z, y);
            for (int i = 0; i < 4; ++i) {
                update(x, y);
                update(z, y);
            }
            int after = y;
        }
        void other(inout int a, inout int b) { b += 1; }
    }""")
    ints, floats, run, other = program.functions
    generator = GLSLCodeGen()
    generator.glsl_function_overloads_by_name = {"update": [ints, floats]}
    summaries = Counter()
    original = generator.glsl_function_mutated_interval_keys

    def count(function):
        summaries[id(function)] += 1
        return original(function)

    monkeypatch.setattr(generator, "glsl_function_mutated_interval_keys", count)
    after = run.body.statements[-1]
    generator.annotate_glsl_control_flow_intervals(run)
    bounds = after._glsl_control_flow_intervals
    assert "x" not in bounds and "z" not in bounds
    assert bounds["y"] == (2, 2)
    assert summaries == {id(ints): 1, id(floats): 1}

    # The same overload can have a different body on the next proof.
    ints.body = other.body
    generator.annotate_glsl_control_flow_intervals(run)
    bounds = after._glsl_control_flow_intervals
    assert "x" not in bounds and "y" not in bounds and "z" not in bounds
    assert summaries == {id(ints): 2, id(floats): 2}


def test_interval_merge_keeps_shared_bounds_and_widens_the_written_name():
    program = parse("""shader Branch {
        void run(int count) {
            int unchanged = 9;
            int slot = 0;
            if (count > 0) { slot = 7; }
            else { slot = 2; }
            int after = slot + unchanged;
        }
    }""")
    (run,) = program.functions
    GLSLCodeGen().annotate_glsl_control_flow_intervals(run)
    bounds = run.body.statements[-1]._glsl_control_flow_intervals
    assert bounds["slot"] == (2, 7)
    assert bounds["unchanged"] == (9, 9)


@pytest.mark.parametrize(
    "writes",
    [
        {"index"},
        {"index.row"},
        {"index.row.x", "index.row.z"},
        {"index.row.x", "index.row"},
        {"index.[3].x", "index.[12]"},
        {"offset", "index.row.y"},
        {"other"},
    ],
)
def test_discard_preserves_disjoint_fields_and_slots(writes):
    keys = (
        "index",
        "index.row",
        "index.row.x",
        "index.row.y",
        "index.row.z",
        "index.row.x.value",
        "index.row.extra",
        "index.rows",
        "index.[3]",
        "index.[3].x",
        "index.[3].y",
        "index.[12]",
        "index.[13]",
        "index2",
        "offset",
        "offset2",
        "offset.field",
        "other.x",
    )
    intervals = {key: (i, i + 1) for i, key in enumerate(keys)}
    expected = {
        key: bounds
        for key, bounds in intervals.items()
        if not GLSLCodeGen.glsl_interval_key_sets_overlap({key}, writes)
    }
    discard_overlapping_intervals(intervals, writes)
    assert intervals == expected


def test_interval_merge_does_not_retain_mutable_bounds():
    bounds = [1, 7]
    joined = merge_intervals({"k": bounds, "i": (0, 1)}, {"k": bounds})
    bounds[0] = 5
    assert joined == {"k": (1, 7)}
