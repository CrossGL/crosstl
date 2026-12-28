"""Classify barriers in the original functions before rewriting branches and exits."""

from collections import Counter

import pytest

from crosstl.translator import parse
from crosstl.translator.semantics import exits_before_barriers as exits


def test_a_cycle_and_overloads_propagate_barriers_in_one_scan_per_body(monkeypatch):
    program = parse("""shader Group {
        void wait(uint n) { barrier(); }
        void wait(float n) { }
        void relay(uint n) { wait(n); }
        void left(uint n) { right(n); }
        void right(uint n) { left(n); relay(n); }
        void workgroupBarrier() { }
        void quiet() { workgroupBarrier(); }
        void read() { workgroupUniformLoad(); }
    }""")
    # Record only complete body walks. A call of wait may reach either overload,
    # but the second overload does not contain a barrier itself.
    scans = Counter()
    original = exits._nodes

    def counted(root):
        scans[id(root)] += 1
        return original(root)

    monkeypatch.setattr(exits, "_nodes", counted)
    facts = exits._Program(program, "opengl")
    assert facts.synchronizing == {"wait", "relay", "left", "right", "read"}
    assert scans == Counter(id(function.body) for function in program.functions)
    first, second = program.functions[:2]
    assert id(first) in facts.initial_sync
    assert id(second) not in facts.initial_sync
    # During a rewrite the same body object can hold different statements.
    second.body.statements[:] = first.body.statements
    assert facts.synchronizes(second.body)


@pytest.mark.parametrize("argument", ["lane", "4u"])
def test_all_calls_including_transitive_calls_constrain_uniform_parameters(argument):
    program = parse("""shader Group {
        void leaf(uint n) { barrier(); }
        void relay(uint x) { leaf(x); }
        compute {
            @numthreads(4, 1, 1)
            void main(uint lane @gl_LocalInvocationID) { relay(4u); relay(ARG); }
        }
    }""".replace("ARG", argument))
    facts = exits._Program(program, "opengl")
    entries = exits.stage_entries(program)
    known = {
        f.name: names
        for f, names in exits.workgroup_parameters(facts, entries).values()
    }
    assert known["leaf"] == ({"n"} if argument == "4u" else set())
    assert known["relay"] == ({"x"} if argument == "4u" else set())


def test_wgsl_subgroup_barriers_wait_for_the_workgroup():
    program = parse("""shader Group {
        void sync() { subgroupBarrier(); }
        void caller() { sync(); }
    }""")
    assert exits._Program(program, "wgsl").synchronizing == {"sync", "caller"}
    assert not exits._Program(program, "opengl").synchronizing
