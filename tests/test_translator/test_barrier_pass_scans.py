"""The branch and exit passes share only a scan of the same function bodies."""

import pytest

from crosstl.translator import ast as A
from crosstl.translator import parse
from crosstl.translator.semantics import barriers_in_branches as branches
from crosstl.translator.semantics import exits_before_barriers as exits


@pytest.mark.parametrize("guarded", [False, True])
def test_early_returns_use_a_fresh_scan_after_moving_a_barrier(monkeypatch, guarded):
    sync = (
        "if (gl_LocalInvocationID.x != 0u) { barrier(); }" if guarded else "barrier();"
    )
    program = parse("""shader Group {
        @compute void run() {
            if (gl_LocalInvocationID.x == 1u) { return; }
            SYNC
        }
    }""".replace("SYNC", sync))
    function = program.functions[0]
    scans = []
    scan = exits._Program._scan_functions

    def record(facts):
        scans.append(
            [
                node.name
                for node in function.body.walk()
                if isinstance(node, A.VariableNode)
            ]
        )
        scan(facts)

    parameters = exits._uniform_parameters
    checked = []

    def uniform(facts, entry):
        checked.append(entry)
        return parameters(facts, entry)

    monkeypatch.setattr(exits, "_uniform_parameters", uniform)
    monkeypatch.setattr(exits._Program, "_scan_functions", record)
    count = branches.share_barriers_in_branches(program, "vulkan", align_exits=True)
    assert count == int(guarded)
    assert checked == [function] * (1 + int(guarded))
    assert scans == ([[], ["taken"]] if guarded else [[]])
    assert isinstance(function.body.statements[0], A.VariableNode)
    assert function.body.statements[0].name == exits.FLAG
    calls = [
        node for node in function.body.walk() if isinstance(node, A.FunctionCallNode)
    ]
    assert [exits.call_name(node) for node in calls] == ["barrier"]


def test_only_a_synchronizing_overload_needs_an_exit_walk(monkeypatch):
    program = parse("""shader Group {
        void wait(uint n) { barrier(); }
        void wait(float n) { if (n > 0.0f) { return; } }
        @compute void run() {
            if (gl_LocalInvocationID.x == 1u) { return; }
            barrier();
        }
    }""")
    quiet = program.functions[1].body
    scans = []
    walk = exits._nodes

    def record(root, *args):
        if root is quiet:
            scans.append(root)
        return walk(root, *args)

    monkeypatch.setattr(exits, "_nodes", record)
    assert exits.keep_barriers_in_step(program, "vulkan") == 1
    assert scans == [quiet]
    assert isinstance(quiet.statements[0], A.IfNode)


@pytest.mark.parametrize("target", ["cuda", "hip", "metal", "mojo"])
def test_targets_with_native_early_returns_keep_them(target):
    program = parse("""shader Group {
        @compute void run() {
            if (gl_LocalInvocationID.x == 1u) { return; }
            barrier();
        }
    }""")
    body = program.functions[0].body
    branches.share_barriers_in_branches(
        program, target, everywhere=True, align_exits=True
    )
    assert program.functions[0].body is body
    assert isinstance(body.statements[0].then_branch.statements[0], A.ReturnNode)
