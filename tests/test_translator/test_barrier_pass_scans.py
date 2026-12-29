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


@pytest.mark.parametrize("varying", [False, True])
def test_unmoved_barrier_shares_uniformity_and_only_a_new_flag_needs_names(
    monkeypatch, varying
):
    source = """shader Group {
        @compute void run() {
            uint still_running = 0u;
            if (ID.x == 1u) { return; }
            if (gl_WorkGroupID.y == 2u) { barrier(); }
        }
    }"""
    program = parse(
        source.replace(
            "ID.x", "gl_LocalInvocationID.x" if varying else "gl_WorkGroupID.x"
        )
    )
    function = program.functions[0]
    body = function.body
    scans = []
    walk = exits._nodes

    def record(root, *args):
        if root is body:
            scans.append(root)
        return walk(root, *args)

    monkeypatch.setattr(exits, "_nodes", record)
    assert not branches.share_barriers_in_branches(program, "vulkan", align_exits=True)
    # One program scan and one fixed point. Collect names together only
    # when the return needs a new flag, including the occupied name.
    assert len(scans) == 2 + int(varying)
    if varying:
        assert function.body.statements[1].name == "still_running_"
    else:
        assert function.body is body


@pytest.mark.parametrize("moves", [False, True])
def test_exit_analysis_uses_neither_a_trial_branch_nor_a_stale_body(monkeypatch, moves):
    source = """shader Group {
        @compute void run() {
            uint x = 0u;
            if (gl_LocalInvocationID.x == 1u) { return; }
            if (gl_LocalInvocationID.y == 2u) { BODY }
        }
    }"""
    # A return inside the branch prevents opening it around the barrier.
    body = "barrier();" if moves else "x = 2u; barrier(); return;"
    program = parse(source.replace("BODY", body))
    analyses = []
    used = []
    analyze = exits._Uniformity.__init__
    rewrite = exits._Exits.rewrite

    def record(values, *args):
        analyze(values, *args)
        analyses.append(values)

    def check(rewriter):
        used.append(rewriter.values)
        return rewrite(rewriter)

    monkeypatch.setattr(exits._Uniformity, "__init__", record)
    monkeypatch.setattr(exits._Exits, "rewrite", check)
    count = branches.share_barriers_in_branches(program, "vulkan", align_exits=True)
    assert count == int(moves)
    assert len(analyses) == 2 + int(moves)
    original, trial = analyses[:2]
    if moves:
        assert used == [analyses[2]]
        assert "taken" in used[0].varying
    else:
        assert used == [original]
        assert "x" in original.varying
        assert "x" not in trial.varying
