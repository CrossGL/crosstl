"""Rule passes that look at every stage scan a shared helper function once, and thread it once for all stages.

A module with many entry points (one per template instantiation of a Metal kernel, say) shares its helper
functions between all of them. A pass that walks every helper again for each entry costs entries times module
size, which is what made large imported modules take minutes before a refusal. A helper that reads a built-in
gets one parameter for it, which every stage that calls the helper fills.
"""

import re

import pytest

import crosstl
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from crosstl.translator.semantics import (
    RuleReport,
    barriers_in_branches,
    builtin_input_reads,
    exits_before_barriers,
    glsl_mesh_stages,
)
from crosstl.translator.semantics.passes import stages
from crosstl.translator.semantics.program_words import program_words

HELPERS = """
    float scale(float x) { float twice = x * 2.0; return twice; }
    float offset(float x) { return scale(x) + 1.0; }
"""


def _program(stage_blocks):
    return Parser(
        Lexer("shader S {" + HELPERS + " ".join(stage_blocks) + "}").tokens
    ).parse()


def _compute_blocks(count):
    return [
        "compute { void main() { float v = offset(float(gl_GlobalInvocationID.x)); } }"
    ] * count


def _barrier_parameters(program, monkeypatch):
    facts = exits_before_barriers._Program(program, "opengl")
    kernels = builtin_input_reads.stage_entries(program)
    visited = []
    original = exits_before_barriers._Uniformity

    def counted(facts, caller, uniform):
        visited.append(caller.name)
        return original(facts, caller, uniform)

    monkeypatch.setattr(exits_before_barriers, "_Uniformity", counted)
    found = exits_before_barriers.workgroup_parameters(facts, kernels)
    return {fn.name: names for fn, names in found.values()}, visited


def test_no_caller_analysis_for_barriers_without_candidate_parameters(monkeypatch):
    program = _program(
        [f"@compute void kernel_{i}() {{ scale(1.0); barrier(); }}" for i in range(12)]
    )
    known, visited = _barrier_parameters(program, monkeypatch)
    assert len(known) == 14
    assert not any(known.values())
    assert visited == []


def test_only_calls_to_eligible_barrier_parameters_need_uniformity(monkeypatch):
    program = _program(
        [
            "void write(inout uint v) { v = 0u; }",
            "void sync(uint a, uint b, uint c) { write(c); barrier(); }",
            "void relay(uint x, uint y) { sync(x, y, 0u); }",
            "@compute void idle() { barrier(); }",
            "@compute void run() { relay(3u, gl_LocalInvocationID.x); }",
        ]
    )
    known, visited = _barrier_parameters(program, monkeypatch)
    assert known["relay"] == {"x"}
    assert known["sync"] == {"a"}
    assert set(visited) == {"run", "relay"}


def test_only_a_branch_containing_a_barrier_needs_uniformity(monkeypatch):
    program = _program(
        [
            "@compute void straight() { if (gl_LocalInvocationID.x > 0u) { scale(2.0); } barrier(); }",
            "@compute void guarded() { if (gl_WorkGroupID.x > 0u) { barrier(); } }",
        ]
    )
    visited = []
    original = barriers_in_branches._Uniformity

    def counted(facts, caller, uniform):
        visited.append(caller.name)
        return original(facts, caller, uniform)

    monkeypatch.setattr(barriers_in_branches, "_Uniformity", counted)
    assert barriers_in_branches.share_barriers_in_branches(program, "opengl") == 0
    assert visited == ["guarded"]


def _helper_body_walks(program, run):
    # Key by identity but keep each body alive, and undo the patch before returning: a counter left installed would
    # wrap the next measurement and count that program's nodes whenever one reuses a freed body's address.
    bodies = {id(function.body): function for function in program.functions}
    walks = {function.name: 0 for function in bodies.values()}
    walk = builtin_input_reads._walk

    def counting(node, seen=None):
        if seen is None and id(node) in bodies:
            walks[bodies[id(node)].name] += 1
        return walk(node, seen)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(builtin_input_reads, "_walk", counting)
        run(program)
    return walks


def test_builtin_name_scan_keeps_first_use_order_beyond_recursion_limit():
    from crosstl.translator import ast as A

    left = A.IdentifierNode("left")
    last = A.IdentifierNode("last")
    nested = A.BinaryOpNode(left, "+", A.IdentifierNode("middle"))
    for _ in range(1200):
        nested = A.BinaryOpNode(nested, "+", left)
    root = A.BinaryOpNode(nested, "+", last)
    names = [
        node.name
        for node in builtin_input_reads._walk(root)
        if isinstance(node, A.IdentifierNode)
    ]
    assert names == ["left", "middle", "last"]
    assert list(builtin_input_reads._walk(root, {id(nested)})) == [root, last]


def test_builtin_input_pass_walks_shared_helpers_once():
    def run(program):
        builtin_input_reads.pass_builtin_inputs(program, "directx")

    one = _helper_body_walks(_program(_compute_blocks(1)), run)
    many = _helper_body_walks(_program(_compute_blocks(6)), run)

    assert one == many
    assert all(count <= 2 for count in many.values()), many


SHARED_HELPER = """shader S {
    float shade() { return gl_FrontFacing ? 1.0 : 0.0; }
    fragment { vec4 main() @location(0) { return vec4(shade()); } }
    fragment { vec4 main() @location(0) { return vec4(shade() * 2.0); } }
}
"""


@pytest.mark.parametrize("may_use_warps", [True, False])
def test_builtin_input_pass_threads_a_shared_helper_once_for_every_stage(may_use_warps):
    # Both fragment stages call the module-scope helper. The first stage gives it a parameter; the second must pass
    # its own built-in to that parameter rather than call the helper without an argument.
    program = Parser(Lexer(SHARED_HELPER).tokens).parse()

    changed = builtin_input_reads.pass_builtin_inputs(
        program, "metal", may_use_warps=may_use_warps
    )

    shade = next(f for f in program.functions if f.name == "shade")
    assert changed == 2
    assert len(shade.parameters) == 1


@pytest.mark.parametrize(
    "backend, attribute",
    [("metal", r"\[\[front_facing\]\]"), ("directx", r":\s*SV_IsFrontFace")],
)
def test_every_stage_passes_its_built_in_to_a_shared_helper(
    tmp_path, backend, attribute
):
    path = tmp_path / "shared.cgl"
    path.write_text(SHARED_HELPER)

    code = crosstl.translate(str(path), backend=backend, format_output=False)

    assert len(re.findall(r"bool\s+\w+\s*" + attribute, code)) == 2, code
    assert not re.search(r"\bshade\(\s*\)", code), code


def test_mesh_pass_skips_identifier_scans_without_task_payloads(monkeypatch):
    calls = []
    scan = glsl_mesh_stages._identifier_names

    def counting(root):
        calls.append(root)
        return scan(root)

    monkeypatch.setattr(glsl_mesh_stages, "_identifier_names", counting)
    program = _program(_compute_blocks(6))

    assert glsl_mesh_stages._payload_users(program) == {}
    assert calls == []


@pytest.mark.parametrize(
    "expression,known,scan",
    [
        ("int(gl_GlobalInvocationID.x)", True, False),
        ("int(gl_GlobalInvocationID.x)", False, True),
        ("__shfl_up_sync(0xffffffffu, 1, 1)", True, True),
        ("__shfl_up_sync(0xffffffffu, 1, 1)", False, True),
    ],
)
def test_stage_pass_only_skips_warp_walks_when_absence_is_known(
    monkeypatch, expression, known, scan
):
    program = _program([f"compute {{ void main() {{ int v = {expression}; }} }}"])
    report = RuleReport("cuda", "opengl")
    if known:
        report.words = program_words(program)
    inline = builtin_input_reads.inline_cuda_warp_helpers
    walk = type(program).walk
    walks = []

    def counting(node):
        if node is program:
            walks.append(node)
        return walk(node)

    def observe(root, target, entry_point):
        # Count only full-program traversals inside warp inlining, independent of other stage passes.
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(type(root), "walk", counting)
            inline(root, target, entry_point)

    monkeypatch.setattr(builtin_input_reads, "inline_cuda_warp_helpers", observe)
    stages.run(program, report)
    assert bool(walks) is scan


def test_stage_checks_share_helper_scans_only_within_one_input_pass(monkeypatch):
    from crosstl.translator.semantics import builtin_stage_identifiers as identifiers
    from crosstl.translator.semantics.passes import inputs

    program = _program(_compute_blocks(6))
    bodies = {id(f.body): f.name for f in program.functions}
    visits = []
    walk = identifiers._walk

    def counted(root, seen):
        if id(root) in bodies:
            visits.append(bodies[id(root)])
        return walk(root, seen)

    monkeypatch.setattr(identifiers, "_walk", counted)
    inputs.run(program, RuleReport("metal", "opengl"))
    assert visits == ["offset", "scale"]
    inputs.run(program, RuleReport("metal", "opengl"))
    assert visits == ["offset", "scale"] * 2
