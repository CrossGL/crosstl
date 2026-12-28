"""Shared helpers, stage-local inputs and overloads in a compute library."""

import pytest

from crosstl.translator import ast as A
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from crosstl.translator.semantics import builtin_input_reads as inputs
from crosstl.translator.semantics.builtin_values import BuiltinValueUnsupportedError


def _program(source):
    return Parser(Lexer("shader Library {" + source + "}").tokens).parse()


def test_helper_lists_keep_order_duplicates_and_local_visibility():
    def function(name, **kw):
        return A.FunctionNode(name, "void", [], A.BlockNode([]), **kw)

    entry = function("first")
    shared = function("second")
    local = function("local")
    prototype = A.FunctionNode("declared", "void", [])
    other = function("second", qualifiers=["compute"])
    program = A.ShaderNode(
        "Library",
        A.ExecutionModel.COMPUTE_KERNEL,
        functions=[entry, prototype, other, shared, shared],
    )
    block = A.StageNode(
        A.ShaderStage.COMPUTE, entry, local_functions=[prototype, local, entry]
    )
    program.stages.append("compute", block)
    first, second = inputs.stage_entries(program)
    assert first == ("compute", entry, [shared, shared, local], block)
    assert second == ("compute", other, [entry, shared, shared], None)
    first[2].clear()
    assert second[2] == [entry, shared, shared]
    assert block.local_functions == [prototype, local, entry]


def test_metal_queries_shared_helpers_once_when_only_kernels_read_inputs(monkeypatch):
    program = _program(
        "uint plus(uint i) { return i + 1u; }"
        + "compute { void main() { uint x = plus(gl_LocalInvocationIndex); } }" * 32
    )
    helper = program.functions[0]
    reads = inputs._NameIndex.reads
    checked = []

    def count(index, function, names):
        if function is helper:
            checked.append(function)
        return reads(index, function, names)

    monkeypatch.setattr(inputs._NameIndex, "reads", count)
    assert inputs.pass_builtin_inputs(program, "metal") == 0
    assert len(checked) == 1
    assert [p.name for p in helper.parameters] == ["i"]


@pytest.mark.parametrize("function_form", [False, True])
def test_each_entry_passes_its_own_input_to_a_shared_helper(function_form):
    body = "{ uint x = helper(); }"
    definitions = (
        f"@compute void first() {body} @compute void second() {body}"
        if function_form
        else f"compute {{ void main() {body} }}" * 2
    )
    program = _program(
        "uint helper() { return gl_SubgroupInvocationID; }" + definitions
    )
    assert inputs.pass_builtin_inputs(program, "metal") == 2
    assert len(program.functions[0].parameters) == 1
    for _, entry, _, _ in inputs.stage_entries(program):
        call = entry.body.statements[0].initial_value
        assert [a.name for a in call.arguments] == [entry.parameters[0].name]


def test_stage_inputs_declared_under_another_name_still_reach_helpers():
    program = _program(
        "uint helper() { return gid.x; }"
        + "compute { uvec3 gid @input @gl_GlobalInvocationID; void main() { uint x = helper(); } }"
        * 2
    )
    assert inputs.pass_builtin_inputs(program, "metal") == 2
    for _, entry, _, _ in inputs.stage_entries(program):
        call = entry.body.statements[0].initial_value
        assert [a.name for a in call.arguments] == ["gid"]


def test_later_stage_local_helper_can_require_a_lane():
    program = _program("""compute { void main() {} }
        compute {
            uint helper() { return gl_SubgroupInvocationID; }
            void main() { uint x = helper(); }
        }""")
    assert inputs.pass_builtin_inputs(program, "metal") == 1
    first, second = inputs.stage_entries(program)
    assert not first[1].parameters
    assert len(second[2][0].parameters) == 1


def test_overloads_of_an_entry_share_its_reads():
    program = _program(
        "uint main(uint x) { return x; }"
        + "compute { void main() { uint x = gl_SubgroupInvocationID; } }" * 2
    )
    assert inputs.pass_builtin_inputs(program, "metal") == 2
    assert len(program.functions[0].parameters) == 2


def test_metal_still_reports_unsupported_builtin_in_a_later_kernel():
    program = _program(
        "compute { void main() {} } compute { void main() { uint x = gl_SMIDNV; } }"
    )
    with pytest.raises(BuiltinValueUnsupportedError, match="gl_SMIDNV"):
        inputs.pass_builtin_inputs(program, "metal")
