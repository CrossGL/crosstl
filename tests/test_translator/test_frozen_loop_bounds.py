"""Closed-entry proofs for private array accesses in inactive helper loops."""

import pytest

from crosstl.translator import parse
from crosstl.translator.ast import ForNode, IdentifierNode
from crosstl.translator.frozen_specializations import (
    fold_frozen_specialization_branches,
)
from tests.test_translator.test_frozen_specializations import _translate

SOURCE = """shader steps {
    const int inactive = 0;
    const int active = 1;
    void update(int count) {
        int pre = 5;
        for (int i = 0; i < count; ++i) { pre += i; }
    }
    compute {
        void main() { update(false ? active : inactive); }
    }
}"""
FROZEN = [dict(name="inactive", dtype="int", frozen=True, id=10, value=0)]


def _fold(program, records=FROZEN, entry="main"):
    return fold_frozen_specialization_branches(program, records, entry_point=entry)


def test_all_calls_prove_zero_without_removing_the_preamble_or_call():
    program = parse(
        SOURCE.replace(
            "void main() {",
            "void main() { update(inactive); update(true ? inactive : active);",
        )
    )
    statements = program.functions[0].body.statements
    preamble = statements[0]
    calls = next(iter(program.stages.values())).entry_point.body.statements
    before = list(calls)
    _fold(program)
    assert statements == [preamble]
    assert len(calls) == 3 and calls == before


@pytest.mark.parametrize(
    "old,new",
    [
        ("false ?", "true ?"),
        ("false ?", "active == 1 ?"),
        ("inactive = 0", "inactive = 1"),
        ("int inactive", "uint inactive"),
        ("void main() {", "void main() { update(active);"),
        ("void main() {", "void main() { int inactive = 2;"),
        ("void main() {", "void main() { update();"),
        ("int pre = 5;", "int pre = count++;"),
        ("int pre = 5;", "count = 3;"),
        ("int pre = 5;", "int count = 1; int pre = count;"),
        ("int i = 0", "int i = -1"),
        ("int i = 0", "uint i = 0"),
        ("int i = 0", "int i = 1"),
        ("int i = 0", "int i = side_effect()"),
        ("i < count", "i <= count"),
        ("i < count", "i < i"),
        ("i < count", "pre < count"),
        ("void update(int", "void update(float"),
        ("void update(int", "void update(int n) {} void update(int"),
    ],
)
def test_unproven_bounds_keep_the_loop(old, new):
    program = parse(SOURCE.replace(old, new))
    _fold(program)
    assert isinstance(program.functions[-1].body.statements[-1], ForNode)


@pytest.mark.parametrize("entry", [None, "missing", "update"])
def test_ordinary_functions_are_not_closed_shader_entries(entry):
    program = _fold(parse(SOURCE), entry=entry)
    assert isinstance(program.functions[0].body.statements[-1], ForNode)


@pytest.mark.parametrize(
    "change", ["unfrozen", "nonzero", "bool", "inout", "address", "escape", "generic"]
)
def test_unknown_or_mutable_uses_cannot_prove_zero(change):
    program = parse(SOURCE)
    helper = program.functions[0]
    records = FROZEN
    if change == "unfrozen":
        records = []
    elif change == "nonzero":
        records = [dict(FROZEN[0], value=1)]
    elif change == "bool":
        records = [dict(FROZEN[0], dtype="bool", value=False)]
    elif change == "inout":
        helper.parameters[0].qualifiers = ["inout"]
    elif change == "address":
        helper.parameters[0].is_mutable = True
    elif change == "escape":
        helper.body.statements[0].initial_value = IdentifierNode("update")
    elif change == "generic":
        helper.generic_params = [IdentifierNode("T")]
    _fold(program, records)
    assert isinstance(helper.body.statements[-1], ForNode)


METAL = """#include <metal_stdlib>
using namespace metal;
constant int iterations [[function_constant(10)]];
constant int extra [[function_constant(11)]];
void update(thread float* values, int count) {
    int start = 0;
    for (int i = 0; i < count; ++i) {
        values[start + 8] = 11.0f;
    }
}
kernel void read_value(device float* output [[buffer(0)]]) {
    float values[2];
    values[0] = 2.0f;
    update(values, false ? extra : iterations);
    output[0] = values[0];
}
"""


@pytest.mark.parametrize("target", ["opengl", "directx"])
def test_active_out_of_bounds_private_view_still_refused(tmp_path, target):
    def translate(steps):
        return _translate(
            tmp_path / str(steps),
            target,
            source=METAL,
            values={"iterations": steps, "extra": 1},
        )

    inactive = translate(0)
    assert inactive["summary"]["translatedCount"] == 1, inactive["diagnostics"]
    active = translate(1)
    assert active["summary"]["translatedCount"] == 0
    error = active["diagnostics"][0]
    assert error["code"] == f"project.translate.{target}-private-pointer-unsupported"
    assert error["details"]["privatePointer"]["reason"] == "view-out-of-bounds"
