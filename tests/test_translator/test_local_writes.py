"""What a call can change is read from the functions, so that harmless values need no temporary."""

import pytest

import crosstl.translator
from crosstl.translator.semantics.hub_types import iter_functions
from crosstl.translator.semantics.local_writes import (
    functions_writing_only_locals,
    may_change,
)

_PROGRAM = """
shader Writes {
    int total;
    struct Pair { int first; int cells[2]; };
    int own(int x) { int r = x; for (int i = 0; i < 3; i++) { r += i * x; } x = r; return x; }
    int own_array(int x) { int r[2]; r[0] = x; r[1] = x + 1; return r[0] * r[1]; }
    int own_member(Pair p) { p.first += 1; return p.first; }
    int member_array(Pair p) { p.cells[0] = 1; return p.first; }
    int calls_own(int x) { return own(x) + abs(x); }
    int shared(int x) { total = x; return x; }
    int shadowed(int x) { { int total = x; total++; } total = x; return x; }
    int calls_shared(int x) { return shared(x); }
    int stepped(inout int x) { x++; return x; }
    int stored(RWStructuredBuffer<int> cells, int x) { cells[0] = x; return x; }
    int recursive(int x) { return x > 0 ? recursive(x - 1) : 0; }
    int read(RWStructuredBuffer<int> cells, int x) { int r = cells[x]; r *= 2; return r; }

    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {
            int v = 1;
            int w = 2;
            int cells[2];
            v += VALUE;
        }
    }
}
"""


def _parse(value="1"):
    return crosstl.translator.parse(_PROGRAM.replace("VALUE", value))


def test_functions_that_write_only_their_own_variables():
    assert functions_writing_only_locals(_parse()) == {
        "main",
        "own",
        "own_array",
        "own_member",
        "calls_own",
        "read",
    }


@pytest.mark.parametrize(
    "value, changes",
    [
        ("w + 1", False),
        ("w++", False),
        ("v++", True),
        ("(v = 3)", True),
        ("own(v)", False),
        ("shared(w)", False),
        ("stepped(w)", False),
        ("stepped(v)", True),
        ("max(v, w)", False),
    ],
)
def test_a_value_changes_the_local_variable_it_names(value, changes):
    program = _parse(value)
    main = next(f for f in iter_functions(program) if f.name == "main")
    assignment = main.body.statements[-1]
    assignment = getattr(assignment, "expression", assignment)
    harmless = functions_writing_only_locals(program)
    local = {"v", "w", "cells"}.__contains__
    assert may_change(assignment.value, assignment.target, harmless, local) is changes


def test_memory_and_indices_count_as_parts_of_the_target():
    program = _parse("stepped(w)")
    main = next(f for f in iter_functions(program) if f.name == "main")
    assignment = main.body.statements[-1]
    assignment = getattr(assignment, "expression", assignment)
    names = crosstl.translator.parse(_PROGRAM.replace("v += VALUE;", "cells[w] += 1;"))
    indexed = next(f for f in iter_functions(names) if f.name == "main")
    target = indexed.body.statements[-1]
    target = getattr(target, "expression", target).target
    # The call may step the index, and with memory as the target any function may write to it.
    assert may_change(assignment.value, target, frozenset(), lambda name: True)
    assert may_change(
        assignment.value, assignment.target, frozenset(), lambda name: False
    )
