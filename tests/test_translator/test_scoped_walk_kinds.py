"""The scope of a node depends on its class. Its children are read on each visit."""

from crosstl.translator import ast as A
from crosstl.translator import parse
from crosstl.translator.semantics.scoped_walk import ScopedWalker


def test_loop_and_block_subclasses_restore_the_outer_declaration_after_visiting_their_children():
    class Loop(A.ForNode):
        pass

    class Block(A.BlockNode):
        pass

    class Local(A.VariableNode):
        pass

    seen = []

    class Reader(ScopedWalker):
        def visit_declaration(self, node):
            seen.append(("before", self.scope.lookup(node.name).name))

        def visit(self, node):
            if isinstance(node, A.IdentifierNode):
                seen.append(("read", self.scope.lookup(node.name).name))

    program = parse("shader K { void read(int x) {} }")
    block = Block(
        [
            Local("x", A.PrimitiveType("float"), A.IdentifierNode("x")),
            A.IdentifierNode("x"),
        ]
    )
    loop = Loop(
        Local("x", A.PrimitiveType("uint"), A.IdentifierNode("x")),
        A.IdentifierNode("x"),
        None,
        block,
    )
    program.functions[0].body = Block([loop, A.IdentifierNode("x")])
    Reader(program).run_program()
    assert seen == [
        ("read", "int"),
        ("before", "int"),
        ("read", "uint"),
        ("read", "uint"),
        ("before", "uint"),
        ("read", "float"),
        ("read", "int"),
    ]


def test_replacements_and_new_fields_are_read_without_revisiting_aliases():
    program = parse("shader K { void read() {} }")
    assignment = A.AssignmentNode(
        A.IdentifierNode("first"), A.IdentifierNode("old"), "="
    )
    args = [A.IdentifierNode("one"), A.IdentifierNode("old")]
    call = A.FunctionCallNode(A.IdentifierNode("apply"), args)
    extra = A.IdentifierNode("last")
    extra.inner = A.IdentifierNode("inside")
    program.functions[0].body = A.BlockNode([assignment, call, extra])
    seen = []

    class Reader(ScopedWalker):
        def visit(self, node):
            if not isinstance(node, A.IdentifierNode):
                return
            seen.append(node.name)
            if node.name == "first":
                assignment.value = assignment.right = A.IdentifierNode("second")
            if node.name == "one":
                args[1] = A.IdentifierNode("two")
                args.append(A.IdentifierNode("late"))

    Reader(program).run_program()
    assert seen == ["first", "second", "apply", "one", "two", "inside", "last"]


def test_nested_functions_and_structures_do_not_contribute_identifiers():
    class Nested(A.FunctionNode):
        pass

    class Structure(A.StructNode):
        pass

    program = parse("shader K { void read() {} }")
    inner = A.BlockNode([A.IdentifierNode("local")])
    function = Nested("nested", A.PrimitiveType("void"), [], inner)
    structure = Structure("Record", [])
    structure.initializer = A.IdentifierNode("member")
    program.functions[0].body = A.BlockNode(
        [function, structure, A.IdentifierNode("outer")]
    )
    seen = []

    class Reader(ScopedWalker):
        def visit(self, node):
            if isinstance(node, A.IdentifierNode):
                seen.append(node.name)

    Reader(program).run_program()
    assert seen == ["outer"]


def test_slot_rewriter_reads_live_siblings_before_declaring_the_local(monkeypatch):
    from crosstl.translator.semantics import scoped_walk
    from crosstl.translator.semantics.rewrite import get_child

    program = parse("shader K { void read(int x) {} }")
    first = A.IdentifierNode("first")
    first.inner = A.IdentifierNode("nested")
    args = [first, A.IdentifierNode("old")]
    call = A.FunctionCallNode(A.IdentifierNode("apply"), args)
    local = A.VariableNode("x", A.PrimitiveType("float"), call)
    later = A.VariableNode("y", A.PrimitiveType("int"), A.IdentifierNode("x"))
    program.functions[0].body = A.BlockNode([local, later])
    read_slots = scoped_walk.child_slot_list
    visited, snapshots = [], {}

    def record(node):
        assert id(node) not in snapshots
        slots = read_slots(node)
        snapshots[id(node)] = slots
        return slots

    class Reader(ScopedWalker):
        def visit_slots(self, node, slots):
            assert slots is snapshots[id(node)]
            if node is first:
                args[1] = A.IdentifierNode("second")
            elif node is call:
                visited.extend(get_child(node, *slot).name for slot in slots)
            elif isinstance(node, A.VariableNode):
                visited.append((node.name, self.scope.lookup("x").name))

    monkeypatch.setattr(scoped_walk, "child_slot_list", record)
    Reader(program).run_program()
    assert visited == ["apply", "first", "second", ("x", "int"), ("y", "float")]


def test_rewriting_nested_struct_copies_updates_both_assignment_aliases():
    from crosstl.translator.semantics.struct_copies import unwrap_struct_copies

    def copied(expr):
        return A.FunctionCallNode(A.IdentifierNode("Pair"), [expr])

    program = parse("shader K { void read() {} }")
    program.structs = [A.StructNode("Pair", [])]
    source = A.VariableNode("src", A.NamedType("Pair"))
    value = A.IdentifierNode("src")
    local = A.VariableNode("other", A.NamedType("Pair"), copied(copied(value)))
    rhs = A.IdentifierNode("other")
    assignment = A.AssignmentNode(A.IdentifierNode("src"), copied(rhs), "=")
    program.functions[0].body = A.BlockNode([source, local, assignment])

    assert unwrap_struct_copies(program) == 3
    assert local.initial_value is value
    assert assignment.value is assignment.right is rhs


def test_slot_visitors_can_opt_in_to_childless_calls():
    program = parse("shader K { void read() {} }")
    call = A.FunctionCallNode("notify", [])
    program.functions[0].body = A.BlockNode([call])
    seen = []

    class Reader(ScopedWalker):
        def visit_slots(self, node, slots):
            seen.append((node, slots))

    reader = Reader(program)
    reader.run_program()
    assert seen == [(program.functions[0].body, [("statements", 0)])]
    reader.visit_empty_slots = True
    seen.clear()
    reader.run_program()
    assert seen == [(call, []), (program.functions[0].body, [("statements", 0)])]


def test_read_only_step_visitors_take_one_snapshot_per_visit(monkeypatch):
    from crosstl.translator.semantics import (
        call_argument_order,
        kept_subscripts,
        scoped_walk,
        value_steps,
    )

    program = parse("shader K { void read(int i) {} }")
    call = A.FunctionCallNode("f", [])
    # Both arguments are the same object. The call also has an ``args`` alias.
    outer = A.FunctionCallNode("g", [call, call])
    local = A.VariableNode("x", A.PrimitiveType("int"), outer)
    body = A.BlockNode([local])
    program.functions[0].body = body
    snapshot = scoped_walk.child_slot_list
    visits, calls = [], []

    def record(node):
        visits.append(node)
        return snapshot(node)

    def visit_call(self, node):
        calls.append(node)

    for module in (scoped_walk, value_steps, kept_subscripts):
        monkeypatch.setattr(module, "child_slot_list", record, raising=False)
    monkeypatch.setattr(value_steps.ValueStepTypes, "visit_call", visit_call)
    for visitor in (kept_subscripts._Repeated, call_argument_order._Reordered):
        visits.clear()
        calls.clear()
        visitor(program, "directx").run_program()
        assert visits == [body, local, outer, call, call]
        assert calls == [call, call, outer]


def test_expression_rewriters_share_the_slots_used_for_descent(monkeypatch):
    from crosstl.translator.semantics import (
        boolean_reductions,
        logical_wave_operations,
        null_resources,
        scoped_walk,
        wide_switches,
    )

    program = parse("shader K { void read() {} }")
    call = A.FunctionCallNode("f", [])
    outer = A.FunctionCallNode("g", [call, call])
    local = A.VariableNode("x", A.PrimitiveType("int"), outer)
    body = A.BlockNode([local])
    program.functions[0].body = body
    visits = []
    snapshot = scoped_walk.child_slot_list

    def count(node):
        visits.append(node)
        return snapshot(node)

    monkeypatch.setattr(scoped_walk, "child_slot_list", count)
    for module, visitor in (
        (boolean_reductions, boolean_reductions._BooleanReductions),
        (logical_wave_operations, logical_wave_operations._Operations),
        (null_resources, null_resources._Tests),
        (wide_switches, wide_switches._Switches),
    ):
        visits.clear()
        monkeypatch.setattr(module, "child_slots", count, raising=False)
        monkeypatch.setattr(module, "child_slot_list", count, raising=False)
        visitor(program).run_program()
        # The argument list has an alias. Its two references to f are
        # distinct argument positions and both must still be visited.
        assert visits == [body, local, outer, call, call]


def test_nested_scalar_reductions_see_the_outer_binding_in_a_local_initializer():
    from crosstl.translator.semantics.boolean_reductions import (
        lower_boolean_reductions,
    )

    program = parse("""shader K {
        bool f(int x) {
            if (x != 0) {
                bool x = all(any(x));
                return x;
            }
            return false;
        }
    }""")
    assert lower_boolean_reductions(program, "opengl") == 2
    local = next(
        n
        for n in program.walk()
        if isinstance(n, A.VariableNode)
        and n.name == "x"
        and n.initial_value is not None
    )
    call = local.initial_value
    assert call.function.name == "bool"
    assert call.arguments[0].name == "x"


def test_repeated_local_types_keep_each_initializer_and_scope(monkeypatch):
    from crosstl.translator.semantics import scoped_walk

    class Local(A.VariableNode):
        pass

    program = parse("shader K { void read(int x) {} }")
    first = Local("x", A.PrimitiveType("float"), A.IdentifierNode("x"))
    second = Local("x", A.PrimitiveType("bool"), A.IdentifierNode("x"))
    second.extra = A.IdentifierNode("x")
    program.functions[0].body = A.BlockNode(
        [first, A.BlockNode([second, A.IdentifierNode("x")]), A.IdentifierNode("x")]
    )
    seen = []
    checks = []

    def counted(value, types):
        if types is A.VariableNode:
            checks.append(type(value))
        return isinstance(value, types)

    class Reader(ScopedWalker):
        def visit(self, node):
            if isinstance(node, A.IdentifierNode):
                seen.append(self.scope.lookup(node.name).name)

    monkeypatch.setattr(scoped_walk, "isinstance", counted, raising=False)
    Reader(program).run_program()
    assert seen == ["int", "float", "float", "bool", "float"]
    assert len(checks) == len(set(checks))
