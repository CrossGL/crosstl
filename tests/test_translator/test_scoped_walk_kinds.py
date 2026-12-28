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
