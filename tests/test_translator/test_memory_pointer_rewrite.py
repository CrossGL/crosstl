"""Pointer specialization scales with the number of distinct functions and bindings."""

from crosstl.translator import ast as A
from crosstl.translator import parse
from crosstl.translator.semantics import memory_pointers as pointers
from tests.kernel_value_helpers import kernel_values


def test_finding_unused_functions_does_not_rescan_all_instances():
    entries = " ".join(f"void f{i}() {{ }}" for i in range(128))
    program = parse(f"shader Wide {{ {entries} }}")
    lowering = pointers.PointerLowering(program, "slang", False)
    visits = 0

    class Instances(list):
        def __iter__(self):
            nonlocal visits
            for instance in super().__iter__():
                visits += 1
                yield instance

    lowering.instances = Instances()
    lowering.build()
    assert len(lowering.instances) == 128
    assert visits <= 3 * len(lowering.instances)


TWO_BINDINGS = """shader Values {
    struct Pair { int x; int y; }
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer int* left;
        buffer int* right;
        int unused(int* p) { return p[0]; }
        int bump(int* p, int x) {
            Pair pair = Pair(x, 3);
            return (p[0] += pair.x + pair.y);
        }
        void relay(int* p, int index) {
            int old = p[index++];
            p[index] = bump(p, old + 1) + 4;
        }
        void main() {
            relay(left, 1);
            relay(right, 1);
        }
    }
}"""


def test_new_instances_keep_their_bindings_and_expression_updates(tmp_path):
    result = kernel_values(
        tmp_path,
        TWO_BINDINGS,
        "slang",
        [("i", [10, 2, -1, 91]), ("i", [23, 7, -1, 92])],
        1,
        suffix=".cgl",
    )
    assert result[0] == [16, 2, 20, 91]
    assert result[1] == [34, 7, 38, 92]


def test_copying_an_expression_visits_an_extra_aliased_child_once():
    source = A.BinaryOpNode(A.IdentifierNode("x"), "+", A.IdentifierNode("y"))
    source.extra = source.second_name = A.IdentifierNode("z")
    source.parent = A.BlockNode([])
    source.annotations["test"] = True
    children = []

    class Writer(pointers.InstanceWriter):
        def _child(self, node, field, value):
            children.append(value.name)
            return A.IdentifierNode(value.name + "_new")

    copied = Writer.__new__(Writer)._copied(source)
    assert children == ["x", "y", "z"]
    assert copied.extra is copied.second_name
    assert copied.extra.name == "z_new" and source.extra.name == "z"
    assert copied.parent is None and source.parent is not None
    assert copied.annotations == source.annotations
    assert copied.annotations is not source.annotations


def test_an_extension_keeps_its_own_copy_protocol():
    class Extension(A.IdentifierNode):
        def __copy__(self):
            return Extension(self.name + "_copy")

    writer = pointers.InstanceWriter.__new__(pointers.InstanceWriter)
    assert writer._copied(Extension("x")).name == "x_copy"


def test_scalar_fields_do_not_need_an_alias_lookup(monkeypatch):
    from crosstl.translator.semantics import memory_pointer_rewrite

    seen = []

    def identity(value):
        seen.append(value)
        return id(value)

    writer = pointers.InstanceWriter.__new__(pointers.InstanceWriter)
    monkeypatch.setattr(memory_pointer_rewrite, "id", identity, raising=False)
    for node in (A.IdentifierNode("index"), A.LiteralNode(37, None)):
        copy = writer._copied(node)
        assert vars(copy) == vars(node)
        assert copy.annotations is not node.annotations
    assert not seen


def test_additional_fields_reuse_the_layout_but_read_the_current_value():
    class Writer(pointers.InstanceWriter):
        def _child(self, node, field, value):
            return A.IdentifierNode(value.name + "_copy")

        def _children(self, values, read=False):
            return [A.IdentifierNode(value.name + "_list") for value in values]

    writer = Writer.__new__(Writer)
    node = A.IdentifierNode("index")
    node.source_location = A.IdentifierNode("metadata")
    node.extra = node.alias = 37
    assert writer._copied(node).extra == 37
    node.extra = node.alias = A.IdentifierNode("x")
    first = writer._copied(node)
    assert first.extra is first.alias and first.extra.name == "x_copy"
    node.extra = node.alias = [A.IdentifierNode("y")]
    second = writer._copied(node)
    assert second.extra is second.alias and second.extra[0].name == "y_list"
    assert second.source_location is node.source_location
    assert node.extra[0].name == "y"


def test_extension_children_are_captured_before_rewriting_starts():
    class Extension(A.IdentifierNode):
        pass

    class Writer(pointers.InstanceWriter):
        def _child(self, node, field, value):
            if field == "first":
                node.second = A.IdentifierNode("changed")
            return A.IdentifierNode(value.name + "_copy")

    node = Extension("index")
    node.first, node.second = A.IdentifierNode("x"), A.IdentifierNode("y")
    result = Writer.__new__(Writer)._copied(node)
    assert node.second.name == "changed"
    assert result.first.name == "x_copy"
    assert result.second.name == "y_copy"
