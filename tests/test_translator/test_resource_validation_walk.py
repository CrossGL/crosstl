"""Resource validation keeps metadata, iteration order and transitive image accesses."""

from types import SimpleNamespace

from crosstl.translator import validation
from crosstl.translator.ast import FunctionCallNode, IdentifierNode
from crosstl.translator.codegen.image_access_contracts import (
    collect_function_image_access_requirements,
)


def test_resource_walk_keeps_metadata_and_respects_container_iteration():
    class Names(dict):
        def values(self):
            yield from super().values()

    class Rows(list):
        def __reversed__(self):
            raise AssertionError("read custom containers in their forward order")

    a, b, c, d = (IdentifierNode(x) for x in "abcd")
    a.annotations = Names(one=Rows([b, c]), two=(d,))
    b.parent = a
    d.shared = [a, b, c]
    assert list(validation._walk_ast([a, b])) == [a, b, c, d]


def test_resource_walk_does_not_classify_fields_by_type_equality():
    class Alias(type):
        def __eq__(self, other):
            return other is self or other is str

    class ExtraVariable(metaclass=Alias):
        name = "source"

    declaration = ExtraVariable()
    root = SimpleNamespace(annotations={"custom": declaration})
    assert list(validation._walk_ast(root)) == [root, declaration]


def test_resource_walk_observes_children_added_to_the_current_node():
    root = SimpleNamespace()
    first = SimpleNamespace(name="first")
    second = SimpleNamespace(name="second")
    nodes = validation._walk_ast(root)
    assert next(nodes) is root
    root.children = {"one": first, "two": second}
    assert next(nodes) is first
    root.children.clear()
    assert list(nodes) == [second]


def _call(name, argument):
    return FunctionCallNode(IdentifierNode(name), [IdentifierNode(argument)])


def test_image_access_propagation_starts_at_a_direct_parameter_access():
    top = SimpleNamespace(name="top", body=[_call("forward", "a")])
    forward = SimpleNamespace(name="forward", body=[_call("leaf", "b")])
    leaf = SimpleNamespace(name="leaf", body=[_call("imageLoad", "global_image")])
    entry = SimpleNamespace(name="main", body=[_call("top", "another_image")])
    scanned = []

    def walk(body):
        scanned.append(body)
        return iter(body)

    def requirements():
        return collect_function_image_access_requirements(
            [top, forward, leaf, entry],
            {"top": ["a"], "forward": ["b"], "leaf": ["c"], "main": []},
            walk,
            lambda call: call.function.name,
            lambda argument: argument.name,
        )

    assert requirements() == {}
    assert scanned == [top.body, forward.body, leaf.body]
    leaf.body.append(_call("imageStore", "c"))
    assert requirements() == {
        "top": {"a": "write"},
        "forward": {"b": "write"},
        "leaf": {"c": "write"},
    }
    top.body.append(_call("imageLoad", "a"))
    assert requirements() == {
        "top": {"a": "read_write"},
        "forward": {"b": "write"},
        "leaf": {"c": "write"},
    }
