"""Structural walks classify a field value once per type and keep the order and the alias rules they had.

``child_nodes``, :func:`~crosstl.translator.semantics.rewrite.child_slots` and the declared-name walks of
:mod:`~crosstl.translator.semantics.declared_types` dispatch on a per-type kind cache instead of a chain of
``isinstance`` checks. These tests pin what each walk yields for every kind of field, so the cache cannot change
a walk's order, its handling of aliases, or which containers it enters.
"""

import gc
import sys
import weakref

import pytest

from crosstl.translator import ast as A
from crosstl.translator.semantics import declared_types as D
from crosstl.translator.semantics import rewrite
from crosstl.translator.semantics.rewrite import (
    StageSlot,
    child_slot_list,
    child_slots,
    child_values,
    get_child,
)


class _ListSubclass(list):
    pass


class _DictSubclass(dict):
    pass


def _leaf(name):
    return A.IdentifierNode(name)


@pytest.mark.parametrize(
    ("value", "kind"),
    [
        (None, A.FIELD_LEAF),
        ("text", A.FIELD_LEAF),
        (3, A.FIELD_LEAF),
        (2.5, A.FIELD_LEAF),
        (True, A.FIELD_LEAF),
        (A.IdentifierNode("x"), A.FIELD_NODE),
        ([], A.FIELD_LIST),
        (_ListSubclass(), A.FIELD_LIST),
        (A.StageMap(), A.FIELD_STAGES),
        ({}, A.FIELD_DICT),
        (_DictSubclass(), A.FIELD_DICT),
        ((), A.FIELD_TUPLE),
        (set(), A.FIELD_SET),
        (frozenset(), A.FIELD_LEAF),
        (object(), A.FIELD_LEAF),
    ],
)
def test_field_kind_classifies_each_type(value, kind):
    assert A.field_kind(value) == kind
    # The second answer comes from the cache and agrees with the first.
    assert A.FIELD_KINDS[type(value)] == kind
    assert A.field_kind(value) == kind


def _node_with_every_field_kind():
    """A node whose fields hold every kind of value, with one child aliased under two names."""
    node = A.ASTNode()
    shared = _leaf("shared")
    node.first = shared
    node.alias = shared
    node.items = [_leaf("l0"), "skip", _leaf("l1"), [_leaf("nested")]]
    node.items_alias = node.items
    node.pair = (_leaf("t0"), _leaf("t1"))
    node.members = {"a": _leaf("d0"), "b": 7, "c": _leaf("d1")}
    node.unordered = {3}
    stages = A.StageMap()
    stages.append("vertex", _leaf("v0"))
    stages.append("vertex", _leaf("v1"))
    stages.append("fragment", _leaf("f0"))
    node.stages = stages
    node.count = 4
    node.label = "text"
    node.annotations = {"ignored": _leaf("annotation")}
    node.parent = _leaf("parent")
    return node


def _names(nodes):
    return [getattr(node, "name", None) for node in nodes]


def test_child_nodes_yield_each_child_object_once_in_field_order():
    node = _node_with_every_field_kind()
    assert _names(node.child_nodes()) == [
        "shared",
        "l0",
        "l1",
        "nested",
        "t0",
        "t1",
        "d0",
        "d1",
        "v0",
        "v1",
        "f0",
    ]


def test_child_nodes_release_transient_extension_field_names():
    class FieldName(str):
        pass

    root = A.ASTNode()
    field = FieldName("extension_payload")
    field_ref = weakref.ref(field)
    child = _leaf("x")
    setattr(root, field, child)
    assert list(root.child_nodes()) == [child]
    del field, root
    gc.collect()
    assert field_ref() is None


def test_child_nodes_skip_metadata_before_testing_field_values():
    class Annotations(dict):
        def __bool__(self):
            raise AssertionError("metadata is outside the structural walk")

    root = A.ASTNode()
    root.annotations = Annotations(hidden=_leaf("metadata"))
    root.item = _leaf("x")
    assert list(root.child_nodes()) == [root.item]


def test_walk_visits_the_nodes_child_nodes_yields():
    node = _node_with_every_field_kind()
    walked = list(node.walk())
    assert walked[0] is node
    assert _names(walked[1:]) == _names(node.child_nodes())


@pytest.mark.parametrize("slots", [child_slots, child_slot_list])
def test_single_field_slots_follow_the_value_when_a_leaf_is_replaced(slots):
    node = A.ASTNode()
    node.value = 1
    assert list(slots(node)) == []
    node.value = _leaf("x")
    assert list(slots(node)) == [("value", None)]
    node.value = _ListSubclass(["skip", _leaf("y")])
    assert list(slots(node)) == [("value", 1)]
    node.value = None
    assert list(slots(node)) == []


@pytest.mark.parametrize("slots", [child_slots, child_slot_list])
def test_child_slots_name_replaceable_slots_once_per_container(slots):
    node = _node_with_every_field_kind()
    assert list(slots(node)) == [
        ("first", None),
        ("items", 0),
        ("items", 2),
        ("members", "a"),
        ("members", "c"),
        ("stages", StageSlot("vertex", 0)),
        ("stages", StageSlot("vertex", 1)),
        ("stages", StageSlot("fragment", 0)),
    ]


def test_direct_children_snapshot_preserves_slot_order_and_aliases():
    node = _node_with_every_field_kind()
    slots = child_slot_list(node)
    values = child_values(node)
    assert values == [get_child(node, *slot) for slot in slots]
    assert _names(values) == ["shared", "l0", "l1", "d0", "d1", "v0", "v1", "f0"]
    node.items[0] = _leaf("new")
    assert values[1].name == "l0"
    assert get_child(node, *slots[1]) is node.items[0]
    assert child_values(node)[1] is node.items[0]


def test_child_snapshot_distinguishes_fields_from_items_after_late_aliases():
    node = A.ASTNode()
    a, b = _leaf("a"), _leaf("b")
    node.left = node.left_alias = a
    node.right = b
    node.items = [a, b]
    node.more = [a, b]
    node.items_alias = node.items
    node.more_alias = node.more
    node.right_alias = b

    # Each distinct list contributes both of its items, even if those
    # same nodes are direct children. An alias adds no second list.
    before = child_values(node)
    node.items[1] = a
    assert before == [a, b, a, b, a, b]
    assert child_values(node) == [a, b, a, a, a, b]


def test_rewrite_walks_release_old_extension_layouts():
    class Name(str):
        pass

    def visit(index):
        node = A.ASTNode()
        field = Name(f"extension_{index}")
        node.__dict__[field] = _leaf("item")
        node.alias = node.__dict__[field]
        assert child_slot_list(node) == [(field, None)]
        assert list(child_slots(node)) == [(field, None)]
        assert child_values(node) == [node.alias]
        return weakref.ref(field)

    first = visit(0)
    for index in range(1, 1025):
        visit(index)
    gc.collect()
    assert first() is None
    visit(0)


def test_single_child_snapshot_tracks_field_kind_changes():
    node = A.ASTNode()
    node.item = None
    assert child_values(node) == []
    node.item = _leaf("direct")
    assert child_values(node) == [node.item]
    node.item = _ListSubclass([0, _leaf("element")])
    assert child_values(node) == [node.item[1]]
    node.item = "empty"
    assert child_values(node) == []


def test_slot_list_snapshots_mixed_fields_and_rechecks_a_new_leaf_type():
    class Label:
        pass

    node = A.ASTNode()
    node.label = Label()
    node.items = [_leaf("a"), 1]
    node.alias = node.items
    node.last = _leaf("b")
    before = child_slot_list(node)
    assert A.FIELD_KINDS[Label] == A.FIELD_LEAF

    node.label = node.last
    node.items.reverse()
    assert before == [("items", 0), ("last", None)]
    assert child_slot_list(node) == [("label", None), ("items", 1)]


@pytest.mark.parametrize("slots", [child_slots, child_slot_list])
def test_alias_checks_distinguish_equal_containers_and_late_aliases(slots):
    node = A.ASTNode()
    child = _leaf("x")
    node.a = [child]
    node.b = [child]
    node.c = [child]
    node.d = [child]
    node.alias_c = node.c
    node.alias_b = node.b
    node.alias_a = node.a
    node.alias_d = node.d
    assert list(slots(node)) == [("a", 0), ("b", 0), ("c", 0), ("d", 0)]


def test_child_slots_keep_original_fields_but_visit_live_list_items():
    node = A.ASTNode()
    node.first = _leaf("first")
    node.items = [_leaf("old"), None]
    node.last = _leaf("last")
    slots = child_slots(node)
    assert next(slots) == ("first", None)
    node.last = node.first
    node.extra = _leaf("extra")
    node.items[0] = None
    node.items[1] = _leaf("new")
    assert list(slots) == [("items", 1), ("last", None)]


def test_declared_type_walk_children_keep_aliases_and_skip_sets():
    node = _node_with_every_field_kind()
    assert _names(D._children(node)) == [
        "shared",
        "shared",
        "l0",
        "l1",
        "l0",
        "l1",
        "t0",
        "t1",
        "d0",
        "d1",
        "v0",
        "v1",
        "f0",
    ]
    walked = list(D._nodes(node))
    assert walked[0] is node
    assert _names(walked[1:]) == [
        "shared",
        "l0",
        "l1",
        "t0",
        "t1",
        "d0",
        "d1",
        "v0",
        "v1",
        "f0",
    ]


def test_single_type_walk_releases_child_lists_but_keeps_removed_nodes(monkeypatch):
    root = A.ASTNode()
    root.first = _leaf("a")
    root.second = _leaf("b")
    first = weakref.ref(root.first)
    child_lists = []
    collect = D._child_list

    def observe(node):
        children = _ListSubclass(collect(node))
        child_lists.append(weakref.ref(children))
        return children

    monkeypatch.setattr(D, "_child_list", observe)
    walk = D._nodes(root)
    assert next(walk) is root
    assert next(walk) is root.first
    del root.first
    assert next(walk) is root.second
    gc.collect()
    assert child_lists[0]() is None
    # A rewriting pass may detach a visited node. Its id must not be reused while walking.
    assert first() is not None
    assert list(walk) == []


def test_type_walk_reuses_shared_children_and_applies_skip_per_walk(monkeypatch):
    root = A.ASTNode()
    root.first = _leaf("a")
    root.second = _leaf("b")
    calls = []
    collect = D._child_list

    def count(node):
        calls.append(node)
        return collect(node)

    monkeypatch.setattr(D, "_child_list", count)
    with D.shared_child_lists():
        assert list(D._nodes(root, {id(root.first)})) == [root, root.second]
        assert list(D._nodes(root)) == [root, root.first, root.second]
        assert calls == [root, root.second, root.first]
        explicit = {}
        assert list(D._nodes(root, children_of=explicit)) == [
            root,
            root.first,
            root.second,
        ]
        assert explicit[id(root)] == [root.second, root.first]
    root.first = _leaf("replacement")
    assert list(D._nodes(root)) == [root, root.first, root.second]


def _program_with_dead_helper():
    helper = A.FunctionNode(
        "unused_helper", A.PrimitiveType("void"), [], A.BlockNode([])
    )
    entry = A.FunctionNode("main", A.PrimitiveType("void"), [], A.BlockNode([]))
    stage = A.StageNode(A.ShaderStage.COMPUTE, entry)
    program = A.ShaderNode(
        "P",
        A.ExecutionModel.COMPUTE_KERNEL,
        stages={A.ShaderStage.COMPUTE: stage},
        functions=[helper],
    )
    return program, helper


def test_shared_dead_functions_computes_once_and_returns_copies(monkeypatch):
    program, helper = _program_with_dead_helper()
    calls = []
    find = D._find_dead_functions

    def counting(program, *args, **kwargs):
        calls.append(program)
        return find(program, *args, **kwargs)

    monkeypatch.setattr(D, "_find_dead_functions", counting)
    with D.shared_dead_functions():
        first = D._dead_functions(program)
        assert first == {id(helper)}
        first.clear()
        assert D._dead_functions(program) == {id(helper)}
    assert len(calls) == 1
    # Outside the block every call computes the answer again.
    assert D._dead_functions(program) == {id(helper)}
    assert len(calls) == 2


@pytest.mark.parametrize(
    "read", [A.ASTNode.child_nodes, child_slots, child_slot_list, child_values]
)
def test_wide_nodes_check_field_aliases_in_linear_work(monkeypatch, read):
    node = A.ASTNode()
    fields = [f"child_{i}" for i in range(128)]
    # Equal lists in distinct fields both count, but each list's alias does not.
    element = _leaf("same")
    for field in fields:
        setattr(node, field, [element])
    for field in reversed(fields):
        setattr(node, "alias_" + field, getattr(node, field))

    comparisons = 0

    class Identity(int):
        __hash__ = int.__hash__

        def __eq__(self, other):
            nonlocal comparisons
            comparisons += 1
            return int.__eq__(self, other)

    # Count membership probes, not wall time. All objects stay alive during the walk.
    owner = A if read is A.ASTNode.child_nodes else rewrite
    monkeypatch.setattr(owner, "id", lambda value: Identity(id(value)), raising=False)
    expected = (
        [(field, 0) for field in fields]
        if read in (child_slot_list, child_slots)
        else [element] * len(fields)
    )
    assert list(read(node)) == expected
    assert comparisons <= 2 * len(fields)


def test_deep_structural_containers_keep_order_and_repeated_siblings():
    left, middle, right = (_leaf(name) for name in ("left", "middle", "right"))
    value = middle
    for _ in range(sys.getrecursionlimit() // 2 + 1):
        value = [{"inner": (value,)}]
    root = A.ASTNode()
    root.payload = (left, value, right, value)
    references = [left, middle, right, middle]
    assert list(root.child_nodes()) == references
    assert list(A.iter_ast_child_nodes(root.payload)) == references
    assert list(root.walk()) == [root, left, middle, right]


def test_structural_container_cycle_is_not_a_shared_sibling():
    items = []
    items.append({"loop": (items,)})
    root = A.ASTNode()
    root.items = items
    with pytest.raises(RecursionError, match="cycle"):
        list(root.walk())


def test_shared_declaration_walk_reuses_only_complete_matching_orders(monkeypatch):
    program, helper = _program_with_dead_helper()
    other, _ = _program_with_dead_helper()
    whole = list(D._nodes(program))
    skip = {id(helper)}
    live = list(D._nodes(program, skip))
    reads = []

    def counted(node):
        reads.append(node)
        return id(node)

    monkeypatch.setattr(D, "id", counted, raising=False)
    with D.shared_child_lists():
        partial = D._nodes(program)
        assert next(partial) is program
        partial.close()
        assert list(D._nodes(program)) == whole
        assert list(D._nodes(program, skip)) == live
        reads.clear()
        assert list(D._nodes(program)) == whole
        assert list(D._nodes(program, skip.copy())) == live
        assert not reads
        skip.clear()
        skip.add(id(program))
        assert list(D._nodes(program, skip)) == []
        assert list(D._nodes(program, {id(helper)})) == live
        assert next(D._nodes(other)) is other
        explicit = {}
        assert list(D._nodes(program, children_of=explicit)) == whole
        assert id(program) in explicit
    program.functions.clear()
    assert helper not in D._nodes(program)


def test_removing_an_open_template_invalidates_program_walks():
    from crosstl.translator import parse

    program = parse("""shader S {
        struct Unused<T> { T value; Missing scratch; }
        void f() {}
    }""")
    template = program.structs[0]
    skip = {id(program.functions[0])}
    with D.shared_child_lists():
        assert template in list(D._nodes(program))
        assert template in list(D._nodes(program, skip))
        D.refuse_undeclared_types(program, "rust")
        assert template not in program.structs
        assert template not in D._nodes(program)
        assert template not in D._nodes(program, skip)
