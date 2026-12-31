"""Preserve sharing and spelling when instantiating CUDA and HIP templates."""

import copy
from types import SimpleNamespace

from crosstl.backend.common_ast import (
    ArrayAccessNode,
    BinaryOpNode,
    CaseNode,
    FunctionNode,
    InitializerListNode,
    MemberAccessNode,
    ReturnNode,
    VariableNode,
)
from crosstl.backend.CUDA import record_templates as records
from crosstl.backend.CUDA import template_instances as templates


def test_cloned_nodes_are_private_to_the_instance_and_keep_shared_references():
    field = MemberAccessNode("T", "N")
    function = FunctionNode("T", "f", [], [BinaryOpNode(field, "+", field)])
    function.body_alias = function.body
    function.metadata = {"nodes": (field,), "source": ["T"]}
    function.recursive = function

    left = templates._copy_template(function)
    right = templates._copy_template(function)
    assert type(left) is FunctionNode
    assert left.recursive is left
    assert left.body is left.body_alias
    assert left.body[0].left is left.body[0].right
    assert left.body[0].left is left.metadata["nodes"][0]
    assert left.body[0].left is not field
    assert left.body[0].left is not right.body[0].left
    left.metadata["source"].append("float")
    assert function.metadata["source"] == right.metadata["source"] == ["T"]
    left.body[0].left.member = "width"
    assert field.member == right.body[0].left.member == "N"


def test_record_name_scan_skips_fixed_fields_and_nested_member_templates():
    field = MemberAccessNode("object", "ignore")
    nested = FunctionNode("Ignore", "inner", [], [VariableNode("Hidden", "v")])
    nested.template_parameters = ["T"]
    top = SimpleNamespace(
        body=[field, nested, {"ignored": ["Index<Size>", "Pair<Left, Right>"]}],
        types=("Flag", "Shared"),
        component="Skip",
    )
    before = copy.deepcopy(top)
    body, types = top.body, top.types
    assert records._words(top) == {
        "object",
        "Index",
        "Size",
        "Pair",
        "Left",
        "Right",
        "Flag",
        "Shared",
    }
    assert records._words(nested) == {"Ignore", "inner", "Hidden", "v"}
    assert top.body is body and top.types is types
    assert repr(top) == repr(before)


def test_substitution_keeps_bindings_local_and_skips_fixed_fields(monkeypatch):
    calls = []
    original = templates._replace_words

    def replace(text, bound, pattern):
        calls.append(text)
        return original(text, bound, pattern)

    monkeypatch.setattr(templates, "_replace_words", replace)
    for kind in ("float", "int"):
        field = MemberAccessNode("T", "T")
        body = [field, "T", "TT", '"T"', {"element": ("T", "T")}]
        templates._substitute(body, {"T": kind})
        assert field.object == kind
        assert field.member == "T"
        assert body[1:] == [kind, "TT", '"T"', {"element": (kind, kind)}]
    assert calls.count("T") == 2


def test_template_values_are_typed_before_their_uses_are_converted(monkeypatch):
    parameter = SimpleNamespace(is_type=False, kind="unsigned short", name="N")
    template = SimpleNamespace(template_parameters=[parameter])
    read = ArrayAccessNode("table", "N")
    result = ReturnNode("N")
    body = [
        VariableNode("auto", "n", InitializerListNode(["N"])),
        VariableNode("auto", "sum", InitializerListNode([BinaryOpNode("N", "+", "1")])),
        CaseNode("N", [read, result]),
        read,
    ]
    original = templates.walk
    visits = []

    def walk(node):
        if isinstance(node, FunctionNode):
            visits.append(node.name)
        return original(node)

    monkeypatch.setattr(templates, "walk", walk)
    for number, result_type in (("1", "auto"), ("2", "int")):
        function = FunctionNode(result_type, "f", [], templates._copy_template(body))
        templates._keep_value_types(function, template, {"N": number}, {})
        local, total, case, access = function.body
        assert local.vtype == "unsigned short"
        assert local.value.is_converted and local.value == number
        assert isinstance(total.value, BinaryOpNode)
        assert total.value.left == number and not total.value.left.is_converted
        subscript, returned = case.body
        assert access is subscript
        assert access.index.is_converted and case.value.is_converted
        assert returned.value.is_converted == (result_type == "int")
    assert result.value == read.index == "N"
    assert visits == ["f", "f"]
