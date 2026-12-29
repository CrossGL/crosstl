"""Discover possible uses and parameter names together before specializing."""

from types import SimpleNamespace

import pytest

from crosstl.translator.codegen.enum_utils import (
    collect_generic_enum_specializations,
    collect_generic_parameter_names,
    generic_specialization_inputs,
)
from crosstl.translator.codegen.generic_struct_utils import (
    collect_generic_struct_specializations,
)

DEFINITIONS = {"Box": {"name": "Box", "generic_params": ["T"], "members": []}}


def _instance(argument):
    return SimpleNamespace(name="Box", generic_args=[argument])


def _spell(node):
    (argument,) = node.generic_args
    return f"{node.name}<{getattr(argument, 'name', argument)}>"


@pytest.mark.parametrize(
    "collect",
    [collect_generic_enum_specializations, collect_generic_struct_specializations],
)
def test_late_parameter_declarations_exclude_earlier_dependent_uses(collect):
    later = SimpleNamespace(generic_params=[SimpleNamespace(name="Other")])
    nodes = [
        "Box<Other>",
        _instance("Other"),
        _instance("float"),
        "Box<Self>",
        {"more": ("Box<int>", later)},
    ]
    assert list(collect(nodes, DEFINITIONS, _spell)) == ["Box<float>", "Box<int>"]
    assert collect_generic_parameter_names(nodes) == {"Self", "Other"}


def test_collect_only_candidate_spellings_and_shared_type_nodes_in_source_order():
    shared = _instance("float")
    shared.back = shared
    nodes = [
        "ordinary_name",
        shared,
        "float4",
        "Box<int>[4]",
        SimpleNamespace(name="Box"),
        SimpleNamespace(name="Other", generic_args=["float"]),
        shared,
    ]
    names, candidates = generic_specialization_inputs(nodes, DEFINITIONS)
    assert names == {"Self"}
    assert candidates == [shared, "Box<int>[4]"]
    assert list(collect_generic_struct_specializations(nodes, DEFINITIONS, _spell)) == [
        "Box<float>",
        "Box<int>",
    ]


def test_name_only_query_accepts_nodes_without_a_hashable_name():
    declaration = SimpleNamespace(name=[], generic_params=[SimpleNamespace(name="N")])
    assert collect_generic_parameter_names(declaration) == {"Self", "N"}


def test_uses_in_text_can_include_a_definition_without_parameters():
    definitions = {"Unit": {"name": "Unit", "generic_params": [], "members": []}}
    assert list(
        collect_generic_struct_specializations(["Unit[2]"], definitions, _spell)
    ) == ["Unit"]
