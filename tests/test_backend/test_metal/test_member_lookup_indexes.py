"""Lookup must preserve every lowered member a name could denote."""

import weakref
from types import SimpleNamespace

import pytest

from crosstl.backend.Metal.MetalCrossGLCodeGen import MetalToCrossGLConverter
from crosstl.backend.Metal.value_receiver_calls import (
    ValueMemberNames,
    functions_called_on_values,
)


def _struct(name, namespace):
    return SimpleNamespace(name=name, namespace=namespace)


@pytest.mark.parametrize(
    "name, expected",
    [
        ("Box__read", "outer"),
        ("Box__Inner__read", ""),
        ("Raw___read", "first"),
        ("Other__read", ""),
        ("N__Alias__read", ""),
        ("Point__read", ""),
    ],
)
def test_member_lookup_considers_every_matching_owner_namespace(name, expected):
    converter = MetalToCrossGLConverter()
    converter.alias_template_structs = [
        _struct("Box", "outer"),
        _struct("Box__Inner", "second"),
        _struct("Raw", "first"),
        _struct("Raw_", "first"),
        _struct("Other", "left"),
        _struct("Other", "right"),
        _struct("N::Alias", "sanitized"),
    ]
    converter.current_function = _struct(name, None)
    assert converter.function_lookup_namespace() == expected
    converter.current_function.namespace = "explicit"
    assert converter.function_lookup_namespace() == "explicit"


def test_namespace_queries_scan_once_and_follow_a_new_program():
    class Structures(list):
        scans = 0

        def __iter__(self):
            self.scans += 1
            return super().__iter__()

    converter = MetalToCrossGLConverter()
    structs = Structures(_struct(f"Box{i}", "outer") for i in range(20))
    converter.alias_template_structs = structs
    for i in range(len(structs)):
        converter.current_function = _struct(f"Box{i}__member", "")
        assert converter.function_lookup_namespace() == "outer"
    assert structs.scans == 1
    converter.alias_template_structs = Structures(
        _struct(f"Box{i}", "other") for i in range(len(structs))
    )
    assert converter.function_lookup_namespace() == "other"
    previous = weakref.ref(converter.alias_template_structs)
    converter.reset_program_render_state()
    assert previous() is None
    assert converter.function_lookup_namespace() == ""


def test_value_calls_use_the_original_order_and_scan_names_once():
    names = [
        "Box__read",
        "free",
        "Row__crosstl_subscript",
        "Box___write",
        "Box__Inner__read",
        "Col__read",
        "Box__read",
    ]
    seen = []

    def declared():
        for name in names:
            seen.append(name)
            yield name

    index = ValueMemberNames(declared())
    assert functions_called_on_values("free(x);", index) == []
    assert not seen
    for source, expected in [
        ("f().write(); x->read();", [0, 3, 5, 6]),
        ("T().read(); y()[i];", [0, 2, 5, 6]),
        ("auto t = f();", [2]),
        ("x.Inner__read();", [4]),
        ("f().unknown();", []),
    ]:
        result = [names[i] for i in expected]
        assert functions_called_on_values(source, index) == result
        assert functions_called_on_values(source, names) == result
    assert seen == names
