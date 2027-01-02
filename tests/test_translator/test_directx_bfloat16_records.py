"""Repeated HLSL structure fields need one bfloat16 check per distinct type."""

import pytest

from crosstl.translator.codegen.directx_codegen import (
    DirectXBFloat16UnsupportedError,
    HLSLCodeGen,
)


def test_repeated_record_fields_do_not_multiply_bfloat16_checks(monkeypatch):
    generator = HLSLCodeGen()
    records = {f"T{i}": {"left": f"T{i+1}", "right": f"T{i+1}"} for i in range(10)}
    records["T10"] = {"value": "int"}
    generator.struct_member_types = records
    check = generator.hlsl_type_contains_bfloat16
    visited = []

    def track(name, seen=None):
        visited.append(name)
        return check(name, seen=seen)

    monkeypatch.setattr(generator, "hlsl_type_contains_bfloat16", track)
    assert not generator.hlsl_type_contains_bfloat16("T0")
    assert visited == [f"T{i}" for i in range(11)] + ["int"]

    records["T10"]["payload"] = "bfloat16[3]"
    assert generator.hlsl_type_contains_bfloat16("T0")


def test_repeated_fields_respect_aliases_and_the_current_ancestor_path():
    generator = HLSLCodeGen()
    generator.struct_member_types = {
        "Root": {"left": "Node[3]", "right": "Node[3]", "tail": "Tail"},
        "Node": {"parent": "Root"},
        "Tail": {"value": "Scalar"},
    }
    generator.hlsl_type_aliases = {"Scalar": "int"}
    assert not generator.hlsl_type_contains_bfloat16("Root")

    generator.hlsl_type_aliases["Scalar"] = "bfloat16_t"
    ancestors = {"Tail"}
    assert not generator.hlsl_type_contains_bfloat16("Root", seen=ancestors)
    assert ancestors == {"Tail"}
    assert generator.hlsl_type_contains_bfloat16("Root")
    with pytest.raises(DirectXBFloat16UnsupportedError) as error:
        generator.map_type("StructuredBuffer<Root>")
    assert error.value.reason == "unsupported-storage-shape"
    assert error.value.operation == "StructuredBuffer element"


def test_unhashable_member_and_early_bfloat16_match():
    class Spelling(str):
        __hash__ = None

    class Unused:
        def __str__(self):
            raise AssertionError("read a member after a positive match")

    generator = HLSLCodeGen()
    generator.struct_member_types = {
        "Root": {"a": Spelling("int"), "b": "vector<bfloat16, 2>", "c": Unused()}
    }
    assert generator.hlsl_type_contains_bfloat16("Root")
