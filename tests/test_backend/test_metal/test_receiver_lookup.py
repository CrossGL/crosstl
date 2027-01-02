"""Receiver declarations and qualifiers stay together through a nested Metal call."""

from collections import Counter

import pytest

from crosstl.backend.Metal.preprocessor import MetalPreprocessor

SOURCE = """
struct Cell { float x; float load() const device { return x; } };
struct Row { Cell cells[2]; };
using Alias = Row;
kernel void run(device const Alias* rows [[buffer(0)]],
                device float* out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    out[i] = rows[i].cells[0].load() + rows[i].cells[1].load();
}
"""


def test_each_nested_call_reads_its_visible_declaration_once(monkeypatch):
    processor = MetalPreprocessor()
    visible = processor._visible_receiver_declaration_at
    reads = Counter()

    def counted(code, name, position):
        if name == "rows" and code.startswith("rows[i].cells", position):
            reads[id(code), position] += 1
        return visible(code, name, position)

    monkeypatch.setattr(processor, "_visible_receiver_declaration_at", counted)
    result = processor.preprocess(SOURCE)
    assert "Cell__load(rows[i].cells[0])" in result
    assert "Cell__load(rows[i].cells[1])" in result
    assert len(reads) >= 2
    assert set(reads.values()) == {1}


@pytest.mark.parametrize("access", [".", "->"])
def test_unfinished_member_access_does_not_index_past_the_source(access):
    processor = MetalPreprocessor()
    arg = "*" if access == "->" else ""
    code = f"Row{arg} rows; rows{access} "
    start = code.rindex("rows")
    assert (
        processor._try_rewrite_nested_member_call_at(
            code,
            start,
            "rows",
            start + 4,
            methods_by_struct={},
            template_methods_by_struct={},
            operator_call_structs=set(),
            variable_types={},
            structs_by_name={},
            buffer_element_types={},
            local_variable_types={},
            instantiated_template_functions={},
            field_variable_types={},
            field_structs_by_name={"Row": None},
            local_integral_constants=None,
            struct_type_aliases=None,
            type_aliases=None,
            type_alias_fallback_position=None,
            implicit_receiver_contract=None,
        )
        is None
    )
