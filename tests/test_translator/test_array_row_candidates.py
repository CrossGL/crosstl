"""Array rows are collected in order before a target decides which to wrap."""

from crosstl.translator import ast as A
from crosstl.translator import parse
from crosstl.translator.semantics import array_element_buffers as rows


def _row(size):
    return A.ArrayType(A.PrimitiveType("uint"), size)


def test_a_late_array_pointer_also_wraps_earlier_text_and_storage_rows(monkeypatch):
    program = parse("shader Example { void first() {} void second() {} }")
    early = A.NamedType("StructuredBuffer", [_row("2")])
    bound = A.ArrayType(_row(3), None)
    later = A.NamedType("ptr", [_row(A.LiteralNode(4, A.PrimitiveType("int")))])
    program.functions[0].parameters = [
        A.ParameterNode("early", early),
        A.ParameterNode("bound", bound, resource_qualifiers=["storage"]),
    ]
    program.functions[1].parameters = [A.ParameterNode("later", later)]
    scans = []
    original = rows._nodes

    def record(node):
        if node is program:
            scans.append(node)
        return original(node)

    monkeypatch.setattr(rows, "_nodes", record)
    rows.wrap_array_elements(program, "opengl")
    assert scans == [program]
    assert [structure.name for structure in program.structs] == [
        "cgl_elements_uint_2",
        "cgl_elements_uint_4",
        "cgl_elements_uint_3",
    ]
    assert early.generic_args[0].name == "cgl_elements_uint_2"
    assert later.generic_args[0].name == "cgl_elements_uint_4"
    assert bound.element_type.name == "cgl_elements_uint_3"


def test_a_text_sized_pointer_by_itself_is_not_evidence_of_a_row():
    program = parse("shader Example { void run() {} }")
    array = _row("8")
    holder = A.NamedType("ptr", [array])
    program.functions[0].parameters = [A.ParameterNode("values", holder)]
    rows.wrap_array_elements(program, "cuda")
    assert not program.structs
    assert holder.generic_args[0] is array
