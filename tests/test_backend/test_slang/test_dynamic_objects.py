"""Slang dynamic objects with one typed implementation linked at ID zero."""

import pytest

import crosstl
from crosstl.backend.slang.slang_object_nodes import ObjectProblem
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

PROGRAM = """interface IValue { int get(); }
struct DataValue : IValue {
    int payload;
    int get() { return payload ^ 13; }
}
RWStructuredBuffer<int> iin;
RWStructuredBuffer<int> outp;
[shader("compute")][numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    DataValue data;
    data.payload = iin[i];
    IValue object = createDynamicObject<IValue>(0u, data);
    outp[i] = object.get();
}
"""


def translate(tmp_path, source):
    path = tmp_path / "dynamic.slang"
    path.write_text(source)
    return crosstl.translate(str(path), "cgl", format_output=False)


@pytest.mark.parametrize("arguments", ["IValue", "IValue, DataValue"])
def test_dynamic_payload_uses_normal_interface_packing(tmp_path, arguments):
    source = PROGRAM.replace("<IValue>", f"<{arguments}>")
    assert translate(tmp_path, source) == translate(
        tmp_path, PROGRAM.replace("createDynamicObject<IValue>(0u, data)", "data")
    )


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_dynamic_method_reads_the_signed_value_once(tmp_path, target):
    data = [0, 13, 42, -1, -2147483648, 2147483647]
    guard = [75, 83]
    result = kernel_values(
        tmp_path,
        PROGRAM,
        target,
        [("i", data), ("i", [21] * len(data) + guard)],
        len(data),
        ".slang",
    )
    assert result == [data, [x ^ 13 for x in data] + guard]


@pytest.mark.parametrize(
    "call",
    [
        "createDynamicObject<IValue>(i, data)",
        "createDynamicObject<IValue>(1u, data)",
        "createDynamicObject<IValue>(0u, data.payload)",
        "createDynamicObject<IValue, uint>(0u, data)",
        "createDynamicObject<IValue>(0u)",
    ],
)
def test_does_not_guess_linker_ids_or_payload_layouts(tmp_path, call):
    with pytest.raises(ObjectProblem, match="dynamic object"):
        translate(
            tmp_path, PROGRAM.replace("createDynamicObject<IValue>(0u, data)", call)
        )


def test_multiple_conformers_need_a_linker_mapping(tmp_path):
    other = "struct Other : IValue { int x; int get() { return -x; } }\n"
    source = PROGRAM.replace("struct DataValue", other + "struct DataValue")
    with pytest.raises(ObjectProblem, match="one implementation"):
        translate(tmp_path, source)


def test_call_result_is_packed_once(tmp_path):
    source = """interface IValue { int get(); }
struct S : IValue { int x; int get() { return x; } }
S readValue(S value) { return value; }
IValue make(S value) { return createDynamicObject<IValue>(0u, readValue(value)); }"""
    written = translate(tmp_path, source)
    assert "return IValue_from_S(readValue(value));" in written
    assert written.count("readValue(value)") == 1


def test_user_generic_function_keeps_its_own_meaning(tmp_path):
    source = """struct DataValue { int x; }
T createDynamicObject<T>(uint id, T data) { return data; }
DataValue f(DataValue value) { return createDynamicObject<DataValue>(3u, value); }"""
    assert "return createDynamicObject<DataValue>(3u, value);" in translate(
        tmp_path, source
    )
