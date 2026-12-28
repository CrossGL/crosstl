"""Slang dynamic objects use checked, named implementations and the original method bodies."""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.slang_refusals import SlangLoweringRefused
from tests.kernel_value_helpers import run_code

SOURCE = """shader DynamicObject {
    trait IValue {
        fn get(self) -> int;
    }
    struct DataValue {
        int payload;
        int get() { return payload ^ 13; }
    }
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer int* iin;
        buffer int* outp;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            DataValue data;
            data.payload = iin[i];
            IValue object = createDynamicObject<IValue, DataValue>(0u, data);
            outp[i] = object.get();
        }
    }
}
"""


def translate(tmp_path, source):
    path = tmp_path / "dynamic.cgl"
    path.write_text(source)
    return crosstl.translate(str(path), "slang", format_output=False)


def test_interface_calls_the_lowered_method_even_after_a_name_collision(tmp_path):
    source = SOURCE.replace(
        "    compute {", "    int DataValue_get(int x) { return x; }\n    compute {"
    )
    result = translate(tmp_path, source)
    assert "interface IValue" in result
    assert "struct DataValue : IValue" in result
    assert "return receiver.payload ^ 13;" in result
    helper = next(
        line.split("(")[0].split()[1]
        for line in result.splitlines()
        if "(DataValue receiver)" in line
    )
    assert helper != "DataValue_get"
    assert f"return {helper}(this);" in result


def test_a_user_function_named_create_dynamic_object_remains_a_call(tmp_path):
    source = """shader Own {
      int createDynamicObject(int x) { return x + 4; }
      int f(int x) { return createDynamicObject(x); }
    }"""
    assert "return createDynamicObject(x);" in translate(tmp_path, source)


@pytest.mark.parametrize(
    "original,replacement,reason",
    [
        ("IValue, DataValue", "int", "implementation"),
        ("0u, data", "i, data", "literal type ID"),
        ("0u, data", "1u, data", "literal type ID"),
        ("0u, data", "0u, i", "payload"),
        ("0u, data", "0u", "typed payload"),
        ("int get()", "int miss()", "implementation"),
        ("return payload", "payload++; return payload", "read-only"),
        ("-> int", "-> float", "implementation"),
    ],
)
def test_refuse_unlinked_interfaces_and_unknown_payloads(
    tmp_path, original, replacement, reason
):
    with pytest.raises(SlangLoweringRefused, match=reason):
        translate(tmp_path, SOURCE.replace(original, replacement))


def test_one_interface_cannot_use_two_payloads_at_zero(tmp_path):
    source = SOURCE.replace(
        "    compute {",
        "    struct B { int i; int get() { return i; } }\n    compute {",
    ).replace(
        "outp[i] = object.get();",
        """
        B b;
        b.i = 3;
        IValue other = createDynamicObject<IValue, B>(0u, b);
        outp[i] = object.get() + other.get();
    """,
    )
    with pytest.raises(SlangLoweringRefused, match="one read-only implementation"):
        translate(tmp_path, source)


@pytest.mark.parametrize("infer", [False, True])
@pytest.mark.parametrize("argument", [False, True])
def test_native_dispatch_reads_the_original_payload(tmp_path, infer, argument):
    source = SOURCE
    if infer:
        source = source.replace("IValue, DataValue", "IValue")
    if argument:
        source = (
            source.replace("fn get(self)", "fn get(self, salt: int)")
            .replace("int get()", "int get(int salt)")
            .replace("payload ^ 13", "payload ^ salt")
            .replace("object.get()", "object.get(13)")
        )
    code = translate(tmp_path, source)
    assert code.count("createDynamicObject<") == 1
    assert code.count("interface IValue") == 1
    assert "struct DataValue : IValue" in code
    if not all(map(shutil.which, ("slangc", "spirv-val", "spirv-dis"))):
        pytest.skip("needs slangc and SPIRV-Tools")
    shader, binary = tmp_path / "value.slang", tmp_path / "value.spv"
    shader.write_text(code)
    subprocess.run(
        [
            "slangc",
            str(shader),
            "-target",
            "spirv",
            "-entry",
            "main",
            "-profile",
            "spirv_1_5",
            "-conformance",
            "DataValue:IValue=0",
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run(["spirv-val", "--target-env", "vulkan1.2", str(binary)], check=True)
    assembly = subprocess.check_output(["spirv-dis", str(binary)], text=True)
    data = [0, 13, 42, -1, -2147483648, 2147483647]
    guard = [75, 83]
    buffers = [("i", data), ("i", [21] * len(data) + guard)]
    result = run_code(tmp_path, None, assembly, buffers, len(data))
    assert result == [data, [x ^ 13 for x in data] + guard]
