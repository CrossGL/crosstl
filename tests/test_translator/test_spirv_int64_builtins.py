"""SPIR-V output of min, max, clamp, abs and sign on 64-bit integers.

GLSL.std.450 SMin/UMin/SMax/UMax/SClamp/UClamp/SAbs/SSign take integer operands of any width, so ``min(1l,
int64(x))`` lowers to ``SMin`` on ``%long`` exactly as a 32-bit ``min`` lowers to ``SMin`` on ``%int``. The unsigned
``sign`` is ``x > 0 ? 1 : 0`` in the operand's own width.
"""

import re
import shutil
import subprocess

import pytest

import crosstl


def spirv_for(body: str, tmp_path) -> str:
    source = tmp_path / "int64_builtins.cgl"
    source.write_text(f"""
    shader Int64Builtins {{
        compute {{
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
            buffer int64* o;
            buffer uint64* u;
            void main() {{
                uint i = gl_GlobalInvocationID.x;
                {body}
            }}
        }}
    }}
    """)
    return translate_with_named_types(source)


def translate_with_named_types(source) -> str:
    """The SPIR-V of ``source`` with integer types, and constants of them, named as spirv-dis names them."""
    spv = crosstl.translate(str(source), backend="vulkan", format_output=False)
    names = {}
    for result, width, signed in re.findall(
        r"^(%\d+) = OpTypeInt (\d+) ([01])$", spv, re.M
    ):
        names[result] = (
            f"%{'u' if signed == '0' else ''}{'long' if width == '64' else 'int'}"
        )
    for result, element, count in re.findall(
        r"^(%\d+) = OpTypeVector (%\d+) (\d)$", spv, re.M
    ):
        if element in names:
            names[result] = f"%v{count}{names[element][1:]}"
    for result in re.findall(r"^(%\d+) = OpTypeBool$", spv, re.M):
        names[result] = "%bool"
    for result, scalar, value in re.findall(
        r"^(%\d+) = OpConstant (%\d+) (\d+)$", spv, re.M
    ):
        if scalar in names:
            names[result] = f"{names[scalar]}_{value}"
    return re.sub(r"%\d+\b", lambda match: names.get(match[0], match[0]), spv)


def validate(spv_code: str, tmp_path) -> None:
    spirv_as = shutil.which("spirv-as")
    spirv_val = shutil.which("spirv-val")
    if not spirv_as or not spirv_val:
        pytest.skip("spirv-as and spirv-val are not installed")
    asm_path = tmp_path / "shader.spvasm"
    spv_path = tmp_path / "shader.spv"
    asm_path.write_text(spv_code)
    assemble = subprocess.run(
        [spirv_as, "--target-env", "vulkan1.1", str(asm_path), "-o", str(spv_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert assemble.returncode == 0, assemble.stderr
    result = subprocess.run(
        [spirv_val, "--target-env", "vulkan1.1", str(spv_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "body, instruction, result_type",
    [
        ("o[i] = min(1l, int64(int(i)));", "SMin", "long"),
        ("o[i] = max(int64(int(i)), -3l);", "SMax", "long"),
        ("o[i] = clamp(int64(int(i)), -2l, 7l);", "SClamp", "long"),
        ("u[i] = min(uint64(i), 3ul);", "UMin", "ulong"),
        ("u[i] = max(uint64(i), 3ul);", "UMax", "ulong"),
        ("u[i] = clamp(uint64(i), 1ul, 9ul);", "UClamp", "ulong"),
        ("o[i] = abs(int64(int(i)) - 5l);", "SAbs", "long"),
        ("o[i] = sign(int64(int(i)) - 5l);", "SSign", "long"),
        (
            "i64vec2 v = min(i64vec2(int64(int(i)), 2l), i64vec2(1l, 4l)); o[i] = v.x;",
            "SMin",
            "v2long",
        ),
        (
            "u64vec2 w = clamp(u64vec2(uint64(i), 4ul), 1ul, 9ul); u[i] = w.y;",
            "UClamp",
            "v2ulong",
        ),
    ],
)
def test_64_bit_integer_builtins_lower_to_glsl_std_450(
    body, instruction, result_type, tmp_path
):
    spv = spirv_for(body, tmp_path)
    assert re.search(
        rf"= OpExtInst %{result_type} %\d+ {instruction} ", spv
    ), f"no {instruction} on %{result_type}"
    validate(spv, tmp_path)


def test_unsigned_64_bit_sign_compares_and_selects_in_64_bits(tmp_path):
    spv = spirv_for("u[i] = sign(uint64(i));", tmp_path)
    assert re.search(r"= OpUGreaterThan %bool %\d+ %ulong_0\b", spv)
    assert re.search(r"= OpSelect %ulong %\d+ %ulong_1 %ulong_0\b", spv)
    validate(spv, tmp_path)


def test_metal_long_min_translates_to_spirv(tmp_path):
    source = tmp_path / "long_min.metal"
    source.write_text(
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "kernel void k(device long* o [[buffer(0)]], uint tid [[thread_position_in_grid]]) {\n"
        "  int count = int(tid);\n"
        "  o[tid] = min(1L, long(count));\n"
        "}\n"
    )
    spv = translate_with_named_types(source)
    assert re.search(r"= OpExtInst %long %\d+ SMin %long_1 %\d+", spv)
    validate(spv, tmp_path)
