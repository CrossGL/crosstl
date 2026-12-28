"""Round-trip the separate SPV_KHR and SPV_NV cooperative matrix contracts."""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.backend.SPIRV.assembly_validation import SpirvInvalidModuleError
from crosstl.backend.SPIRV.ray_tracing_import import SpirvInstructionUnsupportedError
from crosstl.backend.SPIRV.VulkanLexer import VulkanLexer
from crosstl.backend.SPIRV.VulkanParser import VulkanParser
from crosstl.translator import parse
from crosstl.translator.ast import CooperativeMatrixType
from crosstl.translator.codegen.ast_walk import walk_ast_values
from crosstl.translator.codegen.spirv_values import UnsupportedSPIRVFeatureError

PROFILE = "vulkan-cooperative-matrix"
USES = ("matrix_a", "matrix_b", "accumulator")


def _source(variant, role=0, component="OpTypeFloat 32", capability=""):
    use = " %use" if variant == "KHR" else ""
    return f"""OpCapability Shader
OpCapability VulkanMemoryModel
OpCapability CooperativeMatrix{variant}
{capability}
OpExtension "SPV_KHR_vulkan_memory_model"
OpExtension "SPV_{variant}_cooperative_matrix"
OpMemoryModel Logical VulkanKHR
OpEntryPoint GLCompute %main "main"
OpExecutionMode %main LocalSize 32 1 1
%void = OpTypeVoid
%fn = OpTypeFunction %void
%element = {component}
%uint = OpTypeInt 32 0
%scope = OpConstant %uint 3
%use = OpConstant %uint {role}
%rows = OpConstant %uint 8
%cols = OpConstant %uint 16
%mat = OpTypeCooperativeMatrix{variant} %element %scope %rows %cols{use}
%ptr = OpTypePointer Function %mat
%main = OpFunction %void None %fn
%start = OpLabel
%matrix = OpVariable %ptr Function
OpReturn
OpFunctionEnd
"""


def _validate(path):
    if shutil.which("spirv-as") and shutil.which("spirv-val"):
        binary = path.with_suffix(".spv")
        subprocess.run(
            ["spirv-as", "--target-env", "vulkan1.1", str(path), "-o", str(binary)],
            check=True,
        )
        subprocess.run(
            ["spirv-val", "--target-env", "vulkan1.1", str(binary)], check=True
        )


def _parse(source):
    return VulkanParser(VulkanLexer(source).tokenize()).parse()


def _translate(tmp_path, source, extension, target):
    path = tmp_path / ("source." + extension)
    path.write_text(source, encoding="utf-8")
    if extension == "spvasm":
        _validate(path)
    return crosstl.translate(str(path), backend=target, format_output=False)


def _check(tmp_path, assembly, variant):
    path = tmp_path / "roundtrip.spvasm"
    path.write_text(assembly, encoding="utf-8")
    assert f"OpCapability CooperativeMatrix{variant}\n" in assembly
    assert f'OpExtension "SPV_{variant}_cooperative_matrix"' in assembly
    assert "OpCapability VulkanMemoryModel" in assembly
    _validate(path)


@pytest.mark.parametrize(
    "variant,role", [("KHR", 0), ("KHR", 1), ("KHR", 2), ("NV", None)]
)
def test_variant_and_semantic_operands_survive_crossgl(tmp_path, variant, role):
    source = _source(variant, role or 0)
    info = _parse(source).spirv_types["%mat"]
    assert info["variant"] == variant
    assert info["use"] == ("%use" if role is not None else None)
    assert [info[k] for k in ("component_type", "scope", "rows", "columns")] == [
        "%element",
        "%scope",
        "%rows",
        "%cols",
    ]
    cgl = _translate(tmp_path, source, "spvasm", "cgl")
    matrices = [
        node
        for node in walk_ast_values(parse(cgl))
        if isinstance(node, CooperativeMatrixType)
    ]
    assert matrices
    for matrix in matrices:
        assert matrix.spirv_variant == variant
        assert matrix.use == (USES[role] if role is not None else "unspecified")
        assert matrix.scope == "subgroup"
        assert (matrix.rows, matrix.cols) == (8, 16)
    for body, suffix in [(source, "spvasm"), (cgl, "cgl")]:
        result = _translate(tmp_path, body, suffix, PROFILE)
        _check(tmp_path, result, variant)
        lines = [
            line.split()
            for line in result.splitlines()
            if "OpTypeCooperativeMatrix" in line
        ]
        assert len(lines) == 1
        _, _, op, component, *operands = lines[0]
        assert op == f"OpTypeCooperativeMatrix{variant}"
        assert f"{component} = OpTypeFloat 32\n" in result
        constants = dict(re.findall(r"(%\d+) = OpConstant %\d+ (\d+)\n", result))
        assert [int(constants[o]) for o in operands] == [3, 8, 16] + (
            [] if role is None else [role]
        )


@pytest.mark.parametrize(
    "component,capability",
    [
        ("OpTypeFloat 16", "Float16"),
        ("OpTypeFloat 64", "Float64"),
        ("OpTypeInt 32 1", ""),
        ("OpTypeInt 8 0", "Int8"),
        ("OpTypeInt 16 1", "Int16"),
        ("OpTypeInt 64 0", "Int64"),
    ],
)
def test_native_component_type_is_not_widened(tmp_path, component, capability):
    source = _source(
        "NV",
        component=component,
        capability=f"OpCapability {capability}" if capability else "",
    )
    result = _translate(tmp_path, source, "spvasm", PROFILE)
    _check(tmp_path, result, "NV")
    element = re.search(r"OpTypeCooperativeMatrixNV (%\d+)", result)[1]
    assert f"{element} = {component}\n" in result


@pytest.mark.parametrize(
    "variant,old,new",
    [
        ("KHR", " %cols %use", " %cols"),
        ("KHR", " %cols %use", " %cols %use %rows"),
        ("NV", " %rows %cols", " %rows"),
        ("NV", " %rows %cols", " %rows %cols %use"),
        ("KHR", "%uint 0\n%rows", "%uint 3\n%rows"),
        ("NV", "%uint 8", "%uint 0"),
        ("KHR", "%uint 16", "%uint 0"),
        ("KHR", "%uint 3", "%uint 2"),
        ("NV", "NV %element", "NV %void"),
        ("KHR", "KHR %element", "KHR %fn"),
        ("KHR", "%use = OpConstant %uint 0", "%use = OpConstant %element 0"),
        ("KHR", "%rows = OpConstant", "%rows = OpSpecConstant"),
        ("KHR", "%use = OpConstant %uint 0", "%use = OpUndef %uint"),
        (
            "KHR",
            "%use = OpConstant %uint 0",
            "%small = OpTypeInt 16 0\n%use = OpConstant %small 0",
        ),
        (
            "KHR",
            "%rows = OpConstant %uint 8",
            "%int = OpTypeInt 32 1\n%rows = OpConstant %int 0xffffffff",
        ),
        (
            "NV",
            "%rows = OpConstant %uint 8",
            "%int = OpTypeInt 32 1\n%rows = OpConstant %int -1",
        ),
        (
            "NV",
            "%cols = OpConstant %uint 16",
            "%int = OpTypeInt 8 0\n%cols = OpConstant %int 256",
        ),
        ("NV", "%scope %rows %cols", "%scope %rows %unknown"),
        ("KHR", "%rows %cols %use", "%rows %cols %fn"),
    ],
)
def test_invalid_operands_are_diagnosed(variant, old, new):
    source = _source(variant)
    assert source.count(old) == 1
    with pytest.raises(
        (SpirvInvalidModuleError, SpirvInstructionUnsupportedError),
        match="OpTypeCooperativeMatrix",
    ) as exc:
        _parse(source.replace(old, new))
    assert exc.value.code.startswith("project.translate.")


def test_equal_shapes_keep_distinct_variants_and_roles(tmp_path):
    source = (
        _source("KHR")
        .replace(
            "OpCapability Shader",
            "OpCapability Shader\nOpCapability CooperativeMatrixNV",
        )
        .replace(
            "OpMemoryModel", 'OpExtension "SPV_NV_cooperative_matrix"\nOpMemoryModel'
        )
        .replace(
            "%main = OpFunction",
            "%nv = OpTypeCooperativeMatrixNV %element %scope %rows %cols\n%nvptr = OpTypePointer Function %nv\n%main = OpFunction",
        )
        .replace(
            "%matrix = OpVariable %ptr Function",
            "%matrix = OpVariable %ptr Function\n%n = OpVariable %nvptr Function",
        )
    )
    cgl = _translate(tmp_path, source, "spvasm", "cgl")
    result = _translate(tmp_path, cgl, "cgl", PROFILE)
    for variant in ("NV", "KHR"):
        _check(tmp_path, result, variant)
        assert result.count(f"OpTypeCooperativeMatrix{variant} ") == 1


def test_hexadecimal_type_operands_retain_width_and_signedness():
    source = _source("KHR", component="OpTypeInt 0x10 0x0")
    assert _parse(source).spirv_types["%element"]["name"] == "u16"
    source = _source("NV", component="OpTypeFloat 0x10")
    assert _parse(source).spirv_types["%element"]["name"] == "half"


def test_khr_profile_does_not_assign_a_use_to_an_nv_matrix(tmp_path):
    with pytest.raises(UnsupportedSPIRVFeatureError, match="NV cooperative matrices"):
        _translate(tmp_path, _source("NV"), "spvasm", "vulkan-khr-cooperative-matrix")


@pytest.mark.parametrize("variant", ["KHR", "NV"])
def test_native_matrix_transfers_and_product_round_trip(tmp_path, variant):
    def matrix(role):
        use = "," + role if variant == "KHR" else ""
        return f"spirv_{variant.lower()}::CooperativeMatrix<float,8,8,subgroup{use}>"

    cgl = f"""
shader Transfer {{
    compute {{
        layout(local_size_x=32, local_size_y=1, local_size_z=1) in;
        layout(set=0, binding=0) buffer float* input;
        layout(set=0, binding=1) buffer float* output;
        void main() {{
            {matrix("matrix_a")} left;
            {matrix("matrix_b")} right;
            {matrix("accumulator")} result;
            cooperative_matrix_load(left, input, 8);
            cooperative_matrix_load(right, input + 64, 8, 0, true);
            result = cooperative_matrix_multiply(left, right);
            cooperative_matrix_store(output, result, 8);
        }}
    }}
}}
"""
    original = _translate(tmp_path, cgl, "cgl", PROFILE)
    other = "KHR" if variant == "NV" else "NV"
    for operation in ("Load", "Store", "MulAdd"):
        instruction = "OpCooperativeMatrix" + operation
        with pytest.raises(
            SpirvInstructionUnsupportedError,
            match="matching cooperative matrix variant",
        ):
            _parse(original.replace(instruction + variant, instruction + other))
    imported = _translate(tmp_path, original, "spvasm", "cgl")
    result = _translate(tmp_path, imported, "cgl", PROFILE)
    _check(tmp_path, result, variant)
    assert result.count(f"OpCooperativeMatrixMulAdd{variant}") == 1
    assert result.count(f"OpCooperativeMatrixStore{variant}") == 1
    assert result.count(f"OpTypeCooperativeMatrix{variant}") == (
        3 if variant == "KHR" else 1
    )
    loads = re.findall(
        rf"OpCooperativeMatrixLoad{variant} %\d+ %\d+ (%\d+) (%\d+)", result
    )
    assert len(loads) == 2
    for layout, operands in enumerate(loads):
        first, second = operands
        if variant == "NV":
            stride, order = first, second
            assert f"{order} = OpConstant{bool(layout)} " in result
        else:
            order, stride = first, second
            assert re.search(rf"{order} = OpConstant %\d+ {layout}\n", result)
        assert re.search(rf"{stride} = OpConstant %\d+ 8\n", result)

    # Address-of on an imported access chain still obeys the native pointer checks.
    for offset, diagnostic in (
        ("gl_LocalInvocationIndex", "subgroup-uniform"),
        ("1", "aligned"),
    ):
        invalid = imported.replace("&input[0].input[0]", f"&input[0].input[{offset}]")
        assert invalid != imported
        with pytest.raises(UnsupportedSPIRVFeatureError, match=diagnostic):
            _translate(tmp_path, invalid, "cgl", PROFILE)
