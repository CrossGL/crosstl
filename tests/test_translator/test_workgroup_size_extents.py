"""Arrays whose extent reads ``gl_WorkGroupSize`` (GLSL 4.60 section 7.1.3: a constant expression)."""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.ast import MemberAccessNode
from crosstl.translator.codegen import workgroup_size_extents
from crosstl.translator.codegen.glsl_stage_entries import OpenGLRepeatedStageEntryError
from crosstl.translator.codegen.lowering_refusals import LoweringRefused
from crosstl.translator.codegen.spirv_refusals import SpirvLoweringRefused
from crosstl.translator.codegen.workgroup_size_extents import (
    fold_workgroup_size_extents,
    program_workgroup_size,
)
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from tests.spirv_friendly_names import translate_spirv
from tests.stage_entry_helpers import translate_each_entry
from tools.coverage import validators

TILE = """#version 450
layout(LAYOUT) in;
layout(std430, binding = 0) buffer Out { float data[]; };
shared float tile[EXTENT];
void main() {
    uint i = gl_LocalInvocationID.x;
    tile[i] = float(i);
    barrier();
    data[gl_GlobalInvocationID.x] = tile[gl_WorkGroupSize.x - 1u - i];
}
"""

FIXED = "local_size_x = 64, local_size_y = 1, local_size_z = 1"
SPECIALIZED = (
    "local_size_x = 64, local_size_y = 1, local_size_z = 1, local_size_x_id = 3"
)

# The issue's reproducer: a constant and two arrays sized by a specialized gl_WorkGroupSize.
SPECARR = """#version 450
layout(local_size_x = 64, local_size_x_id = 3) in;
layout(std430, binding = 0) buffer Out { float data[]; };
const uint W = gl_WorkGroupSize.x * 2u;
shared float tile[gl_WorkGroupSize.x];
shared float wide[W];
void main() {
    uint i = gl_LocalInvocationID.x;
    tile[i] = float(i);
    wide[i] = 2.0 * float(i);
    barrier();
    data[gl_GlobalInvocationID.x] = tile[gl_WorkGroupSize.x - 1u - i] + wide[i];
}
"""

TWO_SIZES = """
shader main {
    shared float tile[gl_WorkGroupSize.x];
    compute {
        layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
        @ stage_entry
        void first(RWStructuredBuffer<float> data @buffer(0), uint lid @gl_LocalInvocationIndex) {
            tile[lid] = 1.0;
            buffer_store(data, lid, tile[lid]);
        }
    }
    compute {
        layout(local_size_x = 8, local_size_y = 1, local_size_z = 1) in;
        @ stage_entry
        void second(RWStructuredBuffer<float> data @buffer(1), uint lid @gl_LocalInvocationIndex) {
            tile[lid] = 2.0;
            buffer_store(data, lid, tile[lid]);
        }
    }
}
"""

REFUSED = (LoweringRefused, SpirvLoweringRefused)

HELPER = """#version 450
layout(local_size_x = 32) in;
layout(std430, binding = 0) buffer Out { uint data[]; };
uint width() { return gl_WorkGroupSize.x; }
void main() { data[gl_LocalInvocationID.x] = width(); }
"""


def _tile(layout=FIXED, extent="gl_WorkGroupSize.x"):
    return TILE.replace("LAYOUT", layout).replace("EXTENT", extent)


def _write(tmp_path, source, suffix=".comp"):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source)
    return path


def _translate(tmp_path, source, backend, suffix=".comp"):
    path = _write(tmp_path, source, suffix)
    if backend == "vulkan":
        return translate_spirv(path)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _run(command):
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr + result.stdout
    return result.stdout


def _glslang(tmp_path, code):
    if shutil.which("glslangValidator"):
        shader = tmp_path / "out.comp"
        shader.write_text(code)
        _run(["glslangValidator", "-V", str(shader), "-o", str(tmp_path / "out.spv")])


def _spirv_val(tmp_path, code):
    if shutil.which("spirv-as") and shutil.which("spirv-val"):
        asm, binary = tmp_path / "out.spvasm", tmp_path / "out.spv"
        asm.write_text(code)
        _run(["spirv-as", "--target-env", "vulkan1.0", str(asm), "-o", str(binary)])
        _run(["spirv-val", "--target-env", "vulkan1.0", str(binary)])


def _parse(source):
    return Parser(Lexer(source).get_tokens()).parse()


def test_glsl_declares_the_local_size_before_the_array_that_reads_it(tmp_path):
    code = _translate(tmp_path, _tile(), "opengl")

    layout = f"layout({FIXED}) in;"
    assert "shared float tile[gl_WorkGroupSize.x];" in code
    assert code.index(layout) < code.index("shared float tile")
    _glslang(tmp_path, code)


def test_glsl_declares_the_local_size_before_a_helper_that_reads_it(tmp_path):
    code = _translate(tmp_path, HELPER, "opengl")

    assert code.index("layout(local_size_x = 32") < code.index("uint width()")
    _glslang(tmp_path, code)


def test_glsl_keeps_a_specialized_extent_and_declares_its_ids_first(tmp_path):
    code = _translate(tmp_path, _tile(SPECIALIZED), "opengl")

    assert "shared float tile[gl_WorkGroupSize.x];" in code
    assert code.index("local_size_x_id = 3") < code.index("shared float tile")
    _glslang(tmp_path, code)


@pytest.mark.parametrize(
    "backend, declaration",
    [
        ("metal", "threadgroup float tile[64];"),
        ("directx", "groupshared float tile[64];"),
    ],
)
def test_msl_and_hlsl_size_the_array_with_the_declared_size(
    tmp_path, backend, declaration
):
    code = _translate(tmp_path, _tile(), backend)

    assert declaration in code
    assert "tile[gl_WorkGroupSize" not in code


def test_spirv_sizes_the_workgroup_array_with_a_constant_length(tmp_path):
    code = _translate(tmp_path, _tile(), "vulkan")

    assert "%_arr_float_int_64 = OpTypeArray %float %int_64" in code
    assert "%tile = OpVariable %_ptr_Workgroup__arr_float_int_64 Workgroup" in code
    assert "OpTypePointer Workgroup %_runtimearr" not in code
    _spirv_val(tmp_path, code)


@pytest.mark.parametrize("backend", ["metal", "directx", "vulkan"])
def test_an_extent_expression_of_components_is_folded(tmp_path, backend):
    extent = "gl_WorkGroupSize.x * 2u + gl_WorkGroupSize.y"
    code = _translate(
        tmp_path, _tile("local_size_x = 64, local_size_y = 3", extent), backend
    )

    if backend == "vulkan":
        assert "OpTypeArray %float %int_131" in code
        _spirv_val(tmp_path, code)
    else:
        assert "float tile[131];" in code


def test_a_specialized_extent_is_refused_for_metal(tmp_path):
    # MSL array bounds must be compile-time constants; SPIR-V and HLSL express the extent below.
    with pytest.raises(REFUSED, match=r"gl_WorkGroupSize\.x.*specializes"):
        _translate(tmp_path, _tile(SPECIALIZED), "metal")


def test_hlsl_sizes_arrays_and_constants_by_a_specialized_workgroup_size(tmp_path):
    code = _translate(tmp_path, SPECARR, "directx")
    size = "crossgl_workgroup_size_3"
    assert f"static const uint {size} = 64u;" in code
    assert f"static const uint W = ({size} * 2u);" in code
    assert f"groupshared float tile[{size}];" in code
    assert "groupshared float wide[W];" in code
    if validators.available("hlsl"):
        verdict = validators.validate("hlsl", code, "compute")
        assert verdict.accepted, verdict.log


def test_hlsl_constants_read_a_fixed_workgroup_size(tmp_path):
    code = _translate(tmp_path, SPECARR.replace(", local_size_x_id = 3", ""), "directx")
    assert "static const uint W = (64u * 2u);" in code


def test_spirv_sizes_arrays_and_constants_by_a_specialized_workgroup_size(tmp_path):
    code = _translate(tmp_path, SPECARR, "vulkan")

    spec = re.search(r"OpDecorate %(\S+) SpecId 3\b", code)
    assert spec, "no SpecId 3"
    assert re.search(rf"%{spec.group(1)} = OpSpecConstant %uint 64\b", code)
    assert (
        "%gl_WorkGroupSize = OpSpecConstantComposite %v3uint "
        f"%{spec.group(1)} %uint_1 %uint_1" in code
    )
    extract = re.search(
        r"%(\S+) = OpSpecConstantOp %uint CompositeExtract %gl_WorkGroupSize 0\b",
        code,
    )
    assert extract, "no CompositeExtract of the WorkgroupSize composite"
    assert f"%W = OpSpecConstantOp %uint IMul %{extract.group(1)} %uint_2" in code
    assert f"OpTypeArray %float %{extract.group(1)}" in code
    assert "OpTypeArray %float %W" in code
    assert "OpTypePointer Workgroup %_runtimearr" not in code
    _spirv_val(tmp_path, code)


def test_spirv_an_extent_expression_of_a_specialized_component_is_a_spec_op(tmp_path):
    extent = "gl_WorkGroupSize.x * 2u + gl_WorkGroupSize.y"
    code = _translate(
        tmp_path,
        _tile("local_size_x = 64, local_size_y = 3, local_size_x_id = 3", extent),
        "vulkan",
    )

    assert "CompositeExtract %gl_WorkGroupSize 0" in code
    assert "CompositeExtract %gl_WorkGroupSize 1" in code
    assert re.search(r"OpSpecConstantOp %uint IMul %\S+ %uint_2", code)
    length = re.search(r"%(\S+) = OpSpecConstantOp %uint IAdd %\S+ %\S+", code)
    assert length and f"OpTypeArray %float %{length.group(1)}" in code
    assert "OpTypePointer Workgroup %_runtimearr" not in code
    _spirv_val(tmp_path, code)


def test_spirv_a_fixed_workgroup_size_constant_folds(tmp_path):
    code = _translate(tmp_path, SPECARR.replace(", local_size_x_id = 3", ""), "vulkan")

    assert "OpSpecConstant" not in code
    assert "OpTypeArray %float %int_64" in code
    assert "%W = OpConstant %uint 128" in code
    assert "OpTypeArray %float %W" in code
    _spirv_val(tmp_path, code)


@pytest.mark.parametrize(
    "source",
    [
        # A struct member array.
        """#version 450
layout(local_size_x = 64, local_size_x_id = 3) in;
struct Tile { float v[gl_WorkGroupSize.x]; };
layout(std430, binding = 0) buffer Out { float data[]; };
shared Tile tile;
void main() { tile.v[0] = 1.0; data[0] = tile.v[0]; }
""",
        # A function-local array.
        """#version 450
layout(local_size_x = 64, local_size_x_id = 3) in;
layout(std430, binding = 0) buffer Out { float data[]; };
void main() {
    float local[gl_WorkGroupSize.x];
    local[0] = 1.0;
    data[0] = local[0];
}
""",
        # Extents built from values that follow the specialized size.
        """#version 450
layout(local_size_x = 64, local_size_x_id = 3) in;
layout(std430, binding = 0) buffer Out { float data[]; };
const uvec3 S = gl_WorkGroupSize;
const uint W = S.x * 2u;
shared float tile[S.x];
shared float wide[W + 1u];
void main() { tile[0] = 1.0; wide[0] = 2.0; data[0] = tile[0] + wide[0]; }
""",
    ],
)
def test_spirv_specialized_extents_in_other_positions(tmp_path, source):
    code = _translate(tmp_path, source, "vulkan")

    assert "CompositeExtract %gl_WorkGroupSize 0" in code
    assert "OpTypeArray %float" in code
    assert "OpTypePointer Workgroup %_runtimearr" not in code
    assert "OpTypePointer Function %_runtimearr" not in code
    _spirv_val(tmp_path, code)


def test_spirv_entries_specializing_differently_leave_a_shared_extent_without_a_size(
    tmp_path,
):
    source = TWO_SIZES.replace(
        "local_size_x = 64, local_size_y = 1, local_size_z = 1",
        "local_size_x = 64, local_size_y = 1, local_size_z = 1, local_size_x_id = 3",
    ).replace(
        "local_size_x = 8, local_size_y = 1, local_size_z = 1",
        "local_size_x = 8, local_size_y = 1, local_size_z = 1, local_size_x_id = 4",
    )

    with pytest.raises(REFUSED, match="different sizes"):
        _translate(tmp_path, source, "vulkan", suffix=".cgl")


@pytest.mark.parametrize("backend", ["metal", "directx", "vulkan"])
def test_entries_of_different_sizes_leave_a_shared_extent_without_a_size(
    tmp_path, backend
):
    with pytest.raises(REFUSED, match="different"):
        _translate(tmp_path, TWO_SIZES, backend, suffix=".cgl")


def test_glsl_gives_each_entry_its_own_size_for_a_shared_extent(tmp_path):
    # A GLSL unit holds one compute entry, so the file is refused whole and each entry, translated on its own,
    # declares the extent under its own local size, where gl_WorkGroupSize is a constant (GLSL 4.60 7.1.3).
    path = _write(tmp_path, TWO_SIZES, ".cgl")
    with pytest.raises(OpenGLRepeatedStageEntryError):
        crosstl.translate(str(path), backend="opengl")
    artifacts = translate_each_entry(path, "opengl", format_output=False)
    for name, size in (("first", 64), ("second", 8)):
        code = artifacts[("compute", name)]
        assert (
            f"layout(local_size_x = {size}, local_size_y = 1, local_size_z = 1) in;"
            in code
        )
        assert code.index("local_size_x") < code.index(
            "shared float tile[gl_WorkGroupSize.x];"
        )


def test_the_program_size_reports_why_a_component_has_no_value():
    ast = _parse(TWO_SIZES)

    sizes = program_workgroup_size(ast, "Metal")

    assert "different sizes (8, 64)" in sizes[0]
    assert sizes[1:] == [1, 1]


def test_folding_leaves_the_input_program_unchanged():
    ast = _parse(
        "shader s { shared float tile[gl_WorkGroupSize.y * 4]; compute { "
        "layout(local_size_x = 8, local_size_y = 2) in; void main() { tile[0] = 1.0; } } }"
    )
    refusals = []

    folded = fold_workgroup_size_extents(ast, "Metal", refusals.append)

    assert refusals == []
    assert isinstance(ast.global_variables[0].var_type.size.left, MemberAccessNode)
    assert folded.global_variables[0].var_type.size.value == 8


def _program_walks(monkeypatch, ast):
    walk = workgroup_size_extents.walk_ast_values
    roots = []

    def counted(value):
        if isinstance(value, type(ast)):
            roots.append(value)
        return walk(value)

    monkeypatch.setattr(workgroup_size_extents, "walk_ast_values", counted)
    return roots


def test_spirv_checks_a_program_with_fixed_arrays_once(monkeypatch):
    ast = _parse(
        "shader s { shared float tile[8]; compute { "
        "layout(local_size_x = 8) in; void main() { tile[0] = 1.0; } } }"
    )
    walks = _program_walks(monkeypatch, ast)

    assert fold_workgroup_size_extents(ast, "SPIR-V", pytest.fail) is ast
    assert walks == [ast]


@pytest.mark.parametrize("text_extent", [False, True])
def test_spirv_direct_and_dependent_arrays_share_a_walk_and_reserve_names(
    monkeypatch, text_extent
):
    ast = _parse("""
        shader s {
            const uint width = gl_WorkGroupSize.x * 2u;
            shared float first[width + 1u];
            shared float second[gl_WorkGroupSize.x];
            shared float third[gl_WorkGroupSize.x];
            compute {
                layout(local_size_x = 8, local_size_x_id = 3) in;
                void main() { uint crossgl_workgroup_size_extent_0 = 1u; }
            }
        }
    """)
    if text_extent:
        ast.global_variables[0].var_type.size = "width + 1u"
    walks = _program_walks(monkeypatch, ast)
    folded = fold_workgroup_size_extents(ast, "SPIR-V", pytest.fail)

    assert folded is not ast
    assert walks == [ast, folded]
    assert isinstance(ast.global_variables[1].var_type.size, MemberAccessNode)
    assert [v.var_type.size.name for v in folded.global_variables] == [
        "crossgl_workgroup_size_extent_2",
        "crossgl_workgroup_size_extent_1",
        "crossgl_workgroup_size_extent_1",
    ]
