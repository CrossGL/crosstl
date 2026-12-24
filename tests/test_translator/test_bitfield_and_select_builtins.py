"""GLSL bit-field built-ins and ``mix`` with a boolean selector on Metal, HLSL, SPIR-V, GLSL, WGSL, Slang, CUDA and HIP.

Execution is covered by the ``g_bitfield`` and ``g_mix_select`` conformance cases; these tests check the spelling
each target receives, the typed refusals and the native checkers when they are installed.
"""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator import parse
from crosstl.translator.codegen.cuda_codegen import CudaCodeGen
from crosstl.translator.codegen.directx_codegen import HLSLCodeGen
from crosstl.translator.codegen.GLSL_codegen import GLSLCodeGen
from crosstl.translator.codegen.hip_codegen import HipCodeGen
from crosstl.translator.codegen.hlsl_refusals import DirectXLoweringRefused
from crosstl.translator.codegen.metal_codegen import MetalCodeGen
from crosstl.translator.codegen.slang_codegen import SlangCodeGen
from crosstl.translator.codegen.SPIRV_codegen import VulkanSPIRVCodeGen
from crosstl.translator.codegen.spirv_refusals import SpirvLoweringRefused
from crosstl.translator.codegen.wgsl_codegen import WGSLCodeGen
from crosstl.translator.diagnostics import TranslationDiagnostic

BITFIELDS = """shader Bitfields {
    RWStructuredBuffer<uint> words @register(u0);
    RWStructuredBuffer<int> ints @register(u1);
    compute {
        @numthreads(64, 1, 1)
        void main(uint i @gl_GlobalInvocationID) {
            uint e = bitfieldExtract(words[i], 3, 5);
            int s = bitfieldExtract(ints[i], int(i % 8u), 4);
            uint n = bitfieldInsert(words[i], i, 4, 8);
            ivec2 m = bitfieldInsert(ivec2(ints[i]), ivec2(3), 2, 3);
            words[i] = e + uint(s) + n + uint(m.y);
        }
    }
}"""

SELECTS = """shader Selects {
    RWStructuredBuffer<float> values @register(u0);
    compute {
        @numthreads(64, 1, 1)
        void main(uint i @gl_GlobalInvocationID) {
            bool c = values[i] > 0.5;
            float f = mix(values[i], 2.0, c);
            vec3 g = mix(vec3(values[i]), vec3(1.0), bvec3(c, false, true));
            vec2 h = mix(vec2(values[i]), vec2(0.0), c);
            float w = mix(values[i], 2.0, 0.25);
            values[i] = f + g.z + h.y + w;
        }
    }
}"""

MATRIX_SELECT = """shader MatrixSelect {
    compute {
        @numthreads(1, 1, 1)
        void main(uvec3 id @gl_GlobalInvocationID) {
            mat3 m0 = mat3(1.0);
            mat3 m1 = mat3(2.0);
            mat3 chosen = select(m1, m0, id.x == 0u);
        }
    }
}"""

MATRIX_SELECT_SIDE_EFFECTS = """shader MatrixSelectEffects {
    mat3 make_matrix(inout uint calls, float diagonal) {
        calls++;
        return mat3(diagonal);
    }
    compute {
        @numthreads(1, 1, 1)
        void main() {
            uint calls = 0u;
            mat3 chosen = select(
                make_matrix(calls, 1.0),
                make_matrix(calls, 2.0),
                true
            );
        }
    }
}"""

MATRIX_SELECT_VECTOR_CONDITION = """shader MatrixSelectVectorCondition {
    compute {
        @numthreads(1, 1, 1)
        void main() {
            mat3 m0 = mat3(1.0);
            mat3 m1 = mat3(2.0);
            mat3 chosen = select(m1, m0, bvec2(true, false));
        }
    }
}"""

MATRIX_SELECT_MATRIX_COMPARISON = """shader MatrixSelectMatrixComparison {
    compute {
        @numthreads(1, 1, 1)
        void main() {
            mat2 m0 = mat2(1.0);
            mat2 m1 = mat2(2.0);
            mat2 chosen = select(m1, m0, m0 > m1);
        }
    }
}"""

MATRIX_SELECTS = """shader MatrixSelects {
    RWStructuredBuffer<float> o @register(u0);
    compute {
        @numthreads(1, 1, 1)
        void main(uint3 id @gl_GlobalInvocationID) {
            float x = o[0];
            mat3 m0 = mat3(x, 0.0, 0.0, 0.0, x, 0.0, 0.0, 0.0, x);
            mat3 m1 = mat3(x + 1.0, 0.0, 0.0, 0.0, x + 1.0, 0.0, 0.0, 0.0, x + 1.0);
            mat3 a = select(m1, m0, x > 1.0);
            o[1] = a[0][0] + a[1][1] + a[2][2] + a[0][1];
        }
    }
}"""

MATRIX_SELECT_PURE_CALL = """shader MatrixSelectPureCall {
    RWStructuredBuffer<float> o @register(u0);
    compute {
        mat3 bump(float x) { o[2] = o[2] + 1.0; return mat3(x, 0.0, 0.0, 0.0, x, 0.0, 0.0, 0.0, x); }
        mat3 make(float x) { return mat3(x, 0.0, 0.0, 0.0, x, 0.0, 0.0, 0.0, x); }
        @numthreads(1, 1, 1)
        void main(uint3 id @gl_GlobalInvocationID) {
            float x = o[0];
            mat3 m0 = make(x);
            mat3 m1 = make(x + 1.0);
            mat3 a = select(m1, bump(x + 1.0), x > 1.0);
            o[1] = a[0][0];
        }
    }
}"""

BITFIELD_CALL = re.compile(r"\bbitfield(?:Extract|Insert)\(")


def _check(command, tmp_path):
    result = subprocess.run(command, capture_output=True, text=True, cwd=tmp_path)
    if "unable to find utility" in result.stderr:
        pytest.skip("xcrun has no Metal compiler")
    assert result.returncode == 0, result.stdout + result.stderr


def _metal_compiles(code, tmp_path):
    if shutil.which("xcrun"):
        (tmp_path / "out.metal").write_text(code, encoding="utf-8")
        _check(
            ["xcrun", "-sdk", "macosx", "metal", "-c", "out.metal", "-o", "out.air"],
            tmp_path,
        )


def _hlsl_compiles(code, tmp_path):
    dxc = shutil.which("dxc")
    if dxc:
        (tmp_path / "out.hlsl").write_text(code, encoding="utf-8")
        _check(
            [dxc, "-T", "cs_6_0", "-E", "CSMain", "-HV", "2021", "out.hlsl"], tmp_path
        )


def _spirv_validates(code, tmp_path):
    if shutil.which("spirv-as") and shutil.which("spirv-val"):
        (tmp_path / "out.spvasm").write_text(code, encoding="utf-8")
        _check(
            ["spirv-as", "--target-env", "vulkan1.1", "out.spvasm", "-o", "out.spv"],
            tmp_path,
        )
        _check(["spirv-val", "--target-env", "vulkan1.1", "out.spv"], tmp_path)


def test_metal_spells_bit_fields_with_extract_and_insert_bits(tmp_path):
    metal = MetalCodeGen().generate(parse(BITFIELDS))

    assert BITFIELD_CALL.findall(metal) == []
    assert "extract_bits(words[i], uint(3), uint(5))" in metal
    assert "insert_bits(int2(ints[i]), int2(3), uint(2), uint(3))" in metal
    _metal_compiles(metal, tmp_path)


def test_hlsl_bit_field_helpers_never_shift_by_the_full_width(tmp_path):
    hlsl = HLSLCodeGen().generate(parse(BITFIELDS))

    assert BITFIELD_CALL.findall(hlsl) == []
    assert (
        "return (value >> offset) & (bits == 0u ? 0u : (0xFFFFFFFFu >> (32u - bits)));"
        in hlsl
    )
    assert (
        "asint(asuint(value) << ((32u - offset - bits) & 31u)) >> ((32u - bits) & 31u)"
        in hlsl
    )
    assert "return bits == 0u ? (int)0 : field;" in hlsl
    assert (
        "int2 __crossgl_bitfieldInsert_int2(int2 base, int2 insert, uint offset, uint bits)"
        in hlsl
    )
    _hlsl_compiles(hlsl, tmp_path)


def test_spirv_uses_the_bit_field_instructions(tmp_path):
    assembly = VulkanSPIRVCodeGen().generate(parse(BITFIELDS))

    opcodes = re.findall(r"= (OpBitField\w+) ", assembly)
    assert sorted(opcodes) == [
        "OpBitFieldInsert",
        "OpBitFieldInsert",
        "OpBitFieldSExtract",
        "OpBitFieldUExtract",
    ]
    _spirv_validates(assembly, tmp_path)


def test_bit_fields_of_floating_point_values_are_refused():
    source = BITFIELDS.replace(
        "bitfieldExtract(words[i], 3, 5)", "uint(bitfieldExtract(1.5, 3, 5))"
    )
    with pytest.raises(
        DirectXLoweringRefused, match="bitfieldExtract requires a 32-bit integer"
    ):
        HLSLCodeGen().generate(parse(source))
    with pytest.raises(
        SpirvLoweringRefused, match="bitfieldExtract requires a 32-bit integer"
    ):
        VulkanSPIRVCodeGen().generate(parse(source))


def test_metal_bit_field_functions_import_as_glsl_built_ins(tmp_path):
    source = tmp_path / "bits.metal"
    source.write_text(
        """#include <metal_stdlib>
using namespace metal;
kernel void k(device uint* words [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    uint e = extract_bits(words[i], 3u, 5u);
    words[i] = insert_bits(e, i, 4u, 8u);
}
""",
        encoding="utf-8",
    )
    crossgl = crosstl.translate(str(source), backend="cgl")
    hlsl = crosstl.translate(str(source), backend="directx")

    assert "bitfieldExtract(" in crossgl and "bitfieldInsert(" in crossgl
    assert "extract_bits" not in crossgl and "insert_bits" not in crossgl
    assert "__crossgl_bitfieldExtract_uint(" in hlsl


def test_boolean_mix_selects_on_every_target(tmp_path):
    glsl = GLSLCodeGen().generate(parse(SELECTS))
    metal = MetalCodeGen().generate(parse(SELECTS))
    hlsl = HLSLCodeGen().generate(parse(SELECTS))
    assembly = VulkanSPIRVCodeGen().generate(parse(SELECTS))

    # The selector is never converted to a weight, which would turn an unselected infinity into NaN.
    assert "float(c)" not in glsl and "vec3(bvec3" not in glsl
    assert "mix(values[i], 2.0, c)" in glsl
    assert "mix(vec3(values[i]), vec3(1.0), bvec3(c, false, true))" in glsl
    assert "mix(vec2(values[i]), vec2(0.0), bvec2(c))" in glsl
    assert "select(values[i], 2.0, c)" in metal
    assert "select(float2(values[i]), float2(0.0), bool2(c))" in metal
    assert "select(c, 2.0, values[i])" in hlsl
    assert "select((bool2)(c), float2(0.0, 0.0), float2(values[i], values[i]))" in hlsl
    # A numeric weight keeps the interpolating form.
    assert "mix(values[i], 2.0, 0.25)" in metal and "lerp(values[i], 2.0, 0.25)" in hlsl
    assert assembly.count("OpSelect") >= 3
    _metal_compiles(metal, tmp_path)
    _hlsl_compiles(hlsl, tmp_path)
    _spirv_validates(assembly, tmp_path)
    if shutil.which("glslangValidator"):
        (tmp_path / "out.comp").write_text(glsl, encoding="utf-8")
        _check(["glslangValidator", "out.comp"], tmp_path)


CALL_SELECTS = """shader CallSelects {
    RWStructuredBuffer<float> values @register(u0);
    compute {
        @numthreads(64, 1, 1)
        void main(uvec3 id @gl_GlobalInvocationID) {
            uint i = id.x;
            float f = values[i];
            vec3 v = vec3(f, 1.0, 2.0);
            bvec3 bv = greaterThan(v, vec3(1.0));
            float a = mix(1.0, 2.0, any(bv));
            float b = mix(1.0, 2.0, all(bv));
            float n = mix(1.0, 2.0, isnan(f));
            float k = mix(1.0, 2.0, isinf(f));
            vec3 vn = mix(v, v, isnan(v));
            vec3 vk = mix(v, v, isinf(v));
            values[i] = a + b + n + k + vn.x + vk.y;
        }
    }
}"""


def test_boolean_mix_with_a_builtin_call_selector_selects(tmp_path):
    # any, all, isnan and isinf return bool or bvecN, so mix selects; a blend would turn an unselected
    # infinity into NaN (#4538).
    metal = MetalCodeGen().generate(parse(CALL_SELECTS))
    hlsl = HLSLCodeGen().generate(parse(CALL_SELECTS))
    slang = SlangCodeGen().generate(parse(CALL_SELECTS))
    wgsl = WGSLCodeGen().generate(parse(CALL_SELECTS))

    for selector in ("any(bv)", "all(bv)", "isnan(f)", "isinf(f)"):
        assert f"select(1.0, 2.0, {selector})" in metal
        assert f"select({selector}, 2.0, 1.0)" in hlsl
        assert f"({selector} ? 2.0 : 1.0)" in slang
    for selector in ("isnan(v)", "isinf(v)"):
        assert f"select(v, v, {selector})" in metal
        assert f"select({selector}, v, v)" in hlsl
        assert f"_crossgl_select_bool3_float3({selector}, v, v)" in slang
    assert "mix(" not in metal and "lerp(" not in hlsl and "lerp(" not in slang
    # WGSL spells isnan and isinf as bit tests; the selector still reaches select.
    assert "mix(" not in wgsl
    assert "select(1.0, 2.0, any(bv))" in wgsl and "select(1.0, 2.0, all(bv))" in wgsl
    assert wgsl.count("select(1.0, 2.0, ((bitcast<u32>(f)") == 2
    assert wgsl.count("select(v, v, ((bitcast<vec3<u32>>(v)") == 2
    _metal_compiles(metal, tmp_path)
    _hlsl_compiles(hlsl, tmp_path)
    _naga_validates(wgsl, tmp_path)


@pytest.mark.parametrize("generator", [CudaCodeGen, HipCodeGen])
def test_cuda_and_hip_boolean_mix_with_a_scalar_builtin_call_selector(generator):
    code = generator().generate(parse(CALL_SELECTS))

    assert "cgl_float_select(cgl_uchar3_any(bv), 2.0f, 1.0f)" in code
    assert "cgl_float_select(cgl_uchar3_all(bv), 2.0f, 1.0f)" in code
    assert "cgl_float_select(isnan(f), 2.0f, 1.0f)" in code
    assert "cgl_float_select(isinf(f), 2.0f, 1.0f)" in code
    assert "cgl_float_mix(" not in code


def test_wgsl_boolean_mix_is_select(tmp_path):
    # WGSL's mix takes only a floating-point weight; select(f, t, cond) keeps the argument order.
    source = SELECTS.replace(
        "void main(uint i @gl_GlobalInvocationID) {",
        "void main(uvec3 id @gl_GlobalInvocationID) {\n            uint i = id.x;",
    )
    wgsl = WGSLCodeGen().generate(parse(source))

    assert "select(values[i], 2.0, c)" in wgsl
    assert (
        "select(vec3<f32>(values[i]), vec3<f32>(1.0), vec3<bool>(c, false, true))"
        in wgsl
    )
    # WGSL's select accepts a scalar condition with vector values, so it is not splatted.
    assert "select(vec2<f32>(values[i]), vec2<f32>(0.0), c)" in wgsl
    assert "mix(values[i], 2.0, 0.25)" in wgsl
    _naga_validates(wgsl, tmp_path)


def test_matrix_select_lowers_to_a_conditional_on_source_backends(tmp_path):
    glsl = GLSLCodeGen().generate(parse(MATRIX_SELECT))
    metal = MetalCodeGen().generate(parse(MATRIX_SELECT))
    slang = SlangCodeGen().generate(parse(MATRIX_SELECT))
    wgsl = WGSLCodeGen().generate(parse(MATRIX_SELECT))

    assert "((gl_GlobalInvocationID.x == 0u) ? m0 : m1)" in glsl
    assert "(id.x == 0u ? m0 : m1)" in metal
    assert "(id.x == 0u ? m0 : m1)" in slang
    assert "var chosen: mat3x3<f32>;" in wgsl
    assert "if ((id.x == 0u))" in wgsl
    assert "chosen = m0;" in wgsl
    assert "chosen = m1;" in wgsl
    assert "select(m1, m0" not in glsl + metal + slang + wgsl
    _metal_compiles(metal, tmp_path)
    _naga_validates(wgsl, tmp_path)


@pytest.mark.parametrize(
    "generator",
    [GLSLCodeGen, MetalCodeGen, SlangCodeGen, WGSLCodeGen],
)
def test_matrix_select_with_side_effecting_values_is_refused(generator):
    with pytest.raises(ValueError) as raised:
        generator().generate(parse(MATRIX_SELECT_SIDE_EFFECTS))
    assert hasattr(raised.value, "project_diagnostic_code")


def test_matrix_select_with_a_pure_call_still_lowers():
    # Only a real side effect refuses: a pure helper call, and a matrix
    # constructor in a value argument, still lower on every backend.
    source = MATRIX_SELECT_PURE_CALL.replace(
        "select(m1, bump(x + 1.0), x > 1.0)", "select(m1, make(x + 1.0), x > 1.0)"
    )
    metal = MetalCodeGen().generate(parse(source))
    slang = SlangCodeGen().generate(parse(source))
    glsl = GLSLCodeGen().generate(parse(source))
    wgsl = WGSLCodeGen().generate(parse(source))

    assert "float3x3 a = (x > 1.0 ? make(x + 1.0) : m1);" in metal
    assert "(x > 1.0 ? make(x + 1.0) : m1)" in slang
    assert "select(" not in glsl
    assert "((x > 1.0) ? make((x + 1.0)) : m1)" in glsl
    assert "a = make((x + 1.0));" in wgsl and "a = m1;" in wgsl

    constructor = MATRIX_SELECT_PURE_CALL.replace(
        "select(m1, bump(x + 1.0), x > 1.0)", "select(mat3(x + 1.0), m0, x > 1.0)"
    )
    metal = MetalCodeGen().generate(parse(constructor))
    glsl = GLSLCodeGen().generate(parse(constructor))

    assert "float3x3 a = (x > 1.0 ? m0 : float3x3(x + 1.0));" in metal
    assert "select(" not in glsl


MATRIX_SELECT_DISCARDING_CALL = """shader MatrixSelectDiscardingCall {
    fragment {
        mat3 kill(float x) { if (x < 0.5) { discard; } return mat3(x); }
        vec4 main(vec4 p @ gl_FragCoord) @ gl_FragColor {
            float x = p.x;
            mat3 m1 = mat3(x + 1.0);
            mat3 a = select(m1, kill(x), x > 1.0);
            return vec4(a[0][0], a[1][1], 0.0, 1.0);
        }
    }
}"""


@pytest.mark.parametrize(
    "generator",
    [GLSLCodeGen, MetalCodeGen, SlangCodeGen, WGSLCodeGen],
)
def test_matrix_select_with_a_discarding_call_is_refused(generator):
    # select() evaluates both values, so kill(x) discards for x < 0.5 whatever
    # the condition is. A conditional would call it only when x > 1.0.
    with pytest.raises(ValueError) as raised:
        generator().generate(parse(MATRIX_SELECT_DISCARDING_CALL))
    assert hasattr(raised.value, "project_diagnostic_code")


def test_matrix_select_assignment_lowers_to_if_else_on_wgsl():
    source = MATRIX_SELECTS.replace(
        "mat3 a = select(m1, m0, x > 1.0);",
        "mat3 a;\n            a = select(m1, m0, x > 1.0);",
    )
    wgsl = WGSLCodeGen().generate(parse(source))

    assert "select(" not in wgsl
    assert "if ((x > 1.0))" in wgsl
    assert "a = m0;" in wgsl and "a = m1;" in wgsl


def test_matrix_select_next_to_an_operator_keeps_its_parentheses():
    # A bare ternary binds below every binary operator: without parens,
    # select(m1, m0, x > 1.0) * 2.0 would multiply the false branch only.
    source = MATRIX_SELECTS.replace(
        "mat3 a = select(m1, m0, x > 1.0);",
        "vec3 v = select(m1, m0, x > 1.0) * vec3(1.0, 2.0, 3.0);\n"
        "            vec3 w = vec3(1.0, 2.0, 3.0) * select(m1, m0, x > 1.0);\n"
        "            mat3 a = select(m1, m0, x > 1.0) * 2.0;",
    ).replace(
        "o[1] = a[0][0] + a[1][1] + a[2][2] + a[0][1];",
        "o[1] = v.x + w.x + a[0][0];",
    )
    metal = MetalCodeGen().generate(parse(source))
    slang = SlangCodeGen().generate(parse(source))
    glsl = GLSLCodeGen().generate(parse(source))
    hlsl = HLSLCodeGen().generate(parse(source))

    assert "float3 v = (x > 1.0 ? m0 : m1) * float3(1.0, 2.0, 3.0);" in metal
    assert "float3 w = float3(1.0, 2.0, 3.0) * (x > 1.0 ? m0 : m1);" in metal
    assert "float3x3 a = (x > 1.0 ? m0 : m1) * 2.0;" in metal
    # slangc rejects `*` on (matrix, vector): the lowered ternary takes the
    # mul(...) form a plain ternary already takes, on either side.
    assert "float3 v = mul((x > 1.0 ? m0 : m1), float3(1.0, 2.0, 3.0));" in slang
    assert "float3 w = mul(float3(1.0, 2.0, 3.0), (x > 1.0 ? m0 : m1));" in slang
    assert "float3x3 a = (x > 1.0 ? m0 : m1) * 2.0;" in slang
    assert "((x > 1.0) ? m0 : m1) * 2.0" in glsl
    # HLSL keeps the native select call, and `*` binds to the whole call.
    assert "float3x3 a = (select((x > 1.0), m0, m1) * 2.0);" in hlsl


@pytest.mark.parametrize(
    "generator",
    [GLSLCodeGen, MetalCodeGen, SlangCodeGen, WGSLCodeGen],
)
@pytest.mark.parametrize(
    "source", [MATRIX_SELECT_VECTOR_CONDITION, MATRIX_SELECT_MATRIX_COMPARISON]
)
def test_matrix_select_requires_a_scalar_bool_condition(generator, source):
    with pytest.raises(ValueError, match="scalar.bool|scalar-bool") as raised:
        generator().generate(parse(source))
    assert hasattr(raised.value, "project_diagnostic_code")


@pytest.mark.parametrize(
    "statement",
    [
        "vec3 result = select(m1, m0, flag) * vec3(1.0);",
        "return select(m1, m0, flag);",
    ],
)
def test_wgsl_nested_matrix_select_is_refused(statement):
    return_type = "mat3" if statement.startswith("return") else "void"
    source = f"""shader NestedMatrixSelect {{
        {return_type} choose(mat3 m0, mat3 m1, bool flag) {{
            {statement}
        }}
    }}"""

    with pytest.raises(TranslationDiagnostic, match="matrix.*conditional"):
        WGSLCodeGen().generate(parse(source))


def _slangc_compiles(code, tmp_path):
    slangc = shutil.which("slangc")
    if slangc:
        (tmp_path / "out.slang").write_text(code, encoding="utf-8")
        _check(
            [slangc, "out.slang", "-target", "spirv", "-stage", "compute"]
            + ["-entry", "main", "-o", "out.spv"],
            tmp_path,
        )


@pytest.mark.parametrize(
    "return_type, product, expected",
    [
        ("vec3", "select(m1, m0, flag) * value", "mul((flag ? m0 : m1), value)"),
        ("vec3", "value * select(m1, m0, flag)", "mul(value, (flag ? m0 : m1))"),
        ("mat3", "select(m1, m0, flag) * m0", "mul((flag ? m0 : m1), m0)"),
    ],
)
def test_slang_matrix_select_products_use_mul(return_type, product, expected):
    source = f"""shader MatrixSelectProduct {{
        {return_type} choose(mat3 m0, mat3 m1, bool flag, vec3 value) {{
            return {product};
        }}
    }}"""

    slang = SlangCodeGen().generate(parse(source))

    assert f"return {expected};" in slang


def test_slang_matrix_select_times_vector_compiles(tmp_path):
    source = """shader MatrixSelectProduct {
    compute {
        layout(local_size_x = 8, local_size_y = 1, local_size_z = 1) in;
        buffer float* fin;
        buffer float* outp;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            float a = fin[i];
            mat3 m = mat3(vec3(1.0, a, 0.0), vec3(2.0, 0.0, 1.0), vec3(0.0, 3.0, a));
            mat3 n = mat3(1.0);
            vec3 v = vec3(a, 1.0, 2.0);
            vec3 s = select(n, m, a > 0.5) * v;
            outp[i] = s.x + s.y * 10.0 + s.z * 100.0;
        }
    }
}"""
    path = tmp_path / "select_product.cgl"
    path.write_text(source, encoding="utf-8")

    slang = crosstl.translate(str(path), backend="slang", format_output=False)

    assert "mul((a > 0.5 ? m : n), v)" in slang
    _slangc_compiles(slang, tmp_path)


@pytest.mark.parametrize(
    "product, expected",
    [
        ("m * select(v, w, flag)", "mul(m, select(flag, w, v))"),
        ("select(v, w, flag) * m", "mul(select(flag, w, v), m)"),
        ("r * select(q, p, flag)", "mul(r, select(flag, p, q))"),
        ("select(x, y, flag) * m * v", "mul(select(flag, y, x) * m, v)"),
    ],
)
def test_slang_vector_select_products_use_mul(product, expected):
    source = f"""shader VectorSelectProduct {{
        vec3 choose(mat3 m, mat4x3 r, bool flag, vec3 v, vec3 w, vec4 p, vec4 q, float x, float y) {{
            return {product};
        }}
    }}"""

    slang = SlangCodeGen().generate(parse(source))

    assert f"return {expected};" in slang


def test_slang_matrix_times_vector_select_compiles(tmp_path):
    source = """shader M {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer vec4* o;
        uniform mat3 m;
        uniform mat3 n;
        uniform mat4x3 r;
        uniform float a;
        void main() {
            vec3 v = o[0].xyz;
            vec3 s = select(n, m, a > 0.5) * select(o[2].xyz, v, a > 0.1);
            vec3 t = r * select(o[2], o[3], a > 0.5);
            o[1] = vec4(s + t, 1.0);
        }
    }
}"""
    path = tmp_path / "vector_select_product.cgl"
    path.write_text(source, encoding="utf-8")

    slang = crosstl.translate(str(path), backend="slang", format_output=False)

    assert "mul((a > 0.5 ? m : n), select(a > 0.1, v, o[2].xyz))" in slang
    assert "mul(r, select(a > 0.5, o[3], o[2]))" in slang
    _slangc_compiles(slang, tmp_path)


def test_hlsl_mul_of_matrix_select_keeps_mul_in_slang(tmp_path):
    path = tmp_path / "select_product.hlsl"
    path.write_text(
        """RWStructuredBuffer<float> outp : register(u0);
[numthreads(8, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    float a = (float)id.x;
    float3x3 m = float3x3(1, a, 0, 2, 0, 1, 0, 3, a);
    float3x3 n = float3x3(1, 0, 0, 0, 1, 0, 0, 0, 1);
    float3 s = mul(select(a > 0.5, m, n), float3(a, 1.0, 2.0));
    outp[id.x] = s.x;
}
""",
        encoding="utf-8",
    )

    slang = crosstl.translate(str(path), backend="slang", format_output=False)

    assert "mul((a > 0.5 ? m : n), float3(a, 1.0, 2.0))" in slang
    _slangc_compiles(slang, tmp_path)


def test_wgsl_boolean_mix_with_an_inline_comparison_selector(tmp_path):
    source = """shader Inline {
    RWStructuredBuffer<vec3> values @register(u0);
    compute {
        @numthreads(64, 1, 1)
        void main(uvec3 id @gl_GlobalInvocationID) {
            uint i = id.x;
            vec3 a = values[i];
            vec3 b = vec3(1.0);
            vec3 r = mix(a, b, a.x > 0.5);
            vec3 s = mix(a, b, lessThan(a, b));
            vec3 t = mix(normalize(a), normalize(b), lessThan(a, b));
            values[i] = r + s + t;
        }
    }
}"""
    wgsl = WGSLCodeGen().generate(parse(source))

    assert "mix(" not in wgsl
    assert wgsl.count("select(a, b, ") == 2
    # Values with no recorded type are not taken to be scalars and refused.
    assert "select(normalize(a), normalize(b), (a < b))" in wgsl
    _naga_validates(wgsl, tmp_path)


def test_wgsl_boolean_mix_with_a_selector_of_another_width_is_refused():
    source = SELECTS.replace(
        "void main(uint i @gl_GlobalInvocationID) {",
        "void main(uvec3 id @gl_GlobalInvocationID) {\n            uint i = id.x;",
    ).replace("bvec3(c, false, true)", "bvec2(c, false)")

    with pytest.raises(ValueError, match="2-component selector and 3-component values"):
        WGSLCodeGen().generate(parse(source))


def _naga_validates(code, tmp_path):
    if shutil.which("naga"):
        (tmp_path / "out.wgsl").write_text(code, encoding="utf-8")
        _check(["naga", "out.wgsl"], tmp_path)
