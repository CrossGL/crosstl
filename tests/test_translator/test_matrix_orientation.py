"""CrossGL matrices follow GLSL: ``matCxR`` has C columns and R rows (ADR 0004).

The HLSL emitter declares ``matCxR`` as ``floatRxC`` and lowers the places where HLSL disagrees: ``m[i]`` (a row in
HLSL, a column in CrossGL), constructors and ``{...}`` initializers (rows in HLSL, columns in CrossGL), ``matN(s)``
(a splat in HLSL, a diagonal in CrossGL) and storage-block loads and stores. MSL spells ``matCxR`` as ``floatCxR``.
"""

import shutil
import struct
import subprocess

import pytest

import crosstl
from crosstl.translator.ast import MatrixType
from crosstl.translator.codegen.directx_codegen import HLSLCodeGen
from crosstl.translator.codegen.GLSL_codegen import GLSLCodeGen
from crosstl.translator.codegen.metal_codegen import MetalCodeGen
from crosstl.translator.codegen.slang_codegen import SlangCodeGen
from crosstl.translator.lexer import Lexer
from crosstl.translator.matrix_shape import (
    crossgl_linear_algebra_product_type,
    crossgl_matrix_shape,
)
from crosstl.translator.parser import Parser
from tests.kernel_value_helpers import kernel_values
from tests.test_translator.test_memory_views import _assembly, _run, _vulkan_runtime
from tools.coverage import lowering

SHADER = """
shader Orientation {
    compute {
        layout(std430, binding = 0) buffer Out { float data[]; } outBuf;
        layout(std430, binding = 1) buffer Mats { mat2x3 value; } mats;
        void main() {
            int k = int(outBuf.data[0]);
            mat2x3 m = mat2x3(1.0, 2.0, 3.0, 4.0, 5.0, 6.0);
            mat3 d = mat3(2.0);
            vec3 c1 = m[1];
            vec3 ck = m[k];
            m[k] = vec3(7.0, 8.0, 9.0);
            m[0][2] = 10.0;
            mat2x3 g = {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}};
            mat2x3 loaded = mats.value;
            mats.value = g;
            vec3 mv = m * vec2(1.0, 10.0);
            outBuf.data[1] = c1.x + ck.y + mv.z + d[1][1] + float(m.length()) + loaded[1][0];
        }
    }
}
"""


def parse(source):
    return Parser(Lexer(source).get_tokens()).parse()


def lines(code, needle):
    return [line.strip() for line in code.splitlines() if needle in line]


def test_matrix_type_records_columns_and_rows():
    variable = parse(SHADER).stages
    statements = next(iter(variable.values())).entry_point.body.statements
    matrix = statements[1].var_type
    assert isinstance(matrix, MatrixType)
    assert (matrix.cols, matrix.rows) == (2, 3)
    assert crossgl_matrix_shape("mat2x3") == ("float", 2, 3)
    assert crossgl_matrix_shape("dmat4") == ("double", 4, 4)


@pytest.mark.parametrize(
    ("left", "right", "product"),
    [
        ("mat2x3", "vec2", "vec3"),
        ("vec3", "mat2x3", "vec2"),
        ("mat2x3", "mat4x2", "mat4x3"),
        ("mat3", "float", "mat3"),
        ("mat2x3", "vec3", None),
        ("vec2", "vec2", None),
    ],
)
def test_linear_algebra_product_types(left, right, product):
    assert crossgl_linear_algebra_product_type(left, right) == product


def test_hlsl_declares_rows_by_columns_and_lowers_columns():
    hlsl = HLSLCodeGen().generate(parse(SHADER))

    assert "float3x2 m = float3x2(1.0, 4.0, 2.0, 5.0, 3.0, 6.0);" in hlsl
    assert "float3x3 d = float3x3(2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0);" in hlsl
    # A constant column is a matrix swizzle, a dynamic one goes through transpose() or a setter.
    assert "float3 c1 = m._m01_m11_m21;" in hlsl
    assert "float3 ck = transpose(m)[k];" in hlsl
    assert "m = __crossgl_set_column_float3x2(m, k, float3(7.0, 8.0, 9.0));" in hlsl
    assert "m[2][0] = 10.0;" in hlsl
    assert "float3x2 g = float3x2(1.0, 4.0, 2.0, 5.0, 3.0, 6.0);" in hlsl
    assert "float3 mv = mul(m, float2(1.0, 10.0));" in hlsl
    assert "int(2)" in hlsl
    assert "loaded[0][1]" in hlsl


@pytest.mark.parametrize("generator", [HLSLCodeGen, SlangCodeGen])
def test_literal_constructors_write_rows_without_reordering_calls(generator):
    source = """
shader Literals {
    compute {
        buffer float* dst;
        void main() {
            int i = 0;
            mat3x2 a = mat3x2(1.0, -2.0, 3.0, 4.0, 5.0, 6.0);
            mat2 b = mat2(1.0, float(i++), 3.0, 4.0);
            dst[0] = a[1][0] + b[0][1];
        }
    }
}
"""
    code = generator().generate(parse(source))
    assert "float2x3 a = float2x3(1.0, 3.0, 5.0, -2.0, 4.0, 6.0);" in code
    assert "float2x2 b = transpose(float2x2(1.0, float(i++), 3.0, 4.0));" in code
    assert code.count("i++") == 1


def test_hlsl_pads_literal_columns_before_arranging_the_rows():
    source = SHADER.replace("{{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}}", "{{1.0, -2.0}}")
    hlsl = HLSLCodeGen().generate(parse(source))
    assert (
        "float3x2 g = float3x2(1.0, float(0), -2.0, float(0), float(0), float(0));"
        in hlsl
    )


@pytest.mark.parametrize("target", ["directx", "slang"])
def test_literal_matrix_products_keep_their_columns(tmp_path, target):
    source = """
shader Products {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* dst;
        void main() {
            mat2x3 m = mat2x3(1.0, 2.0, 3.0, 4.0, 5.0, 6.0);
            vec3 c = m * vec2(2.0, 3.0);
            vec2 r = vec3(2.0, 3.0, 5.0) * m;
            mat2x3 p = m * mat2(2.0, 3.0, 5.0, 7.0);
            dst[0] = c.x; dst[1] = c.y; dst[2] = c.z;
            dst[3] = r.x; dst[4] = r.y;
            dst[5] = p[0].x; dst[6] = p[0].y; dst[7] = p[0].z;
            dst[8] = p[1].x; dst[9] = p[1].y; dst[10] = p[1].z;
        }
    }
}
"""
    (out,) = kernel_values(
        tmp_path, source, target, [("f", [-1.0] * 14)], 1, suffix=".cgl"
    )
    assert list(out) == [14, 19, 24, 23, 53, 14, 19, 24, 33, 45, 57, -1, -1, -1]


def test_hlsl_storage_block_matrices_are_stored_by_column():
    hlsl = HLSLCodeGen().generate(parse(SHADER))

    assert (
        "float3x2 loaded = transpose(float2x3(asfloat(mats.Load3(0)), "
        "asfloat(mats.Load3(16))));" in hlsl
    )
    assert "mats.Store3(0, asuint(g._m00_m10_m20));" in hlsl
    assert "mats.Store3(16, asuint(g._m01_m11_m21));" in hlsl


def test_metal_and_glsl_keep_the_column_major_spelling():
    metal = MetalCodeGen().generate(parse(SHADER))
    glsl = GLSLCodeGen().generate(parse(SHADER))

    assert lines(metal, " m = float2x3(1.0, 2.0, 3.0, 4.0, 5.0, 6.0);")
    assert lines(metal, "float3 c1 = m[1];")
    assert "mat2x3 m = mat2x3(1.0, 2.0, 3.0, 4.0, 5.0, 6.0);" in glsl
    assert "mat2x3 g = mat2x3(vec3(1.0, 2.0, 3.0), vec3(4.0, 5.0, 6.0));" in glsl


def test_hlsl_refuses_reordering_two_side_effecting_subscripts():
    source = SHADER.replace("m[0][2] = 10.0;", "m[k++][k++] = 10.0;")
    with pytest.raises(Exception, match="column and row subscripts"):
        HLSLCodeGen().generate(parse(source))


COMPONENTWISE_SHADER = """
shader MatrixColumns {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* fin;
        buffer float* outp;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            mat2 m = mat2(fin[i], 2.0, 3.0, 4.0);
            mat2 n = mat2(1.0, 2.0, 3.0, fin[i]);
            vec2 v = vec2(fin[i], 1.0);
            vec3 w = vec3(1.0, 2.0, fin[i]);
            mat2x3 p = mat2x3(1.0, 2.0, 3.0, 4.0, 5.0, fin[i]);
            vec2 a = (m / 2.0)[1];
            vec2 b = (m + 1.0)[1];
            vec2 c = (1.0 - m)[1];
            vec2 d = matrixCompMult(m, n)[1];
            vec2 e = outerProduct(v, v)[1];
            vec2 g = (m - n)[i];
            vec2 h = outerProduct(v, w)[2];
            vec3 j = matrixCompMult(p, p)[1];
            outp[i] = a.x + b.x + c.x + d.x + e.x + g.x + h.x + j.x;
        }
    }
}
"""


def test_hlsl_subscripts_componentwise_matrix_results_by_column():
    hlsl = HLSLCodeGen().generate(parse(COMPONENTWISE_SHADER))

    assert "float2 a = ((m / 2.0))._m01_m11;" in hlsl
    assert "float2 b = ((m + 1.0))._m01_m11;" in hlsl
    assert "float2 c = ((1.0 - m))._m01_m11;" in hlsl
    assert "float2 d = ((m * n))._m01_m11;" in hlsl
    assert "float2 e = (mul(float2x1(v), float1x2(v)))._m01_m11;" in hlsl
    assert "float2 g = transpose(((m - n)))[i];" in hlsl
    # outerProduct(vec2, vec3) is mat3x2: three columns of two rows.
    assert "float2 h = (mul(float2x1(v), float1x3(w)))._m02_m12;" in hlsl
    # mat2x3 is float3x2 in HLSL: column 1 is three rows of HLSL column 1.
    assert "float3 j = ((p * p))._m01_m11_m21;" in hlsl


def test_oriented_hlsl_compiles_with_dxc(tmp_path):
    dxc = shutil.which("dxc")
    if dxc is None:
        pytest.skip("dxc is not installed")
    path = tmp_path / "orientation.hlsl"
    path.write_text(HLSLCodeGen().generate(parse(SHADER)))
    result = subprocess.run(
        [dxc, "-T", "cs_6_0", "-E", "CSMain", str(path), "-Fo", str(tmp_path / "o")],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


HALF_CONSTRUCTORS = """
shader HalfConstructors {
    float corner(f16mat2 m) { return float(m[0][1]); }
    compute {
        layout(std430, binding = 0) buffer Out { float data[]; } outBuf;
        void main() {
            float16_t s = float16_t(outBuf.data[0]);
            f16vec2 a = f16vec2(s, 2.0);
            f16vec2 b = f16vec2(3.0, 4.0);
            f16mat2 columns = f16mat2(a, b);
            f16mat2x3 scalars = f16mat2x3(1.0, 2.0, 3.0, 4.0, 5.0, 6.0);
            f16mat3 diagonal = f16mat3(s);
            f16mat2 copied = f16mat2(columns);
            outBuf.data[1] = corner(f16mat2(a, b)) + float(columns[0][1] + scalars[1][0]);
            outBuf.data[2] = float(diagonal[0][1] + diagonal[2][2] + copied[1][0]);
        }
    }
}
"""


def test_hlsl_half_matrix_constructors_fill_columns(tmp_path):
    hlsl = HLSLCodeGen().generate(parse(HALF_CONSTRUCTORS))

    assert "float16_t2x2 columns = transpose(float16_t2x2(a, b));" in hlsl
    # f16mat2x3 is float16_t3x2 in HLSL: two columns of three rows.
    assert "float16_t3x2 scalars = float16_t3x2(1.0, 4.0, 2.0, 5.0, 3.0, 6.0);" in hlsl
    assert (
        "float16_t3x3 diagonal = float16_t3x3(s, 0.0, 0.0, 0.0, s, 0.0, 0.0, 0.0, s);"
        in hlsl
    )
    assert "float16_t2x2 copied = float16_t2x2(columns);" in hlsl
    assert "corner(transpose(float16_t2x2(a, b)))" in hlsl

    dxc = shutil.which("dxc")
    if dxc is None:
        pytest.skip("dxc is not installed")
    path = tmp_path / "half.hlsl"
    path.write_text(hlsl)
    command = [dxc, "-T", "cs_6_2", "-enable-16bit-types", "-E", "CSMain", str(path)]
    result = subprocess.run(
        [*command, "-Fo", str(tmp_path / "o")],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


HALF_KERNEL = """
#include <metal_stdlib>
using namespace metal;
static float corner(half2x2 m) { return m[0][1]; }
kernel void run(device const float4x4* a [[buffer(0)]], device const half2x4* h [[buffer(1)]],
                device float* out [[buffer(2)]]) {
  half4x4 narrowed = half4x4(a[0]);
  half2x4 loaded = h[0];
  half s = half(a[0][0][0]);
  half4x4 diagonal = half4x4(s);
  half2x2 rows = half2x2(5.0h, 6.0h, 7.0h, 8.0h);
  half3x3 columns = half3x3(half3(1), half3(2), half3(3));
  half2 product = rows * half2(1.0h, 2.0h);
  float values[] = {narrowed[1][2], loaded[1][3], diagonal[0][1], diagonal[2][2], corner(rows), columns[1][2],
                    product.x, product.y};
  for (int i = 0; i < 8; i++) out[i] = values[i];
}
"""


@pytest.mark.parametrize(
    ("target", "language"),
    (
        ("directx", "hlsl"),
        ("opengl", "glsl"),
        ("slang", "slang"),
        ("vulkan", "spirv"),
        ("wgsl", "wgsl"),
    ),
)
def test_half_matrices_keep_their_columns(tmp_path, target, language):
    source = tmp_path / "half.metal"
    source.write_text(HALF_KERNEL)
    code = crosstl.translate(str(source), backend=target, format_output=False)
    if target == "slang":
        assert "half4x4 narrowed = half4x4(a.Load(0));" in code
        rows = ", ".join(f"half({value}.0)" for value in (5, 7, 6, 8))
        assert f"half2x2 rows = half2x2({rows});" in code
    if not shutil.which("spirv-as") or not (
        language == "spirv" or lowering.can_lower(language)
    ):
        pytest.skip(f"the {target} compiler or spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    # GLSL, SPIR-V and WGSL store a half as a 32-bit float.
    half_words = "<8f" if target in ("opengl", "vulkan", "wgsl") else "<8e"
    buffers = [
        struct.pack("<16f", *range(1, 17)),
        struct.pack(half_words, *range(20, 28)),
    ]
    written = _run(tmp_path, env, _assembly(language, code), [*buffers, bytes(32)])[2]
    # a[1][2], h[1][3], off and on the diagonal, rows[0][1], columns[1][2], and the product by columns.
    expected = [7, 27, 0, 1, 6, 2, 5 + 2 * 7, 6 + 2 * 8]
    assert list(struct.unpack("<8f", written)) == expected


def test_slang_half_outer_product_has_a_row_per_component_of_its_first_vector():
    source = """
shader Outer {
    compute {
        buffer float* data;
        void main() {
            f16vec2 h = f16vec2(half(data[0]), half(1.0));
            f16vec3 k = f16vec3(half(data[1]), half(1.0), half(3.0));
            data[2] = float(outerProduct(k, h)[0][2]);
        }
    }
}
"""
    slang = SlangCodeGen().generate(parse(source))
    assert "return half3x2(c[0] * r, c[1] * r, c[2] * r);" in slang
    assert "float((_crossgl_outer_product_half3x2(k, h))[2][0])" in slang


METAL_CONSTRUCTORS = """
shader Constructors {
    cbuffer Frame {
        mat4 world;
    }
    compute {
        layout(std430, binding = 0) buffer Out { float data[]; } outBuf;
        void main() {
            vec4 flat = vec4(1.0, 2.0, 3.0, outBuf.data[0]);
            mat2 fromVector = mat2(flat);
            mat2x3 mixed = mat2x3(flat.xy, 3.0, flat.w, flat.zw);
            mat2 columns = mat2(flat.xy, flat.zw);
            mat3x4 resized = mat3x4(world);
            outBuf.data[1] = fromVector[1][0] + mixed[1][2] + columns[0][1] + resized[2][3];
        }
    }
}
"""


def test_metal_spreads_mixed_constructor_components_over_the_columns():
    metal = MetalCodeGen().generate(parse(METAL_CONSTRUCTORS))

    assert (
        "inline float2x2 __crossgl_float2x2_from_float4(float4 p0) {\n"
        "    return float2x2(float2(p0.x, p0.y), float2(p0.z, p0.w));\n}\n"
    ) in metal
    assert (
        "inline float2x3 __crossgl_float2x3_from_float2_float_float_float2("
        "float2 p0, float p1, float p2, float2 p3) {\n"
        "    return float2x3(float3(p0.x, p0.y, p1), float3(p2, p3.x, p3.y));\n}\n"
    ) in metal
    assert lines(metal, "fromVector = __crossgl_float2x2_from_float4(flat);")
    assert lines(metal, "columns = float2x2(flat.xy, flat.zw);")


def test_metal_resizes_constant_buffer_matrices_column_by_column():
    metal = MetalCodeGen().generate(parse(METAL_CONSTRUCTORS))

    # The helper takes the matrix by value and keeps its first three columns.
    assert (
        "inline float3x4 __crossgl_resize_float4x4_to_float3x4(float4x4 m) {\n"
        "    return float3x4(m[0], m[1], m[2]);\n}\n"
    ) in metal
    assert lines(metal, "resized = __crossgl_resize_float4x4_to_float3x4(frame.world);")
