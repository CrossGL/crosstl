import re
from typing import List

import pytest

import crosstl.translator as cgl_translator
from crosstl import translate
from crosstl.backend.import_refusals import SlangImportRefused
from crosstl.backend.slang import SlangCrossGLCodeGen, SlangLexer, SlangParser
from crosstl.translator.ast import ShaderStage


def generate_code(ast_node):
    """Test the code generator
    Args:
        ast_node: The abstract syntax tree generated from the code
    Returns:
        str: The generated code from the abstract syntax tree
    """
    codegen = SlangCrossGLCodeGen.SlangToCrossGLConverter()
    return codegen.generate(ast_node)


@pytest.mark.parametrize("semantic", ["SV_PointSize", "sv_pointsize"])
@pytest.mark.parametrize(
    "backend,builtin",
    [
        ("cgl", "@ gl_PointSize"),
        ("opengl", "gl_PointSize"),
        ("metal", "[[point_size]]"),
    ],
)
def test_point_size_import_survives_cross_target_translation(
    tmp_path, semantic, backend, builtin
):
    source = tmp_path / "point_size.slang"
    source.write_text(
        f"""
        struct VertexInput {{ float4 position : POSITION; }};
        struct VertexOutput {{
            float4 position : SV_Position;
            float size : {semantic};
        }};
        [shader("vertex")]
        VertexOutput main(VertexInput input) {{
            VertexOutput output;
            output.position = input.position;
            output.size = 2.0;
            return output;
        }}
        """,
        encoding="utf-8",
    )
    output = translate(str(source), backend=backend)
    assert builtin in output
    assert "SV_PointSize" not in output
    assert "sv_pointsize" not in output


@pytest.mark.parametrize("semantic", ["SV_PointCoord", "sv_pointcoord"])
@pytest.mark.parametrize(
    "backend,builtin",
    [
        ("cgl", "vec2 point @ gl_PointCoord"),
        ("opengl", "vec4(gl_PointCoord,"),
        ("gles", "vec4(gl_PointCoord,"),
        ("webgl", "vec4(gl_PointCoord,"),
        ("metal", "[[point_coord]]"),
        ("rust", "#[spirv(point_coord)]"),
        ("vulkan", "BuiltIn PointCoord"),
        ("slang", "float2 point : SV_PointCoord"),
    ],
)
def test_fragment_point_coordinates_use_the_target_builtin(
    tmp_path, semantic, backend, builtin
):
    source = tmp_path / "point_coord.slang"
    source.write_text(
        f"""[shader("fragment")]
        float4 main(float2 uv : TEXCOORD0, float2 point : {semantic}) : SV_Target {{
            return float4(point, uv.x, 1.0);
        }}
        """,
        encoding="utf-8",
    )
    output = translate(str(source), backend=backend, format_output=False)
    assert output.count(builtin) == 1
    if backend != "slang":
        assert "sv_pointcoord" not in output.lower()


def tokenize_code(code: str) -> List:
    lexer = SlangLexer(code)
    return lexer.tokenize()


def parse_code(tokens: List):
    parser = SlangParser(tokens)
    return parser.parse()


def test_struct_codegen():
    code = """
    struct AssembledVertex
    {
    float3	position : POSITION;
    };
    """
    try:
        tokens = tokenize_code(code)
        ast = parse_code(tokens)
        generated_code = generate_code(ast)
        print(generated_code)
    except SyntaxError:
        pytest.fail("Struct parsing or code generation not implemented.")


def test_class_declaration_codegen_from_slang_cpu_program():
    # Source: shader-slang/slang@142e00d9342eccf0613ed1b18d81cb003c5d6f09
    # tests/cpu-program/class.slang
    code = """
    class MyClass
    {
        int intMember;
        __init()
        {
            intMember = 0;
        }
        int method()
        {
            return intMember;
        }
    }

    int main()
    {
        return 0;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "struct MyClass" in generated_code
    assert "int intMember;" in generated_code
    assert "int main()" in generated_code
    cgl_translator.parse(generated_code)


def test_import_and_include_paths_codegen():
    code = """
    import MyApp.Shadowing;
    import "dir/file-name.slang";
    __include "scene-helpers";
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "import MyApp.Shadowing;" in generated_code
    assert 'import "dir/file-name.slang";' in generated_code
    assert 'import "scene-helpers";' in generated_code
    assert "dir/file-name.slang;" not in generated_code.replace(
        '"dir/file-name.slang"', ""
    )
    cgl_translator.parse(generated_code)


def test_imports_emit_as_parseable_crossgl_unit_preamble():
    code = """
    import common;

    [shader("compute")]
    void main() {
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert generated_code.startswith("import common;\n\nshader main {")
    cgl_translator.parse(generated_code)


def test_qualified_module_declaration_from_core_module_metadata_codegen():
    # Source: official Slang standard-library core metadata emits
    # SLANG_RAW("public module core;\n").
    code = """
    public module core;

    [shader("compute")]
    [numthreads(1, 1, 1)]
    void main() {
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert ast.modules == ["core"]
    assert ast.global_vars == []
    assert "module core;" not in generated_code
    cgl_translator.parse(generated_code)


def test_target_intrinsic_struct_modifier_from_interop_docs_codegen():
    # Source: Slang User Guide, Interoperation with Target-Specific Code,
    # "Defining Intrinsic Types" documents __target_intrinsic before a struct.
    code = """
    __target_intrinsic(cpp, "std::string")
    struct CppString
    {
        uint length;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "struct CppString" in generated_code
    assert "__target_intrinsic" not in generated_code
    cgl_translator.parse(generated_code)


def test_identifier_include_path_codegen_uses_slang_file_lookup_semantics():
    # Slang modules docs: __include dir.file_name resolves like "dir/file-name".
    code = """
    module utils;
    __include utils.tonemap_filter;

    [shader("compute")]
    void main() {
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert generated_code.startswith('import "utils/tonemap-filter";\n\nshader main {')
    assert "utils.tonemap_filter" not in generated_code
    cgl_translator.parse(generated_code)


def test_numthreads_without_shader_attribute_codegen_emits_compute_layout():
    code = """
    Texture2D<uint> gStatsRayCount;
    RWTexture2D<uint> gStatsRayCountTotal;

    [numthreads(16, 16, 1)]
    void main(uint3 dispatchThreadId : SV_DispatchThreadID)
    {
        uint totalRays = gStatsRayCount[dispatchThreadId.xy];
        gStatsRayCountTotal[dispatchThreadId.xy] = totalRays;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "compute {" in generated_code
    assert (
        "layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;"
        in generated_code
    )
    assert "uvec3 dispatchThreadId @ gl_GlobalInvocationID" in generated_code
    assert (
        "imageStore(gStatsRayCountTotal, dispatchThreadId.xy, "
        "uvec4(totalRays, 0u, 0u, 1u));" in generated_code
    )
    cgl_translator.parse(generated_code)


@pytest.mark.parametrize(
    ("attribute", "crossgl_attribute", "directx_attribute"),
    [
        ("[WaveSize(32)]", "@ WaveSize(32)", "[WaveSize(32)]"),
        ("[WaveSize(16, 64)]", "@ WaveSize(16, 64)", "[WaveSize(16, 64)]"),
        ("[WaveSize(16, 64, 32)]", "@ WaveSize(16, 64, 32)", "[WaveSize(16, 64, 32)]"),
    ],
)
def test_wave_size_attribute_is_carried_to_crossgl_entry_point(
    tmp_path, attribute, crossgl_attribute, directx_attribute
):
    code = f"""
    RWStructuredBuffer<uint> outp;
    [shader("compute")]
    {attribute}
    [numthreads(64, 1, 1)]
    void main(uint3 id : SV_DispatchThreadID) {{ outp[id.x] = WaveActiveSum(id.x); }}
    """

    generated_code = generate_code(parse_code(tokenize_code(code)))

    assert crossgl_attribute in generated_code
    assert (
        "layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;"
        in generated_code
    )
    cgl_translator.parse(generated_code)

    source = tmp_path / "ws.slang"
    source.write_text(code)
    directx = translate(str(source), backend="directx")
    assert directx_attribute in directx
    assert "[numthreads(64, 1, 1)]" in directx


def test_wave_size_attribute_after_numthreads_is_carried():
    code = """
    RWStructuredBuffer<uint> outp;
    [numthreads(64, 1, 1)]
    [WaveSize(32)]
    void main(uint3 id : SV_DispatchThreadID) { outp[id.x] = WaveActiveSum(id.x); }
    """

    generated_code = generate_code(parse_code(tokenize_code(code)))

    assert "@ WaveSize(32)" in generated_code
    assert "compute {" in generated_code
    cgl_translator.parse(generated_code)


def test_struct_array_member_codegen():
    code = """
    struct Cluster {
        float weights[4];
        float4 colors[2][3] : COLOR0;
    };
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "float weights[4];" in generated_code
    assert "vec4 colors[2][3]" in generated_code


def test_struct_trailing_variable_initializer_codegen_reparse_from_slang_docs():
    # Source: Slang declarations docs, Structure Types section, documents a
    # C-style struct declaration used as a variable declaration.
    code = """
    struct Association
    {
        int from;
        int to;
    } associations[] =
    {
        { 1, 1 },
        { 2, 4 },
    };
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "struct Association" in generated_code
    assert "Association associations[] = {{1, 1}, {2, 4}};" in generated_code
    cgl_translator.parse(generated_code)


def test_forward_struct_declaration_codegen_from_generated_conformance_sample():
    # Source: shader-slang/slang@52339028a2aa703271533454c6b9528a534bac31
    # docs/generated/tests/conformance/types-struct/struct-no-body-decl.slang
    code = """
    struct ForwardDeclared;

    struct ForwardDeclared
    {
        int x;
    }

    RWStructuredBuffer<int> output;

    [numthreads(1,1,1)]
    void main()
    {
        ForwardDeclared fd;
        fd.x = 55;
        output[0] = fd.x;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert generated_code.count("struct ForwardDeclared") == 1
    assert "int x;" in generated_code
    assert "ForwardDeclared fd;" in generated_code
    assert "output[0] = fd.x;" in generated_code
    cgl_translator.parse(generated_code)


def test_uninitialized_global_const_codegen_reparse_from_slang_bug_fixture():
    # Source: shader-slang/slang@29e69b0bf626f87500be73a7fb3764db25658c66
    # tests/bugs/static-const-without-default-value.slang
    code = """
    static const int globalVar;
    static const int initializedVar = 42;
    const int nonStaticVar;
    static int nonConstVar;

    [numthreads(1,1,1)]
    void computeMain(uint3 dispatchThreadID : SV_DispatchThreadID)
    {
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "static const int globalVar;" in generated_code
    assert "static const int initializedVar = 42;" in generated_code
    assert "int nonStaticVar;" in generated_code
    assert "static int nonConstVar;" in generated_code
    assert "const int nonStaticVar;" not in generated_code
    cgl_translator.parse(generated_code)


def test_non_main_compute_shader_entry_codegen_preserves_stage_entry():
    # Reduced from shader-slang/slang@29e69b0bf626f87500be73a7fb3764db25658c66
    # examples/hello-world/hello-world.slang.
    code = """
    StructuredBuffer<float> buffer0;
    StructuredBuffer<float> buffer1;
    RWStructuredBuffer<float> result;

    [shader("compute")]
    [numthreads(1,1,1)]
    void computeMain(uint3 threadId : SV_DispatchThreadID)
    {
        uint index = threadId.x;
        result[index] = buffer0[index] + buffer1[index];
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "compute {" in generated_code
    assert (
        "void computeMain(uvec3 threadId @ gl_GlobalInvocationID) @ stage_entry"
        in generated_code
    )
    parsed = cgl_translator.parse(generated_code)
    compute_stage = parsed.stages[ShaderStage.COMPUTE]
    assert compute_stage.entry_point.name == "computeMain"
    assert not compute_stage.local_functions


def test_non_main_graphics_shader_entries_preserve_stage_entry():
    code = """
    struct VOut { float4 pos : SV_Position; };

    [shader("vertex")]
    VOut vsMain(uint iid : SV_InstanceID) {
        VOut o;
        o.pos = float4(float(iid), 0.0, 0.0, 1.0);
        return o;
    }

    [shader("fragment")]
    float4 fsMain(VOut i) : SV_Target {
        return float4(1.0, 0.0, 0.0, 1.0);
    }
    """

    generated_code = generate_code(parse_code(tokenize_code(code)))

    assert "VOut vsMain(uint iid @ gl_InstanceID) @ stage_entry" in generated_code
    assert "vec4 fsMain(VOut i) @ gl_FragColor @ stage_entry" in generated_code
    parsed = cgl_translator.parse(generated_code)
    assert parsed.stages[ShaderStage.VERTEX].entry_point.name == "vsMain"
    assert parsed.stages[ShaderStage.FRAGMENT].entry_point.name == "fsMain"


def test_explicit_stage_attribute_keeps_result_semantic_helper_local():
    code = """
    float4 shade(float4 color) : SV_Target {
        return color;
    }

    [shader("fragment")]
    float4 fsMain() : SV_Target {
        return shade(float4(1.0));
    }
    """

    generated_code = generate_code(parse_code(tokenize_code(code)))

    assert generated_code.count("fragment {") == 1
    assert "vec4 shade(vec4 color) {" in generated_code
    assert "vec4 fsMain() @ gl_FragColor @ stage_entry" in generated_code
    parsed = cgl_translator.parse(generated_code)
    assert parsed.stages[ShaderStage.FRAGMENT].entry_point.name == "fsMain"


def test_explicit_vertex_stage_drops_result_semantic_from_helper():
    code = """
    struct VOut {
        float4 pos : SV_Position;
        float4 col : COLOR0;
    };

    float4 place(float3 p) : SV_Position {
        return float4(p, 1.0);
    }

    [shader("vertex")]
    VOut vsMain(float3 p : POSITION, float4 c : COLOR0) {
        VOut o;
        o.pos = place(p);
        o.col = c;
        return o;
    }
    """

    generated_code = generate_code(parse_code(tokenize_code(code)))

    assert "vec4 place(vec3 p) {" in generated_code
    assert (
        "VOut vsMain(vec3 p @ Position, vec4 c @ Color0) @ stage_entry"
        in generated_code
    )
    parsed = cgl_translator.parse(generated_code)
    assert parsed.stages[ShaderStage.VERTEX].entry_point.name == "vsMain"


def test_name_first_property_codegen_from_generated_interface_sample():
    code = """
    struct IntProperty
    {
        int _val;
        property prop : int { get { return _val; } }
    }
    """

    ast = parse_code(tokenize_code(code))
    generated_code = generate_code(ast)

    assert "struct IntProperty" in generated_code
    assert "int _val;" in generated_code
    assert "int get_prop()" in generated_code
    assert "int prop;" not in generated_code
    cgl_translator.parse(generated_code)


def test_struct_comma_member_declarators_codegen():
    code = """
    struct Uniforms {
        float screenWidth, screenHeight;
        float focalLength, frameHeight;
    };
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "float screenWidth;" in generated_code
    assert "float screenHeight;" in generated_code
    assert "float focalLength;" in generated_code
    assert "float frameHeight;" in generated_code
    assert "screenWidth, screenHeight" not in generated_code


def test_typealias_codegen():
    code = """
    typealias Color = float4;
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "typedef vec4 Color;" in generated_code


def test_generic_typealias_codegen_from_slang_neural_modules():
    # Source: shader-slang/slang source/standard-modules/neural/hash-function.slang
    # declares internal typealias uvec<int Dim> = Array<uint32_t, Dim>;
    code = """
    implementing neural;

    internal typealias uvec<int Dim> = Array<uint32_t, Dim>;
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "typedef Array<uint, Dim> uvec<int Dim>;" in generated_code


def test_typealias_logical_not_generic_argument_codegen_reparse():
    # Reduced from shader-slang/slang@4511c96d89ae80b211fd286040ce5032d716d98d
    # tests/compute/logical-operators-constant-fold.slang.
    code = """
    static const bool FALSE_VAL = false;
    static const bool TRUE_VAL = true;

    struct ValueHolder<bool condition>
    {
        static const int value = condition ? 1 : 0;
    };

    typealias TestNotFalse = ValueHolder<!FALSE_VAL>;
    typealias TestAnd = ValueHolder<TRUE_VAL && !FALSE_VAL>;
    typealias TestOr = ValueHolder<FALSE_VAL || !FALSE_VAL>;

    [numthreads(1, 1, 1)]
    void computeMain(int3 dispatchThreadID : SV_DispatchThreadID)
    {
        bool allCorrect =
            TestNotFalse.value == 1 &&
            TestAnd.value == 1 &&
            TestOr.value == 1;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    for alias in ("TestNotFalse", "TestAnd", "TestOr"):
        assert f"typedef ValueHolder_true {alias};" in generated_code
    assert "static const int ValueHolder_true_value = (true ? 1 : 0);" in generated_code
    assert "ValueHolder<" not in generated_code
    cgl_translator.parse(generated_code)


def test_generic_value_expression_argument_codegen_reparse_from_slang_bug_fixture():
    # Source: shader-slang/slang@29e69b0bf626f87500be73a7fb3764db25658c66
    # tests/bugs/generic-uint-value-param.slang
    code = """
    struct BoolG<let v : bool>
    { }

    struct Test<let v : uint>
    {
        int arr[v];
    }

    static const uint uv = 5;

    void t()
    {
        BoolG<true> gt;
        BoolG<bool(1)> gt2;
        BoolG<1 != 2> gt3;
        Test<uv> v;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    for name in ("gt", "gt2", "gt3"):
        assert f"BoolG_true {name};" in generated_code
    assert "Test_uv v;" in generated_code
    assert "int arr[uv];" in generated_code
    assert "BoolG<bool(1)>" not in generated_code
    cgl_translator.parse(generated_code)


def test_invalid_value_expression_type_specialization_codegen_reparse_timeout_guard():
    # Source: shader-slang/slang@29e69b0bf626f87500be73a7fb3764db25658c66
    # tests/diagnostics/generic-invalid-type-specialization.slang. The source
    # is a negative Slang diagnostic, but the importer must not emit CrossGL
    # that sends the frontend generic parser into an expression loop.
    code = """
    RWStructuredBuffer<int> outputBuffer;

    struct Check<T>
    {
        T v;
    };

    [numthreads(4, 1, 1)]
    void computeMain(uint3 dispatchThreadID : SV_DispatchThreadID)
    {
        int index = dispatchThreadID.x;
        Check<2 + 2> v;
        outputBuffer[index] = index;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)

    with pytest.raises(
        SlangImportRefused, match=re.escape("the value '2+2' for the type parameter")
    ):
        generate_code(ast)


def test_generic_static_member_scope_codegen_reparse_from_upstream_diagnostic():
    # Reduced from shader-slang/slang@4511c96d89ae80b211fd286040ce5032d716d98d
    # tests/language-feature/generics/recursive-generic-eval-budget.slang.
    code = """
    struct Loop<let x : int>
    {
        static const int value = Loop<x + 1>::value;
    }

    int useValue = Loop<0>::value;
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)

    # The value never ends, which slangc refuses too.
    with pytest.raises(SlangImportRefused, match="copies of generic structures"):
        generate_code(ast)


def test_visibility_qualified_struct_codegen_from_mlp_training_adam_sample():
    code = """
    public struct AdamState
    {
        internal NFloat mean;
        internal NFloat variance;
        internal int iteration;
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "struct AdamState" in generated_code
    assert "NFloat mean;" in generated_code
    assert "NFloat variance;" in generated_code
    assert "int iteration;" in generated_code
    assert "public" not in generated_code
    assert "internal" not in generated_code


def test_static_const_struct_field_initializer_codegen_from_mlp_training_adam_sample():
    # Source: shader-slang/slang@52339028a2aa703271533454c6b9528a534bac31
    # examples/mlp-training/adam.slang
    code = """
    public struct AdamOptimizer
    {
        public static const NFloat beta1 = 0.9h;
        public static const NFloat epsilon = 1e-7h;
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "static const NFloat AdamOptimizer_beta1 = float16(0.9);" in generated_code
    assert (
        "static const NFloat AdamOptimizer_epsilon = float16(0.0000001);"
        in generated_code
    )
    assert "public" not in generated_code
    cgl_translator.parse(generated_code)


def test_reserved_crossgl_names_are_sanitized_from_reflection_api_sample():
    code = """
    struct RasterVertex
    {
        float2 uv;
    }

    struct Material
    {
        Texture2D<float3> albedoMap;
        SamplerState sampler;
    }

    uniform ParameterBlock<Material> material;

    [shader("fragment")]
    float4 fragmentMain(
        in RasterVertex vertex : R)
        : SV_Target0
    {
        float3 albedo = material.albedoMap.Sample(material.sampler, vertex.uv);
        return float4(albedo, 1);
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "sampler material_sampler @vk_binding(1, 0);" in generated_code
    assert "RasterVertex vertex_ @ R" in generated_code
    assert "texture(material_albedoMap, material_sampler, vertex_.uv)" in generated_code
    assert " material.sampler," not in generated_code
    assert " vertex.uv" not in generated_code
    cgl_translator.parse(generated_code)


def test_reserved_function_name_and_register_space_from_parameter_block_sample():
    code = """
    struct A
    {
        float4 au;
        Texture2D at1;
        SamplerState as;
    }

    [[vk::binding(0, 2)]]
    ParameterBlock<A> a : register(space2);

    float4 use(float4 val) { return val; }
    float4 use(Texture2D t, SamplerState s)
    {
        return t.Sample(s, 0.0);
    }

    float4 main() : SV_Target
    {
        return use(a.au) + use(a.at1, a.as);
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "ConstantBuffer<A> a @vk_binding(0, 2);" in generated_code
    assert "texture2D a_at1 @vk_binding(1, 2);" in generated_code
    assert "sampler a_as @vk_binding(2, 2);" in generated_code
    assert "@register(space2)" not in generated_code
    assert "vec4 use_(vec4 val)" in generated_code
    assert "vec4 use_(texture2D t, sampler s)" in generated_code
    assert "return use_(a.au) + use_(a_at1, a_as);" in generated_code
    cgl_translator.parse(generated_code)


def test_entry_point_parameter_block_becomes_module_parameters_codegen():
    # Source: shader-slang/slang tests/bindings/entrypoint-parameter-block.slang
    # at 564ac9f050d6569efd773e2f74e7d067a4e54baa.
    code = """
    struct Params {
        Sampler2D<float4> tex;
    }

    [shader("pixel")]
    float4 main(float2 uv, ParameterBlock<Params> params) {
        return params.tex.Sample(uv);
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "vec4 main(vec2 uv)" in generated_code
    assert "sampler2D params_tex @vk_binding(0, 0);" in generated_code
    assert "ParameterBlock<Params> params" not in generated_code
    assert "return texture(params_tex, uv);" in generated_code
    cgl_translator.parse(generated_code)


def test_uppercase_hlsl_system_semantics_codegen_from_vireo_fixture():
    # Source style: HenriMichelon/vireo_samples src/shaders/deferred_lighting.frag.slang.
    code = """
    struct VertexOutput {
        float4 position : SV_POSITION;
        float2 uv : TEXCOORD;
    };

    [shader("fragment")]
    float4 fragmentMain(VertexOutput input) : SV_TARGET
    {
        return input.position;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "vec4 position @ gl_Position;" in generated_code
    assert "vec4 fragmentMain(VertexOutput input) @ gl_FragColor" in generated_code
    assert "@ SV_POSITION" not in generated_code
    assert "@ SV_TARGET" not in generated_code
    cgl_translator.parse(generated_code)


def test_texcoord7_semantic_codegen_matches_directx_common_semantics():
    code = """
    struct VertexOutput {
        float2 uv7 : TEXCOORD7;
    };

    [shader("fragment")]
    float4 fragmentMain(VertexOutput input, float2 fallbackUV : TEXCOORD7) : SV_Target0
    {
        return float4(input.uv7 + fallbackUV, 0.0, 1.0);
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "vec2 uv7 @ TexCoord7;" in generated_code
    assert "vec2 fallbackUV @ TexCoord7" in generated_code
    assert "@ TEXCOORD7" not in generated_code
    cgl_translator.parse(generated_code)


def test_high_texcoord_semantic_codegen_matches_hlsl_varying_packing():
    code = """
    struct VertexOutput {
        float2 uv9 : TEXCOORD9;
        float3 detailWeights : TEXCOORD12;
    };

    [shader("fragment")]
    float4 fragmentMain(VertexOutput input, float2 fallbackUV : TEXCOORD10) : SV_Target0
    {
        return float4(input.uv9 + fallbackUV, input.detailWeights.x, 1.0);
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "vec2 uv9 @ TexCoord9;" in generated_code
    assert "vec3 detailWeights @ TexCoord12;" in generated_code
    assert "vec2 fallbackUV @ TexCoord10" in generated_code
    assert "@ TEXCOORD9" not in generated_code
    assert "@ TEXCOORD10" not in generated_code
    assert "@ TEXCOORD12" not in generated_code
    cgl_translator.parse(generated_code)


def test_high_color_semantic_codegen_matches_hlsl_varying_packing():
    code = """
    struct VertexOutput {
        float4 debugAlbedo : COLOR8;
        uint materialId : COLOR11;
    };

    [shader("fragment")]
    float4 fragmentMain(VertexOutput input, float4 fallbackColor : COLOR9) : SV_Target0
    {
        return input.debugAlbedo + fallbackColor;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "vec4 debugAlbedo @ Color8;" in generated_code
    assert "uint materialId @ Color11;" in generated_code
    assert "vec4 fallbackColor @ Color9" in generated_code
    assert "@ COLOR8" not in generated_code
    assert "@ COLOR9" not in generated_code
    assert "@ COLOR11" not in generated_code
    cgl_translator.parse(generated_code)


def test_high_index_vertex_stream_semantics_codegen_matches_hlsl_mesh_layouts():
    code = """
    struct VertexInput {
        float3 normal : NORMAL8;
        float4 tangent : TANGENT9;
        float3 binormal : BINORMAL10;
        uint4 blendIndices : BLENDINDICES11;
        float4 blendWeight : BLENDWEIGHT12;
    };

    [shader("vertex")]
    float4 vertexMain(VertexInput input, float4 fallbackWeight : BLENDWEIGHT13) : SV_Position
    {
        return float4(input.normal, 1.0) + fallbackWeight;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "vec3 normal @ in_Normal8;" in generated_code
    assert "vec4 tangent @ in_Tangent9;" in generated_code
    assert "vec3 binormal @ in_Binormal10;" in generated_code
    assert "uvec4 blendIndices @ in_BlendIndices11;" in generated_code
    assert "vec4 blendWeight @ in_BlendWeight12;" in generated_code
    assert "vec4 fallbackWeight @ in_BlendWeight13" in generated_code
    assert "@ NORMAL8" not in generated_code
    assert "@ TANGENT9" not in generated_code
    assert "@ BINORMAL10" not in generated_code
    assert "@ BLENDINDICES11" not in generated_code
    assert "@ BLENDWEIGHT12" not in generated_code
    assert "@ BLENDWEIGHT13" not in generated_code
    cgl_translator.parse(generated_code)


def test_common_hlsl_system_semantics_codegen_maps_to_crossgl_builtins_case_insensitive():
    code = """
    [shader("vertex")]
    float4 vertexMain(uint vertexId : SV_VERTEXID,
                      uint instanceId : sv_instanceid) : SV_Position
    {
        return float4(0.0);
    }

    [shader("fragment")]
    float4 fragmentMain(bool frontFace : SV_ISFRONTFACE,
                        uint sampleIndex : sv_sampleindex,
                        uint coverage : SV_COVERAGE,
                        uint primitiveId : SV_PRIMITIVEID) : SV_Target0
    {
        return float4(1.0);
    }

    [shader("compute")]
    void computeMain(uint3 dispatchId : SV_DISPATCHTHREADID,
                     uint3 groupThreadId : sv_groupthreadid,
                     uint3 groupId : Sv_GroupId,
                     uint groupIndex : SV_GROUPINDEX)
    {
        return;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "uint vertexId @ gl_RelativeVertexID" in generated_code
    assert "uint instanceId @ gl_InstanceID" in generated_code
    assert "bool frontFace @ gl_FrontFacing" in generated_code
    assert "uint sampleIndex @ gl_SampleID" in generated_code
    assert "uint coverage @ gl_SampleMaskIn" in generated_code
    assert "uint primitiveId @ gl_PrimitiveID" in generated_code
    assert "uvec3 dispatchId @ gl_GlobalInvocationID" in generated_code
    assert "uvec3 groupThreadId @ gl_LocalInvocationID" in generated_code
    assert "uvec3 groupId @ gl_WorkGroupID" in generated_code
    assert "uint groupIndex @ gl_LocalInvocationIndex" in generated_code
    assert "@ SV_VERTEXID" not in generated_code
    assert "@ sv_instanceid" not in generated_code
    assert "@ SV_ISFRONTFACE" not in generated_code
    assert "@ sv_sampleindex" not in generated_code
    assert "@ SV_COVERAGE" not in generated_code
    assert "@ SV_PRIMITIVEID" not in generated_code
    assert "@ SV_DISPATCHTHREADID" not in generated_code
    assert "@ sv_groupthreadid" not in generated_code
    assert "@ Sv_GroupId" not in generated_code
    assert "@ SV_GROUPINDEX" not in generated_code
    cgl_translator.parse(generated_code)


def test_fragment_sv_coverage_parameter_codegen_uses_sample_mask_in():
    code = """
    [shader("fragment")]
    float4 fragmentMain(uint coverage : SV_Coverage) : SV_Target
    {
        return float4(float(coverage), 0.0, 0.0, 1.0);
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "uint coverage @ gl_SampleMaskIn" in generated_code
    assert "uint coverage @ gl_SampleMask)" not in generated_code
    assert "@ SV_Coverage" not in generated_code
    cgl_translator.parse(generated_code)


def test_fragment_sv_coverage_outputs_codegen_remain_sample_mask():
    code = """
    struct FragmentOutput
    {
        float4 color : SV_Target0;
        uint coverage : SV_Coverage;
    };

    [shader("fragment")]
    uint coverageReturn() : SV_Coverage
    {
        return 1;
    }

    [shader("fragment")]
    FragmentOutput structReturn()
    {
        FragmentOutput output;
        output.color = float4(1.0);
        output.coverage = 1;
        return output;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "uint coverageReturn() @ gl_SampleMask" in generated_code
    assert "uint coverage @ gl_SampleMask;" in generated_code
    assert "gl_SampleMaskIn" not in generated_code
    assert "@ SV_Coverage" not in generated_code
    cgl_translator.parse(generated_code)


def test_barycentric_system_semantics_codegen_canonicalizes_fragment_parameters():
    code = """
    [shader("fragment")]
    float4 perspectiveMain(float3 bary : SV_Barycentrics) : SV_Target0
    {
        return float4(bary, 1.0);
    }

    [shader("fragment")]
    float4 noPerspectiveMain(noperspective float3 bary : SV_Barycentrics) : SV_Target1
    {
        return float4(bary, 1.0);
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "vec3 bary @ gl_BaryCoordEXT" in generated_code
    assert "noperspective vec3 bary @ gl_BaryCoordNoPerspEXT" in generated_code
    assert "@ SV_Barycentrics" not in generated_code
    cgl_translator.parse(generated_code)


def test_target_and_depth_system_semantics_codegen_canonicalizes_dynamic_variants():
    code = """
    [shader("fragment")]
    float4 colorMain(float2 uv : TEXCOORD0) : SV_TARGET8
    {
        return float4(uv, 0.0, 0.0, 1.0);
    }

    [shader("fragment")]
    float depthMain() : SV_DEPTHGREATEREQUAL
    {
        return 1.0;
    }

    [shader("fragment")]
    void depthAndColor(out float depth : SV_DEPTHLESSEQUAL,
                       out float4 color : SV_TARGET9)
    {
        depth = 1.0;
        color = float4(1.0);
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "vec4 colorMain(vec2 uv @ TexCoord0) @ gl_FragData[8]" in generated_code
    assert "float depthMain() @ gl_FragDepth" in generated_code
    assert "out float depth @ gl_FragDepth" in generated_code
    assert "out vec4 color @ gl_FragData[9]" in generated_code
    assert "@ SV_TARGET8" not in generated_code
    assert "@ SV_TARGET9" not in generated_code
    assert "@ SV_DEPTHGREATEREQUAL" not in generated_code
    assert "@ SV_DEPTHLESSEQUAL" not in generated_code
    cgl_translator.parse(generated_code)


def test_raster_system_semantics_codegen_canonicalizes_layer_viewport_and_distances():
    code = """
    struct RasterOutput
    {
        float4 position : SV_Position;
        uint view : sv_viewid;
        uint layer : sv_rendertargetarrayindex;
        uint viewport : SV_VIEWPORTARRAYINDEX;
        float clip : SV_ClipDistance3;
        float cull : sv_culldistance2;
    };

    [shader("vertex")]
    RasterOutput vertexMain(float4 position : POSITION)
    {
        RasterOutput output;
        output.position = position;
        output.view = 0;
        output.layer = 1;
        output.viewport = 2;
        output.clip = 1.0;
        output.cull = 0.0;
        return output;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "uint view @ gl_ViewIndex;" in generated_code
    assert "uint layer @ gl_Layer;" in generated_code
    assert "uint viewport @ gl_ViewportIndex;" in generated_code
    assert "float clip @ gl_ClipDistance;" in generated_code
    assert "float cull @ gl_CullDistance;" in generated_code
    assert "@ sv_viewid" not in generated_code
    assert "@ sv_rendertargetarrayindex" not in generated_code
    assert "@ SV_VIEWPORTARRAYINDEX" not in generated_code
    assert "@ SV_ClipDistance3" not in generated_code
    assert "@ sv_culldistance2" not in generated_code
    cgl_translator.parse(generated_code)


def test_fragment_sv_position_parameter_codegen_uses_frag_coord():
    code = """
    [shader("fragment")]
    float4 fragmentMain(float4 pos : SV_Position) : SV_Target
    {
        return float4(pos.xy, 0.0, 1.0);
    }

    [shader("vertex")]
    float4 vertexMain(float3 position : POSITION) : SV_Position
    {
        return float4(position, 1.0);
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "vec4 fragmentMain(vec4 pos @ gl_FragCoord) @ gl_FragColor" in generated_code
    assert "vec4 vertexMain(vec3 position @ Position) @ gl_Position" in generated_code
    cgl_translator.parse(generated_code)


def test_interpolation_qualifiers_codegen_remains_parseable_crossgl():
    code = """
    struct VSOutput
    {
        float4 Pos : SV_POSITION;
        nointerpolation uint TextureIndex;
        linear centroid float2 Uv : TEXCOORD0;
        sample float4 CoverageColor : COLOR1;
    };

    [shader("fragment")]
    float4 main(centroid noperspective float2 uv : TEXCOORD1,
                linear sample float4 color : COLOR2) : SV_TARGET
    {
        return color;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "nointerpolation uint TextureIndex;" in generated_code
    assert "linear centroid vec2 Uv @ TexCoord0;" in generated_code
    assert "sample vec4 CoverageColor @ Color1;" in generated_code
    assert "centroid noperspective vec2 uv @ TexCoord1" in generated_code
    assert "linear sample vec4 color @ Color2" in generated_code
    assert "@ SV_POSITION" not in generated_code
    assert "@ SV_TARGET" not in generated_code
    cgl_translator.parse(generated_code)


def test_entry_parameter_storage_qualifiers_codegen_matches_directx_signature_shape():
    code = """
    [shader("fragment")]
    void fragmentMain(in float2 uv : TEXCOORD0, out float4 color : SV_Target0)
    {
        color = float4(uv, 0.0, 1.0);
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert (
        "void fragmentMain(in vec2 uv @ TexCoord0, out vec4 color @ gl_FragData[0])"
        in generated_code
    )
    cgl_translator.parse(generated_code)


def test_precise_output_parameter_modifier_codegen_from_hlsl_variable_syntax():
    code = """
    float4x4 g_mWorldViewProjection;

    [shader("vertex")]
    void main(in float3 inPos : POSITION,
              out precise float4 outPos : SV_Position)
    {
        outPos = mul(float4(inPos, 1.0), g_mWorldViewProjection);
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    output_param = ast.functions[0].params[1]
    assert output_param.qualifiers == ["out", "precise"]
    assert (
        "void main(in vec3 inPos @ Position, out vec4 outPos @ gl_Position)"
        in generated_code
    )
    assert "precise" not in generated_code
    cgl_translator.parse(generated_code)


def test_non_tessellation_output_patch_parameter_codegen_reparse_from_slang_bug():
    # Source: shader-slang/slang@29e69b0bf626f87500be73a7fb3764db25658c66
    # tests/bugs/gh-8920-domain-shaders.slang
    code = """
    struct PatchOut {
        int nothing;
    }

    struct VOut {
        int dummy;
    };

    [[shader("vertex")]]
    VOut main(
        const OutputPatch<PatchOut, 1> bp
    ) {
        VOut v;
        v.dummy = bp[0].nothing;
        return v;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "VOut main(PatchOut bp[1])" in generated_code
    assert "v.dummy = bp[0].nothing;" in generated_code
    assert "OutputPatch<PatchOut, 1> bp" not in generated_code
    cgl_translator.parse(generated_code)


def test_struct_methods_do_not_break_field_codegen():
    code = """
    struct Primitive {
        float4 data0;

        float3 getNormal() {
            return data0.xyz;
        }
    };
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "struct Primitive" in generated_code
    assert "vec4 data0;" in generated_code
    assert "FunctionNode(" not in generated_code


def test_ray_payload_access_semantics_codegen_from_ray_tracing_sample():
    code = """
    [raypayload] struct RayPayload
    {
        float4 color : read(caller) : write(caller, closesthit, miss);
    };
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert (
        "vec4 color @ ray_payload_read(caller) "
        "@ ray_payload_write(caller,closesthit,miss);" in generated_code
    )
    assert "@ read(caller):write" not in generated_code
    cgl_translator.parse(generated_code)


def test_if_codegen():
    code = """
    [shader("vertex")]
    VertexStageOutput vertexMain(AssembledVertex assembledVertex){
        VertexStageOutput output;
        output.out_position = assembledVertex.position;
        if (assembledVertex.color.r > 0.5) {
            output.out_position = assembledVertex.color;
        }
        return output;
    }
    """
    try:
        tokens = tokenize_code(code)
        ast = parse_code(tokens)
        generated_code = generate_code(ast)
        print(generated_code)
    except SyntaxError:
        pytest.fail("If statement parsing or code generation not implemented.")


def test_for_codegen():
    code = """
    [shader("vertex")]
    VertexStageOutput vertexMain(AssembledVertex assembledVertex){
        VertexStageOutput output;
        output.out_position = assembledVertex.position;
        for (int i = 0; i < 10; i=i+1) {
            output.out_position += assembledVertex.position;
        }

        return output;
    }
    """
    try:
        tokens = tokenize_code(code)
        ast = parse_code(tokens)
        generated_code = generate_code(ast)
        print(generated_code)
    except SyntaxError:
        pytest.fail("For loop parsing or code generation not implemented.")


def test_for_initializer_uint_and_bool_declaration_codegen():
    code = """
    void main(){
        for (uint i = 0; i < 4; i = i + 1) {
        }
        for (bool done = false; done == false; done = true) {
        }
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "for (uint i = 0; i < 4; i = i + 1) {" in generated_code
    assert "for (bool done = false; done == false; done = true) {" in generated_code


def test_increment_decrement_expression_codegen():
    code = """
    void main(){
        for (int i = 0; i < 4; i++) {
        }
        j--;
        ++k;
        --items[index];
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "for (int i = 0; i < 4; i++) {" in generated_code
    assert "j--;" in generated_code
    assert "++k;" in generated_code
    assert "--items[index];" in generated_code


def test_for_initializer_custom_generic_and_qualified_declaration_codegen():
    code = """
    void main(Buffer<float> source){
        for (const uint i = 0; i < 4; i = i + 1) {
        }
        for (Counter cursor = Counter(0); cursor.value < 4; cursor.value += 1) {
        }
        for (Buffer<float> view = source; view.count < 4; view.count += 1) {
        }
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "for (uint i = 0; i < 4; i = i + 1) {" in generated_code
    assert (
        "for (Counter cursor = Counter(0); cursor.value < 4; cursor.value += 1) {"
        in generated_code
    )
    assert (
        "for (samplerBuffer view = source; view.count < 4; view.count += 1) {"
        in generated_code
    )


def test_optional_for_clauses_codegen_as_empty_slots():
    code = """
    void main(){
        for (; ; ) {
            break;
        }
        for (int i = 0; ; ) {
            break;
        }
        for (; i < 4; ) {
            break;
        }
        for (; ; i = i + 1) {
            break;
        }
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "for (; ; ) {" in generated_code
    assert "for (int i = 0; ; ) {" in generated_code
    assert "for (; i < 4; ) {" in generated_code
    assert "for (; ; i = i + 1) {" in generated_code
    assert "None" not in generated_code


def test_break_continue_statement_codegen():
    code = """
    void main(){
        for (int i = 0; i < 4; i = i + 1) {
            break;
            continue;
        }
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "break;" in generated_code
    assert "continue;" in generated_code


def test_discard_statement_codegen():
    code = """
    float4 main(float alpha) {
        if (alpha < 0.5) {
            discard;
        }
        return float4(1.0);
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "discard;" in generated_code
    assert "VariableNode" not in generated_code


def test_switch_case_codegen():
    code = """
    void main() {
        int mode = 0;
        switch (mode) {
            case 0:
                mode = 1;
                break;
            default:
                mode = 2;
        }
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "switch (mode) {" in generated_code
    assert "case 0:" in generated_code
    assert "mode = 1;" in generated_code
    assert "break;" in generated_code
    assert "default:" in generated_code
    assert "mode = 2;" in generated_code


def test_switch_default_before_case_preserves_label_order_codegen():
    code = """
    float choose(int mode) {
        switch (mode) {
            default:
                return 9.0;
            case 1:
                return 1.0;
        }
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert generated_code.index("default:") < generated_code.index("case 1:")


def test_lambda_expression_codegen():
    code = """
    void main() {
        float folded = fold(values, 0, (int acc, int x) => (acc + x));
        float mapped = map(colors, (float3 color) => { return color; });
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert (
        "float folded = fold(values, 0, lambda(int acc, int x, acc + x));"
        in generated_code
    )
    assert (
        "float mapped = map(colors, lambda(vec3 color, { return color; }));"
        in generated_code
    )
    assert "=>" not in generated_code


def test_generic_type_receiver_expression_codegen():
    code = """
    [TorchEntryPoint]
    export __extern_cpp int main() {
        var result = TorchTensor<float>.alloc(Shape(1));
        let count = result.numel();
        let vec = coopVecLoad<4>(input);
        let rs = f.eval<DataTrait0>(1.0);
        return 0;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "var result = TorchTensor<float>.alloc(Shape(1));" in generated_code
    assert "let count = result.numel();" in generated_code
    assert "let vec = coopVecLoad<4>(input);" in generated_code
    assert "let rs = f.eval<DataTrait0>(1.0);" in generated_code
    assert "return 0;" in generated_code


def test_modern_typed_let_var_declarations_codegen_from_official_docs():
    code = """
    let x : int = 7;
    var y : float = 9.0;

    struct Person
    {
        var age : int;
        float height;
    }

    void main()
    {
        let localCount : int = x;
        var localValue : float;
        var inferred = y;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "int x = 7;" in generated_code
    assert "float y = 9.0;" in generated_code
    assert "int age;" in generated_code
    assert "float height;" in generated_code
    assert "int localCount = x;" in generated_code
    assert "float localValue;" in generated_code
    assert "var inferred = y;" in generated_code
    assert "let x :" not in generated_code
    assert "var y :" not in generated_code
    cgl_translator.parse(generated_code)


def test_generic_function_declaration_after_name_codegen():
    code = """
    float GetRayT<let RAY_QUERY_FLAGS: uint>(uint rayInlineFlags)
    {
        return 0.0;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    # CrossGL declares a generic value parameter by its name, which each specialization substitutes.
    assert "float GetRayT<RAY_QUERY_FLAGS>(uint rayInlineFlags)" in generated_code
    assert "return 0.0;" in generated_code
    assert "<let" not in generated_code
    cgl_translator.parse(generated_code)


def test_generic_struct_declaration_after_name_codegen():
    code = """
    struct GenericStruct<T, let N: int>
    {
        T value;
        float weights[N];
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "struct GenericStruct" in generated_code
    assert "T value;" in generated_code
    assert "float weights[N];" in generated_code
    assert "GenericStruct<" not in generated_code


def test_enum_declarations_codegen_from_gpu_printing_sample():
    code = """
    enum EmptyPrintingOp
    {
    };

    enum PrintingOp
    {
        PrintLine,
        PrintF = 2 + 1,
    };
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "enum EmptyPrintingOp" in generated_code
    assert "enum PrintingOp" in generated_code
    assert "PrintLine," in generated_code
    assert "PrintF = 2 + 1," in generated_code


def test_generic_enum_class_codegen_reparse_from_upstream_bug_test():
    # Reduced from shader-slang/slang tests/bugs/11042-generic-enum-scope-conflict.slang.
    code = """
    enum class GenericEnum<T>
    {
        A,
        B,
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "enum GenericEnum" in generated_code
    assert "GenericEnum<" not in generated_code
    assert "A," in generated_code
    assert "B," in generated_code
    cgl_translator.parse(generated_code)


def test_reverse_codegen_rejects_extension_conformance_constructs():
    code = """
    interface IFoo {
        int foo();
    }

    struct MyType : IFoo {
        int value;
    };

    extension<T : IFoo> T : IBar {
        int bar();
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)

    with pytest.raises(
        SlangCrossGLCodeGen.UnsupportedSlangConformanceError,
        match="interface/conformance constructs",
    ) as exc:
        generate_code(ast)

    diagnostic = exc.value
    message = str(diagnostic)
    assert isinstance(diagnostic, ValueError)
    assert not isinstance(diagnostic, NotImplementedError)
    assert "extension T : IBar" in message
    assert diagnostic.project_diagnostic_code == (
        "project.translate.unsupported-feature"
    )
    assert diagnostic.missing_capabilities == ("slang.interface-conformance-lowering",)
    assert diagnostic.constructs == ("extension T : IBar",)
    assert diagnostic.suggested_action in message


def test_reverse_codegen_rejects_generic_prefixed_extension_after_parse():
    # Reduced from shader-slang/slang@0658ed79219d6e4ee526182104ce71d476f787be
    # tests/autodiff/force-unroll-late-specialization.slang.
    code = """
    __generic<T : __BuiltinFloatingPointType, A : IDiffTensorWrapper>
    extension DiffTensorView<T, A>
    {
        [Differentiable]
        __generic<let M : int, let R : int, let N : int>
        vector<T, M> loadVecOnce(vector<uint, N> x)
        {
            vector<T, M> result;
            [ForceUnroll]
            for (int j = 0; j < M; j++)
            {
                result[j] = this.loadOnce(x);
                x[R] += 1;
            }
            return result;
        }
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)

    with pytest.raises(
        SlangCrossGLCodeGen.UnsupportedSlangConformanceError,
        match="interface/conformance constructs",
    ) as exc:
        generate_code(ast)

    assert "extension DiffTensorView<T, A>" in str(exc.value)


def test_reverse_codegen_erases_builtin_generic_where_constraints_from_wave_matrix():
    # Reduced from shader-slang/slang source/standard-modules/neural/WaveMatrix.slang
    # at 5230a81f2fe68afe5cb8d04a1b09d56476f6b960.
    code = """
    struct WaveMatrix<T, int Rows>
    {
        T value;
    };

    void matMad<T, int R0>(
        WaveMatrix<T, R0> a,
        WaveMatrix<T, R0> b,
        inout WaveMatrix<T, R0> c)
        where T : __BuiltinFloatingPointType
        where T.Differential == T
    {
        c = a;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    # ``int R0`` is a value parameter, which CrossGL declares by its name.
    assert "void matMad<T, R0>(" in generated_code
    assert "where" not in generated_code
    assert "__BuiltinFloatingPointType" not in generated_code
    cgl_translator.parse(generated_code)


def test_reverse_codegen_rejects_generic_where_conformance_constraint():
    code = """
    int useFoo<T>(T value) where T : IFoo {
        return value.foo();
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)

    with pytest.raises(
        SlangCrossGLCodeGen.UnsupportedSlangConformanceError,
        match="function useFoo where T : IFoo",
    ):
        generate_code(ast)


def test_reverse_codegen_rejects_typealias_generic_conformance_constraint():
    code = """
    __generic<T : IFoo>
    typealias FooAlias = Array<T, 4>;
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)

    with pytest.raises(
        SlangCrossGLCodeGen.UnsupportedSlangConformanceError,
        match="typealias FooAlias<T> where T : IFoo",
    ):
        generate_code(ast)


def test_for_array_assignment_update_codegen():
    code = """
    void main(){
        int value = 1;
        for (int i = 0; i < 4; items[i] += value) {
        }
        for (int i = 0; i < 4; object.field = value) {
        }
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "for (int i = 0; i < 4; items[i] += value) {" in generated_code
    assert "for (int i = 0; i < 4; object.field = value) {" in generated_code


def test_qualified_declarations_codegen_lower_qualifiers():
    code = """
    static inline float helper(const float x) {
        return x;
    }

    void main(){
        static const float cached = 1.0;
        constexpr float scale = 2.0;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "float helper(float x) {" in generated_code
    assert "float cached = 1.0;" in generated_code
    assert "float scale = 2.0;" in generated_code


def test_standalone_array_and_member_assignment_targets_codegen():
    code = """
    void main(){
        items[0] = 1;
        values[tid.x] += delta;
        object.field = value;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "items[0] = 1;" in generated_code
    assert "values[tid.x] += delta;" in generated_code
    assert "object.field = value;" in generated_code


def test_multi_index_subscript_expressions_codegen_from_official_operator_sample():
    code = """
    int test(S value, int x, int y)
    {
        value[] = 0;
        value[x] = 1;
        value[x, y] = value[1, 0];
        return value[x, y];
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "value[] = 0;" in generated_code
    assert "value[x] = 1;" in generated_code
    assert "value[x, y] = value[1, 0];" in generated_code
    assert "return value[x, y];" in generated_code
    assert "value[(x, y)]" not in generated_code


def test_attributed_subscript_set_accessor_from_upstream_bug_sample_codegen():
    # Source: shader-slang/slang@5230a81f2fe68afe5cb8d04a1b09d56476f6b960
    # tests/bugs/gh-4971.slang
    code = """
    struct Test {
        RWStructuredBuffer<int> val;
        __subscript(int x, int y)->int
        {
            get { return val[x * 3 + y]; }
            [nonmutating] set { val[x * 3 + y] = newValue; }
        }
    }
    Test test;

    [numthreads(1, 1, 1)]
    void computeMain()
    {
        test[0,0] = 1;
    }
    """

    ast = parse_code(tokenize_code(code))

    generated_code = generate_code(ast)

    assert "void test_set_at2(int x, int y, int newValue)" in generated_code
    assert "test_set_at2(0, 0, 1);" in generated_code
    cgl_translator.parse(generated_code)


def test_logical_not_codegen():
    code = """
    bool negate(bool disabled) {
        return !disabled;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "return !disabled;" in generated_code


def test_binary_expression_precedence_preserves_grouping_codegen():
    code = """
    float grouped(float a, float b, float c) {
        return (a + b) * c;
    }

    float divisor(float a, float b, float c) {
        return a / (b * c);
    }

    bool comparisons(bool a, bool b, bool c, bool d) {
        return a == b && c == d;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "return (a + b) * c;" in generated_code
    assert "return a + b * c;" not in generated_code
    assert "return a / (b * c);" in generated_code
    assert "return a / b * c;" not in generated_code
    assert "return a == b && c == d;" in generated_code
    assert "return (a == b && c) == d;" not in generated_code


def test_binary_bitwise_and_shift_precedence_codegen():
    code = """
    uint combine(uint a, uint b, uint c, uint d) {
        return a | b ^ c & d << 1;
    }

    uint grouped(uint a, uint b) {
        return (a | b) << 1;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "return a | b ^ c & d << 1;" in generated_code
    assert "return (a | b) << 1;" in generated_code
    assert "return a | b << 1;" not in generated_code


def test_compound_bitwise_and_shift_assignment_codegen():
    code = """
    void update(uint value, uint mask) {
        value %= 3;
        value &= mask;
        value |= 1;
        value ^= mask;
        value <<= 1;
        value >>= 2;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "value %= 3;" in generated_code
    assert "value &= mask;" in generated_code
    assert "value |= 1;" in generated_code
    assert "value ^= mask;" in generated_code
    assert "value <<= 1;" in generated_code
    assert "value >>= 2;" in generated_code


def test_assignment_associativity_codegen():
    code = """
    void chain(uint a, uint b, uint c, bool flag) {
        a = b = c;
        a += b = c;
        a = flag ? b : c;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "a = b = c;" in generated_code
    assert "a += b = c;" in generated_code
    assert "a = (flag ? b : c);" in generated_code


def test_assignment_expression_operands_are_parenthesized_codegen():
    code = """
    void mixAssignments(uint a, uint b, uint c, bool flag) {
        uint value = (a = b) + c;
        uint other = c + (a = b);
        uint selected = flag ? (a = b) : c;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "uint value = (a = b) + c;" in generated_code
    assert "uint other = c + (a = b);" in generated_code
    assert "uint selected = (flag ? (a = b) : c);" in generated_code
    assert "uint value = a = b + c;" not in generated_code
    assert "uint other = c + a = b;" not in generated_code


def test_ternary_expression_precedence_preserves_grouping_codegen():
    code = """
    float choose(bool flag, float yes, float no) {
        float selected = flag ? yes : no;
        float shifted = (flag ? yes : no) + 1.0;
        return shifted;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "float selected = (flag ? yes : no);" in generated_code
    assert "float shifted = (flag ? yes : no) + 1.0;" in generated_code
    assert "float shifted = flag ? yes : no + 1.0;" not in generated_code


def test_while_codegen():
    code = """
    float countDown(float x) {
        while (x > 0.0) {
            x -= 1.0;
        }
        return x;
    }
    """
    try:
        tokens = tokenize_code(code)
        ast = parse_code(tokens)
        generated_code = generate_code(ast)

        assert "float countDown(float x)" in generated_code
        assert "while (x > 0.0)" in generated_code
        assert "x -= 1.0;" in generated_code
        assert "return x;" in generated_code
    except SyntaxError:
        pytest.fail("While loop parsing or code generation not implemented.")


def test_do_while_codegen():
    code = """
    float countDown(float x) {
        do {
            x -= 1.0;
        } while (x > 0.0);
        return x;
    }
    """
    try:
        tokens = tokenize_code(code)
        ast = parse_code(tokens)
        generated_code = generate_code(ast)

        assert "float countDown(float x)" in generated_code
        assert "do {" in generated_code
        assert "x -= 1.0;" in generated_code
        assert "} while (x > 0.0);" in generated_code
        assert "return x;" in generated_code
    except SyntaxError:
        pytest.fail("Do-while loop parsing or code generation not implemented.")


def test_top_level_attribute_list_before_shader_function_codegen():
    code = """
    [numthreads(8, 8, 1)]
    [shader("compute")]
    void main(uint3 tid : SV_DispatchThreadID) {
        return;
    }
    """
    try:
        tokens = tokenize_code(code)
        ast = parse_code(tokens)
        generated_code = generate_code(ast)

        assert "compute {" in generated_code
        assert (
            "layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;"
            in generated_code
        )
        assert "void main(uvec3 tid @ gl_GlobalInvocationID)" in generated_code
        assert "return;" in generated_code
    except SyntaxError:
        pytest.fail(
            "Top-level attribute-list parsing or code generation not implemented."
        )


def test_attribute_list_after_shader_function_codegen():
    code = """
    [shader("compute")]
    [numthreads(8, 8, 1)]
    void main(uint3 tid : SV_DispatchThreadID) {
        return;
    }
    """
    try:
        tokens = tokenize_code(code)
        ast = parse_code(tokens)
        generated_code = generate_code(ast)

        assert "compute {" in generated_code
        assert (
            "layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;"
            in generated_code
        )
        assert "void main(uvec3 tid @ gl_GlobalInvocationID)" in generated_code
        assert "return;" in generated_code
    except SyntaxError:
        pytest.fail(
            "Post-shader attribute-list parsing or code generation not implemented."
        )


def test_numthreads_roundtrip_to_spirv_local_size(tmp_path):
    code = """
    [numthreads(8, 8, 1)]
    [shader("compute")]
    void main(uint3 tid : SV_DispatchThreadID) {
        return;
    }
    """
    source_path = tmp_path / "compute.slang"
    source_path.write_text(code)

    generated_code = translate(str(source_path), backend="spirv", format_output=False)

    assert "OpExecutionMode" in generated_code
    assert "LocalSize 8 8 1" in generated_code


def test_modern_slang_compute_attributes_codegen():
    code = """
    [[shader("compute")]]
    [numThreads(4, 2, 1)]
    void main(uint3 tid : SV_DispatchThreadID) {
        return;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "compute {" in generated_code
    assert (
        "layout(local_size_x = 4, local_size_y = 2, local_size_z = 1) in;"
        in generated_code
    )
    assert "void main(uvec3 tid @ gl_GlobalInvocationID)" in generated_code


def test_generic_resource_global_codegen():
    code = """
    Texture2D<float4> albedo;
    SamplerState linearSampler;
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "texture2D albedo;" in generated_code
    assert "sampler linearSampler;" in generated_code


def test_nested_parameter_block_resource_wrapper_codegen():
    code = """
    struct S
    {
        ConstantBuffer<RWStructuredBuffer<int>> cb;
    }

    ParameterBlock<RWStructuredBuffer<int>> rwBuffer;
    ParameterBlock<ConstantBuffer<int>> constBuffer;
    ParameterBlock<ConstantBuffer<RWStructuredBuffer<int>>> nestedBuffer;
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "ConstantBuffer<RWStructuredBuffer<int>> cb;" in generated_code
    assert "ParameterBlock<RWStructuredBuffer<int>> rwBuffer;" in generated_code
    assert "ParameterBlock<ConstantBuffer<int>> constBuffer;" in generated_code
    assert (
        "ParameterBlock<ConstantBuffer<RWStructuredBuffer<int>>> nestedBuffer;"
        in generated_code
    )


def test_nested_parameter_block_generic_parameter_codegen_reparse():
    # Reduced from shader-slang/slang@4511c96d89ae80b211fd286040ce5032d716d98d
    # tests/language-feature/generics/generic-shader-object.slang.
    code = """
    struct Elem
    {
        float x;
    };

    struct Impl<T1, T2>
    {
        RWStructuredBuffer<T1> buffer0;
        RWStructuredBuffer<T2> buffer1;
    };

    [numthreads(1, 1, 1)]
    void computeMain(
        uniform ParameterBlock<Impl<Elem, Elem>> gFoo,
        uniform float v,
        uniform RWStructuredBuffer<float> outputBuffer)
    {
        outputBuffer[0] = v;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "void computeMain(Impl_Elem_Elem gFoo" in generated_code
    assert "RWStructuredBuffer<Elem> buffer1;" in generated_code
    assert "Impl<Elem gFoo" not in generated_code
    cgl_translator.parse(generated_code)


def test_line_texture_resource_global_codegen():
    code = """
    Texture1D<float4> line;
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert ast.global_vars[0].vtype == "Texture1D<float4>"
    assert "texture1D line;" in generated_code
    assert "Texture1D<float4> line;" not in generated_code


def test_volume_texture_resource_global_codegen():
    code = """
    Texture3D<float4> volume;
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert ast.global_vars[0].vtype == "Texture3D<float4>"
    assert "texture3D volume;" in generated_code
    assert "Texture3D<float4> volume;" not in generated_code


def test_array_texture_resource_global_codegen():
    code = """
    Texture2DArray<float4> layers;
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert ast.global_vars[0].vtype == "Texture2DArray<float4>"
    assert "texture2DArray layers;" in generated_code
    assert "Texture2DArray<float4> layers;" not in generated_code


def test_cube_array_texture_resource_global_codegen():
    code = """
    TextureCubeArray<float4> probes;
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert ast.global_vars[0].vtype == "TextureCubeArray<float4>"
    assert "textureCubeArray probes;" in generated_code
    assert "TextureCubeArray<float4> probes;" not in generated_code


def test_multisample_texture_resource_global_codegen():
    code = """
    Texture2DMS<float4> msTex;
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert ast.global_vars[0].vtype == "Texture2DMS<float4>"
    assert "texture2DMS msTex;" in generated_code
    assert "Texture2DMS<float4> msTex;" not in generated_code


def test_bound_generic_resource_global_codegen():
    code = """
    Texture2D<float4> albedo : register(t0);
    SamplerState linearSampler : register(s0);
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert ast.global_vars[0].register == "t0"
    assert ast.global_vars[1].register == "s0"
    assert "texture2D albedo @register(t0);" in generated_code
    assert "sampler linearSampler @register(s0);" in generated_code


def test_resource_binding_metadata_round_trips_to_crossgl_attributes():
    code = """
    layout(set = 2, binding = 7) uniform sampler2D sourceTexture;
    Texture2D<float4> albedo : register(t3);
    SamplerState linearSampler : register(s4);
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "sampler2D sourceTexture @set(2) @binding(7);" in generated_code
    assert "texture2D albedo @register(t3);" in generated_code
    assert "sampler linearSampler @register(s4);" in generated_code


def test_glsl_storage_buffer_block_from_allow_glsl_codegen():
    code = """
    buffer MyBlockName {
        vec4 result;
    } outputBuffer;

    void main() {
        outputBuffer.result = vec4(1.0);
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "struct MyBlockName {" in generated_code
    assert "vec4 result;" in generated_code
    assert "MyBlockName outputBuffer @glsl_buffer_block(std430);" in generated_code
    assert "outputBuffer.result = vec4(1.0);" in generated_code
    cgl_translator.parse(generated_code)


def test_standalone_layout_declarations_from_first_slang_shader_docs_codegen():
    code = """
    layout(row_major) uniform;
    layout(row_major) buffer;
    layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

    void main()
    {
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "layout(row_major)" not in generated_code
    assert "layout(local_size_x" not in generated_code
    assert "void main()" in generated_code
    cgl_translator.parse(generated_code)


def test_vulkan_binding_attribute_global_resource_codegen():
    code = """
    [[vk::binding(0, 1)]]
    Texture2D<float4> albedo : register(t0);

    [[vk::binding(2)]]
    SamplerState linearSampler;
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "texture2D albedo @set(1) @binding(0) @register(t0);" in generated_code
    assert "sampler linearSampler @binding(2);" in generated_code


def test_vulkan_stage_location_attributes_codegen_from_spirv_docs():
    # Source: Slang SPIR-V target docs list vk::location and vk::index
    # as Vulkan layout attributes for global stage variables.
    code = """
    [[vk::location(0)]]
    in float4 vColor;

    [[vk::location(1)]]
    [[vk::index(0)]]
    out float4 fragColor;
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "vec4 vColor @input @location(0);" in generated_code
    assert "vec4 fragColor @output @location(1) @index(0);" in generated_code
    cgl_translator.parse(generated_code)


def test_bound_cbuffer_codegen():
    code = """
    cbuffer Camera : register(b0) {
        float4x4 viewProj;
        float4 tint[2];
        float weights[];
        float4x4 transforms[2][3];
    };
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert ast.cbuffers[0].register == "b0"
    assert "cbuffer Camera @register(b0)" in generated_code
    assert "mat4 viewProj;" in generated_code
    assert "vec4 tint[2];" in generated_code
    assert "float weights[];" in generated_code
    assert "mat4 transforms[2][3];" in generated_code


def test_vulkan_attributes_on_cbuffer_codegen():
    code = """
    [[vk::binding(0, 1)]]
    [[vk::push_constant]]
    cbuffer Camera : register(b0) {
        float4x4 viewProj;
    };
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert (
        "cbuffer Camera @set(1) @binding(0) @push_constant @register(b0) {"
        in generated_code
    )
    assert "mat4 viewProj;" in generated_code


def test_official_shader_parameter_cbuffer_register_space_codegen():
    # Source: Slang shader parameter docs show vk::binding and register markup
    # together on a cbuffer declaration.
    code = """
    [[vk::binding(2, 9)]]
    cbuffer CSMUniforms : register(b0, space9)
    {
        float4 shadowCascadeDistances;
    };
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert (
        "cbuffer CSMUniforms @set(9) @binding(2) @register(b0, space9) {"
        in generated_code
    )
    assert "vec4 shadowCascadeDistances;" in generated_code


def test_global_resource_array_codegen():
    code = """
    StructuredBuffer<float> inputs[2];
    Texture2D<float4> textures[3] : register(t0);
    SamplerState samplers[];
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "StructuredBuffer<float> inputs[2];" in generated_code
    assert "texture2D textures[3] @register(t0);" in generated_code
    assert "sampler samplers[];" in generated_code


def test_namespace_global_resource_array_codegen_from_current_slang_spirv_test():
    # Source: shader-slang/slang tests/spirv/namespace-texture-array.slang
    # at 8c4e02e4021d73091a4f1d4eba842c0dd986997e.
    code = """
    struct ComputePush
    {
        uint image_id;
    };
    [[vk::push_constant]] ComputePush p;

    namespace test_namespace
    {
        [[vk::binding(0, 0)]] RWTexture2D<float4> textureTable[];
    }

    [shader("compute")]
    [numthreads(8, 8, 1)]
    void main(uint3 pixel_i : SV_DispatchThreadID)
    {
        test_namespace.textureTable[p.image_id][pixel_i.xy] = float4(0,1,0,0);
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "ComputePush p @push_constant;" in generated_code
    assert (
        "image2D test_namespace_textureTable[] @set(0) @binding(0) @format(unknown);"
        in generated_code
    )
    assert (
        "imageStore(test_namespace_textureTable[p.image_id], pixel_i.xy, "
        "vec4(0, 1, 0, 0));" in generated_code
    )
    assert "test_namespace.textureTable" not in generated_code
    cgl_translator.parse(generated_code)


def test_dotted_namespace_global_resource_codegen_from_namespace_import_sample():
    # Source: shader-slang/slang tests/language-feature/namespaces/namespace-import/m.slang
    # at 52339028a2aa703271533454c6b9528a534bac31.
    code = """
    namespace ns1.ns2
    {
        [[vk::binding(0, 0)]] RWTexture2D<float4> textureTable[];
    }

    [shader("compute")]
    [numthreads(8, 8, 1)]
    void main(uint3 pixel_i : SV_DispatchThreadID)
    {
        ns1.ns2.textureTable[0][pixel_i.xy] = float4(0,1,0,0);
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert (
        "image2D ns1_ns2_textureTable[] @set(0) @binding(0) @format(unknown);"
        in generated_code
    )
    assert (
        "imageStore(ns1_ns2_textureTable[0], pixel_i.xy, vec4(0, 1, 0, 0));"
        in generated_code
    )
    assert "ns1.ns2.textureTable" not in generated_code
    cgl_translator.parse(generated_code)


def test_local_and_parameter_array_declarator_codegen():
    code = """
    float bump(float values[2], int idx) {
        float local[2];
        float grid[2][3];
        return values[idx];
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "float bump(float values[2], int idx)" in generated_code
    assert "float local_[2];" in generated_code
    assert "float grid[2][3];" in generated_code
    assert "return values[idx];" in generated_code


def test_local_and_parameter_generic_resource_type_codegen():
    code = """
    float4 sample(Sampler2D<float4> tex, Texture2D<float4> image,
                  SamplerState state, float2 uv) {
        Sampler2D<float4> localTex;
        Texture2D<float4> localImage;
        SamplerState localState;
        return tex.Sample(uv);
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert (
        "vec4 sample(sampler2D tex, texture2D image, sampler state, vec2 uv)"
        in generated_code
    )
    assert "sampler2D localTex;" in generated_code
    assert "texture2D localImage;" in generated_code
    assert "sampler localState;" in generated_code
    assert "return texture(tex, uv);" in generated_code
    assert "Sampler2D<float4>" not in generated_code
    assert "Texture2D<float4>" not in generated_code


def test_parameter_attribute_codegen_from_cuda_format_docs_reparses():
    # Source: shader-slang/slang docs/cuda-target.md at
    # 11e97e77155f454c67dc66daf25c75386d13c378 documents
    # [format(...)] on function parameters.
    code = """
    float2 getValue([format("rg16f")] RWTexture2D<float2> t)
    {
        return t[int2(0, 0)];
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "vec2 getValue(image2D t)" in generated_code
    assert "return imageLoad(t, ivec2(0, 0)).xy;" in generated_code
    assert "[format" not in generated_code
    cgl_translator.parse(generated_code)


def test_texture_method_call_codegen():
    code = """
    Texture2D<float4> albedo;
    SamplerState linearSampler;

    float4 main(float2 uv) {
        return albedo.Sample(linearSampler, uv);
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "texture2D albedo;" in generated_code
    assert "sampler linearSampler;" in generated_code
    assert "return texture(albedo, linearSampler, uv);" in generated_code
    assert "return albedo.Sample(linearSampler, uv);" not in generated_code


def test_texture_sample_cmp_method_call_codegen():
    code = """
    Texture2D<float> shadowMap;
    SamplerComparisonState cmpSampler;

    float main(float2 uv, float depth) {
        return shadowMap.SampleCmp(cmpSampler, uv, depth);
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "texture2D shadowMap;" in generated_code
    assert "sampler cmpSampler;" in generated_code
    assert "return textureCompare(shadowMap, cmpSampler, uv, depth);" in generated_code
    assert "shadowMap.SampleCmp" not in generated_code


def test_combined_sampler_method_call_codegen():
    code = """
    Sampler2D<float4> colorMap;

    float4 main(float2 uv) {
        return colorMap.Sample(uv);
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "sampler2D colorMap;" in generated_code
    assert "return texture(colorMap, uv);" in generated_code
    assert "return colorMap.Sample(uv);" not in generated_code


def test_texture_lod_and_grad_method_call_codegen():
    code = """
    Sampler2D<float4> tex;

    float4 main(float2 uv, float2 ddx, float2 ddy) {
        float4 mip = tex.SampleLevel(uv, 2.0);
        float4 grad = tex.SampleGrad(uv, ddx, ddy);
        return mip + grad;
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "sampler2D tex;" in generated_code
    assert "vec4 mip = textureLod(tex, uv, 2.0);" in generated_code
    assert "vec4 grad = textureGrad(tex, uv, ddx, ddy);" in generated_code
    assert "tex.SampleLevel" not in generated_code
    assert "tex.SampleGrad" not in generated_code


def test_texture_offset_method_call_codegen():
    code = """
    Texture2D<float4> albedo;
    SamplerState linearSampler;

    float4 main(float2 uv, int2 offset, float bias, float lod, float2 ddx, float2 ddy) {
        float4 offsetColor = albedo.Sample(linearSampler, uv, offset);
        float4 biasColor = albedo.SampleBias(linearSampler, uv, bias, offset);
        float4 lodColor = albedo.SampleLevel(linearSampler, uv, lod, offset);
        float4 gradColor = albedo.SampleGrad(linearSampler, uv, ddx, ddy, offset);
        return offsetColor + biasColor + lodColor + gradColor;
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "texture2D albedo;" in generated_code
    assert "sampler linearSampler;" in generated_code
    assert (
        "vec4 offsetColor = textureOffset(albedo, linearSampler, uv, offset);"
        in generated_code
    )
    assert (
        "vec4 biasColor = textureOffset(albedo, linearSampler, uv, offset, bias);"
        in generated_code
    )
    assert (
        "vec4 lodColor = textureLodOffset(albedo, linearSampler, uv, lod, offset);"
        in generated_code
    )
    assert (
        "vec4 gradColor = textureGradOffset("
        "albedo, linearSampler, uv, ddx, ddy, offset);" in generated_code
    )
    assert "albedo.Sample(" not in generated_code
    assert "albedo.SampleBias" not in generated_code
    assert "albedo.SampleLevel" not in generated_code
    assert "albedo.SampleGrad" not in generated_code


def test_combined_sampler_offset_method_call_codegen():
    code = """
    Sampler2D<float4> albedo;

    float4 main(float2 uv, int2 offset, float bias, float lod, float2 ddx, float2 ddy) {
        float4 offsetColor = albedo.Sample(uv, offset);
        float4 biasColor = albedo.SampleBias(uv, bias, offset);
        float4 lodColor = albedo.SampleLOD(uv, lod, offset);
        float4 gradColor = albedo.SampleGrad(uv, ddx, ddy, offset);
        return offsetColor + biasColor + lodColor + gradColor;
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "sampler2D albedo;" in generated_code
    assert "vec4 offsetColor = textureOffset(albedo, uv, offset);" in generated_code
    assert "vec4 biasColor = textureOffset(albedo, uv, offset, bias);" in generated_code
    assert (
        "vec4 lodColor = textureLodOffset(albedo, uv, lod, offset);" in generated_code
    )
    assert (
        "vec4 gradColor = textureGradOffset(albedo, uv, ddx, ddy, offset);"
        in generated_code
    )
    assert "albedo.Sample(" not in generated_code
    assert "albedo.SampleBias" not in generated_code
    assert "albedo.SampleLOD" not in generated_code
    assert "albedo.SampleGrad" not in generated_code


def test_texture_load_method_call_codegen():
    code = """
    Texture2D<float4> albedo;

    float4 main(int2 pixel, int mip) {
        return albedo.Load(int3(pixel, mip));
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "texture2D albedo;" in generated_code
    assert "return texelFetch(albedo, pixel, mip);" in generated_code
    assert "albedo.Load" not in generated_code


def test_texture_load_method_call_splits_scalar_int3_coordinates_codegen():
    code = """
    Texture2D<float4> albedo;

    float4 main(int mip) {
        return albedo.Load(int3(4, 8, mip));
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "return texelFetch(albedo, ivec2(4, 8), mip);" in generated_code
    assert "texelFetch(albedo, int3(4, 8, mip))" not in generated_code


def test_texture_load_method_call_splits_scalar_uint3_coordinates_codegen():
    code = """
    Texture2D<float4> albedo;

    float4 main(uint mip) {
        return albedo.Load(uint3(pixel.x, pixel.y, mip));
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "return texelFetch(albedo, uvec2(pixel.x, pixel.y), mip);" in generated_code
    assert "texelFetch(albedo, uint3(pixel.x, pixel.y, mip))" not in generated_code


def test_texture_load_offset_method_call_codegen():
    code = """
    Texture2D<float4> albedo;

    float4 main(int2 pixel, int mip, int2 offset) {
        return albedo.Load(int3(pixel, mip), offset);
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "texture2D albedo;" in generated_code
    assert "return texelFetchOffset(albedo, pixel, mip, offset);" in generated_code
    assert "albedo.Load" not in generated_code


def test_texture2dms_load_sample_index_codegen_from_current_slang_core_module():
    # Source: shader-slang/slang@564ac9f050d6569efd773e2f74e7d067a4e54baa
    # docs/generated/tests/design/cross-cutting/core-module/texture2dms-load.slang
    # https://github.com/shader-slang/slang/blob/564ac9f050d6569efd773e2f74e7d067a4e54baa/docs/generated/tests/design/cross-cutting/core-module/texture2dms-load.slang
    code = """
    Texture2DMS<float4> tex;
    RWStructuredBuffer<float4> outBuf;

    [shader("compute")]
    [numthreads(1, 1, 1)]
    void main(uint3 tid : SV_DispatchThreadID)
    {
        outBuf[tid.x] = tex.Load(int2(int(tid.x), int(tid.y)), 0);
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "texture2DMS tex;" in generated_code
    assert (
        "outBuf[tid.x] = texelFetch(tex, "
        "ivec2(int(tid.x), int(tid.y)), 0);" in generated_code
    )
    assert "texelFetchOffset(tex" not in generated_code
    assert "tex.Load" not in generated_code
    cgl_translator.parse(generated_code)


def test_texture2dms_array_load_sample_index_preserves_array_coord_codegen():
    # Source: shader-slang/slang@564ac9f050d6569efd773e2f74e7d067a4e54baa
    # docs/generated/tests/design/target-pipelines/spirv/texture2dmsarray-image-type.slang
    # https://github.com/shader-slang/slang/blob/564ac9f050d6569efd773e2f74e7d067a4e54baa/docs/generated/tests/design/target-pipelines/spirv/texture2dmsarray-image-type.slang
    code = """
    Texture2DMSArray<float4> tex;
    RWStructuredBuffer<float4> outBuf;

    [shader("compute")]
    [numthreads(1, 1, 1)]
    void main(uint3 tid : SV_DispatchThreadID)
    {
        outBuf[tid.x] = tex.Load(int3(0, 0, 0), 0);
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "texture2DMSArray tex;" in generated_code
    assert "outBuf[tid.x] = texelFetch(tex, ivec3(0, 0, 0), 0);" in generated_code
    assert "texelFetchOffset(tex" not in generated_code
    assert "texelFetch(tex, ivec2(0, 0), 0, 0)" not in generated_code
    assert "tex.Load" not in generated_code
    cgl_translator.parse(generated_code)


def test_array_and_3d_texture_load_split_packed_location_mip_codegen():
    code = """
    Texture1DArray<float4> strip;
    Texture2DArray<float4> atlas;
    Texture3D<float4> volume;

    float4 main(int3 stripLocation, int4 atlasLocation, int4 volumeLocation,
                int2 pixel, int layer, int mip) {
        return strip.Load(stripLocation)
            + atlas.Load(atlasLocation)
            + atlas.Load(int4(pixel, layer, mip))
            + volume.Load(volumeLocation)
            + volume.Load(int4(int3(pixel.x, pixel.y, layer), mip));
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "texture1DArray strip;" in generated_code
    assert "texture2DArray atlas;" in generated_code
    assert "texture3D volume;" in generated_code
    assert "texelFetch(strip, stripLocation.xy, stripLocation.z)" in generated_code
    assert "texelFetch(atlas, atlasLocation.xyz, atlasLocation.w)" in generated_code
    assert "texelFetch(atlas, ivec3(pixel, layer), mip)" in generated_code
    assert "texelFetch(volume, volumeLocation.xyz, volumeLocation.w)" in generated_code
    assert "texelFetch(volume, ivec3(pixel.x, pixel.y, layer), mip)" in generated_code
    assert "strip.Load" not in generated_code
    assert "atlas.Load" not in generated_code
    assert "volume.Load" not in generated_code
    cgl_translator.parse(generated_code)


def test_structured_buffer_load_method_codegen_from_core_module_docs():
    # Source: shader-slang/slang stdlib docs for StructuredBuffer<T,L>.Load
    # and RWStructuredBuffer<T,L>.Load define the single-index Load overload.
    code = """
    StructuredBuffer<float> values;
    RWStructuredBuffer<float> output;

    [shader("compute")]
    [numthreads(1, 1, 1)]
    void main(uint3 tid : SV_DispatchThreadID) {
        uint i = tid.x;
        float a = values.Load(i);
        float b = output.Load(i);
        output[i] = a + b;
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "StructuredBuffer<float> values;" in generated_code
    assert "RWStructuredBuffer<float> output;" in generated_code
    assert "float a = values[i];" in generated_code
    assert "float b = output[i];" in generated_code
    assert "output[i] = a + b;" in generated_code
    assert ".Load(" not in generated_code
    cgl_translator.parse(generated_code)


def test_byte_address_buffer_load_store_methods_codegen_from_upstream_compute_test():
    # Source: shader-slang/slang@fbf41e87a3493bfe4417b3b3a92c814dde391960
    # tests/compute/byte-address-buffer.slang
    code = """
    ByteAddressBuffer inputBuffer;
    RWByteAddressBuffer outputBuffer;

    void test(uint val)
    {
        uint tmp = inputBuffer.Load<uint>(uint(val * 4));
        uint2 pair = inputBuffer.Load2(uint(tmp * 4));
        uint3 triple = inputBuffer.Load3(0);
        uint4 quad = inputBuffer.Load4(16);

        outputBuffer.Store(val * 4, tmp);
        outputBuffer.Store2(8, pair);
        outputBuffer.Store3(12, triple);
        outputBuffer.Store4(16, quad);
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "ByteAddressBuffer inputBuffer;" in generated_code
    assert "RWByteAddressBuffer outputBuffer;" in generated_code
    assert "uint tmp = buffer_load(inputBuffer, uint(val * 4));" in generated_code
    assert "uvec2 pair = buffer_load2(inputBuffer, uint(tmp * 4));" in generated_code
    assert "uvec3 triple = buffer_load3(inputBuffer, 0);" in generated_code
    assert "uvec4 quad = buffer_load4(inputBuffer, 16);" in generated_code
    assert "buffer_store(outputBuffer, val * 4, tmp);" in generated_code
    assert "buffer_store2(outputBuffer, 8, pair);" in generated_code
    assert "buffer_store3(outputBuffer, 12, triple);" in generated_code
    assert "buffer_store4(outputBuffer, 16, quad);" in generated_code
    assert ".Load" not in generated_code
    assert ".Store" not in generated_code
    cgl_translator.parse(generated_code)


def test_buffer_getdimensions_statement_codegen_from_core_module_docs():
    code = """
    StructuredBuffer<float4> lookupTable;
    RWStructuredBuffer<uint> output;
    ByteAddressBuffer rawInput;
    RWByteAddressBuffer rawOutput;

    [shader("compute")]
    [numthreads(1, 1, 1)]
    void main(uint3 tid : SV_DispatchThreadID) {
        uint count;
        uint stride;
        uint byteCount;
        lookupTable.GetDimensions(count, stride);
        output.GetDimensions(count, stride);
        rawInput.GetDimensions(byteCount);
        rawOutput.GetDimensions(byteCount);
        output[tid.x] = count + stride + byteCount;
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "StructuredBuffer<float4> lookupTable;" in generated_code
    assert "RWStructuredBuffer<uint> output;" in generated_code
    assert "ByteAddressBuffer rawInput;" in generated_code
    assert "RWByteAddressBuffer rawOutput;" in generated_code
    assert "buffer_dimensions(lookupTable, count, stride);" in generated_code
    assert "buffer_dimensions(output, count, stride);" in generated_code
    assert "buffer_dimensions(rawInput, byteCount);" in generated_code
    assert "buffer_dimensions(rawOutput, byteCount);" in generated_code
    assert ".GetDimensions(" not in generated_code
    cgl_translator.parse(generated_code)


def test_texture_compare_offset_method_call_codegen():
    code = """
    Texture2D<float> shadowMap;
    SamplerComparisonState cmpSampler;

    float main(float2 uv, float depth, int2 offset, float lod, float2 ddx, float2 ddy) {
        float offsetDepth = shadowMap.SampleCmp(cmpSampler, uv, depth, offset);
        float lodDepth = shadowMap.SampleCmpLevel(cmpSampler, uv, depth, lod, offset);
        float levelZeroDepth = shadowMap.SampleCmpLevelZero(cmpSampler, uv, depth, offset);
        float gradDepth = shadowMap.SampleCmpGrad(cmpSampler, uv, depth, ddx, ddy, offset);
        return offsetDepth + lodDepth + levelZeroDepth + gradDepth;
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "texture2D shadowMap;" in generated_code
    assert "sampler cmpSampler;" in generated_code
    assert (
        "float offsetDepth = textureCompareOffset("
        "shadowMap, cmpSampler, uv, depth, offset);" in generated_code
    )
    assert (
        "float lodDepth = textureCompareLodOffset("
        "shadowMap, cmpSampler, uv, depth, lod, offset);" in generated_code
    )
    assert (
        "float levelZeroDepth = textureCompareLodOffset("
        "shadowMap, cmpSampler, uv, depth, 0.0, offset);" in generated_code
    )
    assert (
        "float gradDepth = textureCompareGradOffset("
        "shadowMap, cmpSampler, uv, depth, ddx, ddy, offset);" in generated_code
    )
    assert "shadowMap.SampleCmp" not in generated_code


def test_gradient_texture_lod_clamp_overloads_keep_the_clamp():
    # Source: https://shader-slang.org/stdlib-reference/types/0texture-01/samplegrad-06
    code = """
    Texture2D<float4> colorMap;
    TextureCube<float4> skyMap;
    SamplerState linearSampler;

    float4 main(float2 uv, float3 direction, float2 dx, float2 dy,
                float3 cubeDx, float3 cubeDy, int2 offset, float lodClamp) {
        float4 color = colorMap.SampleGrad(
            linearSampler, uv, dx, dy, offset, lodClamp);
        float4 sky = skyMap.SampleGrad(
            linearSampler, direction, cubeDx, cubeDy, lodClamp);
        return color + sky;
    }
    """
    generated_code = generate_code(parse_code(tokenize_code(code)))

    assert (
        "textureGradOffsetClamp(colorMap, linearSampler, uv, dx, dy, offset, lodClamp)"
        in generated_code
    )
    assert (
        "textureGradClamp(skyMap, linearSampler, direction, cubeDx, cubeDy, lodClamp)"
        in generated_code
    )
    assert "unsupported" not in generated_code
    cgl_translator.parse(generated_code)


@pytest.mark.parametrize(
    "call, dropped",
    [
        (
            "skyMap.SampleGrad(linearSampler, direction, cubeDx, cubeDy, lodClamp, status)",
            "SampleGrad: CrossGL has no operand for status output",
        ),
        (
            "float4(shadowMap.SampleCmpGrad(cmpSampler, uv, depth, dx, dy, offset, 0.5, status))",
            "SampleCmpGrad: CrossGL has no operand for status output",
        ),
    ],
)
def test_gradient_texture_status_overloads_are_refused(call, dropped):
    # Sources:
    # https://shader-slang.org/stdlib-reference/types/0texture-01/samplegrad-06
    # https://shader-slang.org/stdlib-reference/types/0texture-01/samplecmpgrad-069
    # Dropping the status output left the variable it writes unassigned.
    code = f"""
    Texture2D<float4> colorMap;
    TextureCube<float4> skyMap;
    Texture2D<float> shadowMap;
    SamplerState linearSampler;
    SamplerComparisonState cmpSampler;

    float4 main(float2 uv, float3 direction, float depth, float2 dx, float2 dy,
                float3 cubeDx, float3 cubeDy, int2 offset, float lodClamp) {{
        uint status;
        return {call};
    }}
    """
    with pytest.raises(SlangImportRefused, match=re.escape(dropped)):
        generate_code(parse_code(tokenize_code(code)))


@pytest.mark.parametrize(
    "call, dropped",
    [
        ("shadowMap.SampleCmpBias(cmpSampler, uv, depth, bias)", "LOD bias"),
        (
            "shadowArray.SampleCmpBias(cmpSampler, uvLayer, depth, bias, offset, 0.0, status)",
            "LOD bias, LOD clamp, status output",
        ),
        (
            "cubeShadow.SampleCmpBias(cmpSampler, direction, depth, bias, 0.0, status)",
            "LOD bias, LOD clamp, status output",
        ),
    ],
)
def test_texture_compare_bias_method_calls_are_refused(call, dropped):
    # CrossGL's textureCompare operations take no LOD bias, so a biased comparison would sample another level.
    code = f"""
    Texture2D<float> shadowMap;
    Texture2DArray<float> shadowArray;
    TextureCube<float> cubeShadow;
    SamplerComparisonState cmpSampler;

    float4 main(float2 uv, float3 uvLayer, float3 direction, float depth,
                float bias, int2 offset) {{
        uint status;
        return float4({call});
    }}
    """
    with pytest.raises(
        SlangImportRefused,
        match=re.escape(f"SampleCmpBias: CrossGL has no operand for {dropped}"),
    ):
        generate_code(parse_code(tokenize_code(code)))


def test_texture_gather_cmp_method_call_codegen_from_core_module_docs():
    # Source: Slang stdlib reference for _Texture.GatherCmp documents explicit
    # SamplerComparisonState and combined texture-sampler overloads with compare
    # value and optional single offset.
    code = """
    Texture2D<float> shadowMap;
    SamplerComparisonState cmpSampler;
    Sampler2DShadow combinedShadow;

    float4 main(float2 uv, float depth, int2 offset) {
        float4 explicitGather = shadowMap.GatherCmp(cmpSampler, uv, depth);
        float4 explicitOffsetGather = shadowMap.GatherCmp(cmpSampler, uv, depth, offset);
        float4 combinedGather = combinedShadow.GatherCmp(uv, depth);
        float4 combinedOffsetGather = combinedShadow.GatherCmp(uv, depth, offset);
        return explicitGather + explicitOffsetGather + combinedGather + combinedOffsetGather;
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "texture2D shadowMap;" in generated_code
    assert "sampler cmpSampler;" in generated_code
    assert "sampler2DShadow combinedShadow;" in generated_code
    assert (
        "vec4 explicitGather = textureGatherCompare("
        "shadowMap, cmpSampler, uv, depth);" in generated_code
    )
    assert (
        "vec4 explicitOffsetGather = textureGatherCompareOffset("
        "shadowMap, cmpSampler, uv, depth, offset);" in generated_code
    )
    assert (
        "vec4 combinedGather = textureGatherCompare("
        "combinedShadow, uv, depth);" in generated_code
    )
    assert (
        "vec4 combinedOffsetGather = textureGatherCompareOffset("
        "combinedShadow, uv, depth, offset);" in generated_code
    )
    assert "GatherCmp" not in generated_code
    cgl_translator.parse(generated_code)


def test_texture_gather_cmp_four_offsets_codegen_from_upstream_texturegather_test():
    # Source: shader-slang/slang@5230a81f2fe68afe5cb8d04a1b09d56476f6b960
    # tests/cross-compile/glsl-texturegather.slang uses GatherCmp and
    # GatherCmpRed with four integer offsets.
    code = """
    Texture2D t;
    SamplerComparisonState sc;
    Sampler2DShadow combinedShadow;

    float4 main(
        float2 loc,
        float cmp,
        int2 off0,
        int2 off1,
        int2 off2,
        int2 off3
    ) {
        float4 explicitOffsets = t.GatherCmp(
            sc, loc, cmp, off0, off1, off2, off3);
        float4 redOffsets = t.GatherCmpRed(
            sc, loc, cmp, off0, off1, off2, off3);
        float4 combinedOffsets = combinedShadow.GatherCmp(
            loc, cmp, off0, off1, off2, off3);
        return explicitOffsets + redOffsets + combinedOffsets;
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "texture2D t;" in generated_code
    assert "sampler sc;" in generated_code
    assert "sampler2DShadow combinedShadow;" in generated_code
    # Slang takes component i of the gather at offset i. CrossGL's textureGatherCompareOffsets, like GLSL's, takes
    # the last texel at every offset, so the call is written as four gathers.
    for name, operands in (
        ("explicitOffsets", "t, sc, loc, cmp"),
        ("redOffsets", "t, sc, loc, cmp"),
        ("combinedOffsets", "combinedShadow, loc, cmp"),
    ):
        texels = ", ".join(
            f"textureGatherCompareOffset({operands}, off{index}).{component}"
            for index, component in enumerate("xyzw")
        )
        assert f"vec4 {name} = vec4({texels});" in generated_code
    assert ".GatherCmp" not in generated_code
    cgl_translator.parse(generated_code)


def test_texture_lod_query_method_codegen_from_current_slang_intrinsic_test():
    # Source: shader-slang/slang@564ac9f050d6569efd773e2f74e7d067a4e54baa
    # tests/hlsl-intrinsic/texture/texture-calculate-level-of-detail.slang
    # https://github.com/shader-slang/slang/blob/564ac9f050d6569efd773e2f74e7d067a4e54baa/tests/hlsl-intrinsic/texture/texture-calculate-level-of-detail.slang
    code = """
    Texture2D t;
    SamplerState s;
    SamplerComparisonState sc;

    float fragmentMain()
    {
        float result = 0.0;
        result += t.CalculateLevelOfDetail(s, float2(0, 0));
        result += t.CalculateLevelOfDetailUnclamped(sc, float2(0, 0));
        return result;
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "texture2D t;" in generated_code
    assert "sampler s;" in generated_code
    assert "sampler sc;" in generated_code
    assert "result += textureQueryLod(t, s, vec2(0, 0)).x;" in generated_code
    assert "result += textureQueryLod(t, sc, vec2(0, 0)).y;" in generated_code
    assert "CalculateLevelOfDetail" not in generated_code
    cgl_translator.parse(generated_code)


def test_resource_array_sample_method_call_codegen():
    code = """
    Sampler2D<float4> textures[3];

    float4 main(float2 uv) {
        return textures[2].Sample(uv);
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "sampler2D textures[3];" in generated_code
    assert "return texture(textures[2], uv);" in generated_code
    assert "textures[2].Sample" not in generated_code


def test_non_resource_sample_method_call_remains_method_call():
    code = """
    Filter filter;

    float4 main(float2 uv) {
        return filter.Sample(uv);
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "Filter filter;" in generated_code
    assert "return filter.Sample(uv);" in generated_code
    assert "return texture(filter, uv);" not in generated_code


def test_translate_api_slang_sampler_method_to_crossgl(tmp_path):
    code = """
    Sampler2D<float4> colorMap;

    float4 main(float2 uv) {
        return colorMap.Sample(uv);
    }
    """
    source_path = tmp_path / "sampler.slang"
    source_path.write_text(code, encoding="utf-8")

    generated_code = translate(str(source_path), backend="cgl", format_output=False)

    assert "sampler2D colorMap;" in generated_code
    assert "return texture(colorMap, uv);" in generated_code
    assert "colorMap.Sample(uv)" not in generated_code


def test_standalone_postfix_call_codegen():
    code = """
    void main() {
        getCallback()(1.0);
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "getCallback()(1.0);" in generated_code


def test_scalar_and_matrix_top_level_declarations_codegen():
    code = """
    uint addOne(uint x) { return x + 1; }
    bool enabled(bool x) { return x; }
    float4x4 ViewProj;
    int frameIndex;
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "uint addOne(uint x)" in generated_code
    assert "return x + 1;" in generated_code
    assert "bool enabled(bool x)" in generated_code
    assert "return x;" in generated_code
    assert "mat4 ViewProj;" in generated_code
    assert "int frameIndex;" in generated_code


def test_initialized_top_level_global_codegen():
    code = """
    static const float threshold = 0.5;
    float4 tint = float4(1.0, 0.5, 0.0, 1.0);
    float gain : register(c0) = 1f;
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "static const float threshold = 0.5;" in generated_code
    assert "vec4 tint = vec4(1.0, 0.5, 0.0, 1.0);" in generated_code
    assert "float gain = 1.0;" in generated_code
    assert "gain = 1f" not in generated_code


def test_const_static_globals_codegen_canonicalizes_for_crossgl_reparse():
    # Source pattern: shader-slang/slang tests/spirv/mesh-primitive.slang.
    code = """
    const static uint MAX_VERTS = 6;
    const static float2 positions[MAX_VERTS] = {
        float2(0.0, -0.5),
        float2(0.5, 0.0),
    };
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "static const uint MAX_VERTS = 6;" in generated_code
    assert "static const vec2 positions[MAX_VERTS]" in generated_code
    assert "const static" not in generated_code
    cgl_translator.parse(generated_code)


@pytest.mark.parametrize(
    "declaration",
    [
        # shader-slang/slang link-time constant tests.
        "extern static const bool turnOnFeature;",
        "extern static const float constValue;",
        # shader-slang/slang@29e69b0bf626f87500be73a7fb3764db25658c66
        # tests/bugs/static-const-without-default-value.slang
        "extern static const int externVar;",
    ],
)
def test_extern_static_const_link_time_constants_are_refused(declaration):
    # Another module supplies the value when the program is linked. Before, CrossGL dropped
    # the ``extern`` and kept an ordinary constant with a zero value.
    ast = parse_code(tokenize_code(declaration))

    with pytest.raises(SlangImportRefused, match="link-time constant"):
        generate_code(ast)


def test_a_link_time_constant_with_a_value_keeps_it():
    # slangc uses the declared value when no other module supplies one.
    ast = parse_code(tokenize_code("extern static const uint numthread = 4;"))

    assert "numthread = 4" in generate_code(ast)


def test_initializer_list_declaration_codegen():
    code = """
    float weights[2] = {1.0, 2.0};

    void main() {
        float local[2] = {.5f, 1f,};
        float4 colors[1] = {float4(1.0, 0.5, 0.0, 1.0)};
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "float weights[2] = {1.0, 2.0};" in generated_code
    assert "float local_[2] = {0.5, 1.0};" in generated_code
    assert "vec4 colors[1] = {vec4(1.0, 0.5, 0.0, 1.0)};" in generated_code
    assert "{.5f, 1f" not in generated_code


def test_bracket_array_literal_codegen_from_slang_generic_lambda_issue_reparse():
    # Source: shader-slang/slang#10866.
    code = """
    void upsample()
    {
        let positions = [int2(0,0), int2(1, 0), int2(-1, 0),];
        var first = positions[0];
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "let positions = {ivec2(0, 0), ivec2(1, 0), ivec2(-1, 0)};" in generated_code
    assert "var first = positions[0];" in generated_code
    cgl_translator.parse(generated_code)


def test_typed_brace_constructor_codegen():
    code = """
    float4 tint = float4{1.0, .5f, 0.0, 1.0};

    void main() {
        float4 local = float4{0.0, 1.0, 0.0, 1.0};
        float4 colors[1] = {float4{1.0, 0.0, 0.0, 1.0}};
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "vec4 tint = vec4(1.0, 0.5, 0.0, 1.0);" in generated_code
    assert "vec4 local_ = vec4(0.0, 1.0, 0.0, 1.0);" in generated_code
    assert "vec4 colors[1] = {vec4(1.0, 0.0, 0.0, 1.0)};" in generated_code
    assert "float4{" not in generated_code


def test_local_matrix_declaration_codegen():
    code = """
    void main() {
        float4x4 transform;
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "mat4 transform;" in generated_code


def test_local_matrix_constructor_declaration_codegen():
    code = """
    void main() {
        float4x4 model = float4x4(1.0);
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    # Slang's one-scalar matrix constructor fills every element, as HLSL's does.
    assert (
        "mat4 model = mat4(vec4(1.0), vec4(1.0), vec4(1.0), vec4(1.0));"
        in generated_code
    )


def test_generic_vector_and_matrix_type_codegen_from_language_reference():
    # Source: Slang Language Reference, Vector and Matrix Types.
    code = """
    struct GenericTypes {
        vector<float, 3> normal;
        matrix<float, 4, 4> transform;
    };

    void main() {
        matrix<float, 4, 4> model = matrix<float, 4, 4>(1.0);
        vector<int, 4> indices = vector<int, 4>(1, 2, 3, 4);
        vector<uint, 2> packed = vector<uint, 2>(0, 1);
        vector<bool, 3> mask = vector<bool, 3>(true, false, true);
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "vec3 normal;" in generated_code
    assert "mat4 transform;" in generated_code
    # Slang's one-scalar matrix constructor fills every element, as HLSL's does.
    assert (
        "mat4 model = mat4(vec4(1.0), vec4(1.0), vec4(1.0), vec4(1.0));"
        in generated_code
    )
    assert "ivec4 indices = ivec4(1, 2, 3, 4);" in generated_code
    assert "uvec2 packed = uvec2(0, 1);" in generated_code
    assert "bvec3 mask = bvec3(true, false, true);" in generated_code
    assert "vector<" not in generated_code
    assert "matrix<" not in generated_code
    cgl_translator.parse(generated_code)


def test_typedef_and_typealias_element_in_generic_vector_and_matrix():
    code = """
    typedef float real;
    typealias real2 = real;
    RWStructuredBuffer<float> outp : register(u0);

    [numthreads(1, 1, 1)]
    void main(uint3 id : SV_DispatchThreadID) {
        vector<real, 2> d = vector<real, 2>(outp[1], 2.0);
        vector<real2, 3> v3 = vector<real2, 3>(outp[1], 2.0, 3.0);
        matrix<real, 2, 2> m = matrix<real, 2, 2>(outp[1], 0.0, 0.0, 1.0);
        real r = outp[2];
        outp[0] = d.x + d.y + v3.z + r + m[0][0];
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "typedef float real;" in generated_code
    assert "typedef real real2;" in generated_code
    assert "vec2 d = vec2(outp[1], 2.0);" in generated_code
    assert "vec3 v3 = vec3(outp[1], 2.0, 3.0);" in generated_code
    assert "mat2 m = mat2(outp[1], 0.0, 0.0, 1.0);" in generated_code
    assert "vector<" not in generated_code
    assert "matrix<" not in generated_code
    cgl_translator.parse(generated_code)


def test_unresolvable_generic_vector_and_matrix_element_refused():
    vector_code = """
    void main() {
        vector<UnknownScalar, 2> v = vector<UnknownScalar, 2>(1.0, 2.0);
    }
    """
    with pytest.raises(
        SlangImportRefused,
        match=r"vector<UnknownScalar, 2> has no CrossGL vector type",
    ):
        generate_code(parse_code(tokenize_code(vector_code)))

    matrix_code = """
    void main() {
        matrix<UnknownScalar, 2, 2> m = matrix<UnknownScalar, 2, 2>(1.0, 0.0, 0.0, 1.0);
    }
    """
    with pytest.raises(
        SlangImportRefused,
        match=r"matrix<UnknownScalar, 2, 2> has no CrossGL matrix type",
    ):
        generate_code(parse_code(tokenize_code(matrix_code)))


def test_generic_vector_type_and_dimension_parameters_not_refused():
    code = """
    vector<T, N> copyVec<T, let N : int>(vector<T, N> v) {
        vector<T, N> out = v;
        return out;
    }

    __generic<T>
    vector<T, 2> pairOf(T x, T y) {
        vector<T, 2> v;
        v.x = x;
        v.y = y;
        return v;
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "vector<T, N>" in generated_code
    assert "vec2<T> pairOf" in generated_code


def test_else_codegen():
    code = """
    [shader("vertex")]
    VertexStageOutput vertexMain(AssembledVertex assembledVertex){
        VertexStageOutput output;
        output.out_position = assembledVertex.position;
        if (assembledVertex.color.r > 0.5) {
            output.out_position = assembledVertex.color;
        }
        else {
            output.out_position = float3(0.0, 0.0, 0.0);
        }
        return output;
    }
    """
    try:
        tokens = tokenize_code(code)
        ast = parse_code(tokens)
        generated_code = generate_code(ast)
        print(generated_code)
    except SyntaxError:
        pytest.fail("Else statement parsing or code generation not implemented.")


def test_function_call_codegen():
    code = """
    float4 saturate(float4 color) {
        return color;
    }

    [shader("vertex")]
    VertexStageOutput vertexMain(AssembledVertex assembledVertex){
        VertexStageOutput output;
        output.out_position = assembledVertex.position;
        output.out_position = saturate(assembledVertex.color);
        return output;
    }
    """
    try:
        tokens = tokenize_code(code)
        ast = parse_code(tokens)
        generated_code = generate_code(ast)
        print(generated_code)
        assert "vec4 saturate(vec4 color)" in generated_code
        assert (
            "output.out_position = saturate(assembledVertex.color);" in generated_code
        )
        assert "clamp(assembledVertex.color" not in generated_code
    except SyntaxError:
        pytest.fail("Function call parsing or code generation not implemented.")


def test_slang_frac_builtin_lowers_to_crossgl_fract():
    code = """
    void main() {
        float wrapped = frac(1.25);
        float2 wrappedVec = frac(float2(1.25, 2.5));
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "float wrapped = fract(1.25);" in generated_code
    assert "vec2 wrappedVec = fract(vec2(1.25, 2.5));" in generated_code
    assert "frac(" not in generated_code


def test_hlsl_namespace_builtin_calls_lower_to_crossgl_intrinsics():
    code = """
    float4 main(float4 color, float4x4 matrix, float4 vector, float value) {
        float4 clamped = hlsl::saturate(color);
        float4 transformed = hlsl::mul(matrix, vector);
        float wrapped = hlsl::frac(value);
        float wave = hlsl::sin(value);
        return clamped + transformed + float4(wrapped + wave);
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "vec4 clamped = clamp(color, 0.0, 1.0);" in generated_code
    assert "vec4 transformed = (matrix * vector);" in generated_code
    assert "float wrapped = fract(value);" in generated_code
    assert "float wave = sin(value);" in generated_code
    assert "hlsl::" not in generated_code
    cgl_translator.parse(generated_code)


def test_slang_bitcast_intrinsics_from_stdlib_reference_lower_to_crossgl():
    # Source: Slang stdlib conversion references for asfloat/asint/asuint.
    # URLs:
    # https://shader-slang.org/stdlib-reference/global-decls/asfloat
    # https://shader-slang.org/stdlib-reference/global-decls/asint
    # https://shader-slang.org/stdlib-reference/global-decls/asuint
    code = """
    float4 main(uint4 packed, int4 signedPacked, float4 value) {
        float4 unpacked = asfloat(packed);
        float4 signedUnpacked = hlsl::asfloat(signedPacked);
        int4 signedBits = asint(value);
        uint4 unsignedBits = hlsl::asuint(value);
        uint scalarBits = asuint(value.x);
        return unpacked + signedUnpacked + uintBitsToFloat(unsignedBits)
            + intBitsToFloat(signedBits) + uintBitsToFloat(scalarBits);
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "vec4 unpacked = uintBitsToFloat(packed);" in generated_code
    assert "vec4 signedUnpacked = intBitsToFloat(signedPacked);" in generated_code
    assert "ivec4 signedBits = floatBitsToInt(value);" in generated_code
    assert "uvec4 unsignedBits = floatBitsToUint(value);" in generated_code
    assert "uint scalarBits = floatBitsToUint(value.x);" in generated_code
    assert "asfloat" not in generated_code
    assert "asint" not in generated_code
    assert "asuint" not in generated_code
    assert "hlsl::" not in generated_code
    cgl_translator.parse(generated_code)


def test_user_defined_slang_bitcast_function_names_are_not_lowered():
    code = """
    uint asuint(float value) {
        return 7;
    }

    uint main(float value) {
        return asuint(value);
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "uint asuint(float value)" in generated_code
    assert "return asuint(value);" in generated_code
    assert "floatBitsToUint(value)" not in generated_code
    cgl_translator.parse(generated_code)


def test_slang_double_asuint_call_is_not_lowered_to_float_bitcast():
    code = """
    uint main(double value) {
        return asuint(value);
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "return asuint(value);" in generated_code
    assert "floatBitsToUint(value)" not in generated_code
    cgl_translator.parse(generated_code)


def test_slang_fmod_builtin_lowers_to_crossgl_fmod():
    code = """
    void main() {
        float wrapped = fmod(5.0, 2.0);
        float2 wrappedVec = fmod(float2(5.0, 7.0), float2(2.0, 3.0));
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    # fmod truncates (sign of x); CrossGL mod is GLSL's floored remainder.
    assert "float wrapped = fmod(5.0, 2.0);" in generated_code
    assert "vec2 wrappedVec = fmod(vec2(5.0, 7.0), vec2(2.0, 3.0));" in generated_code
    assert " mod(" not in generated_code


def test_slang_lerp_builtin_lowers_to_crossgl_mix():
    code = """
    void main() {
        float blended = lerp(0.0, 1.0, 0.25);
        float2 blendedVec = lerp(float2(0.0, 1.0), float2(1.0, 0.0), 0.5);
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "float blended = mix(0.0, 1.0, 0.25);" in generated_code
    assert (
        "vec2 blendedVec = mix(vec2(0.0, 1.0), vec2(1.0, 0.0), 0.5);" in generated_code
    )
    assert "lerp(" not in generated_code


def test_user_defined_lerp_function_is_not_lowered_to_mix():
    code = """
    float lerp(float a, float b, float t) {
        return a + ((b - a) * t);
    }

    float main() {
        return lerp(0.0, 1.0, 0.25);
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "float lerp(float a, float b, float t)" in generated_code
    assert "return lerp(0.0, 1.0, 0.25);" in generated_code
    assert "return mix(0.0, 1.0, 0.25);" not in generated_code


def test_user_defined_mul_function_is_not_lowered_to_binary_operator():
    code = """
    float mul(float a, float b) {
        return a + b;
    }

    float main() {
        return mul(1.0, 2.0);
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "float mul(float a, float b)" in generated_code
    assert "return mul(1.0, 2.0);" in generated_code
    assert "return (1.0 * 2.0);" not in generated_code


def test_slang_mad_builtin_from_core_module_reference_lowers_to_arithmetic():
    # Source: Slang core module reference for mad.
    # URL: https://docs.shader-slang.org/en/latest/external/core-module-reference/global-decls/mad.html
    code = """
    void main() {
        float value = mad(x + 1.0, scale, bias);
        float3 color = mad(float3(0.5, 0.6, 0.7), tint, offset);
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "float value = (((x + 1.0) * scale) + bias);" in generated_code
    assert "vec3 color = ((vec3(0.5, 0.6, 0.7) * tint) + offset);" in generated_code
    assert "mad(" not in generated_code
    cgl_translator.parse(generated_code)


def test_user_defined_mad_function_is_not_lowered_to_arithmetic():
    code = """
    float mad(float a, float b, float c) {
        return a + b + c;
    }

    float main() {
        return mad(1.0, 2.0, 3.0);
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "float mad(float a, float b, float c)" in generated_code
    assert "return mad(1.0, 2.0, 3.0);" in generated_code
    assert "return ((1.0 * 2.0) + 3.0);" not in generated_code
    cgl_translator.parse(generated_code)


def test_slang_rsqrt_builtin_lowers_to_crossgl_inversesqrt():
    code = """
    void main() {
        float inv = rsqrt(x);
        float2 invVec = rsqrt(float2(4.0, 9.0));
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "float inv = inversesqrt(x);" in generated_code
    assert "vec2 invVec = inversesqrt(vec2(4.0, 9.0));" in generated_code
    assert "rsqrt(" not in generated_code


def test_slang_rcp_builtin_from_stdlib_reference_lowers_to_reciprocal_expression():
    # Source: shader-slang stdlib rcp reference.
    # URL: https://shader-slang.org/stdlib-reference/global-decls/rcp
    code = """
    void main() {
        float inv = rcp(x + 1.0);
        float2 invVec = rcp(float2(4.0, 8.0));
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "float inv = (1.0 / (x + 1.0));" in generated_code
    assert "vec2 invVec = (1.0 / vec2(4.0, 8.0));" in generated_code
    assert "rcp(" not in generated_code
    cgl_translator.parse(generated_code)


def test_slang_saturate_builtin_lowers_to_crossgl_clamp():
    code = """
    void main() {
        float saturated = saturate(1.25);
        float2 saturatedVec = saturate(float2(-1.0, 2.0));
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "float saturated = clamp(1.25, 0.0, 1.0);" in generated_code
    assert "vec2 saturatedVec = clamp(vec2(-1.0, 2.0), 0.0, 1.0);" in generated_code
    assert "saturate(" not in generated_code


def test_slang_atan2_builtin_from_stdlib_reference_lowers_to_crossgl_atan():
    # Source: Slang core module reference for atan2.
    # URL: https://docs.shader-slang.org/en/latest/external/core-module-reference/global-decls/atan2.html
    code = """
    void main() {
        float angle = atan2(y, x);
        float2 angleVec = atan2(float2(1.0, 2.0), float2(3.0, 4.0));
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "float angle = atan(y, x);" in generated_code
    assert "vec2 angleVec = atan(vec2(1.0, 2.0), vec2(3.0, 4.0));" in generated_code
    assert "atan2(" not in generated_code
    cgl_translator.parse(generated_code)


def test_slang_hlsl_barrier_intrinsics_map_like_the_hlsl_importer():
    # Slang accepts the HLSL barrier intrinsics; they must lower to the same
    # CrossGL barriers the HLSL importer emits instead of passing through.
    code = """
    RWStructuredBuffer<float> outp;
    [shader("compute")]
    [numthreads(4, 1, 1)]
    void main(uint3 id : SV_DispatchThreadID) {
        GroupMemoryBarrierWithGroupSync();
        GroupMemoryBarrier();
        DeviceMemoryBarrier();
        AllMemoryBarrier();
        DeviceMemoryBarrierWithGroupSync();
        AllMemoryBarrierWithGroupSync();
        if (id.x == 0u) {
            hlsl::DeviceMemoryBarrierWithGroupSync();
        }
        outp[id.x] = 1.0;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)
    lines = [line.strip() for line in generated_code.splitlines()]
    barrier_lines = [line for line in lines if "arrier" in line]

    assert barrier_lines == [
        "workgroupBarrier();",
        "memoryBarrierShared();",
        "deviceMemoryBarrier();",
        "allMemoryBarrier();",
        "deviceMemoryBarrier();",
        "workgroupExecutionBarrier();",
        "deviceMemoryBarrier();",
        "allMemoryBarrier();",
        "workgroupBarrier();",
        "allMemoryBarrier();",
        "deviceMemoryBarrier();",
        "workgroupExecutionBarrier();",
        "deviceMemoryBarrier();",
    ]
    assert "hlsl::" not in generated_code
    cgl_translator.parse(generated_code)


def test_slang_user_function_named_like_barrier_intrinsic_is_not_remapped():
    code = """
    void AllMemoryBarrierWithGroupSync() {}
    void GroupMemoryBarrier() {}

    void main() {
        AllMemoryBarrierWithGroupSync();
        GroupMemoryBarrier();
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "allMemoryBarrier" not in generated_code
    assert "workgroupBarrier" not in generated_code
    assert "memoryBarrierShared" not in generated_code


CUDA_THREAD_BUILTINS_SOURCE = """
RWStructuredBuffer<uint> outp;

[shader("compute")]
[numthreads(64, 1, 1)]
void main()
{
    uint3 t = cudaThreadIdx();
    uint3 b = cudaBlockIdx();
    uint3 d = cudaBlockDim();
    uint i = b.x * d.x + t.x;
    outp[i] = i;
}
"""


def test_slang_cuda_thread_builtins_import_as_crossgl_invocation_values():
    # #4636: Slang declares these for its CUDA target only (hlsl.meta.slang),
    # returning threadIdx, blockIdx and blockDim.
    generated_code = generate_code(
        parse_code(tokenize_code(CUDA_THREAD_BUILTINS_SOURCE))
    )

    assert "uint3 t = gl_LocalInvocationID;" in generated_code.replace("uvec3", "uint3")
    assert "uint3 b = gl_WorkGroupID;" in generated_code.replace("uvec3", "uint3")
    assert "uint3 d = gl_WorkGroupSize;" in generated_code.replace("uvec3", "uint3")
    assert "cuda" not in generated_code
    cgl_translator.parse(generated_code)


@pytest.mark.parametrize("backend", ["metal", "vulkan", "directx", "opengl"])
def test_slang_cuda_thread_builtins_reach_every_target(tmp_path, backend):
    source = tmp_path / "probe.slang"
    source.write_text(CUDA_THREAD_BUILTINS_SOURCE)

    output = translate(str(source), backend=backend)

    assert "cudaThreadIdx" not in output
    assert "cudaBlockIdx" not in output
    assert "cudaBlockDim" not in output


def test_slang_user_function_named_like_a_cuda_thread_builtin_is_not_remapped():
    code = """
    uint3 cudaThreadIdx() { return uint3(7, 0, 0); }

    [shader("compute")]
    [numthreads(1, 1, 1)]
    void main() {
        uint3 t = cudaThreadIdx();
    }
    """

    generated_code = generate_code(parse_code(tokenize_code(code)))

    assert "cudaThreadIdx()" in generated_code
    assert "gl_LocalInvocationID" not in generated_code


def test_slang_sincos_builtin_from_stdlib_reference_lowers_to_crossgl_assignments():
    # Source: Slang core module reference for sincos.
    # URL: https://docs.shader-slang.org/en/latest/external/core-module-reference/global-decls/sincos.html
    code = """
    void main() {
        float s;
        float c;
        sincos(1.0, s, c);
        if (c > 0.0) {
            sincos(c, s, c);
        }
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "s = sin(1.0);" in generated_code
    assert "c = cos(1.0);" in generated_code
    assert "        s = sin(c);" in generated_code
    assert "        c = cos(c);" in generated_code
    assert "sincos(" not in generated_code
    cgl_translator.parse(generated_code)


def test_slang_packed_8bit_vector_types_map_to_uint_like_the_hlsl_importer():
    # CrossGL has no int8_t4_packed/uint8_t4_packed; the HLSL importer maps
    # both to uint, and pack_s8/pack_u8 return uint in CrossGL.
    code = """
    RWStructuredBuffer<int> iin;
    RWStructuredBuffer<uint> outp;
    [shader("compute")]
    [numthreads(1, 1, 1)]
    void main(uint3 id : SV_DispatchThreadID) {
        uint i = id.x;
        int4 a0 = int4(iin[i + 0u], iin[i + 1u], iin[i + 2u], iin[i + 3u]);
        int8_t4_packed r = pack_s8(a0);
        uint8_t4_packed u = (uint8_t4_packed)outp[i];
        outp[i] = (uint)r + (uint)u;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "int8_t4_packed" not in generated_code
    assert "uint r = pack_s8(a0);" in generated_code
    cgl_translator.parse(generated_code)


def test_slang_packed_8bit_structured_buffer_elements_map_to_uint():
    # A structured buffer of int8_t4_packed/uint8_t4_packed is a structured
    # buffer of uint in CrossGL, as in the HLSL importer.
    code = """
    StructuredBuffer<uint8_t4_packed> pin;
    RWStructuredBuffer<int8_t4_packed> pout;
    RWStructuredBuffer<uint> outp;
    [shader("compute")]
    [numthreads(1, 1, 1)]
    void main(uint3 id : SV_DispatchThreadID) {
        pout[id.x] = pin[id.x];
        outp[id.x] = pin[id.x];
    }
    """

    generated_code = generate_code(parse_code(tokenize_code(code)))

    assert "StructuredBuffer<uint> pin;" in generated_code
    assert "RWStructuredBuffer<uint> pout;" in generated_code
    assert "int8_t4_packed" not in generated_code
    cgl_translator.parse(generated_code)


def test_derivative_intrinsics_codegen_from_official_fragment_derivative_tests():
    # Source: shader-slang/slang tests/hlsl-intrinsic/fragment-derivative.slang
    # at 85c65f862c045c929814e1abe6b31828d78030ed exercises ddx/ddy,
    # ddx_fine/ddy_fine, ddx_coarse/ddy_coarse, and fwidth_fine/fwidth_coarse.
    code = """
    float4 derivative(float2 uv)
    {
        float fine = ddx_fine(uv.x);
        float coarse = ddy_coarse(uv.y);
        return float4(ddx(uv.x), ddy(uv.y),
                      fwidth_fine(fine), fwidth_coarse(coarse));
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "float fine = dFdxFine(uv.x);" in generated_code
    assert "float coarse = dFdyCoarse(uv.y);" in generated_code
    assert (
        "return vec4(dFdx(uv.x), dFdy(uv.y), "
        "fwidthFine(fine), fwidthCoarse(coarse));" in generated_code
    )
    assert "ddx(" not in generated_code
    assert "ddy(" not in generated_code
    assert "ddx_fine" not in generated_code
    assert "ddy_coarse" not in generated_code
    assert "fwidth_fine" not in generated_code
    assert "fwidth_coarse" not in generated_code
    cgl_translator.parse(generated_code)


def test_bit_manipulation_intrinsics_lower_to_crossgl_builtins_and_round_trip():
    code = """
    RWStructuredBuffer<int> iin;
    RWStructuredBuffer<uint2> outp;

    [shader("compute")]
    [numthreads(1, 1, 1)]
    void main(uint3 id : SV_DispatchThreadID)
    {
        uint i = id.x;
        int2 a0 = int2(iin[i], iin[i + 1u]);
        uint2 c = countbits(a0);
        uint2 hi = firstbithigh(a0);
        uint2 lo = firstbitlow(a0);
        int2 rev = reversebits(a0);
        uint qualified = hlsl::countbits(i) + hlsl::firstbithigh(i) + hlsl::firstbitlow(i) + hlsl::reversebits(i);
        outp[i] = c + hi + lo + uint2(rev) + uint2(qualified, qualified);
    }
    """

    generated_code = generate_code(parse_code(tokenize_code(code)))

    assert "uvec2 c = uvec2(bitCount(a0));" in generated_code
    assert "uvec2 hi = uvec2(findMSB(a0));" in generated_code
    assert "uvec2 lo = uvec2(findLSB(a0));" in generated_code
    assert "ivec2 rev = bitfieldReverse(a0);" in generated_code
    assert (
        "uint(bitCount(i)) + uint(findMSB(i)) + uint(findLSB(i)) + bitfieldReverse(i)"
        in generated_code
    )
    for slang_name in ("countbits(", "firstbithigh(", "firstbitlow(", "reversebits("):
        assert slang_name not in generated_code

    ast = cgl_translator.parse(generated_code)
    from crosstl.translator.codegen.slang_codegen import SlangCodeGen

    round_tripped = SlangCodeGen().generate(ast)
    assert "countbits(a0)" in round_tripped
    assert "firstbithigh(a0)" in round_tripped
    assert "firstbitlow(a0)" in round_tripped
    assert "reversebits(a0)" in round_tripped


def test_standalone_function_call_statement_codegen():
    code = """
    void helper(float x) {
        return;
    }

    void main() {
        float x = 1.0;
        helper(x);
    }
    """
    try:
        tokens = tokenize_code(code)
        ast = parse_code(tokens)
        generated_code = generate_code(ast)
        lines = [line.strip() for line in generated_code.splitlines()]

        assert "helper(x);" in lines
        assert "x;" not in lines
    except SyntaxError:
        pytest.fail(
            "Standalone function call parsing or code generation not implemented."
        )


def test_numeric_literal_codegen_normalizes_crossgl_float_forms():
    code = """
    void main() {
        float exponent = 1e-3f;
        float leading = .5f;
        float trailing = 1.;
        float whole = 1f;
        float hexScale = 0x1p-24;
        float hexHalf = 0x1.8p+2f;
        uint mask = 0xffu;
        uint count = 123u;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "float exponent = 0.001;" in generated_code
    assert "float leading = 0.5;" in generated_code
    assert "float trailing = 1.0;" in generated_code
    assert "float whole = 1.0;" in generated_code
    assert "float hexScale = 0.000000059604644775390625;" in generated_code
    assert "float hexHalf = 6.0;" in generated_code
    assert "uint mask = 0xffu;" in generated_code
    assert "uint count = 123u;" in generated_code
    assert "1e-3f" not in generated_code
    assert ".5f" not in generated_code
    assert "1f" not in generated_code
    assert "0x1p-24" not in generated_code
    cgl_translator.parse(generated_code)


def test_binary_integer_literals_codegen_from_generated_conformance_sample():
    # Source: shader-slang/slang docs/generated/tests/conformance/
    # expressions-literal/bin-prefix-lowercase.slang at d25453d.
    code = """
    void main() {
        int x = 0b1010;
        int y = 0B1111;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "int x = 0b1010;" in generated_code
    assert "int y = 0B1111;" in generated_code
    assert "b1010" not in generated_code.replace("0b1010", "")
    cgl_translator.parse(generated_code)


def test_integer_literal_underscores_codegen_from_generated_conformance_sample():
    # Source: shader-slang/slang docs/generated/tests/conformance/
    # lexical-structure/integer-literal-underscore-ignored.slang at d25453d.
    code = """
    void main() {
        int a = 1_000_000;
        int b = 1000000;
        int c = 0x_FF_FF;
        bool eq = (a == b) && (c == 0xFFFF);
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "int a = 1000000;" in generated_code
    assert "int b = 1000000;" in generated_code
    assert "int c = 0xFFFF;" in generated_code
    assert "bool eq = a == b && c == 0xFFFF;" in generated_code
    assert "_" not in generated_code
    cgl_translator.parse(generated_code)


def test_generic_struct_member_and_uniform_parameter_codegen_from_official_sample():
    code = """
    struct ImageProcessingOptions
    {
        float3 tintColor;
        float blurRadius;
        bool useLookupTable;
        StructuredBuffer<float4> lookupTable;
    }

    [shader("compute")]
    [numthreads(8, 8)]
    void processImage(
        uint3 threadID : SV_DispatchThreadID,
        uniform Texture2D inputImage,
        uniform RWTexture2D outputImage,
        uniform ImageProcessingOptions options)
    {
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert (
        "layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;"
        in generated_code
    )
    assert "StructuredBuffer<float4> options_lookupTable;" in generated_code
    assert "uvec3 threadID @ gl_GlobalInvocationID" in generated_code
    assert "texture2D inputImage" in generated_code
    assert "image2D outputImage" in generated_code
    assert "ImageProcessingOptions options" in generated_code


def test_export_extern_cpp_function_codegen():
    code = """
    [TorchEntryPoint]
    export __extern_cpp int main()
    {
        return 0;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "int main()" in generated_code
    assert "return 0;" in generated_code
    assert "FunctionNode(" not in generated_code


def test_c_style_scalar_cast_codegen_from_official_select_expr_sample():
    code = """
    int test(int input)
    {
        return input > 1 ? -input : input;
    }

    RWStructuredBuffer<int> outputBuffer;

    [numthreads(4, 1, 1)]
    void computeMain(uint3 dispatchThreadID : SV_DispatchThreadID)
    {
        outputBuffer[dispatchThreadID.x] = test((int) dispatchThreadID.x);
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert (
        "outputBuffer[dispatchThreadID.x] = test(int(dispatchThreadID.x));"
        in generated_code
    )


def test_c_style_user_type_identifier_cast_codegen_reparse_from_enum_sample():
    code = """
    enum class Mode : uint
    {
        Off,
        On,
    };

    Mode decode(uint raw)
    {
        Mode mode = (Mode)raw;
        return mode;
    }

    uint encode(Mode mode)
    {
        return (uint)mode;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "Mode mode = Mode(raw);" in generated_code
    assert "return uint(mode);" in generated_code
    cgl_translator.parse(generated_code)


def test_c_style_array_type_cast_codegen_reparse():
    code = """
    RWStructuredBuffer<float> outp;
    [shader("compute")]
    [numthreads(1, 1, 1)]
    void probe(uint3 tid : SV_DispatchThreadID) {
        float a[3] = (float[3])0;
        float4 v[2] = (float4[2])0;
        a[1] = outp[tid.x];
        outp[tid.x] = a[0] + a[1] + v[1].x;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "float a[3] = float[3](0);" in generated_code
    assert "vec4 v[2] = vec4[2](0);" in generated_code
    cgl_translator.parse(generated_code)


@pytest.mark.parametrize(
    ("cast", "expected"),
    [
        ("(float[3])0.0", "float[3](0.0)"),
        ("(float[3])0.0f", "float[3](0.0)"),
        ("(uint[3])0u", "uint[3](0u)"),
        ("(int[N])0", "int[N](0)"),
    ],
)
def test_c_style_array_type_cast_of_a_zero_literal_codegen(cast, expected):
    code = f"""
    static const int N = 3;
    RWStructuredBuffer<float> outp;
    [shader("compute")]
    [numthreads(1, 1, 1)]
    void probe(uint3 tid : SV_DispatchThreadID) {{
        let a = {cast};
        outp[tid.x] = float(a[2]);
    }}
    """

    generated_code = generate_code(parse_code(tokenize_code(code)))

    assert expected in generated_code


@pytest.mark.parametrize(
    "cast",
    [
        # Slang fills only the first element from a scalar, HLSL every element.
        "(float[3])2.0",
        "(float[3])x",
        "(float[3])values",
        "(float[3])(x - x)",
        "(float[2][3])0",
    ],
)
def test_c_style_array_type_cast_of_another_operand_is_refused(cast):
    code = f"""
    RWStructuredBuffer<float> outp;
    [shader("compute")]
    [numthreads(1, 1, 1)]
    void probe(uint3 tid : SV_DispatchThreadID) {{
        float x = outp[tid.x];
        float values[3] = {{ 1.0, 2.0, 3.0 }};
        let a = {cast};
        outp[tid.x] = a[0];
    }}
    """

    with pytest.raises(SlangImportRefused, match="cast to the array type"):
        generate_code(parse_code(tokenize_code(code)))


def test_parenthesized_index_expression_is_not_an_array_cast():
    code = """
    RWStructuredBuffer<float> outp;
    [shader("compute")]
    [numthreads(1, 1, 1)]
    void probe(uint3 tid : SV_DispatchThreadID) {
        float values[2] = { 1.0, 2.0 };
        outp[tid.x] = (values[1]) - 1.0;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "outp[tid.x] = values[1] - 1.0;" in generated_code


def test_rwtexture_load_codegen_from_official_texture_capability_sample():
    code = """
    RWStructuredBuffer<int> outputBuffer;
    RWTexture2D<float4> texHandle;

    [shader("fragment")]
    void fragMain()
    {
        int ret = 0;
        ret = int((texHandle.Load(int2(0, 0))).x);
        outputBuffer[0] = 0x12345 + ret;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "image2D texHandle @format(unknown);" in generated_code
    assert "ret = int(imageLoad(texHandle, ivec2(0, 0)).x);" in generated_code
    assert "RWTexture2D<float4> texHandle;" not in generated_code
    assert ".Load(" not in generated_code


def test_rwtexture_store_codegen_from_slang_stdlib_texture_store_docs():
    # Source: Slang stdlib reference for _Texture.Store documents writable
    # non-multisample texture Store(location, newValue) overloads.
    code = """
    RWTexture2D<float4> texHandle;

    [shader("compute")]
    [numthreads(1, 1, 1)]
    void computeMain(uint2 pixel, float4 color)
    {
        texHandle.Store(pixel, color);
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "image2D texHandle @format(unknown);" in generated_code
    assert "imageStore(texHandle, pixel, color);" in generated_code
    assert "RWTexture2D<float4> texHandle;" not in generated_code
    assert ".Store(" not in generated_code
    cgl_translator.parse(generated_code)


def test_parenthesized_expression_swizzle_codegen_from_autodiff_texture_learnmip_sample():
    code = """
    RWTexture2D dstTexture;

    void computeMain(uint2 p)
    {
        var val = float4(1.0);
        float4 color = float4((dstTexture[p] - val).xyz, 1.0);
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert (
        "vec4 color = vec4((imageLoad(dstTexture, p) - val).xyz, 1.0);"
        in generated_code
    )
    assert "dstTexture[p] - val.xyz" not in generated_code


def test_parenthesized_unary_swizzle_codegen_preserves_receiver_grouping():
    code = """
    void computeMain(float4 value)
    {
        float x = (-value).x;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "float x = (-value).x;" in generated_code
    assert "float x = -value.x;" not in generated_code


def test_pointer_declarator_codegen_from_mlp_training_samples():
    code = """
    public struct FeedForwardLayer<int InputSize, int OutputSize>
    {
        public NFloat* weights;
    }

    void learnGradient(
        uniform MyNetwork* network,
        uniform Atomic<uint32_t>* lossBuffer,
        uniform float2* inputs)
    {
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "NFloat* weights;" in generated_code
    assert "MyNetwork* network" in generated_code
    assert "uint* lossBuffer" in generated_code
    assert "vec2* inputs" in generated_code


def test_official_pointer_address_of_and_arrow_member_codegen():
    # Source: Slang User's Guide, Basic Convenience Features > Pointers (limited).
    code = """
    struct MyType
    {
        int a;
    };

    int test(MyType* pObj)
    {
        MyType* pNext = pObj + 1;
        MyType* pNext2 = &pNext[1];
        return pNext.a + pNext->a + (*pNext2).a + pNext2[0].a;
    }
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "MyType* pNext2 = &pNext[1];" in generated_code
    assert "return pNext.a + pNext.a + (*pNext2).a + pNext2[0].a;" in generated_code


def test_generic_prefix_struct_and_bitfield_codegen_from_official_tests_reparse():
    code = """
    __generic<T>
    struct GenStruct
    {
        T x;
        T y;
    };

    struct S
    {
        int foo : 8;
        uint bar : 24;
    };
    """

    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "struct GenStruct<T>" in generated_code
    assert "int foo : 8;" in generated_code
    assert "uint bar : 24;" in generated_code
    cgl_translator.parse(generated_code)


def test_groupshared_globals_preserved_in_crossgl(tmp_path):
    """Slang groupshared globals must survive import to CrossGL (issue #2638)."""
    code = """
    RWStructuredBuffer<float> outp;
    groupshared float s;
    groupshared float a[4];
    [shader("compute")]
    [numthreads(4, 1, 1)]
    void main(uint3 id : SV_DispatchThreadID) {
        s = 1.0;
        a[id.x] = 2.0;
        outp[id.x] = s + a[0];
    }
    """
    tokens = tokenize_code(code)
    ast = parse_code(tokens)
    generated_code = generate_code(ast)

    assert "groupshared float s;" in generated_code
    assert "groupshared float a[4];" in generated_code
    cgl_translator.parse(generated_code)

    # Public translate API (same path as the issue reproducer).
    source = tmp_path / "gs.slang"
    source.write_text(code)
    via_api = translate(str(source), backend="cgl")
    assert "groupshared float s;" in via_api
    assert "groupshared float a[4];" in via_api


if __name__ == "__main__":
    pytest.main()
