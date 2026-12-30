import re
import shutil
import subprocess

import pytest

from crosstl.translator.ast import (
    ArrayAccessNode,
    ArrayType,
    AssignmentNode,
    AttributeNode,
    BlockNode,
    ExecutionModel,
    FunctionCallNode,
    FunctionNode,
    IdentifierNode,
    LiteralNode,
    ParameterNode,
    PointerType,
    PrimitiveType,
    ReturnNode,
    ShaderNode,
    ShaderStage,
    UnaryOpNode,
    VariableNode,
    WaveOpNode,
)
from crosstl.translator.codegen.cuda_codegen import CudaCodeGen
from crosstl.translator.codegen.cuda_matrix_helpers import matrix_type_helpers
from crosstl.translator.codegen.cuda_refusals import CudaLoweringRefused
from crosstl.translator.codegen.stage_refusals import StageUnsupportedError
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from tests.lowering_refusal_helpers import cuda_partial_output


def assert_kernel_only_refusal(codegen_class, source):
    """A graphics or ray-tracing entry has no CUDA form and is refused with a typed diagnostic."""
    with pytest.raises(StageUnsupportedError) as raised:
        codegen_class().generate(Parser(Lexer(source).tokens).parse())
    assert raised.value.code == "project.translate.cuda-stage-unsupported"
    assert raised.value.stages
    assert "compute" not in raised.value.stages


def compile_cuda_if_nvcc_available(cuda_code, tmp_path):
    """Compile generated CUDA when nvcc is available in the local environment."""
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        pytest.skip("nvcc is not installed")

    source_path = tmp_path / "generated.cu"
    object_path = tmp_path / "generated.o"
    source_path.write_text(cuda_code, encoding="utf-8")

    result = subprocess.run(
        [nvcc, "-std=c++17", "-c", str(source_path), "-o", str(object_path)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr + "\n\n" + cuda_code


def compile_half_vector_helpers_if_cxx_available(helper_code, tmp_path):
    """Compile CUDA-neutral half vector helpers with a host C++ compiler."""
    compiler = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("a C++ compiler is not installed")

    source_path = tmp_path / "cuda_half_vector_helpers.cpp"
    object_path = tmp_path / "cuda_half_vector_helpers.o"
    source_path.write_text(
        "\n".join(
            [
                "#define __host__",
                "#define __device__",
                "struct alignas(2) half {",
                "    unsigned short bits;",
                "    half() : bits(0) {}",
                "    explicit half(float) : bits(0) {}",
                "    operator float() const { return 0.0f; }",
                "};",
                "inline half __float2half(float value) { return half(value); }",
                helper_code,
                "int main() {",
                "    half value = __float2half(1.0f);",
                "    cgl_half3 three = cgl_make_half3(value, 2.0f, 3);",
                "    cgl_half4 four = cgl_make_half4(three.x, three.y, three.z, 4.0f);",
                "    four = cgl_cgl_half4_add(four, four);",
                "    static_assert(sizeof(cgl_half4) == 8);",
                "    static_assert(alignof(cgl_half4) == 8);",
                "    return static_cast<int>(static_cast<float>(four.w));",
                "}",
                "",
            ]
        ),
        encoding="utf-8",
    )

    result = subprocess.run(
        [compiler, "-std=c++17", "-c", str(source_path), "-o", str(object_path)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr + "\n\n" + helper_code


def compile_matrix_helpers_if_cxx_available(helper_code, tmp_path):
    """Compile CUDA/HIP-neutral matrix helper overloads with a C++ compiler."""
    compiler = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        return

    source_path = tmp_path / "matrix_helpers.cpp"
    object_path = tmp_path / "matrix_helpers.o"
    source_path.write_text(
        "\n".join(
            [
                "#define __host__",
                "#define __device__",
                "struct float2 { float x; float y; };",
                "struct float3 { float x; float y; float z; };",
                "struct float4 { float x; float y; float z; float w; };",
                "struct double2 { double x; double y; };",
                "struct double3 { double x; double y; double z; };",
                "struct double4 { double x; double y; double z; double w; };",
                "inline float2 make_float2(float x, float y) { return {x, y}; }",
                "inline float3 make_float3(float x, float y, float z) { return {x, y, z}; }",
                "inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }",
                "inline double2 make_double2(double x, double y) { return {x, y}; }",
                "inline double3 make_double3(double x, double y, double z) { return {x, y, z}; }",
                "inline double4 make_double4(double x, double y, double z, double w) { return {x, y, z, w}; }",
                helper_code,
                "int main() {",
                "    float2x2 a(1.0f);",
                "    float2x2 b(1.0f, 2.0f, 3.0f, 4.0f);",
                "    float2x2 c = a + b;",
                "    c += b;",
                "    c *= 2.0f;",
                "    float2x2 d = a * b;",
                "    float2 v = make_float2(1.0f, 2.0f);",
                "    float2 mv = a * v;",
                "    float2 vm = v * a;",
                "    double4x3 da(1.0);",
                "    double2x4 db(1.0);",
                "    double2x3 dc = da * db;",
                "    (void)c; (void)d; (void)mv; (void)vm; (void)dc;",
                "}",
                "",
            ]
        ),
        encoding="utf-8",
    )

    result = subprocess.run(
        [compiler, "-std=c++17", "-c", str(source_path), "-o", str(object_path)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr + "\n\n" + helper_code


class TestCudaCodeGen:
    def test_unresolved_generic_function_call_is_diagnostic_for_cuda_codegen(self):
        source_code = """
        shader GenericFunctionDiagnostic {
            generic<T> fn make_zero() -> T {
                return T::zero();
            }

            compute {
                void main() {
                    float value = make_zero();
                }
            }
        }
        """

        with pytest.raises(
            ValueError,
            match=(
                r"CUDA codegen cannot infer concrete template arguments for "
                r"generic function 'make_zero' \(T\); "
                r"specialize the function before CUDA generation"
            ),
        ):
            CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

    def test_generic_function_call_emits_concrete_specialization_for_cuda_codegen(
        self,
    ):
        source_code = """
        shader GenericHelperSpecialization {
            generic<T> fn fallback_zero(value: T, enabled: bool) -> T {
                if (enabled) {
                    return value;
                }
                return T::zero();
            }

            float use_helper(float value) {
                return fallback_zero(value, false);
            }
        }
        """

        cuda_code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

        assert (
            "__device__ float fallback_zero_float(float value, bool enabled)"
            in cuda_code
        )
        assert "return 0.0;" in cuda_code
        assert "return fallback_zero_float(value, false);" in cuda_code
        assert "T fallback_zero(T value" not in cuda_code
        assert "return fallback_zero(value, false);" not in cuda_code
        assert "T::zero" not in cuda_code

    def test_generic_function_array_parameter_is_specialized_for_cuda_codegen(self):
        source_code = """
        shader GenericArrayParameter {
            buffer float* results;
            T first<T>(in T v[2]) { return v[0] + v[1]; }
            compute {
                @ numthreads(1, 1, 1)
                void main() {
                    float a[2] = {1.0, 2.0};
                    results[0] = first<float>(a);
                }
            }
        }
        """

        cuda_code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

        assert "float first_float(float v[2])" in cuda_code
        assert "T v[2]" not in cuda_code

    def test_simple_function_generation(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    int x;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "#include <cuda_runtime.h>" in cuda_code
        assert "#include <device_launch_parameters.h>" in cuda_code
        assert 'extern "C" __global__ void compute_main()' in cuda_code

    def test_global_constants_are_emitted(self):
        source_code = """
        shader TestShader {
            const float PI = 3.14159f;
            const int WARP_SIZE = 32;
            const vec3 UP_VECTOR = vec3(0.0f, 1.0f, 0.0f);

            compute {
                void main(float *out) {
                    out[0] = PI + float(WARP_SIZE) + UP_VECTOR.y;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "const float PI = 3.14159f;" in cuda_code
        assert "const int WARP_SIZE = 32;" in cuda_code
        assert "__device__ const float3 UP_VECTOR = {0.0f, 1.0f, 0.0f};" in cuda_code
        assert "out[0] = ((PI + float(WARP_SIZE)) + UP_VECTOR.y);" in cuda_code

    def test_compute_shader_to_kernel(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    int id;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "__global__ void compute_main()" in cuda_code
        assert 'extern "C" __global__ void compute_main()' in cuda_code
        assert "int3 threadIdx =" not in cuda_code
        assert "int3 blockIdx =" not in cuda_code
        assert "int3 blockDim =" not in cuda_code
        assert "int3 gridDim =" not in cuda_code

    def test_non_void_compute_entry_point_lowers_to_void_kernel(self, tmp_path):
        ast = ShaderNode(
            name="NonVoidCudaKernel",
            execution_model=ExecutionModel.COMPUTE_KERNEL,
            functions=[
                FunctionNode(
                    "returnsValue",
                    PrimitiveType("float"),
                    [ParameterNode("out", "float *")],
                    BlockNode(
                        [
                            AssignmentNode(
                                ArrayAccessNode(
                                    IdentifierNode("out"),
                                    LiteralNode(0, PrimitiveType("int")),
                                ),
                                LiteralNode(1.0, PrimitiveType("float")),
                            ),
                            ReturnNode(LiteralNode(2.0, PrimitiveType("float"))),
                        ]
                    ),
                    qualifiers=["compute"],
                )
            ],
        )

        cuda_code = CudaCodeGen().generate(ast)

        assert 'extern "C" __global__ void returnsValue(float* out)' in cuda_code
        assert "__global__ float returnsValue" not in cuda_code
        assert "return 2.0;" not in cuda_code
        assert "return;" in cuda_code
        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_non_void_compute_return_preserves_discarded_atomic_side_effect(
        self, tmp_path
    ):
        uint_type = PrimitiveType("uint")
        ast = ShaderNode(
            name="ReturnAtomicCudaKernel",
            execution_model=ExecutionModel.COMPUTE_KERNEL,
            functions=[
                FunctionNode(
                    "increment",
                    uint_type,
                    [ParameterNode("counter", PointerType(uint_type))],
                    BlockNode(
                        [
                            ReturnNode(
                                FunctionCallNode(
                                    IdentifierNode("atomicAdd"),
                                    [
                                        ArrayAccessNode(
                                            IdentifierNode("counter"),
                                            LiteralNode(
                                                0,
                                                PrimitiveType("int"),
                                            ),
                                        ),
                                        LiteralNode(1, uint_type),
                                    ],
                                )
                            )
                        ]
                    ),
                    qualifiers=["compute"],
                )
            ],
        )

        cuda_code = CudaCodeGen().generate(ast)

        assert 'extern "C" __global__ void increment(uint* counter)' in cuda_code
        assert "atomicAdd(&counter[0], 1u);" in cuda_code
        assert "return atomicAdd" not in cuda_code
        atomic_index = cuda_code.index("atomicAdd(&counter[0], 1u);")
        assert atomic_index < cuda_code.index("return;", atomic_index)
        if shutil.which("nvcc") is not None:
            compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_mesh_task_stages_are_refused(self):
        """CUDA has no graphics or ray-tracing pipeline, so each program is refused."""
        source_code = """
        shader CudaMeshTaskPipeline {
            struct TaskPayload {
                uint meshlet;
            };

            mesh {
                void main()
                    @numthreads(4, 2, 1)
                    @outputtopology(triangle)
                    @max_vertices(3)
                    @max_primitives(1) {
                    SetMeshOutputCounts(3, 1);
                }
            }

            task {
                void main() @numthreads(2, 1, 1) {
                    TaskPayload payload;
                    payload.meshlet = 7u;
                    DispatchMesh(1, 2, 1, payload);
                }
            }
        }
        """
        for source in (source_code,):
            assert_kernel_only_refusal(CudaCodeGen, source)

    def test_invalid_mesh_task_stages_are_refused_as_stages(self):
        """CUDA has no graphics or ray-tracing pipeline, so each program is refused."""
        invalid_topology = """
        shader BadCudaMeshTopology {
            mesh {
                void main() @outputtopology(strip) { }
            }
        }
        """
        invalid_numthreads = """
        shader BadCudaTaskNumThreads {
            task {
                void main() @numthreads(1, 0, 1) { }
            }
        }
        """
        invalid_set_counts = """
        shader BadCudaMeshCounts {
            mesh {
                void main() {
                    SetMeshOutputCounts(1);
                }
            }
        }
        """
        wrong_dispatch_stage = """
        shader BadCudaDispatchStage {
            compute {
                void main() {
                    DispatchMesh(1, 1, 1);
                }
            }
        }
        """
        for source in (
            invalid_topology,
            invalid_numthreads,
            invalid_set_counts,
        ):
            assert_kernel_only_refusal(CudaCodeGen, source)
        with pytest.raises(ValueError, match="DispatchMesh.*task, object"):
            CudaCodeGen().generate(Parser(Lexer(wrong_dispatch_stage).tokens).parse())

    def test_geometry_stage_is_refused(self):
        """CUDA has no graphics or ray-tracing pipeline, so each program is refused."""
        source_code = """
        shader CudaGeometryExpansion {
            struct GSInput {
                vec4 position @ gl_Position;
                vec3 normal @ NORMAL;
            };

            struct GSOutput {
                vec4 position @ gl_Position;
                vec3 color @ COLOR;
            };

            geometry {
                void main(
                    triangle GSInput input[3],
                    inout TriangleStream<GSOutput> stream
                ) @maxvertexcount(3) {
                    GSOutput output;
                    output.position = input[0].position;
                    output.color = input[0].normal;
                    stream.Append(output);
                    stream.RestartStrip();
                }
            }
        }
        """
        for source in (source_code,):
            assert_kernel_only_refusal(CudaCodeGen, source)

    def test_invalid_geometry_stages_are_refused_as_stages(self):
        """CUDA has no graphics or ray-tracing pipeline, so each program is refused."""
        missing_attribute = """
        shader MissingCudaGeometryMax {
            struct GSInput { vec4 position @ gl_Position; };
            struct GSOutput { vec4 position @ gl_Position; };

            geometry {
                void main(
                    triangle GSInput input[3],
                    inout TriangleStream<GSOutput> stream
                ) { }
            }
        }
        """
        invalid_max = """
        shader BadCudaGeometryMax {
            struct GSInput { vec4 position @ gl_Position; };
            struct GSOutput { vec4 position @ gl_Position; };

            geometry {
                void main(
                    triangle GSInput input[3],
                    inout TriangleStream<GSOutput> stream
                ) @maxvertexcount(0) { }
            }
        }
        """
        wrong_arity = """
        shader BadCudaGeometryInputArity {
            struct GSInput { vec4 position @ gl_Position; };
            struct GSOutput { vec4 position @ gl_Position; };

            geometry {
                void main(
                    triangle GSInput input[2],
                    inout TriangleStream<GSOutput> stream
                ) @maxvertexcount(3) { }
            }
        }
        """
        missing_stream = """
        shader BadCudaGeometryStream {
            struct GSInput { vec4 position @ gl_Position; };

            geometry {
                void main(triangle GSInput input[3]) @maxvertexcount(3) { }
            }
        }
        """
        for source in (
            missing_attribute,
            invalid_max,
            wrong_arity,
            missing_stream,
        ):
            assert_kernel_only_refusal(CudaCodeGen, source)

    def test_tessellation_stages_are_refused(self):
        """CUDA has no graphics or ray-tracing pipeline, so each program is refused."""
        source_code = """
        shader CudaTessellationPipeline {
            struct HSInput {
                vec3 position;
            };

            struct HSOutput {
                vec3 position;
            };

            struct PatchConstants {
                float edge;
            };

            tessellation_control {
                PatchConstants HSConst(InputPatch<HSInput, 3> patch) {
                    PatchConstants constants;
                    return constants;
                }

                HSOutput main(InputPatch<HSInput, 3> patch)
                    @domain(tri)
                    @partitioning(fractional_odd)
                    @outputtopology(triangle_cw)
                    @outputcontrolpoints(3)
                    @patchconstantfunc(HSConst) {
                    HSOutput output;
                    output.position = patch[0].position;
                    return output;
                }
            }

            tessellation_evaluation {
                void main(OutputPatch<HSOutput, 3> patch) @domain(tri) {
                    vec3 position = patch[0].position;
                }
            }
        }
        """
        for source in (source_code,):
            assert_kernel_only_refusal(CudaCodeGen, source)

    def test_invalid_tessellation_stages_are_refused_as_stages(self):
        """CUDA has no graphics or ray-tracing pipeline, so each program is refused."""
        missing_control_points = """
        shader MissingCudaTessControlPoints {
            tessellation_control {
                void main() @domain(tri) { }
            }
        }
        """
        invalid_control_points = """
        shader BadCudaTessControlPoints {
            tessellation_control {
                void main() @outputcontrolpoints(0) { }
            }
        }
        """
        missing_domain = """
        shader MissingCudaTessDomain {
            tessellation_evaluation {
                void main() { }
            }
        }
        """
        invalid_domain = """
        shader BadCudaTessDomain {
            tessellation_evaluation {
                void main() @domain(hex) { }
            }
        }
        """
        for source in (
            missing_control_points,
            invalid_control_points,
            missing_domain,
            invalid_domain,
        ):
            assert_kernel_only_refusal(CudaCodeGen, source)

    def test_ray_tracing_stages_are_refused(self):
        """CUDA has no graphics or ray-tracing pipeline, so each program is refused."""
        source_code = """
        shader CudaRayTracingStages {
            struct RayPayload {
                vec3 color;
            };

            struct HitAttributes {
                vec2 barycentrics;
            };

            struct CallableData {
                uint value;
            };

            accelerationStructureEXT scene @binding(3) @set(2);

            ray_generation {
                void main() {
                    uvec3 launch = gl_LaunchIDEXT;
                    uint launchWidth = gl_LaunchSizeEXT.x;
                    RayDesc ray = RayDesc(
                        vec3(0.0f, 0.0f, 0.0f),
                        0.001f,
                        vec3(0.0f, 0.0f, 1.0f),
                        100.0f
                    );
                    RayPayload payload;
                    CallableData data;
                    TraceRay(scene, 0, 0xFF, 0, 1, 0, ray, payload);
                    CallShader(0, data);
                }
            }

            ray_closest_hit {
                void main(
                    RayPayload payload @ payload,
                    HitAttributes attributes @ hit_attribute,
                    float hitT @ gl_HitTEXT
                ) {
                    payload.color = vec3(1.0f, 0.0f, hitT);
                }
            }

            ray_any_hit {
                void main(
                    RayPayload payload @ payload,
                    HitAttributes attributes @ hit_attribute,
                    uint hitKind @ gl_HitKindEXT
                ) {
                    payload.color = vec3(0.5f, 0.0f, float(hitKind));
                    IgnoreHit();
                    AcceptHitAndEndSearch();
                }
            }

            ray_miss {
                void main(RayPayload payload @ rayPayloadInEXT) {
                    payload.color = vec3(0.0f, 0.0f, 0.0f);
                }
            }

            ray_callable {
                void main(CallableData data @ callableDataInEXT) {
                    data.value = data.value + 1u;
                }
            }

            ray_intersection {
                void main() {
                    HitAttributes attributes;
                    bool accepted = ReportHit(1.0f, 0, attributes);
                    bool acceptedWithoutAttributes = ReportHit(2.0f, 1);
                }
            }
        }
        """
        for source in (source_code,):
            assert_kernel_only_refusal(CudaCodeGen, source)

    def test_ray_stage_parameter_semantics_are_refused_as_stages(self):
        """CUDA has no graphics or ray-tracing pipeline, so each program is refused."""
        invalid_type = """
        shader InvalidCudaRayBuiltinType {
            ray_generation {
                void main(float launch @ gl_LaunchIDEXT) {
                }
            }
        }
        """
        invalid_stage = """
        shader InvalidCudaRayBuiltinStage {
            fragment {
                void main(uvec3 launch @ gl_LaunchIDEXT) {
                }
            }
        }
        """
        duplicate = """
        shader DuplicateCudaRayBuiltin {
            ray_generation {
                void main(
                    uvec3 launch @ gl_LaunchIDEXT,
                    uvec3 launchAgain @ SV_DispatchRaysIndex
                ) {
                }
            }
        }
        """
        for source in (
            invalid_type,
            invalid_stage,
            duplicate,
        ):
            assert_kernel_only_refusal(CudaCodeGen, source)

    def test_ray_query_methods_lower_to_cuda_hooks(self):
        source_code = """
        void queryRay(RayQuery query) {
            bool active = query.Proceed();
        }
        """

        cuda_code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

        assert "struct CglRayQuery" in cuda_code
        assert "__device__ void queryRay(CglRayQuery query)" in cuda_code
        assert "__device__ inline bool cgl_ray_query_proceed" in cuda_code
        assert "bool active = cgl_ray_query_proceed(query);" in cuda_code

    def test_mesh_function_stage_qualifier_is_refused(self):
        ast = ShaderNode(
            name="QualifiedCudaMeshStage",
            execution_model=ExecutionModel.GRAPHICS_PIPELINE,
            functions=[
                FunctionNode(
                    name="main",
                    return_type=PrimitiveType("void"),
                    parameters=[],
                    body=BlockNode([]),
                    attributes=[
                        AttributeNode("outputtopology", [IdentifierNode("line")]),
                        AttributeNode("max_vertices", [2]),
                        AttributeNode("max_primitives", [1]),
                    ],
                    qualifiers=[ShaderStage.MESH],
                )
            ],
        )

        with pytest.raises(StageUnsupportedError) as raised:

            CudaCodeGen().generate(ast)

        assert raised.value.stages == ("mesh",)

    def test_compute_stage_local_helper_functions_emit_before_kernel(self):
        source_code = """
        shader TestShader {
            compute {
                float scale(float value) {
                    return value * 2.0f;
                }

                void main() {
                    float y = scale(3.0f);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        assert len(next(iter(ast.stages.values())).local_functions) == 1

        cuda_code = CudaCodeGen().generate(ast)

        helper_signature = "__device__ float scale(float value)"
        kernel_signature = "__global__ void compute_main()"
        assert helper_signature in cuda_code
        assert kernel_signature in cuda_code
        assert cuda_code.index(helper_signature) < cuda_code.index(kernel_signature)
        assert "float y = scale(3.0f);" in cuda_code

    def test_user_defined_mix_function_is_not_lowered_to_cuda_builtin(self):
        source_code = """
        shader TestShader {
            compute {
                float mix(float x, float y, float t) {
                    return x + y + t;
                }

                void main() {
                    float adjusted = mix(0.0f, 1.0f, 0.25f);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "__device__ float mix(float x, float y, float t)" in cuda_code
        assert "float adjusted = mix(0.0f, 1.0f, 0.25f);" in cuda_code
        assert "float adjusted = lerp(0.0, 1.0, 0.25);" not in cuda_code
        assert "float adjusted = lerp(0.0f, 1.0f, 0.25f);" not in cuda_code

    def test_user_defined_lerp_function_is_not_lowered_to_cuda_builtin(self):
        source_code = """
        shader TestShader {
            compute {
                float lerp(float x, float y, float t) {
                    return x + y + t;
                }

                void main() {
                    float adjusted = lerp(0.0f, 1.0f, 0.25f);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "__device__ float lerp(float x, float y, float t)" in cuda_code
        assert "float adjusted = lerp(0.0f, 1.0f, 0.25f);" in cuda_code
        assert "float adjusted = (0.0 + ((1.0 - 0.0) * 0.25));" not in cuda_code
        assert "float adjusted = (0.0f + ((1.0f - 0.0f) * 0.25f));" not in cuda_code

    def test_user_defined_builtin_name_result_type_is_not_reinferred_as_cuda_builtin(
        self,
    ):
        source_code = """
        shader TestShader {
            compute {
                float mix(vec3 x, vec3 y, float t) {
                    return x.x + y.x + t;
                }

                float fma(vec3 x, vec3 y, vec3 z) {
                    return x.x + y.x + z.x;
                }

                void main() {
                    vec3 a = vec3(1.0f, 2.0f, 3.0f);
                    vec3 b = vec3(4.0f, 5.0f, 6.0f);
                    vec3 c = vec3(7.0f, 8.0f, 9.0f);
                    float wrappedMix = fract(mix(a, b, 0.25f));
                    float wrappedFma = fract(fma(a, b, c));
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "__device__ float mix(float3 x, float3 y, float t)" in cuda_code
        assert "__device__ float fma_fn(float3 x, float3 y, float3 z)" in cuda_code
        assert "float wrappedMix = cgl_fract_float(mix(a, b, 0.25f));" in cuda_code
        assert "float wrappedFma = cgl_fract_float(fma_fn(a, b, c));" in cuda_code
        assert "float wrappedMix = cgl_float3_fract(mix(a, b, 0.25));" not in cuda_code
        assert "float wrappedMix = cgl_float3_fract(mix(a, b, 0.25f));" not in cuda_code
        assert "float wrappedFma = cgl_float3_fract(fma(a, b, c));" not in cuda_code
        assert (
            "cgl_float3_fma_float3_xyz_float3_xyz_float3_xyz(a, b, c)" not in cuda_code
        )

    def test_user_defined_fma_and_mad_functions_are_not_lowered_to_cuda_builtins(
        self,
    ):
        source_code = """
        shader TestShader {
            compute {
                float fma(float x, float y, float z) {
                    return x + y + z;
                }

                float mad(float x, float y, float z) {
                    return x - y + z;
                }

                void main() {
                    float fused = fma(1.0f, 2.0f, 3.0f);
                    float multiplyAdd = mad(1.0f, 2.0f, 3.0f);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        # fma is a CUDA math function, so the user function is renamed (issue #3326).
        assert "__device__ float fma_fn(float x, float y, float z)" in cuda_code
        assert "__device__ float mad(float x, float y, float z)" in cuda_code
        assert "float fused = fma_fn(1.0f, 2.0f, 3.0f);" in cuda_code
        assert "float multiplyAdd = mad(1.0f, 2.0f, 3.0f);" in cuda_code
        assert "float fused = fmaf(1.0, 2.0, 3.0);" not in cuda_code
        assert "float fused = fmaf(1.0f, 2.0f, 3.0f);" not in cuda_code
        assert "float multiplyAdd = fmaf(1.0, 2.0, 3.0);" not in cuda_code
        assert "float multiplyAdd = fmaf(1.0f, 2.0f, 3.0f);" not in cuda_code

    def test_type_conversion(self):
        codegen = CudaCodeGen()

        assert codegen.convert_crossgl_type_to_cuda("i32") == "int"
        assert codegen.convert_crossgl_type_to_cuda("f32") == "float"
        assert codegen.convert_crossgl_type_to_cuda("f64") == "double"
        assert codegen.convert_crossgl_type_to_cuda("bool") == "bool"
        assert codegen.convert_crossgl_type_to_cuda("string") == "const char*"
        assert codegen.convert_crossgl_type_to_cuda("void") == "void"
        assert (
            codegen.convert_crossgl_type_to_cuda("sampler2D") == "cudaTextureObject_t"
        )
        assert (
            codegen.convert_crossgl_type_to_cuda("Texture2D") == "cudaTextureObject_t"
        )
        assert (
            codegen.convert_crossgl_type_to_cuda("StructuredBuffer<float4>")
            == "const float4*"
        )
        assert (
            codegen.convert_crossgl_type_to_cuda("RWStructuredBuffer<uint>") == "uint*"
        )
        assert (
            codegen.convert_crossgl_type_to_cuda("AppendStructuredBuffer<float4>")
            == "float4*"
        )
        assert (
            codegen.convert_crossgl_type_to_cuda("ConsumeStructuredBuffer<uint>")
            == "const uint*"
        )
        assert (
            codegen.convert_crossgl_type_to_cuda("ByteAddressBuffer")
            == "const unsigned char*"
        )
        assert (
            codegen.convert_crossgl_type_to_cuda("RWByteAddressBuffer")
            == "unsigned char*"
        )
        assert (
            codegen.convert_crossgl_type_to_cuda("Texture2D<float4>")
            == "cudaTextureObject_t"
        )
        assert (
            codegen.convert_crossgl_type_to_cuda("array<Texture2D, 2>")
            == "cudaTextureObject_t[2]"
        )

        assert codegen.convert_crossgl_type_to_cuda("vec2<f32>") == "float2"
        assert codegen.convert_crossgl_type_to_cuda("vec3<f32>") == "float3"
        assert codegen.convert_crossgl_type_to_cuda("vec4<f32>") == "float4"
        assert codegen.convert_crossgl_type_to_cuda("vec2<f64>") == "double2"
        assert codegen.convert_crossgl_type_to_cuda("dvec3") == "double3"
        assert codegen.convert_crossgl_type_to_cuda("vec2<i32>") == "int2"
        assert codegen.convert_crossgl_type_to_cuda("bvec2") == "uchar2"
        assert codegen.convert_crossgl_type_to_cuda("vec2<bool>") == "uchar2"
        assert codegen.convert_crossgl_type_to_cuda("bool3") == "uchar3"
        assert codegen.convert_crossgl_type_to_cuda("mat3x4") == "float3x4"
        assert codegen.convert_crossgl_type_to_cuda("dmat4x3") == "double4x3"

    def test_function_conversion(self):
        codegen = CudaCodeGen()

        assert codegen.convert_builtin_function("sqrt") == "sqrtf"
        assert codegen.convert_builtin_function("pow") == "powf"
        assert codegen.convert_builtin_function("sin") == "sinf"
        assert codegen.convert_builtin_function("cos") == "cosf"
        assert codegen.convert_builtin_function("asin") == "asinf"
        assert codegen.convert_builtin_function("atan2") == "atan2f"
        assert codegen.convert_builtin_function("exp2") == "exp2f"
        assert codegen.convert_builtin_function("log2") == "log2f"
        assert codegen.convert_builtin_function("inversesqrt") == "rsqrtf"
        assert codegen.convert_builtin_function("inverseSqrt") == "rsqrtf"
        assert codegen.convert_builtin_function("rsqrt") == "rsqrtf"
        assert codegen.convert_builtin_function("fma") == "fmaf"
        assert codegen.convert_builtin_function("mad") == "fmaf"
        assert codegen.convert_builtin_function("round") == "roundf"
        assert codegen.convert_builtin_function("trunc") == "truncf"
        assert codegen.convert_builtin_function("mod") == "fmodf"
        assert codegen.convert_builtin_function("mix") == "lerp"

        assert codegen.convert_builtin_function("vec2") == "make_float2"
        assert codegen.convert_builtin_function("vec3") == "make_float3"
        assert codegen.convert_builtin_function("vec4") == "make_float4"
        assert codegen.convert_builtin_function("vec2<f32>") == "make_float2"
        assert codegen.convert_builtin_function("vec3<f32>") == "make_float3"
        assert codegen.convert_builtin_function("vec4<f32>") == "make_float4"
        assert codegen.convert_builtin_function("dvec2") == "make_double2"
        assert codegen.convert_builtin_function("vec3<f64>") == "make_double3"
        assert codegen.convert_builtin_function("ivec3") == "make_int3"
        assert codegen.convert_builtin_function("uvec4") == "make_uint4"
        assert codegen.convert_builtin_function("bvec2") == "make_uchar2"
        assert codegen.convert_builtin_function("vec2<bool>") == "make_uchar2"
        assert codegen.convert_builtin_function("bool3") == "make_uchar3"
        assert codegen.convert_builtin_function("mat3x4") == "float3x4"
        assert codegen.convert_builtin_function("dmat2") == "double2x2"

        assert codegen.convert_builtin_function("atomicAdd") == "atomicAdd"
        assert codegen.convert_builtin_function("atomicExchange") == "atomicExch"
        assert codegen.convert_builtin_function("atomicInc") == "atomicInc"
        assert codegen.convert_builtin_function("atomicDec") == "atomicDec"

        assert codegen.convert_builtin_function("barrier") == "__syncthreads"
        assert (
            codegen.convert_builtin_function("groupMemoryBarrier")
            == "__threadfence_block"
        )
        assert codegen.convert_builtin_function("memoryBarrier") == "__threadfence"
        assert (
            codegen.convert_builtin_function("memoryBarrierShared")
            == "__threadfence_block"
        )
        assert (
            codegen.convert_builtin_function("memoryBarrierBuffer") == "__threadfence"
        )
        assert codegen.convert_builtin_function("memoryBarrierImage") == "__threadfence"
        assert codegen.convert_builtin_function("allMemoryBarrier") == "__threadfence"
        assert (
            codegen.convert_builtin_function("deviceMemoryBarrier") == "__threadfence"
        )
        assert codegen.convert_builtin_function("workgroupBarrier") == "__syncthreads"

        assert codegen.convert_builtin_function("texture") == "tex2D"
        assert codegen.convert_builtin_function("textureLod") == "tex2DLod"
        assert codegen.convert_builtin_function("textureGrad") == "tex2DGrad"

    def test_lambda_call_emits_cuda_device_lambda(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    int scale = 2;
                    let mapped = map(values, lambda(x, { prepare(x); return (x + 1); }));
                    let folded = fold(values, 0, lambda(int acc, int x, (acc + x)));
                    let generic = map(values, lambda(Result<i32, i32> value, { return value; }));
                    let tupled = map(values, lambda((i32, i32) pair, { return pair; }));
                    let always = lambda(true);
                }
            }
        }
        """

        ast = Parser(Lexer(source_code).tokens).parse()
        cuda_code = CudaCodeGen().generate(ast)

        assert (
            "map(values, [&] __device__ (auto x) "
            "{ prepare(x); return (x + 1); })" in cuda_code
        )
        assert (
            "fold(values, 0, [&] __device__ (int acc, int x) "
            "{ return (acc + x); })" in cuda_code
        )
        assert "map(values, [&] __device__ (auto value) { return value; })" in cuda_code
        assert "map(values, [&] __device__ (auto pair) { return pair; })" in cuda_code
        assert "[&] __device__ () { return true; }" in cuda_code
        assert "lambda(" not in cuda_code

    def test_synchronization_functions_emit_cuda_intrinsics(self, tmp_path):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    barrier();
                    groupMemoryBarrier();
                    memoryBarrier();
                    memoryBarrierShared();
                    memoryBarrierBuffer();
                    memoryBarrierImage();
                    allMemoryBarrier();
                    deviceMemoryBarrier();
                    workgroupBarrier();
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "__syncthreads();" in cuda_code
        assert cuda_code.count("__syncthreads();") == 2
        assert cuda_code.count("__threadfence();") == 5
        # The groupMemoryBarrier right after barrier() merges into its __syncthreads(), which already orders all
        # memory for the block; the memoryBarrierShared between device fences stays a block fence.
        assert cuda_code.count("__threadfence_block();") == 1
        assert "barrier();" not in cuda_code
        assert "groupMemoryBarrier();" not in cuda_code
        assert "memoryBarrier();" not in cuda_code
        assert "memoryBarrierShared();" not in cuda_code
        assert "memoryBarrierBuffer();" not in cuda_code
        assert "memoryBarrierImage();" not in cuda_code
        assert "allMemoryBarrier();" not in cuda_code
        assert "deviceMemoryBarrier();" not in cuda_code
        assert "workgroupBarrier();" not in cuda_code
        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_workgroup_execution_barrier_emits_syncthreads(self):
        source_code = """
        shader CudaExecutionBarrier {
            compute {
                void main() {
                    workgroupExecutionBarrier();
                }
            }
        }
        """

        cuda_code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

        assert "__syncthreads();" in cuda_code
        assert "workgroupExecutionBarrier();" not in cuda_code

    def test_wave_intrinsics_lower_to_cuda_subgroup_helpers(self):
        source_code = """
        shader CudaWaveShader {
            compute {
                void main() {
                    uint lane = WaveGetLaneIndex();
                    uint count = WaveGetLaneCount();
                    bool first = WaveIsFirstLane();
                    uint sumValue = WaveActiveSum(lane);
                    bool anyLane = WaveActiveAnyTrue(sumValue > 0u);
                    uvec4 ballot = WaveActiveBallot(anyLane);
                    uint broadcast = WaveReadLaneAt(sumValue, 0u);
                }
            }
        }
        """

        cuda_code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

        lane_index = (
            "((threadIdx.z * blockDim.y * blockDim.x + "
            "threadIdx.y * blockDim.x + threadIdx.x) & (warpSize - 1))"
        )
        assert f"uint lane = {lane_index};" in cuda_code
        assert "uint count = warpSize;" in cuda_code
        assert (
            f"bool first = (static_cast<int>({lane_index}) == (__ffs(__activemask()) - 1));"
            in cuda_code
        )
        assert (
            "__device__ inline uint cgl_cuda_wave_active_sum_uint_uint(uint value)"
            in cuda_code
        )
        assert "__shfl_sync(active, value, static_cast<int>(source))" in cuda_code
        assert "uint sumValue = cgl_cuda_wave_active_sum_uint_uint(lane);" in cuda_code
        assert (
            "bool anyLane = "
            "cgl_cuda_wave_active_any_true_bool_bool((sumValue > 0u));" in cuda_code
        )
        assert "(__any_sync(active, predicate) != 0)" in cuda_code
        assert (
            "uint4 ballot = cgl_cuda_wave_active_ballot_uint4_bool(anyLane);"
            in cuda_code
        )
        assert "__ballot_sync(active, predicate)" in cuda_code
        assert (
            "uint broadcast = cgl_cuda_wave_read_lane_at_uint_uint_uint(sumValue, 0u);"
            in cuda_code
        )
        assert "__shfl_sync(active, value, static_cast<int>(lane))" in (cuda_code)
        assert "WaveOpNode(" not in cuda_code
        assert "Unsupported CUDA wave intrinsic" not in cuda_code

    def test_wave_lane_index_uses_cuda_linear_thread_id_for_multidimensional_blocks(
        self,
    ):
        source_code = """
        shader CudaMultidimensionalWaveLane {
            compute {
                void main() @numthreads(8, 4, 1) {
                    uint lane = WaveGetLaneIndex();
                    bool first = WaveIsFirstLane();
                    uint prefix = WavePrefixCountBits(first);
                    uint quad = QuadReadLaneAt(lane, 1u);
                }
            }
        }
        """

        cuda_code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())
        lane_index = (
            "((threadIdx.z * blockDim.y * blockDim.x + "
            "threadIdx.y * blockDim.x + threadIdx.x) & (warpSize - 1))"
        )

        assert f"uint lane = {lane_index};" in cuda_code
        assert (
            f"bool first = (static_cast<int>({lane_index}) == (__ffs(__activemask()) - 1));"
            in cuda_code
        )
        assert f"uint lane_index = {lane_index};" in cuda_code
        assert "uint lane = (threadIdx.x & (warpSize - 1));" not in cuda_code
        assert "uint lane_index = (threadIdx.x & (warpSize - 1));" not in cuda_code
        assert "bool first = ((threadIdx.x & (warpSize - 1)) == 0);" not in cuda_code

    def test_wave_match_count_quad_and_multi_prefix_lower_to_cuda_helpers(self):
        source_code = """
        shader CudaWaveExtended {
            compute {
                void main() {
                    uint lane = WaveGetLaneIndex();
                    bool equal = WaveActiveAllEqual(lane);
                    uint bitCount = WaveActiveCountBits(equal);
                    uint prefixCount = WavePrefixCountBits(equal);
                    uvec4 mask = WaveMatch(lane);
                    uint quadLane = QuadReadLaneAt(lane, 1u);
                    uint quadX = QuadReadAcrossX(lane);
                    uint quadY = QuadReadAcrossY(lane);
                    uint quadDiagonal = QuadReadAcrossDiagonal(lane);
                    uint sum = WaveMultiPrefixSum(lane, mask);
                    uint product = WaveMultiPrefixProduct(lane + 1u, mask);
                    uint count = WaveMultiPrefixCountBits(equal, mask);
                    uint bitAnd = WaveMultiPrefixBitAnd(product, mask);
                    uint bitOr = WaveMultiPrefixBitOr(bitAnd, mask);
                    uint bitXor = WaveMultiPrefixBitXor(bitOr, mask);
                }
            }
        }
        """

        cuda_code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

        assert "cgl_cuda_wave_active_all_equal_bool_uint(lane)" in cuda_code
        assert "cgl_cuda_wave_active_count_bits_uint_bool(equal)" in cuda_code
        assert "cgl_cuda_wave_prefix_count_bits_uint_bool(equal)" in cuda_code
        assert "cgl_cuda_wave_match_uint4_uint(lane)" in cuda_code
        assert "matching |= 1u << candidate;" in cuda_code
        assert "cgl_cuda_quad_read_lane_at_uint_uint_uint(lane, 1u)" in cuda_code
        assert "cgl_cuda_quad_read_across_x_uint_uint(lane)" in cuda_code
        assert "cgl_cuda_quad_read_across_y_uint_uint(lane)" in cuda_code
        assert "cgl_cuda_quad_read_across_diagonal_uint_uint(lane)" in cuda_code
        assert "__shfl_xor_sync(active, value, 1)" in cuda_code
        assert "cgl_cuda_wave_multi_prefix_sum_uint_uint_uint4(lane, mask)" in cuda_code
        assert "unsigned int partition = mask.x & active;" in cuda_code
        assert (
            "cgl_cuda_wave_multi_prefix_product_uint_uint_uint4((lane + 1u), mask)"
            in cuda_code
        )
        assert (
            "cgl_cuda_wave_multi_prefix_count_bits_uint_bool_uint4(equal, mask)"
            in cuda_code
        )
        assert "cgl_cuda_wave_multi_prefix_bit_and_uint_uint_uint4(product, mask)" in (
            cuda_code
        )
        assert "cgl_cuda_wave_multi_prefix_bit_or_uint_uint_uint4(bitAnd, mask)" in (
            cuda_code
        )
        assert "cgl_cuda_wave_multi_prefix_bit_xor_uint_uint_uint4(bitOr, mask)" in (
            cuda_code
        )
        assert "Unsupported CUDA wave intrinsic" not in cuda_code

    def test_wave_intrinsic_type_gaps_emit_cuda_diagnostics(self):
        source_code = """
        shader CudaWaveDiagnostics {
            compute {
                void main() {
                    float scalar = 1.0;
                    vec2 pair = vec2(1.0, 2.0);
                    float bitwiseFloat = WaveActiveBitAnd(scalar);
                    uint count = WaveActiveCountBits(1u);
                    uint badMask = WaveMultiPrefixSum(1u, 7u);
                    vec2 vectorSum = WaveActiveSum(pair);
                }
            }
        }
        """

        cuda_code, _ = cuda_partial_output(
            CudaCodeGen().generate, Parser(Lexer(source_code).tokens).parse()
        )

        assert (
            "float bitwiseFloat = /* unsupported CUDA wave intrinsic "
            "WaveActiveBitAnd: requires integer scalar input */ 0.0f;" in cuda_code
        )
        assert (
            "uint count = /* unsupported CUDA wave intrinsic "
            "WaveActiveCountBits: requires bool predicate input */ 0u;" in cuda_code
        )
        assert (
            "uint badMask = /* unsupported CUDA wave intrinsic "
            "WaveMultiPrefixSum: requires uvec4 partition mask */ 0u;" in cuda_code
        )
        assert (
            "float2 vectorSum = /* unsupported CUDA wave intrinsic "
            "WaveActiveSum: requires scalar input */ make_float2(0.0f, 0.0f);"
            in cuda_code
        )

    def test_direct_wave_ir_node_lowers_to_cuda_helper(self):
        codegen = CudaCodeGen()

        generated_expr = codegen.visit(
            WaveOpNode("WaveActiveSum", [LiteralNode(1, PrimitiveType("uint"))])
        )

        assert generated_expr == "cgl_cuda_wave_active_sum_uint_uint(1u)"
        assert "cgl_cuda_wave_active_sum_uint_uint" in codegen.helper_functions

    def test_wave_intrinsic_helpers_compile_with_nvcc_if_available(self, tmp_path):
        """Smoke compile generated CUDA wave helpers when nvcc is available."""
        source_code = """
        uint waveHelpers(uint lane, bool active, uvec4 mask) {
            uint sumValue = WaveActiveSum(lane);
            bool anyLane = WaveActiveAnyTrue(active);
            uvec4 matched = WaveMatch(sumValue);
            uint multi = WaveMultiPrefixSum(sumValue, mask);
            uint quad = QuadReadLaneAt(multi, 1u);
            return WaveReadLaneAt(quad, 0u);
        }
        """

        cuda_code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

        assert "cgl_cuda_wave_active_sum_uint_uint(lane)" in cuda_code
        assert "cgl_cuda_wave_match_uint4_uint(sumValue)" in cuda_code
        assert "cgl_cuda_wave_multi_prefix_sum_uint_uint_uint4(sumValue, mask)" in (
            cuda_code
        )
        assert "cgl_cuda_quad_read_lane_at_uint_uint_uint(multi, 1u)" in cuda_code
        assert "cgl_cuda_wave_read_lane_at_uint_uint_uint(quad, 0u)" in cuda_code
        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_user_defined_synchronization_names_are_not_lowered(self):
        source_code = """
        shader SynchronizationShadowing {
            compute {
                void barrier() {
                    return;
                }

                void memoryBarrier() {
                    return;
                }

                void workgroupBarrier() {
                    return;
                }

                void groupMemoryBarrier() {
                    return;
                }

                void memoryBarrierShared() {
                    return;
                }

                void memoryBarrierBuffer() {
                    return;
                }

                void memoryBarrierImage() {
                    return;
                }

                void allMemoryBarrier() {
                    return;
                }

                void deviceMemoryBarrier() {
                    return;
                }

                void main() {
                    barrier();
                    memoryBarrier();
                    workgroupBarrier();
                    groupMemoryBarrier();
                    memoryBarrierShared();
                    memoryBarrierBuffer();
                    memoryBarrierImage();
                    allMemoryBarrier();
                    deviceMemoryBarrier();
                }
            }
        }
        """

        ast = Parser(Lexer(source_code).tokens).parse()
        cuda_code = CudaCodeGen().generate(ast)

        assert "void barrier()" in cuda_code
        assert "void memoryBarrier()" in cuda_code
        assert "void workgroupBarrier()" in cuda_code
        assert "void groupMemoryBarrier()" in cuda_code
        assert "void memoryBarrierShared()" in cuda_code
        assert "void memoryBarrierBuffer()" in cuda_code
        assert "void memoryBarrierImage()" in cuda_code
        assert "void allMemoryBarrier()" in cuda_code
        assert "void deviceMemoryBarrier()" in cuda_code
        assert "barrier();" in cuda_code
        assert "memoryBarrier();" in cuda_code
        assert "workgroupBarrier();" in cuda_code
        assert "groupMemoryBarrier();" in cuda_code
        assert "memoryBarrierShared();" in cuda_code
        assert "memoryBarrierBuffer();" in cuda_code
        assert "memoryBarrierImage();" in cuda_code
        assert "allMemoryBarrier();" in cuda_code
        assert "deviceMemoryBarrier();" in cuda_code
        assert "__syncthreads();" not in cuda_code
        assert "__threadfence();" not in cuda_code
        assert "__threadfence_block();" not in cuda_code

    @pytest.mark.parametrize(
        "builtin",
        [
            "barrier",
            "groupMemoryBarrier",
            "memoryBarrier",
            "memoryBarrierShared",
            "memoryBarrierBuffer",
            "memoryBarrierImage",
            "allMemoryBarrier",
            "deviceMemoryBarrier",
            "workgroupBarrier",
            "workgroupExecutionBarrier",
        ],
    )
    def test_synchronization_builtins_reject_arguments(self, builtin):
        source_code = f"""
        shader BadSynchronizationBuiltinArgs {{
            compute {{
                void main() {{
                    {builtin}(1);
                }}
            }}
        }}
        """

        ast = Parser(Lexer(source_code).tokens).parse()

        with pytest.raises(
            ValueError,
            match=rf"CUDA synchronization builtin '{builtin}' requires 0 argument",
        ):
            CudaCodeGen().generate(ast)

    def test_direct_shfl_down_sync_lowers_to_guarded_cuda_helper(self):
        source_code = """
        shader CudaDirectShuffle {
            compute {
                void main() {
                    float partial = 1.0;
                    float reduced = __shfl_down_sync(0xFFFFFFFF, partial, 16);
                }
            }
        }
        """

        cuda_code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

        assert (
            "__device__ inline float "
            "cgl_cuda_shfl_down_sync_float(unsigned int mask, float value, "
            "unsigned int delta)" in cuda_code
        )
        assert "#if defined(__CUDA_ARCH__)" in cuda_code
        assert "return __shfl_down_sync(mask, value, delta);" in cuda_code
        assert (
            "float reduced = cgl_cuda_shfl_down_sync_float"
            "(4294967295u, partial, 16);" in cuda_code
        )

    def test_direct_shfl_down_sync_width_lowers_to_guarded_cuda_helper(self):
        # NVIDIA documents __shfl_down_sync with optional width=warpSize.
        # Source: https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#warp-shuffle-functions
        source_code = """
        shader CudaDirectShuffleWidth {
            compute {
                void main() {
                    uint partial = 7u;
                    uint reduced = __shfl_down_sync(0xffffffff, partial, 1, 32);
                }
            }
        }
        """

        cuda_code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

        assert (
            "__device__ inline uint "
            "cgl_cuda_shfl_down_sync_width_uint(unsigned int mask, "
            "uint value, unsigned int delta, int width)" in cuda_code
        )
        assert "return __shfl_down_sync(mask, value, delta, width);" in cuda_code
        assert "(void)width;" in cuda_code
        assert (
            "uint reduced = cgl_cuda_shfl_down_sync_width_uint"
            "(4294967295u, partial, 1, 32);" in cuda_code
        )

    def test_direct_shfl_down_sync_rejects_invalid_arity(self):
        source_code = """
        shader CudaBadDirectShuffle {
            compute {
                void main() {
                    uint partial = __shfl_down_sync(0xffffffff, 1u);
                }
            }
        }
        """

        ast = Parser(Lexer(source_code).tokens).parse()

        with pytest.raises(
            ValueError,
            match=r"CUDA warp sync builtin __shfl_down_sync requires 3 or 4 "
            r"arguments, got 2",
        ):
            CudaCodeGen().generate(ast)

    def test_shared_memory_synchronization_helper_lowers_to_cuda(self, tmp_path):
        source_code = """
        shader SharedSynchronizationHelper {
            compute {
                void synchronizeTile() {
                    shared float tile[32];
                    tile[gl_LocalInvocationID.x] = 0.0f;
                    barrier();
                    memoryBarrierShared();
                }

                void main() {
                    synchronizeTile();
                }
            }
        }
        """

        ast = Parser(Lexer(source_code).tokens).parse()
        cuda_code = CudaCodeGen().generate(ast)

        helper_signature = "__device__ void synchronizeTile()"
        kernel_signature = "__global__ void compute_main()"
        assert helper_signature in cuda_code
        assert kernel_signature in cuda_code
        assert cuda_code.index(helper_signature) < cuda_code.index(kernel_signature)
        assert "__shared__ float tile[32];" in cuda_code
        assert "tile[threadIdx.x] = 0.0f;" in cuda_code
        # memoryBarrierShared right after barrier() adds nothing to __syncthreads() and merges into it.
        assert cuda_code.count("__syncthreads();") == 1
        assert "__threadfence_block();" not in cuda_code
        assert "synchronizeTile();" in cuda_code
        assert "__syncthreads(1)" not in cuda_code
        assert "memoryBarrierShared();" not in cuda_code
        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_builtin_invocation_ids_emit_cuda_names(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    int lx = gl_LocalInvocationID.x;
                    int gx = gl_GlobalInvocationID.x;
                    ivec2 globalXY = ivec2(gl_GlobalInvocationID.xy);
                    uvec2 groupXY = gl_WorkGroupID.xy;
                    int wy = gl_WorkGroupID.y;
                    int bz = gl_WorkGroupSize.z;
                    int nz = gl_NumWorkGroups.z;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "int lx = threadIdx.x;" in cuda_code
        assert "int gx = (blockIdx.x * blockDim.x + threadIdx.x);" in cuda_code
        assert (
            "int2 globalXY = make_int2("
            "(blockIdx.x * blockDim.x + threadIdx.x), "
            "(blockIdx.y * blockDim.y + threadIdx.y));"
        ) in cuda_code
        assert "uint2 groupXY = make_uint2(blockIdx.x, blockIdx.y);" in cuda_code
        assert "int wy = blockIdx.y;" in cuda_code
        assert "int bz = blockDim.z;" in cuda_code
        assert "int nz = gridDim.z;" in cuda_code
        assert "int3 threadIdx =" not in cuda_code
        assert "int3 blockIdx =" not in cuda_code
        assert "int3 blockDim =" not in cuda_code
        assert "int3 gridDim =" not in cuda_code
        assert "gl_LocalInvocationID" not in cuda_code
        assert "gl_GlobalInvocationID" not in cuda_code
        assert "gl_WorkGroupID" not in cuda_code
        assert "gl_WorkGroupSize" not in cuda_code
        assert "gl_NumWorkGroups" not in cuda_code
        assert ".xy" not in cuda_code

    def test_compute_builtin_names_shadowed_by_user_symbols_are_not_lowered(self):
        source_code = """
        shader TestShader {
            compute {
                uint readX(uvec3 gl_GlobalInvocationID) {
                    return gl_GlobalInvocationID.x;
                }

                void main() {
                    vec3 gl_GlobalInvocationID = vec3(1.25f, 2.5f, 3.75f);
                    float x = gl_GlobalInvocationID.x;
                    vec2 xy = gl_GlobalInvocationID.xy;
                    vec3 wrapped = fract(gl_GlobalInvocationID);

                    uvec3 SV_DispatchThreadID = uvec3(4u, 5u, 6u);
                    uvec2 dispatchXY = uvec2(SV_DispatchThreadID.xy);
                    uint paramX = readX(SV_DispatchThreadID);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "__device__ uint readX(uint3 gl_GlobalInvocationID)" in cuda_code
        assert "return gl_GlobalInvocationID.x;" in cuda_code
        assert (
            "float3 gl_GlobalInvocationID = make_float3(1.25f, 2.5f, 3.75f);"
            in cuda_code
        )
        assert "float x = gl_GlobalInvocationID.x;" in cuda_code
        assert (
            "float2 xy = make_float2(gl_GlobalInvocationID.x, "
            "gl_GlobalInvocationID.y);" in cuda_code
        )
        assert "float3 wrapped = cgl_float3_fract(gl_GlobalInvocationID);" in cuda_code
        assert "uint3 SV_DispatchThreadID = make_uint3(4u, 5u, 6u);" in cuda_code
        assert (
            "uint2 dispatchXY = make_uint2(SV_DispatchThreadID.x, "
            "SV_DispatchThreadID.y);" in cuda_code
        )
        assert "uint paramX = readX(SV_DispatchThreadID);" in cuda_code
        assert "threadIdx" not in cuda_code
        assert "blockIdx" not in cuda_code

    def test_hlsl_compute_builtin_parameters_lower_to_cuda_expressions(self):
        source_code = """
        shader TestShader {
            compute {
                void main(
                    uvec3 dispatchId @ SV_DispatchThreadID,
                    uvec3 groupId @ SV_GroupID
                ) {
                    uvec3 full = dispatchId;
                    uint gy = dispatchId.y;
                    uint bx = groupId.x;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert 'extern "C" __global__ void compute_main()' in cuda_code
        assert "uint3 dispatchId" not in cuda_code
        assert "uint3 groupId" not in cuda_code
        assert (
            "uint3 full = make_uint3((blockIdx.x * blockDim.x + threadIdx.x), "
            "(blockIdx.y * blockDim.y + threadIdx.y), "
            "(blockIdx.z * blockDim.z + threadIdx.z));"
        ) in cuda_code
        assert "uint gy = (blockIdx.y * blockDim.y + threadIdx.y);" in cuda_code
        assert "uint bx = blockIdx.x;" in cuda_code
        assert "SV_DispatchThreadID" not in cuda_code
        assert "SV_GroupID" not in cuda_code

    def test_stage_input_global_invocation_id_reads_as_cuda_builtin(self):
        # CrossGL #4193: the SPIR-V importer writes a compute shader's
        # gl_GlobalInvocationID as a stage-scope @input variable. CUDA has no
        # such global, so the variable must not be declared as a host global
        # and its reads must lower to the built-in expression.
        source_code = """
        shader main {
            struct B0 {
                float fin[];
            };
            RWStructuredBuffer<B0> b0 @set(0) @binding(0);
            compute {
                layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
                uint3 gl_GlobalInvocationID @input @gl_GlobalInvocationID;
                void main() {
                    uint i;
                    i = gl_GlobalInvocationID[0];
                    b0[0].fin[i] = b0[0].fin[i] * 2.0;
                    return;
                }
            }
        }
        """

        cuda_code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

        assert "uint3 gl_GlobalInvocationID;" not in cuda_code
        assert "gl_GlobalInvocationID" not in cuda_code
        assert "i = (blockIdx.x * blockDim.x + threadIdx.x);" in cuda_code
        assert "make_uint3(" not in cuda_code.split("compute_main()")[1]
        assert "b0[0].fin[i] = (b0[0].fin[i] * 2.0f);" in cuda_code

    def test_compute_builtin_constant_subscripts_read_components(self):
        # A uint3 built-in has no subscript operator, so a constant subscript
        # reads the matching component instead of emitting make_uint3(...)[0].
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    uint a = gl_GlobalInvocationID[0];
                    uint b = gl_GlobalInvocationID[1];
                    uint c = gl_GlobalInvocationID[2];
                    uint d = gl_LocalInvocationID[2];
                    uint3 g = gl_GlobalInvocationID;
                }
            }
        }
        """

        cuda_code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

        assert "uint a = (blockIdx.x * blockDim.x + threadIdx.x);" in cuda_code
        assert "uint b = (blockIdx.y * blockDim.y + threadIdx.y);" in cuda_code
        assert "uint c = (blockIdx.z * blockDim.z + threadIdx.z);" in cuda_code
        assert "uint d = threadIdx.z;" in cuda_code
        assert (
            "uint3 g = make_uint3((blockIdx.x * blockDim.x + threadIdx.x), "
            "(blockIdx.y * blockDim.y + threadIdx.y), "
            "(blockIdx.z * blockDim.z + threadIdx.z));"
        ) in cuda_code
        assert ")[0]" not in cuda_code
        assert ")[1]" not in cuda_code
        assert ")[2]" not in cuda_code

    def test_compute_builtin_subscripts_read_runtime_index_and_refuse_writes(self):
        runtime_index_source = """
        shader TestShader {
            compute {
                void main(uint i) {
                    uint a = gl_GlobalInvocationID[i];
                }
            }
        }
        """
        code = CudaCodeGen().generate(
            Parser(Lexer(runtime_index_source).tokens).parse()
        )
        assert (
            "cgl_builtin_component(i, (blockIdx.x * blockDim.x + threadIdx.x), "
            "(blockIdx.y * blockDim.y + threadIdx.y), "
            "(blockIdx.z * blockDim.z + threadIdx.z))"
        ) in code

        out_of_range_source = runtime_index_source.replace("[i]", "[3]")
        with pytest.raises(CudaLoweringRefused, match="with index 3"):
            CudaCodeGen().generate(Parser(Lexer(out_of_range_source).tokens).parse())

        write_source = """
        shader TestShader {
            compute {
                void main() {
                    gl_GlobalInvocationID[0] = 1u;
                }
            }
        }
        """
        with pytest.raises(CudaLoweringRefused, match="cannot assign to a component"):
            CudaCodeGen().generate(Parser(Lexer(write_source).tokens).parse())

    def test_compute_builtin_subscript_in_an_assigned_index_is_read(self):
        # The built-in subscript is the index of the assigned element, a read, not the assignment's target.
        source_code = """
        shader TestShader {
            buffer float* outp;
            compute {
                layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
                void main() {
                    outp[gl_GlobalInvocationID[0]] = 1.0;
                    outp[outp_index(gl_LocalInvocationID[1])] += 2.0;
                }
            }
            uint outp_index(uint i) { return i; }
        }
        """

        cuda_code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

        assert "outp[(blockIdx.x * blockDim.x + threadIdx.x)] = 1.0f;" in cuda_code
        assert "outp[outp_index(threadIdx.y)] += 2.0f;" in cuda_code

    def test_vector_swizzles_emit_cuda_make_functions(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    vec4 base = vec4(1.0, 2.0, 3.0, 4.0);
                    ivec4 lanes = ivec4(1, 2, 3, 4);
                    dvec4 precise = dvec4(1.0, 2.0, 3.0, 4.0);
                    float red = base.r;
                    vec2 uv = base.xy;
                    vec3 rgb = base.rgb;
                    vec4 rgba = base.rgba;
                    ivec3 reversed = lanes.zyx;
                    dvec2 alphaGreen = precise.ag;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "float red = base.x;" in cuda_code
        assert "float2 uv = make_float2(base.x, base.y);" in cuda_code
        assert "float3 rgb = make_float3(base.x, base.y, base.z);" in cuda_code
        assert "float4 rgba = make_float4(base.x, base.y, base.z, base.w);" in cuda_code
        assert "int3 reversed = make_int3(lanes.z, lanes.y, lanes.x);" in cuda_code
        assert "double2 alphaGreen = make_double2(precise.w, precise.y);" in cuda_code
        assert ".xy" not in cuda_code
        assert ".rgb" not in cuda_code
        assert ".rgba" not in cuda_code
        assert ".ag" not in cuda_code

    def test_complex_vector_swizzles_use_cuda_helpers(self):
        source_code = """
        shader TestShader {
            compute {
                vec4 makeColor() {
                    return vec4(1.0, 2.0, 3.0, 4.0);
                }

                vec2 makeUv() {
                    return vec2(0.25, 0.5);
                }

                void main() {
                    vec3 rgb = makeColor().rgb;
                    vec2 rg = makeColor().rg;
                    vec4 bgra = makeColor().bgra;
                    float red = makeColor().r;
                    vec2 uv = makeUv();
                    vec2 stable = uv.xy;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert (
            "__device__ inline float3 cgl_float3_construct_float4_xyz(float4 arg0)"
            in cuda_code
        )
        assert "return make_float3(arg0.x, arg0.y, arg0.z);" in cuda_code
        assert (
            "__device__ inline float2 cgl_float2_construct_float4_xy(float4 arg0)"
            in cuda_code
        )
        assert "return make_float2(arg0.x, arg0.y);" in cuda_code
        assert (
            "__device__ inline float4 cgl_float4_construct_float4_zyxw(float4 arg0)"
            in cuda_code
        )
        assert "return make_float4(arg0.z, arg0.y, arg0.x, arg0.w);" in cuda_code
        assert "float3 rgb = cgl_float3_construct_float4_xyz(makeColor());" in cuda_code
        assert "float2 rg = cgl_float2_construct_float4_xy(makeColor());" in cuda_code
        assert (
            "float4 bgra = cgl_float4_construct_float4_zyxw(makeColor());" in cuda_code
        )
        assert "float red = makeColor().x;" in cuda_code
        assert "float2 stable = make_float2(uv.x, uv.y);" in cuda_code
        assert (
            "make_float3(makeColor().x, makeColor().y, makeColor().z)" not in cuda_code
        )
        assert "make_float2(makeColor().x, makeColor().y)" not in cuda_code
        assert "make_float4(makeColor().z, makeColor().y" not in cuda_code

    def test_vector_array_accesses_infer_cuda_element_types(self):
        source_code = """
        struct InnerPayload {
            vec3 color;
            vec3 values[2];
        };

        struct Payload {
            vec3 colors[2];
            InnerPayload inners[2];
            float grid[2][3];
        };

        shader TestShader {
            Payload makePayload() {
                Payload payload;
                payload.colors[0] = vec3(1.0, 2.0, 3.0);
                payload.colors[1] = vec3(4.0, 5.0, 6.0);
                payload.inners[0].color = vec3(7.0, 8.0, 9.0);
                payload.inners[0].values[0] = vec3(0.5, 0.25, 0.125);
                payload.grid[0][1] = 0.25;
                return payload;
            }

            compute {
                void main() {
                    int slot = 1;
                    int valueSlot = 0;
                    vec3 localColors[2];
                    InnerPayload localInners[2];
                    localColors[0] = vec3(0.0, 1.0, 2.0);
                    localInners[slot].values[valueSlot] = vec3(3.0, 4.0, 5.0);
                    vec2 localRg = localColors[slot].xy;
                    vec2 localNested = localInners[slot].values[valueSlot].xy;
                    vec2 rg = makePayload().colors[slot].xy;
                    vec3 rgb = vec3(makePayload().colors[0]);
                    vec2 nested = makePayload().inners[slot].values[valueSlot].xy;
                    float gridValue = makePayload().grid[0][1];
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "float3 values[2];" in cuda_code
        assert "float3 colors[2];" in cuda_code
        assert "InnerPayload inners[2];" in cuda_code
        assert "float grid[2][3];" in cuda_code
        assert (
            "__device__ inline float2 cgl_float2_construct_float3_xy(float3 arg0)"
            in cuda_code
        )
        assert (
            "__device__ inline float3 cgl_float3_construct_float3_xyz(float3 arg0)"
            in cuda_code
        )
        assert (
            "float2 localRg = make_float2(localColors[slot].x, "
            "localColors[slot].y);" in cuda_code
        )
        assert (
            "float2 localNested = make_float2("
            "localInners[slot].values[valueSlot].x, "
            "localInners[slot].values[valueSlot].y);" in cuda_code
        )
        assert (
            "float2 rg = cgl_float2_construct_float3_xy("
            "makePayload().colors[slot]);" in cuda_code
        )
        assert (
            "float3 rgb = cgl_float3_construct_float3_xyz("
            "makePayload().colors[0]);" in cuda_code
        )
        assert (
            "float2 nested = cgl_float2_construct_float3_xy("
            "makePayload().inners[slot].values[valueSlot]);" in cuda_code
        )
        assert "float gridValue = makePayload().grid[0][1];" in cuda_code
        assert "float2 localRg = localColors[slot].xy;" not in cuda_code
        assert (
            "float2 localNested = localInners[slot].values[valueSlot].xy;"
            not in cuda_code
        )
        assert "float2 rg = makePayload().colors[slot].xy;" not in cuda_code
        assert (
            "float2 nested = makePayload().inners[slot].values[valueSlot].xy;"
            not in cuda_code
        )
        assert "make_float3(makePayload().colors[0])" not in cuda_code

    def test_direct_builtin_identifier_nodes_emit_cuda_names(self, tmp_path):
        ast = ShaderNode(
            name="DirectBuiltins",
            execution_model=ExecutionModel.GENERAL_PURPOSE,
            functions=[
                FunctionNode(
                    "main",
                    PrimitiveType("void"),
                    [],
                    BlockNode(
                        [
                            VariableNode(
                                "lx",
                                PrimitiveType("int"),
                                IdentifierNode("gl_LocalInvocationID.x"),
                            ),
                            VariableNode(
                                "gx",
                                PrimitiveType("int"),
                                IdentifierNode("gl_GlobalInvocationID.x"),
                            ),
                            VariableNode(
                                "wy",
                                PrimitiveType("int"),
                                IdentifierNode("gl_WorkGroupID.y"),
                            ),
                            VariableNode(
                                "bz",
                                PrimitiveType("int"),
                                IdentifierNode("gl_WorkGroupSize.z"),
                            ),
                            VariableNode(
                                "nz",
                                PrimitiveType("int"),
                                IdentifierNode("gl_NumWorkGroups.z"),
                            ),
                        ]
                    ),
                )
            ],
        )

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "int lx = threadIdx.x;" in cuda_code
        assert "int gx = (blockIdx.x * blockDim.x + threadIdx.x);" in cuda_code
        assert "int wy = blockIdx.y;" in cuda_code
        assert "int bz = blockDim.z;" in cuda_code
        assert "int nz = gridDim.z;" in cuda_code
        assert "gl_LocalInvocationID" not in cuda_code
        assert "gl_GlobalInvocationID" not in cuda_code
        assert "gl_WorkGroupID" not in cuda_code
        assert "gl_WorkGroupSize" not in cuda_code
        assert "gl_NumWorkGroups" not in cuda_code

        compile_smoke_ast = ShaderNode(
            name="CudaCompileSmoke",
            execution_model=ExecutionModel.GENERAL_PURPOSE,
            functions=[
                FunctionNode(
                    "compileSmoke",
                    PrimitiveType("void"),
                    [],
                    BlockNode([]),
                )
            ],
        )
        compile_cuda_if_nvcc_available(
            CudaCodeGen().generate(compile_smoke_ast), tmp_path
        )

    def test_struct_generation(self):
        source_code = """
        shader TestShader {
            struct Vertex {
                vec3 position;
                vec3 normal;
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "struct Vertex {" in cuda_code
        assert "float3 position;" in cuda_code
        assert "float3 normal;" in cuda_code

    def test_struct_brace_constructors_emit_cuda_aggregates(self):
        source_code = """
        shader TestShader {
            struct Light {
                vec3 color;
                float intensity;
            };

            compute {
                void main() {
                    Light positional = Light{vec3(1.0f, 0.5f, 0.25f), 2.0f};
                    Light named = Light{intensity: 4.0f, color: vec3(0.25f, 0.5f, 1.0f)};
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert (
            "Light positional = Light{make_float3(1.0f, 0.5f, 0.25f), 2.0f};"
            in cuda_code
        )
        assert "Light named = Light{make_float3(0.25f, 0.5f, 1.0f), 4.0f};" in cuda_code
        assert "ConstructorNode(" not in cuda_code

    def test_graphics_struct_semantics_are_refused_as_stages(self):
        """CUDA has no graphics or ray-tracing pipeline, so each program is refused."""
        valid_code = """
        shader CudaStructSemantics {
            struct FSOutput {
                vec4 color @ SV_Target1;
                float depth @ gl_FragDepth;
                vec2 uv @ TEXCOORD0;
            };

            fragment {
                FSOutput main() {
                    FSOutput output;
                    return output;
                }
            }
        }
        """
        invalid_type = """
        shader BadCudaStructSemanticType {
            struct FSOutput {
                vec3 color @ gl_FragColor;
            };
        }
        """
        invalid_stage = """
        shader BadCudaStructSemanticStage {
            struct FSOutput {
                vec4 color @ gl_FragColor;
            };

            vertex {
                FSOutput main() {
                    FSOutput output;
                    return output;
                }
            }
        }
        """
        invalid_input_only = """
        shader BadCudaStructInputOnlySemantic {
            struct VSOutput {
                uint vertexId @ gl_VertexID;
            };

            vertex {
                VSOutput main() {
                    VSOutput output;
                    return output;
                }
            }
        }
        """
        for source in (
            valid_code,
            invalid_stage,
            invalid_input_only,
        ):
            assert_kernel_only_refusal(CudaCodeGen, source)
        with pytest.raises(ValueError, match="gl_FragColor.*vec4-compatible"):
            CudaCodeGen().generate(Parser(Lexer(invalid_type).tokens).parse())

    def test_graphics_return_semantics_are_refused_as_stages(self):
        """CUDA has no graphics or ray-tracing pipeline, so each program is refused."""
        invalid_depth_type = """
        shader BadCudaDepthType {
            fragment {
                vec4 main() @ gl_FragDepth {
                    return vec4(0.0);
                }
            }
        }
        """
        invalid_stage = """
        shader BadCudaStage {
            vertex {
                vec4 main() @ gl_FragColor {
                    return vec4(0.0);
                }
            }
        }
        """
        invalid_input_only = """
        shader BadCudaInputOnlyReturn {
            vertex {
                uint main() @ gl_VertexID {
                    return uint(0);
                }
            }
        }
        """
        for source in (
            invalid_depth_type,
            invalid_stage,
            invalid_input_only,
        ):
            assert_kernel_only_refusal(CudaCodeGen, source)

    def test_direct_graphics_return_semantics_are_refused(self):
        """CUDA has no graphics or ray-tracing pipeline, so each program is refused."""
        color_code = """
        shader CudaDirectReturnSemantics {
            vertex {
                vec4 vertexMain() @ gl_Position {
                    return vec4(0.0, 0.0, 0.0, 1.0);
                }
            }

            fragment {
                vec4 fragmentMain() @ gl_FragColor {
                    return vec4(1.0, 0.5, 0.25, 1.0);
                }
            }
        }
        """
        depth_code = """
        shader CudaDepthReturnSemantics {
            fragment {
                float depthMain() @ gl_FragDepth {
                    return 0.5;
                }
            }
        }
        """
        for source in (
            color_code,
            depth_code,
        ):
            assert_kernel_only_refusal(CudaCodeGen, source)

    def test_graphics_stage_parameter_semantics_are_refused(self, tmp_path):
        """CUDA has no graphics or ray-tracing pipeline, so each program is refused."""
        vertex_code = """
        shader CudaVertexStageParameterSemantics {
            vertex {
                vec4 main(
                    uint vertexId @ gl_VertexID,
                    uint instanceId @ SV_InstanceID
                ) @ gl_Position {
                    return vec4(0.0, 0.0, 0.0, 1.0);
                }
            }
        }
        """
        fragment_code = """
        shader CudaFragmentStageParameterSemantics {
            fragment {
                vec4 main(
                    vec4 fragCoord @ gl_FragCoord,
                    bool front @ gl_FrontFacing
                ) @ gl_FragColor {
                    return vec4(1.0, 0.0, 0.0, 1.0);
                }
            }
        }
        """
        compute_code = """
        shader CudaComputeStageParameterSemantics {
            compute {
                void main(
                    uvec3 globalId @ gl_GlobalInvocationID,
                    uvec3 localId @ SV_GroupThreadID,
                    uint lane @ gl_LocalInvocationIndex
                ) {
                    uint gx = globalId.x;
                    uint lx = localId.x;
                    uint copy = lane;
                }
            }
        }
        """
        for source in (
            vertex_code,
            fragment_code,
        ):
            assert_kernel_only_refusal(CudaCodeGen, source)
        compute_cuda = CudaCodeGen().generate(
            Parser(Lexer(compute_code).tokens).parse()
        )

        assert (
            "// CrossGL parameter semantic: globalId: global_invocation_id"
            in compute_cuda
        )
        assert (
            "// CrossGL parameter semantic: localId: local_invocation_id"
            in compute_cuda
        )
        assert (
            "// CrossGL parameter semantic: lane: local_invocation_index"
            in compute_cuda
        )
        assert 'extern "C" __global__ void compute_main()' in compute_cuda
        assert "uint3 globalId" not in compute_cuda
        assert "uint3 localId" not in compute_cuda
        assert "uint lane" not in compute_cuda
        assert "uint gx = (blockIdx.x * blockDim.x + threadIdx.x);" in compute_cuda
        assert "uint lx = threadIdx.x;" in compute_cuda
        assert (
            "uint copy = (threadIdx.z * blockDim.y * blockDim.x + "
            "threadIdx.y * blockDim.x + threadIdx.x);"
        ) in compute_cuda
        compile_cuda_if_nvcc_available(compute_cuda, tmp_path)

    def test_invalid_graphics_stage_parameters_are_refused_as_stages(self):
        """CUDA has no graphics or ray-tracing pipeline, so each program is refused."""
        invalid_stage = """
        shader BadCudaStageParameterStage {
            fragment {
                void main(uint vertexId @ gl_VertexID) {
                }
            }
        }
        """
        invalid_type = """
        shader BadCudaStageParameterType {
            fragment {
                void main(vec3 fragCoord @ gl_FragCoord) {
                }
            }
        }
        """
        output_only = """
        shader BadCudaStageParameterOutputOnly {
            vertex {
                void main(vec4 color @ SV_Target0) {
                }
            }
        }
        """
        duplicate_system_value = """
        shader BadCudaStageParameterDuplicate {
            vertex {
                void main(uint vertexId @ gl_VertexID, uint alsoVertexId @ SV_VertexID) {
                }
            }
        }
        """
        for source in (
            invalid_stage,
            invalid_type,
            output_only,
            duplicate_system_value,
        ):
            assert_kernel_only_refusal(CudaCodeGen, source)

    def test_enum_generation_and_compute_use(self):
        source_code = """
        shader TestShader {
            enum Mode {
                Off,
                On = 2
            }

            compute {
                void main() {
                    Mode mode = On;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "enum Mode {" in cuda_code
        assert "Mode_Off," in cuda_code
        assert "Mode_On = 2" in cuda_code
        assert "};" in cuda_code
        assert "Mode mode = Mode_On;" in cuda_code
        assert cuda_code.index("enum Mode {") < cuda_code.index(
            "__global__ void compute_main()"
        )

    def test_variable_with_qualifiers(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    shared float sharedData[16];
                    uniform float constants;
                    const int limit = 4;
                    static float cached = 1.0f;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "__shared__ float sharedData[16];" in cuda_code
        assert "__constant__ float constants;" in cuda_code
        assert "const int limit = 4;" in cuda_code
        assert "static float cached = 1.0f;" in cuda_code
        lines = set(cuda_code.splitlines())
        assert "    float sharedData[16];" not in lines
        assert "    float constants;" not in lines
        assert "    int limit = 4;" not in lines
        assert "    float cached = 1.0;" not in lines
        assert "    float cached = 1.0f;" not in lines

        # Legacy/direct ASTs may still use the old workgroup spelling.
        ast = ShaderNode(
            name="DirectAst",
            execution_model=ExecutionModel.GENERAL_PURPOSE,
            functions=[
                FunctionNode(
                    "main",
                    PrimitiveType("void"),
                    [],
                    BlockNode(
                        [
                            VariableNode(
                                "tile",
                                ArrayType(
                                    PrimitiveType("float"),
                                    LiteralNode(32, PrimitiveType("int")),
                                ),
                                qualifiers=["workgroup"],
                            )
                        ]
                    ),
                )
            ],
        )

        direct_ast_cuda_code = CudaCodeGen().generate(ast)

        assert "__shared__ float tile[32];" in direct_ast_cuda_code

    def test_for_in_statement_lowers_to_counted_cuda_loops(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    int total = 0;
                    for i in 4 {
                        total = total + i;
                    }
                    for j in 2..5 {
                        total = total + j;
                    }
                    for k in 1..=4 {
                        total = total + k;
                    }
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "for (int i = 0; i < 4; ++i)" in cuda_code
        assert "for (int j = 2; j < 5; ++j)" in cuda_code
        assert "for (int k = 1; k <= 4; ++k)" in cuda_code
        assert "total = (total + i);" in cuda_code
        assert "total = (total + j);" in cuda_code
        assert "total = (total + k);" in cuda_code
        assert "ForInNode" not in cuda_code
        assert "RangeNode" not in cuda_code

    def test_vector_constructors_emit_cuda_make_functions(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    vec2 uv = vec2(0.5f, 1.0f);
                    vec3 normal = vec3(1.0f, 2.0f, 3.0f);
                    vec4 color = vec4(1.0f, 0.5f, 0.25f, 1.0f);
                    dvec2 precise = dvec2(1.0f, 2.0f);
                    dvec4 weights = dvec4(1.0f, 2.0f, 3.0f, 4.0f);
                    ivec3 index = ivec3(1, 2, 3);
                    uvec4 mask = uvec4(1, 2, 3, 4);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "float2 uv = make_float2(0.5f, 1.0f);" in cuda_code
        assert "float3 normal = make_float3(1.0f, 2.0f, 3.0f);" in cuda_code
        assert "float4 color = make_float4(1.0f, 0.5f, 0.25f, 1.0f);" in cuda_code
        assert "double2 precise = make_double2(1.0f, 2.0f);" in cuda_code
        assert "double4 weights = make_double4(1.0f, 2.0f, 3.0f, 4.0f);" in cuda_code
        assert "int3 index = make_int3(1, 2, 3);" in cuda_code
        assert "uint4 mask = make_uint4(1, 2, 3, 4);" in cuda_code
        assert " = vec2(" not in cuda_code
        assert " = vec3(" not in cuda_code
        assert " = vec4(" not in cuda_code
        assert " = dvec2(" not in cuda_code
        assert " = dvec4(" not in cuda_code
        assert " = ivec3(" not in cuda_code
        assert " = uvec4(" not in cuda_code

    def test_fp16_aliases_emit_cuda_half_types_and_intrinsics(self):
        source_code = """
        shader TestShader {
            compute {
                f16 tone(f16 input) {
                    f16 bias = f16(0.5f);
                    return bias;
                }

                vec2<f16> pair(vec2<f16> input) {
                    vec2<f16> scale = vec2<f16>(1.0f, 2.0f);
                    vec2<f16> same = vec2<f16>(input);
                    return same;
                }
            }
        }
        """

        ast = Parser(Lexer(source_code).tokens).parse()
        cuda_code = CudaCodeGen().generate(ast)

        assert "#include <cuda_fp16.h>" in cuda_code
        assert "__device__ half tone(half input)" in cuda_code
        assert "half bias = __float2half(0.5f);" in cuda_code
        assert "__device__ half2 pair(half2 input)" in cuda_code
        assert "half2 scale = __floats2half2_rn(1.0f, 2.0f);" in cuda_code
        assert "half2 same = input;" in cuda_code
        assert "vec2<f16>" not in cuda_code
        assert "f162" not in cuda_code
        assert "f16(" not in cuda_code

    def test_fp16_vec3_aliases_lower_to_cuda_half3_helper(self):
        source_code = """
        shader TestShader {
            compute {
                f16vec3 tint(f16vec3 input) {
                    f16 scalar = f16(0.5f);
                    f16vec3 from_scalars = f16vec3(1.0f, scalar, input.z);
                    f16vec3 from_vector = f16vec3(input);
                    f16vec3 from_swizzle = f16vec3(input.zyx);
                    f16 component = from_scalars.x;
                    return f16vec3(from_vector.x, from_swizzle.y, component);
                }
            }
        }
        """

        ast = Parser(Lexer(source_code).tokens).parse()
        cuda_code = CudaCodeGen().generate(ast)

        assert "#include <cuda_fp16.h>" in cuda_code
        assert "struct cgl_half3" in cuda_code
        assert "__device__ cgl_half3 tint(cgl_half3 input)" in cuda_code
        assert "half scalar = __float2half(0.5f);" in cuda_code
        assert (
            "cgl_half3 from_scalars = cgl_make_half3(1.0f, scalar, input.z);"
            in cuda_code
        )
        assert (
            "cgl_half3 from_vector = cgl_make_half3(input.x, input.y, input.z);"
            in cuda_code
        )
        assert (
            "cgl_half3 from_swizzle = cgl_make_half3(input.z, input.y, input.x);"
            in cuda_code
        )
        assert "half component = from_scalars.x;" in cuda_code
        assert (
            "return cgl_make_half3(from_vector.x, from_swizzle.y, component);"
            in cuda_code
        )
        assert "f16vec3" not in cuda_code

    @pytest.mark.parametrize("spelling", ["f16vec2", "half2", "vec2<f16>"])
    def test_native_half2_geometric_builtins_read_lanes_as_float(
        self, spelling, tmp_path
    ):
        source_code = f"""
        shader G {{
            half f({spelling} s, {spelling} r) {{
                half a = length(s);
                {spelling} n = normalize(s);
                half d = distance(s, r);
                half t = dot(s, r);
                return a + d + t + length(n);
            }}
        }}
        """

        cuda_code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

        assert "half a = cgl_half2_length(s);" in cuda_code
        assert "half2 n = cgl_half2_normalize(s);" in cuda_code
        assert "half d = cgl_half2_distance(s, r);" in cuda_code
        assert "half t = cgl_half2_dot(s, r);" in cuda_code
        for bare in ("length(s)", "normalize(s)", "distance(s, r)", "dot(s, r)"):
            assert f" = {bare};" not in cuda_code
        # HIP's __half2 declares x and y as unsigned short bit patterns, so the
        # helpers read the lanes with __low2float and __high2float.
        assert (
            "__float2half(sqrtf((__low2float(value) * __low2float(value)) +"
            in cuda_code
        )
        assert "float dx = __low2float(lhs) - __low2float(rhs);" in cuda_code
        assert "float dy = __high2float(lhs) - __high2float(rhs);" in cuda_code
        assert (
            "return __floats2half2_rn((__low2float(value) * inv_length)," in cuda_code
        )
        assert (
            "return __float2half((__low2float(lhs) * __low2float(rhs)) +" in cuda_code
        )
        helpers = re.findall(
            r"__device__ inline half2? cgl_half2_(?:length|normalize|distance|dot)"
            r"\(.*?\n}",
            cuda_code,
            re.S,
        )
        assert len(helpers) == 4
        for helper in helpers:
            assert not re.search(r"\b(?:value|lhs|rhs)\.[xy]\b", helper), helper
        if shutil.which("nvcc") is not None:
            compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_half_vector_remainder_takes_the_float_fmodf(self):
        source_code = """
        shader Mod {
            f16vec3 f(f16vec3 v, f16vec3 w) {
                return v % w;
            }
            f16vec3 g(f16vec3 v, half h) {
                return v % h;
            }
            f16vec3 m(f16vec3 v, f16vec3 w) {
                return mod(v, w);
            }
        }
        """

        ast = Parser(Lexer(source_code).tokens).parse()
        cuda_code = CudaCodeGen().generate(ast)

        # `%` is the truncated remainder of the float components (fmodf);
        # GLSL mod() floors the quotient.
        assert (
            "__float2half(fmodf(__half2float(lhs.x), __half2float(rhs.x)))" in cuda_code
        )
        assert (
            "__float2half(fmodf(__half2float(lhs.z), __half2float(rhs)))" in cuda_code
        )
        assert "floorf(__half2float(lhs.x) / __half2float(rhs.x))" in cuda_code
        assert "return cgl_cgl_half3_mod(v, w);" in cuda_code
        assert "return cgl_cgl_half3_mod_scalar(v, h);" in cuda_code
        assert "return cgl_cgl_half3_glsl_mod(v, w);" in cuda_code
        assert "(lhs.x % rhs.x)" not in cuda_code
        assert "(lhs.x % rhs)" not in cuda_code

    def test_vector_increments_use_component_helpers(self):
        source_code = """
        shader Steps {
            compute {
                void main(buffer vec4* items) {
                    vec3 v = vec3(1.0, 2.0, 3.0);
                    v++;
                    vec3 before = v--;
                    vec3 after = ++v;
                    uvec2 u = uvec2(1, 2);
                    --u;
                    f16vec3 h = f16vec3(1.0, 2.0, 3.0);
                    h++;
                    int i = 0;
                    items[i++]++;
                    mat3 m = mat3(1.0);
                    m[1]++;
                    v.x++;
                }
            }
        }
        """

        code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

        assert (
            "__device__ inline float3 cgl_float3_postinc(float3& value)\n{\n"
            "    float3 previous = value;\n"
            "    ++value.x;\n    ++value.y;\n    ++value.z;\n"
            "    return previous;\n}"
        ) in code
        for statement in (
            "    cgl_float3_postinc(v);",
            "float3 before = cgl_float3_postdec(v);",
            "float3 after = cgl_float3_preinc(v);",
            "cgl_uint2_predec(u);",
            "cgl_cgl_half3_postinc(h);",
            "cgl_float4_postinc(items[i++]);",
            # The column view writes to the matrix, where m.column(1) is a copy.
            "cgl_float3_postinc_column(m[1]);",
            "v.x++;",
        ):
            assert statement in code

    def test_swizzle_increments_write_to_the_vector(self):
        source_code = """
        shader Steps {
            compute {
                void main(buffer vec4* items) {
                    vec3 v = vec3(1.0, 2.0, 3.0);
                    v.xy++;
                    vec2 before = v.zx--;
                    vec2 after = ++v.bg;
                    v.zyx.xy++;
                    v.zy.x++;
                    int i = 0;
                    items[i++].yz++;
                    mat3 m = mat3(1.0);
                    m[1].xy++;
                }
            }
        }
        """

        code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

        assert (
            "__device__ inline float2 cgl_float3_postdec_zx(float3& value)\n{\n"
            "    float2 previous = make_float2(value.z, value.x);\n"
            "    --value.z;\n    --value.x;\n"
            "    return previous;\n}"
        ) in code
        assert (
            "    ++value.z;\n    ++value.y;\n"
            "    return make_float2(value.z, value.y);\n}"
        ) in code
        for statement in (
            "    cgl_float3_postinc_xy(v);",
            "float2 before = cgl_float3_postdec_zx(v);",
            "float2 after = cgl_float3_preinc_zy(v);",
            "    cgl_float3_postinc_zy(v);",
            "    v.z++;",
            "cgl_float4_postinc_yz(items[i++]);",
            "cgl_float3_postinc_column_xy(m[1]);",
        ):
            assert statement in code

    def test_half_abs_and_sign_compute_in_float(self):
        source_code = """
        shader Sign {
            half s(half a) { return sign(a); }
            f16vec3 b(f16vec3 v) { return abs(v); }
            f16vec4 t(f16vec4 v) { return sign(v); }
        }
        """

        ast = Parser(Lexer(source_code).tokens).parse()
        cuda_code = CudaCodeGen().generate(ast)

        # abs(__half) and __half compared with a literal are ambiguous in the half headers.
        assert (
            "return __float2half((__half2float(a)) > 0.0f ? 1.0f : "
            "((__half2float(a)) < 0.0f ? -1.0f : 0.0f));"
        ) in cuda_code
        assert "__float2half(fabsf(__half2float(value.z)))" in cuda_code
        assert (
            "__float2half((__half2float(value.w)) > 0.0f ? 1.0f : "
            "((__half2float(value.w)) < 0.0f ? -1.0f : 0.0f))"
        ) in cuda_code
        assert "abs(value.x)" not in cuda_code
        assert "(value.x) > 0 ?" not in cuda_code
        assert "(a) > 0.0f" not in cuda_code

    @pytest.mark.parametrize("spelling", ["f16vec2", "half2", "vec2<f16>"])
    def test_native_half2_math_builtins_compute_each_lane_in_float(
        self, spelling, tmp_path
    ):
        # https://github.com/CrossGL/crosstl/issues/5297
        source_code = f"""
        shader M {{
            compute {{
                {spelling} f({spelling} a, {spelling} b, {spelling} c, half s) {{
                    {spelling} r0 = abs(a) + sign(a) + fract(a);
                    {spelling} r1 = min(a, b) + max(a, b) + clamp(a, b, c);
                    {spelling} r2 = step(a, b) + atan(a, b) + smoothstep(a, b, c);
                    {spelling} r3 = fma(a, b, c) + min(a, s) + clamp(a, s, s);
                    {spelling} r4 = mix(a, b, s) + step(s, a) + clamp(a, 0.0, 1.0);
                    {spelling} r5 = mix(a, b, c);
                    return r0 + r1 + r2 + r3 + r4 + r5;
                }}
            }}
        }}
        """

        cuda_code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

        assert (
            "half2 r0 = ((cgl_half2_abs(a) + cgl_half2_sign(a)) + cgl_half2_fract(a));"
            in cuda_code
        )
        assert (
            "half2 r1 = ((cgl_half2_min(a, b) + cgl_half2_max(a, b)) + "
            "cgl_half2_clamp(a, b, c));" in cuda_code
        )
        assert (
            "half2 r2 = ((cgl_half2_step(a, b) + cgl_half2_atan(a, b)) + "
            "cgl_half2_smoothstep(a, b, c));" in cuda_code
        )
        assert (
            "half2 r3 = ((__hfma2(a, b, c) + cgl_half2_min_vh(a, s)) + "
            "cgl_half2_clamp_vhh(a, s, s));" in cuda_code
        )
        assert (
            "half2 r4 = ((cgl_half2_mix_vvh(a, b, s) + cgl_half2_step_hv(s, a)) + "
            "cgl_half2_clamp_vff(a, 0.0f, 1.0f));" in cuda_code
        )
        # A half2 weight keeps the native arithmetic, which compiles.
        assert "half2 r5 = (a + ((b - a) * c));" in cuda_code
        # Each lane is compared on its own; HIP compares two __half2 as one bool.
        assert (
            "return __floats2half2_rn(((__low2float(x)) > 0.0f ? 1.0f : "
            "((__low2float(x)) < 0.0f ? -1.0f : 0.0f)), "
            "((__high2float(x)) > 0.0f ? 1.0f : "
            "((__high2float(x)) < 0.0f ? -1.0f : 0.0f)));" in cuda_code
        )
        assert (
            "__device__ inline half2 cgl_half2_step_hv(__half edge, half2 x)"
            in cuda_code
        )
        assert "((__high2float(x)) < (__half2float(edge)) ? 0.0f : 1.0f)" in cuda_code
        assert (
            "fminf(fmaxf(__low2float(x), __low2float(minVal)), __low2float(maxVal))"
            in cuda_code
        )
        assert (
            "cgl_smoothstep_float(__high2float(edge0), __high2float(edge1), "
            "__high2float(x))" in cuda_code
        )
        for bare in ("fabsf(a)", "fminf(a, b)", "fmaxf(a, b)", "atan2f(a, b)"):
            assert bare not in cuda_code
        assert "fmaf(a, b, c)" not in cuda_code
        assert "(a) > 0.0f" not in cuda_code
        helpers = re.findall(
            r"__device__ inline half2 cgl_half2_\w+\(.*?\n}", cuda_code, re.S
        )
        for helper in helpers:
            if "_sin(" in helper or "_pow_" in helper:
                continue
            assert not re.search(
                r"\b(?:x|y|a|edge|minVal|maxVal)\.[xy]\b", helper
            ), helper
        if shutil.which("nvcc") is not None:
            compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_half_scalar_and_half2_remainder_take_the_float_helpers(self):
        # https://github.com/CrossGL/crosstl/issues/3119
        source_code = """
        shader Mod {
            half f(half a, half b) { return a % b; }
            half g(half a, half b) { return mod(a, b); }
            f16vec2 h(f16vec2 v, f16vec2 w) { return v % w; }
            f16vec2 k(f16vec2 v, f16vec2 w) { return mod(v, w); }
        }
        """

        ast = Parser(Lexer(source_code).tokens).parse()
        cuda_code = CudaCodeGen().generate(ast)

        # `%` is the truncated remainder (fmodf) of the values converted to float,
        # mod() floors the quotient, as for float.
        assert "return cgl_half_mod(a, b);" in cuda_code
        assert "return cgl_half_glsl_mod(a, b);" in cuda_code
        assert "return cgl_half2_mod(v, w);" in cuda_code
        assert "return cgl_half2_glsl_mod(v, w);" in cuda_code
        assert "return __float2half(fmodf(l, r));" in cuda_code
        assert "return __float2half((l - r * floorf(l / r)));" in cuda_code
        assert "__floats2half2_rn(fmodf(lx, rx), fmodf(ly, ry))" in cuda_code
        assert (
            "__floats2half2_rn((lx - rx * floorf(lx / rx)), "
            "(ly - ry * floorf(ly / ry)))"
        ) in cuda_code
        assert "(a % b)" not in cuda_code
        assert "(v % w)" not in cuda_code
        assert "fmodf(a, b)" not in cuda_code
        assert "fmodf(v, w)" not in cuda_code

    def test_native_half2_remainder_with_half_scalar_uses_float_helpers(self):
        source_code = """
        shader Mod {
            f16vec2 p(f16vec2 v, half s) { return v % s; }
            f16vec2 q(f16vec2 v, half s) { return mod(v, s); }
        }
        """

        ast = Parser(Lexer(source_code).tokens).parse()
        cuda_code = CudaCodeGen().generate(ast)

        # Native half2 has no % operator and cannot be passed to fmodf. Both
        # lanes must be converted to float, reduced, and packed again.
        assert (
            "__float2half(fmodf(__half2float(lhs.x), __half2float(rhs)))" in cuda_code
        )
        assert "return __halves2half2(" in cuda_code
        assert "return cgl_half2_mod_scalar(v, s);" in cuda_code
        assert "return cgl_half2_glsl_mod_scalar(v, s);" in cuda_code
        assert "return (v % s);" not in cuda_code
        assert "return fmodf(v, s);" not in cuda_code

    def test_half_vector_mix_fract_step_atan_fma_use_float_helpers(self):
        source_code = """
        shader M {
            f16vec3 f(f16vec3 v, f16vec3 w, half s) {
                f16vec3 e = mix(v, w, s);
                f16vec3 g = fract(v);
                f16vec3 h = step(w, v);
                f16vec3 m = atan(v, w);
                f16vec3 o = fma(v, w, v);
                return e + g + h + m + o;
            }
            f16vec4 q(f16vec4 v) {
                return fract(v);
            }
        }
        """

        ast = Parser(Lexer(source_code).tokens).parse()
        cuda_code = CudaCodeGen().generate(ast)

        assert "cgl_half3 e = cgl_cgl_half3_mix_scalar(v, w, s);" in cuda_code
        assert "cgl_half3 g = cgl_cgl_half3_fract(v);" in cuda_code
        assert (
            "cgl_half3 h = cgl_cgl_half3_step_vector_edge_vector_value(w, v);"
            in cuda_code
        )
        assert "cgl_half3 m = cgl_cgl_half3_atan2(v, w);" in cuda_code
        assert (
            "cgl_half3 o = cgl_cgl_half3_fma_cgl_half3_xyz_cgl_half3_xyz_cgl_half3_xyz(v, w, v);"
            in cuda_code
        )
        assert "return cgl_cgl_half4_fract(v);" in cuda_code
        assert "__float2half(cgl_fract_float(__half2float(value.x)))" in cuda_code
        assert "__float2half((__half2float(x.x)" in cuda_code
        assert (
            "__float2half(((__half2float(value.x)) < (__half2float(edge.x))"
            in cuda_code
        )
        assert "__float2half(atan2f(__half2float(y.x), __half2float(x.x)))" in cuda_code
        assert (
            "__float2half(fmaf(__half2float(arg0.x), __half2float(arg1.x), __half2float(arg2.x)))"
            in cuda_code
        )
        assert "cgl_half3 e = lerp(v, w, s);" not in cuda_code
        assert "cgl_half3 g = fract(v);" not in cuda_code
        assert "cgl_half3 h = step(w, v);" not in cuda_code
        assert "cgl_half3 m = atanf(v, w);" not in cuda_code
        assert "cgl_half3 o = fmaf(v, w, v);" not in cuda_code

    def test_half_vector_with_half_scalar_uses_scalar_helpers(self):
        source_code = """
        shader TestShader {
            compute {
                f16vec3 scale(f16vec3 v, half h) {
                    f16vec3 a = v * h;
                    f16vec3 b = h * v;
                    f16vec3 c = v / h;
                    f16vec3 d = v - h;
                    f16vec4 e = f16vec4(v, h) + h;
                    return a + b + c + d + e.xyz;
                }
            }
        }
        """

        ast = Parser(Lexer(source_code).tokens).parse()
        cuda_code = CudaCodeGen().generate(ast)

        assert "cgl_half3 a = cgl_cgl_half3_mul_scalar(v, h);" in cuda_code
        assert "cgl_half3 b = cgl_scalar_mul_cgl_half3(h, v);" in cuda_code
        assert "cgl_half3 c = cgl_cgl_half3_div_scalar(v, h);" in cuda_code
        assert "cgl_half3 d = cgl_cgl_half3_sub_scalar(v, h);" in cuda_code
        assert "cgl_cgl_half4_add_scalar(" in cuda_code
        assert (
            "__device__ inline cgl_half3 cgl_cgl_half3_mul_scalar"
            "(cgl_half3 lhs, half rhs)" in cuda_code
        )
        assert "(v * h)" not in cuda_code
        assert "(h * v)" not in cuda_code
        assert "(v / h)" not in cuda_code
        assert "(v - h)" not in cuda_code

    def test_half_vector_swizzles_expand_to_half_constructors(self):
        source_code = """
        shader TestShader {
            compute {
                f16vec4 make(half a) { return f16vec4(a, a, a, a); }
                f16vec3 swizzle(f16vec4 e, f16vec3 t, half a) {
                    f16vec3 r = e.xyz;
                    f16vec4 q = t.xxyz;
                    f16vec2 p = e.wy;
                    f16vec3 m = make(a).zyx;
                    return r + e.wzy + q.xyz + m;
                }
            }
        }
        """

        ast = Parser(Lexer(source_code).tokens).parse()
        cuda_code = CudaCodeGen().generate(ast)

        assert "cgl_half3 r = cgl_make_half3(e.x, e.y, e.z);" in cuda_code
        assert "cgl_half4 q = cgl_make_half4(t.x, t.x, t.y, t.z);" in cuda_code
        assert "half2 p = __floats2half2_rn(e.w, e.y);" in cuda_code
        assert (
            "cgl_half3 m = cgl_cgl_half3_construct_cgl_half4_zyx(make(a));" in cuda_code
        )
        assert "cgl_cgl_half3_add(r, cgl_make_half3(e.w, e.z, e.y))" in cuda_code
        assert "e.xyz" not in cuda_code
        assert "e.wzy" not in cuda_code
        assert "t.xxyz" not in cuda_code
        assert "e.wy" not in cuda_code

    def test_half_vector_swizzle_assignment_writes_each_component(self):
        source_code = """
        shader TestShader {
            compute {
                f16vec4 assign(f16vec4 e, f16vec3 r, f16vec2 p, half h) {
                    f16vec4 o = e;
                    o.wzy += r;
                    o.xy = p;
                    o.zw += p;
                    o.wz = h;
                    return o;
                }
            }
        }
        """

        ast = Parser(Lexer(source_code).tokens).parse()
        cuda_code = CudaCodeGen().generate(ast)

        assert "cgl_half3 __crossgl_swizzle_value_0 = r;" in cuda_code
        assert "o.w = (o.w + __crossgl_swizzle_value_0.x);" in cuda_code
        assert "o.y = (o.y + __crossgl_swizzle_value_0.z);" in cuda_code
        assert "half2 __crossgl_swizzle_value_1 = p;" in cuda_code
        assert "o.x = __crossgl_swizzle_value_1.x;" in cuda_code
        assert "o.y = __crossgl_swizzle_value_1.y;" in cuda_code
        assert "half2 __crossgl_swizzle_value_2 = p;" in cuda_code
        assert "o.w = (o.w + __crossgl_swizzle_value_2.y);" in cuda_code
        assert "half __crossgl_swizzle_value_3 = h;" in cuda_code
        assert "o.z = __crossgl_swizzle_value_3;" in cuda_code
        assert "__floats2half2_rn(o." not in cuda_code
        assert "o.xy" not in cuda_code
        assert "o.zw" not in cuda_code

    def test_native_half2_swizzles_and_constructors_expand_components(self):
        source_code = """
        shader TestShader {
            compute {
                f16vec4 f(f16vec2 a, f16vec2 b, half h, f16vec4 d) {
                    half x = a.x;
                    f16vec2 xy = a.xy;
                    f16vec2 xx = a.xx;
                    f16vec2 yy = a.yy;
                    f16vec2 s = a.yx;
                    f16vec4 c1 = f16vec4(a, b);
                    f16vec3 c2 = f16vec3(a, h);
                    f16vec4 c3 = f16vec4(d.xy, a);
                    return c1 + c3;
                }
            }
        }
        """

        ast = Parser(Lexer(source_code).tokens).parse()
        cuda_code = CudaCodeGen().generate(ast)

        assert "half x = a.x;" in cuda_code
        assert "half2 xy = __floats2half2_rn(a.x, a.y);" in cuda_code
        assert "half2 xx = __floats2half2_rn(a.x, a.x);" in cuda_code
        assert "half2 yy = __floats2half2_rn(a.y, a.y);" in cuda_code
        assert "half2 s = __floats2half2_rn(a.y, a.x);" in cuda_code
        assert "cgl_make_half4(a.x, a.y, b.x, b.y)" in cuda_code
        assert "cgl_make_half4(d.x, d.y, a.x, a.y)" in cuda_code
        assert "cgl_make_half3(a.x, a.y, h)" in cuda_code

    def test_native_half2_swizzle_assignment_writes_each_component(self):
        source_code = """
        shader TestShader {
            compute {
                f16vec2 assign(f16vec2 a, f16vec2 b) {
                    f16vec2 t = a;
                    t.yx = b;
                    t.xy += b;
                    return t;
                }
            }
        }
        """

        ast = Parser(Lexer(source_code).tokens).parse()
        cuda_code = CudaCodeGen().generate(ast)

        assert "half2 __crossgl_swizzle_value_0 = b;" in cuda_code
        assert "t.y = __crossgl_swizzle_value_0.x;" in cuda_code
        assert "t.x = __crossgl_swizzle_value_0.y;" in cuda_code
        assert "half2 __crossgl_swizzle_value_1 = b;" in cuda_code
        assert "t.x = (t.x + __crossgl_swizzle_value_1.x);" in cuda_code
        assert "t.y = (t.y + __crossgl_swizzle_value_1.y);" in cuda_code
        assert "__floats2half2_rn(t." not in cuda_code
        assert "t.yx" not in cuda_code

    def test_native_half2_constructor_operands_are_evaluated_once(self):
        source_code = """
        shader TestShader {
            compute {
                f16vec2 pick(f16vec2 a) { return a; }
                f16vec4 widen(f16vec4 d) { return d; }
                f16vec4 f(f16vec2 a, f16vec2 b, f16vec4 d, half h) {
                    f16vec4 c = f16vec4(pick(a), b);
                    f16vec4 e = f16vec4(widen(d).xy, a);
                    f16vec3 g = f16vec3(pick(b).yx, h);
                    return c + e + f16vec4(g, h);
                }
            }
        }
        """

        ast = Parser(Lexer(source_code).tokens).parse()
        cuda_code = CudaCodeGen().generate(ast)

        assert (
            "cgl_half4 c = cgl_cgl_half4_construct_half2_xy_half2_xy(pick(a), b);"
            in cuda_code
        )
        assert (
            "cgl_half4 e = cgl_cgl_half4_construct_cgl_half4_xy_half2_xy(widen(d), a);"
            in cuda_code
        )
        assert (
            "cgl_half3 g = cgl_cgl_half3_construct_half2_yx_half(pick(b), h);"
            in cuda_code
        )
        assert "return cgl_make_half4(arg0.x, arg0.y, arg1.x, arg1.y);" in cuda_code
        assert "return cgl_make_half3(arg0.y, arg0.x, arg1);" in cuda_code
        assert "pick(a).x" not in cuda_code
        assert "pick(b).y" not in cuda_code

    def test_half_vector_math_builtins_use_component_helpers(self):
        source_code = """
        shader TestShader {
            compute {
                f16vec3 f(f16vec3 h, f16vec4 q, f16vec3 e, half s) {
                    f16vec3 a = sin(h);
                    f16vec4 b = exp(q);
                    f16vec3 c = inversesqrt(h);
                    f16vec3 d = pow(h, e);
                    f16vec3 g = pow(h, s);
                    return a + b.xyz + c + d + g;
                }
                f16vec2 f2(f16vec2 h, f16vec2 e, half s) {
                    f16vec2 a = sin(h);
                    f16vec2 b = exp2(h);
                    f16vec2 c = inversesqrt(h);
                    f16vec2 d = pow(h, e);
                    f16vec2 g = pow(h, s);
                    f16vec2 fl = floor(h);
                    return a + b + c + d + g + fl;
                }
            }
        }
        """

        ast = Parser(Lexer(source_code).tokens).parse()
        cuda_code = CudaCodeGen().generate(ast)

        assert "cgl_half3 a = cgl_cgl_half3_sin(h);" in cuda_code
        assert "cgl_half4 b = cgl_cgl_half4_exp(q);" in cuda_code
        assert "cgl_half3 c = cgl_cgl_half3_inversesqrt(h);" in cuda_code
        assert "cgl_half3 d = cgl_cgl_half3_pow_vector(h, e);" in cuda_code
        assert "cgl_half3 g = cgl_cgl_half3_pow_scalar(h, s);" in cuda_code
        assert "half2 a = cgl_half2_sin(h);" in cuda_code
        assert "half2 b = cgl_half2_exp2(h);" in cuda_code
        assert "half2 c = cgl_half2_inversesqrt(h);" in cuda_code
        assert "half2 d = cgl_half2_pow_vector(h, e);" in cuda_code
        assert "half2 g = cgl_half2_pow_scalar(h, s);" in cuda_code
        assert "half2 fl = cgl_half2_floor(h);" in cuda_code
        assert "__float2half(sinf(__half2float(value.x)))" in cuda_code
        assert "__float2half(rsqrtf(__half2float(value.z)))" in cuda_code
        assert (
            "__float2half(powf(__half2float(base.y), __half2float(exponent.y)))"
            in cuda_code
        )
        assert (
            "__device__ inline cgl_half3 cgl_cgl_half3_pow_scalar"
            "(cgl_half3 base, half exponent)" in cuda_code
        )
        assert (
            "__floats2half2_rn(sinf(__half2float(value.x)), sinf(__half2float(value.y)))"
            in cuda_code
        )
        assert (
            "__floats2half2_rn(exp2f(__half2float(value.x)), exp2f(__half2float(value.y)))"
            in cuda_code
        )
        assert (
            "__floats2half2_rn(rsqrtf(__half2float(value.x)), rsqrtf(__half2float(value.y)))"
            in cuda_code
        )
        assert (
            "__floats2half2_rn(powf(__half2float(base.x), __half2float(exponent.x)), "
            "powf(__half2float(base.y), __half2float(exponent.y)))" in cuda_code
        )
        assert (
            "__floats2half2_rn(powf(__half2float(base.x), __half2float(exponent)), "
            "powf(__half2float(base.y), __half2float(exponent)))" in cuda_code
        )
        assert (
            "__floats2half2_rn(floorf(__half2float(value.x)), floorf(__half2float(value.y)))"
            in cuda_code
        )
        assert "sinf(h)" not in cuda_code
        assert "expf(q)" not in cuda_code
        assert "exp2f(h)" not in cuda_code
        assert "rsqrtf(h)" not in cuda_code
        assert "powf(h" not in cuda_code
        assert "floorf(h)" not in cuda_code

    def test_half_vector_constructor_splats_native_half2_component(self):
        source_code = """
        shader Widen {
            f16vec3 widen(float x) {
                f16vec2 b = f16vec2(x);
                return f16vec3(b.x);
            }
            f16vec4 widen4(float x) {
                f16vec2 b = f16vec2(x);
                return f16vec4(b.y);
            }
        }
        """

        cuda_code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

        assert "return cgl_make_half3(b.x, b.x, b.x);" in cuda_code
        assert "return cgl_make_half4(b.y, b.y, b.y, b.y);" in cuda_code
        assert "cgl_make_half3(b.x);" not in cuda_code
        assert "cgl_make_half4(b.y);" not in cuda_code

    def test_vector_with_scalar_constructor_operand_uses_scalar_helpers(self):
        source_code = """
        shader Scale {
            vec3 f(vec3 v, int i) {
                return v * float(i);
            }
            vec3 g(vec3 v, int i) {
                return float(i) - v;
            }
            ivec2 h(ivec2 v, float x) {
                return v + int(x);
            }
            vec4 k(vec4 v, int i) {
                return v / float(i) % float(i);
            }
        }
        """

        cuda_code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

        assert "return cgl_float3_mul_scalar(v, float(i));" in cuda_code
        assert "return cgl_scalar_sub_float3(float(i), v);" in cuda_code
        assert "return cgl_int2_add_scalar(v, int(x));" in cuda_code
        assert "cgl_float4_mod_scalar(cgl_float4_div_scalar(v, float(i))" in cuda_code
        assert "(v * float(i))" not in cuda_code
        assert "(float(i) - v)" not in cuda_code
        assert "(v + int(x))" not in cuda_code

    @pytest.mark.parametrize(
        "vector_type",
        [
            "vec4<f16>",
            "vec4<float16>",
            "vec4<half>",
            "f16vec4",
            "float16vec4",
            "half4",
        ],
    )
    def test_fp16_vec4_aliases_lower_to_cuda_half4_helper(self, vector_type):
        source_code = f"""
        shader TestShader {{
            compute {{
                {vector_type} tint({vector_type} input) {{
                    f16 scalar = f16(0.5);
                    {vector_type} from_scalars = {vector_type}(
                        1.0, scalar, input.z, input.w);
                    {vector_type} from_vector = {vector_type}(input);
                    {vector_type} from_swizzle = {vector_type}(input.wzyx);
                    {vector_type} combined = from_scalars + from_swizzle;
                    f16 component = from_scalars.w;
                    return {vector_type}(
                        combined.x, from_vector.y, component, input.x);
                }}
            }}
        }}
        """

        ast = Parser(Lexer(source_code).tokens).parse()
        cuda_code = CudaCodeGen().generate(ast)

        assert "#include <cuda_fp16.h>" in cuda_code
        assert "struct alignas(8) cgl_half4" in cuda_code
        assert "__device__ cgl_half4 tint(cgl_half4 input)" in cuda_code
        assert "half scalar = __float2half(0.5f);" in cuda_code
        assert (
            "cgl_half4 from_scalars = cgl_make_half4(1.0f, scalar, input.z, input.w);"
            in cuda_code
        )
        assert (
            "cgl_half4 from_vector = "
            "cgl_make_half4(input.x, input.y, input.z, input.w);" in cuda_code
        )
        assert (
            "cgl_half4 from_swizzle = "
            "cgl_make_half4(input.w, input.z, input.y, input.x);" in cuda_code
        )
        assert (
            "__device__ inline cgl_half4 cgl_cgl_half4_add("
            "cgl_half4 lhs, cgl_half4 rhs)" in cuda_code
        )
        assert "return cgl_make_half4((lhs.x + rhs.x)" in cuda_code
        assert "(lhs.w + rhs.w));" in cuda_code
        assert (
            "cgl_half4 combined = "
            "cgl_cgl_half4_add(from_scalars, from_swizzle);" in cuda_code
        )
        assert "from_scalars + from_swizzle" not in cuda_code
        assert "half component = from_scalars.w;" in cuda_code
        assert (
            "return cgl_make_half4(combined.x, from_vector.y, component, input.x);"
            in cuda_code
        )
        if vector_type != "half4":
            assert vector_type not in cuda_code

    @pytest.mark.parametrize(
        "vector_type",
        [
            "vec4<f16>",
            "vec4<float16>",
            "vec4<half>",
            "f16vec4",
            "float16vec4",
            "half4",
        ],
    )
    def test_fp16_wide_vector_alias_maps_emit_cuda_half4(self, vector_type):
        assert CudaCodeGen().convert_crossgl_type_to_cuda(vector_type) == "cgl_half4"

    def test_fp16_half3_and_half4_helpers_compile_together(self, tmp_path):
        source_code = """
        shader HalfVectorHelpers {
            compute {
                f16vec4 add(f16vec4 left, f16vec4 right) {
                    return left + right;
                }
            }
        }
        """
        codegen = CudaCodeGen()
        codegen.generate(Parser(Lexer(source_code).tokens).parse())
        codegen.require_cuda_half3_helper()
        helper_code = "\n\n".join(codegen.helper_functions.values())

        assert helper_code.count("inline half cgl_to_half(half value)") == 1
        assert "struct cgl_half3" in helper_code
        assert "struct alignas(8) cgl_half4" in helper_code
        assert "cgl_cgl_half4_add" in helper_code
        compile_half_vector_helpers_if_cxx_available(helper_code, tmp_path)

    def test_composite_vector_constructors_flatten_cuda_lanes(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    vec2 uv = vec2(0.25f, 0.5f);
                    vec4 color = vec4(uv, 0.75f, 1.0f);
                    vec3 normal = vec3(1.0f, 2.0f, 3.0f);
                    vec4 packed = vec4(normal, 1.0f);
                    vec3 rgb = vec3(color.rgb);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "float4 color = make_float4(uv.x, uv.y, 0.75f, 1.0f);" in cuda_code
        assert (
            "float4 packed = make_float4(normal.x, normal.y, normal.z, 1.0f);"
            in cuda_code
        )
        assert "float3 rgb = make_float3(color.x, color.y, color.z);" in cuda_code
        assert "make_float4(uv, 0.75, 1.0)" not in cuda_code
        assert "make_float4(uv, 0.75f, 1.0f)" not in cuda_code
        assert "make_float4(normal, 1.0)" not in cuda_code
        assert "make_float4(normal, 1.0f)" not in cuda_code
        assert "make_float3(make_float3(color.x, color.y, color.z))" not in cuda_code

    def test_typed_brace_vector_constructors_emit_cuda_make_functions(self):
        source_code = """
        shader TestShader {
            compute {
                vec2 makeUv() {
                    return vec2(0.25f, 0.5f);
                }

                void main() {
                    vec4 color = vec4{1.0f, 0.5f, 0.25f, 1.0f};
                    vec2 uv = vec2{0.25f, 0.5f};
                    vec4 packed = vec4{uv, 0.0f, 1.0f};
                    vec4 fromCall = vec4{makeUv(), 0.0f, 1.0f};
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "float4 color = make_float4(1.0f, 0.5f, 0.25f, 1.0f);" in cuda_code
        assert "float2 uv = make_float2(0.25f, 0.5f);" in cuda_code
        assert "float4 packed = make_float4(uv.x, uv.y, 0.0f, 1.0f);" in cuda_code
        assert (
            "float4 fromCall = "
            "cgl_float4_construct_float2_xy_float_float(makeUv(), 0.0f, 1.0f);"
            in cuda_code
        )
        assert "float4 color = float4(" not in cuda_code
        assert "float4 color = float4{" not in cuda_code
        assert "float4 packed = make_float4(uv, 0.0, 1.0)" not in cuda_code
        assert "float4 packed = make_float4(uv, 0.0f, 1.0f)" not in cuda_code
        assert "make_float4(makeUv().x, makeUv().y, 0.0, 1.0)" not in cuda_code
        assert "make_float4(makeUv().x, makeUv().y, 0.0f, 1.0f)" not in cuda_code

    def test_complex_scalar_vector_constructor_splats_use_cuda_helpers(self):
        source_code = """
        shader TestShader {
            compute {
                float makeWeight() {
                    return 0.5f;
                }

                int nextIndex() {
                    return 1;
                }

                bool nextFlag() {
                    return true;
                }

                void main() {
                    vec3 fromCall = vec3(makeWeight());
                    vec3 fromCast = vec3(nextIndex());
                    bvec4 fromBoolCall = bvec4(nextFlag());
                    bvec2 fromInt = bvec2(nextIndex());
                    vec3 simple = vec3(1.0f);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "__device__ inline float3 cgl_float3_splat(float value)" in cuda_code
        assert "__device__ inline uchar4 cgl_uchar4_splat(bool value)" in cuda_code
        assert "__device__ inline uchar2 cgl_uchar2_splat(bool value)" in cuda_code
        assert "float3 fromCall = cgl_float3_splat(makeWeight());" in cuda_code
        assert "float3 fromCast = cgl_float3_splat(nextIndex());" in cuda_code
        assert "uchar4 fromBoolCall = cgl_uchar4_splat(nextFlag());" in cuda_code
        assert "uchar2 fromInt = cgl_uchar2_splat(nextIndex());" in cuda_code
        assert "float3 simple = make_float3(1.0f, 1.0f, 1.0f);" in cuda_code
        assert "make_float3(makeWeight(), makeWeight(), makeWeight())" not in cuda_code
        assert "make_float3(nextIndex(), nextIndex(), nextIndex())" not in cuda_code
        assert "make_uchar4(nextFlag(), nextFlag()" not in cuda_code
        assert "make_uchar2(nextIndex(), nextIndex())" not in cuda_code

    def test_complex_composite_vector_constructors_use_cuda_helpers(self):
        source_code = """
        shader TestShader {
            compute {
                vec2 makeUv() {
                    return vec2(0.25f, 0.5f);
                }

                vec3 makeNormal() {
                    return vec3(0.0f, 1.0f, 0.0f);
                }

                vec4 makeColor() {
                    return vec4(1.0f, 2.0f, 3.0f, 4.0f);
                }

                float makeWeight() {
                    return 0.75f;
                }

                void main() {
                    vec4 color = vec4(makeUv(), 0.0f, 1.0f);
                    vec4 packed = vec4(makeNormal(), makeWeight());
                    vec3 rgb = vec3(makeColor().rgb);
                    vec2 uv = vec2(0.25f, 0.5f);
                    vec4 simple = vec4(uv, 0.0f, 1.0f);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert (
            "__device__ inline float4 "
            "cgl_float4_construct_float2_xy_float_float"
            "(float2 arg0, float arg1, float arg2)" in cuda_code
        )
        assert "return make_float4(arg0.x, arg0.y, arg1, arg2);" in cuda_code
        assert (
            "__device__ inline float4 cgl_float4_construct_float3_xyz_float"
            "(float3 arg0, float arg1)" in cuda_code
        )
        assert "return make_float4(arg0.x, arg0.y, arg0.z, arg1);" in cuda_code
        assert (
            "__device__ inline float3 cgl_float3_construct_float4_xyz(float4 arg0)"
            in cuda_code
        )
        assert "return make_float3(arg0.x, arg0.y, arg0.z);" in cuda_code
        assert (
            "float4 color = "
            "cgl_float4_construct_float2_xy_float_float(makeUv(), 0.0f, 1.0f);"
            in cuda_code
        )
        assert (
            "float4 packed = "
            "cgl_float4_construct_float3_xyz_float(makeNormal(), makeWeight());"
            in cuda_code
        )
        assert "float3 rgb = cgl_float3_construct_float4_xyz(makeColor());" in cuda_code
        assert "float4 simple = make_float4(uv.x, uv.y, 0.0f, 1.0f);" in cuda_code
        assert "make_float4(makeUv().x, makeUv().y, 0.0, 1.0)" not in cuda_code
        assert "make_float4(makeUv().x, makeUv().y, 0.0f, 1.0f)" not in cuda_code
        assert "make_float4(makeNormal().x, makeNormal().y" not in cuda_code
        assert (
            "make_float3(makeColor().x, makeColor().y, makeColor().z)" not in cuda_code
        )

    def test_vector_scalar_arithmetic_expands_cuda_components(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    float weight = 0.5f;
                    vec4 base = vec4(1.0f);
                    vec4 offset = vec4(0.25f, 0.5f, 0.75f, 1.0f);
                    vec4 scaled = base * weight;
                    vec4 biased = weight + base;
                    vec4 shifted = base - 1.0f;
                    vec4 divided = base / weight;
                    vec4 combined = base + offset;
                    base *= weight;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "float4 base = make_float4(1.0f, 1.0f, 1.0f, 1.0f);" in cuda_code
        assert "__device__ inline float4 cgl_float4_mul_scalar" in cuda_code
        assert "__device__ inline float4 cgl_scalar_add_float4" in cuda_code
        assert "__device__ inline float4 cgl_float4_sub_scalar" in cuda_code
        assert "__device__ inline float4 cgl_float4_div_scalar" in cuda_code
        assert "__device__ inline float4 cgl_float4_add" in cuda_code
        assert "float4 scaled = cgl_float4_mul_scalar(base, weight);" in cuda_code
        assert "float4 biased = cgl_scalar_add_float4(weight, base);" in cuda_code
        assert "float4 shifted = cgl_float4_sub_scalar(base, 1.0f);" in cuda_code
        assert "float4 divided = cgl_float4_div_scalar(base, weight);" in cuda_code
        assert "float4 combined = cgl_float4_add(base, offset);" in cuda_code
        assert "base = cgl_float4_mul_scalar(base, weight);" in cuda_code
        assert "(base * weight)" not in cuda_code
        assert "(weight + base)" not in cuda_code
        assert "make_float4(1.0);" not in cuda_code
        assert "make_float4(1.0f);" not in cuda_code

    def test_vector_unary_negation_uses_cuda_helpers(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    float x = 1.0;
                    float y = -x;
                    vec2 v2 = vec2(1.0, -2.0);
                    vec3 v3 = vec3(1.0, 2.0, 3.0);
                    vec4 v4 = vec4(1.0);
                    ivec3 iv = ivec3(1, -2, 3);
                    vec2 neg2 = -v2;
                    vec3 neg3 = -v3;
                    vec4 neg4 = -v4;
                    ivec3 negi = -iv;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "float y = -x;" in cuda_code
        assert "__device__ inline float2 cgl_float2_neg(float2 value)" in cuda_code
        assert "__device__ inline float3 cgl_float3_neg(float3 value)" in cuda_code
        assert "__device__ inline float4 cgl_float4_neg(float4 value)" in cuda_code
        assert "__device__ inline int3 cgl_int3_neg(int3 value)" in cuda_code
        assert "return make_float3((-value.x), (-value.y), (-value.z));" in cuda_code
        assert "return make_int3((-value.x), (-value.y), (-value.z));" in cuda_code
        assert "float2 neg2 = cgl_float2_neg(v2);" in cuda_code
        assert "float3 neg3 = cgl_float3_neg(v3);" in cuda_code
        assert "float4 neg4 = cgl_float4_neg(v4);" in cuda_code
        assert "int3 negi = cgl_int3_neg(iv);" in cuda_code
        assert "float2 neg2 = -v2;" not in cuda_code
        assert "float3 neg3 = -v3;" not in cuda_code
        assert "float4 neg4 = -v4;" not in cuda_code
        assert "int3 negi = -iv;" not in cuda_code

    def test_bool_vector_logical_not_uses_cuda_helpers(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    bool flag = true;
                    bool invFlag = !flag;
                    bvec2 m2 = bvec2(true, false);
                    bvec3 m3 = bvec3(true, false, true);
                    bvec4 m4 = bvec4(true, false, true, false);
                    bvec2 inv2 = !m2;
                    bvec3 inv3 = !m3;
                    bvec4 inv4 = !m4;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "bool invFlag = !flag;" in cuda_code
        assert "__device__ inline uchar2 cgl_uchar2_not(uchar2 value)" in cuda_code
        assert "__device__ inline uchar3 cgl_uchar3_not(uchar3 value)" in cuda_code
        assert "__device__ inline uchar4 cgl_uchar4_not(uchar4 value)" in cuda_code
        assert "return make_uchar3((!value.x), (!value.y), (!value.z));" in cuda_code
        assert "uchar2 inv2 = cgl_uchar2_not(m2);" in cuda_code
        assert "uchar3 inv3 = cgl_uchar3_not(m3);" in cuda_code
        assert "uchar4 inv4 = cgl_uchar4_not(m4);" in cuda_code
        assert "uchar2 inv2 = !m2;" not in cuda_code
        assert "uchar3 inv3 = !m3;" not in cuda_code
        assert "uchar4 inv4 = !m4;" not in cuda_code

    def test_bool_vector_logical_binary_ops_expand_cuda_components(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    bool aFlag = true;
                    bool bFlag = false;
                    bool scalarAnd = aFlag && bFlag;
                    bool scalarOr = aFlag || bFlag;
                    bvec3 a = bvec3(true, false, true);
                    bvec3 b = bvec3(false, true, true);
                    bvec3 both = a && b;
                    bvec3 either = a || b;
                    bvec3 scalarRight = a && true;
                    bvec3 scalarLeft = false || b;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "bool scalarAnd = (aFlag && bFlag);" in cuda_code
        assert "bool scalarOr = (aFlag || bFlag);" in cuda_code
        assert (
            "uchar3 both = make_uchar3((a.x && b.x), (a.y && b.y), "
            "(a.z && b.z));" in cuda_code
        )
        assert (
            "uchar3 either = make_uchar3((a.x || b.x), (a.y || b.y), "
            "(a.z || b.z));" in cuda_code
        )
        assert (
            "uchar3 scalarRight = make_uchar3((a.x && true), "
            "(a.y && true), (a.z && true));" in cuda_code
        )
        assert (
            "uchar3 scalarLeft = make_uchar3((false || b.x), "
            "(false || b.y), (false || b.z));" in cuda_code
        )
        assert "uchar3 both = (a && b);" not in cuda_code
        assert "uchar3 either = (a || b);" not in cuda_code
        assert "uchar3 scalarRight = (a && true);" not in cuda_code
        assert "uchar3 scalarLeft = (false || b);" not in cuda_code

    def test_bool_vector_ternary_condition_expands_cuda_components(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    bool cond = true;
                    bvec3 mask = bvec3(true, false, true);
                    vec3 a = vec3(1.0f, 2.0f, 3.0f);
                    vec3 b = vec3(4.0f, 5.0f, 6.0f);
                    vec3 scalarSelected = cond ? a : b;
                    vec3 laneSelected = mask ? a : b;
                    vec3 scalarArms = mask ? 1.0f : 0.0f;
                    vec3 mixedArm = mask ? a : 0.0f;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "float3 scalarSelected = (cond ? a : b);" in cuda_code
        assert (
            "float3 laneSelected = make_float3((mask.x ? a.x : b.x), "
            "(mask.y ? a.y : b.y), (mask.z ? a.z : b.z));" in cuda_code
        )
        assert (
            "float3 scalarArms = make_float3((mask.x ? 1.0f : 0.0f), "
            "(mask.y ? 1.0f : 0.0f), (mask.z ? 1.0f : 0.0f));" in cuda_code
        )
        assert (
            "float3 mixedArm = make_float3((mask.x ? a.x : 0.0f), "
            "(mask.y ? a.y : 0.0f), (mask.z ? a.z : 0.0f));" in cuda_code
        )
        assert "float3 laneSelected = (mask ? a : b);" not in cuda_code
        assert "float3 scalarArms = (mask ? 1.0 : 0.0);" not in cuda_code
        assert "float3 scalarArms = (mask ? 1.0f : 0.0f);" not in cuda_code
        assert "float3 mixedArm = (mask ? a : 0.0);" not in cuda_code
        assert "float3 mixedArm = (mask ? a : 0.0f);" not in cuda_code

    def test_integer_vector_bitwise_ops_expand_cuda_components(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    ivec3 a = ivec3(1, 2, 3);
                    ivec3 b = ivec3(4, 5, 6);
                    ivec3 anded = a & b;
                    ivec3 ored = a | b;
                    ivec3 xored = a ^ b;
                    ivec3 shiftLeftScalar = a << 1;
                    ivec3 shiftRightVec = b >> a;
                    uvec4 ua = uvec4(1, 2, 3, 4);
                    uvec4 ub = uvec4(4, 3, 2, 1);
                    uvec4 uanded = ua & ub;
                    uvec4 ushift = ua >> 1;
                    int scalar = 1 & 3;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "int scalar = (1 & 3);" in cuda_code
        assert (
            "int3 anded = make_int3((a.x & b.x), (a.y & b.y), (a.z & b.z));"
            in cuda_code
        )
        assert (
            "int3 ored = make_int3((a.x | b.x), (a.y | b.y), (a.z | b.z));" in cuda_code
        )
        assert (
            "int3 xored = make_int3((a.x ^ b.x), (a.y ^ b.y), (a.z ^ b.z));"
            in cuda_code
        )
        assert (
            "int3 shiftLeftScalar = make_int3((a.x << 1), "
            "(a.y << 1), (a.z << 1));" in cuda_code
        )
        assert (
            "int3 shiftRightVec = make_int3((b.x >> a.x), "
            "(b.y >> a.y), (b.z >> a.z));" in cuda_code
        )
        assert (
            "uint4 uanded = make_uint4((ua.x & ub.x), (ua.y & ub.y), "
            "(ua.z & ub.z), (ua.w & ub.w));" in cuda_code
        )
        assert (
            "uint4 ushift = make_uint4((ua.x >> 1), (ua.y >> 1), "
            "(ua.z >> 1), (ua.w >> 1));" in cuda_code
        )
        assert "int3 anded = (a & b);" not in cuda_code
        assert "int3 shiftLeftScalar = (a << 1);" not in cuda_code
        assert "uint4 uanded = (ua & ub);" not in cuda_code
        assert "uint4 ushift = (ua >> 1);" not in cuda_code

    def test_integer_vector_compound_bitwise_assignments_expand_cuda_components(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    ivec3 a = ivec3(1, 2, 3);
                    ivec3 b = ivec3(4, 5, 6);
                    a &= b;
                    a |= b;
                    a ^= b;
                    a <<= 1;
                    b >>= a;
                    uvec4 ua = uvec4(1, 2, 3, 4);
                    uvec4 ub = uvec4(4, 3, 2, 1);
                    ua &= ub;
                    ua >>= 1;
                    int scalar = 7;
                    scalar &= 3;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "scalar &= 3;" in cuda_code
        assert "a = make_int3((a.x & b.x), (a.y & b.y), (a.z & b.z));" in cuda_code
        assert "a = make_int3((a.x | b.x), (a.y | b.y), (a.z | b.z));" in cuda_code
        assert "a = make_int3((a.x ^ b.x), (a.y ^ b.y), (a.z ^ b.z));" in cuda_code
        assert "a = make_int3((a.x << 1), (a.y << 1), (a.z << 1));" in cuda_code
        assert "b = make_int3((b.x >> a.x), (b.y >> a.y), (b.z >> a.z));" in cuda_code
        assert (
            "ua = make_uint4((ua.x & ub.x), (ua.y & ub.y), "
            "(ua.z & ub.z), (ua.w & ub.w));" in cuda_code
        )
        assert (
            "ua = make_uint4((ua.x >> 1), (ua.y >> 1), "
            "(ua.z >> 1), (ua.w >> 1));" in cuda_code
        )
        assert "a &= b;" not in cuda_code
        assert "a |= b;" not in cuda_code
        assert "a ^= b;" not in cuda_code
        assert "a <<= 1;" not in cuda_code
        assert "b >>= a;" not in cuda_code
        assert "ua &= ub;" not in cuda_code
        assert "ua >>= 1;" not in cuda_code

    def test_vector_modulo_uses_cuda_helpers(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    vec3 a = vec3(5.5f, 6.5f, 7.5f);
                    vec3 b = vec3(2.0f, 2.5f, 3.0f);
                    vec3 vf = a % b;
                    vec3 vs = a % 2.0f;
                    vec3 sv = 10.0f % b;
                    vec3 builtin = mod(a, b);
                    a %= b;
                    dvec2 da = dvec2(5.5f, 6.5f);
                    dvec2 db = dvec2(2.0f, 2.5f);
                    dvec2 dm = da % db;
                    da %= db;
                    ivec3 ia = ivec3(5, 6, 7);
                    ivec3 ib = ivec3(2, 3, 4);
                    ivec3 im = ia % ib;
                    ivec3 ims = ia % 2;
                    ia %= ib;
                    uvec4 ua = uvec4(5, 6, 7, 8);
                    uvec4 ub = uvec4(2, 3, 4, 5);
                    uvec4 um = ua % ub;
                    ua %= ub;
                    int scalar = 5 % 2;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "int scalar = (5 % 2);" in cuda_code
        # `%` and `%=` are the truncated remainder (fmodf); mod() floors.
        assert (
            "return make_float3(fmodf(lhs.x, rhs.x), "
            "fmodf(lhs.y, rhs.y), fmodf(lhs.z, rhs.z));" in cuda_code
        )
        assert (
            "return make_double2(fmod(lhs.x, rhs.x), fmod(lhs.y, rhs.y));" in cuda_code
        )
        assert (
            "__device__ inline float3 cgl_float3_glsl_mod(float3 lhs, float3 rhs)"
            in cuda_code
        )
        assert "(lhs.x - rhs.x * floorf(lhs.x / rhs.x))" in cuda_code
        assert "__device__ inline int3 cgl_int3_mod(int3 lhs, int3 rhs)" in cuda_code
        assert (
            "__device__ inline uint4 cgl_uint4_mod(uint4 lhs, uint4 rhs)" in cuda_code
        )
        assert "float3 vf = cgl_float3_mod(a, b);" in cuda_code
        assert "float3 vs = cgl_float3_mod_scalar(a, 2.0f);" in cuda_code
        assert "float3 sv = cgl_scalar_mod_float3(10.0f, b);" in cuda_code
        assert "float3 builtin = cgl_float3_glsl_mod(a, b);" in cuda_code
        assert "a = cgl_float3_mod(a, b);" in cuda_code
        assert "double2 dm = cgl_double2_mod(da, db);" in cuda_code
        assert "da = cgl_double2_mod(da, db);" in cuda_code
        assert "int3 im = cgl_int3_mod(ia, ib);" in cuda_code
        assert "int3 ims = cgl_int3_mod_scalar(ia, 2);" in cuda_code
        assert "ia = cgl_int3_mod(ia, ib);" in cuda_code
        assert "uint4 um = cgl_uint4_mod(ua, ub);" in cuda_code
        assert "ua = cgl_uint4_mod(ua, ub);" in cuda_code
        assert "float3 vf = (a % b);" not in cuda_code
        assert "float3 builtin = fmodf(a, b);" not in cuda_code

    def test_scalar_float_remainder_is_truncated_fmodf(self, tmp_path):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    float fa = 5.5f;
                    float fb = 2.0f;
                    float fm = fa % fb;
                    float flit = 5.5f % 2.0f;
                    fa %= fb;
                    double da = 5.5f;
                    double db = 2.0f;
                    double dm = da % db;
                    da %= db;
                    int ia = 5;
                    int ib = 2;
                    int im = ia % ib;
                    ia %= ib;
                    uint ua = 5;
                    uint ub = 2;
                    uint um = ua % ub;
                    ua %= ub;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        # `%` and `%=` on floats are the truncated remainder, as in HLSL, MSL and C.
        assert "float fm = fmodf(fa, fb);" in cuda_code
        assert "float flit = fmodf(5.5f, 2.0f);" in cuda_code
        assert "fa = fmodf(fa, fb);" in cuda_code
        assert "double dm = fmod(da, db);" in cuda_code
        assert "da = fmod(da, db);" in cuda_code
        assert "int im = (ia % ib);" in cuda_code
        assert "ia %= ib;" in cuda_code
        assert "uint um = (ua % ub);" in cuda_code
        assert "ua %= ub;" in cuda_code
        assert "fa %= fb;" not in cuda_code
        assert "da %= db;" not in cuda_code
        assert "floorf(" not in cuda_code
        assert "cgl_mod_float" not in cuda_code
        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_user_defined_mod_function_is_not_lowered_to_cuda_builtin(self):
        source_code = """
        shader TestShader {
            float mod(float x, float y) {
                return x + y;
            }

            compute {
                void main() {
                    float value = mod(1.0f, 2.0f);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "__device__ float mod(float x, float y)" in cuda_code
        assert "return (x + y);" in cuda_code
        assert "float value = mod(1.0f, 2.0f);" in cuda_code
        assert "cgl_mod_float" not in cuda_code

    def test_vector_comparisons_emit_cuda_bool_vector_constructors(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    vec3 a = vec3(1.0f, 2.0f, 3.0f);
                    vec3 b = vec3(1.0f, 0.0f, 4.0f);
                    bvec3 lt = a < b;
                    bvec3 le = a <= b;
                    bvec3 gt = a > b;
                    bvec3 ge = a >= 0.0f;
                    bvec3 scalarLeft = 1.0f < b;
                    vec4 c = vec4(1.0f);
                    vec4 d = vec4(2.0f);
                    bvec4 eq = c == d;
                    ivec2 ia = ivec2(1, 2);
                    ivec2 ib = ivec2(2, 2);
                    bvec2 ne = ia != ib;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert (
            "uchar3 lt = make_uchar3((a.x < b.x), (a.y < b.y), (a.z < b.z));"
            in cuda_code
        )
        assert (
            "uchar3 le = make_uchar3((a.x <= b.x), (a.y <= b.y), (a.z <= b.z));"
            in cuda_code
        )
        assert (
            "uchar3 gt = make_uchar3((a.x > b.x), (a.y > b.y), (a.z > b.z));"
            in cuda_code
        )
        assert (
            "uchar3 ge = make_uchar3((a.x >= 0.0f), (a.y >= 0.0f), (a.z >= 0.0f));"
            in cuda_code
        )
        assert (
            "uchar3 scalarLeft = make_uchar3((1.0f < b.x), "
            "(1.0f < b.y), (1.0f < b.z));" in cuda_code
        )
        assert (
            "uchar4 eq = make_uchar4((c.x == d.x), (c.y == d.y), "
            "(c.z == d.z), (c.w == d.w));" in cuda_code
        )
        assert "uchar2 ne = make_uchar2((ia.x != ib.x), (ia.y != ib.y));" in cuda_code
        assert "uchar3 lt = (a < b);" not in cuda_code
        assert "uchar4 eq = (c == d);" not in cuda_code
        assert "uchar2 ne = (ia != ib);" not in cuda_code

    def test_complex_vector_conditionals_emit_cuda_single_eval_helpers(self):
        source_code = """
        shader TestShader {
            compute {
                bvec3 makeMask() {
                    return bvec3(true, false, true);
                }

                bvec3 makeOtherMask() {
                    return bvec3(false, true, true);
                }

                bool nextFlag() {
                    return true;
                }

                vec3 makeA() {
                    return vec3(1.0f, 2.0f, 3.0f);
                }

                vec3 makeB() {
                    return vec3(4.0f, 5.0f, 6.0f);
                }

                float nextWeight() {
                    return 0.5f;
                }

                void main() {
                    bvec3 both = makeMask() && makeOtherMask();
                    bvec3 vectorScalar = makeMask() && nextFlag();
                    bvec3 scalarVector = nextFlag() || makeOtherMask();
                    bvec3 lt = makeA() < makeB();
                    bvec3 ge = makeA() >= nextWeight();
                    bvec3 scalarLeft = nextWeight() < makeB();
                    vec3 selected = makeMask() ? makeA() : makeB();
                    vec3 scalarBranch = makeMask() ? nextWeight() : 0.0f;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert (
            "__device__ inline uchar3 "
            "cgl_uchar3_logical_and_uchar3_xyz_uchar3_xyz"
            "(uchar3 arg0, uchar3 arg1)" in cuda_code
        )
        assert (
            "__device__ inline uchar3 cgl_uchar3_logical_and_uchar3_xyz_bool"
            "(uchar3 arg0, bool arg1)" in cuda_code
        )
        assert (
            "__device__ inline uchar3 cgl_uchar3_logical_or_bool_uchar3_xyz"
            "(bool arg0, uchar3 arg1)" in cuda_code
        )
        assert (
            "return make_uchar3((arg0.x && arg1.x), (arg0.y && arg1.y), "
            "(arg0.z && arg1.z));" in cuda_code
        )
        assert (
            "__device__ inline uchar3 "
            "cgl_uchar3_compare_lt_float3_xyz_float3_xyz"
            "(float3 arg0, float3 arg1)" in cuda_code
        )
        assert (
            "__device__ inline uchar3 cgl_uchar3_compare_ge_float3_xyz_float"
            "(float3 arg0, float arg1)" in cuda_code
        )
        assert (
            "__device__ inline uchar3 cgl_uchar3_compare_lt_float_float3_xyz"
            "(float arg0, float3 arg1)" in cuda_code
        )
        assert (
            "__device__ inline float3 "
            "cgl_float3_select_uchar3_xyz_float3_xyz_float3_xyz"
            "(uchar3 arg0, float3 arg1, float3 arg2)" in cuda_code
        )
        assert (
            "__device__ inline float3 cgl_float3_select_uchar3_xyz_float_float"
            "(uchar3 arg0, float arg1, float arg2)" in cuda_code
        )
        assert (
            "uchar3 both = "
            "cgl_uchar3_logical_and_uchar3_xyz_uchar3_xyz("
            "makeMask(), makeOtherMask());" in cuda_code
        )
        assert (
            "uchar3 vectorScalar = cgl_uchar3_logical_and_uchar3_xyz_bool("
            "makeMask(), nextFlag());" in cuda_code
        )
        assert (
            "uchar3 scalarVector = cgl_uchar3_logical_or_bool_uchar3_xyz("
            "nextFlag(), makeOtherMask());" in cuda_code
        )
        assert (
            "uchar3 lt = cgl_uchar3_compare_lt_float3_xyz_float3_xyz("
            "makeA(), makeB());" in cuda_code
        )
        assert (
            "uchar3 ge = cgl_uchar3_compare_ge_float3_xyz_float("
            "makeA(), nextWeight());" in cuda_code
        )
        assert (
            "uchar3 scalarLeft = cgl_uchar3_compare_lt_float_float3_xyz("
            "nextWeight(), makeB());" in cuda_code
        )
        assert (
            "float3 selected = "
            "cgl_float3_select_uchar3_xyz_float3_xyz_float3_xyz("
            "makeMask(), makeA(), makeB());" in cuda_code
        )
        assert (
            "float3 scalarBranch = cgl_float3_select_uchar3_xyz_float_float("
            "makeMask(), nextWeight(), 0.0f);" in cuda_code
        )
        assert "makeMask().x && makeOtherMask().x" not in cuda_code
        assert "makeA().x < makeB().x" not in cuda_code
        assert "makeMask().x ? makeA().x" not in cuda_code
        assert "makeMask().x ? nextWeight()" not in cuda_code

    def test_scalar_geometric_builtins_emit_cuda_math_calls(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    float f1 = 1.0;
                    float f2 = 2.0;
                    float fl = length(f1);
                    float fd = distance(f1, f2);
                    float fn = normalize(f1);

                    double d1 = 3.0;
                    double d2 = 4.0;
                    double dl = length(d1);
                    double dd = distance(d1, d2);
                    double dn = normalize(d1);

                    half h1 = half(1.0);
                    half h2 = half(2.0);
                    half hl = length(h1);
                    half hd = distance(h1, h2);
                    half hn = normalize(h1);

                    int i1 = 2;
                    bool b1 = true;

                    float hf = distance(h1, f1);
                    float f_lit = distance(f1, 1.0);
                    float fi = distance(f1, 1);
                    float hi = distance(h1, i1);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "float fl = fabsf(f1);" in cuda_code
        assert "float fd = fabsf(f1 - f2);" in cuda_code
        assert "float fn = (f1 / fabsf(f1));" in cuda_code
        assert "double dl = fabs(d1);" in cuda_code
        assert "double dd = fabs(d1 - d2);" in cuda_code
        assert "double dn = (d1 / fabs(d1));" in cuda_code
        assert "half hl = __float2half(fabsf(__half2float(h1)));" in cuda_code
        assert (
            "half hd = __float2half(fabsf(__half2float(h1) - __half2float(h2)));"
            in cuda_code
        )
        assert (
            "half hn = __float2half(__half2float(h1) / fabsf(__half2float(h1)));"
            in cuda_code
        )
        assert "float hf = fabsf(__half2float(h1) - f1);" in cuda_code
        assert "float f_lit = fabsf(f1 - 1.0f);" in cuda_code
        assert "float fi = fabsf(f1 - 1);" in cuda_code
        assert "float hi = fabsf(__half2float(h1) - i1);" in cuda_code
        assert "h1 - f1" not in cuda_code
        assert "h1 - i1" not in cuda_code
        assert "fabsf(f1 - b1)" not in cuda_code
        assert "length(" not in cuda_code
        assert "normalize(" not in cuda_code
        assert "distance(f1, f2)" not in cuda_code
        assert "distance(d1, d2)" not in cuda_code
        assert "distance(h1, h2)" not in cuda_code
        assert "distance(h1, f1)" not in cuda_code
        assert "distance(f1, 1.0)" not in cuda_code
        assert "distance(f1, 1)" not in cuda_code
        assert "distance(h1, i1)" not in cuda_code

    def test_distance_of_a_bool_operand_is_refused(self):
        # CUDA has no distance(); a call the generator cannot lower is refused rather than written as it stands.
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    float f1 = 1.0;
                    bool b1 = true;
                    float fb = distance(f1, b1);
                }
            }
        }
        """
        ast = Parser(Lexer(source_code).tokens).parse()

        with pytest.raises(CudaLoweringRefused, match="call to 'distance'"):
            CudaCodeGen().generate(ast)

    def test_scalar_normalize_evaluates_operand_once_and_distance_is_typed(self):
        source_code = """
        shader TestShader {
            float next(float x) {
                return x * 3.0 + 1.0;
            }
            float f(vec3 v, float a, half h) {
                float n = normalize(next(a));
                half hn = normalize(half(next(a)));
                vec3 m = v * distance(h, a);
                return n + float(hn) + m.x;
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "float n = cgl_normalize_float(next(a));" in cuda_code
        assert "half hn = cgl_normalize_half(__float2half(next(a)));" in cuda_code
        assert "return value / fabsf(value);" in cuda_code
        assert "return __float2half(widened / fabsf(widened));" in cuda_code
        assert cuda_code.count("next(a)") == 2
        assert (
            "float3 m = cgl_float3_mul_scalar(v, fabsf(__half2float(h) - a));"
            in cuda_code
        )

    def test_scalar_geometric_builtins_on_parameters_use_math_calls(self):
        source_code = """
        shader G {
            float f(float a, float b, half h, half k, double d, double e) {
                float x = length(a);
                float y = distance(a, b);
                float z = normalize(a);
                half w = distance(h, k);
                half v = length(h);
                half u = normalize(h);
                double q = distance(d, e) + length(d) + normalize(d);
                return x + y + z + float(w) + float(v) + float(u) + float(q);
            }
        }
        """

        code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

        assert "float x = fabsf(a);" in code
        assert "float y = fabsf(a - b);" in code
        assert "float z = (a / fabsf(a));" in code
        assert (
            "half w = __float2half(fabsf(__half2float(h) - __half2float(k)));" in code
        )
        assert "half v = __float2half(fabsf(__half2float(h)));" in code
        assert (
            "half u = __float2half(__half2float(h) / fabsf(__half2float(h)));" in code
        )
        assert "double q = ((fabs(d - e) + fabs(d)) + (d / fabs(d)));" in code
        for bare in ("length(a)", "distance(a, b)", "normalize(a)", "distance(h, k)"):
            assert f" = {bare};" not in code

    def test_integer_scalar_and_vector_geometric_builtins_lower_through_float(self):
        source_code = """
        shader G {
            int next_int(int x) {
                return x + 1;
            }
            float f(int i, int j, uint u, uint v, ivec3 iv, ivec3 jv, uvec2 uv, uvec2 wv, i64vec2 lv, i64vec2 mw) {
                float a = length(i);
                float b = distance(i, j);
                float c = normalize(i);
                float d = length(u);
                float du = distance(u, v);
                float nu_s = normalize(u);
                float dmu = distance(i, u);
                float e = length(iv);
                float g = distance(iv, jv);
                vec3 n = normalize(iv);
                float eu = length(uv);
                float gu = distance(uv, wv);
                vec2 nu = normalize(uv);
                float el = length(lv);
                float dl = distance(lv, mw);
                vec2 nl = normalize(lv);
                float cn = normalize(next_int(i));
                float ce = length(i + j);
                vec3 scaled = normalize(iv) * 2.0f;
                return a + b + c + d + du + nu_s + dmu + e + g + n.x + eu + gu + nu.x + el + dl + nl.x + cn + ce + scaled.x;
            }
        }
        """

        code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

        assert "float a = fabsf((float)i);" in code
        assert "float b = fabsf((float)i - (float)j);" in code
        assert "float c = ((float)i / fabsf((float)i));" in code
        assert "float d = fabsf((float)u);" in code
        assert "float du = fabsf((float)u - (float)v);" in code
        assert "float nu_s = ((float)u / fabsf((float)u));" in code
        assert "float dmu = fabsf((float)i - (float)u);" in code
        assert "float e = cgl_int3_length(iv);" in code
        assert "float g = cgl_int3_distance(iv, jv);" in code
        assert "float3 n = cgl_int3_normalize(iv);" in code
        assert "float eu = cgl_uint2_length(uv);" in code
        assert "float gu = cgl_uint2_distance(uv, wv);" in code
        assert "float2 nu = cgl_uint2_normalize(uv);" in code
        assert "float el = cgl_longlong2_length(lv);" in code
        assert "float dl = cgl_longlong2_distance(lv, mw);" in code
        assert "float2 nl = cgl_longlong2_normalize(lv);" in code
        assert "float cn = cgl_normalize_float((float)next_int(i));" in code
        assert "float ce = fabsf((float)(i + j));" in code
        assert (
            "float3 scaled = cgl_float3_mul_scalar(cgl_int3_normalize(iv), 2.0f);"
            in code
        )
        assert "__device__ inline float cgl_int3_length(int3 value)" in code
        assert "__device__ inline float cgl_int3_distance(int3 lhs, int3 rhs)" in code
        assert "__device__ inline float3 cgl_int3_normalize(int3 value)" in code
        assert "__device__ inline float cgl_uint2_length(uint2 value)" in code
        assert (
            "__device__ inline float cgl_uint2_distance(uint2 lhs, uint2 rhs)" in code
        )
        assert "__device__ inline float2 cgl_uint2_normalize(uint2 value)" in code
        assert "__device__ inline float cgl_longlong2_length(longlong2 value)" in code
        assert (
            "__device__ inline float cgl_longlong2_distance(longlong2 lhs, longlong2 rhs)"
            in code
        )
        assert (
            "__device__ inline float2 cgl_longlong2_normalize(longlong2 value)" in code
        )
        assert code.count("next_int(i)") == 1
        for bare in (
            "length(i)",
            "distance(i, j)",
            "normalize(i)",
            "length(u)",
            "normalize(u)",
            "distance(i, u)",
            "length(iv)",
            "distance(iv, jv)",
            "normalize(iv)",
            "distance(lv, mw)",
        ):
            assert f" {bare}" not in code and f"({bare}" not in code

    @pytest.mark.parametrize(
        ("params", "expr", "call"),
        [
            ("bvec3 b", "length(b)", "length"),
            ("bvec3 b", "distance(b, b)", "distance"),
            ("bvec3 b", "normalize(b).x", "normalize"),
            ("bool flag", "length(flag)", "length"),
            ("bool flag", "normalize(flag)", "normalize"),
            ("int i, bool flag", "distance(i, flag)", "distance"),
            ("ivec3 iv, vec3<i8> cv", "distance(iv, cv)", "distance"),
            ("vec3<i8> a, vec3<i16> b", "distance(a, b)", "distance"),
        ],
    )
    def test_bool_vector_geometric_builtins_remain_refused(self, params, expr, call):
        source_code = f"""
        shader G {{
            float f({params}) {{
                return {expr};
            }}
        }}
        """
        ast = Parser(Lexer(source_code).tokens).parse()

        with pytest.raises(CudaLoweringRefused, match=f"call to '{call}'"):
            CudaCodeGen().generate(ast)

    def test_vector_geometric_builtins_emit_cuda_helpers(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    vec3 a = vec3(1.0f, 2.0f, 3.0f);
                    vec3 b = vec3(4.0f, 5.0f, 6.0f);
                    float d = dot(a, b);
                    vec3 c = cross(a, b);
                    vec3 n = normalize(a);
                    float weight = 0.5f;
                    vec3 scaled = normalize(a) * weight;
                    vec3 wave = sin(a);
                    vec3 noisy = -1.0f + 2.0f * fract(sin(a) * 43758.5453f);
                    vec3 fresnel = (1.0f - a) * pow(max(1.0f - weight, 0.0f), 5.0f);
                    float l = length(a);
                    dvec2 da = dvec2(3.0f, 4.0f);
                    double dl = length(da);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert (
            "__device__ inline float cgl_float3_dot(float3 lhs, float3 rhs)"
            in cuda_code
        )
        assert (
            "__device__ inline float3 cgl_float3_cross(float3 lhs, float3 rhs)"
            in cuda_code
        )
        assert "__device__ inline float cgl_float3_length(float3 value)" in cuda_code
        assert (
            "__device__ inline float3 cgl_float3_normalize(float3 value)" in cuda_code
        )
        assert "__device__ inline float3 cgl_float3_sin(float3 value)" in cuda_code
        assert "__device__ inline double cgl_double2_length(double2 value)" in cuda_code
        assert (
            "return (lhs.x * rhs.x) + (lhs.y * rhs.y) + (lhs.z * rhs.z);" in cuda_code
        )
        assert (
            "return make_float3((lhs.y * rhs.z - lhs.z * rhs.y), "
            "(lhs.z * rhs.x - lhs.x * rhs.z), "
            "(lhs.x * rhs.y - lhs.y * rhs.x));" in cuda_code
        )
        assert (
            "return sqrtf((value.x * value.x) + "
            "(value.y * value.y) + (value.z * value.z));" in cuda_code
        )
        assert "float inv_length = 1.0f / cgl_float3_length(value);" in cuda_code
        assert "float d = cgl_float3_dot(a, b);" in cuda_code
        assert "float3 c = cgl_float3_cross(a, b);" in cuda_code
        assert "float3 n = cgl_float3_normalize(a);" in cuda_code
        assert (
            "float3 scaled = cgl_float3_mul_scalar(cgl_float3_normalize(a), weight);"
            in cuda_code
        )
        assert "float3 wave = cgl_float3_sin(a);" in cuda_code
        assert "cgl_float3_mul_scalar(cgl_float3_sin(a), 43758.5453f)" in cuda_code
        assert "cgl_scalar_mul_float3(2.0f, cgl_float3_fract" in cuda_code
        assert "cgl_float3_mul_scalar(cgl_scalar_sub_float3(1.0f, a), powf" in cuda_code
        assert "float l = cgl_float3_length(a);" in cuda_code
        assert "double dl = cgl_double2_length(da);" in cuda_code
        assert "float d = dot(a, b);" not in cuda_code
        assert "float3 c = cross(a, b);" not in cuda_code
        assert "float3 n = normalize(a);" not in cuda_code
        assert "sinf(a)" not in cuda_code
        assert "cgl_float3_normalize(a) * weight" not in cuda_code
        assert "2.0 * cgl_float3_fract" not in cuda_code
        assert "2.0f * cgl_float3_fract" not in cuda_code
        assert "float l = length(a);" not in cuda_code

    def test_half_vector_geometric_builtins_use_float_helpers(self):
        source_code = """
        shader G {
            half f(f16vec3 s, f16vec3 r, f16vec4 q) {
                half b = length(s);
                f16vec3 n = normalize(s);
                half d = distance(s, r);
                f16vec3 c = cross(s, r);
                half e = length(q);
                f16vec3 m = r * distance(s, r);
                return b + n.x + d + c.x + e + m.x;
            }
            float g(vec3 a, vec3 b) {
                return distance(a, b);
            }
        }
        """

        cuda_code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

        assert "half b = cgl_cgl_half3_length(s);" in cuda_code
        assert "cgl_half3 n = cgl_cgl_half3_normalize(s);" in cuda_code
        assert "half d = cgl_cgl_half3_distance(s, r);" in cuda_code
        assert "cgl_half3 c = cgl_cgl_half3_cross(s, r);" in cuda_code
        assert "half e = cgl_cgl_half4_length(q);" in cuda_code
        assert (
            "cgl_half3 m = cgl_cgl_half3_mul_scalar(r, cgl_cgl_half3_distance(s, r));"
            in cuda_code
        )
        assert "return cgl_float3_distance(a, b);" in cuda_code
        assert (
            "__device__ inline half cgl_cgl_half3_length(cgl_half3 value)" in cuda_code
        )
        assert "__float2half(sqrtf((__half2float(value.x) *" in cuda_code
        assert "float inv_length = 1.0f / sqrtf(" in cuda_code
        assert "float dx = __half2float(lhs.x) - __half2float(rhs.x);" in cuda_code
        assert "float dx = lhs.x - rhs.x;" in cuda_code
        assert (
            "(__half2float(lhs.y) * __half2float(rhs.z) - "
            "__half2float(lhs.z) * __half2float(rhs.y))" in cuda_code
        )
        for bare in ("length(s)", "normalize(s)", "distance(s, r)", "cross(s, r)"):
            assert f" = {bare};" not in cuda_code
        assert "return distance(a, b);" not in cuda_code

    def test_matrix_types_and_constructors_emit_cuda_names(self, tmp_path):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    mat2 transform = mat2(1.0f, 0.0f, 0.0f, 1.0f);
                    mat2 transform2 = mat2(1.0f);
                    mat2 combined = transform + transform2;
                    mat2 product = transform * transform2;
                    mat2 scaled = 2.0f * transform;
                    vec2 direction = vec2(1.0f, 2.0f);
                    vec2 transformed = transform * direction;
                    vec2 projected = direction * transform;
                    mat3x4 affine;
                    dmat2 precise = dmat2(1.0f, 0.0f, 0.0f, 1.0f);
                    dmat2 preciseProduct = precise * dmat2(1.0f);
                    dmat4x3 jacobian;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "float2x2 transform = float2x2(1.0f, 0.0f, 0.0f, 1.0f);" in cuda_code
        assert "float2x2 transform2 = float2x2(1.0f);" in cuda_code
        assert "float2x2 combined = (transform + transform2);" in cuda_code
        assert "float2x2 product = (transform * transform2);" in cuda_code
        assert "float2x2 scaled = (2.0f * transform);" in cuda_code
        assert "float2 transformed = (transform * direction);" in cuda_code
        assert "float2 projected = (direction * transform);" in cuda_code
        assert "float3x4 affine;" in cuda_code
        assert "double2x2 precise = double2x2(1.0f, 0.0f, 0.0f, 1.0f);" in cuda_code
        assert "double2x2 preciseProduct = (precise * double2x2(1.0f));" in cuda_code
        assert "double4x3 jacobian;" in cuda_code
        assert "__host__ __device__ explicit float2x2(float diagonal)" in cuda_code
        assert (
            "inline float2x2 operator*(const float2x2& lhs, " "const float2x2& rhs)"
        ) in cuda_code
        assert (
            "inline float2 operator*(const float2x2& lhs, const float2& rhs)"
            in cuda_code
        )
        assert (
            "inline float2 operator*(const float2& lhs, const float2x2& rhs)"
            in cuda_code
        )
        assert "MatrixType(" not in cuda_code
        assert " = mat2(" not in cuda_code
        assert " = dmat2(" not in cuda_code
        compile_matrix_helpers_if_cxx_available(
            matrix_type_helpers(),
            tmp_path,
        )

    def test_bool_vector_constructors_emit_cuda_names(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    bvec2 mask = bvec2(true, false);
                    bvec3 flags;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "uchar2 mask = make_uchar2(true, false);" in cuda_code
        assert "uchar3 flags;" in cuda_code
        assert "bvec2" not in cuda_code
        assert "bool2 mask" not in cuda_code
        assert "bool3 flags" not in cuda_code

    def test_generic_vector_constructors_emit_cuda_names(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    vec2<f64> precise = vec2<f64>(1.0f, 2.0f);
                    vec3<i32> index = vec3<i32>(1, 2, 3);
                    vec4<u32> mask = vec4<u32>(1, 2, 3, 4);
                    vec4<u8> bytes = vec4<u8>(1, 2, 3, 4);
                    vec2<i16> shorts = vec2<i16>(1, 2);
                    vec2<f16> halves = vec2<f16>(1.0f, 2.0f);
                    vec2<bool> flags = vec2<bool>(true, false);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "double2 precise = make_double2(1.0f, 2.0f);" in cuda_code
        assert "int3 index = make_int3(1, 2, 3);" in cuda_code
        assert "uint4 mask = make_uint4(1, 2, 3, 4);" in cuda_code
        assert "uchar4 bytes = make_uchar4(1, 2, 3, 4);" in cuda_code
        assert "short2 shorts = make_short2(1, 2);" in cuda_code
        assert "half2 halves = __floats2half2_rn(1.0f, 2.0f);" in cuda_code
        assert "uchar2 flags = make_uchar2(true, false);" in cuda_code
        assert "u84" not in cuda_code
        assert "i162" not in cuda_code
        assert "f162" not in cuda_code
        assert "vec2<" not in cuda_code
        assert "vec3<" not in cuda_code
        assert "vec4<" not in cuda_code

    def test_extended_math_builtins_emit_cuda_functions(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    float x = 2.5f;
                    float a = inversesqrt(x);
                    float b = round(x);
                    float c = trunc(x);
                    float d = mod(x, 2.0f);
                    float e = asin(x);
                    float f = atan2(x, 1.0f);
                    float g = exp2(x);
                    float h = log2(x);
                    float i = mix(0.0f, 1.0f, 0.25f);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "float a = rsqrtf(x);" in cuda_code
        assert "float b = roundf(x);" in cuda_code
        assert "float c = truncf(x);" in cuda_code
        assert (
            "__device__ inline float cgl_mod_float(float lhs, float rhs)" in cuda_code
        )
        assert "return lhs - rhs * floorf(lhs / rhs);" in cuda_code
        assert "float d = cgl_mod_float(x, 2.0f);" in cuda_code
        assert "float e = asinf(x);" in cuda_code
        assert "float f = atan2f(x, 1.0f);" in cuda_code
        assert "float g = exp2f(x);" in cuda_code
        assert "float h = log2f(x);" in cuda_code
        assert "float i = (0.0f + ((1.0f - 0.0f) * 0.25f));" in cuda_code
        assert "float i = lerp(0.0, 1.0, 0.25);" not in cuda_code
        assert "float i = lerp(0.0f, 1.0f, 0.25f);" not in cuda_code
        assert "inversesqrt(" not in cuda_code
        assert "mod(" not in cuda_code
        assert "fmodf(" not in cuda_code
        assert "mix(" not in cuda_code
        assert "atan2(" not in cuda_code

    def test_inverse_sqrt_aliases_lower_to_cuda_inverse_sqrt_math(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    float x = 4.0;
                    float a = inverseSqrt(x);
                    float h = rsqrt(x);

                    double dx = 4.0;
                    double da = inverseSqrt(dx);
                    double dh = rsqrt(dx);

                    vec3 v = vec3(4.0, 9.0, 16.0);
                    vec3 va = inverseSqrt(v);
                    vec3 vh = rsqrt(v);

                    dvec2 dv = dvec2(4.0, 9.0);
                    dvec2 dva = inverseSqrt(dv);
                    dvec2 dvh = rsqrt(dv);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "float a = rsqrtf(x);" in cuda_code
        assert "float h = rsqrtf(x);" in cuda_code
        assert "double da = (1.0 / sqrt(dx));" in cuda_code
        assert "double dh = (1.0 / sqrt(dx));" in cuda_code
        assert (
            "__device__ inline float3 cgl_float3_inversesqrt(float3 value)" in cuda_code
        )
        assert (
            "return make_float3(rsqrtf(value.x), rsqrtf(value.y), "
            "rsqrtf(value.z));" in cuda_code
        )
        assert (
            "__device__ inline double2 cgl_double2_inversesqrt(double2 value)"
            in cuda_code
        )
        assert (
            "return make_double2((1.0 / sqrt(value.x)), "
            "(1.0 / sqrt(value.y)));" in cuda_code
        )
        assert "float3 va = cgl_float3_inversesqrt(v);" in cuda_code
        assert "float3 vh = cgl_float3_inversesqrt(v);" in cuda_code
        assert "double2 dva = cgl_double2_inversesqrt(dv);" in cuda_code
        assert "double2 dvh = cgl_double2_inversesqrt(dv);" in cuda_code
        assert "inverseSqrt(" not in cuda_code
        assert " rsqrt(" not in cuda_code

    def test_user_defined_inverse_sqrt_aliases_are_not_lowered_to_cuda_builtins(self):
        source_code = """
        shader TestShader {
            compute {
                float inverseSqrt(float x) {
                    return x + 1.0f;
                }

                float rsqrt(float x) {
                    return x - 1.0f;
                }

                void main() {
                    float value = inverseSqrt(4.0f);
                    float hlslValue = rsqrt(4.0f);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "__device__ float inverseSqrt(float x)" in cuda_code
        # rsqrt is a CUDA math function, so the user function is renamed (issue #3326).
        assert "__device__ float rsqrt_fn(float x)" in cuda_code
        assert "float value = inverseSqrt(4.0f);" in cuda_code
        assert "float hlslValue = rsqrt_fn(4.0f);" in cuda_code
        assert "float value = rsqrtf(4.0);" not in cuda_code
        assert "float value = rsqrtf(4.0f);" not in cuda_code
        assert "float hlslValue = rsqrtf(4.0);" not in cuda_code
        assert "float hlslValue = rsqrtf(4.0f);" not in cuda_code

    def test_inverse_sqrt_aliases_feed_cuda_bitcasts(self, tmp_path):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    float x = 4.0;
                    vec3 v = vec3(4.0, 9.0, 16.0);

                    uint scalarR = asuint(rsqrt(x));
                    uint scalarI = floatBitsToUint(inverseSqrt(x));
                    uvec3 vectorR = asuint(rsqrt(v));
                    uvec3 vectorI = floatBitsToUint(inverseSqrt(v));
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "uint scalarR = __float_as_uint(rsqrtf(x));" in cuda_code
        assert "uint scalarI = __float_as_uint(rsqrtf(x));" in cuda_code
        assert (
            "uint3 vectorR = "
            "cgl_float3_to_uint3_bitcast(cgl_float3_inversesqrt(v));" in cuda_code
        )
        assert (
            "uint3 vectorI = "
            "cgl_float3_to_uint3_bitcast(cgl_float3_inversesqrt(v));" in cuda_code
        )
        assert "asuint(" not in cuda_code
        assert "floatBitsToUint(" not in cuda_code
        assert "inverseSqrt(" not in cuda_code
        assert " rsqrt(" not in cuda_code
        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_64bit_bitcast_builtins_lower_to_cuda_intrinsics(self, tmp_path):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    double d = 1.0;
                    int64_t l = 1;
                    int64_t bits = doubleBitsToLong(d);
                    double fromBits = longBitsToDouble(l);
                    double roundTrip = longBitsToDouble(doubleBitsToLong(d));
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "bits = __double_as_longlong(d);" in cuda_code
        assert "fromBits = __longlong_as_double(l);" in cuda_code
        round_trip = "roundTrip = __longlong_as_double(__double_as_longlong(d));"
        assert round_trip in cuda_code
        assert "doubleBitsToLong" not in cuda_code
        assert "longBitsToDouble" not in cuda_code
        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    @pytest.mark.parametrize(
        ("declaration", "call", "reason"),
        [
            (
                "dvec2 v = dvec2(1.0, 2.0);",
                "int64_t bits = doubleBitsToLong(v);",
                "doubleBitsToLong of double2",
            ),
            (
                "i64vec2 v = i64vec2(1, 2);",
                "double value = longBitsToDouble(v);",
                "longBitsToDouble of i64vec2",
            ),
        ],
    )
    def test_64bit_bitcast_of_a_vector_is_refused(self, declaration, call, reason):
        source_code = f"""
        shader TestShader {{
            compute {{
                void main() {{
                    {declaration}
                    {call}
                }}
            }}
        }}
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        with pytest.raises(CudaLoweringRefused, match=reason) as refusal:
            CudaCodeGen().generate(ast)
        assert refusal.value.code == "project.translate.cuda-lowering-unsupported"

    @pytest.mark.parametrize(
        "source_code",
        [
            """
            shader TestShader {
                compute {
                    void main() {
                        int mode = 1;
                        dvec2 v = dvec2(1.0, 2.0);
                        int64_t bits = 0;
                        match mode {
                            0 => {
                                bits = doubleBitsToLong(v);
                            }
                            _ => {
                                bits = 1;
                            }
                        }
                    }
                }
            }
            """,
            """
            shader TestShader {
                compute {
                    void main() {
                        int mode = 1;
                        dvec2 v = dvec2(1.0, 2.0);
                        int64_t bits = match mode {
                            0 => doubleBitsToLong(v),
                            _ => int64_t(1),
                        };
                    }
                }
            }
            """,
            """
            shader TestShader {
                int64_t pick(int mode, dvec2 v) {
                    return match mode {
                        0 => doubleBitsToLong(v),
                        _ => int64_t(1),
                    };
                }

                compute {
                    void main() {
                        int64_t bits = pick(1, dvec2(1.0, 2.0));
                    }
                }
            }
            """,
        ],
        ids=["statement", "expression", "return"],
    )
    def test_cuda_lowering_refusal_inside_a_match_arm_is_raised(self, source_code):
        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        with pytest.raises(CudaLoweringRefused, match="doubleBitsToLong of double2"):
            CudaCodeGen().generate(ast)

    def test_glsl_bitcast_builtins_lower_to_cuda_intrinsics(self, tmp_path):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    float f = 1.0;
                    int i = 1;
                    uint u = 1u;
                    vec3 v = vec3(1.0, 2.0, 3.0);
                    ivec3 iv = ivec3(1, 2, 3);
                    uvec3 uv = uvec3(1u, 2u, 3u);

                    int signedBits = floatBitsToInt(f);
                    uint unsignedBits = floatBitsToUint(f);
                    float fromInt = intBitsToFloat(i);
                    float fromUint = uintBitsToFloat(u);
                    ivec3 vectorBits = floatBitsToInt(v);
                    uvec3 unsignedVectorBits = floatBitsToUint(v);
                    vec3 fromSignedVector = intBitsToFloat(iv);
                    vec3 fromUnsignedVector = uintBitsToFloat(uv);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "int signedBits = __float_as_int(f);" in cuda_code
        assert "uint unsignedBits = __float_as_uint(f);" in cuda_code
        assert "float fromInt = __int_as_float(i);" in cuda_code
        assert "float fromUint = __uint_as_float(u);" in cuda_code
        assert (
            "__device__ inline int3 cgl_float3_to_int3_bitcast(float3 value)"
            in cuda_code
        )
        assert (
            "return make_int3(__float_as_int(value.x), __float_as_int(value.y), "
            "__float_as_int(value.z));" in cuda_code
        )
        assert (
            "__device__ inline uint3 cgl_float3_to_uint3_bitcast(float3 value)"
            in cuda_code
        )
        assert (
            "__device__ inline float3 cgl_int3_to_float3_bitcast(int3 value)"
            in cuda_code
        )
        assert (
            "__device__ inline float3 cgl_uint3_to_float3_bitcast(uint3 value)"
            in cuda_code
        )
        assert "int3 vectorBits = cgl_float3_to_int3_bitcast(v);" in cuda_code
        assert "uint3 unsignedVectorBits = cgl_float3_to_uint3_bitcast(v);" in cuda_code
        assert "float3 fromSignedVector = cgl_int3_to_float3_bitcast(iv);" in cuda_code
        assert (
            "float3 fromUnsignedVector = cgl_uint3_to_float3_bitcast(uv);" in cuda_code
        )
        assert "floatBitsToInt(" not in cuda_code
        assert "floatBitsToUint(" not in cuda_code
        assert "intBitsToFloat(" not in cuda_code
        assert "uintBitsToFloat(" not in cuda_code
        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_hlsl_as_bitcast_aliases_lower_to_cuda_intrinsics(self, tmp_path):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    float f = 1.0;
                    int i = 1;
                    uint u = 1u;
                    vec3 v = vec3(1.0, 2.0, 3.0);
                    ivec3 iv = ivec3(1, 2, 3);
                    uvec3 uv = uvec3(1u, 2u, 3u);

                    uint unsignedFromFloat = asuint(f);
                    int signedFromFloat = asint(f);
                    float floatFromInt = asfloat(i);
                    float floatFromUint = asfloat(u);
                    uint unsignedFromInt = asuint(i);
                    int signedFromUint = asint(u);
                    uvec3 unsignedVector = asuint(v);
                    ivec3 signedVector = asint(v);
                    vec3 floatFromSignedVector = asfloat(iv);
                    vec3 floatFromUnsignedVector = asfloat(uv);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "uint unsignedFromFloat = __float_as_uint(f);" in cuda_code
        assert "int signedFromFloat = __float_as_int(f);" in cuda_code
        assert "float floatFromInt = __int_as_float(i);" in cuda_code
        assert "float floatFromUint = __uint_as_float(u);" in cuda_code
        assert "uint unsignedFromInt = static_cast<unsigned int>(i);" in cuda_code
        assert "int signedFromUint = static_cast<int>(u);" in cuda_code
        assert "uint3 unsignedVector = cgl_float3_to_uint3_bitcast(v);" in cuda_code
        assert "int3 signedVector = cgl_float3_to_int3_bitcast(v);" in cuda_code
        assert (
            "float3 floatFromSignedVector = cgl_int3_to_float3_bitcast(iv);"
            in cuda_code
        )
        assert (
            "float3 floatFromUnsignedVector = cgl_uint3_to_float3_bitcast(uv);"
            in cuda_code
        )
        assert "asuint(" not in cuda_code
        assert "asint(" not in cuda_code
        assert "asfloat(" not in cuda_code
        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_user_defined_bitcast_function_names_are_preserved(self):
        source_code = """
        shader TestShader {
            compute {
                int floatBitsToInt(float value) {
                    return 7;
                }

                float asfloat(uint value) {
                    return 1.0f;
                }

                void main() {
                    int signedBits = floatBitsToInt(1.0f);
                    float fromUint = asfloat(1u);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "__device__ int floatBitsToInt(float value)" in cuda_code
        assert "__device__ float asfloat(uint value)" in cuda_code
        assert "int signedBits = floatBitsToInt(1.0f);" in cuda_code
        assert "float fromUint = asfloat(1u);" in cuda_code
        assert "__float_as_int(1.0)" not in cuda_code
        assert "__float_as_int(1.0f)" not in cuda_code
        assert "__uint_as_float(1u)" not in cuda_code

    def test_integer_bit_builtins_lower_to_cuda_intrinsics(self):
        source_code = """
        shader CudaIntegerBitBuiltins {
            compute {
                void main(uint3 tid @ gl_GlobalInvocationID) {
                    uvec3 mask = uvec3(tid.x, tid.y, tid.z);
                    int3 signedMask = int3(tid.x, tid.y, tid.z);

                    uvec3 counts = bitCount(mask);
                    uvec3 signedCounts = bitCount(signedMask);
                    uvec3 reversed = bitfieldReverse(mask);
                    int3 signedReversed = bitfieldReverse(signedMask);
                    uvec3 lowBits = findLSB(mask);
                    uvec3 highBits = findMSB(mask);
                    int3 signedHighBits = findMSB(signedMask);
                    uint aliasCount = countbits(tid.x);
                    uint aliasReverse = reversebits(tid.y);
                    uint aliasLow = firstbitlow(tid.z);
                    uint aliasHigh = firstbithigh(tid.x);
                }
            }
        }
        """

        cuda_code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

        # bitCount returns int components (GLSL 4.60, 8.8).
        assert "__device__ inline int3 cgl_uint3_bitCount(uint3 value)" in cuda_code
        assert (
            "return make_int3(__popc(value.x), __popc(value.y), __popc(value.z));" in (
                cuda_code
            )
        )
        assert "__device__ inline int3 cgl_int3_bitCount(int3 value)" in cuda_code
        assert "__popc(static_cast<unsigned int>(value.x))" in cuda_code
        assert (
            "__device__ inline uint3 cgl_uint3_bitfieldReverse(uint3 value)"
            in cuda_code
        )
        assert (
            "__device__ inline int3 cgl_int3_bitfieldReverse(int3 value)" in cuda_code
        )
        assert "static_cast<int>(__brev(static_cast<unsigned int>(value.x)))" in (
            cuda_code
        )
        assert "__device__ inline uint3 cgl_uint3_findLSB(uint3 value)" in cuda_code
        assert "__device__ inline uint3 cgl_uint3_findMSB(uint3 value)" in cuda_code
        assert "__device__ inline int3 cgl_int3_findMSB(int3 value)" in cuda_code
        assert "(31 - __clz(~(value.x)))" in cuda_code

        # The uvec3 locals take the int3 counts through an implicit conversion.
        assert (
            "uint3 counts = cgl_convert_to_uint3(cgl_uint3_bitCount(mask));"
            in cuda_code
        )
        assert (
            "uint3 signedCounts = cgl_convert_to_uint3(cgl_int3_bitCount(signedMask));"
            in cuda_code
        )
        assert "uint3 reversed = cgl_uint3_bitfieldReverse(mask);" in cuda_code
        assert "int3 signedReversed = cgl_int3_bitfieldReverse(signedMask);" in (
            cuda_code
        )
        assert "uint3 lowBits = cgl_uint3_findLSB(mask);" in cuda_code
        assert "uint3 highBits = cgl_uint3_findMSB(mask);" in cuda_code
        assert "int3 signedHighBits = cgl_int3_findMSB(signedMask);" in cuda_code
        assert "uint aliasCount = __popc(" in cuda_code
        assert "uint aliasReverse = __brev(" in cuda_code
        assert "uint aliasLow = (__ffs(" in cuda_code
        assert "uint aliasHigh = ((" in cuda_code
        assert "__clz(" in cuda_code
        assert "= bitCount(" not in cuda_code
        assert "= bitfieldReverse(" not in cuda_code
        assert "= findLSB(" not in cuda_code
        assert "= findMSB(" not in cuda_code
        assert "countbits(" not in cuda_code
        assert "reversebits(" not in cuda_code
        assert "firstbitlow(" not in cuda_code
        assert "firstbithigh(" not in cuda_code

    def test_user_defined_integer_bit_builtin_names_are_preserved(self):
        source_code = """
        shader CudaUserIntegerBitNames {
            uint bitCount(uint value) {
                return value + 7u;
            }

            uint countbits(uint value) {
                return value + 8u;
            }

            uint bitfieldReverse(uint value) {
                return value + 9u;
            }

            uint reversebits(uint value) {
                return value + 10u;
            }

            uint findLSB(uint value) {
                return value + 11u;
            }

            uint firstbitlow(uint value) {
                return value + 12u;
            }

            uint findMSB(uint value) {
                return value + 13u;
            }

            uint firstbithigh(uint value) {
                return value + 14u;
            }

            uint countLeadingZeros(uint value) {
                return value + 15u;
            }

            compute {
                void main(uint3 tid @ gl_GlobalInvocationID) {
                    uint a = bitCount(tid.x);
                    uint b = countbits(tid.y);
                    uint c = bitfieldReverse(tid.z);
                    uint d = reversebits(tid.x);
                    uint e = findLSB(tid.y);
                    uint f = firstbitlow(tid.z);
                    uint g = findMSB(tid.x);
                    uint h = firstbithigh(tid.y);
                    uint k = countLeadingZeros(tid.z);
                }
            }
        }
        """

        cuda_code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

        assert "__device__ uint countLeadingZeros(uint value)" in cuda_code
        assert "uint k = countLeadingZeros(" in cuda_code
        assert "__device__ uint bitCount(uint value)" in cuda_code
        assert "__device__ uint countbits(uint value)" in cuda_code
        assert "__device__ uint bitfieldReverse(uint value)" in cuda_code
        assert "__device__ uint reversebits(uint value)" in cuda_code
        assert "__device__ uint findLSB(uint value)" in cuda_code
        assert "__device__ uint firstbitlow(uint value)" in cuda_code
        assert "__device__ uint findMSB(uint value)" in cuda_code
        assert "__device__ uint firstbithigh(uint value)" in cuda_code
        assert "uint a = bitCount(" in cuda_code
        assert "uint b = countbits(" in cuda_code
        assert "uint c = bitfieldReverse(" in cuda_code
        assert "uint d = reversebits(" in cuda_code
        assert "uint e = findLSB(" in cuda_code
        assert "uint f = firstbitlow(" in cuda_code
        assert "uint g = findMSB(" in cuda_code
        assert "uint h = firstbithigh(" in cuda_code
        assert "__popc(" not in cuda_code
        assert "__brev(" not in cuda_code
        assert "__ffs(" not in cuda_code
        assert "__clz(" not in cuda_code

    def test_count_leading_zeros_lowers_to_cuda_clz_intrinsics(self, tmp_path):
        source_code = """
        shader Clz {
            compute {
                layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
                buffer uint* uin;
                buffer int* outp;

                void main() {
                    uint i = gl_GlobalInvocationID.x;
                    int a0 = int(uin[i]);
                    uint64_t w = uint64_t(uin[i]);
                    int r = countLeadingZeros(a0);
                    int r64 = countLeadingZeros(w);
                    int cast64 = countLeadingZeros(u64(i));
                    ivec2 v = countLeadingZeros(uvec2(uin[i], uin[i]));
                    outp[i] = r + r64 + cast64 + v.x;
                }
            }
        }
        """

        ast = Parser(Lexer(source_code).tokens).parse()
        cuda_code = CudaCodeGen().generate(ast)

        assert "int r = __clz(a0);" in cuda_code
        assert "int r64 = __clzll(w);" in cuda_code
        assert "int cast64 = __clzll(static_cast<unsigned long long>(i));" in cuda_code
        assert "make_int2(__clz(value.x), __clz(value.y))" in cuda_code
        assert "= countLeadingZeros(" not in cuda_code
        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_fma_and_mad_builtins_lower_to_cuda_fused_multiply_add(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    float x = 2.0f;
                    float y = 3.0f;
                    float z = 4.0f;
                    float fused = fma(x, y, z);
                    float multiplyAdd = mad(x, y, z);

                    double dx = 2.0f;
                    double dy = 3.0f;
                    double dz = 4.0f;
                    double preciseFused = fma(dx, dy, dz);
                    double preciseMad = mad(dx, dy, dz);

                    vec3 vx = vec3(1.0f, 2.0f, 3.0f);
                    vec3 vy = vec3(4.0f, 5.0f, 6.0f);
                    vec3 vz = vec3(7.0f, 8.0f, 9.0f);
                    vec3 vectorFused = fma(vx, vy, vz);
                    vec3 scalarMiddle = mad(vx, 2.0f, vz);
                    vec3 nested = fract(fma(vx, vy, vz));
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "float fused = fmaf(x, y, z);" in cuda_code
        assert "float multiplyAdd = fmaf(x, y, z);" in cuda_code
        assert "double preciseFused = fma(dx, dy, dz);" in cuda_code
        assert "double preciseMad = fma(dx, dy, dz);" in cuda_code
        assert (
            "__device__ inline float3 "
            "cgl_float3_fma_float3_xyz_float3_xyz_float3_xyz" in cuda_code
        )
        assert (
            "return make_float3(fmaf(arg0.x, arg1.x, arg2.x), "
            "fmaf(arg0.y, arg1.y, arg2.y), "
            "fmaf(arg0.z, arg1.z, arg2.z));" in cuda_code
        )
        assert (
            "float3 vectorFused = "
            "cgl_float3_fma_float3_xyz_float3_xyz_float3_xyz(vx, vy, vz);" in cuda_code
        )
        assert (
            "float3 scalarMiddle = "
            "cgl_float3_fma_float3_xyz_float_float3_xyz(vx, 2.0f, vz);" in cuda_code
        )
        assert (
            "float3 nested = cgl_float3_fract("
            "cgl_float3_fma_float3_xyz_float3_xyz_float3_xyz(vx, vy, vz));" in cuda_code
        )
        assert "float fused = fma(x, y, z);" not in cuda_code
        assert "mad(" not in cuda_code

    def test_double_math_builtins_emit_cuda_double_functions(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    double x = 4.0f;
                    double y = 2.0f;
                    double a = sqrt(x);
                    double b = sin(x);
                    double c = cos(x);
                    double d = pow(x, y);
                    double e = exp(x);
                    double f = log(x);
                    double g = exp2(x);
                    double h = log2(x);
                    double i = floor(x);
                    double j = ceil(x);
                    double k = round(x);
                    double l = trunc(x);
                    double m = inversesqrt(x);
                    double n = sqrt(sin(x) + cos(x));
                    float fx = 4.0f;
                    float fa = sqrt(fx);
                    float fb = pow(fx, 2.0f);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "double a = sqrt(x);" in cuda_code
        assert "double b = sin(x);" in cuda_code
        assert "double c = cos(x);" in cuda_code
        assert "double d = pow(x, y);" in cuda_code
        assert "double e = exp(x);" in cuda_code
        assert "double f = log(x);" in cuda_code
        assert "double g = exp2(x);" in cuda_code
        assert "double h = log2(x);" in cuda_code
        assert "double i = floor(x);" in cuda_code
        assert "double j = ceil(x);" in cuda_code
        assert "double k = round(x);" in cuda_code
        assert "double l = trunc(x);" in cuda_code
        assert "double m = (1.0 / sqrt(x));" in cuda_code
        assert "double n = sqrt((sin(x) + cos(x)));" in cuda_code
        assert "float fa = sqrtf(fx);" in cuda_code
        assert "float fb = powf(fx, 2.0f);" in cuda_code
        assert "sqrtf(x)" not in cuda_code
        assert "sinf(x)" not in cuda_code
        assert "cosf(x)" not in cuda_code
        assert "powf(x, y)" not in cuda_code
        assert "expf(x)" not in cuda_code
        assert "logf(x)" not in cuda_code
        assert "floorf(x)" not in cuda_code
        assert "ceilf(x)" not in cuda_code
        assert "roundf(x)" not in cuda_code
        assert "truncf(x)" not in cuda_code

    def test_euclidean_norm_builtins_follow_the_array_element_type(self, tmp_path):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    float f = 3.0;
                    float fa[3];
                    double d = 3.0;
                    double da[2];
                    float a = norm(1, &f);
                    float b = rnorm(3, fa);
                    double c = rnorm(1, &d);
                    double e = norm(2, da);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "float a = normf(1, &f);" in cuda_code
        assert "float b = rnormf(3, fa);" in cuda_code
        assert "double c = rnorm(1, &d);" in cuda_code
        assert "double e = norm(2, da);" in cuda_code
        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_euclidean_norm_builtins_follow_the_buffer_element_type(self):
        source_code = """
        shader TestShader {
            buffer float* fin;
            buffer double* din;

            compute {
                void main() {
                    float a = norm(3, fin);
                    float b = rnorm(2, fin + 1);
                    double c = norm(3, din);
                    double e = rnorm(2, din + 1);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "float a = normf(3, fin);" in cuda_code
        assert "float b = rnormf(2, (fin + 1));" in cuda_code
        assert "double c = norm(3, din);" in cuda_code
        assert "double e = rnorm(2, (din + 1));" in cuda_code

    def test_euclidean_norm_leaves_user_defined_functions_alone(self, tmp_path):
        source_code = """
        shader TestShader {
            float norm(int n, float x) {
                return x * float(n);
            }

            float rnorm(float x, float y, float z) {
                return x + y + z;
            }

            compute {
                void main() {
                    float a = norm(2, 1.5f);
                    float b = rnorm(1.0f, 2.0f, 3.0f);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        # norm and rnorm are CUDA math functions, so the user functions are renamed (issue #3326).
        assert "float a = norm_fn(2, 1.5f);" in cuda_code
        assert "float b = rnorm_fn(1.0f, 2.0f, 3.0f);" in cuda_code
        assert "normf" not in cuda_code
        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    @pytest.mark.parametrize(
        ("declaration", "call", "reason"),
        [
            ("int values[2];", "norm(2, values)", "norm of int elements"),
            ("float grid[2][3];", "rnorm(3, grid)", "rnorm of unresolved elements"),
        ],
    )
    def test_euclidean_norm_of_an_unsupported_array_is_refused(
        self, declaration, call, reason
    ):
        source_code = f"""
        shader TestShader {{
            compute {{
                void main() {{
                    {declaration}
                    float r = {call};
                }}
            }}
        }}
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        with pytest.raises(CudaLoweringRefused, match=reason) as refusal:
            CudaCodeGen().generate(ast)
        assert refusal.value.code == "project.translate.cuda-lowering-unsupported"

    def test_vector_atan2_builtin_lowers_componentwise(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    vec3 y = vec3(1.0f, 2.0f, 3.0f);
                    vec3 x = vec3(4.0f, 5.0f, 6.0f);
                    vec3 a = atan2(y, x);
                    dvec2 dy = dvec2(1.0f, 2.0f);
                    dvec2 dx = dvec2(3.0f, 4.0f);
                    dvec2 da = atan2(dy, dx);
                    float s = atan2(1.0f, 2.0f);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert (
            "__device__ inline float3 cgl_float3_atan2(float3 y, float3 x)" in cuda_code
        )
        assert (
            "return make_float3(atan2f(y.x, x.x), atan2f(y.y, x.y), "
            "atan2f(y.z, x.z));" in cuda_code
        )
        assert (
            "__device__ inline double2 cgl_double2_atan2(double2 y, double2 x)"
            in cuda_code
        )
        assert "return make_double2(atan2(y.x, x.x), atan2(y.y, x.y));" in cuda_code
        assert "float3 a = cgl_float3_atan2(y, x);" in cuda_code
        assert "double2 da = cgl_double2_atan2(dy, dx);" in cuda_code
        assert "float s = atan2f(1.0f, 2.0f);" in cuda_code
        assert "float3 a = atan2f(" not in cuda_code
        assert "double2 da = atan2f(" not in cuda_code

    def test_two_argument_atan_builtin_lowers_to_cuda_atan2(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    vec3 y = vec3(1.0f, 2.0f, 3.0f);
                    vec3 x = vec3(4.0f, 5.0f, 6.0f);
                    vec3 a = atan(y, x);
                    float s = atan(1.0f, 2.0f);
                    double dy = 1.0f;
                    double dx = 2.0f;
                    double ds = atan(dy, dx);
                    float slope = atan(1.0f / 2.0f);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "float3 a = cgl_float3_atan2(y, x);" in cuda_code
        assert "float s = atan2f(1.0f, 2.0f);" in cuda_code
        assert "double ds = atan2(dy, dx);" in cuda_code
        assert "float slope = atanf((1.0f / 2.0f));" in cuda_code
        assert "atanf(y, x)" not in cuda_code
        assert "atanf(1.0, 2.0)" not in cuda_code
        assert "atanf(1.0f, 2.0f)" not in cuda_code
        assert "atan(dy, dx)" not in cuda_code

    def test_user_defined_two_argument_atan_is_not_lowered_to_cuda_atan2(self):
        source_code = """
        shader TestShader {
            compute {
                float atan(float y, float x) {
                    return y + x;
                }

                void main() {
                    float angle = atan(1.0f, 2.0f);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        # atan is a CUDA math function, so the user function is renamed (issue #3326).
        assert "__device__ float atan_fn(float y, float x)" in cuda_code
        assert "float angle = atan_fn(1.0f, 2.0f);" in cuda_code
        assert "atan2f(1.0, 2.0)" not in cuda_code
        assert "atan2f(1.0f, 2.0f)" not in cuda_code

    def test_sign_builtin_lowers_to_cuda_expressions(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    float fx = -1.0;
                    float fs = sign(fx);
                    double dx = -2.0;
                    double ds = sign(dx);
                    int ix = -3;
                    int is = sign(ix);
                    uint ux = 4;
                    uint us = sign(ux);
                    vec3 v = vec3(-1.0, 0.0, 1.0);
                    vec3 vs = sign(v);
                    dvec2 dv = dvec2(-1.0, 1.0);
                    dvec2 dvs = sign(dv);
                    ivec3 iv = ivec3(-1, 0, 1);
                    ivec3 ivs = sign(iv);
                    uvec4 uv = uvec4(0, 1, 2, 3);
                    uvec4 uvs = sign(uv);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert (
            "float fs = ((fx) > 0.0f ? 1.0f : "
            "((fx) < 0.0f ? -1.0f : 0.0f));" in cuda_code
        )
        assert (
            "double ds = ((dx) > 0.0 ? 1.0 : "
            "((dx) < 0.0 ? -1.0 : 0.0));" in cuda_code
        )
        assert "int is = ((ix) > 0 ? 1 : ((ix) < 0 ? -1 : 0));" in cuda_code
        assert "uint us = ((ux) > 0u ? 1u : 0u);" in cuda_code
        assert "__device__ inline float3 cgl_float3_sign(float3 value)" in cuda_code
        assert (
            "return make_float3(((value.x) > 0.0f ? 1.0f : "
            "((value.x) < 0.0f ? -1.0f : 0.0f)), " in cuda_code
        )
        assert "__device__ inline double2 cgl_double2_sign(double2 value)" in cuda_code
        assert "__device__ inline int3 cgl_int3_sign(int3 value)" in cuda_code
        assert "__device__ inline uint4 cgl_uint4_sign(uint4 value)" in cuda_code
        assert "float3 vs = cgl_float3_sign(v);" in cuda_code
        assert "double2 dvs = cgl_double2_sign(dv);" in cuda_code
        assert "int3 ivs = cgl_int3_sign(iv);" in cuda_code
        assert "uint4 uvs = cgl_uint4_sign(uv);" in cuda_code
        assert " = sign(" not in cuda_code

    def test_scalar_sign_evaluates_a_call_or_increment_once_in_cuda(self):
        source_code = """
        shader TestShader {
            compute {
                float next(float x) {
                    return x - 1.0;
                }

                void main() {
                    float a = -2.0;
                    float fs = sign(next(a));
                    int i = -1;
                    int is = sign(i++);
                    int64_t big = 8589934592;
                    int64_t bs = sign(big++);
                    float plain = sign(a);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "__device__ inline float cgl_float_sign(float value)" in cuda_code
        assert "__device__ inline int cgl_int_sign(int value)" in cuda_code
        assert "__device__ inline int64_t cgl_int64_t_sign(int64_t value)" in cuda_code
        assert "float fs = cgl_float_sign(next(a));" in cuda_code
        assert "int is = cgl_int_sign(i++);" in cuda_code
        assert "int64_t bs = cgl_int64_t_sign(big++);" in cuda_code
        assert cuda_code.count("next(a)") == 1
        assert (
            "float plain = ((a) > 0.0f ? 1.0f : "
            "((a) < 0.0f ? -1.0f : 0.0f));" in cuda_code
        )

    def test_vector_min_max_lowers_to_cuda_helpers(self):
        source_code = """
        shader TestShader {
            compute {
                float nextWeight() {
                    return 0.5f;
                }

                void main() {
                    vec3 a = vec3(1.0f, 2.0f, 3.0f);
                    vec3 b = vec3(3.0f, 2.0f, 1.0f);
                    vec3 lo = min(a, b);
                    vec3 hi = max(a, b);
                    vec3 capped = min(a, nextWeight());
                    vec3 raised = max(nextWeight(), b);
                    ivec3 ia = ivec3(1, 2, 3);
                    ivec3 ib = ivec3(3, 2, 1);
                    ivec3 ilo = min(ia, ib);
                    float scalar = min(0.25f, 1.0f);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert (
            "__device__ inline float3 cgl_float3_min(float3 lhs, float3 rhs)"
            in cuda_code
        )
        assert (
            "__device__ inline float3 cgl_float3_max(float3 lhs, float3 rhs)"
            in cuda_code
        )
        assert (
            "__device__ inline float3 cgl_float3_min_scalar(float3 lhs, float rhs)"
            in cuda_code
        )
        assert (
            "__device__ inline float3 cgl_scalar_max_float3(float lhs, float3 rhs)"
            in cuda_code
        )
        assert "__device__ inline int3 cgl_int3_min(int3 lhs, int3 rhs)" in cuda_code
        assert (
            "return make_float3(fminf(lhs.x, rhs.x), fminf(lhs.y, rhs.y), "
            "fminf(lhs.z, rhs.z));" in cuda_code
        )
        assert (
            "return make_float3(fmaxf(lhs.x, rhs.x), fmaxf(lhs.y, rhs.y), "
            "fmaxf(lhs.z, rhs.z));" in cuda_code
        )
        assert "((lhs.x) < (rhs.x) ? (lhs.x) : (rhs.x))" in cuda_code
        assert "float3 lo = cgl_float3_min(a, b);" in cuda_code
        assert "float3 hi = cgl_float3_max(a, b);" in cuda_code
        assert "float3 capped = cgl_float3_min_scalar(a, nextWeight());" in cuda_code
        assert "float3 raised = cgl_scalar_max_float3(nextWeight(), b);" in cuda_code
        assert "int3 ilo = cgl_int3_min(ia, ib);" in cuda_code
        assert "float scalar = fminf(0.25f, 1.0f);" in cuda_code
        assert "float3 lo = fminf(a, b);" not in cuda_code
        assert "float3 hi = fmaxf(a, b);" not in cuda_code
        assert "float3 capped = fminf(a, nextWeight());" not in cuda_code

    def test_scalar_min_max_keeps_integer_and_double_operands(self, tmp_path):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    uint x = gl_GlobalInvocationID.x;
                    int y = int(x);
                    uint a = min(x, 32u);
                    int b = max(y, 3);
                    uint mixed = min(y, 32u);
                    int64_t w = 7;
                    uint64_t uw = 7u;
                    double d = 1.5f;
                    double wide = max(d, 2.0f);
                    float f = 0.5f;
                    float narrow = min(f, 1.0f);
                    int64_t wide64 = max(w, 3);
                    uint64_t big = min(uw, 3u);
                    int64_t same64 = min(w, w);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "uint a = min(x, 32u);" in cuda_code
        assert "int b = max(y, 3);" in cuda_code
        assert "uint mixed = min(static_cast<unsigned int>(y), 32u);" in cuda_code
        assert "double wide = fmax(d, static_cast<double>(2.0f));" in cuda_code
        assert "float narrow = fminf(f, 1.0f);" in cuda_code
        # int64_t is long on LP64 Linux, so both operands are cast to one type.
        assert (
            "int64_t wide64 = max(static_cast<long long>(w), "
            "static_cast<long long>(3));" in cuda_code
        )
        assert (
            "uint64_t big = min(static_cast<unsigned long long>(uw), "
            "static_cast<unsigned long long>(3u));" in cuda_code
        )
        assert "int64_t same64 = min(w, w);" in cuda_code
        assert "fminf(x, 32u)" not in cuda_code
        assert "fmaxf(y, 3)" not in cuda_code
        assert "fminf(d, 2.0)" not in cuda_code
        assert "fminf(d, 2.0f)" not in cuda_code
        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_mix_builtin_lowers_vector_cases_to_cuda_helpers(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    vec3 vx = vec3(1.0f, 2.0f, 3.0f);
                    vec3 vy = vec3(4.0f, 5.0f, 6.0f);
                    vec3 v = mix(vx, vy, 0.5f);
                    vec3 wrapped = fract(mix(vx, vy, 0.5f));
                    dvec2 px = dvec2(1.0f, 2.0f);
                    dvec2 py = dvec2(3.0f, 4.0f);
                    dvec2 p = mix(px, py, dvec2(0.25f, 0.75f));
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert (
            "__device__ inline float3 cgl_float3_mix_scalar"
            "(float3 x, float3 y, float a)" in cuda_code
        )
        assert (
            "return make_float3((x.x + ((y.x - x.x) * a)), "
            "(x.y + ((y.y - x.y) * a)), "
            "(x.z + ((y.z - x.z) * a)));" in cuda_code
        )
        assert (
            "__device__ inline double2 cgl_double2_mix_vector"
            "(double2 x, double2 y, double2 a)" in cuda_code
        )
        assert (
            "return make_double2((x.x + ((y.x - x.x) * a.x)), "
            "(x.y + ((y.y - x.y) * a.y)));" in cuda_code
        )
        assert "float3 v = cgl_float3_mix_scalar(vx, vy, 0.5f);" in cuda_code
        assert (
            "float3 wrapped = cgl_float3_fract("
            "cgl_float3_mix_scalar(vx, vy, 0.5f));" in cuda_code
        )
        assert (
            "double2 p = cgl_double2_mix_vector(px, py, "
            "make_double2(0.25f, 0.75f));" in cuda_code
        )
        assert "float3 v = lerp(" not in cuda_code
        assert "double2 p = lerp(" not in cuda_code
        assert " = mix(" not in cuda_code

    def test_lerp_builtin_lowers_like_mix_for_cuda(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    float scalar = lerp(0.0f, 1.0f, 0.25f);
                    vec3 vx = vec3(1.0f, 2.0f, 3.0f);
                    vec3 vy = vec3(4.0f, 5.0f, 6.0f);
                    vec3 v = lerp(vx, vy, 0.5f);
                    vec3 wrapped = fract(lerp(vx, vy, 0.5f));
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "float scalar = (0.0f + ((1.0f - 0.0f) * 0.25f));" in cuda_code
        assert (
            "__device__ inline float3 cgl_float3_mix_scalar"
            "(float3 x, float3 y, float a)" in cuda_code
        )
        assert "float3 v = cgl_float3_mix_scalar(vx, vy, 0.5f);" in cuda_code
        assert (
            "float3 wrapped = cgl_float3_fract("
            "cgl_float3_mix_scalar(vx, vy, 0.5f));" in cuda_code
        )
        assert "lerp(" not in cuda_code
        assert "float3 wrapped = cgl_fract_float(" not in cuda_code

    def test_bool_vector_mix_lowers_to_cuda_select(self):
        source_code = """
        shader TestShader {
            compute {
                vec3 makeA() {
                    return vec3(1.0, 2.0, 3.0);
                }

                vec3 makeB() {
                    return vec3(4.0, 5.0, 6.0);
                }

                bvec3 makeMask() {
                    return bvec3(true, false, true);
                }

                void main() {
                    vec3 vx = vec3(1.0, 2.0, 3.0);
                    vec3 vy = vec3(4.0, 5.0, 6.0);
                    bvec3 mask = bvec3(true, false, true);
                    vec3 selected = mix(vx, vy, mask);
                    vec3 complexSelected = mix(makeA(), makeB(), makeMask());
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert (
            "__device__ inline float3 "
            "cgl_float3_select_uchar3_xyz_float3_xyz_float3_xyz"
            "(uchar3 arg0, float3 arg1, float3 arg2)" in cuda_code
        )
        assert (
            "return make_float3((arg0.x ? arg1.x : arg2.x), "
            "(arg0.y ? arg1.y : arg2.y), "
            "(arg0.z ? arg1.z : arg2.z));" in cuda_code
        )
        assert (
            "float3 selected = make_float3((mask.x ? vy.x : vx.x), "
            "(mask.y ? vy.y : vx.y), (mask.z ? vy.z : vx.z));" in cuda_code
        )
        assert (
            "float3 complexSelected = "
            "cgl_float3_select_uchar3_xyz_float3_xyz_float3_xyz("
            "makeMask(), makeB(), makeA());" in cuda_code
        )
        assert "float3 selected = lerp(vx, vy, mask);" not in cuda_code
        assert "float3 complexSelected = lerp(" not in cuda_code
        assert " = mix(" not in cuda_code

    def test_bool_scalar_mix_lowers_to_cuda_select(self):
        source_code = """
        shader TestShader {
            compute {
                float nextX() {
                    return 0.0f;
                }

                float nextY() {
                    return 1.0f;
                }

                bool nextFlag() {
                    return true;
                }

                void main() {
                    bool flag = true;
                    float literal = mix(0.0f, 1.0f, flag);
                    float complexValue = mix(nextX(), nextY(), nextFlag());
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert (
            "__device__ inline float cgl_float_select"
            "(bool condition, float true_value, float false_value)" in cuda_code
        )
        assert "return condition ? true_value : false_value;" in cuda_code
        assert "float literal = (flag ? 1.0f : 0.0f);" in cuda_code
        assert (
            "float complexValue = cgl_float_select("
            "nextFlag(), nextY(), nextX());" in cuda_code
        )
        assert "float literal = lerp(0.0, 1.0, flag);" not in cuda_code
        assert "float literal = lerp(0.0f, 1.0f, flag);" not in cuda_code
        assert (
            "float complexValue = lerp(nextX(), nextY(), nextFlag());" not in cuda_code
        )
        assert " = mix(" not in cuda_code

    def test_abs_builtin_uses_cuda_type_appropriate_operations(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    float fx = -1.25;
                    float af = abs(fx);
                    double dx = -2.5;
                    double ad = abs(dx);
                    int ix = -3;
                    int ai = abs(ix);
                    vec3 v = vec3(-1.0, 2.0, -3.0);
                    vec3 av = abs(v);
                    ivec3 iv = ivec3(-1, 2, -3);
                    ivec3 aiv = abs(iv);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "float af = fabsf(fx);" in cuda_code
        assert "double ad = fabs(dx);" in cuda_code
        assert "int ai = abs(ix);" in cuda_code
        assert "__device__ inline float3 cgl_float3_abs(float3 value)" in cuda_code
        assert (
            "return make_float3(fabsf(value.x), fabsf(value.y), fabsf(value.z));"
            in cuda_code
        )
        assert "__device__ inline int3 cgl_int3_abs(int3 value)" in cuda_code
        assert (
            "return make_int3(abs(value.x), abs(value.y), abs(value.z));" in cuda_code
        )
        assert "float3 av = cgl_float3_abs(v);" in cuda_code
        assert "int3 aiv = cgl_int3_abs(iv);" in cuda_code
        assert "double ad = fabsf(dx);" not in cuda_code
        assert "int ai = fabsf(ix);" not in cuda_code
        assert "float3 av = fabsf(v);" not in cuda_code
        assert "int3 aiv = fabsf(iv);" not in cuda_code

    def test_fract_builtin_lowers_to_cuda_helpers(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    float x = fract(1.25f);
                    float y = frac(1.75f);
                    double d = 1.25f;
                    double z = fract(d);
                    vec3 v = fract(vec3(1.25f, 2.5f, 3.75f));
                    dvec2 p = fract(dvec2(1.25f, 2.5f));
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "__device__ inline float cgl_fract_float(float value)" in cuda_code
        assert "return value - floorf(value);" in cuda_code
        assert "__device__ inline double cgl_fract_double(double value)" in cuda_code
        assert "return value - floor(value);" in cuda_code
        assert "__device__ inline float3 cgl_float3_fract(float3 value)" in cuda_code
        assert (
            "return make_float3("
            "cgl_fract_float(value.x), "
            "cgl_fract_float(value.y), "
            "cgl_fract_float(value.z));" in cuda_code
        )
        assert "__device__ inline double2 cgl_double2_fract(double2 value)" in cuda_code
        assert (
            "return make_double2("
            "cgl_fract_double(value.x), "
            "cgl_fract_double(value.y));" in cuda_code
        )
        assert "float x = cgl_fract_float(1.25f);" in cuda_code
        assert "float y = cgl_fract_float(1.75f);" in cuda_code
        assert "double z = cgl_fract_double(d);" in cuda_code
        assert (
            "float3 v = cgl_float3_fract(make_float3(1.25f, 2.5f, 3.75f));" in cuda_code
        )
        assert "double2 p = cgl_double2_fract(make_double2(1.25f, 2.5f));" in cuda_code
        assert "float x = fract(1.25);" not in cuda_code
        assert "float x = fract(1.25f);" not in cuda_code
        assert "float y = frac(1.75);" not in cuda_code
        assert "float y = frac(1.75f);" not in cuda_code
        assert "double z = fract(d);" not in cuda_code
        assert " = fract(make_" not in cuda_code

    def test_scalar_clamp_uses_cuda_type_appropriate_operations(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    float x = -0.25f;
                    float y = clamp(x, 0.0f, 1.0f);
                    double v = 0.25f;
                    double lo = 0.0f;
                    double hi = 1.0f;
                    double d = clamp(v, lo, hi);
                    int n = 2;
                    int i = clamp(n, 0, 1);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "float y = fmaxf(0.0f, fminf(1.0f, x));" in cuda_code
        assert "double d = fmax(lo, fmin(hi, v));" in cuda_code
        assert "int i = ((n) < (0) ? (0) : ((n) > (1) ? (1) : (n)));" in cuda_code
        assert "double d = fmaxf(" not in cuda_code
        assert "int i = fmaxf(" not in cuda_code
        assert "clamp(" not in cuda_code

    def test_complex_integer_clamp_uses_cuda_single_eval_helper(self):
        source_code = """
        shader TestShader {
            compute {
                int nextIndex() {
                    return 1;
                }

                int lowerBound() {
                    return 0;
                }

                int upperBound() {
                    return 2;
                }

                void main() {
                    int i = clamp(nextIndex(), lowerBound(), upperBound());
                    int n = 2;
                    int simple = clamp(n, 0, 1);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert (
            "__device__ inline int cgl_int_clamp"
            "(int value, int min_value, int max_value)" in cuda_code
        )
        assert (
            "return ((value) < (min_value) ? (min_value) : "
            "((value) > (max_value) ? (max_value) : (value)));" in cuda_code
        )
        assert (
            "int i = cgl_int_clamp(nextIndex(), lowerBound(), upperBound());"
            in cuda_code
        )
        assert "int simple = ((n) < (0) ? (0) : ((n) > (1) ? (1) : (n)));" in cuda_code
        assert "int i = ((nextIndex()) <" not in cuda_code

    def test_vector_clamp_lowers_to_cuda_helper(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    vec3 v = vec3(2.0f, -1.0f, 0.5f);
                    vec3 c = clamp(v, vec3(0.0f), vec3(1.0f));
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "__device__ inline float3 cgl_float3_clamp" in cuda_code
        assert "return make_float3(" in cuda_code
        assert (
            "float3 c = cgl_float3_clamp("
            "v, make_float3(0.0f, 0.0f, 0.0f), make_float3(1.0f, 1.0f, 1.0f));"
            in cuda_code
        )
        assert "float3 c = clamp(" not in cuda_code

    def test_vector_clamp_with_scalar_bounds_lowers_to_cuda_helper(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    vec3 v = vec3(2.0f, -1.0f, 0.5f);
                    vec3 c = clamp(v, 0.0f, 1.0f);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert (
            "__device__ inline float3 "
            "cgl_float3_clamp_scalar_min_scalar_max" in cuda_code
        )
        assert (
            "float3 c = cgl_float3_clamp_scalar_min_scalar_max(v, 0.0f, 1.0f);"
            in cuda_code
        )
        assert "float3 c = clamp(" not in cuda_code

    def test_saturate_builtin_lowers_through_cuda_clamp(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    float x = saturate(1.25f);
                    double d = 1.25f;
                    double y = saturate(d);
                    vec3 v = saturate(vec3(2.0f, -1.0f, 0.5f));
                    int n = 2;
                    int i = saturate(n);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "float x = fmaxf(0.0, fminf(1.0, 1.25f));" in cuda_code
        assert "double y = fmax(0.0, fmin(1.0, d));" in cuda_code
        assert (
            "__device__ inline float3 "
            "cgl_float3_clamp_scalar_min_scalar_max" in cuda_code
        )
        assert (
            "float3 v = cgl_float3_clamp_scalar_min_scalar_max("
            "make_float3(2.0f, -1.0f, 0.5f), 0.0, 1.0);" in cuda_code
        )
        assert "int i = cgl_int_clamp(n, 0, 1);" in cuda_code
        assert "saturate(n)" not in cuda_code
        assert "float x = saturate(" not in cuda_code
        assert "double y = saturate(" not in cuda_code
        assert "float3 v = saturate(" not in cuda_code

    def test_step_builtin_lowers_to_cuda_scalar_and_vector_helpers(self, tmp_path):
        source_code = """
        shader TestShader {
            compute {
                float edgeValue() {
                    return 0.4f;
                }

                vec3 edgeVector() {
                    return vec3(0.1f, 0.2f, 0.3f);
                }

                vec3 valueVector() {
                    return vec3(0.2f, 0.1f, 0.4f);
                }

                void main() {
                    float scalar = 0.75f;
                    float scalarGate = step(0.5f, scalar);
                    double precise = 0.75f;
                    double preciseGate = step(0.5f, precise);
                    vec3 value = vec3(0.2f, 0.1f, 0.4f);
                    vec3 vectorGate = step(0.25f, value);
                    vec3 vectorEdgeGate = step(edgeVector(), edgeValue());
                    vec3 vectorBoth = step(edgeVector(), valueVector());
                    vec3 nested = fract(step(0.25f, value));
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "float scalarGate = ((scalar) < (0.5f) ? 0.0f : 1.0f);" in cuda_code
        assert "double preciseGate = ((precise) < (0.5f) ? 0.0 : 1.0);" in cuda_code
        assert (
            "__device__ inline float3 "
            "cgl_float3_step_scalar_edge_vector_value"
            "(float edge, float3 value)" in cuda_code
        )
        assert (
            "__device__ inline float3 "
            "cgl_float3_step_vector_edge_scalar_value"
            "(float3 edge, float value)" in cuda_code
        )
        assert (
            "__device__ inline float3 "
            "cgl_float3_step_vector_edge_vector_value"
            "(float3 edge, float3 value)" in cuda_code
        )
        assert (
            "return make_float3(((value.x) < (edge) ? 0.0f : 1.0f), "
            "((value.y) < (edge) ? 0.0f : 1.0f), "
            "((value.z) < (edge) ? 0.0f : 1.0f));" in cuda_code
        )
        assert (
            "float3 vectorGate = "
            "cgl_float3_step_scalar_edge_vector_value(0.25f, value);" in cuda_code
        )
        assert (
            "float3 vectorEdgeGate = "
            "cgl_float3_step_vector_edge_scalar_value(edgeVector(), edgeValue());"
            in cuda_code
        )
        assert (
            "float3 vectorBoth = "
            "cgl_float3_step_vector_edge_vector_value(edgeVector(), valueVector());"
            in cuda_code
        )
        assert (
            "float3 nested = cgl_float3_fract("
            "cgl_float3_step_scalar_edge_vector_value(0.25f, value));" in cuda_code
        )
        assert " = step(" not in cuda_code

        if shutil.which("nvcc") is not None:
            compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_texture_calls_emit_cuda_texture_functions(self, tmp_path):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    sampler2D tex;
                    vec2 uv = vec2(0.5f, 0.5f);
                    vec4 color = texture(tex, uv);
                    vec4 lodColor = textureLod(tex, uv, 1.0f);
                    vec4 gradColor = textureGrad(tex, uv, uv, uv);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "cudaTextureObject_t tex;" in cuda_code
        assert "float2 uv = make_float2(0.5f, 0.5f);" in cuda_code
        assert "float4 color = tex2D<float4>(tex, uv.x, uv.y);" in cuda_code
        assert "float4 lodColor = tex2DLod<float4>(tex, uv.x, uv.y, 1.0f);" in cuda_code
        assert (
            "float4 gradColor = tex2DGrad<float4>(tex, uv.x, uv.y, uv, uv);"
            in cuda_code
        )
        assert "sampler2D tex;" not in cuda_code
        assert " = texture(" not in cuda_code
        assert " = textureLod(" not in cuda_code
        assert " = textureGrad(" not in cuda_code

        compile_smoke_source = """
        shader TextureSmoke {
            sampler2d tex;

            compute {
                void main() {
                    vec2 uv = vec2(0.5f, 0.25f);
                    vec4 color = texture(tex, uv);
                }
            }
        }
        """
        smoke_ast = Parser(Lexer(compile_smoke_source).tokens).parse()
        compile_cuda_if_nvcc_available(CudaCodeGen().generate(smoke_ast), tmp_path)

    def test_explicit_sampler_texture_calls_emit_cuda_texture_coordinates(self):
        source_code = """
        shader ExplicitSamplerTextureCalls {
            sampler2D colorMap;
            sampler linearSampler;

            struct VSOutput {
                vec2 uv;
            };

            void sampleAll(
                sampler2D tex,
                sampler sampleState,
                vec2 uv,
                vec2 ddx,
                vec2 ddy
            ) {
                vec4 sampled = texture(tex, sampleState, uv);
                vec4 mip = textureLod(tex, sampleState, uv, 2.0f);
                vec4 grad = textureGrad(tex, sampleState, uv, ddx, ddy);
            }

            compute {
                void main() {
                    VSOutput input;
                    vec4 color = texture(colorMap, linearSampler, input.uv);
                }
            }
        }
        """

        cuda_code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

        assert "cudaTextureObject_t colorMap;" in cuda_code
        assert "cudaTextureObject_t linearSampler;" in cuda_code
        assert (
            "__device__ void sampleAll(cudaTextureObject_t tex, "
            "cudaTextureObject_t sampleState, float2 uv, float2 ddx, float2 ddy)"
            in cuda_code
        )
        assert "float4 sampled = tex2D<float4>(tex, uv.x, uv.y);" in cuda_code
        assert "float4 mip = tex2DLod<float4>(tex, uv.x, uv.y, 2.0f);" in cuda_code
        assert (
            "float4 grad = tex2DGrad<float4>(tex, uv.x, uv.y, ddx, ddy);" in cuda_code
        )
        assert (
            "float4 color = tex2D<float4>(colorMap, input.uv.x, input.uv.y);"
            in cuda_code
        )
        assert "sampleState.x" not in cuda_code
        assert "linearSampler.x" not in cuda_code
        assert "texture(tex, sampleState" not in cuda_code
        assert "texture(colorMap, linearSampler" not in cuda_code

    def test_texture_bias_emits_cuda_diagnostic_instead_of_dropping_argument(
        self, tmp_path
    ):
        source_code = """
        shader TextureBiasCUDA {
            sampler2D colorMap;
            sampler linearSampler;

            compute {
                void main() {
                    vec2 uv = vec2(0.5, 0.25);
                    vec4 biased = texture(colorMap, uv, 0.75);
                    vec4 biasedWithSampler = texture(colorMap, linearSampler, uv, 0.25);
                }
            }
        }
        """

        cuda_code, _ = cuda_partial_output(
            CudaCodeGen().generate, Parser(Lexer(source_code).tokens).parse()
        )

        assert (
            "float4 biased = /* unsupported CUDA sampled resource call: "
            "texture bias on sampler2D */ make_float4(0.0f, 0.0f, 0.0f, 0.0f);"
            in cuda_code
        )
        assert (
            "float4 biasedWithSampler = /* unsupported CUDA sampled resource call: "
            "texture bias on sampler2D */ make_float4(0.0f, 0.0f, 0.0f, 0.0f);"
            in cuda_code
        )
        assert "tex2D<float4>(colorMap, uv.x, uv.y, 0.75)" not in cuda_code
        assert "tex2D<float4>(colorMap, uv.x, uv.y, 0.25)" not in cuda_code
        if shutil.which("nvcc") is not None:
            compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_hlsl_style_texture_resource_types_emit_cuda_sampler_types(self):
        source_code = """
        shader Resources {
            Texture2D tex;
            Texture3D volumeMap;
            TextureCube envMap;
            Texture2DArray layers;
            TextureCubeArray probes;
            RWTexture1D<float4> lineImage;
            RWTexture2D<float4> colorImage;
            RWTexture3D<float4> volumeImage;
            RWTexture2DArray<float4> layerImage;
            RWTexture1D<uint> counterLine;
            RWTexture2D<int> signedImage;

            void sampleResources(
                Texture2D paramTex,
                Texture3D paramVolume,
                TextureCube paramEnv,
                Texture2DArray paramLayers,
                TextureCubeArray paramProbes,
                vec2 uv,
                vec3 uvw,
                vec4 cubeLayer
            ) {
                vec4 color = texture(paramTex, uv);
                vec4 volumeColor = texture(paramVolume, uvw);
                vec4 envColor = texture(paramEnv, uvw);
                vec4 layerColor = texture(paramLayers, uvw);
                vec4 probeColor = texture(paramProbes, cubeLayer);
            }

            void processWritableResources(
                RWTexture1D<float4> paramLineImage,
                RWTexture2D<float4> paramImage,
                RWTexture3D<float4> paramVolume,
                RWTexture2DArray<float4> paramLayers,
                RWTexture1D<uint> paramCounters,
                RWTexture2D<int> paramSigned,
                int x,
                ivec2 pixel,
                ivec3 voxel
            ) {
                vec4 line = imageLoad(paramLineImage, x);
                imageStore(paramLineImage, x, line);
                vec4 color = imageLoad(paramImage, pixel);
                imageStore(paramImage, pixel, color);
                vec4 volume = imageLoad(paramVolume, voxel);
                imageStore(paramVolume, voxel, volume);
                vec4 layer = imageLoad(paramLayers, voxel);
                imageStore(paramLayers, voxel, layer);
                uint counter = imageLoad(paramCounters, x);
                imageStore(paramCounters, x, counter);
                int signedValue = imageLoad(paramSigned, pixel);
                imageStore(paramSigned, pixel, signedValue);
                ivec2 dims = imageSize(paramImage);
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "cudaTextureObject_t tex;" in cuda_code
        assert "cudaTextureObject_t volumeMap;" in cuda_code
        assert "cudaTextureObject_t envMap;" in cuda_code
        assert "cudaTextureObject_t layers;" in cuda_code
        assert "cudaTextureObject_t probes;" in cuda_code
        assert "cudaSurfaceObject_t lineImage;" in cuda_code
        assert "cudaSurfaceObject_t colorImage;" in cuda_code
        assert "cudaSurfaceObject_t volumeImage;" in cuda_code
        assert "cudaSurfaceObject_t layerImage;" in cuda_code
        assert "cudaSurfaceObject_t counterLine;" in cuda_code
        assert "cudaSurfaceObject_t signedImage;" in cuda_code
        assert (
            "__device__ void sampleResources(cudaTextureObject_t paramTex, "
            "cudaTextureObject_t paramVolume, cudaTextureObject_t paramEnv, "
            "cudaTextureObject_t paramLayers, cudaTextureObject_t paramProbes"
        ) in cuda_code
        assert (
            "__device__ void processWritableResources("
            "cudaSurfaceObject_t paramLineImage, cudaSurfaceObject_t paramImage, "
            "CglResourceQueryInfo paramImage_metadata, "
            "cudaSurfaceObject_t paramVolume, cudaSurfaceObject_t paramLayers, "
            "cudaSurfaceObject_t paramCounters, cudaSurfaceObject_t paramSigned"
        ) in cuda_code
        assert "float4 color = tex2D<float4>(paramTex, uv.x, uv.y);" in cuda_code
        assert (
            "float4 volumeColor = tex3D<float4>(paramVolume, uvw.x, uvw.y, uvw.z);"
            in cuda_code
        )
        assert (
            "float4 envColor = texCubemap<float4>(paramEnv, uvw.x, uvw.y, uvw.z);"
            in cuda_code
        )
        assert (
            "float4 layerColor = tex2DLayered<float4>"
            "(paramLayers, uvw.x, uvw.y, uvw.z);" in cuda_code
        )
        assert (
            "float4 probeColor = texCubemapLayered<float4>"
            "(paramProbes, cubeLayer.x, cubeLayer.y, cubeLayer.z, cubeLayer.w);"
            in cuda_code
        )
        assert (
            "float4 line = surf1Dread<float4>"
            "(paramLineImage, x * sizeof(float4));" in cuda_code
        )
        assert "surf1Dwrite(line, paramLineImage, x * sizeof(float4));" in cuda_code
        assert (
            "float4 color = surf2Dread<float4>"
            "(paramImage, pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert (
            "surf2Dwrite(color, paramImage, pixel.x * sizeof(float4), pixel.y);"
            in cuda_code
        )
        assert (
            "float4 volume = surf3Dread<float4>"
            "(paramVolume, voxel.x * sizeof(float4), voxel.y, voxel.z);" in cuda_code
        )
        assert (
            "surf3Dwrite(volume, paramVolume, voxel.x * sizeof(float4), "
            "voxel.y, voxel.z);" in cuda_code
        )
        assert (
            "float4 layer = surf2DLayeredread<float4>"
            "(paramLayers, voxel.x * sizeof(float4), voxel.y, voxel.z);" in cuda_code
        )
        assert (
            "surf2DLayeredwrite(layer, paramLayers, voxel.x * sizeof(float4), "
            "voxel.y, voxel.z);" in cuda_code
        )
        assert (
            "uint counter = surf1Dread<uint>(paramCounters, x * sizeof(uint));"
            in cuda_code
        )
        assert "surf1Dwrite(counter, paramCounters, x * sizeof(uint));" in cuda_code
        assert (
            "int signedValue = surf2Dread<int>"
            "(paramSigned, pixel.x * sizeof(int), pixel.y);" in cuda_code
        )
        assert (
            "surf2Dwrite(signedValue, paramSigned, pixel.x * sizeof(int), pixel.y);"
            in cuda_code
        )
        assert "int2 dims = cgl_imageSize_image2D(paramImage_metadata);" in cuda_code
        assert "Texture2D tex;" not in cuda_code
        assert "Texture3D volumeMap;" not in cuda_code
        assert "TextureCube envMap;" not in cuda_code
        assert "RWTexture1D<float4>" not in cuda_code
        assert "RWTexture2D<float4>" not in cuda_code
        assert "RWTexture3D<float4>" not in cuda_code
        assert "RWTexture2DArray<float4>" not in cuda_code
        assert "RWTexture1D<uint>" not in cuda_code
        assert "RWTexture2D<int>" not in cuda_code
        assert " = texture(" not in cuda_code
        assert "imageLoad(" not in cuda_code
        assert "imageStore(" not in cuda_code

    def test_typed_hlsl_extended_writable_resources_emit_cuda_surfaces(self):
        source_code = """
        shader TypedWritableExtendedCUDA {
            RWTexture1DArray<float4> lineLayers;
            RWTextureCube<float4> cubeImage;
            RWTextureCubeArray<uint> cubeCounters;
            RWTextureCube<int> signedCube;
            RWTexture1DArray<uint> counterLines[2];
            RWTextureCubeArray<float4> cubeLayerGrid[2];

            void process(
                RWTexture1DArray<float4> paramLines,
                RWTextureCube<float4> paramCube,
                RWTextureCubeArray<uint> paramCounters,
                RWTextureCube<int> paramSigned,
                int i,
                ivec2 lineCoord,
                ivec3 cubeCoord,
                ivec3 cubeLayerCoord
            ) {
                vec4 line = imageLoad(paramLines, lineCoord);
                imageStore(paramLines, lineCoord, line);
                vec4 cube = imageLoad(paramCube, cubeCoord);
                imageStore(paramCube, cubeCoord, cube);
                uint count = imageLoad(paramCounters, cubeLayerCoord);
                imageStore(paramCounters, cubeLayerCoord, count);
                int signedValue = imageLoad(paramSigned, cubeCoord);
                imageStore(paramSigned, cubeCoord, signedValue);
                uint gridCount = imageLoad(counterLines[i], lineCoord);
                imageStore(counterLines[i], lineCoord, gridCount);
                vec4 gridCube = imageLoad(cubeLayerGrid[i], cubeLayerCoord);
                imageStore(cubeLayerGrid[i], cubeLayerCoord, gridCube);
                ivec2 lineSize = imageSize(paramLines);
                ivec2 cubeSize = imageSize(paramCube);
                ivec3 counterSize = imageSize(paramCounters);
                ivec2 signedSize = imageSize(paramSigned);
                ivec2 counterLineSize = imageSize(counterLines[i]);
                ivec3 cubeLayerSize = imageSize(cubeLayerGrid[i]);
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "struct CglResourceQueryInfo" in cuda_code
        assert "cudaSurfaceObject_t lineLayers;" in cuda_code
        assert "cudaSurfaceObject_t cubeImage;" in cuda_code
        assert "cudaSurfaceObject_t cubeCounters;" in cuda_code
        assert "cudaSurfaceObject_t signedCube;" in cuda_code
        assert "cudaSurfaceObject_t counterLines[2];" in cuda_code
        assert "CglResourceQueryInfo counterLines_metadata[2] = {};" in cuda_code
        assert "cudaSurfaceObject_t cubeLayerGrid[2];" in cuda_code
        assert "CglResourceQueryInfo cubeLayerGrid_metadata[2] = {};" in cuda_code
        assert (
            "__device__ void process(cudaSurfaceObject_t paramLines, "
            "CglResourceQueryInfo paramLines_metadata, "
            "cudaSurfaceObject_t paramCube, "
            "CglResourceQueryInfo paramCube_metadata, "
            "cudaSurfaceObject_t paramCounters, "
            "CglResourceQueryInfo paramCounters_metadata, "
            "cudaSurfaceObject_t paramSigned, "
            "CglResourceQueryInfo paramSigned_metadata, int i"
        ) in cuda_code
        assert (
            "float4 line = surf1DLayeredread<float4>"
            "(paramLines, lineCoord.x * sizeof(float4), lineCoord.y);" in cuda_code
        )
        assert (
            "surf1DLayeredwrite("
            "line, paramLines, lineCoord.x * sizeof(float4), lineCoord.y);" in cuda_code
        )
        assert (
            "float4 cube = surfCubemapread<float4>"
            "(paramCube, cubeCoord.x * sizeof(float4), cubeCoord.y, cubeCoord.z);"
            in cuda_code
        )
        assert (
            "surfCubemapwrite("
            "cube, paramCube, cubeCoord.x * sizeof(float4), cubeCoord.y, "
            "cubeCoord.z);" in cuda_code
        )
        assert (
            "uint count = surfCubemapLayeredread<uint>"
            "(paramCounters, cubeLayerCoord.x * sizeof(uint), "
            "cubeLayerCoord.y, cubeLayerCoord.z);" in cuda_code
        )
        assert (
            "surfCubemapLayeredwrite(count, paramCounters, "
            "cubeLayerCoord.x * sizeof(uint), cubeLayerCoord.y, "
            "cubeLayerCoord.z);" in cuda_code
        )
        assert (
            "int signedValue = surfCubemapread<int>"
            "(paramSigned, cubeCoord.x * sizeof(int), cubeCoord.y, cubeCoord.z);"
            in cuda_code
        )
        assert (
            "surfCubemapwrite(signedValue, paramSigned, "
            "cubeCoord.x * sizeof(int), cubeCoord.y, cubeCoord.z);" in cuda_code
        )
        assert (
            "uint gridCount = surf1DLayeredread<uint>"
            "(counterLines[i], lineCoord.x * sizeof(uint), lineCoord.y);" in cuda_code
        )
        assert (
            "surf1DLayeredwrite(gridCount, counterLines[i], "
            "lineCoord.x * sizeof(uint), lineCoord.y);" in cuda_code
        )
        assert (
            "float4 gridCube = surfCubemapLayeredread<float4>"
            "(cubeLayerGrid[i], cubeLayerCoord.x * sizeof(float4), "
            "cubeLayerCoord.y, cubeLayerCoord.z);" in cuda_code
        )
        assert (
            "surfCubemapLayeredwrite(gridCube, cubeLayerGrid[i], "
            "cubeLayerCoord.x * sizeof(float4), cubeLayerCoord.y, "
            "cubeLayerCoord.z);" in cuda_code
        )
        assert (
            "int2 lineSize = cgl_imageSize_image1DArray(paramLines_metadata);"
            in cuda_code
        )
        assert (
            "int2 cubeSize = cgl_imageSize_imageCube(paramCube_metadata);" in cuda_code
        )
        assert (
            "int3 counterSize = cgl_imageSize_uimageCubeArray"
            "(paramCounters_metadata);" in cuda_code
        )
        assert (
            "int2 signedSize = cgl_imageSize_iimageCube(paramSigned_metadata);"
            in cuda_code
        )
        assert (
            "int2 counterLineSize = cgl_imageSize_uimage1DArray"
            "(counterLines_metadata[i]);" in cuda_code
        )
        assert (
            "int3 cubeLayerSize = cgl_imageSize_imageCubeArray"
            "(cubeLayerGrid_metadata[i]);" in cuda_code
        )
        assert "RWTexture1DArray<" not in cuda_code
        assert "RWTextureCube<" not in cuda_code
        assert "RWTextureCubeArray<" not in cuda_code
        assert "imageLoad(" not in cuda_code
        assert "imageStore(" not in cuda_code
        assert "imageSize(" not in cuda_code

    def test_typed_hlsl_sampled_resources_emit_cuda_sampler_calls(self, tmp_path):
        source_code = """
        shader TypedSampledCUDA {
            Texture1D<float4> ramp;
            Texture1DArray<float4> lineLayers;
            Texture2D<float4> tex;
            Texture2DArray<float4> layers;
            Texture3D<float4> volumeMap;
            TextureCube<float4> cubeMap;
            TextureCubeArray<float4> cubeLayers;
            Texture2D<float4> textureGrid[2];
            Texture2DArray<float4> layerGrid[2];

            void sampleResources(
                Texture2D<float4> paramTex,
                Texture2DArray<float4> paramLayers,
                Texture3D<float4> paramVolume,
                TextureCube<float4> paramCube,
                TextureCubeArray<float4> paramCubes,
                float u,
                vec2 uv,
                vec2 lineCoord,
                vec3 uvLayer,
                vec3 uvw,
                vec3 dir,
                vec4 dirLayer,
                float du,
                vec2 ddx2,
                vec2 ddy2,
                vec3 ddx3,
                vec3 ddy3,
                vec4 ddxCube,
                vec4 ddyCube
            ) {
                vec4 rampColor = texture(ramp, u);
                vec4 rampMip = textureLod(ramp, u, 1.0f);
                vec4 rampGrad = textureGrad(ramp, u, du, du);
                vec4 lineLayerColor = texture(lineLayers, lineCoord);
                vec4 lineLayerMip = textureLod(lineLayers, lineCoord, 1.0f);
                vec4 lineLayerGrad = textureGrad(lineLayers, lineCoord, du, du);
                vec4 color = texture(paramTex, uv);
                vec4 texMip = textureLod(paramTex, uv, 2.0f);
                vec4 texGrad = textureGrad(paramTex, uv, ddx2, ddy2);
                vec4 layerColor = texture(paramLayers, uvLayer);
                vec4 layerMip = textureLod(paramLayers, uvLayer, 2.0f);
                vec4 layerGrad = textureGrad(paramLayers, uvLayer, ddx2, ddy2);
                vec4 volumeColor = texture(paramVolume, uvw);
                vec4 volumeMip = textureLod(paramVolume, uvw, 1.0f);
                vec4 volumeGrad = textureGrad(paramVolume, uvw, ddx3, ddy3);
                vec4 cubeColor = texture(paramCube, dir);
                vec4 cubeMip = textureLod(paramCube, dir, 1.0f);
                vec4 cubeGrad = textureGrad(paramCube, dir, ddxCube, ddyCube);
                vec4 cubeLayerColor = texture(paramCubes, dirLayer);
                vec4 cubeLayerMip = textureLod(paramCubes, dirLayer, 2.0f);
                vec4 cubeLayerGrad = textureGrad(
                    paramCubes,
                    dirLayer,
                    ddxCube,
                    ddyCube
                );
            }

            void sampleArrays(
                Texture2D<float4> paramTextures[2],
                Texture2DArray<float4> paramLayerTextures[2],
                int index,
                vec2 uv,
                vec3 uvLayer
            ) {
                vec4 globalSample = texture(textureGrid[index], uv);
                vec4 globalMip = textureLod(textureGrid[index], uv, 1.0f);
                vec4 globalGrad = textureGrad(textureGrid[index], uv, uv, uv);
                vec4 globalLayer = texture(layerGrid[index], uvLayer);
                vec4 globalLayerMip = textureLod(layerGrid[index], uvLayer, 1.0f);
                vec4 globalLayerGrad = textureGrad(layerGrid[index], uvLayer, uv, uv);
                vec4 paramSample = texture(paramTextures[index], uv);
                vec4 paramMip = textureLod(paramTextures[index], uv, 1.0f);
                vec4 paramGrad = textureGrad(paramTextures[index], uv, uv, uv);
                vec4 paramLayer = texture(paramLayerTextures[index], uvLayer);
                vec4 paramLayerMip = textureLod(
                    paramLayerTextures[index],
                    uvLayer,
                    1.0f
                );
                vec4 paramLayerGrad = textureGrad(
                    paramLayerTextures[index],
                    uvLayer,
                    uv,
                    uv
                );
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "cudaTextureObject_t ramp;" in cuda_code
        assert "cudaTextureObject_t lineLayers;" in cuda_code
        assert "cudaTextureObject_t tex;" in cuda_code
        assert "cudaTextureObject_t layers;" in cuda_code
        assert "cudaTextureObject_t volumeMap;" in cuda_code
        assert "cudaTextureObject_t cubeMap;" in cuda_code
        assert "cudaTextureObject_t cubeLayers;" in cuda_code
        assert "cudaTextureObject_t textureGrid[2];" in cuda_code
        assert "cudaTextureObject_t layerGrid[2];" in cuda_code
        assert (
            "__device__ void sampleResources(cudaTextureObject_t paramTex, "
            "cudaTextureObject_t paramLayers, cudaTextureObject_t paramVolume, "
            "cudaTextureObject_t paramCube, cudaTextureObject_t paramCubes"
        ) in cuda_code
        assert (
            "__device__ void sampleArrays(cudaTextureObject_t paramTextures[2], "
            "cudaTextureObject_t paramLayerTextures[2], int index"
        ) in cuda_code
        assert "float4 rampColor = tex1D<float4>(ramp, u);" in cuda_code
        assert "float4 rampMip = tex1DLod<float4>(ramp, u, 1.0f);" in cuda_code
        assert "float4 rampGrad = tex1DGrad<float4>(ramp, u, du, du);" in cuda_code
        assert (
            "float4 lineLayerColor = tex1DLayered<float4>"
            "(lineLayers, lineCoord.x, lineCoord.y);" in cuda_code
        )
        assert (
            "float4 lineLayerMip = tex1DLayeredLod<float4>"
            "(lineLayers, lineCoord.x, lineCoord.y, 1.0f);" in cuda_code
        )
        assert (
            "float4 lineLayerGrad = tex1DLayeredGrad<float4>"
            "(lineLayers, lineCoord.x, lineCoord.y, du, du);" in cuda_code
        )
        assert "float4 color = tex2D<float4>(paramTex, uv.x, uv.y);" in cuda_code
        assert (
            "float4 texMip = tex2DLod<float4>(paramTex, uv.x, uv.y, 2.0f);" in cuda_code
        )
        assert (
            "float4 texGrad = tex2DGrad<float4>(paramTex, uv.x, uv.y, ddx2, ddy2);"
            in cuda_code
        )
        assert (
            "float4 layerColor = tex2DLayered<float4>"
            "(paramLayers, uvLayer.x, uvLayer.y, uvLayer.z);" in cuda_code
        )
        assert (
            "float4 layerMip = tex2DLayeredLod<float4>"
            "(paramLayers, uvLayer.x, uvLayer.y, uvLayer.z, 2.0f);" in cuda_code
        )
        assert (
            "float4 layerGrad = tex2DLayeredGrad<float4>"
            "(paramLayers, uvLayer.x, uvLayer.y, uvLayer.z, ddx2, ddy2);" in cuda_code
        )
        assert (
            "float4 volumeColor = tex3D<float4>(paramVolume, uvw.x, uvw.y, uvw.z);"
            in cuda_code
        )
        assert (
            "float4 volumeMip = tex3DLod<float4>(paramVolume, uvw.x, uvw.y, uvw.z, 1.0f);"
            in cuda_code
        )
        assert (
            "float4 volumeGrad = tex3DGrad<float4>"
            "(paramVolume, uvw.x, uvw.y, uvw.z, "
            "make_float4(ddx3.x, ddx3.y, ddx3.z, 0.0f), "
            "make_float4(ddy3.x, ddy3.y, ddy3.z, 0.0f));" in cuda_code
        )
        assert (
            "float4 cubeColor = texCubemap<float4>(paramCube, dir.x, dir.y, dir.z);"
            in cuda_code
        )
        assert (
            "float4 cubeMip = texCubemapLod<float4>(paramCube, dir.x, dir.y, dir.z, 1.0f);"
            in cuda_code
        )
        assert (
            "float4 cubeGrad = texCubemapGrad<float4>"
            "(paramCube, dir.x, dir.y, dir.z, ddxCube, ddyCube);" in cuda_code
        )
        assert (
            "float4 cubeLayerColor = texCubemapLayered<float4>"
            "(paramCubes, dirLayer.x, dirLayer.y, dirLayer.z, dirLayer.w);" in cuda_code
        )
        assert (
            "float4 cubeLayerMip = texCubemapLayeredLod<float4>"
            "(paramCubes, dirLayer.x, dirLayer.y, dirLayer.z, dirLayer.w, 2.0f);"
            in cuda_code
        )
        assert (
            "float4 cubeLayerGrad = texCubemapLayeredGrad<float4>"
            "(paramCubes, dirLayer.x, dirLayer.y, dirLayer.z, dirLayer.w, "
            "ddxCube, ddyCube);" in cuda_code
        )
        assert (
            "float4 globalSample = tex2D<float4>(textureGrid[index], uv.x, uv.y);"
            in cuda_code
        )
        assert (
            "float4 globalMip = tex2DLod<float4>(textureGrid[index], uv.x, uv.y, 1.0f);"
            in cuda_code
        )
        assert (
            "float4 globalGrad = tex2DGrad<float4>(textureGrid[index], uv.x, uv.y, uv, uv);"
            in cuda_code
        )
        assert (
            "float4 globalLayer = tex2DLayered<float4>"
            "(layerGrid[index], uvLayer.x, uvLayer.y, uvLayer.z);" in cuda_code
        )
        assert (
            "float4 globalLayerMip = tex2DLayeredLod<float4>"
            "(layerGrid[index], uvLayer.x, uvLayer.y, uvLayer.z, 1.0f);" in cuda_code
        )
        assert (
            "float4 globalLayerGrad = tex2DLayeredGrad<float4>"
            "(layerGrid[index], uvLayer.x, uvLayer.y, uvLayer.z, uv, uv);" in cuda_code
        )
        assert (
            "float4 paramSample = tex2D<float4>(paramTextures[index], uv.x, uv.y);"
            in cuda_code
        )
        assert (
            "float4 paramMip = tex2DLod<float4>(paramTextures[index], uv.x, uv.y, 1.0f);"
            in cuda_code
        )
        assert (
            "float4 paramGrad = tex2DGrad<float4>(paramTextures[index], uv.x, uv.y, uv, uv);"
            in cuda_code
        )
        assert (
            "float4 paramLayer = tex2DLayered<float4>"
            "(paramLayerTextures[index], uvLayer.x, uvLayer.y, uvLayer.z);" in cuda_code
        )
        assert (
            "float4 paramLayerMip = tex2DLayeredLod<float4>"
            "(paramLayerTextures[index], uvLayer.x, uvLayer.y, uvLayer.z, 1.0f);"
            in cuda_code
        )
        assert (
            "float4 paramLayerGrad = tex2DLayeredGrad<float4>"
            "(paramLayerTextures[index], uvLayer.x, uvLayer.y, uvLayer.z, uv, uv);"
            in cuda_code
        )
        assert "Texture1D<" not in cuda_code
        assert "Texture2D<" not in cuda_code
        assert "Texture3D<" not in cuda_code
        assert "TextureCube<" not in cuda_code
        assert " = texture(" not in cuda_code
        assert " = textureLod(" not in cuda_code
        assert " = textureGrad(" not in cuda_code

        compile_smoke_source = """
        shader TypedTextureSmoke {
            Texture2D<float4> tex;

            compute {
                void main() {
                    vec2 uv = vec2(0.5f, 0.25f);
                    vec4 color = texture(tex, uv);
                }
            }
        }
        """
        smoke_ast = Parser(Lexer(compile_smoke_source).tokens).parse()
        compile_cuda_if_nvcc_available(CudaCodeGen().generate(smoke_ast), tmp_path)

    def test_typed_hlsl_sampled_resource_queries_and_fetch_emit_cuda_helpers(
        self, tmp_path
    ):
        """Test CUDA maps typed HLSL texture query/fetch resource aliases."""
        source_code = """
        shader TypedTextureQueriesCUDA {
            Texture1D<float4> ramp;
            Texture1DArray<float4> lineLayers;
            Texture2D<float4> colorMap;
            Texture2DArray<float4> layers;
            Texture3D<float4> volumeMap;
            TextureCube<float4> cubeMap;
            TextureCubeArray<float4> cubeLayers;
            Texture2DMS<float4> msTex;
            Texture2DMSArray<float4> msLayers;
            Texture2D<float4> textureGrid[2];

            void queryResources(
                Texture1D<float4> paramRamp,
                Texture2D<float4> paramTex,
                Texture2DArray<float4> paramLayers,
                Texture2DMS<float4> paramMs,
                int slot,
                int x,
                ivec2 pixel,
                ivec3 pixelLayer,
                ivec4 cubeArrayPixel,
                int sampleIndex
            ) {
                int rampSize = textureSize(paramRamp, 0);
                ivec2 lineLayerSize = textureSize(lineLayers, 0);
                ivec2 texSize = textureSize(paramTex, 0);
                ivec3 layerSize = textureSize(paramLayers, 1);
                ivec3 volumeSize = textureSize(volumeMap, 0);
                ivec2 cubeSize = textureSize(cubeMap, 0);
                ivec3 cubeArraySize = textureSize(cubeLayers, 0);
                ivec2 msSize = textureSize(paramMs, 0);
                ivec3 msLayerSize = textureSize(msLayers, 0);
                int texLevels = textureQueryLevels(paramTex);
                int layerLevels = textureQueryLevels(layers);
                int gridLevels = textureQueryLevels(textureGrid[slot]);
                int samples = textureSamples(paramMs);
                int layerSamples = textureSamples(msLayers);
                vec4 fetchRamp = texelFetch(paramRamp, x, 0);
                vec4 fetchLineLayer = texelFetch(lineLayers, pixel, 0);
                vec4 fetchTex = texelFetch(paramTex, pixel, 0);
                vec4 fetchLayer = texelFetch(paramLayers, pixelLayer, 0);
                vec4 fetchCube = texelFetch(cubeMap, pixelLayer, 0);
                vec4 fetchCubeArray = texelFetch(cubeLayers, cubeArrayPixel, 0);
                vec4 fetchMs = texelFetch(msTex, pixel, sampleIndex);
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert "struct CglResourceQueryInfo" in cuda_code
        assert "__device__ inline int cgl_lod_extent" in cuda_code
        assert "cudaTextureObject_t ramp;" in cuda_code
        assert "cudaTextureObject_t lineLayers;" in cuda_code
        assert "cudaTextureObject_t colorMap;" in cuda_code
        assert "cudaTextureObject_t layers;" in cuda_code
        assert "cudaTextureObject_t volumeMap;" in cuda_code
        assert "cudaTextureObject_t cubeMap;" in cuda_code
        assert "cudaTextureObject_t cubeLayers;" in cuda_code
        assert "cudaTextureObject_t msTex;" in cuda_code
        assert "cudaTextureObject_t msLayers;" in cuda_code
        assert "cudaTextureObject_t textureGrid[2];" in cuda_code
        assert "CglResourceQueryInfo lineLayers_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo layers_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo volumeMap_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo cubeMap_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo cubeLayers_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo msLayers_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo textureGrid_metadata[2] = {};" in cuda_code
        assert (
            "__device__ void queryResources("
            "cudaTextureObject_t paramRamp, "
            "CglResourceQueryInfo paramRamp_metadata, "
            "cudaTextureObject_t paramTex, "
            "CglResourceQueryInfo paramTex_metadata, "
            "cudaTextureObject_t paramLayers, "
            "CglResourceQueryInfo paramLayers_metadata, "
            "cudaTextureObject_t paramMs, "
            "CglResourceQueryInfo paramMs_metadata, int slot"
        ) in cuda_code
        assert (
            "int rampSize = cgl_textureSize_sampler1D"
            "(paramRamp_metadata, 0);" in cuda_code
        )
        assert (
            "int2 lineLayerSize = cgl_textureSize_sampler1DArray"
            "(lineLayers_metadata, 0);" in cuda_code
        )
        assert (
            "int2 texSize = cgl_textureSize_sampler2D(paramTex_metadata, 0);"
            in cuda_code
        )
        assert (
            "int3 layerSize = cgl_textureSize_sampler2DArray"
            "(paramLayers_metadata, 1);" in cuda_code
        )
        assert (
            "int3 volumeSize = cgl_textureSize_sampler3D"
            "(volumeMap_metadata, 0);" in cuda_code
        )
        assert (
            "int2 cubeSize = cgl_textureSize_samplerCube"
            "(cubeMap_metadata, 0);" in cuda_code
        )
        assert (
            "int3 cubeArraySize = cgl_textureSize_samplerCubeArray"
            "(cubeLayers_metadata, 0);" in cuda_code
        )
        assert (
            "int2 msSize = cgl_textureSize_sampler2DMS(paramMs_metadata);" in cuda_code
        )
        assert (
            "int3 msLayerSize = cgl_textureSize_sampler2DMSArray"
            "(msLayers_metadata);" in cuda_code
        )
        assert (
            "int texLevels = cgl_textureQueryLevels_sampler2D"
            "(paramTex_metadata);" in cuda_code
        )
        assert (
            "int layerLevels = cgl_textureQueryLevels_sampler2DArray"
            "(layers_metadata);" in cuda_code
        )
        assert (
            "int gridLevels = cgl_textureQueryLevels_sampler2D"
            "(textureGrid_metadata[slot]);" in cuda_code
        )
        assert (
            "int samples = cgl_textureSamples_sampler2DMS(paramMs_metadata);"
            in cuda_code
        )
        assert (
            "int layerSamples = cgl_textureSamples_sampler2DMSArray"
            "(msLayers_metadata);" in cuda_code
        )
        assert "float4 fetchRamp = tex1Dfetch<float4>(paramRamp, x);" in cuda_code
        assert (
            "float4 fetchLineLayer = tex1DLayered<float4>"
            "(lineLayers, pixel.x, pixel.y);" in cuda_code
        )
        assert (
            "float4 fetchTex = tex2D<float4>(paramTex, pixel.x, pixel.y);" in cuda_code
        )
        assert (
            "float4 fetchLayer = tex2DLayered<float4>"
            "(paramLayers, pixelLayer.x, pixelLayer.y, pixelLayer.z);" in cuda_code
        )
        assert (
            "float4 fetchCube = /* unsupported CUDA sampled resource call: "
            "texelFetch on samplerCube */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float4 fetchCubeArray = /* unsupported CUDA sampled resource call: "
            "texelFetch on samplerCubeArray */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float4 fetchMs = /* unsupported CUDA multisample resource call: "
            "texelFetch on sampler2DMS */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert "Texture1D<" not in cuda_code
        assert "Texture2D<" not in cuda_code
        assert "Texture3D<" not in cuda_code
        assert "TextureCube<" not in cuda_code
        assert "textureSize(" not in cuda_code
        assert "textureSamples(" not in cuda_code
        assert "textureQueryLevels(" not in cuda_code
        assert "texelFetch(" not in cuda_code

        compile_smoke_source = """
        shader TypedTextureQuerySmoke {
            Texture2D<float4> tex;

            compute {
                void main() {
                    ivec2 pixel = ivec2(0, 0);
                    ivec2 dims = textureSize(tex, 0);
                    vec4 color = texelFetch(tex, pixel, 0);
                }
            }
        }
        """
        smoke_ast = Parser(Lexer(compile_smoke_source).tokens).parse()
        compile_cuda_if_nvcc_available(CudaCodeGen().generate(smoke_ast), tmp_path)

    def test_hlsl_style_cube_and_array_surfaces_emit_cuda_surface_calls(self, tmp_path):
        source_code = """
        shader HlslSurfaceAliasesCUDA {
            RWTexture1DArray<float4> lineLayers;
            RWTextureCube<float4> cubeImage;
            RWTextureCubeArray<float4> cubeLayers;
            RWTexture1DArray<uint> counters;
            RWTextureCubeArray<int> signedCubeLayers;

            void process(ivec2 lineCoord, ivec3 cubeCoord, ivec3 cubeLayerCoord) {
                vec4 line = imageLoad(lineLayers, lineCoord);
                imageStore(lineLayers, lineCoord, line);
                vec4 face = imageLoad(cubeImage, cubeCoord);
                imageStore(cubeImage, cubeCoord, face);
                vec4 layerFace = imageLoad(cubeLayers, cubeLayerCoord);
                imageStore(cubeLayers, cubeLayerCoord, layerFace);
                uint count = imageLoad(counters, lineCoord);
                imageStore(counters, lineCoord, count);
                int signedValue = imageLoad(signedCubeLayers, cubeLayerCoord);
                imageStore(signedCubeLayers, cubeLayerCoord, signedValue);
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "cudaSurfaceObject_t lineLayers;" in cuda_code
        assert "cudaSurfaceObject_t cubeImage;" in cuda_code
        assert "cudaSurfaceObject_t cubeLayers;" in cuda_code
        assert "cudaSurfaceObject_t counters;" in cuda_code
        assert "cudaSurfaceObject_t signedCubeLayers;" in cuda_code
        assert (
            "float4 line = surf1DLayeredread<float4>"
            "(lineLayers, lineCoord.x * sizeof(float4), lineCoord.y);" in cuda_code
        )
        assert (
            "surf1DLayeredwrite("
            "line, lineLayers, lineCoord.x * sizeof(float4), lineCoord.y);" in cuda_code
        )
        assert (
            "float4 face = surfCubemapread<float4>"
            "(cubeImage, cubeCoord.x * sizeof(float4), cubeCoord.y, cubeCoord.z);"
            in cuda_code
        )
        assert (
            "surfCubemapwrite("
            "face, cubeImage, cubeCoord.x * sizeof(float4), cubeCoord.y, "
            "cubeCoord.z);" in cuda_code
        )
        assert (
            "float4 layerFace = surfCubemapLayeredread<float4>"
            "(cubeLayers, cubeLayerCoord.x * sizeof(float4), cubeLayerCoord.y, "
            "cubeLayerCoord.z);" in cuda_code
        )
        assert (
            "surfCubemapLayeredwrite("
            "layerFace, cubeLayers, cubeLayerCoord.x * sizeof(float4), "
            "cubeLayerCoord.y, cubeLayerCoord.z);" in cuda_code
        )
        assert (
            "uint count = surf1DLayeredread<uint>"
            "(counters, lineCoord.x * sizeof(uint), lineCoord.y);" in cuda_code
        )
        assert (
            "surf1DLayeredwrite("
            "count, counters, lineCoord.x * sizeof(uint), lineCoord.y);" in cuda_code
        )
        assert (
            "int signedValue = surfCubemapLayeredread<int>"
            "(signedCubeLayers, cubeLayerCoord.x * sizeof(int), cubeLayerCoord.y, "
            "cubeLayerCoord.z);" in cuda_code
        )
        assert (
            "surfCubemapLayeredwrite("
            "signedValue, signedCubeLayers, cubeLayerCoord.x * sizeof(int), "
            "cubeLayerCoord.y, cubeLayerCoord.z);" in cuda_code
        )
        assert "RWTexture1DArray<" not in cuda_code
        assert "RWTextureCube<" not in cuda_code
        assert "RWTextureCubeArray<" not in cuda_code
        assert "imageLoad(" not in cuda_code
        assert "imageStore(" not in cuda_code
        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_structured_buffer_resources_emit_cuda_pointer_access(self):
        source_code = """
        shader StructuredBufferCUDA {
            struct Particle {
                float weight;
            };

            StructuredBuffer<int> input;
            RWStructuredBuffer<int> values;
            RWStructuredBuffer<Particle> particles;
            StructuredBuffer<uint> readonlyCounts[2];

            void process(
                StructuredBuffer<float> inputValues,
                RWStructuredBuffer<float> outputValues,
                uint index,
                uint which,
                float value,
                Particle p
            ) {
                int g = input.Load(index);
                values.Store(index, g);
                values[index] = g + 1;
                int loadedWrite = values[index];
                float localValue = buffer_load(inputValues, index);
                buffer_store(outputValues, index, localValue + value);
                Particle particleValue = particles.Load(index);
                particles.Store(index, p);
                uint count = readonlyCounts[which].Load(index);
            }

            void rejectReadOnlyStores(
                StructuredBuffer<int> readOnly,
                uint index,
                int value
            ) {
                readOnly.Store(index, value);
                buffer_store(readOnly, index, value);
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert "const int* input;" in cuda_code
        assert "int* values;" in cuda_code
        assert "Particle* particles;" in cuda_code
        assert "const uint* readonlyCounts[2];" in cuda_code
        assert (
            "__device__ void process(const float* inputValues, float* outputValues, "
            "uint index, uint which, float value, Particle p)"
        ) in cuda_code
        assert "int g = input[index];" in cuda_code
        assert "values[index] = g;" in cuda_code
        assert "values[index] = (g + 1);" in cuda_code
        assert "int loadedWrite = values[index];" in cuda_code
        assert "float localValue = inputValues[index];" in cuda_code
        assert "outputValues[index] = (localValue + value);" in cuda_code
        assert "Particle particleValue = particles[index];" in cuda_code
        assert "particles[index] = p;" in cuda_code
        assert "uint count = readonlyCounts[which][index];" in cuda_code
        assert (
            "/* unsupported CUDA structured buffer call: "
            "Store on StructuredBuffer<int> */ ((void)0);" in cuda_code
        )
        assert (
            "/* unsupported CUDA structured buffer call: "
            "buffer_store on StructuredBuffer<int> */ ((void)0);" in cuda_code
        )
        assert "StructuredBuffer<int> input;" not in cuda_code
        assert "StructuredBuffer<float> inputValues" not in cuda_code
        assert "RWStructuredBuffer<" not in cuda_code
        assert ".Load(" not in cuda_code
        assert ".Store(" not in cuda_code
        assert "buffer_load(" not in cuda_code
        assert "buffer_store(" not in cuda_code

    def test_glsl_buffer_blocks_emit_cuda_structs_pointers_and_metadata(self):
        source_code = """
        layout(std430, binding = 3) readonly buffer float values[];

        layout(std140, binding = 4) buffer ParticleBlock {
            vec4 positions[2];
            uint count;
        } particles;

        float readValue(uint index) {
            return values[index];
        }

        void writeParticle(uint index, vec4 value) {
            particles.positions[index] = value;
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert (
            "// CrossGL resource metadata: name=values kind=glsl_buffer_block "
            "layout=std430 access=readonly"
        ) in cuda_code
        assert "const float* values;" in cuda_code
        assert "struct ParticleBlock" in cuda_code
        assert "float4 positions[2];" in cuda_code
        assert "uint count;" in cuda_code
        assert (
            "// CrossGL resource metadata: name=particles kind=glsl_buffer_block "
            "layout=std140"
        ) in cuda_code
        assert "ParticleBlock particles;" in cuda_code
        assert "return values[index];" in cuda_code
        assert "particles.positions[index] = value;" in cuda_code

    def test_glsl_buffer_block_arrays_preserve_cuda_placeholder_contracts(self):
        source_code = """
        layout(std430, binding = 5) readonly buffer ReadBlock {
            uint values[4];
        } readonlyBlocks[2];

        layout(std140, binding = 7) buffer WriteBlock {
            vec4 positions[2];
        } writableBlocks[3];

        uint readBlock(uint which, uint index) {
            return readonlyBlocks[which].values[index];
        }

        void writeBlock(uint which, vec4 value) {
            writableBlocks[which].positions[1] = value;
        }

        void blockedBlockWrite(uint which, uint index, uint value) {
            readonlyBlocks[which].values[index] = value;
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert "struct ReadBlock" in cuda_code
        assert "uint values[4];" in cuda_code
        assert (
            "// CrossGL resource metadata: name=readonlyBlocks "
            "kind=glsl_buffer_block layout=std430 access=readonly set=0 "
            "binding=5 binding_source=explicit count=2"
        ) in cuda_code
        assert "__device__ ReadBlock readonlyBlocks[2];" in cuda_code
        assert "const ReadBlock" not in cuda_code
        assert "struct WriteBlock" in cuda_code
        assert "float4 positions[2];" in cuda_code
        assert (
            "// CrossGL resource metadata: name=writableBlocks "
            "kind=glsl_buffer_block layout=std140 set=0 binding=7 "
            "binding_source=explicit count=3"
        ) in cuda_code
        assert "WriteBlock writableBlocks[3];" in cuda_code
        assert "return readonlyBlocks[which].values[index];" in cuda_code
        assert "writableBlocks[which].positions[1] = value;" in cuda_code
        assert (
            "/* unsupported CUDA GLSL buffer block assignment: resource "
            "'readonlyBlocks' is readonly */ ((void)0);"
        ) in cuda_code

    def test_readonly_glsl_buffer_blocks_are_not_uninitialized_const_objects(self):
        # #4192: a `__device__ const` object needs an initializer, so a
        # readonly block, sized array or scalar is declared as HIP declares
        # it; only a runtime-sized array keeps `const` on its pointee.
        source_code = """
        layout(std430, binding = 0) readonly buffer B0 { float fin[]; };
        layout(std430, binding = 1) buffer B1 { float outp[]; };
        layout(std430, binding = 2) readonly buffer R { float data[]; uint n; } r;
        layout(std430, binding = 3) readonly buffer float sized[4];
        layout(std430, binding = 7) readonly buffer float one;
        layout(std430, binding = 8) readonly buffer float values[];

        void scale(uint i) {
            outp[i] = fin[i] * 2.0 + r.data[i] + sized[1] + one + values[i];
        }

        void blockedWrite(uint value) {
            r.n = value;
        }
        """

        ast = Parser(Lexer(source_code).tokens).parse()
        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert "__device__ B0 b0;" in cuda_code
        assert "__device__ B1 b1;" in cuda_code
        assert "__device__ R r;" in cuda_code
        assert "__device__ float sized[4];" in cuda_code
        assert "__device__ float one;" in cuda_code
        assert "__device__ const float* values;" in cuda_code
        for declaration in (
            "const B0 b0",
            "const R r",
            "const float sized",
            "const float one",
        ):
            assert declaration not in cuda_code
        assert (
            "b1.outp[i] = (((((b0.fin[i] * 2.0f) + r.data[i]) + sized[1]) + one)"
            " + values[i]);"
        ) in cuda_code
        assert (
            "/* unsupported CUDA GLSL buffer block assignment: resource "
            "'r' is readonly */ ((void)0);"
        ) in cuda_code

    def test_glsl_buffer_block_runtime_arrays_and_atomics_emit_cuda(self):
        source_code = """
        layout(std430, binding = 1) buffer CounterBlock {
            uint counters[];
            int signedCounters[];
        } counters;

        uint addCounter(uint index, uint value) {
            return atomicAdd(counters.counters[index], value);
        }

        uint swapCounter(uint index, uint expected, uint replacement) {
            return atomicCompSwap(counters.counters[index], expected, replacement);
        }

        int maxSigned(uint index, int value) {
            return atomicMax(counters.signedCounters[index], value);
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "uint* counters;" in cuda_code
        assert "int* signedCounters;" in cuda_code
        assert "return atomicAdd(&counters.counters[index], value);" in cuda_code
        assert (
            "return atomicCAS(&counters.counters[index], expected, replacement);"
        ) in cuda_code
        assert "return atomicMax(&counters.signedCounters[index], value);" in cuda_code
        assert "atomicAdd(counters.counters[index]" not in cuda_code

    def test_glsl_buffer_block_access_diagnostics_emit_cuda(self):
        source_code = """
        layout(std430, binding = 1) readonly buffer ReadonlyBlock {
            uint counters[];
            uint value;
        } readBlock;

        layout(std430, binding = 2) writeonly buffer WriteonlyBlock {
            uint counters[];
        } writeBlock;

        uint blockedAtomic(uint index, uint value) {
            return atomicAdd(readBlock.counters[index], value);
        }

        void blockedStore(uint value) {
            readBlock.value = value;
        }

        uint blockedRead(uint index) {
            return writeBlock.counters[index];
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert (
            "return /* unsupported CUDA GLSL buffer block atomicAdd: resource "
            "'readBlock' is readonly */ 0u;"
        ) in cuda_code
        assert (
            "/* unsupported CUDA GLSL buffer block assignment: resource "
            "'readBlock' is readonly */ ((void)0);"
        ) in cuda_code
        assert (
            "return /* unsupported CUDA GLSL buffer block load: resource "
            "'writeBlock' is writeonly */ 0u;"
        ) in cuda_code

    def test_structured_buffer_dimensions_emit_cuda_length_sidecars(self):
        source_code = """
        shader StructuredBufferDimensionsCUDA {
            RWStructuredBuffer<int> values;
            StructuredBuffer<uint> readonlyCounts[2];
            AppendStructuredBuffer<int> appendValues;

            uint countOne(StructuredBuffer<uint> input) {
                return buffer_dimensions(input);
            }

            uint countInner(RWStructuredBuffer<int> localValues, uint index) {
                uint len = buffer_dimensions(localValues);
                return len + index;
            }

            uint countValues(RWStructuredBuffer<int> localValues) {
                uint len;
                buffer_dimensions(localValues, len);
                return countInner(localValues, 0);
            }

            void process(uint which) {
                uint globalLen = buffer_dimensions(values);
                uint arrayLen;
                buffer_dimensions(readonlyCounts[which], arrayLen);
                values.GetDimensions(globalLen);
                uint helperLen = countValues(values);
                uint oneLen = countOne(readonlyCounts[which]);
                uint appendLen = buffer_dimensions(appendValues);
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "int* values;" in cuda_code
        assert "const uint* values_length;" in cuda_code
        assert "const uint* readonlyCounts[2];" in cuda_code
        assert "const uint* readonlyCounts_length[2];" in cuda_code
        assert "int* appendValues;" in cuda_code
        assert "const uint* appendValues_length;" in cuda_code
        assert "uint* appendValues_counter;" in cuda_code
        assert (
            "__device__ uint countOne(const uint* input, " "const uint* input_length)"
        ) in cuda_code
        assert (
            "__device__ uint countInner(int* localValues, "
            "const uint* localValues_length, uint index)"
        ) in cuda_code
        assert (
            "__device__ uint countValues(int* localValues, "
            "const uint* localValues_length)"
        ) in cuda_code
        assert "return input_length[0];" in cuda_code
        assert "uint len = localValues_length[0];" in cuda_code
        assert "len = localValues_length[0];" in cuda_code
        assert "return countInner(localValues, localValues_length, 0);" in cuda_code
        assert "uint globalLen = values_length[0];" in cuda_code
        assert "arrayLen = readonlyCounts_length[which][0];" in cuda_code
        assert "globalLen = values_length[0];" in cuda_code
        assert "uint helperLen = countValues(values, values_length);" in cuda_code
        assert (
            "uint oneLen = countOne(readonlyCounts[which], "
            "readonlyCounts_length[which]);"
        ) in cuda_code
        assert "uint appendLen = appendValues_length[0];" in cuda_code
        assert "buffer_dimensions(" not in cuda_code
        assert ".GetDimensions(" not in cuda_code

    def test_buffer_reference_dimensions_emit_cuda_length_sidecars(self):
        source_code = """
        shader BufferReferenceDimensionsCUDA {
            RWStructuredBuffer<int> values;
            StructuredBuffer<uint> readonlyCounts[2];
            RWByteAddressBuffer output;

            uint countStructuredRef(RWStructuredBuffer<int>& valuesRef) {
                return buffer_dimensions(valuesRef);
            }

            uint countReadonlyRef(StructuredBuffer<uint>& countsRef) {
                return buffer_dimensions(countsRef);
            }

            uint countBytesRef(RWByteAddressBuffer& outputRef) {
                return buffer_dimensions(outputRef);
            }

            compute {
                void main(uint which) {
                    uint len = countStructuredRef(values);
                    uint readLen = countReadonlyRef(readonlyCounts[which]);
                    uint byteLen = countBytesRef(output);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "int* values;" in cuda_code
        assert "const uint* values_length;" in cuda_code
        assert "const uint* readonlyCounts[2];" in cuda_code
        assert "const uint* readonlyCounts_length[2];" in cuda_code
        assert "unsigned char* output;" in cuda_code
        assert "const uint* output_length;" in cuda_code
        assert (
            "__device__ uint countStructuredRef"
            "(int* const& valuesRef, const uint* valuesRef_length)" in cuda_code
        )
        assert (
            "__device__ uint countReadonlyRef"
            "(const uint* const& countsRef, const uint* countsRef_length)" in cuda_code
        )
        assert (
            "__device__ uint countBytesRef"
            "(unsigned char* const& outputRef, const uint* outputRef_length)"
            in cuda_code
        )
        assert "return valuesRef_length[0];" in cuda_code
        assert "return countsRef_length[0];" in cuda_code
        assert "return outputRef_length[0];" in cuda_code
        assert "uint len = countStructuredRef(values, values_length);" in cuda_code
        assert (
            "uint readLen = countReadonlyRef(readonlyCounts[which], "
            "readonlyCounts_length[which]);" in cuda_code
        )
        assert "uint byteLen = countBytesRef(output, output_length);" in cuda_code
        assert "RWStructuredBuffer<" not in cuda_code
        assert "StructuredBuffer<" not in cuda_code
        assert "RWByteAddressBuffer" not in cuda_code
        assert "buffer_dimensions(" not in cuda_code

    def test_append_consume_structured_buffers_emit_cuda_counter_helpers(
        self, tmp_path
    ):
        """Test CUDA lowers append/consume buffers through explicit counters."""
        source_code = """
        shader AppendConsumeCUDA {
            struct Particle {
                float weight;
            };

            AppendStructuredBuffer<Particle> appendParticles;
            ConsumeStructuredBuffer<Particle> consumeParticles;
            AppendStructuredBuffer<Particle> appendQueues[2];

            void helper(
                AppendStructuredBuffer<Particle> outParticles,
                ConsumeStructuredBuffer<Particle> inParticles,
                Particle p
            ) {
                outParticles.Append(p);
                Particle q = inParticles.Consume();
                buffer_append(outParticles, q);
                Particle r = buffer_consume(inParticles);
            }

            void process(uint which, Particle p) {
                appendParticles.Append(p);
                buffer_append(appendQueues[which], p);
                Particle a = consumeParticles.Consume();
                Particle b = buffer_consume(consumeParticles);
                helper(appendParticles, consumeParticles, b);
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "Particle* appendParticles;" in cuda_code
        assert "uint* appendParticles_counter;" in cuda_code
        assert "const Particle* consumeParticles;" in cuda_code
        assert "uint* consumeParticles_counter;" in cuda_code
        assert "Particle* appendQueues[2];" in cuda_code
        assert "uint* appendQueues_counter[2];" in cuda_code
        assert (
            "__device__ void helper(Particle* outParticles, "
            "uint* outParticles_counter, const Particle* inParticles, "
            "uint* inParticles_counter, Particle p)"
        ) in cuda_code
        assert (
            "template <typename T>\n"
            "__device__ inline void cgl_append_structured_buffer"
            "(T* buffer, uint* counter, const T& value)"
        ) in cuda_code
        assert (
            "template <typename T>\n"
            "__device__ inline T cgl_consume_structured_buffer"
            "(const T* buffer, uint* counter)"
        ) in cuda_code
        assert "uint index = atomicAdd(counter, 1u);" in cuda_code
        assert "uint index = atomicSub(counter, 1u) - 1u;" in cuda_code
        assert (
            "cgl_append_structured_buffer("
            "appendParticles, appendParticles_counter, p);"
        ) in cuda_code
        assert (
            "cgl_append_structured_buffer("
            "appendQueues[which], appendQueues_counter[which], p);"
        ) in cuda_code
        assert (
            "Particle a = cgl_consume_structured_buffer("
            "consumeParticles, consumeParticles_counter);"
        ) in cuda_code
        assert (
            "Particle b = cgl_consume_structured_buffer("
            "consumeParticles, consumeParticles_counter);"
        ) in cuda_code
        assert (
            "helper(appendParticles, appendParticles_counter, consumeParticles, "
            "consumeParticles_counter, b);"
        ) in cuda_code
        assert "AppendStructuredBuffer<" not in cuda_code
        assert "ConsumeStructuredBuffer<" not in cuda_code
        assert ".Append(" not in cuda_code
        assert ".Consume(" not in cuda_code
        assert "buffer_append(" not in cuda_code
        assert "buffer_consume(" not in cuda_code

        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_append_consume_buffer_references_forward_cuda_counters(self, tmp_path):
        source_code = """
        shader AppendConsumeReferenceCUDA {
            struct Particle {
                float weight;
            };

            AppendStructuredBuffer<Particle> appendParticles;
            ConsumeStructuredBuffer<Particle> consumeParticles;
            AppendStructuredBuffer<Particle> appendQueues[2];
            ConsumeStructuredBuffer<Particle> consumeQueues[2];

            void pushRef(AppendStructuredBuffer<Particle>& outRef, Particle p) {
                outRef.Append(p);
                buffer_append(outRef, p);
            }

            Particle popRef(ConsumeStructuredBuffer<Particle>& inRef) {
                Particle a = inRef.Consume();
                Particle b = buffer_consume(inRef);
                return b;
            }

            Particle roundTrip(
                AppendStructuredBuffer<Particle>& outRef,
                ConsumeStructuredBuffer<Particle>& inRef,
                Particle p
            ) {
                pushRef(outRef, p);
                Particle consumed = popRef(inRef);
                return consumed;
            }

            void process(uint which, Particle p) {
                pushRef(appendParticles, p);
                pushRef(appendQueues[which], p);
                Particle a = popRef(consumeParticles);
                Particle b = popRef(consumeQueues[which]);
                Particle c = roundTrip(appendQueues[which], consumeQueues[which], b);
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "Particle* appendParticles;" in cuda_code
        assert "uint* appendParticles_counter;" in cuda_code
        assert "const Particle* consumeParticles;" in cuda_code
        assert "uint* consumeParticles_counter;" in cuda_code
        assert "Particle* appendQueues[2];" in cuda_code
        assert "uint* appendQueues_counter[2];" in cuda_code
        assert "const Particle* consumeQueues[2];" in cuda_code
        assert "uint* consumeQueues_counter[2];" in cuda_code
        assert (
            "__device__ void pushRef(Particle* const& outRef, "
            "uint* outRef_counter, Particle p)"
        ) in cuda_code
        assert (
            "__device__ Particle popRef(const Particle* const& inRef, "
            "uint* inRef_counter)"
        ) in cuda_code
        assert (
            "__device__ Particle roundTrip(Particle* const& outRef, "
            "uint* outRef_counter, const Particle* const& inRef, "
            "uint* inRef_counter, Particle p)"
        ) in cuda_code
        assert "cgl_append_structured_buffer(outRef, outRef_counter, p);" in cuda_code
        assert (
            "Particle a = cgl_consume_structured_buffer(inRef, inRef_counter);"
            in cuda_code
        )
        assert (
            "Particle b = cgl_consume_structured_buffer(inRef, inRef_counter);"
            in cuda_code
        )
        assert "pushRef(outRef, outRef_counter, p);" in cuda_code
        assert "Particle consumed = popRef(inRef, inRef_counter);" in cuda_code
        assert "pushRef(appendParticles, appendParticles_counter, p);" in cuda_code
        assert (
            "pushRef(appendQueues[which], appendQueues_counter[which], p);" in cuda_code
        )
        assert (
            "Particle a = popRef(consumeParticles, consumeParticles_counter);"
            in cuda_code
        )
        assert (
            "Particle b = popRef(consumeQueues[which], "
            "consumeQueues_counter[which]);"
        ) in cuda_code
        assert (
            "Particle c = roundTrip(appendQueues[which], "
            "appendQueues_counter[which], consumeQueues[which], "
            "consumeQueues_counter[which], b);"
        ) in cuda_code
        assert "AppendStructuredBuffer<" not in cuda_code
        assert "ConsumeStructuredBuffer<" not in cuda_code
        assert ".Append(" not in cuda_code
        assert ".Consume(" not in cuda_code
        assert "buffer_append(" not in cuda_code
        assert "buffer_consume(" not in cuda_code

        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_append_consume_untraceable_counters_emit_cuda_diagnostics(self, tmp_path):
        source_code = """
        shader AppendConsumeCounterDiagnosticCUDA {
            struct Particle {
                float weight;
            };

            AppendStructuredBuffer<Particle> appendParticles;
            ConsumeStructuredBuffer<Particle> consumeParticles;

            AppendStructuredBuffer<Particle> chooseAppend(bool useGlobal) {
                return appendParticles;
            }

            ConsumeStructuredBuffer<Particle> chooseConsume(bool useGlobal) {
                return consumeParticles;
            }

            void process(bool useGlobal, Particle p) {
                chooseAppend(useGlobal).Append(p);
                buffer_append(chooseAppend(useGlobal), p);
                Particle a = chooseConsume(useGlobal).Consume();
                Particle b = buffer_consume(chooseConsume(useGlobal));
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert "__device__ Particle* chooseAppend(bool useGlobal)" in cuda_code
        assert "__device__ const Particle* chooseConsume(bool useGlobal)" in cuda_code
        assert (
            "/* unsupported CUDA structured buffer call: "
            "Append on AppendStructuredBuffer<Particle> */ ((void)0);"
        ) in cuda_code
        assert (
            "/* unsupported CUDA structured buffer call: "
            "buffer_append on AppendStructuredBuffer<Particle> */ ((void)0);"
        ) in cuda_code
        assert (
            "Particle a = /* unsupported CUDA structured buffer call: "
            "Consume on ConsumeStructuredBuffer<Particle> */ Particle{};"
        ) in cuda_code
        assert (
            "Particle b = /* unsupported CUDA structured buffer call: "
            "buffer_consume on ConsumeStructuredBuffer<Particle> */ Particle{};"
        ) in cuda_code
        assert "cgl_append_structured_buffer(chooseAppend" not in cuda_code
        assert "cgl_consume_structured_buffer(chooseConsume" not in cuda_code
        assert ".Append(" not in cuda_code
        assert ".Consume(" not in cuda_code
        assert "buffer_append(" not in cuda_code
        assert "buffer_consume(" not in cuda_code

        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_plain_shared_array_atomics_emit_cuda_pointer_atomics(self, tmp_path):
        source_code = """
        shader SharedArrayAtomicsCUDA {
            compute {
                void bump(uint counters[32], uint index, uint value) {
                    uint old = atomicAdd(counters[index], value);
                    uint swapped = atomicCompareExchange(counters[index], old, value);
                    uint missing = atomicAdd(counters[index]);
                    uint invalid = atomicAdd(index + value, value);
                }

                void main() {
                    shared uint sharedCounters[32];
                    shared uint2 vectorCounters[32];
                    uint oldShared = atomicAdd(
                        sharedCounters[gl_LocalInvocationID.x],
                        1u
                    );
                    uint oldExplicit = atomicAdd(
                        &sharedCounters[gl_LocalInvocationID.x],
                        oldShared
                    );
                    uint2 badVector = atomicAdd(
                        vectorCounters[gl_LocalInvocationID.x],
                        uint2(1u, 2u)
                    );
                    bump(sharedCounters, gl_LocalInvocationID.x, oldExplicit);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert "__shared__ uint sharedCounters[32];" in cuda_code
        assert "__shared__ uint2 vectorCounters[32];" in cuda_code
        assert "uint old = atomicAdd(&counters[index], value);" in cuda_code
        assert "uint swapped = atomicCAS(&counters[index], old, value);" in cuda_code
        assert (
            "uint oldShared = atomicAdd(&sharedCounters[threadIdx.x], 1u);" in cuda_code
        )
        assert (
            "uint oldExplicit = atomicAdd(&sharedCounters[threadIdx.x], oldShared);"
            in cuda_code
        )
        assert (
            "uint missing = /* unsupported CUDA atomic call: atomicAdd requires "
            "2 argument(s) */ 0u;" in cuda_code
        )
        assert (
            "uint invalid = /* unsupported CUDA atomic call: atomicAdd requires "
            "assignable scalar target */ 0u;" in cuda_code
        )
        assert (
            "uint2 badVector = /* unsupported CUDA atomic call: atomicAdd on "
            "uint2 requires supported scalar int/uint/i64/u64/float/double/half target */ "
            "make_uint2(0u, 0u);" in cuda_code
        )
        assert "atomicAdd(sharedCounters[" not in cuda_code
        assert "atomicAdd(counters[" not in cuda_code
        assert "atomicAdd(&&" not in cuda_code
        assert "atomicCompareExchange(" not in cuda_code
        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_u64_plain_pointer_atomic_add_emits_cuda_64_bit_atomic(self, tmp_path):
        source_code = """
        shader Atomic64CUDA {
            compute {
                void main(u64* counters, uint index, u64 value) {
                    u64 direct = atomicAdd(counters, value);
                    u64 indexed = atomicAdd(counters[index], value);
                }
            }
        }
        """

        ast = Parser(Lexer(source_code).tokens).parse()
        cuda_code = CudaCodeGen().generate(ast)

        assert (
            'extern "C" __global__ void compute_main('
            "unsigned long long* counters, uint index, "
            "unsigned long long value)" in cuda_code
        )
        assert "unsigned long long direct = atomicAdd(counters, value);" in cuda_code
        assert (
            "unsigned long long indexed = atomicAdd(&counters[index], value);"
            in cuda_code
        )
        assert "unsupported CUDA atomic call" not in cuda_code
        assert "atomicAdd(counters[index]" not in cuda_code

        if shutil.which("nvcc") is not None:
            compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_uint64_t_atomic_target_is_cast_to_unsigned_long_long(self):
        source_code = """
        shader Atomic64Uint64T {
            compute {
                void main(uint64_t* counters, uint index, uint64_t value) {
                    uint64_t direct = atomicAdd(counters, value);
                    uint64_t indexed = atomicAdd(counters[index], value);
                    uint64_t block = atomicAdd_block(counters, value);
                }
            }
        }
        """

        cuda_code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

        assert (
            "uint64_t direct = atomicAdd("
            "reinterpret_cast<unsigned long long*>(counters), value);" in cuda_code
        )
        assert (
            "uint64_t indexed = atomicAdd("
            "reinterpret_cast<unsigned long long*>(&counters[index]), value);"
            in cuda_code
        )
        assert (
            "uint64_t block = atomicAdd_block("
            "reinterpret_cast<unsigned long long*>(counters), value);" in cuda_code
        )

    def test_scoped_atomics_emit_cuda_pointer_atomics(self, tmp_path):
        source_code = """
        shader ScopedAtomicsCUDA {
            compute {
                layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
                buffer uint* outp;
                buffer int* signedOut;
                buffer float* floatOut;
                void main() {
                    shared uint2 vectorCounters[4];
                    uint i = gl_GlobalInvocationID.x;
                    uint a = atomicInc_block(outp[i], 7u);
                    uint b = atomicDec_system(outp[i], 7u);
                    uint c = atomicAdd_block(outp[i], 1u);
                    uint d = atomicCAS_system(outp[i], a, b);
                    int e = atomicMax_block(signedOut[i], -1);
                    int f = atomicExch_system(signedOut[i], 2);
                    float g = atomicAdd_system(floatOut[i], 1.0f);
                    int signedInc = atomicInc_block(signedOut[i], 1);
                    uint missing = atomicInc_block(outp[i]);
                    uint2 badVector = atomicAdd_system(
                        vectorCounters[i],
                        uint2(1u, 2u)
                    );
                }
            }
        }
        """

        ast = Parser(Lexer(source_code).tokens).parse()
        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert "uint a = atomicInc_block(&outp[i], 7u);" in cuda_code
        assert "uint b = atomicDec_system(&outp[i], 7u);" in cuda_code
        assert "uint c = atomicAdd_block(&outp[i], 1u);" in cuda_code
        assert "uint d = atomicCAS_system(&outp[i], a, b);" in cuda_code
        assert "int e = atomicMax_block(&signedOut[i], -1);" in cuda_code
        assert "int f = atomicExch_system(&signedOut[i], 2);" in cuda_code
        assert "float g = atomicAdd_system(&floatOut[i], 1.0f);" in cuda_code
        assert (
            "int signedInc = /* unsupported CUDA atomic call: atomicInc_block on "
            "int requires supported scalar uint target */ 0;" in cuda_code
        )
        assert (
            "uint missing = /* unsupported CUDA atomic call: atomicInc_block "
            "requires 2 argument(s) */ 0u;" in cuda_code
        )
        assert (
            "uint2 badVector = /* unsupported CUDA atomic call: atomicAdd_system on "
            "uint2 requires supported scalar int/uint/i64/u64/float/double/half target */ "
            "make_uint2(0u, 0u);" in cuda_code
        )
        assert "_block(outp[" not in cuda_code
        assert "_system(outp[" not in cuda_code
        assert "_block(signedOut[" not in cuda_code
        assert "_system(signedOut[" not in cuda_code

        if shutil.which("nvcc") is not None:
            compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    @pytest.mark.parametrize(
        "intrinsic",
        [
            f"atomic{operation}{scope}"
            for operation in (
                "Add",
                "Sub",
                "Min",
                "Max",
                "And",
                "Or",
                "Xor",
                "Inc",
                "Dec",
                "Exch",
                "CAS",
            )
            for scope in ("_block", "_system")
        ],
    )
    def test_every_scoped_atomic_takes_the_target_address(self, intrinsic):
        operands = "a, b" if intrinsic.startswith("atomicCAS") else "a"
        source_code = f"""
        shader EveryScopedAtomicCUDA {{
            compute {{
                layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
                buffer uint* outp;
                void main() {{
                    uint i = gl_GlobalInvocationID.x;
                    uint a = 1u;
                    uint b = 2u;
                    uint old = {intrinsic}(outp[i], {operands});
                }}
            }}
        }}
        """

        ast = Parser(Lexer(source_code).tokens).parse()
        cuda_code = CudaCodeGen().generate(ast)

        assert f"uint old = {intrinsic}(&outp[i], {operands});" in cuda_code

    def test_plain_pointer_reference_atomics_emit_cuda_diagnostics(self, tmp_path):
        source_code = """
        shader PointerReferenceAtomicsCUDA {
            struct AtomicHolder {
                uint* value;
                const uint* readonly;
                uint2* vectorPtr;
            };

            void bumpPointers(
                uint* writable,
                const uint* readonly,
                uint2* vectorPtr,
                uint index,
                uint value
            ) {
                uint direct = atomicAdd(writable, value);
                uint indexed = atomicAdd(writable[index], value);
                uint blocked = atomicAdd(readonly, value);
                uint blockedIndexed = atomicAdd(readonly[index], value);
                uint blockedAddress = atomicAdd(&writable, value);
                uint2 blockedVector = atomicAdd(vectorPtr, uint2(1u, 2u));
            }

            void bumpReferences(uint& mut writable, uint& readonly, uint value) {
                uint refDirect = atomicAdd(writable, value);
                uint refAddress = atomicAdd(&writable, refDirect);
                uint refBlocked = atomicAdd(readonly, value);
            }

            void bumpMembers(AtomicHolder holder, uint index, uint value) {
                uint member = atomicAdd(holder.value, value);
                uint memberIndexed = atomicAdd(holder.value[index], value);
                uint blockedMember = atomicAdd(holder.readonly, value);
                uint blockedMemberIndexed = atomicAdd(
                    holder.readonly[index],
                    value
                );
                uint2 blockedVectorMember = atomicAdd(
                    holder.vectorPtr,
                    uint2(3u, 4u)
                );
            }

            void bumpHolderPointer(AtomicHolder* holder, uint index, uint value) {
                uint pointerMember = atomicAdd(holder->value, value);
                uint pointerMemberIndexed = atomicAdd(holder->value[index], value);
                uint pointerBlocked = atomicAdd(holder->readonly, value);
                uint pointerBlockedIndexed = atomicAdd(
                    holder->readonly[index],
                    value
                );
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert "PointerType(" not in cuda_code
        assert "ReferenceType(" not in cuda_code
        assert "uint* value;" in cuda_code
        assert "const uint* readonly;" in cuda_code
        assert "uint2* vectorPtr;" in cuda_code
        assert (
            "__device__ void bumpPointers(uint* writable, const uint* readonly, "
            "uint2* vectorPtr, uint index, uint value)"
        ) in cuda_code
        assert (
            "__device__ void bumpReferences(uint& writable, const uint& readonly, "
            "uint value)"
        ) in cuda_code
        assert "uint direct = atomicAdd(writable, value);" in cuda_code
        assert "uint indexed = atomicAdd(&writable[index], value);" in cuda_code
        assert "uint member = atomicAdd(holder.value, value);" in cuda_code
        assert (
            "uint memberIndexed = atomicAdd(&holder.value[index], value);" in cuda_code
        )
        assert "uint pointerMember = atomicAdd(holder->value, value);" in cuda_code
        assert (
            "uint pointerMemberIndexed = atomicAdd(&holder->value[index], value);"
            in cuda_code
        )
        assert "uint refDirect = atomicAdd(&writable, value);" in cuda_code
        assert "uint refAddress = atomicAdd(&writable, refDirect);" in cuda_code
        assert (
            "uint blocked = /* unsupported CUDA atomic call: atomicAdd on const "
            "uint* requires writable pointer target */ 0u;" in cuda_code
        )
        assert (
            "uint blockedIndexed = /* unsupported CUDA atomic call: atomicAdd on "
            "const uint* requires writable pointer target */ 0u;" in cuda_code
        )
        assert (
            "uint blockedAddress = /* unsupported CUDA atomic call: atomicAdd on "
            "uint* requires pointer target, not address of pointer */ 0u;" in cuda_code
        )
        assert (
            "uint2 blockedVector = /* unsupported CUDA atomic call: atomicAdd on "
            "uint2* requires supported scalar int/uint/i64/u64/float/double/half target */ "
            "make_uint2(0u, 0u);" in cuda_code
        )
        assert (
            "uint refBlocked = /* unsupported CUDA atomic call: atomicAdd on const "
            "uint& requires mutable reference target */ 0u;" in cuda_code
        )
        assert (
            "uint blockedMember = /* unsupported CUDA atomic call: atomicAdd on "
            "const uint* requires writable pointer target */ 0u;" in cuda_code
        )
        assert (
            "uint blockedMemberIndexed = /* unsupported CUDA atomic call: "
            "atomicAdd on const uint* requires writable pointer target */ 0u;"
            in cuda_code
        )
        assert (
            "uint pointerBlocked = /* unsupported CUDA atomic call: atomicAdd on "
            "const uint* requires writable pointer target */ 0u;" in cuda_code
        )
        assert (
            "uint pointerBlockedIndexed = /* unsupported CUDA atomic call: "
            "atomicAdd on const uint* requires writable pointer target */ 0u;"
            in cuda_code
        )
        assert (
            "uint2 blockedVectorMember = /* unsupported CUDA atomic call: "
            "atomicAdd on uint2* requires supported scalar int/uint/i64/u64/float/double/half target "
            "*/ make_uint2(0u, 0u);" in cuda_code
        )
        assert "atomicAdd(readonly" not in cuda_code
        assert "uint blockedAddress = atomicAdd(&writable, value);" not in cuda_code
        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_pointer_reference_helper_returns_and_aliases_emit_cuda(self, tmp_path):
        source_code = """
        shader PointerReferenceHelpersCUDA {
            struct Holder {
                uint* value;
                uint* fallback;
            };

            fn choosePtr(uint* lhs, uint* rhs, bool flag) -> uint* {
                return flag ? lhs : rhs;
            }

            fn chooseRef(uint& mut lhs, uint& mut rhs, bool flag) -> uint& mut {
                return flag ? lhs : rhs;
            }

            void assignAliases(
                Holder holder,
                Holder* holderPtr,
                uint* writable,
                uint& mut left,
                uint& mut right,
                bool flag,
                uint index
            ) {
                uint* selected = choosePtr(writable, holder.value, flag);
                uint* selectedMember = choosePtr(
                    holderPtr->value,
                    holder.fallback,
                    flag
                );
                holder.value = selected;
                holderPtr->fallback = selectedMember;
                uint fromPointer = selected[index];
                uint fromPointerMember = holderPtr->fallback[index];
                uint& mut selectedRef = chooseRef(left, right, flag);
                selectedRef = fromPointer + fromPointerMember;
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "PointerType(" not in cuda_code
        assert "ReferenceType(" not in cuda_code
        assert "uint* value;" in cuda_code
        assert "uint* fallback;" in cuda_code
        assert (
            "__device__ uint* choosePtr(uint* lhs, uint* rhs, bool flag)" in cuda_code
        )
        assert (
            "__device__ uint& chooseRef(uint& lhs, uint& rhs, bool flag)" in cuda_code
        )
        assert "return (flag ? lhs : rhs);" in cuda_code
        assert "Holder* holderPtr" in cuda_code
        assert "uint* selected = choosePtr(writable, holder.value, flag);" in cuda_code
        assert (
            "uint* selectedMember = choosePtr(holderPtr->value, holder.fallback, flag);"
            in cuda_code
        )
        assert "holder.value = selected;" in cuda_code
        assert "holderPtr->fallback = selectedMember;" in cuda_code
        assert "uint fromPointer = selected[index];" in cuda_code
        assert "uint fromPointerMember = holderPtr->fallback[index];" in cuda_code
        assert "uint& selectedRef = chooseRef(left, right, flag);" in cuda_code
        assert "selectedRef = (fromPointer + fromPointerMember);" in cuda_code
        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_pointer_address_and_dereference_unary_ir_emit_cuda(self, tmp_path):
        uint_type = PrimitiveType("uint")
        uint_pointer_type = PointerType(uint_type)
        ast = ShaderNode(
            name="PointerUnaryCUDA",
            execution_model=ExecutionModel.GENERAL_PURPOSE,
            functions=[
                FunctionNode(
                    "writeValue",
                    PrimitiveType("void"),
                    [
                        ParameterNode("ptr", uint_pointer_type),
                        ParameterNode("value", uint_type),
                    ],
                    BlockNode(
                        [
                            AssignmentNode(
                                ArrayAccessNode(
                                    IdentifierNode("ptr"),
                                    LiteralNode(0, PrimitiveType("int")),
                                ),
                                IdentifierNode("value"),
                            )
                        ]
                    ),
                ),
                FunctionNode(
                    "loadValue",
                    uint_type,
                    [ParameterNode("ptr", PointerType(uint_type))],
                    BlockNode(
                        [
                            ReturnNode(
                                UnaryOpNode("*", IdentifierNode("ptr")),
                            )
                        ]
                    ),
                ),
                FunctionNode(
                    "useValue",
                    PrimitiveType("void"),
                    [ParameterNode("value", uint_type)],
                    BlockNode(
                        [
                            VariableNode(
                                "local",
                                uint_type,
                                IdentifierNode("value"),
                            ),
                            FunctionCallNode(
                                IdentifierNode("writeValue"),
                                [
                                    UnaryOpNode("&", IdentifierNode("local")),
                                    LiteralNode(7, uint_type),
                                ],
                            ),
                            VariableNode(
                                "loaded",
                                uint_type,
                                FunctionCallNode(
                                    IdentifierNode("loadValue"),
                                    [UnaryOpNode("&", IdentifierNode("local"))],
                                ),
                            ),
                        ]
                    ),
                ),
            ],
        )

        cuda_code = CudaCodeGen().generate(ast)

        assert "PointerType(" not in cuda_code
        assert "UnaryOpNode(" not in cuda_code
        assert "__device__ void writeValue(uint* ptr, uint value)" in cuda_code
        assert "ptr[0] = value;" in cuda_code
        assert "__device__ uint loadValue(uint* ptr)" in cuda_code
        assert "return *ptr;" in cuda_code
        assert "__device__ void useValue(uint value)" in cuda_code
        assert "uint local = value;" in cuda_code
        assert "writeValue(&local, 7u);" in cuda_code
        assert "uint loaded = loadValue(&local);" in cuda_code
        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_structured_buffer_element_atomics_emit_cuda_pointer_atomics(
        self, tmp_path
    ):
        """Test CUDA atomics on RWStructuredBuffer scalar element lvalues."""
        source_code = """
        shader StructuredBufferAtomicsCUDA {
            struct Particle {
                uint counter;
                float weight;
            };

            StructuredBuffer<uint> readonlyCounts;
            RWStructuredBuffer<uint> counters;
            RWStructuredBuffer<int> signedCounters;
            RWStructuredBuffer<uint2> vectorCounters;
            RWStructuredBuffer<Particle> particles;
            RWStructuredBuffer<uint> counterArrays[2];

            void process(uint index, uint which, uint value, int signedValue) {
                uint oldAdd = atomicAdd(counters[index], value);
                uint oldSub = atomicSub(counters[index], value);
                uint oldMin = atomicMin(counters[index], value);
                uint oldMax = atomicMax(counters[index], value);
                uint oldAnd = atomicAnd(counters[index], value);
                uint oldOr = atomicOr(counters[index], value);
                uint oldXor = atomicXor(counters[index], value);
                uint oldExchange = atomicExchange(counters[index], value);
                uint oldCas = atomicCompareExchange(counters[index], oldAdd, value);
                uint oldComp = atomicCompSwap(
                    counterArrays[which][index],
                    oldMin,
                    value
                );
                uint oldMember = atomicAdd(particles[index].counter, value);
                uint addressOldAdd = atomicAdd(&counters[index], value);
                uint addressOldCas = atomicCompareExchange(
                    &counterArrays[which][index],
                    oldMax,
                    value
                );
                uint addressOldMember = atomicAdd(&particles[index].counter, value);
                int oldSigned = atomicAdd(signedCounters[index], signedValue);
                int oldSignedSub = atomicSub(signedCounters[index], signedValue);
                int oldSignedAnd = atomicAnd(signedCounters[index], signedValue);
                int oldSignedOr = atomicOr(signedCounters[index], signedValue);
                int oldSignedXor = atomicXor(signedCounters[index], signedValue);
                int oldSignedCas = atomicCompareExchange(
                    signedCounters[index],
                    oldSigned,
                    signedValue
                );
                uint readOnlyOld = atomicAdd(readonlyCounts[index], value);
                uint readOnlyAddressOld = atomicAdd(&readonlyCounts[index], value);
                uint2 vectorOld = atomicAdd(vectorCounters[index], uint2(1u, 2u));
                uint2 vectorAddressOld = atomicAdd(
                    &vectorCounters[index],
                    uint2(3u, 4u)
                );
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert "const uint* readonlyCounts;" in cuda_code
        assert "uint* counters;" in cuda_code
        assert "int* signedCounters;" in cuda_code
        assert "uint2* vectorCounters;" in cuda_code
        assert "Particle* particles;" in cuda_code
        assert "uint* counterArrays[2];" in cuda_code
        assert "uint oldAdd = atomicAdd(&counters[index], value);" in cuda_code
        assert "uint oldSub = atomicSub(&counters[index], value);" in cuda_code
        assert "uint oldMin = atomicMin(&counters[index], value);" in cuda_code
        assert "uint oldMax = atomicMax(&counters[index], value);" in cuda_code
        assert "uint oldAnd = atomicAnd(&counters[index], value);" in cuda_code
        assert "uint oldOr = atomicOr(&counters[index], value);" in cuda_code
        assert "uint oldXor = atomicXor(&counters[index], value);" in cuda_code
        assert "uint oldExchange = atomicExch(&counters[index], value);" in cuda_code
        assert "uint oldCas = atomicCAS(&counters[index], oldAdd, value);" in cuda_code
        assert (
            "uint oldComp = atomicCAS(&counterArrays[which][index], oldMin, value);"
            in cuda_code
        )
        assert (
            "uint oldMember = atomicAdd(&particles[index].counter, value);" in cuda_code
        )
        assert "uint addressOldAdd = atomicAdd(&counters[index], value);" in cuda_code
        assert (
            "uint addressOldCas = atomicCAS(&counterArrays[which][index], "
            "oldMax, value);" in cuda_code
        )
        assert (
            "uint addressOldMember = atomicAdd(&particles[index].counter, value);"
            in cuda_code
        )
        assert (
            "int oldSigned = atomicAdd(&signedCounters[index], signedValue);"
            in cuda_code
        )
        assert (
            "int oldSignedSub = atomicSub(&signedCounters[index], signedValue);"
            in cuda_code
        )
        assert (
            "int oldSignedAnd = atomicAnd(&signedCounters[index], signedValue);"
            in cuda_code
        )
        assert (
            "int oldSignedOr = atomicOr(&signedCounters[index], signedValue);"
            in cuda_code
        )
        assert (
            "int oldSignedXor = atomicXor(&signedCounters[index], signedValue);"
            in cuda_code
        )
        assert (
            "int oldSignedCas = atomicCAS(&signedCounters[index], oldSigned, "
            "signedValue);" in cuda_code
        )
        assert (
            "uint readOnlyOld = /* unsupported CUDA structured buffer atomic: "
            "atomicAdd on StructuredBuffer<uint> requires RWStructuredBuffer target "
            "*/ 0u;" in cuda_code
        )
        assert (
            "uint readOnlyAddressOld = /* unsupported CUDA structured buffer atomic: "
            "atomicAdd on StructuredBuffer<uint> requires RWStructuredBuffer target "
            "*/ 0u;" in cuda_code
        )
        assert (
            "uint2 vectorOld = /* unsupported CUDA structured buffer atomic: "
            "atomicAdd on RWStructuredBuffer<uint2> requires supported scalar "
            "int/uint/i64/u64/float/double/half target */ make_uint2(0u, 0u);"
            in cuda_code
        )
        assert (
            "uint2 vectorAddressOld = /* unsupported CUDA structured buffer atomic: "
            "atomicAdd on RWStructuredBuffer<uint2> requires supported scalar "
            "int/uint/i64/u64/float/double/half target */ make_uint2(0u, 0u);"
            in cuda_code
        )
        assert "atomicAdd(&&" not in cuda_code
        assert "atomicCAS(&&" not in cuda_code
        assert (
            "uint readOnlyAddressOld = atomicAdd(&readonlyCounts[index], value);"
            not in (cuda_code)
        )
        assert "uint2 vectorAddressOld = atomicAdd(&vectorCounters[index]" not in (
            cuda_code
        )
        assert "atomicExchange(" not in cuda_code
        assert "atomicCompareExchange(" not in cuda_code
        assert "atomicCompSwap(" not in cuda_code
        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_structured_buffer_reference_atomics_keep_cuda_metadata(self, tmp_path):
        source_code = """
        shader StructuredBufferReferenceAtomicsCUDA {
            struct Particle {
                uint counter;
                float weight;
            };

            RWStructuredBuffer<uint> counters;
            RWStructuredBuffer<uint> counterArrays[2];
            RWStructuredBuffer<Particle> particles;
            StructuredBuffer<uint> readonlyCounts;

            uint bumpRef(
                RWStructuredBuffer<uint>& valuesRef,
                uint index,
                uint value
            ) {
                uint old = atomicAdd(valuesRef[index], value);
                uint exchanged = atomicExchange(&valuesRef[index], old);
                return exchanged;
            }

            uint bumpParticleRef(
                RWStructuredBuffer<Particle>& particleRef,
                uint index,
                uint value
            ) {
                return atomicAdd(particleRef[index].counter, value);
            }

            void rejectReadOnlyRef(
                StructuredBuffer<uint>& readonlyRef,
                uint index,
                uint value
            ) {
                uint blocked = atomicAdd(readonlyRef[index], value);
            }

            compute {
                void main(uint which, uint index, uint value) {
                    uint first = bumpRef(counters, index, value);
                    uint second = bumpRef(counterArrays[which], index, first);
                    uint third = bumpParticleRef(particles, index, second);
                    rejectReadOnlyRef(readonlyCounts, index, third);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert "uint* counters;" in cuda_code
        assert "uint* counterArrays[2];" in cuda_code
        assert "Particle* particles;" in cuda_code
        assert "const uint* readonlyCounts;" in cuda_code
        assert (
            "__device__ uint bumpRef(uint* const& valuesRef, " "uint index, uint value)"
        ) in cuda_code
        assert (
            "__device__ uint bumpParticleRef(Particle* const& particleRef, "
            "uint index, uint value)"
        ) in cuda_code
        assert (
            "__device__ void rejectReadOnlyRef("
            "const uint* const& readonlyRef, uint index, uint value)"
        ) in cuda_code
        assert "uint old = atomicAdd(&valuesRef[index], value);" in cuda_code
        assert "uint exchanged = atomicExch(&valuesRef[index], old);" in cuda_code
        assert "return atomicAdd(&particleRef[index].counter, value);" in cuda_code
        assert "uint first = bumpRef(counters, index, value);" in cuda_code
        assert "uint second = bumpRef(counterArrays[which], index, first);" in cuda_code
        assert "uint third = bumpParticleRef(particles, index, second);" in cuda_code
        assert "rejectReadOnlyRef(readonlyCounts, index, third);" in cuda_code
        assert (
            "uint blocked = /* unsupported CUDA structured buffer atomic: "
            "atomicAdd on const StructuredBuffer<uint>& requires "
            "RWStructuredBuffer target */ 0u;" in cuda_code
        )
        assert "valuesRef.atomicAdd(" not in cuda_code
        assert "atomicAdd(valuesRef[" not in cuda_code
        assert "atomicExchange(" not in cuda_code
        assert "atomicAdd(readonlyRef" not in cuda_code
        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_float_structured_buffer_add_and_exchange_atomics_emit_cuda_atomics(
        self, tmp_path
    ):
        """Test CUDA supports float add/exchange atomics on RWStructuredBuffer."""
        source_code = """
        shader FloatStructuredBufferAtomicsCUDA {
            RWStructuredBuffer<float> values;

            void process(uint index, float value) {
                float oldAdd = atomicAdd(values[index], value);
                float oldExchange = atomicExchange(values[index], value);
                float oldMin = atomicMin(values[index], value);
                float oldAnd = atomicAnd(values[index], value);
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert "float* values;" in cuda_code
        assert "float oldAdd = atomicAdd(&values[index], value);" in cuda_code
        assert "float oldExchange = atomicExch(&values[index], value);" in cuda_code
        assert (
            "float oldAnd = /* unsupported CUDA structured buffer atomic: "
            "atomicAnd on RWStructuredBuffer<float> requires supported scalar "
            "int/uint/i64/u64 target */ 0.0f;" in cuda_code
        )
        assert "float oldAdd = /* unsupported CUDA structured buffer atomic" not in (
            cuda_code
        )
        assert (
            "float oldExchange = /* unsupported CUDA structured buffer atomic"
            not in cuda_code
        )
        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_uint_structured_buffer_inc_dec_emit_cuda_bounded_atomics(self, tmp_path):
        source_code = """
        shader BoundedStructuredBufferAtomicsCUDA {
            RWStructuredBuffer<uint> counters;
            RWStructuredBuffer<int> signedCounters;
            RWStructuredBuffer<float> floatCounters;

            void process(uint index, uint limit, int signedLimit, float floatLimit) {
                uint oldInc = atomicInc(counters[index], limit);
                uint oldDec = atomicDec(counters[index], limit);
                int signedInc = atomicInc(signedCounters[index], signedLimit);
                float floatDec = atomicDec(floatCounters[index], floatLimit);
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert "uint* counters;" in cuda_code
        assert "int* signedCounters;" in cuda_code
        assert "float* floatCounters;" in cuda_code
        assert "uint oldInc = atomicInc(&counters[index], limit);" in cuda_code
        assert "uint oldDec = atomicDec(&counters[index], limit);" in cuda_code
        assert (
            "int signedInc = /* unsupported CUDA structured buffer atomic: "
            "atomicInc on RWStructuredBuffer<int> requires supported scalar "
            "uint target */ 0;" in cuda_code
        )
        assert (
            "float floatDec = /* unsupported CUDA structured buffer atomic: "
            "atomicDec on RWStructuredBuffer<float> requires supported scalar "
            "uint target */ 0.0f;" in cuda_code
        )
        assert "atomicAdd(&counters[index], limit)" not in cuda_code
        assert "atomicSub(&counters[index], limit)" not in cuda_code
        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_byte_address_buffer_resources_emit_cuda_byte_pointer_helpers(
        self, tmp_path
    ):
        """Test CUDA lowers byte-address buffers to typed byte-pointer helpers."""
        source_code = """
        shader ByteAddressBufferCUDA {
            ByteAddressBuffer readBytes;
            RWByteAddressBuffer writeBytes;
            RWByteAddressBuffer byteBuffers[2];

            void process(
                ByteAddressBuffer paramRead,
                RWByteAddressBuffer paramWrite,
                uint offset,
                uint index,
                uint value,
                uint2 pair,
                uint3 triple,
                uint4 quad
            ) {
                uint a = readBytes.Load(offset);
                uint2 b = paramRead.Load2(offset + 4u);
                uint3 c = byteBuffers[index].Load3(offset);
                uint4 d = writeBytes.Load4(offset);
                uint e = buffer_load(paramRead, offset);
                writeBytes.Store(offset, value);
                paramWrite.Store2(offset, pair);
                byteBuffers[index].Store3(offset, triple);
                writeBytes.Store4(offset, quad);
                buffer_store(paramWrite, offset, e);
                readBytes.Store(offset, value);
                buffer_store(readBytes, offset, value);
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert "const unsigned char* readBytes;" in cuda_code
        assert "unsigned char* writeBytes;" in cuda_code
        assert "unsigned char* byteBuffers[2];" in cuda_code
        assert (
            "__device__ void process(const unsigned char* paramRead, "
            "unsigned char* paramWrite, uint offset, uint index, uint value, "
            "uint2 pair, uint3 triple, uint4 quad)"
        ) in cuda_code
        assert (
            "__device__ inline uint cgl_byte_address_load_uint"
            "(const unsigned char* buffer, uint offset)" in cuda_code
        )
        assert "return *reinterpret_cast<const uint*>(buffer + offset);" in cuda_code
        assert (
            "__device__ inline uint4 cgl_byte_address_load_uint4"
            "(const unsigned char* buffer, uint offset)" in cuda_code
        )
        assert (
            "__device__ inline void cgl_byte_address_store_uint4"
            "(unsigned char* buffer, uint offset, uint4 value)" in cuda_code
        )
        assert "uint a = cgl_byte_address_load_uint(readBytes, offset);" in cuda_code
        assert (
            "uint2 b = cgl_byte_address_load_uint2(paramRead, (offset + 4u));"
            in cuda_code
        )
        assert (
            "uint3 c = cgl_byte_address_load_uint3(byteBuffers[index], offset);"
            in cuda_code
        )
        assert "uint4 d = cgl_byte_address_load_uint4(writeBytes, offset);" in cuda_code
        assert "uint e = cgl_byte_address_load_uint(paramRead, offset);" in cuda_code
        assert "cgl_byte_address_store_uint(writeBytes, offset, value);" in cuda_code
        assert "cgl_byte_address_store_uint2(paramWrite, offset, pair);" in cuda_code
        assert (
            "cgl_byte_address_store_uint3(byteBuffers[index], offset, triple);"
            in cuda_code
        )
        assert "cgl_byte_address_store_uint4(writeBytes, offset, quad);" in cuda_code
        assert "cgl_byte_address_store_uint(paramWrite, offset, e);" in cuda_code
        assert (
            "/* unsupported CUDA byte-address buffer call: "
            "Store on ByteAddressBuffer */ ((void)0);" in cuda_code
        )
        assert (
            "/* unsupported CUDA byte-address buffer call: "
            "buffer_store on ByteAddressBuffer */ ((void)0);" in cuda_code
        )
        assert "ByteAddressBuffer readBytes;" not in cuda_code
        assert "RWByteAddressBuffer writeBytes;" not in cuda_code
        assert "readBytes_length" not in cuda_code
        assert "writeBytes_length" not in cuda_code
        assert ".Load(" not in cuda_code
        assert ".Store(" not in cuda_code
        assert "buffer_load(" not in cuda_code
        assert "buffer_store(" not in cuda_code
        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_byte_address_buffer_dimensions_emit_cuda_length_sidecars(self, tmp_path):
        source_code = """
        shader ByteAddressBufferDimensionsCUDA {
            ByteAddressBuffer rawBytes;
            RWByteAddressBuffer rawOutput;
            RWByteAddressBuffer rawArray[2];

            uint countRaw(ByteAddressBuffer input) {
                return buffer_dimensions(input);
            }

            uint countOutput(RWByteAddressBuffer output) {
                uint count;
                output.GetDimensions(count);
                return count;
            }

            void process(uint which) {
                uint globalBytes = buffer_dimensions(rawBytes);
                uint writtenBytes;
                buffer_dimensions(rawOutput, writtenBytes);
                uint arrayBytes;
                rawArray[which].GetDimensions(arrayBytes);
                uint directBytes = rawOutput.GetDimensions();
                uint helperBytes = countRaw(rawBytes);
                uint helperArrayBytes = countOutput(rawArray[which]);
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "const unsigned char* rawBytes;" in cuda_code
        assert "const uint* rawBytes_length;" in cuda_code
        assert "unsigned char* rawOutput;" in cuda_code
        assert "const uint* rawOutput_length;" in cuda_code
        assert "unsigned char* rawArray[2];" in cuda_code
        assert "const uint* rawArray_length[2];" in cuda_code
        assert (
            "__device__ uint countRaw(const unsigned char* input, "
            "const uint* input_length)"
        ) in cuda_code
        assert (
            "__device__ uint countOutput(unsigned char* output, "
            "const uint* output_length)"
        ) in cuda_code
        assert "return input_length[0];" in cuda_code
        assert "count = output_length[0];" in cuda_code
        assert "uint globalBytes = rawBytes_length[0];" in cuda_code
        assert "writtenBytes = rawOutput_length[0];" in cuda_code
        assert "arrayBytes = rawArray_length[which][0];" in cuda_code
        assert "uint directBytes = rawOutput_length[0];" in cuda_code
        assert "uint helperBytes = countRaw(rawBytes, rawBytes_length);" in cuda_code
        assert (
            "uint helperArrayBytes = countOutput("
            "rawArray[which], rawArray_length[which]);"
        ) in cuda_code
        assert "buffer_dimensions(" not in cuda_code
        assert ".GetDimensions(" not in cuda_code
        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_byte_address_buffer_atomics_emit_cuda_atomic_helpers(self, tmp_path):
        source_code = """
        shader ByteAddressBufferAtomicsCUDA {
            ByteAddressBuffer readBytes;
            RWByteAddressBuffer writeBytes;
            RWByteAddressBuffer byteBuffers[2];

            uint helper(RWByteAddressBuffer output, uint offset, uint value) {
                uint oldValue = output.InterlockedAdd(offset, value);
                uint original;
                output.InterlockedExchange(offset, oldValue, original);
                return original;
            }

            void process(uint offset, uint which, uint value, uint compare) {
                uint oldAdd;
                writeBytes.InterlockedAdd(offset, value, oldAdd);
                uint oldMin = writeBytes.InterlockedMin(offset, value);
                uint oldMax = writeBytes.InterlockedMax(offset, value);
                uint oldAnd = writeBytes.InterlockedAnd(offset, value);
                uint oldOr = writeBytes.InterlockedOr(offset, value);
                uint oldXor = writeBytes.InterlockedXor(offset, value);
                uint oldExchange = writeBytes.InterlockedExchange(offset, value);
                uint oldCas;
                writeBytes.InterlockedCompareExchange(
                    offset,
                    compare,
                    value,
                    oldCas
                );
                uint oldCasExpr = byteBuffers[which].InterlockedCompareExchange(
                    offset,
                    oldCas,
                    value
                );
                uint helperOld = helper(byteBuffers[which], offset, value);
                readBytes.InterlockedAdd(offset, value, oldAdd);
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert "const unsigned char* readBytes;" in cuda_code
        assert "unsigned char* writeBytes;" in cuda_code
        assert "unsigned char* byteBuffers[2];" in cuda_code
        assert (
            "__device__ uint helper(unsigned char* output, " "uint offset, uint value)"
        ) in cuda_code
        assert (
            "__device__ inline uint cgl_byte_address_atomic_add_uint"
            "(unsigned char* buffer, uint offset, uint value)"
        ) in cuda_code
        assert (
            "return atomicAdd(reinterpret_cast<unsigned int*>(buffer + offset), "
            "value);" in cuda_code
        )
        assert "return atomicMin(reinterpret_cast<unsigned int*>(" in cuda_code
        assert "return atomicMax(reinterpret_cast<unsigned int*>(" in cuda_code
        assert "return atomicAnd(reinterpret_cast<unsigned int*>(" in cuda_code
        assert "return atomicOr(reinterpret_cast<unsigned int*>(" in cuda_code
        assert "return atomicXor(reinterpret_cast<unsigned int*>(" in cuda_code
        assert "return atomicExch(reinterpret_cast<unsigned int*>(" in cuda_code
        assert (
            "__device__ inline uint cgl_byte_address_atomic_compare_exchange_uint"
            "(unsigned char* buffer, uint offset, uint compare_value, uint value)"
            in cuda_code
        )
        assert (
            "return atomicCAS(reinterpret_cast<unsigned int*>(buffer + offset), "
            "compare_value, value);" in cuda_code
        )
        assert (
            "uint oldValue = cgl_byte_address_atomic_add_uint("
            "output, offset, value);"
        ) in cuda_code
        assert (
            "original = cgl_byte_address_atomic_exchange_uint("
            "output, offset, oldValue);"
        ) in cuda_code
        assert (
            "oldAdd = cgl_byte_address_atomic_add_uint(" "writeBytes, offset, value);"
        ) in cuda_code
        assert (
            "uint oldMin = cgl_byte_address_atomic_min_uint("
            "writeBytes, offset, value);"
        ) in cuda_code
        assert (
            "uint oldMax = cgl_byte_address_atomic_max_uint("
            "writeBytes, offset, value);"
        ) in cuda_code
        assert (
            "uint oldAnd = cgl_byte_address_atomic_and_uint("
            "writeBytes, offset, value);"
        ) in cuda_code
        assert (
            "uint oldOr = cgl_byte_address_atomic_or_uint("
            "writeBytes, offset, value);"
        ) in cuda_code
        assert (
            "uint oldXor = cgl_byte_address_atomic_xor_uint("
            "writeBytes, offset, value);"
        ) in cuda_code
        assert (
            "uint oldExchange = cgl_byte_address_atomic_exchange_uint("
            "writeBytes, offset, value);"
        ) in cuda_code
        assert (
            "oldCas = cgl_byte_address_atomic_compare_exchange_uint("
            "writeBytes, offset, compare, value);"
        ) in cuda_code
        assert (
            "uint oldCasExpr = cgl_byte_address_atomic_compare_exchange_uint("
            "byteBuffers[which], offset, oldCas, value);"
        ) in cuda_code
        assert (
            "uint helperOld = helper(byteBuffers[which], offset, value);" in cuda_code
        )
        assert (
            "/* unsupported CUDA byte-address buffer call: "
            "InterlockedAdd on ByteAddressBuffer */ ((void)0);" in cuda_code
        )
        assert "InterlockedAdd(" not in cuda_code
        assert "InterlockedCompareExchange(" not in cuda_code
        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_byte_address_buffer_reference_atomics_keep_cuda_metadata(self, tmp_path):
        source_code = """
        shader ByteAddressBufferReferenceAtomicsCUDA {
            RWByteAddressBuffer output;
            RWByteAddressBuffer outputs[2];
            ByteAddressBuffer readonlyBytes;

            uint bumpRef(RWByteAddressBuffer& outputRef, uint offset, uint value) {
                uint old = outputRef.InterlockedAdd(offset, value);
                uint exchanged;
                outputRef.InterlockedExchange(offset, old, exchanged);
                return exchanged;
            }

            void rejectReadOnlyRef(
                ByteAddressBuffer& readonlyRef,
                uint offset,
                uint value
            ) {
                uint old;
                readonlyRef.InterlockedAdd(offset, value, old);
            }

            compute {
                void main(uint which, uint offset, uint value) {
                    uint first = bumpRef(output, offset, value);
                    uint second = bumpRef(outputs[which], offset, first);
                    rejectReadOnlyRef(readonlyBytes, offset, second);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert "unsigned char* output;" in cuda_code
        assert "unsigned char* outputs[2];" in cuda_code
        assert "const unsigned char* readonlyBytes;" in cuda_code
        assert (
            "__device__ uint bumpRef(unsigned char* const& outputRef, "
            "uint offset, uint value)"
        ) in cuda_code
        assert (
            "__device__ void rejectReadOnlyRef("
            "const unsigned char* const& readonlyRef, uint offset, uint value)"
        ) in cuda_code
        assert (
            "uint old = cgl_byte_address_atomic_add_uint(" "outputRef, offset, value);"
        ) in cuda_code
        assert (
            "exchanged = cgl_byte_address_atomic_exchange_uint("
            "outputRef, offset, old);"
        ) in cuda_code
        assert "uint first = bumpRef(output, offset, value);" in cuda_code
        assert "uint second = bumpRef(outputs[which], offset, first);" in cuda_code
        assert "rejectReadOnlyRef(readonlyBytes, offset, second);" in cuda_code
        assert (
            "/* unsupported CUDA byte-address buffer call: "
            "InterlockedAdd on const ByteAddressBuffer& */ ((void)0);" in cuda_code
        )
        assert "outputRef.InterlockedAdd(" not in cuda_code
        assert "outputRef.InterlockedExchange(" not in cuda_code
        assert "readonlyRef.InterlockedAdd(" not in cuda_code
        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_array_and_3d_texture_calls_emit_cuda_texture_functions(self):
        source_code = """
        shader Resources {
            sampler2darray layers;
            sampler3d volumeMap;

            void sampleResources(
                sampler2darray paramLayers,
                sampler3d paramVolume,
                vec3 uvLayer,
                vec3 uvw,
                vec2 ddx2,
                vec2 ddy2,
                vec3 ddx3,
                vec3 ddy3
            ) {
                vec4 layerColor = texture(paramLayers, uvLayer);
                vec4 layerMip = textureLod(paramLayers, uvLayer, 2.0f);
                vec4 layerGrad = textureGrad(paramLayers, uvLayer, ddx2, ddy2);
                vec4 volumeColor = texture(paramVolume, uvw);
                vec4 volumeMip = textureLod(paramVolume, uvw, 1.0f);
                vec4 volumeGrad = textureGrad(paramVolume, uvw, ddx3, ddy3);
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "cudaTextureObject_t layers;" in cuda_code
        assert "cudaTextureObject_t volumeMap;" in cuda_code
        assert (
            "float4 layerColor = tex2DLayered<float4>"
            "(paramLayers, uvLayer.x, uvLayer.y, uvLayer.z);" in cuda_code
        )
        assert (
            "float4 layerMip = tex2DLayeredLod<float4>"
            "(paramLayers, uvLayer.x, uvLayer.y, uvLayer.z, 2.0f);" in cuda_code
        )
        assert (
            "float4 layerGrad = tex2DLayeredGrad<float4>"
            "(paramLayers, uvLayer.x, uvLayer.y, uvLayer.z, ddx2, ddy2);" in cuda_code
        )
        assert (
            "float4 volumeColor = tex3D<float4>(paramVolume, uvw.x, uvw.y, uvw.z);"
            in cuda_code
        )
        assert (
            "float4 volumeMip = tex3DLod<float4>(paramVolume, uvw.x, uvw.y, uvw.z, 1.0f);"
            in cuda_code
        )
        assert (
            "float4 volumeGrad = tex3DGrad<float4>"
            "(paramVolume, uvw.x, uvw.y, uvw.z, "
            "make_float4(ddx3.x, ddx3.y, ddx3.z, 0.0f), "
            "make_float4(ddy3.x, ddy3.y, ddy3.z, 0.0f));" in cuda_code
        )
        assert " = texture(" not in cuda_code
        assert " = textureLod(" not in cuda_code
        assert " = textureGrad(" not in cuda_code

    def test_1d_and_cube_texture_calls_emit_cuda_texture_functions(self):
        source_code = """
        shader Resources {
            sampler1d ramp;
            samplercube envMap;

            void sampleResources(
                sampler1d paramRamp,
                samplercube paramEnv,
                float u,
                vec3 dir,
                float du,
                vec4 ddxCube,
                vec4 ddyCube
            ) {
                vec4 rampColor = texture(paramRamp, u);
                vec4 rampMip = textureLod(paramRamp, u, 2.0f);
                vec4 rampGrad = textureGrad(paramRamp, u, du, du);
                vec4 envColor = texture(paramEnv, dir);
                vec4 envMip = textureLod(paramEnv, dir, 1.0f);
                vec4 envGrad = textureGrad(paramEnv, dir, ddxCube, ddyCube);
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "cudaTextureObject_t ramp;" in cuda_code
        assert "cudaTextureObject_t envMap;" in cuda_code
        assert "float4 rampColor = tex1D<float4>(paramRamp, u);" in cuda_code
        assert "float4 rampMip = tex1DLod<float4>(paramRamp, u, 2.0f);" in cuda_code
        assert "float4 rampGrad = tex1DGrad<float4>(paramRamp, u, du, du);" in cuda_code
        assert (
            "float4 envColor = texCubemap<float4>(paramEnv, dir.x, dir.y, dir.z);"
            in cuda_code
        )
        assert (
            "float4 envMip = texCubemapLod<float4>(paramEnv, dir.x, dir.y, dir.z, 1.0f);"
            in cuda_code
        )
        assert (
            "float4 envGrad = texCubemapGrad<float4>"
            "(paramEnv, dir.x, dir.y, dir.z, ddxCube, ddyCube);" in cuda_code
        )
        assert " = texture(" not in cuda_code
        assert " = textureLod(" not in cuda_code
        assert " = textureGrad(" not in cuda_code

    def test_sampler_1d_array_sampling_and_queries_emit_cuda_helpers(self):
        source_code = """
        shader Resources {
            sampler1DArray lineArray;

            void sampleLineArray(
                sampler1DArray paramLineArray,
                vec2 uvLayer,
                float dudx,
                float dudy
            ) {
                vec4 color = texture(lineArray, uvLayer);
                vec4 paramColor = texture(paramLineArray, uvLayer);
                vec4 mip = textureLod(paramLineArray, uvLayer, 1.0f);
                vec4 grad = textureGrad(paramLineArray, uvLayer, dudx, dudy);
                ivec2 dims = textureSize(lineArray, 0);
                ivec2 paramDims = textureSize(paramLineArray, 0);
                int levels = textureQueryLevels(lineArray);
                int paramLevels = textureQueryLevels(paramLineArray);
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "cudaTextureObject_t lineArray;" in cuda_code
        assert (
            "__device__ void sampleLineArray("
            "cudaTextureObject_t paramLineArray, "
            "CglResourceQueryInfo paramLineArray_metadata, "
            "float2 uvLayer, float dudx, float dudy)" in cuda_code
        )
        assert "CglResourceQueryInfo lineArray_metadata = {};" in cuda_code
        assert (
            "float4 color = tex1DLayered<float4>(lineArray, uvLayer.x, uvLayer.y);"
            in cuda_code
        )
        assert (
            "float4 paramColor = tex1DLayered<float4>"
            "(paramLineArray, uvLayer.x, uvLayer.y);" in cuda_code
        )
        assert (
            "float4 mip = tex1DLayeredLod<float4>"
            "(paramLineArray, uvLayer.x, uvLayer.y, 1.0f);" in cuda_code
        )
        assert (
            "float4 grad = tex1DLayeredGrad<float4>"
            "(paramLineArray, uvLayer.x, uvLayer.y, dudx, dudy);" in cuda_code
        )
        assert (
            "int2 dims = cgl_textureSize_sampler1DArray(lineArray_metadata, 0);"
            in cuda_code
        )
        assert (
            "int2 paramDims = cgl_textureSize_sampler1DArray"
            "(paramLineArray_metadata, 0);" in cuda_code
        )
        assert (
            "int levels = cgl_textureQueryLevels_sampler1DArray"
            "(lineArray_metadata);" in cuda_code
        )
        assert (
            "int paramLevels = cgl_textureQueryLevels_sampler1DArray"
            "(paramLineArray_metadata);" in cuda_code
        )
        assert "sampler1DArray lineArray" not in cuda_code
        assert "sampler1DArray paramLineArray" not in cuda_code
        assert "tex2D<float4>(lineArray" not in cuda_code
        assert "tex2D<float4>(paramLineArray" not in cuda_code
        assert "textureSize(" not in cuda_code
        assert "textureQueryLevels(" not in cuda_code

    def test_cube_array_texture_calls_emit_cuda_texture_functions(self):
        source_code = """
        shader Resources {
            samplercubearray probes;

            void sampleResources(
                samplercubearray paramProbes,
                vec4 dirLayer,
                vec4 ddxCube,
                vec4 ddyCube
            ) {
                vec4 color = texture(paramProbes, dirLayer);
                vec4 mip = textureLod(paramProbes, dirLayer, 2.0f);
                vec4 grad = textureGrad(paramProbes, dirLayer, ddxCube, ddyCube);
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "cudaTextureObject_t probes;" in cuda_code
        assert (
            "float4 color = texCubemapLayered<float4>"
            "(paramProbes, dirLayer.x, dirLayer.y, dirLayer.z, dirLayer.w);"
            in cuda_code
        )
        assert (
            "float4 mip = texCubemapLayeredLod<float4>"
            "(paramProbes, dirLayer.x, dirLayer.y, dirLayer.z, dirLayer.w, 2.0f);"
            in cuda_code
        )
        assert (
            "float4 grad = texCubemapLayeredGrad<float4>"
            "(paramProbes, dirLayer.x, dirLayer.y, dirLayer.z, dirLayer.w, "
            "ddxCube, ddyCube);" in cuda_code
        )
        assert " = texture(" not in cuda_code
        assert " = textureLod(" not in cuda_code
        assert " = textureGrad(" not in cuda_code

    def test_shadow_sampler_calls_emit_cuda_diagnostics(self):
        source_code = """
        shader Resources {
            sampler2dshadow shadowMap;
            sampler2darrayshadow cascades;
            samplercubeshadow cubeShadow;
            samplercubearrayshadow cubeArrayShadow;
            sampler cmpSampler;

            void sampleResources(
                sampler2dshadow paramShadow,
                vec3 uvw,
                vec4 uvwLayer,
                vec3 dirDepth,
                vec4 dirLayerDepth,
                vec2 uv,
                float depth,
                vec2 ddx,
                vec2 ddy,
                ivec2 offset
            ) {
                float paramValue = textureCompare(paramShadow, uv, depth);
                float shadow = texture(shadowMap, uvw);
                float cascade = texture(cascades, uvwLayer);
                float cube = texture(cubeShadow, dirDepth);
                float cubeArray = texture(cubeArrayShadow, dirLayerDepth);
                float compared = textureCompare(shadowMap, cmpSampler, uv, depth);
                float comparedLod = textureCompareLod(shadowMap, uv, depth, 2.0);
                float comparedGrad = textureCompareGrad(shadowMap, uv, depth, ddx, ddy);
                float comparedOffset = textureCompareOffset(shadowMap, uv, depth, offset);
                float comparedLodOffset = textureCompareLodOffset(
                    shadowMap,
                    uv,
                    depth,
                    2.0,
                    offset
                );
                float comparedGradOffset = textureCompareGradOffset(
                    shadowMap,
                    uv,
                    depth,
                    ddx,
                    ddy,
                    offset
                );
                vec4 gathered = textureGatherCompare(shadowMap, cmpSampler, uv, depth);
                vec4 gatheredOffset = textureGatherCompareOffset(
                    shadowMap,
                    uv,
                    depth,
                    offset
                );
                float projected = textureCompareProj(shadowMap, uvw, depth);
                float projectedOffset = textureCompareProjOffset(
                    shadowMap,
                    uvw,
                    depth,
                    offset
                );
                float projectedLod = textureCompareProjLod(
                    shadowMap,
                    uvw,
                    depth,
                    2.0
                );
                float projectedLodOffset = textureCompareProjLodOffset(
                    shadowMap,
                    uvw,
                    depth,
                    2.0,
                    offset
                );
                float projectedGrad = textureCompareProjGrad(
                    shadowMap,
                    uvw,
                    depth,
                    ddx,
                    ddy
                );
                float projectedGradOffset = textureCompareProjGradOffset(
                    shadowMap,
                    uvw,
                    depth,
                    ddx,
                    ddy,
                    offset
                );
                float projectedSum = textureCompareProj(shadowMap, uvw, depth) +
                    textureCompareProjGradOffset(
                        shadowMap,
                        uvw,
                        depth,
                        ddx,
                        ddy,
                        offset
                    );
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code, _ = cuda_partial_output(codegen.generate, ast)

        assert (
            "float paramValue = /* unsupported CUDA shadow resource call: "
            "textureCompare on sampler2DShadow */ 0.0f;" in cuda_code
        )
        assert (
            "float shadow = /* unsupported CUDA shadow resource call: "
            "texture on sampler2DShadow */ 0.0f;" in cuda_code
        )
        assert (
            "float cascade = /* unsupported CUDA shadow resource call: "
            "texture on sampler2DArrayShadow */ 0.0f;" in cuda_code
        )
        assert (
            "float cube = /* unsupported CUDA shadow resource call: "
            "texture on samplerCubeShadow */ 0.0f;" in cuda_code
        )
        assert (
            "float cubeArray = /* unsupported CUDA shadow resource call: "
            "texture on samplerCubeArrayShadow */ 0.0f;" in cuda_code
        )
        assert (
            "float compared = /* unsupported CUDA shadow resource call: "
            "textureCompare on sampler2DShadow */ 0.0f;" in cuda_code
        )
        assert (
            "float comparedLod = /* unsupported CUDA shadow resource call: "
            "textureCompareLod on sampler2DShadow */ 0.0f;" in cuda_code
        )
        assert (
            "float comparedGrad = /* unsupported CUDA shadow resource call: "
            "textureCompareGrad on sampler2DShadow */ 0.0f;" in cuda_code
        )
        assert (
            "float comparedOffset = /* unsupported CUDA shadow resource call: "
            "textureCompareOffset on sampler2DShadow */ 0.0f;" in cuda_code
        )
        assert (
            "float comparedLodOffset = /* unsupported CUDA shadow resource call: "
            "textureCompareLodOffset on sampler2DShadow */ 0.0f;" in cuda_code
        )
        assert (
            "float comparedGradOffset = /* unsupported CUDA shadow resource call: "
            "textureCompareGradOffset on sampler2DShadow */ 0.0f;" in cuda_code
        )
        assert (
            "float4 gathered = /* unsupported CUDA shadow resource call: "
            "textureGatherCompare on sampler2DShadow */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float4 gatheredOffset = /* unsupported CUDA shadow resource call: "
            "textureGatherCompareOffset on sampler2DShadow */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float projected = /* unsupported CUDA shadow resource call: "
            "textureCompareProj on sampler2DShadow */ 0.0f;" in cuda_code
        )
        assert (
            "float projectedOffset = /* unsupported CUDA shadow resource call: "
            "textureCompareProjOffset on sampler2DShadow */ 0.0f;" in cuda_code
        )
        assert (
            "float projectedLod = /* unsupported CUDA shadow resource call: "
            "textureCompareProjLod on sampler2DShadow */ 0.0f;" in cuda_code
        )
        assert (
            "float projectedLodOffset = /* unsupported CUDA shadow resource call: "
            "textureCompareProjLodOffset on sampler2DShadow */ 0.0f;" in cuda_code
        )
        assert (
            "float projectedGrad = /* unsupported CUDA shadow resource call: "
            "textureCompareProjGrad on sampler2DShadow */ 0.0f;" in cuda_code
        )
        assert (
            "float projectedGradOffset = /* unsupported CUDA shadow resource call: "
            "textureCompareProjGradOffset on sampler2DShadow */ 0.0f;" in cuda_code
        )
        assert (
            "float projectedSum = "
            "(/* unsupported CUDA shadow resource call: "
            "textureCompareProj on sampler2DShadow */ 0.0f + "
            "/* unsupported CUDA shadow resource call: textureCompareProjGradOffset "
            "on sampler2DShadow */ 0.0f);" in cuda_code
        )
        assert "textureCompare(" not in cuda_code
        assert "textureCompareLod(" not in cuda_code
        assert "textureCompareGrad(" not in cuda_code
        assert "textureCompareOffset(" not in cuda_code
        assert "textureCompareLodOffset(" not in cuda_code
        assert "textureCompareGradOffset(" not in cuda_code
        assert "textureCompareProj(" not in cuda_code
        assert "textureCompareProjOffset(" not in cuda_code
        assert "textureCompareProjLod(" not in cuda_code
        assert "textureCompareProjLodOffset(" not in cuda_code
        assert "textureCompareProjGrad(" not in cuda_code
        assert "textureCompareProjGradOffset(" not in cuda_code
        assert "textureGatherCompare(" not in cuda_code
        assert "textureGatherCompareOffset(" not in cuda_code
        assert "texture(shadowMap" not in cuda_code
        assert "texture(cascades" not in cuda_code
        assert "texture(cubeShadow" not in cuda_code
        assert "texture(cubeArrayShadow" not in cuda_code
        assert " = tex2D<float4>(shadowMap" not in cuda_code
        assert " = tex2D<float4>(cascades" not in cuda_code
        assert " = tex2D<float4>(cubeShadow" not in cuda_code
        assert " = tex2D<float4>(cubeArrayShadow" not in cuda_code

    def test_texture_gather_calls_emit_cuda_helpers_and_diagnostics(self):
        source_code = """
        shader Resources {
            sampler2d colorMap;
            sampler2darray layers;
            sampler3d volumeTex;
            sampler querySampler;

            void gatherResources(
                sampler2d paramTex,
                vec2 uv,
                vec3 uvLayer,
                vec3 uvw,
                vec2 ddx,
                vec2 ddy,
                ivec2 offset,
                ivec2 offsets[4]
            ) {
                vec4 gathered = textureGather(colorMap, uv);
                vec4 gatheredComponent = textureGather(colorMap, querySampler, uv, 1);
                vec4 gatheredParam = textureGather(paramTex, uv, 2);
                vec4 gatheredLayer = textureGather(layers, querySampler, uvLayer, 0);
                vec4 gatheredOffset = textureGatherOffset(
                    colorMap,
                    querySampler,
                    uv,
                    offset,
                    1
                );
                vec4 gatheredOffsets = textureGatherOffsets(
                    colorMap,
                    querySampler,
                    uv,
                    offsets,
                    2
                );
                vec4 gatheredVolume = textureGather(volumeTex, uvLayer);
                vec4 offsetSample = textureOffset(colorMap, uv, offset);
                vec4 lodOffsetSample = textureLodOffset(colorMap, uv, 1.0f, offset);
                vec4 gradOffsetSample = textureGradOffset(
                    colorMap,
                    uv,
                    ddx,
                    ddy,
                    offset
                );
                vec4 projected = textureProj(colorMap, uvw);
                vec4 projectedOffset = textureProjOffset(colorMap, uvw, offset);
                vec4 projectedLod = textureProjLod(colorMap, uvw, 1.0f);
                vec4 projectedLodOffset = textureProjLodOffset(
                    colorMap,
                    uvw,
                    1.0f,
                    offset
                );
                vec4 projectedGrad = textureProjGrad(colorMap, uvw, ddx, ddy);
                vec4 projectedGradOffset = textureProjGradOffset(
                    colorMap,
                    uvw,
                    ddx,
                    ddy,
                    offset
                );
                vec4 fetchedOffset = texelFetchOffset(colorMap, offset, 0, offset);
                vec4 projectedSum = textureProj(colorMap, uvw) +
                    textureProjLod(colorMap, uvw, 1.0f);
                vec4 offsetSum = textureLodOffset(colorMap, uv, 1.0f, offset) +
                    textureGradOffset(colorMap, uv, ddx, ddy, offset);
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code, _ = cuda_partial_output(codegen.generate, ast)

        assert (
            "float4 gathered = tex2Dgather<float4>(colorMap, uv.x, uv.y);" in cuda_code
        )
        assert (
            "float4 gatheredComponent = "
            "tex2Dgather<float4>(colorMap, uv.x, uv.y, 1);" in cuda_code
        )
        assert (
            "float4 gatheredParam = "
            "tex2Dgather<float4>(paramTex, uv.x, uv.y, 2);" in cuda_code
        )
        assert (
            "float4 gatheredLayer = /* unsupported CUDA sampled resource call: "
            "textureGather on sampler2DArray */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float4 gatheredOffset = tex2Dgather<float4>"
            "(colorMap, (uv.x + offset.x), (uv.y + offset.y), 1);" in cuda_code
        )
        assert (
            "float4 gatheredOffsets = /* unsupported CUDA sampled resource call: "
            "textureGatherOffsets on sampler2D */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float4 gatheredVolume = /* unsupported CUDA sampled resource call: "
            "textureGather on sampler3D */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float4 offsetSample = tex2D<float4>"
            "(colorMap, (uv.x + offset.x), (uv.y + offset.y));" in cuda_code
        )
        assert (
            "float4 lodOffsetSample = tex2DLod<float4>"
            "(colorMap, (uv.x + offset.x), (uv.y + offset.y), 1.0f);" in cuda_code
        )
        assert (
            "float4 gradOffsetSample = tex2DGrad<float4>"
            "(colorMap, (uv.x + offset.x), (uv.y + offset.y), ddx, ddy);" in cuda_code
        )
        assert (
            "float4 projected = tex2D<float4>"
            "(colorMap, (uvw.x / uvw.z), (uvw.y / uvw.z));" in cuda_code
        )
        assert (
            "float4 projectedOffset = tex2D<float4>"
            "(colorMap, ((uvw.x / uvw.z) + offset.x), "
            "((uvw.y / uvw.z) + offset.y));" in cuda_code
        )
        assert (
            "float4 projectedLod = tex2DLod<float4>"
            "(colorMap, (uvw.x / uvw.z), (uvw.y / uvw.z), 1.0f);" in cuda_code
        )
        assert (
            "float4 projectedLodOffset = tex2DLod<float4>"
            "(colorMap, ((uvw.x / uvw.z) + offset.x), "
            "((uvw.y / uvw.z) + offset.y), 1.0f);" in cuda_code
        )
        assert (
            "float4 projectedGrad = tex2DGrad<float4>"
            "(colorMap, (uvw.x / uvw.z), (uvw.y / uvw.z), ddx, ddy);" in cuda_code
        )
        assert (
            "float4 projectedGradOffset = tex2DGrad<float4>"
            "(colorMap, ((uvw.x / uvw.z) + offset.x), "
            "((uvw.y / uvw.z) + offset.y), ddx, ddy);" in cuda_code
        )
        assert (
            "float4 fetchedOffset = tex2D<float4>"
            "(colorMap, (offset.x + offset.x), (offset.y + offset.y));" in cuda_code
        )
        assert "__device__ inline float4 cgl_float4_add" in cuda_code
        assert "float4 projectedSum = cgl_float4_add(" in cuda_code
        assert "float4 offsetSum = cgl_float4_add(" in cuda_code
        assert (
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f) + "
            "/* unsupported CUDA sampled resource call" not in cuda_code
        )
        assert "textureGather(" not in cuda_code
        assert "textureGatherOffset(" not in cuda_code
        assert "textureGatherOffsets(" not in cuda_code
        assert "textureOffset(" not in cuda_code
        assert "textureLodOffset(" not in cuda_code
        assert "textureGradOffset(" not in cuda_code
        assert "textureProj(" not in cuda_code
        assert "textureProjOffset(" not in cuda_code
        assert "textureProjLod(" not in cuda_code
        assert "textureProjLodOffset(" not in cuda_code
        assert "textureProjGrad(" not in cuda_code
        assert "textureProjGradOffset(" not in cuda_code
        assert "texelFetchOffset(" not in cuda_code

    def test_texture_gather_coordinate_shapes_emit_cuda_helpers_or_diagnostics(self):
        source_code = """
        shader GatherCoordinateShapes {
            sampler2d colorMap;
            Texture2D<float4> typedColor;
            sampler querySampler;

            void gatherShapes(float u, vec2 uv, vec3 uvw, int selector) {
                vec4 valid = textureGather(colorMap, uv);
                vec4 validSampler = textureGather(colorMap, querySampler, uv, 1);
                vec4 validTyped = textureGather(typedColor, uv, 2);
                vec4 validDynamic = textureGather(colorMap, uv, selector);
                vec4 badScalar = textureGather(colorMap, u);
                vec4 badSamplerScalar = textureGather(colorMap, querySampler, u, 1);
                vec4 badVec3 = textureGather(colorMap, uvw, 2);
                vec4 badTypedVec3 = textureGather(typedColor, uvw, 3);
                vec4 badHighComponent = textureGather(colorMap, uv, 4);
                vec4 badLowComponent = textureGather(colorMap, uv, -1);
                vec4 badFloatComponent = textureGather(colorMap, uv, 1.5);
                vec4 badStringComponent = textureGather(colorMap, uv, "1");
                vec4 badSamplerHighComponent = textureGather(
                    colorMap,
                    querySampler,
                    uv,
                    7
                );
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert "float4 valid = tex2Dgather<float4>(colorMap, uv.x, uv.y);" in cuda_code
        assert (
            "float4 validSampler = "
            "tex2Dgather<float4>(colorMap, uv.x, uv.y, 1);" in cuda_code
        )
        assert (
            "float4 validTyped = "
            "tex2Dgather<float4>(typedColor, uv.x, uv.y, 2);" in cuda_code
        )
        assert (
            "float4 validDynamic = "
            "tex2Dgather<float4>(colorMap, uv.x, uv.y, selector);" in cuda_code
        )
        for name in (
            "badScalar",
            "badSamplerScalar",
            "badVec3",
            "badTypedVec3",
        ):
            assert (
                f"float4 {name} = /* unsupported CUDA sampled resource call: "
                "textureGather coordinate rank on sampler2D */ "
                "make_float4(0.0f, 0.0f, 0.0f, 0.0f);"
            ) in cuda_code
        for name in (
            "badHighComponent",
            "badLowComponent",
            "badFloatComponent",
            "badStringComponent",
            "badSamplerHighComponent",
        ):
            assert (
                f"float4 {name} = /* unsupported CUDA sampled resource call: "
                "textureGather component literal must be 0, 1, 2, or 3 "
                "on sampler2D */ make_float4(0.0f, 0.0f, 0.0f, 0.0f);"
            ) in cuda_code
        assert "tex2Dgather<float4>(colorMap, u.x, u.y)" not in cuda_code
        assert "tex2Dgather<float4>(colorMap, uvw.x, uvw.y, 2)" not in cuda_code
        assert "tex2Dgather<float4>(typedColor, uvw.x, uvw.y, 3)" not in cuda_code
        assert "tex2Dgather<float4>(colorMap, uv.x, uv.y, 4)" not in cuda_code
        assert "tex2Dgather<float4>(colorMap, uv.x, uv.y, -1)" not in cuda_code
        assert "tex2Dgather<float4>(colorMap, uv.x, uv.y, 1.5)" not in cuda_code
        assert "tex2Dgather<float4>(colorMap, uv.x, uv.y, 7)" not in cuda_code
        assert "textureGather(" not in cuda_code

    def test_texture_offset_argument_shapes_emit_cuda_helpers_or_diagnostics(self):
        source_code = """
        shader OffsetCoordinateShapes {
            sampler1d lineTex;
            sampler2d colorMap;
            samplercube cubeMap;
            sampler2dshadow shadowMap;
            image2D colorImage;
            sampler2darray layerMap;
            sampler3d volumeMap;
            Texture2D<float4> typedColor;

            void offsetShapes(
                float u,
                vec2 uv,
                vec3 uvw,
                int scalarOffset,
                ivec2 offset2,
                ivec3 offset3,
                ivec4 cubePixel
            ) {
                vec4 badLineVec = textureOffset(lineTex, u, offset2);
                vec4 badColorScalar = textureOffset(colorMap, uv, scalarOffset);
                vec4 badLayerVec3 = textureLodOffset(
                    layerMap,
                    uvw,
                    1.0,
                    offset3
                );
                vec4 badVolumeVec2 = textureGradOffset(
                    volumeMap,
                    uvw,
                    uvw,
                    uvw,
                    offset2
                );
                vec4 badProjectedScalar = textureProjOffset(
                    colorMap,
                    uvw,
                    scalarOffset
                );
                vec4 badFetchScalar = texelFetchOffset(
                    typedColor,
                    offset2,
                    0,
                    scalarOffset
                );
                vec4 imageOffset = texelFetchOffset(colorImage, offset2, 0, offset2);
                vec4 cubeOffset = texelFetchOffset(cubeMap, cubePixel, 0, offset2);
                float shadowOffset = texelFetchOffset(shadowMap, offset2, 0, offset2);
                vec4 validButUnsupported = textureOffset(colorMap, uv, offset2);
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        for name, func_name, texture_type in (
            ("badLineVec", "textureOffset", "sampler1D"),
            ("badColorScalar", "textureOffset", "sampler2D"),
            ("badLayerVec3", "textureLodOffset", "sampler2DArray"),
            ("badVolumeVec2", "textureGradOffset", "sampler3D"),
            ("badProjectedScalar", "textureProjOffset", "sampler2D"),
            ("badFetchScalar", "texelFetchOffset", "sampler2D"),
        ):
            assert (
                f"float4 {name} = /* unsupported CUDA sampled resource call: "
                f"{func_name} offset rank on {texture_type} */ "
                "make_float4(0.0f, 0.0f, 0.0f, 0.0f);"
            ) in cuda_code
        assert (
            "float4 validButUnsupported = tex2D<float4>"
            "(colorMap, (uv.x + offset2.x), (uv.y + offset2.y));" in cuda_code
        )
        assert (
            "float4 imageOffset = /* unsupported CUDA sampled resource call: "
            "texelFetchOffset on image2D */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float4 cubeOffset = /* unsupported CUDA sampled resource call: "
            "texelFetchOffset on samplerCube */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float shadowOffset = /* unsupported CUDA shadow resource call: "
            "texelFetchOffset on sampler2DShadow */ 0.0f;" in cuda_code
        )
        assert "textureOffset(" not in cuda_code
        assert "textureLodOffset(" not in cuda_code
        assert "textureGradOffset(" not in cuda_code
        assert "textureProjOffset(" not in cuda_code
        assert "texelFetchOffset(" not in cuda_code

    def test_texture_projected_shapes_emit_cuda_helpers_or_diagnostics(self):
        source_code = """
        shader ProjectedTextureShapes {
            sampler1d lineTex;
            sampler2d colorMap;
            sampler2darray layers;
            sampler3d volumeMap;
            samplercube cubeMap;
            samplercubearray cubeLayers;

            void projectedShapes(
                vec2 uq,
                vec3 uvq,
                vec4 uvLayerQ,
                vec4 xyzq,
                vec4 dirQ,
                vec4 cubeLayerQ,
                vec3 ddx3,
                vec3 ddy3,
                ivec2 offset2,
                ivec3 offset3
            ) {
                vec4 line = textureProj(lineTex, uq);
                vec4 color = textureProj(colorMap, uvq);
                vec4 layer = textureProj(layers, uvLayerQ);
                vec4 volume = textureProj(volumeMap, xyzq);
                vec4 cube = textureProj(cubeMap, dirQ);
                vec4 colorOffset = textureProjOffset(colorMap, uvq, offset2);
                vec4 volumeGradOffset = textureProjGradOffset(
                    volumeMap,
                    xyzq,
                    ddx3,
                    ddy3,
                    offset3
                );
                vec4 cubeOffset = textureProjOffset(cubeMap, dirQ, offset2);
                vec4 cubeArray = textureProj(cubeLayers, cubeLayerQ);
                vec4 badColor = textureProj(colorMap, uq);
                vec4 colorBias = textureProj(colorMap, uvq, 0.5);
            }

            compute {
                void main() {}
            }
        }
        """

        cuda_code, _ = cuda_partial_output(
            CudaCodeGen().generate, Parser(Lexer(source_code).tokens).parse()
        )

        assert "float4 line = tex1D<float4>(lineTex, (uq.x / uq.y));" in cuda_code
        assert (
            "float4 color = tex2D<float4>(colorMap, (uvq.x / uvq.z), (uvq.y / uvq.z));"
            in cuda_code
        )
        assert (
            "float4 layer = tex2DLayered<float4>"
            "(layers, (uvLayerQ.x / uvLayerQ.w), "
            "(uvLayerQ.y / uvLayerQ.w), uvLayerQ.z);" in cuda_code
        )
        assert (
            "float4 volume = tex3D<float4>"
            "(volumeMap, (xyzq.x / xyzq.w), "
            "(xyzq.y / xyzq.w), (xyzq.z / xyzq.w));" in cuda_code
        )
        assert (
            "float4 cube = texCubemap<float4>"
            "(cubeMap, (dirQ.x / dirQ.w), "
            "(dirQ.y / dirQ.w), (dirQ.z / dirQ.w));" in cuda_code
        )
        assert (
            "float4 colorOffset = tex2D<float4>"
            "(colorMap, ((uvq.x / uvq.z) + offset2.x), "
            "((uvq.y / uvq.z) + offset2.y));" in cuda_code
        )
        assert (
            "float4 volumeGradOffset = tex3DGrad<float4>"
            "(volumeMap, ((xyzq.x / xyzq.w) + offset3.x), "
            "((xyzq.y / xyzq.w) + offset3.y), "
            "((xyzq.z / xyzq.w) + offset3.z), "
            "make_float4(ddx3.x, ddx3.y, ddx3.z, 0.0f), "
            "make_float4(ddy3.x, ddy3.y, ddy3.z, 0.0f));" in cuda_code
        )
        assert (
            "float4 cubeOffset = /* unsupported CUDA sampled resource call: "
            "textureProjOffset on samplerCube */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float4 cubeArray = /* unsupported CUDA sampled resource call: "
            "textureProj on samplerCubeArray */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float4 badColor = /* unsupported CUDA sampled resource call: "
            "textureProj coordinate rank on sampler2D */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float4 colorBias = /* unsupported CUDA sampled resource call: "
            "textureProj bias on sampler2D */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert "textureProj(" not in cuda_code
        assert "textureProjOffset(" not in cuda_code
        assert "textureProjGradOffset(" not in cuda_code

    def test_typed_hlsl_advanced_sampled_calls_emit_cuda_helpers_and_diagnostics(
        self, tmp_path
    ):
        """Test CUDA lowers typed HLSL advanced Texture calls where representable."""
        source_code = """
        shader TypedUnsupportedCUDA {
            Texture2D<float4> colorMap;
            Texture2DArray<float4> layers;
            Texture3D<float4> volumeMap;
            TextureCube<float4> cubeMap;
            TextureCubeArray<float4> cubeLayers;
            Texture2DMS<float4> msTex;

            void unsupported(
                Texture2D<float4> paramTex,
                Texture2DArray<float4> paramLayers,
                TextureCube<float4> paramCube,
                vec2 uv,
                vec3 uvw,
                vec3 uvLayer,
                vec3 dir,
                vec4 dirLayer,
                vec2 ddx,
                vec2 ddy,
                ivec2 pixel,
                ivec2 offset,
                ivec2 offsets[4]
            ) {
                vec4 gathered = textureGather(paramTex, uv, 1);
                vec4 gatheredLayer = textureGather(paramLayers, uvLayer, 0);
                vec4 gatheredVolume = textureGather(volumeMap, uvw);
                vec4 gatheredCube = textureGather(paramCube, dir);
                vec4 gatheredCubeArray = textureGather(cubeLayers, dirLayer);
                vec4 gatheredOffset = textureGatherOffset(colorMap, uv, offset, 1);
                vec4 gatheredOffsets = textureGatherOffsets(
                    colorMap,
                    uv,
                    offsets,
                    2
                );
                vec4 offsetSample = textureOffset(paramTex, uv, offset);
                vec4 layerOffset = textureOffset(paramLayers, uvLayer, offset);
                vec4 lodOffsetSample = textureLodOffset(paramTex, uv, 1.0f, offset);
                vec4 gradOffsetSample = textureGradOffset(
                    paramTex,
                    uv,
                    ddx,
                    ddy,
                    offset
                );
                vec4 projected = textureProj(paramTex, uvw);
                vec4 projectedOffset = textureProjOffset(paramTex, uvw, offset);
                vec4 projectedLod = textureProjLod(paramTex, uvw, 1.0f);
                vec4 projectedLodOffset = textureProjLodOffset(
                    paramTex,
                    uvw,
                    1.0f,
                    offset
                );
                vec4 projectedGrad = textureProjGrad(paramTex, uvw, ddx, ddy);
                vec4 projectedGradOffset = textureProjGradOffset(
                    paramTex,
                    uvw,
                    ddx,
                    ddy,
                    offset
                );
                vec4 fetchedOffset = texelFetchOffset(paramTex, pixel, 0, offset);
                vec4 msOffset = textureOffset(msTex, uv, offset);
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert "cudaTextureObject_t colorMap;" in cuda_code
        assert "cudaTextureObject_t layers;" in cuda_code
        assert "cudaTextureObject_t volumeMap;" in cuda_code
        assert "cudaTextureObject_t cubeMap;" in cuda_code
        assert "cudaTextureObject_t cubeLayers;" in cuda_code
        assert "cudaTextureObject_t msTex;" in cuda_code
        assert (
            "__device__ void unsupported(cudaTextureObject_t paramTex, "
            "cudaTextureObject_t paramLayers, cudaTextureObject_t paramCube"
        ) in cuda_code
        assert (
            "float4 gathered = tex2Dgather<float4>(paramTex, uv.x, uv.y, 1);"
            in cuda_code
        )
        assert (
            "float4 gatheredLayer = /* unsupported CUDA sampled resource call: "
            "textureGather on sampler2DArray */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float4 gatheredVolume = /* unsupported CUDA sampled resource call: "
            "textureGather on sampler3D */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float4 gatheredCube = /* unsupported CUDA sampled resource call: "
            "textureGather on samplerCube */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float4 gatheredCubeArray = /* unsupported CUDA sampled resource call: "
            "textureGather on samplerCubeArray */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float4 gatheredOffset = tex2Dgather<float4>"
            "(colorMap, (uv.x + offset.x), (uv.y + offset.y), 1);" in cuda_code
        )
        assert (
            "float4 gatheredOffsets = /* unsupported CUDA sampled resource call: "
            "textureGatherOffsets on sampler2D */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float4 offsetSample = tex2D<float4>"
            "(paramTex, (uv.x + offset.x), (uv.y + offset.y));" in cuda_code
        )
        assert (
            "float4 layerOffset = tex2DLayered<float4>"
            "(paramLayers, (uvLayer.x + offset.x), "
            "(uvLayer.y + offset.y), uvLayer.z);" in cuda_code
        )
        assert (
            "float4 lodOffsetSample = tex2DLod<float4>"
            "(paramTex, (uv.x + offset.x), (uv.y + offset.y), 1.0f);" in cuda_code
        )
        assert (
            "float4 gradOffsetSample = tex2DGrad<float4>"
            "(paramTex, (uv.x + offset.x), (uv.y + offset.y), ddx, ddy);" in cuda_code
        )
        assert (
            "float4 projected = tex2D<float4>"
            "(paramTex, (uvw.x / uvw.z), (uvw.y / uvw.z));" in cuda_code
        )
        assert (
            "float4 projectedOffset = tex2D<float4>"
            "(paramTex, ((uvw.x / uvw.z) + offset.x), "
            "((uvw.y / uvw.z) + offset.y));" in cuda_code
        )
        assert (
            "float4 projectedLod = tex2DLod<float4>"
            "(paramTex, (uvw.x / uvw.z), (uvw.y / uvw.z), 1.0f);" in cuda_code
        )
        assert (
            "float4 projectedLodOffset = tex2DLod<float4>"
            "(paramTex, ((uvw.x / uvw.z) + offset.x), "
            "((uvw.y / uvw.z) + offset.y), 1.0f);" in cuda_code
        )
        assert (
            "float4 projectedGrad = tex2DGrad<float4>"
            "(paramTex, (uvw.x / uvw.z), (uvw.y / uvw.z), ddx, ddy);" in cuda_code
        )
        assert (
            "float4 projectedGradOffset = tex2DGrad<float4>"
            "(paramTex, ((uvw.x / uvw.z) + offset.x), "
            "((uvw.y / uvw.z) + offset.y), ddx, ddy);" in cuda_code
        )
        assert (
            "float4 fetchedOffset = tex2D<float4>"
            "(paramTex, (pixel.x + offset.x), (pixel.y + offset.y));" in cuda_code
        )
        assert (
            "float4 msOffset = /* unsupported CUDA multisample resource call: "
            "textureOffset on sampler2DMS */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert "Texture2D<" not in cuda_code
        assert "Texture2DArray<" not in cuda_code
        assert "Texture3D<" not in cuda_code
        assert "TextureCube<" not in cuda_code
        assert "textureGather(" not in cuda_code
        assert "textureGatherOffset(" not in cuda_code
        assert "textureGatherOffsets(" not in cuda_code
        assert "textureOffset(" not in cuda_code
        assert "textureLodOffset(" not in cuda_code
        assert "textureGradOffset(" not in cuda_code
        assert "textureProj(" not in cuda_code
        assert "textureProjOffset(" not in cuda_code
        assert "textureProjLod(" not in cuda_code
        assert "textureProjLodOffset(" not in cuda_code
        assert "textureProjGrad(" not in cuda_code
        assert "textureProjGradOffset(" not in cuda_code
        assert "texelFetchOffset(" not in cuda_code

        compile_smoke_source = """
        shader TypedUnsupportedSmoke {
            Texture2D<float4> tex;

            compute {
                void main() {
                    vec2 uv = vec2(0.5f, 0.25f);
                    ivec2 offset = ivec2(1, 0);
                    vec4 color = textureOffset(tex, uv, offset);
                }
            }
        }
        """
        smoke_ast = Parser(Lexer(compile_smoke_source).tokens).parse()
        compile_cuda_if_nvcc_available(CudaCodeGen().generate(smoke_ast), tmp_path)

    def test_resource_type_keywords_emit_cuda_resource_types(self):
        source_code = """
        shader Resources {
            sampler linearState;
            sampler1d ramp;
            sampler2d colorMap;
            sampler3d volumeMap;
            samplercube environmentMap;
            sampler2darray layers;
            sampler2dshadow shadowMap;
            sampler2darrayshadow cascades;
            samplercubeshadow cubeShadow;
            samplercubearray probes;
            samplercubearrayshadow shadowProbes;
            sampler2dms msTex;
            sampler2dmsarray msArray;
            iimage2d signedImage;
            iimage3d signedVolume;
            iimage2darray signedLayers;
            iimage2dms signedMs;
            iimage2dmsarray signedMsLayers;
            uimage2d unsignedImage;
            uimage3d unsignedVolume;
            uimage2darray unsignedLayers;
            uimage2dms unsignedMs;
            uimage2dmsarray unsignedMsLayers;
            image2D outputImage;
            image3D volumeImage;
            imageCube cubeImage;
            image2DArray layerImage;
            image2DMS outputMs;
            image2DMSArray layerMs;

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)
        declarations = {
            line.strip()
            for line in cuda_code.splitlines()
            if line.strip().endswith(";")
        }

        assert "__device__ cudaTextureObject_t linearState;" in declarations
        assert "__device__ cudaTextureObject_t ramp;" in declarations
        assert "__device__ cudaTextureObject_t colorMap;" in declarations
        assert "__device__ cudaTextureObject_t volumeMap;" in declarations
        assert "__device__ cudaTextureObject_t environmentMap;" in declarations
        assert "__device__ cudaTextureObject_t layers;" in declarations
        assert "__device__ cudaTextureObject_t shadowMap;" in declarations
        assert "__device__ cudaTextureObject_t cascades;" in declarations
        assert "__device__ cudaTextureObject_t cubeShadow;" in declarations
        assert "__device__ cudaTextureObject_t probes;" in declarations
        assert "__device__ cudaTextureObject_t shadowProbes;" in declarations
        assert "__device__ cudaTextureObject_t msTex;" in declarations
        assert "__device__ cudaTextureObject_t msArray;" in declarations
        assert "__device__ cudaSurfaceObject_t signedImage;" in declarations
        assert "__device__ cudaSurfaceObject_t signedVolume;" in declarations
        assert "__device__ cudaSurfaceObject_t signedLayers;" in declarations
        assert "__device__ cudaSurfaceObject_t signedMs;" in declarations
        assert "__device__ cudaSurfaceObject_t signedMsLayers;" in declarations
        assert "__device__ cudaSurfaceObject_t unsignedImage;" in declarations
        assert "__device__ cudaSurfaceObject_t unsignedVolume;" in declarations
        assert "__device__ cudaSurfaceObject_t unsignedLayers;" in declarations
        assert "__device__ cudaSurfaceObject_t unsignedMs;" in declarations
        assert "__device__ cudaSurfaceObject_t unsignedMsLayers;" in declarations
        assert "__device__ cudaSurfaceObject_t outputImage;" in declarations
        assert "__device__ cudaSurfaceObject_t volumeImage;" in declarations
        assert "__device__ cudaSurfaceObject_t cubeImage;" in declarations
        assert "__device__ cudaSurfaceObject_t layerImage;" in declarations
        assert "__device__ cudaSurfaceObject_t outputMs;" in declarations
        assert "__device__ cudaSurfaceObject_t layerMs;" in declarations

        raw_resource_types = [
            "sampler",
            "sampler1D",
            "sampler2D",
            "sampler3D",
            "samplerCube",
            "sampler2DArray",
            "sampler2DShadow",
            "sampler2DArrayShadow",
            "samplerCubeShadow",
            "samplerCubeArray",
            "samplerCubeArrayShadow",
            "sampler2DMS",
            "sampler2DMSArray",
            "iimage2D",
            "iimage3D",
            "iimage2DArray",
            "iimage2DMS",
            "iimage2DMSArray",
            "uimage2D",
            "uimage3D",
            "uimage2DArray",
            "uimage2DMS",
            "uimage2DMSArray",
            "image2D",
            "image3D",
            "imageCube",
            "image2DArray",
            "image2DMS",
            "image2DMSArray",
        ]
        for raw_type in raw_resource_types:
            assert not any(
                declaration.startswith(f"{raw_type} ") for declaration in declarations
            )

    def test_resource_builtins_emit_cuda_texture_and_surface_calls(self):
        source_code = """
        shader Resources {
            sampler1d lineTex;
            sampler1darray lineLayers;
            sampler2d tex;
            sampler2darray layers;
            samplercube cubeTex;
            samplercubearray cubeArrayTex;
            image1D lineImage;
            image1DArray lineLayerImage;
            image2D colorImage;
            image3D volumeImage;
            imageCube cubeImage;
            imageCubeArray cubeLayerImage;
            image2DArray layerImage;
            uimage1D counterLine;
            iimage2d signedImage;

            void processResources(
                sampler2d paramTex,
                int x,
                ivec2 pixel,
                ivec3 pixelLayer,
                ivec4 cubeArrayPixel
            ) {
                vec4 fetchedLine = texelFetch(lineTex, x, 1);
                vec4 fetchedLineLayer = texelFetch(lineLayers, pixel, 1);
                vec4 fetched = texelFetch(paramTex, pixel, 1);
                vec4 fetchedLayer = texelFetch(layers, pixelLayer, 1);
                vec4 fetchedCube = texelFetch(cubeTex, pixelLayer, 1);
                vec4 fetchedCubeArray = texelFetch(
                    cubeArrayTex,
                    cubeArrayPixel,
                    1
                );
                vec4 line = imageLoad(lineImage, x);
                imageStore(lineImage, x, line);
                vec4 lineLayer = imageLoad(lineLayerImage, pixel);
                imageStore(lineLayerImage, pixel, lineLayer);
                vec4 regular = imageLoad(colorImage, pixel);
                imageStore(colorImage, pixel, regular);
                vec4 voxel = imageLoad(volumeImage, pixelLayer);
                imageStore(volumeImage, pixelLayer, voxel);
                vec4 cubeFace = imageLoad(cubeImage, pixelLayer);
                imageStore(cubeImage, pixelLayer, cubeFace);
                vec4 cubeLayerFace = imageLoad(cubeLayerImage, pixelLayer);
                imageStore(cubeLayerImage, pixelLayer, cubeLayerFace);
                vec4 layered = imageLoad(layerImage, pixelLayer);
                imageStore(layerImage, pixelLayer, layered);
                uint counter = imageLoad(counterLine, x);
                imageStore(counterLine, x, counter);
                int signedValue = imageLoad(signedImage, pixel);
                imageStore(signedImage, pixel, signedValue);
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code, _ = cuda_partial_output(codegen.generate, ast)

        assert "cudaSurfaceObject_t colorImage;" in cuda_code
        assert "cudaSurfaceObject_t lineImage;" in cuda_code
        assert "cudaSurfaceObject_t lineLayerImage;" in cuda_code
        assert "cudaSurfaceObject_t volumeImage;" in cuda_code
        assert "cudaSurfaceObject_t cubeImage;" in cuda_code
        assert "cudaSurfaceObject_t cubeLayerImage;" in cuda_code
        assert "cudaSurfaceObject_t layerImage;" in cuda_code
        assert "cudaSurfaceObject_t counterLine;" in cuda_code
        assert "cudaSurfaceObject_t signedImage;" in cuda_code
        assert "float4 fetchedLine = tex1Dfetch<float4>(lineTex, x);" in cuda_code
        assert (
            "float4 fetchedLineLayer = tex1DLayered<float4>"
            "(lineLayers, pixel.x, pixel.y);" in cuda_code
        )
        assert (
            "float4 fetched = tex2D<float4>(paramTex, pixel.x, pixel.y);" in cuda_code
        )
        assert (
            "float4 fetchedLayer = tex2DLayered<float4>"
            "(layers, pixelLayer.x, pixelLayer.y, pixelLayer.z);" in cuda_code
        )
        assert (
            "float4 fetchedCube = /* unsupported CUDA sampled resource call: "
            "texelFetch on samplerCube */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float4 fetchedCubeArray = /* unsupported CUDA sampled resource call: "
            "texelFetch on samplerCubeArray */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float4 line = surf1Dread<float4>(lineImage, x * sizeof(float4));"
            in cuda_code
        )
        assert "surf1Dwrite(line, lineImage, x * sizeof(float4));" in cuda_code
        assert (
            "float4 lineLayer = surf1DLayeredread<float4>"
            "(lineLayerImage, pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert (
            "surf1DLayeredwrite("
            "lineLayer, lineLayerImage, pixel.x * sizeof(float4), pixel.y);"
            in cuda_code
        )
        assert (
            "float4 regular = surf2Dread<float4>"
            "(colorImage, pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert (
            "float4 cubeFace = surfCubemapread<float4>"
            "(cubeImage, pixelLayer.x * sizeof(float4), pixelLayer.y, pixelLayer.z);"
            in cuda_code
        )
        assert (
            "surfCubemapwrite("
            "cubeFace, cubeImage, pixelLayer.x * sizeof(float4), "
            "pixelLayer.y, pixelLayer.z);" in cuda_code
        )
        assert (
            "float4 cubeLayerFace = surfCubemapLayeredread<float4>"
            "(cubeLayerImage, pixelLayer.x * sizeof(float4), pixelLayer.y, "
            "pixelLayer.z);" in cuda_code
        )
        assert (
            "surfCubemapLayeredwrite("
            "cubeLayerFace, cubeLayerImage, pixelLayer.x * sizeof(float4), "
            "pixelLayer.y, pixelLayer.z);" in cuda_code
        )
        assert (
            "surf2Dwrite(regular, colorImage, pixel.x * sizeof(float4), pixel.y);"
            in cuda_code
        )
        assert (
            "float4 voxel = surf3Dread<float4>"
            "(volumeImage, pixelLayer.x * sizeof(float4), pixelLayer.y, pixelLayer.z);"
            in cuda_code
        )
        assert (
            "surf3Dwrite(voxel, volumeImage, "
            "pixelLayer.x * sizeof(float4), pixelLayer.y, pixelLayer.z);" in cuda_code
        )
        assert (
            "float4 layered = surf2DLayeredread<float4>"
            "(layerImage, pixelLayer.x * sizeof(float4), pixelLayer.y, pixelLayer.z);"
            in cuda_code
        )
        assert (
            "surf2DLayeredwrite(layered, layerImage, "
            "pixelLayer.x * sizeof(float4), pixelLayer.y, pixelLayer.z);" in cuda_code
        )
        assert (
            "uint counter = surf1Dread<uint>(counterLine, x * sizeof(uint));"
            in cuda_code
        )
        assert "surf1Dwrite(counter, counterLine, x * sizeof(uint));" in cuda_code
        assert (
            "int signedValue = surf2Dread<int>"
            "(signedImage, pixel.x * sizeof(int), pixel.y);" in cuda_code
        )
        assert (
            "surf2Dwrite(signedValue, signedImage, pixel.x * sizeof(int), pixel.y);"
            in cuda_code
        )
        assert "texelFetch(" not in cuda_code
        assert "imageLoad(" not in cuda_code
        assert "imageStore(" not in cuda_code
        assert "CglResourceQueryInfo" not in cuda_code

    def test_image_coordinate_shapes_emit_cuda_surface_helpers_or_diagnostics(self):
        source_code = """
        shader ImageCoordinateShapes {
            image1D lineImage;
            image1DArray lineLayerImage;
            image2D colorImage;
            image2DArray layerImage;
            image3D volumeImage;
            imageCube cubeImage;
            imageCubeArray cubeLayerImage;
            uimage1D counterLine;
            iimage2D signedImage;

            void imageShapes(int x, ivec2 pixel, ivec3 voxel) {
                vec4 line = imageLoad(lineImage, x);
                imageStore(lineImage, x, line);
                vec4 lineLayer = imageLoad(lineLayerImage, pixel);
                imageStore(lineLayerImage, pixel, lineLayer);
                vec4 regular = imageLoad(colorImage, pixel);
                imageStore(colorImage, pixel, regular);
                vec4 layered = imageLoad(layerImage, voxel);
                imageStore(layerImage, voxel, layered);
                vec4 volume = imageLoad(volumeImage, voxel);
                imageStore(volumeImage, voxel, volume);
                vec4 cubeFace = imageLoad(cubeImage, voxel);
                imageStore(cubeImage, voxel, cubeFace);
                vec4 cubeLayerFace = imageLoad(cubeLayerImage, voxel);
                imageStore(cubeLayerImage, voxel, cubeLayerFace);
                uint counter = imageLoad(counterLine, x);
                imageStore(counterLine, x, counter);
                int signedValue = imageLoad(signedImage, pixel);
                imageStore(signedImage, pixel, signedValue);
                vec4 badLine = imageLoad(lineImage, pixel);
                imageStore(lineImage, pixel, line);
                vec4 badLineLayer = imageLoad(lineLayerImage, x);
                imageStore(lineLayerImage, x, lineLayer);
                vec4 badRegular = imageLoad(colorImage, x);
                imageStore(colorImage, x, regular);
                vec4 badVolume = imageLoad(volumeImage, pixel);
                imageStore(volumeImage, pixel, volume);
                uint badCounter = imageLoad(counterLine, pixel);
                imageStore(counterLine, pixel, counter);
                int badSigned = imageLoad(signedImage, x);
                imageStore(signedImage, x, signedValue);
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert (
            "float4 line = surf1Dread<float4>(lineImage, x * sizeof(float4));"
            in cuda_code
        )
        assert "surf1Dwrite(line, lineImage, x * sizeof(float4));" in cuda_code
        assert (
            "float4 lineLayer = surf1DLayeredread<float4>"
            "(lineLayerImage, pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert (
            "surf1DLayeredwrite("
            "lineLayer, lineLayerImage, pixel.x * sizeof(float4), pixel.y);"
            in cuda_code
        )
        assert (
            "float4 regular = surf2Dread<float4>"
            "(colorImage, pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert (
            "surf2Dwrite(regular, colorImage, pixel.x * sizeof(float4), pixel.y);"
            in cuda_code
        )
        assert (
            "float4 layered = surf2DLayeredread<float4>"
            "(layerImage, voxel.x * sizeof(float4), voxel.y, voxel.z);" in cuda_code
        )
        assert (
            "surf2DLayeredwrite(layered, layerImage, "
            "voxel.x * sizeof(float4), voxel.y, voxel.z);" in cuda_code
        )
        assert (
            "float4 volume = surf3Dread<float4>"
            "(volumeImage, voxel.x * sizeof(float4), voxel.y, voxel.z);" in cuda_code
        )
        assert (
            "float4 cubeFace = surfCubemapread<float4>"
            "(cubeImage, voxel.x * sizeof(float4), voxel.y, voxel.z);" in cuda_code
        )
        assert (
            "float4 cubeLayerFace = surfCubemapLayeredread<float4>"
            "(cubeLayerImage, voxel.x * sizeof(float4), voxel.y, voxel.z);" in cuda_code
        )
        assert (
            "uint counter = surf1Dread<uint>(counterLine, x * sizeof(uint));"
            in cuda_code
        )
        assert (
            "int signedValue = surf2Dread<int>"
            "(signedImage, pixel.x * sizeof(int), pixel.y);" in cuda_code
        )
        assert (
            "float4 badLine = /* unsupported CUDA image resource call: "
            "imageLoad coordinate rank on image1D */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "/* unsupported CUDA image resource call: "
            "imageStore coordinate rank on image1D */ ((void)0);" in cuda_code
        )
        assert (
            "float4 badLineLayer = /* unsupported CUDA image resource call: "
            "imageLoad coordinate rank on image1DArray */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert "imageStore coordinate rank on image1DArray */ ((void)0);" in cuda_code
        assert (
            "float4 badRegular = /* unsupported CUDA image resource call: "
            "imageLoad coordinate rank on image2D */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert "imageStore coordinate rank on image2D */ ((void)0);" in cuda_code
        assert (
            "float4 badVolume = /* unsupported CUDA image resource call: "
            "imageLoad coordinate rank on image3D */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert "imageStore coordinate rank on image3D */ ((void)0);" in cuda_code
        assert (
            "uint badCounter = /* unsupported CUDA image resource call: "
            "imageLoad coordinate rank on uimage1D */ 0u;" in cuda_code
        )
        assert "imageStore coordinate rank on uimage1D */ ((void)0);" in cuda_code
        assert (
            "int badSigned = /* unsupported CUDA image resource call: "
            "imageLoad coordinate rank on iimage2D */ 0;" in cuda_code
        )
        assert "imageStore coordinate rank on iimage2D */ ((void)0);" in cuda_code
        assert "surf1Dread<float4>(lineImage, pixel" not in cuda_code
        assert "surf1DLayeredread<float4>(lineLayerImage, x." not in cuda_code
        assert "surf2Dread<float4>(colorImage, x." not in cuda_code
        assert (
            "surf3Dread<float4>(volumeImage, pixel.x, pixel.y, pixel.z)"
            not in cuda_code
        )
        assert "imageLoad(" not in cuda_code
        assert "imageStore(" not in cuda_code

    def test_image_access_qualifiers_emit_cuda_diagnostics(self):
        source_code = """
        shader ImageAccessQualifiers {
            readonly image2D readOnlyImage @rgba16f;
            writeonly image2D writeOnlyImage @rgba16f;
            image2D attrReadImage @access(read);
            image2D attrWriteImage @access(write);
            image2D attrReadWriteImage @access(read_write);
            readonly uimage2D readOnlyCounters @r32ui;
            writeonly uimage2D writeOnlyCounters @r32ui;

            void accessParams(
                readonly image2D paramRead @rgba16f,
                writeonly image2D paramWrite @rgba16f,
                readonly uimage2D paramReadCounter @r32ui,
                writeonly uimage2D paramWriteCounter @r32ui,
                ivec2 pixel
            ) {
                vec4 blockedParamRead = imageLoad(paramWrite, pixel);
                imageStore(paramRead, pixel, blockedParamRead);
                uint blockedParamAtomicRead =
                    imageAtomicAdd(paramReadCounter, pixel, 1);
                uint blockedParamAtomicWrite =
                    imageAtomicAdd(paramWriteCounter, pixel, 1);
            }

            compute {
                void main() {
                    ivec2 pixel = ivec2(2, 4);
                    vec4 blockedGlobalRead = imageLoad(writeOnlyImage, pixel);
                    imageStore(readOnlyImage, pixel, blockedGlobalRead);
                    vec4 allowedRead = imageLoad(readOnlyImage, pixel);
                    imageStore(writeOnlyImage, pixel, allowedRead);
                    vec4 blockedAttrRead = imageLoad(attrWriteImage, pixel);
                    imageStore(attrReadImage, pixel, blockedAttrRead);
                    vec4 attrReadWriteValue = imageLoad(attrReadWriteImage, pixel);
                    imageStore(attrReadWriteImage, pixel, attrReadWriteValue);
                    uint blockedGlobalAtomicRead =
                        imageAtomicAdd(readOnlyCounters, pixel, 1);
                    uint blockedGlobalAtomicWrite =
                        imageAtomicAdd(writeOnlyCounters, pixel, 1);
                    accessParams(
                        readOnlyImage,
                        writeOnlyImage,
                        readOnlyCounters,
                        writeOnlyCounters,
                        pixel
                    );
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert (
            "float4 blockedParamRead = /* unsupported CUDA image access: "
            "imageLoad requires readable image resource on image2D */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float4 blockedGlobalRead = /* unsupported CUDA image access: "
            "imageLoad requires readable image resource on image2D */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float4 blockedAttrRead = /* unsupported CUDA image access: "
            "imageLoad requires readable image resource on image2D */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "/* unsupported CUDA image access: imageStore requires writable "
            "image resource on image2D */ ((void)0);" in cuda_code
        )
        assert (
            "uint blockedParamAtomicRead = /* unsupported CUDA image atomic "
            "resource call: imageAtomicAdd requires readwrite image resource "
            "on uimage2D */ 0u;" in cuda_code
        )
        assert (
            "uint blockedParamAtomicWrite = /* unsupported CUDA image atomic "
            "resource call: imageAtomicAdd requires readwrite image resource "
            "on uimage2D */ 0u;" in cuda_code
        )
        assert (
            "uint blockedGlobalAtomicRead = /* unsupported CUDA image atomic "
            "resource call: imageAtomicAdd requires readwrite image resource "
            "on uimage2D */ 0u;" in cuda_code
        )
        assert (
            "uint blockedGlobalAtomicWrite = /* unsupported CUDA image atomic "
            "resource call: imageAtomicAdd requires readwrite image resource "
            "on uimage2D */ 0u;" in cuda_code
        )
        assert (
            "float4 allowedRead = cgl_rgba16f_texel(surf2Dread<ushort4>"
            "(readOnlyImage, pixel.x * sizeof(ushort4), pixel.y));" in cuda_code
        )
        assert (
            "surf2Dwrite(cgl_rgba16f_element(allowedRead), writeOnlyImage, "
            "pixel.x * sizeof(ushort4), pixel.y);" in cuda_code
        )
        assert (
            "float4 attrReadWriteValue = surf2Dread<float4>"
            "(attrReadWriteImage, pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert (
            "surf2Dwrite(attrReadWriteValue, attrReadWriteImage, "
            "pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert "imageLoad(" not in cuda_code
        assert "imageStore(" not in cuda_code
        assert "imageAtomicAdd(" not in cuda_code

    def test_resource_memory_qualifiers_map_cuda_access_contracts(self):
        source_code = """
        shader CUDAResourceMemoryQualifiers {
            readonly RWStructuredBuffer<int> readOnlyValues;
            writeonly StructuredBuffer<int> writeOnlyValues;
            readwrite StructuredBuffer<int> readWriteValues;
            RWStructuredBuffer<int> attrReadValues @access(read);
            StructuredBuffer<int> attrWriteValues @access(write);
            readonly RWByteAddressBuffer rawInput;
            writeonly ByteAddressBuffer rawOutput;
            readonly RWStructuredBuffer<uint> readOnlyCounters;
            writeonly RWStructuredBuffer<uint> writeOnlyCounters;
            readonly image2D source @rgba32f;
            writeonly image2D target @rgba32f;
            image2D syncImage @coherent;
            uimage2D scopeImage @r32ui @globallycoherent;
            RWStructuredBuffer<int> orderedValues @volatile;
            RWByteAddressBuffer linearRaw @restrict;

            compute {
                void main(uint index) {
                    int value = buffer_load(readOnlyValues, index);
                    int attrValue = buffer_load(attrReadValues, index);
                    uint raw = buffer_load(rawInput, index);
                    buffer_store(writeOnlyValues, index, value + attrValue);
                    buffer_store(readWriteValues, index, value);
                    buffer_store(attrWriteValues, index, attrValue);
                    buffer_store(rawOutput, index, raw);
                    int blockedBufferRead = buffer_load(writeOnlyValues, index);
                    int blockedAttrRead = buffer_load(attrWriteValues, index);
                    uint blockedRawRead = buffer_load(rawOutput, index);
                    buffer_store(readOnlyValues, index, blockedBufferRead);
                    buffer_store(attrReadValues, index, blockedAttrRead);
                    buffer_store(rawInput, index, blockedRawRead);
                    int blockedDirectRead = writeOnlyValues[index];
                    readOnlyValues[index] = blockedDirectRead;
                    uint blockedReadOnlyAtomic =
                        atomicAdd(readOnlyCounters[index], 1u);
                    uint blockedWriteOnlyAtomic =
                        atomicAdd(writeOnlyCounters[index], 1u);
                    vec4 color = imageLoad(source, ivec2(0));
                    vec4 blockedLoad = imageLoad(target, ivec2(0));
                    imageStore(target, ivec2(0), color);
                    imageStore(source, ivec2(0), color);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert "const int* readOnlyValues;" in cuda_code
        assert "int* writeOnlyValues;" in cuda_code
        assert "int* readWriteValues;" in cuda_code
        assert "const int* attrReadValues;" in cuda_code
        assert "int* attrWriteValues;" in cuda_code
        assert "const unsigned char* rawInput;" in cuda_code
        assert "unsigned char* rawOutput;" in cuda_code
        assert "const uint* readOnlyCounters;" in cuda_code
        assert "uint* writeOnlyCounters;" in cuda_code
        assert "cudaSurfaceObject_t source;" in cuda_code
        assert "cudaSurfaceObject_t target;" in cuda_code
        assert "cudaSurfaceObject_t syncImage;" in cuda_code
        assert "cudaSurfaceObject_t scopeImage;" in cuda_code
        assert "__device__ volatile int* orderedValues;" in cuda_code
        assert "unsigned char* __restrict__ linearRaw;" in cuda_code
        assert "int value = readOnlyValues[index];" in cuda_code
        assert "int attrValue = attrReadValues[index];" in cuda_code
        assert "uint raw = cgl_byte_address_load_uint(rawInput, index);" in cuda_code
        assert "writeOnlyValues[index] = (value + attrValue);" in cuda_code
        assert "readWriteValues[index] = value;" in cuda_code
        assert "attrWriteValues[index] = attrValue;" in cuda_code
        assert "cgl_byte_address_store_uint(rawOutput, index, raw);" in cuda_code
        assert (
            "int blockedBufferRead = /* unsupported CUDA structured buffer "
            "access: buffer_load requires readable buffer resource on "
            "RWStructuredBuffer<int> */ 0;" in cuda_code
        )
        assert (
            "int blockedAttrRead = /* unsupported CUDA structured buffer access: "
            "buffer_load requires readable buffer resource on "
            "RWStructuredBuffer<int> */ 0;" in cuda_code
        )
        assert (
            "uint blockedRawRead = /* unsupported CUDA byte-address buffer "
            "access: buffer_load requires readable buffer resource on "
            "RWByteAddressBuffer */ 0u;" in cuda_code
        )
        assert (
            "/* unsupported CUDA structured buffer access: buffer_store requires "
            "writable buffer resource on StructuredBuffer<int> */ ((void)0);"
            in cuda_code
        )
        assert (
            "/* unsupported CUDA byte-address buffer access: buffer_store requires "
            "writable buffer resource on ByteAddressBuffer */ ((void)0);" in cuda_code
        )
        assert (
            "int blockedDirectRead = /* unsupported CUDA structured buffer access: "
            "load requires readable buffer resource on RWStructuredBuffer<int> */ 0;"
            in cuda_code
        )
        assert (
            "/* unsupported CUDA structured buffer access: assignment requires "
            "writable buffer resource on StructuredBuffer<int> */ ((void)0);"
            in cuda_code
        )
        assert (
            "uint blockedReadOnlyAtomic = /* unsupported CUDA structured buffer "
            "access: atomicAdd requires readwrite buffer resource on "
            "StructuredBuffer<uint> */ 0u;" in cuda_code
        )
        assert (
            "uint blockedWriteOnlyAtomic = /* unsupported CUDA structured buffer "
            "access: atomicAdd requires readwrite buffer resource on "
            "RWStructuredBuffer<uint> */ 0u;" in cuda_code
        )
        assert "float4 color = surf2Dread<float4>(source," in cuda_code
        assert (
            "float4 blockedLoad = /* unsupported CUDA image access: imageLoad "
            "requires readable image resource on image2D */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert "surf2Dwrite(color, target," in cuda_code
        assert (
            "/* unsupported CUDA image access: imageStore requires writable "
            "image resource on image2D */ ((void)0);" in cuda_code
        )
        assert "readonly" not in cuda_code
        assert "writeonly" not in cuda_code
        assert "readwrite StructuredBuffer" not in cuda_code
        assert "coherent" not in cuda_code
        assert "globallycoherent" not in cuda_code
        # @volatile is the only buffer written volatile.
        assert cuda_code.count("volatile") == 1
        assert "restrict" not in cuda_code.replace("__restrict__", "")
        assert "access(" not in cuda_code

    def test_restrict_buffers_keep_restrict_in_cuda(self):
        source_code = """
        shader Probe {
            compute {
                layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
                restrict buffer float* fin;
                restrict buffer float* outp;
                buffer float* plain;
                void main() {
                    uint i = gl_GlobalInvocationID.x;
                    outp[i] = fin[i] * 2.0 + plain[i];
                }
            }
        }
        """

        ast = Parser(Lexer(source_code).tokens).parse()
        cuda_code = CudaCodeGen().generate(ast)

        assert "__device__ float* __restrict__ fin;" in cuda_code
        assert "__device__ float* __restrict__ outp;" in cuda_code
        assert "__device__ float* plain;" in cuda_code

    def test_restrict_readonly_and_structured_buffers_keep_restrict_in_cuda(self):
        # #3999's second reproducer, plus a readonly buffer: __restrict__ goes
        # after the star, so a const pointee stays `const float* __restrict__`.
        source_code = """
        shader main {
            struct B0 {
                float fin[];
            };
            RWStructuredBuffer<B0> b0 @set(0) @binding(0) @restrict;
            StructuredBuffer<float> weights @restrict;
            compute {
                layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
                restrict readonly buffer float* scale;
                restrict buffer float* outp;
                void main() {
                    uint i = gl_GlobalInvocationID.x;
                    outp[i] = b0[0].fin[i] * weights[i] * scale[i];
                }
            }
        }
        """

        ast = Parser(Lexer(source_code).tokens).parse()
        cuda_code = CudaCodeGen().generate(ast)

        assert "__device__ B0* __restrict__ b0;" in cuda_code
        assert "__device__ const float* __restrict__ weights;" in cuda_code
        assert "__device__ const float* __restrict__ scale;" in cuda_code
        assert "__device__ float* __restrict__ outp;" in cuda_code
        assert "__restrict__ const" not in cuda_code

    def test_restrict_buffer_parameters_keep_restrict_in_cuda(self):
        # #4191: a helper's restrict pointer parameter lost the qualifier.
        source_code = """
        shader Probe {
            restrict buffer float* fin;
            restrict buffer float* outp;
            float twice(restrict buffer float* p, uint i) {
                return p[i] * 2.0;
            }
            float plain(buffer float* q, uint i) {
                return q[i];
            }
            compute {
                layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
                void main() {
                    uint i = gl_GlobalInvocationID.x;
                    outp[i] = twice(fin, i) + plain(fin, i);
                }
            }
        }
        """

        ast = Parser(Lexer(source_code).tokens).parse()
        cuda_code = CudaCodeGen().generate(ast)

        assert "float twice(float* __restrict__ p, uint i)" in cuda_code
        assert "float plain(float* q, uint i)" in cuda_code

    def test_image_access_aliases_inherit_cuda_diagnostics(self):
        source_code = """
        shader ImageAccessAliases {
            readonly image2D readOnlyImage @rgba16f;
            writeonly image2D writeOnlyImage @rgba16f;
            writeonly image2D writeOnlyImages @rgba16f[2];
            readonly uimage2D readOnlyCounters @r32ui;

            compute {
                void main() {
                    ivec2 pixel = ivec2(2, 4);
                    image2D readAlias = readOnlyImage;
                    image2D writeAlias = writeOnlyImage;
                    image2D writeElementAlias = writeOnlyImages[1];
                    uimage2D counterAlias = readOnlyCounters;
                    vec4 blockedAliasRead = imageLoad(writeAlias, pixel);
                    vec4 blockedElementRead = imageLoad(writeElementAlias, pixel);
                    imageStore(readAlias, pixel, blockedAliasRead);
                    uint blockedAliasAtomic =
                        imageAtomicAdd(counterAlias, pixel, 1);
                    vec4 allowedRead = imageLoad(readAlias, pixel);
                    imageStore(writeAlias, pixel, allowedRead);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert (
            "float4 blockedAliasRead = /* unsupported CUDA image access: "
            "imageLoad requires readable image resource on image2D */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float4 blockedElementRead = /* unsupported CUDA image access: "
            "imageLoad requires readable image resource on image2D */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "/* unsupported CUDA image access: imageStore requires writable "
            "image resource on image2D */ ((void)0);" in cuda_code
        )
        assert (
            "uint blockedAliasAtomic = /* unsupported CUDA image atomic "
            "resource call: imageAtomicAdd requires readwrite image resource "
            "on uimage2D */ 0u;" in cuda_code
        )
        assert (
            "float4 allowedRead = surf2Dread<float4>"
            "(readAlias, pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert (
            "surf2Dwrite(allowedRead, writeAlias, "
            "pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert "imageLoad(" not in cuda_code
        assert "imageStore(" not in cuda_code
        assert "imageAtomicAdd(" not in cuda_code

    def test_image_access_struct_members_emit_cuda_diagnostics(self):
        source_code = """
        struct ImageBundle {
            readonly image2D readImage @rgba16f;
            writeonly image2D writeImage @rgba16f;
            writeonly image2D writeImages[2] @rgba16f;
            readonly uimage2D readCounters @r32ui;
            image2D readWriteImage @access(read_write) @rgba16f;
        };

        shader ImageAccessMembers {
            void accessMembers(ImageBundle bundle, ivec2 pixel, int slot) {
                vec4 blockedMemberRead = imageLoad(bundle.writeImage, pixel);
                vec4 blockedMemberArrayRead =
                    imageLoad(bundle.writeImages[slot], pixel);
                imageStore(bundle.readImage, pixel, blockedMemberRead);
                uint blockedMemberAtomic =
                    imageAtomicAdd(bundle.readCounters, pixel, 1);
                vec4 allowedRead = imageLoad(bundle.readImage, pixel);
                imageStore(bundle.writeImage, pixel, allowedRead);
                vec4 allowedReadWrite =
                    imageLoad(bundle.readWriteImage, pixel);
                imageStore(bundle.readWriteImage, pixel, allowedReadWrite);
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert (
            "float4 blockedMemberRead = /* unsupported CUDA image access: "
            "imageLoad requires readable image resource on image2D */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float4 blockedMemberArrayRead = /* unsupported CUDA image access: "
            "imageLoad requires readable image resource on image2D */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "/* unsupported CUDA image access: imageStore requires writable "
            "image resource on image2D */ ((void)0);" in cuda_code
        )
        assert (
            "uint blockedMemberAtomic = /* unsupported CUDA image atomic "
            "resource call: imageAtomicAdd requires readwrite image resource "
            "on uimage2D */ 0u;" in cuda_code
        )
        assert (
            "float4 allowedRead = surf2Dread<float4>"
            "(bundle.readImage, pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert (
            "surf2Dwrite(allowedRead, bundle.writeImage, "
            "pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert (
            "float4 allowedReadWrite = surf2Dread<float4>"
            "(bundle.readWriteImage, pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert (
            "surf2Dwrite(allowedReadWrite, bundle.readWriteImage, "
            "pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert "imageLoad(" not in cuda_code
        assert "imageStore(" not in cuda_code
        assert "imageAtomicAdd(" not in cuda_code

    def test_image_access_struct_reference_members_emit_cuda_diagnostics(self):
        source_code = """
        struct ImageBundle {
            readonly image2D readImage @rgba16f;
            writeonly image2D writeImage @rgba16f;
            readonly uimage2D readCounters @r32ui;
        };

        shader ImageAccessStructReferences {
            void accessRef(ImageBundle& bundle, ivec2 pixel) {
                vec4 blockedRefRead = imageLoad(bundle.writeImage, pixel);
                imageStore(bundle.readImage, pixel, blockedRefRead);
                uint blockedRefAtomic =
                    imageAtomicAdd(bundle.readCounters, pixel, 1);
                vec4 allowedRefRead = imageLoad(bundle.readImage, pixel);
                imageStore(bundle.writeImage, pixel, allowedRefRead);
            }

            void accessPointer(ImageBundle* bundle, ivec2 pixel) {
                vec4 blockedPointerRead = imageLoad(bundle->writeImage, pixel);
                imageStore(bundle->readImage, pixel, blockedPointerRead);
                uint blockedPointerAtomic =
                    imageAtomicAdd(bundle->readCounters, pixel, 1);
                vec4 allowedPointerRead = imageLoad(bundle->readImage, pixel);
                imageStore(bundle->writeImage, pixel, allowedPointerRead);
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert cuda_code.count("imageLoad requires readable image resource") == 2
        assert cuda_code.count("imageStore requires writable image resource") == 2
        assert (
            "uint blockedRefAtomic = /* unsupported CUDA image atomic resource "
            "call: imageAtomicAdd requires readwrite image resource on uimage2D */ "
            "0u;" in cuda_code
        )
        assert (
            "uint blockedPointerAtomic = /* unsupported CUDA image atomic resource "
            "call: imageAtomicAdd requires readwrite image resource on uimage2D */ "
            "0u;" in cuda_code
        )
        assert (
            "float4 allowedRefRead = surf2Dread<float4>"
            "(bundle.readImage, pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert (
            "surf2Dwrite(allowedRefRead, bundle.writeImage, "
            "pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert (
            "float4 allowedPointerRead = surf2Dread<float4>"
            "(bundle->readImage, pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert (
            "surf2Dwrite(allowedPointerRead, bundle->writeImage, "
            "pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert "imageAtomicAdd on unknown resource" not in cuda_code
        assert "surf2Dread<float4>(bundle.writeImage" not in cuda_code
        assert "surf2Dread<float4>(bundle->writeImage" not in cuda_code
        assert "surf2Dwrite(blockedRefRead, bundle.readImage" not in cuda_code
        assert "surf2Dwrite(blockedPointerRead, bundle->readImage" not in cuda_code
        assert "imageLoad(" not in cuda_code
        assert "imageStore(" not in cuda_code
        assert "imageAtomicAdd(" not in cuda_code

    def test_image_access_returned_pointer_members_emit_cuda_diagnostics(self):
        source_code = """
        struct ImageBundle {
            readonly image2D readImage @rgba16f;
            writeonly image2D writeImage @rgba16f;
            readonly uimage2D readCounters[4] @r32ui;
            uimage2D rwCounters[4] @access(read_write) @r32ui;
        };

        shader ImageAccessReturnedPointerMembers {
            image2D chooseRead(ImageBundle* bundle) {
                return bundle->readImage;
            }

            image2D chooseWrite(ImageBundle* bundle) {
                return bundle->writeImage;
            }

            uimage2D chooseReadCounter(ImageBundle* bundle, int slot) {
                return bundle->readCounters[slot];
            }

            uimage2D chooseReadCounterAlias(ImageBundle* bundle, int slot) {
                uimage2D alias = bundle->readCounters[slot];
                return alias;
            }

            uimage2D chooseReadCounterChain(ImageBundle* bundle, int slot) {
                return chooseReadCounter(bundle, slot);
            }

            uimage2D chooseReadCounterBranch(
                ImageBundle* bundle,
                int slot,
                bool useNext
            ) {
                return useNext
                    ? bundle->readCounters[slot]
                    : bundle->readCounters[slot + 1];
            }

            uimage2D chooseRwCounter(ImageBundle* bundle, int slot) {
                return bundle->rwCounters[slot];
            }

            compute {
                void main(
                    ImageBundle* bundle,
                    ivec2 pixel,
                    int slot,
                    bool useNext,
                    uint expected,
                    uint replacement
                ) {
                    vec4 blockedRead = imageLoad(chooseWrite(bundle), pixel);
                    imageStore(chooseRead(bundle), pixel, blockedRead);
                    uint blockedAtomic =
                        imageAtomicAdd(chooseReadCounter(bundle, slot), pixel, 1);
                    uint blockedAliasAtomic =
                        imageAtomicAdd(
                            chooseReadCounterAlias(bundle, slot),
                            pixel,
                            1
                        );
                    uint blockedChainAtomic =
                        imageAtomicAdd(
                            chooseReadCounterChain(bundle, slot),
                            pixel,
                            1
                        );
                    uint blockedBranchAtomic =
                        imageAtomicAdd(
                            chooseReadCounterBranch(bundle, slot, useNext),
                            pixel,
                            1
                        );
                    vec4 allowedRead = imageLoad(chooseRead(bundle), pixel);
                    imageStore(chooseWrite(bundle), pixel, allowedRead);
                    uint rwAtomic =
                        imageAtomicCompSwap(
                            chooseRwCounter(bundle, slot),
                            pixel,
                            expected,
                            replacement
                        );
                    ivec2 dims = imageSize(chooseRead(bundle));
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert (
            "float4 blockedRead = /* unsupported CUDA image access: imageLoad "
            "requires readable image resource on image2D */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "/* unsupported CUDA image access: imageStore requires writable "
            "image resource on image2D */ ((void)0);" in cuda_code
        )
        assert (
            cuda_code.count(
                "imageAtomicAdd requires readwrite image resource on uimage2D"
            )
            == 4
        )
        assert (
            "float4 allowedRead = surf2Dread<float4>"
            "(chooseRead(bundle), pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert (
            "surf2Dwrite(allowedRead, chooseWrite(bundle), "
            "pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert (
            "uint rwAtomic = /* unsupported CUDA image atomic resource call: "
            "imageAtomicCompSwap on uimage2D */ 0u;" in cuda_code
        )
        assert (
            "int2 dims = cgl_imageSize_image2D(bundle->readImage_metadata);"
            in cuda_code
        )
        assert "surf2Dread<float4>(chooseWrite(bundle)" not in cuda_code
        assert "surf2Dwrite(blockedRead, chooseRead(bundle)" not in cuda_code
        assert "imageLoad(" not in cuda_code
        assert "imageStore(" not in cuda_code
        assert "imageAtomicAdd(" not in cuda_code
        assert "imageAtomicCompSwap(" not in cuda_code

    def test_image_access_returned_struct_pointer_members_emit_cuda_diagnostics(
        self,
    ):
        """Test CUDA tracks access metadata through returned struct pointers."""
        source_code = """
        struct ImageBundle {
            readonly image2D readImage @rgba16f;
            writeonly image2D writeImage @rgba16f;
            readonly uimage2D readCounters[4] @r32ui;
            uimage2D rwCounters[4] @access(read_write) @r32ui;
        };

        struct OuterBundle {
            ImageBundle* bundlePtr;
        };

        shader ImageAccessReturnedStructPointers {
            fn chooseBundle(ImageBundle* bundle) -> ImageBundle* {
                return bundle;
            }

            fn chooseOuterBundle(OuterBundle* outer) -> ImageBundle* {
                return outer->bundlePtr;
            }

            image2D chooseNestedWrite(ImageBundle* bundle) {
                return chooseBundle(bundle)->writeImage;
            }

            image2D chooseNestedRead(ImageBundle* bundle) {
                return chooseBundle(bundle)->readImage;
            }

            uimage2D chooseNestedReadCounter(ImageBundle* bundle, int slot) {
                return chooseBundle(bundle)->readCounters[slot];
            }

            uimage2D chooseOuterReadCounter(OuterBundle* outer, int slot) {
                return outer->bundlePtr->readCounters[slot];
            }

            uimage2D chooseOuterChainReadCounter(OuterBundle* outer, int slot) {
                return chooseOuterBundle(outer)->readCounters[slot];
            }

            compute {
                void main(
                    ImageBundle* bundle,
                    OuterBundle* outer,
                    ivec2 pixel,
                    int slot
                ) {
                    vec4 directBlocked =
                        imageLoad(chooseBundle(bundle)->writeImage, pixel);
                    vec4 returnedBlocked =
                        imageLoad(chooseNestedWrite(bundle), pixel);
                    imageStore(
                        chooseNestedRead(bundle),
                        pixel,
                        returnedBlocked
                    );
                    uint nestedAtomic =
                        imageAtomicAdd(
                            chooseNestedReadCounter(bundle, slot),
                            pixel,
                            1
                        );
                    uint outerAtomic =
                        imageAtomicAdd(
                            chooseOuterReadCounter(outer, slot),
                            pixel,
                            1
                        );
                    uint outerChainAtomic =
                        imageAtomicAdd(
                            chooseOuterChainReadCounter(outer, slot),
                            pixel,
                            1
                    );
                    vec4 allowed = imageLoad(chooseNestedRead(bundle), pixel);
                    imageStore(chooseNestedWrite(bundle), pixel, allowed);
                    ivec2 readDims = imageSize(chooseNestedRead(bundle));
                    ivec2 writeDims = imageSize(chooseNestedWrite(bundle));
                    ivec2 counterDims =
                        imageSize(chooseNestedReadCounter(bundle, slot));
                    ivec2 outerDims =
                        imageSize(chooseOuterReadCounter(outer, slot));
                    ivec2 outerChainDims =
                        imageSize(chooseOuterChainReadCounter(outer, slot));
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert cuda_code.count("imageLoad requires readable image resource") == 2
        assert cuda_code.count("imageStore requires writable image resource") == 1
        assert (
            cuda_code.count(
                "imageAtomicAdd requires readwrite image resource on uimage2D"
            )
            == 3
        )
        assert (
            "float4 allowed = surf2Dread<float4>"
            "(chooseNestedRead(bundle), pixel.x * sizeof(float4), pixel.y);"
            in cuda_code
        )
        assert (
            "surf2Dwrite(allowed, chooseNestedWrite(bundle), "
            "pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert (
            "int2 readDims = cgl_imageSize_image2D"
            "(chooseBundle(bundle)->readImage_metadata);" in cuda_code
        )
        assert (
            "int2 writeDims = cgl_imageSize_image2D"
            "(chooseBundle(bundle)->writeImage_metadata);" in cuda_code
        )
        assert (
            "int2 counterDims = cgl_imageSize_uimage2D"
            "(chooseBundle(bundle)->readCounters_metadata[slot]);" in cuda_code
        )
        assert (
            "int2 outerDims = cgl_imageSize_uimage2D"
            "(outer->bundlePtr->readCounters_metadata[slot]);" in cuda_code
        )
        assert (
            "int2 outerChainDims = cgl_imageSize_uimage2D"
            "(chooseOuterBundle(outer)->readCounters_metadata[slot]);" in cuda_code
        )
        assert "surf2Dread<float4>(chooseNestedWrite(bundle)" not in cuda_code
        assert "surf2Dwrite(returnedBlocked, chooseNestedRead(bundle)" not in cuda_code
        assert "imageAtomicAdd on uimage2D" not in cuda_code
        assert "imageLoad(" not in cuda_code
        assert "imageStore(" not in cuda_code
        assert "imageAtomicAdd(" not in cuda_code

    def test_image_access_returned_struct_pointer_local_aliases_emit_cuda_diagnostics(
        self,
    ):
        """Test CUDA tracks returned image metadata through struct pointer locals."""
        source_code = """
        struct ImageBundle {
            readonly image2D readImage @rgba16f;
            writeonly image2D writeImage @rgba16f;
            readonly uimage2D readCounters[4] @r32ui;
        };

        struct OuterBundle {
            ImageBundle* bundlePtr;
        };

        shader ImageAccessReturnedStructPointerLocalAliases {
            fn chooseBundle(ImageBundle* bundle) -> ImageBundle* {
                return bundle;
            }

            fn chooseOuter(OuterBundle* outer) -> OuterBundle* {
                return outer;
            }

            image2D chooseLocalWrite(ImageBundle* bundle) {
                ImageBundle* selected = chooseBundle(bundle);
                return selected->writeImage;
            }

            image2D chooseChainedLocalRead(ImageBundle* bundle) {
                ImageBundle* selected = chooseBundle(bundle);
                ImageBundle* forwarded = selected;
                return forwarded->readImage;
            }

            uimage2D chooseOuterAliasReadCounter(OuterBundle* outer, int slot) {
                OuterBundle* selectedOuter = chooseOuter(outer);
                ImageBundle* selectedBundle = selectedOuter->bundlePtr;
                return selectedBundle->readCounters[slot];
            }

            compute {
                void main(
                    ImageBundle* bundle,
                    OuterBundle* outer,
                    ivec2 pixel,
                    int slot
                ) {
                    vec4 blockedRead = imageLoad(chooseLocalWrite(bundle), pixel);
                    imageStore(
                        chooseChainedLocalRead(bundle),
                        pixel,
                        blockedRead
                    );
                    uint blockedAtomic =
                        imageAtomicAdd(
                            chooseOuterAliasReadCounter(outer, slot),
                            pixel,
                            1
                        );
                    vec4 allowed = imageLoad(
                        chooseChainedLocalRead(bundle),
                        pixel
                    );
                    imageStore(chooseLocalWrite(bundle), pixel, allowed);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert cuda_code.count("imageLoad requires readable image resource") == 1
        assert cuda_code.count("imageStore requires writable image resource") == 1
        assert (
            cuda_code.count(
                "imageAtomicAdd requires readwrite image resource on uimage2D"
            )
            == 1
        )
        assert (
            "float4 allowed = surf2Dread<float4>"
            "(chooseChainedLocalRead(bundle), pixel.x * sizeof(float4), pixel.y);"
            in cuda_code
        )
        assert (
            "surf2Dwrite(allowed, chooseLocalWrite(bundle), "
            "pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert "surf2Dread<float4>(chooseLocalWrite(bundle)" not in cuda_code
        assert (
            "surf2Dwrite(blockedRead, chooseChainedLocalRead(bundle)" not in cuda_code
        )
        assert "imageAtomicAdd on uimage2D" not in cuda_code
        assert "imageLoad(" not in cuda_code
        assert "imageStore(" not in cuda_code
        assert "imageAtomicAdd(" not in cuda_code

    def test_image_access_returned_struct_pointer_assignment_aliases_emit_cuda_diagnostics(
        self,
    ):
        """Test CUDA tracks returned image metadata through assigned pointer locals."""
        source_code = """
        struct ImageBundle {
            readonly image2D readImage @rgba16f;
            writeonly image2D writeImage @rgba16f;
            readonly uimage2D readCounters[4] @r32ui;
        };

        struct OuterBundle {
            ImageBundle* bundlePtr;
        };

        shader ImageAccessReturnedStructPointerAssignmentAliases {
            fn chooseBundle(ImageBundle* bundle) -> ImageBundle* {
                return bundle;
            }

            fn chooseOuter(OuterBundle* outer) -> OuterBundle* {
                return outer;
            }

            image2D chooseAssignedWrite(ImageBundle* bundle) {
                ImageBundle* selected;
                selected = chooseBundle(bundle);
                return selected->writeImage;
            }

            image2D chooseAssignedChainedRead(ImageBundle* bundle) {
                ImageBundle* selected;
                ImageBundle* forwarded;
                selected = chooseBundle(bundle);
                forwarded = selected;
                return forwarded->readImage;
            }

            uimage2D chooseAssignedOuterCounter(OuterBundle* outer, int slot) {
                OuterBundle* selectedOuter;
                ImageBundle* selectedBundle;
                selectedOuter = chooseOuter(outer);
                selectedBundle = selectedOuter->bundlePtr;
                return selectedBundle->readCounters[slot];
            }

            compute {
                void main(
                    ImageBundle* bundle,
                    OuterBundle* outer,
                    ivec2 pixel,
                    int slot
                ) {
                    vec4 blockedRead =
                        imageLoad(chooseAssignedWrite(bundle), pixel);
                    imageStore(
                        chooseAssignedChainedRead(bundle),
                        pixel,
                        blockedRead
                    );
                    uint blockedAtomic =
                        imageAtomicAdd(
                            chooseAssignedOuterCounter(outer, slot),
                            pixel,
                            1
                        );
                    vec4 allowed = imageLoad(
                        chooseAssignedChainedRead(bundle),
                        pixel
                    );
                    imageStore(chooseAssignedWrite(bundle), pixel, allowed);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert cuda_code.count("imageLoad requires readable image resource") == 1
        assert cuda_code.count("imageStore requires writable image resource") == 1
        assert (
            cuda_code.count(
                "imageAtomicAdd requires readwrite image resource on uimage2D"
            )
            == 1
        )
        assert (
            "float4 allowed = surf2Dread<float4>"
            "(chooseAssignedChainedRead(bundle), pixel.x * sizeof(float4), pixel.y);"
            in cuda_code
        )
        assert (
            "surf2Dwrite(allowed, chooseAssignedWrite(bundle), "
            "pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert "surf2Dread<float4>(chooseAssignedWrite(bundle)" not in cuda_code
        assert (
            "surf2Dwrite(blockedRead, chooseAssignedChainedRead(bundle)"
            not in cuda_code
        )
        assert "imageAtomicAdd on uimage2D" not in cuda_code
        assert "imageLoad(" not in cuda_code
        assert "imageStore(" not in cuda_code
        assert "imageAtomicAdd(" not in cuda_code

    def test_image_access_returned_struct_pointer_ternary_aliases_emit_cuda_diagnostics(
        self,
    ):
        """Test CUDA tracks returned image metadata through ternary pointer locals."""
        source_code = """
        struct ImageBundle {
            readonly image2D readImage @rgba16f;
            writeonly image2D writeImage @rgba16f;
            readonly uimage2D readCounters[4] @r32ui;
        };

        shader ImageAccessReturnedStructPointerTernaryAliases {
            fn chooseBundle(ImageBundle* bundle) -> ImageBundle* {
                return bundle;
            }

            image2D chooseTernaryWrite(
                ImageBundle* left,
                ImageBundle* right,
                bool useLeft
            ) {
                ImageBundle* selected =
                    useLeft ? chooseBundle(left) : chooseBundle(right);
                return selected->writeImage;
            }

            image2D chooseAssignedTernaryRead(
                ImageBundle* left,
                ImageBundle* right,
                bool useLeft
            ) {
                ImageBundle* selected;
                selected = useLeft ? chooseBundle(left) : chooseBundle(right);
                return selected->readImage;
            }

            uimage2D chooseTernaryCounter(
                ImageBundle* left,
                ImageBundle* right,
                bool useLeft,
                int slot
            ) {
                ImageBundle* selected =
                    useLeft ? chooseBundle(left) : chooseBundle(right);
                return selected->readCounters[slot];
            }

            compute {
                void main(
                    ImageBundle* left,
                    ImageBundle* right,
                    ivec2 pixel,
                    bool useLeft,
                    int slot
                ) {
                    vec4 blockedRead =
                        imageLoad(
                            chooseTernaryWrite(left, right, useLeft),
                            pixel
                        );
                    imageStore(
                        chooseAssignedTernaryRead(left, right, useLeft),
                        pixel,
                        blockedRead
                    );
                    uint blockedAtomic =
                        imageAtomicAdd(
                            chooseTernaryCounter(left, right, useLeft, slot),
                            pixel,
                            1
                        );
                    vec4 allowed =
                        imageLoad(
                            chooseAssignedTernaryRead(left, right, useLeft),
                            pixel
                        );
                    imageStore(
                        chooseTernaryWrite(left, right, useLeft),
                        pixel,
                        allowed
                    );
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert cuda_code.count("imageLoad requires readable image resource") == 1
        assert cuda_code.count("imageStore requires writable image resource") == 1
        assert (
            cuda_code.count(
                "imageAtomicAdd requires readwrite image resource on uimage2D"
            )
            == 1
        )
        assert (
            "float4 allowed = surf2Dread<float4>"
            "(chooseAssignedTernaryRead(left, right, useLeft), "
            "pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert (
            "surf2Dwrite(allowed, chooseTernaryWrite(left, right, useLeft), "
            "pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert "surf2Dread<float4>(chooseTernaryWrite(left" not in cuda_code
        assert (
            "surf2Dwrite(blockedRead, chooseAssignedTernaryRead(left" not in cuda_code
        )
        assert "imageAtomicAdd on uimage2D" not in cuda_code
        assert "imageLoad(" not in cuda_code
        assert "imageStore(" not in cuda_code
        assert "imageAtomicAdd(" not in cuda_code

    def test_image_access_returned_struct_pointer_if_else_aliases_emit_cuda_diagnostics(
        self,
    ):
        """Test CUDA tracks returned image metadata through if/else pointer locals."""
        source_code = """
        struct ImageBundle {
            readonly image2D readImage @rgba16f;
            writeonly image2D writeImage @rgba16f;
            readonly uimage2D readCounters[4] @r32ui;
        };

        shader ImageAccessReturnedStructPointerIfElseAliases {
            fn chooseBundle(ImageBundle* bundle) -> ImageBundle* {
                return bundle;
            }

            image2D chooseIfWrite(
                ImageBundle* left,
                ImageBundle* right,
                bool useLeft
            ) {
                ImageBundle* selected;
                if (useLeft) {
                    selected = chooseBundle(left);
                } else {
                    selected = chooseBundle(right);
                }
                return selected->writeImage;
            }

            image2D chooseIfRead(
                ImageBundle* left,
                ImageBundle* right,
                bool useLeft
            ) {
                ImageBundle* selected;
                if (useLeft) {
                    selected = chooseBundle(left);
                } else {
                    selected = chooseBundle(right);
                }
                return selected->readImage;
            }

            uimage2D chooseIfCounter(
                ImageBundle* left,
                ImageBundle* right,
                bool useLeft,
                int slot
            ) {
                ImageBundle* selected;
                if (useLeft) {
                    selected = chooseBundle(left);
                } else {
                    selected = chooseBundle(right);
                }
                return selected->readCounters[slot];
            }

            compute {
                void main(
                    ImageBundle* left,
                    ImageBundle* right,
                    ivec2 pixel,
                    bool useLeft,
                    int slot
                ) {
                    vec4 blockedRead =
                        imageLoad(
                            chooseIfWrite(left, right, useLeft),
                            pixel
                        );
                    imageStore(
                        chooseIfRead(left, right, useLeft),
                        pixel,
                        blockedRead
                    );
                    uint blockedAtomic =
                        imageAtomicAdd(
                            chooseIfCounter(left, right, useLeft, slot),
                            pixel,
                            1
                        );
                    vec4 allowed =
                        imageLoad(
                            chooseIfRead(left, right, useLeft),
                            pixel
                        );
                    imageStore(
                        chooseIfWrite(left, right, useLeft),
                        pixel,
                        allowed
                    );
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert cuda_code.count("imageLoad requires readable image resource") == 1
        assert cuda_code.count("imageStore requires writable image resource") == 1
        assert (
            cuda_code.count(
                "imageAtomicAdd requires readwrite image resource on uimage2D"
            )
            == 1
        )
        assert (
            "float4 allowed = surf2Dread<float4>"
            "(chooseIfRead(left, right, useLeft), "
            "pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert (
            "surf2Dwrite(allowed, chooseIfWrite(left, right, useLeft), "
            "pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert "surf2Dread<float4>(chooseIfWrite(left" not in cuda_code
        assert "surf2Dwrite(blockedRead, chooseIfRead(left" not in cuda_code
        assert "imageAtomicAdd on uimage2D" not in cuda_code
        assert "imageLoad(" not in cuda_code
        assert "imageStore(" not in cuda_code
        assert "imageAtomicAdd(" not in cuda_code

    def test_image_access_returned_struct_pointer_else_if_aliases_emit_cuda_diagnostics(
        self,
    ):
        """Test CUDA tracks returned image metadata through else-if pointer locals."""
        source_code = """
        struct ImageBundle {
            readonly image2D readImage @rgba16f;
            writeonly image2D writeImage @rgba16f;
            readonly uimage2D readCounters[4] @r32ui;
        };

        shader ImageAccessReturnedStructPointerElseIfAliases {
            fn chooseBundle(ImageBundle* bundle) -> ImageBundle* {
                return bundle;
            }

            image2D chooseElseIfWrite(
                ImageBundle* left,
                ImageBundle* middle,
                ImageBundle* right,
                int mode
            ) {
                ImageBundle* selected;
                if (mode == 0) {
                    selected = chooseBundle(left);
                } else if (mode == 1) {
                    selected = chooseBundle(middle);
                } else {
                    selected = chooseBundle(right);
                }
                return selected->writeImage;
            }

            image2D chooseElseIfRead(
                ImageBundle* left,
                ImageBundle* middle,
                ImageBundle* right,
                int mode
            ) {
                ImageBundle* selected;
                if (mode == 0) {
                    selected = chooseBundle(left);
                } else if (mode == 1) {
                    selected = chooseBundle(middle);
                } else {
                    selected = chooseBundle(right);
                }
                return selected->readImage;
            }

            uimage2D chooseElseIfCounter(
                ImageBundle* left,
                ImageBundle* middle,
                ImageBundle* right,
                int mode,
                int slot
            ) {
                ImageBundle* selected;
                if (mode == 0) {
                    selected = chooseBundle(left);
                } else if (mode == 1) {
                    selected = chooseBundle(middle);
                } else {
                    selected = chooseBundle(right);
                }
                return selected->readCounters[slot];
            }

            compute {
                void main(
                    ImageBundle* left,
                    ImageBundle* middle,
                    ImageBundle* right,
                    ivec2 pixel,
                    int mode,
                    int slot
                ) {
                    vec4 blockedRead =
                        imageLoad(
                            chooseElseIfWrite(left, middle, right, mode),
                            pixel
                        );
                    imageStore(
                        chooseElseIfRead(left, middle, right, mode),
                        pixel,
                        blockedRead
                    );
                    uint blockedAtomic =
                        imageAtomicAdd(
                            chooseElseIfCounter(
                                left,
                                middle,
                                right,
                                mode,
                                slot
                            ),
                            pixel,
                            1
                        );
                    vec4 allowed =
                        imageLoad(
                            chooseElseIfRead(left, middle, right, mode),
                            pixel
                        );
                    imageStore(
                        chooseElseIfWrite(left, middle, right, mode),
                        pixel,
                        allowed
                    );
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert cuda_code.count("imageLoad requires readable image resource") == 1
        assert cuda_code.count("imageStore requires writable image resource") == 1
        assert (
            cuda_code.count(
                "imageAtomicAdd requires readwrite image resource on uimage2D"
            )
            == 1
        )
        assert (
            "float4 allowed = surf2Dread<float4>"
            "(chooseElseIfRead(left, middle, right, mode), "
            "pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert (
            "surf2Dwrite(allowed, "
            "chooseElseIfWrite(left, middle, right, mode), "
            "pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert "surf2Dread<float4>(chooseElseIfWrite(left" not in cuda_code
        assert "surf2Dwrite(blockedRead, chooseElseIfRead(left" not in cuda_code
        assert "imageAtomicAdd on uimage2D" not in cuda_code
        assert "imageLoad(" not in cuda_code
        assert "imageStore(" not in cuda_code
        assert "imageAtomicAdd(" not in cuda_code

    def test_image_access_returned_local_aliases_emit_cuda_diagnostics(self):
        source_code = """
        shader ImageAccessReturnedLocalAliases {
            readonly image2D readOnlyImage @rgba16f;
            writeonly image2D writeOnlyImage @rgba16f;
            readonly uimage2D readOnlyCounters @r32ui[2];

            image2D chooseWriteLocal() {
                image2D alias = writeOnlyImage;
                return alias;
            }

            image2D chooseReadLocal() {
                image2D alias = readOnlyImage;
                return alias;
            }

            image2D chooseParamLocal(image2D img) {
                image2D alias = img;
                return alias;
            }

            uimage2D chooseCounterLocal(uimage2D counters[2], int slot) {
                uimage2D alias = counters[slot];
                return alias;
            }

            compute {
                void main(ivec2 pixel, int slot) {
                    vec4 blockedGlobalRead = imageLoad(chooseWriteLocal(), pixel);
                    imageStore(chooseReadLocal(), pixel, blockedGlobalRead);
                    vec4 blockedParamRead =
                        imageLoad(chooseParamLocal(writeOnlyImage), pixel);
                    imageStore(
                        chooseParamLocal(readOnlyImage),
                        pixel,
                        blockedParamRead
                    );
                    uint blockedAtomic =
                        imageAtomicAdd(
                            chooseCounterLocal(readOnlyCounters, slot),
                            pixel,
                            1
                        );
                    vec4 allowedRead = imageLoad(chooseReadLocal(), pixel);
                    imageStore(chooseWriteLocal(), pixel, allowedRead);
                    ivec2 dims = imageSize(chooseWriteLocal());
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert "CglResourceQueryInfo writeOnlyImage_metadata = {};" in cuda_code
        assert (
            "float4 blockedGlobalRead = /* unsupported CUDA image access: "
            "imageLoad requires readable image resource on image2D */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float4 blockedParamRead = /* unsupported CUDA image access: "
            "imageLoad requires readable image resource on image2D */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "/* unsupported CUDA image access: imageStore requires writable "
            "image resource on image2D */ ((void)0);" in cuda_code
        )
        assert (
            "uint blockedAtomic = /* unsupported CUDA image atomic "
            "resource call: imageAtomicAdd requires readwrite image resource "
            "on uimage2D */ 0u;" in cuda_code
        )
        assert (
            "float4 allowedRead = surf2Dread<float4>"
            "(chooseReadLocal(), pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert (
            "surf2Dwrite(allowedRead, chooseWriteLocal(), "
            "pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert (
            "int2 dims = cgl_imageSize_image2D(writeOnlyImage_metadata);" in cuda_code
        )
        assert "imageLoad(" not in cuda_code
        assert "imageStore(" not in cuda_code
        assert "imageAtomicAdd(" not in cuda_code

    def test_image_access_returned_chains_and_ternaries_emit_cuda_diagnostics(self):
        source_code = """
        shader ImageAccessReturnedChains {
            readonly image2D readOnlyA @rgba16f;
            readonly image2D readOnlyB @rgba16f;
            writeonly image2D writeOnlyA @rgba16f;
            writeonly image2D writeOnlyB @rgba16f;

            image2D chooseWrite(bool useA) {
                return useA ? writeOnlyA : writeOnlyB;
            }

            image2D chainWrite(bool useA) {
                return chooseWrite(useA);
            }

            image2D chooseRead(bool useA) {
                return useA ? readOnlyA : readOnlyB;
            }

            image2D chainRead(bool useA) {
                return chooseRead(useA);
            }

            image2D chooseMixed(bool useA) {
                return useA ? readOnlyA : writeOnlyA;
            }

            int nextFlag() {
                return 1;
            }

            compute {
                void main(bool useA, ivec2 pixel) {
                    vec4 blockedChainRead =
                        imageLoad(chainWrite(useA), pixel);
                    imageStore(chainRead(useA), pixel, blockedChainRead);
                    vec4 mixedRead = imageLoad(chooseMixed(useA), pixel);
                    vec4 unsafeBlockedRead =
                        imageLoad(chainWrite(nextFlag() == 1), pixel);
                    imageStore(
                        chainRead(nextFlag() == 1),
                        pixel,
                        unsafeBlockedRead
                    );
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert (
            "float4 blockedChainRead = /* unsupported CUDA image access: "
            "imageLoad requires readable image resource on image2D */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float4 unsafeBlockedRead = /* unsupported CUDA image access: "
            "imageLoad requires readable image resource on image2D */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "/* unsupported CUDA image access: imageStore requires writable "
            "image resource on image2D */ ((void)0);" in cuda_code
        )
        assert (
            "float4 mixedRead = surf2Dread<float4>"
            "(chooseMixed(useA), pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert "surf2Dread<float4>(chainWrite" not in cuda_code
        assert "surf2Dwrite(blockedChainRead, chainRead" not in cuda_code
        assert "imageLoad(" not in cuda_code
        assert "imageStore(" not in cuda_code

    def test_image_access_returned_array_elements_emit_cuda_diagnostics(self):
        source_code = """
        shader ImageAccessReturnedArrayElements {
            readonly image2D readImages @rgba16f[4];
            writeonly image2D writeImages @rgba16f[4];
            readonly uimage2D readCounters @r32ui[4];

            image2D chooseWriteGlobal(int slot) {
                return writeImages[slot + 1];
            }

            image2D chooseReadGlobal(int slot) {
                return readImages[slot];
            }

            image2D chooseParamLocal(image2D imgs[4], int slot, int offset) {
                image2D alias = imgs[slot + offset];
                return alias;
            }

            uimage2D chooseCounterLocal(uimage2D counters[4], int slot, int offset) {
                uimage2D alias = counters[slot + offset];
                return alias;
            }

            image2D chooseWriteChain(int slot) {
                return chooseParamLocal(writeImages, slot, 1);
            }

            int nextSlot() {
                return 1;
            }

            compute {
                void main(ivec2 pixel, int slot, int offset) {
                    vec4 blockedGlobalRead =
                        imageLoad(chooseWriteGlobal(slot), pixel);
                    imageStore(chooseReadGlobal(slot), pixel, blockedGlobalRead);
                    vec4 blockedParamRead =
                        imageLoad(
                            chooseParamLocal(writeImages, slot, offset),
                            pixel
                        );
                    imageStore(
                        chooseParamLocal(readImages, slot, offset),
                        pixel,
                        blockedParamRead
                    );
                    vec4 blockedChainRead =
                        imageLoad(chooseWriteChain(slot), pixel);
                    vec4 unsafeBlockedRead =
                        imageLoad(
                            chooseParamLocal(writeImages, nextSlot(), offset),
                            pixel
                        );
                    imageStore(
                        chooseParamLocal(readImages, slot++, offset),
                        pixel,
                        unsafeBlockedRead
                    );
                    uint blockedAtomic =
                        imageAtomicAdd(
                            chooseCounterLocal(readCounters, nextSlot(), offset),
                            pixel,
                            1
                        );
                    vec4 allowedRead =
                        imageLoad(chooseParamLocal(readImages, slot, offset), pixel);
                    imageStore(
                        chooseParamLocal(writeImages, slot, offset),
                        pixel,
                        allowedRead
                    );
                    ivec2 unsafeDims =
                        imageSize(
                            chooseParamLocal(writeImages, nextSlot(), offset)
                        );
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert "CglResourceQueryInfo writeImages_metadata[4] = {};" in cuda_code
        assert (
            "float4 blockedGlobalRead = /* unsupported CUDA image access: "
            "imageLoad requires readable image resource on image2D */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float4 blockedParamRead = /* unsupported CUDA image access: "
            "imageLoad requires readable image resource on image2D */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float4 blockedChainRead = /* unsupported CUDA image access: "
            "imageLoad requires readable image resource on image2D */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float4 unsafeBlockedRead = /* unsupported CUDA image access: "
            "imageLoad requires readable image resource on image2D */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert cuda_code.count("imageStore requires writable image resource") == 3
        assert (
            "uint blockedAtomic = /* unsupported CUDA image atomic resource call: "
            "imageAtomicAdd requires readwrite image resource on uimage2D */ 0u;"
            in cuda_code
        )
        assert (
            "float4 allowedRead = surf2Dread<float4>"
            "(chooseParamLocal(readImages, slot, offset), "
            "pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert (
            "surf2Dwrite(allowedRead, chooseParamLocal(writeImages, slot, offset), "
            "pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert (
            "int2 unsafeDims = /* unsupported CUDA resource query: "
            "imageSize metadata unavailable on image2D */ make_int2(0, 0);" in cuda_code
        )
        assert "surf2Dread<float4>(chooseWriteGlobal" not in cuda_code
        assert "surf2Dread<float4>(chooseParamLocal(writeImages" not in cuda_code
        assert "surf2Dread<float4>(chooseWriteChain" not in cuda_code
        assert "surf2Dwrite(blockedGlobalRead, chooseReadGlobal" not in cuda_code
        forbidden_readonly_store = (
            "surf2Dwrite(blockedParamRead, chooseParamLocal(readImages"
        )
        assert forbidden_readonly_store not in cuda_code
        assert "writeImages_metadata[(nextSlot() + offset)]" not in cuda_code
        assert "writeImages_metadata[nextSlot()]" not in cuda_code
        assert "readImages_metadata[(slot++ + offset)]" not in cuda_code
        assert "imageLoad(" not in cuda_code
        assert "imageStore(" not in cuda_code
        assert "imageAtomicAdd(" not in cuda_code

    def test_image_access_returned_struct_member_arrays_emit_cuda_diagnostics(self):
        source_code = """
        struct CounterBundle {
            uimage2D writeCounters[4] @access(read_write) @r32ui;
            readonly uimage2D readCounters[4] @r32ui;
        };

        shader ImageAccessReturnedStructMemberArrays {
            uimage2D globalCounters @access(read_write) @r32ui[4];

            uimage2D chooseMemberWrite(CounterBundle bundle, int slot) {
                return bundle.writeCounters[slot];
            }

            uimage2D chooseMemberRead(CounterBundle bundle, int slot) {
                return bundle.readCounters[slot];
            }

            uimage2D chooseMemberReadLocal(CounterBundle bundle, int slot) {
                uimage2D alias = bundle.readCounters[slot];
                return alias;
            }

            uimage2D chooseMemberReadChain(CounterBundle bundle, int slot) {
                return chooseMemberRead(bundle, slot);
            }

            uimage2D chooseMemberReadBranch(
                CounterBundle bundle,
                int slot,
                bool useNext
            ) {
                return useNext
                    ? bundle.readCounters[slot]
                    : bundle.readCounters[slot + 1];
            }

            uimage2D chooseGlobal(int slot) {
                return globalCounters[slot];
            }

            compute {
                void main(
                    CounterBundle bundle,
                    ivec2 pixel,
                    int slot,
                    bool useNext,
                    uint expected,
                    uint replacement
                ) {
                    uint writeMember =
                        imageAtomicAdd(chooseMemberWrite(bundle, slot), pixel, 1);
                    uint readMemberAdd =
                        imageAtomicAdd(chooseMemberRead(bundle, slot), pixel, 1);
                    uint readMemberCas =
                        imageAtomicCompSwap(
                            chooseMemberRead(bundle, slot),
                            pixel,
                            expected,
                            replacement
                        );
                    uint readMemberLocal =
                        imageAtomicAdd(
                            chooseMemberReadLocal(bundle, slot),
                            pixel,
                            1
                        );
                    uint readMemberChain =
                        imageAtomicCompSwap(
                            chooseMemberReadChain(bundle, slot),
                            pixel,
                            expected,
                            replacement
                        );
                    uint readMemberBranch =
                        imageAtomicAdd(
                            chooseMemberReadBranch(bundle, slot, useNext),
                            pixel,
                            1
                        );
                    uint writeGlobal =
                        imageAtomicCompSwap(
                            chooseGlobal(slot),
                            pixel,
                            expected,
                            replacement
                        );
                    ivec2 readMemberDims =
                        imageSize(chooseMemberRead(bundle, slot));
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert (
            "uint writeMember = /* unsupported CUDA image atomic resource call: "
            "imageAtomicAdd on uimage2D */ 0u;" in cuda_code
        )
        assert (
            "uint writeGlobal = /* unsupported CUDA image atomic resource call: "
            "imageAtomicCompSwap on uimage2D */ 0u;" in cuda_code
        )
        assert (
            "uint readMemberAdd = /* unsupported CUDA image atomic resource call: "
            "imageAtomicAdd requires readwrite image resource on uimage2D */ 0u;"
            in cuda_code
        )
        assert (
            "uint readMemberCas = /* unsupported CUDA image atomic resource call: "
            "imageAtomicCompSwap requires readwrite image resource on uimage2D */ "
            "0u;" in cuda_code
        )
        assert (
            "uint readMemberLocal = /* unsupported CUDA image atomic resource call: "
            "imageAtomicAdd requires readwrite image resource on uimage2D */ 0u;"
            in cuda_code
        )
        assert (
            "uint readMemberChain = /* unsupported CUDA image atomic resource call: "
            "imageAtomicCompSwap requires readwrite image resource on uimage2D */ "
            "0u;" in cuda_code
        )
        assert (
            "uint readMemberBranch = /* unsupported CUDA image atomic resource "
            "call: imageAtomicAdd requires readwrite image resource on uimage2D */ "
            "0u;" in cuda_code
        )
        assert (
            "int2 readMemberDims = cgl_imageSize_uimage2D"
            "(bundle.readCounters_metadata[slot]);" in cuda_code
        )
        assert "imageAtomicAdd(" not in cuda_code
        assert "imageAtomicCompSwap(" not in cuda_code

    def test_image_access_returned_struct_objects_emit_cuda_diagnostics(self):
        source_code = """
        struct CounterBundle {
            readonly image2D readImage @rgba16f;
            writeonly image2D writeImage @rgba16f;
            readonly uimage2D readCounters[4] @r32ui;
            writeonly uimage2D writeCounters[4] @r32ui;
            uimage2D rwCounters[4] @access(read_write) @r32ui;
        };

        shader ImageAccessReturnedStructObjects {
            CounterBundle globalBundle;

            CounterBundle chooseParamBundle(CounterBundle bundle) {
                return bundle;
            }

            CounterBundle chooseGlobalBundle() {
                return globalBundle;
            }

            uimage2D chooseMixedMember(
                CounterBundle bundle,
                bool useRead,
                int slot
            ) {
                return useRead
                    ? bundle.readCounters[slot]
                    : bundle.rwCounters[slot];
            }

            uimage2D chooseSameReadMember(
                CounterBundle left,
                CounterBundle right,
                bool useLeft,
                int slot
            ) {
                return useLeft
                    ? left.readCounters[slot]
                    : right.readCounters[slot];
            }

            compute {
                void main(
                    CounterBundle bundle,
                    ivec2 pixel,
                    int slot,
                    bool useRead,
                    uint expected,
                    uint replacement
                ) {
                    uint returnedParamAdd =
                        imageAtomicAdd(
                            chooseParamBundle(bundle).readCounters[slot],
                            pixel,
                            1
                        );
                    uint returnedGlobalCas =
                        imageAtomicCompSwap(
                            chooseGlobalBundle().readCounters[slot],
                            pixel,
                            expected,
                            replacement
                        );
                    uint mixedAtomic =
                        imageAtomicAdd(
                            chooseMixedMember(bundle, useRead, slot),
                            pixel,
                            1
                        );
                    uint sameReadAtomic =
                        imageAtomicAdd(
                            chooseSameReadMember(
                                bundle,
                                globalBundle,
                                useRead,
                                slot
                            ),
                            pixel,
                            1
                        );
                    vec4 blockedLoad =
                        imageLoad(chooseParamBundle(bundle).writeImage, pixel);
                    imageStore(
                        chooseGlobalBundle().readImage,
                        pixel,
                        blockedLoad
                    );
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert (
            "uint returnedParamAdd = /* unsupported CUDA image atomic resource "
            "call: imageAtomicAdd requires readwrite image resource on uimage2D */ "
            "0u;" in cuda_code
        )
        assert (
            "uint returnedGlobalCas = /* unsupported CUDA image atomic resource "
            "call: imageAtomicCompSwap requires readwrite image resource on "
            "uimage2D */ 0u;" in cuda_code
        )
        assert (
            "uint mixedAtomic = /* unsupported CUDA image atomic resource call: "
            "imageAtomicAdd on uimage2D */ 0u;" in cuda_code
        )
        assert (
            "uint sameReadAtomic = /* unsupported CUDA image atomic resource "
            "call: imageAtomicAdd requires readwrite image resource on uimage2D */ "
            "0u;" in cuda_code
        )
        assert (
            "float4 blockedLoad = /* unsupported CUDA image access: imageLoad "
            "requires readable image resource on image2D */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "/* unsupported CUDA image access: imageStore requires writable "
            "image resource on image2D */ ((void)0);" in cuda_code
        )
        assert "imageAtomicAdd(" not in cuda_code
        assert "imageAtomicCompSwap(" not in cuda_code
        assert "imageLoad(" not in cuda_code
        assert "imageStore(" not in cuda_code

    def test_sampled_resource_struct_members_emit_cuda_calls_and_queries(
        self,
    ):
        """Test CUDA handles resource calls and queries through struct members."""
        source_code = """
        struct TextureBundle {
            sampler2d tex;
            sampler2dms msTex;
            sampler2d textures[2];
            image2D images[2];
        };

        shader ResourceMembers {
            void sampleBundle(
                TextureBundle bundle,
                vec2 uv,
                ivec2 pixel,
                int slot
            ) {
                vec4 sampled = texture(bundle.tex, uv);
                vec4 sampledLod = textureLod(bundle.tex, uv, 1.0f);
                vec4 sampledElement = texture(bundle.textures[slot], uv);
                vec4 msSample = texture(bundle.msTex, uv);
                ivec2 dims = textureSize(bundle.tex, 0);
                int samples = textureSamples(bundle.msTex);
                int levels = textureQueryLevels(bundle.tex);
                ivec2 imageDims = imageSize(bundle.images[slot]);
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert "float4 sampled = tex2D<float4>(bundle.tex, uv.x, uv.y);" in cuda_code
        assert (
            "float4 sampledLod = tex2DLod<float4>(bundle.tex, uv.x, uv.y, 1.0f);"
            in cuda_code
        )
        assert (
            "float4 sampledElement = tex2D<float4>(bundle.textures[slot], uv.x, uv.y);"
            in cuda_code
        )
        assert (
            "float4 msSample = /* unsupported CUDA multisample resource call: "
            "texture on sampler2DMS */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "int2 dims = cgl_textureSize_sampler2D(bundle.tex_metadata, 0);"
            in cuda_code
        )
        assert (
            "int samples = cgl_textureSamples_sampler2DMS(bundle.msTex_metadata);"
            in cuda_code
        )
        assert (
            "int levels = cgl_textureQueryLevels_sampler2D(bundle.tex_metadata);"
            in cuda_code
        )
        assert (
            "int2 imageDims = cgl_imageSize_image2D"
            "(bundle.images_metadata[slot]);" in cuda_code
        )
        assert "texture(" not in cuda_code
        assert "textureLod(" not in cuda_code
        assert "textureSize(" not in cuda_code
        assert "textureSamples(" not in cuda_code
        assert "textureQueryLevels(" not in cuda_code
        assert "imageSize(" not in cuda_code

    def test_texture_coordinate_shapes_emit_cuda_helpers_or_diagnostics(self):
        source_code = """
        shader TextureCoordinateShapes {
            sampler1d lineTex;
            sampler1darray lineLayers;
            sampler2d tex;
            sampler2darray layers;
            sampler3d volume;
            samplercube cubeTex;
            samplercubearray cubeLayers;
            Texture2D<float4> typedTex;

            void sampleShapes(
                float u,
                vec2 uv,
                vec3 uvw,
                vec4 uvqw,
                float du,
                vec2 ddx2,
                vec2 ddy2,
                vec3 ddx3,
                vec3 ddy3,
                vec4 ddx4,
                vec4 ddy4
            ) {
                vec4 line = texture(lineTex, u);
                vec4 lineLod = textureLod(lineTex, u, 1.0f);
                vec4 lineGrad = textureGrad(lineTex, u, du, du);
                vec4 lineLayer = texture(lineLayers, uv);
                vec4 color = texture(tex, uv);
                vec4 typedColor = texture(typedTex, uv);
                vec4 colorLod = textureLod(tex, uv, 1.0f);
                vec4 colorGrad = textureGrad(tex, uv, ddx2, ddy2);
                vec4 layer = texture(layers, uvw);
                vec4 layerLod = textureLod(layers, uvw, 1.0f);
                vec4 layerGrad = textureGrad(layers, uvw, ddx2, ddy2);
                vec4 volumeColor = texture(volume, uvw);
                vec4 volumeLod = textureLod(volume, uvw, 1.0f);
                vec4 volumeGrad = textureGrad(volume, uvw, ddx3, ddy3);
                vec4 cube = texture(cubeTex, uvw);
                vec4 cubeLod = textureLod(cubeTex, uvw, 1.0f);
                vec4 cubeGrad = textureGrad(cubeTex, uvw, ddx3, ddy3);
                vec4 cubeLayer = texture(cubeLayers, uvqw);
                vec4 cubeLayerLod = textureLod(cubeLayers, uvqw, 1.0f);
                vec4 cubeLayerGrad = textureGrad(cubeLayers, uvqw, ddx4, ddy4);
                vec4 badLine = texture(lineTex, uv);
                vec4 badLineLayer = texture(lineLayers, u);
                vec4 badTex = texture(tex, u);
                vec4 badLayer = texture(layers, uv);
                vec4 badVolume = texture(volume, uv);
                vec4 badCube = texture(cubeTex, uv);
                vec4 badCubeArray = texture(cubeLayers, uvw);
                vec4 badTexLod = textureLod(tex, u, 1.0f);
                vec4 badTexGrad = textureGrad(tex, u, ddx2, ddy2);
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert "float4 line = tex1D<float4>(lineTex, u);" in cuda_code
        assert "float4 lineLod = tex1DLod<float4>(lineTex, u, 1.0f);" in cuda_code
        assert "float4 lineGrad = tex1DGrad<float4>(lineTex, u, du, du);" in cuda_code
        assert (
            "float4 lineLayer = tex1DLayered<float4>(lineLayers, uv.x, uv.y);"
            in cuda_code
        )
        assert "float4 color = tex2D<float4>(tex, uv.x, uv.y);" in cuda_code
        assert "float4 typedColor = tex2D<float4>(typedTex, uv.x, uv.y);" in cuda_code
        assert "float4 colorLod = tex2DLod<float4>(tex, uv.x, uv.y, 1.0f);" in cuda_code
        assert (
            "float4 colorGrad = tex2DGrad<float4>(tex, uv.x, uv.y, ddx2, ddy2);"
            in cuda_code
        )
        assert (
            "float4 layer = tex2DLayered<float4>"
            "(layers, uvw.x, uvw.y, uvw.z);" in cuda_code
        )
        assert (
            "float4 layerLod = tex2DLayeredLod<float4>"
            "(layers, uvw.x, uvw.y, uvw.z, 1.0f);" in cuda_code
        )
        assert (
            "float4 layerGrad = tex2DLayeredGrad<float4>"
            "(layers, uvw.x, uvw.y, uvw.z, ddx2, ddy2);" in cuda_code
        )
        assert (
            "float4 volumeColor = tex3D<float4>(volume, uvw.x, uvw.y, uvw.z);"
            in cuda_code
        )
        assert (
            "float4 volumeLod = tex3DLod<float4>(volume, uvw.x, uvw.y, uvw.z, 1.0f);"
            in cuda_code
        )
        assert (
            "float4 volumeGrad = tex3DGrad<float4>"
            "(volume, uvw.x, uvw.y, uvw.z, "
            "make_float4(ddx3.x, ddx3.y, ddx3.z, 0.0f), "
            "make_float4(ddy3.x, ddy3.y, ddy3.z, 0.0f));" in cuda_code
        )
        assert (
            "float4 cube = texCubemap<float4>(cubeTex, uvw.x, uvw.y, uvw.z);"
            in cuda_code
        )
        assert (
            "float4 cubeLod = texCubemapLod<float4>(cubeTex, uvw.x, uvw.y, uvw.z, 1.0f);"
            in cuda_code
        )
        assert (
            "float4 cubeGrad = texCubemapGrad<float4>"
            "(cubeTex, uvw.x, uvw.y, uvw.z, "
            "make_float4(ddx3.x, ddx3.y, ddx3.z, 0.0f), "
            "make_float4(ddy3.x, ddy3.y, ddy3.z, 0.0f));" in cuda_code
        )
        assert (
            "float4 cubeLayer = texCubemapLayered<float4>"
            "(cubeLayers, uvqw.x, uvqw.y, uvqw.z, uvqw.w);" in cuda_code
        )
        assert (
            "float4 cubeLayerLod = texCubemapLayeredLod<float4>"
            "(cubeLayers, uvqw.x, uvqw.y, uvqw.z, uvqw.w, 1.0f);" in cuda_code
        )
        assert (
            "float4 cubeLayerGrad = texCubemapLayeredGrad<float4>"
            "(cubeLayers, uvqw.x, uvqw.y, uvqw.z, uvqw.w, ddx4, ddy4);" in cuda_code
        )
        for name, func_name, texture_type in (
            ("badLine", "texture", "sampler1D"),
            ("badLineLayer", "texture", "sampler1DArray"),
            ("badTex", "texture", "sampler2D"),
            ("badLayer", "texture", "sampler2DArray"),
            ("badVolume", "texture", "sampler3D"),
            ("badCube", "texture", "samplerCube"),
            ("badCubeArray", "texture", "samplerCubeArray"),
            ("badTexLod", "textureLod", "sampler2D"),
            ("badTexGrad", "textureGrad", "sampler2D"),
        ):
            assert (
                f"float4 {name} = /* unsupported CUDA sampled resource call: "
                f"{func_name} coordinate rank on {texture_type} */ "
                "make_float4(0.0f, 0.0f, 0.0f, 0.0f);"
            ) in cuda_code
        assert "tex1D<float4>(lineTex, uv)" not in cuda_code
        assert "tex1DLayered<float4>(lineLayers, u." not in cuda_code
        assert "tex2D<float4>(tex, u." not in cuda_code
        assert "tex2DLayered<float4>(layers, uv.x, uv.y, uv.z)" not in cuda_code
        assert "tex3D<float4>(volume, uv.x, uv.y, uv.z)" not in cuda_code
        assert "texCubemap<float4>(cubeTex, uv.x, uv.y, uv.z)" not in cuda_code
        assert (
            "texCubemapLayered<float4>(cubeLayers, uvw.x, uvw.y, uvw.z, uvw.w)"
            not in cuda_code
        )
        assert "texture(" not in cuda_code
        assert "textureLod(" not in cuda_code
        assert "textureGrad(" not in cuda_code

    def test_integer_sampled_texture_resources_emit_typed_cuda_calls(self):
        source_code = """
        shader IntegerSampledTextures {
            isampler2d signedTex;
            usampler2d unsignedTex;

            void sample(vec2 uv, ivec2 pixel) {
                ivec4 signedColor = texture(signedTex, uv);
                uvec4 unsignedColor = textureLod(unsignedTex, uv, 1.0f);
                ivec4 signedFetch = texelFetch(signedTex, pixel, 0);
                uvec4 unsignedFetch = texelFetchOffset(unsignedTex, pixel, 0, pixel);
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "cudaTextureObject_t signedTex;" in cuda_code
        assert "cudaTextureObject_t unsignedTex;" in cuda_code
        assert "int4 signedColor = tex2D<int4>(signedTex, uv.x, uv.y);" in cuda_code
        assert (
            "uint4 unsignedColor = tex2DLod<uint4>(unsignedTex, uv.x, uv.y, 1.0f);"
            in cuda_code
        )
        assert (
            "int4 signedFetch = tex2D<int4>(signedTex, pixel.x, pixel.y);" in cuda_code
        )
        assert (
            "uint4 unsignedFetch = tex2D<uint4>"
            "(unsignedTex, (pixel.x + pixel.x), (pixel.y + pixel.y));" in cuda_code
        )
        assert "texture(signedTex" not in cuda_code
        assert "textureLod(unsignedTex" not in cuda_code
        assert "texelFetch(signedTex" not in cuda_code

    def test_texture_grad_derivative_shapes_emit_cuda_helpers_or_diagnostics(self):
        source_code = """
        shader TextureGradientShapes {
            sampler1d lineTex;
            sampler1darray lineLayers;
            sampler2d tex;
            sampler2darray layers;
            sampler3d volume;
            samplercube cubeTex;
            samplercubearray cubeLayers;
            Texture3D<float4> typedVolume;

            void sampleGradients(
                float u,
                vec2 uv,
                vec3 uvw,
                vec4 uvqw,
                float du,
                vec2 ddx2,
                vec2 ddy2,
                vec3 ddx3,
                vec3 ddy3,
                vec4 ddx4,
                vec4 ddy4
            ) {
                vec4 validLine = textureGrad(lineTex, u, du, du);
                vec4 validLineLayer = textureGrad(lineLayers, uv, du, du);
                vec4 validTex = textureGrad(tex, uv, ddx2, ddy2);
                vec4 validLayer = textureGrad(layers, uvw, ddx2, ddy2);
                vec4 validVolume = textureGrad(volume, uvw, ddx3, ddy3);
                vec4 validTypedVolume = textureGrad(typedVolume, uvw, ddx3, ddy3);
                vec4 validCube3 = textureGrad(cubeTex, uvw, ddx3, ddy3);
                vec4 validCube4 = textureGrad(cubeTex, uvw, ddx4, ddy4);
                vec4 validCubeLayer3 = textureGrad(cubeLayers, uvqw, ddx3, ddy3);
                vec4 validCubeLayer4 = textureGrad(cubeLayers, uvqw, ddx4, ddy4);
                vec4 badLineVec = textureGrad(lineTex, u, ddx2, ddy2);
                vec4 badLineLayerVec = textureGrad(lineLayers, uv, ddx2, ddy2);
                vec4 badTexScalar = textureGrad(tex, uv, du, du);
                vec4 badLayerVec3 = textureGrad(layers, uvw, ddx3, ddy3);
                vec4 badVolumeVec2 = textureGrad(volume, uvw, ddx2, ddy2);
                vec4 badCubeVec2 = textureGrad(cubeTex, uvw, ddx2, ddy2);
                vec4 badCubeLayerScalar = textureGrad(cubeLayers, uvqw, du, du);
                vec4 badMixed = textureGrad(tex, uv, ddx2, du);
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert "float4 validLine = tex1DGrad<float4>(lineTex, u, du, du);" in cuda_code
        assert (
            "float4 validLineLayer = tex1DLayeredGrad<float4>"
            "(lineLayers, uv.x, uv.y, du, du);" in cuda_code
        )
        assert (
            "float4 validTex = tex2DGrad<float4>(tex, uv.x, uv.y, ddx2, ddy2);"
            in cuda_code
        )
        assert (
            "float4 validLayer = tex2DLayeredGrad<float4>"
            "(layers, uvw.x, uvw.y, uvw.z, ddx2, ddy2);" in cuda_code
        )
        assert (
            "float4 validVolume = tex3DGrad<float4>"
            "(volume, uvw.x, uvw.y, uvw.z, "
            "make_float4(ddx3.x, ddx3.y, ddx3.z, 0.0f), "
            "make_float4(ddy3.x, ddy3.y, ddy3.z, 0.0f));" in cuda_code
        )
        assert (
            "float4 validTypedVolume = tex3DGrad<float4>"
            "(typedVolume, uvw.x, uvw.y, uvw.z, "
            "make_float4(ddx3.x, ddx3.y, ddx3.z, 0.0f), "
            "make_float4(ddy3.x, ddy3.y, ddy3.z, 0.0f));" in cuda_code
        )
        assert (
            "float4 validCube3 = texCubemapGrad<float4>"
            "(cubeTex, uvw.x, uvw.y, uvw.z, "
            "make_float4(ddx3.x, ddx3.y, ddx3.z, 0.0f), "
            "make_float4(ddy3.x, ddy3.y, ddy3.z, 0.0f));" in cuda_code
        )
        assert (
            "float4 validCube4 = texCubemapGrad<float4>"
            "(cubeTex, uvw.x, uvw.y, uvw.z, ddx4, ddy4);" in cuda_code
        )
        assert (
            "float4 validCubeLayer3 = texCubemapLayeredGrad<float4>"
            "(cubeLayers, uvqw.x, uvqw.y, uvqw.z, uvqw.w, "
            "make_float4(ddx3.x, ddx3.y, ddx3.z, 0.0f), "
            "make_float4(ddy3.x, ddy3.y, ddy3.z, 0.0f));" in cuda_code
        )
        assert (
            "float4 validCubeLayer4 = texCubemapLayeredGrad<float4>"
            "(cubeLayers, uvqw.x, uvqw.y, uvqw.z, uvqw.w, ddx4, ddy4);" in cuda_code
        )
        for name, texture_type in (
            ("badLineVec", "sampler1D"),
            ("badLineLayerVec", "sampler1DArray"),
            ("badTexScalar", "sampler2D"),
            ("badLayerVec3", "sampler2DArray"),
            ("badVolumeVec2", "sampler3D"),
            ("badCubeVec2", "samplerCube"),
            ("badCubeLayerScalar", "samplerCubeArray"),
            ("badMixed", "sampler2D"),
        ):
            assert (
                f"float4 {name} = /* unsupported CUDA sampled resource call: "
                f"textureGrad derivative rank on {texture_type} */ "
                "make_float4(0.0f, 0.0f, 0.0f, 0.0f);"
            ) in cuda_code
        assert "tex1DGrad<float4>(lineTex, u, ddx2, ddy2)" not in cuda_code
        assert (
            "tex1DLayeredGrad<float4>(lineLayers, uv.x, uv.y, ddx2, ddy2)"
            not in cuda_code
        )
        assert "tex2DGrad<float4>(tex, uv.x, uv.y, du, du)" not in cuda_code
        assert (
            "tex2DLayeredGrad<float4>(layers, uvw.x, uvw.y, uvw.z, ddx3, ddy3)"
            not in cuda_code
        )
        assert (
            "tex3DGrad<float4>(volume, uvw.x, uvw.y, uvw.z, ddx2, ddy2)"
            not in cuda_code
        )
        assert (
            "texCubemapGrad<float4>(cubeTex, uvw.x, uvw.y, uvw.z, ddx2, ddy2)"
            not in cuda_code
        )
        assert (
            "texCubemapLayeredGrad<float4>(cubeLayers, uvqw.x, uvqw.y, uvqw.z, uvqw.w, du, du)"
            not in cuda_code
        )
        assert "textureGrad(" not in cuda_code

    def test_texel_fetch_coordinate_shapes_emit_cuda_helpers_or_diagnostics(self):
        source_code = """
        shader TexelFetchShapes {
            sampler1d lineTex;
            sampler1darray lineLayers;
            sampler2d tex;
            sampler2darray layers;
            sampler3d volume;
            samplercube cubeTex;
            samplercubearray cubeLayers;
            sampler2dshadow shadowTex;
            sampler querySampler;
            image2D colorImage;
            Texture3D<float4> typedVolume;

            void fetchShapes(int x, ivec2 pixel, ivec3 voxel, ivec4 cubeLayerTexel) {
                vec4 fetchedLine = texelFetch(lineTex, x, 0);
                vec4 fetchedLineLayer = texelFetch(lineLayers, pixel, 0);
                vec4 fetched = texelFetch(tex, pixel, 0);
                vec4 fetchedExplicit = texelFetch(tex, querySampler, pixel, 0);
                vec4 fetchedExplicitOffset = texelFetchOffset(
                    tex,
                    querySampler,
                    pixel,
                    0,
                    pixel
                );
                vec4 fetchedLayer = texelFetch(layers, voxel, 0);
                vec4 fetchedVolume = texelFetch(volume, voxel, 0);
                vec4 typedFetchedVolume = texelFetch(typedVolume, voxel, 0);
                vec4 badLine = texelFetch(lineTex, pixel, 0);
                vec4 badLineLayer = texelFetch(lineLayers, x, 0);
                vec4 badTex = texelFetch(tex, x, 0);
                vec4 badVolume = texelFetch(volume, pixel, 0);
                vec4 badCube = texelFetch(cubeTex, voxel, 0);
                vec4 badCubeArray = texelFetch(cubeLayers, cubeLayerTexel, 0);
                vec4 badImage = texelFetch(colorImage, pixel, 0);
                float badShadow = texelFetch(shadowTex, pixel, 0);
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert "cudaTextureObject_t lineTex;" in cuda_code
        assert "cudaTextureObject_t lineLayers;" in cuda_code
        assert "cudaTextureObject_t tex;" in cuda_code
        assert "cudaTextureObject_t layers;" in cuda_code
        assert "cudaTextureObject_t volume;" in cuda_code
        assert "cudaTextureObject_t typedVolume;" in cuda_code
        assert "float4 fetchedLine = tex1Dfetch<float4>(lineTex, x);" in cuda_code
        assert (
            "float4 fetchedLineLayer = tex1DLayered<float4>"
            "(lineLayers, pixel.x, pixel.y);" in cuda_code
        )
        assert "float4 fetched = tex2D<float4>(tex, pixel.x, pixel.y);" in cuda_code
        assert (
            "float4 fetchedExplicit = tex2D<float4>(tex, pixel.x, pixel.y);"
            in cuda_code
        )
        assert (
            "float4 fetchedExplicitOffset = tex2D<float4>"
            "(tex, (pixel.x + pixel.x), (pixel.y + pixel.y));" in cuda_code
        )
        assert (
            "float4 fetchedLayer = tex2DLayered<float4>"
            "(layers, voxel.x, voxel.y, voxel.z);" in cuda_code
        )
        assert (
            "float4 fetchedVolume = tex3D<float4>(volume, voxel.x, voxel.y, voxel.z);"
            in cuda_code
        )
        assert (
            "float4 typedFetchedVolume = tex3D<float4>"
            "(typedVolume, voxel.x, voxel.y, voxel.z);" in cuda_code
        )
        assert (
            "float4 badLine = /* unsupported CUDA sampled resource call: "
            "texelFetch coordinate rank on sampler1D */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float4 badLineLayer = /* unsupported CUDA sampled resource call: "
            "texelFetch coordinate rank on sampler1DArray */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float4 badTex = /* unsupported CUDA sampled resource call: "
            "texelFetch coordinate rank on sampler2D */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float4 badVolume = /* unsupported CUDA sampled resource call: "
            "texelFetch coordinate rank on sampler3D */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        for name, texture_type in (
            ("badCube", "samplerCube"),
            ("badCubeArray", "samplerCubeArray"),
            ("badImage", "image2D"),
        ):
            assert (
                f"float4 {name} = /* unsupported CUDA sampled resource call: "
                f"texelFetch on {texture_type} */ "
                "make_float4(0.0f, 0.0f, 0.0f, 0.0f);"
            ) in cuda_code
        assert (
            "float badShadow = /* unsupported CUDA shadow resource call: "
            "texelFetch on sampler2DShadow */ 0.0f;" in cuda_code
        )
        assert "tex1Dfetch<float4>(lineTex, pixel)" not in cuda_code
        assert "tex1DLayered<float4>(lineLayers, x." not in cuda_code
        assert "tex2D<float4>(tex, x." not in cuda_code
        assert "querySampler.x" not in cuda_code
        assert "tex3D<float4>(volume, pixel.x, pixel.y, pixel.z)" not in cuda_code
        assert "texelFetch(" not in cuda_code

    def test_nested_resource_arrays_emit_cuda_texture_and_surface_calls(self):
        source_code = """
        shader Resources {
            sampler2d textureGrid[2][3];
            sampler2darray layerGrid[2][2];
            sampler2dms msGrid[2][2];
            image2D imageGrid[2][4];
            uimage2D counterGrid[2][2];

            void processNested(
                sampler2d paramTextures[2][3],
                image2D paramImages[2][4],
                int layer,
                int slot,
                vec2 uv,
                vec3 uvLayer,
                ivec2 pixel,
                ivec3 pixelLayer,
                int sampleIndex
            ) {
                vec4 sampled = texture(textureGrid[layer][slot], uv);
                vec4 sampledLayer = texture(layerGrid[layer][slot], uvLayer);
                vec4 mip = textureLod(textureGrid[layer][slot], uv, 1.0f);
                vec4 grad = textureGrad(textureGrid[layer][slot], uv, uv, uv);
                vec4 sampledParam = texture(paramTextures[layer][slot], uv);
                vec4 gathered = textureGather(textureGrid[layer][slot], uv, 1);
                vec4 fetched = texelFetch(textureGrid[layer][slot], pixel, 0);
                vec4 fetchedLayer = texelFetch(layerGrid[layer][slot], pixelLayer, 0);
                vec4 fetchedMs = texelFetch(msGrid[layer][slot], pixel, sampleIndex);
                vec4 color = imageLoad(imageGrid[layer][slot], pixel);
                vec4 colorParam = imageLoad(paramImages[layer][slot], pixel);
                imageStore(imageGrid[layer][slot], pixel, color);
                uint count = imageLoad(counterGrid[layer][slot], pixel);
                imageStore(counterGrid[layer][slot], pixel, count);
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code, _ = cuda_partial_output(codegen.generate, ast)

        assert "cudaTextureObject_t textureGrid[2][3];" in cuda_code
        assert "cudaTextureObject_t layerGrid[2][2];" in cuda_code
        assert "cudaTextureObject_t msGrid[2][2];" in cuda_code
        assert "cudaSurfaceObject_t imageGrid[2][4];" in cuda_code
        assert "cudaSurfaceObject_t counterGrid[2][2];" in cuda_code
        assert (
            "__device__ void processNested("
            "cudaTextureObject_t paramTextures[2][3], "
            "cudaSurfaceObject_t paramImages[2][4], int layer, int slot, "
            "float2 uv, float3 uvLayer, int2 pixel, int3 pixelLayer, "
            "int sampleIndex)" in cuda_code
        )
        assert (
            "float4 sampled = tex2D<float4>(textureGrid[layer][slot], uv.x, uv.y);"
            in cuda_code
        )
        assert (
            "float4 sampledLayer = tex2DLayered<float4>"
            "(layerGrid[layer][slot], uvLayer.x, uvLayer.y, uvLayer.z);" in cuda_code
        )
        assert (
            "float4 mip = tex2DLod<float4>(textureGrid[layer][slot], uv.x, uv.y, 1.0f);"
            in cuda_code
        )
        assert (
            "float4 grad = tex2DGrad<float4>(textureGrid[layer][slot], uv.x, uv.y, uv, uv);"
            in cuda_code
        )
        assert (
            "float4 sampledParam = tex2D<float4>(paramTextures[layer][slot], uv.x, uv.y);"
            in cuda_code
        )
        assert (
            "float4 gathered = tex2Dgather<float4>"
            "(textureGrid[layer][slot], uv.x, uv.y, 1);" in cuda_code
        )
        assert (
            "float4 fetched = tex2D<float4>(textureGrid[layer][slot], pixel.x, pixel.y);"
            in cuda_code
        )
        assert (
            "float4 fetchedLayer = tex2DLayered<float4>"
            "(layerGrid[layer][slot], pixelLayer.x, pixelLayer.y, pixelLayer.z);"
            in cuda_code
        )
        assert (
            "float4 fetchedMs = /* unsupported CUDA multisample resource call: "
            "texelFetch on sampler2DMS */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float4 color = surf2Dread<float4>"
            "(imageGrid[layer][slot], pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert (
            "float4 colorParam = surf2Dread<float4>"
            "(paramImages[layer][slot], pixel.x * sizeof(float4), pixel.y);"
            in cuda_code
        )
        assert (
            "surf2Dwrite(color, imageGrid[layer][slot], "
            "pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert (
            "uint count = surf2Dread<uint>"
            "(counterGrid[layer][slot], pixel.x * sizeof(uint), pixel.y);" in cuda_code
        )
        assert (
            "surf2Dwrite(count, counterGrid[layer][slot], "
            "pixel.x * sizeof(uint), pixel.y);" in cuda_code
        )
        assert "texture(" not in cuda_code
        assert "textureLod(" not in cuda_code
        assert "textureGrad(" not in cuda_code
        assert "textureGather(" not in cuda_code
        assert "texelFetch(" not in cuda_code
        assert "imageLoad(" not in cuda_code
        assert "imageStore(" not in cuda_code
        assert "CglResourceQueryInfo" not in cuda_code

    def test_dynamic_resource_array_params_emit_cuda_pointer_shapes(self):
        source_code = """
        shader Resources {
            sampler2d textures[4];
            sampler2darray layerTextures[3];
            image2D images[4];
            uimage2D counters[4];
            sampler2d textureGrid[2][3];
            image2D imageGrid[2][3];

            void useDynamic(
                sampler2d dynTextures[],
                sampler2darray dynLayers[],
                image2D dynImages[],
                uimage2D dynCounters[],
                int i,
                vec2 uv,
                vec3 uvLayer,
                ivec2 pixel
            ) {
                vec4 sampled = texture(dynTextures[i], uv);
                vec4 layered = texture(dynLayers[i], uvLayer);
                vec4 fetched = texelFetch(dynTextures[i], pixel, 0);
                vec4 color = imageLoad(dynImages[i], pixel);
                imageStore(dynImages[i], pixel, color);
                uint count = imageLoad(dynCounters[i], pixel);
                imageStore(dynCounters[i], pixel, count);
            }

            void useDynamicGrid(
                sampler2d dynGrid[][3],
                image2D dynGridImages[][3],
                int layer,
                int slot,
                vec2 uv,
                ivec2 pixel
            ) {
                vec4 sampled = texture(dynGrid[layer][slot], uv);
                vec4 color = imageLoad(dynGridImages[layer][slot], pixel);
                imageStore(dynGridImages[layer][slot], pixel, color);
            }

            void callDynamic(
                int i,
                int layer,
                int slot,
                vec2 uv,
                vec3 uvLayer,
                ivec2 pixel
            ) {
                useDynamic(textures, layerTextures, images, counters, i, uv, uvLayer, pixel);
                useDynamicGrid(textureGrid, imageGrid, layer, slot, uv, pixel);
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert (
            "__device__ void useDynamic(cudaTextureObject_t* dynTextures, "
            "cudaTextureObject_t* dynLayers, cudaSurfaceObject_t* dynImages, "
            "cudaSurfaceObject_t* dynCounters, int i, float2 uv, "
            "float3 uvLayer, int2 pixel)" in cuda_code
        )
        assert (
            "__device__ void useDynamicGrid("
            "cudaTextureObject_t (*dynGrid)[3], "
            "cudaSurfaceObject_t (*dynGridImages)[3], int layer, int slot, "
            "float2 uv, int2 pixel)" in cuda_code
        )
        assert (
            "float4 sampled = tex2D<float4>(dynTextures[i], uv.x, uv.y);" in cuda_code
        )
        assert (
            "float4 layered = tex2DLayered<float4>"
            "(dynLayers[i], uvLayer.x, uvLayer.y, uvLayer.z);" in cuda_code
        )
        assert (
            "float4 fetched = tex2D<float4>(dynTextures[i], pixel.x, pixel.y);"
            in cuda_code
        )
        assert (
            "float4 color = surf2Dread<float4>"
            "(dynImages[i], pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert (
            "surf2Dwrite(color, dynImages[i], pixel.x * sizeof(float4), pixel.y);"
            in cuda_code
        )
        assert (
            "uint count = surf2Dread<uint>"
            "(dynCounters[i], pixel.x * sizeof(uint), pixel.y);" in cuda_code
        )
        assert (
            "surf2Dwrite(count, dynCounters[i], pixel.x * sizeof(uint), pixel.y);"
            in cuda_code
        )
        assert (
            "float4 sampled = tex2D<float4>(dynGrid[layer][slot], uv.x, uv.y);"
            in cuda_code
        )
        assert (
            "float4 color = surf2Dread<float4>"
            "(dynGridImages[layer][slot], pixel.x * sizeof(float4), pixel.y);"
            in cuda_code
        )
        assert (
            "surf2Dwrite(color, dynGridImages[layer][slot], "
            "pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert "cudaTextureObject_t* dynGrid[3]" not in cuda_code
        assert "cudaSurfaceObject_t* dynGridImages[3]" not in cuda_code
        assert "texture(" not in cuda_code
        assert "texelFetch(" not in cuda_code
        assert "imageLoad(" not in cuda_code
        assert "imageStore(" not in cuda_code
        assert "CglResourceQueryInfo" not in cuda_code

    def test_resource_binding_metadata_comments_emit_cuda_bindings(self):
        source_code = """
        shader CudaResourceBindings {
            sampler2D colorMap @set(2) @binding(5);
            sampler linearSampler @binding(1);
            @binding(3) RWStructuredBuffer<int> counters[2];
            Texture2D hlslTexture @register(t7, space3);

            @binding(6)
            cbuffer Camera {
                float exposure;
            };

            image2D outImage;

            compute {
                void main() {}
            }
        }
        """

        cuda_code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

        assert (
            "// CrossGL resource metadata: name=colorMap kind=texture set=2 "
            "binding=5 binding_source=explicit" in cuda_code
        )
        assert (
            "// CrossGL resource metadata: name=linearSampler kind=sampler set=0 "
            "binding=1 binding_source=explicit" in cuda_code
        )
        assert (
            "// CrossGL resource metadata: name=counters kind=buffer set=0 "
            "binding=3 binding_source=explicit count=2" in cuda_code
        )
        assert (
            "// CrossGL resource metadata: name=hlslTexture kind=texture set=3 "
            "binding=7 binding_source=explicit register=t7,space3" in cuda_code
        )
        assert (
            "// CrossGL resource metadata: name=outImage kind=image set=0 "
            "binding=0 binding_source=automatic" in cuda_code
        )
        assert (
            "// CrossGL resource metadata: name=Camera kind=cbuffer set=0 "
            "binding=6 binding_source=explicit" in cuda_code
        )

    def test_sampler_descriptor_array_source_bindings_do_not_expand_cuda_ranges(self):
        source_code = """
        shader CudaSamplerDescriptorArrayBindings {
            sampler linearSamplers[2] @set(0) @binding(5);
            sampler shadowSamplers[2] @set(0) @binding(6);

            compute {
                void main() {}
            }
        }
        """

        cuda_code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

        assert (
            "// CrossGL resource metadata: name=linearSamplers kind=sampler set=0 "
            "binding=5 binding_source=explicit count=2" in cuda_code
        )
        assert (
            "// CrossGL resource metadata: name=shadowSamplers kind=sampler set=0 "
            "binding=6 binding_source=explicit count=2" in cuda_code
        )
        assert "cudaTextureObject_t linearSamplers[2];" in cuda_code
        assert "cudaTextureObject_t shadowSamplers[2];" in cuda_code

    def test_texture_and_image_descriptor_array_source_bindings_do_not_expand_cuda_ranges(
        self,
    ):
        source_code = """
        shader CudaTextureImageDescriptorArrayBindings {
            sampler2D colorTextures[2] @set(0) @binding(0);
            sampler2D normalTextures[2] @set(0) @binding(1);
            image2D colorImages[2] @rgba16f @set(0) @binding(2);
            uimage2D maskImages[2] @r32ui @set(0) @binding(3);

            compute {
                void main() {}
            }
        }
        """

        cuda_code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

        assert (
            "// CrossGL resource metadata: name=colorTextures kind=texture set=0 "
            "binding=0 binding_source=explicit count=2" in cuda_code
        )
        assert (
            "// CrossGL resource metadata: name=normalTextures kind=texture set=0 "
            "binding=1 binding_source=explicit count=2" in cuda_code
        )
        assert (
            "// CrossGL resource metadata: name=colorImages kind=image set=0 "
            "binding=2 binding_source=explicit count=2" in cuda_code
        )
        assert (
            "// CrossGL resource metadata: name=maskImages kind=image set=0 "
            "binding=3 binding_source=explicit count=2" in cuda_code
        )

    def test_texture_and_sampler_binding_namespaces_are_independent_for_cuda_codegen(
        self,
    ):
        """Test CUDA keeps texture and sampler binding namespaces independent."""
        source_code = """
        shader CudaSplitSamplerBindings {
            @binding(0) sampler2D colorMap;
            @binding(0) sampler linearSampler;
            @binding(1) sampler nearestSampler;

            compute {
                void main() {}
            }
        }
        """

        cuda_code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

        assert (
            "// CrossGL resource metadata: name=colorMap kind=texture set=0 "
            "binding=0 binding_source=explicit" in cuda_code
        )
        assert (
            "// CrossGL resource metadata: name=linearSampler kind=sampler set=0 "
            "binding=0 binding_source=explicit" in cuda_code
        )
        assert (
            "// CrossGL resource metadata: name=nearestSampler kind=sampler set=0 "
            "binding=1 binding_source=explicit" in cuda_code
        )

        duplicate_sampler_binding = """
        shader DuplicateCudaSamplerBindings {
            @binding(0) sampler firstSampler;
            @binding(0) sampler secondSampler;

            compute {
                void main() {}
            }
        }
        """

        with pytest.raises(ValueError, match="Conflicting CUDA resource binding"):
            CudaCodeGen().generate(
                Parser(Lexer(duplicate_sampler_binding).tokens).parse()
            )

    def test_duplicate_resource_bindings_are_rejected_for_cuda_codegen(self):
        duplicate_texture_binding = """
        shader DuplicateCudaTextureBindings {
            @binding(2) sampler2D firstTexture;
            @binding(2) sampler2D secondTexture;

            compute {
                void main() {}
            }
        }
        """

        with pytest.raises(ValueError, match="Conflicting CUDA resource binding"):
            CudaCodeGen().generate(
                Parser(Lexer(duplicate_texture_binding).tokens).parse()
            )

        overlapping_buffer_range = """
        shader DuplicateCudaBufferBindings {
            @binding(3) RWStructuredBuffer<int> counters[2];
            @binding(4)
            cbuffer Camera {
                float exposure;
            };

            compute {
                void main() {}
            }
        }
        """

        with pytest.raises(ValueError, match="Conflicting CUDA resource binding"):
            CudaCodeGen().generate(
                Parser(Lexer(overlapping_buffer_range).tokens).parse()
            )

        overlapping_native_sampler_range = """
        shader DuplicateCudaNativeSamplerRange {
            @sampler(5) sampler linearSamplers[2];
            @sampler(6) sampler shadowSamplers[2];

            compute {
                void main() {}
            }
        }
        """

        with pytest.raises(ValueError, match="Conflicting CUDA resource binding"):
            CudaCodeGen().generate(
                Parser(Lexer(overlapping_native_sampler_range).tokens).parse()
            )

    def test_typed_hlsl_dynamic_resource_arrays_emit_cuda_shapes_and_metadata(self):
        source_code = """
        shader TypedDynamicCUDA {
            Texture2D<float4> textures[4];
            Texture2DArray<float4> layerTextures[3];
            RWTexture2D<float4> images[4];
            RWTexture2D<uint> counters[4];
            Texture2D<float4> textureGrid[2][3];
            RWTexture2D<float4> imageGrid[2][3];

            void useDynamic(
                Texture2D<float4> dynTextures[],
                Texture2DArray<float4> dynLayers[],
                RWTexture2D<float4> dynImages[],
                RWTexture2D<uint> dynCounters[],
                int i,
                vec2 uv,
                vec3 uvLayer,
                ivec2 pixel
            ) {
                vec4 sampled = texture(dynTextures[i], uv);
                vec4 layered = texture(dynLayers[i], uvLayer);
                ivec2 dynSize = textureSize(dynTextures[i], 0);
                int dynLevels = textureQueryLevels(dynTextures[i]);
                vec4 fetched = texelFetch(dynTextures[i], pixel, 0);
                vec4 color = imageLoad(dynImages[i], pixel);
                imageStore(dynImages[i], pixel, color);
                uint count = imageLoad(dynCounters[i], pixel);
                imageStore(dynCounters[i], pixel, count);
            }

            void useDynamicGrid(
                Texture2D<float4> dynGrid[][3],
                RWTexture2D<float4> dynGridImages[][3],
                int layer,
                int slot,
                vec2 uv,
                ivec2 pixel
            ) {
                vec4 sampled = texture(dynGrid[layer][slot], uv);
                ivec2 gridSize = textureSize(dynGrid[layer][slot], 0);
                vec4 color = imageLoad(dynGridImages[layer][slot], pixel);
                imageStore(dynGridImages[layer][slot], pixel, color);
            }

            void callDynamic(
                int i,
                int layer,
                int slot,
                vec2 uv,
                vec3 uvLayer,
                ivec2 pixel
            ) {
                useDynamic(
                    textures,
                    layerTextures,
                    images,
                    counters,
                    i,
                    uv,
                    uvLayer,
                    pixel
                );
                useDynamicGrid(textureGrid, imageGrid, layer, slot, uv, pixel);
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "struct CglResourceQueryInfo" in cuda_code
        assert "cudaTextureObject_t textures[4];" in cuda_code
        assert "CglResourceQueryInfo textures_metadata[4] = {};" in cuda_code
        assert "cudaTextureObject_t layerTextures[3];" in cuda_code
        assert "cudaSurfaceObject_t images[4];" in cuda_code
        assert "cudaSurfaceObject_t counters[4];" in cuda_code
        assert "cudaTextureObject_t textureGrid[2][3];" in cuda_code
        assert "CglResourceQueryInfo textureGrid_metadata[2][3] = {};" in cuda_code
        assert "cudaSurfaceObject_t imageGrid[2][3];" in cuda_code
        assert (
            "__device__ void useDynamic(cudaTextureObject_t* dynTextures, "
            "CglResourceQueryInfo* dynTextures_metadata, "
            "cudaTextureObject_t* dynLayers, cudaSurfaceObject_t* dynImages, "
            "cudaSurfaceObject_t* dynCounters, int i, float2 uv, "
            "float3 uvLayer, int2 pixel)" in cuda_code
        )
        assert (
            "__device__ void useDynamicGrid("
            "cudaTextureObject_t (*dynGrid)[3], "
            "CglResourceQueryInfo (*dynGrid_metadata)[3], "
            "cudaSurfaceObject_t (*dynGridImages)[3], int layer, int slot, "
            "float2 uv, int2 pixel)" in cuda_code
        )
        assert (
            "float4 sampled = tex2D<float4>(dynTextures[i], uv.x, uv.y);" in cuda_code
        )
        assert (
            "float4 layered = tex2DLayered<float4>"
            "(dynLayers[i], uvLayer.x, uvLayer.y, uvLayer.z);" in cuda_code
        )
        assert (
            "int2 dynSize = cgl_textureSize_sampler2D"
            "(dynTextures_metadata[i], 0);" in cuda_code
        )
        assert (
            "int dynLevels = cgl_textureQueryLevels_sampler2D"
            "(dynTextures_metadata[i]);" in cuda_code
        )
        assert (
            "float4 fetched = tex2D<float4>(dynTextures[i], pixel.x, pixel.y);"
            in cuda_code
        )
        assert (
            "float4 color = surf2Dread<float4>"
            "(dynImages[i], pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert (
            "surf2Dwrite(color, dynImages[i], pixel.x * sizeof(float4), pixel.y);"
            in cuda_code
        )
        assert (
            "uint count = surf2Dread<uint>"
            "(dynCounters[i], pixel.x * sizeof(uint), pixel.y);" in cuda_code
        )
        assert (
            "surf2Dwrite(count, dynCounters[i], pixel.x * sizeof(uint), pixel.y);"
            in cuda_code
        )
        assert (
            "float4 sampled = tex2D<float4>(dynGrid[layer][slot], uv.x, uv.y);"
            in cuda_code
        )
        assert (
            "int2 gridSize = cgl_textureSize_sampler2D"
            "(dynGrid_metadata[layer][slot], 0);" in cuda_code
        )
        assert (
            "float4 color = surf2Dread<float4>"
            "(dynGridImages[layer][slot], pixel.x * sizeof(float4), pixel.y);"
            in cuda_code
        )
        assert (
            "surf2Dwrite(color, dynGridImages[layer][slot], "
            "pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert (
            "useDynamic(textures, textures_metadata, layerTextures, images, "
            "counters, i, uv, uvLayer, pixel);" in cuda_code
        )
        assert (
            "useDynamicGrid(textureGrid, textureGrid_metadata, imageGrid, "
            "layer, slot, uv, pixel);" in cuda_code
        )
        assert "layerTextures_metadata" not in cuda_code
        assert "images_metadata" not in cuda_code
        assert "counters_metadata" not in cuda_code
        assert "imageGrid_metadata" not in cuda_code
        assert "Texture2D<" not in cuda_code
        assert "Texture2DArray<" not in cuda_code
        assert "RWTexture2D<" not in cuda_code
        assert "texture(" not in cuda_code
        assert "textureSize(" not in cuda_code
        assert "textureQueryLevels(" not in cuda_code
        assert "texelFetch(" not in cuda_code
        assert "imageLoad(" not in cuda_code
        assert "imageStore(" not in cuda_code

    def test_typed_hlsl_writable_resource_arrays_forward_cuda_image_metadata(self):
        source_code = """
        shader TypedWritableArrayQueriesCUDA {
            RWTexture2D<float4> imageGrid[2][3];
            RWTexture2D<uint> counterGrid[2][2];

            vec4 leafImage(
                RWTexture2D<float4> dynImages[][3],
                int layer,
                int slot,
                ivec2 pixel
            ) {
                vec4 color = imageLoad(dynImages[layer][slot], pixel);
                imageStore(dynImages[layer][slot], pixel, color);
                return color;
            }

            uint leafCounter(
                RWTexture2D<uint> dynCounters[][2],
                int layer,
                int slot,
                ivec2 pixel
            ) {
                uint count = imageLoad(dynCounters[layer][slot], pixel);
                imageStore(dynCounters[layer][slot], pixel, count);
                return count;
            }

            void leafQuery(
                RWTexture2D<float4> dynImages[][3],
                RWTexture2D<float4> fixedImages[3],
                RWTexture2D<uint> dynCounters[][2],
                int layer,
                int slot,
                int counterSlot
            ) {
                ivec2 dynamicImageSize = imageSize(dynImages[layer][slot]);
                ivec2 fixedImageSize = imageSize(fixedImages[slot]);
                ivec2 counterSize = imageSize(dynCounters[layer][counterSlot]);
            }

            void forwardQuery(
                RWTexture2D<float4> dynImages[][3],
                RWTexture2D<float4> fixedImages[3],
                RWTexture2D<uint> dynCounters[][2],
                int layer,
                int slot,
                int counterSlot
            ) {
                leafQuery(
                    dynImages,
                    fixedImages,
                    dynCounters,
                    layer,
                    slot,
                    counterSlot
                );
            }

            compute {
                void main() {
                    ivec2 pixel = ivec2(0, 0);
                    vec4 color = leafImage(imageGrid, 1, 2, pixel);
                    uint count = leafCounter(counterGrid, 1, 1, pixel);
                    forwardQuery(imageGrid, imageGrid[1], counterGrid, 1, 2, 1);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "struct CglResourceQueryInfo" in cuda_code
        assert "cudaSurfaceObject_t imageGrid[2][3];" in cuda_code
        assert "CglResourceQueryInfo imageGrid_metadata[2][3] = {};" in cuda_code
        assert "cudaSurfaceObject_t counterGrid[2][2];" in cuda_code
        assert "CglResourceQueryInfo counterGrid_metadata[2][2] = {};" in cuda_code
        assert (
            "__device__ float4 leafImage(cudaSurfaceObject_t (*dynImages)[3], "
            "int layer, int slot, int2 pixel)" in cuda_code
        )
        assert (
            "__device__ uint leafCounter(cudaSurfaceObject_t (*dynCounters)[2], "
            "int layer, int slot, int2 pixel)" in cuda_code
        )
        assert (
            "__device__ void leafQuery(cudaSurfaceObject_t (*dynImages)[3], "
            "CglResourceQueryInfo (*dynImages_metadata)[3], "
            "cudaSurfaceObject_t fixedImages[3], "
            "CglResourceQueryInfo fixedImages_metadata[3], "
            "cudaSurfaceObject_t (*dynCounters)[2], "
            "CglResourceQueryInfo (*dynCounters_metadata)[2], "
            "int layer, int slot, int counterSlot)" in cuda_code
        )
        assert (
            "__device__ void forwardQuery(cudaSurfaceObject_t (*dynImages)[3], "
            "CglResourceQueryInfo (*dynImages_metadata)[3], "
            "cudaSurfaceObject_t fixedImages[3], "
            "CglResourceQueryInfo fixedImages_metadata[3], "
            "cudaSurfaceObject_t (*dynCounters)[2], "
            "CglResourceQueryInfo (*dynCounters_metadata)[2], "
            "int layer, int slot, int counterSlot)" in cuda_code
        )
        assert (
            "float4 color = surf2Dread<float4>"
            "(dynImages[layer][slot], pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert (
            "surf2Dwrite(color, dynImages[layer][slot], "
            "pixel.x * sizeof(float4), pixel.y);" in cuda_code
        )
        assert (
            "uint count = surf2Dread<uint>"
            "(dynCounters[layer][slot], pixel.x * sizeof(uint), pixel.y);" in cuda_code
        )
        assert (
            "surf2Dwrite(count, dynCounters[layer][slot], "
            "pixel.x * sizeof(uint), pixel.y);" in cuda_code
        )
        assert (
            "int2 dynamicImageSize = cgl_imageSize_image2D"
            "(dynImages_metadata[layer][slot]);" in cuda_code
        )
        assert (
            "int2 fixedImageSize = cgl_imageSize_image2D"
            "(fixedImages_metadata[slot]);" in cuda_code
        )
        assert (
            "int2 counterSize = cgl_imageSize_uimage2D"
            "(dynCounters_metadata[layer][counterSlot]);" in cuda_code
        )
        assert "float4 color = leafImage(imageGrid, 1, 2, pixel);" in cuda_code
        assert "uint count = leafCounter(counterGrid, 1, 1, pixel);" in cuda_code
        assert (
            "forwardQuery(imageGrid, imageGrid_metadata, imageGrid[1], "
            "imageGrid_metadata[1], counterGrid, counterGrid_metadata, 1, 2, 1);"
            in cuda_code
        )
        assert "leafImage(imageGrid, imageGrid_metadata" not in cuda_code
        assert "leafCounter(counterGrid, counterGrid_metadata" not in cuda_code
        assert "RWTexture2D<" not in cuda_code
        assert "imageSize(" not in cuda_code
        assert "imageLoad(" not in cuda_code
        assert "imageStore(" not in cuda_code

    def test_forwarded_dynamic_resource_arrays_emit_cuda_metadata_arguments(self):
        source_code = """
        shader Resources {
            sampler2d textureGrid[2][3];
            image2D imageGrid @rgba16f[2][3];
            uimage2D counterGrid @r32ui[2][2];

            vec4 leafSample(sampler2d dynGrid[][3], int layer, int slot, vec2 uv) {
                return texture(dynGrid[layer][slot], uv);
            }

            vec4 forwardSample(sampler2d dynGrid[][3], int layer, int slot, vec2 uv) {
                return leafSample(dynGrid, layer, slot, uv);
            }

            vec4 leafImage(
                image2D dynImages[][3] @rgba16f,
                int layer,
                int slot,
                ivec2 pixel
            ) {
                vec4 color = imageLoad(dynImages[layer][slot], pixel);
                imageStore(dynImages[layer][slot], pixel, color);
                return color;
            }

            vec4 forwardImage(
                image2D dynImages[][3] @rgba16f,
                int layer,
                int slot,
                ivec2 pixel
            ) {
                return leafImage(dynImages, layer, slot, pixel);
            }

            uint leafCounter(
                uimage2D dynCounters[][2] @r32ui,
                int layer,
                int slot,
                ivec2 pixel
            ) {
                uint count = imageLoad(dynCounters[layer][slot], pixel);
                imageStore(dynCounters[layer][slot], pixel, count);
                return count;
            }

            uint forwardCounter(
                uimage2D dynCounters[][2] @r32ui,
                int layer,
                int slot,
                ivec2 pixel
            ) {
                return leafCounter(dynCounters, layer, slot, pixel);
            }

            void leafQuery(
                sampler2d dynGrid[][3],
                image2D dynImages[][3] @rgba16f,
                int layer,
                int slot
            ) {
                ivec2 texSize = textureSize(dynGrid[layer][slot], 0);
                ivec2 imageSizeValue = imageSize(dynImages[layer][slot]);
            }

            void forwardQuery(
                sampler2d dynGrid[][3],
                image2D dynImages[][3] @rgba16f,
                int layer,
                int slot
            ) {
                leafQuery(dynGrid, dynImages, layer, slot);
            }

            compute {
                void main() {
                    vec2 uv = vec2(0.5, 0.25);
                    ivec2 pixel = ivec2(0, 0);
                    vec4 sampled = forwardSample(textureGrid, 1, 2, uv);
                    vec4 color = forwardImage(imageGrid, 1, 2, pixel);
                    uint count = forwardCounter(counterGrid, 1, 1, pixel);
                    forwardQuery(textureGrid, imageGrid, 1, 2);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "CglResourceQueryInfo textureGrid_metadata[2][3] = {};" in cuda_code
        assert "CglResourceQueryInfo imageGrid_metadata[2][3] = {};" in cuda_code
        assert "counterGrid_metadata" not in cuda_code
        assert (
            "__device__ float4 leafSample("
            "cudaTextureObject_t (*dynGrid)[3], int layer, int slot, float2 uv)"
            in cuda_code
        )
        assert (
            "__device__ float4 forwardSample("
            "cudaTextureObject_t (*dynGrid)[3], int layer, int slot, float2 uv)"
            in cuda_code
        )
        assert "return leafSample(dynGrid, layer, slot, uv);" in cuda_code
        assert (
            "__device__ float4 leafImage(cudaSurfaceObject_t (*dynImages)[3], "
            "int layer, int slot, int2 pixel)" in cuda_code
        )
        assert "return leafImage(dynImages, layer, slot, pixel);" in cuda_code
        assert (
            "__device__ uint leafCounter(cudaSurfaceObject_t (*dynCounters)[2], "
            "int layer, int slot, int2 pixel)" in cuda_code
        )
        assert "return leafCounter(dynCounters, layer, slot, pixel);" in cuda_code
        assert (
            "__device__ void leafQuery(cudaTextureObject_t (*dynGrid)[3], "
            "CglResourceQueryInfo (*dynGrid_metadata)[3], "
            "cudaSurfaceObject_t (*dynImages)[3], "
            "CglResourceQueryInfo (*dynImages_metadata)[3], int layer, int slot)"
            in cuda_code
        )
        assert (
            "leafQuery(dynGrid, dynGrid_metadata, dynImages, "
            "dynImages_metadata, layer, slot);" in cuda_code
        )
        assert (
            "forwardQuery(textureGrid, textureGrid_metadata, imageGrid, "
            "imageGrid_metadata, 1, 2);" in cuda_code
        )
        assert "return tex2D<float4>(dynGrid[layer][slot], uv.x, uv.y);" in cuda_code
        assert (
            "float4 color = cgl_rgba16f_texel(surf2Dread<ushort4>"
            "(dynImages[layer][slot], pixel.x * sizeof(ushort4), pixel.y));"
            in cuda_code
        )
        assert (
            "uint count = surf2Dread<uint>"
            "(dynCounters[layer][slot], pixel.x * sizeof(uint), pixel.y);" in cuda_code
        )
        assert (
            "int2 texSize = cgl_textureSize_sampler2D"
            "(dynGrid_metadata[layer][slot], 0);" in cuda_code
        )
        assert (
            "int2 imageSizeValue = cgl_imageSize_image2D"
            "(dynImages_metadata[layer][slot]);" in cuda_code
        )
        assert "leafSample(dynGrid, dynGrid_metadata" not in cuda_code
        assert "leafImage(dynImages, dynImages_metadata" not in cuda_code
        assert "leafCounter(dynCounters, dynCounters_metadata" not in cuda_code
        assert "texture(" not in cuda_code
        assert "textureSize(" not in cuda_code
        assert "imageSize(" not in cuda_code
        assert "imageLoad(" not in cuda_code
        assert "imageStore(" not in cuda_code

    def test_mixed_fixed_dynamic_resource_arrays_emit_cuda_metadata_arguments(self):
        source_code = """
        shader Resources {
            sampler2d textureGrid[2][3];
            image2D imageGrid @rgba16f[2][3];

            void leafMixed(
                sampler2d dynamicGrid[][3],
                sampler2d fixedRow[3],
                image2D dynamicImages[][3] @rgba16f,
                image2D fixedImages[3] @rgba16f,
                int layer,
                int slot,
                vec2 uv,
                ivec2 pixel
            ) {
                vec4 dynamicSample = texture(dynamicGrid[layer][slot], uv);
                vec4 fixedSample = texture(fixedRow[slot], uv);
                vec4 dynamicColor = imageLoad(dynamicImages[layer][slot], pixel);
                vec4 fixedColor = imageLoad(fixedImages[slot], pixel);
                imageStore(dynamicImages[layer][slot], pixel, dynamicColor);
                imageStore(fixedImages[slot], pixel, fixedColor);
                ivec2 dynamicSize = textureSize(dynamicGrid[layer][slot], 0);
                ivec2 fixedSize = textureSize(fixedRow[slot], 0);
                ivec2 dynamicImageSize = imageSize(dynamicImages[layer][slot]);
                ivec2 fixedImageSize = imageSize(fixedImages[slot]);
            }

            void forwardMixed(
                sampler2d dynamicGrid[][3],
                sampler2d fixedRow[3],
                image2D dynamicImages[][3] @rgba16f,
                image2D fixedImages[3] @rgba16f,
                int layer,
                int slot,
                vec2 uv,
                ivec2 pixel
            ) {
                leafMixed(
                    dynamicGrid,
                    fixedRow,
                    dynamicImages,
                    fixedImages,
                    layer,
                    slot,
                    uv,
                    pixel
                );
            }

            compute {
                void main() {
                    vec2 uv = vec2(0.5, 0.25);
                    ivec2 pixel = ivec2(0, 0);
                    forwardMixed(
                        textureGrid,
                        textureGrid[1],
                        imageGrid,
                        imageGrid[1],
                        1,
                        2,
                        uv,
                        pixel
                    );
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "CglResourceQueryInfo textureGrid_metadata[2][3] = {};" in cuda_code
        assert "CglResourceQueryInfo imageGrid_metadata[2][3] = {};" in cuda_code
        assert (
            "__device__ void leafMixed(cudaTextureObject_t (*dynamicGrid)[3], "
            "CglResourceQueryInfo (*dynamicGrid_metadata)[3], "
            "cudaTextureObject_t fixedRow[3], "
            "CglResourceQueryInfo fixedRow_metadata[3], "
            "cudaSurfaceObject_t (*dynamicImages)[3], "
            "CglResourceQueryInfo (*dynamicImages_metadata)[3], "
            "cudaSurfaceObject_t fixedImages[3], "
            "CglResourceQueryInfo fixedImages_metadata[3], "
            "int layer, int slot, float2 uv, int2 pixel)" in cuda_code
        )
        assert (
            "leafMixed(dynamicGrid, dynamicGrid_metadata, fixedRow, "
            "fixedRow_metadata, dynamicImages, dynamicImages_metadata, "
            "fixedImages, fixedImages_metadata, layer, slot, uv, pixel);" in cuda_code
        )
        assert (
            "forwardMixed(textureGrid, textureGrid_metadata, textureGrid[1], "
            "textureGrid_metadata[1], imageGrid, imageGrid_metadata, imageGrid[1], "
            "imageGrid_metadata[1], 1, 2, uv, pixel);" in cuda_code
        )
        assert (
            "float4 dynamicSample = tex2D<float4>(dynamicGrid[layer][slot], uv.x, uv.y);"
            in cuda_code
        )
        assert (
            "float4 fixedSample = tex2D<float4>(fixedRow[slot], uv.x, uv.y);"
            in cuda_code
        )
        assert (
            "float4 dynamicColor = cgl_rgba16f_texel(surf2Dread<ushort4>"
            "(dynamicImages[layer][slot], pixel.x * sizeof(ushort4), pixel.y));"
            in cuda_code
        )
        assert (
            "float4 fixedColor = cgl_rgba16f_texel(surf2Dread<ushort4>"
            "(fixedImages[slot], pixel.x * sizeof(ushort4), pixel.y));" in cuda_code
        )
        assert (
            "int2 dynamicSize = cgl_textureSize_sampler2D"
            "(dynamicGrid_metadata[layer][slot], 0);" in cuda_code
        )
        assert (
            "int2 fixedSize = cgl_textureSize_sampler2D"
            "(fixedRow_metadata[slot], 0);" in cuda_code
        )
        assert (
            "int2 dynamicImageSize = cgl_imageSize_image2D"
            "(dynamicImages_metadata[layer][slot]);" in cuda_code
        )
        assert (
            "int2 fixedImageSize = cgl_imageSize_image2D"
            "(fixedImages_metadata[slot]);" in cuda_code
        )
        assert "texture(" not in cuda_code
        assert "textureSize(" not in cuda_code
        assert "imageSize(" not in cuda_code
        assert "imageLoad(" not in cuda_code
        assert "imageStore(" not in cuda_code

    def test_multihop_reordered_resource_arrays_emit_cuda_metadata_arguments(self):
        source_code = """
        shader Resources {
            sampler2d textureGrid[2][3];
            image2D imageGrid @rgba16f[2][3];

            void leafShuffle(
                sampler2d dynA[][3],
                image2D fixedImageRow[3] @rgba16f,
                sampler2d fixedTexRow[3],
                image2D dynImageGrid[][3] @rgba16f,
                sampler2d dynAlias[][3],
                int layer,
                int slot,
                vec2 uv,
                ivec2 pixel
            ) {
                vec4 sampledA = texture(dynA[layer][slot], uv);
                vec4 sampledFixed = texture(fixedTexRow[slot], uv);
                vec4 sampledAlias = texture(dynAlias[layer][slot], uv);
                vec4 dynamicColor = imageLoad(dynImageGrid[layer][slot], pixel);
                vec4 fixedColor = imageLoad(fixedImageRow[slot], pixel);
                imageStore(dynImageGrid[layer][slot], pixel, dynamicColor);
                imageStore(fixedImageRow[slot], pixel, fixedColor);
                ivec2 dynSize = textureSize(dynA[layer][slot], 0);
                ivec2 fixedTexSize = textureSize(fixedTexRow[slot], 0);
                ivec2 aliasSize = textureSize(dynAlias[layer][slot], 0);
                ivec2 dynamicImageSize = imageSize(dynImageGrid[layer][slot]);
                ivec2 fixedImageSize = imageSize(fixedImageRow[slot]);
            }

            void midForward(
                sampler2d firstDyn[][3],
                sampler2d firstFixed[3],
                image2D firstDynImages[][3] @rgba16f,
                image2D firstFixedImages[3] @rgba16f,
                int layer,
                int slot,
                vec2 uv,
                ivec2 pixel
            ) {
                leafShuffle(
                    firstDyn,
                    firstFixedImages,
                    firstFixed,
                    firstDynImages,
                    firstDyn,
                    layer,
                    slot,
                    uv,
                    pixel
                );
            }

            void topForward(
                sampler2d topFixedTex[3],
                image2D topDynImages[][3] @rgba16f,
                sampler2d topDynTex[][3],
                image2D topFixedImages[3] @rgba16f,
                int layer,
                int slot,
                vec2 uv,
                ivec2 pixel
            ) {
                midForward(
                    topDynTex,
                    topFixedTex,
                    topDynImages,
                    topFixedImages,
                    layer,
                    slot,
                    uv,
                    pixel
                );
            }

            compute {
                void main() {
                    vec2 uv = vec2(0.5, 0.25);
                    ivec2 pixel = ivec2(0, 0);
                    topForward(
                        textureGrid[1],
                        imageGrid,
                        textureGrid,
                        imageGrid[1],
                        1,
                        2,
                        uv,
                        pixel
                    );
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "CglResourceQueryInfo textureGrid_metadata[2][3] = {};" in cuda_code
        assert "CglResourceQueryInfo imageGrid_metadata[2][3] = {};" in cuda_code
        assert (
            "__device__ void leafShuffle(cudaTextureObject_t (*dynA)[3], "
            "CglResourceQueryInfo (*dynA_metadata)[3], "
            "cudaSurfaceObject_t fixedImageRow[3], "
            "CglResourceQueryInfo fixedImageRow_metadata[3], "
            "cudaTextureObject_t fixedTexRow[3], "
            "CglResourceQueryInfo fixedTexRow_metadata[3], "
            "cudaSurfaceObject_t (*dynImageGrid)[3], "
            "CglResourceQueryInfo (*dynImageGrid_metadata)[3], "
            "cudaTextureObject_t (*dynAlias)[3], "
            "CglResourceQueryInfo (*dynAlias_metadata)[3], "
            "int layer, int slot, float2 uv, int2 pixel)" in cuda_code
        )
        assert (
            "__device__ void midForward(cudaTextureObject_t (*firstDyn)[3], "
            "CglResourceQueryInfo (*firstDyn_metadata)[3], "
            "cudaTextureObject_t firstFixed[3], "
            "CglResourceQueryInfo firstFixed_metadata[3], "
            "cudaSurfaceObject_t (*firstDynImages)[3], "
            "CglResourceQueryInfo (*firstDynImages_metadata)[3], "
            "cudaSurfaceObject_t firstFixedImages[3], "
            "CglResourceQueryInfo firstFixedImages_metadata[3], "
            "int layer, int slot, float2 uv, int2 pixel)" in cuda_code
        )
        assert (
            "__device__ void topForward(cudaTextureObject_t topFixedTex[3], "
            "CglResourceQueryInfo topFixedTex_metadata[3], "
            "cudaSurfaceObject_t (*topDynImages)[3], "
            "CglResourceQueryInfo (*topDynImages_metadata)[3], "
            "cudaTextureObject_t (*topDynTex)[3], "
            "CglResourceQueryInfo (*topDynTex_metadata)[3], "
            "cudaSurfaceObject_t topFixedImages[3], "
            "CglResourceQueryInfo topFixedImages_metadata[3], "
            "int layer, int slot, float2 uv, int2 pixel)" in cuda_code
        )
        assert (
            "leafShuffle(firstDyn, firstDyn_metadata, firstFixedImages, "
            "firstFixedImages_metadata, firstFixed, firstFixed_metadata, "
            "firstDynImages, firstDynImages_metadata, firstDyn, "
            "firstDyn_metadata, layer, slot, uv, pixel);" in cuda_code
        )
        assert (
            "midForward(topDynTex, topDynTex_metadata, topFixedTex, "
            "topFixedTex_metadata, topDynImages, topDynImages_metadata, "
            "topFixedImages, topFixedImages_metadata, layer, slot, uv, pixel);"
            in cuda_code
        )
        assert (
            "topForward(textureGrid[1], textureGrid_metadata[1], imageGrid, "
            "imageGrid_metadata, textureGrid, textureGrid_metadata, imageGrid[1], "
            "imageGrid_metadata[1], 1, 2, uv, pixel);" in cuda_code
        )
        assert (
            "float4 sampledA = tex2D<float4>(dynA[layer][slot], uv.x, uv.y);"
            in cuda_code
        )
        assert (
            "float4 sampledFixed = tex2D<float4>(fixedTexRow[slot], uv.x, uv.y);"
            in cuda_code
        )
        assert (
            "float4 sampledAlias = tex2D<float4>(dynAlias[layer][slot], uv.x, uv.y);"
            in cuda_code
        )
        assert (
            "float4 dynamicColor = cgl_rgba16f_texel(surf2Dread<ushort4>"
            "(dynImageGrid[layer][slot], pixel.x * sizeof(ushort4), pixel.y));"
            in cuda_code
        )
        assert (
            "float4 fixedColor = cgl_rgba16f_texel(surf2Dread<ushort4>"
            "(fixedImageRow[slot], pixel.x * sizeof(ushort4), pixel.y));" in cuda_code
        )
        assert (
            "int2 dynSize = cgl_textureSize_sampler2D"
            "(dynA_metadata[layer][slot], 0);" in cuda_code
        )
        assert (
            "int2 fixedTexSize = cgl_textureSize_sampler2D"
            "(fixedTexRow_metadata[slot], 0);" in cuda_code
        )
        assert (
            "int2 aliasSize = cgl_textureSize_sampler2D"
            "(dynAlias_metadata[layer][slot], 0);" in cuda_code
        )
        assert (
            "int2 dynamicImageSize = cgl_imageSize_image2D"
            "(dynImageGrid_metadata[layer][slot]);" in cuda_code
        )
        assert (
            "int2 fixedImageSize = cgl_imageSize_image2D"
            "(fixedImageRow_metadata[slot]);" in cuda_code
        )
        assert "texture(" not in cuda_code
        assert "textureSize(" not in cuda_code
        assert "imageSize(" not in cuda_code
        assert "imageLoad(" not in cuda_code
        assert "imageStore(" not in cuda_code

    def test_resource_calls_in_control_flow_emit_cuda_metadata_arguments(self):
        source_code = """
        shader Resources {
            sampler2d textureGrid[2][3];
            image2D imageGrid @rgba16f[2][3];

            vec4 sampleDynamic(
                sampler2d dynTex[][3],
                image2D dynImages[][3] @rgba16f,
                int layer,
                int slot,
                vec2 uv,
                ivec2 pixel
            ) {
                vec4 sampled = texture(dynTex[layer][slot], uv);
                vec4 loaded = imageLoad(dynImages[layer][slot], pixel);
                ivec2 texSize = textureSize(dynTex[layer][slot], 0);
                ivec2 imageSizeValue = imageSize(dynImages[layer][slot]);
                return sampled + loaded;
            }

            vec4 sampleFixed(
                sampler2d fixedTex[3],
                image2D fixedImages[3] @rgba16f,
                int slot,
                vec2 uv,
                ivec2 pixel
            ) {
                vec4 sampled = texture(fixedTex[slot], uv);
                vec4 loaded = imageLoad(fixedImages[slot], pixel);
                ivec2 texSize = textureSize(fixedTex[slot], 0);
                ivec2 imageSizeValue = imageSize(fixedImages[slot]);
                return sampled + loaded;
            }

            vec4 chooseBranch(
                sampler2d dynTex[][3],
                sampler2d fixedTex[3],
                image2D dynImages[][3] @rgba16f,
                image2D fixedImages[3] @rgba16f,
                bool useFixed,
                int layer,
                int slot,
                vec2 uv,
                ivec2 pixel
            ) {
                vec4 result = sampleDynamic(dynTex, dynImages, layer, slot, uv, pixel);
                if (useFixed) {
                    result = sampleFixed(fixedTex, fixedImages, slot, uv, pixel);
                }
                return result;
            }

            vec4 chooseReturn(
                sampler2d dynTex[][3],
                sampler2d fixedTex[3],
                image2D dynImages[][3] @rgba16f,
                image2D fixedImages[3] @rgba16f,
                bool useFixed,
                int layer,
                int slot,
                vec2 uv,
                ivec2 pixel
            ) {
                if (useFixed) {
                    return sampleFixed(fixedTex, fixedImages, slot, uv, pixel);
                }
                return sampleDynamic(dynTex, dynImages, layer, slot, uv, pixel);
            }

            vec4 chooseTernary(
                sampler2d dynTex[][3],
                sampler2d fixedTex[3],
                image2D dynImages[][3] @rgba16f,
                image2D fixedImages[3] @rgba16f,
                bool useFixed,
                int layer,
                int slot,
                vec2 uv,
                ivec2 pixel
            ) {
                return useFixed
                    ? sampleFixed(fixedTex, fixedImages, slot, uv, pixel)
                    : sampleDynamic(dynTex, dynImages, layer, slot, uv, pixel);
            }

            compute {
                void main() {
                    vec2 uv = vec2(0.5, 0.25);
                    ivec2 pixel = ivec2(0, 0);
                    vec4 branchValue = chooseBranch(
                        textureGrid,
                        textureGrid[1],
                        imageGrid,
                        imageGrid[1],
                        true,
                        1,
                        2,
                        uv,
                        pixel
                    );
                    vec4 returnValue = chooseReturn(
                        textureGrid,
                        textureGrid[1],
                        imageGrid,
                        imageGrid[1],
                        false,
                        1,
                        2,
                        uv,
                        pixel
                    );
                    vec4 ternaryValue = chooseTernary(
                        textureGrid,
                        textureGrid[1],
                        imageGrid,
                        imageGrid[1],
                        true,
                        1,
                        2,
                        uv,
                        pixel
                    );
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert (
            "__device__ float4 chooseBranch(cudaTextureObject_t (*dynTex)[3], "
            "CglResourceQueryInfo (*dynTex_metadata)[3], "
            "cudaTextureObject_t fixedTex[3], "
            "CglResourceQueryInfo fixedTex_metadata[3], "
            "cudaSurfaceObject_t (*dynImages)[3], "
            "CglResourceQueryInfo (*dynImages_metadata)[3], "
            "cudaSurfaceObject_t fixedImages[3], "
            "CglResourceQueryInfo fixedImages_metadata[3], "
            "bool useFixed, int layer, int slot, float2 uv, int2 pixel)" in cuda_code
        )
        assert (
            "float4 result = sampleDynamic(dynTex, dynTex_metadata, "
            "dynImages, dynImages_metadata, layer, slot, uv, pixel);" in cuda_code
        )
        assert (
            "result = sampleFixed(fixedTex, fixedTex_metadata, fixedImages, "
            "fixedImages_metadata, slot, uv, pixel);" in cuda_code
        )
        assert (
            "return sampleFixed(fixedTex, fixedTex_metadata, fixedImages, "
            "fixedImages_metadata, slot, uv, pixel);" in cuda_code
        )
        assert (
            "return sampleDynamic(dynTex, dynTex_metadata, dynImages, "
            "dynImages_metadata, layer, slot, uv, pixel);" in cuda_code
        )
        assert (
            "return (useFixed ? sampleFixed(fixedTex, fixedTex_metadata, "
            "fixedImages, fixedImages_metadata, slot, uv, pixel) : "
            "sampleDynamic(dynTex, dynTex_metadata, dynImages, "
            "dynImages_metadata, layer, slot, uv, pixel));" in cuda_code
        )
        assert (
            "chooseBranch(textureGrid, textureGrid_metadata, textureGrid[1], "
            "textureGrid_metadata[1], imageGrid, imageGrid_metadata, imageGrid[1], "
            "imageGrid_metadata[1], true, 1, 2, uv, pixel);" in cuda_code
        )
        assert (
            "chooseTernary(textureGrid, textureGrid_metadata, textureGrid[1], "
            "textureGrid_metadata[1], imageGrid, imageGrid_metadata, imageGrid[1], "
            "imageGrid_metadata[1], true, 1, 2, uv, pixel);" in cuda_code
        )
        assert (
            "int2 texSize = cgl_textureSize_sampler2D"
            "(dynTex_metadata[layer][slot], 0);" in cuda_code
        )
        assert (
            "int2 imageSizeValue = cgl_imageSize_image2D"
            "(dynImages_metadata[layer][slot]);" in cuda_code
        )
        assert (
            "int2 texSize = cgl_textureSize_sampler2D(fixedTex_metadata[slot], 0);"
            in cuda_code
        )
        assert (
            "int2 imageSizeValue = cgl_imageSize_image2D(fixedImages_metadata[slot]);"
            in cuda_code
        )
        assert "texture(" not in cuda_code
        assert "textureSize(" not in cuda_code
        assert "imageSize(" not in cuda_code
        assert "imageLoad(" not in cuda_code

    def test_resource_calls_in_loops_emit_cuda_metadata_arguments(self):
        source_code = """
        shader Resources {
            sampler2d textureGrid[2][3];
            image2D imageGrid @rgba16f[2][3];

            vec4 sampleLoop(
                sampler2d dynTex[][3],
                sampler2d fixedTex[3],
                image2D dynImages[][3] @rgba16f,
                image2D fixedImages[3] @rgba16f,
                int layer,
                vec2 uv,
                ivec2 pixel
            ) {
                vec4 accum = vec4(0.0);
                for (int slot = 0; slot < 3; slot++) {
                    if (slot == 1) {
                        continue;
                    }
                    vec4 sampled = texture(dynTex[layer][slot], uv);
                    vec4 loaded = imageLoad(dynImages[layer][slot], pixel);
                    ivec2 texSize = textureSize(dynTex[layer][slot], 0);
                    ivec2 imageSizeValue = imageSize(dynImages[layer][slot]);
                    accum = accum + sampled + loaded;
                    if (slot == 2) {
                        break;
                    }
                }
                int fixedSlot = 0;
                while (fixedSlot < 3) {
                    accum = accum + texture(fixedTex[fixedSlot], uv);
                    accum = accum + imageLoad(fixedImages[fixedSlot], pixel);
                    ivec2 fixedTexSize = textureSize(fixedTex[fixedSlot], 0);
                    ivec2 fixedImageSize = imageSize(fixedImages[fixedSlot]);
                    fixedSlot++;
                }
                return accum;
            }

            compute {
                void main() {
                    vec2 uv = vec2(0.5, 0.25);
                    ivec2 pixel = ivec2(0, 0);
                    vec4 value = sampleLoop(
                        textureGrid,
                        textureGrid[1],
                        imageGrid,
                        imageGrid[1],
                        1,
                        uv,
                        pixel
                    );
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert (
            "__device__ float4 sampleLoop(cudaTextureObject_t (*dynTex)[3], "
            "CglResourceQueryInfo (*dynTex_metadata)[3], "
            "cudaTextureObject_t fixedTex[3], "
            "CglResourceQueryInfo fixedTex_metadata[3], "
            "cudaSurfaceObject_t (*dynImages)[3], "
            "CglResourceQueryInfo (*dynImages_metadata)[3], "
            "cudaSurfaceObject_t fixedImages[3], "
            "CglResourceQueryInfo fixedImages_metadata[3], "
            "int layer, float2 uv, int2 pixel)" in cuda_code
        )
        assert "for (int slot = 0; (slot < 3); slot++)" in cuda_code
        assert "continue;" in cuda_code
        assert "break;" in cuda_code
        assert "while ((fixedSlot < 3))" in cuda_code
        assert (
            "float4 sampled = tex2D<float4>(dynTex[layer][slot], uv.x, uv.y);"
            in cuda_code
        )
        assert (
            "float4 loaded = cgl_rgba16f_texel(surf2Dread<ushort4>"
            "(dynImages[layer][slot], pixel.x * sizeof(ushort4), pixel.y));"
            in cuda_code
        )
        assert (
            "int2 texSize = cgl_textureSize_sampler2D"
            "(dynTex_metadata[layer][slot], 0);" in cuda_code
        )
        assert (
            "int2 imageSizeValue = cgl_imageSize_image2D"
            "(dynImages_metadata[layer][slot]);" in cuda_code
        )
        assert (
            "__device__ inline float4 cgl_float4_add(float4 lhs, float4 rhs)"
            in cuda_code
        )
        assert (
            "accum = cgl_float4_add(accum, tex2D<float4>(fixedTex[fixedSlot], uv.x, uv.y));"
            in cuda_code
        )
        assert (
            "accum = cgl_float4_add(accum, cgl_rgba16f_texel(surf2Dread<ushort4>"
            "(fixedImages[fixedSlot], pixel.x * sizeof(ushort4), pixel.y)));"
            in cuda_code
        )
        assert (
            "int2 fixedTexSize = cgl_textureSize_sampler2D"
            "(fixedTex_metadata[fixedSlot], 0);" in cuda_code
        )
        assert (
            "int2 fixedImageSize = cgl_imageSize_image2D"
            "(fixedImages_metadata[fixedSlot]);" in cuda_code
        )
        assert (
            "sampleLoop(textureGrid, textureGrid_metadata, textureGrid[1], "
            "textureGrid_metadata[1], imageGrid, imageGrid_metadata, imageGrid[1], "
            "imageGrid_metadata[1], 1, uv, pixel);" in cuda_code
        )
        assert "texture(" not in cuda_code
        assert "textureSize(" not in cuda_code
        assert "imageSize(" not in cuda_code
        assert "imageLoad(" not in cuda_code

    def test_nested_loop_resource_indices_emit_cuda_metadata_arguments(self):
        source_code = """
        shader Resources {
            sampler2d textureGrid[2][3];
            image2D imageGrid @rgba16f[2][3];

            vec4 sampleNestedLoops(
                sampler2d dynTex[][3],
                image2D dynImages[][3] @rgba16f,
                vec2 uv,
                ivec2 pixel
            ) {
                vec4 accum = vec4(0.0);
                for (int layer = 0; layer < 2; layer++) {
                    if (layer == 1) {
                        break;
                    }
                    for (int slot = 0; slot < 3; slot++) {
                        if (slot == 1) {
                            continue;
                        }
                        vec4 sampled = texture(dynTex[layer][slot], uv);
                        vec4 loaded = imageLoad(dynImages[layer][slot], pixel);
                        imageStore(dynImages[layer][slot], pixel, loaded);
                        ivec2 texSize = textureSize(dynTex[layer][slot], 0);
                        ivec2 imageSizeValue = imageSize(dynImages[layer][slot]);
                        accum = accum + sampled + loaded;
                    }
                }
                return accum;
            }

            compute {
                void main() {
                    vec2 uv = vec2(0.5, 0.25);
                    ivec2 pixel = ivec2(0, 0);
                    vec4 value = sampleNestedLoops(textureGrid, imageGrid, uv, pixel);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert (
            "__device__ float4 sampleNestedLoops("
            "cudaTextureObject_t (*dynTex)[3], "
            "CglResourceQueryInfo (*dynTex_metadata)[3], "
            "cudaSurfaceObject_t (*dynImages)[3], "
            "CglResourceQueryInfo (*dynImages_metadata)[3], float2 uv, int2 pixel)"
            in cuda_code
        )
        assert "for (int layer = 0; (layer < 2); layer++)" in cuda_code
        assert "for (int slot = 0; (slot < 3); slot++)" in cuda_code
        assert "break;" in cuda_code
        assert "continue;" in cuda_code
        assert (
            "float4 sampled = tex2D<float4>(dynTex[layer][slot], uv.x, uv.y);"
            in cuda_code
        )
        assert (
            "float4 loaded = cgl_rgba16f_texel(surf2Dread<ushort4>"
            "(dynImages[layer][slot], pixel.x * sizeof(ushort4), pixel.y));"
            in cuda_code
        )
        assert (
            "surf2Dwrite(cgl_rgba16f_element(loaded), dynImages[layer][slot], "
            "pixel.x * sizeof(ushort4), pixel.y);" in cuda_code
        )
        assert (
            "int2 texSize = cgl_textureSize_sampler2D"
            "(dynTex_metadata[layer][slot], 0);" in cuda_code
        )
        assert (
            "int2 imageSizeValue = cgl_imageSize_image2D"
            "(dynImages_metadata[layer][slot]);" in cuda_code
        )
        assert (
            "sampleNestedLoops(textureGrid, textureGrid_metadata, imageGrid, "
            "imageGrid_metadata, uv, pixel);" in cuda_code
        )
        assert "texture(" not in cuda_code
        assert "textureSize(" not in cuda_code
        assert "imageSize(" not in cuda_code
        assert "imageLoad(" not in cuda_code
        assert "imageStore(" not in cuda_code

    def test_struct_and_scalar_params_preserve_cuda_metadata_argument_order(self):
        source_code = """
        struct SampleParams {
            vec2 uv;
            ivec2 pixel;
            int layer;
            int slot;
        };

        shader Resources {
            sampler2d textureGrid[2][3];
            image2D imageGrid @rgba16f[2][3];

            vec4 samplePacked(
                sampler2d dynTex[][3],
                SampleParams params,
                image2D dynImages[][3] @rgba16f,
                float weight,
                sampler2d fixedTex[3],
                image2D fixedImages[3] @rgba16f
            ) {
                vec4 dynamicSample = texture(
                    dynTex[params.layer][params.slot],
                    params.uv
                );
                vec4 fixedSample = texture(fixedTex[params.slot], params.uv);
                vec4 dynamicColor = imageLoad(
                    dynImages[params.layer][params.slot],
                    params.pixel
                );
                vec4 fixedColor = imageLoad(fixedImages[params.slot], params.pixel);
                ivec2 dynSize = textureSize(dynTex[params.layer][params.slot], 0);
                ivec2 fixedSize = textureSize(fixedTex[params.slot], 0);
                ivec2 dynImageSize = imageSize(dynImages[params.layer][params.slot]);
                ivec2 fixedImageSize = imageSize(fixedImages[params.slot]);
                vec4 combined = dynamicSample + fixedSample + dynamicColor + fixedColor;
                return combined * weight;
            }

            vec4 passPacked(
                SampleParams params,
                sampler2d firstDyn[][3],
                float weight,
                image2D firstImages[][3] @rgba16f,
                sampler2d fixedTex[3],
                image2D fixedImages[3] @rgba16f
            ) {
                return samplePacked(
                    firstDyn,
                    params,
                    firstImages,
                    weight,
                    fixedTex,
                    fixedImages
                );
            }

            compute {
                void main() {
                    SampleParams params;
                    params.uv = vec2(0.5f, 0.25f);
                    params.pixel = ivec2(0, 0);
                    params.layer = 1;
                    params.slot = 2;
                    vec4 value = passPacked(
                        params,
                        textureGrid,
                        0.5f,
                        imageGrid,
                        textureGrid[1],
                        imageGrid[1]
                    );
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "struct SampleParams {" in cuda_code
        assert (
            "__device__ float4 samplePacked(cudaTextureObject_t (*dynTex)[3], "
            "CglResourceQueryInfo (*dynTex_metadata)[3], SampleParams params, "
            "cudaSurfaceObject_t (*dynImages)[3], "
            "CglResourceQueryInfo (*dynImages_metadata)[3], float weight, "
            "cudaTextureObject_t fixedTex[3], "
            "CglResourceQueryInfo fixedTex_metadata[3], "
            "cudaSurfaceObject_t fixedImages[3], "
            "CglResourceQueryInfo fixedImages_metadata[3])" in cuda_code
        )
        assert (
            "__device__ float4 passPacked(SampleParams params, "
            "cudaTextureObject_t (*firstDyn)[3], "
            "CglResourceQueryInfo (*firstDyn_metadata)[3], float weight, "
            "cudaSurfaceObject_t (*firstImages)[3], "
            "CglResourceQueryInfo (*firstImages_metadata)[3], "
            "cudaTextureObject_t fixedTex[3], "
            "CglResourceQueryInfo fixedTex_metadata[3], "
            "cudaSurfaceObject_t fixedImages[3], "
            "CglResourceQueryInfo fixedImages_metadata[3])" in cuda_code
        )
        assert (
            "return samplePacked(firstDyn, firstDyn_metadata, params, firstImages, "
            "firstImages_metadata, weight, fixedTex, fixedTex_metadata, fixedImages, "
            "fixedImages_metadata);" in cuda_code
        )
        assert (
            "passPacked(params, textureGrid, textureGrid_metadata, 0.5f, imageGrid, "
            "imageGrid_metadata, textureGrid[1], textureGrid_metadata[1], "
            "imageGrid[1], imageGrid_metadata[1]);" in cuda_code
        )
        assert (
            "float4 dynamicSample = tex2D<float4>"
            "(dynTex[params.layer][params.slot], params.uv.x, params.uv.y);"
            in cuda_code
        )
        assert (
            "float4 fixedSample = tex2D<float4>(fixedTex[params.slot], params.uv.x, params.uv.y);"
            in cuda_code
        )
        assert (
            "float4 dynamicColor = cgl_rgba16f_texel(surf2Dread<ushort4>"
            "(dynImages[params.layer][params.slot], "
            "params.pixel.x * sizeof(ushort4), params.pixel.y));" in cuda_code
        )
        assert (
            "float4 fixedColor = cgl_rgba16f_texel(surf2Dread<ushort4>"
            "(fixedImages[params.slot], params.pixel.x * sizeof(ushort4), "
            "params.pixel.y));" in cuda_code
        )
        assert (
            "int2 dynSize = cgl_textureSize_sampler2D"
            "(dynTex_metadata[params.layer][params.slot], 0);" in cuda_code
        )
        assert (
            "int2 fixedSize = cgl_textureSize_sampler2D"
            "(fixedTex_metadata[params.slot], 0);" in cuda_code
        )
        assert (
            "int2 dynImageSize = cgl_imageSize_image2D"
            "(dynImages_metadata[params.layer][params.slot]);" in cuda_code
        )
        assert (
            "int2 fixedImageSize = cgl_imageSize_image2D"
            "(fixedImages_metadata[params.slot]);" in cuda_code
        )
        assert "texture(" not in cuda_code
        assert "textureSize(" not in cuda_code
        assert "imageSize(" not in cuda_code
        assert "imageLoad(" not in cuda_code

    def test_resource_values_in_struct_returns_emit_cuda_metadata_arguments(self):
        source_code = """
        struct SampleResult {
            vec4 sampled;
            vec4 loaded;
            ivec2 texSize;
            ivec2 imageSizeValue;
        };

        shader Resources {
            sampler2d textureGrid[2][3];
            image2D imageGrid @rgba16f[2][3];

            SampleResult buildAssigned(
                sampler2d dynTex[][3],
                image2D dynImages[][3] @rgba16f,
                int layer,
                int slot,
                vec2 uv,
                ivec2 pixel
            ) {
                SampleResult result;
                result.sampled = texture(dynTex[layer][slot], uv);
                result.loaded = imageLoad(dynImages[layer][slot], pixel);
                result.texSize = textureSize(dynTex[layer][slot], 0);
                result.imageSizeValue = imageSize(dynImages[layer][slot]);
                return result;
            }

            SampleResult buildConstructed(
                sampler2d dynTex[][3],
                image2D dynImages[][3] @rgba16f,
                int layer,
                int slot,
                vec2 uv,
                ivec2 pixel
            ) {
                return SampleResult(
                    texture(dynTex[layer][slot], uv),
                    imageLoad(dynImages[layer][slot], pixel),
                    textureSize(dynTex[layer][slot], 0),
                    imageSize(dynImages[layer][slot])
                );
            }

            vec4 consumeResults(
                sampler2d dynTex[][3],
                image2D dynImages[][3] @rgba16f,
                int layer,
                int slot,
                vec2 uv,
                ivec2 pixel
            ) {
                SampleResult assigned = buildAssigned(
                    dynTex,
                    dynImages,
                    layer,
                    slot,
                    uv,
                    pixel
                );
                SampleResult constructed = buildConstructed(
                    dynTex,
                    dynImages,
                    layer,
                    slot,
                    uv,
                    pixel
                );
                return assigned.sampled + assigned.loaded +
                    constructed.sampled + constructed.loaded;
            }

            compute {
                void main() {
                    vec2 uv = vec2(0.5, 0.25);
                    ivec2 pixel = ivec2(0, 0);
                    vec4 value = consumeResults(textureGrid, imageGrid, 1, 2, uv, pixel);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "struct SampleResult {" in cuda_code
        assert (
            "__device__ SampleResult buildAssigned("
            "cudaTextureObject_t (*dynTex)[3], "
            "CglResourceQueryInfo (*dynTex_metadata)[3], "
            "cudaSurfaceObject_t (*dynImages)[3], "
            "CglResourceQueryInfo (*dynImages_metadata)[3], int layer, int slot, "
            "float2 uv, int2 pixel)" in cuda_code
        )
        assert (
            "__device__ SampleResult buildConstructed("
            "cudaTextureObject_t (*dynTex)[3], "
            "CglResourceQueryInfo (*dynTex_metadata)[3], "
            "cudaSurfaceObject_t (*dynImages)[3], "
            "CglResourceQueryInfo (*dynImages_metadata)[3], int layer, int slot, "
            "float2 uv, int2 pixel)" in cuda_code
        )
        assert (
            "__device__ float4 consumeResults(cudaTextureObject_t (*dynTex)[3], "
            "CglResourceQueryInfo (*dynTex_metadata)[3], "
            "cudaSurfaceObject_t (*dynImages)[3], "
            "CglResourceQueryInfo (*dynImages_metadata)[3], int layer, int slot, "
            "float2 uv, int2 pixel)" in cuda_code
        )
        assert (
            "result.sampled = tex2D<float4>(dynTex[layer][slot], uv.x, uv.y);"
            in cuda_code
        )
        assert (
            "result.loaded = cgl_rgba16f_texel(surf2Dread<ushort4>"
            "(dynImages[layer][slot], pixel.x * sizeof(ushort4), pixel.y));"
            in cuda_code
        )
        assert (
            "result.texSize = cgl_textureSize_sampler2D"
            "(dynTex_metadata[layer][slot], 0);" in cuda_code
        )
        assert (
            "result.imageSizeValue = cgl_imageSize_image2D"
            "(dynImages_metadata[layer][slot]);" in cuda_code
        )
        assert (
            "return SampleResult{tex2D<float4>(dynTex[layer][slot], uv.x, uv.y), "
            "cgl_rgba16f_texel(surf2Dread<ushort4>(dynImages[layer][slot], "
            "pixel.x * sizeof(ushort4), pixel.y)), "
            "cgl_textureSize_sampler2D(dynTex_metadata[layer][slot], 0), "
            "cgl_imageSize_image2D(dynImages_metadata[layer][slot])};" in cuda_code
        )
        assert (
            "SampleResult assigned = buildAssigned(dynTex, dynTex_metadata, "
            "dynImages, dynImages_metadata, layer, slot, uv, pixel);" in cuda_code
        )
        assert (
            "SampleResult constructed = buildConstructed(dynTex, dynTex_metadata, "
            "dynImages, dynImages_metadata, layer, slot, uv, pixel);" in cuda_code
        )
        assert (
            "consumeResults(textureGrid, textureGrid_metadata, imageGrid, "
            "imageGrid_metadata, 1, 2, uv, pixel);" in cuda_code
        )
        assert "texture(" not in cuda_code
        assert "textureSize(" not in cuda_code
        assert "imageSize(" not in cuda_code
        assert "imageLoad(" not in cuda_code

    def test_nested_struct_resource_assignments_emit_cuda_metadata_arguments(self):
        source_code = """
        struct SampleResult {
            vec4 sampled;
            vec4 loaded;
            ivec2 texSize;
            ivec2 imageSizeValue;
        };

        struct SampleEnvelope {
            SampleResult result;
            vec4 bias;
        };

        shader Resources {
            sampler2d textureGrid[2][3];
            image2D imageGrid @rgba16f[2][3];

            SampleEnvelope buildNestedAssigned(
                sampler2d dynTex[][3],
                image2D dynImages[][3] @rgba16f,
                int layer,
                int slot,
                vec2 uv,
                ivec2 pixel
            ) {
                SampleEnvelope envelope;
                envelope.result.sampled = texture(dynTex[layer][slot], uv);
                envelope.result.loaded = imageLoad(dynImages[layer][slot], pixel);
                envelope.result.texSize = textureSize(dynTex[layer][slot], 0);
                envelope.result.imageSizeValue = imageSize(dynImages[layer][slot]);
                envelope.bias = texture(dynTex[layer][slot], uv) +
                    imageLoad(dynImages[layer][slot], pixel);
                return envelope;
            }

            vec4 consumeNested(
                sampler2d dynTex[][3],
                image2D dynImages[][3] @rgba16f,
                int layer,
                int slot,
                vec2 uv,
                ivec2 pixel
            ) {
                SampleEnvelope envelope = buildNestedAssigned(
                    dynTex,
                    dynImages,
                    layer,
                    slot,
                    uv,
                    pixel
                );
                return envelope.result.sampled + envelope.result.loaded + envelope.bias;
            }

            compute {
                void main() {
                    vec2 uv = vec2(0.5, 0.25);
                    ivec2 pixel = ivec2(0, 0);
                    vec4 value = consumeNested(textureGrid, imageGrid, 1, 2, uv, pixel);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "struct SampleEnvelope {" in cuda_code
        assert (
            "__device__ SampleEnvelope buildNestedAssigned("
            "cudaTextureObject_t (*dynTex)[3], "
            "CglResourceQueryInfo (*dynTex_metadata)[3], "
            "cudaSurfaceObject_t (*dynImages)[3], "
            "CglResourceQueryInfo (*dynImages_metadata)[3], int layer, int slot, "
            "float2 uv, int2 pixel)" in cuda_code
        )
        assert (
            "envelope.result.sampled = tex2D<float4>(dynTex[layer][slot], uv.x, uv.y);"
            in cuda_code
        )
        assert (
            "envelope.result.loaded = cgl_rgba16f_texel(surf2Dread<ushort4>"
            "(dynImages[layer][slot], pixel.x * sizeof(ushort4), pixel.y));"
            in cuda_code
        )
        assert (
            "envelope.result.texSize = cgl_textureSize_sampler2D"
            "(dynTex_metadata[layer][slot], 0);" in cuda_code
        )
        assert (
            "envelope.result.imageSizeValue = cgl_imageSize_image2D"
            "(dynImages_metadata[layer][slot]);" in cuda_code
        )
        assert (
            "__device__ inline float4 cgl_float4_add(float4 lhs, float4 rhs)"
            in cuda_code
        )
        assert (
            "envelope.bias = cgl_float4_add(tex2D<float4>(dynTex[layer][slot], uv.x, uv.y), "
            "cgl_rgba16f_texel(surf2Dread<ushort4>(dynImages[layer][slot], "
            "pixel.x * sizeof(ushort4), pixel.y)));" in cuda_code
        )
        assert (
            "SampleEnvelope envelope = buildNestedAssigned("
            "dynTex, dynTex_metadata, dynImages, dynImages_metadata, "
            "layer, slot, uv, pixel);" in cuda_code
        )
        assert (
            "consumeNested(textureGrid, textureGrid_metadata, imageGrid, "
            "imageGrid_metadata, 1, 2, uv, pixel);" in cuda_code
        )
        assert "texture(" not in cuda_code
        assert "textureSize(" not in cuda_code
        assert "imageSize(" not in cuda_code
        assert "imageLoad(" not in cuda_code

    def test_struct_member_array_resource_assignments_emit_cuda_metadata_arguments(
        self,
    ):
        """Test CUDA handles resource calls assigned into struct member arrays."""
        source_code = """
        struct SampleResult {
            vec4 sampled;
            vec4 loaded;
            ivec2 texSize;
            ivec2 imageSizeValue;
        };

        struct SampleEnvelope {
            SampleResult results[3];
            vec4 bias;
        };

        shader Resources {
            sampler2d textureGrid[2][3];
            image2D imageGrid @rgba16f[2][3];

            SampleEnvelope buildArrayEnvelope(
                sampler2d dynTex[][3],
                image2D dynImages[][3] @rgba16f,
                int layer,
                int slot,
                vec2 uv,
                ivec2 pixel
            ) {
                SampleEnvelope envelope;
                envelope.results[slot].sampled = texture(dynTex[layer][slot], uv);
                envelope.results[slot].loaded = imageLoad(dynImages[layer][slot], pixel);
                envelope.results[slot].texSize = textureSize(dynTex[layer][slot], 0);
                envelope.results[slot].imageSizeValue = imageSize(dynImages[layer][slot]);
                envelope.bias = envelope.results[slot].sampled +
                    envelope.results[slot].loaded;
                return envelope;
            }

            vec4 consumeArrayEnvelope(
                sampler2d dynTex[][3],
                image2D dynImages[][3] @rgba16f,
                int layer,
                int slot,
                vec2 uv,
                ivec2 pixel
            ) {
                SampleEnvelope envelope = buildArrayEnvelope(
                    dynTex,
                    dynImages,
                    layer,
                    slot,
                    uv,
                    pixel
                );
                return envelope.results[slot].sampled +
                    envelope.results[slot].loaded + envelope.bias;
            }

            compute {
                void main() {
                    vec2 uv = vec2(0.5, 0.25);
                    ivec2 pixel = ivec2(0, 0);
                    vec4 value = consumeArrayEnvelope(
                        textureGrid,
                        imageGrid,
                        1,
                        2,
                        uv,
                        pixel
                    );
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "SampleResult results[3];" in cuda_code
        assert (
            "__device__ SampleEnvelope buildArrayEnvelope("
            "cudaTextureObject_t (*dynTex)[3], "
            "CglResourceQueryInfo (*dynTex_metadata)[3], "
            "cudaSurfaceObject_t (*dynImages)[3], "
            "CglResourceQueryInfo (*dynImages_metadata)[3], int layer, int slot, "
            "float2 uv, int2 pixel)" in cuda_code
        )
        assert (
            "envelope.results[slot].sampled = tex2D<float4>(dynTex[layer][slot], uv.x, uv.y);"
            in cuda_code
        )
        assert (
            "envelope.results[slot].loaded = cgl_rgba16f_texel(surf2Dread<ushort4>"
            "(dynImages[layer][slot], pixel.x * sizeof(ushort4), pixel.y));"
            in cuda_code
        )
        assert (
            "envelope.results[slot].texSize = cgl_textureSize_sampler2D"
            "(dynTex_metadata[layer][slot], 0);" in cuda_code
        )
        assert (
            "envelope.results[slot].imageSizeValue = cgl_imageSize_image2D"
            "(dynImages_metadata[layer][slot]);" in cuda_code
        )
        assert (
            "SampleEnvelope envelope = buildArrayEnvelope("
            "dynTex, dynTex_metadata, dynImages, dynImages_metadata, "
            "layer, slot, uv, pixel);" in cuda_code
        )
        assert (
            "consumeArrayEnvelope(textureGrid, textureGrid_metadata, imageGrid, "
            "imageGrid_metadata, 1, 2, uv, pixel);" in cuda_code
        )
        assert "texture(" not in cuda_code
        assert "textureSize(" not in cuda_code
        assert "imageSize(" not in cuda_code
        assert "imageLoad(" not in cuda_code

    def test_control_flow_struct_resource_assignments_emit_cuda_metadata_arguments(
        self,
    ):
        """Test CUDA keeps metadata aligned through branch and loop struct writes."""
        source_code = """
        struct SampleResult {
            vec4 sampled;
            vec4 loaded;
            ivec2 texSize;
            ivec2 imageSizeValue;
        };

        struct SampleEnvelope {
            SampleResult result;
            vec4 accum;
            int chosen;
        };

        shader Resources {
            sampler2d textureGrid[2][3];
            image2D imageGrid @rgba16f[2][3];

            SampleEnvelope fillControlled(
                sampler2d dynTex[][3],
                image2D dynImages[][3] @rgba16f,
                int layer,
                int slot,
                bool useAlternate,
                vec2 uv,
                ivec2 pixel
            ) {
                SampleEnvelope envelope;
                envelope.accum = vec4(0.0f);
                envelope.chosen = slot;

                if (useAlternate) {
                    envelope.result.sampled = texture(dynTex[layer][slot], uv);
                    envelope.result.loaded = imageLoad(dynImages[layer][slot], pixel);
                } else {
                    int fallback = 0;
                    envelope.result.sampled = texture(dynTex[fallback][slot], uv);
                    envelope.result.loaded = imageLoad(dynImages[fallback][slot], pixel);
                }

                for (int i = 0; i < 3; i++) {
                    if (i == 1) {
                        continue;
                    }
                    envelope.result.texSize = textureSize(dynTex[layer][i], 0);
                    envelope.result.imageSizeValue = imageSize(dynImages[layer][i]);
                    envelope.accum = envelope.accum + texture(dynTex[layer][i], uv);
                    if (i == slot) {
                        break;
                    }
                }

                return envelope;
            }

            vec4 consumeControlled(
                sampler2d dynTex[][3],
                image2D dynImages[][3] @rgba16f,
                int layer,
                int slot,
                vec2 uv,
                ivec2 pixel
            ) {
                SampleEnvelope envelope = fillControlled(
                    dynTex,
                    dynImages,
                    layer,
                    slot,
                    true,
                    uv,
                    pixel
                );
                return envelope.result.sampled + envelope.result.loaded +
                    envelope.accum;
            }

            compute {
                void main() {
                    vec2 uv = vec2(0.5f, 0.25f);
                    ivec2 pixel = ivec2(0, 0);
                    vec4 value = consumeControlled(
                        textureGrid,
                        imageGrid,
                        1,
                        2,
                        uv,
                        pixel
                    );
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert (
            "__device__ SampleEnvelope fillControlled("
            "cudaTextureObject_t (*dynTex)[3], "
            "CglResourceQueryInfo (*dynTex_metadata)[3], "
            "cudaSurfaceObject_t (*dynImages)[3], "
            "CglResourceQueryInfo (*dynImages_metadata)[3], int layer, int slot, "
            "bool useAlternate, float2 uv, int2 pixel)" in cuda_code
        )
        assert "if (useAlternate)" in cuda_code
        assert "else {" in cuda_code
        assert "for (int i = 0; (i < 3); i++)" in cuda_code
        assert "continue;" in cuda_code
        assert "break;" in cuda_code
        assert "envelope.accum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        assert "envelope.chosen = slot;" in cuda_code
        assert (
            "envelope.result.sampled = tex2D<float4>(dynTex[layer][slot], uv.x, uv.y);"
            in cuda_code
        )
        assert (
            "envelope.result.loaded = cgl_rgba16f_texel(surf2Dread<ushort4>"
            "(dynImages[layer][slot], pixel.x * sizeof(ushort4), pixel.y));"
            in cuda_code
        )
        assert (
            "envelope.result.sampled = tex2D<float4>(dynTex[fallback][slot], uv.x, uv.y);"
            in cuda_code
        )
        assert (
            "envelope.result.loaded = cgl_rgba16f_texel(surf2Dread<ushort4>"
            "(dynImages[fallback][slot], pixel.x * sizeof(ushort4), pixel.y));"
            in cuda_code
        )
        assert (
            "envelope.result.texSize = cgl_textureSize_sampler2D"
            "(dynTex_metadata[layer][i], 0);" in cuda_code
        )
        assert (
            "envelope.result.imageSizeValue = cgl_imageSize_image2D"
            "(dynImages_metadata[layer][i]);" in cuda_code
        )
        assert (
            "envelope.accum = cgl_float4_add(envelope.accum, tex2D<float4>(dynTex[layer][i], uv.x, uv.y));"
            in cuda_code
        )
        assert (
            "fillControlled(dynTex, dynTex_metadata, dynImages, "
            "dynImages_metadata, layer, slot, true, uv, pixel);" in cuda_code
        )
        assert (
            "consumeControlled(textureGrid, textureGrid_metadata, imageGrid, "
            "imageGrid_metadata, 1, 2, uv, pixel);" in cuda_code
        )
        assert "texture(" not in cuda_code
        assert "textureSize(" not in cuda_code
        assert "imageSize(" not in cuda_code
        assert "imageLoad(" not in cuda_code

    def test_struct_parameter_resource_values_round_trip_cuda_metadata_arguments(self):
        source_code = """
        struct SampleResult {
            vec4 sampled;
            vec4 loaded;
            ivec2 texSize;
            ivec2 imageSizeValue;
        };

        shader Resources {
            sampler2d textureGrid[2][3];
            image2D imageGrid @rgba16f[2][3];

            SampleResult buildResourceResult(
                sampler2d dynTex[][3],
                image2D dynImages[][3] @rgba16f,
                int layer,
                int slot,
                vec2 uv,
                ivec2 pixel
            ) {
                SampleResult result;
                result.sampled = texture(dynTex[layer][slot], uv);
                result.loaded = imageLoad(dynImages[layer][slot], pixel);
                result.texSize = textureSize(dynTex[layer][slot], 0);
                result.imageSizeValue = imageSize(dynImages[layer][slot]);
                return result;
            }

            SampleResult adjustResult(SampleResult payload, float weight) {
                payload.sampled = payload.sampled * weight;
                payload.loaded = payload.loaded + payload.sampled;
                return payload;
            }

            vec4 consumeAdjusted(
                sampler2d dynTex[][3],
                image2D dynImages[][3] @rgba16f,
                int layer,
                int slot,
                vec2 uv,
                ivec2 pixel
            ) {
                SampleResult raw = buildResourceResult(
                    dynTex,
                    dynImages,
                    layer,
                    slot,
                    uv,
                    pixel
                );
                SampleResult adjusted = adjustResult(raw, 0.5f);
                return adjusted.sampled + adjusted.loaded;
            }

            compute {
                void main() {
                    vec2 uv = vec2(0.5f, 0.25f);
                    ivec2 pixel = ivec2(0, 0);
                    vec4 value = consumeAdjusted(textureGrid, imageGrid, 1, 2, uv, pixel);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert (
            "__device__ SampleResult buildResourceResult("
            "cudaTextureObject_t (*dynTex)[3], "
            "CglResourceQueryInfo (*dynTex_metadata)[3], "
            "cudaSurfaceObject_t (*dynImages)[3], "
            "CglResourceQueryInfo (*dynImages_metadata)[3], int layer, int slot, "
            "float2 uv, int2 pixel)" in cuda_code
        )
        assert (
            "__device__ SampleResult adjustResult(SampleResult payload, float weight)"
            in cuda_code
        )
        assert (
            "__device__ float4 consumeAdjusted(cudaTextureObject_t (*dynTex)[3], "
            "CglResourceQueryInfo (*dynTex_metadata)[3], "
            "cudaSurfaceObject_t (*dynImages)[3], "
            "CglResourceQueryInfo (*dynImages_metadata)[3], int layer, int slot, "
            "float2 uv, int2 pixel)" in cuda_code
        )
        assert "__device__ inline float4 cgl_float4_mul_scalar" in cuda_code
        assert (
            "__device__ inline float4 cgl_float4_add(float4 lhs, float4 rhs)"
            in cuda_code
        )
        assert (
            "payload.sampled = cgl_float4_mul_scalar(payload.sampled, weight);"
            in cuda_code
        )
        assert (
            "payload.loaded = cgl_float4_add(payload.loaded, payload.sampled);"
            in cuda_code
        )
        assert "return payload;" in cuda_code
        assert (
            "SampleResult raw = buildResourceResult("
            "dynTex, dynTex_metadata, dynImages, dynImages_metadata, "
            "layer, slot, uv, pixel);" in cuda_code
        )
        assert "SampleResult adjusted = adjustResult(raw, 0.5f);" in cuda_code
        assert (
            "consumeAdjusted(textureGrid, textureGrid_metadata, imageGrid, "
            "imageGrid_metadata, 1, 2, uv, pixel);" in cuda_code
        )
        assert "texture(" not in cuda_code
        assert "textureSize(" not in cuda_code
        assert "imageSize(" not in cuda_code
        assert "imageLoad(" not in cuda_code

    def test_mutable_scalar_and_array_params_emit_cuda_updates(self):
        source_code = """
        shader MutableParams {
            float bumpScalar(float weight) {
                weight = weight + 1.0f;
                return weight * 2.0f;
            }

            float bumpArray(float values[3], int slot) {
                values[slot] = values[slot] + 1.0f;
                values[0] = values[slot] * 0.5f;
                return values[slot] + values[0];
            }

            compute {
                void main() {
                    float values[3];
                    values[0] = 1.0f;
                    values[1] = 2.0f;
                    values[2] = 3.0f;
                    float a = bumpScalar(0.5f);
                    float b = bumpArray(values, 1);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "__device__ float bumpScalar(float weight)" in cuda_code
        assert "weight = (weight + 1.0f);" in cuda_code
        assert "return (weight * 2.0f);" in cuda_code
        assert (
            "__device__ float bumpArray(float values_crosstl_input[3], int slot)"
            in cuda_code
        )
        assert "values[slot] = (values[slot] + 1.0f);" in cuda_code
        assert "values[0] = (values[slot] * 0.5f);" in cuda_code
        assert "return (values[slot] + values[0]);" in cuda_code
        assert "float values[3];" in cuda_code
        assert "float a = bumpScalar(0.5f);" in cuda_code
        assert "float b = bumpArray(values, 1);" in cuda_code

    def test_nested_array_and_struct_member_params_emit_cuda_updates(self):
        source_code = """
        struct Payload {
            float values[3];
            float bias;
        };

        shader NestedMutableParams {
            float bumpNested(float values[2][3], int row, int col) {
                values[row][col] = values[row][col] + 1.0f;
                values[0][col] = values[row][col] * 0.5f;
                return values[row][col] + values[0][col];
            }

            float bumpPayload(Payload payload, int slot) {
                payload.values[slot] = payload.values[slot] + payload.bias;
                payload.bias = payload.values[slot] * 0.5f;
                return payload.values[slot] + payload.bias;
            }

            compute {
                void main() {
                    float grid[2][3];
                    grid[0][0] = 1.0f;
                    grid[1][2] = 3.0f;
                    Payload payload;
                    payload.values[0] = 2.0f;
                    payload.values[1] = 4.0f;
                    payload.bias = 0.25f;
                    float a = bumpNested(grid, 1, 2);
                    float b = bumpPayload(payload, 1);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "struct Payload {" in cuda_code
        assert "float values[3];" in cuda_code
        assert (
            "__device__ float bumpNested(float values_crosstl_input[2][3], int row, int col)"
            in cuda_code
        )
        assert "values[row][col] = (values[row][col] + 1.0f);" in cuda_code
        assert "values[0][col] = (values[row][col] * 0.5f);" in cuda_code
        assert "return (values[row][col] + values[0][col]);" in cuda_code
        assert "__device__ float bumpPayload(Payload payload, int slot)" in cuda_code
        assert (
            "payload.values[slot] = (payload.values[slot] + payload.bias);" in cuda_code
        )
        assert "payload.bias = (payload.values[slot] * 0.5f);" in cuda_code
        assert "return (payload.values[slot] + payload.bias);" in cuda_code
        assert "float grid[2][3];" in cuda_code
        assert "float a = bumpNested(grid, 1, 2);" in cuda_code
        assert "float b = bumpPayload(payload, 1);" in cuda_code

    def test_returned_nested_struct_params_emit_cuda_updates(self):
        source_code = """
        struct InnerPayload {
            float values[3];
            float bias;
        };

        struct OuterPayload {
            InnerPayload inner;
            float scale;
        };

        shader ReturnedParamPayloads {
            OuterPayload makeOuter(float first, float second, float bias, float scale) {
                OuterPayload outer;
                outer.inner.values[0] = first;
                outer.inner.values[1] = second;
                outer.inner.values[2] = first + second;
                outer.inner.bias = bias;
                outer.scale = scale;
                return outer;
            }

            OuterPayload adjustOuter(OuterPayload payload, int slot) {
                payload.inner.values[slot] = payload.inner.values[slot] + payload.inner.bias;
                payload.inner.values[0] = payload.inner.values[slot] * payload.scale;
                payload.scale = payload.inner.values[0] + payload.inner.bias;
                return payload;
            }

            float consumeAdjustedOuter(int slot) {
                OuterPayload adjusted = adjustOuter(makeOuter(1.0f, 2.0f, 0.25f, 4.0f), slot);
                return adjusted.inner.values[slot] + adjusted.inner.values[0] + adjusted.scale;
            }

            compute {
                void main() {
                    float value = consumeAdjustedOuter(1);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert (
            "__device__ OuterPayload adjustOuter(OuterPayload payload, int slot)"
            in cuda_code
        )
        assert (
            "payload.inner.values[slot] = "
            "(payload.inner.values[slot] + payload.inner.bias);" in cuda_code
        )
        assert (
            "payload.inner.values[0] = (payload.inner.values[slot] * payload.scale);"
            in cuda_code
        )
        assert (
            "payload.scale = (payload.inner.values[0] + payload.inner.bias);"
            in cuda_code
        )
        assert "return payload;" in cuda_code
        assert "__device__ float consumeAdjustedOuter(int slot)" in cuda_code
        assert (
            "OuterPayload adjusted = adjustOuter("
            "makeOuter(1.0f, 2.0f, 0.25f, 4.0f), slot);" in cuda_code
        )
        assert (
            "return ((adjusted.inner.values[slot] + adjusted.inner.values[0]) + "
            "adjusted.scale);" in cuda_code
        )
        assert "float value = consumeAdjustedOuter(1);" in cuda_code

    def test_conditional_returned_nested_structs_emit_cuda_expressions(self):
        source_code = """
        struct InnerPayload {
            float values[3];
            float bias;
        };

        struct OuterPayload {
            InnerPayload inner;
            float scale;
        };

        shader ConditionalReturnedPayloads {
            OuterPayload makeOuter(float first, float second, float bias, float scale) {
                OuterPayload outer;
                outer.inner.values[0] = first;
                outer.inner.values[1] = second;
                outer.inner.values[2] = first + second;
                outer.inner.bias = bias;
                outer.scale = scale;
                return outer;
            }

            OuterPayload chooseBranch(bool useSecond) {
                if (useSecond) {
                    return makeOuter(3.0f, 4.0f, 0.5f, 5.0f);
                }
                return makeOuter(1.0f, 2.0f, 0.25f, 4.0f);
            }

            OuterPayload chooseTernary(bool useSecond) {
                return useSecond
                    ? makeOuter(3.0f, 4.0f, 0.5f, 5.0f)
                    : makeOuter(1.0f, 2.0f, 0.25f, 4.0f);
            }

            float consumeConditional(int slot, bool useSecond) {
                OuterPayload branchPayload = chooseBranch(useSecond);
                OuterPayload ternaryPayload = chooseTernary(useSecond);
                ternaryPayload.inner.values[slot] =
                    ternaryPayload.inner.values[slot] + ternaryPayload.inner.bias;
                branchPayload.scale =
                    branchPayload.inner.values[slot] + ternaryPayload.scale;
                return branchPayload.scale + ternaryPayload.inner.values[slot];
            }

            compute {
                void main() {
                    float value = consumeConditional(1, true);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "__device__ OuterPayload chooseBranch(bool useSecond)" in cuda_code
        assert "return makeOuter(3.0f, 4.0f, 0.5f, 5.0f);" in cuda_code
        assert "return makeOuter(1.0f, 2.0f, 0.25f, 4.0f);" in cuda_code
        assert "__device__ OuterPayload chooseTernary(bool useSecond)" in cuda_code
        assert (
            "return (useSecond ? makeOuter(3.0f, 4.0f, 0.5f, 5.0f) : "
            "makeOuter(1.0f, 2.0f, 0.25f, 4.0f));" in cuda_code
        )
        assert "OuterPayload branchPayload = chooseBranch(useSecond);" in cuda_code
        assert "OuterPayload ternaryPayload = chooseTernary(useSecond);" in cuda_code
        assert (
            "ternaryPayload.inner.values[slot] = "
            "(ternaryPayload.inner.values[slot] + ternaryPayload.inner.bias);"
            in cuda_code
        )
        assert (
            "branchPayload.scale = "
            "(branchPayload.inner.values[slot] + ternaryPayload.scale);" in cuda_code
        )
        assert (
            "return (branchPayload.scale + ternaryPayload.inner.values[slot]);"
            in cuda_code
        )
        assert "float value = consumeConditional(1, true);" in cuda_code

    def test_temporary_struct_array_member_reads_emit_cuda_expressions(self):
        source_code = """
        struct Payload {
            float values[3];
            float bias;
        };

        shader TemporaryPayloads {
            Payload makePayload(float first, float second, float bias) {
                Payload payload;
                payload.values[0] = first;
                payload.values[1] = second;
                payload.values[2] = first + second;
                payload.bias = bias;
                return payload;
            }

            float readTemporary(int slot) {
                float dynamicValue = makePayload(1.0f, 2.0f, 0.25f).values[slot];
                float fixedValue = makePayload(3.0f, 4.0f, 0.5f).values[0];
                float biasValue = makePayload(5.0f, 6.0f, 0.75f).bias;
                return dynamicValue + fixedValue + biasValue;
            }

            compute {
                void main() {
                    float value = readTemporary(1);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert (
            "__device__ Payload makePayload(float first, float second, float bias)"
            in cuda_code
        )
        assert "payload.values[2] = (first + second);" in cuda_code
        assert "__device__ float readTemporary(int slot)" in cuda_code
        assert (
            "float dynamicValue = makePayload(1.0f, 2.0f, 0.25f).values[slot];"
            in cuda_code
        )
        assert (
            "float fixedValue = makePayload(3.0f, 4.0f, 0.5f).values[0];" in cuda_code
        )
        assert "float biasValue = makePayload(5.0f, 6.0f, 0.75f).bias;" in cuda_code
        assert "return ((dynamicValue + fixedValue) + biasValue);" in cuda_code
        assert "float value = readTemporary(1);" in cuda_code

    def test_nested_temporary_struct_array_member_reads_emit_cuda_expressions(self):
        source_code = """
        struct InnerPayload {
            float values[3];
            float bias;
        };

        struct OuterPayload {
            InnerPayload inner;
            float scale;
        };

        shader NestedTemporaryPayloads {
            OuterPayload makeOuter(float first, float second, float bias, float scale) {
                OuterPayload outer;
                outer.inner.values[0] = first;
                outer.inner.values[1] = second;
                outer.inner.values[2] = first + second;
                outer.inner.bias = bias;
                outer.scale = scale;
                return outer;
            }

            float readNestedTemporary(int slot) {
                float dynamicValue = makeOuter(1.0f, 2.0f, 0.25f, 4.0f).inner.values[slot];
                float fixedValue = makeOuter(3.0f, 4.0f, 0.5f, 5.0f).inner.values[0];
                float biasValue = makeOuter(5.0f, 6.0f, 0.75f, 6.0f).inner.bias;
                float scaleValue = makeOuter(7.0f, 8.0f, 1.0f, 9.0f).scale;
                return dynamicValue + fixedValue + biasValue + scaleValue;
            }

            compute {
                void main() {
                    float value = readNestedTemporary(1);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "struct InnerPayload {" in cuda_code
        assert "struct OuterPayload {" in cuda_code
        assert (
            "__device__ OuterPayload makeOuter("
            "float first, float second, float bias, float scale)" in cuda_code
        )
        assert "outer.inner.values[2] = (first + second);" in cuda_code
        assert "outer.inner.bias = bias;" in cuda_code
        assert "outer.scale = scale;" in cuda_code
        assert "__device__ float readNestedTemporary(int slot)" in cuda_code
        assert (
            "float dynamicValue = "
            "makeOuter(1.0f, 2.0f, 0.25f, 4.0f).inner.values[slot];" in cuda_code
        )
        assert (
            "float fixedValue = makeOuter(3.0f, 4.0f, 0.5f, 5.0f).inner.values[0];"
            in cuda_code
        )
        assert (
            "float biasValue = makeOuter(5.0f, 6.0f, 0.75f, 6.0f).inner.bias;"
            in cuda_code
        )
        assert (
            "float scaleValue = makeOuter(7.0f, 8.0f, 1.0f, 9.0f).scale;" in cuda_code
        )
        assert (
            "return (((dynamicValue + fixedValue) + biasValue) + scaleValue);"
            in cuda_code
        )

    def test_returned_local_nested_struct_array_writes_emit_cuda_expressions(self):
        source_code = """
        struct InnerPayload {
            float values[3];
            float bias;
        };

        struct OuterPayload {
            InnerPayload inner;
            float scale;
        };

        shader LocalReturnedPayloads {
            OuterPayload makeOuter(float first, float second, float bias, float scale) {
                OuterPayload outer;
                outer.inner.values[0] = first;
                outer.inner.values[1] = second;
                outer.inner.values[2] = first + second;
                outer.inner.bias = bias;
                outer.scale = scale;
                return outer;
            }

            float mutateReturnedLocal(int slot) {
                OuterPayload outer = makeOuter(1.0f, 2.0f, 0.25f, 4.0f);
                outer.inner.values[slot] = outer.inner.values[slot] + outer.inner.bias;
                outer.inner.values[0] = outer.inner.values[slot] * outer.scale;
                outer.scale = outer.inner.values[0] + outer.inner.bias;
                return outer.inner.values[slot] + outer.inner.values[0] + outer.scale;
            }

            compute {
                void main() {
                    float value = mutateReturnedLocal(1);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "OuterPayload outer = makeOuter(1.0f, 2.0f, 0.25f, 4.0f);" in cuda_code
        assert (
            "outer.inner.values[slot] = "
            "(outer.inner.values[slot] + outer.inner.bias);" in cuda_code
        )
        assert (
            "outer.inner.values[0] = (outer.inner.values[slot] * outer.scale);"
            in cuda_code
        )
        assert "outer.scale = (outer.inner.values[0] + outer.inner.bias);" in cuda_code
        assert (
            "return ((outer.inner.values[slot] + outer.inner.values[0]) + outer.scale);"
            in cuda_code
        )
        assert "float value = mutateReturnedLocal(1);" in cuda_code

    def test_returned_local_nested_struct_array_writes_in_control_flow_emit_cuda(
        self,
    ):
        """Test CUDA preserves returned nested struct mutations inside control flow."""
        source_code = """
        struct InnerPayload {
            float values[3];
            float bias;
        };

        struct OuterPayload {
            InnerPayload inner;
            float scale;
        };

        shader ControlFlowReturnedPayloads {
            OuterPayload makeOuter(float first, float second, float bias, float scale) {
                OuterPayload outer;
                outer.inner.values[0] = first;
                outer.inner.values[1] = second;
                outer.inner.values[2] = first + second;
                outer.inner.bias = bias;
                outer.scale = scale;
                return outer;
            }

            float mutateReturnedLocalControl(int slot) {
                OuterPayload outer = makeOuter(1.0f, 2.0f, 0.25f, 4.0f);
                for (int i = 0; i < 3; i++) {
                    outer.inner.values[i] = outer.inner.values[i] + outer.inner.bias;
                    if (i == slot) {
                        outer.inner.values[i] = outer.inner.values[i] * outer.scale;
                    }
                }
                if (slot > 1) {
                    outer.scale = outer.inner.values[slot] + outer.inner.bias;
                } else {
                    outer.scale = outer.inner.values[0] - outer.inner.bias;
                }
                return outer.inner.values[slot] + outer.scale;
            }

            compute {
                void main() {
                    float value = mutateReturnedLocalControl(1);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "__device__ float mutateReturnedLocalControl(int slot)" in cuda_code
        assert "OuterPayload outer = makeOuter(1.0f, 2.0f, 0.25f, 4.0f);" in cuda_code
        assert "for (int i = 0; (i < 3); i++)" in cuda_code
        assert (
            "outer.inner.values[i] = "
            "(outer.inner.values[i] + outer.inner.bias);" in cuda_code
        )
        assert "if ((i == slot))" in cuda_code
        assert (
            "outer.inner.values[i] = (outer.inner.values[i] * outer.scale);"
            in cuda_code
        )
        assert "if ((slot > 1))" in cuda_code
        assert (
            "outer.scale = (outer.inner.values[slot] + outer.inner.bias);" in cuda_code
        )
        assert "outer.scale = (outer.inner.values[0] - outer.inner.bias);" in cuda_code
        assert "return (outer.inner.values[slot] + outer.scale);" in cuda_code
        assert "float value = mutateReturnedLocalControl(1);" in cuda_code

    def test_image_atomic_builtins_emit_cuda_diagnostics(self, tmp_path):
        source_code = """
        shader Resources {
            iimage2d signedImage;
            uimage2d counters;
            iimage3d signedVolume;
            uimage2darray counterLayers;
            image2D vectorCounters @rg32ui;

            void atomicResources(ivec2 pixel, ivec3 voxel, ivec3 pixelLayer) {
                int added = imageAtomicAdd(signedImage, pixel, 1);
                uint exchanged = imageAtomicExchange(counters, pixel, 2);
                int compared = imageAtomicCompSwap(signedImage, pixel, 3, 4);
                int volumeMin = imageAtomicMin(signedVolume, voxel, 5);
                uint layerMax = imageAtomicMax(counterLayers, pixelLayer, 6);
                uint bitAnd = imageAtomicAnd(counters, pixel, 255);
                uint bitOr = imageAtomicOr(counters, pixel, 8);
                uint bitXor = imageAtomicXor(counters, pixel, 4);
                uint vectorAtomic = imageAtomicAdd(vectorCounters, pixel, 7);
                int missingArgs = imageAtomicAdd(signedImage);
                uint clampedUnsigned = clamp(
                    imageAtomicAdd(counters, pixel, 1),
                    0u,
                    10u
                );
                int clampedSigned = clamp(
                    imageAtomicAdd(signedImage, pixel, 1),
                    -5,
                    5
                );
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code, _ = cuda_partial_output(codegen.generate, ast)

        assert (
            "int added = /* unsupported CUDA image atomic resource call: "
            "imageAtomicAdd on iimage2D */ 0;" in cuda_code
        )
        assert (
            "uint exchanged = /* unsupported CUDA image atomic resource call: "
            "imageAtomicExchange on uimage2D */ 0u;" in cuda_code
        )
        assert (
            "int compared = /* unsupported CUDA image atomic resource call: "
            "imageAtomicCompSwap on iimage2D */ 0;" in cuda_code
        )
        assert (
            "int volumeMin = /* unsupported CUDA image atomic resource call: "
            "imageAtomicMin on iimage3D */ 0;" in cuda_code
        )
        assert (
            "uint layerMax = /* unsupported CUDA image atomic resource call: "
            "imageAtomicMax on uimage2DArray */ 0u;" in cuda_code
        )
        assert (
            "uint bitAnd = /* unsupported CUDA image atomic resource call: "
            "imageAtomicAnd on uimage2D */ 0u;" in cuda_code
        )
        assert (
            "uint bitOr = /* unsupported CUDA image atomic resource call: "
            "imageAtomicOr on uimage2D */ 0u;" in cuda_code
        )
        assert (
            "uint bitXor = /* unsupported CUDA image atomic resource call: "
            "imageAtomicXor on uimage2D */ 0u;" in cuda_code
        )
        assert (
            "uint vectorAtomic = /* unsupported CUDA image atomic resource call: "
            "imageAtomicAdd on image2D */ 0;" in cuda_code
        )
        assert (
            "int missingArgs = /* unsupported CUDA image atomic resource call: "
            "imageAtomicAdd on iimage2D */ 0;" in cuda_code
        )
        assert "__device__ inline uint cgl_uint_clamp" in cuda_code
        assert "__device__ inline int cgl_int_clamp" in cuda_code
        assert (
            "uint clampedUnsigned = cgl_uint_clamp("
            "/* unsupported CUDA image atomic resource call: "
            "imageAtomicAdd on uimage2D */ 0u, 0u, 10u);" in cuda_code
        )
        assert (
            "int clampedSigned = cgl_int_clamp("
            "/* unsupported CUDA image atomic resource call: "
            "imageAtomicAdd on iimage2D */ 0, -5, 5);" in cuda_code
        )
        assert "fmaxf(0u" not in cuda_code
        assert "fminf(10u" not in cuda_code
        assert "imageAtomicAdd(" not in cuda_code
        assert "imageAtomicExchange(" not in cuda_code
        assert "imageAtomicCompSwap(" not in cuda_code
        assert "imageAtomicMin(" not in cuda_code
        assert "imageAtomicMax(" not in cuda_code
        assert "imageAtomicAnd(" not in cuda_code
        assert "imageAtomicOr(" not in cuda_code
        assert "imageAtomicXor(" not in cuda_code
        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_image_atomic_coordinate_shapes_emit_cuda_diagnostics(self):
        source_code = """
        shader ImageAtomicCoordinateShapes {
            uimage1D lineCounters;
            iimage2D signedImage;
            uimage2DArray layerCounters;
            iimage3D signedVolume;

            void atomicCoordinateShapes(int x, ivec2 pixel, ivec3 voxel) {
                uint validLine = imageAtomicAdd(lineCounters, x, 1);
                uint badLine = imageAtomicAdd(lineCounters, pixel, 1);
                int badSigned = imageAtomicMin(signedImage, x, 2);
                uint badLayer = imageAtomicExchange(layerCounters, pixel, 3);
                int badVolume = imageAtomicCompSwap(signedVolume, pixel, 4, 5);
                uint validLayer = imageAtomicMax(layerCounters, voxel, 6);
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert (
            "uint validLine = /* unsupported CUDA image atomic resource call: "
            "imageAtomicAdd on uimage1D */ 0u;" in cuda_code
        )
        assert (
            "uint badLine = /* unsupported CUDA image atomic resource call: "
            "imageAtomicAdd coordinate rank on uimage1D */ 0u;" in cuda_code
        )
        assert (
            "int badSigned = /* unsupported CUDA image atomic resource call: "
            "imageAtomicMin coordinate rank on iimage2D */ 0;" in cuda_code
        )
        assert (
            "uint badLayer = /* unsupported CUDA image atomic resource call: "
            "imageAtomicExchange coordinate rank on uimage2DArray */ 0u;" in cuda_code
        )
        assert (
            "int badVolume = /* unsupported CUDA image atomic resource call: "
            "imageAtomicCompSwap coordinate rank on iimage3D */ 0;" in cuda_code
        )
        assert (
            "uint validLayer = /* unsupported CUDA image atomic resource call: "
            "imageAtomicMax on uimage2DArray */ 0u;" in cuda_code
        )
        assert "imageAtomicAdd(" not in cuda_code
        assert "imageAtomicMin(" not in cuda_code
        assert "imageAtomicExchange(" not in cuda_code
        assert "imageAtomicCompSwap(" not in cuda_code
        assert "imageAtomicMax(" not in cuda_code

    def test_resource_query_builtins_emit_cuda_metadata_helpers(self):
        source_code = """
        shader Resources {
            sampler2d colorMap;
            sampler2darray layers;
            sampler3d volumeTex;
            samplercube cubeTex;
            samplercubearray cubeArrayTex;
            sampler2dms msTex;
            sampler2dmsarray msLayers;
            image1D lineImage;
            image1DArray lineLayerImage;
            image2D colorImage;
            image3D volumeImage;
            imageCube cubeImage;
            imageCubeArray cubeLayerImage;
            image2DArray layerImage;
            image2DMS msImage;
            image2DMSArray msImageLayers;
            uimage1D counters1d;
            uimageCubeArray cubeCounters;
            uimage2DMS counters;

            void queryParam(sampler2d paramTex) {
                ivec2 paramSize = textureSize(paramTex, 0);
                int paramLevels = textureQueryLevels(paramTex);
            }

            compute {
                void main() {
                    ivec2 texSize = textureSize(colorMap, 2);
                    ivec3 layerSize = textureSize(layers, 1);
                    ivec3 volumeSize = textureSize(volumeTex, 0);
                    ivec2 cubeSize = textureSize(cubeTex, 0);
                    ivec3 cubeArraySize = textureSize(cubeArrayTex, 0);
                    int texLevels = textureQueryLevels(colorMap);
                    int layerLevels = textureQueryLevels(layers);
                    int cubeLevels = textureQueryLevels(cubeTex);
                    int cubeArrayLevels = textureQueryLevels(cubeArrayTex);
                    ivec2 msSize = textureSize(msTex, 0);
                    ivec3 msLayerSize = textureSize(msLayers, 0);
                    int lineImageSize = imageSize(lineImage);
                    ivec2 lineLayerImageSize = imageSize(lineLayerImage);
                    ivec2 imageSize2d = imageSize(colorImage);
                    ivec3 imageSize3d = imageSize(volumeImage);
                    ivec2 cubeImageSize = imageSize(cubeImage);
                    ivec3 cubeLayerImageSize = imageSize(cubeLayerImage);
                    ivec3 imageSizeLayer = imageSize(layerImage);
                    ivec2 msImageSize = imageSize(msImage);
                    ivec3 msImageLayerSize = imageSize(msImageLayers);
                    int counters1dSize = imageSize(counters1d);
                    ivec3 cubeCountersSize = imageSize(cubeCounters);
                    int texSamples = textureSamples(msTex);
                    int texLayerSamples = textureSamples(msLayers);
                    int imageSamplesValue = imageSamples(msImage);
                    int counterSamples = imageSamples(counters);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "struct CglResourceQueryInfo" in cuda_code
        assert "__device__ inline int cgl_lod_extent" in cuda_code
        assert (
            "__device__ void queryParam(cudaTextureObject_t paramTex, "
            "CglResourceQueryInfo paramTex_metadata)" in cuda_code
        )
        assert "CglResourceQueryInfo colorMap_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo cubeArrayTex_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo counters_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo lineImage_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo lineLayerImage_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo cubeLayerImage_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo counters1d_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo cubeCounters_metadata = {};" in cuda_code
        assert (
            "return make_int3(cgl_lod_extent(info.width, mipLevel), "
            "cgl_lod_extent(info.height, mipLevel), info.elements);" in cuda_code
        )
        assert "return info.levels > 0 ? info.levels : 1;" in cuda_code
        assert (
            "int2 paramSize = cgl_textureSize_sampler2D(paramTex_metadata, 0);"
            in cuda_code
        )
        assert (
            "int paramLevels = cgl_textureQueryLevels_sampler2D(paramTex_metadata);"
            in cuda_code
        )
        assert (
            "int2 texSize = cgl_textureSize_sampler2D(colorMap_metadata, 2);"
            in cuda_code
        )
        assert (
            "int3 layerSize = cgl_textureSize_sampler2DArray(layers_metadata, 1);"
            in cuda_code
        )
        assert (
            "int3 volumeSize = cgl_textureSize_sampler3D(volumeTex_metadata, 0);"
            in cuda_code
        )
        assert (
            "int2 cubeSize = cgl_textureSize_samplerCube(cubeTex_metadata, 0);"
            in cuda_code
        )
        assert (
            "int3 cubeArraySize = cgl_textureSize_samplerCubeArray"
            "(cubeArrayTex_metadata, 0);" in cuda_code
        )
        assert (
            "int texLevels = cgl_textureQueryLevels_sampler2D(colorMap_metadata);"
            in cuda_code
        )
        assert (
            "int layerLevels = cgl_textureQueryLevels_sampler2DArray"
            "(layers_metadata);" in cuda_code
        )
        assert (
            "int cubeLevels = cgl_textureQueryLevels_samplerCube(cubeTex_metadata);"
            in cuda_code
        )
        assert (
            "int cubeArrayLevels = cgl_textureQueryLevels_samplerCubeArray"
            "(cubeArrayTex_metadata);" in cuda_code
        )
        assert "int2 msSize = cgl_textureSize_sampler2DMS(msTex_metadata);" in cuda_code
        assert (
            "int3 msLayerSize = cgl_textureSize_sampler2DMSArray"
            "(msLayers_metadata);" in cuda_code
        )
        assert (
            "int lineImageSize = cgl_imageSize_image1D(lineImage_metadata);"
            in cuda_code
        )
        assert (
            "int2 lineLayerImageSize = cgl_imageSize_image1DArray"
            "(lineLayerImage_metadata);" in cuda_code
        )
        assert (
            "int2 imageSize2d = cgl_imageSize_image2D(colorImage_metadata);"
            in cuda_code
        )
        assert (
            "int3 imageSize3d = cgl_imageSize_image3D(volumeImage_metadata);"
            in cuda_code
        )
        assert (
            "int2 cubeImageSize = cgl_imageSize_imageCube(cubeImage_metadata);"
            in cuda_code
        )
        assert (
            "int3 cubeLayerImageSize = cgl_imageSize_imageCubeArray"
            "(cubeLayerImage_metadata);" in cuda_code
        )
        assert (
            "int3 imageSizeLayer = cgl_imageSize_image2DArray(layerImage_metadata);"
            in cuda_code
        )
        assert (
            "int2 msImageSize = cgl_imageSize_image2DMS(msImage_metadata);" in cuda_code
        )
        assert (
            "int3 msImageLayerSize = cgl_imageSize_image2DMSArray"
            "(msImageLayers_metadata);" in cuda_code
        )
        assert (
            "int counters1dSize = cgl_imageSize_uimage1D(counters1d_metadata);"
            in cuda_code
        )
        assert (
            "int3 cubeCountersSize = cgl_imageSize_uimageCubeArray"
            "(cubeCounters_metadata);" in cuda_code
        )
        assert (
            "int texSamples = cgl_textureSamples_sampler2DMS(msTex_metadata);"
            in cuda_code
        )
        assert (
            "int texLayerSamples = cgl_textureSamples_sampler2DMSArray"
            "(msLayers_metadata);" in cuda_code
        )
        assert (
            "int imageSamplesValue = cgl_imageSamples_image2DMS(msImage_metadata);"
            in cuda_code
        )
        assert (
            "int counterSamples = cgl_imageSamples_uimage2DMS(counters_metadata);"
            in cuda_code
        )
        assert "textureSize(" not in cuda_code
        assert "imageSize(" not in cuda_code
        assert "textureSamples(" not in cuda_code
        assert "imageSamples(" not in cuda_code
        assert "textureQueryLevels(" not in cuda_code

    def test_texture_query_lod_emits_cuda_diagnostics(self):
        source_code = """
        shader Resources {
            sampler2d colorMap;
            sampler2darray layers;
            samplercube cubeTex;
            sampler querySampler;

            void queryParam(sampler2d paramTex, vec2 uv) {
                vec2 paramLod = textureQueryLod(paramTex, uv);
            }

            compute {
                void main() {
                    vec2 uv = vec2(0.25, 0.75);
                    vec3 uvLayer = vec3(0.25, 0.75, 1.0);
                    vec3 direction = vec3(1.0, 0.0, 0.0);
                    vec2 lod = textureQueryLod(colorMap, querySampler, uv);
                    vec2 arrayLod = textureQueryLod(layers, querySampler, uvLayer);
                    vec2 cubeLod = textureQueryLod(cubeTex, direction);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code, _ = cuda_partial_output(codegen.generate, ast)

        assert (
            "float2 paramLod = /* unsupported CUDA resource query: "
            "textureQueryLod on sampler2D */ make_float2(0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float2 lod = /* unsupported CUDA resource query: "
            "textureQueryLod on sampler2D */ "
            "make_float2(0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float2 arrayLod = /* unsupported CUDA resource query: "
            "textureQueryLod on sampler2DArray */ "
            "make_float2(0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float2 cubeLod = /* unsupported CUDA resource query: "
            "textureQueryLod on samplerCube */ make_float2(0.0f, 0.0f);" in cuda_code
        )
        assert "CglResourceQueryInfo" not in cuda_code
        assert "textureQueryLod(" not in cuda_code

    def test_invalid_sample_count_queries_emit_cuda_diagnostics(self):
        source_code = """
        shader Resources {
            sampler2d colorMap;
            image2D colorImage;
            sampler2dms msTex;
            image2DMS msImage;

            compute {
                void main() {
                    int badTextureSamples = textureSamples(colorMap);
                    int badImageSamples = imageSamples(colorImage);
                    int validTextureSamples = textureSamples(msTex);
                    int validImageSamples = imageSamples(msImage);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code, _ = cuda_partial_output(codegen.generate, ast)

        assert (
            "int badTextureSamples = /* unsupported CUDA resource query: "
            "textureSamples on sampler2D */ 0;" in cuda_code
        )
        assert (
            "int badImageSamples = /* unsupported CUDA resource query: "
            "imageSamples on image2D */ 0;" in cuda_code
        )
        assert (
            "int validTextureSamples = cgl_textureSamples_sampler2DMS"
            "(msTex_metadata);" in cuda_code
        )
        assert (
            "int validImageSamples = cgl_imageSamples_image2DMS"
            "(msImage_metadata);" in cuda_code
        )
        assert "textureSamples(" not in cuda_code
        assert "imageSamples(" not in cuda_code

    def test_target_invalid_resource_queries_emit_cuda_diagnostics(self):
        source_code = """
        shader Resources {
            sampler2d colorMap;
            sampler2dms msTex;
            image2D colorImage;
            image2DMS msImage;
            sampler querySampler;

            compute {
                void main() {
                    ivec2 validTextureSize = textureSize(colorMap, 0);
                    ivec2 validImageSize = imageSize(colorImage);
                    int validTextureSamples = textureSamples(msTex);
                    int validImageSamples = imageSamples(msImage);
                    int validTextureLevels = textureQueryLevels(colorMap);
                    ivec2 badImageSizeFromTexture = imageSize(colorMap);
                    ivec2 badTextureSizeFromImage = textureSize(colorImage, 0);
                    int badTextureSamplesFromImage = textureSamples(msImage);
                    int badImageSamplesFromTexture = imageSamples(msTex);
                    int badLevelsFromImage = textureQueryLevels(colorImage);
                    int badLevelsFromMsTexture = textureQueryLevels(msTex);
                    int badLevelsFromSamplerState = textureQueryLevels(querySampler);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code, _ = cuda_partial_output(codegen.generate, ast)

        assert (
            "int2 validTextureSize = cgl_textureSize_sampler2D"
            "(colorMap_metadata, 0);" in cuda_code
        )
        assert (
            "int2 validImageSize = cgl_imageSize_image2D"
            "(colorImage_metadata);" in cuda_code
        )
        assert (
            "int validTextureSamples = cgl_textureSamples_sampler2DMS"
            "(msTex_metadata);" in cuda_code
        )
        assert (
            "int validImageSamples = cgl_imageSamples_image2DMS"
            "(msImage_metadata);" in cuda_code
        )
        assert (
            "int validTextureLevels = cgl_textureQueryLevels_sampler2D"
            "(colorMap_metadata);" in cuda_code
        )
        assert (
            "int2 badImageSizeFromTexture = /* unsupported CUDA resource query: "
            "imageSize on sampler2D */ make_int2(0, 0);" in cuda_code
        )
        assert (
            "int2 badTextureSizeFromImage = /* unsupported CUDA resource query: "
            "textureSize on image2D */ make_int2(0, 0);" in cuda_code
        )
        assert (
            "int badTextureSamplesFromImage = /* unsupported CUDA resource query: "
            "textureSamples on image2DMS */ 0;" in cuda_code
        )
        assert (
            "int badImageSamplesFromTexture = /* unsupported CUDA resource query: "
            "imageSamples on sampler2DMS */ 0;" in cuda_code
        )
        assert (
            "int badLevelsFromImage = /* unsupported CUDA resource query: "
            "textureQueryLevels on image2D */ 0;" in cuda_code
        )
        assert (
            "int badLevelsFromMsTexture = /* unsupported CUDA resource query: "
            "textureQueryLevels on sampler2DMS */ 0;" in cuda_code
        )
        assert (
            "int badLevelsFromSamplerState = /* unsupported CUDA resource query: "
            "textureQueryLevels on sampler */ 0;" in cuda_code
        )
        assert "cgl_imageSize_sampler2D" not in cuda_code
        assert "cgl_textureSize_image2D" not in cuda_code
        assert "cgl_textureSamples_image2DMS" not in cuda_code
        assert "cgl_imageSamples_sampler2DMS" not in cuda_code
        assert "textureSize(" not in cuda_code
        assert "imageSize(" not in cuda_code
        assert "textureSamples(" not in cuda_code
        assert "imageSamples(" not in cuda_code
        assert "textureQueryLevels(" not in cuda_code

    def test_resource_query_arrays_emit_indexed_cuda_metadata(self):
        source_code = """
        shader Resources {
            sampler2d textures[4];
            sampler2dms msTextures[2];
            image2D images[3];
            image1DArray lineImages[2];
            imageCubeArray cubeImages[2];

            void queryArrays(
                sampler2d paramTextures[3],
                image1DArray paramLineImages[3],
                imageCubeArray paramCubeImages[2],
                int i
            ) {
                ivec2 texSize = textureSize(textures[1 + 2], 0);
                int texLevels = textureQueryLevels(textures[1 + 2]);
                int msSamples = textureSamples(msTextures[i]);
                ivec2 imageSizeValue = imageSize(images[i]);
                ivec2 lineImageSize = imageSize(lineImages[i]);
                ivec3 cubeImageSize = imageSize(cubeImages[i]);
                ivec2 paramSize = textureSize(paramTextures[i], 0);
                ivec2 paramLineSize = imageSize(paramLineImages[i]);
                ivec3 paramCubeSize = imageSize(paramCubeImages[i]);
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "CglResourceQueryInfo textures_metadata[4] = {};" in cuda_code
        assert "CglResourceQueryInfo msTextures_metadata[2] = {};" in cuda_code
        assert "CglResourceQueryInfo images_metadata[3] = {};" in cuda_code
        assert "CglResourceQueryInfo lineImages_metadata[2] = {};" in cuda_code
        assert "CglResourceQueryInfo cubeImages_metadata[2] = {};" in cuda_code
        assert (
            "__device__ void queryArrays(cudaTextureObject_t paramTextures[3], "
            "CglResourceQueryInfo paramTextures_metadata[3], "
            "cudaSurfaceObject_t paramLineImages[3], "
            "CglResourceQueryInfo paramLineImages_metadata[3], "
            "cudaSurfaceObject_t paramCubeImages[2], "
            "CglResourceQueryInfo paramCubeImages_metadata[2], int i)" in cuda_code
        )
        assert (
            "int2 texSize = cgl_textureSize_sampler2D"
            "(textures_metadata[(1 + 2)], 0);" in cuda_code
        )
        assert (
            "int texLevels = cgl_textureQueryLevels_sampler2D"
            "(textures_metadata[(1 + 2)]);" in cuda_code
        )
        assert (
            "int msSamples = cgl_textureSamples_sampler2DMS(msTextures_metadata[i]);"
            in cuda_code
        )
        assert (
            "int2 imageSizeValue = cgl_imageSize_image2D(images_metadata[i]);"
            in cuda_code
        )
        assert (
            "int2 lineImageSize = cgl_imageSize_image1DArray"
            "(lineImages_metadata[i]);" in cuda_code
        )
        assert (
            "int3 cubeImageSize = cgl_imageSize_imageCubeArray"
            "(cubeImages_metadata[i]);" in cuda_code
        )
        assert (
            "int2 paramSize = cgl_textureSize_sampler2D"
            "(paramTextures_metadata[i], 0);" in cuda_code
        )
        assert (
            "int2 paramLineSize = cgl_imageSize_image1DArray"
            "(paramLineImages_metadata[i]);" in cuda_code
        )
        assert (
            "int3 paramCubeSize = cgl_imageSize_imageCubeArray"
            "(paramCubeImages_metadata[i]);" in cuda_code
        )
        assert "cgl_textureSize_sampler2D(textures_metadata, 0)" not in cuda_code
        assert "cgl_textureSamples_sampler2DMS(msTextures_metadata)" not in cuda_code
        assert "cgl_imageSize_image2D(images_metadata)" not in cuda_code
        assert "cgl_imageSize_image1DArray(lineImages_metadata)" not in cuda_code
        assert "cgl_imageSize_imageCubeArray(cubeImages_metadata)" not in cuda_code

    def test_resource_query_local_aliases_forward_cuda_metadata(self):
        source_code = """
        shader ResourceQueryAliases {
            sampler2d colorMap;
            sampler2d textures[2];
            image2D images[2];

            void consumeAlias(sampler2d tex, image2D img) {
                ivec2 consumedTexSize = textureSize(tex, 0);
                ivec2 consumedImageSize = imageSize(img);
            }

            void queryParamAliases(
                sampler2d paramTex,
                sampler2d paramTextures[2],
                image2D paramImages[2],
                int i
            ) {
                sampler2d paramAlias = paramTex;
                sampler2d paramElementAlias = paramTextures[i];
                image2D paramImageAlias = paramImages[i];
                ivec2 paramSize = textureSize(paramAlias, 0);
                int paramLevels = textureQueryLevels(paramAlias);
                ivec2 paramElementSize = textureSize(paramElementAlias, 0);
                ivec2 paramImageSize = imageSize(paramImageAlias);
            }

            compute {
                void main(int slot) {
                    sampler2d texAlias = colorMap;
                    sampler2d texElementAlias = textures[slot];
                    image2D imageElementAlias = images[slot];
                    ivec2 aliasSize = textureSize(texAlias, 0);
                    int aliasLevels = textureQueryLevels(texAlias);
                    ivec2 elementSize = textureSize(texElementAlias, 0);
                    ivec2 imageSizeValue = imageSize(imageElementAlias);
                    sampler2d detachedTex;
                    ivec2 detachedSize = textureSize(detachedTex, 0);
                    consumeAlias(texAlias, imageElementAlias);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert "CglResourceQueryInfo colorMap_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo textures_metadata[2] = {};" in cuda_code
        assert "CglResourceQueryInfo images_metadata[2] = {};" in cuda_code
        assert (
            "__device__ void consumeAlias(cudaTextureObject_t tex, "
            "CglResourceQueryInfo tex_metadata, cudaSurfaceObject_t img, "
            "CglResourceQueryInfo img_metadata)" in cuda_code
        )
        assert (
            "__device__ void queryParamAliases(cudaTextureObject_t paramTex, "
            "CglResourceQueryInfo paramTex_metadata, "
            "cudaTextureObject_t paramTextures[2], "
            "CglResourceQueryInfo paramTextures_metadata[2], "
            "cudaSurfaceObject_t paramImages[2], "
            "CglResourceQueryInfo paramImages_metadata[2], int i)" in cuda_code
        )
        assert (
            "int2 paramSize = cgl_textureSize_sampler2D(paramTex_metadata, 0);"
            in cuda_code
        )
        assert (
            "int paramLevels = cgl_textureQueryLevels_sampler2D(paramTex_metadata);"
            in cuda_code
        )
        assert (
            "int2 paramElementSize = cgl_textureSize_sampler2D"
            "(paramTextures_metadata[i], 0);" in cuda_code
        )
        assert (
            "int2 paramImageSize = cgl_imageSize_image2D"
            "(paramImages_metadata[i]);" in cuda_code
        )
        assert (
            "int2 aliasSize = cgl_textureSize_sampler2D(colorMap_metadata, 0);"
            in cuda_code
        )
        assert (
            "int aliasLevels = cgl_textureQueryLevels_sampler2D(colorMap_metadata);"
            in cuda_code
        )
        assert (
            "int2 elementSize = cgl_textureSize_sampler2D"
            "(textures_metadata[slot], 0);" in cuda_code
        )
        assert (
            "int2 imageSizeValue = cgl_imageSize_image2D(images_metadata[slot]);"
            in cuda_code
        )
        assert (
            "int2 detachedSize = /* unsupported CUDA resource query: "
            "textureSize metadata unavailable on sampler2D */ make_int2(0, 0);"
            in cuda_code
        )
        assert (
            "consumeAlias(texAlias, colorMap_metadata, imageElementAlias, "
            "images_metadata[slot]);" in cuda_code
        )
        for alias_name in (
            "texAlias_metadata",
            "texElementAlias_metadata",
            "imageElementAlias_metadata",
            "paramAlias_metadata",
            "paramElementAlias_metadata",
            "paramImageAlias_metadata",
            "detachedTex_metadata",
        ):
            assert alias_name not in cuda_code
        assert "textureSize(" not in cuda_code
        assert "textureQueryLevels(" not in cuda_code
        assert "imageSize(" not in cuda_code

    def test_resource_query_local_aliases_avoid_unsafe_cuda_metadata_indices(self):
        source_code = """
        shader ResourceQueryAliasIndexSafety {
            sampler2d textureGrid[4][4];
            image2D imageGrid[4][4];

            sampler2d chooseTex(sampler2d texs[4], int slot) {
                return texs[slot];
            }

            image2D chooseImage(image2D imgs[4], int slot) {
                return imgs[slot];
            }

            int nextLayer() {
                return 1;
            }

            void consume(sampler2d tex, image2D img) {
                ivec2 texSize = textureSize(tex, 0);
                ivec2 imgSize = imageSize(img);
            }

            compute {
                void main(int layer, int slot) {
                    int imageLayer = layer;
                    sampler2d safeTexAlias = textureGrid[layer + 1][slot + 1];
                    image2D safeImageAlias = imageGrid[layer + 1][slot + 1];
                    ivec2 safeTexSize = textureSize(safeTexAlias, 0);
                    ivec2 safeImageSize = imageSize(safeImageAlias);

                    sampler2d unsafeCallTexAlias =
                        textureGrid[nextLayer()][slot];
                    image2D unsafeCallImageAlias =
                        imageGrid[nextLayer()][slot];
                    ivec2 unsafeCallTexSize =
                        textureSize(unsafeCallTexAlias, 0);
                    ivec2 unsafeCallImageSize =
                        imageSize(unsafeCallImageAlias);

                    sampler2d unsafePostTexAlias =
                        textureGrid[layer++][slot];
                    image2D unsafeReturnedImageAlias =
                        chooseImage(imageGrid[imageLayer++], slot);
                    ivec2 unsafePostTexSize =
                        textureSize(unsafePostTexAlias, 0);
                    ivec2 unsafeReturnedImageSize =
                        imageSize(unsafeReturnedImageAlias);

                    sampler2d unsafeReturnedTexAlias =
                        chooseTex(textureGrid[nextLayer()], slot);
                    ivec2 unsafeReturnedTexSize =
                        textureSize(unsafeReturnedTexAlias, 0);
                    consume(unsafeCallTexAlias, unsafeCallImageAlias);
                    consume(unsafeReturnedTexAlias, unsafeReturnedImageAlias);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert "CglResourceQueryInfo textureGrid_metadata[4][4] = {};" in cuda_code
        assert "CglResourceQueryInfo imageGrid_metadata[4][4] = {};" in cuda_code
        assert (
            "int2 safeTexSize = cgl_textureSize_sampler2D"
            "(textureGrid_metadata[(layer + 1)][(slot + 1)], 0);" in cuda_code
        )
        assert (
            "int2 safeImageSize = cgl_imageSize_image2D"
            "(imageGrid_metadata[(layer + 1)][(slot + 1)]);" in cuda_code
        )
        assert (
            "int2 unsafeCallTexSize = /* unsupported CUDA resource query: "
            "textureSize metadata unavailable on sampler2D */ make_int2(0, 0);"
            in cuda_code
        )
        assert (
            "int2 unsafeCallImageSize = /* unsupported CUDA resource query: "
            "imageSize metadata unavailable on image2D */ make_int2(0, 0);" in cuda_code
        )
        assert (
            "int2 unsafePostTexSize = /* unsupported CUDA resource query: "
            "textureSize metadata unavailable on sampler2D */ make_int2(0, 0);"
            in cuda_code
        )
        assert (
            "int2 unsafeReturnedImageSize = /* unsupported CUDA resource query: "
            "imageSize metadata unavailable on image2D */ make_int2(0, 0);" in cuda_code
        )
        assert (
            "int2 unsafeReturnedTexSize = /* unsupported CUDA resource query: "
            "textureSize metadata unavailable on sampler2D */ make_int2(0, 0);"
            in cuda_code
        )
        assert (
            "consume(unsafeCallTexAlias, /* unsupported CUDA resource query: "
            "metadata unavailable for sampler2D argument tex */ "
            "CglResourceQueryInfo{}, unsafeCallImageAlias, "
            "/* unsupported CUDA resource query: metadata unavailable for "
            "image2D argument img */ CglResourceQueryInfo{});" in cuda_code
        )
        assert (
            "consume(unsafeReturnedTexAlias, "
            "/* unsupported CUDA resource query: metadata unavailable for "
            "sampler2D argument tex */ CglResourceQueryInfo{}, "
            "unsafeReturnedImageAlias, "
            "/* unsupported CUDA resource query: metadata unavailable for "
            "image2D argument img */ CglResourceQueryInfo{});" in cuda_code
        )
        assert "textureGrid_metadata[nextLayer()]" not in cuda_code
        assert "imageGrid_metadata[nextLayer()]" not in cuda_code
        assert "textureGrid_metadata[layer++]" not in cuda_code
        assert "imageGrid_metadata[imageLayer++]" not in cuda_code
        assert "unsafeCallTexAlias_metadata" not in cuda_code
        assert "unsafeCallImageAlias_metadata" not in cuda_code
        assert "unsafePostTexAlias_metadata" not in cuda_code
        assert "unsafeReturnedTexAlias_metadata" not in cuda_code
        assert "unsafeReturnedImageAlias_metadata" not in cuda_code
        assert "textureSize(" not in cuda_code
        assert "imageSize(" not in cuda_code

    def test_resource_query_ternary_resource_aliases_forward_cuda_metadata(self):
        source_code = """
        shader ResourceQueryTernaryAliases {
            sampler2d colorMap;
            sampler2d fallbackMap;
            image2D imageMap;
            image2D fallbackImage;
            sampler2d textureGrid[2][4];
            image2D imageGrid[2][4];

            bool choosePrimary() {
                return true;
            }

            void consume(sampler2d tex, image2D img) {
                ivec2 texSize = textureSize(tex, 0);
                ivec2 imgSize = imageSize(img);
            }

            compute {
                void main(bool usePrimary, int layer, int slot) {
                    sampler2d selectedTex =
                        usePrimary ? colorMap : fallbackMap;
                    image2D selectedImage =
                        usePrimary ? imageMap : fallbackImage;
                    ivec2 selectedTexSize = textureSize(selectedTex, 0);
                    ivec2 selectedImageSize = imageSize(selectedImage);
                    consume(selectedTex, selectedImage);

                    ivec2 directTexSize =
                        textureSize(
                            usePrimary
                                ? textureGrid[layer][slot]
                                : textureGrid[layer][slot + 1],
                            0
                        );
                    ivec2 directImageSize =
                        imageSize(
                            usePrimary
                                ? imageGrid[layer][slot]
                                : imageGrid[layer][slot + 1]
                        );
                    consume(
                        usePrimary ? colorMap : fallbackMap,
                        usePrimary ? imageMap : fallbackImage
                    );

                    sampler2d unsafeTex =
                        choosePrimary() ? colorMap : fallbackMap;
                    image2D unsafeImage =
                        choosePrimary() ? imageMap : fallbackImage;
                    ivec2 unsafeTexSize = textureSize(unsafeTex, 0);
                    ivec2 unsafeImageSize = imageSize(unsafeImage);
                    consume(
                        choosePrimary() ? colorMap : fallbackMap,
                        choosePrimary() ? imageMap : fallbackImage
                    );
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert "CglResourceQueryInfo colorMap_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo fallbackMap_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo imageMap_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo fallbackImage_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo textureGrid_metadata[2][4] = {};" in cuda_code
        assert "CglResourceQueryInfo imageGrid_metadata[2][4] = {};" in cuda_code
        assert (
            "int2 selectedTexSize = cgl_textureSize_sampler2D"
            "((usePrimary ? colorMap_metadata : fallbackMap_metadata), 0);" in cuda_code
        )
        assert (
            "int2 selectedImageSize = cgl_imageSize_image2D"
            "((usePrimary ? imageMap_metadata : fallbackImage_metadata));" in cuda_code
        )
        assert (
            "consume(selectedTex, "
            "(usePrimary ? colorMap_metadata : fallbackMap_metadata), "
            "selectedImage, "
            "(usePrimary ? imageMap_metadata : fallbackImage_metadata));" in cuda_code
        )
        assert (
            "int2 directTexSize = cgl_textureSize_sampler2D"
            "((usePrimary ? textureGrid_metadata[layer][slot] : "
            "textureGrid_metadata[layer][(slot + 1)]), 0);" in cuda_code
        )
        assert (
            "int2 directImageSize = cgl_imageSize_image2D"
            "((usePrimary ? imageGrid_metadata[layer][slot] : "
            "imageGrid_metadata[layer][(slot + 1)]));" in cuda_code
        )
        assert (
            "consume((usePrimary ? colorMap : fallbackMap), "
            "(usePrimary ? colorMap_metadata : fallbackMap_metadata), "
            "(usePrimary ? imageMap : fallbackImage), "
            "(usePrimary ? imageMap_metadata : fallbackImage_metadata));" in cuda_code
        )
        assert (
            "int2 unsafeTexSize = /* unsupported CUDA resource query: "
            "textureSize metadata unavailable on sampler2D */ make_int2(0, 0);"
            in cuda_code
        )
        assert (
            "int2 unsafeImageSize = /* unsupported CUDA resource query: "
            "imageSize metadata unavailable on image2D */ make_int2(0, 0);" in cuda_code
        )
        assert (
            "metadata unavailable for sampler2D argument tex */ "
            "CglResourceQueryInfo{}" in cuda_code
        )
        assert (
            "metadata unavailable for image2D argument img */ "
            "CglResourceQueryInfo{}" in cuda_code
        )
        assert "choosePrimary() ? colorMap_metadata" not in cuda_code
        assert "choosePrimary() ? imageMap_metadata" not in cuda_code
        assert "selectedTex_metadata" not in cuda_code
        assert "selectedImage_metadata" not in cuda_code
        assert "unsafeTex_metadata" not in cuda_code
        assert "unsafeImage_metadata" not in cuda_code
        assert "textureSize(" not in cuda_code
        assert "imageSize(" not in cuda_code

    def test_resource_query_assigned_resource_aliases_update_cuda_metadata(self):
        source_code = """
        shader ResourceQueryAssignedAliases {
            sampler2d colorMap;
            sampler2d fallbackMap;
            image2D imageMap;
            image2D fallbackImage;
            sampler2d textureGrid[4];
            image2D imageGrid[4];

            bool choosePrimary() {
                return true;
            }

            void consume(sampler2d tex, image2D img) {
                ivec2 texSize = textureSize(tex, 0);
                ivec2 imgSize = imageSize(img);
            }

            compute {
                void main(bool usePrimary, int slot) {
                    sampler2d selectedTex = colorMap;
                    image2D selectedImage = imageMap;
                    if (usePrimary) {
                        selectedTex = textureGrid[slot];
                        selectedImage = imageGrid[slot];
                    } else {
                        selectedTex = fallbackMap;
                        selectedImage = fallbackImage;
                    }
                    ivec2 selectedTexSize = textureSize(selectedTex, 0);
                    ivec2 selectedImageSize = imageSize(selectedImage);
                    consume(selectedTex, selectedImage);

                    sampler2d unsafeTex = colorMap;
                    if (usePrimary) {
                        unsafeTex = choosePrimary() ? colorMap : fallbackMap;
                    }
                    ivec2 unsafeTexSize = textureSize(unsafeTex, 0);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert "CglResourceQueryInfo colorMap_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo fallbackMap_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo imageMap_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo fallbackImage_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo textureGrid_metadata[4] = {};" in cuda_code
        assert "CglResourceQueryInfo imageGrid_metadata[4] = {};" in cuda_code
        assert (
            "CglResourceQueryInfo selectedTex_metadata = colorMap_metadata;"
            in cuda_code
        )
        assert (
            "CglResourceQueryInfo selectedImage_metadata = imageMap_metadata;"
            in cuda_code
        )
        assert "selectedTex_metadata = textureGrid_metadata[slot];" in cuda_code
        assert "selectedImage_metadata = imageGrid_metadata[slot];" in cuda_code
        assert "selectedTex_metadata = fallbackMap_metadata;" in cuda_code
        assert "selectedImage_metadata = fallbackImage_metadata;" in cuda_code
        assert (
            "int2 selectedTexSize = cgl_textureSize_sampler2D"
            "(selectedTex_metadata, 0);" in cuda_code
        )
        assert (
            "int2 selectedImageSize = cgl_imageSize_image2D"
            "(selectedImage_metadata);" in cuda_code
        )
        assert (
            "consume(selectedTex, selectedTex_metadata, selectedImage, "
            "selectedImage_metadata);" in cuda_code
        )
        assert (
            "CglResourceQueryInfo unsafeTex_metadata = colorMap_metadata;" in cuda_code
        )
        assert (
            "unsafeTex_metadata = /* unsupported CUDA resource query: "
            "metadata unavailable for sampler2D assignment */ CglResourceQueryInfo{};"
            in cuda_code
        )
        assert (
            "int2 unsafeTexSize = cgl_textureSize_sampler2D"
            "(unsafeTex_metadata, 0);" in cuda_code
        )
        assert (
            "int2 selectedTexSize = cgl_textureSize_sampler2D(colorMap_metadata"
            not in cuda_code
        )
        assert "selectedTex_metadata = (choosePrimary()" not in cuda_code
        assert "textureSize(" not in cuda_code
        assert "imageSize(" not in cuda_code

    def test_resource_query_control_flow_assigned_aliases_update_cuda_metadata(self):
        source_code = """
        shader ResourceQueryControlFlowAssignedAliases {
            sampler2d colorMap;
            sampler2d fallbackMap;
            image2D imageMap;
            image2D fallbackImage;
            sampler2d textureGrid[4];
            image2D imageGrid[4];

            void consume(sampler2d tex, image2D img) {
                ivec2 texSize = textureSize(tex, 0);
                ivec2 imgSize = imageSize(img);
            }

            compute {
                void main(int mode, int slot) {
                    sampler2d loopTex = colorMap;
                    image2D loopImage = imageMap;
                    for (int i = 0; i < 4; i++) {
                        if (i == slot) {
                            loopTex = textureGrid[i];
                            loopImage = imageGrid[i];
                            continue;
                        }
                        if (i == 3) {
                            loopTex = fallbackMap;
                            loopImage = fallbackImage;
                            break;
                        }
                    }
                    ivec2 loopTexSize = textureSize(loopTex, 0);
                    ivec2 loopImageSize = imageSize(loopImage);
                    consume(loopTex, loopImage);

                    sampler2d switchTex = colorMap;
                    image2D switchImage = imageMap;
                    switch (mode) {
                        case 0:
                            switchTex = textureGrid[slot];
                            switchImage = imageGrid[slot];
                            break;
                        case 1:
                            switchTex = fallbackMap;
                            switchImage = fallbackImage;
                            break;
                        default:
                            switchTex = colorMap;
                            switchImage = imageMap;
                    }
                    ivec2 switchTexSize = textureSize(switchTex, 0);
                    ivec2 switchImageSize = imageSize(switchImage);
                    consume(switchTex, switchImage);

                    sampler2d matchTex = colorMap;
                    match mode {
                        0 => {
                            matchTex = textureGrid[slot];
                        }
                        _ => {
                            matchTex = fallbackMap;
                        }
                    }
                    ivec2 matchTexSize = textureSize(matchTex, 0);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "CglResourceQueryInfo colorMap_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo fallbackMap_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo imageMap_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo fallbackImage_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo textureGrid_metadata[4] = {};" in cuda_code
        assert "CglResourceQueryInfo imageGrid_metadata[4] = {};" in cuda_code
        assert "CglResourceQueryInfo loopTex_metadata = colorMap_metadata;" in cuda_code
        assert (
            "CglResourceQueryInfo loopImage_metadata = imageMap_metadata;" in cuda_code
        )
        assert "loopTex_metadata = textureGrid_metadata[i];" in cuda_code
        assert "loopImage_metadata = imageGrid_metadata[i];" in cuda_code
        assert "loopTex_metadata = fallbackMap_metadata;" in cuda_code
        assert "loopImage_metadata = fallbackImage_metadata;" in cuda_code
        assert (
            "int2 loopTexSize = cgl_textureSize_sampler2D"
            "(loopTex_metadata, 0);" in cuda_code
        )
        assert (
            "int2 loopImageSize = cgl_imageSize_image2D"
            "(loopImage_metadata);" in cuda_code
        )
        assert (
            "consume(loopTex, loopTex_metadata, loopImage, loopImage_metadata);"
            in cuda_code
        )
        assert (
            "CglResourceQueryInfo switchTex_metadata = colorMap_metadata;" in cuda_code
        )
        assert (
            "CglResourceQueryInfo switchImage_metadata = imageMap_metadata;"
            in cuda_code
        )
        assert "switchTex_metadata = textureGrid_metadata[slot];" in cuda_code
        assert "switchImage_metadata = imageGrid_metadata[slot];" in cuda_code
        assert "switchTex_metadata = fallbackMap_metadata;" in cuda_code
        assert "switchImage_metadata = fallbackImage_metadata;" in cuda_code
        assert "switchTex_metadata = colorMap_metadata;" in cuda_code
        assert "switchImage_metadata = imageMap_metadata;" in cuda_code
        assert (
            "int2 switchTexSize = cgl_textureSize_sampler2D"
            "(switchTex_metadata, 0);" in cuda_code
        )
        assert (
            "int2 switchImageSize = cgl_imageSize_image2D"
            "(switchImage_metadata);" in cuda_code
        )
        assert (
            "consume(switchTex, switchTex_metadata, switchImage, "
            "switchImage_metadata);" in cuda_code
        )
        assert (
            "CglResourceQueryInfo matchTex_metadata = colorMap_metadata;" in cuda_code
        )
        assert "matchTex_metadata = textureGrid_metadata[slot];" in cuda_code
        assert "matchTex_metadata = fallbackMap_metadata;" in cuda_code
        assert (
            "int2 matchTexSize = cgl_textureSize_sampler2D"
            "(matchTex_metadata, 0);" in cuda_code
        )
        assert "continue;" in cuda_code
        assert "break;" in cuda_code
        assert "textureSize(" not in cuda_code
        assert "imageSize(" not in cuda_code

    def test_resource_query_for_clause_assignments_update_cuda_metadata(self):
        source_code = """
        shader ResourceQueryForClauseAssignedAliases {
            sampler2d colorMap;
            sampler2d fallbackMap;
            image2D imageMap;
            image2D fallbackImage;
            sampler2d textureGrid[4];
            image2D imageGrid[4];

            void consume(sampler2d tex, image2D img) {
                ivec2 texSize = textureSize(tex, 0);
                ivec2 imgSize = imageSize(img);
            }

            compute {
                void main(int slot) {
                    sampler2d updateTex = colorMap;
                    int i = 0;
                    for (; i < 1; updateTex = textureGrid[slot]) {
                        i = i + 1;
                    }
                    ivec2 updateTexSize = textureSize(updateTex, 0);

                    sampler2d initTex = colorMap;
                    image2D initImage = imageMap;
                    int j = 0;
                    for (initTex = fallbackMap; j < 1; initImage = fallbackImage) {
                        j = j + 1;
                    }
                    ivec2 initTexSize = textureSize(initTex, 0);
                    ivec2 initImageSize = imageSize(initImage);
                    consume(initTex, initImage);

                    sampler2d chainA = colorMap;
                    sampler2d chainB = fallbackMap;
                    int k = 0;
                    for (; k < 1; chainB = chainA) {
                        chainA = textureGrid[slot];
                        k = k + 1;
                    }
                    ivec2 chainSize = textureSize(chainB, 0);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "CglResourceQueryInfo colorMap_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo fallbackMap_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo imageMap_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo fallbackImage_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo textureGrid_metadata[4] = {};" in cuda_code
        assert (
            "for (; (i < 1); updateTex = textureGrid[slot], "
            "updateTex_metadata = textureGrid_metadata[slot]) {" in cuda_code
        )
        assert (
            "int2 updateTexSize = cgl_textureSize_sampler2D"
            "(updateTex_metadata, 0);" in cuda_code
        )
        assert (
            "for (initTex = fallbackMap, initTex_metadata = fallbackMap_metadata; "
            "(j < 1); initImage = fallbackImage, "
            "initImage_metadata = fallbackImage_metadata) {" in cuda_code
        )
        assert (
            "int2 initTexSize = cgl_textureSize_sampler2D"
            "(initTex_metadata, 0);" in cuda_code
        )
        assert (
            "int2 initImageSize = cgl_imageSize_image2D"
            "(initImage_metadata);" in cuda_code
        )
        assert (
            "consume(initTex, initTex_metadata, initImage, initImage_metadata);"
            in cuda_code
        )
        assert (
            "for (; (k < 1); chainB = chainA, "
            "chainB_metadata = chainA_metadata) {" in cuda_code
        )
        assert "chainA_metadata = textureGrid_metadata[slot];" in cuda_code
        assert (
            "int2 chainSize = cgl_textureSize_sampler2D(chainB_metadata, 0);"
            in cuda_code
        )
        assert "textureSize(" not in cuda_code
        assert "imageSize(" not in cuda_code

    def test_resource_query_ternary_returned_aliases_update_cuda_metadata(self):
        source_code = """
        shader ResourceQueryTernaryReturnedAliases {
            sampler2d colorMap;
            sampler2d fallbackMap;
            sampler2d textureGrid[4];
            bool flags[4];

            sampler2d chooseBranchParam(
                bool usePrimary,
                sampler2d firstTex,
                sampler2d secondTex
            ) {
                return usePrimary ? firstTex : secondTex;
            }

            sampler2d chooseBranchGrid(
                bool usePrimary,
                sampler2d texs[4],
                int slot
            ) {
                return usePrimary ? texs[slot] : texs[slot + 1];
            }

            sampler2d chooseGlobalBranch(bool usePrimary) {
                return usePrimary ? colorMap : fallbackMap;
            }

            int nextFlag() {
                return 1;
            }

            void consume(sampler2d tex) {
                ivec2 texSize = textureSize(tex, 0);
            }

            compute {
                void main(bool usePrimary, bool useAlt, int slot) {
                    sampler2d selected = colorMap;
                    if (usePrimary) {
                        selected =
                            chooseBranchGrid(useAlt, textureGrid, slot);
                    } else {
                        selected = chooseGlobalBranch(useAlt);
                    }
                    ivec2 selectedSize = textureSize(selected, 0);
                    consume(selected);

                    int i = 0;
                    for (
                        ;
                        i < 1;
                        selected =
                            chooseBranchParam(useAlt, fallbackMap, colorMap)
                    ) {
                        i = i + 1;
                    }
                    ivec2 updateSize = textureSize(selected, 0);

                    selected =
                        chooseBranchParam(flags[nextFlag()], fallbackMap, colorMap);
                    ivec2 unsafeSelectorSize = textureSize(selected, 0);
                    consume(selected);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert "CglResourceQueryInfo colorMap_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo fallbackMap_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo textureGrid_metadata[4] = {};" in cuda_code
        assert (
            "CglResourceQueryInfo selected_metadata = colorMap_metadata;" in cuda_code
        )
        assert (
            "selected_metadata = (useAlt ? textureGrid_metadata[slot] : "
            "textureGrid_metadata[(slot + 1)]);" in cuda_code
        )
        assert (
            "selected_metadata = (useAlt ? colorMap_metadata : "
            "fallbackMap_metadata);" in cuda_code
        )
        assert (
            "int2 selectedSize = cgl_textureSize_sampler2D"
            "(selected_metadata, 0);" in cuda_code
        )
        assert "consume(selected, selected_metadata);" in cuda_code
        assert (
            "for (; (i < 1); selected = chooseBranchParam"
            "(useAlt, fallbackMap, colorMap), selected_metadata = "
            "(useAlt ? fallbackMap_metadata : colorMap_metadata)) {" in cuda_code
        )
        assert (
            "int2 updateSize = cgl_textureSize_sampler2D"
            "(selected_metadata, 0);" in cuda_code
        )
        assert (
            "selected_metadata = /* unsupported CUDA resource query: metadata "
            "unavailable for sampler2D assignment */ CglResourceQueryInfo{};"
            in cuda_code
        )
        assert (
            "int2 unsafeSelectorSize = cgl_textureSize_sampler2D"
            "(selected_metadata, 0);" in cuda_code
        )
        assert "flags[nextFlag()] ? fallbackMap_metadata" not in cuda_code
        assert "flags[nextFlag()] ? colorMap_metadata" not in cuda_code
        assert "metadata unavailable for sampler2D argument tex" not in cuda_code
        assert "textureSize(" not in cuda_code

    def test_resource_query_chained_returned_aliases_update_cuda_metadata(self):
        source_code = """
        shader ResourceQueryChainedReturnedAliases {
            sampler2d colorMap;
            sampler2d fallbackMap;
            sampler2d textures[4];

            sampler2d chooseParam(sampler2d tex) {
                return tex;
            }

            sampler2d chooseSlot(sampler2d texs[4], int slot) {
                return texs[slot];
            }

            sampler2d chooseChain(sampler2d texs[4], int slot) {
                return chooseParam(chooseSlot(texs, slot));
            }

            sampler2d chooseGlobalChain() {
                return chooseParam(colorMap);
            }

            sampler2d chooseNested(
                bool useGlobal,
                sampler2d texs[4],
                int slot
            ) {
                return useGlobal ? chooseGlobalChain() : chooseChain(texs, slot);
            }

            void consume(sampler2d tex) {
                ivec2 dims = textureSize(tex, 0);
            }

            compute {
                void main(bool useGlobal, int slot) {
                    sampler2d selected = fallbackMap;
                    selected = chooseNested(useGlobal, textures, slot);
                    ivec2 selectedSize = textureSize(selected, 0);
                    consume(chooseNested(useGlobal, textures, slot + 1));
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "CglResourceQueryInfo colorMap_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo fallbackMap_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo textures_metadata[4] = {};" in cuda_code
        assert (
            "CglResourceQueryInfo selected_metadata = fallbackMap_metadata;"
            in cuda_code
        )
        assert (
            "selected_metadata = (useGlobal ? colorMap_metadata : "
            "textures_metadata[slot]);" in cuda_code
        )
        assert (
            "int2 selectedSize = cgl_textureSize_sampler2D"
            "(selected_metadata, 0);" in cuda_code
        )
        assert (
            "consume(chooseNested(useGlobal, textures, (slot + 1)), "
            "(useGlobal ? colorMap_metadata : textures_metadata[(slot + 1)]));"
            in cuda_code
        )
        assert "metadata unavailable for sampler2D assignment" not in cuda_code
        assert "metadata unavailable for sampler2D argument tex" not in cuda_code
        assert "textureSize(" not in cuda_code

    def test_resource_query_local_returned_aliases_update_cuda_metadata(self):
        source_code = """
        shader ResourceQueryLocalReturnedAliases {
            sampler2d colorMap;
            sampler2d fallbackMap;
            sampler2d textures[4];

            sampler2d chooseLocalGlobal() {
                sampler2d alias = colorMap;
                return alias;
            }

            sampler2d chooseLocalSlot(sampler2d texs[4], int slot) {
                sampler2d alias = texs[slot];
                return alias;
            }

            sampler2d chooseLocalTernary(
                bool useGlobal,
                sampler2d texs[4],
                int slot
            ) {
                sampler2d alias =
                    useGlobal ? chooseLocalGlobal() : chooseLocalSlot(texs, slot);
                return alias;
            }

            void consume(sampler2d tex) {
                ivec2 dims = textureSize(tex, 0);
            }

            compute {
                void main(bool useGlobal, int slot) {
                    sampler2d selected = fallbackMap;
                    selected = chooseLocalTernary(useGlobal, textures, slot);
                    ivec2 selectedSize = textureSize(selected, 0);
                    consume(chooseLocalTernary(useGlobal, textures, slot + 1));
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "CglResourceQueryInfo colorMap_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo fallbackMap_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo textures_metadata[4] = {};" in cuda_code
        assert (
            "CglResourceQueryInfo selected_metadata = fallbackMap_metadata;"
            in cuda_code
        )
        assert (
            "selected_metadata = (useGlobal ? colorMap_metadata : "
            "textures_metadata[slot]);" in cuda_code
        )
        assert (
            "int2 selectedSize = cgl_textureSize_sampler2D"
            "(selected_metadata, 0);" in cuda_code
        )
        assert (
            "consume(chooseLocalTernary(useGlobal, textures, (slot + 1)), "
            "(useGlobal ? colorMap_metadata : textures_metadata[(slot + 1)]));"
            in cuda_code
        )
        assert "metadata unavailable for sampler2D assignment" not in cuda_code
        assert "metadata unavailable for sampler2D argument tex" not in cuda_code
        assert "textureSize(" not in cuda_code

    def test_resource_query_local_returned_aliases_reject_non_resource_locals(self):
        source_code = """
        shader ResourceQueryLocalReturnedAliasWithWork {
            sampler2d colorMap;

            int nextTicket() {
                return 1;
            }

            sampler2d chooseWithLocalWork() {
                int ticket = nextTicket();
                sampler2d alias = colorMap;
                return alias;
            }

            compute {
                void main() {
                    sampler2d selected = chooseWithLocalWork();
                    ivec2 selectedSize = textureSize(selected, 0);
                    ivec2 directSize = textureSize(chooseWithLocalWork(), 0);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert "cudaTextureObject_t selected = chooseWithLocalWork();" in cuda_code
        assert (
            "int2 selectedSize = /* unsupported CUDA resource query: "
            "textureSize metadata unavailable on sampler2D */ make_int2(0, 0);"
            in cuda_code
        )
        assert (
            "int2 directSize = /* unsupported CUDA resource query: "
            "textureSize metadata unavailable on sampler2D */ make_int2(0, 0);"
            in cuda_code
        )
        assert "cgl_textureSize_sampler2D(colorMap_metadata" not in cuda_code

    def test_resource_query_returned_resources_emit_cuda_metadata_diagnostics(self):
        source_code = """
        struct ResourceBundle {
            sampler2d tex;
            image2D img;
        };

        shader ReturnedResourceQueries {
            sampler2d colorMap;
            image2D imageMap;

            sampler2d chooseTex() {
                return colorMap;
            }

            image2D chooseImage() {
                return imageMap;
            }

            ResourceBundle chooseBundle() {
                ResourceBundle bundle;
                bundle.tex = colorMap;
                bundle.img = imageMap;
                return bundle;
            }

            void consume(sampler2d tex, image2D img) {
                ivec2 texSize = textureSize(tex, 0);
                ivec2 imgSize = imageSize(img);
            }

            compute {
                void main() {
                    ivec2 directTexSize = textureSize(chooseTex(), 0);
                    int directLevels = textureQueryLevels(chooseTex());
                    ivec2 directImageSize = imageSize(chooseImage());
                    ResourceBundle bundle = chooseBundle();
                    ivec2 bundleTexSize = textureSize(bundle.tex, 0);
                    ivec2 bundleImageSize = imageSize(bundle.img);
                    consume(chooseTex(), chooseImage());
                    consume(bundle.tex, bundle.img);
                    consume(chooseBundle().tex, chooseBundle().img);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert (
            "__device__ void consume(cudaTextureObject_t tex, "
            "CglResourceQueryInfo tex_metadata, cudaSurfaceObject_t img, "
            "CglResourceQueryInfo img_metadata)" in cuda_code
        )
        assert "CglResourceQueryInfo colorMap_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo imageMap_metadata = {};" in cuda_code
        assert (
            "int2 directTexSize = cgl_textureSize_sampler2D"
            "(colorMap_metadata, 0);" in cuda_code
        )
        assert (
            "int directLevels = cgl_textureQueryLevels_sampler2D"
            "(colorMap_metadata);" in cuda_code
        )
        assert (
            "int2 directImageSize = cgl_imageSize_image2D"
            "(imageMap_metadata);" in cuda_code
        )
        assert "bundle.tex_metadata = colorMap_metadata;" in cuda_code
        assert "bundle.img_metadata = imageMap_metadata;" in cuda_code
        assert (
            "int2 bundleTexSize = cgl_textureSize_sampler2D"
            "(bundle.tex_metadata, 0);" in cuda_code
        )
        assert (
            "int2 bundleImageSize = cgl_imageSize_image2D(bundle.img_metadata);"
            in cuda_code
        )
        assert (
            "consume(chooseTex(), colorMap_metadata, chooseImage(), "
            "imageMap_metadata);" in cuda_code
        )
        assert (
            "consume(bundle.tex, bundle.tex_metadata, bundle.img, "
            "bundle.img_metadata);" in cuda_code
        )
        assert (
            "consume(chooseBundle().tex, /* unsupported CUDA resource query: "
            "metadata unavailable for sampler2D argument tex */ "
            "CglResourceQueryInfo{}, chooseBundle().img, /* unsupported CUDA "
            "resource query: metadata unavailable for image2D argument img */ "
            "CglResourceQueryInfo{});" in cuda_code
        )
        assert "consume(chooseTex(), chooseImage());" not in cuda_code
        assert "consume(bundle.tex, bundle.img);" not in cuda_code
        assert "consume(chooseBundle().tex, chooseBundle().img);" not in cuda_code
        assert "textureSize(" not in cuda_code
        assert "textureQueryLevels(" not in cuda_code
        assert "imageSize(" not in cuda_code

    def test_resource_query_struct_member_call_objects_use_cuda_metadata_for_queries(
        self,
    ):
        """Test call-object member resource queries can read returned sidecars."""
        source_code = """
        struct ResourceBundle {
            sampler2d tex;
            sampler2DMS msTex;
            image2D img;
        };

        shader ReturnedResourceQueryCallObjects {
            sampler2d colorMap;
            sampler2DMS samplesMap;
            image2D imageMap;

            ResourceBundle chooseBundle() {
                return ResourceBundle(colorMap, samplesMap, imageMap);
            }

            ResourceBundle chooseLocalBundle() {
                ResourceBundle bundle;
                bundle.tex = colorMap;
                bundle.msTex = samplesMap;
                bundle.img = imageMap;
                return bundle;
            }

            compute {
                void main() {
                    ivec2 directCallMember = textureSize(chooseBundle().tex, 0);
                    int directCallLevels = textureQueryLevels(chooseBundle().tex);
                    int directCallSamples = textureSamples(chooseBundle().msTex);
                    ivec2 directCallImage = imageSize(chooseLocalBundle().img);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "struct CglResourceQueryInfo" in cuda_code
        assert "CglResourceQueryInfo tex_metadata;" in cuda_code
        assert "CglResourceQueryInfo msTex_metadata;" in cuda_code
        assert "CglResourceQueryInfo img_metadata;" in cuda_code
        assert (
            "return ResourceBundle{colorMap, colorMap_metadata, samplesMap, "
            "samplesMap_metadata, imageMap, imageMap_metadata};" in cuda_code
        )
        assert (
            "int2 directCallMember = cgl_textureSize_sampler2D"
            "(chooseBundle().tex_metadata, 0);" in cuda_code
        )
        assert (
            "int directCallLevels = cgl_textureQueryLevels_sampler2D"
            "(chooseBundle().tex_metadata);" in cuda_code
        )
        assert (
            "int directCallSamples = cgl_textureSamples_sampler2DMS"
            "(chooseBundle().msTex_metadata);" in cuda_code
        )
        assert (
            "int2 directCallImage = cgl_imageSize_image2D"
            "(chooseLocalBundle().img_metadata);" in cuda_code
        )
        assert "textureSize metadata unavailable on sampler2D" not in cuda_code
        assert "textureSamples metadata unavailable on sampler2DMS" not in cuda_code
        assert "imageSize metadata unavailable on image2D" not in cuda_code
        assert "textureSize(" not in cuda_code
        assert "textureSamples(" not in cuda_code
        assert "textureQueryLevels(" not in cuda_code
        assert "imageSize(" not in cuda_code

    def test_resource_query_struct_pointer_call_objects_use_cuda_metadata_for_queries(
        self,
    ):
        """Test pointer-returned struct member queries read CUDA sidecars."""
        source_code = """
        struct ResourceBundle {
            sampler2d tex;
            sampler2DMS msTex;
            image2D img;
        };

        shader PointerReturnedResourceQueryCallObjects {
            fn chooseBundle(ResourceBundle* bundle) -> ResourceBundle* {
                return bundle;
            }

            fn chooseLocalBundle(ResourceBundle* bundle) -> ResourceBundle* {
                ResourceBundle* alias = chooseBundle(bundle);
                return alias;
            }

            compute {
                void main(ResourceBundle* bundle) {
                    ivec2 pointerTex = textureSize(chooseBundle(bundle)->tex, 0);
                    int pointerLevels = textureQueryLevels(
                        chooseBundle(bundle)->tex
                    );
                    int pointerSamples = textureSamples(
                        chooseLocalBundle(bundle)->msTex
                    );
                    ivec2 pointerImage = imageSize(chooseLocalBundle(bundle)->img);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "struct CglResourceQueryInfo" in cuda_code
        assert "CglResourceQueryInfo tex_metadata;" in cuda_code
        assert "CglResourceQueryInfo msTex_metadata;" in cuda_code
        assert "CglResourceQueryInfo img_metadata;" in cuda_code
        assert (
            "__device__ ResourceBundle* chooseBundle(ResourceBundle* bundle)"
            in cuda_code
        )
        assert "ResourceBundle* alias = chooseBundle(bundle);" in cuda_code
        assert (
            "int2 pointerTex = cgl_textureSize_sampler2D"
            "(chooseBundle(bundle)->tex_metadata, 0);" in cuda_code
        )
        assert (
            "int pointerLevels = cgl_textureQueryLevels_sampler2D"
            "(chooseBundle(bundle)->tex_metadata);" in cuda_code
        )
        assert (
            "int pointerSamples = cgl_textureSamples_sampler2DMS"
            "(chooseLocalBundle(bundle)->msTex_metadata);" in cuda_code
        )
        assert (
            "int2 pointerImage = cgl_imageSize_image2D"
            "(chooseLocalBundle(bundle)->img_metadata);" in cuda_code
        )
        assert "textureSize metadata unavailable on sampler2D" not in cuda_code
        assert "textureSamples metadata unavailable on sampler2DMS" not in cuda_code
        assert "imageSize metadata unavailable on image2D" not in cuda_code
        assert "textureSize(" not in cuda_code
        assert "textureSamples(" not in cuda_code
        assert "textureQueryLevels(" not in cuda_code
        assert "imageSize(" not in cuda_code

    def test_resource_query_struct_pointer_array_call_objects_use_cuda_metadata(
        self,
    ):
        """Test pointer-returned struct array-member queries read CUDA sidecars."""
        source_code = """
        struct ResourceBundle {
            sampler2d textures[3];
            sampler2DMS msTextures[2];
            image2D images[3];
            image2DMS msImages[2];
        };

        shader PointerReturnedResourceArrayQueryCallObjects {
            fn chooseBundle(ResourceBundle* bundle) -> ResourceBundle* {
                return bundle;
            }

            fn chooseLocalBundle(ResourceBundle* bundle) -> ResourceBundle* {
                ResourceBundle* alias = chooseBundle(bundle);
                return alias;
            }

            compute {
                void main(ResourceBundle* bundle, int slot, int sampleSlot) {
                    ivec2 pointerTex =
                        textureSize(chooseBundle(bundle)->textures[slot], 0);
                    int pointerLevels =
                        textureQueryLevels(chooseBundle(bundle)->textures[slot]);
                    int pointerSamples =
                        textureSamples(
                            chooseLocalBundle(bundle)->msTextures[sampleSlot]
                        );
                    ivec2 pointerImage =
                        imageSize(chooseLocalBundle(bundle)->images[slot]);
                    int pointerImageSamples =
                        imageSamples(
                            chooseLocalBundle(bundle)->msImages[sampleSlot]
                        );
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "struct CglResourceQueryInfo" in cuda_code
        assert "CglResourceQueryInfo textures_metadata[3];" in cuda_code
        assert "CglResourceQueryInfo msTextures_metadata[2];" in cuda_code
        assert "CglResourceQueryInfo images_metadata[3];" in cuda_code
        assert "CglResourceQueryInfo msImages_metadata[2];" in cuda_code
        assert (
            "int2 pointerTex = cgl_textureSize_sampler2D"
            "(chooseBundle(bundle)->textures_metadata[slot], 0);" in cuda_code
        )
        assert (
            "int pointerLevels = cgl_textureQueryLevels_sampler2D"
            "(chooseBundle(bundle)->textures_metadata[slot]);" in cuda_code
        )
        assert (
            "int pointerSamples = cgl_textureSamples_sampler2DMS"
            "(chooseLocalBundle(bundle)->msTextures_metadata[sampleSlot]);" in cuda_code
        )
        assert (
            "int2 pointerImage = cgl_imageSize_image2D"
            "(chooseLocalBundle(bundle)->images_metadata[slot]);" in cuda_code
        )
        assert (
            "int pointerImageSamples = cgl_imageSamples_image2DMS"
            "(chooseLocalBundle(bundle)->msImages_metadata[sampleSlot]);" in cuda_code
        )
        assert "textureSize metadata unavailable on sampler2D" not in cuda_code
        assert "textureSamples metadata unavailable on sampler2DMS" not in cuda_code
        assert "imageSize metadata unavailable on image2D" not in cuda_code
        assert "imageSamples metadata unavailable on image2DMS" not in cuda_code
        assert "textureSize(" not in cuda_code
        assert "textureSamples(" not in cuda_code
        assert "textureQueryLevels(" not in cuda_code
        assert "imageSize(" not in cuda_code
        assert "imageSamples(" not in cuda_code

    def test_resource_query_struct_constructors_forward_cuda_member_metadata(self):
        source_code = """
        struct ResourceBundle {
            sampler2d tex;
            image2D img;
        };

        shader ResourceQueryStructConstructors {
            sampler2d colorMap;
            image2D imageMap;

            compute {
                void main() {
                    ResourceBundle bundle = ResourceBundle(colorMap, imageMap);
                    ivec2 texDims = textureSize(bundle.tex, 0);
                    ivec2 imageDims = imageSize(bundle.img);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert (
            "ResourceBundle bundle = ResourceBundle{"
            "colorMap, colorMap_metadata, imageMap, imageMap_metadata};" in cuda_code
        )
        assert (
            "int2 texDims = cgl_textureSize_sampler2D"
            "(bundle.tex_metadata, 0);" in cuda_code
        )
        assert (
            "int2 imageDims = cgl_imageSize_image2D(bundle.img_metadata);" in cuda_code
        )
        assert "metadata unavailable for sampler2D argument tex" not in cuda_code
        assert "metadata unavailable for image2D argument img" not in cuda_code
        assert "textureSize(" not in cuda_code
        assert "imageSize(" not in cuda_code

    def test_resource_query_reference_parameters_emit_cuda_metadata(self):
        source_code = """
        shader ResourceReferenceQueries {
            sampler2d colorMap;
            image2D images[2];

            void consumeRefs(sampler2d& tex, image2D& img) {
                ivec2 texDims = textureSize(tex, 0);
                ivec2 imageDims = imageSize(img);
            }

            compute {
                void main(int slot) {
                    consumeRefs(colorMap, images[slot]);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "CglResourceQueryInfo colorMap_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo images_metadata[2] = {};" in cuda_code
        assert (
            "__device__ void consumeRefs(const cudaTextureObject_t& tex, "
            "CglResourceQueryInfo tex_metadata, const cudaSurfaceObject_t& img, "
            "CglResourceQueryInfo img_metadata)" in cuda_code
        )
        assert "int2 texDims = cgl_textureSize_sampler2D(tex_metadata, 0);" in cuda_code
        assert "int2 imageDims = cgl_imageSize_image2D(img_metadata);" in cuda_code
        assert (
            "consumeRefs(colorMap, colorMap_metadata, images[slot], "
            "images_metadata[slot]);" in cuda_code
        )
        assert "sampler2D&" not in cuda_code
        assert "image2D&" not in cuda_code
        assert "metadata unavailable for sampler2D argument tex" not in cuda_code
        assert "metadata unavailable for image2D argument img" not in cuda_code
        assert "textureSize(" not in cuda_code
        assert "imageSize(" not in cuda_code

    def test_resource_query_simple_returned_resources_forward_cuda_metadata(self):
        source_code = """
        shader ReturnedResourceQueries {
            sampler2d colorMap;
            image2D imageMap;
            sampler2d textures[2];
            image2D images[2];

            sampler2d chooseGlobalTex() {
                return colorMap;
            }

            image2D chooseGlobalImage() {
                return imageMap;
            }

            sampler2d chooseParamTex(sampler2d tex) {
                return tex;
            }

            image2D chooseParamImage(image2D img) {
                return img;
            }

            void consume(sampler2d tex, image2D img) {
                ivec2 texSize = textureSize(tex, 0);
                ivec2 imgSize = imageSize(img);
            }

            compute {
                void main(int slot) {
                    sampler2d aliasTex = chooseParamTex(textures[slot]);
                    image2D aliasImage = chooseParamImage(images[slot]);
                    ivec2 directGlobalTexSize = textureSize(chooseGlobalTex(), 0);
                    int directGlobalLevels = textureQueryLevels(chooseGlobalTex());
                    ivec2 directGlobalImageSize = imageSize(chooseGlobalImage());
                    ivec2 aliasTexSize = textureSize(aliasTex, 0);
                    ivec2 aliasImageSize = imageSize(aliasImage);
                    consume(chooseParamTex(textures[slot]), chooseParamImage(images[slot]));
                    consume(chooseGlobalTex(), chooseGlobalImage());
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "CglResourceQueryInfo colorMap_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo imageMap_metadata = {};" in cuda_code
        assert "CglResourceQueryInfo textures_metadata[2] = {};" in cuda_code
        assert "CglResourceQueryInfo images_metadata[2] = {};" in cuda_code
        assert (
            "int2 directGlobalTexSize = cgl_textureSize_sampler2D"
            "(colorMap_metadata, 0);" in cuda_code
        )
        assert (
            "int directGlobalLevels = cgl_textureQueryLevels_sampler2D"
            "(colorMap_metadata);" in cuda_code
        )
        assert (
            "int2 directGlobalImageSize = cgl_imageSize_image2D"
            "(imageMap_metadata);" in cuda_code
        )
        assert (
            "int2 aliasTexSize = cgl_textureSize_sampler2D"
            "(textures_metadata[slot], 0);" in cuda_code
        )
        assert (
            "int2 aliasImageSize = cgl_imageSize_image2D"
            "(images_metadata[slot]);" in cuda_code
        )
        assert (
            "consume(chooseParamTex(textures[slot]), textures_metadata[slot], "
            "chooseParamImage(images[slot]), images_metadata[slot]);" in cuda_code
        )
        assert (
            "consume(chooseGlobalTex(), colorMap_metadata, chooseGlobalImage(), "
            "imageMap_metadata);" in cuda_code
        )
        assert "metadata unavailable for sampler2D argument tex" not in cuda_code
        assert "metadata unavailable for image2D argument img" not in cuda_code
        assert "textureSize(" not in cuda_code
        assert "textureQueryLevels(" not in cuda_code
        assert "imageSize(" not in cuda_code

    def test_resource_query_returned_resource_array_elements_forward_cuda_metadata(
        self,
    ):
        """Test CUDA query sidecars follow returned resource-array elements."""
        source_code = """
        shader ReturnedResourceArrayQueries {
            sampler2d textures[3];
            image2D images[3];
            sampler2d textureGrid[2][3];
            image2D imageGrid[2][3];

            sampler2d chooseGlobalTex(int slot) {
                return textures[slot];
            }

            image2D chooseGlobalImage(int slot) {
                return images[slot];
            }

            sampler2d chooseGlobalLiteralTex() {
                return textures[1];
            }

            sampler2d chooseParamTex(sampler2d texs[3], int slot) {
                return texs[slot];
            }

            image2D chooseParamImage(image2D imgs[3], int slot) {
                return imgs[slot];
            }

            sampler2d chooseNestedTex(sampler2d texs[][3], int layer, int slot) {
                return texs[layer][slot];
            }

            image2D chooseNestedImage(image2D imgs[][3], int layer, int slot) {
                return imgs[layer][slot];
            }

            void consume(sampler2d tex, image2D img) {
                ivec2 texSize = textureSize(tex, 0);
                ivec2 imgSize = imageSize(img);
            }

            compute {
                void main(int layer, int slot) {
                    sampler2d aliasTex = chooseParamTex(textures, slot);
                    image2D aliasImage = chooseParamImage(images, slot);
                    ivec2 globalTexSize = textureSize(chooseGlobalTex(slot), 0);
                    int globalLevels = textureQueryLevels(chooseGlobalLiteralTex());
                    ivec2 globalImageSize = imageSize(chooseGlobalImage(slot));
                    ivec2 aliasTexSize = textureSize(aliasTex, 0);
                    ivec2 aliasImageSize = imageSize(aliasImage);
                    ivec2 nestedTexSize =
                        textureSize(chooseNestedTex(textureGrid, layer, slot), 0);
                    ivec2 nestedImageSize =
                        imageSize(chooseNestedImage(imageGrid, layer, slot));
                    consume(
                        chooseParamTex(textureGrid[layer], slot),
                        chooseParamImage(imageGrid[layer], slot)
                    );
                    consume(
                        chooseNestedTex(textureGrid, layer, slot),
                        chooseNestedImage(imageGrid, layer, slot)
                    );
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "CglResourceQueryInfo textures_metadata[3] = {};" in cuda_code
        assert "CglResourceQueryInfo images_metadata[3] = {};" in cuda_code
        assert "CglResourceQueryInfo textureGrid_metadata[2][3] = {};" in cuda_code
        assert "CglResourceQueryInfo imageGrid_metadata[2][3] = {};" in cuda_code
        assert (
            "int2 globalTexSize = cgl_textureSize_sampler2D"
            "(textures_metadata[slot], 0);" in cuda_code
        )
        assert (
            "int globalLevels = cgl_textureQueryLevels_sampler2D"
            "(textures_metadata[1]);" in cuda_code
        )
        assert (
            "int2 globalImageSize = cgl_imageSize_image2D"
            "(images_metadata[slot]);" in cuda_code
        )
        assert (
            "int2 aliasTexSize = cgl_textureSize_sampler2D"
            "(textures_metadata[slot], 0);" in cuda_code
        )
        assert (
            "int2 aliasImageSize = cgl_imageSize_image2D"
            "(images_metadata[slot]);" in cuda_code
        )
        assert (
            "int2 nestedTexSize = cgl_textureSize_sampler2D"
            "(textureGrid_metadata[layer][slot], 0);" in cuda_code
        )
        assert (
            "int2 nestedImageSize = cgl_imageSize_image2D"
            "(imageGrid_metadata[layer][slot]);" in cuda_code
        )
        assert (
            "consume(chooseParamTex(textureGrid[layer], slot), "
            "textureGrid_metadata[layer][slot], "
            "chooseParamImage(imageGrid[layer], slot), "
            "imageGrid_metadata[layer][slot]);" in cuda_code
        )
        assert (
            "consume(chooseNestedTex(textureGrid, layer, slot), "
            "textureGrid_metadata[layer][slot], "
            "chooseNestedImage(imageGrid, layer, slot), "
            "imageGrid_metadata[layer][slot]);" in cuda_code
        )
        assert "metadata unavailable for sampler2D argument tex" not in cuda_code
        assert "metadata unavailable for image2D argument img" not in cuda_code
        assert "textureSize(" not in cuda_code
        assert "textureQueryLevels(" not in cuda_code
        assert "imageSize(" not in cuda_code

    def test_resource_query_returned_resource_array_element_expressions_forward_cuda_metadata(
        self,
    ):
        """Test CUDA sidecars follow safe computed returned-array indices."""
        source_code = """
        shader ReturnedResourceArrayExpressionQueries {
            sampler2d textures[4];
            image2D images[4];
            sampler2d textureGrid[2][4];
            image2D imageGrid[2][4];

            sampler2d chooseGlobalOffsetTex(int slot) {
                return textures[slot + 1];
            }

            image2D chooseGlobalOffsetImage(int slot) {
                return images[slot - 1];
            }

            sampler2d chooseParamOffsetTex(sampler2d texs[4], int slot, int offset) {
                return texs[slot + offset];
            }

            image2D chooseParamOffsetImage(image2D imgs[4], int slot, int offset) {
                return imgs[slot + offset];
            }

            sampler2d chooseNestedOffsetTex(
                sampler2d texs[][4],
                int layer,
                int slot,
                int offset
            ) {
                return texs[layer][slot + offset];
            }

            image2D chooseNestedOffsetImage(
                image2D imgs[][4],
                int layer,
                int slot,
                int offset
            ) {
                return imgs[layer][slot + offset];
            }

            void consume(sampler2d tex, image2D img) {
                ivec2 texSize = textureSize(tex, 0);
                ivec2 imgSize = imageSize(img);
            }

            compute {
                void main(int layer, int slot, int offset) {
                    sampler2d aliasTex =
                        chooseParamOffsetTex(textures, slot, offset);
                    image2D aliasImage =
                        chooseParamOffsetImage(images, slot, offset);
                    ivec2 globalTexSize =
                        textureSize(chooseGlobalOffsetTex(slot), 0);
                    ivec2 globalImageSize =
                        imageSize(chooseGlobalOffsetImage(slot));
                    ivec2 aliasTexSize = textureSize(aliasTex, 0);
                    ivec2 aliasImageSize = imageSize(aliasImage);
                    ivec2 nestedTexSize =
                        textureSize(
                            chooseNestedOffsetTex(textureGrid, layer, slot, offset),
                            0
                        );
                    ivec2 nestedImageSize =
                        imageSize(
                            chooseNestedOffsetImage(imageGrid, layer, slot, offset)
                        );
                    consume(
                        chooseParamOffsetTex(textureGrid[layer], slot, offset),
                        chooseParamOffsetImage(imageGrid[layer], slot, offset)
                    );
                    consume(
                        chooseNestedOffsetTex(textureGrid, layer, slot, offset),
                        chooseNestedOffsetImage(imageGrid, layer, slot, offset)
                    );
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "CglResourceQueryInfo textures_metadata[4] = {};" in cuda_code
        assert "CglResourceQueryInfo images_metadata[4] = {};" in cuda_code
        assert "CglResourceQueryInfo textureGrid_metadata[2][4] = {};" in cuda_code
        assert "CglResourceQueryInfo imageGrid_metadata[2][4] = {};" in cuda_code
        assert (
            "int2 globalTexSize = cgl_textureSize_sampler2D"
            "(textures_metadata[(slot + 1)], 0);" in cuda_code
        )
        assert (
            "int2 globalImageSize = cgl_imageSize_image2D"
            "(images_metadata[(slot - 1)]);" in cuda_code
        )
        assert (
            "int2 aliasTexSize = cgl_textureSize_sampler2D"
            "(textures_metadata[(slot + offset)], 0);" in cuda_code
        )
        assert (
            "int2 aliasImageSize = cgl_imageSize_image2D"
            "(images_metadata[(slot + offset)]);" in cuda_code
        )
        assert (
            "int2 nestedTexSize = cgl_textureSize_sampler2D"
            "(textureGrid_metadata[layer][(slot + offset)], 0);" in cuda_code
        )
        assert (
            "int2 nestedImageSize = cgl_imageSize_image2D"
            "(imageGrid_metadata[layer][(slot + offset)]);" in cuda_code
        )
        assert (
            "consume(chooseParamOffsetTex(textureGrid[layer], slot, offset), "
            "textureGrid_metadata[layer][(slot + offset)], "
            "chooseParamOffsetImage(imageGrid[layer], slot, offset), "
            "imageGrid_metadata[layer][(slot + offset)]);" in cuda_code
        )
        assert (
            "consume(chooseNestedOffsetTex(textureGrid, layer, slot, offset), "
            "textureGrid_metadata[layer][(slot + offset)], "
            "chooseNestedOffsetImage(imageGrid, layer, slot, offset), "
            "imageGrid_metadata[layer][(slot + offset)]);" in cuda_code
        )
        assert "metadata unavailable for sampler2D argument tex" not in cuda_code
        assert "metadata unavailable for image2D argument img" not in cuda_code
        assert "textureSize(" not in cuda_code
        assert "imageSize(" not in cuda_code

    def test_resource_query_returned_resource_array_actual_indices_are_side_effect_safe(
        self,
    ):
        """Test CUDA sidecars avoid duplicating unsafe caller index actuals."""
        source_code = """
        shader ReturnedResourceArrayActualIndexSafety {
            sampler2d textures[8];

            sampler2d chooseParamOffsetTex(sampler2d texs[8], int slot, int offset) {
                return texs[slot + offset];
            }

            int nextSlot() {
                return 1;
            }

            void consume(sampler2d tex) {
                ivec2 texSize = textureSize(tex, 0);
            }

            compute {
                void main(int slot, int offset) {
                    ivec2 safeActualSize =
                        textureSize(
                            chooseParamOffsetTex(textures, slot + 1, offset * 2),
                            0
                        );
                    ivec2 unsafeCallSize =
                        textureSize(
                            chooseParamOffsetTex(textures, nextSlot(), offset),
                            0
                        );
                    consume(chooseParamOffsetTex(textures, slot++, offset));
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert "CglResourceQueryInfo textures_metadata[8] = {};" in cuda_code
        assert (
            "int2 safeActualSize = cgl_textureSize_sampler2D"
            "(textures_metadata[((slot + 1) + (offset * 2))], 0);" in cuda_code
        )
        assert (
            "int2 unsafeCallSize = /* unsupported CUDA resource query: "
            "textureSize metadata unavailable on sampler2D */ make_int2(0, 0);"
            in cuda_code
        )
        assert (
            "consume(chooseParamOffsetTex(textures, slot++, offset), "
            "/* unsupported CUDA resource query: metadata unavailable for "
            "sampler2D argument tex */ CglResourceQueryInfo{});" in cuda_code
        )
        assert "textures_metadata[(nextSlot() + offset)]" not in cuda_code
        assert "textures_metadata[(slot++ + offset)]" not in cuda_code
        assert "textureSize(" not in cuda_code

    def test_resource_query_returned_resource_array_base_actuals_are_side_effect_safe(
        self,
    ):
        """Test CUDA sidecars avoid duplicating unsafe resource-array bases."""
        source_code = """
        shader ReturnedResourceArrayBaseActualSafety {
            sampler2d textureGrid[4][4];

            sampler2d chooseParamTex(sampler2d texs[4], int slot) {
                return texs[slot];
            }

            int nextLayer() {
                return 1;
            }

            void consume(sampler2d tex) {
                ivec2 texSize = textureSize(tex, 0);
            }

            compute {
                void main(int layer, int slot) {
                    ivec2 safeBaseSize =
                        textureSize(
                            chooseParamTex(textureGrid[layer + 1], slot + 1),
                            0
                        );
                    ivec2 unsafeCallBaseSize =
                        textureSize(
                            chooseParamTex(textureGrid[nextLayer()], slot),
                            0
                        );
                    consume(chooseParamTex(textureGrid[layer++], slot));
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert "CglResourceQueryInfo textureGrid_metadata[4][4] = {};" in cuda_code
        assert (
            "int2 safeBaseSize = cgl_textureSize_sampler2D"
            "(textureGrid_metadata[(layer + 1)][(slot + 1)], 0);" in cuda_code
        )
        assert (
            "int2 unsafeCallBaseSize = /* unsupported CUDA resource query: "
            "textureSize metadata unavailable on sampler2D */ make_int2(0, 0);"
            in cuda_code
        )
        assert (
            "consume(chooseParamTex(textureGrid[layer++], slot), "
            "/* unsupported CUDA resource query: metadata unavailable for "
            "sampler2D argument tex */ CglResourceQueryInfo{});" in cuda_code
        )
        assert "textureGrid_metadata[nextLayer()]" not in cuda_code
        assert "textureGrid_metadata[layer++]" not in cuda_code
        assert "textureSize(" not in cuda_code

    def test_resource_query_safe_ternary_indices_forward_cuda_metadata(self):
        source_code = """
        shader ReturnedResourceArrayTernaryMetadata {
            sampler2d textures[8];
            sampler2d textureGrid[4][8];

            sampler2d chooseTex(sampler2d texs[8], int slot) {
                return texs[slot];
            }

            void consume(sampler2d tex) {
                ivec2 texSize = textureSize(tex, 0);
            }

            compute {
                void main(bool useAlt, int layer, int slot) {
                    ivec2 ternaryIndexSize =
                        textureSize(
                            chooseTex(textures, useAlt ? slot + 1 : slot),
                            0
                        );
                    ivec2 ternaryBaseSize =
                        textureSize(
                            chooseTex(
                                textureGrid[useAlt ? layer + 1 : layer],
                                slot
                            ),
                            0
                        );
                    consume(
                        chooseTex(
                            textureGrid[useAlt ? layer + 1 : layer],
                            useAlt ? slot + 1 : slot
                        )
                    );
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "CglResourceQueryInfo textures_metadata[8] = {};" in cuda_code
        assert "CglResourceQueryInfo textureGrid_metadata[4][8] = {};" in cuda_code
        assert (
            "int2 ternaryIndexSize = cgl_textureSize_sampler2D"
            "(textures_metadata[(useAlt ? (slot + 1) : slot)], 0);" in cuda_code
        )
        assert (
            "int2 ternaryBaseSize = cgl_textureSize_sampler2D"
            "(textureGrid_metadata[(useAlt ? (layer + 1) : layer)][slot], 0);"
            in cuda_code
        )
        assert (
            "consume(chooseTex(textureGrid[(useAlt ? (layer + 1) : layer)], "
            "(useAlt ? (slot + 1) : slot)), "
            "textureGrid_metadata[(useAlt ? (layer + 1) : layer)]"
            "[(useAlt ? (slot + 1) : slot)]);" in cuda_code
        )
        assert "metadata unavailable for sampler2D argument tex" not in cuda_code
        assert "textureSize(" not in cuda_code

    def test_dynamic_and_nested_resource_query_arrays_emit_cuda_metadata(self):
        source_code = """
        shader Resources {
            sampler2d textureGrid[2][3];
            image2D imageGrid[2][4];
            image1DArray lineGrid[2][3];
            imageCubeArray cubeGrid[2][3];

            void queryArrays(
                sampler2d dynamicTextures[],
                sampler2d fixedTextures[3],
                sampler2dms dynamicMsTextures[],
                sampler2d dynamicGrid[][3],
                image2D dynamicImageGrid[][4],
                image1DArray dynamicLineGrid[][3],
                imageCubeArray dynamicCubeGrid[][3],
                int layer,
                int slot
            ) {
                ivec2 dynamicSize = textureSize(dynamicTextures[slot], 0);
                int fixedLevels = textureQueryLevels(fixedTextures[slot]);
                int dynamicSamples = textureSamples(dynamicMsTextures[slot]);
                ivec2 dynamicGridSize = textureSize(dynamicGrid[layer][slot], 0);
                ivec2 dynamicImageSize = imageSize(dynamicImageGrid[layer][slot]);
                ivec2 dynamicLineSize = imageSize(dynamicLineGrid[layer][slot]);
                ivec3 dynamicCubeSize = imageSize(dynamicCubeGrid[layer][slot]);
                ivec2 gridSize = textureSize(textureGrid[layer][slot], 0);
                ivec2 imageGridSize = imageSize(imageGrid[layer][slot]);
                ivec2 lineGridSize = imageSize(lineGrid[layer][slot]);
                ivec3 cubeGridSize = imageSize(cubeGrid[layer][slot]);
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "CglResourceQueryInfo textureGrid_metadata[2][3] = {};" in cuda_code
        assert "CglResourceQueryInfo imageGrid_metadata[2][4] = {};" in cuda_code
        assert "CglResourceQueryInfo lineGrid_metadata[2][3] = {};" in cuda_code
        assert "CglResourceQueryInfo cubeGrid_metadata[2][3] = {};" in cuda_code
        assert (
            "__device__ void queryArrays(cudaTextureObject_t* dynamicTextures, "
            "CglResourceQueryInfo* dynamicTextures_metadata, "
            "cudaTextureObject_t fixedTextures[3], "
            "CglResourceQueryInfo fixedTextures_metadata[3], "
            "cudaTextureObject_t* dynamicMsTextures, "
            "CglResourceQueryInfo* dynamicMsTextures_metadata, "
            "cudaTextureObject_t (*dynamicGrid)[3], "
            "CglResourceQueryInfo (*dynamicGrid_metadata)[3], "
            "cudaSurfaceObject_t (*dynamicImageGrid)[4], "
            "CglResourceQueryInfo (*dynamicImageGrid_metadata)[4], "
            "cudaSurfaceObject_t (*dynamicLineGrid)[3], "
            "CglResourceQueryInfo (*dynamicLineGrid_metadata)[3], "
            "cudaSurfaceObject_t (*dynamicCubeGrid)[3], "
            "CglResourceQueryInfo (*dynamicCubeGrid_metadata)[3], "
            "int layer, int slot)" in cuda_code
        )
        assert (
            "int2 dynamicSize = cgl_textureSize_sampler2D"
            "(dynamicTextures_metadata[slot], 0);" in cuda_code
        )
        assert (
            "int fixedLevels = cgl_textureQueryLevels_sampler2D"
            "(fixedTextures_metadata[slot]);" in cuda_code
        )
        assert (
            "int dynamicSamples = cgl_textureSamples_sampler2DMS"
            "(dynamicMsTextures_metadata[slot]);" in cuda_code
        )
        assert (
            "int2 dynamicGridSize = cgl_textureSize_sampler2D"
            "(dynamicGrid_metadata[layer][slot], 0);" in cuda_code
        )
        assert (
            "int2 dynamicImageSize = cgl_imageSize_image2D"
            "(dynamicImageGrid_metadata[layer][slot]);" in cuda_code
        )
        assert (
            "int2 dynamicLineSize = cgl_imageSize_image1DArray"
            "(dynamicLineGrid_metadata[layer][slot]);" in cuda_code
        )
        assert (
            "int3 dynamicCubeSize = cgl_imageSize_imageCubeArray"
            "(dynamicCubeGrid_metadata[layer][slot]);" in cuda_code
        )
        assert (
            "int2 gridSize = cgl_textureSize_sampler2D"
            "(textureGrid_metadata[layer][slot], 0);" in cuda_code
        )
        assert (
            "int2 imageGridSize = cgl_imageSize_image2D"
            "(imageGrid_metadata[layer][slot]);" in cuda_code
        )
        assert (
            "int2 lineGridSize = cgl_imageSize_image1DArray"
            "(lineGrid_metadata[layer][slot]);" in cuda_code
        )
        assert (
            "int3 cubeGridSize = cgl_imageSize_imageCubeArray"
            "(cubeGrid_metadata[layer][slot]);" in cuda_code
        )
        assert "cgl_textureSize_sampler2D(dynamicTextures_metadata, 0)" not in cuda_code
        assert (
            "cgl_textureQueryLevels_sampler2D(fixedTextures_metadata)" not in cuda_code
        )
        assert "cgl_textureSize_sampler2D(textureGrid_metadata, 0)" not in cuda_code
        assert "cgl_textureSize_sampler2D(dynamicGrid_metadata, 0)" not in cuda_code
        assert "cgl_imageSize_image2D(dynamicImageGrid_metadata)" not in cuda_code
        assert "cgl_imageSize_image2D(imageGrid_metadata)" not in cuda_code
        assert "cgl_imageSize_image1DArray(dynamicLineGrid_metadata)" not in cuda_code
        assert "cgl_imageSize_imageCubeArray(dynamicCubeGrid_metadata)" not in cuda_code

    def test_typed_hlsl_multisample_aliases_emit_cuda_queries_and_diagnostics(
        self, tmp_path
    ):
        """Test CUDA maps typed HLSL multisample aliases to explicit behavior."""
        source_code = """
        shader TypedMultisampleCUDA {
            Texture2DMS<float4> msTex;
            Texture2DMSArray<float4> msLayers;
            RWTexture2DMS<float4> msImage;
            RWTexture2DMSArray<float4> msImageLayers;
            RWTexture2DMS<uint> msCounters;
            RWTexture2DMSArray<int> msSignedLayers;
            Texture2DMS<float4> msTextures[2];
            RWTexture2DMS<float4> msImageGrid[2];
            RWTexture2DMS<uint> msCounterGrid[2];

            void forwardArrays(
                Texture2DMS<float4> dynTextures[],
                RWTexture2DMS<float4> dynImages[],
                RWTexture2DMS<uint> dynCounters[],
                int i
            ) {
                ivec2 texSize = textureSize(dynTextures[i], 0);
                int texSamples = textureSamples(dynTextures[i]);
                ivec2 imageSizeValue = imageSize(dynImages[i]);
                int counterSamples = imageSamples(dynCounters[i]);
            }

            void process(
                Texture2DMS<float4> paramTex,
                Texture2DMSArray<float4> paramLayers,
                RWTexture2DMS<float4> paramImage,
                RWTexture2DMS<uint> paramCounters,
                int i,
                vec2 uv,
                ivec2 pixel,
                ivec3 pixelLayer,
                int sampleIndex
            ) {
                ivec2 texSize = textureSize(paramTex, 0);
                ivec3 layerSize = textureSize(paramLayers, 0);
                int texSamples = textureSamples(paramTex);
                int layerSamples = textureSamples(paramLayers);
                ivec2 imageSizeValue = imageSize(paramImage);
                ivec2 counterSize = imageSize(paramCounters);
                int imageSamplesValue = imageSamples(paramImage);
                int counterSamples = imageSamples(paramCounters);
                ivec2 arrayTexSize = textureSize(msTextures[i], 0);
                int arrayTexSamples = textureSamples(msTextures[i]);
                ivec2 arrayImageSize = imageSize(msImageGrid[i]);
                int arrayCounterSamples = imageSamples(msCounterGrid[i]);
                vec4 sampled = texture(paramTex, uv);
                vec4 fetched = texelFetch(paramTex, pixel, sampleIndex);
                vec4 fetchedLayer = texelFetch(paramLayers, pixelLayer, sampleIndex);
                vec4 loaded = imageLoad(paramImage, pixel, sampleIndex);
                imageStore(paramImage, pixel, sampleIndex, loaded);
                uint loadedCounter = imageLoad(paramCounters, pixel, sampleIndex);
                imageStore(paramCounters, pixel, sampleIndex, loadedCounter);
                int loadedSignedLayer = imageLoad(
                    msSignedLayers,
                    pixelLayer,
                    sampleIndex
                );
                imageStore(
                    msSignedLayers,
                    pixelLayer,
                    sampleIndex,
                    loadedSignedLayer
                );
                uint atomicValue = imageAtomicAdd(
                    paramCounters,
                    pixel,
                    sampleIndex,
                    1u
                );
                forwardArrays(msTextures, msImageGrid, msCounterGrid, i);
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert "struct CglResourceQueryInfo" in cuda_code
        assert "cudaTextureObject_t msTex;" in cuda_code
        assert "cudaTextureObject_t msLayers;" in cuda_code
        assert "cudaSurfaceObject_t msImage;" in cuda_code
        assert "cudaSurfaceObject_t msImageLayers;" in cuda_code
        assert "cudaSurfaceObject_t msCounters;" in cuda_code
        assert "cudaSurfaceObject_t msSignedLayers;" in cuda_code
        assert "cudaTextureObject_t msTextures[2];" in cuda_code
        assert "CglResourceQueryInfo msTextures_metadata[2] = {};" in cuda_code
        assert "cudaSurfaceObject_t msImageGrid[2];" in cuda_code
        assert "CglResourceQueryInfo msImageGrid_metadata[2] = {};" in cuda_code
        assert "cudaSurfaceObject_t msCounterGrid[2];" in cuda_code
        assert "CglResourceQueryInfo msCounterGrid_metadata[2] = {};" in cuda_code
        assert (
            "__device__ void forwardArrays("
            "cudaTextureObject_t* dynTextures, "
            "CglResourceQueryInfo* dynTextures_metadata, "
            "cudaSurfaceObject_t* dynImages, "
            "CglResourceQueryInfo* dynImages_metadata, "
            "cudaSurfaceObject_t* dynCounters, "
            "CglResourceQueryInfo* dynCounters_metadata, int i)" in cuda_code
        )
        assert (
            "__device__ void process(cudaTextureObject_t paramTex, "
            "CglResourceQueryInfo paramTex_metadata, "
            "cudaTextureObject_t paramLayers, "
            "CglResourceQueryInfo paramLayers_metadata, "
            "cudaSurfaceObject_t paramImage, "
            "CglResourceQueryInfo paramImage_metadata, "
            "cudaSurfaceObject_t paramCounters, "
            "CglResourceQueryInfo paramCounters_metadata, int i"
        ) in cuda_code
        assert (
            "int2 texSize = cgl_textureSize_sampler2DMS(paramTex_metadata);"
            in cuda_code
        )
        assert (
            "int3 layerSize = cgl_textureSize_sampler2DMSArray"
            "(paramLayers_metadata);" in cuda_code
        )
        assert (
            "int texSamples = cgl_textureSamples_sampler2DMS"
            "(paramTex_metadata);" in cuda_code
        )
        assert (
            "int layerSamples = cgl_textureSamples_sampler2DMSArray"
            "(paramLayers_metadata);" in cuda_code
        )
        assert (
            "int2 imageSizeValue = cgl_imageSize_image2DMS"
            "(paramImage_metadata);" in cuda_code
        )
        assert (
            "int2 counterSize = cgl_imageSize_uimage2DMS"
            "(paramCounters_metadata);" in cuda_code
        )
        assert (
            "int imageSamplesValue = cgl_imageSamples_image2DMS"
            "(paramImage_metadata);" in cuda_code
        )
        assert (
            "int counterSamples = cgl_imageSamples_uimage2DMS"
            "(paramCounters_metadata);" in cuda_code
        )
        assert (
            "int2 arrayTexSize = cgl_textureSize_sampler2DMS"
            "(msTextures_metadata[i]);" in cuda_code
        )
        assert (
            "int arrayTexSamples = cgl_textureSamples_sampler2DMS"
            "(msTextures_metadata[i]);" in cuda_code
        )
        assert (
            "int2 arrayImageSize = cgl_imageSize_image2DMS"
            "(msImageGrid_metadata[i]);" in cuda_code
        )
        assert (
            "int arrayCounterSamples = cgl_imageSamples_uimage2DMS"
            "(msCounterGrid_metadata[i]);" in cuda_code
        )
        assert (
            "int2 texSize = cgl_textureSize_sampler2DMS"
            "(dynTextures_metadata[i]);" in cuda_code
        )
        assert (
            "int texSamples = cgl_textureSamples_sampler2DMS"
            "(dynTextures_metadata[i]);" in cuda_code
        )
        assert (
            "int2 imageSizeValue = cgl_imageSize_image2DMS"
            "(dynImages_metadata[i]);" in cuda_code
        )
        assert (
            "int counterSamples = cgl_imageSamples_uimage2DMS"
            "(dynCounters_metadata[i]);" in cuda_code
        )
        assert (
            "float4 sampled = /* unsupported CUDA multisample resource call: "
            "texture on sampler2DMS */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float4 fetched = /* unsupported CUDA multisample resource call: "
            "texelFetch on sampler2DMS */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float4 fetchedLayer = /* unsupported CUDA multisample resource call: "
            "texelFetch on sampler2DMSArray */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float4 loaded = /* unsupported CUDA multisample resource call: "
            "imageLoad on image2DMS */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert "imageStore on image2DMS */ ((void)0);" in cuda_code
        assert (
            "uint loadedCounter = /* unsupported CUDA multisample resource call: "
            "imageLoad on uimage2DMS */ 0u;" in cuda_code
        )
        assert "imageStore on uimage2DMS */ ((void)0);" in cuda_code
        assert (
            "int loadedSignedLayer = /* unsupported CUDA multisample resource call: "
            "imageLoad on iimage2DMSArray */ 0;" in cuda_code
        )
        assert "imageStore on iimage2DMSArray */ ((void)0);" in cuda_code
        assert (
            "uint atomicValue = /* unsupported CUDA image atomic resource call: "
            "imageAtomicAdd on uimage2DMS */ 0u;" in cuda_code
        )
        assert (
            "forwardArrays(msTextures, msTextures_metadata, msImageGrid, "
            "msImageGrid_metadata, msCounterGrid, msCounterGrid_metadata, i);"
            in cuda_code
        )
        assert "Texture2DMS<" not in cuda_code
        assert "RWTexture2DMS<" not in cuda_code
        assert "textureSamples(" not in cuda_code
        assert "imageSamples(" not in cuda_code
        assert "textureSize(" not in cuda_code
        assert "imageSize(" not in cuda_code
        assert "texture(paramTex" not in cuda_code
        assert "texelFetch(paramTex" not in cuda_code
        assert "imageLoad(paramImage" not in cuda_code
        assert "imageStore(paramImage" not in cuda_code
        assert "surf2Dread" not in cuda_code
        assert "surf2Dwrite" not in cuda_code
        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_multisample_resource_builtins_emit_cuda_diagnostics(self, tmp_path):
        source_code = """
        shader Resources {
            sampler2dms msTex;
            sampler2dmsarray msLayers;
            image2DMS msImage;
            image2DMSArray msImageLayers;
            uimage2DMS msCounters;
            iimage2DMSArray msSignedLayers;

            void msResources(
                ivec2 pixel,
                ivec3 pixelLayer,
                vec2 uv,
                int sampleIndex
            ) {
                vec4 sampled = texture(msTex, uv);
                vec4 fetched = texelFetch(msTex, pixel, sampleIndex);
                vec4 fetchedLayer = texelFetch(msLayers, pixelLayer, sampleIndex);
                vec4 loaded = imageLoad(msImage, pixel, sampleIndex);
                imageStore(msImage, pixel, sampleIndex, loaded);
                vec4 loadedLayer = imageLoad(msImageLayers, pixelLayer, sampleIndex);
                imageStore(msImageLayers, pixelLayer, sampleIndex, loadedLayer);
                uint loadedCounter = imageLoad(msCounters, pixel, sampleIndex);
                imageStore(msCounters, pixel, sampleIndex, loadedCounter);
                int loadedSignedLayer = imageLoad(msSignedLayers, pixelLayer, sampleIndex);
                imageStore(msSignedLayers, pixelLayer, sampleIndex, loadedSignedLayer);
                uint msAtomic = imageAtomicAdd(msCounters, pixel, sampleIndex, 1);
                int msLayerAtomic = imageAtomicCompSwap(
                    msSignedLayers,
                    pixelLayer,
                    sampleIndex,
                    2,
                    3
                );
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code, _ = cuda_partial_output(codegen.generate, ast)

        assert "cudaTextureObject_t msTex;" in cuda_code
        assert "cudaTextureObject_t msLayers;" in cuda_code
        assert "cudaSurfaceObject_t msImage;" in cuda_code
        assert "cudaSurfaceObject_t msImageLayers;" in cuda_code
        assert "cudaSurfaceObject_t msCounters;" in cuda_code
        assert "cudaSurfaceObject_t msSignedLayers;" in cuda_code
        assert (
            "float4 sampled = /* unsupported CUDA multisample resource call: "
            "texture on sampler2DMS */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float4 fetched = /* unsupported CUDA multisample resource call: "
            "texelFetch on sampler2DMS */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float4 fetchedLayer = /* unsupported CUDA multisample resource call: "
            "texelFetch on sampler2DMSArray */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "float4 loaded = /* unsupported CUDA multisample resource call: "
            "imageLoad on image2DMS */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "/* unsupported CUDA multisample resource call: imageStore on image2DMS */ "
            "((void)0);" in cuda_code
        )
        assert (
            "float4 loadedLayer = /* unsupported CUDA multisample resource call: "
            "imageLoad on image2DMSArray */ "
            "make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in cuda_code
        )
        assert (
            "/* unsupported CUDA multisample resource call: imageStore on image2DMSArray */ "
            "((void)0);" in cuda_code
        )
        assert (
            "uint loadedCounter = /* unsupported CUDA multisample resource call: "
            "imageLoad on uimage2DMS */ 0u;" in cuda_code
        )
        assert (
            "int loadedSignedLayer = /* unsupported CUDA multisample resource call: "
            "imageLoad on iimage2DMSArray */ 0;" in cuda_code
        )
        assert "imageStore on uimage2DMS */ ((void)0);" in cuda_code
        assert "imageStore on iimage2DMSArray */ ((void)0);" in cuda_code
        assert (
            "uint msAtomic = /* unsupported CUDA image atomic resource call: "
            "imageAtomicAdd on uimage2DMS */ 0u;" in cuda_code
        )
        assert (
            "int msLayerAtomic = /* unsupported CUDA image atomic resource call: "
            "imageAtomicCompSwap on iimage2DMSArray */ 0;" in cuda_code
        )
        assert "imageAtomicAdd(" not in cuda_code
        assert "imageAtomicCompSwap(" not in cuda_code
        assert "texture(msTex" not in cuda_code
        assert "texelFetch(msTex" not in cuda_code
        assert "texelFetch(msLayers" not in cuda_code
        assert "imageLoad(msImage" not in cuda_code
        assert "imageLoad(msImageLayers" not in cuda_code
        assert "imageStore(msImage" not in cuda_code
        assert "imageStore(msImageLayers" not in cuda_code
        assert "tex2D<float4>(msTex" not in cuda_code
        assert "tex2DLayered<float4>(msLayers" not in cuda_code
        assert "surf2Dread" not in cuda_code
        assert "surf2DLayeredread" not in cuda_code
        assert "surf2Dwrite" not in cuda_code
        assert "surf2DLayeredwrite" not in cuda_code
        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_empty_shader(self):
        source_code = ""

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "#include <cuda_runtime.h>" in cuda_code
        assert "#include <device_launch_parameters.h>" in cuda_code

    def test_prefix_and_postfix_unary_operators_preserve_position(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    int i = 0;
                    i++;
                    ++i;
                    i--;
                    --i;
                    for (int j = 0; j < 2; j++) {
                        i++;
                    }
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "int i = 0;" in cuda_code
        assert "i++;" in cuda_code
        assert "++i;" in cuda_code
        assert "i--;" in cuda_code
        assert "--i;" in cuda_code
        assert "for (int j = 0; (j < 2); j++)" in cuda_code
        assert "for (None;" not in cuda_code
        assert "++i++" not in cuda_code

    def test_postfix_update_keeps_parentheses_around_dereference(self):
        source_code = """
        shader main {
            buffer float* results;
            void inc(float* p) { (*p)++; }
            void dec(float* p) { (*p)--; }
            compute {
            @ numthreads(1, 1, 1)
            void main() {
                float a = 1.0;
                inc(&a);
                dec(&a);
                int i = 0;
                i++;
                results[i] = a;
            }
            }
        }
        """
        code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

        assert "(*p)++;" in code
        assert "(*p)--;" in code
        assert "*p++" not in code
        assert "*p--" not in code
        assert "i++;" in code

    def test_for_header_assignment_expressions_do_not_emit_stray_statements(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    int total = 0;
                    for (int j = 0; j < 3; j += 1) {
                        total += j;
                    }
                    int i;
                    for (i = 0; i < 3; i = i + 1) {
                        total += i;
                    }
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "for (int j = 0; (j < 3); j += 1)" in cuda_code
        assert "for (i = 0; (i < 3); i = (i + 1))" in cuda_code
        assert "j += 1;\n    for" not in cuda_code
        assert "i = 0;\n    i = (i + 1);\n    for" not in cuda_code
        assert "None)" not in cuda_code

    def test_bool_string_and_char_literals_emit_cuda_syntax(self, tmp_path):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    bool enabled = true;
                    bool disabled = false;
                    string label = "debug";
                    char marker = 'x';
                    if (enabled && !disabled) {
                        label = "active";
                        marker = 'y';
                    }
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()
        entry_point = next(iter(ast.stages.values())).entry_point

        assert entry_point.body.statements[0].initial_value.value is True
        assert entry_point.body.statements[1].initial_value.value is False

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "bool enabled = true;" in cuda_code
        assert "bool disabled = false;" in cuda_code
        assert 'const char* label = "debug";' in cuda_code
        assert "char marker = 'x';" in cuda_code
        assert 'label = "active";' in cuda_code
        assert "marker = 'y';" in cuda_code
        assert 'string label = "debug";' not in cuda_code
        assert "True" not in cuda_code
        assert "False" not in cuda_code
        if shutil.which("nvcc"):
            compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_inferred_let_declarations_emit_cuda_auto(self):
        source_code = """
        shader LetProbe {
            compute {
                void main() {
                    let inferred = 1;
                    let mut typed: int = inferred + 1;
                    int sink = typed;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "auto inferred = 1;" in cuda_code
        assert "int typed = (inferred + 1);" in cuda_code
        assert "int sink = typed;" in cuda_code
        assert "    inferred;" not in cuda_code

    def test_direct_literal_nodes_emit_cuda_escaping(self):
        codegen = CudaCodeGen()

        assert codegen.visit(LiteralNode(True, PrimitiveType("bool"))) == "true"
        assert (
            codegen.visit(LiteralNode('debug"name', PrimitiveType("string")))
            == '"debug\\"name"'
        )
        assert codegen.visit(LiteralNode("'", PrimitiveType("char"))) == "'\\''"

    def test_while_loop_generation(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    int value = 0;
                    while (value < 4) {
                        value += 1;
                    }
                    while (value < 8)
                        value += 2;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "while ((value < 4)) {" in cuda_code
        assert "value += 1;" in cuda_code
        assert "while ((value < 8)) {" in cuda_code
        assert "value += 2;" in cuda_code
        assert "WhileNode" not in cuda_code

    def test_do_while_loop_generation(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    int value = 0;
                    do {
                        value += 1;
                    } while (value < 4);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "do {" in cuda_code
        assert "value += 1;" in cuda_code
        assert "} while ((value < 4));" in cuda_code
        assert "DoWhileNode" not in cuda_code

    def test_loop_statement_lowers_to_while_true(self):
        source_code = """
        shader LoopNodeSmoke {
            int helper(int limit) {
                int i = 0;
                loop {
                    i = i + 1;
                    if (i >= limit) {
                        break;
                    }
                }
                return i;
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "while (true) {" in cuda_code
        assert "i = (i + 1);" in cuda_code
        assert "if ((i >= limit)) {" in cuda_code
        assert "break;" in cuda_code
        assert "LoopNode" not in cuda_code

    def test_break_and_continue_generation(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    int value = 0;
                    while (value < 8) {
                        value += 1;
                        if (value == 2) {
                            continue;
                        }
                        if (value == 4) {
                            break;
                        }
                    }
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "while ((value < 8)) {" in cuda_code
        assert "continue;" in cuda_code
        assert "break;" in cuda_code
        assert "if ((value == 2)) {\n            continue;\n        }" in cuda_code
        assert "if ((value == 4)) {\n            break;\n        }" in cuda_code

    def test_switch_generation(self):
        source_code = """
        shader TestShader {
            compute {
                void main() {
                    int mode = 1;
                    int value = 0;
                    switch (mode) {
                        case 0:
                            value = 10;
                            break;
                        case 1:
                            value += 20;
                            break;
                        default:
                            value = -1;
                    }
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "switch (mode) {" in cuda_code
        assert "case 0:" in cuda_code
        assert "value = 10;" in cuda_code
        assert "case 1:" in cuda_code
        assert "value += 20;" in cuda_code
        assert "default:" in cuda_code
        assert "value = -1;" in cuda_code
        assert cuda_code.count("break;") == 2
        assert "SwitchNode" not in cuda_code

    def test_match_literal_and_wildcard_arms_lower_to_switch(self):
        source_code = """
        shader TestShader {
            compute {
                int main(int mode) {
                    int value = 0;
                    match mode {
                        0 => {
                            value = 1;
                        }
                        _ => {
                            value = 2;
                        }
                    }
                    return value;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "switch (mode) {" in cuda_code
        assert "case 0:" in cuda_code
        assert "value = 1;" in cuda_code
        assert "default:" in cuda_code
        assert "value = 2;" in cuda_code
        assert cuda_code.count("break;") == 2
        assert "MatchNode" not in cuda_code

    def test_match_guarded_arm_lowers_to_cuda_if_chain(self):
        source_code = """
        shader TestShader {
            compute {
                int main(int mode) {
                    int value = 0;
                    match mode {
                        0 if mode > 0 => {
                            value = 1;
                        }
                        _ => {
                            value = 2;
                        }
                    }
                    return value;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "switch (mode)" not in cuda_code
        assert "if (((mode == 0) &&" in cuda_code
        assert "mode > 0" in cuda_code
        assert "else {" in cuda_code
        assert "value = 1;" in cuda_code
        assert "value = 2;" in cuda_code
        assert "MatchNode" not in cuda_code

    def test_match_identifier_binding_arm_lowers_to_cuda_scoped_else_body(self):
        source_code = """
        shader TestShader {
            compute {
                int main(int mode) {
                    int value = 0;
                    match mode {
                        0 => {
                            value = 1;
                        }
                        other => {
                            value = other;
                        }
                    }
                    return value;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "switch (mode)" not in cuda_code
        assert "if ((mode == 0))" in cuda_code
        assert "else {" in cuda_code
        assert "int other = mode;" in cuda_code
        assert "value = other;" in cuda_code
        assert "MatchNode" not in cuda_code

    def test_match_guarded_identifier_binding_falls_through_to_later_cuda_arm(self):
        source_code = """
        shader TestShader {
            compute {
                int main(int mode) {
                    int value = 0;
                    match mode {
                        0 => {
                            value = 1;
                        }
                        candidate if candidate > 2 => {
                            value = candidate;
                        }
                        _ => {
                            value = 7;
                        }
                    }
                    return value;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "switch (mode)" not in cuda_code
        assert "if ((mode == 0))" in cuda_code
        assert "else {" in cuda_code
        assert "int candidate = mode;" in cuda_code
        assert "candidate > 2" in cuda_code
        assert "value = candidate;" in cuda_code
        assert "value = 7;" in cuda_code
        assert "MatchNode" not in cuda_code

    def test_match_plain_struct_pattern_binds_fields_for_cuda(self):
        source_code = """
        shader TestShader {
            struct Pair {
                int left;
                int right;
            };

            compute {
                int main(Pair pair) {
                    int value = 0;
                    match pair {
                        Pair { left, right } => {
                            value = left + right;
                        }
                    }
                    return value;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert 'extern "C" __global__ void compute_main(Pair pair)' in cuda_code
        assert "int left = pair.left;" in cuda_code
        assert "int right = pair.right;" in cuda_code
        assert "value = (left + right);" in cuda_code
        assert "return value;" not in cuda_code
        assert "MatchNode" not in cuda_code

    def test_match_expression_initializes_cuda_local_with_bindings(self):
        source_code = """
        shader TestShader {
            compute {
                int main(int mode) {
                    int value = match mode {
                        0 => 10,
                        candidate if candidate > 1 => candidate,
                        _ => -1,
                    };
                    return value;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "int value;" in cuda_code
        assert "value = 10;" in cuda_code
        assert "int candidate = mode;" in cuda_code
        assert "candidate > 1" in cuda_code
        assert "value = candidate;" in cuda_code
        assert "value = -1;" in cuda_code
        assert "MatchNode" not in cuda_code

    def test_return_match_expression_in_cuda_kernel_discards_return_value(self):
        source_code = """
        shader TestShader {
            compute {
                int main(int mode) {
                    return match mode {
                        0 => 10,
                        _ => -1,
                    };
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert 'extern "C" __global__ void compute_main(int mode)' in cuda_code
        assert "int __crossgl_match_value_0;" not in cuda_code
        assert "__crossgl_match_value_0 = 10;" not in cuda_code
        assert "__crossgl_match_value_0 = -1;" not in cuda_code
        assert "return __crossgl_match_value_0;" not in cuda_code
        assert "return;" in cuda_code
        assert "MatchNode" not in cuda_code

    def test_match_plain_enum_path_arms_lower_for_cuda(self):
        source_code = """
        shader TestShader {
            enum Mode {
                Off,
                On = 2
            }

            compute {
                int main(Mode mode) {
                    int value = match mode {
                        Mode::Off => 0,
                        Mode::On => 2,
                        _ => -1,
                    };
                    return value;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code = CudaCodeGen().generate(ast)

        assert "enum Mode {" in cuda_code
        assert "int value;" in cuda_code
        assert "if ((mode == Mode_Off))" in cuda_code
        assert "value = 0;" in cuda_code
        assert "else if ((mode == Mode_On))" in cuda_code
        assert "value = 2;" in cuda_code
        assert "else {" in cuda_code
        assert "value = -1;" in cuda_code
        assert "Mode::Off" not in cuda_code
        assert "Mode::On" not in cuda_code
        assert "MatchNode" not in cuda_code

    def test_match_expression_and_payload_pattern_diagnostics_are_compile_safe_for_cuda(
        self,
    ):
        """Test CUDA emits deterministic comments for unsupported match gaps."""
        source_code = """
        shader TestShader {
            enum Maybe {
                Some(int),
                None
            }

            compute {
                int main(int mode, Maybe maybeValue) {
                    int fallback = match mode {
                        0 => 1,
                    };

                    int result = 0;
                    match maybeValue {
                        Maybe::Some(inner) => {
                            result = inner;
                        }
                        _ => {
                            result = -1;
                        }
                    }

                    return fallback + result;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        cuda_code, _ = cuda_partial_output(CudaCodeGen().generate, ast)

        assert (
            "fallback = /* unsupported CUDA match expression: "
            "no wildcard arm handles remaining cases */ 0;" in cuda_code
        )
        assert (
            "/* unsupported CUDA match statement: enum constructor patterns "
            "are not supported */" in cuda_code
        )
        assert "Maybe::Some" not in cuda_code
        assert "MatchNode" not in cuda_code

    def test_direct_ast_expression_statements_are_emitted(self):
        ast = ShaderNode(
            name="DirectAst",
            execution_model=ExecutionModel.GENERAL_PURPOSE,
            functions=[
                FunctionNode(
                    "main",
                    PrimitiveType("void"),
                    [],
                    BlockNode(
                        [
                            VariableNode(
                                "value",
                                PrimitiveType("int"),
                                LiteralNode(0, PrimitiveType("int")),
                            ),
                            FunctionCallNode(
                                IdentifierNode("workgroupBarrier"),
                                [],
                            ),
                            AssignmentNode(
                                IdentifierNode("value"),
                                LiteralNode(1, PrimitiveType("int")),
                                "+=",
                            ),
                        ]
                    ),
                )
            ],
        )

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "int value = 0;" in cuda_code
        assert "__syncthreads();" in cuda_code
        assert "value += 1;" in cuda_code

    def test_array_declarations_emit_c_style_declarators(self):
        source_code = """
        shader TestShader {
            struct Material {
                float weights[4];
                vec3 colors[2];
            };

            compute {
                void main(float input_weights[4], vec3 input_colors[2], float dynamic_weights[]) {
                    float data[256];
                    vec3 local_colors[2];
                    vec3 scratch[];
                    data[0] = input_weights[1];
                    local_colors[0] = input_colors[1];
                    data[1] = dynamic_weights[0];
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "float weights[4];" in cuda_code
        assert "float3 colors[2];" in cuda_code
        assert (
            "void compute_main(float input_weights[4], float3 input_colors[2], "
            "float* dynamic_weights)"
        ) in cuda_code
        assert "float data[256];" in cuda_code
        assert "float3 local_colors[2];" in cuda_code
        assert "float3* scratch;" in cuda_code
        assert "data[0] = input_weights[1];" in cuda_code
        assert "local_colors[0] = input_colors[1];" in cuda_code
        assert "data[1] = dynamic_weights[0];" in cuda_code
        assert "LiteralNode" not in cuda_code
        assert "float[256] data" not in cuda_code
        assert "float3[2] local_colors" not in cuda_code

    def test_array_literals_emit_cuda_brace_initializers(self):
        source_code = """
        float globalWeights[4] = {1.0f, 2.0f};

        float pickScalar(int index) {
            float values[4] = {1.0f, 2.0f, 3.0f, 4.0f};
            return values[index];
        }

        vec3 pickColor(int index) {
            vec3 colors[2] = {vec3(1.0f, 2.0f, 3.0f), vec3(4.0f, 5.0f, 6.0f)};
            return colors[index];
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "float globalWeights[4] = {1.0f, 2.0f};" in cuda_code
        assert "float values[4] = {1.0f, 2.0f, 3.0f, 4.0f};" in cuda_code
        assert (
            "float3 colors[2] = {make_float3(1.0f, 2.0f, 3.0f), "
            "make_float3(4.0f, 5.0f, 6.0f)};"
        ) in cuda_code
        assert "ArrayLiteralNode" not in cuda_code

    def test_match_multiple_literal_arms_lower_to_switch(self):
        source_code = """
        shader TestShader {
            compute {
                int main(int mode) {
                    int result = 0;
                    match mode {
                        0 => {
                            result = 10;
                        }
                        1 => {
                            result = 20;
                        }
                        2 => {
                            result = 30;
                        }
                        _ => {
                            result = -1;
                        }
                    }
                    return result;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "switch (mode) {" in cuda_code
        assert "case 0:" in cuda_code
        assert "result = 10;" in cuda_code
        assert "case 1:" in cuda_code
        assert "result = 20;" in cuda_code
        assert "case 2:" in cuda_code
        assert "result = 30;" in cuda_code
        assert "default:" in cuda_code
        assert "result = -1;" in cuda_code

    def test_match_wildcard_only_emits_default_case(self):
        source_code = """
        shader TestShader {
            compute {
                int main(int x) {
                    int out = 0;
                    match x {
                        _ => {
                            out = 99;
                        }
                    }
                    return out;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "switch (x) {" in cuda_code
        assert "default:" in cuda_code
        assert "out = 99;" in cuda_code
        assert "case " not in cuda_code

    def test_match_with_complex_body_expressions(self):
        source_code = """
        shader TestShader {
            compute {
                int main(int sel) {
                    int a = 0;
                    int b = 0;
                    match sel {
                        1 => {
                            a = sel + 5;
                            b = a * 2;
                        }
                        2 => {
                            a = sel - 1;
                            b = a + 10;
                        }
                        _ => {
                            a = 0;
                            b = 0;
                        }
                    }
                    return a + b;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "switch (sel) {" in cuda_code
        assert "case 1:" in cuda_code
        assert "a = (sel + 5);" in cuda_code
        assert "b = (a * 2);" in cuda_code
        assert "case 2:" in cuda_code
        assert "a = (sel - 1);" in cuda_code
        assert "b = (a + 10);" in cuda_code
        assert "default:" in cuda_code

    def test_empty_shader_produces_valid_cuda_output(self):
        source_code = """
        shader EmptyShader {
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "#include <cuda_runtime.h>" in cuda_code
        assert "#include <device_launch_parameters.h>" in cuda_code

    def test_struct_only_shader_without_compute_stage(self):
        source_code = """
        shader StructOnly {
            struct Particle {
                vec3 position;
                vec3 velocity;
                float mass;
            };
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "#include <cuda_runtime.h>" in cuda_code
        assert "struct Particle" in cuda_code
        assert "float3 position;" in cuda_code
        assert "float3 velocity;" in cuda_code
        assert "float mass;" in cuda_code
        assert "__global__" not in cuda_code

    def test_match_arm_with_return_skips_break(self):
        source_code = """
        shader TestShader {
            compute {
                int main(int code) {
                    match code {
                        0 => {
                            return 100;
                        }
                        1 => {
                            return 200;
                        }
                        _ => {
                            return 0;
                        }
                    }
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "switch (code) {" in cuda_code
        assert "case 0:" in cuda_code
        assert "case 1:" in cuda_code
        assert "default:" in cuda_code
        assert "return 100;" not in cuda_code
        assert "return 200;" not in cuda_code
        assert "return 0;" not in cuda_code
        assert cuda_code.count("return;") == 3
        assert "break;" not in cuda_code

    def test_texture_sampling_basic_tex2d_float4(self, tmp_path):
        source_code = """
        shader TextureSamplingBasic {
            sampler2D diffuseMap;

            compute {
                void main() {
                    vec2 uv = vec2(0.25, 0.75);
                    vec4 sample = texture(diffuseMap, uv);
                    float r = sample.x;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "cudaTextureObject_t diffuseMap;" in cuda_code
        assert "tex2D<float4>(diffuseMap, uv.x, uv.y)" in cuda_code
        assert "sampler2D diffuseMap;" not in cuda_code
        assert " = texture(" not in cuda_code
        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_texture_lod_emits_tex2dlod(self, tmp_path):
        source_code = """
        shader TextureLodCUDA {
            sampler2D mipMap;

            compute {
                void main() {
                    vec2 uv = vec2(0.5f, 0.5f);
                    vec4 mip0 = textureLod(mipMap, uv, 0.0f);
                    vec4 mip3 = textureLod(mipMap, uv, 3.0f);
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "cudaTextureObject_t mipMap;" in cuda_code
        assert "float4 mip0 = tex2DLod<float4>(mipMap, uv.x, uv.y, 0.0f);" in cuda_code
        assert "float4 mip3 = tex2DLod<float4>(mipMap, uv.x, uv.y, 3.0f);" in cuda_code
        assert "textureLod(" not in cuda_code
        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_cbuffer_members_lowered_to_constant_memory(self, tmp_path):
        source_code = """
        shader CBufferConstantCUDA {
            cbuffer SceneParams {
                float4x4 viewProjection;
                vec3 cameraPosition;
                float time;
                int frameCount;
            };

            compute {
                void main() {
                    float t = time;
                    int f = frameCount;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "__constant__" in cuda_code
        assert "__constant__ float4x4 viewProjection;" in cuda_code
        assert "__constant__ float3 cameraPosition;" in cuda_code
        # <time.h> declares a function time.
        assert "__constant__ float global_time;" in cuda_code
        assert "__constant__ int frameCount;" in cuda_code
        assert (
            "// CrossGL resource metadata: name=SceneParams kind=cbuffer set=0 "
            "binding=0 binding_source=automatic"
        ) in cuda_code
        assert "cbuffer SceneParams" not in cuda_code
        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_cbuffer_multiple_buffers_all_constant(self, tmp_path):
        source_code = """
        shader MultiCBufferCUDA {
            cbuffer PerFrame {
                float deltaTime;
                float totalTime;
            };

            cbuffer PerObject {
                vec3 objectPosition;
                float scale;
            };

            compute {
                void main() {
                    float dt = deltaTime;
                    float s = scale;
                }
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "// Constant buffer: PerFrame" in cuda_code
        assert "// Constant buffer: PerObject" in cuda_code
        assert "__constant__ float deltaTime;" in cuda_code
        assert "__constant__ float totalTime;" in cuda_code
        assert "__constant__ float3 objectPosition;" in cuda_code
        assert "__constant__ float scale;" in cuda_code
        assert (
            "// CrossGL resource metadata: name=PerFrame kind=cbuffer set=0 "
            "binding=0 binding_source=automatic"
        ) in cuda_code
        assert (
            "// CrossGL resource metadata: name=PerObject kind=cbuffer set=0 "
            "binding=1 binding_source=automatic"
        ) in cuda_code
        assert "cbuffer PerFrame" not in cuda_code
        assert "cbuffer PerObject" not in cuda_code
        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_structured_buffer_maps_to_const_pointer_parameter(self, tmp_path):
        source_code = """
        shader StructuredBufferParamCUDA {
            StructuredBuffer<float4> positions;

            void readPositions(
                StructuredBuffer<float4> inputData,
                uint index
            ) {
                float4 pos = inputData.Load(index);
                float4 globalPos = positions.Load(index);
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "const float4* positions;" in cuda_code
        assert "const float4* inputData" in cuda_code
        assert "float4 pos = inputData[index];" in cuda_code
        assert "float4 globalPos = positions[index];" in cuda_code
        assert "StructuredBuffer<" not in cuda_code
        assert ".Load(" not in cuda_code
        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_rw_structured_buffer_maps_to_device_pointer_readwrite(self, tmp_path):
        source_code = """
        shader RWStructuredBufferCUDA {
            RWStructuredBuffer<float> output;

            void writeValues(
                RWStructuredBuffer<float> results,
                StructuredBuffer<float> input,
                uint index
            ) {
                float val = input.Load(index);
                results.Store(index, val * 2.0f);
                output[index] = val + 1.0f;
                float readBack = results[index];
            }

            compute {
                void main() {}
            }
        }
        """

        lexer = Lexer(source_code)
        parser = Parser(lexer.tokens)
        ast = parser.parse()

        codegen = CudaCodeGen()
        cuda_code = codegen.generate(ast)

        assert "float* output;" in cuda_code
        assert "float* results" in cuda_code
        assert "const float* input" in cuda_code
        assert "float val = input[index];" in cuda_code
        assert "results[index] = (val * 2.0f);" in cuda_code
        assert "output[index] = (val + 1.0f);" in cuda_code
        assert "float readBack = results[index];" in cuda_code
        assert "RWStructuredBuffer<" not in cuda_code
        assert ".Store(" not in cuda_code
        compile_cuda_if_nvcc_available(cuda_code, tmp_path)

    def test_shader_clock_builtins_lower_to_cuda_clocks(self):
        source_code = """
        shader Probe {
            uint64_t stamp() { return clockRealtimeEXT(); }
            compute {
                layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
                buffer uint64_t* out_buf;
                buffer uvec2* pair_buf;
                void main() {
                    uint64_t t = clockRealtimeEXT();
                    uint64_t u = clockARB();
                    uvec2 r = clockRealtime2x32EXT();
                    uvec2 s = clock2x32ARB();
                    out_buf[0] = t + stamp() + u;
                    pair_buf[0] = r + s;
                }
            }
        }
        """

        cuda_code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

        assert "uint64_t t = cgl_cuda_realtime_clock();" in cuda_code
        assert "uint64_t u = clock64();" in cuda_code
        assert "uint2 r = cgl_cuda_realtime_clock2x32();" in cuda_code
        assert "uint2 s = cgl_cuda_clock2x32();" in cuda_code
        assert 'asm volatile("mov.u64 %0, %%globaltimer;"' in cuda_code
        assert "clockRealtimeEXT" not in cuda_code
        assert "clockARB" not in cuda_code
        assert "clockRealtime2x32EXT" not in cuda_code
        assert "clock2x32ARB" not in cuda_code

    def test_shader_clock_builtin_with_arguments_is_refused_for_cuda(self):
        source_code = """
        shader Probe {
            compute {
                layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
                buffer uint64_t* out_buf;
                void main() {
                    out_buf[0] = clockARB(1);
                }
            }
        }
        """

        with pytest.raises(ValueError, match=r"clockARB requires 0 arguments"):
            CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

    def test_shader_clock_pair_arithmetic_uses_uint2_helpers_for_cuda(self, tmp_path):
        # CUDA's uint2 has no operators: a 2x32 clock read used directly as an
        # operand must go through the same helpers as any other uvec2 value.
        source_code = """
        shader Probe {
            compute {
                layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
                buffer uvec2* pair_buf;
                void main() {
                    pair_buf[0] = clock2x32ARB() + clockRealtime2x32EXT();
                    pair_buf[1] = clock2x32ARB() * 2u;
                }
            }
        }
        """

        cuda_code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())
        compact = "".join(cuda_code.split())

        assert (
            "pair_buf[0]=cgl_uint2_add(cgl_cuda_clock2x32(),cgl_cuda_realtime_clock2x32());"
            in compact
        )
        assert "pair_buf[1]=cgl_uint2_mul_scalar(cgl_cuda_clock2x32(),2u);" in compact
        compile_cuda_if_nvcc_available(cuda_code, tmp_path)


def test_scalar_f64_constructor_emits_double_cast():
    source_code = """
    shader DoubleCast {
        f64 cast_it(f64 value) {
            return f64(value);
        }
    }
    """
    cuda_code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())
    assert "f64(" not in cuda_code
    assert "return static_cast<double>(value);" in cuda_code


@pytest.mark.parametrize(
    ("alias", "cuda_type"),
    [
        ("f32", "float"),
        ("f64", "double"),
        ("i8", "char"),
        ("u8", "unsigned char"),
        ("i16", "short"),
        ("u16", "unsigned short"),
        ("i32", "int"),
        ("u32", "unsigned int"),
        ("i64", "long long"),
        ("u64", "unsigned long long"),
    ],
)
def test_sized_scalar_constructor_lowers_to_static_cast(alias, cuda_type):
    # Several of these types are more than one word, and C++ has no functional cast such as
    # `unsigned int(x)` for them.
    source_code = f"""
    shader SizedCast {{
        f64 widen(i32 value) {{
            return f64({alias}(value));
        }}
    }}
    """
    cuda_code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

    assert f"return static_cast<double>(static_cast<{cuda_type}>(value));" in cuda_code
    assert f"{alias}(" not in cuda_code


def test_sized_scalar_constructors_from_issue_2330_compile_with_nvcc(tmp_path):
    source_code = """
    shader Cast {
        compute {
            layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
            buffer int* iin;
            buffer double* outp;

            void main() {
                uint i = gl_GlobalInvocationID.x;
                outp[i] = f64(iin[i]) + f64(i64(iin[i])) + f64(u32(iin[i]));
            }
        }
    }
    """
    cuda_code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

    assert (
        "static_cast<double>(iin[i]) + "
        "static_cast<double>(static_cast<long long>(iin[i]))"
    ) in cuda_code
    assert "static_cast<double>(static_cast<unsigned int>(iin[i]))" in cuda_code
    compile_cuda_if_nvcc_available(cuda_code, tmp_path)


def test_unsized_scalar_constructors_keep_functional_casts():
    source_code = """
    shader PlainCast {
        f64 plain(i32 value) {
            return double(float(int(uint(value))));
        }
    }
    """
    cuda_code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

    assert "return double(float(int(uint(value))));" in cuda_code


def test_vector_constructor_splats_a_scalar_cast(tmp_path):
    source_code = """
    shader Splat {
        ivec3 widen(uint x) {
            ivec3 a = ivec3(int(x));
            vec4 c = vec4(float(x));
            uvec2 d = uvec2(u64(x));
            return a + ivec3(c.x) + ivec3(int(d.x));
        }
    }
    """
    cuda_code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

    assert "int3 a = cgl_int3_splat(int(x));" in cuda_code
    assert "float4 c = cgl_float4_splat(float(x));" in cuda_code
    assert "uint2 d = cgl_uint2_splat(" in cuda_code
    assert "__device__ inline int3 cgl_int3_splat(int value)" in cuda_code
    assert "make_int3(int(x))" not in cuda_code
    assert "make_float4(float(x))" not in cuda_code
    compile_cuda_if_nvcc_available(cuda_code, tmp_path)


def test_half_vector_constructor_splats_a_half_cast(tmp_path):
    source_code = """
    shader Splat {
        f16vec3 widen(float x) {
            f16vec4 b = f16vec4(f16(x));
            return f16vec3(half(x)) + f16vec3(b.x);
        }
    }
    """
    cuda_code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

    assert "cgl_half4 b = cgl_cgl_half4_splat(__float2half(x));" in cuda_code
    assert "cgl_cgl_half3_splat(__float2half(x))" in cuda_code
    assert "cgl_make_half3(__float2half(x))" not in cuda_code
    assert "cgl_make_half4(__float2half(x))" not in cuda_code
    compile_cuda_if_nvcc_available(cuda_code, tmp_path)


def test_vector_constructor_keeps_user_function_named_like_a_cast():
    source_code = """
    shader UserCast {
        int scale(uint x) {
            return int(x) * 2;
        }

        ivec3 widen(uint x) {
            return ivec3(scale(x), 1, 2);
        }
    }
    """
    cuda_code = CudaCodeGen().generate(Parser(Lexer(source_code).tokens).parse())

    assert "make_int3(scale(x), 1, 2)" in cuda_code


def test_fixed_width_integers_include_cstdint(tmp_path):
    source_code = """
    shader Wide {
        compute {
            layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
            buffer uint* uin;
            buffer uint* outp;

            void main() {
                uint i = gl_GlobalInvocationID.x;
                uint64_t w = uint64_t(uin[i]) * uint64_t(3);
                uint16_t h = uint16_t(uin[i]);
                uint8_t b = uint8_t(uin[i]);
                outp[i] = uint(w) + uint(h) + uint(b);
            }
        }
    }
    """

    ast = Parser(Lexer(source_code).tokens).parse()
    cuda_code = CudaCodeGen().generate(ast)

    assert "#include <cstdint>" in cuda_code
    assert cuda_code.index("#include <cstdint>") < cuda_code.index("uint64_t")
    assert "uint64_t" in cuda_code
    assert "uint16_t" in cuda_code
    assert "uint8_t" in cuda_code
    compile_cuda_if_nvcc_available(cuda_code, tmp_path)


def test_cbuffer_vector_member_arithmetic_uses_vector_helpers(tmp_path):
    source_code = """
    shader P {
        buffer float* outp;
        cbuffer Params {
            vec2 offset;
        };
        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
            void main() {
                uint i = gl_GlobalInvocationID.x;
                vec2 a = vec2(outp[i], 1.0);
                vec2 b = a + a;
                vec2 r = offset + offset;
                vec2 s = offset * 2.0;
                outp[i] = b.x + r.x + s.y;
            }
        }
    }
    """

    ast = Parser(Lexer(source_code).tokens).parse()
    cuda_code = CudaCodeGen().generate(ast)

    assert "__constant__ float2 offset;" in cuda_code
    assert "float2 r = cgl_float2_add(offset, offset);" in cuda_code
    assert "(offset + offset)" not in cuda_code
    assert "(offset * 2.0" not in cuda_code
    compile_cuda_if_nvcc_available(cuda_code, tmp_path)
