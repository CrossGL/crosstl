import re
import shutil
import subprocess

import pytest

from crosstl.backend.CUDA.CudaAst import (
    AssignmentNode,
    AtomicOperationNode,
    CastNode,
    EnumNode,
    ForNode,
    FunctionCallNode,
    IfNode,
    KernelLaunchNode,
    MemberAccessNode,
    ReturnNode,
    SharedMemoryNode,
    StructNode,
    TypeAliasNode,
    UnaryOpNode,
    VariableNode,
    WhileNode,
)
from crosstl.backend.CUDA.CudaCrossGLCodeGen import CudaToCrossGLConverter
from crosstl.backend.CUDA.CudaLexer import CudaLexer
from crosstl.backend.CUDA.CudaParser import CudaParser
from crosstl.backend.CUDA.directed_rounding import DirectedRoundingUnsupportedError
from crosstl.translator.codegen.cuda_codegen import CudaCodeGen
from crosstl.translator.lexer import Lexer as CrossGLLexer
from crosstl.translator.parser import CrossGLFunctionBodyParseError
from crosstl.translator.parser import Parser as CrossGLParser
from tests.lowering_refusal_helpers import (
    cuda_import_partial_output,
    cuda_partial_output,
)

EXTERNAL_SAMPLES = [
    {
        "repo": "https://github.com/NVIDIA/cuda-samples",
        "commit": "b7c5481c556c3fe98db060207ecaa41a4b9a9abc",
        "paths": [
            "cpp/0_Introduction/simpleAtomicIntrinsics/simpleAtomicIntrinsics_kernel.cuh",
            "cpp/0_Introduction/fp16ScalarProduct/fp16ScalarProduct.cu",
            "cpp/0_Introduction/mergeSort/mergeSort.cu",
            "cpp/0_Introduction/simpleSurfaceWrite/simpleSurfaceWrite.cu",
            "cpp/0_Introduction/simpleTexture3D/simpleTexture3D_kernel.cu",
            "cpp/0_Introduction/simpleVoteIntrinsics/simpleVote_kernel.cuh",
            "cpp/2_Concepts_and_Techniques/boxFilter/boxFilter_kernel.cu",
            "cpp/2_Concepts_and_Techniques/interval/cuda_interval_rounded_arith.h",
            "cpp/2_Concepts_and_Techniques/MC_SingleAsianOptionP/src/pricingengine.cu",
            "cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu",
            "cpp/2_Concepts_and_Techniques/scan/scan.cu",
            "cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu",
            "cpp/3_CUDA_Features/cudaCompressibleMemory/saxpy.cu",
            "cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.cu",
            "cpp/3_CUDA_Features/cdpAdvancedQuicksort/cdpAdvancedQuicksort.cu",
            "cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu",
            "cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs.cu",
            "cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu",
            "cpp/4_CUDA_Libraries/batchCUBLAS/batchCUBLAS.h",
            "cpp/5_Domain_Specific/BlackScholes/BlackScholes_kernel.cuh",
            "cpp/5_Domain_Specific/dxtc/dxtc.cu",
            "cpp/5_Domain_Specific/stereoDisparity/stereoDisparity_kernel.cuh",
            "cpp/6_Performance/transpose/transpose.cu",
            "cpp/9_CUDA_Tile/Benchmark_Common/matmul_benchmark.h",
        ],
    },
    {
        "repo": "https://github.com/NVIDIA/cccl",
        "commit": "5a9ea633bfe63f113f4e99ecd505985ec2c38206",
        "paths": [
            "cudax/test/stf/examples/05-stencil.cu",
            "cub/examples/block/example_block_reduce_dyn_smem.cu",
            "cub/cub/device/dispatch/kernels/kernel_transform.cuh",
            "libcudacxx/include/cuda/__bit/bit_reverse.h",
            "libcudacxx/include/cuda/std/__concepts/equality_comparable.h",
            "libcudacxx/include/cuda/std/__fwd/fp.h",
            "libcudacxx/include/cuda/std/__variant/comparison.h",
            "thrust/examples/cuda/async_reduce.cu",
        ],
    },
    {
        "repo": "https://github.com/NVIDIA/cccl",
        "commit": "03e7b555e34480302bca1681bd7caff88aa155a9",
        "paths": [
            "examples/cudax/vector_add/vector_add.cu",
            "cudax/examples/stf/linear_algebra/cg_dense_2D.cu",
            "examples/ccclrt/kernel_launch_patterns/kernel.cu",
        ],
    },
    {
        "repo": "https://github.com/NVIDIA/cccl",
        "commit": "3632bcc762ab095c0f3221d7f019fb14c0c1e18b",
        "paths": [
            "cub/cub/device/dispatch/kernels/kernel_transform.cuh",
            "thrust/thrust/detail/type_traits.h",
        ],
    },
    {
        "repo": "https://github.com/NVIDIA/cccl",
        "commit": "5ea5d42567693aad8c0e5d6316155ecc612fdc71",
        "paths": ["thrust/examples/uninitialized_vector.cu"],
    },
    {
        "repo": "https://github.com/NVIDIA/cccl",
        "commit": "cea7dcd759b81d3059db8b74a3d5d4005ce4a398",
        "paths": [
            "README.md",
            "libcudacxx/include/cuda/__barrier/barrier_block_scope.h",
        ],
    },
    {
        "repo": "https://github.com/NVIDIA/cccl",
        "commit": "4be2ca2ac374f25338da2586bd39acc171e524cd",
        "paths": ["c/parallel/src/jit_templates/traits.h"],
    },
    {
        "repo": "https://github.com/NVIDIA/cccl",
        "commit": "17869e1d46314036843a9ff9a0cb726de560e94e",
        "paths": ["libcudacxx/include/cuda/std/__utility/pair.h"],
    },
    {
        "repo": "https://github.com/NVIDIA/cutlass",
        "commit": "2599f2975b06a67d5ee25e4a7292afeda1475c9b",
        "paths": [
            "examples/cute/tutorial/sgemm_1.cu",
            "test/unit/cute/ampere/tiled_cp_async.cu",
        ],
    },
    {
        "repo": "https://github.com/NVIDIA/cutlass",
        "commit": "d80a4e53b52b42550659a8696dab32705265e324",
        "paths": ["include/cute/stride.hpp"],
    },
    {
        "repo": "https://github.com/NVIDIA/cutlass",
        "commit": "1fc71b3ed1cab3541f7482c68ee19d0e40ef69d3",
        "paths": ["examples/common/dist_gemm_helpers.h"],
    },
    {
        "repo": "https://github.com/NVlabs/tiny-cuda-nn",
        "commit": "749dd70c5afc5a9dadb85e5652ed65d55e0ba187",
        "paths": ["src/fully_fused_mlp.cu", "src/object.cu"],
    },
    {
        "repo": "https://github.com/NVIDIA/CUDALibrarySamples",
        "commit": "830c6b0e5b4bf44e6d487c8505dbe42ef243b8a9",
        "paths": [
            "MathDx/cuFFTDx/02_simple_fft_block/simple_fft_block.cu",
            "cuTENSOR/reduction.cu",
        ],
    },
    {
        "repo": "https://github.com/llvm/llvm-project",
        "commit": "6d5c94203652a52b51b37ad4768bc1a7066f029c",
        "paths": ["clang/test/SemaCUDA/consteval-func.cu"],
    },
    {
        "repo": "https://github.com/NVIDIA/nvidia-hpcg",
        "commit": "7dd63cd06c0620dddd5702ad7b4fca376c19813e",
        "paths": ["src/CudaKernels.cu"],
    },
    {
        "repo": "https://github.com/rapidsai/cudf",
        "commit": "d387ee637326739a00bb4825eebb2ad0c66bdd01",
        "paths": ["cpp/include/cudf/hashing/detail/hash_functions.cuh"],
    },
    {
        "repo": "https://github.com/Madreag/turbo3-cuda",
        "commit": "ae6ee21b92bc3e0fb4e6a5ab7383497861e644cc",
        "paths": ["ggml/src/ggml-cuda/fattn-vec.cuh"],
    },
    {
        "repo": "https://github.com/ggml-org/llama.cpp",
        "commit": "7c158fbb4aec1bdc9c81d6ca0e785139f4826fae",
        "paths": ["ggml/src/ggml-cuda/common.cuh"],
    },
    {
        "repo": "https://github.com/LLNL/RAJA",
        "commit": "2b575f125fd37fdbd6dafdd84cd6c97a025321a1",
        "paths": ["include/RAJA/policy/cuda/intrinsics.hpp"],
    },
    {
        "repo": "https://github.com/cupy/cupy",
        "commit": "ba594a4aebbfda022ba20575a161b88d9d54665a",
        "paths": [
            "cupy/_core/include/cupy/carray.cuh",
            "cupy/_core/include/cupy/complex/complex_inl.h",
        ],
    },
]


def parse_cuda(source):
    return CudaParser(CudaLexer(source).tokenize()).parse()


def cuda_to_crossgl(source):
    return CudaToCrossGLConverter().generate(parse_cuda(source))


def assert_crossgl_reparse(source):
    CrossGLParser(CrossGLLexer(source).tokens).parse()


def crossgl_to_cuda(source):
    return CudaCodeGen().generate(CrossGLParser(CrossGLLexer(source).tokens).parse())


def compile_cuda_if_nvcc_available(cuda_code, tmp_path):
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        return False

    source_path = tmp_path / "roundtrip.cu"
    object_path = tmp_path / "roundtrip.o"
    source_path.write_text(cuda_code, encoding="utf-8")

    result = subprocess.run(
        [nvcc, "-std=c++17", "-c", str(source_path), "-o", str(object_path)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr + "\n\n" + cuda_code
    return True


COMPILER_MANUAL_SAMPLER_FIXTURE = """
shader DirectXMixedManualSamplerUsageUnsupportedShader {
  compute {
    layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
    layout(set = 0, binding = 0) buffer vec4* values;
    layout(set = 0, binding = 2) uniform sampler2DShadow shadowMap;
    layout(set = 0, binding = 3) uniform sampler2DArrayShadow shadowAtlas;
    layout(set = 0, binding = 5) sampler sharedShadowSampler;

    void main() {
      float visibility =
          textureCompare(shadowMap, sharedShadowSampler,
                         vec2(0.5, 0.5), 0.25);
      float manualVisibility =
          textureCompareLodManual(shadowAtlas, sharedShadowSampler,
                                  vec3(0.25, 0.5, 1.0), 0.33, 2.0,
                                  less_equal);
      values[0] = vec4(visibility, manualVisibility, 0.0, 1.0);
      return;
    }
  }
}
"""


COMPILER_MATRIX_CONSTRUCTOR_FIXTURE = """
shader MatrixConstructorComputeShader {
  compute {
    layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
    layout(set = 0, binding = 0) buffer float* values;

    void keep(mat2 flattened, mat2 diagonal, mat3 expanded, mat3 basis) {
      values[0] = 1.0;
      return;
    }

    void main() {
      mat2 flattened = mat2(1.0, 2.0, 3.0, 4.0);
      mat2 diagonal = mat2(5.0);
      mat3 expanded = mat3(flattened);
      vec3 c0 = vec3(1.0, 2.0, 3.0);
      vec3 c1 = vec3(4.0, 5.0, 6.0);
      vec3 c2 = vec3(7.0, 8.0, 9.0);
      mat3 basis = mat3(c0, c1, c2);
      keep(flattened, diagonal, expanded, basis);
      return;
    }
  }
}
"""


def assert_cuda_fixture_reverse_codegen_prunes_generated_matrix_helpers(source):
    cuda_code = crossgl_to_cuda(source)
    assert "struct float2x2" in cuda_code
    return assert_cuda_reverse_codegen_prunes_generated_matrix_helpers(cuda_code)


def assert_cuda_reverse_codegen_prunes_generated_matrix_helpers(cuda_code):
    crossgl = cuda_to_crossgl(cuda_code)

    assert "struct float2x2" not in crossgl
    assert "operator_multiply" not in crossgl
    assert "CGL_COLUMNS" not in crossgl
    assert_crossgl_reparse(crossgl)
    return crossgl


def test_external_fixture_metadata_records_repositories_and_commits():
    assert all(
        sample["repo"].startswith("https://github.com/") for sample in EXTERNAL_SAMPLES
    )
    assert all(len(sample["commit"]) == 40 for sample in EXTERNAL_SAMPLES)
    assert all(sample["paths"] for sample in EXTERNAL_SAMPLES)


def test_compiler_manual_sampler_fixture_refuses_cuda_depth_compare_and_prunes_helpers():
    # Reduced from CrossGL-Compiler/tests/fixtures/
    # DirectXMixedManualSamplerUsageUnsupportedShader.cgl. A CUDA texture object has no
    # depth comparison, so the program is refused; its partial output still round-trips.
    program = CrossGLParser(
        CrossGLLexer(COMPILER_MANUAL_SAMPLER_FIXTURE).tokens
    ).parse()
    cuda_code, refusal = cuda_partial_output(CudaCodeGen().generate, program)
    assert "CUDA shadow resource call: textureCompare on sampler2DShadow" in refusal
    # The program has no matrices, so the output defines none.
    assert "struct float2x2" not in cuda_code

    crossgl = assert_cuda_reverse_codegen_prunes_generated_matrix_helpers(cuda_code)

    assert len(crossgl) < 2_000
    assert "textureCompareLodManual(" in crossgl
    assert "var visibility: f32 = 0.0f;" in crossgl


def test_compiler_matrix_constructor_fixture_reverse_codegen_prunes_cuda_helpers():
    # Reduced from CrossGL-Compiler/tests/fixtures/MatrixConstructorComputeShader.cgl.
    crossgl = assert_cuda_fixture_reverse_codegen_prunes_generated_matrix_helpers(
        COMPILER_MATRIX_CONSTRUCTOR_FIXTURE
    )

    assert len(crossgl) < 2_000
    assert (
        "void keep(mat2 flattened, mat2 diagonal, mat3 expanded, mat3 basis)" in crossgl
    )
    assert "var flattened: mat2 = mat2(1.0f, 2.0f, 3.0f, 4.0f);" in crossgl
    assert "var basis: mat3 = mat3(c0, c1, c2);" in crossgl


def test_llvm_cuda_consteval_device_function_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/llvm/llvm-project
    # commit: 6d5c94203652a52b51b37ad4768bc1a7066f029c
    # path: clang/test/SemaCUDA/consteval-func.cu
    source = """
    __device__ consteval int f() { return 0; }
    int main() { return f(); }
    """

    ast = parse_cuda(source)
    crossgl = cuda_to_crossgl(source)

    function_signatures = [
        (function.name, function.return_type, function.qualifiers)
        for function in ast.functions
    ]
    assert function_signatures == [
        ("f", "int", ["__device__", "consteval"]),
        ("main", "int", []),
    ]
    assert "i32 f()" in crossgl
    assert "i32 main()" in crossgl
    assert "return f();" in crossgl
    assert "consteval" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_current_cccl_function_try_block_main_parses_and_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cccl
    # commit: 03e7b555e34480302bca1681bd7caff88aa155a9
    # path: examples/cudax/vector_add/vector_add.cu
    source = """
    __global__ void vectorAdd(float* C) {
        C[0] = 1.0f;
    }

    int main(void) try {
        vectorAdd<<<1, 1>>>(nullptr);
        return 0;
    } catch (const std::exception& e) {
        return 1;
    }
    """

    ast = parse_cuda(source)
    crossgl = cuda_to_crossgl(source)

    assert [function.name for function in ast.functions] == ["main"]
    assert [kernel.name for kernel in ast.kernels] == ["vectorAdd"]
    assert isinstance(ast.functions[0].body[0], KernelLaunchNode)
    assert isinstance(ast.functions[0].body[1], ReturnNode)
    assert "i32 main()" in crossgl
    assert "Kernel launch: vectorAdd<<<1, 1>>>()" in crossgl
    assert_crossgl_reparse(crossgl)


def test_current_cccl_three_way_operator_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cccl
    # commit: 17869e1d46314036843a9ff9a0cb726de560e94e
    # path: libcudacxx/include/cuda/std/__utility/pair.h
    source = """
    template <class _T1, class _T2>
    _CCCL_API constexpr int operator<=>(const pair<_T1, _T2>& __x,
                                        const pair<_T1, _T2>& __y)
    {
      return compare(__x.first, __y.first);
    }
    """

    ast = parse_cuda(source)
    crossgl = cuda_to_crossgl(source)

    function = ast.functions[0]
    assert function.name == "operator<=>"
    assert function.qualifiers == ["_CCCL_API", "constexpr"]
    assert [(param.vtype, param.name) for param in function.params] == [
        ("const pair<_T1, _T2> &", "__x"),
        ("const pair<_T1, _T2> &", "__y"),
    ]
    assert "i32 operator_three_way(pair<_T1, _T2> __x, pair<_T1, _T2> __y)" in crossgl
    assert "i32 operator<=>" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_current_cccl_exec_check_macro_prefixed_template_constructor_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cccl
    # commit: 17869e1d46314036843a9ff9a0cb726de560e94e
    # path: libcudacxx/include/cuda/std/__utility/pair.h
    source = """
    template <class _T1, class _T2,
              bool = __must_synthesize_assignment_v<_T1>
                     || __must_synthesize_assignment_v<_T2>>
    struct __pair_base
    {
      _T1 first;
      _T2 second;

      _CCCL_EXEC_CHECK_DISABLE
      template <class _Constraints = __pair_constraints<_T1, _T2>,
                enable_if_t<_Constraints::__explicit_default_constructible, int> = 0>
      _CCCL_API explicit constexpr __pair_base() noexcept(
        is_nothrow_default_constructible_v<_T1>
        && is_nothrow_default_constructible_v<_T2>)
          : first()
          , second()
      {}

      _CCCL_EXEC_CHECK_DISABLE
      _CCCL_HIDE_FROM_ABI constexpr __pair_base(const __pair_base&) = default;
    };
    """

    ast = parse_cuda(source)
    crossgl = cuda_to_crossgl(source)

    pair_base = ast.structs[0]
    assert pair_base.name == "__pair_base"
    assert [(member.vtype, member.name) for member in pair_base.members] == [
        ("_T1", "first"),
        ("_T2", "second"),
    ]
    assert "struct __pair_base" in crossgl
    assert "_CCCL_EXEC_CHECK_DISABLE" not in crossgl
    assert "_CCCL_HIDE_FROM_ABI" not in crossgl
    assert "__pair_base()" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_current_cccl_requires_requires_struct_specialization_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cccl
    # commit: 17869e1d46314036843a9ff9a0cb726de560e94e
    # path: libcudacxx/include/cuda/std/__utility/pair.h
    source = """
    template <class _T1, class _T2, class _U1, class _U2>
      requires requires {
        typename pair<common_type_t<_T1, _U1>, common_type_t<_T2, _U2>>;
      }
    struct common_type<pair<_T1, _T2>, pair<_U1, _U2>>
    {
      using type = pair<common_type_t<_T1, _U1>,
                        common_type_t<_T2, _U2>>;
    };

    __device__ int keep_after_requires(int value) {
        return value;
    }
    """

    ast = parse_cuda(source)
    crossgl = cuda_to_crossgl(source)

    assert ast.structs[0].name == "common_type<pair<_T1, _T2>, pair<_U1, _U2>>"
    assert ast.functions[0].name == "keep_after_requires"
    assert "struct common_type_pair__T1__T2_pair__U1__U2 {" in crossgl
    assert "i32 keep_after_requires(i32 value)" in crossgl
    assert "requires requires" not in crossgl
    assert "typename pair" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_current_cccl_mutable_template_member_declaration_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cccl
    # commit: 03e7b555e34480302bca1681bd7caff88aa155a9
    # path: cudax/examples/stf/linear_algebra/cg_dense_2D.cu
    source = """
    template <typename T>
    struct solver_state {
      size_t N;
      mutable std::vector<std::shared_ptr<logical_data<slice<double>>>> handles;
    };
    """

    ast = parse_cuda(source)
    crossgl = cuda_to_crossgl(source)

    assert ast.structs[0].name == "solver_state"
    assert [(member.vtype, member.name) for member in ast.structs[0].members] == [
        ("size_t", "N"),
        ("std::vector<std::shared_ptr<logical_data<slice<double>>>>", "handles"),
    ]
    assert ast.structs[0].members[1].qualifiers == ["mutable"]
    assert "std_vector<std_shared_ptr<logical_data<slice<double>>>> handles;" in crossgl
    assert_crossgl_reparse(crossgl)


def test_current_cccl_class_elaborated_parameter_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cccl
    # commit: 03e7b555e34480302bca1681bd7caff88aa155a9
    # path: cudax/examples/stf/linear_algebra/cg_dense_2D.cu
    source = """
    class vector {
    public:
      size_t nblocks;
    };

    void dot(vector& a, class vector& b) {
      return;
    }
    """

    ast = parse_cuda(source)
    crossgl = cuda_to_crossgl(source)

    dot = ast.functions[0]
    assert [(param.vtype, param.name) for param in dot.params] == [
        ("vector &", "a"),
        ("class vector &", "b"),
    ]
    assert "void dot(vector a, vector b)" in crossgl
    assert "class vector" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_current_cutlass_alternative_not_operator_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cutlass
    # commit: 1fc71b3ed1cab3541f7482c68ee19d0e40ef69d3
    # path: examples/common/dist_gemm_helpers.h
    source = """
    using AtomicBoolean = cuda::atomic<bool>;

    __global__ void delay_kernel(const AtomicBoolean* atomic_flag_ptr) {
      while (not atomic_flag_ptr->load()) {
        __nanosleep(40);
      }
    }
    """

    ast = parse_cuda(source)
    crossgl = cuda_to_crossgl(source)
    loop = ast.kernels[0].body[0]

    assert isinstance(loop, WhileNode)
    assert isinstance(loop.condition, UnaryOpNode)
    assert loop.condition.op == "!"
    assert "while ((!atomic_flag_ptr->load()))" in crossgl
    assert "not atomic_flag_ptr" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_tiny_cuda_nn_fmt_named_argument_string_literal_suffix_parse():
    # Upstream source:
    # repo: https://github.com/NVlabs/tiny-cuda-nn
    # commit: 749dd70c5afc5a9dadb85e5652ed65d55e0ba187
    # path: src/object.cu
    source = """
    void build(const char* device_function) {
        auto kernel = dfmt(0,
                           R"(template body)",
                           "DEVICE_FUNCTION"_a = device_function);
    }
    """

    ast = parse_cuda(source)
    crossgl = cuda_to_crossgl(source)
    dfmt_call = ast.functions[0].body[0].value

    assert isinstance(dfmt_call.args[2], AssignmentNode)
    assert dfmt_call.args[2].left == '"DEVICE_FUNCTION"_a'
    assert dfmt_call.args[2].right == "device_function"
    # CrossGL has no raw strings or user-defined literals; the host call is refused rather than read as an empty
    # body.
    with pytest.raises(CrossGLFunctionBodyParseError):
        assert_crossgl_reparse(crossgl)


def test_cccl_libcudacxx_concept_emulation_declaration_is_skipped():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cccl
    # commit: 5a9ea633bfe63f113f4e99ecd505985ec2c38206
    # path: libcudacxx/include/cuda/std/__concepts/equality_comparable.h
    source = """
    template <class _Tp>
    _CCCL_CONCEPT _With_lvalue_reference =
      _CCCL_REQUIRES_EXPR((_Tp))(typename(__make_const_lvalue_ref<_Tp>));

    __device__ int keep_after_concept(int value) {
        return value;
    }
    """

    ast = parse_cuda(source)
    crossgl = cuda_to_crossgl(source)

    assert ast.global_variables == []
    assert [function.name for function in ast.functions] == ["keep_after_concept"]
    assert "i32 keep_after_concept(i32 value)" in crossgl
    assert "_CCCL_CONCEPT" not in crossgl
    assert "_CCCL_REQUIRES_EXPR" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_cccl_libcudacxx_forward_scoped_enum_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cccl
    # commit: 5a9ea633bfe63f113f4e99ecd505985ec2c38206
    # path: libcudacxx/include/cuda/std/__fwd/fp.h
    source = """
    _CCCL_BEGIN_NAMESPACE_CUDA_STD

    enum class __fp_format;

    template <__fp_format _Fmt>
    class __cccl_fp;

    __device__ int keep_after_forward_decl(int value) {
        return value;
    }

    _CCCL_END_NAMESPACE_CUDA_STD
    """

    ast = parse_cuda(source)
    crossgl = cuda_to_crossgl(source)

    assert isinstance(ast.structs[0], EnumNode)
    assert ast.structs[0].name == "__fp_format"
    assert ast.structs[0].members == []
    assert ast.structs[0].is_scoped is True
    assert isinstance(ast.structs[1], StructNode)
    assert ast.structs[1].name == "__cccl_fp"
    assert ast.structs[1].members == []
    assert [function.name for function in ast.functions] == ["keep_after_forward_decl"]
    assert "enum __fp_format" in crossgl
    assert "struct __cccl_fp" in crossgl
    assert "i32 keep_after_forward_decl(i32 value)" in crossgl
    assert_crossgl_reparse(crossgl)


def test_cccl_annotated_ptr_explicit_constexpr_constructor_is_skipped():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cccl
    # commit: 5a9ea633bfe63f113f4e99ecd505985ec2c38206
    # path: libcudacxx/include/cuda/__annotated_ptr/annotated_ptr.h
    source = """
    template <typename _Tp, typename _Property>
    class annotated_ptr : private ::cuda::__annotated_ptr_base<_Property>
    {
    private:
      pointer __repr = nullptr;

    public:
      _CCCL_HOST_DEVICE_API explicit constexpr annotated_ptr(pointer __p) noexcept
          : __repr{__p}
      {
        if constexpr (__is_smem) { return; }
      }
    };
    """

    ast = parse_cuda(source)
    crossgl = cuda_to_crossgl(source)

    assert ast.structs[0].name == "annotated_ptr"
    assert [(member.vtype, member.name) for member in ast.structs[0].members] == [
        ("pointer", "__repr")
    ]
    assert "struct annotated_ptr" in crossgl
    assert "pointer __repr;" in crossgl
    assert "explicit" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_cuda_samples_interval_template_specializations_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cuda-samples
    # commit: b7c5481c556c3fe98db060207ecaa41a4b9a9abc
    # path: cpp/2_Concepts_and_Techniques/interval/cuda_interval_rounded_arith.h
    source = """
    template <class T> struct rounded_arith {};
    template <> struct rounded_arith<float> {};
    template <> struct rounded_arith<double> {};

    __device__ void use_specializations(rounded_arith<float>* f,
                                        rounded_arith<double>* d) {
        return;
    }
    """

    crossgl = cuda_to_crossgl(source)

    assert "struct rounded_arith_float {" in crossgl
    assert "struct rounded_arith_double {" in crossgl
    assert "ptr<rounded_arith_float> f" in crossgl
    assert "ptr<rounded_arith_double> d" in crossgl
    assert "rounded_arith<float>" not in crossgl
    assert "rounded_arith<double>" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_cuda_native_saxpy_round_trip_regenerates_native_cuda(tmp_path):
    source = """
    __global__ void saxpy(float* y, const float* x, float a, unsigned int n) {
        unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < n) {
            y[idx] = a * x[idx] + y[idx];
        }
    }
    """

    crossgl = cuda_to_crossgl(source)
    regenerated_cuda = crossgl_to_cuda(crossgl)

    assert "f32 a" in crossgl
    assert "u32 n" in crossgl
    assert "var idx: u32 = gl_GlobalInvocationID.x;" in crossgl

    assert 'extern "C" __global__ void saxpy(' in regenerated_cuda
    assert re.search(r"\bfloat\s+a\b", regenerated_cuda)
    assert re.search(r"\bunsigned\s+int\s+n\b", regenerated_cuda)
    assert re.search(r"\bunsigned\s+int\s+idx\b", regenerated_cuda)
    assert "threadIdx.x" in regenerated_cuda
    assert "blockIdx.x" in regenerated_cuda
    assert "blockDim.x" in regenerated_cuda
    assert "gl_GlobalInvocationID" not in regenerated_cuda
    assert "gl_WorkGroupID" not in regenerated_cuda
    assert "gl_WorkGroupSize" not in regenerated_cuda
    assert "gl_LocalInvocationID" not in regenerated_cuda
    assert not re.search(r"\bf32\b", regenerated_cuda)
    assert not re.search(r"\bu32\b", regenerated_cuda)

    compile_cuda_if_nvcc_available(regenerated_cuda, tmp_path)


def test_cupy_carray_post_return_device_struct_methods_are_translated():
    # Upstream source:
    # repo: https://github.com/cupy/cupy
    # commit: ba594a4aebbfda022ba20575a161b88d9d54665a
    # path: cupy/_core/include/cupy/carray.cuh
    source = """
    class CIndexer {
      static unsigned int __device__ _log2(unsigned int x) {
        return __popc(x - 1);
      }
      static unsigned long long int __device__ _log2(unsigned long long int x) {
        return __popcll(x - 1);
      }
    };
    """

    ast = parse_cuda(source)
    crossgl = cuda_to_crossgl(source)

    assert ast.structs[0].name == "CIndexer"
    assert ast.structs[0].members == []
    assert "struct CIndexer" in crossgl
    assert "u32 CIndexer__log2(u32 x)" in crossgl
    assert "CIndexer__log2(u64 x)" in crossgl
    assert_crossgl_reparse(crossgl)


def test_cupy_complex_scoped_operator_member_definitions_are_skipped():
    # Upstream source:
    # repo: https://github.com/cupy/cupy
    # commit: ba594a4aebbfda022ba20575a161b88d9d54665a
    # path: cupy/_core/include/cupy/complex/complex_inl.h
    source = """
    template <typename T>
    inline __host__ __device__ complex<T>& complex<T>::operator=(const T& re) {
      real(re);
      imag(T());
      return *this;
    }

    template <typename T>
    __host__ __device__ inline complex<T>& complex<T>::operator+=(const complex<T> z) {
      *this = *this + z;
      return *this;
    }
    """

    ast = parse_cuda(source)
    crossgl = cuda_to_crossgl(source)

    assert ast.functions == []
    assert ast.structs == []
    assert "operator=" not in crossgl
    assert "operator+=" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_public_cccl_nested_templated_rebind_struct_is_skipped():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cccl
    # commit: 5ea5d42567693aad8c0e5d6316155ecc612fdc71
    # path: thrust/examples/uninitialized_vector.cu
    source = """
    template <typename T>
    struct uninitialized_allocator : thrust::device_allocator<T>
    {
      __host__ uninitialized_allocator() {}
      __host__ uninitialized_allocator(const uninitialized_allocator& other)
          : thrust::device_allocator<T>(other)
      {}
      __host__ ~uninitialized_allocator() {}

      uninitialized_allocator& operator=(const uninitialized_allocator&) = default;

      template <typename U>
      struct rebind
      {
        using other = uninitialized_allocator<U>;
      };

      __host__ __device__ void construct(T*)
      {
      }
    };

    using uninitialized_vector =
        thrust::device_vector<float, uninitialized_allocator<float>>;

    int main()
    {
      uninitialized_vector vec(10);
      vec.resize(20);
      return 0;
    }
    """

    ast = parse_cuda(source)
    crossgl = cuda_to_crossgl(source)

    assert ast.structs[0].name == "uninitialized_allocator"
    assert ast.structs[0].members == []
    assert ast.typedefs[0].name == "uninitialized_vector"
    assert ast.functions[0].name == "main"
    assert "struct uninitialized_allocator" in crossgl
    assert "rebind" not in crossgl
    assert "i32 main()" in crossgl
    assert_crossgl_reparse(crossgl)


def test_cuda_samples_eglstream_elaborated_struct_types_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cuda-samples
    # commit: b7c5481c556c3fe98db060207ecaa41a4b9a9abc
    # path: cpp/2_Concepts_and_Techniques/EGLStream_CUDA_CrossGPU/eglstrm_common.h
    source = """
    static double getMicrosecond(struct timespec t) {
        return (t.tv_sec * 1000000.0);
    }

    static inline void getTime(struct timespec *t) {
        clock_gettime(clock_id, t);
    }
    """

    crossgl = cuda_to_crossgl(source)

    assert "f64 getMicrosecond(timespec t)" in crossgl
    assert "void getTime(ptr<timespec> t)" in crossgl
    assert "struct timespec" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_cuda_samples_helper_multiprocess_elaborated_struct_cast_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cuda-samples
    # commit: b7c5481c556c3fe98db060207ecaa41a4b9a9abc
    # path: Common/helper_multiprocess.cpp
    source = """
    void host(int server_fd, sockaddr_un servaddr) {
        if (bind(server_fd, (struct sockaddr *)&servaddr, SUN_LEN(&servaddr)) < 0) {
            return;
        }
    }
    """

    ast = parse_cuda(source)
    crossgl = cuda_to_crossgl(source)
    bind_call = ast.functions[0].body[0].condition.left
    sockaddr_arg = bind_call.args[1]

    assert isinstance(bind_call, FunctionCallNode)
    assert isinstance(sockaddr_arg, CastNode)
    assert sockaddr_arg.target_type == "struct sockaddr *"
    assert "((sockaddr*)(&servaddr))" in crossgl
    assert "struct sockaddr" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_cuda_samples_matrix_mul_drv_multiword_integer_cast_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cuda-samples
    # commit: b7c5481c556c3fe98db060207ecaa41a4b9a9abc
    # path: Samples/0_Introduction/matrixMulDrv/matrixMulDrv.cpp
    source = """
    void host(size_t totalGlobalMem) {
        double totalGlobalMemInGbytes =
            (double)(long long unsigned int)totalGlobalMem / (1024.0 * 1024.0 * 1024.0);
    }
    """

    ast = parse_cuda(source)
    crossgl = cuda_to_crossgl(source)
    outer_cast = ast.functions[0].body[0].value.left

    assert isinstance(outer_cast, CastNode)
    assert outer_cast.target_type == "double"
    assert isinstance(outer_cast.expression, CastNode)
    assert outer_cast.expression.target_type == "unsigned long long int"
    assert "f64(u64(totalGlobalMem))" in crossgl
    assert_crossgl_reparse(crossgl)


def test_cuda_samples_simple_ipc_platform_error_guard_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cuda-samples
    # commit: b7c5481c556c3fe98db060207ecaa41a4b9a9abc
    # path: cpp/0_Introduction/simpleIPC/simpleIPC.cu
    source = """
    #if defined(__linux__)
    #define cpu_atomic_add32(a, x) __sync_add_and_fetch(a, x)
    #elif defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
    #define cpu_atomic_add32(a, x) InterlockedAdd((volatile LONG *)a, x)
    #else
    #error Unsupported system
    #endif

    static void barrierWait(volatile int *barrier, unsigned int n) {
        int count;
        count = cpu_atomic_add32(barrier, 1);
        if (count == n) {
            return;
        }
    }
    """

    crossgl = cuda_to_crossgl(source)

    assert "__sync_add_and_fetch(barrier, 1)" in crossgl
    assert "InterlockedAdd" not in crossgl
    assert "Unsupported system" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_cuda_samples_line_of_sight_anonymous_enum_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cuda-samples
    # commit: b7c5481c556c3fe98db060207ecaa41a4b9a9abc
    # path: cpp/4_CUDA_Libraries/lineOfSight/lineOfSight.cu
    source = """
    typedef unsigned char Bool;
    enum { False = 0, True = 1 };

    __global__ void computeVisibilities_kernel(Bool *visibilities) {
        visibilities[threadIdx.x] = True;
    }
    """

    crossgl = cuda_to_crossgl(source)

    assert "enum anonymous_enum_0 {" in crossgl
    assert "False = 0," in crossgl
    assert "True = 1," in crossgl
    assert "enum  {" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_cuda_samples_nested_scoped_template_return_type_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cuda-samples
    # commit: b7c5481c556c3fe98db060207ecaa41a4b9a9abc
    # path: cpp/2_Concepts_and_Techniques/streamOrderedAllocationP2P/streamOrderedAllocationP2P.cu
    source = """
    std::multimap<std::pair<int, int>, int> getIdenticalGPUs() {
        return identicalGpus;
    }
    """

    crossgl = cuda_to_crossgl(source)

    assert "std_multimap<std_pair<i32, i32>, i32> getIdenticalGPUs()" in crossgl
    assert "std::pair" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_cuda_samples_interval_buffer_parameter_keyword_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cuda-samples
    # commit: b7c5481c556c3fe98db060207ecaa41a4b9a9abc
    # path: cpp/2_Concepts_and_Techniques/interval/cuda_interval.h
    source = """
    template <typename T>
    __global__ void bisect(T* buffer, int index) {
        buffer[threadIdx.x] = index;
    }
    """

    crossgl = cuda_to_crossgl(source)

    assert "buffer_: array<T>" in crossgl
    assert "buffer_[gl_LocalInvocationID.x] = index;" in crossgl
    assert " buffer:" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_tiny_cuda_nn_precision_parameter_keyword_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVlabs/tiny-cuda-nn
    # commit: 749dd70c5afc5a9dadb85e5652ed65d55e0ba187
    # path: include/tiny-cuda-nn/common_device.h
    source = """
    template <typename T>
    __global__ void cast_from(const uint32_t num_elements,
                              const T* __restrict__ precision,
                              float* __restrict__ full_precision) {
        const uint32_t i = threadIdx.x + blockIdx.x * blockDim.x;
        if (i >= num_elements) return;

        full_precision[i] = (float)precision[i];
    }
    """

    crossgl = cuda_to_crossgl(source)

    assert "@binding(1) var<storage, read> precision_: array<T>" in crossgl
    assert "full_precision[i] = f32(precision_[i]);" in crossgl
    assert " precision:" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_cuda_samples_nvrtc_char_escape_literals_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cuda-samples
    # commit: b7c5481c556c3fe98db060207ecaa41a4b9a9abc
    # path: cpp/9_CUDA_Tile/tileMatmulAutotuner/backend_nvrtc.h
    source = r"""
    void clear(char* memBlock, unsigned int inputSize) {
        memBlock[inputSize] = '\x0';
        memBlock[0] = '\101';
    }
    """

    crossgl = cuda_to_crossgl(source)

    assert "memBlock[inputSize] = 0;" in crossgl
    assert "memBlock[0] = 65;" in crossgl
    assert "'\\x0'" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_cuda_samples_batch_cublas_unsigned_inline_union_and_comma_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cuda-samples
    # commit: b7c5481c556c3fe98db060207ecaa41a4b9a9abc
    # path: cpp/4_CUDA_Libraries/batchCUBLAS/batchCUBLAS.h
    source = """
    static __inline__ unsigned floatAsUInt(float x) {
        volatile union {
            float f;
            unsigned i;
        } xx;
        xx.f = x;
        return xx.i;
    }

    static __inline__ unsigned cuRand(void) {
        static unsigned int cuda_jsr = 123456789;
        return (cuda_jsr = cuda_jsr ^ (cuda_jsr << 17),
                cuda_jsr = cuda_jsr ^ (cuda_jsr >> 13),
                cuda_jsr = cuda_jsr ^ (cuda_jsr << 5));
    }
    """

    ast = parse_cuda(source)
    crossgl = cuda_to_crossgl(source)

    assert ast.functions[0].return_type == "unsigned int"
    assert ast.functions[0].name == "floatAsUInt"
    assert isinstance(ast.functions[0].body[0], StructNode)
    assert ast.functions[0].body[0].name == "anonymous_xx_layout"
    assert isinstance(ast.functions[0].body[1], VariableNode)
    assert ast.functions[0].body[1].vtype == "anonymous_xx_layout"

    assert "u32 floatAsUInt(f32 x)" in crossgl
    assert "struct anonymous_xx_layout" in crossgl
    assert "var xx: anonymous_xx_layout;" in crossgl
    # The comma operator survives as CrossGL's ``(a, b, c)``, not as a comment and a neutral value.
    assert "CUDA comma expression" not in crossgl
    assert (
        "return (cuda_jsr = (cuda_jsr ^ (cuda_jsr << 17)), "
        "cuda_jsr = (cuda_jsr ^ (cuda_jsr >> 13)), "
        "cuda_jsr = (cuda_jsr ^ (cuda_jsr << 5)));"
    ) in crossgl
    assert_crossgl_reparse(crossgl)


def test_cutlass_static_member_value_expression_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cutlass
    # commit: d80a4e53b52b42550659a8696dab32705265e324
    # path: include/cute/numeric/integral_constant.hpp
    source = """
    template <class T>
    constexpr bool is_integral_v = is_integral<T>::value;
    """

    crossgl = cuda_to_crossgl(source)

    assert "var is_integral_v: bool = is_integral_T_value;" in crossgl
    assert "::value" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_cutlass_empty_initializer_list_return_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cutlass
    # commit: d80a4e53b52b42550659a8696dab32705265e324
    # path: include/cute/numeric/integral_constant.hpp
    source = """
    template <auto v> struct C { static constexpr auto value = v; };

    template <auto t>
    C<(+t)> operator+(C<t>) {
        return {};
    }

    int zero() {
        return {0};
    }
    """

    crossgl = cuda_to_crossgl(source)

    assert "C_t operator_add(C<t> _unused_param_0)" in crossgl
    assert "return {};" in crossgl
    assert "i32 zero()" in crossgl
    assert "return {0};" in crossgl
    assert_crossgl_reparse(crossgl)


def test_tiny_cuda_nn_unroll_macro_markers_before_for_loops_parse_and_codegen():
    # Upstream source:
    # repo: https://github.com/NVlabs/tiny-cuda-nn
    # commit: 749dd70c5afc5a9dadb85e5652ed65d55e0ba187
    # path: src/fully_fused_mlp.cu
    source = """
    template <uint32_t N_ITERS>
    __device__ void threadblock_load_input_static(float* out,
                                                  const float* input) {
        __syncthreads();

        TCNN_PRAGMA_UNROLL
        for (uint32_t i = 0; i < N_ITERS; ++i) {
            out[i] = input[i];
        }

        _Pragma("unroll")
        for (uint32_t j = 0; j < N_ITERS; ++j) {
            out[j] = out[j];
        }
    }
    """

    ast = parse_cuda(source)
    body = ast.functions[0].body
    loops = [stmt for stmt in body if isinstance(stmt, ForNode)]
    crossgl = CudaToCrossGLConverter().generate(ast)

    assert len(loops) == 2
    assert body[0].sync_type == "__syncthreads"
    assert "TCNN_PRAGMA_UNROLL" not in crossgl
    assert "_Pragma" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_tiny_cuda_nn_enable_if_return_type_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVlabs/tiny-cuda-nn
    # commit: 749dd70c5afc5a9dadb85e5652ed65d55e0ba187
    # path: src/fully_fused_mlp.cu
    source = """
    template <typename T>
    std::enable_if_t<!std::is_same<__half, T>::value>
    mlp_fused_backward(cudaStream_t stream) {
        return;
    }
    """

    crossgl = cuda_to_crossgl(source)

    assert "void mlp_fused_backward(cudaStream_t stream)" in crossgl
    assert "std::enable_if_t" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_cufftdx_scoped_storage_types_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/CUDALibrarySamples
    # commit: 830c6b0e5b4bf44e6d487c8505dbe42ef243b8a9
    # path: MathDx/cuFFTDx/02_simple_fft_block/simple_fft_block.cu
    source = """
    __global__ void block_fft_kernel(FFT::value_type* data) {
        FFT::value_type thread_data[FFT::storage_size];
        data[threadIdx.x] = thread_data[0];
    }
    """

    crossgl, message = cuda_import_partial_output(cuda_to_crossgl, source)

    assert "array<FFT_value_type>" in crossgl
    assert "data: array<FFT::value_type>" not in crossgl
    # A static member of a class the importer did not read has no CrossGL extent spelling.
    assert (
        "CUDA array extent 'FFT::storage_size' is not an integral constant" in message
    )


def test_cuda_samples_dependent_scoped_and_enum_types_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cuda-samples
    # commit: b7c5481c556c3fe98db060207ecaa41a4b9a9abc
    # paths:
    # - cpp/5_Domain_Specific/nbody/bodysystemcuda.cu
    # - cpp/5_Domain_Specific/SobelFilter/SobelFilter_kernels.cu
    source = """
    enum SobelDisplayMode { SOBELDISPLAY_IMAGE };

    template <typename T>
    __device__ typename vec3<T>::Type bodyBodyInteraction(
        typename vec3<T>::Type ai,
        enum SobelDisplayMode mode) {
        typename vec3<T>::Type r = ai;
        return r;
    }
    """

    crossgl = cuda_to_crossgl(source)

    assert (
        "vec3_T_Type bodyBodyInteraction(vec3_T_Type ai, SobelDisplayMode mode)"
        in crossgl
    )
    assert "var r: vec3_T_Type = ai;" in crossgl
    assert "vec3<T>::Type" not in crossgl
    assert "enum SobelDisplayMode mode" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_tiny_cuda_nn_wmma_type_positions_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVlabs/tiny-cuda-nn
    # commit: 749dd70c5afc5a9dadb85e5652ed65d55e0ba187
    # path: src/fully_fused_mlp.cu
    source = """
    template <uint32_t WIDTH>
    __device__ void threadblock_last_layer_forward(
        nvcuda::wmma::layout_t output_layout) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> act_frag;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> result_frag[2];
        if (output_layout == wmma::mem_row_major) {
            return;
        }
    }
    """

    crossgl = cuda_to_crossgl(source)

    assert "nvcuda_wmma_layout_t output_layout" in crossgl
    assert "var act_frag: wmma_fragment_wmma_matrix_a_" in crossgl
    assert "var result_frag: wmma_fragment_wmma_accumulator_" in crossgl
    assert "nvcuda::wmma::layout_t" not in crossgl
    assert "wmma::fragment" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_cuda_programming_guide_syncthreads_predicate_variants_codegen_reparse():
    # Upstream source:
    # NVIDIA CUDA Programming Guide v13.3, section 5.4.4.1
    # Thread Block Synchronization Functions.
    source = """
    __global__ void vote_block(int *out, int limit) {
        int pred = threadIdx.x < limit;
        int count = __syncthreads_count(pred);
        int all_set = __syncthreads_and(pred);
        int any_set = __syncthreads_or(pred);
        out[threadIdx.x] = count + all_set + any_set;
    }
    """

    ast = parse_cuda(source)
    body = ast.kernels[0].body
    crossgl = CudaToCrossGLConverter().generate(ast)

    assert isinstance(body[1].value, FunctionCallNode)
    assert body[1].value.name == "__syncthreads_count"
    assert body[2].value.name == "__syncthreads_and"
    assert body[3].value.name == "__syncthreads_or"
    # Each is a barrier that also reduces the predicate over the block, counted in one workgroup variable.
    assert "var<workgroup> crossgl_block_votes: u32;" in crossgl
    assert "i32(crossgl_block_count((pred != 0), gl_LocalInvocationIndex))" in crossgl
    assert (
        "i32(crossgl_block_count(!((pred != 0)), gl_LocalInvocationIndex) == 0u)"
        in crossgl
    )
    assert (
        "i32(crossgl_block_count((pred != 0), gl_LocalInvocationIndex) != 0u)"
        in crossgl
    )
    assert "__syncthreads_" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_cuda_programming_guide_one_component_vectors_codegen_reparse():
    # Upstream source:
    # NVIDIA CUDA Programming Guide v12.4, section 7.3.1 Built-in Vector Types.
    source = """
    struct Pair {
        float x;
    };

    float unpack(Pair pair, float1 packed) {
        float1 local = make_float1(2.0f);
        int1 count(3);
        return pair.x + packed.x + local.x + count.x;
    }
    """

    ast = parse_cuda(source)
    function = ast.functions[0]
    crossgl = CudaToCrossGLConverter().generate(ast)

    assert function.params[1].vtype == "float1"
    assert isinstance(function.body[0], VariableNode)
    assert function.body[0].vtype == "float1"
    assert isinstance(function.body[0].value, FunctionCallNode)
    assert function.body[0].value.name == "make_float1"
    assert "f32 unpack(Pair pair, f32 packed)" in crossgl
    assert "var local: f32 = f32(2.0f);" in crossgl
    assert "var count: i32 = i32(3);" in crossgl
    assert "pair.x" in crossgl
    assert "packed.x" not in crossgl
    assert "local.x" not in crossgl
    assert "count.x" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_cuda_samples_simple_vote_intrinsics_warp_vote_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cuda-samples
    # commit: b7c5481c556c3fe98db060207ecaa41a4b9a9abc
    # path: cpp/0_Introduction/simpleVoteIntrinsics/simpleVote_kernel.cuh
    source = """
    __global__ void VoteAnyKernel1(unsigned int *input,
                                   unsigned int *result,
                                   int size) {
        int tx = threadIdx.x;

        int mask = 0xffffffff;
        result[tx] = __any_sync(mask, input[tx]);
    }

    __global__ void VoteAllKernel2(unsigned int *input,
                                   unsigned int *result,
                                   int size) {
        int tx = threadIdx.x;

        int mask = 0xffffffff;
        result[tx] = __all_sync(mask, input[tx]);
    }
    """

    crossgl = cuda_to_crossgl(source)

    assert_crossgl_reparse(crossgl)
    assert "var tx: i32 = gl_LocalInvocationID.x;" in crossgl
    # Votes stay CUDA calls over the 32-lane warp; the mask variable holds the full-warp literal.
    assert "result[tx] = __any_sync(0xFFFFFFFFu, input[tx]);" in crossgl
    assert "result[tx] = __all_sync(0xFFFFFFFFu, input[tx]);" in crossgl
    assert "cuda warp intrinsic __any_sync(mask, input[tx])" not in crossgl
    assert "cuda warp intrinsic __all_sync(mask, input[tx])" not in crossgl
    assert "Wave" not in crossgl


def test_cuda_samples_fp16_scalar_product_high2float_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cuda-samples
    # commit: b7c5481c556c3fe98db060207ecaa41a4b9a9abc
    # path: cpp/0_Introduction/fp16ScalarProduct/fp16ScalarProduct.cu
    source = """
    __global__ void scalarProductKernel_intrinsics(half2 const *const a,
                                                   half2 const *const b,
                                                   float *const results) {
        half2 result = a[threadIdx.x];
        float f_result = __low2float(result) + __high2float(result);
        results[blockIdx.x] = f_result;
    }
    """

    crossgl = cuda_to_crossgl(source)

    assert_crossgl_reparse(crossgl)
    assert "var f_result: f32 = (f32(result.x) + f32(result.y));" in crossgl
    assert "__high2float" not in crossgl


def test_cuda_math_api_floats2half2_rn_codegen_reparse():
    # Source inspiration:
    # NVIDIA CUDA Math API, Half Precision Conversion and Data Movement.
    # cuda-samples fp16ScalarProduct covers half2 lane extraction; the CUDA
    # Math API documents the related two-float half2 constructor.
    source = """
    __global__ void pack_half2(float *a, float *b, half2 *out) {
        int idx = threadIdx.x;
        out[idx] = __floats2half2_rn(a[idx], b[idx]);
    }
    """

    ast = parse_cuda(source)
    assignment = ast.kernels[0].body[1]
    crossgl = CudaToCrossGLConverter().generate(ast)

    assert assignment.right.name == "__floats2half2_rn"
    assert "out[idx] = vec2<f16>(a[idx], b[idx]);" in crossgl
    assert "__floats2half2_rn" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_cuda_math_api_half2_float2_vector_conversions_codegen_reparse():
    # Source inspiration:
    # NVIDIA CUDA Math API v13.3, Half Precision Conversion and Data Movement.
    # URL:
    # https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html
    source = """
    __device__ float2 convert_half2_vectors(float2 input, half2 packed) {
        half2 converted = __float22half2_rn(input);
        float2 unpacked = ::__half22float2(packed);
        return make_float2(unpacked.x + input.x, unpacked.y + input.y);
    }
    """

    ast = parse_cuda(source)
    body = ast.functions[0].body
    crossgl = CudaToCrossGLConverter().generate(ast)

    assert body[0].value.name == "__float22half2_rn"
    assert body[1].value.name == "::__half22float2"
    assert "var converted: vec2<f16> = vec2<f16>(input.x, input.y);" in crossgl
    assert "var unpacked: vec2<f32> = vec2<f32>(packed.x, packed.y);" in crossgl
    assert (
        "return vec2<f32>((unpacked.x + input.x), (unpacked.y + input.y));" in crossgl
    )
    assert "__float22half2_rn" not in crossgl
    assert "__half22float2" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_cuda_tile_matmul_half2float_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cuda-samples
    # commit: b7c5481c556c3fe98db060207ecaa41a4b9a9abc
    # path: cpp/9_CUDA_Tile/Benchmark_Common/matmul_benchmark.h
    source = """
    void matmul_cpu(float* C,
                    const __half* A,
                    const __half* B,
                    int i,
                    int j,
                    int k,
                    int K,
                    int N) {
        float sum = 0.0f;
        sum += __half2float(A[i * K + k]) * __half2float(B[k * N + j]);
        C[i * N + j] = sum;
    }
    """

    ast = parse_cuda(source)
    body = ast.functions[0].body
    crossgl = CudaToCrossGLConverter().generate(ast)

    assert body[1].right.left.name == "__half2float"
    assert body[1].right.right.name == "__half2float"
    assert "sum += (f32(A[((i * K) + k)]) * f32(B[((k * N) + j)]));" in crossgl
    assert "__half2float" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_cuda_tile_matmul_float2half_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cuda-samples
    # commit: b7c5481c556c3fe98db060207ecaa41a4b9a9abc
    # path: cpp/9_CUDA_Tile/tileMatmul/tileMatmul.cu
    # Semantics source:
    # NVIDIA CUDA Math API, Half Precision Conversion and Data Movement.
    source = """
    void init_half_inputs(half* h_A, float value) {
        h_A[0] = __float2half(value - 0.5f);
        h_A[1] = ::__float2half_rn(value + 0.5f);
    }
    """

    ast = parse_cuda(source)
    body = ast.functions[0].body
    crossgl = CudaToCrossGLConverter().generate(ast)

    assert body[0].right.name == "__float2half"
    assert body[1].right.name == "::__float2half_rn"
    assert "h_A[0] = f16((value - 0.5f));" in crossgl
    assert "h_A[1] = f16((value + 0.5f));" in crossgl
    assert "__float2half" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_cuda_samples_interval_bit_reinterpret_intrinsics_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cuda-samples
    # commit: b7c5481c556c3fe98db060207ecaa41a4b9a9abc
    # path: cpp/2_Concepts_and_Techniques/interval/cuda_interval_rounded_arith.h
    # Semantics source:
    # NVIDIA CUDA Math API v13.3, section 11 Type Casting Intrinsics.
    source = """
    __device__ float neg_inf() {
        return __int_as_float(0xff800000);
    }

    __device__ float pos_inf() {
        return ::__int_as_float(0x7f800000);
    }

    __device__ void roundtrip_bits(float value,
                                   int signedBits,
                                   unsigned int unsignedBits,
                                   int *outSigned,
                                   unsigned int *outUnsigned,
                                   float *outFloat) {
        outSigned[0] = __float_as_int(value);
        outUnsigned[0] = __float_as_uint(value);
        outFloat[0] = __int_as_float(signedBits);
        outFloat[1] = __uint_as_float(unsignedBits);
    }
    """

    crossgl = cuda_to_crossgl(source)

    assert_crossgl_reparse(crossgl)
    assert "return intBitsToFloat(0xff800000);" in crossgl
    assert "return intBitsToFloat(0x7f800000);" in crossgl
    assert "outSigned[0] = floatBitsToInt(value);" in crossgl
    assert "outUnsigned[0] = floatBitsToUint(value);" in crossgl
    assert "outFloat[0] = intBitsToFloat(signedBits);" in crossgl
    assert "outFloat[1] = uintBitsToFloat(unsignedBits);" in crossgl
    assert "__int_as_float" not in crossgl
    assert "__uint_as_float" not in crossgl
    assert "__float_as_int" not in crossgl
    assert "__float_as_uint" not in crossgl


def test_cupy_double_longlong_bit_reinterpret_intrinsics_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/cupy/cupy
    # commit: 554b3835f905ceae3dd1335f42a16563510b9812
    # path: cupy/_core/include/cupy/atomics.cuh
    source = """
    __device__ double cupy_double_bits(double val,
                                       unsigned long long assumed) {
        unsigned long long bits =
            __double_as_longlong(val + __longlong_as_double(assumed));
        return __longlong_as_double(bits);
    }
    """

    ast = parse_cuda(source)
    body = ast.functions[0].body
    crossgl = CudaToCrossGLConverter().generate(ast)

    assert body[0].value.name == "__double_as_longlong"
    assert body[0].value.args[0].right.name == "__longlong_as_double"
    assert body[1].value.name == "__longlong_as_double"
    assert (
        "var bits: u64 = doubleBitsToLong((val + longBitsToDouble(assumed)));"
        in crossgl
    )
    assert "return longBitsToDouble(bits);" in crossgl
    assert "__double_as_longlong" not in crossgl
    assert "__longlong_as_double" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_current_cccl_multiword_integer_spellings_codegen_reparse():
    # Reduced from NVIDIA/cccl@01499a8daf1bc8568aa86f90467fc70bf9a58989:
    # cudax/examples/stf/1f1b.cu and
    # cudax/examples/stf/graph_algorithms/tricount.cu.
    source = """
    __device__ unsigned long long int triangle_count(long long int clock_cnt,
                                                     signed char lane) {
        unsigned long long int count = 1ull;
        long long int delta = (long long int)clock_cnt;
        return count + (unsigned long long int)delta
                     + (unsigned long long int)lane;
    }
    """

    crossgl = cuda_to_crossgl(source)

    assert "u64 triangle_count(i64 clock_cnt, i8 lane)" in crossgl
    assert "var count: u64 = 1ul;" in crossgl
    assert "var delta: i64 = i64(clock_cnt);" in crossgl
    assert "u64(delta)" in crossgl
    assert_crossgl_reparse(crossgl)


def test_cuda_samples_monte_carlo_reserved_in_parameter_codegen_reparse():
    source = """
    namespace cg = cooperative_groups;

    template <typename Real>
    __device__ Real reduce_sum(Real in, cg::thread_block cta) {
        SharedMemory<Real> sdata;
        unsigned int ltid = threadIdx.x;

        sdata[ltid] = in;
        cg::sync(cta);

        for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (ltid < s) {
                sdata[ltid] += sdata[ltid + s];
            }

            cg::sync(cta);
        }

        return sdata[0];
    }
    """

    ast = parse_cuda(source)
    reduce_sum = ast.functions[0]
    crossgl = CudaToCrossGLConverter().generate(ast)

    assert reduce_sum.params[0].name == "in"
    # The block parameter is left out: the helper reads the block from the invocation built-ins.
    assert "Real reduce_sum(Real in_)" in crossgl
    assert "sdata[ltid] = in_;" in crossgl
    assert "Real in," not in crossgl
    assert_crossgl_reparse(crossgl)


def test_cuda_samples_dxtc_thread_group_parameter_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cuda-samples
    # commit: b7c5481c556c3fe98db060207ecaa41a4b9a9abc
    # path: cpp/5_Domain_Specific/dxtc/dxtc.cu
    source = """
    namespace cg = cooperative_groups;

    __device__ void sortColors(const float *values,
                               int *ranks,
                               cg::thread_group tile) {
        cg::sync(tile);
    }
    """

    crossgl, message = cuda_import_partial_output(
        CudaToCrossGLConverter().generate, parse_cuda(source)
    )

    assert "cooperative_groups_thread_group tile" in crossgl
    assert "cg::thread_group" not in crossgl
    # The group behind a thread_group parameter is not known, so its barrier is refused rather than dropped.
    assert "CUDA cooperative_groups thread_group.sync() has no CrossGL form" in message


def test_cuda_samples_simple_atomic_intrinsics_codegen_reparse():
    source = """
    __global__ void testKernel(int *g_odata) {
        const unsigned int tid = blockDim.x * blockIdx.x + threadIdx.x;

        atomicAdd(&g_odata[0], 10);
        atomicSub(&g_odata[1], 10);
        atomicExch(&g_odata[2], tid);
        atomicMax(&g_odata[3], tid);
        atomicMin(&g_odata[4], tid);
        atomicInc((unsigned int *)&g_odata[5], 17);
        atomicDec((unsigned int *)&g_odata[6], 137);
        atomicCAS(&g_odata[7], tid - 1, tid);
        atomicAnd(&g_odata[8], 2 * tid + 7);
        atomicOr(&g_odata[9], 1 << tid);
        atomicXor(&g_odata[10], tid);
    }
    """

    ast = parse_cuda(source)
    atomic_ops = [
        stmt.operation
        for stmt in ast.kernels[0].body
        if isinstance(stmt, AtomicOperationNode)
    ]
    crossgl = CudaToCrossGLConverter().generate(ast)

    assert atomic_ops == [
        "atomicAdd",
        "atomicSub",
        "atomicExch",
        "atomicMax",
        "atomicMin",
        "atomicInc",
        "atomicDec",
        "atomicCAS",
        "atomicAnd",
        "atomicOr",
        "atomicXor",
    ]
    assert "atomicExchange(g_odata[2], tid);" in crossgl
    assert "atomicCompareExchange(g_odata[7], (tid - 1), tid);" in crossgl
    assert "atomicOr(g_odata[9], (1 << tid));" in crossgl
    assert_crossgl_reparse(crossgl)


def test_cuda_programming_guide_scoped_atomics_codegen_reparse():
    # Upstream source:
    # NVIDIA CUDA Programming Guide, atomic functions section. CUDA samples
    # simpleAtomicIntrinsics covers the unscoped atomic family; the programming
    # guide documents _block and _system scoped variants.
    source = """
    __global__ void scopedAtomicKernel(int *g_odata, unsigned int *flags) {
        int old = atomicAdd_system(&g_odata[0], 10);
        atomicMax_block(&g_odata[threadIdx.x], old);
        unsigned int exchanged = atomicCAS_system(flags, 0u, 1u);
        flags[threadIdx.x] = exchanged;
    }
    """

    ast = parse_cuda(source)
    body = ast.kernels[0].body
    crossgl = CudaToCrossGLConverter().generate(ast)

    assert isinstance(body[0].value, AtomicOperationNode)
    assert body[0].value.operation == "atomicAdd_system"
    assert isinstance(body[1], AtomicOperationNode)
    assert body[1].operation == "atomicMax_block"
    assert isinstance(body[2].value, AtomicOperationNode)
    assert body[2].value.operation == "atomicCAS_system"
    # A device-scoped atomic is atomic for the block too, so a block-scoped one imports as the CrossGL atomic. A
    # system-scoped atomic is also atomic for the host and peer devices: it keeps its CUDA name, which CUDA and HIP
    # output write back and the other generators refuse.
    assert "/*" not in crossgl
    assert "atomicAdd_system(g_odata[0], 10)" in crossgl
    assert "atomicMax(g_odata[gl_LocalInvocationID.x], old)" in crossgl
    assert "atomicCAS_system(flags[0], 0u, 1u)" in crossgl
    assert "atomicMax_block(" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_cuda_samples_scan_cooperative_group_parameter_codegen_reparse():
    source = """
    namespace cg = cooperative_groups;

    __device__ uint scan1Inclusive(uint idata,
                                   volatile uint *s_Data,
                                   uint size,
                                   cg::thread_block cta) {
        uint pos = 2 * threadIdx.x - (threadIdx.x & (size - 1));
        for (uint offset = 1; offset < size; offset <<= 1) {
            cg::sync(cta);
            s_Data[pos] = s_Data[pos] + s_Data[pos - offset];
        }
        return s_Data[pos];
    }

    __global__ void scanExclusiveShared(uint4 *d_Dst, uint4 *d_Src, uint size) {
        cg::thread_block cta = cg::this_thread_block();
        __shared__ uint s_Data[2 * 256];
        uint pos = blockIdx.x * blockDim.x + threadIdx.x;
        uint4 idata4 = d_Src[pos];
        idata4.x = scan1Inclusive(idata4.x, s_Data, size, cta);
        d_Dst[pos] = idata4;
    }
    """

    crossgl = cuda_to_crossgl(source)

    assert_crossgl_reparse(crossgl)
    assert "u32 scan1Inclusive(u32 idata, ptr<u32> s_Data, u32 size)" in crossgl
    assert "scan1Inclusive(idata4.x, s_Data, size)" in crossgl
    assert "cg::thread_block" not in crossgl
    assert "workgroupBarrier();" in crossgl
    assert "array<vec4<u32> >" in crossgl


def test_cutlass_cute_template_array_bound_in_shared_memory_codegen_reparse():
    source = """
    __global__ void gemm() {
        __shared__ TA smemA[cosize_v<ASmemLayout>];
        smemA[threadIdx.x] = smemA[threadIdx.x];
    }
    """

    ast = parse_cuda(source)
    shared = ast.kernels[0].body[0]
    crossgl, message = cuda_import_partial_output(
        CudaToCrossGLConverter().generate, ast
    )

    assert isinstance(shared, SharedMemoryNode)
    assert shared.vtype == "TA[cosize_v<ASmemLayout>]"
    assert "var<workgroup> smemA: array<TA, " in crossgl
    # A variable template's value has no CrossGL extent spelling.
    assert "CUDA array extent 'cosize_v<ASmemLayout>' is not an integral" in message


def test_cutlass_cute_dependent_template_type_alias_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cutlass
    # commit: d80a4e53b52b42550659a8696dab32705265e324
    # path: include/cute/stride.hpp
    # line: 299
    source = """
    template <class Shape>
    __device__ void compact_like() {
        using Lambda = CompactLambda<Major>;
        using Seq = typename Lambda::template seq<Shape>;
        Seq order;
    }
    """

    ast = parse_cuda(source)
    aliases = ast.functions[0].body[:2]
    order = ast.functions[0].body[2]
    crossgl = CudaToCrossGLConverter().generate(ast)

    assert all(isinstance(alias, TypeAliasNode) for alias in aliases)
    assert aliases[1].alias_type == "typename Lambda::seq<Shape>"
    assert isinstance(order, VariableNode)
    assert order.vtype == "Seq"
    assert "typedef Lambda::seq<Shape> Seq;" in crossgl
    assert "::template" not in crossgl
    assert "typename Lambda::seq" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_cutlass_named_alignas_struct_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cutlass
    # commit: 2599f2975b06a67d5ee25e4a7292afeda1475c9b
    # path: include/cutlass/half.h
    source = """
    struct alignas(2) half_t {
        unsigned short storage;
    };

    __global__ void write_half_storage(half_t *out) {
        out[threadIdx.x].storage = 0;
    }
    """

    ast = parse_cuda(source)
    half_t = ast.structs[0]
    crossgl = CudaToCrossGLConverter().generate(ast)

    assert isinstance(half_t, StructNode)
    assert half_t.name == "half_t"
    assert half_t.attributes == ["alignas(2)"]
    assert ast.global_variables == []
    assert "struct half_t {" in crossgl
    assert "u16 storage;" in crossgl
    assert "out[gl_LocalInvocationID.x].storage = 0;" in crossgl
    assert "alignas" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_cuda_samples_transpose_parenthesized_index_and_shared_tile_codegen_reparse():
    source = """
    namespace cg = cooperative_groups;
    #define TILE_DIM 32
    #define BLOCK_ROWS 16

    __global__ void transposeNoBankConflicts(float *odata,
                                             float *idata,
                                             int width,
                                             int height) {
        cg::thread_block cta = cg::this_thread_block();
        __shared__ float tile[TILE_DIM][TILE_DIM + 1];

        int xIndex = blockIdx.x * TILE_DIM + threadIdx.x;
        int yIndex = blockIdx.y * TILE_DIM + threadIdx.y;
        int index_in = xIndex + (yIndex) * width;

        xIndex = blockIdx.y * TILE_DIM + threadIdx.x;
        yIndex = blockIdx.x * TILE_DIM + threadIdx.y;
        int index_out = xIndex + (yIndex) * height;

        for (int i = 0; i < TILE_DIM; i += BLOCK_ROWS) {
            tile[threadIdx.y + i][threadIdx.x] = idata[index_in + i * width];
        }

        cg::sync(cta);

        for (int i = 0; i < TILE_DIM; i += BLOCK_ROWS) {
            odata[index_out + i * height] = tile[threadIdx.x][threadIdx.y + i];
        }
    }
    """

    ast = parse_cuda(source)
    shared = next(
        stmt for stmt in ast.kernels[0].body if isinstance(stmt, SharedMemoryNode)
    )
    crossgl = CudaToCrossGLConverter().generate(ast)

    assert shared.vtype == "float[32][(32 + 1)]"
    assert ("var<workgroup> tile: " "array<array<f32, 33>, 32>;") in crossgl
    assert "var index_in: i32 = (xIndex + (yIndex * width));" in crossgl
    assert "var index_out: i32 = (xIndex + (yIndex * height));" in crossgl
    assert "yIndex((*width))" not in crossgl
    assert "yIndex((*height))" not in crossgl
    assert "workgroupBarrier();" in crossgl
    assert_crossgl_reparse(crossgl)


def test_cufftdx_decltype_using_alias_parses_and_codegen_runs():
    source = """
    void configure_fft() {
        using FFT = decltype(Block() + Size<128>() + Type<fft_type::c2c>());
        FFT().execute();
    }
    """

    ast = parse_cuda(source)
    alias = ast.functions[0].body[0]
    crossgl = CudaToCrossGLConverter().generate(ast)

    assert isinstance(alias, TypeAliasNode)
    assert alias.name == "FFT"
    assert alias.alias_type == "decltype(Block()+Size<128>()+Type<fft_type::c2c>())"
    assert "typedef decltype(Block()+Size<128>()+Type<fft_type::c2c>()) FFT;" in crossgl


def test_empty_for_body_from_cuda_samples_does_not_emit_none_statement():
    source = """
    uint factorRadix2(uint log2L, uint L) {
        for (log2L = 0; (L & 1) == 0; L >>= 1, log2L++);
        return L;
    }
    """

    crossgl = cuda_to_crossgl(source)

    assert "None;" not in crossgl
    assert "for (log2L = 0; ((L & 1) == 0); L >>= 1, (log2L++)) {" in crossgl
    assert_crossgl_reparse(crossgl)


def test_cccl_cub_local_union_aligned_dynamic_shared_codegen_reparse():
    source = """
    template <int BLOCK_THREADS>
    __global__ void BlockReduceKernel(int* d_in, int* d_out) {
        using BlockReduceT = cub::BlockReduce<int, BLOCK_THREADS>;
        using TempStorageT = typename BlockReduceT::TempStorage;

        union ShmemLayout {
            TempStorageT reduce;
            int aggregate;
        };

        extern __shared__ __align__(alignof(ShmemLayout)) char smem[];
        auto& temp_storage = reinterpret_cast<TempStorageT&>(smem);
        int data = d_in[threadIdx.x];
        int aggregate = BlockReduceT(temp_storage).Sum(data);
        __syncthreads();
        int* smem_integers = reinterpret_cast<int*>(smem);
        if (threadIdx.x == 0) {
            smem_integers[0] = aggregate;
        }
        __syncthreads();
        d_out[threadIdx.x] = smem_integers[0];
    }
    """

    ast = parse_cuda(source)
    kernel_body = ast.kernels[0].body
    crossgl, message = cuda_import_partial_output(
        CudaToCrossGLConverter().generate, ast
    )

    # cub's TempStorage has no CUDA layout CrossGL can describe, so the union's overlapping storage is refused
    # instead of being written as a struct.
    assert (
        "CUDA union 'ShmemLayout': member 'reduce': its type TempStorageT has no modelled CUDA layout"
        in message
    )
    assert "@union_layout" not in crossgl
    union, shared = (
        node for node in kernel_body if isinstance(node, (StructNode, SharedMemoryNode))
    )
    assert union.name == "ShmemLayout"
    assert shared.vtype == "char[]"
    assert shared.name == "smem"
    assert getattr(shared, "is_dynamic_shared_memory", False)
    assert "struct ShmemLayout" in crossgl
    assert "var<workgroup> smem: array<i8>;" in crossgl
    assert "workgroupBarrier();" in crossgl
    assert_crossgl_reparse(crossgl)


def test_cccl_cub_shared_union_temp_storage_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cccl
    # commit: 6383b911c29ba6e8dc24ae3d33694fb2c54fde00
    # path: cub/examples/block/example_block_scan.cu
    source = """
    using BlockLoad = cub::BlockLoad<int, 128, 4>;
    using BlockScan = cub::BlockScan<int, 128>;

    __global__ void scan_kernel(int* d_in, int* d_out) {
        __shared__ union TempStorage {
            typename BlockLoad::TempStorage load;
            typename BlockScan::TempStorage scan;
            int aggregate;
        } temp_storage;

        int data = d_in[threadIdx.x];
        BlockLoad(temp_storage.load).Load(d_in, data);
        int aggregate;
        BlockScan(temp_storage.scan).ExclusiveSum(data, data, aggregate);
        temp_storage.aggregate = aggregate;
        d_out[threadIdx.x] = temp_storage.aggregate;
    }
    """

    ast = parse_cuda(source)
    body = ast.kernels[0].body
    crossgl, message = cuda_import_partial_output(
        CudaToCrossGLConverter().generate, ast
    )

    # cub::BlockLoad's TempStorage has no CUDA layout CrossGL can describe, so the union is refused instead of
    # being written as a struct whose members do not overlap.
    assert (
        "CUDA union 'TempStorage': member 'load': its type BlockLoad::TempStorage has no modelled CUDA layout"
        in message
    )
    assert "@union_layout" not in crossgl
    assert isinstance(body[0], StructNode)
    assert body[0].name == "TempStorage"
    assert [member.name for member in body[0].members] == ["load", "scan", "aggregate"]
    assert isinstance(body[1], SharedMemoryNode)
    assert body[1].vtype == "TempStorage"
    assert body[1].name == "temp_storage"
    assert "struct TempStorage {" in crossgl
    assert "var<workgroup> temp_storage: TempStorage;" in crossgl
    # The scan itself has a form in CrossGL: a function over the storage it is given.
    assert "BlockLoad(temp_storage.load).Load(d_in, data)" in crossgl
    assert (
        "cgl_block_exclusive_sum_total_int_128((&temp_storage.scan), data, data, aggregate)"
        in crossgl
    )
    assert_crossgl_reparse(crossgl)


def test_cccl_cub_parenthesized_std_max_call_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cccl
    # commit: 5a9ea633bfe63f113f4e99ecd505985ec2c38206
    # path: cub/examples/block/example_block_reduce_dyn_smem.cu
    source = """
    void configure(int block_reduce_temp_bytes, int n) {
        auto smem_size =
            (std::max)(1 * sizeof(int), block_reduce_temp_bytes);
        std::size_t count = (std::size_t)(n);
    }
    """

    ast = parse_cuda(source)
    body = ast.functions[0].body
    crossgl = CudaToCrossGLConverter().generate(ast)

    assert isinstance(body[0].value, FunctionCallNode)
    # The importer gives a device function of the C++ library its CrossGL name.
    assert body[0].value.name == "max"
    assert body[0].value.args[1] == "block_reduce_temp_bytes"
    assert body[1].value.target_type == "std::size_t"
    expected_call = "max((1 * sizeof(int)), block_reduce_temp_bytes);"
    assert f"var smem_size: auto = {expected_call}" in crossgl
    assert "var count: std::size_t = std::size_t(n);" in crossgl
    assert_crossgl_reparse(crossgl)


def test_cccl_readme_span_reduce_kernel_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cccl
    # commit: cea7dcd759b81d3059db8b74a3d5d4005ce4a398
    # path: README.md
    # lines: 274-289
    source = """
    template <int block_size>
    __global__ void reduce(cuda::std::span<int const> data,
                           cuda::std::span<int> result) {
      using BlockReduce = cub::BlockReduce<int, block_size>;
      __shared__ typename BlockReduce::TempStorage temp_storage;

      int const index = threadIdx.x + blockIdx.x * blockDim.x;
      int sum = 0;
      if (index < data.size()) {
        sum += data[index];
      }
      sum = BlockReduce(temp_storage).Sum(sum);
      if (threadIdx.x == 0) {
        cuda::atomic_ref<int, cuda::thread_scope_device> atomic_result(result.front());
        atomic_result.fetch_add(sum, cuda::memory_order_relaxed);
      }
    }
    """

    ast = parse_cuda(source)
    kernel = ast.kernels[0]
    crossgl = CudaToCrossGLConverter().generate(ast)

    assert [(param.vtype, param.name) for param in kernel.params] == [
        ("cuda::std::span<int const>", "data"),
        ("cuda::std::span<int>", "result"),
    ]
    assert "array<i32> data" in crossgl
    assert "array<i32> result" in crossgl
    assert "array<T, ((N + 31) / 32)> totals;" in crossgl
    assert "var<workgroup> temp_storage: cgl_block_storage_i32_block_size;" in crossgl
    assert "sum = cgl_block_reduce_sum<i32, " in crossgl
    assert "if ((index < data.size())) {" in crossgl
    assert "var atomic_result: cuda::atomic_ref<int, cuda::thread_scope_device>" in (
        crossgl
    )
    assert "cuda::std::span" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_cccl_barrier_match_any_sync_active_mask_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cccl
    # commit: cea7dcd759b81d3059db8b74a3d5d4005ce4a398
    # path: libcudacxx/include/cuda/__barrier/barrier_block_scope.h
    # lines: 170-172
    source = """
    __device__ unsigned int match_barrier_update(unsigned int update,
                                                 unsigned int barrier_key) {
        unsigned int mask = ::__activemask();
        unsigned int activeA = ::__match_any_sync(mask, update);
        unsigned int activeB = __match_any_sync(mask, barrier_key);
        return activeA & activeB;
    }
    """

    ast = parse_cuda(source)
    body = ast.functions[0].body
    crossgl = CudaToCrossGLConverter().generate(ast)

    assert body[0].value.name == "::__activemask"
    assert body[1].value.name == "::__match_any_sync"
    assert body[2].value.name == "__match_any_sync"
    # The active mask and matches stay CUDA calls: a wave's lanes are not the warp's 32 lanes on most targets.
    assert "var mask: u32 = __activemask();" in crossgl
    assert "var activeA: u32 = __match_any_sync(mask, update);" in crossgl
    assert "var activeB: u32 = __match_any_sync(mask, barrier_key);" in crossgl
    assert "Wave" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_cccl_libcudacxx_templated_lambda_codegen_reparse():
    source = """
    __global__ void compare_kernel(int* out) {
        auto __three_way = []<class _Type>(
            const _Type& __v, const _Type& __w) -> int {
            return __v < __w;
        };
        out[threadIdx.x] = __three_way(1, 2);
    }
    """

    ast = parse_cuda(source)
    templated_lambda = ast.kernels[0].body[0].value
    crossgl = CudaToCrossGLConverter().generate(ast)

    assert isinstance(templated_lambda, FunctionCallNode)
    assert templated_lambda.name == "lambda"
    assert [(arg.vtype, arg.name) for arg in templated_lambda.args[:-1]] == [
        ("const _Type &", "__v"),
        ("const _Type &", "__w"),
    ]
    assert "generic<_Type> i32 compare_kernel___three_way(_Type __v, _Type __w)" in (
        crossgl
    )
    assert "out[gl_LocalInvocationID.x] = compare_kernel___three_way(1, 2);" in crossgl
    assert_crossgl_reparse(crossgl)


def test_cccl_kernel_transform_trailing_return_type_codegen_reparse():
    source = """
    template <typename T>
    _CCCL_HOST_DEVICE auto make_aligned_base_ptr(
        const T* ptr,
        int alignment) -> aligned_base_ptr<T> {
        const auto raw_ptr = reinterpret_cast<const char*>(ptr);
        const auto base_ptr = ::cuda::align_down(raw_ptr, alignment);
        return aligned_base_ptr<T>{
            base_ptr,
            static_cast<int>(raw_ptr - base_ptr)};
    }
    """

    ast = parse_cuda(source)
    function = ast.functions[0]
    crossgl = CudaToCrossGLConverter().generate(ast)

    assert function.name == "make_aligned_base_ptr"
    assert function.return_type == "aligned_base_ptr<T>"
    assert function.params[0].vtype == "const T *"
    assert function.params[1].vtype == "int"
    assert (
        "aligned_base_ptr<T> make_aligned_base_ptr(ptr<T> ptr, i32 alignment)"
        in crossgl
    )
    assert "var raw_ptr: auto = ((i8*)ptr);" in crossgl
    assert "return aligned_base_ptr<T>(base_ptr, i32((raw_ptr - base_ptr)));" in crossgl
    assert_crossgl_reparse(crossgl)


def test_cuda_samples_compressible_memory_grid_stride_float4_codegen_reparse():
    source = """
    __global__ void saxpy(const float a,
                          const float4 *x,
                          const float4 *y,
                          float4 *z,
                          const size_t n) {
        for (size_t i = blockIdx.x * blockDim.x + threadIdx.x;
             i < n;
             i += gridDim.x * blockDim.x) {
            const float4 x4 = x[i];
            const float4 y4 = y[i];
            z[i] = make_float4(a * x4.x + y4.x,
                               a * x4.y + y4.y,
                               a * x4.z + y4.z,
                               a * x4.w + y4.w);
        }
    }

    __global__ void init(float4 *x, float4 *y, const float val, const size_t n) {
        const float4 val4 = make_float4(val, val, val, val);
        for (size_t i = blockIdx.x * blockDim.x + threadIdx.x;
             i < n;
             i += gridDim.x * blockDim.x) {
            x[i] = y[i] = val4;
        }
    }
    """

    crossgl = cuda_to_crossgl(source)

    assert "array<vec4<f32> >" in crossgl
    assert "gl_NumWorkGroups.x * gl_WorkGroupSize.x" in crossgl
    assert (
        "z[i] = vec4<f32>(((a * x4.x) + y4.x), ((a * x4.y) + y4.y), "
        "((a * x4.z) + y4.z), ((a * x4.w) + y4.w));"
    ) in crossgl
    assert "x[i] = y[i] = val4;" in crossgl
    assert_crossgl_reparse(crossgl)


def test_cuda_samples_simple_surface_write_texture_object_codegen_reparse():
    source = """
    __global__ void surfaceWriteKernel(float *gIData,
                                       int width,
                                       int height,
                                       cudaSurfaceObject_t outputSurface) {
        unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
        unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;

        surf2Dwrite(gIData[y * width + x],
                    outputSurface,
                    x * 4,
                    y,
                    cudaBoundaryModeTrap);
    }

    __global__ void transformKernel(float *gOData,
                                    int width,
                                    int height,
                                    float theta,
                                    cudaTextureObject_t tex) {
        unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
        unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;

        float u = x / (float)width;
        float v = y / (float)height;

        u -= 0.5f;
        v -= 0.5f;
        float tu = u * cosf(theta) - v * sinf(theta) + 0.5f;
        float tv = v * cosf(theta) + u * sinf(theta) + 0.5f;

        gOData[y * width + x] = tex2D<float>(tex, tu, tv);
    }
    """

    crossgl = cuda_to_crossgl(source)

    assert_crossgl_reparse(crossgl)
    assert "image2D outputSurface" in crossgl
    assert (
        "imageStore(outputSurface, vec2<i32>(x, y), " "gIData[((y * width) + x)]);"
    ) in crossgl
    assert "sampler2D tex" in crossgl
    assert "gOData[((y * width) + x)] = texture(tex, vec2<f32>(tu, tv)).x;" in crossgl
    assert "surf2Dwrite" not in crossgl
    assert "tex2D<float>" not in crossgl


def test_cuda_samples_scalar_prod_mul24_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cuda-samples
    # commit: b7c5481c556c3fe98db060207ecaa41a4b9a9abc
    # path: cpp/2_Concepts_and_Techniques/scalarProd/scalarProd_kernel.cuh
    source = """
    #define IMUL(a, b) __mul24(a, b)

    __global__ void scalarProdGPU(float *d_C, int elementN) {
        int vectorBase = IMUL(blockIdx.x, elementN);
        int vectorEnd = vectorBase + elementN;
        d_C[threadIdx.x] = vectorEnd;
    }
    """

    crossgl = cuda_to_crossgl(source)

    assert_crossgl_reparse(crossgl)
    assert (
        "var vectorBase: i32 = "
        "(((gl_WorkGroupID.x << 8) >> 8) * ((elementN << 8) >> 8));"
    ) in crossgl
    assert "__mul24" not in crossgl


def test_cuda_samples_simple_texture3d_umul24_codegen_reparse():
    source = """
    typedef unsigned int uint;

    __global__ void d_render(uint *d_output,
                             uint imageW,
                             uint imageH,
                             float w,
                             cudaTextureObject_t texObj) {
        uint x = __umul24(blockIdx.x, blockDim.x) + threadIdx.x;
        uint y = __umul24(blockIdx.y, blockDim.y) + threadIdx.y;

        float u = x / (float)imageW;
        float v = y / (float)imageH;
        float voxel = tex3D<float>(texObj, u, v, w);

        if ((x < imageW) && (y < imageH)) {
            uint i = __umul24(y, imageW) + x;
            d_output[i] = voxel * 255;
        }
    }
    """

    crossgl = cuda_to_crossgl(source)

    assert_crossgl_reparse(crossgl)
    assert "sampler3D texObj" in crossgl
    assert "texture(texObj, vec3<f32>(u, v, w))" in crossgl
    assert "(gl_WorkGroupID.x & 0x00ffffffu)" in crossgl
    assert "(gl_WorkGroupSize.x & 0x00ffffffu)" in crossgl
    assert "__umul24" not in crossgl


def test_llama_cpp_dp4a_integer_dot_product_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/ggml-org/llama.cpp
    # commit: 7c158fbb4aec1bdc9c81d6ca0e785139f4826fae
    # path: ggml/src/ggml-cuda/common.cuh
    # Reduced from ggml_cuda_dp4a, which returns __dp4a(a, b, c)
    # when the CUDA architecture supports packed int8 dot products.
    source = """
    __device__ int ggml_cuda_dp4a(int a, int b, int c) {
        return __dp4a(a, b, c);
    }
    """

    ast = parse_cuda(source)
    body = ast.functions[0].body
    crossgl = CudaToCrossGLConverter().generate(ast)

    assert body[0].value.name == "__dp4a"
    assert_crossgl_reparse(crossgl)
    assert "return dot4add_i8packed(u32(a), u32(b), c);" in crossgl
    assert "__dp4a" not in crossgl


def test_cuda_samples_box_filter_saturatef_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cuda-samples
    # commit: b7c5481c556c3fe98db060207ecaa41a4b9a9abc
    # path: cpp/2_Concepts_and_Techniques/boxFilter/boxFilter_kernel.cu
    source = """
    __device__ unsigned int rgbaFloatToInt(float4 rgba) {
        rgba.x = __saturatef(rgba.x);
        rgba.y = __saturatef(rgba.y);
        return (unsigned int)(rgba.x * 255.0f);
    }
    """

    ast = parse_cuda(source)
    body = ast.functions[0].body
    crossgl = CudaToCrossGLConverter().generate(ast)

    assert body[0].right.name == "__saturatef"
    assert body[1].right.name == "__saturatef"
    assert "rgba.x = clamp(rgba.x, 0.0f, 1.0f);" in crossgl
    assert "rgba.y = clamp(rgba.y, 0.0f, 1.0f);" in crossgl
    assert "__saturatef" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_cuda_samples_black_scholes_fdividef_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cuda-samples
    # commit: b7c5481c556c3fe98db060207ecaa41a4b9a9abc
    # path: cpp/5_Domain_Specific/BlackScholes/BlackScholes_kernel.cuh
    source = """
    __device__ float cndGPU(float d) {
        float K = __fdividef(1.0f, (1.0f + 0.2316419f * fabsf(d)));
        return K;
    }
    """

    ast = parse_cuda(source)
    body = ast.functions[0].body
    crossgl = CudaToCrossGLConverter().generate(ast)

    assert isinstance(body[0].value, FunctionCallNode)
    assert body[0].value.name == "__fdividef"
    assert "var K: f32 = (1.0f / (1.0f + (0.2316419f * abs(d))));" in crossgl
    assert "__fdividef" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_cuda_samples_device_time_functions_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cuda-samples
    # paths:
    # cpp/0_Introduction/clock/clock.cu
    # cpp/6_Performance/cudaGraphsPerfScaling/cudaGraphPerfScaling.cu
    # Semantics source:
    # NVIDIA CUDA C++ Programming Guide v13.1.1, section 5.3.6.1.
    source = """
    __global__ void timedReduction(clock_t *timer, long long ticks) {
        int tid = threadIdx.x;
        long long endTime = ::clock64() + ticks;
        while (clock64() < endTime) {
        }
        if (tid == 0) {
            timer[blockIdx.x] = clock();
        }
    }
    """

    ast = parse_cuda(source)
    body = ast.kernels[0].body
    crossgl = CudaToCrossGLConverter().generate(ast)

    assert body[1].value.left.name == "::clock64"
    assert body[2].condition.left.name == "clock64"
    assert body[3].if_body[0].right.name == "clock"
    # clock64() reads the 64-bit cycle counter, CrossGL clockARB(); clock() reads its low 32 bits as an int and
    # widens them to clock_t, a long.
    assert "timer: array<i64>" in crossgl
    assert "var endTime: i64 = (i64(clockARB()) + ticks);" in crossgl
    assert "while ((i64(clockARB()) < endTime))" in crossgl
    assert "timer[gl_WorkGroupID.x] = i64(i32(clock2x32ARB().x));" in crossgl
    assert_crossgl_reparse(crossgl)


def test_cuda_samples_tensor_core_gemm_2d_dynamic_shared_codegen_reparse():
    source = """
    __global__ void compute_gemm(const half *A) {
        extern __shared__ half shmem[][CHUNK_K * K + SKEW_HALF];
        shmem[threadIdx.y][threadIdx.x] = A[threadIdx.x];
    }
    """

    ast = parse_cuda(source)
    shared = ast.kernels[0].body[0]
    crossgl, message = cuda_import_partial_output(
        CudaToCrossGLConverter().generate, ast
    )

    assert isinstance(shared, SharedMemoryNode)
    assert shared.vtype == "half[][((CHUNK_K * K) + SKEW_HALF)]"
    assert shared.is_extern_shared_memory is True
    assert shared.is_dynamic_shared_memory is True
    assert (
        "// CUDA dynamic shared memory: shmem uses launch-time shared memory size"
        in crossgl
    )
    assert "var<workgroup> shmem: array<array<f16, " in crossgl
    # The fixture leaves out the sample's #define lines, so no target could size the row.
    assert (
        "names 'CHUNK_K', 'K', 'SKEW_HALF', which the program does not declare"
        in message
    )


def test_cuda_samples_bf16_tensor_core_pointer_declarations_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cuda-samples
    # commit: b7c5481c556c3fe98db060207ecaa41a4b9a9abc
    # path: cpp/3_CUDA_Features/bf16TensorCoreGemm/bf16TensorCoreGemm.cu
    source = """
    __global__ void compute_bf16gemm(const __nv_bfloat16 *A,
                                     __nv_bfloat16 *D) {
        extern __shared__ __nv_bfloat16 shmem[][CHUNK_K * K + SKEW_BF16];
        __nv_bfloat16 *local = D;
        const __nv_bfloat16 *tile_ptr =
            &shmem[threadIdx.y][threadIdx.x];
        __nv_bfloat16 value = A[threadIdx.x];
        local[threadIdx.x] = value;
        D[threadIdx.x] = tile_ptr[0];
    }
    """

    ast = parse_cuda(source)
    body = ast.kernels[0].body
    crossgl, message = cuda_import_partial_output(
        CudaToCrossGLConverter().generate, ast
    )

    assert ast.kernels[0].params[0].vtype == "const __nv_bfloat16 *"
    assert ast.kernels[0].params[1].vtype == "__nv_bfloat16 *"
    assert isinstance(body[0], SharedMemoryNode)
    assert body[0].vtype == "__nv_bfloat16[][((CHUNK_K * K) + SKEW_BF16)]"
    assert body[1].vtype == "__nv_bfloat16 *"
    assert body[1].name == "local"
    assert body[2].vtype == "const __nv_bfloat16 *"
    assert body[2].name == "tile_ptr"
    assert body[3].vtype == "__nv_bfloat16"
    assert "array<bfloat16>" in crossgl
    assert "var<workgroup> shmem: array<array<bfloat16, " in crossgl
    # The fixture leaves out the sample's #define lines, so no target could size the row.
    assert (
        "names 'CHUNK_K', 'K', 'SKEW_BF16', which the program does not declare"
        in message
    )
    assert "var local: ptr<bfloat16> = D;" in crossgl
    assert (
        "var tile_ptr: ptr<bfloat16> = "
        "(&shmem[gl_LocalInvocationID.y][gl_LocalInvocationID.x]);"
    ) in crossgl
    assert "var value: bfloat16 = A[gl_LocalInvocationID.x];" in crossgl
    assert "__nv_bfloat16" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_external_turbo3_fast_exp_softmax_codegen_reparse():
    source = """
    __global__ void softmax_update(float* kq,
                                   float* kq_max,
                                   float* kq_sum,
                                   int nthreads) {
        int tid = threadIdx.x;
        int j = blockIdx.x;
        const float kq_max_scale = __expf(kq_max[j] - kq[tid]);
        float reg = __expf(kq[(j * nthreads) + tid] - kq_max[j]);
        kq_sum[j] = kq_sum[j] * kq_max_scale + reg;
    }
    """

    crossgl = cuda_to_crossgl(source)

    assert_crossgl_reparse(crossgl)
    assert "var kq_max_scale: f32 = exp((kq_max[j] - kq[tid]));" in crossgl
    assert "var reg: f32 = exp((kq[((j * nthreads) + tid)] - kq_max[j]));" in crossgl
    assert "__expf" not in crossgl


def test_cuda_math_api_fast_single_precision_intrinsics_codegen_reparse():
    # Upstream source:
    # NVIDIA CUDA Math API Reference Manual v13.1, section 7
    # Single Precision Intrinsics.
    # URL:
    # https://docs.nvidia.com/cuda/archive/13.1.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html
    source = """
    __device__ float fast_intrinsics(float x, float y) {
        float trig = __sinf(x) + ::__cosf(x) + __tanf(x);
        float logs = __logf(y) + __log2f(y);
        float powered = __powf(x, y);
        float shaped = __tanhf(x) + ::__expf(y);
        return trig + logs + powered + shaped;
    }
    """

    crossgl = cuda_to_crossgl(source)

    assert_crossgl_reparse(crossgl)
    assert "var trig: f32 = ((sin(x) + cos(x)) + tan(x));" in crossgl
    assert "var logs: f32 = (log(y) + log2(y));" in crossgl
    assert "var powered: f32 = pow(x, y);" in crossgl
    assert "var shaped: f32 = (tanh(x) + exp(y));" in crossgl
    assert "__sinf" not in crossgl
    assert "__cosf" not in crossgl
    assert "__tanf" not in crossgl
    assert "__logf" not in crossgl
    assert "__log2f" not in crossgl
    assert "__powf" not in crossgl
    assert "__tanhf" not in crossgl
    assert "__expf" not in crossgl


def test_cuda_math_api_rounding_single_precision_intrinsics_codegen_reparse():
    # Upstream source:
    # NVIDIA CUDA Math API Reference Manual v13.1, section 7
    # Single Precision Intrinsics.
    # URL:
    # https://docs.nvidia.com/cuda/archive/13.1.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html
    # The round-to-nearest intrinsics are the plain operations. The directed ones (_rd, _ru, _rz) call CrossGL
    # functions that compute the directed result exactly (crosstl/backend/CUDA/directed_rounding.py).
    source = """
    __device__ float rounded_intrinsics(float x, float y, float z) {
        float ops = __fadd_rn(x, y) + __fsub_rn(x, y) + __fmul_rn(x, y);
        float ratios = __fdiv_rn(x, y) + __frcp_rn(y);
        float roots = __fsqrt_rn(x) + __frsqrt_rn(y);
        float fused = __fmaf_rn(x, y, z) + __fmaf_ieee_rn(x, y, z);
        float base10 = __exp10f(x);
        float standard_fma = fmaf(x, y, z);
        return ops + ratios + roots + fused + base10 + standard_fma;
    }
    """

    crossgl = cuda_to_crossgl(source)

    assert_crossgl_reparse(crossgl)
    assert "var ops: f32 = (((x + y) + (x - y)) + (x * y));" in crossgl
    assert "var ratios: f32 = ((x / y) + (1.0f / y));" in crossgl
    assert "var roots: f32 = (sqrt(x) + inversesqrt(y));" in crossgl
    assert "var fused: f32 = (fma(x, y, z) + fma(x, y, z));" in crossgl
    assert "var base10: f32 = pow(10.0f, x);" in crossgl
    assert "var standard_fma: f32 = fma(x, y, z);" in crossgl
    for raw_name in {
        "__fadd_rn",
        "__fsub_rn",
        "__fmul_rn",
        "__fdiv_rn",
        "__frcp_rn",
        "__fsqrt_rn",
        "__frsqrt_rn",
        "__fmaf_rn",
        "__fmaf_ieee_rn",
        "__exp10f",
        "fmaf",
    }:
        assert raw_name not in crossgl

    for directed, call in (
        ("__fsub_rz(x, y)", "fsub_rz(f32(x), f32(y))"),
        ("__fmul_ru(x, y)", "fmul_ru(f32(x), f32(y))"),
        ("__fdiv_rd(x, y)", "fdiv_rd(f32(x), f32(y))"),
        ("__fmaf_ieee_rz(x, y, z)", "fmaf_ieee_rz(f32(x), f32(y), f32(z))"),
    ):
        crossgl = cuda_to_crossgl(
            f"__device__ float f(float x, float y, float z) {{ return {directed}; }}"
        )
        assert_crossgl_reparse(crossgl)
        assert f"return {call};" in crossgl
        assert directed.split("(")[0] not in crossgl

    with pytest.raises(DirectedRoundingUnsupportedError):
        cuda_to_crossgl(
            "#include <cuda_bf16.h>\n"
            "__device__ __nv_bfloat16 f(long long x) { return __ll2bfloat16_rz(x); }"
        )


def test_cuda_math_api_float_to_integer_conversion_intrinsics_codegen_reparse():
    # Upstream source:
    # NVIDIA CUDA Math API Reference Manual v13.3, Type Casting Intrinsics.
    # URL:
    # https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__CAST.html
    source = """
    __device__ unsigned long long convert_rounding(float x, double y) {
        int nearest = __float2int_rn(x);
        int down = ::__float2int_rd(x);
        unsigned int trunc = __float2uint_rz(x);
        unsigned int up = __double2uint_ru(y);
        long long wide = __double2ll_rn(y);
        unsigned long long uwide = __float2ull_rd(x);
        return (unsigned long long)(nearest + down) + trunc + up
               + (unsigned long long)wide + uwide;
    }
    """

    ast = parse_cuda(source)
    body = ast.functions[0].body
    crossgl = CudaToCrossGLConverter().generate(ast)

    assert body[0].value.name == "__float2int_rn"
    assert body[1].value.name == "::__float2int_rd"
    assert body[2].value.name == "__float2uint_rz"
    assert body[3].value.name == "__double2uint_ru"
    assert body[4].value.name == "__double2ll_rn"
    assert body[5].value.name == "__float2ull_rd"
    assert_crossgl_reparse(crossgl)
    assert "var nearest: i32 = i32(roundEven(x));" in crossgl
    assert "var down: i32 = i32(floor(x));" in crossgl
    assert "var trunc: u32 = u32(x);" in crossgl
    assert "var up: u32 = u32(ceil(y));" in crossgl
    assert "var wide: i64 = i64(roundEven(y));" in crossgl
    assert "var uwide: u64 = u64(floor(x));" in crossgl
    for raw_name in {
        "__float2int_rn",
        "__float2int_rd",
        "__float2uint_rz",
        "__double2uint_ru",
        "__double2ll_rn",
        "__float2ull_rd",
    }:
        assert raw_name not in crossgl


def test_cuda_math_api_qualified_scalar_math_aliases_codegen_reparse():
    source = """
    __device__ float qualified_aliases(float x, float y, float z) {
        float roots = ::sqrtf(x) + ::rsqrtf(y);
        float extrema = std::fminf(x, y) + std::fmaxf(x, y);
        float magnitude = ::cuda::std::fabs(x);
        float fused = ::std::fmaf(x, y, z);
        return roots + extrema + magnitude + fused;
    }
    """

    crossgl = cuda_to_crossgl(source)

    assert_crossgl_reparse(crossgl)
    assert "var roots: f32 = (sqrt(x) + inversesqrt(y));" in crossgl
    # C99 fminf/fmaxf return the non-NaN operand, which CrossGL min/max do not promise.
    assert "var extrema: f32 = (fmin(x, y) + fmax(x, y));" in crossgl
    assert "var magnitude: f32 = abs(x);" in crossgl
    assert "var fused: f32 = fma(x, y, z);" in crossgl
    for raw_name in {
        "::sqrtf",
        "::rsqrtf",
        "std::fminf",
        "std::fmaxf",
        "::cuda::std::fabs",
        "::std::fmaf",
        "cuda::std::fabs",
        "std::fmaf",
        "sqrtf",
        "rsqrtf",
        "fminf",
        "fmaxf",
        "fmaf",
    }:
        assert raw_name not in crossgl


def test_cuda_math_api_namespace_alias_scalar_math_codegen_reparse():
    source = """
    namespace cstd = cuda::std;

    __device__ float namespace_alias_math(float x, float y, float z) {
        float extrema = cstd::fminf(x, y) + cstd::fmaxf(x, y);
        float fused = cstd::fmaf(x, y, z);
        return extrema + fused;
    }
    """

    crossgl = cuda_to_crossgl(source)

    assert_crossgl_reparse(crossgl)
    # C99 fminf/fmaxf return the non-NaN operand, which CrossGL min/max do not promise.
    assert "var extrema: f32 = (fmin(x, y) + fmax(x, y));" in crossgl
    assert "var fused: f32 = fma(x, y, z);" in crossgl
    for raw_name in {
        "cstd::",
        "cuda::std::fminf",
        "cuda::std::fmaxf",
        "cuda::std::fmaf",
        "fminf",
        "fmaxf",
        "fmaf",
    }:
        assert raw_name not in crossgl


def test_external_raja_global_qualified_cuda_shuffle_codegen_reparse():
    source = """
    __device__ int shfl_sync(int var, int srcLane) {
        return ::__shfl_sync(0xffffffffu, var, srcLane);
    }
    """

    crossgl = cuda_to_crossgl(source)

    assert_crossgl_reparse(crossgl)
    assert "i32 shfl_sync(i32 var_, i32 srcLane)" in crossgl
    assert "return __shfl_sync(0xffffffffu, var_, srcLane);" in crossgl
    assert "::__shfl_sync" not in crossgl


def test_cuda_samples_cdp_advanced_quicksort_popc_codegen_reparse():
    source = """
    __global__ void qsort_warp(unsigned *outdata,
                               unsigned int gt_mask,
                               unsigned int lt_mask,
                               unsigned int lane_mask_lt) {
        unsigned int gt_count = __popc(gt_mask);
        unsigned int lt_count = __popc(lt_mask);
        unsigned int my_mask = gt_mask | lt_mask;
        unsigned int my_offset = __popc(my_mask & lane_mask_lt);
        outdata[threadIdx.x] = gt_count + lt_count + my_offset;
    }
    """

    ast = parse_cuda(source)
    body = ast.kernels[0].body
    crossgl = CudaToCrossGLConverter().generate(ast)

    assert isinstance(body[0].value, FunctionCallNode)
    assert body[0].value.name == "__popc"
    assert "var gt_count: u32 = bitCount(gt_mask);" in crossgl
    assert "var lt_count: u32 = bitCount(lt_mask);" in crossgl
    assert "var my_offset: u32 = bitCount((my_mask & lane_mask_lt));" in crossgl
    assert "__popc" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_cuda_samples_cdp_quadtree_tile_collectives_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cuda-samples
    # commit: b7c5481c556c3fe98db060207ecaa41a4b9a9abc
    # path: cpp/3_CUDA_Features/cdpQuadtree/cdpQuadtree.cu
    source = """
    namespace cg = cooperative_groups;

    __global__ void qtree_warp(unsigned int *out,
                               bool pred,
                               unsigned int lane_mask_lt,
                               int limit) {
        cg::thread_block cta = cg::this_thread_block();
        cg::thread_block_tile<32> tile32 = cg::tiled_partition<32>(cta);

        for (int range_it = threadIdx.x;
             tile32.any(range_it < limit);
             range_it += warpSize) {
            unsigned int vote = tile32.ballot(pred);
            unsigned int dest = __popc(vote & lane_mask_lt);
            out[threadIdx.x] = tile32.shfl(dest, 0);
        }
    }
    """

    ast = parse_cuda(source)
    loop = ast.kernels[0].body[2]
    crossgl = CudaToCrossGLConverter().generate(ast)

    assert isinstance(loop, ForNode)
    assert isinstance(loop.condition, FunctionCallNode)
    assert isinstance(loop.condition.name, MemberAccessNode)
    assert loop.condition.name.member == "any"
    assert loop.body[0].value.name.member == "ballot"
    assert loop.body[2].right.name.member == "shfl"
    # A 32-thread tile of the block is a warp, so its collectives are the full-mask warp intrinsics.
    assert (
        "for (var range_it: i32 = gl_LocalInvocationID.x; "
        "__any_sync(0xFFFFFFFFu, (range_it < limit)); range_it += 32)" in crossgl
    )
    assert "var vote: u32 = __ballot_sync(0xFFFFFFFFu, pred);" in crossgl
    assert "var dest: u32 = bitCount((vote & lane_mask_lt));" in crossgl
    assert "out[gl_LocalInvocationID.x] = __shfl_sync(0xFFFFFFFFu, dest, 0);" in crossgl
    assert "Wave" not in crossgl
    assert "tile32.any" not in crossgl
    assert "tile32.ballot" not in crossgl
    assert "tile32.shfl" not in crossgl
    assert "thread_block_tile.any not directly supported" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_cuda_samples_sobol_qrng_ffs_codegen_reparse():
    source = """
    __global__ void sobol(unsigned int *v,
                          unsigned int *out,
                          unsigned int stride) {
        for (unsigned int k = 0; k < __ffs(stride) - 1; k++) {
            out[k] = v[k];
        }

        unsigned int v_log2stridem1 = v[__ffs(stride) - 2];
        out[threadIdx.x] = v_log2stridem1;
    }
    """

    crossgl = cuda_to_crossgl(source)

    assert_crossgl_reparse(crossgl)
    assert "(k < ((findLSB(stride) + 1) - 1))" in crossgl
    assert "v[((findLSB(stride) + 1) - 2)]" in crossgl
    assert "__ffs" not in crossgl


def test_cuda_samples_merge_sort_clz_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cuda-samples
    # commit: b7c5481c556c3fe98db060207ecaa41a4b9a9abc
    # path: cpp/0_Introduction/mergeSort/mergeSort.cu
    source = """
    template <uint W>
    __device__ uint factorRadix2(uint x) {
        return 1U << (W - __clz(x - 1));
    }
    """

    crossgl = cuda_to_crossgl(source)

    assert_crossgl_reparse(crossgl)
    assert "return (1U << (W - (31 - findMSB(u32((x - 1))))));" in crossgl
    assert "__clz" not in crossgl


def test_cuda_math_api_long_long_integer_intrinsics_codegen_reparse():
    # Upstream source:
    # NVIDIA CUDA Math API v13.3, section 13 Integer Intrinsics.
    source = """
    __device__ int long_long_intrinsics(unsigned long long x) {
        int leading = __clzll(x);
        int first = __ffsll(x);
        return leading + first;
    }
    """

    ast = parse_cuda(source)
    body = ast.functions[0].body
    crossgl = CudaToCrossGLConverter().generate(ast)

    assert body[0].value.name == "__clzll"
    assert body[1].value.name == "__ffsll"
    assert_crossgl_reparse(crossgl)
    assert (
        "var leading: i32 = ((u32(u64(x) >> 32u) != 0u) ? (31 - findMSB(u32(u64(x) >> 32u))) : "
        "(63 - findMSB(u32(u64(x)))));"
    ) in crossgl
    assert "var first: i32 = (findLSB(x) + 1);" in crossgl
    assert "__clzll" not in crossgl
    assert "__ffsll" not in crossgl


def test_cuda_cccl_integer_average_intrinsics_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cccl
    # commit: bfea3082381a656d9a36fc3dc39f2057f4c31615
    # path: c/parallel.v2/src/hostjit/include/hostjit/cuda_minimal/
    #       __clang_cuda_device_functions.h
    source = """
    __device__ int signed_average(int x, int y) {
        int floor_avg = ::__hadd(x, y);
        int rounded_avg = __rhadd(x, y);
        return floor_avg + rounded_avg;
    }

    __device__ unsigned int unsigned_average(unsigned int x, unsigned int y) {
        unsigned int floor_avg = __uhadd(x, y);
        unsigned int rounded_avg = __urhadd(x, y);
        return floor_avg + rounded_avg;
    }
    """

    ast = parse_cuda(source)
    signed_body = ast.functions[0].body
    unsigned_body = ast.functions[1].body
    crossgl = CudaToCrossGLConverter().generate(ast)

    assert signed_body[0].value.name == "::__hadd"
    assert signed_body[1].value.name == "__rhadd"
    assert unsigned_body[0].value.name == "__uhadd"
    assert unsigned_body[1].value.name == "__urhadd"
    assert "var floor_avg: i32 = ((x & y) + ((x ^ y) >> 1));" in crossgl
    assert "var rounded_avg: i32 = ((x | y) - ((x ^ y) >> 1));" in crossgl
    assert "var floor_avg: u32 = ((x & y) + ((x ^ y) >> 1));" in crossgl
    assert "var rounded_avg: u32 = ((x | y) - ((x ^ y) >> 1));" in crossgl
    assert "__hadd" not in crossgl
    assert "__rhadd" not in crossgl
    assert "__uhadd" not in crossgl
    assert "__urhadd" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_cuda_math_api_funnelshift_integer_intrinsics_codegen_reparse():
    # Upstream source:
    # NVIDIA CUDA Math API v13.2, section 13 Integer Intrinsics.
    # URL:
    # https://docs.nvidia.com/cuda/archive/13.2.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__INT.html
    source = """
    __device__ unsigned int funnel_intrinsics(unsigned int lo,
                                              unsigned int hi,
                                              unsigned int shift) {
        unsigned int left = __funnelshift_l(lo, hi, shift);
        unsigned int left_clamped = __funnelshift_lc(lo, hi, shift);
        unsigned int right = __funnelshift_r(lo, hi, shift);
        unsigned int right_clamped = ::__funnelshift_rc(lo, hi, shift);
        return left + left_clamped + right + right_clamped;
    }
    """

    ast = parse_cuda(source)
    body = ast.functions[0].body
    crossgl = CudaToCrossGLConverter().generate(ast)

    assert body[0].value.name == "__funnelshift_l"
    assert body[1].value.name == "__funnelshift_lc"
    assert body[2].value.name == "__funnelshift_r"
    assert body[3].value.name == "::__funnelshift_rc"
    assert_crossgl_reparse(crossgl)
    left = "((u32(hi) << (u32(shift) & 31u)) | ((u32(lo) >> 1u) >> (31u - (u32(shift) & 31u))))"
    right = "((u32(lo) >> (u32(shift) & 31u)) | ((u32(hi) << 1u) << (31u - (u32(shift) & 31u))))"
    assert f"var left: u32 = {left};" in crossgl
    assert (
        f"var left_clamped: u32 = ((u32(shift) >= 32u) ? u32(lo) : {left});" in crossgl
    )
    assert f"var right: u32 = {right};" in crossgl
    assert (
        f"var right_clamped: u32 = ((u32(shift) >= 32u) ? u32(hi) : {right});"
        in crossgl
    )
    assert "__funnelshift" not in crossgl


def test_nvidia_hpcg_cuda_kernels_brev_hash_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/nvidia-hpcg
    # commit: 7dd63cd06c0620dddd5702ad7b4fca376c19813e
    # path: src/CudaKernels.cu
    source = """
    __global__ void color_kernel(unsigned int *out,
                                 int *color,
                                 int next_color) {
        unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (color[i] != -1) {
            return;
        }

        unsigned int i_rand = __brev(i) /* hash function*/;
        unsigned int j = i + 1;
        unsigned int j_rand = __brev(j) /* hash function*/;

        if (i_rand <= j_rand) {
            out[threadIdx.x] = j_rand;
        }
    }
    """

    crossgl = cuda_to_crossgl(source)
    regenerated_cuda = crossgl_to_cuda(crossgl)

    assert_crossgl_reparse(crossgl)
    assert "var i_rand: u32 = bitfieldReverse(i);" in crossgl
    assert "var j_rand: u32 = bitfieldReverse(j);" in crossgl
    assert "__brev" not in crossgl
    assert "unsigned int i_rand = __brev(i);" in regenerated_cuda
    assert "unsigned int j_rand = __brev(j);" in regenerated_cuda
    assert "reverseBits(" not in regenerated_cuda


def test_nvidia_hpcg_cuda_kernels_ldcs_cached_load_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/nvidia-hpcg
    # commit: 7dd63cd06c0620dddd5702ad7b4fca376c19813e
    # path: src/CudaKernels.cu
    source = """
    __global__ void lower_symmetric_cached_loads(int *ell_columns,
                                                 double *ell_values,
                                                 int *out) {
        int i = threadIdx.x;
        int col = __ldcs(&ell_columns[i]);
        double val = __ldcs(&ell_values[i]);
        out[i] = col + (int)val;
    }
    """

    ast = parse_cuda(source)
    body = ast.kernels[0].body
    crossgl = CudaToCrossGLConverter().generate(ast)

    assert body[1].value.name == "__ldcs"
    assert body[2].value.name == "__ldcs"
    assert_crossgl_reparse(crossgl)
    assert "var col: i32 = ell_columns[i];" in crossgl
    assert "var val: f64 = ell_values[i];" in crossgl
    assert "__ldcs" not in crossgl


def test_external_cccl_bit_reverse_brevll_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cccl
    # commit: 5a9ea633bfe63f113f4e99ecd505985ec2c38206
    # path: libcudacxx/include/cuda/__bit/bit_reverse.h
    source = """
    __device__ unsigned long long bit_reverse_device(unsigned long long value) {
        return ::__brevll(value);
    }
    """

    crossgl = cuda_to_crossgl(source)
    regenerated_cuda = crossgl_to_cuda(crossgl)

    assert_crossgl_reparse(crossgl)
    assert "return bitfieldReverse(value);" in crossgl
    assert "__brevll" not in crossgl
    assert "return __brevll(value);" in regenerated_cuda
    assert "reverseBits(" not in regenerated_cuda


def test_external_cccl_bit_reverse_macro_block_is_skipped():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cccl
    # commit: 5a9ea633bfe63f113f4e99ecd505985ec2c38206
    # path: libcudacxx/include/cuda/__bit/bit_reverse.h
    source = """
    template <typename _Tp>
    [[nodiscard]] _CCCL_API constexpr _Tp bit_reverse(_Tp __value) noexcept
    {
      static_assert(::cuda::std::__cccl_is_cv_unsigned_integer_v<_Tp>,
                    "bit_reverse() requires unsigned integer types");
      _CCCL_IF_NOT_CONSTEVAL_DEFAULT
      {
        NV_IF_TARGET(
            NV_IS_DEVICE,
            (return ::cuda::__bit_reverse_device(__value);))
      }
      return ::cuda::__bit_reverse_generic(__value);
    }
    """

    ast = parse_cuda(source)
    body = ast.functions[0].body

    assert ast.functions[0].name == "bit_reverse"
    assert isinstance(body[0], FunctionCallNode)
    assert body[0].name == "static_assert"
    assert len(body) == 2
    assert isinstance(body[1], ReturnNode)
    assert body[1].value.name == "::cuda::__bit_reverse_generic"


def test_cuda_math_api_sad_intrinsics_codegen_reparse():
    # Upstream source:
    # NVIDIA CUDA Math API 12.6.1, Integer Intrinsics.
    source = """
    __global__ void sad_kernel(unsigned int *out,
                               int x,
                               int y,
                               unsigned int ux,
                               unsigned int uy,
                               unsigned int bias) {
        out[0] = __sad(x, y, bias);
        out[1] = __usad(ux, uy, bias);
    }
    """

    crossgl = cuda_to_crossgl(source)

    assert_crossgl_reparse(crossgl)
    assert "out[0] = (abs(x - y) + bias);" in crossgl
    assert "out[1] = (((ux > uy) ? (ux - uy) : (uy - ux)) + bias);" in crossgl
    assert "__sad" not in crossgl
    assert "__usad" not in crossgl


def test_rapids_cudf_hash_byte_perm_endian_swap_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/rapidsai/cudf
    # commit: d387ee637326739a00bb4825eebb2ad0c66bdd01
    # path: cpp/include/cudf/hashing/detail/hash_functions.cuh
    source = """
    __device__ inline uint32_t swap_endian(uint32_t x)
    {
        return __byte_perm(x, 0, 0x0123);
    }
    """

    ast = parse_cuda(source)
    body = ast.functions[0].body
    crossgl = CudaToCrossGLConverter().generate(ast)

    assert body[0].value.name == "__byte_perm"
    assert_crossgl_reparse(crossgl)
    assert (
        "return (((u32(x) >> 24u) & 0xffu) | (((u32(x) >> 16u) & 0xffu) << 8u) | "
        "(((u32(x) >> 8u) & 0xffu) << 16u) | ((u32(x) & 0xffu) << 24u));"
    ) in crossgl
    assert "__byte_perm" not in crossgl


def test_cuda_samples_reduction_reduce_add_sync_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cuda-samples
    # commit: b7c5481c556c3fe98db060207ecaa41a4b9a9abc
    # path: cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu
    source = """
    __device__ int warpReduceSumFullMask(int mySum) {
        return __reduce_add_sync(0xffffffffu, mySum);
    }

    __device__ int warpReduceSumMasked(unsigned int mask, int mySum) {
        mySum = __reduce_add_sync(mask, mySum);
        return mySum;
    }
    """

    crossgl = cuda_to_crossgl(source)

    assert_crossgl_reparse(crossgl)
    # Reductions stay CUDA calls for each target to emulate per 32-lane warp or refuse; never a constant.
    assert "return __reduce_add_sync(0xffffffffu, mySum);" in crossgl
    assert "mySum = __reduce_add_sync(mask, mySum);" in crossgl
    assert "not directly supported" not in crossgl
    assert "Wave" not in crossgl


def test_cuda_samples_reduction_multiblock_cg_tile_reduce_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cuda-samples
    # commit: b7c5481c556c3fe98db060207ecaa41a4b9a9abc
    # path: cpp/2_Concepts_and_Techniques/reductionMultiBlockCG/reductionMultiBlockCG.cu
    source = """
    namespace cg = cooperative_groups;

    __device__ void reduceBlock(double *sdata, const cg::thread_block &cta) {
        const unsigned int tid = cta.thread_rank();
        cg::thread_block_tile<32> tile32 = cg::tiled_partition<32>(cta);
        sdata[tid] = cg::reduce(tile32, sdata[tid], cg::plus<double>());
    }
    """

    ast = parse_cuda(source)
    body = ast.functions[0].body
    crossgl, message = cuda_import_partial_output(
        CudaToCrossGLConverter().generate, ast
    )

    assert isinstance(body[2].right, FunctionCallNode)
    assert body[2].right.name == "cg::reduce"
    # A 32-thread tile is a warp, which a wave of another size does not compute; a double sum, whose association
    # order cg::reduce leaves open, is refused rather than given a wave's sum.
    assert "cooperative_groups thread_block_tile.reduce" in message
    assert "Wave" not in crossgl


def test_cg_tile_reduce_of_32_bit_integers_is_the_warp_reduction():
    source = """
    namespace cg = cooperative_groups;

    __device__ void reduceTile(int *idata, unsigned int *udata, const cg::thread_block &cta) {
        const unsigned int tid = cta.thread_rank();
        cg::thread_block_tile<32> tile32 = cg::tiled_partition<32>(cta);
        idata[tid] = cg::reduce(tile32, idata[tid], cg::plus<int>());
        idata[tid] = cg::reduce(tile32, idata[tid], cg::greater<int>());
        udata[tid] = cg::reduce(tile32, udata[tid], cg::bit_xor<unsigned int>());
    }
    """

    crossgl = CudaToCrossGLConverter().generate(parse_cuda(source))

    assert_crossgl_reparse(crossgl)
    assert "idata[tid] = __reduce_add_sync(0xFFFFFFFFu, i32(idata[tid]));" in crossgl
    assert "idata[tid] = __reduce_max_sync(0xFFFFFFFFu, i32(idata[tid]));" in crossgl
    assert "udata[tid] = __reduce_xor_sync(0xFFFFFFFFu, u32(udata[tid]));" in crossgl
    assert "cg::reduce" not in crossgl and "Wave" not in crossgl


def test_cuda_samples_simple_cuda_graphs_tiled_partition_sync_codegen_reparse():
    source = """
    namespace cg = cooperative_groups;
    #define THREADS_PER_BLOCK 256

    __global__ void reduce(float *inputVec,
                           double *outputVec,
                           size_t inputSize,
                           size_t outputSize) {
        __shared__ double tmp[THREADS_PER_BLOCK];

        cg::thread_block cta = cg::this_thread_block();
        size_t globaltid = blockIdx.x * blockDim.x + threadIdx.x;

        double temp_sum = 0.0;
        for (int i = globaltid; i < inputSize; i += gridDim.x * blockDim.x) {
            temp_sum += (double)inputVec[i];
        }
        tmp[cta.thread_rank()] = temp_sum;

        cg::sync(cta);

        cg::thread_block_tile<32> tile32 = cg::tiled_partition<32>(cta);

        double beta = temp_sum;
        double temp;

        for (int i = tile32.size() / 2; i > 0; i >>= 1) {
            if (tile32.thread_rank() < i) {
                temp = tmp[cta.thread_rank() + i];
                beta += temp;
                tmp[cta.thread_rank()] = beta;
            }
            cg::sync(tile32);
        }
        cg::sync(cta);

        if (cta.thread_rank() == 0 && blockIdx.x < outputSize) {
            beta = 0.0;
            for (int i = 0; i < cta.size(); i += tile32.size()) {
                beta += tmp[i];
            }
            outputVec[blockIdx.x] = beta;
        }
    }
    """

    crossgl = cuda_to_crossgl(source)

    assert_crossgl_reparse(crossgl)
    assert (
        "// cooperative_groups thread_block_tile<32> tile32 maps to a tiled "
        "partition of the current workgroup"
    ) in crossgl
    # cg::sync(cta) is __syncthreads(), fenced over all memory; cg::sync(tile32) is the warp's __syncwarp().
    assert crossgl.count("workgroupBarrier();") == 2
    assert crossgl.count("groupMemoryBarrier();") == 4
    assert crossgl.count("__syncwarp();") == 1
    assert "var globaltid: u64 = gl_GlobalInvocationID.x;" in crossgl
    assert "for (var i: i32 = (32 / 2); (i > 0); i >>= 1)" in crossgl
    assert "tmp[gl_LocalInvocationIndex] = beta;" in crossgl
    assert (
        "cooperative_groups thread_block_tile.sync not directly supported"
        not in crossgl
    )


def test_public_cuda_kernel_if_init_statement_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/InternLM/lmdeploy
    # commit: 51334f09560a3432c434ad39c5ea67cc379ad995
    # path: src/turbomind/kernels/quantization.cu
    source = """
    __global__ void guarded_store(int* out,
                                  int num,
                                  int dim,
                                  int rows,
                                  int row) {
        int di = threadIdx.x;
        int ti = blockIdx.x;
        for (int s = 0; s < 2; ++s) {
            if (auto r = ti + s * rows + row; r < num && di < dim) {
                out[r] = di;
            }
        }
    }
    """

    ast = parse_cuda(source)
    loop_body = ast.kernels[0].body[2].body[0].statements
    crossgl = CudaToCrossGLConverter().generate(ast)

    assert isinstance(loop_body[0], VariableNode)
    assert loop_body[0].name == "r"
    assert loop_body[0].vtype == "auto"
    assert isinstance(loop_body[1], IfNode)
    assert "var r: auto = ((ti + (s * rows)) + row);" in crossgl
    assert "if (((r < num) && (di < dim))) {" in crossgl
    assert "out[r] = di;" in crossgl
    assert_crossgl_reparse(crossgl)


def test_cuda_programming_guide_nanosleep_mutex_codegen_reparse():
    # Upstream source:
    # NVIDIA CUDA C++ Programming Guide v12.5.1, section 7.23.3.
    # URL:
    # https://docs.nvidia.com/cuda/archive/12.5.1/cuda-c-programming-guide/index.html#nanosleep-function
    source = """
    __device__ void mutex_lock(unsigned int *mutex) {
        unsigned int ns = 8;
        while (atomicCAS(mutex, 0, 1) == 1) {
            __nanosleep(ns);
            if (ns < 256) {
                ns *= 2;
            }
        }
    }
    """

    ast = parse_cuda(source)
    loop = ast.functions[0].body[1]
    crossgl = CudaToCrossGLConverter().generate(ast)

    assert loop.body[0].name == "__nanosleep"
    # The sleep lasts between 0 and 2 * ns, so sleeping 0 is one of its executions; ns is still evaluated.
    assert "(ns);" in crossgl
    assert "__nanosleep" not in crossgl
    assert "/*" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_cuda_samples_dxtc_bitfield_struct_members_parse_and_codegen():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cuda-samples
    # commit: b7c5481c556c3fe98db060207ecaa41a4b9a9abc
    # path: cpp/5_Domain_Specific/dxtc/dxtc.cu
    source = """
    union Color16
    {
        struct
        {
            unsigned short b : 5;
            unsigned short g : 6;
            unsigned short r : 5;
        };
        unsigned short u;
    };

    struct BlockDXT1
    {
        Color16 col0;
        Color16 col1;
        union
        {
            unsigned char row[4];
            unsigned int  indices;
        };
    };
    """

    ast = parse_cuda(source)
    fields, color16, rows, block = ast.structs
    assert [(member.vtype, member.name) for member in fields.members] == [
        ("unsigned short", "b"),
        ("unsigned short", "g"),
        ("unsigned short", "r"),
    ]
    assert [(member.vtype, member.name) for member in block.members] == [
        ("Color16", "col0"),
        ("Color16", "col1"),
        (rows.name, "cgl_union1"),
    ]
    crossgl = CudaToCrossGLConverter().generate(ast)

    # Color16's b, g and r share one 16-bit word with u, and BlockDXT1's row shares its bytes with indices.
    assert "@union_layout(2, 2, little_endian, cuda) struct Color16 {" in crossgl
    assert f"@union_member_layout(0, 2, 2) {fields.name} cgl_struct0;" in crossgl
    assert "u16 cgl_bits0;" in crossgl
    assert "@union_member_layout(0, 2, 2) u16 u;" in crossgl
    assert f"@union_layout(4, 4, little_endian, cuda) struct {rows.name} {{" in crossgl
    assert "@union_member_layout(0, 4, 1) array<u8, 4> row;" in crossgl
    assert "@union_member_layout(0, 4, 4) u32 indices;" in crossgl
    assert_crossgl_reparse(crossgl)


def test_cuda_samples_stereo_disparity_usad4_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cuda-samples
    # commit: b7c5481c556c3fe98db060207ecaa41a4b9a9abc
    # path: cpp/5_Domain_Specific/stereoDisparity/stereoDisparity_kernel.cuh
    source = """
    __device__ unsigned int __usad4(unsigned int A,
                                    unsigned int B,
                                    unsigned int C = 0) {
        unsigned int result;

        asm("vabsdiff4.u32.u32.u32.add"
            " %0, %1, %2, %3;"
            : "=r"(result)
            : "r"(A), "r"(B), "r"(C));

        return result;
    }

    __global__ void stereoDisparityKernel(unsigned int *g_odata,
                                          unsigned int imLeft,
                                          unsigned int imRight,
                                          unsigned int seed) {
        unsigned int cost = __usad4(imLeft, imRight);
        unsigned int biasedCost = __usad4(imLeft, imRight, seed);
        g_odata[threadIdx.x] = cost + biasedCost;
    }
    """

    ast = parse_cuda(source)
    body = ast.kernels[0].body
    crossgl, message = cuda_import_partial_output(
        CudaToCrossGLConverter().generate, ast
    )

    assert ast.functions[0].name == "__usad4"
    assert body[0].value.name == "__usad4"
    assert body[1].value.name == "__usad4"
    # The calls are the __usad4 intrinsic, expanded bytewise; the definition's inline PTX is refused.
    assert (
        'CUDA inline PTX asm("vabsdiff4.u32.u32.u32.add %0, %1, %2, %3;"): CrossGL has no '
        "inline assembly" in message
    )
    assert "((imLeft & 0xffu) > (imRight & 0xffu))" in crossgl
    assert "(((imLeft >> 24) & 0xffu) > ((imRight >> 24) & 0xffu))" in crossgl
    assert "+ seed);" in crossgl
    assert "__usad4(imLeft, imRight)" not in crossgl
    assert "__usad4(imLeft, imRight, seed)" not in crossgl


def test_cuda_samples_dxtc_rintf_color_quantization_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cuda-samples
    # commit: b7c5481c556c3fe98db060207ecaa41a4b9a9abc
    # path: cpp/5_Domain_Specific/dxtc/dxtc.cu
    source = """
    __device__ unsigned int packRgb565(float4 v) {
        v.x = rintf(__saturatef(v.x) * 31.0f);
        v.y = rintf(__saturatef(v.y) * 63.0f);
        v.z = rintf(__saturatef(v.z) * 31.0f);
        return ((unsigned int)v.x << 11) |
               ((unsigned int)v.y << 5) |
               (unsigned int)v.z;
    }
    """

    ast = parse_cuda(source)
    body = ast.functions[0].body
    crossgl = CudaToCrossGLConverter().generate(ast)

    assert body[0].right.name == "rintf"
    assert_crossgl_reparse(crossgl)
    assert "v.x = roundEven((clamp(v.x, 0.0f, 1.0f) * 31.0f));" in crossgl
    assert "v.y = roundEven((clamp(v.y, 0.0f, 1.0f) * 63.0f));" in crossgl
    assert "v.z = roundEven((clamp(v.z, 0.0f, 1.0f) * 31.0f));" in crossgl
    assert "rintf" not in crossgl


def test_cuda_samples_tile_spmv_trailing_unsigned_parameter_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cuda-samples
    # commit: b7c5481c556c3fe98db060207ecaa41a4b9a9abc
    # path: cpp/9_CUDA_Tile/tileSpMV/tileSpMV.cu
    source = """
    struct SellMatrix {};

    static SellMatrix generateRandom(int num_rows, int num_cols,
                                     int avg_nnz_per_row, unsigned seed) {
      return SellMatrix();
    }
    """

    ast = parse_cuda(source)
    params = ast.functions[0].params
    crossgl = cuda_to_crossgl(source)

    assert [(param.vtype, param.name) for param in params] == [
        ("int", "num_rows"),
        ("int", "num_cols"),
        ("int", "avg_nnz_per_row"),
        ("unsigned int", "seed"),
    ]
    assert "u32 seed" in crossgl
    assert "unsigned seed _unused_param" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_cuda_samples_vector_of_const_char_pointer_type_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cuda-samples
    # commit: b7c5481c556c3fe98db060207ecaa41a4b9a9abc
    # paths:
    # - cpp/5_Domain_Specific/vulkanImageCUDA/vulkanImageCUDA.cu
    # - cpp/6_Performance/cudaGraphsPerfScaling/cudaGraphPerfScaling.cu
    source = """
    const std::vector<const char *> validationLayers = {"VK_LAYER_KHRONOS_validation"};
    std::vector<const char *> metricName;
    """

    crossgl = cuda_to_crossgl(source)

    assert "var validationLayers: std_vector_ptr_i8" in crossgl
    assert "var metricName: std_vector_ptr_i8;" in crossgl
    assert "ptr<std::vector<const char>>" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_llama_cpp_cuda_array_reference_parameter_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/ggml-org/llama.cpp
    # commit: 1e1aca09dab40318c9e0c2c0c47ce239876adc53
    # path: ggml/src/ggml-cuda/topk-moe.cu
    source = """
    template <int experts_per_thread, bool use_limit>
    __device__ void softmax_warp_inplace(float (&vals)[experts_per_thread],
                                         const int limit,
                                         const int lane) {
        const bool active = !use_limit || (lane < limit);
        vals[0] = active ? vals[0] : 0.0f;
    }
    """

    ast = parse_cuda(source)
    params = ast.functions[0].params
    crossgl = cuda_to_crossgl(source)

    assert [(param.vtype, param.name) for param in params] == [
        ("float & [experts_per_thread]", "vals"),
        ("const int", "limit"),
        ("const int", "lane"),
    ]
    assert "array<f32, experts_per_thread> vals" in crossgl
    assert "float (&vals)" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_cccl_jit_traits_requires_expression_condition_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cccl
    # commit: 4be2ca2ac374f25338da2586bd39acc171e524cd
    # path: c/parallel/src/jit_templates/traits.h
    source = """
    template <typename Tag, typename Traits, typename... Args>
    __device__ void get_specialization(Args... args) {
      if constexpr (requires { Traits::template special<Tag>(args...); }) {
        return;
      }
    }
    """

    ast = parse_cuda(source)
    body = ast.functions[0].body
    crossgl = cuda_to_crossgl(source)

    assert ast.functions[0].name == "get_specialization"
    assert isinstance(body[0], IfNode)
    assert body[0].is_constexpr is True
    assert body[0].condition == "true"
    assert "if (true)" in crossgl
    assert "Traits::template special" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_current_cccl_cub_trailing_requires_after_return_type_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cccl
    # commit: 3632bcc762ab095c0f3221d7f019fb14c0c1e18b
    # path: cub/cub/device/dispatch/kernels/kernel_transform.cuh
    source = """
    template <class PolicySelector>
    __launch_bounds__(128)
    __global__ auto transform_kernel(int* out) noexcept -> void
      requires transform_policy_selector<PolicySelector>
    {
      out[threadIdx.x] = 1;
    }
    """

    ast = parse_cuda(source)
    crossgl = cuda_to_crossgl(source)

    assert ast.kernels[0].name == "transform_kernel"
    assert ast.kernels[0].return_type == "void"
    assert "fn transform_kernel" in crossgl
    assert "requires transform_policy_selector" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_current_cccl_thrust_variable_template_ternary_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cccl
    # commit: 3632bcc762ab095c0f3221d7f019fb14c0c1e18b
    # path: thrust/thrust/detail/type_traits.h
    source = """
    template <typename T>
    inline constexpr bool is_proxy_reference_v = false;

    __device__ int proxy_score() {
      return is_proxy_reference_v<int> ? 1 : 0;
    }
    """

    ast = parse_cuda(source)
    crossgl = cuda_to_crossgl(source)

    assert ast.global_variables[0].name == "is_proxy_reference_v"
    assert ast.functions[0].body[0].value.condition == "is_proxy_reference_v<int>"
    # CrossGL has no variable templates; the specialization is refused rather than read as an empty body.
    with pytest.raises(CrossGLFunctionBodyParseError):
        assert_crossgl_reparse(crossgl)


def test_current_cccl_forceinline_function_annotation_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cccl
    # commit: 3632bcc762ab095c0f3221d7f019fb14c0c1e18b
    # path: libcudacxx/include/cuda/__bit/bit_reverse.h
    source = """
    _CCCL_FORCEINLINE __host__ __device__ unsigned int bit_reverse(
        unsigned int value) {
      return value;
    }
    """

    ast = parse_cuda(source)
    crossgl = cuda_to_crossgl(source)

    assert ast.functions[0].name == "bit_reverse"
    assert ast.functions[0].return_type == "unsigned int"
    assert ast.functions[0].qualifiers == [
        "_CCCL_FORCEINLINE",
        "__host__",
        "__device__",
    ]
    assert "u32 bit_reverse(u32 value)" in crossgl
    assert "_CCCL_FORCEINLINE" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_current_cccl_unique_ptr_deleted_template_alias_annotations_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cccl
    # commit: 087c594872d4d08b62ea51f3b87c1e36bfdb8f8c
    # path: libcudacxx/include/cuda/std/__memory/unique_ptr.h
    source = """
    template <class _Tp, class... _Args>
    _CCCL_API inline typename __unique_if<_Tp>::__unique_array_known_bound
    make_unique(_Args&&...) = delete;

    template <class _Tp, class _Dp>
    struct hash<unique_ptr<_Tp, _Dp>>
    {
      using argument_type = CCCL_DEPRECATED unique_ptr<_Tp, _Dp>;
      using result_type = CCCL_DEPRECATED size_t;

      _CCCL_API inline size_t operator()(const unique_ptr<_Tp, _Dp>& __ptr) const
      {
        using pointer = typename unique_ptr<_Tp, _Dp>::pointer;
        return hash<pointer>()(__ptr.get());
      }
    };
    """

    ast = parse_cuda(source)
    crossgl = cuda_to_crossgl(source)

    assert ast.functions[0].name == "make_unique"
    assert ast.functions[0].body is None
    assert ast.structs[0].name == "hash<unique_ptr<_Tp, _Dp>>"
    assert "make_unique" not in crossgl
    assert "CCCL_DEPRECATED" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_current_cccl_no_unique_address_member_attribute_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cccl
    # commit: 087c594872d4d08b62ea51f3b87c1e36bfdb8f8c
    # path: libcudacxx/include/cuda/std/__algorithm/in_fun_result.h
    source = """
    template <class _InIter1, class _Func1>
    struct in_fun_result
    {
      _CCCL_NO_UNIQUE_ADDRESS _InIter1 in;
      _CCCL_NO_UNIQUE_ADDRESS _Func1 fun;

      _CCCL_TEMPLATE(class _InIter2, class _Func2)
      _CCCL_REQUIRES(convertible_to<const _InIter1&, _InIter2> _CCCL_AND convertible_to<const _Func1&, _Func2>)
      _CCCL_API constexpr operator in_fun_result<_InIter2, _Func2>() const&
      {
        return {in, fun};
      }
    };
    """

    ast = parse_cuda(source)
    crossgl = cuda_to_crossgl(source)

    assert [(member.vtype, member.name) for member in ast.structs[0].members] == [
        ("_InIter1", "in"),
        ("_Func1", "fun"),
    ]
    assert "_InIter1 in_;" in crossgl
    assert "_CCCL_NO_UNIQUE_ADDRESS" not in crossgl
    assert "operator" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_current_cccl_void_constexpr_method_qualifier_order_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cccl
    # commit: 087c594872d4d08b62ea51f3b87c1e36bfdb8f8c
    # path: cub/cub/detail/warpspeed/sync_handler.cuh
    source = """
    struct SyncHandler
    {
      _CCCL_HOST_DEVICE_API void constexpr registerPhase(
          int resourceHandle,
          int numOwningThreads,
          uint64_t* ptrBar)
      {
        int curPhase = mNumPhases[resourceHandle];
        mNumOwningThreads[resourceHandle][curPhase] = numOwningThreads;
        mPtrBar[resourceHandle][curPhase] = ptrBar;
      }
    };
    """

    ast = parse_cuda(source)
    crossgl = cuda_to_crossgl(source)

    assert ast.structs[0].name == "SyncHandler"
    assert ast.structs[0].members == []
    assert "registerPhase" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_current_cccl_global_cuda_std_array_parameter_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cccl
    # commit: 087c594872d4d08b62ea51f3b87c1e36bfdb8f8c
    # path: cub/cub/detail/warpspeed/squad/squad.cuh
    source = """
    template <int numSquads, class F>
    _CCCL_DEVICE_API void squadDispatch(
        SpecialRegisters sr,
        ::cuda::std::array<SquadDesc, numSquads> squads,
        F f,
        int warpIdxStart) {
      squadDispatch<numSquads>(sr, squads.__elems_, f, warpIdxStart);
    }
    """

    ast = parse_cuda(source)
    crossgl = cuda_to_crossgl(source)

    assert ast.functions[0].params[1].vtype == (
        "::cuda::std::array<SquadDesc, numSquads>"
    )
    assert "array<SquadDesc, numSquads> squads" in crossgl
    assert "::cuda::std" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_current_hip_tests_member_function_pointer_typedef_and_ull_reparse():
    # Upstream source:
    # repo: https://github.com/ROCm/hip-tests
    # commit: a618b48f0a29cfbd8c990fa72ab772483f61d381
    # path: catch/perftests/compute/hipPerfMandelbrot.cc
    source = """
    struct coordRec {
      double x;
      double y;
      double width;
    };

    class hipPerfMandelBrot {
     public:
      typedef void (hipPerfMandelBrot::*funPtr)(uint* out, uint width);
    };

    coordRec coords[] = {{0.0, 0.0, 4.0}};
    unsigned long long expectedIters[] = {203277748ull, 2147483648ull};
    """

    ast = parse_cuda(source)
    crossgl = cuda_to_crossgl(source)

    assert ast.structs[1].name == "hipPerfMandelBrot"
    assert ast.structs[1].members == []
    assert "funPtr" not in crossgl
    assert "203277748ull" not in crossgl
    assert "var expectedIters: array<u64, 2> = {203277748ul, 2147483648ul};" in crossgl
    assert_crossgl_reparse(crossgl)


def test_current_hip_tests_typedef_class_and_reserved_enum_value_reparse():
    # Upstream sources:
    # repo: https://github.com/ROCm/hip-tests
    # commit: a618b48f0a29cfbd8c990fa72ab772483f61d381
    # paths:
    #   catch/unit/graph/hipGraphAddChildGraphNode.cc
    #   catch/unit/graph/hipGraphAddKernelNode.cc
    source = """
    enum fnType { normal, object };

    typedef class nestedGraph {
      const int N = 1024;
      hipGraph_t graph[4];
    } nestedGraph;
    """

    ast = parse_cuda(source)
    crossgl = cuda_to_crossgl(source)

    assert isinstance(ast.structs[0], EnumNode)
    assert ast.structs[0].members == [("normal", None), ("object", None)]
    assert ast.structs[1].name == "nestedGraph"
    assert [(member.vtype, member.name) for member in ast.structs[1].members] == [
        ("const int", "N"),
        ("hipGraph_t[4]", "graph"),
    ]
    assert "object_," in crossgl
    assert "object," not in crossgl
    assert "struct nestedGraph" in crossgl
    assert_crossgl_reparse(crossgl)


def test_current_cccl_scalar_brace_initializer_scoped_call_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cccl
    # commit: 01499a8daf1bc8568aa86f90467fc70bf9a58989
    # path: libcudacxx/include/cuda/std/__utility/typeid.h
    source = """
    template <class _Tp>
    struct __pretty_name_begin {
      struct __pretty_name_end;
    };

    struct __type_info {
      int __name_;
    };

    template <class _Tp>
    int __pretty_nameof() {
      return ::cuda::std::__pretty_nameof_helper<
          typename __pretty_name_begin<_Tp>::__pretty_name_end>();
    }

    template <class _Tp>
    constexpr __type_info __typeid_v = {::cuda::std::__pretty_nameof<_Tp>()};
    """

    ast = parse_cuda(source)
    crossgl = cuda_to_crossgl(source)

    assert ast.global_variables[0].name == "__typeid_v"
    assert "var __typeid_v: __type_info = cuda_std___pretty_nameof__Tp();" in crossgl
    assert "cuda_std___pretty_nameof_helper_typename___pretty_name_begin" in crossgl
    assert "{::cuda::std" not in crossgl
    assert "::cuda::std" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_current_cutlass_decltype_scoped_value_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cutlass
    # commit: 1fc71b3ed1cab3541f7482c68ee19d0e40ef69d3
    # path: include/cute/util/type_traits.hpp
    source = """
    template <class Index>
    __device__ int cutlass_value(Index idx) {
      int value = decltype(idx)::value;
      return value;
    }
    """

    ast = parse_cuda(source)
    crossgl = cuda_to_crossgl(source)
    initializer = ast.functions[0].body[0].value

    assert initializer == "decltype(idx)::value"
    assert "var value: i32 = decltype_idx_value;" in crossgl
    assert "decltype(idx)::value" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_current_cutlass_postfix_volatile_alias_specializations_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cutlass
    # commit: 1fc71b3ed1cab3541f7482c68ee19d0e40ef69d3
    # path: include/cute/util/type_traits.hpp
    sources = [
        """
        template <class Src, class Dst>
        struct copy_cv<Src volatile, Dst> {
          using type = Dst volatile;
        };
        """,
        """
        template <class Src, class Dst>
        struct copy_cv<Src const volatile, Dst> {
          using type = Dst const volatile;
        };
        """,
    ]

    for source in sources:
        ast = parse_cuda(source)
        crossgl = cuda_to_crossgl(source)

        assert ast.structs[0].name.startswith("copy_cv<Src")
        assert "volatile" in ast.structs[0].name
        assert "struct copy_cv_Src_Dst" in crossgl
        assert_crossgl_reparse(crossgl)


def test_cuda_scoped_enum_value_is_not_sanitized_codegen_reparse():
    source = """
    enum class Mode { kA = 0 };

    __device__ int selected_mode() {
      int value = Mode::kA;
      return value;
    }
    """

    ast = parse_cuda(source)
    crossgl = cuda_to_crossgl(source)

    assert ast.structs[0].name == "Mode"
    assert ast.functions[0].body[0].value == "Mode::kA"
    assert "var value: i32 = Mode::kA;" in crossgl
    assert "Mode_kA" not in crossgl
    assert_crossgl_reparse(crossgl)


def test_current_cccl_pair_visibility_and_alias_macros_codegen_reparse():
    # Upstream source:
    # repo: https://github.com/NVIDIA/cccl
    # commit: 17869e1d46314036843a9ff9a0cb726de560e94e
    # path: libcudacxx/include/cuda/std/__utility/pair.h
    source = """
    template <class _T1, class _T2>
    struct _CCCL_TYPE_VISIBILITY_DEFAULT pair {
      _CCCL_API inline _CCCL_CONSTEXPR_CXX20 void swap(pair& __p) noexcept {
        using ::cuda::std::swap;
        swap(first, __p.first);
      }
      _T1 first;
    };

    template <class _Tp, class _Up>
    struct _CCCL_TYPE_VISIBILITY_DEFAULT tuple_element<0, pair<_Tp, _Up>> {
      using type _CCCL_NODEBUG_ALIAS = _Tp;
    };
    """

    ast = parse_cuda(source)
    crossgl = cuda_to_crossgl(source)

    assert ast.structs[0].name == "pair"
    assert ast.structs[1].name == "tuple_element<0, pair<_Tp, _Up>>"
    assert "struct pair" in crossgl
    assert "struct tuple_element_type_0_pair__Tp__Up" in crossgl
    assert "_CCCL_TYPE_VISIBILITY_DEFAULT" not in crossgl
    assert "_CCCL_NODEBUG_ALIAS" not in crossgl
    assert_crossgl_reparse(crossgl)
