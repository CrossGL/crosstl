import re
import shutil
import subprocess
import sys

import pytest

from crosstl import translate
from crosstl.backend.CUDA.buffer_layout_import import KernelBufferLayoutError
from crosstl.backend.DirectX.DirectxLexer import HLSLLexer
from crosstl.backend.DirectX.DirectxParser import HLSLParser
from crosstl.backend.HIP.HipCrossGLCodeGen import (
    HipRecordSemanticError,
    HipSurfaceByteOffsetError,
    HipToCrossGLConverter,
)
from crosstl.backend.HIP.HipLexer import HipLexer
from crosstl.backend.HIP.HipParser import HipParser
from crosstl.backend.import_refusals import HipImportRefused
from crosstl.translator.lexer import Lexer as CrossGLLexer
from crosstl.translator.parser import CrossGLFunctionBodyParseError
from crosstl.translator.parser import Parser as CrossGLParser
from tests.lowering_refusal_helpers import hip_import_partial_output, refused_hip_import

# windows-latest ships an MSVC STL that refuses any Clang older than its own minimum (error STL1000) before
# parsing a single declaration. _ALLOW_COMPILER_AND_STL_VERSION_MISMATCH is the STL's documented override; the
# syntax check of the generated HIP source still runs in full.
HOST_STL_FLAGS = (
    ["-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH"] if sys.platform == "win32" else []
)

ROCM_BIT_EXTRACT_HIP = """
#include <hip/hip_runtime.h>

__global__ void bit_extract_kernel(
    unsigned int* d_output,
    const unsigned int* d_input,
    unsigned int size) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        d_output[idx] = __bitextract_u32(d_input[idx], 8, 8);
    }
}

int main() {
    return 0;
}
"""


def _missing_metal_toolchain(result):
    return "missing Metal Toolchain" in (result.stderr or result.stdout)


def compile_metal_if_available(source: str, tmp_path):
    xcrun = shutil.which("xcrun")
    if xcrun is None:
        pytest.skip("xcrun is not available")

    lookup = subprocess.run(
        [xcrun, "-sdk", "macosx", "-f", "metal"],
        capture_output=True,
        check=False,
        text=True,
    )
    if lookup.returncode != 0:
        pytest.skip("macOS Metal compiler is not available")

    source_path = tmp_path / "shader.metal"
    output_path = tmp_path / "shader.air"
    source_path.write_text(source, encoding="utf-8")
    result = subprocess.run(
        [
            xcrun,
            "-sdk",
            "macosx",
            "metal",
            "-c",
            str(source_path),
            "-o",
            str(output_path),
        ],
        capture_output=True,
        check=False,
        text=True,
    )
    if result.returncode != 0 and _missing_metal_toolchain(result):
        pytest.skip("macOS Metal toolchain is not installed")
    assert result.returncode == 0, result.stderr


def hip_record_probe_source(records, helpers, body):
    return (
        f"{records}\n{helpers}\n"
        "__global__ void probe(const int* input, int* output) {\n"
        f"  {body}\n"
        "}\n"
    )


class TestHipCodeGen:
    def test_hip_flat_builtin_alias_conversion(self):
        code = """
        __global__ void kernel(float* out) {
            out[hipThreadIdx_x] = hipBlockDim_y + warpSize;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert (
            "out[gl_LocalInvocationID.x] = (gl_WorkGroupSize.y + int(gl_SubgroupSize));"
            in result
        )
        assert "hipThreadIdx_x" not in result
        assert "hipBlockDim_y" not in result
        assert "warpSize" not in result

    def test_public_hip_examples_buffer_kernel_parameter_reparse(self):
        code = """
        __global__ void group_prefixSum(float* buffer) {
            buffer[threadIdx.x] = 1.0f;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "buffer_: array<f32>" in result
        assert "buffer_[gl_LocalInvocationID.x] = 1.0f;" in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_hip_kernel_is_preserved_as_metal_compute_entry(self, tmp_path):
        source_path = tmp_path / "scale.hip"
        source_path.write_text("""
            __global__ void scale(const float* input, float* output) {
                unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
                output[i] = input[i] * 2.0f;
            }
            """)

        result = translate(str(source_path), backend="metal", format_output=False)

        assert "kernel void scale(" in result
        assert "const device float* input [[buffer(0)]]" in result
        assert "device float* output [[buffer(1)]]" in result
        # The grid index imports as gl_GlobalInvocationID, which needs no block size.
        assert "uint3 thread_position_in_grid [[thread_position_in_grid]]" in result
        assert "uint i = thread_position_in_grid.x;" in result
        assert "threads_per_threadgroup" not in result
        assert "output[i] = input[i] * 2.0;" in result
        assert "int main(" not in result
        assert "[[compute]]" not in result
        assert "[[group]]" not in result
        assert "threadIdx" not in result
        assert "blockIdx" not in result
        assert "blockDim" not in result

    def test_hip_pointer_kernel_lowers_to_directx_resources(self, tmp_path):
        source_path = tmp_path / "add_kernel.hip"
        source_path.write_text("""
            __global__ void add(float* a, const float* b) {
                int global_idx = threadIdx.x + blockIdx.x * blockDim.x;
                a[global_idx] += b[global_idx];
            }
            """)

        result = translate(str(source_path), backend="directx", format_output=False)

        assert "RWStructuredBuffer<float> a : register(u0);" in result
        assert "StructuredBuffer<float> b : register(t1);" in result
        assert "void CSMain(uint3 dispatchThreadID : SV_DispatchThreadID)" in result
        assert "int global_idx = dispatchThreadID.x;" in result
        assert "a[global_idx] += b[global_idx];" in result
        assert "float a[] : group" not in result
        assert "float b[] : group" not in result
        assert "gl_LocalInvocationID" not in result
        assert "gl_WorkGroupID" not in result
        assert "gl_WorkGroupSize" not in result

    def test_hip_kernel_is_preserved_as_spirv_compute_entry(self, tmp_path):
        source_path = tmp_path / "scale.hip"
        source_path.write_text("""
            __global__ void scale(const float* input, float* output) {
                unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
                output[i] = input[i] * 2.0f;
            }
            """)

        result = translate(str(source_path), backend="vulkan", format_output=False)

        assert re.search(r'OpEntryPoint GLCompute %\d+ "scale"', result)
        assert re.search(r"OpExecutionMode %\d+ LocalSize 1 1 1", result)
        assert "OpDecorate" in result and "BufferBlock" in result
        assert "OpDecorate" in result and "DescriptorSet 0" in result
        assert "OpDecorate" in result and "Binding 0" in result
        assert "OpDecorate" in result and "Binding 1" in result
        assert "OpMemberDecorate" in result and "NonWritable" in result
        assert "BuiltIn GlobalInvocationId" in result
        assert "BuiltIn WorkgroupId" not in result
        assert "BuiltIn WorkgroupSize" not in result
        assert "OpAccessChain" in result
        assert "OpFMul" in result
        assert "OpStore" in result
        assert "threadIdx" not in result
        assert "blockIdx" not in result
        assert "blockDim" not in result

    def test_public_rocm_bit_extract_suppresses_host_main_and_binds_scalar_reparse(
        self,
    ):
        # Reduced from ROCm/rocm-examples@cf369da68f209c315074204bd0eb61d1a5c015d1,
        # HIP-Basic/bit_extract/main.hip.
        lexer = HipLexer(ROCM_BIT_EXTRACT_HIP)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "// Kernel: bit_extract_kernel" in result
        assert "@group(0) @binding(2) var<uniform> size: u32" in result
        assert "i32 main(" not in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_public_rocm_bit_extract_scalar_parameter_lowers_for_metal(self, tmp_path):
        source_path = tmp_path / "main.hip"
        source_path.write_text(ROCM_BIT_EXTRACT_HIP, encoding="utf-8")

        result = translate(str(source_path), backend="metal", format_output=False)

        assert "kernel void bit_extract_kernel(" in result
        assert "constant uint& size [[buffer(2)]]" in result
        assert "uint size" not in result
        assert "int main(" not in result
        compile_metal_if_available(result, tmp_path)

    def test_public_rocm_bit_extract_scalar_parameter_lowers_for_spirv(self, tmp_path):
        source_path = tmp_path / "main.hip"
        source_path.write_text(ROCM_BIT_EXTRACT_HIP, encoding="utf-8")

        result = translate(str(source_path), backend="vulkan", format_output=False)

        assert re.findall(r'OpEntryPoint\s+(\w+)\s+%\d+\s+"([^"]+)"', result) == [
            ("GLCompute", "bit_extract_kernel")
        ]
        assert "CrossGL_glcompute_input_size" not in result
        assert re.search(r'OpName %\d+ "bit_extract_kernel_sizeUniformBlock"', result)
        assert re.search(r"OpDecorate %\d+ Binding 2", result)
        assert re.search(r"OpExecutionMode %\d+ LocalSize 1 1 1", result)

    def test_public_rocm_module_api_unnamed_function_parameter_codegen_reparse(self):
        # Reduced from ROCm/rocm-examples@cf369da68f209c315074204bd0eb61d1a5c015d1,
        # HIP-Basic/module_api/main.hip.
        code = """
        int main(int, char** argv) {
            return argv[0][0];
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "i32 main(i32 _param0, ptr<ptr<i8>> argv)" in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_unnamed_kernel_parameter_codegen_reparse(self):
        code = """
        __global__ void fill(float*, unsigned int n) {
            if (threadIdx.x < n) {
                return;
            }
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert (
            "@group(0) @binding(0) var<storage, read_write> _param0: array<f32>"
            in result
        )
        assert "@group(0) @binding(1) var<uniform> n: u32" in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_public_hip_examples_qualified_method_conversion_reparse(self):
        code = """
        class RecursiveGaussian {
        public:
            int readInputImage(std::string inputImageName);
        };

        int RecursiveGaussian::readInputImage(std::string inputImageName) {
            return 0;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert (
            "i32 RecursiveGaussian_readInputImage(std::string inputImageName)" in result
        )
        assert "i32 RecursiveGaussian::readInputImage" not in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_public_rocm_graph_helpers_operator_overload_conversion_reparse(self):
        # Reduced from ROCm/rocm-examples@adaf64a066eecb4ad90036dfd1838fc95bed9914,
        # HIP-Doc/Tutorials/graph_api/src/cudaHelpers.hpp.
        code = """
        __host__ __device__ __forceinline__ auto operator+(
            float3 firstSummand, float3 secondSummand) -> float3 {
            return float3 {
                firstSummand.x + secondSummand.x,
                firstSummand.y + secondSummand.y,
                firstSummand.z + secondSummand.z
            };
        }

        __host__ __device__ __forceinline__ auto operator/=(
            float3 lhs, float rhs) -> float3 {
            return float3 {
                lhs.x / rhs,
                lhs.y / rhs,
                lhs.z / rhs
            };
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "vec3<f32> operator_plus(" in result
        assert "vec3<f32> operator_div_assign(" in result
        assert "operator+(" not in result
        assert "operator/=(" not in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_public_hip_examples_variadic_helper_type_conversion_reparse(self):
        code = """
        template <typename T, typename... Args>
        T* make_unique(Args&&... args) {
            return new T(std::forward<Args>(args)...);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "ptr<T> make_unique(Args args)" in result
        assert "Args ... args" not in result
        # CrossGL has no new-expressions or pack expansions; the body is refused rather than read as empty.
        with pytest.raises(CrossGLFunctionBodyParseError):
            CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_basic_kernel_conversion(self):
        code = """
        #include <hip/hip_runtime.h>
        #define HIP_SCALE 2
        __constant__ int kLimit = 64;
        __managed__ float managedValue;
        __launch_bounds__(256, 2) __global__ void simple_kernel() {
            __shared__ float shared_data[256];
            int idx = HIP_SCALE;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "// HIP to CrossGL conversion" in result
        assert "// HIP runtime functionality built-in" in result
        assert "// define HIP_SCALE 2" not in result
        assert "HIP_SCALE" not in result
        assert "@group(0) @binding(0) var<uniform> kLimit: i32 = 64;" in result
        assert "// HIP managed memory: managedValue" in result
        # Managed memory is device memory shared by the grid: a storage buffer, not a private variable.
        assert (
            "@group(0) @binding(1) var<storage, read_write> managedValue: f32;"
            in result
        )
        assert "// Kernel: simple_kernel" in result
        assert "// HIP launch bounds: (256, 2)" in result
        assert "var<workgroup> shared_data: array<f32, 256>;" in result
        assert "PreprocessorNode" not in result
        assert "__constant__" not in result
        assert "__managed__" not in result
        assert "__shared__" not in result

    def test_constant_memory_globals_use_distinct_crossgl_bindings(self):
        code = """
        #include <hip/hip_runtime.h>
        __constant__ float scale[4];
        __constant__ float bias[4];
        extern "C" __global__ void k(float* values) {
            unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
            values[i] = values[i] * scale[i % 4] + bias[i % 4];
        }
        """
        ast = HipParser(HipLexer(code).tokenize()).parse()
        result = HipToCrossGLConverter().generate(ast)

        assert "@group(0) @binding(0) var<uniform> scale: array<f32, 4>;" in result
        assert "@group(0) @binding(1) var<uniform> bias: array<f32, 4>;" in result
        assert "@group(0) @binding(2) var<storage, read_write> values: array<f32>" in (
            result
        )
        assert result.count("@group(0) @binding(0)") == 1
        assert "__constant__" not in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_constant_memory_declared_after_kernel_counts_before_parameters(self):
        code = """
        #include <hip/hip_runtime.h>
        __constant__ float scale[4];
        extern "C" __global__ void first(float* values) {
            unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
            values[i] = values[i] * scale[i % 4];
        }
        __constant__ float bias[4];
        extern "C" __global__ void second(float* values) {
            unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
            values[i] = values[i] + bias[i % 4] + scale[0];
        }
        """
        ast = HipParser(HipLexer(code).tokenize()).parse()
        result = HipToCrossGLConverter().generate(ast)

        assert "@group(0) @binding(0) var<uniform> scale: array<f32, 4>;" in result
        assert "@group(0) @binding(1) var<uniform> bias: array<f32, 4>;" in result
        assert (
            result.count(
                "@group(0) @binding(2) var<storage, read_write> values: array<f32>"
            )
            == 2
        )
        assert result.count("@group(0) @binding(1)") == 1
        assert "__constant__" not in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_hip_static_constant_local_without_initializer_is_zero_initialized(self):
        code = """
        extern "C" __global__ void first(float* out) {
            static __constant__ float local_table[4];
            unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
            out[i] = local_table[i % 4];
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "let local_table: array<f32, 4> = {0.0, 0.0, 0.0, 0.0};" in result
        assert "var<uniform> local_table" not in result
        assert result.count("@group(0) @binding(0)") == 1
        assert "__constant__" not in result

    def test_hip_block_scope_extern_constant_is_not_zero_initialized(self):
        # The extern declaration names the namespace-scope table, which the host
        # writes with hipMemcpyToSymbol, so its values are not zeros.
        code = """
        __constant__ float table[4];

        __global__ void first(float* out) {
            extern __constant__ float table[4];
            unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
            out[i] = table[i % 4];
        }
        """
        ast = HipParser(HipLexer(code).tokenize()).parse()
        result = HipToCrossGLConverter().generate(ast)

        assert "let table" not in result
        assert "{0.0, 0.0, 0.0, 0.0}" not in result

    def test_official_amd_aligned_struct_attribute_conversion(self):
        code = """
        struct __align__(16) MyStruct {
            float4 data;
        };
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "struct MyStruct {" in result
        assert "vec4<f32> data;" in result
        assert "__align__" not in result
        assert "StructNode" not in result

    def test_public_rocm_examples_device_global_variables_conversion(self):
        code = """
        __device__ __constant__ constexpr float c0 = 299792458.0f;
        """
        ast = HipParser(HipLexer(code).tokenize()).parse()
        result = HipToCrossGLConverter().generate(ast)

        assert "@group(0) @binding(0) var<uniform> c0: f32 = 299792458.0f;" in result

        # An initialized __device__ variable is device memory the module load fills, which no buffer the host
        # binds carries: it imports as one initialized object in the CrossGL device address space.
        code = """
        __device__ auto load_callback_dev = load_callback;
        """
        ast = HipParser(HipLexer(code).tokenize()).parse()
        result = HipToCrossGLConverter().generate(ast)
        assert "var<device> load_callback_dev: auto = load_callback;" in result
        assert "@binding" not in result

    def test_public_gpu_template_scope_disambiguator_call_conversion(self):
        code = """
        template <typename OPERATOR>
        __global__ void call_operator() {
            OPERATOR::template apply<float>(threadIdx.x);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "OPERATOR::apply<float>(gl_LocalInvocationID.x);" in result
        assert "::template" not in result

    def test_public_rocm_hipfft_complex_pointer_declarators_conversion(self):
        code = """
        void host() {
            hipfftDoubleComplex *d_data, *d_filter;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "var d_data: ptr<hipfftDoubleComplex>;" in result
        assert "var d_filter: ptr<hipfftDoubleComplex>;" in result

    def test_public_rocm_bit_extract_fixed_width_pointer_declaration_conversion(self):
        code = """
        __global__ void bit_extract_kernel(
            uint32_t* d_output,
            const uint32_t* d_input,
            size_t size) {
            uint32_t *d_local, *d_shadow;
            d_output[0] = ((d_input[0] & 0xf00) >> 8);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert (
            "@group(0) @binding(0) var<storage, read_write> d_output: array<u32>"
            in result
        )
        assert "@group(0) @binding(1) var<storage, read> d_input: array<u32>" in result
        assert "var d_local: ptr<u32>;" in result
        assert "var d_shadow: ptr<u32>;" in result
        assert "d_output[0] = ((d_input[0] & 0xf00) >> 8);" in result

    def test_public_rocm_bit_extract_intrinsic_conversion(self):
        code = """
        __global__ void bit_extract_kernel(
            uint32_t* d_output,
            const uint32_t* d_input) {
            d_output[threadIdx.x] = __bitextract_u32(
                d_input[threadIdx.x], 8, 4);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert (
            "d_output[gl_LocalInvocationID.x] = "
            "((d_input[gl_LocalInvocationID.x] >> 8) & 0xfu);"
        ) in result
        assert "__bitextract_u32" not in result

    def test_public_rocm_floyd_warshall_multiline_sizeof_type_operand_conversion(self):
        code = """
        void host(unsigned int* verificationPathMatrix, int numNodes) {
            verificationPathMatrix = (unsigned int *) malloc(
                numNodes * numNodes * sizeof(
                    int));
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert (
            "verificationPathMatrix = " "((u32*)(malloc(((numNodes * numNodes) * 4))));"
        ) in result

    def test_public_rocm_bandwidth_enum_class_conversion(self):
        code = """
        enum class MemoryMode : unsigned int
        {
            PAGED,
            PINNED
        };

        void run_bandwidth_host_device(const MemoryMode memory_mode) {
            if (memory_mode == MemoryMode::PAGED) {
                return;
            }
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "enum MemoryMode : u32 {" in result
        assert "PAGED," in result
        assert "PINNED," in result
        assert "run_bandwidth_host_device(MemoryMode memory_mode)" in result
        assert "MemoryMode::PAGED" in result
        assert "EnumNode" not in result

    def test_current_rocm_stb_anonymous_enum_codegen_reparse(self):
        # Reduced from:
        # repo: https://github.com/ROCm/rocm-examples
        # commit: adaf64a066eecb4ad90036dfd1838fc95bed9914
        # path: Applications/optical_flow/stb_image.h
        code = """
        enum {
            STBI_default = 0,
            STBI_grey = 1,
            STBI_rgb_alpha = 4,
        };
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)
        CrossGLParser(CrossGLLexer(result).tokens).parse()

        assert "enum anonymous_enum_0 {" in result
        assert "STBI_default = 0," in result
        assert "STBI_rgb_alpha = 4," in result
        assert "enum  {" not in result

    def test_inline_assembly_conversion(self):
        code = r"""
        __global__ void asmKernel(float* out, float in) {
            asm volatile(
                "v_mov_b32_e32 %0, %1"
                : [dst] "=v"(out[0])
                : [src] "v"(in)
                : "memory"
            );
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result, message = hip_import_partial_output(codegen.generate, ast)

        # Inline GCN assembly is opaque to every other target, so it is refused rather than dropped.
        assert (
            'HIP inline asm volatile("v_mov_b32_e32 %0, %1"): CrossGL has no inline assembly'
            in message
        )
        assert "v_mov_b32" not in result
        assert "HipAsmNode" not in result

    def test_dynamic_shared_memory_codegen_marks_launch_sized_storage(self):
        code = """
        __global__ void kernel(float* out, const float* in) {
            extern __shared__ float shared[];
            shared[threadIdx.x] = in[threadIdx.x];
            __syncthreads();
            out[threadIdx.x] = shared[threadIdx.x];
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert (
            "// HIP dynamic shared memory: shared uses launch-time shared memory size"
            in result
        )
        assert "var<workgroup> shared: array<f32>;" in result
        assert "workgroupBarrier();" in result

    def test_rocm_dynamic_shared_macro_codegen_marks_launch_sized_storage(self):
        code = """
        __global__ void kernel(float* out) {
            HIP_DYNAMIC_SHARED(float, shared);
            shared[threadIdx.x] = out[threadIdx.x];
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert (
            "// HIP dynamic shared memory: shared uses launch-time shared memory size"
            in result
        )
        assert "var<workgroup> shared: array<f32>;" in result

    def test_cpp17_if_initializer_conversion(self):
        code = """
        int main() {
            if(auto err = hipDeviceSynchronize(); err != hipSuccess)
                return 1;
            return 0;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "var err: auto = hipSuccess;" in result
        assert "if ((err != hipSuccess)) {" in result
        assert "return 1;" in result
        assert "return 0;" in result

    def test_public_rocm_address_retrieval_multiline_if_initializer_conversion(self):
        code = """
        void host() {
            void* hipInitFunc;
            int hipVersion = HIP_VERSION;
            std::uint64_t flags = 0;
            hipDriverProcAddressQueryResult symbolStatus;

            if (auto err = hipGetProcAddress(
                    "hipInit",
                    reinterpret_cast<void**>(&hipInitFunc),
                    hipVersion,
                    flags,
                    &symbolStatus);
                err != hipSuccess) {
                return;
            }
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert (
            '// HIP get proc address: symbol: "hipInit", output: hipInitFunc, '
            "version: hipVersion, flags: flags, status output: symbolStatus"
        ) in result
        assert "var err: auto = hipSuccess;" in result
        assert "if ((err != hipSuccess)) {" in result
        assert "return;" in result

    def test_launch_bounds_after_return_type_conversion(self):
        code = """
        __global__ void __launch_bounds__(MAX_THREADS_PER_BLOCK, MIN_WARPS_PER_EXECUTION_UNIT)
        documented_kernel(float* out) {
            out[threadIdx.x] = 1.0f;
        }

        __global__ static __launch_bounds__(BlockSize) void reduction_kernel(float* out) {
            out[threadIdx.x] = 2.0f;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert (
            "// HIP launch bounds: "
            "(MAX_THREADS_PER_BLOCK, MIN_WARPS_PER_EXECUTION_UNIT)"
        ) in result
        assert "// Kernel: documented_kernel" in result
        assert "// HIP launch bounds: (BlockSize)" in result
        assert "// Kernel: reduction_kernel" in result

    def test_c_linkage_kernel_conversion(self):
        code = """
        extern "C"
        __global__ void vector_add(float* output, float* input1, float* input2, size_t size) {
            int i = threadIdx.x;
            if (i < size) {
                output[i] = input1[i] + input2[i];
            }
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "// Kernel: vector_add" in result
        assert "fn vector_add(" in result
        assert "var i: i32 = gl_LocalInvocationID.x;" in result
        assert "output[i] = (input1[i] + input2[i]);" in result
        assert "extern" not in result
        assert '"C"' not in result

    def test_device_function_conversion(self):
        code = """
        __device__ float add(float a, float b) {
            return a + b;
        }
        __forceinline__ __device__ float fast_add(float a, float b) {
            return a + b;
        }
        __noinline__ __device__ float slow_sub(float a, float b) {
            return a - b;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "// HIP to CrossGL conversion" in result
        assert "// Function: add" in result
        assert "// Function: fast_add" in result
        assert "// Function: slow_sub" in result
        assert "f32 fast_add(f32 a, f32 b)" in result
        assert "f32 slow_sub(f32 a, f32 b)" in result

    def test_cpp14_decltype_auto_device_function_conversion_reparse(self):
        code = """
        template <typename T>
        __device__ decltype(auto) forward_value(T&& value) {
            decltype(value) copy = value;
            return copy;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "auto forward_value(T value)" in result
        assert "var copy: auto = value;" in result
        assert "decltype(" not in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_device_function_body_emitted_when_kernel_calls_it(self):
        code = """
        __device__ float add(float a, float b) {
            return a + b;
        }

        __global__ void kernel(float* out) {
            out[0] = add(1.0f, 2.0f);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "f32 add(f32 a, f32 b) {" in result
        assert "return (a + b);" in result
        assert "out[0] = add(1.0f, 2.0f);" in result

    def test_cpp_qualifiers_convert_without_leaking_to_types(self):
        code = """
        __device__ void init_array(float * const a) {
            return;
        }

        int main(void) {
            constexpr unsigned int size = 1;
            const unsigned blocks = 512;
            long long int cycles = 0;
            unsigned long long int ticks = 1;
            return 0;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "void init_array(ptr<f32> a)" in result
        assert "i32 main()" in result
        assert "var size: u32 = 1;" in result
        assert "var blocks: u32 = 512;" in result
        assert "var cycles: i64 = 0;" in result
        assert "var ticks: u64 = 1;" in result
        assert "constexpr" not in result

    def test_multiple_kernels_conversion(self):
        code = """
        __global__ void kernel1() {
            int x = 1;
        }

        __global__ void kernel2() {
            int x = 2;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "// Kernel: kernel1" in result
        assert "// Kernel: kernel2" in result

    def test_type_conversion(self):
        codegen = HipToCrossGLConverter()

        assert codegen.convert_hip_type_to_crossgl("int") == "i32"
        assert codegen.convert_hip_type_to_crossgl("uint") == "u32"
        assert codegen.convert_hip_type_to_crossgl("float") == "f32"
        assert codegen.convert_hip_type_to_crossgl("double") == "f64"
        assert codegen.convert_hip_type_to_crossgl("bool") == "bool"
        assert codegen.convert_hip_type_to_crossgl("void") == "void"
        assert codegen.convert_hip_type_to_crossgl("signed char") == "i8"
        assert codegen.convert_hip_type_to_crossgl("long long int") == "i64"
        assert codegen.convert_hip_type_to_crossgl("unsigned long long int") == "u64"
        assert codegen.convert_hip_type_to_crossgl("long long unsigned int") == "u64"
        assert codegen.convert_hip_type_to_crossgl("half") == "f16"
        assert codegen.convert_hip_type_to_crossgl("__half") == "f16"
        assert codegen.convert_hip_type_to_crossgl("half2") == "vec2<f16>"
        assert codegen.convert_hip_type_to_crossgl("__half2") == "vec2<f16>"
        assert codegen.convert_hip_type_to_crossgl("float *") == "ptr<f32>"
        assert codegen.convert_hip_type_to_crossgl("half2 *") == "ptr<vec2<f16>>"
        assert codegen.convert_hip_type_to_crossgl("void * *") == "ptr<ptr<void>>"
        assert codegen.convert_hip_type_to_crossgl("void * []") == "array<ptr<void>>"
        assert codegen.convert_hip_type_to_crossgl("hipArray_t") == "ptr<void>"
        assert codegen.convert_hip_type_to_crossgl("hipArray_t *") == "ptr<ptr<void>>"
        assert codegen.convert_hip_type_to_crossgl("hipTextureObject_t") == "sampler"
        assert (
            codegen.convert_hip_type_to_crossgl("const hipTextureObject_t *")
            == "ptr<sampler>"
        )
        assert codegen.convert_hip_type_to_crossgl("hipSurfaceObject_t") == "image2D"
        assert (
            codegen.convert_hip_type_to_crossgl("hipSurfaceObject_t []")
            == "array<image2D>"
        )
        assert codegen.convert_hip_type_to_crossgl("texture<float4, 2>") == "sampler2D"
        assert (
            codegen.convert_hip_type_to_crossgl("texture<float4, hipTextureType3D>")
            == "sampler3D"
        )
        assert codegen.convert_hip_type_to_crossgl("surface<void, 2>") == "image2D"
        assert (
            codegen.convert_hip_type_to_crossgl("surface<void, hipSurfaceType3D>")
            == "image3D"
        )
        assert (
            codegen.convert_hip_type_to_crossgl(
                "surface<void, hipSurfaceType1DLayered>"
            )
            == "image1DArray"
        )
        assert (
            codegen.convert_hip_type_to_crossgl(
                "surface<void, hipSurfaceTypeCubemapLayered>"
            )
            == "imageCubeArray"
        )

    def test_public_rocm_histogram_uint_shared_barrier_loop_conversion(self):
        """Covers HIP-Examples Histogram.cpp uint shared-memory barrier loops."""
        code = """
        #define BIN_SIZE 256
        __global__ void histogram256(uint* data, uint* binResult) {
            size_t localId = hipThreadIdx_x;
            size_t globalId = hipThreadIdx_x + hipBlockIdx_x * hipBlockDim_x;
            size_t groupSize = hipBlockDim_x;
            __shared__ uint sharedBins[64];

            for(int i = 0; i < 64; ++i) {
                sharedBins[i] = 0;
            }
            __syncthreads();

            for(int i = 0; i < BIN_SIZE / groupSize; ++i) {
                uint value = data[globalId + i * 4096];
                sharedBins[value] += 1;
            }
            __syncthreads();

            uint result = sharedBins[localId];
            binResult[globalId] = result;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "@group(0) @binding(0) var<storage, read_write> data: array<u32>" in result
        )
        assert "var<workgroup> sharedBins: array<u32, 64>;" in result
        assert "var value: u32 = data[(globalId + (i * 4096))];" in result
        assert "var result: u32 = sharedBins[localId];" in result
        assert result.count("workgroupBarrier();") == 2
        assert "array<uint" not in result
        assert "var value: uint" not in result
        assert "var result: uint" not in result

    def test_public_rocm_graph_api_vector_braced_constructor_conversion(self):
        """Covers rocm-examples graph_api phantom.hip float3{...} constructors."""
        code = """
        __global__ void create_phantom_kernel(
            float* vol,
            ulonglong3 dim,
            float3 voxelDim) {
            auto const denorm = float3{
                ((dim.x - 1) * voxelDim.x) / 2.f,
                ((dim.y - 1) * voxelDim.y) / 2.f,
                ((dim.z - 1) * voxelDim.z) / 2.f
            };
            vol[threadIdx.x] = denorm.x;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "var denorm: auto = vec3<f32>(" in result
        assert "(((dim.x - 1) * voxelDim.x) / 2.f)" in result
        assert "vol[gl_LocalInvocationID.x] = denorm.x;" in result
        assert "float3{" not in result
        assert "float3(" not in result

    def test_public_rocm_hipblaslt_and_math_union_conversion(self):
        """Covers rocm-examples hipblaslt_utils.hpp and HIP math union declarations."""
        code = """
        union compute_type_interface
        {
            float   f32;
            double  f64;
            int32_t i32;
        };

        void host(float a) {
            union
            {
                float f;
                int32_t i;
            } ua{a};
            consume(ua.f);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "overlapping storage is not modeled" not in result
        assert (
            "@union_layout(8, 8, little_endian, hip) struct compute_type_interface {"
            in result
        )
        assert "@union_member_layout(0, 4, 4) f32 f32;" in result
        assert "@union_member_layout(0, 8, 8) f64 f64;" in result
        assert "@union_member_layout(0, 4, 4) i32 i32;" in result
        local_union = re.search(
            r"@union_layout\(4, 4, little_endian, hip\) "
            r"struct (CrossGLFunctionLocal_host_ua_union_[0-9a-f]{12}) \{",
            result,
        )
        assert local_union is not None
        local_union_name = local_union.group(1)
        assert f"var ua: {local_union_name} = {{a}};" in result
        assert "consume(ua.f);" in result
        assert "union compute_type_interface {" not in result
        assert "hip_anonymous_union" not in result
        assert "struct None" not in result

    def test_class_trailing_declarators_convert_to_reparsable_crossgl(self):
        code = """
        class Top { public: int value; } first, items[2];

        class Outer {
        public:
            class Middle {
            public:
                class Inner { public: int value; } item;
            } middle;
        };
        """
        ast = HipParser(HipLexer(code).tokenize()).parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "struct Top {\n    i32 value;\n};" in result
        assert "var first: Top;" in result
        assert "var items: array<Top, 2>;" in result
        assert "struct Outer_Middle_Inner {\n    i32 value;\n};" in result
        assert "struct Outer_Middle {\n    Outer_Middle_Inner item;\n};" in result
        assert "struct Outer {\n    Outer_Middle middle;\n};" in result
        assert result.index("struct Outer_Middle_Inner {") < result.index(
            "struct Outer_Middle {"
        )
        assert result.index("struct Outer_Middle {") < result.index("struct Outer {")
        assert "class Inner" not in result
        assert "class Middle" not in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_record_local_aliases_and_final_class_convert_to_reparsable_crossgl(self):
        code = """
        class Base { public: int ignored; };
        class Outer {
        public:
            using Scalar = int;
            typedef Scalar Value;
            Value values[2];
            class Inner final : public Base {
            public:
                using Item = int;
                Item value;
            } item;
        };

        Outer::Value pass_value(Outer::Value value) { return value; }
        """
        ast = HipParser(HipLexer(code).tokenize()).parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "struct Outer_Inner {\n    i32 ignored;\n    i32 value;\n};" in result
        assert (
            "struct Outer {\n    array<i32, 2> values;\n    Outer_Inner item;\n};"
            in result
        )
        assert "Scalar values" not in result
        assert "Value values" not in result
        assert "Item value" not in result
        assert "Inner final" not in result
        assert "i32 pass_value(i32 value)" in result
        assert "Outer::Value" not in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_public_rocm_hipdnn_dependent_member_template_call_conversion(self):
        """Covers rocm-examples hipdnn_utils.hpp f.template operator()<...> calls."""
        code = """
        template <typename F>
        bool run(F&& f)
        {
            bool allPassed = true;
            allPassed &= f.template operator()<float, float>(TensorLayout::NCHW);
            return allPassed;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "allPassed &= f.operator()<float, float>(TensorLayout::NCHW);" in result
        assert ".template" not in result

    def test_public_rocprim_future_value_conversion_operator_conversion_reparse(self):
        # Upstream: ROCm/rocPRIM@14cd5e3c27a4b9ae7d510823a450723a03985ac0,
        # rocprim/include/rocprim/types/future_value.hpp.
        code = """
        template <typename T, typename Iter = T*>
        class future_value
        {
        public:
            using value_type = T;
            using iterator_type = Iter;

            explicit ROCPRIM_HOST_DEVICE future_value(const Iter iter)
                : iter_ {iter}
            {
            }

            ROCPRIM_HOST_DEVICE operator T()
            {
                return *iter_;
            }

            ROCPRIM_HOST_DEVICE operator T() const
            {
                return *iter_;
            }
        private:
            Iter iter_;
        };
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "struct future_value {" in result
        assert "Iter iter_;" in result
        assert "operator T" not in result
        assert "ROCPRIM_HOST_DEVICE" not in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_public_rocm_hiptensor_variable_template_condition_conversion(self):
        """Covers rocm-examples hiptensor_utils.hpp std::is_same_v<...> conditions."""
        code = """
        template<typename T>
        void hiptensor_print_array_elements(T* vec)
        {
            if constexpr(std::is_same_v<T, float2> || std::is_same_v<T, double2>)
            {
                sink(vec);
            }
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "std::is_same_v<T, float2> || std::is_same_v<T, double2>" in result
        assert "sink(vec);" in result

    def test_public_rocm_rocprofiler_template_static_member_definition_conversion(self):
        """Covers rocm-examples rocprofiler_utils.hpp static member definitions."""
        code = """
        template<typename T>
        std::mutex safe_printer_impl<T>::print_mutex_{};
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "var safe_printer_impl_print_mutex_: std::mutex = {};" in result
        assert "safe_printer_impl<T>::print_mutex_" not in result

    def test_hip_fp16_half2_types_and_intrinsics_convert_to_crossgl(self):
        code = """
        __device__ half2 fp16_ops(half2 a, half2 b, float x) {
            half2 scalar = __float2half2_rn(x);
            half2 lanes = __floats2half2_rn(x, x + 1.0f);
            half2 prod = __hmul2(a, b);
            half2 sum = __hadd2(prod, scalar);
            half2 fused = __hfma2(a, b, sum);
            float low = __low2float(fused);
            float high = __high2float(fused);
            return __hadd2(fused, lanes);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "vec2<f16> fp16_ops(vec2<f16> a, vec2<f16> b, f32 x)" in result
        assert "var scalar: vec2<f16> = vec2<f16>(x, x);" in result
        assert "var lanes: vec2<f16> = vec2<f16>(x, (x + 1.0f));" in result
        assert "var prod: vec2<f16> = (a * b);" in result
        assert "var sum: vec2<f16> = (prod + scalar);" in result
        assert "var fused: vec2<f16> = fma(a, b, sum);" in result
        assert "var low: f32 = f32(fused.x);" in result
        assert "var high: f32 = f32(fused.y);" in result
        assert "return (fused + lanes);" in result
        for raw_name in (
            "half2",
            "__float2half2_rn",
            "__floats2half2_rn",
            "__hmul2",
            "__hadd2",
            "__hfma2",
            "__low2float",
            "__high2float",
        ):
            assert raw_name not in result

    def test_function_conversion(self):
        codegen = HipToCrossGLConverter()

        assert codegen.convert_hip_builtin_function("sqrtf") == "sqrt"
        assert codegen.convert_hip_builtin_function("sinf") == "__cgl_libm_sin"
        assert codegen.convert_hip_builtin_function("cosf") == "__cgl_libm_cos"
        assert codegen.convert_hip_builtin_function("fmodf") == "fmod"
        assert codegen.convert_hip_builtin_function("fmod") == "fmod"
        assert codegen.convert_hip_builtin_function("fminf") == "fmin"
        assert codegen.convert_hip_builtin_function("fmaxf") == "fmax"
        assert codegen.convert_hip_builtin_function("atan2f") == "atan2"
        assert codegen.convert_hip_builtin_function("asinf") == "asin"
        assert codegen.convert_hip_builtin_function("acosf") == "acos"
        assert codegen.convert_hip_builtin_function("atanf") == "atan"
        assert codegen.convert_hip_builtin_function("rsqrtf") == "inversesqrt"
        assert codegen.convert_hip_builtin_function("rsqrt") == "inversesqrt"
        # C round rounds halfway cases away from zero; CrossGL round leaves them to the target.
        assert codegen.convert_hip_builtin_function("roundf") == "__cgl_round_away"
        assert codegen.convert_hip_builtin_function("truncf") == "trunc"
        assert codegen.convert_hip_builtin_function("exp2f") == "exp2"
        assert codegen.convert_hip_builtin_function("log2f") == "log2"
        assert (
            codegen.convert_hip_builtin_function("__syncthreads") == "workgroupBarrier"
        )

    def test_fmod_builtins_convert_to_crossgl_fmod(self):
        code = """
        __global__ void wrap(float* out, float x) {
            out[0] = fmodf(x, 1.0f);
            out[1] = fmod(x, 2.0);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        # C fmod truncates (result has the sign of x); CrossGL mod is floored.
        assert "out[0] = fmod(x, 1.0f);" in result
        assert "out[1] = fmod(x, 2.0);" in result
        assert " mod(" not in result

    def test_atan2_builtins_convert_to_crossgl_atan2(self):
        code = """
        __global__ void angle(float* out, float y, float x) {
            out[0] = atan2f(y, x);
            out[1] = atan2(y, x);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "out[0] = atan2(y, x);" in result
        assert "out[1] = atan2(y, x);" in result
        assert "atan2f" not in result

    def test_rocm_docs_scalar_fma_builtins_convert_to_crossgl_fma(self):
        # Source: ROCm HIP math API, HIP 6.4.43484 docs.
        # URL: https://rocm.docs.amd.com/projects/HIP/en/docs-6.4.3/reference/math_api.html
        code = """
        __global__ void fused(float* out, double* precise, float a, float b, float c,
                              double x, double y, double z) {
            out[0] = fmaf(a, b, c);
            out[1] = __fmaf_rn(a, b, c);
            precise[0] = __fma_rn(x, y, z);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "out[0] = fma(a, b, c);" in result
        assert "out[1] = fma(a, b, c);" in result
        assert "precise[0] = fma(x, y, z);" in result
        assert "fmaf" not in result
        assert "__fma" not in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_qualified_scalar_math_builtins_convert_to_crossgl_reparse(self):
        code = """
        namespace hstd = std;
        namespace hhip = hip::std;

        __device__ float qualified_math(float x, float y, float z) {
            hstd::uint64_t count = 0;
            float roots = ::sqrtf(x) + std::sqrtf(y) + ::rsqrtf(z);
            float extrema = std::fminf(x, y) + std::fmaxf(y, z);
            float alias_extrema = hstd::fminf(x, z) + hhip::fmaxf(y, z);
            float magnitude = ::std::fabs(x);
            float fused = ::std::fmaf(x, y, z);
            return roots + extrema + alias_extrema + magnitude + fused + count;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "var count: u64 = 0;" in result
        assert "var roots: f32 = ((sqrt(x) + sqrt(y)) + inversesqrt(z));" in result
        # C99 fminf/fmaxf return the non-NaN operand, unlike CrossGL min/max.
        assert "var extrema: f32 = (fmin(x, y) + fmax(y, z));" in result
        assert "var alias_extrema: f32 = (fmin(x, z) + fmax(y, z));" in result
        assert "var magnitude: f32 = abs(x);" in result
        assert "var fused: f32 = fma(x, y, z);" in result
        for raw_name in {
            "hstd::",
            "hhip::",
            "::sqrtf",
            "std::sqrtf",
            "::rsqrtf",
            "std::fminf",
            "std::fmaxf",
            "::std::fabs",
            "::std::fmaf",
            "sqrtf",
            "rsqrtf",
            "fminf",
            "fmaxf",
            "fmaf",
        }:
            assert raw_name not in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_threadfence_converts_to_crossgl_memory_barrier(self):
        code = """
        __global__ void fence(float* out) {
            __threadfence();
            __threadfence_block();
            __threadfence_system();
            __syncthreads();
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert result.count("memoryBarrier();") == 3
        assert "workgroupBarrier();" in result
        assert "__threadfence" not in result

    def test_rocm_docs_device_timer_functions_read_the_shader_clocks(self):
        # Source: ROCm HIP C++ language extensions, Timer functions.
        # URL: https://rocm.docs.amd.com/projects/HIP/en/docs-7.0.1/how-to/hip_cpp_language_extensions.html#timer-functions
        code = """
        __global__ void profile(unsigned long long* out) {
            int local_cycles = clock();
            unsigned long long cycles = clock64();
            unsigned long long wall = wall_clock64();
            out[threadIdx.x] = cycles + wall + local_cycles;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        # clock() and clock64() both return the cycle counter as a long long, CrossGL clockARB(); wall_clock64()
        # reads the constant-rate counter, CrossGL clockRealtimeEXT().
        assert "var local_cycles: i32 = i64(clockARB());" in result
        assert "var cycles: u64 = i64(clockARB());" in result
        assert "var wall: u64 = i64(clockRealtimeEXT());" in result
        assert "clock();" not in result
        assert "clock64();" not in result
        assert "wall_clock64();" not in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_device_timer_with_arguments_is_refused(self):
        code = """
        __global__ void profile(long long* out) {
            out[threadIdx.x] = clock64(1);
        }
        """
        ast = HipParser(HipLexer(code).tokenize()).parse()

        result, message = hip_import_partial_output(
            HipToCrossGLConverter().generate, ast
        )

        assert "HIP device timer clock64(1) takes no arguments" in message
        assert "clockARB" not in result

    def test_user_defined_timer_named_function_is_preserved(self):
        code = """
        __device__ unsigned long long clock64(unsigned long long value) {
            return value + 1ull;
        }
        __global__ void kernel(unsigned long long* out) {
            out[threadIdx.x] = clock64(threadIdx.x);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "u64 clock64(u64 value)" in result
        assert (
            "out[gl_LocalInvocationID.x] = clock64(gl_LocalInvocationID.x);" in result
        )
        assert "HIP device timer clock64" not in result

    def test_syncwarp_mask_emits_explicit_diagnostic(self):
        code = """
        __global__ void sync(unsigned int mask) {
            __syncwarp(mask);
            __syncwarp();
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result, message = hip_import_partial_output(
            HipToCrossGLConverter().generate, ast
        )

        # The full warp is the subgroup; a mask that may name fewer lanes has no CrossGL barrier.
        assert "subgroupBarrier();" in result
        assert (
            "HIP __syncwarp(mask): CrossGL has no barrier over a subset of the subgroup"
            in message
        )
        assert "__syncwarp" not in result
        assert "None" not in result

    def test_rocm_docs_syncthreads_vote_intrinsics_count_in_a_workgroup_variable(self):
        # Source: ROCm HIP C++ language extensions, HIP 7.0.51831 docs.
        # URL: https://rocm.docs.amd.com/projects/HIP/en/docs-7.0.2/how-to/hip_cpp_language_extensions.html#synchronization-functions
        code = """
        __global__ void vote(int* out, int n) {
            int idx = threadIdx.x;
            int count = __syncthreads_count(idx < n);
            int all_set = __syncthreads_and(idx < n);
            int any_set = __syncthreads_or(idx < n);
            out[idx] = count + all_set + any_set;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        # Each is a barrier that also reduces the predicate over the block, counted in one workgroup variable.
        assert "var<workgroup> crossgl_block_votes: u32;" in result
        assert (
            "i32(crossgl_block_count(((idx < n) != 0), gl_LocalInvocationIndex))"
            in result
        )
        assert (
            "i32(crossgl_block_count(!(((idx < n) != 0)), gl_LocalInvocationIndex) == 0u)"
            in result
        )
        assert "__syncthreads_" not in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_rocm_hip_ldg_address_load_codegen_reparse(self):
        # Reduced from ROCm hip-tests catch/unit/deviceLib/ldg.cc read-only loads.
        code = """
        __global__ void read_only(const float* input, float* output) {
            int idx = threadIdx.x;
            output[idx] = __ldg(&input[idx]);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "output[idx] = input[idx];" in result
        assert "__ldg" not in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_hip_cache_load_family_address_operands_codegen_reparse(self):
        code = """
        __global__ void cached_loads(const float* input, float* output) {
            int idx = threadIdx.x;
            output[idx] = __ldca(&input[idx]);
            output[idx + 1] = __ldcg(&input[idx + 1]);
            output[idx + 2] = __ldcs(&input[idx + 2]);
            output[idx + 3] = __ldcv(&input[idx + 3]);
            output[idx + 4] = __ldlu(&input[idx + 4]);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "output[idx] = input[idx];" in result
        assert "output[(idx + 1)] = input[(idx + 1)];" in result
        assert "output[(idx + 2)] = input[(idx + 2)];" in result
        assert "output[(idx + 3)] = input[(idx + 3)];" in result
        assert "output[(idx + 4)] = input[(idx + 4)];" in result
        assert "__ldca" not in result
        assert "__ldcg" not in result
        assert "__ldcs" not in result
        assert "__ldcv" not in result
        assert "__ldlu" not in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_hip_cache_load_family_pointer_operands_import_as_loads(self):
        code = """
        __global__ void cached_loads(const float* input, float* output, int idx) {
            const float* ptr = input + idx;
            output[0] = __ldg(input + idx);
            output[1] = __ldg(input);
            output[2] = __ldg(ptr);
            output[3] = __ldca(input + idx);
            output[4] = __ldcg(input + idx);
            output[5] = __ldcs(input + idx);
            output[6] = __ldlu(input + idx);
            output[7] = __ldcv(input + idx);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "output[0] = (*(input + idx));" in result
        assert "output[1] = (*input);" in result
        assert "output[2] = (*ptr);" in result
        for slot in range(3, 8):
            assert f"output[{slot}] = (*(input + idx));" in result
        for name in ("__ldg", "__ldca", "__ldcg", "__ldcs", "__ldlu", "__ldcv"):
            assert name not in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_hip_cache_load_with_two_arguments_is_still_refused(self):
        code = """
        __global__ void cached_loads(float* input, float* output, int idx) {
            output[idx] = __ldg(input, idx);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result, message = hip_import_partial_output(
            HipToCrossGLConverter().generate, ast
        )

        assert "HIP load cache intrinsic __ldg(input, idx)" in message
        assert "CrossGL loads take one address" in message
        assert "__ldg(input, idx)" not in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    @pytest.mark.parametrize(
        ("backend", "loads"),
        [
            ("cgl", ["o[0] = (*(x + i));", "o[1] = x[i];", "o[2] = (*x);"]),
            ("opengl", ["o[0] = x[i];", "o[1] = x[i];", "o[2] = x[0];"]),
            ("metal", ["o[0] = *(x + i);", "o[1] = x[i];", "o[2] = *x;"]),
        ],
    )
    def test_hip_pointer_cache_loads_translate_to_targets(
        self, tmp_path, backend, loads
    ):
        source = tmp_path / "ldg.hip"
        source.write_text(
            "#include <hip/hip_runtime.h>\n"
            "__global__ void k(const float* x, float* o, int i) {\n"
            "    o[0] = __ldg(x + i);\n"
            "    o[1] = __ldg(&x[i]);\n"
            "    o[2] = __ldg(x);\n"
            "}\n"
        )

        result = translate(str(source), backend=backend, format_output=False)

        for load in loads:
            assert load in result
        assert "__ldg" not in result

    def test_warp_vote_and_shuffle_intrinsics_do_not_leak_raw_hip_calls(self):
        code = """
        __global__ void warp(unsigned long long mask, int pred, int value, int lane, unsigned int* out) {
            unsigned long long active = __activemask();
            unsigned long long bits = __ballot_sync(0xffffffffffffffff, pred);
            int all_set = ::__all_sync(0xffffffffffffffff, pred);
            int y = __shfl_sync(0xffffffffffffffff, value, lane);
            int unsupported = __shfl_xor_sync(mask, value, lane);
            out[lane] = y + unsupported + all_set + active + bits;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result, message = hip_import_partial_output(
            HipToCrossGLConverter().generate, ast
        )

        assert "(WaveActiveAllTrue((pred != 0)) ? 1 : 0)" in result
        assert "WaveReadLaneAt(value, lane)" in result
        assert "HIP warp intrinsic __activemask()" in message
        assert "HIP warp intrinsic __ballot_sync(0xffffffffffffffff, pred)" in message
        assert "HIP warp intrinsic __shfl_xor_sync(mask, value, lane)" in message
        assert "__shfl_sync(0xffffffffffffffff, value, lane)" not in result
        assert "::__all_sync" not in result
        assert "__activemask();" not in result

    def test_rocm_docs_legacy_warp_any_all_codegen_reparse(self):
        # Source: ROCm HIP C++ language extensions, HIP 7.2.53211 docs.
        # URL: https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/
        #      hip_cpp_language_extensions.html#warp-vote-and-ballot-functions
        code = """
        __global__ void warp_vote(int* out, int pred) {
            int any_set = __any(pred);
            int all_set = __all(pred);
            out[threadIdx.x] = any_set + all_set;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "var any_set: i32 = (WaveActiveAnyTrue((pred != 0)) ? 1 : 0);" in result
        assert "var all_set: i32 = (WaveActiveAllTrue((pred != 0)) ? 1 : 0);" in result
        assert "__any(pred)" not in result
        assert "__all(pred)" not in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_public_llama_cpp_full_warp_shfl_xor_sync_codegen(self):
        # Upstream: ggml-org/llama.cpp@7c158fbb4aec1bdc9c81d6ca0e785139f4826fae,
        # ggml/src/ggml-cuda/argmax.cu.
        # Reduced from the warp reduction loop:
        #   __shfl_xor_sync(0xFFFFFFFF, maxval, offset, WARP_SIZE)
        code = """
        #define WARP_SIZE 32
        __global__ void argmax_f32(const float* x, float* out) {
            float maxval = x[threadIdx.x];

            #pragma unroll
            for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
                const float val =
                    __shfl_xor_sync(0xFFFFFFFF, maxval, offset, WARP_SIZE);
                maxval = fmaxf(maxval, val);
            }

            out[threadIdx.x] = maxval;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        # Width 32 splits a 64-lane wavefront into two segments; a partner beyond the caller's segment reads
        # the caller's own lane (HIP __shfl_xor).
        assert (
            "WaveReadLaneAt(maxval, (((WaveGetLaneIndex() ^ offset) < "
            "((WaveGetLaneIndex() - (WaveGetLaneIndex() % 32)) + 32)) ? "
            "(WaveGetLaneIndex() ^ offset) : WaveGetLaneIndex()))"
        ) in result
        assert "hip warp intrinsic __shfl_xor_sync" not in result
        assert "__shfl_xor_sync" not in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_rocm_docs_full_warp_shfl_up_down_sync_codegen_reparse(self):
        # Source: ROCm HIP C++ language extensions, warp shuffle functions.
        # The sync shuffle family documents full-width shuffles with width
        # defaulting to warpSize.
        code = """
        __global__ void warp_shuffle(int* out, int value, int delta) {
            int up = __shfl_up_sync(0xffffffffffffffff, value, delta);
            int default_down = __shfl_down_sync(0xffffffffffffffff, value, delta);
            int down = __shfl_down_sync(0xffffffffffffffff, value, delta, warpSize);
            int narrow = __shfl_down_sync(0xffffffff, value, 1, 32);
            out[threadIdx.x] = up + default_down + down + narrow;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        # up/down select the source lane and shuffle in every lane: a shuffle in
        # one arm of ?: reads lanes that are inactive there (#4569).
        assert (
            "WaveReadLaneAt(value, ((WaveGetLaneIndex() >= (delta)) ? "
            "(WaveGetLaneIndex() - (delta)) : WaveGetLaneIndex()))"
        ) in result
        # The default width and an explicit warpSize are both the wavefront width, which is 32 or 64 lanes
        # depending on the device, so neither may become the constant 32.
        assert (
            result.count(
                "WaveReadLaneAt(value, (((WaveGetLaneIndex() + (delta)) < WaveGetLaneCount()) ? "
                "(WaveGetLaneIndex() + (delta)) : WaveGetLaneIndex()))"
            )
            == 2
        )
        assert (
            "WaveReadLaneAt(value, ((((WaveGetLaneIndex() % 32) + (1)) < 32) ? "
            "(WaveGetLaneIndex() + (1)) : WaveGetLaneIndex()))"
        ) in result
        assert "? WaveReadLaneAt(" not in result
        assert ": WaveReadLaneAt(" not in result
        assert "hip warp intrinsic __shfl_up_sync" not in result
        assert "hip warp intrinsic __shfl_down_sync" not in result
        assert "__shfl_up_sync" not in result
        assert "__shfl_down_sync" not in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_hip_nosync_warp_shuffles_lower_without_a_mask(self):
        # hipcc 5.7.1 does not declare the CUDA-style `_sync` forms, so real
        # kernels use HIP's own (mask-less) shuffle family.
        code = """
        __global__ void shfl_kernel(const float* in, float* out) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            int lane = threadIdx.x % 32;
            float v = in[i];
            float a = __shfl(v, 3);
            float b = __shfl_xor(v, 4);
            float c = __shfl_down(v, 2);
            float d = __shfl_up(v, 1);
            float e = __shfl(v, 3, warpSize);
            float f = __shfl(v, 3, 16);
            float g = __shfl_down(v, 2, 16);
            float h = __shfl(v, lane - 1);
            float j = __shfl_up(v, 1, 16);
            float k = __shfl_xor(v, 32);
            out[i] = a + b + c + d + e + f + g + h + j + k;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        # HIP masks the source lane with width - 1, so a lane index outside
        # the wave still reads a lane inside it.
        assert "WaveReadLaneAt(v, ((3) & (WaveGetLaneCount() - 1)))" in result
        assert "WaveReadLaneAt(v, (((lane - 1)) & (WaveGetLaneCount() - 1)))" in result
        # xor checks the partner lane first: an out-of-range partner must read
        # the caller's own value, not an inactive lane.
        assert (
            "WaveReadLaneAt(v, (((WaveGetLaneIndex() ^ 4) < WaveGetLaneCount()) ? "
            "(WaveGetLaneIndex() ^ 4) : WaveGetLaneIndex()))"
        ) in result
        assert (
            "WaveReadLaneAt(v, (((WaveGetLaneIndex() ^ 32) < WaveGetLaneCount()) ? "
            "(WaveGetLaneIndex() ^ 32) : WaveGetLaneIndex()))"
        ) in result
        # up/down select the source index and shuffle in every lane. The old
        # `cond ? WaveReadLaneAt(v, ...) : v` form read an inactive lane from
        # inside one arm of the branch.
        assert (
            "WaveReadLaneAt(v, ((WaveGetLaneIndex() >= (1)) ? "
            "(WaveGetLaneIndex() - (1)) : WaveGetLaneIndex()))"
        ) in result
        assert (
            "WaveReadLaneAt(v, (((WaveGetLaneIndex() + (2)) < WaveGetLaneCount()) ? "
            "(WaveGetLaneIndex() + (2)) : WaveGetLaneIndex()))"
        ) in result
        assert "? WaveReadLaneAt(" not in result
        # A constant width keeps the offset inside the caller's width-lane
        # segment (HIP __shfl family).
        assert (
            "WaveReadLaneAt(v, ((WaveGetLaneIndex() - "
            "(WaveGetLaneIndex() % 16)) + ((3) & (16 - 1))))"
        ) in result
        assert (
            "WaveReadLaneAt(v, (((WaveGetLaneIndex() % 16) >= (1)) ? "
            "(WaveGetLaneIndex() - (1)) : WaveGetLaneIndex()))"
        ) in result
        assert (
            "WaveReadLaneAt(v, ((((WaveGetLaneIndex() % 16) + (2)) < 16) ? "
            "(WaveGetLaneIndex() + (2)) : WaveGetLaneIndex()))"
        ) in result
        assert "has no CrossGL form" not in result
        assert "__shfl" not in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_cooperative_groups_thread_block_sync_rank_and_size_convert(self):
        code = """
        #include <hip/hip_cooperative_groups.h>
        namespace cg = cooperative_groups;

        __global__ void sync(float* out) {
            cg::thread_block block = cg::this_thread_block();
            block.sync();
            unsigned int rank = block.thread_rank();
            unsigned int size = block.size();
            unsigned int direct =
                cooperative_groups::this_thread_block().thread_rank();
            cg::sync(block);
            out[rank] = size + direct;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert result.count("workgroupBarrier();") == 2
        assert (
            "// cooperative_groups thread_block block maps to the current workgroup"
            in result
        )
        assert "var rank: u32 = gl_LocalInvocationIndex;" in result
        assert (
            "var size: u32 = "
            "((gl_WorkGroupSize.x * gl_WorkGroupSize.y) * gl_WorkGroupSize.z);"
            in result
        )
        assert "var direct: u32 = gl_LocalInvocationIndex;" in result
        assert "cg::this_thread_block" not in result
        assert "cooperative_groups::this_thread_block" not in result
        assert "thread_rank" not in result
        assert "block.size" not in result

    def test_cooperative_groups_tiled_partition_converts(self):
        code = """
        namespace cg = cooperative_groups;

        __global__ void tile_ranks(unsigned int* out) {
            auto block = cg::this_thread_block();
            auto tile = cg::tiled_partition<32>(block);
            unsigned int lane = tile.thread_rank();
            unsigned int width = tile.num_threads();
            out[lane] = width;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "// cooperative_groups thread_block_tile<32> tile maps to a "
            "tiled partition of the current workgroup" in result
        )
        assert "var lane: u32 = (gl_LocalInvocationIndex % 32);" in result
        assert "var width: u32 = 32;" in result
        assert "tiled_partition" not in result
        assert "thread_rank" not in result

    def test_unsupported_cooperative_groups_emit_diagnostics(self):
        code = """
        __global__ void sync_grid(unsigned int* out) {
            auto grid = cooperative_groups::this_grid();
            grid.sync();
            auto group = cooperative_groups::coalesced_threads();
            unsigned int rank = group.thread_rank();
            out[0] = rank;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result, message = hip_import_partial_output(
            HipToCrossGLConverter().generate, ast
        )

        assert "HIP cooperative_groups grid_group 'grid'" in message
        assert "HIP cooperative_groups grid_group.sync" in message
        assert "HIP cooperative_groups coalesced_group 'group'" in message
        assert "HIP cooperative_groups coalesced_group.thread_rank" in message
        assert "cooperative_groups::this_grid" not in result
        assert "cooperative_groups::coalesced_threads" not in result
        assert "None" not in result

    def test_atomic_builtins_parse_and_convert_to_crossgl(self):
        code = """
        __global__ void atomics(int* out, int* expected) {
            atomicAdd(out, 1);
            hipAtomicSub(out, 1);
            atomicMin(out, 0);
            hipAtomicMax(out, 7);
            hipAtomicExch(out, 2);
            atomicCAS(expected, 0, 3);
            atomicAnd(out, 1);
            hipAtomicOr(out, 2);
            atomicXor(out, 3);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "atomicAdd(out[0], 1);" in result
        assert "atomicSub(out[0], 1);" in result
        assert "atomicMin(out[0], 0);" in result
        assert "atomicMax(out[0], 7);" in result
        assert "atomicExchange(out[0], 2);" in result
        assert "atomicCompareExchange(expected[0], 0, 3);" in result
        assert "atomicAnd(out[0], 1);" in result
        assert "atomicOr(out[0], 2);" in result
        assert "atomicXor(out[0], 3);" in result
        assert "hipAtomicExch" not in result
        assert "hipAtomic" not in result
        assert "atomicCAS(" not in result

    def test_bounded_wrap_atomics_preserve_hip_semantics(self):
        code = """
        __global__ void kernel(unsigned int* values, unsigned int limit, int index) {
            __shared__ unsigned int sharedCounters[32];
            unsigned int oldInc = atomicInc(&values[index], limit);
            unsigned int oldDec = atomicDec(&sharedCounters[threadIdx.x], limit);
            unsigned int aliasInc = hipAtomicInc(&values[index + 1], limit);
            unsigned int aliasDec = hipAtomicDec(&values[index + 2], limit);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "var<workgroup> sharedCounters: array<u32, 32>;" in result
        assert "var oldInc: u32 = atomicInc(values[index], limit);" in result
        expected_old_dec = (
            "var oldDec: u32 = "
            "atomicDec(sharedCounters[gl_LocalInvocationID.x], limit);"
        )
        assert expected_old_dec in result
        assert "var aliasInc: u32 = atomicInc(values[(index + 1)], limit);" in result
        assert "var aliasDec: u32 = atomicDec(values[(index + 2)], limit);" in result
        assert "hipAtomicInc" not in result
        assert "hipAtomicDec" not in result
        assert "(&values[index])" not in result
        assert "(&sharedCounters[gl_LocalInvocationID.x])" not in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_user_defined_atomic_name_call_does_not_convert_to_builtin(self):
        code = """
        int hipAtomicExch(int value) {
            return value + 1;
        }

        __global__ void kernel(int* out) {
            int value = hipAtomicExch(7);
            atomicAdd(out, 1);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "i32 hipAtomicExch(i32 value)" in result
        assert "var value: i32 = hipAtomicExch(7);" in result
        assert "atomicAdd(out[0], 1);" in result
        assert "atomicExchange(7)" not in result

    def test_user_defined_atomic_name_declared_later_does_not_convert_to_builtin(
        self,
    ):
        """Test later user-defined HIP atomic names shadow builtin conversion."""
        code = """
        __global__ void kernel(int* out) {
            int value = hipAtomicExch(7);
            atomicAdd(out, 1);
        }

        int hipAtomicExch(int value) {
            return value + 1;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "i32 hipAtomicExch(i32 value)" in result
        assert "var value: i32 = hipAtomicExch(7);" in result
        assert "atomicAdd(out[0], 1);" in result
        assert "atomicExchange(7)" not in result

    def test_lerp_builtin_converts_to_crossgl_mix(self):
        code = """
        __global__ void blend(float* out, float a, float b, float t) {
            out[0] = lerp(a, b, t);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "out[0] = mix(a, b, t);" in result
        assert "out[0] = lerp(a, b, t);" not in result

    def test_lerp_with_bool_selector_converts_to_crossgl_mix(self):
        code = """
        __global__ void blend(float* out, float a, float b, bool choose_b) {
            out[0] = lerp(a, b, choose_b);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "out[0] = mix(a, b, choose_b);" in result
        assert "out[0] = lerp(a, b, choose_b);" not in result

    def test_scalar_bool_ternary_selector_is_preserved(self):
        code = """
        __global__ void choose(float* out, bool choose_b, float a, float b) {
            out[0] = choose_b ? b : a;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "out[0] = (choose_b ? b : a);" in result

    def test_user_defined_lerp_call_does_not_convert_to_mix(self):
        code = """
        float lerp(float x) {
            return x;
        }

        float tex2D(float x) {
            return x;
        }

        __global__ void kernel(float* out, float x) {
            out[0] = lerp(x);
            out[1] = tex2D(x);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "f32 lerp(f32 x) {" in result
        assert "f32 tex2D(f32 x) {" in result
        assert "out[0] = lerp(x);" in result
        assert "out[1] = tex2D(x);" in result
        assert "out[0] = mix(x);" not in result
        assert "out[1] = texture(x);" not in result

    def test_hyperbolic_builtins_convert_to_crossgl(self):
        code = """
        __global__ void hyper(float* out, float x) {
            out[0] = sinhf(x);
            out[1] = coshf(x);
            out[2] = tanhf(x);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "out[0] = sinh(x);" in result
        assert "out[1] = cosh(x);" in result
        assert "out[2] = tanh(x);" in result
        assert "sinhf" not in result
        assert "coshf" not in result
        assert "tanhf" not in result

    def test_inverse_hyperbolic_builtins_convert_to_crossgl(self):
        code = """
        __global__ void invhyper(float* out, float x) {
            out[0] = asinhf(x);
            out[1] = acoshf(x);
            out[2] = atanhf(x);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "out[0] = asinh(x);" in result
        assert "out[1] = acosh(x);" in result
        assert "out[2] = atanh(x);" in result
        assert "asinhf" not in result
        assert "acoshf" not in result
        assert "atanhf" not in result

    def test_inverse_trig_builtins_convert_to_crossgl(self):
        code = """
        __global__ void inverse(float* out, float x) {
            out[0] = asinf(x);
            out[1] = acosf(x);
            out[2] = atanf(x);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "out[0] = asin(x);" in result
        assert "out[1] = acos(x);" in result
        assert "out[2] = atan(x);" in result
        assert "asinf" not in result
        assert "acosf" not in result
        assert "atanf" not in result

    def test_extended_math_builtins_convert_to_crossgl(self):
        code = """
        __global__ void math(float* out, double* precise, float x, double d) {
            out[0] = rsqrtf(x);
            out[1] = roundf(x);
            out[2] = truncf(x);
            out[3] = exp2f(x);
            out[4] = log2f(x);
            precise[0] = rsqrt(d);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "out[0] = inversesqrt(x);" in result
        assert "out[1] = __cgl_round_away(x);" in result
        assert "out[2] = trunc(x);" in result
        assert "out[3] = exp2(x);" in result
        assert "out[4] = log2(x);" in result
        assert "precise[0] = inversesqrt(d);" in result
        assert "rsqrtf" not in result
        assert "rsqrt(" not in result
        assert "roundf" not in result
        assert "truncf" not in result
        assert "exp2f" not in result
        assert "log2f" not in result

    def test_struct_conversion(self):
        code = """
        struct Point {
            float x;
            float y;
        };
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "// HIP to CrossGL conversion" in result
        assert "struct Point" in result

    def test_typedef_struct_alias_conversion(self):
        code = """
        typedef struct {
            unsigned int x;
            unsigned int y;
        } Pair;

        __global__ void kernel(Pair* pairs) {
            pairs[threadIdx.x].x = 1;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "struct Pair" in result
        assert "u32 x;" in result
        assert "u32 y;" in result
        assert "Pair" in result

    def test_empty_program(self):
        code = ""
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "// HIP to CrossGL conversion" in result

    def test_vector_type_conversion(self):
        codegen = HipToCrossGLConverter()

        assert codegen.convert_hip_type_to_crossgl("float2") == "vec2<f32>"
        assert codegen.convert_hip_type_to_crossgl("float3") == "vec3<f32>"
        assert codegen.convert_hip_type_to_crossgl("float4") == "vec4<f32>"
        assert codegen.convert_hip_type_to_crossgl("int2") == "vec2<i32>"
        assert codegen.convert_hip_type_to_crossgl("int3") == "vec3<i32>"
        assert codegen.convert_hip_type_to_crossgl("int4") == "vec4<i32>"

    def test_namespace_scope_constants_import_as_crossgl_constants(self, tmp_path):
        # A kernel reads namespace-scope constexpr and const constants directly,
        # so they import as CrossGL constants rather than mutable globals (#3328).
        code = """
        #include <hip/hip_runtime.h>
        constexpr int N = 3;
        constexpr float S = N * 0.5f;
        const int M = 2;
        const char* NAME = "probe";
        int counter = 0;
        __constant__ float C = 4.0f;
        extern "C" __global__ void k(float* values) {
            unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
            const int local = 1;
            values[i] = values[i] * S + (float)N + (float)M + C + local;
        }
        """
        ast = HipParser(HipLexer(code).tokenize()).parse()
        result = HipToCrossGLConverter().generate(ast)

        assert "const i32 N = 3;" in result
        assert "const f32 S = (N * 0.5f);" in result
        assert "const i32 M = 2;" in result
        # Pointers, mutable globals, __constant__ memory and locals keep their lowering.
        assert "var NAME: ptr<i8>" in result
        assert "var counter: i32 = 0;" in result
        assert "var<uniform> C: f32 = 4.0f;" in result
        assert "var local: i32 = 1;" in result

        source_path = tmp_path / "constants.hip"
        source_path.write_text(code)
        output = translate(str(source_path), backend="hip", format_output=False)
        assert "const int N = 3;" in output
        assert "const int M = 2;" in output

    def test_namespace_scope_const_with_dynamic_initializer_stays_variable(self):
        # A const whose initializer calls a function or reads a variable is set
        # when the program starts, so it imports as a variable, not a constant.
        code = """
        #include <hip/hip_runtime.h>
        constexpr int N = 4;
        float scale = 2.0f;
        const dim3 BLOCK(16, 16, 1);
        const unsigned int CELLS = BLOCK.x * BLOCK.y;
        const float2 STEP = make_float2(1.0f / N, -0.5f);
        const float FROM_VARIABLE = scale;
        const float ROOT = sqrtf(2.0f);
        __device__ float twice(float x) { return 2.0f * x; }
        const float CALLED = twice(1.5f);
        """
        ast = HipParser(HipLexer(code).tokenize()).parse()
        result = HipToCrossGLConverter().generate(ast)

        assert "const vec3<u32> BLOCK = vec3<u32>(16, 16, 1);" in result
        assert "const u32 CELLS = (BLOCK.x * BLOCK.y);" in result
        assert "const vec2<f32> STEP = vec2<f32>((1.0f / N), (-0.5f));" in result
        assert "var FROM_VARIABLE: f32 = scale;" in result
        assert "var ROOT: f32 = sqrt(2.0f);" in result
        assert "var CALLED: f32 = twice(1.5f);" in result

    def test_cuda_samples_style_const_dim3_constructor_global_conversion(self):
        code = """
        const dim3 windowSize(512, 512);
        const dim3 windowBlockSize(16, 16, 1);
        const dim3 windowGridSize(windowSize.x / windowBlockSize.x,
                                  windowSize.y / windowBlockSize.y);
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "const vec3<u32> windowSize = vec3<u32>(512, 512, 1);" in result
        assert "const vec3<u32> windowBlockSize = vec3<u32>(16, 16, 1);" in result
        assert (
            "const vec3<u32> windowGridSize = "
            "vec3<u32>((windowSize.x / windowBlockSize.x), "
            "(windowSize.y / windowBlockSize.y), 1);"
        ) in result
        assert "const dim3(" not in result

    def test_rocm_docs_dim3_constructor_defaults_conversion(self):
        code = """
        void launch() {
            dim3 all_default = dim3();
            dim3 one_dim(256);
            dim3 two_dim(16, 8);
            dim3 three_dim(16, 8, 4);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "var all_default: vec3<u32> = vec3<u32>(1, 1, 1);" in result
        assert "var one_dim: vec3<u32> = vec3<u32>(256, 1, 1);" in result
        assert "var two_dim: vec3<u32> = vec3<u32>(16, 8, 1);" in result
        assert "var three_dim: vec3<u32> = vec3<u32>(16, 8, 4);" in result

    def test_rocm_docs_dim3_brace_initializer_defaults_conversion_reparse(self):
        # Source: ROCm HIP C++ language extensions, dim3.
        # URL: https://rocm.docs.amd.com/projects/HIP/en/develop/how-to/hip_cpp_language_extensions.html#dim3
        code = """
        void launch() {
            dim3 declared_default;
            dim3 empty_braces{};
            dim3 explicit_empty = {};
            dim3 grid{16};
            dim3 block = {32, 2};
            dim3 volume{4, 8, 16};
            kernel<<<grid, block>>>();
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "var declared_default: vec3<u32> = vec3<u32>(1, 1, 1);" in result
        assert "var empty_braces: vec3<u32> = vec3<u32>(1, 1, 1);" in result
        assert "var explicit_empty: vec3<u32> = vec3<u32>(1, 1, 1);" in result
        assert "var grid: vec3<u32> = vec3<u32>(16, 1, 1);" in result
        assert "var block: vec3<u32> = vec3<u32>(32, 2, 1);" in result
        assert "var volume: vec3<u32> = vec3<u32>(4, 8, 16);" in result
        assert "// Kernel launch: kernel<<<grid, block>>>()" in result
        assert " = {};" not in result
        assert " = {16};" not in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_constructor_style_vector_declaration_conversion(self):
        code = """
        hipTextureObject_t globalTex;
        hipSurfaceObject_t globalSurf;

        void launch(hipTextureObject_t paramTex, hipSurfaceObject_t paramVolume) {
            dim3 grid(16, 8, 1);
            dim3 block(32);
            float3 v(1.0f, 2.0f, 3.0f);
            double2 d = make_double2(1.0, 2.0);
            uint4 ids = make_uint4(1u, 2u, 3u, 4u);
            uchar2 bytes(1, 2);
            hipTextureObject_t tex;
            hipTextureObject_t textures[2];
            hipTextureObject_t ambiguous;
            hipSurfaceObject_t surf;
            hipSurfaceObject_t lineSurf;
            texture<float4, 1> lineTex;
            texture<float4, 2> legacyTex;
            texture<float4, hipTextureTypeCubemap> cubeTex;
            texture<float4, hipTextureTypeCubemapLayered> cubeLayerTex;
            surface<void, hipSurfaceType1D> lineSurface;
            surface<void, hipSurfaceType1DLayered> lineLayerSurface;
            surface<void, 2> legacySurf;
            surface<void, hipSurfaceType3D> volumeSurface;
            surface<void, hipSurfaceTypeCubemap> cubeSurface;
            surface<void, hipSurfaceTypeCubemapLayered> cubeLayerSurface;
            float2 uv = make_float2(0.25f, 0.75f);
            float3 uvw = make_float3(0.25f, 0.75f, 0.5f);
            int2 pixel = make_int2(1, 2);
            int lineIndex = 3;
            float4 sampled = tex2D<float4>(tex, uv.x, uv.y);
            float4 fetchedLine = tex1Dfetch<float4>(lineTex, lineIndex);
            float4 arraySample = tex2D<float4>(textures[1], uv);
            float4 paramSample = tex2D<float4>(paramTex, uv);
            float4 globalSample = tex2D<float4>(globalTex, uv);
            float4 ambiguous2D = tex2D<float4>(ambiguous, uv);
            float4 ambiguous3D = tex3D<float4>(
                ambiguous,
                uvw.x,
                uvw.y,
                uvw.z
            );
            float4 sampledCoord = tex2D<float4>(tex, uv);
            float4 sampledLod = tex2DLod<float4>(tex, uv.x, uv.y, 1.0f);
            float4 sampledGrad = tex2DGrad<float4>(tex, uv, uv, uv);
            float4 legacySample = tex2D<float4>(legacyTex, uv);
            float4 cubeSample = texCubemap<float4>(
                cubeTex,
                uvw.x,
                uvw.y,
                uvw.z
            );
            float4 cubeLayerSample = texCubemapLayered<float4>(
                cubeLayerTex,
                uvw.x,
                uvw.y,
                uvw.z,
                pixel.x
            );
            float4 loaded = surf2Dread<float4>(
                surf,
                pixel.x * sizeof(float4),
                pixel.y
            );
            float4 legacyLoaded = surf2Dread<float4>(
                legacySurf,
                pixel.x * sizeof(float4),
                pixel.y
            );
            float4 paramLoaded = surf3Dread<float4>(
                paramVolume,
                pixel.x * sizeof(float4),
                pixel.y,
                0
            );
            float4 volumeLoaded = surf3Dread<float4>(
                volumeSurface,
                pixel.x * sizeof(float4),
                pixel.y,
                0
            );
            float4 cubeLoaded = surfCubemapread<float4>(
                cubeSurface,
                pixel.x * sizeof(float4),
                pixel.y,
                0
            );
            float4 cubeLayerLoaded = surfCubemapLayeredread<float4>(
                cubeLayerSurface,
                pixel.x * sizeof(float4),
                pixel.y,
                0,
                0
            );
            float4 lineLoaded;
            float4 lineLayerLoaded;
            float4 loadedByPointer;
            surf1Dread<float4>(
                &lineLoaded,
                lineSurface,
                pixel.x * sizeof(float4)
            );
            surf1Dread<float4>(&lineLoaded, lineSurf, pixel.x * sizeof(float4));
            surf1DLayeredread<float4>(
                &lineLayerLoaded,
                lineLayerSurface,
                pixel.x * sizeof(float4),
                pixel.y
            );
            surf2Dread<float4>(
                &loadedByPointer,
                surf,
                pixel.x * sizeof(float4),
                pixel.y
            );
            surf2Dwrite(loaded, surf, pixel.x * sizeof(float4), pixel.y);
            surf2Dwrite(loaded, globalSurf, pixel.x * sizeof(float4), pixel.y);
            surf1Dwrite(lineLoaded, lineSurface, pixel.x * sizeof(float4));
            surf1DLayeredwrite(
                lineLayerLoaded,
                lineLayerSurface,
                pixel.x * sizeof(float4),
                pixel.y
            );
            surf2Dwrite(
                legacyLoaded,
                legacySurf,
                pixel.x * sizeof(float4),
                pixel.y
            );
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "var globalTex: sampler2D;" in result
        # Surfaces with float4 accesses take the rgba32f format.
        assert "@format(rgba32f) var globalSurf: image2D;" in result
        assert (
            "void launch(sampler2D paramTex, @format(rgba32f) image3D paramVolume)"
            in result
        )
        assert "var grid: vec3<u32> = vec3<u32>(16, 8, 1);" in result
        assert "var block: vec3<u32> = vec3<u32>(32, 1, 1);" in result
        assert "var v: vec3<f32> = vec3<f32>(1.0f, 2.0f, 3.0f);" in result
        assert "var d: vec2<f64> = vec2<f64>(1.0, 2.0);" in result
        assert "var ids: vec4<u32> = vec4<u32>(1u, 2u, 3u, 4u);" in result
        assert "var bytes: vec2<u8> = vec2<u8>(1, 2);" in result
        assert "var tex: sampler2D;" in result
        assert "var textures: array<sampler2D, 2>;" in result
        assert "var ambiguous: sampler;" in result
        assert "var surf: image2D;" in result
        assert "var lineSurf: image1D;" in result
        # tex1Dfetch reads a texture bound to linear memory: a texel buffer.
        assert "var lineTex: samplerBuffer;" in result
        assert "var legacyTex: sampler2D;" in result
        assert "var lineSurface: image1D;" in result
        assert "var lineLayerSurface: image1DArray;" in result
        assert "var legacySurf: image2D;" in result
        assert "var cubeTex: samplerCube;" in result
        assert "var cubeLayerTex: samplerCubeArray;" in result
        assert "var volumeSurface: image3D;" in result
        assert "var cubeSurface: imageCube;" in result
        assert "var cubeLayerSurface: imageCubeArray;" in result
        assert "var sampled: vec4<f32> = texture(tex, vec2<f32>(uv.x, uv.y));" in result
        assert "var fetchedLine: vec4<f32> = texelFetch(lineTex, lineIndex);" in result
        assert "var arraySample: vec4<f32> = texture(textures[1], uv);" in result
        assert "var paramSample: vec4<f32> = texture(paramTex, uv);" in result
        assert "var globalSample: vec4<f32> = texture(globalTex, uv);" in result
        assert "var ambiguous2D: vec4<f32> = texture(ambiguous, uv);" in result
        assert (
            "var ambiguous3D: vec4<f32> = texture("
            "ambiguous, vec3<f32>(uvw.x, uvw.y, uvw.z));" in result
        )
        assert "var sampledCoord: vec4<f32> = texture(tex, uv);" in result
        assert (
            "var sampledLod: vec4<f32> = textureLod("
            "tex, vec2<f32>(uv.x, uv.y), 1.0f);" in result
        )
        assert "var sampledGrad: vec4<f32> = textureGrad(tex, uv, uv, uv);" in result
        assert "var legacySample: vec4<f32> = texture(legacyTex, uv);" in result
        assert (
            "var cubeSample: vec4<f32> = texture("
            "cubeTex, vec3<f32>(uvw.x, uvw.y, uvw.z));" in result
        )
        assert (
            "var cubeLayerSample: vec4<f32> = texture("
            "cubeLayerTex, vec4<f32>(uvw.x, uvw.y, uvw.z, pixel.x));" in result
        )
        assert (
            "var loaded: vec4<f32> = imageLoad(surf, vec2<i32>(pixel.x, pixel.y));"
            in result
        )
        assert (
            "var paramLoaded: vec4<f32> = imageLoad("
            "paramVolume, vec3<i32>(pixel.x, pixel.y, 0));" in result
        )
        assert (
            "var volumeLoaded: vec4<f32> = imageLoad("
            "volumeSurface, vec3<i32>(pixel.x, pixel.y, 0));" in result
        )
        assert (
            "var cubeLoaded: vec4<f32> = imageLoad("
            "cubeSurface, vec3<i32>(pixel.x, pixel.y, 0));" in result
        )
        assert (
            "var cubeLayerLoaded: vec4<f32> = imageLoad("
            "cubeLayerSurface, vec4<i32>(pixel.x, pixel.y, 0, 0));" in result
        )
        assert "lineLoaded = imageLoad(lineSurface, pixel.x);" in result
        assert "lineLoaded = imageLoad(lineSurf, pixel.x);" in result
        assert (
            "lineLayerLoaded = imageLoad("
            "lineLayerSurface, vec2<i32>(pixel.x, pixel.y));" in result
        )
        assert (
            "loadedByPointer = imageLoad(surf, vec2<i32>(pixel.x, pixel.y));" in result
        )
        assert (
            "var legacyLoaded: vec4<f32> = imageLoad("
            "legacySurf, vec2<i32>(pixel.x, pixel.y));" in result
        )
        assert "imageStore(surf, vec2<i32>(pixel.x, pixel.y), loaded);" in result
        assert "imageStore(globalSurf, vec2<i32>(pixel.x, pixel.y), loaded);" in result
        assert "imageStore(lineSurface, pixel.x, lineLoaded);" in result
        assert (
            "imageStore(lineLayerSurface, vec2<i32>(pixel.x, pixel.y), "
            "lineLayerLoaded);" in result
        )
        assert (
            "imageStore(legacySurf, vec2<i32>(pixel.x, pixel.y), legacyLoaded);"
            in result
        )
        assert "tex2D<" not in result
        assert "surf2D" not in result
        assert "surf1D" not in result

    def test_rocm_docs_surface_constant_byte_stride_coordinates_convert(self):
        # Source: ROCm HIP Runtime API Reference, Surface object.
        # URL: https://rocm.docs.amd.com/projects/HIP/en/docs-7.0.2/
        #      reference/hip_runtime_api/modules/memory_management/surface_object.html
        code = """
        void surfaceByteStrideOps(
            hipSurfaceObject_t surf,
            hipSurfaceObject_t vectorSurf,
            surface<void, hipSurfaceType1D> lineSurf,
            int x,
            int y,
            float value,
            float4 vectorValue,
            unsigned int flags
        ) {
            float loaded = surf2Dread<float>(surf, x * 4, y);
            float pointerLoaded;
            surf2Dread<float>(&pointerLoaded, surf, 4 * x, y);
            surf2Dwrite<float>(value, surf, x * 4, y);
            surf1Dwrite<unsigned int>(flags, lineSurf, 4 * x);
            surf2Dwrite<float4>(vectorValue, vectorSurf, x * 16, y);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        # Each surface's declaration carries the format of the texels it is accessed as.
        assert "@format(r32f) image2D surf," in result
        assert "@format(rgba32f) image2D vectorSurf," in result
        assert "@format(r32ui) uimage1D lineSurf," in result
        assert "var loaded: f32 = imageLoad(surf, vec2<i32>(x, y)).x;" in result
        assert "pointerLoaded = imageLoad(surf, vec2<i32>(x, y)).x;" in result
        assert "imageStore(surf, vec2<i32>(x, y), value);" in result
        assert "imageStore(lineSurf, x, flags);" in result
        assert "imageStore(vectorSurf, vec2<i32>(x, y), vectorValue);" in result
        assert "x * 4" not in result
        assert "4 * x" not in result
        assert "x * 16" not in result
        assert "surf2Dread" not in result
        assert "surf2Dwrite" not in result
        assert "surf1Dwrite" not in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_hip_surface_byte_offset_scaled_and_folded(self):
        # #4197: HIP surface x is a byte offset; CrossGL takes a texel coordinate.
        code = """
        struct P { float4 c; };
        extern "C" __global__ void probe(float* outp, hipSurfaceObject_t img, hipSurfaceObject_t img1, int x, int y) {
            P p;
            surf2Dread(&p.c, img, x * 16, y);
            surf2Dwrite(p.c, img, x * 16, y);
            float a;
            surf2Dread(&a, img1, x * 4 + 4, y);
            outp[0] = p.c.x + a;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "@format(rgba32f) image2D img," in result
        assert "@format(r32f) image2D img1," in result
        assert "p.c = imageLoad(img, vec2<i32>(x, y));" in result
        assert "imageStore(img, vec2<i32>(x, y), p.c);" in result
        assert "a = imageLoad(img1, vec2<i32>(x + 1, y)).x;" in result
        assert "surf2Dread" not in result
        assert "surf2Dwrite" not in result

    def test_hip_surface_byte_offset_folding_variants(self):
        # #4197: the offset is divided structurally, keeping every operand as
        # written, so any integer expression that is a multiple of the element
        # size divides, and calls and increments still evaluate exactly once.
        code = """
        __device__ int bump(int v) { return v + 1; }
        extern "C" __global__ void probe(hipSurfaceObject_t img, hipSurfaceObject_t img4, int x, int y, int2 pixel) {
            int off;
            float a = surf2Dread<float>(img, x * sizeof(float), y);
            float b = surf2Dread<float>(img, 4 * x + 8, y);
            float c = surf2Dread<float>(img, (x + 1) * 4, y);
            float d = surf2Dread<float>(img, 8, y);
            float e = surf2Dread<float>(img, x * 8 - 4, y);
            float4 f = surf2Dread<float4>(img4, pixel.x * sizeof(float4), y);
            float g = surf2Dread<float>(img, x * 0x4, y);
            float4 h = surf2Dread<float4>(img4, (blockIdx.x * blockDim.x + threadIdx.x) * sizeof(float4), y);
            float4 i = surf2Dread<float4>(img4, (x + y) * 16, y);
            float4 j = surf2Dread<float4>(img4, x * y * 16, y);
            float k = surf2Dread<float>(img, -x * 4, y);
            float l = surf2Dread<float>(img, (int)(x * 4), y);
            float s = surf2Dread<float>(img, bump(x) * 16 - bump(x) * 16, y);
            float4 t = surf2Dread<float4>(img4, (off = x) * 32, y);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "var a: f32 = imageLoad(img, vec2<i32>(x, y)).x;" in result
        assert "var b: f32 = imageLoad(img, vec2<i32>(x + 2, y)).x;" in result
        assert "var c: f32 = imageLoad(img, vec2<i32>((x + 1), y)).x;" in result
        assert "var d: f32 = imageLoad(img, vec2<i32>(2, y)).x;" in result
        assert "var e: f32 = imageLoad(img, vec2<i32>(x * 2 - 1, y)).x;" in result
        assert "var f: vec4<f32> = imageLoad(img4, vec2<i32>(pixel.x, y));" in result
        assert "var g: f32 = imageLoad(img, vec2<i32>(x, y)).x;" in result
        assert (
            "var h: vec4<f32> = imageLoad(img4, vec2<i32>(gl_GlobalInvocationID.x, y));"
            in result
        )
        assert "var i: vec4<f32> = imageLoad(img4, vec2<i32>((x + y), y));" in result
        assert "var j: vec4<f32> = imageLoad(img4, vec2<i32>((x * y), y));" in result
        assert "var k: f32 = imageLoad(img, vec2<i32>((-x), y)).x;" in result
        assert "var l: f32 = imageLoad(img, vec2<i32>(x, y)).x;" in result
        assert (
            "var s: f32 = imageLoad(img, vec2<i32>(bump(x) * 4 - bump(x) * 4, y)).x;"
            in result
        )
        assert (
            "var t: vec4<f32> = imageLoad(img4, vec2<i32>((off = x) * 2, y));" in result
        )

    def test_hip_surface_template_element_is_refused(self):
        # `x * sizeof(T)` is a multiple of the element size whatever `T` is, but a template element type gives
        # the surface no single texel format, so the access is refused instead of reading a four-component
        # texel as a `T`.
        code = """
        template <typename T> __device__ T load(hipSurfaceObject_t img, int x, int y) { return surf2Dread<T>(img, x * sizeof(T), y); }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        with pytest.raises(
            HipImportRefused, match="T is not a value type a surface holds"
        ):
            HipToCrossGLConverter().generate(ast)

    def test_hip_surface_write_value_type_from_member_and_array(self):
        # #4197: the write element type comes from the value, including member
        # and array accesses.
        code = """
        struct P { float4 c; float v; };
        struct Box { P p; };
        extern "C" __global__ void probe(float* arr, hipSurfaceObject_t img, hipSurfaceObject_t img4, hipSurfaceObject_t bytes, int x, int y, P p, Box box, float4 v) {
            surf2Dwrite(arr[3], img, x * 4, y);
            surf2Dwrite(p.v, img, x * 4, y);
            surf2Dwrite(box.p.c, img4, x * 16, y);
            surf2Dwrite(v.x, img, x * 4, y);
            surf2Dwrite(make_uchar4(1, 2, 3, 4), bytes, x * 4, y);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "@format(r32f) image2D img," in result
        assert "@format(rgba32f) image2D img4," in result
        assert "@format(rgba8ui) uimage2D bytes," in result
        assert "imageStore(img, vec2<i32>(x, y), arr[3]);" in result
        assert "imageStore(img, vec2<i32>(x, y), p.v);" in result
        assert "imageStore(img4, vec2<i32>(x, y), box.p.c);" in result
        assert "imageStore(img, vec2<i32>(x, y), v.x);" in result
        # An 8-bit unsigned texel is stored as the four-component unsigned value of an rgba8ui image.
        assert (
            "imageStore(bytes, vec2<i32>(x, y), vec4<u32>(vec4<u8>(1, 2, 3, 4)));"
            in result
        )
        assert "surf2Dwrite" not in result

    def test_hip_surface_byte_offset_unproven_is_refused(self):
        # #4197: an offset that cannot be shown to be a multiple of the element
        # size is refused instead of being passed through as a texel coordinate.
        cases = [
            # Coefficient is not a multiple of the 4-byte element size.
            (
                "float a = surf2Dread<float>(img, x * 3, y);",
                "not provably a multiple",
            ),
            # A bare variable cannot be shown to be a multiple.
            (
                "float a = surf2Dread<float>(img, x, y);",
                "not provably a multiple",
            ),
            # The constant term is not a multiple of the element size.
            (
                "float a = surf2Dread<float>(img, x * 4 + 2, y);",
                "not provably a multiple",
            ),
            # sizeof(float) is not a multiple of the 16-byte float4 element.
            (
                "float4 a = surf2Dread<float4>(img, x * sizeof(float), y);",
                "not provably a multiple",
            ),
        ]
        for statement, pattern in cases:
            code = f"""
            extern "C" __global__ void probe(hipSurfaceObject_t img, int x, int y) {{
                {statement}
            }}
            """
            lexer = HipLexer(code)
            tokens = lexer.tokenize()
            parser = HipParser(tokens)
            ast = parser.parse()

            with pytest.raises(HipSurfaceByteOffsetError, match=pattern) as error:
                HipToCrossGLConverter().generate(ast)
            assert (
                error.value.code == "project.translate.hip-surface-byte-offset-unproven"
            )

        # Without a known element type neither the texel format nor the byte
        # stride of x is known: a value read without a template argument, a
        # write whose value type cannot be inferred, and a template element.
        unknown = [
            ("float a = surf2Dread(img, x * 4, y);", "type of the value it reads"),
            ("surf2Dwrite(someCall(), img, x * 16, y);", "type of the value it reads"),
        ]
        for statement, pattern in unknown:
            code = f"""
            extern "C" __global__ void probe(hipSurfaceObject_t img, int x, int y) {{
                {statement}
            }}
            """
            ast = HipParser(HipLexer(code).tokenize()).parse()
            with pytest.raises(HipImportRefused, match=pattern):
                HipToCrossGLConverter().generate(ast)
        code = """
        template <typename T> __device__ T load(hipSurfaceObject_t img, int x, int y) { return surf2Dread<T>(img, 16, y); }
        """
        ast = HipParser(HipLexer(code).tokenize()).parse()
        with pytest.raises(
            HipImportRefused, match="T is not a value type a surface holds"
        ):
            HipToCrossGLConverter().generate(ast)

    def test_hip_texture_gather_helpers_convert(self):
        code = """
        void gatherOps(
            texture<float4, hipTextureType2D> tex,
            hipTextureObject_t objectTex,
            bool* resident,
            float2 uv
        ) {
            float4 gathered = tex2Dgather<float4>(tex, uv.x, uv.y);
            float4 gatheredComponent = tex2Dgather<float4>(
                tex,
                uv.x,
                uv.y,
                2
            );
            float4 gatheredObject = tex2Dgather<float4>(
                objectTex,
                uv.x,
                uv.y,
                1
            );
            float4 sparseGather = tex2Dgather<float4>(
                objectTex,
                uv.x,
                uv.y,
                resident,
                3
            );
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result, message = hip_import_partial_output(
            HipToCrossGLConverter().generate, ast
        )

        assert "sampler2D tex" in result
        assert "sampler2D objectTex" in result
        assert (
            "var gathered: vec4<f32> = textureGather("
            "tex, vec2<f32>(uv.x, uv.y));" in result
        )
        assert (
            "var gatheredComponent: vec4<f32> = textureGather("
            "tex, vec2<f32>(uv.x, uv.y), 2);" in result
        )
        assert (
            "var gatheredObject: vec4<f32> = textureGather("
            "objectTex, vec2<f32>(uv.x, uv.y), 1);" in result
        )
        assert "HIP texture.tex2Dgather sparse residency" in message
        assert "tex2Dgather<float4>(" not in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_hip_sparse_texture_fetch_helpers_emit_diagnostics(self):
        code = """
        void sparseTextureOps(
            hipTextureObject_t lineTex,
            hipTextureObject_t tex,
            hipTextureObject_t volumeTex,
            hipTextureObject_t layerTex,
            bool* resident,
            float x,
            float2 uv,
            float3 uvw,
            int layer,
            float lod
        ) {
            float4 sparseFetched = tex1Dfetch<float4>(lineTex, 3, resident);
            float4 sparseLine = tex1D<float4>(lineTex, x, resident);
            float4 sparseSample = tex2D<float4>(tex, uv.x, uv.y, resident);
            float4 sparseLod = tex2DLod<float4>(tex, uv.x, uv.y, lod, resident);
            float4 sparseGrad = tex2DGrad<float4>(
                tex,
                uv.x,
                uv.y,
                uv,
                uv,
                resident
            );
            float4 sparseVolume = tex3D<float4>(
                volumeTex,
                uvw.x,
                uvw.y,
                uvw.z,
                resident
            );
            float4 sparseLayer = tex2DLayered<float4>(
                layerTex,
                uv.x,
                uv.y,
                layer,
                resident
            );
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result, message = hip_import_partial_output(
            HipToCrossGLConverter().generate, ast
        )

        # lineTex is read both as a texel buffer (tex1Dfetch) and as a 1D texture (tex1D), so it takes no shape.
        assert "sampler lineTex" in result
        assert "sampler2D tex" in result
        assert "sampler3D volumeTex" in result
        assert "sampler2DArray layerTex" in result
        for name, helper in (
            ("sparseFetched", "tex1Dfetch"),
            ("sparseLine", "tex1D"),
            ("sparseSample", "tex2D"),
            ("sparseLod", "tex2DLod"),
            ("sparseGrad", "tex2DGrad"),
            ("sparseVolume", "tex3D"),
            ("sparseLayer", "tex2DLayered"),
        ):
            assert f"HIP texture.{helper} sparse residency" in message
            assert f"{helper}<float4>(" not in result

    def test_hip_sparse_texture_layered_cube_helpers_emit_diagnostics(self):
        code = """
        void sparseTextureFamilyOps(
            hipTextureObject_t lineLayerTex,
            hipTextureObject_t volumeTex,
            hipTextureObject_t cubeTex,
            hipTextureObject_t cubeLayerTex,
            bool* resident,
            float x,
            float dx,
            float dy,
            float3 uvw,
            float3 dPdx,
            float3 dPdy,
            int layer,
            float lod
        ) {
            float4 sparse1DLayer = tex1DLayered<float4>(
                lineLayerTex,
                x,
                layer,
                resident
            );
            float4 sparse1DLayerLod = tex1DLayeredLod<float4>(
                lineLayerTex,
                x,
                layer,
                lod,
                resident
            );
            float4 sparse1DLayerGrad = tex1DLayeredGrad<float4>(
                lineLayerTex,
                x,
                layer,
                dx,
                dy,
                resident
            );
            float4 sparse3DLod = tex3DLod<float4>(
                volumeTex,
                uvw.x,
                uvw.y,
                uvw.z,
                lod,
                resident
            );
            float4 sparse3DGrad = tex3DGrad<float4>(
                volumeTex,
                uvw.x,
                uvw.y,
                uvw.z,
                dPdx,
                dPdy,
                resident
            );
            float4 sparseCube = texCubemap<float4>(
                cubeTex,
                uvw.x,
                uvw.y,
                uvw.z,
                resident
            );
            float4 sparseCubeLod = texCubemapLod<float4>(
                cubeTex,
                uvw.x,
                uvw.y,
                uvw.z,
                lod,
                resident
            );
            float4 sparseCubeGrad = texCubemapGrad<float4>(
                cubeTex,
                uvw.x,
                uvw.y,
                uvw.z,
                dPdx,
                dPdy,
                resident
            );
            float4 sparseCubeLayer = texCubemapLayered<float4>(
                cubeLayerTex,
                uvw.x,
                uvw.y,
                uvw.z,
                layer,
                resident
            );
            float4 sparseCubeLayerLod = texCubemapLayeredLod<float4>(
                cubeLayerTex,
                uvw.x,
                uvw.y,
                uvw.z,
                layer,
                lod,
                resident
            );
            float4 sparseCubeLayerGrad = texCubemapLayeredGrad<float4>(
                cubeLayerTex,
                uvw.x,
                uvw.y,
                uvw.z,
                layer,
                dPdx,
                dPdy,
                resident
            );
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result, message = hip_import_partial_output(
            HipToCrossGLConverter().generate, ast
        )

        assert "sampler1DArray lineLayerTex" in result
        assert "sampler3D volumeTex" in result
        assert "samplerCube cubeTex" in result
        assert "samplerCubeArray cubeLayerTex" in result
        for name, helper in (
            ("sparse1DLayer", "tex1DLayered"),
            ("sparse1DLayerLod", "tex1DLayeredLod"),
            ("sparse1DLayerGrad", "tex1DLayeredGrad"),
            ("sparse3DLod", "tex3DLod"),
            ("sparse3DGrad", "tex3DGrad"),
            ("sparseCube", "texCubemap"),
            ("sparseCubeLod", "texCubemapLod"),
            ("sparseCubeGrad", "texCubemapGrad"),
            ("sparseCubeLayer", "texCubemapLayered"),
            ("sparseCubeLayerLod", "texCubemapLayeredLod"),
            ("sparseCubeLayerGrad", "texCubemapLayeredGrad"),
        ):
            assert f"HIP texture.{helper} sparse residency" in message
            assert f"{helper}<float4>(" not in result

    def test_hip_texture_scalar_coordinates_emit_rank_diagnostics(self):
        code = """
        void textureCoordinateRankOps(
            hipTextureObject_t lineLayerTex,
            hipTextureObject_t layerTex,
            hipTextureObject_t cubeTex,
            hipTextureObject_t cubeLayerTex,
            float x,
            float2 uv,
            float3 uvw,
            float4 uvwl,
            float lod,
            float3 dPdx,
            float3 dPdy,
            float4 d4Pdx,
            float4 d4Pdy
        ) {
            float4 badLineLayer = tex1DLayered<float4>(lineLayerTex, x);
            float4 badLayerGrad = tex2DLayeredGrad<float4>(
                layerTex,
                uv,
                dPdx,
                dPdy
            );
            float4 badCube = texCubemap<float4>(cubeTex, x);
            float4 badCubeLayerLod = texCubemapLayeredLod<float4>(
                cubeLayerTex,
                uvw,
                lod
            );
            float4 goodLineLayer = tex1DLayered<float4>(lineLayerTex, uv);
            float4 goodLayerGrad = tex2DLayeredGrad<float4>(
                layerTex,
                uvw,
                dPdx,
                dPdy
            );
            float4 goodCube = texCubemap<float4>(cubeTex, uvw);
            float4 goodCubeLayerLod = texCubemapLayeredLod<float4>(
                cubeLayerTex,
                uvwl,
                lod
            );
            float4 goodCubeLayerGrad = texCubemapLayeredGrad<float4>(
                cubeLayerTex,
                uvwl,
                d4Pdx,
                d4Pdy
            );
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result, message = hip_import_partial_output(
            HipToCrossGLConverter().generate, ast
        )

        assert "sampler1DArray lineLayerTex" in result
        assert "sampler2DArray layerTex" in result
        assert "samplerCube cubeTex" in result
        assert "samplerCubeArray cubeLayerTex" in result
        for name, helper in (
            ("badLineLayer", "tex1DLayered"),
            ("badLayerGrad", "tex2DLayeredGrad"),
            ("badCube", "texCubemap"),
            ("badCubeLayerLod", "texCubemapLayeredLod"),
        ):
            assert f"HIP texture.{helper} coordinate rank mismatch" in message

        assert "texture(lineLayerTex, x)" not in result
        assert "textureGrad(layerTex, uv, dPdx, dPdy)" not in result
        assert "texture(cubeTex, x)" not in result
        assert "textureLod(cubeLayerTex, uvw, lod)" not in result
        assert "var goodLineLayer: vec4<f32> = texture(lineLayerTex, uv);" in result
        assert (
            "var goodLayerGrad: vec4<f32> = textureGrad("
            "layerTex, uvw, dPdx, dPdy);" in result
        )
        assert "var goodCube: vec4<f32> = texture(cubeTex, uvw);" in result
        assert (
            "var goodCubeLayerLod: vec4<f32> = textureLod("
            "cubeLayerTex, uvwl, lod);" in result
        )
        assert (
            "var goodCubeLayerGrad: vec4<f32> = textureGrad("
            "cubeLayerTex, uvwl, d4Pdx, d4Pdy);" in result
        )

    def test_hip_surface_malformed_coordinates_emit_rank_diagnostics(self):
        code = """
        void surfaceCoordinateRankOps(
            hipSurfaceObject_t lineLayerSurface,
            hipSurfaceObject_t layerSurface,
            hipSurfaceObject_t cubeSurface,
            hipSurfaceObject_t cubeLayerSurface,
            int x,
            int y,
            int layer,
            int face,
            int2 pixel,
            int3 xyz,
            float4 value
        ) {
            float4 badLineLayer = surf1DLayeredread<float4>(
                lineLayerSurface,
                x * sizeof(float4)
            );
            float4 badCubeVector = surfCubemapread<float4>(
                cubeSurface,
                pixel,
                face
            );
            float4 badCubeLayerVector = surfCubemapLayeredread<float4>(
                cubeLayerSurface,
                xyz,
                face,
                layer,
                0
            );
            float4 badLayerByPointer;
            surf2DLayeredread<float4>(
                &badLayerByPointer,
                layerSurface,
                pixel,
                layer
            );
            surf2DLayeredwrite(value, layerSurface, pixel, layer);
            surfCubemapLayeredwrite(
                value,
                cubeLayerSurface,
                xyz,
                face,
                layer,
                0
            );
            float4 goodLineLayer = surf1DLayeredread<float4>(
                lineLayerSurface,
                x * sizeof(float4),
                layer
            );
            float4 goodCube = surfCubemapread<float4>(
                cubeSurface,
                x * sizeof(float4),
                y,
                face
            );
            surf2DLayeredwrite(
                value,
                layerSurface,
                x * sizeof(float4),
                y,
                layer
            );
            surfCubemapLayeredwrite(
                value,
                cubeLayerSurface,
                x * sizeof(float4),
                y,
                face,
                layer
            );
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result, message = hip_import_partial_output(
            HipToCrossGLConverter().generate, ast
        )

        assert "image1DArray lineLayerSurface" in result
        assert "image2DArray layerSurface" in result
        assert "imageCube cubeSurface" in result
        assert "imageCubeArray cubeLayerSurface" in result
        for name, helper in (
            ("badLineLayer", "surf1DLayeredread"),
            ("badCubeVector", "surfCubemapread"),
            ("badCubeLayerVector", "surfCubemapLayeredread"),
        ):
            assert f"HIP surface.{helper} coordinate shape mismatch" in message

        assert "HIP surface.surf2DLayeredread coordinate shape mismatch" in message
        for helper in ("surf2DLayeredwrite", "surfCubemapLayeredwrite"):
            assert f"HIP surface.{helper} coordinate shape mismatch" in message

        assert "imageLoad(cubeSurface, vec3<i32>(pixel, face" not in result
        assert (
            "imageLoad(cubeLayerSurface, vec4<i32>(xyz, face, layer, 0))" not in result
        )
        assert "imageStore(layerSurface, vec3<i32>(pixel, layer), value)" not in result
        assert (
            "imageStore(cubeLayerSurface, vec4<i32>(xyz, face, layer, 0), value)"
            not in result
        )
        assert (
            "var goodLineLayer: vec4<f32> = imageLoad("
            "lineLayerSurface, vec2<i32>(x, layer));"
        ) in result
        assert (
            "var goodCube: vec4<f32> = imageLoad("
            "cubeSurface, vec3<i32>(x, y, face));"
        ) in result
        assert "imageStore(layerSurface, vec3<i32>(x, y, layer), value);" in result
        assert (
            "imageStore(cubeLayerSurface, vec4<i32>(x, y, face, layer), value);"
            in result
        )

    def test_kernel_launch_conversion(self):
        code = """
        void host(float* data, int stream) {
            dim3 grid(16);
            dim3 block(32);
            kernel<<<grid, block, 128, stream>>>(data, 1);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "// Kernel launch: kernel<<<grid, block, 128, stream>>>()" in result
        assert "// Arguments: data, 1" in result

    def test_kernel_launch_arguments_can_start_on_next_line_conversion(self):
        code = """
        void host(float* data) {
            kernel<<<dim3(4), dim3(64), 0, hipStreamDefault>>>
                (data);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert (
            "// Kernel launch: kernel<<<vec3<u32>(4, 1, 1), "
            "vec3<u32>(64, 1, 1), "
            "0, hipStreamDefault>>>()"
        ) in result
        assert "// Arguments: data" in result

    def test_templated_kernel_launch_conversion(self):
        code = """
        template <typename T>
        __global__ void scale(T* data, T factor) {
            data[threadIdx.x] *= factor;
        }

        void host(float* data) {
            scale<float><<<dim3(1), dim3(32)>>>(data, 2.0f);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert (
            "// Kernel launch: scale_float<<<vec3<u32>(1, 1, 1), "
            "vec3<u32>(32, 1, 1)>>>()" in result
        )
        assert "// Arguments: data, 2.0f" in result

    def test_public_rocm_reduction_hip_kernel_name_direct_launch_conversion(self):
        code = """
        template<typename T, typename F>
        void launch(T* front,
                    T* back,
                    F kernel_op,
                    T zero_elem,
                    std::size_t curr,
                    std::size_t factor) {
            HIP_KERNEL_NAME(
                kernel<T, F>)<<<dim3(new_size(factor, curr)),
                                dim3(block_size),
                                factor * sizeof(T),
                                hipStreamDefault>>>(front,
                                                    back,
                                                    kernel_op,
                                                    zero_elem,
                                                    curr);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert (
            "// Kernel launch: kernel<T, F><<<vec3<u32>(new_size(factor, curr), "
            "1, 1), vec3<u32>(block_size, 1, 1), "
            "(factor * sizeof(T)), hipStreamDefault>>>()" in result
        )
        assert "// Arguments: front, back, kernel_op, zero_elem, curr" in result
        assert "HIP_KERNEL_NAME" not in result

    def test_braced_dim3_kernel_launch_conversion(self):
        code = """
        __global__ void kernel() {
        }

        void host() {
            kernel<<<dim3{1, 1, 1}, dim3{32, 1, 1}>>>();
            auto block = dim3{64, 1, 1};
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert (
            "// Kernel launch: kernel<<<vec3<u32>(1, 1, 1), " "vec3<u32>(32, 1, 1)>>>()"
        ) in result
        assert "var block: auto = vec3<u32>(64, 1, 1);" in result

    def test_computed_kernel_launch_config_conversion(self):
        code = """
        void host(float* data, int n, int stream) {
            int blockSize = 128;
            kernel<<<(n + blockSize - 1) / blockSize,
                     blockSize,
                     sizeof(float) * blockSize,
                     stream>>>(data, n);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert (
            "// Kernel launch: kernel<<<(((n + blockSize) - 1) / blockSize), "
            "blockSize, (4 * blockSize), stream>>>()"
        ) in result
        assert "// Arguments: data, n" in result

    def test_hip_launch_kernel_ggl_conversion(self):
        code = """
        void host(float* data, int n) {
            dim3 grid(16);
            dim3 block(32);
            void* packedArgs[] = { &data, &n };
            hipLaunchKernelGGL(kernel, grid, block, 0, 0, packedArgs);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "var packedArgs: array<ptr<void>, 2> = {(&data), (&n)};" in result
        assert "// Kernel launch: kernel<<<grid, block, 0, 0>>>()" in result
        assert "// Arguments: data, n" in result
        assert "hipLaunchKernelGGL" not in result

    def test_hip_launch_kernel_api_conversion(self):
        code = """
        void host(float* data, int n, int stream) {
            dim3 grid(16);
            dim3 block(32);
            void** packedArgs = (void*[]){ &data, &n };
            hipLaunchKernel((const void*)kernel, grid, block, packedArgs, 0, stream);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "// Kernel launch: kernel<<<grid, block, 0, stream>>>()" in result
        assert "// Arguments: data, n" in result
        assert "hipLaunchKernel(" not in result

    def test_hip_runtime_launch_support_api_conversion(self):
        code = """
        void host(void* kernel, hipFunction_t function, hipStream_t stream, void** args, const hipLaunchConfig_t* config, const HIP_LAUNCH_CONFIG* driverConfig) {
            dim3 grid(16);
            dim3 block(32);
            dim3 outGrid;
            dim3 outBlock;
            size_t sharedMem;
            hipStream_t outStream;
            hipEvent_t startEvent;
            hipEvent_t stopEvent;
            hipLaunchParams* launchParams;
            int value = 7;
            size_t offset = 0;

            hipConfigureCall(grid, block, 0, stream);
            __hipPushCallConfiguration(grid, block, 0, stream);
            __hipPopCallConfiguration(&outGrid, &outBlock, &sharedMem, &outStream);
            hipSetupArgument(&value, sizeof(value), offset);
            hipLaunchByPtr(kernel);
            hipLaunchKernelExC(config, kernel, args);
            hipDrvLaunchKernelEx(driverConfig, function, args, NULL);
            hipExtLaunchKernel(
                (const void*)kernel, grid, block, args, 0, stream, startEvent,
                stopEvent, hipExtAnyOrderLaunch
            );
            hipExtLaunchKernelGGL(
                kernel, grid, block, 0, stream, startEvent, stopEvent,
                hipExtAnyOrderLaunch, kernel, args
            );
            hipExtLaunchMultiKernelMultiDevice(launchParams, 2, hipExtAnyOrderLaunch);
            hipExtModuleLaunchKernel(
                function, 512, 1, 1, 64, 1, 1, 0, stream, args, NULL, startEvent,
                stopEvent, hipExtAnyOrderLaunch
            );

            hipError_t err = hipConfigureCall(grid, block, 0, stream);
            err = __hipPushCallConfiguration(grid, block, 0, stream);
            err = __hipPopCallConfiguration(
                &outGrid, &outBlock, &sharedMem, &outStream
            );
            err = hipSetupArgument(&value, sizeof(value), offset);
            err = hipLaunchByPtr(kernel);
            err = hipLaunchKernelExC(config, kernel, args);
            err = hipDrvLaunchKernelEx(driverConfig, function, args, NULL);
            err = hipExtLaunchKernel(
                (const void*)kernel, grid, block, args, 0, stream, startEvent,
                stopEvent, hipExtAnyOrderLaunch
            );
            err = hipExtLaunchMultiKernelMultiDevice(
                launchParams, 2, hipExtAnyOrderLaunch
            );
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert (
            result.count(
                "// HIP configure call: grid: grid, block: block, "
                "shared memory: 0, stream: stream"
            )
            == 2
        )
        assert (
            result.count(
                "// HIP push call configuration: grid: grid, block: block, "
                "shared memory: 0, stream: stream"
            )
            == 2
        )
        assert (
            result.count(
                "// HIP pop call configuration: grid output: outGrid, "
                "block output: outBlock, shared memory output: sharedMem, "
                "stream output: outStream"
            )
            == 2
        )
        assert (
            result.count(
                "// HIP setup kernel argument: value: (&value), "
                "bytes: 4, offset: offset"
            )
            == 2
        )
        assert result.count("// HIP launch by pointer: function: kernel") == 2
        assert (
            result.count(
                "// HIP launch kernel ex: config: config, function: kernel, "
                "args: args"
            )
            == 2
        )
        assert (
            result.count(
                "// HIP driver launch kernel ex: config: driverConfig, "
                "function: function, params: args, extra: nullptr"
            )
            == 2
        )
        assert (
            result.count(
                "// HIP extended kernel launch: function: kernel, grid: grid, "
                "block: block, args: args, shared memory: 0, stream: stream, "
                "start event: startEvent, stop event: stopEvent, "
                "flags: hipExtAnyOrderLaunch"
            )
            == 2
        )
        assert (
            "// HIP extended kernel launch GGL: function: kernel, grid: grid, "
            "block: block, shared memory: 0, stream: stream, "
            "start event: startEvent, stop event: stopEvent, "
            "flags: hipExtAnyOrderLaunch, args: kernel, args"
        ) in result
        assert (
            result.count(
                "// HIP extended multi-kernel multi-device launch: "
                "params: launchParams, devices: 2, flags: hipExtAnyOrderLaunch"
            )
            == 2
        )
        assert (
            "// HIP extended module launch kernel: function: function, "
            "global work size: (512, 1, 1), local work size: (64, 1, 1), "
            "shared memory: 0, stream: stream, params: args, extra: nullptr, "
            "start event: startEvent, stop event: stopEvent, "
            "flags: hipExtAnyOrderLaunch"
        ) in result
        assert "var err: hipError_t = hipSuccess;" in result
        assert "err = hipSuccess;" in result

        for function_name in [
            "hipConfigureCall",
            "__hipPushCallConfiguration",
            "__hipPopCallConfiguration",
            "hipSetupArgument",
            "hipLaunchByPtr",
            "hipLaunchKernelExC",
            "hipDrvLaunchKernelEx",
            "hipExtLaunchKernel",
            "hipExtLaunchKernelGGL",
            "hipExtLaunchMultiKernelMultiDevice",
            "hipExtModuleLaunchKernel",
        ]:
            assert f"{function_name}(" not in result

    def test_hip_runtime_handle_launch_array_outputs_clear_stale_metadata(self):
        code = """
        struct LaunchOutputs {
            dim3 grid;
            dim3 block;
            size_t shared;
            hipStream_t stream;
            void* rangeHandle;
        };

        void queryRuntimeOutputTargets(
            hipDeviceptr_t devicePtr,
            size_t bytes,
            void** handles,
            dim3* grids,
            dim3* blocks,
            size_t* sharedMem,
            hipStream_t* streams,
            LaunchOutputs* holder,
            void** ptrs,
            int* values
        ) {
            size_t staleSize = 0;

            hipMemGetAddressRange((void**)&handles, &staleSize, devicePtr);
            hipMemGetHandleForAddressRange(
                &handles[0],
                devicePtr,
                bytes,
                hipMemRangeHandleTypeDmaBuf,
                0
            );
            ptrs[0] = handles[0];

            hipMemGetAddressRange((void**)&grids, &staleSize, devicePtr);
            hipMemGetAddressRange((void**)&blocks, &staleSize, devicePtr);
            hipMemGetAddressRange((void**)&sharedMem, &staleSize, devicePtr);
            hipMemGetAddressRange((void**)&streams, &staleSize, devicePtr);
            __hipPopCallConfiguration(
                &grids[0],
                &blocks[0],
                &sharedMem[0],
                &streams[0]
            );
            values[0] = sharedMem[0];
            ptrs[1] = streams[0];

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipMemGetHandleForAddressRange(
                &holder->rangeHandle,
                devicePtr,
                bytes,
                hipMemRangeHandleTypeDmaBuf,
                0
            );
            ptrs[2] = holder->rangeHandle;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            __hipPopCallConfiguration(
                &holder->grid,
                &holder->block,
                &holder->shared,
                &holder->stream
            );
            values[1] = holder->shared;
            ptrs[3] = holder->stream;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "// HIP memory get handle for address range: output: handles[0], "
            "device pointer: devicePtr, bytes: bytes, "
            "handle type: hipMemRangeHandleTypeDmaBuf, flags: 0"
        ) in result
        assert (
            "// HIP pop call configuration: grid output: grids[0], "
            "block output: blocks[0], shared memory output: sharedMem[0], "
            "stream output: streams[0]"
        ) in result
        assert (
            "// HIP memory get handle for address range: output: "
            "holder->rangeHandle, device pointer: devicePtr, bytes: bytes, "
            "handle type: hipMemRangeHandleTypeDmaBuf, flags: 0"
        ) in result
        assert (
            "// HIP pop call configuration: grid output: holder->grid, "
            "block output: holder->block, shared memory output: holder->shared, "
            "stream output: holder->stream"
        ) in result
        assert "ptrs[0] = handles[0];" in result
        assert "values[0] = sharedMem[0];" in result
        assert "ptrs[1] = streams[0];" in result
        assert "ptrs[2] = holder->rangeHandle;" in result
        assert "values[1] = holder->shared;" in result
        assert "ptrs[3] = holder->stream;" in result
        assert "memory.addressRange.base(devicePtr)" not in result

    def test_user_defined_hip_launch_kernel_call_is_not_kernel_launch(self):
        code = """
        void hipLaunchKernel(float* out, int grid, int block, void* args, int shared, int stream) {
            return;
        }

        void host(float* out, int grid, int block, void* args) {
            hipLaunchKernel(out, grid, block, args, 0, 0);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert (
            "void hipLaunchKernel(ptr<f32> out, i32 grid, i32 block, "
            "ptr<void> args, i32 shared, i32 stream)"
        ) in result
        assert "hipLaunchKernel(out, grid, block, args, 0, 0);" in result
        assert "// Kernel launch: out<<<grid, block, 0, 0>>>()" not in result

    def test_user_defined_hip_launch_kernel_ggl_call_is_not_kernel_launch(self):
        code = """
        void hipLaunchKernelGGL(float* out, int grid, int block, int shared, int stream) {
            return;
        }

        void host(float* out, int grid, int block) {
            hipLaunchKernelGGL(out, grid, block, 0, 0);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert (
            "void hipLaunchKernelGGL(ptr<f32> out, i32 grid, i32 block, "
            "i32 shared, i32 stream)"
        ) in result
        assert "hipLaunchKernelGGL(out, grid, block, 0, 0);" in result
        assert "// Kernel launch: out<<<grid, block, 0, 0>>>()" not in result

    def test_user_defined_hip_launch_kernel_ggl_declared_later_is_not_kernel_launch(
        self,
    ):
        """Test later user-defined hipLaunchKernelGGL shadows launch lowering."""
        code = """
        void host(float* out, int grid, int block) {
            hipLaunchKernelGGL(out, grid, block, 0, 0);
        }

        void hipLaunchKernelGGL(float* out, int grid, int block, int shared, int stream) {
            return;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert (
            "void hipLaunchKernelGGL(ptr<f32> out, i32 grid, i32 block, "
            "i32 shared, i32 stream)"
        ) in result
        assert "hipLaunchKernelGGL(out, grid, block, 0, 0);" in result
        assert "// Kernel launch: out<<<grid, block, 0, 0>>>()" not in result

    def test_templated_hip_launch_kernel_ggl_conversion(self):
        code = """
        template <typename T>
        __global__ void scale(T* data, T factor) {
            data[threadIdx.x] *= factor;
        }

        void host(float* data) {
            hipLaunchKernelGGL(
                scale<float>, dim3(1), dim3(32), 0, 0, data, 2.0f
            );
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert (
            "// Kernel launch: scale_float<<<vec3<u32>(1, 1, 1), "
            "vec3<u32>(32, 1, 1), 0, 0>>>()" in result
        )
        assert "// Arguments: data, 2.0f" in result
        assert "hipLaunchKernelGGL" not in result

    def test_rocm_rocprim_hip_kernel_name_ggl_conversion(self):
        # Reduced from ROCm/rocPRIM commit
        # 14cd5e3c27a4b9ae7d510823a450723a03985ac0,
        # example/example_temporary_storage.cpp.
        code = """
        void host(float* device_input, float* device_output) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(example_union_storage_types<block_size, items_per_thread, int>),
                dim3(grid_size), dim3(block_size),
                0, 0,
                device_input, device_output
            );
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert (
            "// Kernel launch: "
            "example_union_storage_types<block_size, items_per_thread, int>"
            "<<<vec3<u32>(grid_size, 1, 1), "
            "vec3<u32>(block_size, 1, 1), 0, 0>>>()" in result
        )
        assert "// Arguments: device_input, device_output" in result
        assert "HIP_KERNEL_NAME" not in result

    def test_hip_launch_kernel_casted_packed_args_conversion(self):
        code = """
        void host(float* data, int n, int stream) {
            dim3 grid(16);
            dim3 block(32);
            void** packedArgs = { &data, &n };
            hipLaunchKernelGGL(kernel, grid, block, 0, stream, (void**)packedArgs);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "var packedArgs: ptr<ptr<void>> = {(&data), (&n)};" in result
        assert "// Kernel launch: kernel<<<grid, block, 0, stream>>>()" in result
        assert "// Arguments: data, n" in result
        assert "ptr<ptr<void>>(packedArgs)" not in result

    def test_hip_launch_kernel_compound_literal_args_conversion(self):
        code = """
        void host(float* data, int n, int stream) {
            dim3 grid(16);
            dim3 block(32);
            hipLaunchKernelGGL(kernel, grid, block, 0, stream,
                               (void*[]){ &data, &n });
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "// Kernel launch: kernel<<<grid, block, 0, stream>>>()" in result
        assert "// Arguments: data, n" in result
        assert "array<ptr<void>>({(&data), (&n)})" not in result

    def test_compound_literal_packed_args_declaration_conversion(self):
        code = """
        void host(float* data, int n, int stream) {
            dim3 grid(16);
            dim3 block(32);
            void** packedArgs = (void*[]){ &data, &n };
            hipLaunchKernelGGL(kernel, grid, block, 0, stream, packedArgs);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert (
            "var packedArgs: ptr<ptr<void>> = array<ptr<void>>({(&data), (&n)});"
            in result
        )
        assert "// Arguments: data, n" in result

    def test_initializer_arrays_do_not_expand_as_launch_args(self):
        code = """
        void host() {
            dim3 grid(16);
            dim3 block(32);
            float values[2] = {1.0f, 2.0f};
            kernel<<<grid, block>>>(values);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "var values: array<f32, 2> = {1.0f, 2.0f};" in result
        assert "// Arguments: values" in result
        assert "// Arguments: 1.0f, 2.0f" not in result

    def test_hip_runtime_memory_api_conversion(self):
        code = """
        void host(float* h, int n) {
            float* d;
            float* d2;
            size_t pitch;
            size_t freeMem;
            size_t totalMem;
            size_t ptrSize;
            size_t granularity;
            float symbol;
            hipStream_t stream;
            unsigned int flags;
            unsigned long long accessFlags;
            int pointerAttrValue;
            void* rangeAttributeData;
            size_t rangeAttributeSizes;
            hipMemRangeAttribute rangeAttribute;
            hipPointerAttribute_t pointerAttrs;
            hipDeviceptr_t devicePtr;
            hipDeviceptr_t devicePtr2;
            hipDeviceptr_t basePtr;
            void* driverHost;
            void* virtualAddress;
            void* preferredAddress;
            void* shareableHandle;
            void* mappedPointer;
            void* resourceDesc;
            void* textureDesc;
            void* viewDesc;
            void* copyParams;
            void** copyDsts;
            void** copySrcs;
            size_t* copySizes;
            size_t* copyAttrIndices;
            size_t failIndex;
            unsigned int glBuffer;
            unsigned int glImage;
            unsigned int glTarget;
            hipArray_t array;
            hipArray_t levelArray;
            HIP_ARRAY_DESCRIPTOR arrayDesc;
            HIP_ARRAY3D_DESCRIPTOR array3DDesc;
            hipChannelFormatDesc desc;
            hipPitchedPtr pitched;
            hipExtent extent;
            hip_Memcpy2D copy2DParams;
            HIP_MEMCPY3D driverCopyParams;
            hipMemcpy3DPeerParms peerCopyParams;
            hipMemcpyAttributes copyAttrs;
            hipMemcpy3DBatchOp batch3DOp;
            hipMemPool_t pool;
            hipMemPool_t importedPool;
            hipMemPoolProps poolProps;
            hipMemPoolPtrExportData poolExportData;
            hipMemAccessDesc accessDesc;
            hipMemLocation location;
            hipMemGenericAllocationHandle_t allocationHandle;
            hipMemGenericAllocationHandle_t importedHandle;
            hipMemAllocationProp allocationProp;
            hipMemAllocationHandleType handleType;
            hipExternalMemory_t externalMemory;
            hipExternalMemoryHandleDesc memoryHandleDesc;
            hipExternalMemoryBufferDesc bufferDesc;
            hipExternalMemoryMipmappedArrayDesc mipmapDesc;
            hipMipmappedArray_t mipmappedArray;
            hipExternalSemaphore_t externalSemaphore;
            hipExternalSemaphoreHandleDesc semaphoreHandleDesc;
            hipExternalSemaphoreSignalParams signalParams;
            hipExternalSemaphoreWaitParams waitParams;
            hipGraphicsResource_t graphicsResource;
            hipGraphicsResource_t imageResource;
            hipTextureObject_t texObj;
            hipSurfaceObject_t surfObj;
            hipResourceDesc outResourceDesc;
            hipTextureDesc outTextureDesc;
            hipResourceViewDesc outViewDesc;
            hipPointer_attribute pointerAttribute;
            hipIpcMemHandle_t ipcMemHandle;
            hipIpcEventHandle_t ipcEventHandle;
            hipEvent_t ipcEvent;
            hipProfilerStart();
            hipMalloc((void**)&d, n * sizeof(float));
            hipExtMallocWithFlags((void**)&d, n * sizeof(float), hipDeviceMallocDefault);
            hipMallocAsync((void**)&d, n * sizeof(float), stream);
            hipMemPoolCreate(&pool, &poolProps);
            hipDeviceGetDefaultMemPool(&pool, 0);
            hipDeviceSetMemPool(0, pool);
            hipDeviceGetMemPool(&pool, 0);
            hipMallocFromPoolAsync((void**)&d2, n * sizeof(float), pool, stream);
            hipMemPoolTrimTo(pool, n * sizeof(float));
            hipMemPoolSetAttribute(pool, hipMemPoolAttrReleaseThreshold, &ptrSize);
            hipMemPoolGetAttribute(pool, hipMemPoolAttrReleaseThreshold, &ptrSize);
            hipMemPoolSetAccess(pool, &accessDesc, 1);
            hipMemPoolGetAccess(&flags, pool, &location);
            hipMemPoolExportToShareableHandle(
                shareableHandle, pool, handleType, 0
            );
            hipMemPoolImportFromShareableHandle(
                &importedPool, shareableHandle, handleType, 0
            );
            hipMemPoolExportPointer(&poolExportData, d);
            hipMemPoolImportPointer(&mappedPointer, importedPool, &poolExportData);
            hipMemPrefetchAsync(d, n * sizeof(float), 0, stream);
            hipMemPrefetchAsync_v2(d, n * sizeof(float), location, 0, stream);
            hipMemAdvise(d, n * sizeof(float), hipMemAdviseSetReadMostly, 0);
            hipMemAdvise_v2(
                d, n * sizeof(float), hipMemAdviseSetPreferredLocation, location
            );
            hipMemRangeGetAttribute(
                &accessFlags, sizeof(accessFlags), hipMemRangeAttributeAccessedBy,
                d, n * sizeof(float)
            );
            hipMemRangeGetAttributes(
                &rangeAttributeData, &rangeAttributeSizes, &rangeAttribute, 1,
                d, n * sizeof(float)
            );
            hipStreamAttachMemAsync(stream, d, n * sizeof(float), hipMemAttachSingle);
            hipMemAlloc(&devicePtr, n * sizeof(float));
            hipMemAllocPitch(&devicePtr2, &pitch, n * sizeof(float), 4, 4);
            hipMemAllocHost(&driverHost, n * sizeof(float));
            hipMemHostAlloc(&driverHost, n * sizeof(float), hipHostMallocDefault);
            hipMemHostGetDevicePointer(&devicePtr, driverHost, 0);
            hipMemGetAddressRange(&basePtr, &ptrSize, devicePtr);
            hipMemcpyHtoD(devicePtr, h, n * sizeof(float));
            hipMemcpyHtoDAsync(devicePtr, h, n * sizeof(float), stream);
            hipMemcpyDtoH(h, devicePtr, n * sizeof(float));
            hipMemcpyDtoHAsync(h, devicePtr, n * sizeof(float), stream);
            hipMemcpyDtoD(devicePtr2, devicePtr, n * sizeof(float));
            hipMemcpyDtoDAsync(devicePtr2, devicePtr, n * sizeof(float), stream);
            hipMemcpyAtoH(h, array, 0, n * sizeof(float));
            hipMemcpyAtoHAsync(h, array, 0, n * sizeof(float), stream);
            hipMemcpyHtoA(array, 4, h, n * sizeof(float));
            hipMemcpyHtoAAsync(array, 4, h, n * sizeof(float), stream);
            hipMemcpyAtoD(devicePtr, array, 8, n * sizeof(float));
            hipMemcpyDtoA(array, 12, devicePtr, n * sizeof(float));
            hipMemcpyAtoA(array, 16, array, 20, n * sizeof(float));
            hipMemsetD8(devicePtr, 0, n);
            hipMemsetD8Async(devicePtr, 1, n, stream);
            hipMemsetD16(devicePtr, 0, n);
            hipMemsetD16Async(devicePtr, 1, n, stream);
            hipMemsetD32(devicePtr, 0, n);
            hipMemsetD32Async(devicePtr, 1, n, stream);
            hipIpcGetMemHandle(&ipcMemHandle, d);
            hipIpcOpenMemHandle(
                &mappedPointer, ipcMemHandle, hipIpcMemLazyEnablePeerAccess
            );
            hipIpcCloseMemHandle(mappedPointer);
            hipIpcGetEventHandle(&ipcEventHandle, ipcEvent);
            hipIpcOpenEventHandle(&ipcEvent, ipcEventHandle);
            hipMemGetAllocationGranularity(
                &granularity, &allocationProp, hipMemAllocationGranularityMinimum
            );
            hipMemCreate(&allocationHandle, n * sizeof(float), &allocationProp, 0);
            hipMemAddressReserve(
                &virtualAddress, n * sizeof(float), granularity, preferredAddress, 0
            );
            hipMemMap(virtualAddress, n * sizeof(float), 0, allocationHandle, 0);
            hipMemSetAccess(virtualAddress, n * sizeof(float), &accessDesc, 1);
            hipMemGetAccess(&accessFlags, &location, virtualAddress);
            hipMemGetAllocationPropertiesFromHandle(
                &allocationProp, allocationHandle
            );
            hipMemRetainAllocationHandle(&importedHandle, virtualAddress);
            hipMemExportToShareableHandle(
                &shareableHandle, allocationHandle, handleType, 0
            );
            hipMemImportFromShareableHandle(
                &importedHandle, shareableHandle, handleType
            );
            hipImportExternalMemory(&externalMemory, &memoryHandleDesc);
            hipExternalMemoryGetMappedBuffer(
                &mappedPointer, externalMemory, &bufferDesc
            );
            hipExternalMemoryGetMappedMipmappedArray(
                &mipmappedArray, externalMemory, &mipmapDesc
            );
            hipImportExternalSemaphore(&externalSemaphore, &semaphoreHandleDesc);
            hipSignalExternalSemaphoresAsync(
                &externalSemaphore, &signalParams, 1, stream
            );
            hipWaitExternalSemaphoresAsync(
                &externalSemaphore, &waitParams, 1, stream
            );
            hipGraphicsGLRegisterBuffer(
                &graphicsResource, glBuffer, hipGraphicsRegisterFlagsWriteDiscard
            );
            hipGraphicsGLRegisterImage(
                &imageResource, glImage, glTarget, hipGraphicsRegisterFlagsSurfaceLoadStore
            );
            hipGraphicsMapResources(1, &graphicsResource, stream);
            hipGraphicsResourceGetMappedPointer(
                &mappedPointer, &ptrSize, graphicsResource
            );
            hipGraphicsSubResourceGetMappedArray(&array, imageResource, 0, 0);
            hipGraphicsUnmapResources(1, &graphicsResource, stream);
            hipHostMalloc((void**)&h, n * sizeof(float), hipHostMallocMapped);
            hipHostAlloc((void**)&h, n * sizeof(float), hipHostMallocDefault);
            hipHostRegister(h, n * sizeof(float), hipHostRegisterMapped);
            hipHostGetDevicePointer((void**)&d, h, 0);
            hipHostGetFlags(&flags, h);
            hipMallocPitch((void**)&d2, &pitch, n * sizeof(float), 4);
            hipMallocArray(&array, &desc, n, 4, hipArrayDefault);
            hipMalloc3D(&pitched, extent);
            hipMalloc3DArray(&array, &desc, extent, hipArrayDefault);
            hipArrayCreate(&array, &arrayDesc);
            hipArray3DCreate(&array, &array3DDesc);
            hipArrayGetDescriptor(&arrayDesc, array);
            hipArray3DGetDescriptor(&array3DDesc, array);
            hipArrayGetInfo(&desc, &extent, &flags, array);
            hipMallocMipmappedArray(
                &mipmappedArray, &desc, extent, 4, hipArrayDefault
            );
            hipMipmappedArrayCreate(&mipmappedArray, &array3DDesc, 4);
            hipGetMipmappedArrayLevel(&levelArray, mipmappedArray, 1);
            hipMipmappedArrayGetLevel(&levelArray, mipmappedArray, 2);
            hipMemcpy(d, h, n * sizeof(float), hipMemcpyHostToDevice);
            hipMemcpyWithStream(
                d, h, n * sizeof(float), hipMemcpyHostToDevice, stream
            );
            hipMemcpyPeer(d2, 1, d, 0, n * sizeof(float));
            hipMemcpyPeerAsync(d2, 1, d, 0, n * sizeof(float), stream);
            hipMemcpy2D(
                d2, pitch, h, n * sizeof(float), n * sizeof(float), 4,
                hipMemcpyHostToDevice
            );
            hipMemcpy2DAsync(
                d2, pitch, h, n * sizeof(float), n * sizeof(float), 4,
                hipMemcpyHostToDevice, 0
            );
            hipMemcpyToArray(
                array, 0, 0, h, n * sizeof(float), hipMemcpyHostToDevice
            );
            hipMemcpyToArrayAsync(
                array, 0, 0, h, n * sizeof(float), hipMemcpyHostToDevice, stream
            );
            hipMemcpyFromArray(
                h, array, 0, 0, n * sizeof(float), hipMemcpyDeviceToHost
            );
            hipMemcpyFromArrayAsync(
                h, array, 0, 0, n * sizeof(float), hipMemcpyDeviceToHost, stream
            );
            hipMemcpy2DToArray(
                array, 0, 0, h, pitch, n * sizeof(float), 4, hipMemcpyHostToDevice
            );
            hipMemcpy2DToArrayAsync(
                array, 0, 0, h, pitch, n * sizeof(float), 4,
                hipMemcpyHostToDevice, stream
            );
            hipMemcpy2DFromArray(
                h, pitch, array, 0, 0, n * sizeof(float), 4, hipMemcpyDeviceToHost
            );
            hipMemcpy2DFromArrayAsync(
                h, pitch, array, 0, 0, n * sizeof(float), 4,
                hipMemcpyDeviceToHost, stream
            );
            hipMemcpyArrayToArray(
                array, 0, 0, array, 4, 0, n * sizeof(float),
                hipMemcpyDeviceToDevice
            );
            hipMemcpy2DArrayToArray(
                array, 0, 0, array, 4, 0, n * sizeof(float), 4,
                hipMemcpyDeviceToDevice
            );
            hipMemcpyToSymbol(
                symbol, h, n * sizeof(float), 0, hipMemcpyHostToDevice
            );
            hipMemcpyToSymbolAsync(
                symbol, h, n * sizeof(float), 0, hipMemcpyHostToDevice, stream
            );
            hipMemcpyFromSymbol(
                h, symbol, n * sizeof(float), 0, hipMemcpyDeviceToHost
            );
            hipMemcpyFromSymbolAsync(
                h, symbol, n * sizeof(float), 0, hipMemcpyDeviceToHost, stream
            );
            hipGetSymbolAddress((void**)&d, symbol);
            hipGetSymbolSize(&ptrSize, symbol);
            hipMemcpyParam2D(&copy2DParams);
            hipMemcpyParam2DAsync(&copy2DParams, stream);
            hipMemcpy3D(&copyParams);
            hipMemcpy3DAsync(&copyParams, 0);
            hipDrvMemcpy3D(&driverCopyParams);
            hipDrvMemcpy3DAsync(&driverCopyParams, stream);
            hipMemcpyBatchAsync(
                copyDsts, copySrcs, copySizes, 1, &copyAttrs, copyAttrIndices, 1,
                &failIndex, stream
            );
            hipMemcpy3DBatchAsync(1, &batch3DOp, &failIndex, 0ull, stream);
            hipMemcpy3DPeer(&peerCopyParams);
            hipMemcpy3DPeerAsync(&peerCopyParams, stream);
            hipMemGetInfo(&freeMem, &totalMem);
            hipPointerGetAttributes(&pointerAttrs, d);
            hipDrvPointerGetAttributes(
                1, &pointerAttribute, &rangeAttributeData, devicePtr
            );
            hipPointerGetAttribute(&pointerAttrValue, hipPointerAttributeMemoryType, d);
            hipPointerSetAttribute(&pointerAttrValue, hipPointerAttributeMemoryType, d);
            hipMemPtrGetInfo(d, &ptrSize);
            hipGetChannelDesc(&desc, array);
            hipCreateTextureObject(
                &texObj, resourceDesc, textureDesc, viewDesc
            );
            hipTexObjectCreate(&texObj, resourceDesc, textureDesc, viewDesc);
            hipGetTextureObjectResourceDesc(&outResourceDesc, texObj);
            hipGetTextureObjectTextureDesc(&outTextureDesc, texObj);
            hipGetTextureObjectResourceViewDesc(&outViewDesc, texObj);
            hipTexObjectGetResourceDesc(&outResourceDesc, texObj);
            hipTexObjectGetTextureDesc(&outTextureDesc, texObj);
            hipTexObjectGetResourceViewDesc(&outViewDesc, texObj);
            hipCreateSurfaceObject(&surfObj, resourceDesc);
            hipDestroyTextureObject(texObj);
            hipTexObjectDestroy(texObj);
            hipDestroySurfaceObject(surfObj);
            hipGraphicsUnregisterResource(imageResource);
            hipGraphicsUnregisterResource(graphicsResource);
            hipDestroyExternalSemaphore(externalSemaphore);
            hipFreeMipmappedArray(mipmappedArray);
            hipMipmappedArrayDestroy(mipmappedArray);
            hipDestroyExternalMemory(externalMemory);
            hipMemset(d, 0, n * sizeof(float));
            hipMemset2D(d2, pitch, 0, n * sizeof(float), 4);
            hipMemset2DAsync(d2, pitch, 1, n * sizeof(float), 4, 0);
            hipMemset3D(pitched, 0, extent);
            hipMemset3DAsync(pitched, 1, extent, 0);
            hipMemsetD2D8(devicePtr, pitch, 0, n, 4);
            hipMemsetD2D8Async(devicePtr, pitch, 1, n, 4, stream);
            hipMemsetD2D16(devicePtr, pitch, 0, n, 4);
            hipMemsetD2D16Async(devicePtr, pitch, 1, n, 4, stream);
            hipMemsetD2D32(devicePtr, pitch, 0, n, 4);
            hipMemsetD2D32Async(devicePtr, pitch, 1, n, 4, stream);
            hipDeviceSynchronize();
            hipHostUnregister(h);
            hipFree(d);
            hipFreeAsync(d2, stream);
            hipHostFree(h);
            hipFreeHost(h);
            hipFreeArray(array);
            hipArrayDestroy(array);
            hipMemFreeHost(driverHost);
            hipMemFree(devicePtr2);
            hipMemFree(devicePtr);
            hipMemUnmap(virtualAddress, n * sizeof(float));
            hipMemRelease(importedHandle);
            hipMemRelease(allocationHandle);
            hipMemAddressFree(virtualAddress, n * sizeof(float));
            hipProfilerStop();
            hipMemPoolDestroy(pool);
            hipError_t err = hipMalloc((void**)&d, n * sizeof(float));
            err = hipMallocAsync((void**)&d, n * sizeof(float), stream);
            err = hipMemPoolCreate(&pool, &poolProps);
            err = hipDeviceGetMemPool(&pool, 0);
            err = hipMemPoolExportToShareableHandle(
                shareableHandle, pool, handleType, 0
            );
            err = hipMemPoolImportPointer(
                &mappedPointer, importedPool, &poolExportData
            );
            err = hipMemPrefetchAsync(d, n * sizeof(float), 0, stream);
            err = hipMemAdvise(d, n * sizeof(float), hipMemAdviseSetReadMostly, 0);
            err = hipMemRangeGetAttribute(
                &accessFlags, sizeof(accessFlags), hipMemRangeAttributeAccessedBy,
                d, n * sizeof(float)
            );
            err = hipStreamAttachMemAsync(
                stream, d, n * sizeof(float), hipMemAttachSingle
            );
            err = hipProfilerStart();
            err = hipMemAlloc(&devicePtr, n * sizeof(float));
            err = hipMemcpyHtoD(devicePtr, h, n * sizeof(float));
            err = hipMemsetD32(devicePtr, 0, n);
            err = hipIpcOpenMemHandle(
                &mappedPointer, ipcMemHandle, hipIpcMemLazyEnablePeerAccess
            );
            err = hipMemCreate(&allocationHandle, n * sizeof(float), &allocationProp, 0);
            err = hipMemMap(virtualAddress, n * sizeof(float), 0, allocationHandle, 0);
            err = hipMemSetAccess(virtualAddress, n * sizeof(float), &accessDesc, 1);
            err = hipMemAddressFree(virtualAddress, n * sizeof(float));
            err = hipImportExternalMemory(&externalMemory, &memoryHandleDesc);
            err = hipGraphicsMapResources(1, &graphicsResource, stream);
            err = hipFreeAsync(d2, stream);
            err = hipHostRegister(h, n * sizeof(float), hipHostRegisterMapped);
            err = hipMallocPitch((void**)&d2, &pitch, n * sizeof(float), 4);
            err = hipMallocArray(&array, &desc, n, 4, hipArrayDefault);
            err = hipMemcpyPeer(d2, 1, d, 0, n * sizeof(float));
            err = hipMemcpyToArray(
                array, 0, 0, h, n * sizeof(float), hipMemcpyHostToDevice
            );
            err = hipMemcpy2DFromArray(
                h, pitch, array, 0, 0, n * sizeof(float), 4,
                hipMemcpyDeviceToHost
            );
            err = hipMemcpy3D(&copyParams);
            err = hipMemset3D(pitched, 0, extent);
            err = hipPointerGetAttributes(&pointerAttrs, d);
            err = hipCreateTextureObject(
                &texObj, resourceDesc, textureDesc, viewDesc
            );
            err = hipCreateSurfaceObject(&surfObj, resourceDesc);
            err = hipDestroyTextureObject(texObj);
            err = hipDestroySurfaceObject(surfObj);
            if (err != hipSuccess) { return; }
            err = hipDeviceSynchronize();
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)
        result_lines = [line.strip() for line in result.splitlines()]

        assert result.count("// HIP memory allocate: d, bytes: (n * 4)") == 2
        assert (
            "// HIP extended memory allocate: d, bytes: (n * 4), "
            "flags: hipDeviceMallocDefault"
        ) in result
        assert (
            result.count(
                "// HIP async memory allocate: d, bytes: (n * 4), " "stream: stream"
            )
            == 2
        )
        assert (
            result.count(
                "// HIP memory pool create: output: pool, properties: (&poolProps)"
            )
            == 2
        )
        assert "// HIP get default memory pool: output: pool, device: 0" in result
        assert "// HIP set device memory pool: device: 0, pool: pool" in result
        assert (
            result.count("// HIP get device memory pool: output: pool, device: 0") == 2
        )
        assert (
            "// HIP async memory allocate from pool: d2, bytes: (n * 4), "
            "pool: pool, stream: stream"
        ) in result
        assert "// HIP memory pool trim: pool: pool, minimum bytes: (n * 4)" in result
        assert (
            "// HIP memory pool set attribute: pool: pool, "
            "attribute: hipMemPoolAttrReleaseThreshold, value: ptrSize"
        ) in result
        assert (
            "// HIP memory pool get attribute: pool: pool, "
            "attribute: hipMemPoolAttrReleaseThreshold, output: ptrSize"
        ) in result
        assert (
            "// HIP memory pool set access: pool: pool, descriptors: (&accessDesc), "
            "count: 1"
        ) in result
        assert (
            "// HIP memory pool get access: output: flags, pool: pool, "
            "location: (&location)"
        ) in result
        assert (
            result.count(
                "// HIP memory pool export to shareable handle: "
                "output: shareableHandle, pool: pool, handle type: handleType, flags: 0"
            )
            == 2
        )
        assert (
            "// HIP memory pool import from shareable handle: output: importedPool, "
            "handle: shareableHandle, handle type: handleType, flags: 0"
        ) in result
        assert (
            "// HIP memory pool export pointer: output: poolExportData, pointer: d"
            in result
        )
        assert (
            result.count(
                "// HIP memory pool import pointer: output: mappedPointer, "
                "pool: importedPool, export data: (&poolExportData)"
            )
            == 2
        )
        assert (
            result.count(
                "// HIP memory prefetch: pointer: d, bytes: (n * 4), "
                "device: 0, stream: stream"
            )
            == 2
        )
        assert (
            "// HIP memory prefetch v2: pointer: d, bytes: (n * 4), "
            "location: location, flags: 0, stream: stream"
        ) in result
        assert (
            result.count(
                "// HIP memory advise: pointer: d, bytes: (n * 4), "
                "advice: hipMemAdviseSetReadMostly, device: 0"
            )
            == 2
        )
        assert (
            "// HIP memory advise v2: pointer: d, bytes: (n * 4), "
            "advice: hipMemAdviseSetPreferredLocation, location: location"
        ) in result
        assert (
            result.count(
                "// HIP memory range get attribute: output: accessFlags, "
                "output bytes: sizeof(accessFlags), "
                "attribute: hipMemRangeAttributeAccessedBy, pointer: d, "
                "range bytes: (n * 4)"
            )
            == 2
        )
        assert (
            "// HIP memory range get attributes: outputs: (&rangeAttributeData), "
            "output sizes: (&rangeAttributeSizes), attributes: (&rangeAttribute), "
            "attribute count: 1, pointer: d, range bytes: (n * 4)"
        ) in result
        assert (
            result.count(
                "// HIP stream attach memory: stream: stream, pointer: d, "
                "bytes: (n * 4), flags: hipMemAttachSingle"
            )
            == 2
        )
        assert (
            result.count(
                "// HIP driver memory allocate: output: devicePtr, " "bytes: (n * 4)"
            )
            == 2
        )
        assert (
            "// HIP driver pitched memory allocate: output: devicePtr2, "
            "pitch output: pitch, width: (n * 4), height: 4, "
            "element bytes: 4"
        ) in result
        assert (
            "// HIP driver host memory allocate: output: driverHost, " "bytes: (n * 4)"
        ) in result
        assert (
            "// HIP driver host memory allocate: output: driverHost, "
            "bytes: (n * 4), flags: hipHostMallocDefault"
        ) in result
        assert (
            "// HIP driver host device pointer: output: devicePtr, "
            "host: driverHost, flags: 0"
        ) in result
        assert (
            "// HIP driver memory address range: base output: basePtr, "
            "size output: ptrSize, pointer: devicePtr"
        ) in result
        assert (
            result_lines.count(
                "// HIP driver memory copy host to device: source: h, "
                "destination: devicePtr, bytes: (n * 4)"
            )
            == 2
        )
        assert (
            "// HIP driver memory copy host to device: source: h, "
            "destination: devicePtr, bytes: (n * 4), stream: stream"
        ) in result
        assert (
            "// HIP driver memory copy device to host: source: devicePtr, "
            "destination: h, bytes: (n * 4)"
        ) in result
        assert (
            "// HIP driver memory copy device to host: source: devicePtr, "
            "destination: h, bytes: (n * 4), stream: stream"
        ) in result
        assert (
            "// HIP driver memory copy device to device: source: devicePtr, "
            "destination: devicePtr2, bytes: (n * 4)"
        ) in result
        assert (
            "// HIP driver memory copy device to device: source: devicePtr, "
            "destination: devicePtr2, bytes: (n * 4), stream: stream"
        ) in result
        assert (
            "// HIP driver memory copy array to host: source array: array, "
            "source offset: 0, destination host: h, bytes: (n * 4)"
        ) in result
        assert (
            "// HIP driver memory copy array to host: source array: array, "
            "source offset: 0, destination host: h, bytes: (n * 4), "
            "stream: stream"
        ) in result
        assert (
            "// HIP driver memory copy host to array: source host: h, "
            "destination array: array, destination offset: 4, "
            "bytes: (n * 4)"
        ) in result
        assert (
            "// HIP driver memory copy host to array: source host: h, "
            "destination array: array, destination offset: 4, "
            "bytes: (n * 4), stream: stream"
        ) in result
        assert (
            "// HIP driver memory copy array to device: source array: array, "
            "source offset: 8, destination device: devicePtr, "
            "bytes: (n * 4)"
        ) in result
        assert (
            "// HIP driver memory copy device to array: source device: devicePtr, "
            "destination array: array, destination offset: 12, "
            "bytes: (n * 4)"
        ) in result
        assert (
            "// HIP driver memory copy array to array: source array: array, "
            "source offset: 20, destination array: array, "
            "destination offset: 16, bytes: (n * 4)"
        ) in result
        assert (
            "// HIP driver memory set 8-bit: pointer: devicePtr, value: 0, count: n"
            in result
        )
        assert (
            "// HIP driver memory set 8-bit: pointer: devicePtr, value: 1, "
            "count: n, stream: stream"
        ) in result
        assert (
            "// HIP driver memory set 16-bit: pointer: devicePtr, value: 0, count: n"
            in result
        )
        assert (
            "// HIP driver memory set 16-bit: pointer: devicePtr, value: 1, "
            "count: n, stream: stream"
        ) in result
        assert (
            result.count(
                "// HIP driver memory set 32-bit: pointer: devicePtr, "
                "value: 0, count: n"
            )
            == 2
        )
        assert (
            "// HIP driver memory set 32-bit: pointer: devicePtr, value: 1, "
            "count: n, stream: stream"
        ) in result
        assert (
            "// HIP IPC get memory handle: output: ipcMemHandle, pointer: d" in result
        )
        assert (
            result.count(
                "// HIP IPC open memory handle: output: mappedPointer, "
                "handle: ipcMemHandle, flags: hipIpcMemLazyEnablePeerAccess"
            )
            == 2
        )
        assert "// HIP IPC close memory handle: pointer: mappedPointer" in result
        assert (
            "// HIP IPC get event handle: output: ipcEventHandle, event: ipcEvent"
            in result
        )
        assert (
            "// HIP IPC open event handle: output: ipcEvent, handle: ipcEventHandle"
            in result
        )
        assert (
            "// HIP virtual memory allocation granularity: output: granularity, "
            "properties: (&allocationProp), option: hipMemAllocationGranularityMinimum"
        ) in result
        assert (
            result.count(
                "// HIP virtual memory create allocation: output: allocationHandle, "
                "bytes: (n * 4), properties: (&allocationProp), flags: 0"
            )
            == 2
        )
        assert (
            "// HIP virtual memory reserve address: output: virtualAddress, "
            "bytes: (n * 4), alignment: granularity, "
            "address: preferredAddress, flags: 0"
        ) in result
        assert (
            result.count(
                "// HIP virtual memory map: pointer: virtualAddress, "
                "bytes: (n * 4), offset: 0, handle: allocationHandle, "
                "flags: 0"
            )
            == 2
        )
        assert (
            result.count(
                "// HIP virtual memory set access: pointer: virtualAddress, "
                "bytes: (n * 4), descriptors: (&accessDesc), count: 1"
            )
            == 2
        )
        assert (
            "// HIP virtual memory get access: output: accessFlags, "
            "location: (&location), pointer: virtualAddress"
        ) in result
        assert (
            "// HIP virtual memory allocation properties: output: allocationProp, "
            "handle: allocationHandle"
        ) in result
        assert (
            "// HIP virtual memory retain allocation handle: output: importedHandle, "
            "address: virtualAddress"
        ) in result
        assert (
            "// HIP virtual memory export shareable handle: output: shareableHandle, "
            "handle: allocationHandle, handle type: handleType, flags: 0"
        ) in result
        assert (
            "// HIP virtual memory import shareable handle: output: importedHandle, "
            "shareable handle: shareableHandle, handle type: handleType"
        ) in result
        assert result.count("// HIP profiler start") == 2
        assert "// HIP profiler stop" in result
        assert (
            result.count(
                "// HIP import external memory: output: externalMemory, "
                "descriptor: (&memoryHandleDesc)"
            )
            == 2
        )
        assert (
            "// HIP external memory mapped buffer: output: mappedPointer, "
            "memory: externalMemory, descriptor: (&bufferDesc)"
        ) in result
        assert (
            "// HIP external memory mapped mipmapped array: output: mipmappedArray, "
            "memory: externalMemory, descriptor: (&mipmapDesc)"
        ) in result
        assert (
            "// HIP import external semaphore: output: externalSemaphore, "
            "descriptor: (&semaphoreHandleDesc)"
        ) in result
        assert (
            "// HIP signal external semaphores: semaphores: (&externalSemaphore), "
            "params: (&signalParams), count: 1, stream: stream"
        ) in result
        assert (
            "// HIP wait external semaphores: semaphores: (&externalSemaphore), "
            "params: (&waitParams), count: 1, stream: stream"
        ) in result
        assert (
            "// HIP OpenGL register buffer: output: graphicsResource, "
            "buffer: glBuffer, flags: hipGraphicsRegisterFlagsWriteDiscard"
        ) in result
        assert (
            "// HIP OpenGL register image: output: imageResource, image: glImage, "
            "target: glTarget, flags: hipGraphicsRegisterFlagsSurfaceLoadStore"
        ) in result
        assert (
            result.count(
                "// HIP graphics map resources: count: 1, "
                "resources: (&graphicsResource), stream: stream"
            )
            == 2
        )
        assert (
            "// HIP graphics mapped pointer: pointer output: mappedPointer, "
            "size output: ptrSize, resource: graphicsResource"
        ) in result
        assert (
            "// HIP graphics mapped subresource array: output: array, "
            "resource: imageResource, array index: 0, mip level: 0"
        ) in result
        assert (
            "// HIP graphics unmap resources: count: 1, "
            "resources: (&graphicsResource), stream: stream"
        ) in result
        assert "// HIP graphics unregister resource: imageResource" in result
        assert "// HIP graphics unregister resource: graphicsResource" in result
        assert "// HIP destroy external semaphore: externalSemaphore" in result
        assert "// HIP free mipmapped array: mipmappedArray" in result
        assert "// HIP destroy external memory: externalMemory" in result
        assert (
            "// HIP host memory allocate: h, bytes: (n * 4), "
            "flags: hipHostMallocMapped"
        ) in result
        assert (
            "// HIP host memory allocate: h, bytes: (n * 4), "
            "flags: hipHostMallocDefault"
        ) in result
        assert (
            result.count(
                "// HIP host memory register: h, bytes: (n * 4), "
                "flags: hipHostRegisterMapped"
            )
            == 2
        )
        assert "// HIP host device pointer: output: d, host: h, flags: 0" in result
        assert "// HIP host memory flags: output: flags, host: h" in result
        assert (
            result.count(
                "// HIP pitched memory allocate: d2, pitch: pitch, "
                "width: (n * 4), height: 4"
            )
            == 2
        )
        assert (
            result.count(
                "// HIP array allocate: array, desc: desc, width: n, "
                "height: 4, flags: hipArrayDefault"
            )
            == 2
        )
        assert "// HIP 3D memory allocate: pitched, extent: extent" in result
        assert (
            "// HIP 3D array allocate: array, desc: desc, extent: extent, "
            "flags: hipArrayDefault"
        ) in result
        assert "// HIP array create: output: array, descriptor: arrayDesc" in result
        assert (
            "// HIP 3D array create: output: array, descriptor: array3DDesc" in result
        )
        assert "// HIP array get descriptor: output: arrayDesc, array: array" in result
        assert (
            "// HIP array get 3D descriptor: output: array3DDesc, array: array"
            in result
        )
        assert (
            "// HIP array get info: desc output: desc, extent output: extent, "
            "flags output: flags, array: array"
        ) in result
        assert (
            "// HIP mipmapped array allocate: output: mipmappedArray, desc: desc, "
            "extent: extent, levels: 4, flags: hipArrayDefault"
        ) in result
        assert (
            "// HIP mipmapped array create: output: mipmappedArray, "
            "descriptor: array3DDesc, levels: 4"
        ) in result
        assert (
            "// HIP mipmapped array get level: output: levelArray, "
            "mipmapped array: mipmappedArray, level: 1"
        ) in result
        assert (
            "// HIP mipmapped array get level: output: levelArray, "
            "mipmapped array: mipmappedArray, level: 2"
        ) in result
        assert (
            "// HIP memory copy: h -> d, bytes: (n * 4), " "kind: hipMemcpyHostToDevice"
        ) in result
        assert (
            "// HIP memory copy: h -> d, bytes: (n * 4), "
            "kind: hipMemcpyHostToDevice, stream: stream"
        ) in result
        assert (
            result_lines.count(
                "// HIP peer memory copy: source: d, source device: 0, "
                "destination: d2, destination device: 1, bytes: (n * 4)"
            )
            == 2
        )
        assert (
            "// HIP peer memory copy: source: d, source device: 0, destination: d2, "
            "destination device: 1, bytes: (n * 4), stream: stream"
        ) in result
        assert (
            "// HIP 2D memory copy: h -> d2, dst pitch: pitch, "
            "src pitch: (n * 4), width: (n * 4), "
            "height: 4, kind: hipMemcpyHostToDevice"
        ) in result
        assert (
            "// HIP 2D memory copy: h -> d2, dst pitch: pitch, "
            "src pitch: (n * 4), width: (n * 4), "
            "height: 4, kind: hipMemcpyHostToDevice, stream: 0"
        ) in result
        assert (
            result_lines.count(
                "// HIP memory copy to array: source: h, destination array: array, "
                "w offset: 0, h offset: 0, bytes: (n * 4), "
                "kind: hipMemcpyHostToDevice"
            )
            == 2
        )
        assert (
            "// HIP memory copy to array: source: h, destination array: array, "
            "w offset: 0, h offset: 0, bytes: (n * 4), "
            "kind: hipMemcpyHostToDevice, stream: stream"
        ) in result
        assert (
            "// HIP memory copy from array: source array: array, w offset: 0, "
            "h offset: 0, destination: h, bytes: (n * 4), "
            "kind: hipMemcpyDeviceToHost"
        ) in result
        assert (
            "// HIP memory copy from array: source array: array, w offset: 0, "
            "h offset: 0, destination: h, bytes: (n * 4), "
            "kind: hipMemcpyDeviceToHost, stream: stream"
        ) in result
        assert (
            "// HIP 2D memory copy to array: source: h, source pitch: pitch, "
            "destination array: array, w offset: 0, h offset: 0, "
            "width: (n * 4), height: 4, kind: hipMemcpyHostToDevice"
        ) in result
        assert (
            "// HIP 2D memory copy to array: source: h, source pitch: pitch, "
            "destination array: array, w offset: 0, h offset: 0, "
            "width: (n * 4), height: 4, kind: hipMemcpyHostToDevice, "
            "stream: stream"
        ) in result
        assert (
            result_lines.count(
                "// HIP 2D memory copy from array: source array: array, "
                "w offset: 0, h offset: 0, destination: h, "
                "destination pitch: pitch, width: (n * 4), height: 4, "
                "kind: hipMemcpyDeviceToHost"
            )
            == 2
        )
        assert (
            "// HIP 2D memory copy from array: source array: array, "
            "w offset: 0, h offset: 0, destination: h, destination pitch: pitch, "
            "width: (n * 4), height: 4, kind: hipMemcpyDeviceToHost, "
            "stream: stream"
        ) in result
        assert (
            "// HIP memory copy array to array: source array: array, "
            "source w offset: 4, source h offset: 0, destination array: array, "
            "destination w offset: 0, destination h offset: 0, "
            "bytes: (n * 4), kind: hipMemcpyDeviceToDevice"
        ) in result
        assert (
            "// HIP 2D memory copy array to array: source array: array, "
            "source w offset: 4, source h offset: 0, destination array: array, "
            "destination w offset: 0, destination h offset: 0, "
            "width: (n * 4), height: 4, kind: hipMemcpyDeviceToDevice"
        ) in result
        assert (
            "// HIP symbol copy to: symbol, source: h, bytes: (n * 4), "
            "offset: 0, kind: hipMemcpyHostToDevice"
        ) in result
        assert (
            "// HIP symbol copy to: symbol, source: h, bytes: (n * 4), "
            "offset: 0, kind: hipMemcpyHostToDevice, stream: stream"
        ) in result
        assert (
            "// HIP symbol copy from: symbol, destination: h, "
            "bytes: (n * 4), offset: 0, kind: hipMemcpyDeviceToHost"
        ) in result
        assert (
            "// HIP symbol copy from: symbol, destination: h, "
            "bytes: (n * 4), offset: 0, kind: hipMemcpyDeviceToHost, "
            "stream: stream"
        ) in result
        assert "// HIP get symbol address: output: d, symbol: symbol" in result
        assert "// HIP get symbol size: output: ptrSize, symbol: symbol" in result
        assert "// HIP 2D parameterized memory copy: params: copy2DParams" in result
        assert (
            "// HIP 2D parameterized memory copy: params: copy2DParams, "
            "stream: stream"
        ) in result
        assert result.count("// HIP 3D memory copy: params: copyParams") == 3
        assert "// HIP 3D memory copy: params: copyParams, stream: 0" in result
        assert "// HIP driver 3D memory copy: params: driverCopyParams" in result
        assert (
            "// HIP driver 3D memory copy: params: driverCopyParams, stream: stream"
            in result
        )
        assert (
            "// HIP batched memory copy: destinations: copyDsts, sources: copySrcs, "
            "sizes: copySizes, count: 1, attributes: (&copyAttrs), "
            "attribute indices: copyAttrIndices, attribute count: 1, "
            "fail index output: failIndex, stream: stream"
        ) in result
        assert (
            "// HIP batched 3D memory copy: count: 1, operations: (&batch3DOp), "
            "fail index output: failIndex, flags: 0ul, stream: stream"
        ) in result
        assert "// HIP 3D peer memory copy: params: peerCopyParams" in result
        assert (
            "// HIP 3D peer memory copy: params: peerCopyParams, stream: stream"
            in result
        )
        assert (
            "// HIP memory info: free output: freeMem, total output: totalMem" in result
        )
        assert (
            result.count("// HIP pointer attributes: output: pointerAttrs, pointer: d")
            == 2
        )
        assert (
            "// HIP driver pointer attributes: count: 1, "
            "attributes: (&pointerAttribute), data: (&rangeAttributeData), "
            "pointer: devicePtr"
        ) in result
        assert (
            "// HIP pointer attribute: output: pointerAttrValue, "
            "attribute: hipPointerAttributeMemoryType, pointer: d"
        ) in result
        assert (
            "// HIP pointer set attribute: value: pointerAttrValue, "
            "attribute: hipPointerAttributeMemoryType, pointer: d"
        ) in result
        assert "// HIP memory pointer info: pointer: d, size output: ptrSize" in result
        assert (
            result.count(
                "// HIP texture object create: texObj, resource: resourceDesc, "
                "texture desc: textureDesc, resource view: viewDesc"
            )
            == 3
        )
        assert "// HIP get channel desc: output: desc, array: array" in result
        assert (
            result.count(
                "// HIP texture object get resource desc: output: outResourceDesc, "
                "texture: texObj"
            )
            == 2
        )
        assert (
            result.count(
                "// HIP texture object get texture desc: output: outTextureDesc, "
                "texture: texObj"
            )
            == 2
        )
        assert (
            result.count(
                "// HIP texture object get resource view desc: output: outViewDesc, "
                "texture: texObj"
            )
            == 2
        )
        assert (
            result.count(
                "// HIP surface object create: surfObj, resource: resourceDesc"
            )
            == 2
        )
        assert result.count("// HIP texture object destroy: texObj") == 3
        assert result.count("// HIP surface object destroy: surfObj") == 2
        assert "// HIP memory set: d, value: 0, bytes: (n * 4)" in result
        assert (
            "// HIP 2D memory set: d2, pitch: pitch, value: 0, "
            "width: (n * 4), height: 4"
        ) in result
        assert (
            "// HIP 2D memory set: d2, pitch: pitch, value: 1, "
            "width: (n * 4), height: 4, stream: 0"
        ) in result
        assert (
            result.count("// HIP 3D memory set: pitched, value: 0, extent: extent") == 2
        )
        assert (
            "// HIP 3D memory set: pitched, value: 1, extent: extent, stream: 0"
            in result
        )
        assert (
            "// HIP driver 2D memory set 8-bit: pointer: devicePtr, pitch: pitch, "
            "value: 0, width: n, height: 4"
        ) in result
        assert (
            "// HIP driver 2D memory set 8-bit: pointer: devicePtr, pitch: pitch, "
            "value: 1, width: n, height: 4, stream: stream"
        ) in result
        assert (
            "// HIP driver 2D memory set 16-bit: pointer: devicePtr, pitch: pitch, "
            "value: 0, width: n, height: 4"
        ) in result
        assert (
            "// HIP driver 2D memory set 16-bit: pointer: devicePtr, pitch: pitch, "
            "value: 1, width: n, height: 4, stream: stream"
        ) in result
        assert (
            "// HIP driver 2D memory set 32-bit: pointer: devicePtr, pitch: pitch, "
            "value: 0, width: n, height: 4"
        ) in result
        assert (
            "// HIP driver 2D memory set 32-bit: pointer: devicePtr, pitch: pitch, "
            "value: 1, width: n, height: 4, stream: stream"
        ) in result
        assert "// HIP device synchronize" in result
        assert result.count("// HIP memory free: h") == 2
        assert "// HIP host memory unregister: h" in result
        assert "// HIP memory free: d" in result
        assert result.count("// HIP async memory free: d2, stream: stream") == 2
        assert result.count("// HIP array free: array") == 2
        assert "// HIP driver host memory free: driverHost" in result
        assert "// HIP driver memory free: devicePtr2" in result
        assert "// HIP driver memory free: devicePtr" in result
        assert (
            "// HIP virtual memory unmap: pointer: virtualAddress, " "bytes: (n * 4)"
        ) in result
        assert "// HIP virtual memory release allocation: importedHandle" in result
        assert "// HIP virtual memory release allocation: allocationHandle" in result
        assert (
            result.count(
                "// HIP virtual memory free address: pointer: virtualAddress, "
                "bytes: (n * 4)"
            )
            == 2
        )
        assert "// HIP memory pool destroy: pool" in result
        assert "workgroupBarrier();" not in result
        assert "var err: hipError_t = hipSuccess;" in result
        assert "if ((err != hipSuccess))" in result
        assert "err = hipSuccess;" in result
        assert "hipMalloc(ptr<ptr<void>>((&d)), (n * 4))" not in result
        assert "hipExtMallocWithFlags(" not in result
        assert "hipMallocAsync(" not in result
        assert "hipMallocFromPoolAsync(" not in result
        assert "hipFreeAsync(" not in result
        assert "hipMemPoolCreate(" not in result
        assert "hipMemPoolDestroy(" not in result
        assert "hipMemPoolTrimTo(" not in result
        assert "hipMemPoolSetAttribute(" not in result
        assert "hipMemPoolGetAttribute(" not in result
        assert "hipMemPoolSetAccess(" not in result
        assert "hipMemPoolGetAccess(" not in result
        assert "hipMemPoolExportToShareableHandle(" not in result
        assert "hipMemPoolImportFromShareableHandle(" not in result
        assert "hipMemPoolExportPointer(" not in result
        assert "hipMemPoolImportPointer(" not in result
        assert "hipDeviceGetDefaultMemPool(" not in result
        assert "hipDeviceSetMemPool(" not in result
        assert "hipDeviceGetMemPool(" not in result
        assert "hipMemPrefetchAsync(" not in result
        assert "hipMemPrefetchAsync_v2(" not in result
        assert "hipMemAdvise(" not in result
        assert "hipMemAdvise_v2(" not in result
        assert "hipMemRangeGetAttribute(" not in result
        assert "hipMemRangeGetAttributes(" not in result
        assert "hipStreamAttachMemAsync(" not in result
        assert "hipMemAlloc(" not in result
        assert "hipMemAllocPitch(" not in result
        assert "hipMemFree(" not in result
        assert "hipMemAllocHost(" not in result
        assert "hipMemHostAlloc(" not in result
        assert "hipMemFreeHost(" not in result
        assert "hipMemHostGetDevicePointer(" not in result
        assert "hipMemGetAddressRange(" not in result
        assert "hipMemcpyHtoD(" not in result
        assert "hipMemcpyHtoDAsync(" not in result
        assert "hipMemcpyDtoH(" not in result
        assert "hipMemcpyDtoHAsync(" not in result
        assert "hipMemcpyDtoD(" not in result
        assert "hipMemcpyDtoDAsync(" not in result
        assert "hipMemsetD8(" not in result
        assert "hipMemsetD8Async(" not in result
        assert "hipMemsetD16(" not in result
        assert "hipMemsetD16Async(" not in result
        assert "hipMemsetD32(" not in result
        assert "hipMemsetD32Async(" not in result
        assert "hipIpcGetMemHandle(" not in result
        assert "hipIpcOpenMemHandle(" not in result
        assert "hipIpcCloseMemHandle(" not in result
        assert "hipIpcGetEventHandle(" not in result
        assert "hipIpcOpenEventHandle(" not in result
        assert "hipMemGetAllocationGranularity(" not in result
        assert "hipMemCreate(" not in result
        assert "hipMemRelease(" not in result
        assert "hipMemAddressReserve(" not in result
        assert "hipMemAddressFree(" not in result
        assert "hipMemMap(" not in result
        assert "hipMemUnmap(" not in result
        assert "hipMemSetAccess(" not in result
        assert "hipMemGetAccess(" not in result
        assert "hipMemGetAllocationPropertiesFromHandle(" not in result
        assert "hipMemRetainAllocationHandle(" not in result
        assert "hipMemExportToShareableHandle(" not in result
        assert "hipMemImportFromShareableHandle(" not in result
        assert "hipProfilerStart(" not in result
        assert "hipProfilerStop(" not in result
        assert "hipImportExternalMemory(" not in result
        assert "hipDestroyExternalMemory(" not in result
        assert "hipExternalMemoryGetMappedBuffer(" not in result
        assert "hipExternalMemoryGetMappedMipmappedArray(" not in result
        assert "hipFreeMipmappedArray(" not in result
        assert "hipImportExternalSemaphore(" not in result
        assert "hipDestroyExternalSemaphore(" not in result
        assert "hipSignalExternalSemaphoresAsync(" not in result
        assert "hipWaitExternalSemaphoresAsync(" not in result
        assert "hipGraphicsGLRegisterBuffer(" not in result
        assert "hipGraphicsGLRegisterImage(" not in result
        assert "hipGraphicsMapResources(" not in result
        assert "hipGraphicsUnmapResources(" not in result
        assert "hipGraphicsResourceGetMappedPointer(" not in result
        assert "hipGraphicsSubResourceGetMappedArray(" not in result
        assert "hipGraphicsUnregisterResource(" not in result
        assert "hipHostMalloc(" not in result
        assert "hipHostAlloc(" not in result
        assert "hipHostRegister(" not in result
        assert "hipHostGetDevicePointer(" not in result
        assert "hipHostGetFlags(" not in result
        assert "hipMallocPitch(" not in result
        assert "hipMallocArray(" not in result
        assert "hipMalloc3D(" not in result
        assert "hipMalloc3DArray(" not in result
        assert "hipArrayCreate(" not in result
        assert "hipArray3DCreate(" not in result
        assert "hipArrayGetDescriptor(" not in result
        assert "hipArray3DGetDescriptor(" not in result
        assert "hipArrayGetInfo(" not in result
        assert "hipMallocMipmappedArray(" not in result
        assert "hipMipmappedArrayCreate(" not in result
        assert "hipGetMipmappedArrayLevel(" not in result
        assert "hipMipmappedArrayGetLevel(" not in result
        assert "hipMipmappedArrayDestroy(" not in result
        assert "hipMemcpyWithStream(" not in result
        assert "hipMemcpyPeer(" not in result
        assert "hipMemcpyPeerAsync(" not in result
        assert "hipMemcpy2D(" not in result
        assert "hipMemcpy2DAsync(" not in result
        assert "hipMemcpyToArray(" not in result
        assert "hipMemcpyToArrayAsync(" not in result
        assert "hipMemcpyFromArray(" not in result
        assert "hipMemcpyFromArrayAsync(" not in result
        assert "hipMemcpy2DToArray(" not in result
        assert "hipMemcpy2DToArrayAsync(" not in result
        assert "hipMemcpy2DFromArray(" not in result
        assert "hipMemcpy2DFromArrayAsync(" not in result
        assert "hipMemcpyArrayToArray(" not in result
        assert "hipMemcpy2DArrayToArray(" not in result
        assert "hipMemcpy3D(" not in result
        assert "hipMemcpy3DAsync(" not in result
        assert "hipDrvMemcpy3D(" not in result
        assert "hipDrvMemcpy3DAsync(" not in result
        assert "hipMemcpyParam2D(" not in result
        assert "hipMemcpyParam2DAsync(" not in result
        assert "hipMemcpyBatchAsync(" not in result
        assert "hipMemcpy3DBatchAsync(" not in result
        assert "hipMemcpy3DPeer(" not in result
        assert "hipMemcpy3DPeerAsync(" not in result
        assert "hipMemcpyAtoH(" not in result
        assert "hipMemcpyAtoHAsync(" not in result
        assert "hipMemcpyHtoA(" not in result
        assert "hipMemcpyHtoAAsync(" not in result
        assert "hipMemcpyAtoD(" not in result
        assert "hipMemcpyDtoA(" not in result
        assert "hipMemcpyAtoA(" not in result
        assert "hipMemcpyToSymbol(" not in result
        assert "hipMemcpyToSymbolAsync(" not in result
        assert "hipMemcpyFromSymbol(" not in result
        assert "hipMemcpyFromSymbolAsync(" not in result
        assert "hipGetSymbolAddress(" not in result
        assert "hipGetSymbolSize(" not in result
        assert "hipMemGetInfo(" not in result
        assert "hipPointerGetAttributes(" not in result
        assert "hipDrvPointerGetAttributes(" not in result
        assert "hipPointerGetAttribute(" not in result
        assert "hipPointerSetAttribute(" not in result
        assert "hipMemPtrGetInfo(" not in result
        assert "hipMemsetD2D8(" not in result
        assert "hipMemsetD2D8Async(" not in result
        assert "hipMemsetD2D16(" not in result
        assert "hipMemsetD2D16Async(" not in result
        assert "hipMemsetD2D32(" not in result
        assert "hipMemsetD2D32Async(" not in result
        assert "hipMemset2D(" not in result
        assert "hipMemset2DAsync(" not in result
        assert "hipMemset3D(" not in result
        assert "hipMemset3DAsync(" not in result
        assert "hipGetChannelDesc(" not in result
        assert "hipCreateTextureObject(" not in result
        assert "hipTexObjectCreate(" not in result
        assert "hipGetTextureObjectResourceDesc(" not in result
        assert "hipGetTextureObjectTextureDesc(" not in result
        assert "hipGetTextureObjectResourceViewDesc(" not in result
        assert "hipTexObjectGetResourceDesc(" not in result
        assert "hipTexObjectGetTextureDesc(" not in result
        assert "hipTexObjectGetResourceViewDesc(" not in result
        assert "hipCreateSurfaceObject(" not in result
        assert "hipDestroyTextureObject(" not in result
        assert "hipTexObjectDestroy(" not in result
        assert "hipDestroySurfaceObject(" not in result
        assert "hipHostUnregister(" not in result
        assert "hipHostFree(" not in result
        assert "hipFreeHost(" not in result
        assert "hipFreeArray(" not in result
        assert "hipArrayDestroy(" not in result
        assert "err = hipDeviceSynchronize();" not in result

    def test_hip_runtime_error_wrapper_unwraps_runtime_calls(self):
        code = """
        void host(float* h, size_t bytes, hipStream_t stream) {
            float* d;
            HIP_CHECK(hipMalloc((void**)&d, bytes));
            HIP_CHECK(hipMemcpyAsync(d, h, bytes, hipMemcpyHostToDevice, stream));
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "// HIP memory allocate: d, bytes: bytes" in result
        assert (
            "// HIP memory copy: h -> d, bytes: bytes, "
            "kind: hipMemcpyHostToDevice, stream: stream"
        ) in result
        assert "HIP_CHECK(" not in result
        assert "hipMalloc(" not in result
        assert "hipMemcpyAsync(" not in result

    def test_hip_memory_pointer_occupancy_expression_contexts_emit_status(self):
        code = """
        hipError_t memoryExpressions(
            size_t bytes,
            hipStream_t stream,
            hipMemPool_t pool,
            bool retry
        ) {
            float* devicePtr;
            float* managedPtr;
            float* pooledPtr;
            float* hostPtr;
            float* pitchedPtr;
            size_t pitch;
            size_t freeMem;
            size_t totalMem;
            size_t pointerSize;
            void* virtualAddress;
            void* preferredAddress;
            hipDeviceptr_t driverPtr;
            hipDeviceptr_t driverPitchedPtr;
            hipMemGenericAllocationHandle_t allocationHandle;
            hipMemPoolProps poolProps;
            hipMemLocation location;
            hipMemAccessDesc accessDesc;
            hipPointerAttribute_t pointerAttrs;
            hipPointer_attribute pointerAttribute;
            void* attributeData;
            unsigned long long accessFlags;
            int pointerAttrValue;
            int gridSize;
            int blockSize;
            int activeBlocks;
            void* kernel;
            bool allocated =
                hipMalloc((void**)&devicePtr, bytes) == hipSuccess;
            bool managed =
                hipMallocManaged((void**)&managedPtr, bytes) == hipSuccess;
            bool extended =
                hipExtMallocWithFlags(
                    (void**)&devicePtr,
                    bytes,
                    hipDeviceMallocDefault
                ) == hipSuccess;
            bool asyncAllocated =
                hipMallocAsync((void**)&devicePtr, bytes, stream) == hipSuccess;
            bool pooled =
                hipMallocFromPoolAsync(
                    (void**)&pooledPtr,
                    bytes,
                    pool,
                    stream
                ) == hipSuccess;
            bool hostAllocated =
                hipHostMalloc(
                    (void**)&hostPtr,
                    bytes,
                    hipHostMallocMapped
                ) == hipSuccess;
            bool pitched =
                hipMallocPitch((void**)&pitchedPtr, &pitch, bytes, 4) == hipSuccess;
            bool poolCreated =
                hipMemPoolCreate(&pool, &poolProps) == hipSuccess;
            bool infoReady = hipMemGetInfo(&freeMem, &totalMem) == hipSuccess;
            bool pointerReady =
                hipPointerGetAttributes(&pointerAttrs, devicePtr) == hipSuccess;
            bool driverPointerReady =
                hipDrvPointerGetAttributes(
                    1,
                    &pointerAttribute,
                    &attributeData,
                    driverPtr
                ) == hipSuccess;
            bool pointerAttrReady =
                hipPointerGetAttribute(
                    &pointerAttrValue,
                    hipPointerAttributeMemoryType,
                    devicePtr
                ) == hipSuccess;
            bool pointerAttrSet =
                hipPointerSetAttribute(
                    &pointerAttrValue,
                    hipPointerAttributeMemoryType,
                    devicePtr
                ) == hipSuccess;
            bool pointerInfoReady =
                hipMemPtrGetInfo(devicePtr, &pointerSize) == hipSuccess;
            bool occupancyReady =
                hipOccupancyMaxPotentialBlockSize(
                    &gridSize,
                    &blockSize,
                    kernel,
                    0,
                    0
                ) == hipSuccess;
            bool occupancyVariableReady =
                hipOccupancyMaxPotentialBlockSizeVariableSMemWithFlags(
                    &gridSize,
                    &blockSize,
                    kernel,
                    0,
                    256,
                    1
                ) == hipSuccess;
            bool activeReady =
                hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
                    &activeBlocks,
                    kernel,
                    blockSize,
                    0,
                    1
                ) == hipSuccess;
            if (hipMemAlloc(&driverPtr, bytes) != hipSuccess) {
                return hipMemGetAddressRange(
                    &driverPitchedPtr,
                    &pointerSize,
                    driverPtr
                );
            }
            if (hipMemAllocPitch(&driverPitchedPtr, &pitch, bytes, 4, 4) == hipSuccess) {
                hipError_t selectedDriver =
                    retry ? hipMemFree(driverPitchedPtr) : hipMemAllocHost(&hostPtr, bytes);
                return selectedDriver;
            }
            if (hipMemAddressReserve(&virtualAddress, bytes, 0, preferredAddress, 0) == hipSuccess) {
                hipError_t selectedVirtual =
                    retry ? hipMemMap(virtualAddress, bytes, 0, allocationHandle, 0) : hipMemSetAccess(virtualAddress, bytes, &accessDesc, 1);
                return selectedVirtual;
            }
            if (hipMemGetAccess(&accessFlags, &location, virtualAddress) == hipSuccess) {
                return hipMemAddressFree(virtualAddress, bytes);
            }
            hipError_t selected =
                retry ? hipFree(devicePtr) : hipMemPoolDestroy(pool);
            return selected;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "var allocated: bool = ((/* HIP memory allocate: devicePtr, "
            "bytes: bytes */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var managed: bool = ((/* HIP memory allocate: managedPtr, "
            "bytes: bytes */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var extended: bool = ((/* HIP extended memory allocate: "
            "devicePtr, bytes: bytes, flags: hipDeviceMallocDefault */ hipSuccess) "
            "== hipSuccess);"
        ) in result
        assert (
            "var pooled: bool = ((/* HIP async memory allocate from pool: "
            "pooledPtr, bytes: bytes, pool: pool, stream: stream */ hipSuccess) "
            "== hipSuccess);"
        ) in result
        assert (
            "var hostAllocated: bool = ((/* HIP host memory allocate: hostPtr, "
            "bytes: bytes, flags: hipHostMallocMapped */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var infoReady: bool = ((/* HIP memory info: free output: freeMem, "
            "total output: totalMem */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var pointerReady: bool = ((/* HIP pointer attributes: output: "
            "pointerAttrs, pointer: devicePtr */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var driverPointerReady: bool = ((/* HIP driver pointer attributes: "
            "count: 1, attributes: (&pointerAttribute), data: (&attributeData), "
            "pointer: driverPtr */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var pointerAttrSet: bool = ((/* HIP pointer set attribute: value: "
            "pointerAttrValue, attribute: hipPointerAttributeMemoryType, "
            "pointer: devicePtr */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var occupancyReady: bool = ((/* HIP occupancy max potential block "
            "size: grid output: gridSize, block output: blockSize, kernel: "
            "kernel, dynamic shared memory: 0, block size limit: 0 */ hipSuccess) "
            "== hipSuccess);"
        ) in result
        assert (
            "var activeReady: bool = ((/* HIP occupancy active blocks per "
            "multiprocessor: output: activeBlocks, kernel: kernel, block size: "
            "blockSize, dynamic shared memory: 0, flags: 1 */ hipSuccess) "
            "== hipSuccess);"
        ) in result
        assert (
            "if (((/* HIP driver memory allocate: output: driverPtr, "
            "bytes: bytes */ hipSuccess) != hipSuccess))"
        ) in result
        assert (
            "return (/* HIP driver memory address range: base output: "
            "driverPitchedPtr, size output: pointerSize, pointer: driverPtr */ "
            "hipSuccess);"
        ) in result
        assert (
            "var selectedDriver: hipError_t = (retry ? "
            "(/* HIP driver memory free: driverPitchedPtr */ hipSuccess) : "
            "(/* HIP driver host memory allocate: output: hostPtr, bytes: bytes */ "
            "hipSuccess));"
        ) in result
        assert (
            "var selectedVirtual: hipError_t = (retry ? "
            "(/* HIP virtual memory map: pointer: virtualAddress, bytes: bytes, "
            "offset: 0, handle: allocationHandle, flags: 0 */ hipSuccess) : "
            "(/* HIP virtual memory set access: pointer: virtualAddress, "
            "bytes: bytes, descriptors: (&accessDesc), count: 1 */ hipSuccess));"
        ) in result
        assert (
            "return (/* HIP virtual memory free address: pointer: "
            "virtualAddress, bytes: bytes */ hipSuccess);"
        ) in result
        assert (
            "var selected: hipError_t = (retry ? "
            "(/* HIP memory free: devicePtr */ hipSuccess) : "
            "(/* HIP memory pool destroy: pool */ hipSuccess));"
        ) in result
        for function_name in [
            "hipMalloc",
            "hipMallocManaged",
            "hipExtMallocWithFlags",
            "hipMallocAsync",
            "hipMallocFromPoolAsync",
            "hipHostMalloc",
            "hipMallocPitch",
            "hipMemPoolCreate",
            "hipMemGetInfo",
            "hipPointerGetAttributes",
            "hipDrvPointerGetAttributes",
            "hipPointerGetAttribute",
            "hipPointerSetAttribute",
            "hipMemPtrGetInfo",
            "hipOccupancyMaxPotentialBlockSize",
            "hipOccupancyMaxPotentialBlockSizeVariableSMemWithFlags",
            "hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags",
            "hipMemAlloc",
            "hipMemGetAddressRange",
            "hipMemAllocPitch",
            "hipMemFree",
            "hipMemAllocHost",
            "hipMemAddressReserve",
            "hipMemMap",
            "hipMemSetAccess",
            "hipMemGetAccess",
            "hipMemAddressFree",
            "hipFree",
            "hipMemPoolDestroy",
        ]:
            assert f"{function_name}(" not in result

    def test_hip_array_mipmapped_expression_contexts_emit_status(self):
        code = """
        hipError_t acceptStatus(hipError_t status) {
            return status;
        }

        hipError_t arrayMipmapExpressions(
            HIP_ARRAY_DESCRIPTOR* arrayDesc,
            HIP_ARRAY3D_DESCRIPTOR* array3DDesc,
            hipChannelFormatDesc* channelDesc,
            hipExtent extent,
            size_t width,
            bool release
        ) {
            hipArray_t array;
            hipArray_t array3D;
            hipArray_t levelArray;
            hipMipmappedArray_t mipmappedArray;
            bool allocated =
                hipMallocArray(
                    &array,
                    channelDesc,
                    width,
                    4,
                    hipArrayDefault
                ) == hipSuccess;
            bool allocated3D =
                hipMalloc3DArray(
                    &array3D,
                    channelDesc,
                    extent,
                    hipArrayLayered
                ) == hipSuccess;
            bool created = hipArrayCreate(&array, arrayDesc) == hipSuccess;
            if (hipArray3DCreate(&array3D, array3DDesc) != hipSuccess) {
                return hipArrayDestroy(array3D);
            }
            if (hipMallocMipmappedArray(
                &mipmappedArray,
                channelDesc,
                extent,
                4,
                hipArrayDefault
            ) == hipSuccess) {
                hipError_t selectedLevel =
                    release ? hipMipmappedArrayDestroy(mipmappedArray) : hipGetMipmappedArrayLevel(&levelArray, mipmappedArray, 1);
                return selectedLevel;
            }
            hipError_t selectedCreate =
                release ? hipFreeArray(array) : hipMipmappedArrayCreate(&mipmappedArray, array3DDesc, 3);
            return acceptStatus(
                release ? hipMipmappedArrayGetLevel(&levelArray, mipmappedArray, 2) : hipArrayDestroy(array)
            );
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "var allocated: bool = ((/* HIP array allocate: array, desc: "
            "channelDesc, width: width, height: 4, flags: hipArrayDefault */ "
            "hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var allocated3D: bool = ((/* HIP 3D array allocate: array3D, "
            "desc: channelDesc, extent: extent, flags: hipArrayLayered */ "
            "hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var created: bool = ((/* HIP array create: output: array, "
            "descriptor: arrayDesc */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "if (((/* HIP 3D array create: output: array3D, "
            "descriptor: array3DDesc */ hipSuccess) != hipSuccess))"
        ) in result
        assert "return (/* HIP array free: array3D */ hipSuccess);" in result
        assert (
            "if (((/* HIP mipmapped array allocate: output: mipmappedArray, "
            "desc: channelDesc, extent: extent, levels: 4, "
            "flags: hipArrayDefault */ hipSuccess) == hipSuccess))"
        ) in result
        assert (
            "var selectedLevel: hipError_t = (release ? (/* HIP free "
            "mipmapped array: mipmappedArray */ hipSuccess) : (/* HIP "
            "mipmapped array get level: output: levelArray, mipmapped array: "
            "mipmappedArray, level: 1 */ hipSuccess));"
        ) in result
        assert (
            "var selectedCreate: hipError_t = (release ? (/* HIP array free: "
            "array */ hipSuccess) : (/* HIP mipmapped array create: output: "
            "mipmappedArray, descriptor: array3DDesc, levels: 3 */ hipSuccess));"
        ) in result
        assert (
            "return acceptStatus((release ? (/* HIP mipmapped array get level: "
            "output: levelArray, mipmapped array: mipmappedArray, level: 2 */ "
            "hipSuccess) : (/* HIP array free: array */ hipSuccess)));"
        ) in result
        for function_name in [
            "hipMallocArray",
            "hipMalloc3DArray",
            "hipArrayCreate",
            "hipArray3DCreate",
            "hipArrayDestroy",
            "hipMallocMipmappedArray",
            "hipMipmappedArrayDestroy",
            "hipGetMipmappedArrayLevel",
            "hipFreeArray",
            "hipMipmappedArrayCreate",
            "hipMipmappedArrayGetLevel",
        ]:
            assert f"{function_name}(" not in result

    def test_hip_allocation_array_outputs_clear_stale_metadata(self):
        code = """
        struct AllocOutputs {
            void* ptr;
            void* hostPtr;
            hipDeviceptr_t driverPtr;
            hipPitchedPtr pitched;
            size_t pitch;
            hipArray_t array;
            hipArray_t levelArray;
            hipMipmappedArray_t mipmap;
        };

        void queryAllocationOutputTargets(
            size_t bytes,
            size_t width,
            hipStream_t stream,
            hipMemPool_t pool,
            hipExtent extent,
            hipChannelFormatDesc* desc,
            HIP_ARRAY_DESCRIPTOR* arrayDesc,
            HIP_ARRAY3D_DESCRIPTOR* array3DDesc,
            void* devicePtr,
            void** ptrs,
            hipDeviceptr_t* driverPtrs,
            hipPitchedPtr* pitchedPtrs,
            size_t* pitches,
            hipArray_t* arrays,
            hipMipmappedArray_t* mipmaps,
            AllocOutputs* holder,
            int* values
        ) {
            size_t staleSize = 0;

            hipMemGetAddressRange((void**)&ptrs, &staleSize, devicePtr);
            hipMalloc(&ptrs[0], bytes);
            ptrs[8] = ptrs[0];

            hipMemGetAddressRange((void**)&ptrs, &staleSize, devicePtr);
            hipMallocManaged(&ptrs[1], bytes);
            ptrs[9] = ptrs[1];

            hipMemGetAddressRange((void**)&ptrs, &staleSize, devicePtr);
            hipExtMallocWithFlags(&ptrs[2], bytes, hipDeviceMallocDefault);
            ptrs[10] = ptrs[2];

            hipMemGetAddressRange((void**)&ptrs, &staleSize, devicePtr);
            hipMallocAsync(&ptrs[3], bytes, stream);
            ptrs[11] = ptrs[3];

            hipMemGetAddressRange((void**)&ptrs, &staleSize, devicePtr);
            hipMallocFromPoolAsync(&ptrs[4], bytes, pool, stream);
            ptrs[12] = ptrs[4];

            hipMemGetAddressRange((void**)&ptrs, &staleSize, devicePtr);
            hipHostMalloc(&ptrs[5], bytes, hipHostMallocMapped);
            ptrs[13] = ptrs[5];

            hipMemGetAddressRange((void**)&ptrs, &staleSize, devicePtr);
            hipHostAlloc(&ptrs[6], bytes, hipHostMallocDefault);
            ptrs[14] = ptrs[6];

            hipMemGetAddressRange((void**)&ptrs, &staleSize, devicePtr);
            hipMemGetAddressRange((void**)&pitches, &staleSize, devicePtr);
            hipMallocPitch(&ptrs[7], &pitches[0], width, 4);
            ptrs[15] = ptrs[7];
            values[0] = pitches[0];

            hipMemGetAddressRange((void**)&pitchedPtrs, &staleSize, devicePtr);
            hipMalloc3D(&pitchedPtrs[0], extent);
            values[1] = pitchedPtrs[0].pitch;

            hipMemGetAddressRange((void**)&driverPtrs, &staleSize, devicePtr);
            hipMemAlloc(&driverPtrs[0], bytes);
            driverPtrs[8] = driverPtrs[0];

            hipMemGetAddressRange((void**)&driverPtrs, &staleSize, devicePtr);
            hipMemGetAddressRange((void**)&pitches, &staleSize, devicePtr);
            hipMemAllocPitch(&driverPtrs[1], &pitches[1], width, 4, 4);
            driverPtrs[9] = driverPtrs[1];
            values[2] = pitches[1];

            hipMemGetAddressRange((void**)&ptrs, &staleSize, devicePtr);
            hipMemAllocHost(&ptrs[16], bytes);
            ptrs[17] = ptrs[16];

            hipMemGetAddressRange((void**)&ptrs, &staleSize, devicePtr);
            hipMemHostAlloc(&ptrs[18], bytes, hipHostMallocDefault);
            ptrs[19] = ptrs[18];

            hipMemGetAddressRange((void**)&arrays, &staleSize, devicePtr);
            hipMallocArray(&arrays[0], desc, width, 4, hipArrayDefault);
            arrays[8] = arrays[0];

            hipMemGetAddressRange((void**)&arrays, &staleSize, devicePtr);
            hipMalloc3DArray(&arrays[1], desc, extent, hipArrayLayered);
            arrays[9] = arrays[1];

            hipMemGetAddressRange((void**)&arrays, &staleSize, devicePtr);
            hipArrayCreate(&arrays[2], arrayDesc);
            arrays[10] = arrays[2];

            hipMemGetAddressRange((void**)&arrays, &staleSize, devicePtr);
            hipArray3DCreate(&arrays[3], array3DDesc);
            arrays[11] = arrays[3];

            hipMemGetAddressRange((void**)&mipmaps, &staleSize, devicePtr);
            hipMallocMipmappedArray(
                &mipmaps[0],
                desc,
                extent,
                4,
                hipArrayDefault
            );
            mipmaps[4] = mipmaps[0];

            hipMemGetAddressRange((void**)&mipmaps, &staleSize, devicePtr);
            hipMipmappedArrayCreate(&mipmaps[1], array3DDesc, 3);
            mipmaps[5] = mipmaps[1];

            hipMemGetAddressRange((void**)&arrays, &staleSize, devicePtr);
            hipGetMipmappedArrayLevel(&arrays[4], mipmaps[0], 1);
            arrays[12] = arrays[4];

            hipMemGetAddressRange((void**)&arrays, &staleSize, devicePtr);
            hipMipmappedArrayGetLevel(&arrays[5], mipmaps[1], 2);
            arrays[13] = arrays[5];

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipMalloc(&holder->ptr, bytes);
            ptrs[20] = holder->ptr;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipMallocPitch(&holder->hostPtr, &holder->pitch, width, 4);
            ptrs[21] = holder->hostPtr;
            values[3] = holder->pitch;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipMemAlloc(&holder->driverPtr, bytes);
            driverPtrs[10] = holder->driverPtr;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipMalloc3D(&holder->pitched, extent);
            values[4] = holder->pitched.pitch;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipMallocArray(&holder->array, desc, width, 4, hipArrayDefault);
            arrays[14] = holder->array;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipMallocMipmappedArray(
                &holder->mipmap,
                desc,
                extent,
                2,
                hipArrayDefault
            );
            mipmaps[6] = holder->mipmap;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipGetMipmappedArrayLevel(&holder->levelArray, holder->mipmap, 0);
            arrays[15] = holder->levelArray;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "// HIP memory allocate: ptrs[0], bytes: bytes" in result
        assert "// HIP memory allocate: ptrs[1], bytes: bytes" in result
        assert (
            "// HIP extended memory allocate: ptrs[2], bytes: bytes, "
            "flags: hipDeviceMallocDefault"
        ) in result
        assert (
            "// HIP async memory allocate: ptrs[3], bytes: bytes, stream: stream"
            in result
        )
        assert (
            "// HIP async memory allocate from pool: ptrs[4], bytes: bytes, "
            "pool: pool, stream: stream"
        ) in result
        assert (
            "// HIP host memory allocate: ptrs[5], bytes: bytes, "
            "flags: hipHostMallocMapped"
        ) in result
        assert (
            "// HIP host memory allocate: ptrs[6], bytes: bytes, "
            "flags: hipHostMallocDefault"
        ) in result
        assert (
            "// HIP pitched memory allocate: ptrs[7], pitch: pitches[0], "
            "width: width, height: 4"
        ) in result
        assert "// HIP 3D memory allocate: pitchedPtrs[0], extent: extent" in result
        assert (
            "// HIP driver memory allocate: output: driverPtrs[0], bytes: bytes"
            in result
        )
        assert (
            "// HIP driver pitched memory allocate: output: driverPtrs[1], "
            "pitch output: pitches[1], width: width, height: 4, element bytes: 4"
        ) in result
        assert (
            "// HIP driver host memory allocate: output: ptrs[16], bytes: bytes"
            in result
        )
        assert (
            "// HIP driver host memory allocate: output: ptrs[18], bytes: bytes, "
            "flags: hipHostMallocDefault"
        ) in result
        assert (
            "// HIP array allocate: arrays[0], desc: desc, width: width, "
            "height: 4, flags: hipArrayDefault"
        ) in result
        assert (
            "// HIP 3D array allocate: arrays[1], desc: desc, extent: extent, "
            "flags: hipArrayLayered"
        ) in result
        assert "// HIP array create: output: arrays[2], descriptor: arrayDesc" in result
        assert (
            "// HIP 3D array create: output: arrays[3], descriptor: array3DDesc"
            in result
        )
        assert (
            "// HIP mipmapped array allocate: output: mipmaps[0], desc: desc, "
            "extent: extent, levels: 4, flags: hipArrayDefault"
        ) in result
        assert (
            "// HIP mipmapped array create: output: mipmaps[1], "
            "descriptor: array3DDesc, levels: 3"
        ) in result
        assert (
            "// HIP mipmapped array get level: output: arrays[4], "
            "mipmapped array: mipmaps[0], level: 1"
        ) in result
        assert (
            "// HIP mipmapped array get level: output: arrays[5], "
            "mipmapped array: mipmaps[1], level: 2"
        ) in result
        assert "// HIP memory allocate: holder->ptr, bytes: bytes" in result
        assert (
            "// HIP pitched memory allocate: holder->hostPtr, "
            "pitch: holder->pitch, width: width, height: 4"
        ) in result
        assert (
            "// HIP driver memory allocate: output: holder->driverPtr, bytes: bytes"
            in result
        )
        assert "// HIP 3D memory allocate: holder->pitched, extent: extent" in result
        assert (
            "// HIP array allocate: holder->array, desc: desc, width: width, "
            "height: 4, flags: hipArrayDefault"
        ) in result
        assert (
            "// HIP mipmapped array allocate: output: holder->mipmap, desc: desc, "
            "extent: extent, levels: 2, flags: hipArrayDefault"
        ) in result
        assert (
            "// HIP mipmapped array get level: output: holder->levelArray, "
            "mipmapped array: holder->mipmap, level: 0"
        ) in result

        for snippet in [
            "ptrs[8] = ptrs[0];",
            "ptrs[9] = ptrs[1];",
            "ptrs[10] = ptrs[2];",
            "ptrs[11] = ptrs[3];",
            "ptrs[12] = ptrs[4];",
            "ptrs[13] = ptrs[5];",
            "ptrs[14] = ptrs[6];",
            "ptrs[15] = ptrs[7];",
            "values[0] = pitches[0];",
            "values[1] = pitchedPtrs[0].pitch;",
            "driverPtrs[8] = driverPtrs[0];",
            "driverPtrs[9] = driverPtrs[1];",
            "values[2] = pitches[1];",
            "ptrs[17] = ptrs[16];",
            "ptrs[19] = ptrs[18];",
            "arrays[8] = arrays[0];",
            "arrays[9] = arrays[1];",
            "arrays[10] = arrays[2];",
            "arrays[11] = arrays[3];",
            "mipmaps[4] = mipmaps[0];",
            "mipmaps[5] = mipmaps[1];",
            "arrays[12] = arrays[4];",
            "arrays[13] = arrays[5];",
            "ptrs[20] = holder->ptr;",
            "ptrs[21] = holder->hostPtr;",
            "values[3] = holder->pitch;",
            "driverPtrs[10] = holder->driverPtr;",
            "values[4] = holder->pitched.pitch;",
            "arrays[14] = holder->array;",
            "mipmaps[6] = holder->mipmap;",
            "arrays[15] = holder->levelArray;",
        ]:
            assert snippet in result

        assert "memory.addressRange.base(devicePtr)" not in result
        assert "memory.addressRange.size(devicePtr)" not in result

    def test_hip_copy_memset_symbol_expression_contexts_emit_status(self):
        code = """
        hipError_t copyExpressions(
            float* dst,
            float* src,
            hipDeviceptr_t driverDst,
            hipDeviceptr_t driverSrc,
            hipStream_t stream,
            hipArray_t array,
            bool useAsync
        ) {
            size_t bytes;
            size_t pitch;
            size_t height;
            size_t count;
            size_t symbolBytes;
            float symbol;
            hipPitchedPtr pitched;
            hipExtent extent;
            hip_Memcpy2D copy2DParams;
            void* copyParams;
            HIP_MEMCPY3D driverCopyParams;
            hipMemcpy3DPeerParms peerCopyParams;
            void** copyDsts;
            void** copySrcs;
            size_t* copySizes;
            hipMemcpyAttributes copyAttrs;
            size_t* copyAttrIndices;
            size_t failIndex;
            hipMemcpy3DBatchOp batch3DOp;
            bool copied =
                hipMemcpy(dst, src, bytes, hipMemcpyDeviceToDevice) == hipSuccess;
            bool copiedAsync =
                hipMemcpyAsync(
                    dst,
                    src,
                    bytes,
                    hipMemcpyDeviceToDevice,
                    stream
                ) == hipSuccess;
            bool copiedWithStream =
                hipMemcpyWithStream(
                    dst,
                    src,
                    bytes,
                    hipMemcpyDeviceToDevice,
                    stream
                ) == hipSuccess;
            bool copiedPeer =
                hipMemcpyPeer(dst, 1, src, 0, bytes) == hipSuccess;
            bool copied2D =
                hipMemcpy2D(
                    dst,
                    pitch,
                    src,
                    pitch,
                    bytes,
                    height,
                    hipMemcpyDeviceToDevice
                ) == hipSuccess;
            bool copiedToArray =
                hipMemcpyToArray(
                    array,
                    0,
                    0,
                    src,
                    bytes,
                    hipMemcpyDeviceToDevice
                ) == hipSuccess;
            bool copiedFromArray =
                hipMemcpyFromArray(
                    dst,
                    array,
                    0,
                    0,
                    bytes,
                    hipMemcpyDeviceToDevice
                ) == hipSuccess;
            bool copiedArray =
                hipMemcpyArrayToArray(
                    array,
                    0,
                    0,
                    array,
                    4,
                    0,
                    bytes,
                    hipMemcpyDeviceToDevice
                ) == hipSuccess;
            bool copiedParam2D =
                hipMemcpyParam2D(&copy2DParams) == hipSuccess;
            bool copied3D =
                hipMemcpy3D(&copyParams) == hipSuccess;
            bool copiedDriver3D =
                hipDrvMemcpy3D(&driverCopyParams) == hipSuccess;
            bool copiedBatch =
                hipMemcpyBatchAsync(
                    copyDsts,
                    copySrcs,
                    copySizes,
                    1,
                    &copyAttrs,
                    copyAttrIndices,
                    1,
                    &failIndex,
                    stream
                ) == hipSuccess;
            bool copiedBatch3D =
                hipMemcpy3DBatchAsync(
                    1,
                    &batch3DOp,
                    &failIndex,
                    0ull,
                    stream
                ) == hipSuccess;
            bool symbolAddressReady =
                hipGetSymbolAddress((void**)&dst, symbol) == hipSuccess;
            bool symbolSizeReady =
                hipGetSymbolSize(&symbolBytes, symbol) == hipSuccess;
            bool copiedToSymbol =
                hipMemcpyToSymbol(
                    symbol,
                    src,
                    bytes,
                    0,
                    hipMemcpyDeviceToDevice
                ) == hipSuccess;
            bool copiedFromSymbol =
                hipMemcpyFromSymbol(
                    dst,
                    symbol,
                    bytes,
                    0,
                    hipMemcpyDeviceToDevice
                ) == hipSuccess;
            bool memset1D =
                hipMemset(dst, 0, bytes) == hipSuccess;
            bool memset2D =
                hipMemset2D(dst, pitch, 0, bytes, height) == hipSuccess;
            bool memset3D =
                hipMemset3D(pitched, 0, extent) == hipSuccess;
            bool driverCopied =
                hipMemcpyHtoD(driverDst, src, bytes) == hipSuccess;
            bool driverArrayCopied =
                hipMemcpyAtoH(dst, array, 0, bytes) == hipSuccess;
            bool driverMemset =
                hipMemsetD32(driverDst, 0, count) == hipSuccess;
            bool driverMemset2D =
                hipMemsetD2D32(driverDst, pitch, 0, count, height) == hipSuccess;
            if (hipMemcpy2DFromArray(
                dst,
                pitch,
                array,
                0,
                0,
                bytes,
                height,
                hipMemcpyDeviceToDevice
            ) != hipSuccess) {
                return hipMemcpyDtoH(dst, driverSrc, bytes);
            }
            if (hipMemcpy3DPeer(&peerCopyParams) == hipSuccess) {
                return hipMemcpyAtoD(driverDst, array, 0, bytes);
            }
            hipError_t selected = useAsync ? hipMemcpy3DAsync(&copyParams, stream) : hipMemsetAsync(dst, 0, bytes, stream);
            hipError_t selectedDriver = useAsync ? hipMemcpyHtoAAsync(array, 0, src, bytes, stream) : hipMemsetD2D32Async(driverDst, pitch, 0, count, height, stream);
            return useAsync ? selected : selectedDriver;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "var copied: bool = ((/* HIP memory copy: src -> dst, bytes: bytes, "
            "kind: hipMemcpyDeviceToDevice */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var copiedAsync: bool = ((/* HIP memory copy: src -> dst, bytes: "
            "bytes, kind: hipMemcpyDeviceToDevice, stream: stream */ hipSuccess) "
            "== hipSuccess);"
        ) in result
        assert (
            "var copiedPeer: bool = ((/* HIP peer memory copy: source: src, "
            "source device: 0, destination: dst, destination device: 1, "
            "bytes: bytes */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var copied2D: bool = ((/* HIP 2D memory copy: src -> dst, dst pitch: "
            "pitch, src pitch: pitch, width: bytes, height: height, "
            "kind: hipMemcpyDeviceToDevice */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var copiedToArray: bool = ((/* HIP memory copy to array: source: "
            "src, destination array: array, w offset: 0, h offset: 0, "
            "bytes: bytes, kind: hipMemcpyDeviceToDevice */ hipSuccess) "
            "== hipSuccess);"
        ) in result
        assert (
            "var copiedParam2D: bool = ((/* HIP 2D parameterized memory copy: "
            "params: copy2DParams */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var copiedBatch: bool = ((/* HIP batched memory copy: destinations: "
            "copyDsts, sources: copySrcs, sizes: copySizes, count: 1, "
            "attributes: (&copyAttrs), attribute indices: copyAttrIndices, "
            "attribute count: 1, fail index output: failIndex, stream: stream */ "
            "hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var symbolAddressReady: bool = ((/* HIP get symbol address: "
            "output: dst, symbol: symbol */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var copiedToSymbol: bool = ((/* HIP symbol copy to: symbol, "
            "source: src, bytes: bytes, offset: 0, kind: hipMemcpyDeviceToDevice "
            "*/ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var memset2D: bool = ((/* HIP 2D memory set: dst, pitch: pitch, "
            "value: 0, width: bytes, height: height */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var driverCopied: bool = ((/* HIP driver memory copy host to device: "
            "source: src, destination: driverDst, bytes: bytes */ hipSuccess) "
            "== hipSuccess);"
        ) in result
        assert (
            "if (((/* HIP 2D memory copy from array: source array: array, "
            "w offset: 0, h offset: 0, destination: dst, destination pitch: "
            "pitch, width: bytes, height: height, kind: hipMemcpyDeviceToDevice "
            "*/ hipSuccess) != hipSuccess))"
        ) in result
        assert (
            "return (/* HIP driver memory copy device to host: source: "
            "driverSrc, destination: dst, bytes: bytes */ hipSuccess);"
        ) in result
        assert (
            "return (/* HIP driver memory copy array to device: source array: "
            "array, source offset: 0, destination device: driverDst, "
            "bytes: bytes */ hipSuccess);"
        ) in result
        assert (
            "var selected: hipError_t = (useAsync ? "
            "(/* HIP 3D memory copy: params: copyParams, stream: stream */ "
            "hipSuccess) : (/* HIP memory set: dst, value: 0, bytes: bytes, "
            "stream: stream */ hipSuccess));"
        ) in result
        assert (
            "var selectedDriver: hipError_t = (useAsync ? "
            "(/* HIP driver memory copy host to array: source host: src, "
            "destination array: array, destination offset: 0, bytes: bytes, "
            "stream: stream */ hipSuccess) : (/* HIP driver 2D memory set "
            "32-bit: pointer: driverDst, pitch: pitch, value: 0, width: count, "
            "height: height, stream: stream */ hipSuccess));"
        ) in result
        for function_name in [
            "hipMemcpy",
            "hipMemcpyAsync",
            "hipMemcpyWithStream",
            "hipMemcpyPeer",
            "hipMemcpy2D",
            "hipMemcpyToArray",
            "hipMemcpyFromArray",
            "hipMemcpyArrayToArray",
            "hipMemcpyParam2D",
            "hipMemcpy3D",
            "hipDrvMemcpy3D",
            "hipMemcpyBatchAsync",
            "hipMemcpy3DBatchAsync",
            "hipGetSymbolAddress",
            "hipGetSymbolSize",
            "hipMemcpyToSymbol",
            "hipMemcpyFromSymbol",
            "hipMemset",
            "hipMemset2D",
            "hipMemset3D",
            "hipMemcpyHtoD",
            "hipMemcpyDtoH",
            "hipMemcpyAtoH",
            "hipMemcpyHtoAAsync",
            "hipMemcpyAtoD",
            "hipMemsetD32",
            "hipMemsetD2D32",
            "hipMemsetD2D32Async",
        ]:
            assert f"{function_name}(" not in result

    def test_hip_batch_symbol_array_outputs_clear_stale_metadata(self):
        code = """
        struct BatchOutputs {
            size_t failIndex;
            void* symbolPtr;
            size_t symbolSize;
        };

        void queryBatchSymbolOutputTargets(
            void** copyDsts,
            void** copySrcs,
            size_t* copySizes,
            hipMemcpyAttributes* attrs,
            size_t* attrIndices,
            hipMemcpy3DBatchOp* batch3DOps,
            hipStream_t stream,
            void* symbol,
            void* devicePtr,
            size_t* failIndices,
            void** symbolPtrs,
            size_t* symbolSizes,
            BatchOutputs* holder,
            int* values
        ) {
            size_t staleSize = 0;

            hipMemGetAddressRange((void**)&failIndices, &staleSize, devicePtr);
            hipMemcpyBatchAsync(
                copyDsts,
                copySrcs,
                copySizes,
                1,
                attrs,
                attrIndices,
                1,
                &failIndices[0],
                stream
            );
            values[0] = failIndices[0];

            hipMemGetAddressRange((void**)&failIndices, &staleSize, devicePtr);
            hipMemcpy3DBatchAsync(
                1,
                batch3DOps,
                &failIndices[1],
                0ull,
                stream
            );
            values[1] = failIndices[1];

            hipMemGetAddressRange((void**)&symbolPtrs, &staleSize, devicePtr);
            hipGetSymbolAddress(&symbolPtrs[0], symbol);
            symbolPtrs[1] = symbolPtrs[0];

            hipMemGetAddressRange((void**)&symbolSizes, &staleSize, devicePtr);
            hipGetSymbolSize(&symbolSizes[0], symbol);
            values[2] = symbolSizes[0];

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipMemcpyBatchAsync(
                copyDsts,
                copySrcs,
                copySizes,
                1,
                attrs,
                attrIndices,
                1,
                &holder->failIndex,
                stream
            );
            values[3] = holder->failIndex;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipGetSymbolAddress(&holder->symbolPtr, symbol);
            symbolPtrs[2] = holder->symbolPtr;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipGetSymbolSize(&holder->symbolSize, symbol);
            values[4] = holder->symbolSize;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "// HIP batched memory copy: destinations: copyDsts, "
            "sources: copySrcs, sizes: copySizes, count: 1, attributes: attrs, "
            "attribute indices: attrIndices, attribute count: 1, "
            "fail index output: failIndices[0], stream: stream"
        ) in result
        assert (
            "// HIP batched 3D memory copy: count: 1, operations: batch3DOps, "
            "fail index output: failIndices[1], flags: 0ul, stream: stream"
        ) in result
        assert (
            "// HIP get symbol address: output: symbolPtrs[0], symbol: symbol" in result
        )
        assert (
            "// HIP get symbol size: output: symbolSizes[0], symbol: symbol" in result
        )
        assert (
            "// HIP batched memory copy: destinations: copyDsts, "
            "sources: copySrcs, sizes: copySizes, count: 1, attributes: attrs, "
            "attribute indices: attrIndices, attribute count: 1, "
            "fail index output: holder->failIndex, stream: stream"
        ) in result
        assert (
            "// HIP get symbol address: output: holder->symbolPtr, symbol: symbol"
            in result
        )
        assert (
            "// HIP get symbol size: output: holder->symbolSize, symbol: symbol"
            in result
        )
        assert "values[0] = failIndices[0];" in result
        assert "values[1] = failIndices[1];" in result
        assert "symbolPtrs[1] = symbolPtrs[0];" in result
        assert "values[2] = symbolSizes[0];" in result
        assert "values[3] = holder->failIndex;" in result
        assert "symbolPtrs[2] = holder->symbolPtr;" in result
        assert "values[4] = holder->symbolSize;" in result
        assert "memory.addressRange.base(devicePtr)" not in result
        assert "memory.addressRange.size(devicePtr)" not in result

    def test_hip_surface_object_descriptor_query_is_explicitly_unsupported(self):
        code = """
        void querySurfaceObject(hipSurfaceObject_t surfaceObj) {
            hipResourceDesc resourceDesc;
            hipGetSurfaceObjectResourceDesc(&resourceDesc, surfaceObj);
            hipError_t err = hipGetSurfaceObjectResourceDesc(
                &resourceDesc,
                surfaceObj
            );
            err = hipGetSurfaceObjectResourceDesc(&resourceDesc, surfaceObj);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        unsupported_query = (
            "// HIP surface object resource descriptor query not supported "
            "by HIP runtime: surface: surfaceObj, output: resourceDesc"
        )
        assert result.count(unsupported_query) == 3
        assert "var err: hipError_t = hipErrorNotSupported;" in result
        assert "err = hipErrorNotSupported;" in result
        assert "hipGetSurfaceObjectResourceDesc(" not in result

    def test_hip_object_descriptor_query_expression_contexts_emit_status(self):
        code = """
        hipError_t queryObjectExpressions(
            hipTextureObject_t texObj,
            hipSurfaceObject_t surfaceObj
        ) {
            hipResourceDesc resourceDesc;
            hipTextureDesc textureDesc;
            hipResourceViewDesc viewDesc;
            bool resourceOk =
                hipGetTextureObjectResourceDesc(&resourceDesc, texObj) == hipSuccess;
            bool textureOk =
                hipGetTextureObjectTextureDesc(&textureDesc, texObj) == hipSuccess;
            if (hipGetSurfaceObjectResourceDesc(&resourceDesc, surfaceObj) != hipSuccess) {
                return hipGetSurfaceObjectResourceDesc(&resourceDesc, surfaceObj);
            }
            if (hipTexObjectGetResourceViewDesc(&viewDesc, texObj) == hipSuccess) {
                return hipTexObjectGetResourceDesc(&resourceDesc, texObj);
            }
            return hipTexObjectGetTextureDesc(&textureDesc, texObj);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "var resourceOk: bool = ((/* HIP texture object get resource desc: "
            "output: resourceDesc, texture: texObj */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var textureOk: bool = ((/* HIP texture object get texture desc: "
            "output: textureDesc, texture: texObj */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "if (((/* HIP surface object resource descriptor query not supported "
            "by HIP runtime: surface: surfaceObj, output: resourceDesc */ "
            "hipErrorNotSupported) != hipSuccess))"
        ) in result
        assert (
            "return (/* HIP surface object resource descriptor query not supported "
            "by HIP runtime: surface: surfaceObj, output: resourceDesc */ "
            "hipErrorNotSupported);"
        ) in result
        assert (
            "if (((/* HIP texture object get resource view desc: output: viewDesc, "
            "texture: texObj */ hipSuccess) == hipSuccess))"
        ) in result
        assert (
            "return (/* HIP texture object get resource desc: output: resourceDesc, "
            "texture: texObj */ hipSuccess);"
        ) in result
        assert (
            "return (/* HIP texture object get texture desc: output: textureDesc, "
            "texture: texObj */ hipSuccess);"
        ) in result
        assert "hipGetTextureObjectResourceDesc(" not in result
        assert "hipGetTextureObjectTextureDesc(" not in result
        assert "hipGetSurfaceObjectResourceDesc(" not in result
        assert "hipTexObjectGetResourceViewDesc(" not in result
        assert "hipTexObjectGetResourceDesc(" not in result
        assert "hipTexObjectGetTextureDesc(" not in result

    def test_hip_object_descriptor_alias_expression_contexts_emit_status(self):
        code = """
        hipError_t acceptStatus(hipError_t status) {
            return status;
        }

        hipError_t queryObjectAliasExpressions(
            hipTextureObject_t texObj,
            hipSurfaceObject_t surfaceObj,
            bool useSurface
        ) {
            hipResourceDesc resourceDesc;
            hipTextureDesc textureDesc;
            hipResourceViewDesc viewDesc;
            bool viewReady =
                hipGetTextureObjectResourceViewDesc(&viewDesc, texObj) == hipSuccess;
            hipError_t selected = useSurface ? hipGetSurfaceObjectResourceDesc(&resourceDesc, surfaceObj) : hipTexObjectGetResourceDesc(&resourceDesc, texObj);
            hipError_t textureStatus =
                hipTexObjectGetTextureDesc(&textureDesc, texObj);
            if (hipGetTextureObjectResourceViewDesc(&viewDesc, texObj) != hipSuccess) {
                return hipGetSurfaceObjectResourceDesc(&resourceDesc, surfaceObj);
            }
            return acceptStatus(useSurface ? hipGetSurfaceObjectResourceDesc(&resourceDesc, surfaceObj) : hipGetTextureObjectTextureDesc(&textureDesc, texObj));
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "var viewReady: bool = ((/* HIP texture object get resource view "
            "desc: output: viewDesc, texture: texObj */ hipSuccess) == "
            "hipSuccess);"
        ) in result
        assert (
            "var selected: hipError_t = (useSurface ? (/* HIP surface object "
            "resource descriptor query not supported by HIP runtime: surface: "
            "surfaceObj, output: resourceDesc */ hipErrorNotSupported) : "
            "(/* HIP texture object get resource desc: output: resourceDesc, "
            "texture: texObj */ hipSuccess));"
        ) in result
        assert (
            "// HIP texture object get texture desc: output: textureDesc, "
            "texture: texObj"
        ) in result
        assert ("var textureStatus: hipError_t = hipSuccess;") in result
        assert (
            "if (((/* HIP texture object get resource view desc: output: "
            "viewDesc, texture: texObj */ hipSuccess) != hipSuccess))"
        ) in result
        assert (
            "return (/* HIP surface object resource descriptor query not "
            "supported by HIP runtime: surface: surfaceObj, output: "
            "resourceDesc */ hipErrorNotSupported);"
        ) in result
        assert (
            "return acceptStatus((useSurface ? (/* HIP surface object resource "
            "descriptor query not supported by HIP runtime: surface: "
            "surfaceObj, output: resourceDesc */ hipErrorNotSupported) : "
            "(/* HIP texture object get texture desc: output: textureDesc, "
            "texture: texObj */ hipSuccess)));"
        ) in result
        assert "hipGetTextureObjectResourceViewDesc(" not in result
        assert "hipTexObjectGetResourceDesc(" not in result
        assert "hipTexObjectGetTextureDesc(" not in result
        assert "hipGetTextureObjectTextureDesc(" not in result
        assert "hipGetSurfaceObjectResourceDesc(" not in result

    def test_hip_texture_object_descriptor_member_reads_emit_metadata_expressions(
        self,
    ):
        """Test texture object descriptor output members lower to metadata."""
        code = """
        void host(
            hipTextureObject_t texObj,
            int* ints,
            size_t* dims,
            float* floats
        ) {
            hipResourceDesc resourceDesc;
            hipResourceDesc aliasResourceDesc;
            hipTextureDesc textureDesc;
            hipTextureDesc aliasTextureDesc;
            hipResourceViewDesc viewDesc;
            hipResourceViewDesc aliasViewDesc;
            hipGetTextureObjectResourceDesc(&resourceDesc, texObj);
            ints[0] = resourceDesc.resType;
            hipGetTextureObjectTextureDesc(&textureDesc, texObj);
            ints[1] = textureDesc.filterMode;
            ints[2] = textureDesc.readMode;
            ints[3] = textureDesc.normalizedCoords;
            floats[0] = textureDesc.mipmapLevelBias;
            hipGetTextureObjectResourceViewDesc(&viewDesc, texObj);
            ints[4] = viewDesc.format;
            dims[0] = viewDesc.width;
            dims[1] = viewDesc.height;
            dims[2] = viewDesc.depth;
            dims[3] = viewDesc.firstMipmapLevel;
            dims[4] = viewDesc.lastMipmapLevel;
            dims[5] = viewDesc.firstLayer;
            dims[6] = viewDesc.lastLayer;
            textureDesc.filterMode = hipFilterModePoint;
            int manualFilter = textureDesc.filterMode;
            viewDesc.width = 64;
            size_t manualWidth = viewDesc.width;
            hipError_t resErr = hipTexObjectGetResourceDesc(&aliasResourceDesc, texObj);
            ints[5] = aliasResourceDesc.resType;
            hipError_t texErr = hipTexObjectGetTextureDesc(&aliasTextureDesc, texObj);
            ints[6] = aliasTextureDesc.maxAnisotropy;
            hipError_t viewErr = hipTexObjectGetResourceViewDesc(&aliasViewDesc, texObj);
            dims[7] = aliasViewDesc.lastLayer;
            aliasViewDesc.firstLayer++;
            size_t manualLayer = aliasViewDesc.firstLayer;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "// HIP texture object get resource desc: output: resourceDesc, "
            "texture: texObj"
        ) in result
        assert (
            "// HIP texture object get texture desc: output: textureDesc, "
            "texture: texObj"
        ) in result
        assert (
            "// HIP texture object get resource view desc: output: viewDesc, "
            "texture: texObj"
        ) in result
        assert (
            "ints[0] = (/* HIP device query: "
            "textureObject.resourceDesc.resType(texObj) */ 0);"
        ) in result
        for index, member in [
            (1, "filterMode"),
            (2, "readMode"),
            (3, "normalizedCoords"),
        ]:
            assert (
                f"ints[{index}] = (/* HIP device query: "
                f"textureObject.textureDesc.{member}(texObj) */ 0);"
            ) in result
        assert (
            "floats[0] = (/* HIP device query: "
            "textureObject.textureDesc.mipmapLevelBias(texObj) */ 0);"
        ) in result
        assert (
            "ints[4] = (/* HIP device query: "
            "textureObject.resourceViewDesc.format(texObj) */ 0);"
        ) in result
        for index, member in enumerate(
            [
                "width",
                "height",
                "depth",
                "firstMipmapLevel",
                "lastMipmapLevel",
                "firstLayer",
                "lastLayer",
            ]
        ):
            assert (
                f"dims[{index}] = (/* HIP device query: "
                f"textureObject.resourceViewDesc.{member}(texObj) */ 0);"
            ) in result
        assert "textureDesc.filterMode = hipFilterModePoint;" in result
        assert "var manualFilter: i32 = textureDesc.filterMode;" in result
        assert "viewDesc.width = 64;" in result
        assert "var manualWidth: u64 = viewDesc.width;" in result
        assert "var resErr: hipError_t = hipSuccess;" in result
        assert (
            "ints[5] = (/* HIP device query: "
            "textureObject.resourceDesc.resType(texObj) */ 0);"
        ) in result
        assert "var texErr: hipError_t = hipSuccess;" in result
        assert (
            "ints[6] = (/* HIP device query: "
            "textureObject.textureDesc.maxAnisotropy(texObj) */ 0);"
        ) in result
        assert "var viewErr: hipError_t = hipSuccess;" in result
        assert (
            "dims[7] = (/* HIP device query: "
            "textureObject.resourceViewDesc.lastLayer(texObj) */ 0);"
        ) in result
        assert "(aliasViewDesc.firstLayer++);" in result
        assert "var manualLayer: u64 = aliasViewDesc.firstLayer;" in result
        assert "ints[0] = resourceDesc.resType;" not in result
        assert "ints[1] = textureDesc.filterMode;" not in result
        assert "dims[0] = viewDesc.width;" not in result
        assert "ints[5] = aliasResourceDesc.resType;" not in result
        assert "ints[6] = aliasTextureDesc.maxAnisotropy;" not in result
        assert "dims[7] = aliasViewDesc.lastLayer;" not in result
        assert "var manualFilter: i32 = (/* HIP device query:" not in result
        assert "var manualWidth: u64 = (/* HIP device query:" not in result
        assert "var manualLayer: u64 = (/* HIP device query:" not in result

    def test_hip_texture_object_nested_descriptor_member_reads_emit_metadata_expressions(
        self,
    ):
        """Test nested texture object descriptor output members lower to metadata."""
        code = """
        void host(
            hipTextureObject_t texObj,
            int* ints,
            size_t* dims,
            void** ptrs,
            hipArray_t* arrays,
            hipMipmappedArray_t* mipmaps
        ) {
            hipResourceDesc resourceDesc;
            hipResourceDesc aliasResourceDesc;
            hipTextureDesc textureDesc;
            hipTextureDesc aliasTextureDesc;
            hipGetTextureObjectResourceDesc(&resourceDesc, texObj);
            dims[0] = resourceDesc.res.pitch2D.width;
            dims[1] = resourceDesc.res.pitch2D.height;
            dims[2] = resourceDesc.res.pitch2D.pitchInBytes;
            dims[3] = resourceDesc.res.linear.sizeInBytes;
            ints[0] = resourceDesc.res.pitch2D.desc.x;
            ints[1] = resourceDesc.res.linear.desc.f;
            ptrs[0] = resourceDesc.res.linear.devPtr;
            ptrs[1] = resourceDesc.res.pitch2D.devPtr;
            hipGetTextureObjectTextureDesc(&textureDesc, texObj);
            ints[2] = textureDesc.addressMode[0];
            ints[3] = textureDesc.addressMode[1];
            textureDesc.addressMode[0] = hipAddressModeClamp;
            int manualAddress = textureDesc.addressMode[0];
            resourceDesc.res.pitch2D.width = 32;
            size_t manualPitchWidth = resourceDesc.res.pitch2D.width;
            hipError_t resErr = hipTexObjectGetResourceDesc(
                &aliasResourceDesc,
                texObj
            );
            mipmaps[0] = aliasResourceDesc.res.mipmap.mipmap;
            arrays[0] = aliasResourceDesc.res.array.array;
            ints[5] = aliasResourceDesc.res.pitch2D.desc.y;
            hipError_t texErr = hipTexObjectGetTextureDesc(
                &aliasTextureDesc,
                texObj
            );
            ints[6] = aliasTextureDesc.addressMode[2];
            aliasTextureDesc.addressMode[1]++;
            int manualAliasAddress = aliasTextureDesc.addressMode[1];
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        for index, member in [
            (0, "res.pitch2D.width"),
            (1, "res.pitch2D.height"),
            (2, "res.pitch2D.pitchInBytes"),
            (3, "res.linear.sizeInBytes"),
        ]:
            assert (
                f"dims[{index}] = (/* HIP device query: "
                f"textureObject.resourceDesc.{member}(texObj) */ 0);"
            ) in result
        for index, member in [
            (0, "res.pitch2D.desc.x"),
            (1, "res.linear.desc.f"),
        ]:
            assert (
                f"ints[{index}] = (/* HIP device query: "
                f"textureObject.resourceDesc.{member}(texObj) */ 0);"
            ) in result
        for index, member in [(2, "addressMode[0]"), (3, "addressMode[1]")]:
            assert (
                f"ints[{index}] = (/* HIP device query: "
                f"textureObject.textureDesc.{member}(texObj) */ 0);"
            ) in result
        assert "textureDesc.addressMode[0] = hipAddressModeClamp;" in result
        assert "var manualAddress: i32 = textureDesc.addressMode[0];" in result
        assert "resourceDesc.res.pitch2D.width = 32;" in result
        assert "var manualPitchWidth: u64 = resourceDesc.res.pitch2D.width;" in result
        assert "ptrs[0] = resourceDesc.res.linear.devPtr;" in result
        assert "ptrs[1] = resourceDesc.res.pitch2D.devPtr;" in result
        assert "var resErr: hipError_t = hipSuccess;" in result
        assert "mipmaps[0] = aliasResourceDesc.res.mipmap.mipmap;" in result
        assert "arrays[0] = aliasResourceDesc.res.array.array;" in result
        assert (
            "ints[5] = (/* HIP device query: "
            "textureObject.resourceDesc.res.pitch2D.desc.y(texObj) */ 0);"
        ) in result
        assert "var texErr: hipError_t = hipSuccess;" in result
        assert (
            "ints[6] = (/* HIP device query: "
            "textureObject.textureDesc.addressMode[2](texObj) */ 0);"
        ) in result
        assert "(aliasTextureDesc.addressMode[1]++);" in result
        assert (
            "var manualAliasAddress: i32 = aliasTextureDesc.addressMode[1];" in result
        )
        assert "dims[0] = resourceDesc.res.pitch2D.width;" not in result
        assert "ints[2] = textureDesc.addressMode[0];" not in result
        assert "ints[6] = aliasTextureDesc.addressMode[2];" not in result
        assert "textureObject.resourceDesc.res.linear.devPtr(texObj)" not in result
        assert "textureObject.resourceDesc.res.pitch2D.devPtr(texObj)" not in result
        assert "textureObject.resourceDesc.res.mipmap.mipmap(texObj)" not in result
        assert "textureObject.resourceDesc.res.array.array(texObj)" not in result
        assert "var manualAddress: i32 = (/* HIP device query:" not in result
        assert "var manualPitchWidth: u64 = (/* HIP device query:" not in result
        assert "var manualAliasAddress: i32 = (/* HIP device query:" not in result

    def test_hip_texture_object_descriptor_unmapped_fields_remain_raw(self):
        code = """
        void host(
            hipTextureObject_t texObj,
            int* ints,
            float* floats,
            int index
        ) {
            hipTextureDesc textureDesc;
            hipGetTextureObjectTextureDesc(&textureDesc, texObj);
            ints[0] = textureDesc.reserved[0];
            ints[1] = textureDesc.addressMode[index];
            floats[0] = textureDesc.borderColor[index];
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "ints[0] = textureDesc.reserved[0];" in result
        assert "ints[1] = textureDesc.addressMode[index];" in result
        assert "floats[0] = textureDesc.borderColor[index];" in result
        assert "textureObject.textureDesc.reserved[0](texObj)" not in result
        assert "textureObject.textureDesc.addressMode[index](texObj)" not in result
        assert "textureObject.textureDesc.borderColor[index](texObj)" not in result

    def test_hip_texture_object_border_color_descriptor_reads_emit_metadata_expressions(
        self,
    ):
        """Test HIP texture descriptor flags and border-color outputs."""
        code = """
        void host(
            hipTextureObject_t texObj,
            unsigned int* flagsOut,
            float* floats
        ) {
            hipTextureDesc textureDesc;
            hipTextureDesc aliasTextureDesc;
            hipGetTextureObjectTextureDesc(&textureDesc, texObj);
            flagsOut[0] = textureDesc.flags;
            floats[0] = textureDesc.borderColor[0];
            floats[1] = textureDesc.borderColor[1];
            floats[2] = textureDesc.borderColor[2];
            textureDesc.borderColor[0] = 1.0;
            float manualBorder = textureDesc.borderColor[0];
            textureDesc.flags = 7;
            unsigned int manualFlags = textureDesc.flags;
            hipError_t err = hipTexObjectGetTextureDesc(&aliasTextureDesc, texObj);
            floats[3] = aliasTextureDesc.borderColor[3];
            aliasTextureDesc.borderColor[1]++;
            float manualAliasBorder = aliasTextureDesc.borderColor[1];
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "flagsOut[0] = (/* HIP device query: "
            "textureObject.textureDesc.flags(texObj) */ 0);"
        ) in result
        for index in range(3):
            assert (
                f"floats[{index}] = (/* HIP device query: "
                f"textureObject.textureDesc.borderColor[{index}](texObj) */ 0);"
            ) in result
        assert "textureDesc.borderColor[0] = 1.0;" in result
        assert "var manualBorder: f32 = textureDesc.borderColor[0];" in result
        assert "textureDesc.flags = 7;" in result
        assert "var manualFlags: u32 = textureDesc.flags;" in result
        assert "var err: hipError_t = hipSuccess;" in result
        assert (
            "floats[3] = (/* HIP device query: "
            "textureObject.textureDesc.borderColor[3](texObj) */ 0);"
        ) in result
        assert "(aliasTextureDesc.borderColor[1]++);" in result
        assert "var manualAliasBorder: f32 = aliasTextureDesc.borderColor[1];" in result
        assert "flagsOut[0] = textureDesc.flags;" not in result
        assert "floats[0] = textureDesc.borderColor[0];" not in result
        assert "floats[3] = aliasTextureDesc.borderColor[3];" not in result
        assert "var manualBorder: f32 = (/* HIP device query:" not in result
        assert "var manualFlags: u32 = (/* HIP device query:" not in result
        assert "var manualAliasBorder: f32 = (/* HIP device query:" not in result

    def test_hip_channel_descriptor_expression_contexts_emit_status(self):
        code = """
        hipError_t acceptStatus(hipError_t status) {
            return status;
        }

        hipError_t queryChannelDescriptorExpressions(
            hipArray_t array,
            bool useChannel
        ) {
            hipChannelFormatDesc channelDesc;
            HIP_ARRAY_DESCRIPTOR arrayDesc;
            HIP_ARRAY3D_DESCRIPTOR array3DDesc;
            hipExtent extent;
            unsigned int flags;
            bool channelReady =
                hipGetChannelDesc(&channelDesc, array) == hipSuccess;
            bool arrayReady =
                hipArrayGetDescriptor(&arrayDesc, array) == hipSuccess;
            if (hipArray3DGetDescriptor(&array3DDesc, array) != hipSuccess) {
                return hipArrayGetInfo(&channelDesc, &extent, &flags, array);
            }
            hipError_t selected = useChannel ? hipGetChannelDesc(&channelDesc, array) : hipArrayGetDescriptor(&arrayDesc, array);
            return acceptStatus(hipGetChannelDesc(&channelDesc, array));
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "var channelReady: bool = ((/* HIP get channel desc: output: "
            "channelDesc, array: array */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var arrayReady: bool = ((/* HIP array get descriptor: output: "
            "arrayDesc, array: array */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "if (((/* HIP array get 3D descriptor: output: array3DDesc, "
            "array: array */ hipSuccess) != hipSuccess))"
        ) in result
        assert (
            "return (/* HIP array get info: desc output: channelDesc, "
            "extent output: extent, flags output: flags, array: array */ "
            "hipSuccess);"
        ) in result
        assert (
            "var selected: hipError_t = (useChannel ? "
            "(/* HIP get channel desc: output: channelDesc, array: array */ "
            "hipSuccess) : (/* HIP array get descriptor: output: arrayDesc, "
            "array: array */ hipSuccess));"
        ) in result
        assert (
            "return acceptStatus((/* HIP get channel desc: output: "
            "channelDesc, array: array */ hipSuccess));"
        ) in result
        assert "hipGetChannelDesc(" not in result
        assert "hipArrayGetDescriptor(" not in result
        assert "hipArray3DGetDescriptor(" not in result
        assert "hipArrayGetInfo(" not in result

    def test_hip_channel_array_descriptor_member_reads_emit_metadata_expressions(
        self,
    ):
        """Test HIP descriptor member reads lower to explicit metadata."""
        code = """
        void host(hipArray_t array, int* ints, size_t* dims) {
            hipChannelFormatDesc channelDesc;
            HIP_ARRAY_DESCRIPTOR arrayDesc;
            HIP_ARRAY3D_DESCRIPTOR array3DDesc;
            hipGetChannelDesc(&channelDesc, array);
            ints[0] = channelDesc.x;
            ints[1] = channelDesc.y;
            ints[2] = channelDesc.z;
            ints[3] = channelDesc.w;
            ints[4] = channelDesc.f;
            hipArrayGetDescriptor(&arrayDesc, array);
            dims[0] = arrayDesc.Width;
            dims[1] = arrayDesc.Height;
            ints[5] = arrayDesc.Format;
            ints[6] = arrayDesc.NumChannels;
            hipError_t err = hipArray3DGetDescriptor(&array3DDesc, array);
            dims[2] = array3DDesc.Width;
            dims[3] = array3DDesc.Height;
            dims[4] = array3DDesc.Depth;
            ints[7] = array3DDesc.Format;
            ints[8] = array3DDesc.NumChannels;
            ints[9] = array3DDesc.Flags;
            channelDesc.x = 32;
            int manualChannelX = channelDesc.x;
            arrayDesc.Width = 99;
            size_t manualWidth = arrayDesc.Width;
            array3DDesc.Flags++;
            int manualFlags = array3DDesc.Flags;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "// HIP get channel desc: output: channelDesc, array: array" in result
        for index, member in enumerate(["x", "y", "z", "w", "f"]):
            assert (
                f"ints[{index}] = (/* HIP device query: "
                f"array.channelDesc.{member}(array) */ 0);"
            ) in result
        for index, member in [(0, "Width"), (1, "Height")]:
            assert (
                f"dims[{index}] = (/* HIP device query: "
                f"array.descriptor.{member}(array) */ 0);"
            ) in result
        for index, member in [(5, "Format"), (6, "NumChannels")]:
            assert (
                f"ints[{index}] = (/* HIP device query: "
                f"array.descriptor.{member}(array) */ 0);"
            ) in result
        for index, member in [(2, "Width"), (3, "Height"), (4, "Depth")]:
            assert (
                f"dims[{index}] = (/* HIP device query: "
                f"array.descriptor3D.{member}(array) */ 0);"
            ) in result
        for index, member in [(7, "Format"), (8, "NumChannels"), (9, "Flags")]:
            assert (
                f"ints[{index}] = (/* HIP device query: "
                f"array.descriptor3D.{member}(array) */ 0);"
            ) in result
        assert "channelDesc.x = 32;" in result
        assert "var manualChannelX: i32 = channelDesc.x;" in result
        assert "arrayDesc.Width = 99;" in result
        assert "var manualWidth: u64 = arrayDesc.Width;" in result
        assert "(array3DDesc.Flags++);" in result
        assert "var manualFlags: i32 = array3DDesc.Flags;" in result
        assert "ints[0] = channelDesc.x;" not in result
        assert "dims[0] = arrayDesc.Width;" not in result
        assert "dims[2] = array3DDesc.Width;" not in result
        assert "var manualChannelX: i32 = (/* HIP device query:" not in result
        assert "var manualWidth: u64 = (/* HIP device query:" not in result
        assert "var manualFlags: i32 = (/* HIP device query:" not in result

    def test_hip_array_info_descriptor_extent_member_reads_emit_metadata_expressions(
        self,
    ):
        """Test hipArrayGetInfo output struct members lower to metadata."""
        code = """
        void host(hipArray_t array, int* ints, size_t* dims, unsigned int* flagsOut) {
            hipChannelFormatDesc desc;
            hipChannelFormatDesc statusDesc;
            hipExtent extent;
            hipExtent statusExtent;
            unsigned int flags = 0;
            unsigned int statusFlags = 0;
            hipArrayGetInfo(&desc, &extent, &flags, array);
            ints[0] = desc.x;
            ints[1] = desc.y;
            ints[2] = desc.z;
            ints[3] = desc.w;
            ints[4] = desc.f;
            dims[0] = extent.width;
            dims[1] = extent.height;
            dims[2] = extent.depth;
            flagsOut[0] = flags;
            desc.x = 16;
            int manualDescX = desc.x;
            extent.width = 64;
            size_t manualWidth = extent.width;
            hipError_t err = hipArrayGetInfo(&statusDesc, &statusExtent, &statusFlags, array);
            ints[5] = statusDesc.f;
            dims[3] = statusExtent.height;
            flagsOut[1] = statusFlags;
            statusExtent.depth++;
            size_t manualDepth = statusExtent.depth;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "// HIP array get info: desc output: desc, extent output: extent, "
            "flags output: flags, array: array"
        ) in result
        for index, member in enumerate(["x", "y", "z", "w", "f"]):
            assert (
                f"ints[{index}] = (/* HIP device query: "
                f"array.info.channelDesc.{member}(array) */ 0);"
            ) in result
        for index, member in enumerate(["width", "height", "depth"]):
            assert (
                f"dims[{index}] = (/* HIP device query: "
                f"array.info.extent.{member}(array) */ 0);"
            ) in result
        assert (
            "flagsOut[0] = (/* HIP device query: array.info.flags(array) */ 0);"
            in result
        )
        assert "desc.x = 16;" in result
        assert "var manualDescX: i32 = desc.x;" in result
        assert "extent.width = 64;" in result
        assert "var manualWidth: u64 = extent.width;" in result
        assert "var err: hipError_t = hipSuccess;" in result
        assert (
            "ints[5] = (/* HIP device query: " "array.info.channelDesc.f(array) */ 0);"
        ) in result
        assert (
            "dims[3] = (/* HIP device query: " "array.info.extent.height(array) */ 0);"
        ) in result
        assert (
            "flagsOut[1] = (/* HIP device query: array.info.flags(array) */ 0);"
            in result
        )
        assert "(statusExtent.depth++);" in result
        assert "var manualDepth: u64 = statusExtent.depth;" in result
        assert "ints[0] = desc.x;" not in result
        assert "dims[0] = extent.width;" not in result
        assert "flagsOut[0] = flags;" not in result
        assert "ints[5] = statusDesc.f;" not in result
        assert "dims[3] = statusExtent.height;" not in result
        assert "flagsOut[1] = statusFlags;" not in result
        assert "var manualDescX: i32 = (/* HIP device query:" not in result
        assert "var manualWidth: u64 = (/* HIP device query:" not in result
        assert "var manualDepth: u64 = (/* HIP device query:" not in result

    def test_hip_descriptor_array_outputs_clear_stale_metadata(self):
        code = """
        void queryDescriptorArrayOutputs(
            hipDeviceptr_t devicePtr,
            hipArray_t array,
            hipTextureObject_t texObj,
            hipChannelFormatDesc* channelDescs,
            HIP_ARRAY_DESCRIPTOR* arrayDescs,
            HIP_ARRAY3D_DESCRIPTOR* array3DDescs,
            hipExtent* extents,
            unsigned int* flags,
            hipResourceDesc* resourceDescs,
            hipTextureDesc* textureDescs,
            hipResourceViewDesc* viewDescs,
            int* out,
            size_t* dims
        ) {
            size_t staleSize = 0;

            hipMemGetAddressRange((void**)&channelDescs, &staleSize, devicePtr);
            hipGetChannelDesc(&channelDescs[0], array);
            out[0] = channelDescs[0].x;

            hipMemGetAddressRange((void**)&arrayDescs, &staleSize, devicePtr);
            hipArrayGetDescriptor(&arrayDescs[0], array);
            out[1] = arrayDescs[0].NumChannels;

            hipMemGetAddressRange((void**)&array3DDescs, &staleSize, devicePtr);
            hipArray3DGetDescriptor(&array3DDescs[0], array);
            out[2] = array3DDescs[0].Flags;

            hipMemGetAddressRange((void**)&channelDescs, &staleSize, devicePtr);
            hipMemGetAddressRange((void**)&extents, &staleSize, devicePtr);
            hipMemGetAddressRange((void**)&flags, &staleSize, devicePtr);
            hipArrayGetInfo(&channelDescs[1], &extents[0], &flags[0], array);
            out[3] = channelDescs[1].y;
            dims[0] = extents[0].width;
            out[4] = flags[0];

            hipMemGetAddressRange((void**)&resourceDescs, &staleSize, devicePtr);
            hipGetTextureObjectResourceDesc(&resourceDescs[0], texObj);
            out[5] = resourceDescs[0].resType;

            hipMemGetAddressRange((void**)&textureDescs, &staleSize, devicePtr);
            hipGetTextureObjectTextureDesc(&textureDescs[0], texObj);
            out[6] = textureDescs[0].addressMode[0];

            hipMemGetAddressRange((void**)&viewDescs, &staleSize, devicePtr);
            hipGetTextureObjectResourceViewDesc(&viewDescs[0], texObj);
            dims[1] = viewDescs[0].width;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "// HIP get channel desc: output: channelDescs[0], array: array" in result
        )
        assert "out[0] = channelDescs[0].x;" in result
        assert (
            "// HIP array get descriptor: output: arrayDescs[0], array: array" in result
        )
        assert "out[1] = arrayDescs[0].NumChannels;" in result
        assert (
            "// HIP array get 3D descriptor: output: array3DDescs[0], array: array"
            in result
        )
        assert "out[2] = array3DDescs[0].Flags;" in result
        assert (
            "// HIP array get info: desc output: channelDescs[1], "
            "extent output: extents[0], flags output: flags[0], array: array"
        ) in result
        assert "out[3] = channelDescs[1].y;" in result
        assert "dims[0] = extents[0].width;" in result
        assert "out[4] = flags[0];" in result
        assert (
            "// HIP texture object get resource desc: output: resourceDescs[0], "
            "texture: texObj"
        ) in result
        assert "out[5] = resourceDescs[0].resType;" in result
        assert (
            "// HIP texture object get texture desc: output: textureDescs[0], "
            "texture: texObj"
        ) in result
        assert "out[6] = textureDescs[0].addressMode[0];" in result
        assert (
            "// HIP texture object get resource view desc: output: viewDescs[0], "
            "texture: texObj"
        ) in result
        assert "dims[1] = viewDescs[0].width;" in result
        assert "memory.addressRange.base(devicePtr)" not in result
        assert "memory.addressRange.size(devicePtr)" not in result

    def test_hip_object_lifecycle_expression_contexts_emit_status(self):
        code = """
        hipError_t lifecycleObjectExpressions(
            hipResourceDesc* resourceDesc,
            hipTextureDesc* textureDesc,
            hipResourceViewDesc* viewDesc,
            bool retry
        ) {
            hipTextureObject_t texObj;
            hipSurfaceObject_t surfObj;
            bool created =
                hipCreateTextureObject(
                    &texObj,
                    resourceDesc,
                    textureDesc,
                    viewDesc
                ) == hipSuccess;
            bool aliasCreated =
                hipTexObjectCreate(
                    &texObj,
                    resourceDesc,
                    textureDesc,
                    viewDesc
                ) == hipSuccess;
            if (hipCreateSurfaceObject(&surfObj, resourceDesc) == hipSuccess) {
                return hipDestroySurfaceObject(surfObj);
            }
            if (hipTexObjectDestroy(texObj) != hipSuccess) {
                hipError_t selected = retry ? hipDestroyTextureObject(texObj) : hipCreateSurfaceObject(&surfObj, resourceDesc);
                return selected;
            }
            return hipDestroyTextureObject(texObj);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "var created: bool = ((/* HIP texture object create: texObj, "
            "resource: resourceDesc, texture desc: textureDesc, resource view: "
            "viewDesc */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var aliasCreated: bool = ((/* HIP texture object create: texObj, "
            "resource: resourceDesc, texture desc: textureDesc, resource view: "
            "viewDesc */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "if (((/* HIP surface object create: surfObj, resource: resourceDesc */ "
            "hipSuccess) == hipSuccess))"
        ) in result
        assert (
            "return (/* HIP surface object destroy: surfObj */ hipSuccess);" in result
        )
        assert (
            "if (((/* HIP texture object destroy: texObj */ hipSuccess) != "
            "hipSuccess))"
        ) in result
        assert (
            "var selected: hipError_t = (retry ? "
            "(/* HIP texture object destroy: texObj */ hipSuccess) : "
            "(/* HIP surface object create: surfObj, resource: resourceDesc */ "
            "hipSuccess));"
        ) in result
        assert "return selected;" in result
        assert "return (/* HIP texture object destroy: texObj */ hipSuccess);" in result
        assert "hipCreateTextureObject(" not in result
        assert "hipTexObjectCreate(" not in result
        assert "hipCreateSurfaceObject(" not in result
        assert "hipDestroySurfaceObject(" not in result
        assert "hipTexObjectDestroy(" not in result
        assert "hipDestroyTextureObject(" not in result

    def test_hip_stream_event_graph_expression_contexts_emit_status(self):
        code = """
        hipError_t streamEventGraphExpressions(
            hipStream_t stream,
            hipGraph_t graph,
            hipGraphExec_t exec,
            hipEvent_t event,
            hipGraphNode_t* deps,
            size_t numDeps,
            bool replay
        ) {
            hipGraph_t captured;
            hipStreamCaptureStatus captureStatus;
            unsigned long long captureId = 0ull;
            bool capturing =
                hipStreamBeginCapture(
                    stream,
                    hipStreamCaptureModeGlobal
                ) == hipSuccess;
            bool infoReady =
                hipStreamGetCaptureInfo(
                    stream,
                    &captureStatus,
                    &captureId
                ) == hipSuccess;
            bool eventReady = hipEventQuery(event) == hipSuccess;
            if (hipStreamIsCapturing(stream, &captureStatus) != hipSuccess) {
                return hipStreamEndCapture(stream, &captured);
            }
            if (hipGraphLaunch(exec, stream) == hipSuccess) {
                hipError_t selected = replay ? hipGraphUpload(exec, stream) : hipStreamUpdateCaptureDependencies(stream, deps, numDeps, 0);
                return selected;
            }
            return hipEventRecord(event, stream);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "var capturing: bool = ((/* HIP stream begin capture: "
            "stream: stream, mode: hipStreamCaptureModeGlobal */ hipSuccess) "
            "== hipSuccess);"
        ) in result
        assert (
            "var infoReady: bool = ((/* HIP stream capture info: "
            "stream: stream, status output: captureStatus, id output: "
            "captureId */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var eventReady: bool = ((/* HIP event query: event */ hipSuccess) "
            "== hipSuccess);"
        ) in result
        assert (
            "if (((/* HIP stream is capturing: stream: stream, output: "
            "captureStatus */ hipSuccess) != hipSuccess))"
        ) in result
        assert (
            "return (/* HIP stream end capture: stream: stream, graph output: "
            "captured */ hipSuccess);"
        ) in result
        assert (
            "if (((/* HIP graph launch: exec: exec, stream: stream */ "
            "hipSuccess) == hipSuccess))"
        ) in result
        assert (
            "var selected: hipError_t = (replay ? "
            "(/* HIP graph upload: exec: exec, stream: stream */ hipSuccess) : "
            "(/* HIP stream update capture dependencies: stream: stream, "
            "dependencies: deps, count: numDeps, flags: 0 */ hipSuccess));"
        ) in result
        assert "return selected;" in result
        assert (
            "return (/* HIP event record: event, stream: stream */ hipSuccess);"
            in result
        )
        for function_name in [
            "hipStreamBeginCapture",
            "hipStreamGetCaptureInfo",
            "hipEventQuery",
            "hipStreamIsCapturing",
            "hipStreamEndCapture",
            "hipGraphLaunch",
            "hipGraphUpload",
            "hipStreamUpdateCaptureDependencies",
            "hipEventRecord",
        ]:
            assert f"{function_name}(" not in result

    def test_hip_graph_lifecycle_expression_contexts_emit_status(self):
        code = """
        hipError_t acceptStatus(hipError_t status) {
            return status;
        }

        hipError_t graphLifecycleExpressions(
            hipGraph_t source,
            hipGraphExec_t exec,
            hipGraphNode_t node,
            hipGraphNode_t* deps,
            size_t* count,
            bool cloneFirst
        ) {
            hipGraph_t graph;
            hipGraph_t clone;
            hipGraphNode_t cloneNode;
            hipGraphNode_t* nodes;
            hipGraphNode_t* roots;
            hipGraphNode_t* fromNodes;
            hipGraphNode_t* toNodes;
            hipGraphNodeType nodeType;
            hipGraphNode_t errorNode;
            char log[64];
            hipGraphExecUpdateResult updateResult;

            bool created = hipGraphCreate(&graph, 0) == hipSuccess;
            bool cloned = hipGraphClone(&clone, source) == hipSuccess;
            if (hipGraphGetNodes(graph, nodes, count) != hipSuccess) {
                return hipGraphDestroy(graph);
            }
            if (hipGraphGetRootNodes(graph, roots, count) == hipSuccess) {
                hipError_t selected = cloneFirst ? hipGraphNodeFindInClone(&cloneNode, node, clone) : hipGraphNodeGetType(node, &nodeType);
                return selected;
            }
            if (hipGraphGetEdges(graph, fromNodes, toNodes, count) != hipSuccess) {
                return hipGraphExecDestroy(exec);
            }
            hipError_t dependencyStatus = cloneFirst ? hipGraphNodeGetDependencies(node, deps, count) : hipGraphNodeGetDependentNodes(node, deps, count);
            if (hipGraphInstantiate(&exec, graph, &errorNode, log, 64) != hipSuccess) {
                return hipGraphInstantiateWithFlags(&exec, graph, 0);
            }
            if (hipGraphExecUpdate(exec, graph, &errorNode, &updateResult) == hipSuccess) {
                return dependencyStatus;
            }
            return acceptStatus(cloneFirst ? hipGraphDestroyNode(node) : hipGraphDestroy(clone));
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "var created: bool = ((/* HIP graph create: output: graph, "
            "flags: 0 */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var cloned: bool = ((/* HIP graph clone: output: clone, "
            "source: source */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "if (((/* HIP graph get nodes: graph: graph, nodes output: nodes, "
            "count output: count */ hipSuccess) != hipSuccess))"
        ) in result
        assert "return (/* HIP graph destroy: graph */ hipSuccess);" in result
        assert (
            "if (((/* HIP graph get root nodes: graph: graph, nodes output: "
            "roots, count output: count */ hipSuccess) == hipSuccess))"
        ) in result
        assert (
            "var selected: hipError_t = (cloneFirst ? (/* HIP graph node find "
            "in clone: output: cloneNode, original: node, clone graph: clone */ "
            "hipSuccess) : (/* HIP graph node get type: node: node, output: "
            "nodeType */ hipSuccess));"
        ) in result
        assert (
            "if (((/* HIP graph get edges: graph: graph, from output: fromNodes, "
            "to output: toNodes, count output: count */ hipSuccess) != "
            "hipSuccess))"
        ) in result
        assert "return (/* HIP graph exec destroy: exec */ hipSuccess);" in result
        assert (
            "var dependencyStatus: hipError_t = (cloneFirst ? (/* HIP graph "
            "node get dependencies: node: node, nodes output: deps, count "
            "output: count */ hipSuccess) : (/* HIP graph node get dependent "
            "nodes: node: node, nodes output: deps, count output: count */ "
            "hipSuccess));"
        ) in result
        assert (
            "if (((/* HIP graph instantiate: output: exec, graph: graph, "
            "error node output: errorNode, log buffer: log, log bytes: 64 */ "
            "hipSuccess) != hipSuccess))"
        ) in result
        assert (
            "return (/* HIP graph instantiate with flags: output: exec, "
            "graph: graph, flags: 0 */ hipSuccess);"
        ) in result
        assert (
            "if (((/* HIP graph exec update: exec: exec, graph: graph, "
            "error node output: errorNode, result output: updateResult */ "
            "hipSuccess) == hipSuccess))"
        ) in result
        assert "return dependencyStatus;" in result
        assert (
            "return acceptStatus((cloneFirst ? (/* HIP graph destroy node: "
            "node */ hipSuccess) : (/* HIP graph destroy: clone */ hipSuccess)));"
        ) in result
        for function_name in [
            "hipGraphCreate",
            "hipGraphClone",
            "hipGraphGetNodes",
            "hipGraphDestroy",
            "hipGraphGetRootNodes",
            "hipGraphNodeFindInClone",
            "hipGraphNodeGetType",
            "hipGraphGetEdges",
            "hipGraphExecDestroy",
            "hipGraphNodeGetDependencies",
            "hipGraphNodeGetDependentNodes",
            "hipGraphInstantiate",
            "hipGraphInstantiateWithFlags",
            "hipGraphExecUpdate",
            "hipGraphDestroyNode",
        ]:
            assert f"{function_name}(" not in result

    def test_hip_user_object_expression_contexts_emit_status(self):
        code = """
        hipError_t acceptStatus(hipError_t status) {
            return status;
        }

        hipError_t userObjectExpressions(
            hipGraph_t graph,
            hipUserObject_t userObject,
            hipHostFn_t destructor,
            void* resource,
            bool retain
        ) {
            bool created =
                hipUserObjectCreate(
                    &userObject,
                    resource,
                    destructor,
                    1,
                    0
                ) == hipSuccess;
            if (hipUserObjectRetain(userObject, 2) != hipSuccess) {
                return hipUserObjectRelease(userObject, 1);
            }
            hipError_t selected =
                retain ? hipGraphRetainUserObject(graph, userObject, 1, 0) : hipGraphReleaseUserObject(graph, userObject, 1);
            return acceptStatus(
                retain ? hipUserObjectRetain(userObject, 1) : hipUserObjectRelease(userObject, 1)
            );
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "var created: bool = ((/* HIP user object create: output: "
            "userObject, resource: resource, destructor: destructor, initial "
            "refcount: 1, flags: 0 */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "if (((/* HIP user object retain: object: userObject, count: 2 */ "
            "hipSuccess) != hipSuccess))"
        ) in result
        assert (
            "return (/* HIP user object release: object: userObject, count: 1 */ "
            "hipSuccess);"
        ) in result
        assert (
            "var selected: hipError_t = (retain ? (/* HIP graph retain user "
            "object: graph: graph, object: userObject, count: 1, flags: 0 */ "
            "hipSuccess) : (/* HIP graph release user object: graph: graph, "
            "object: userObject, count: 1 */ hipSuccess));"
        ) in result
        assert (
            "return acceptStatus((retain ? (/* HIP user object retain: object: "
            "userObject, count: 1 */ hipSuccess) : (/* HIP user object release: "
            "object: userObject, count: 1 */ hipSuccess)));"
        ) in result
        for function_name in [
            "hipUserObjectCreate",
            "hipUserObjectRetain",
            "hipUserObjectRelease",
            "hipGraphRetainUserObject",
            "hipGraphReleaseUserObject",
        ]:
            assert f"{function_name}(" not in result

    def test_hip_user_object_array_outputs_clear_stale_metadata(self):
        code = """
        struct UserObjectOutputs {
            hipUserObject_t object;
        };

        void queryUserObjectOutputs(
            hipDeviceptr_t devicePtr,
            hipHostFn_t destructor,
            void* resource,
            hipUserObject_t* objects,
            UserObjectOutputs* holder,
            void** ptrs
        ) {
            size_t staleSize = 0;

            hipMemGetAddressRange((void**)&objects, &staleSize, devicePtr);
            hipUserObjectCreate(&objects[0], resource, destructor, 1, 0);
            ptrs[0] = objects[0];

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipUserObjectCreate(&holder->object, resource, destructor, 2, 0);
            ptrs[1] = holder->object;

            hipMemGetAddressRange((void**)&objects, &staleSize, devicePtr);
            if (hipUserObjectCreate(&objects[1], resource, destructor, 3, 0) == hipSuccess) {
                ptrs[2] = objects[1];
            }
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "// HIP user object create: output: objects[0], resource: resource, "
            "destructor: destructor, initial refcount: 1, flags: 0"
        ) in result
        assert (
            "// HIP user object create: output: holder->object, resource: resource, "
            "destructor: destructor, initial refcount: 2, flags: 0"
        ) in result
        assert (
            "if (((/* HIP user object create: output: objects[1], "
            "resource: resource, destructor: destructor, initial refcount: 3, "
            "flags: 0 */ hipSuccess) == hipSuccess))"
        ) in result
        assert "ptrs[0] = objects[0];" in result
        assert "ptrs[1] = holder->object;" in result
        assert "ptrs[2] = objects[1];" in result
        assert "memory.addressRange.base(devicePtr)" not in result
        assert "memory.addressRange.size(devicePtr)" not in result

    def test_hip_graph_memory_memcpy_expression_contexts_emit_status(self):
        code = """
        hipError_t acceptStatus(hipError_t status) {
            return status;
        }

        hipError_t graphMemoryMemcpyExpressions(
            hipGraph_t graph,
            hipGraphExec_t exec,
            hipGraphNode_t* deps,
            size_t numDeps,
            void* dst,
            void* src,
            void* symbol,
            void* devicePtr,
            bool updateExec
        ) {
            hipGraphNode_t allocNode;
            hipGraphNode_t freeNode;
            hipGraphNode_t copyNode;
            hipGraphNode_t fromSymbolNode;
            hipGraphNode_t toSymbolNode;
            hipMemAllocNodeParams allocParams;
            size_t bytes;
            bool allocAdded =
                hipGraphAddMemAllocNode(
                    &allocNode,
                    graph,
                    deps,
                    numDeps,
                    &allocParams
                ) == hipSuccess;
            bool copyAdded =
                hipGraphAddMemcpyNode1D(
                    &copyNode,
                    graph,
                    deps,
                    numDeps,
                    dst,
                    src,
                    bytes,
                    hipMemcpyDeviceToDevice
                ) == hipSuccess;
            if (hipGraphMemAllocNodeGetParams(allocNode, &allocParams) != hipSuccess) {
                return hipGraphAddMemFreeNode(&freeNode, graph, deps, numDeps, devicePtr);
            }
            if (hipGraphMemFreeNodeGetParams(freeNode, &devicePtr) == hipSuccess) {
                hipError_t selectedCopy =
                    updateExec ? hipGraphExecMemcpyNodeSetParams1D(exec, copyNode, dst, src, bytes, hipMemcpyDeviceToDevice) : hipGraphMemcpyNodeSetParams1D(copyNode, dst, src, bytes, hipMemcpyDeviceToDevice);
                return selectedCopy;
            }
            if (hipGraphAddMemcpyNodeFromSymbol(
                &fromSymbolNode,
                graph,
                deps,
                numDeps,
                dst,
                symbol,
                bytes,
                4,
                hipMemcpyDeviceToDevice
            ) == hipSuccess) {
                hipError_t selectedSymbol =
                    updateExec ? hipGraphExecMemcpyNodeSetParamsFromSymbol(exec, fromSymbolNode, dst, symbol, bytes, 4, hipMemcpyDeviceToDevice) : hipGraphMemcpyNodeSetParamsFromSymbol(fromSymbolNode, dst, symbol, bytes, 4, hipMemcpyDeviceToDevice);
                return selectedSymbol;
            }
            return acceptStatus(
                updateExec ? hipGraphExecMemcpyNodeSetParamsToSymbol(exec, toSymbolNode, symbol, src, bytes, 8, hipMemcpyDeviceToDevice) : hipGraphAddMemcpyNodeToSymbol(&toSymbolNode, graph, deps, numDeps, symbol, src, bytes, 8, hipMemcpyDeviceToDevice)
            );
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "var allocAdded: bool = ((/* HIP graph add memory alloc node: "
            "output: allocNode, graph: graph, dependencies: deps, count: "
            "numDeps, params: (&allocParams) */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var copyAdded: bool = ((/* HIP graph add memcpy 1D node: output: "
            "copyNode, graph: graph, dependencies: deps, count: numDeps, "
            "destination: dst, source: src, bytes: bytes, kind: "
            "hipMemcpyDeviceToDevice */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "if (((/* HIP graph memory alloc node get params: node: allocNode, "
            "params output: allocParams */ hipSuccess) != hipSuccess))"
        ) in result
        assert (
            "return (/* HIP graph add memory free node: output: freeNode, "
            "graph: graph, dependencies: deps, count: numDeps, pointer: "
            "devicePtr */ hipSuccess);"
        ) in result
        assert (
            "if (((/* HIP graph memory free node get params: node: freeNode, "
            "pointer output: devicePtr */ hipSuccess) == hipSuccess))"
        ) in result
        assert (
            "var selectedCopy: hipError_t = (updateExec ? (/* HIP graph exec "
            "memcpy 1D node set params: exec: exec, node: copyNode, "
            "destination: dst, source: src, bytes: bytes, kind: "
            "hipMemcpyDeviceToDevice */ hipSuccess) : (/* HIP graph memcpy 1D "
            "node set params: node: copyNode, destination: dst, source: src, "
            "bytes: bytes, kind: hipMemcpyDeviceToDevice */ hipSuccess));"
        ) in result
        assert (
            "if (((/* HIP graph add memcpy from symbol node: output: "
            "fromSymbolNode, graph: graph, dependencies: deps, count: numDeps, "
            "destination: dst, source: symbol, bytes: bytes, offset: 4, kind: "
            "hipMemcpyDeviceToDevice */ hipSuccess) == hipSuccess))"
        ) in result
        assert (
            "var selectedSymbol: hipError_t = (updateExec ? (/* HIP graph exec "
            "memcpy from symbol node set params: exec: exec, node: "
            "fromSymbolNode, destination: dst, source: symbol, bytes: bytes, "
            "offset: 4, kind: hipMemcpyDeviceToDevice */ hipSuccess) : (/* HIP "
            "graph memcpy from symbol node set params: node: fromSymbolNode, "
            "destination: dst, source: symbol, bytes: bytes, offset: 4, kind: "
            "hipMemcpyDeviceToDevice */ hipSuccess));"
        ) in result
        assert (
            "return acceptStatus((updateExec ? (/* HIP graph exec memcpy to "
            "symbol node set params: exec: exec, node: toSymbolNode, "
            "destination: symbol, source: src, bytes: bytes, offset: 8, kind: "
            "hipMemcpyDeviceToDevice */ hipSuccess) : (/* HIP graph add memcpy "
            "to symbol node: output: toSymbolNode, graph: graph, dependencies: "
            "deps, count: numDeps, destination: symbol, source: src, bytes: "
            "bytes, offset: 8, kind: hipMemcpyDeviceToDevice */ hipSuccess)));"
        ) in result
        for function_name in [
            "hipGraphAddMemAllocNode",
            "hipGraphMemAllocNodeGetParams",
            "hipGraphAddMemFreeNode",
            "hipGraphMemFreeNodeGetParams",
            "hipGraphAddMemcpyNode1D",
            "hipGraphMemcpyNodeSetParams1D",
            "hipGraphExecMemcpyNodeSetParams1D",
            "hipGraphAddMemcpyNodeFromSymbol",
            "hipGraphMemcpyNodeSetParamsFromSymbol",
            "hipGraphExecMemcpyNodeSetParamsFromSymbol",
            "hipGraphAddMemcpyNodeToSymbol",
            "hipGraphExecMemcpyNodeSetParamsToSymbol",
        ]:
            assert f"{function_name}(" not in result

    def test_hip_driver_graph_memcpy_node_emits_metadata_and_status(self):
        code = """
        hipError_t acceptStatus(hipError_t status) {
            return status;
        }

        hipError_t driverGraphMemcpyNode(
            hipGraph_t graph,
            hipGraphNode_t* deps,
            size_t numDeps,
            HIP_MEMCPY3D* params,
            hipCtx_t ctx,
            bool retry
        ) {
            hipGraphNode_t node;
            hipDrvGraphAddMemcpyNode(&node, graph, deps, numDeps, params, ctx);
            hipError_t err = hipDrvGraphAddMemcpyNode(&node, graph, deps, numDeps, params, ctx);
            if (hipDrvGraphAddMemcpyNode(&node, graph, deps, numDeps, params, ctx) != hipSuccess) {
                return hipDrvGraphAddMemcpyNode(&node, graph, deps, numDeps, params, ctx);
            }
            hipError_t selected = retry ? hipDrvGraphAddMemcpyNode(&node, graph, deps, numDeps, params, ctx) : hipSuccess;
            return acceptStatus(hipDrvGraphAddMemcpyNode(&node, graph, deps, numDeps, params, ctx));
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        metadata = (
            "HIP driver graph add memcpy node: output: node, graph: graph, "
            "dependencies: deps, count: numDeps, params: params, context: ctx"
        )
        assert result.count(f"// {metadata}") == 2
        assert "var err: hipError_t = hipSuccess;" in result
        assert f"if (((/* {metadata} */ hipSuccess) != hipSuccess))" in result
        assert f"return (/* {metadata} */ hipSuccess);" in result
        assert (
            f"var selected: hipError_t = (retry ? (/* {metadata} */ hipSuccess) "
            ": hipSuccess);"
        ) in result
        assert f"return acceptStatus((/* {metadata} */ hipSuccess));" in result
        assert "hipDrvGraphAddMemcpyNode(" not in result

    def test_hip_driver_graph_memory_node_apis_emit_metadata_and_status(self):
        code = """
        hipError_t acceptStatus(hipError_t status) {
            return status;
        }

        hipError_t driverGraphMemoryNodes(
            hipGraph_t graph,
            hipGraphExec_t exec,
            hipGraphNode_t* deps,
            size_t numDeps,
            HIP_MEMCPY3D* copyParams,
            hipMemsetParams* memsetParams,
            hipCtx_t ctx,
            hipDeviceptr_t ptr,
            bool updateExec
        ) {
            hipGraphNode_t copyNode;
            hipGraphNode_t memsetNode;
            hipGraphNode_t freeNode;
            hipDrvGraphAddMemsetNode(&memsetNode, graph, deps, numDeps, memsetParams, ctx);
            hipError_t err = hipDrvGraphAddMemFreeNode(&freeNode, graph, deps, numDeps, ptr);
            if (hipDrvGraphMemcpyNodeGetParams(copyNode, copyParams) != hipSuccess) {
                return hipDrvGraphMemcpyNodeSetParams(copyNode, copyParams);
            }
            hipError_t selected = updateExec ? hipDrvGraphExecMemcpyNodeSetParams(exec, copyNode, copyParams, ctx) : hipDrvGraphExecMemsetNodeSetParams(exec, memsetNode, memsetParams, ctx);
            return acceptStatus(hipDrvGraphAddMemsetNode(&memsetNode, graph, deps, numDeps, memsetParams, ctx));
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        add_memset = (
            "HIP driver graph add memset node: output: memsetNode, graph: graph, "
            "dependencies: deps, count: numDeps, params: memsetParams, context: ctx"
        )
        add_free = (
            "HIP driver graph add memory free node: output: freeNode, graph: graph, "
            "dependencies: deps, count: numDeps, pointer: ptr"
        )
        get_params = (
            "HIP driver graph memcpy node get params: node: copyNode, "
            "params output: copyParams"
        )
        set_params = (
            "HIP driver graph memcpy node set params: node: copyNode, "
            "params: copyParams"
        )
        exec_copy = (
            "HIP driver graph exec memcpy node set params: exec: exec, "
            "node: copyNode, params: copyParams, context: ctx"
        )
        exec_memset = (
            "HIP driver graph exec memset node set params: exec: exec, "
            "node: memsetNode, params: memsetParams, context: ctx"
        )

        assert f"// {add_memset}" in result
        assert f"// {add_free}" in result
        assert "var err: hipError_t = hipSuccess;" in result
        assert f"if (((/* {get_params} */ hipSuccess) != hipSuccess))" in result
        assert f"return (/* {set_params} */ hipSuccess);" in result
        assert (
            f"var selected: hipError_t = (updateExec ? (/* {exec_copy} */ "
            f"hipSuccess) : (/* {exec_memset} */ hipSuccess));"
        ) in result
        assert f"return acceptStatus((/* {add_memset} */ hipSuccess));" in result
        for function_name in [
            "hipDrvGraphAddMemsetNode",
            "hipDrvGraphAddMemFreeNode",
            "hipDrvGraphMemcpyNodeGetParams",
            "hipDrvGraphMemcpyNodeSetParams",
            "hipDrvGraphExecMemcpyNodeSetParams",
            "hipDrvGraphExecMemsetNodeSetParams",
        ]:
            assert f"{function_name}(" not in result

    def test_hip_graph_external_semaphore_expression_contexts_emit_status(self):
        code = """
        hipError_t acceptStatus(hipError_t status) {
            return status;
        }

        hipError_t graphSemaphoreExpressions(
            hipGraph_t graph,
            hipGraphExec_t exec,
            hipGraphNode_t* deps,
            size_t numDeps,
            bool signalFirst
        ) {
            hipGraphNode_t signalNode;
            hipGraphNode_t waitNode;
            hipExternalSemaphoreSignalNodeParams signalParams;
            hipExternalSemaphoreWaitNodeParams waitParams;
            bool signalAdded =
                hipGraphAddExternalSemaphoresSignalNode(
                    &signalNode,
                    graph,
                    deps,
                    numDeps,
                    &signalParams
                ) == hipSuccess;
            if (hipGraphExternalSemaphoresSignalNodeGetParams(signalNode, &signalParams) != hipSuccess) {
                return hipGraphExternalSemaphoresSignalNodeSetParams(signalNode, &signalParams);
            }
            hipError_t selected =
                signalFirst ? hipGraphExecExternalSemaphoresSignalNodeSetParams(exec, signalNode, &signalParams) : hipGraphAddExternalSemaphoresWaitNode(&waitNode, graph, deps, numDeps, &waitParams);
            if (hipGraphExternalSemaphoresWaitNodeGetParams(waitNode, &waitParams) == hipSuccess) {
                return selected;
            }
            return acceptStatus(
                signalFirst ? hipGraphExecExternalSemaphoresWaitNodeSetParams(exec, waitNode, &waitParams) : hipGraphExternalSemaphoresWaitNodeSetParams(waitNode, &waitParams)
            );
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "var signalAdded: bool = ((/* HIP graph add external semaphore "
            "signal node: output: signalNode, graph: graph, dependencies: "
            "deps, count: numDeps, params: (&signalParams) */ hipSuccess) == "
            "hipSuccess);"
        ) in result
        assert (
            "if (((/* HIP graph external semaphore signal node get params: "
            "node: signalNode, params: (&signalParams) */ hipSuccess) != "
            "hipSuccess))"
        ) in result
        assert (
            "return (/* HIP graph external semaphore signal node set params: "
            "node: signalNode, params: (&signalParams) */ hipSuccess);"
        ) in result
        assert (
            "var selected: hipError_t = (signalFirst ? (/* HIP graph exec "
            "external semaphore signal node set params: exec: exec, node: "
            "signalNode, params: (&signalParams) */ hipSuccess) : (/* HIP "
            "graph add external semaphore wait node: output: waitNode, graph: "
            "graph, dependencies: deps, count: numDeps, params: (&waitParams) "
            "*/ hipSuccess));"
        ) in result
        assert (
            "if (((/* HIP graph external semaphore wait node get params: "
            "node: waitNode, params: (&waitParams) */ hipSuccess) == "
            "hipSuccess))"
        ) in result
        assert "return selected;" in result
        assert (
            "return acceptStatus((signalFirst ? (/* HIP graph exec external "
            "semaphore wait node set params: exec: exec, node: waitNode, "
            "params: (&waitParams) */ hipSuccess) : (/* HIP graph external "
            "semaphore wait node set params: node: waitNode, params: "
            "(&waitParams) */ hipSuccess)));"
        ) in result
        for function_name in [
            "hipGraphAddExternalSemaphoresSignalNode",
            "hipGraphExternalSemaphoresSignalNodeGetParams",
            "hipGraphExternalSemaphoresSignalNodeSetParams",
            "hipGraphExecExternalSemaphoresSignalNodeSetParams",
            "hipGraphAddExternalSemaphoresWaitNode",
            "hipGraphExternalSemaphoresWaitNodeGetParams",
            "hipGraphExternalSemaphoresWaitNodeSetParams",
            "hipGraphExecExternalSemaphoresWaitNodeSetParams",
        ]:
            assert f"{function_name}(" not in result

    def test_hip_extended_graph_expression_contexts_emit_status(self):
        code = """
        hipError_t acceptStatus(hipError_t status) {
            return status;
        }

        hipError_t extendedGraphExpressions(
            hipGraph_t graph,
            hipGraphExec_t exec,
            hipGraphNode_t genericNode,
            hipGraphNode_t kernelNode,
            hipGraphNode_t childNode,
            bool update
        ) {
            hipGraph_t embeddedGraph;
            hipGraphNodeParams nodeParams;
            hipGraphInstantiateParams instantiateParams;
            hipKernelNodeAttrValue attrValue;
            unsigned long long execFlags = 0ull;
            size_t bytes = 0;
            int device = 0;
            bool paramsSet =
                hipGraphNodeSetParams(genericNode, &nodeParams) == hipSuccess;
            if (hipGraphExecNodeSetParams(exec, genericNode, &nodeParams) != hipSuccess) {
                return hipGraphInstantiateWithParams(&exec, graph, &instantiateParams);
            }
            hipError_t selected =
                update ? hipGraphExecGetFlags(exec, &execFlags) : hipDeviceGetGraphMemAttribute(device, hipGraphMemAttrUsedMemCurrent, &bytes);
            if (hipDeviceSetGraphMemAttribute(device, hipGraphMemAttrReserveMemCurrent, &bytes) == hipSuccess) {
                return selected;
            }
            if (hipGraphChildGraphNodeGetGraph(childNode, &embeddedGraph) != hipSuccess) {
                return hipGraphKernelNodeSetAttribute(kernelNode, hipKernelNodeAttributeCooperative, &attrValue);
            }
            hipError_t trimOrPrint =
                update ? hipDeviceGraphMemTrim(device) : hipGraphDebugDotPrint(graph, "graph.dot", 0);
            return acceptStatus(
                update ? hipGraphKernelNodeGetAttribute(kernelNode, hipKernelNodeAttributeCooperative, &attrValue) : trimOrPrint
            );
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "var paramsSet: bool = ((/* HIP graph generic node set params: "
            "node: genericNode, params: (&nodeParams) */ hipSuccess) == "
            "hipSuccess);"
        ) in result
        assert (
            "if (((/* HIP graph exec generic node set params: exec: exec, "
            "node: genericNode, params: (&nodeParams) */ hipSuccess) != "
            "hipSuccess))"
        ) in result
        assert (
            "return (/* HIP graph instantiate with params: output: exec, "
            "graph: graph, params: (&instantiateParams) */ hipSuccess);"
        ) in result
        assert (
            "var selected: hipError_t = (update ? (/* HIP graph exec get flags: "
            "exec: exec, output: execFlags */ hipSuccess) : (/* HIP device "
            "graph memory get attribute: device: device, attribute: "
            "hipGraphMemAttrUsedMemCurrent, output: bytes */ hipSuccess));"
        ) in result
        assert (
            "if (((/* HIP device graph memory set attribute: device: device, "
            "attribute: hipGraphMemAttrReserveMemCurrent, value: bytes */ "
            "hipSuccess) == hipSuccess))"
        ) in result
        assert "return selected;" in result
        assert (
            "if (((/* HIP graph child node get graph: node: childNode, output: "
            "embeddedGraph */ hipSuccess) != hipSuccess))"
        ) in result
        assert (
            "return (/* HIP graph kernel node set attribute: node: kernelNode, "
            "attribute: hipKernelNodeAttributeCooperative, value: attrValue */ "
            "hipSuccess);"
        ) in result
        assert (
            "var trimOrPrint: hipError_t = (update ? (/* HIP device graph "
            "memory trim: device: device */ hipSuccess) : (/* HIP graph debug "
            'dot print: graph: graph, path: "graph.dot", flags: 0 */ '
            "hipSuccess));"
        ) in result
        assert (
            "return acceptStatus((update ? (/* HIP graph kernel node get "
            "attribute: node: kernelNode, attribute: "
            "hipKernelNodeAttributeCooperative, output: attrValue */ "
            "hipSuccess) : trimOrPrint));"
        ) in result
        for function_name in [
            "hipGraphNodeSetParams",
            "hipGraphExecNodeSetParams",
            "hipGraphInstantiateWithParams",
            "hipGraphExecGetFlags",
            "hipDeviceGetGraphMemAttribute",
            "hipDeviceSetGraphMemAttribute",
            "hipGraphChildGraphNodeGetGraph",
            "hipGraphKernelNodeSetAttribute",
            "hipDeviceGraphMemTrim",
            "hipGraphDebugDotPrint",
            "hipGraphKernelNodeGetAttribute",
        ]:
            assert f"{function_name}(" not in result

    def test_hip_interop_ipc_launch_expression_contexts_emit_status(self):
        code = """
        hipError_t interopIpcLaunchExpressions(
            hipStream_t stream,
            hipGraphicsResource_t* resources,
            hipGraphicsResource_t imageResource,
            hipIpcMemHandle_t ipcMemHandle,
            hipIpcEventHandle_t ipcEventHandle,
            hipLaunchConfig_t* config,
            HIP_LAUNCH_CONFIG* driverConfig,
            hipFunction_t function,
            void* kernel,
            void** args,
            hipLaunchParams* launchParams,
            bool retry
        ) {
            hipGraphicsResource_t resource;
            hipArray_t array;
            hipEvent_t event;
            hipEvent_t startEvent;
            hipEvent_t stopEvent;
            void* mappedPointer;
            size_t ptrSize;
            dim3 grid;
            dim3 block;
            dim3 outGrid;
            dim3 outBlock;
            size_t sharedMem;
            hipStream_t outStream;
            int value;
            unsigned int glBuffer;
            unsigned int glImage;
            unsigned int glTarget;
            hipIpcMemHandle_t exportedHandle;
            hipIpcEventHandle_t exportedEventHandle;
            bool registered =
                hipGraphicsGLRegisterBuffer(
                    &resource,
                    glBuffer,
                    hipGraphicsRegisterFlagsWriteDiscard
                ) == hipSuccess;
            bool registeredImage =
                hipGraphicsGLRegisterImage(
                    &imageResource,
                    glImage,
                    glTarget,
                    hipGraphicsRegisterFlagsSurfaceLoadStore
                ) == hipSuccess;
            bool mapped =
                hipGraphicsMapResources(1, resources, stream) == hipSuccess;
            bool unregistered =
                hipGraphicsUnregisterResource(resource) == hipSuccess;
            bool exported =
                hipIpcGetMemHandle(&exportedHandle, mappedPointer) == hipSuccess;
            bool opened =
                hipIpcOpenMemHandle(
                    &mappedPointer,
                    ipcMemHandle,
                    hipIpcMemLazyEnablePeerAccess
                ) == hipSuccess;
            bool closed = hipIpcCloseMemHandle(mappedPointer) == hipSuccess;
            bool eventExported =
                hipIpcGetEventHandle(&exportedEventHandle, event) == hipSuccess;
            bool configured =
                hipConfigureCall(grid, block, 0, stream) == hipSuccess;
            bool pushed =
                __hipPushCallConfiguration(grid, block, 0, stream) == hipSuccess;
            bool profiled = hipProfilerStart() == hipSuccess;
            bool stopped = hipProfilerStop() == hipSuccess;
            bool driverLaunched =
                hipDrvLaunchKernelEx(driverConfig, function, args, NULL) == hipSuccess;
            bool extendedLaunched =
                hipExtLaunchKernel(
                    (const void*)kernel,
                    grid,
                    block,
                    args,
                    0,
                    stream,
                    startEvent,
                    stopEvent,
                    hipExtAnyOrderLaunch
                ) == hipSuccess;
            bool gglLaunched =
                hipExtLaunchKernelGGL(
                    kernel,
                    grid,
                    block,
                    0,
                    stream,
                    startEvent,
                    stopEvent,
                    hipExtAnyOrderLaunch,
                    kernel,
                    args
                ) == hipSuccess;
            bool multiLaunched =
                hipExtLaunchMultiKernelMultiDevice(
                    launchParams,
                    2,
                    hipExtAnyOrderLaunch
                ) == hipSuccess;
            if (hipGraphicsResourceGetMappedPointer(&mappedPointer, &ptrSize, resource) != hipSuccess) {
                return hipIpcOpenEventHandle(&event, ipcEventHandle);
            }
            if (__hipPopCallConfiguration(&outGrid, &outBlock, &sharedMem, &outStream) == hipSuccess) {
                hipError_t selected = retry ? hipGraphicsUnmapResources(1, resources, stream) : hipSetupArgument(&value, sizeof(value), 0);
                return selected;
            }
            if (hipLaunchKernelExC(config, kernel, args) == hipSuccess) {
                return hipLaunchByPtr(kernel);
            }
            if (hipExtModuleLaunchKernel(function, 512, 1, 1, 64, 1, 1, 0, stream, args, NULL, startEvent, stopEvent, hipExtAnyOrderLaunch) == hipSuccess) {
                return hipHccModuleLaunchKernel(function, 512, 1, 1, 64, 1, 1, 0, stream, args, NULL, startEvent, stopEvent, hipExtAnyOrderLaunch);
            }
            if (hipLaunchCooperativeKernel(function, grid, block, args, 0, stream) == hipSuccess) {
                return hipLaunchCooperativeKernelMultiDevice(launchParams, 2, 0);
            }
            if (hipModuleLaunchCooperativeKernel(function, 8, 1, 1, 32, 1, 1, 0, stream, args) == hipSuccess) {
                return hipModuleLaunchCooperativeKernelMultiDevice(launchParams, 2, 0);
            }
            return hipGraphicsSubResourceGetMappedArray(
                &array,
                imageResource,
                0,
                0
            );
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "var registered: bool = ((/* HIP OpenGL register buffer: output: "
            "resource, buffer: glBuffer, flags: hipGraphicsRegisterFlagsWriteDiscard "
            "*/ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var registeredImage: bool = ((/* HIP OpenGL register image: "
            "output: imageResource, image: glImage, target: glTarget, "
            "flags: hipGraphicsRegisterFlagsSurfaceLoadStore */ hipSuccess) "
            "== hipSuccess);"
        ) in result
        assert (
            "var mapped: bool = ((/* HIP graphics map resources: count: 1, "
            "resources: resources, stream: stream */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var unregistered: bool = ((/* HIP graphics unregister resource: "
            "resource */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var exported: bool = ((/* HIP IPC get memory handle: output: "
            "exportedHandle, pointer: mappedPointer */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var opened: bool = ((/* HIP IPC open memory handle: output: "
            "mappedPointer, handle: ipcMemHandle, flags: "
            "hipIpcMemLazyEnablePeerAccess */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var closed: bool = ((/* HIP IPC close memory handle: pointer: "
            "mappedPointer */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var eventExported: bool = ((/* HIP IPC get event handle: output: "
            "exportedEventHandle, event: event */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var configured: bool = ((/* HIP configure call: grid: grid, block: "
            "block, shared memory: 0, stream: stream */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var pushed: bool = ((/* HIP push call configuration: grid: grid, "
            "block: block, shared memory: 0, stream: stream */ hipSuccess) "
            "== hipSuccess);"
        ) in result
        assert (
            "var profiled: bool = ((/* HIP profiler start */ hipSuccess) == "
            "hipSuccess);"
        ) in result
        assert (
            "var stopped: bool = ((/* HIP profiler stop */ hipSuccess) == "
            "hipSuccess);"
        ) in result
        assert (
            "var driverLaunched: bool = ((/* HIP driver launch kernel ex: "
            "config: driverConfig, function: function, params: args, extra: "
            "nullptr */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var extendedLaunched: bool = ((/* HIP extended kernel launch: "
            "function: kernel, grid: grid, block: block, args: args, shared "
            "memory: 0, stream: stream, start event: startEvent, stop event: "
            "stopEvent, flags: hipExtAnyOrderLaunch */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var gglLaunched: bool = ((/* HIP extended kernel launch GGL: "
            "function: kernel, grid: grid, block: block, shared memory: 0, "
            "stream: stream, start event: startEvent, stop event: stopEvent, "
            "flags: hipExtAnyOrderLaunch, args: kernel, args */ hipSuccess) "
            "== hipSuccess);"
        ) in result
        assert (
            "var multiLaunched: bool = ((/* HIP extended multi-kernel "
            "multi-device launch: params: launchParams, devices: 2, flags: "
            "hipExtAnyOrderLaunch */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "if (((/* HIP graphics mapped pointer: pointer output: mappedPointer, "
            "size output: ptrSize, resource: resource */ hipSuccess) != hipSuccess))"
        ) in result
        assert (
            "return (/* HIP IPC open event handle: output: event, "
            "handle: ipcEventHandle */ hipSuccess);"
        ) in result
        assert (
            "if (((/* HIP pop call configuration: grid output: outGrid, "
            "block output: outBlock, shared memory output: sharedMem, "
            "stream output: outStream */ hipSuccess) == hipSuccess))"
        ) in result
        assert (
            "var selected: hipError_t = (retry ? "
            "(/* HIP graphics unmap resources: count: 1, resources: resources, "
            "stream: stream */ hipSuccess) : "
            "(/* HIP setup kernel argument: value: (&value), bytes: 4, "
            "offset: 0 */ hipSuccess));"
        ) in result
        assert "return selected;" in result
        assert (
            "if (((/* HIP launch kernel ex: config: config, function: kernel, "
            "args: args */ hipSuccess) == hipSuccess))"
        ) in result
        assert (
            "return (/* HIP launch by pointer: function: kernel */ hipSuccess);"
            in result
        )
        assert (
            "if (((/* HIP extended module launch kernel: function: function, "
            "global work size: (512, 1, 1), local work size: (64, 1, 1), "
            "shared memory: 0, stream: stream, params: args, extra: nullptr, "
            "start event: startEvent, stop event: stopEvent, flags: "
            "hipExtAnyOrderLaunch */ hipSuccess) == hipSuccess))"
        ) in result
        assert (
            "return (/* HIP HCC module launch kernel: function: function, "
            "global work size: (512, 1, 1), local work size: (64, 1, 1), "
            "shared memory: 0, stream: stream, params: args, extra: nullptr, "
            "start event: startEvent, stop event: stopEvent, flags: "
            "hipExtAnyOrderLaunch */ hipSuccess);"
        ) in result
        assert (
            "if (((/* HIP cooperative kernel launch: function: function, "
            "grid: grid, block: block, params: args, shared memory: 0, "
            "stream: stream */ hipSuccess) == hipSuccess))"
        ) in result
        assert (
            "return (/* HIP cooperative multi-device launch: params: "
            "launchParams, devices: 2, flags: 0 */ hipSuccess);"
        ) in result
        assert (
            "if (((/* HIP module cooperative kernel launch: function: function, "
            "grid: (8, 1, 1), block: (32, 1, 1), shared memory: 0, "
            "stream: stream, params: args */ hipSuccess) == hipSuccess))"
        ) in result
        assert (
            "return (/* HIP module cooperative multi-device launch: params: "
            "launchParams, devices: 2, flags: 0 */ hipSuccess);"
        ) in result
        assert (
            "return (/* HIP graphics mapped subresource array: output: array, "
            "resource: imageResource, array index: 0, mip level: 0 */ hipSuccess);"
        ) in result
        for function_name in [
            "hipGraphicsGLRegisterBuffer",
            "hipGraphicsGLRegisterImage",
            "hipGraphicsMapResources",
            "hipGraphicsUnregisterResource",
            "hipIpcGetMemHandle",
            "hipIpcOpenMemHandle",
            "hipIpcCloseMemHandle",
            "hipIpcGetEventHandle",
            "hipConfigureCall",
            "__hipPushCallConfiguration",
            "hipProfilerStart",
            "hipProfilerStop",
            "hipDrvLaunchKernelEx",
            "hipExtLaunchKernel",
            "hipExtLaunchKernelGGL",
            "hipExtLaunchMultiKernelMultiDevice",
            "hipGraphicsResourceGetMappedPointer",
            "hipIpcOpenEventHandle",
            "__hipPopCallConfiguration",
            "hipGraphicsUnmapResources",
            "hipSetupArgument",
            "hipLaunchKernelExC",
            "hipLaunchByPtr",
            "hipExtModuleLaunchKernel",
            "hipHccModuleLaunchKernel",
            "hipLaunchCooperativeKernel",
            "hipLaunchCooperativeKernelMultiDevice",
            "hipModuleLaunchCooperativeKernel",
            "hipModuleLaunchCooperativeKernelMultiDevice",
            "hipGraphicsSubResourceGetMappedArray",
        ]:
            assert f"{function_name}(" not in result

    def test_hip_external_memory_semaphore_expression_contexts_emit_status(self):
        code = """
        hipError_t externalInteropExpressions(
            hipStream_t stream,
            hipExternalMemory_t memory,
            hipExternalSemaphore_t semaphore,
            hipExternalMemoryHandleDesc* memoryDesc,
            hipExternalMemoryBufferDesc* bufferDesc,
            hipExternalMemoryMipmappedArrayDesc* mipmapDesc,
            hipExternalSemaphoreHandleDesc* semaphoreDesc,
            hipExternalSemaphoreSignalParams* signalParams,
            hipExternalSemaphoreWaitParams* waitParams,
            bool release
        ) {
            hipExternalMemory_t importedMemory;
            hipExternalSemaphore_t importedSemaphore;
            void* mappedPointer;
            hipMipmappedArray_t mipmappedArray;
            bool imported =
                hipImportExternalMemory(&importedMemory, memoryDesc) == hipSuccess;
            bool mapped =
                hipExternalMemoryGetMappedBuffer(
                    &mappedPointer,
                    memory,
                    bufferDesc
                ) == hipSuccess;
            bool mipmapped =
                hipExternalMemoryGetMappedMipmappedArray(
                    &mipmappedArray,
                    memory,
                    mipmapDesc
                ) == hipSuccess;
            bool freed = hipFreeMipmappedArray(mipmappedArray) == hipSuccess;
            bool semaphoreImported =
                hipImportExternalSemaphore(
                    &importedSemaphore,
                    semaphoreDesc
                ) == hipSuccess;
            if (hipSignalExternalSemaphoresAsync(&semaphore, signalParams, 1, stream) != hipSuccess) {
                return hipWaitExternalSemaphoresAsync(
                    &semaphore,
                    waitParams,
                    1,
                    stream
                );
            }
            hipError_t selected = release ? hipDestroyExternalSemaphore(importedSemaphore) : hipDestroyExternalMemory(importedMemory);
            return selected;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "var imported: bool = ((/* HIP import external memory: output: "
            "importedMemory, descriptor: memoryDesc */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var mapped: bool = ((/* HIP external memory mapped buffer: output: "
            "mappedPointer, memory: memory, descriptor: bufferDesc */ hipSuccess) "
            "== hipSuccess);"
        ) in result
        assert (
            "var mipmapped: bool = ((/* HIP external memory mapped mipmapped "
            "array: output: mipmappedArray, memory: memory, descriptor: "
            "mipmapDesc */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var freed: bool = ((/* HIP free mipmapped array: mipmappedArray */ "
            "hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var semaphoreImported: bool = ((/* HIP import external semaphore: "
            "output: importedSemaphore, descriptor: semaphoreDesc */ hipSuccess) "
            "== hipSuccess);"
        ) in result
        assert (
            "if (((/* HIP signal external semaphores: semaphores: (&semaphore), "
            "params: signalParams, count: 1, stream: stream */ hipSuccess) != "
            "hipSuccess))"
        ) in result
        assert (
            "return (/* HIP wait external semaphores: semaphores: (&semaphore), "
            "params: waitParams, count: 1, stream: stream */ hipSuccess);"
        ) in result
        assert (
            "var selected: hipError_t = (release ? "
            "(/* HIP destroy external semaphore: importedSemaphore */ hipSuccess) "
            ": (/* HIP destroy external memory: importedMemory */ hipSuccess));"
        ) in result
        assert "return selected;" in result
        for function_name in [
            "hipImportExternalMemory",
            "hipExternalMemoryGetMappedBuffer",
            "hipExternalMemoryGetMappedMipmappedArray",
            "hipFreeMipmappedArray",
            "hipImportExternalSemaphore",
            "hipSignalExternalSemaphoresAsync",
            "hipWaitExternalSemaphoresAsync",
            "hipDestroyExternalSemaphore",
            "hipDestroyExternalMemory",
        ]:
            assert f"{function_name}(" not in result

    def test_hip_interop_handle_array_outputs_clear_stale_metadata(self):
        code = """
        void host(
            void* devicePtr,
            void* hostPtr,
            hipMemPoolProps* poolProps,
            hipMemPool_t* pools,
            hipMemPoolPtrExportData* poolExports,
            hipMemGenericAllocationHandle_t* allocationHandles,
            hipMemAllocationProp* allocationProps,
            hipMemAllocationHandleType handleType,
            void** shareableHandles,
            void** ptrs,
            hipDeviceptr_t* devicePtrs,
            hipIpcMemHandle_t* ipcMemHandles,
            hipIpcEventHandle_t* ipcEventHandles,
            hipEvent_t* events,
            hipExternalMemory_t* externalMemories,
            hipExternalMemoryHandleDesc* memoryDescs,
            hipExternalMemoryBufferDesc* bufferDescs,
            hipExternalMemoryMipmappedArrayDesc* mipmapDescs,
            hipMipmappedArray_t* mipmaps,
            hipExternalSemaphore_t* externalSemaphores,
            hipExternalSemaphoreHandleDesc* semaphoreDescs,
            hipGraphicsResource_t* graphicsResources,
            hipArray_t* arrays,
            size_t* sizes,
            unsigned int glBuffer,
            unsigned int glImage,
            unsigned int glTarget
        ) {
            size_t staleSize = 0;

            hipMemGetAddressRange((void**)&pools, &staleSize, devicePtr);
            hipMemPoolCreate(&pools[0], &poolProps[0]);
            pools[8] = pools[0];

            hipMemGetAddressRange((void**)&shareableHandles, &staleSize, devicePtr);
            hipMemPoolExportToShareableHandle(
                &shareableHandles[0],
                pools[0],
                handleType,
                0
            );
            shareableHandles[8] = shareableHandles[0];

            hipMemGetAddressRange((void**)&pools, &staleSize, devicePtr);
            hipMemPoolImportFromShareableHandle(
                &pools[1],
                shareableHandles[0],
                handleType,
                0
            );
            pools[9] = pools[1];

            hipMemGetAddressRange((void**)&poolExports, &staleSize, devicePtr);
            hipMemPoolExportPointer(&poolExports[0], ptrs[0]);
            poolExports[8] = poolExports[0];

            hipMemGetAddressRange((void**)&ptrs, &staleSize, devicePtr);
            hipMemPoolImportPointer(&ptrs[1], pools[1], &poolExports[0]);
            ptrs[8] = ptrs[1];

            hipMemGetAddressRange((void**)&pools, &staleSize, devicePtr);
            hipDeviceGetDefaultMemPool(&pools[2], 0);
            pools[10] = pools[2];

            hipMemGetAddressRange((void**)&pools, &staleSize, devicePtr);
            hipDeviceGetMemPool(&pools[3], 0);
            pools[11] = pools[3];

            hipMemGetAddressRange((void**)&allocationHandles, &staleSize, devicePtr);
            hipMemCreate(&allocationHandles[0], 4096, &allocationProps[0], 0);
            allocationHandles[8] = allocationHandles[0];

            hipMemGetAddressRange((void**)&ptrs, &staleSize, devicePtr);
            hipMemAddressReserve(&ptrs[2], 4096, 0, hostPtr, 0);
            ptrs[9] = ptrs[2];

            hipMemGetAddressRange((void**)&allocationProps, &staleSize, devicePtr);
            hipMemGetAllocationPropertiesFromHandle(
                &allocationProps[1],
                allocationHandles[0]
            );
            allocationProps[8].type = allocationProps[1].type;

            hipMemGetAddressRange((void**)&allocationHandles, &staleSize, devicePtr);
            hipMemRetainAllocationHandle(&allocationHandles[1], ptrs[2]);
            allocationHandles[9] = allocationHandles[1];

            hipMemGetAddressRange((void**)&shareableHandles, &staleSize, devicePtr);
            hipMemExportToShareableHandle(
                &shareableHandles[1],
                allocationHandles[0],
                handleType,
                0
            );
            shareableHandles[9] = shareableHandles[1];

            hipMemGetAddressRange((void**)&allocationHandles, &staleSize, devicePtr);
            hipMemImportFromShareableHandle(
                &allocationHandles[2],
                shareableHandles[1],
                handleType
            );
            allocationHandles[10] = allocationHandles[2];

            hipMemGetAddressRange((void**)&ptrs, &staleSize, devicePtr);
            hipHostGetDevicePointer(&ptrs[3], hostPtr, 0);
            ptrs[10] = ptrs[3];

            hipMemGetAddressRange((void**)&devicePtrs, &staleSize, devicePtr);
            hipMemHostGetDevicePointer(&devicePtrs[0], hostPtr, 0);
            devicePtrs[8] = devicePtrs[0];

            hipMemGetAddressRange((void**)&ipcMemHandles, &staleSize, devicePtr);
            hipIpcGetMemHandle(&ipcMemHandles[0], ptrs[3]);
            ipcMemHandles[8] = ipcMemHandles[0];

            hipMemGetAddressRange((void**)&ptrs, &staleSize, devicePtr);
            hipIpcOpenMemHandle(
                &ptrs[4],
                ipcMemHandles[0],
                hipIpcMemLazyEnablePeerAccess
            );
            ptrs[11] = ptrs[4];

            hipMemGetAddressRange((void**)&ipcEventHandles, &staleSize, devicePtr);
            hipIpcGetEventHandle(&ipcEventHandles[0], events[0]);
            ipcEventHandles[8] = ipcEventHandles[0];

            hipMemGetAddressRange((void**)&events, &staleSize, devicePtr);
            hipIpcOpenEventHandle(&events[1], ipcEventHandles[0]);
            events[8] = events[1];

            hipMemGetAddressRange((void**)&externalMemories, &staleSize, devicePtr);
            hipImportExternalMemory(&externalMemories[0], &memoryDescs[0]);
            externalMemories[8] = externalMemories[0];

            hipMemGetAddressRange((void**)&ptrs, &staleSize, devicePtr);
            hipExternalMemoryGetMappedBuffer(
                &ptrs[5],
                externalMemories[0],
                &bufferDescs[0]
            );
            ptrs[12] = ptrs[5];

            hipMemGetAddressRange((void**)&mipmaps, &staleSize, devicePtr);
            hipExternalMemoryGetMappedMipmappedArray(
                &mipmaps[0],
                externalMemories[0],
                &mipmapDescs[0]
            );
            mipmaps[8] = mipmaps[0];

            hipMemGetAddressRange((void**)&externalSemaphores, &staleSize, devicePtr);
            hipImportExternalSemaphore(&externalSemaphores[0], &semaphoreDescs[0]);
            externalSemaphores[8] = externalSemaphores[0];

            hipMemGetAddressRange((void**)&graphicsResources, &staleSize, devicePtr);
            hipGraphicsGLRegisterBuffer(
                &graphicsResources[0],
                glBuffer,
                hipGraphicsRegisterFlagsWriteDiscard
            );
            graphicsResources[8] = graphicsResources[0];

            hipMemGetAddressRange((void**)&graphicsResources, &staleSize, devicePtr);
            hipGraphicsGLRegisterImage(
                &graphicsResources[1],
                glImage,
                glTarget,
                hipGraphicsRegisterFlagsSurfaceLoadStore
            );
            graphicsResources[9] = graphicsResources[1];

            hipMemGetAddressRange((void**)&ptrs, &staleSize, devicePtr);
            hipMemGetAddressRange((void**)&sizes, &staleSize, devicePtr);
            hipGraphicsResourceGetMappedPointer(
                &ptrs[6],
                &sizes[0],
                graphicsResources[0]
            );
            ptrs[13] = ptrs[6];
            sizes[8] = sizes[0];

            hipMemGetAddressRange((void**)&arrays, &staleSize, devicePtr);
            hipGraphicsSubResourceGetMappedArray(&arrays[0], graphicsResources[1], 0, 0);
            arrays[8] = arrays[0];
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "// HIP memory pool create: output: pools[0], properties: (&poolProps[0])"
            in result
        )
        assert "pools[8] = pools[0];" in result
        assert (
            "// HIP memory pool export to shareable handle: "
            "output: shareableHandles[0], pool: pools[0], "
            "handle type: handleType, flags: 0"
        ) in result
        assert "shareableHandles[8] = shareableHandles[0];" in result
        assert (
            "// HIP memory pool import from shareable handle: output: pools[1], "
            "handle: shareableHandles[0], handle type: handleType, flags: 0"
        ) in result
        assert "pools[9] = pools[1];" in result
        assert (
            "// HIP memory pool export pointer: output: poolExports[0], "
            "pointer: ptrs[0]"
        ) in result
        assert "poolExports[8] = poolExports[0];" in result
        assert (
            "// HIP memory pool import pointer: output: ptrs[1], "
            "pool: pools[1], export data: (&poolExports[0])"
        ) in result
        assert "ptrs[8] = ptrs[1];" in result
        assert "// HIP get default memory pool: output: pools[2], device: 0" in result
        assert "pools[10] = pools[2];" in result
        assert "// HIP get device memory pool: output: pools[3], device: 0" in result
        assert "pools[11] = pools[3];" in result
        assert (
            "// HIP virtual memory create allocation: output: allocationHandles[0], "
            "bytes: 4096, properties: (&allocationProps[0]), flags: 0"
        ) in result
        assert "allocationHandles[8] = allocationHandles[0];" in result
        assert (
            "// HIP virtual memory reserve address: output: ptrs[2], bytes: 4096, "
            "alignment: 0, address: hostPtr, flags: 0"
        ) in result
        assert "ptrs[9] = ptrs[2];" in result
        assert (
            "// HIP virtual memory allocation properties: output: allocationProps[1], "
            "handle: allocationHandles[0]"
        ) in result
        assert "allocationProps[8].type = allocationProps[1].type;" in result
        assert (
            "// HIP virtual memory retain allocation handle: "
            "output: allocationHandles[1], address: ptrs[2]"
        ) in result
        assert "allocationHandles[9] = allocationHandles[1];" in result
        assert (
            "// HIP virtual memory export shareable handle: "
            "output: shareableHandles[1], handle: allocationHandles[0], "
            "handle type: handleType, flags: 0"
        ) in result
        assert "shareableHandles[9] = shareableHandles[1];" in result
        assert (
            "// HIP virtual memory import shareable handle: "
            "output: allocationHandles[2], shareable handle: shareableHandles[1], "
            "handle type: handleType"
        ) in result
        assert "allocationHandles[10] = allocationHandles[2];" in result
        assert (
            "// HIP host device pointer: output: ptrs[3], host: hostPtr, flags: 0"
            in result
        )
        assert "ptrs[10] = ptrs[3];" in result
        assert (
            "// HIP driver host device pointer: output: devicePtrs[0], "
            "host: hostPtr, flags: 0"
        ) in result
        assert "devicePtrs[8] = devicePtrs[0];" in result
        assert (
            "// HIP IPC get memory handle: output: ipcMemHandles[0], "
            "pointer: ptrs[3]"
        ) in result
        assert "ipcMemHandles[8] = ipcMemHandles[0];" in result
        assert (
            "// HIP IPC open memory handle: output: ptrs[4], "
            "handle: ipcMemHandles[0], flags: hipIpcMemLazyEnablePeerAccess"
        ) in result
        assert "ptrs[11] = ptrs[4];" in result
        assert (
            "// HIP IPC get event handle: output: ipcEventHandles[0], "
            "event: events[0]"
        ) in result
        assert "ipcEventHandles[8] = ipcEventHandles[0];" in result
        assert (
            "// HIP IPC open event handle: output: events[1], "
            "handle: ipcEventHandles[0]"
        ) in result
        assert "events[8] = events[1];" in result
        assert (
            "// HIP import external memory: output: externalMemories[0], "
            "descriptor: (&memoryDescs[0])"
        ) in result
        assert "externalMemories[8] = externalMemories[0];" in result
        assert (
            "// HIP external memory mapped buffer: output: ptrs[5], "
            "memory: externalMemories[0], descriptor: (&bufferDescs[0])"
        ) in result
        assert "ptrs[12] = ptrs[5];" in result
        assert (
            "// HIP external memory mapped mipmapped array: output: mipmaps[0], "
            "memory: externalMemories[0], descriptor: (&mipmapDescs[0])"
        ) in result
        assert "mipmaps[8] = mipmaps[0];" in result
        assert (
            "// HIP import external semaphore: output: externalSemaphores[0], "
            "descriptor: (&semaphoreDescs[0])"
        ) in result
        assert "externalSemaphores[8] = externalSemaphores[0];" in result
        assert (
            "// HIP OpenGL register buffer: output: graphicsResources[0], "
            "buffer: glBuffer, flags: hipGraphicsRegisterFlagsWriteDiscard"
        ) in result
        assert "graphicsResources[8] = graphicsResources[0];" in result
        assert (
            "// HIP OpenGL register image: output: graphicsResources[1], "
            "image: glImage, target: glTarget, "
            "flags: hipGraphicsRegisterFlagsSurfaceLoadStore"
        ) in result
        assert "graphicsResources[9] = graphicsResources[1];" in result
        assert (
            "// HIP graphics mapped pointer: pointer output: ptrs[6], "
            "size output: sizes[0], resource: graphicsResources[0]"
        ) in result
        assert "ptrs[13] = ptrs[6];" in result
        assert "sizes[8] = sizes[0];" in result
        assert (
            "// HIP graphics mapped subresource array: output: arrays[0], "
            "resource: graphicsResources[1], array index: 0, mip level: 0"
        ) in result
        assert "arrays[8] = arrays[0];" in result
        assert "memory.addressRange.base(devicePtr)" not in result
        assert "memory.addressRange.size(devicePtr)" not in result

    def test_hip_runtime_memset_async_conversion(self):
        code = """
        void host(float* d, int n, hipStream_t stream) {
            hipMemsetAsync(d, 0, n * sizeof(float), stream);
            hipError_t err = hipMemsetAsync(d, 1, n * sizeof(float), stream);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert (
            "// HIP memory set: d, value: 0, bytes: (n * 4), " "stream: stream"
        ) in result
        assert (
            "// HIP memory set: d, value: 1, bytes: (n * 4), " "stream: stream"
        ) in result
        assert "var err: hipError_t = hipSuccess;" in result
        assert "hipMemsetAsync(" not in result

    def test_hip_runtime_last_error_query_conversion(self):
        code = """
        void host() {
            hipGetLastError();
            hipError_t err = hipGetLastError();
            err = hipPeekAtLastError();
            const char* message = hipGetErrorString(err);
            const char* name = hipGetErrorName(err);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert result.count("// HIP get last error") == 2
        assert "// HIP peek at last error" in result
        assert "var err: hipError_t = hipSuccess;" in result
        assert "err = hipSuccess;" in result
        assert 'var message: ptr<i8> = /* HIP error string: err */ "";' in result
        assert 'var name: ptr<i8> = /* HIP error name: err */ "";' in result
        assert "hipGetLastError(" not in result
        assert "hipPeekAtLastError(" not in result
        assert "hipGetErrorString(" not in result
        assert "hipGetErrorName(" not in result

    def test_hip_runtime_last_error_expression_contexts_emit_status(self):
        code = """
        hipError_t acceptStatus(hipError_t status) {
            return status;
        }

        hipError_t queryLastErrorExpressions(bool retry) {
            bool lastOk = hipGetLastError() == hipSuccess;
            if (hipPeekAtLastError() != hipSuccess) {
                return hipGetLastError();
            }
            hipError_t selected = retry ? hipPeekAtLastError() : hipGetLastError();
            return acceptStatus(
                retry ? hipGetLastError() : hipPeekAtLastError()
            );
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "var lastOk: bool = ((/* HIP get last error */ hipSuccess) == "
            "hipSuccess);"
        ) in result
        assert (
            "if (((/* HIP peek at last error */ hipSuccess) != hipSuccess))" in result
        )
        assert "return (/* HIP get last error */ hipSuccess);" in result
        assert (
            "var selected: hipError_t = (retry ? "
            "(/* HIP peek at last error */ hipSuccess) : "
            "(/* HIP get last error */ hipSuccess));"
        ) in result
        assert (
            "return acceptStatus((retry ? (/* HIP get last error */ "
            "hipSuccess) : (/* HIP peek at last error */ hipSuccess)));"
        ) in result
        assert "hipGetLastError(" not in result
        assert "hipPeekAtLastError(" not in result

    def test_hip_device_property_member_reads_emit_metadata_expressions(self):
        code = """
        void host(int device, hipDeviceProp_t* propsPtr) {
            hipDeviceProp_t props;
            hipGetDeviceProperties(&props, device);
            int sms = props.multiProcessorCount;
            int warp = props.warpSize;
            size_t total = propsPtr->totalGlobalMem;
            props.multiProcessorCount = 7;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "// HIP get device properties: props, device: device" in result
        assert (
            "var sms: i32 = (/* HIP device property: multiProcessorCount, "
            "device: device */ 0);"
        ) in result
        assert (
            "var warp: i32 = (/* HIP device property: warpSize, "
            "device: device */ 0);"
        ) in result
        assert (
            "var total: u64 = (/* HIP device property: totalGlobalMem */ 0);"
        ) in result
        assert "props.multiProcessorCount = 7;" in result
        assert "var sms: i32 = props.multiProcessorCount;" not in result
        assert "var warp: i32 = props.warpSize;" not in result
        assert "var total: u64 = propsPtr->totalGlobalMem;" not in result

    def test_hip_device_property_string_array_outputs_clear_stale_metadata(self):
        code = """
        void queryDeviceInfoArrayOutputs(
            hipDeviceptr_t devicePtr,
            hipDeviceProp_t* props,
            hipUUID* uuids,
            char* names,
            char* pciIds,
            int device,
            int* out
        ) {
            size_t staleSize = 0;

            hipMemGetAddressRange((void**)&props, &staleSize, devicePtr);
            hipGetDeviceProperties(&props[0], device);
            out[0] = props[0].multiProcessorCount;

            hipMemGetAddressRange((void**)&uuids, &staleSize, devicePtr);
            hipDeviceGetUuid(&uuids[0], device);
            hipUUID uuidCopy = uuids[0];

            hipMemGetAddressRange((void**)&names, &staleSize, devicePtr);
            hipDeviceGetName(names, 64, device);
            int firstNameChar = names[0];

            hipMemGetAddressRange((void**)&pciIds, &staleSize, devicePtr);
            hipDeviceGetPCIBusId(pciIds, 32, device);
            int firstPciChar = pciIds[0];

            out[1] = firstNameChar;
            out[2] = firstPciChar;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "// HIP get device properties: props[0], device: device" in result
        assert "out[0] = props[0].multiProcessorCount;" in result
        assert "// HIP get device UUID: output: uuids[0], device: device" in result
        assert "var uuidCopy: hipUUID = uuids[0];" in result
        assert (
            "// HIP get device name: output: names, length: 64, device: device"
            in result
        )
        assert "var firstNameChar: i32 = names[0];" in result
        assert (
            "// HIP get device PCI bus id: output: pciIds, "
            "length: 32, device: device"
        ) in result
        assert "var firstPciChar: i32 = pciIds[0];" in result
        assert "out[1] = firstNameChar;" in result
        assert "out[2] = firstPciChar;" in result
        assert "memory.addressRange.base(devicePtr)" not in result
        assert "memory.addressRange.size(devicePtr)" not in result

    def test_hip_device_attribute_reads_emit_metadata_expressions(self):
        code = """
        void host(int device, int* out) {
            int attr = 0;
            int other = 0;
            hipDeviceGetAttribute(
                &attr, hipDeviceAttributeMaxThreadsPerBlock, device
            );
            int maxThreads = attr;
            out[0] = attr;
            attr = 7;
            int manual = attr;
            hipDeviceGetAttribute(
                &other, hipDeviceAttributeWarpSize, device + 1
            );
            other++;
            int cleared = other;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "// HIP get device attribute: output: attr, "
            "attribute: hipDeviceAttributeMaxThreadsPerBlock, device: device"
        ) in result
        assert (
            "var maxThreads: i32 = (/* HIP device attribute: "
            "hipDeviceAttributeMaxThreadsPerBlock, device: device */ 0);"
        ) in result
        assert (
            "out[0] = (/* HIP device attribute: "
            "hipDeviceAttributeMaxThreadsPerBlock, device: device */ 0);"
        ) in result
        assert "attr = 7;" in result
        assert "var manual: i32 = attr;" in result
        assert (
            "// HIP get device attribute: output: other, "
            "attribute: hipDeviceAttributeWarpSize, device: (device + 1)"
        ) in result
        assert "(other++);" in result
        assert "var cleared: i32 = other;" in result
        assert "var maxThreads: i32 = attr;" not in result
        assert "out[0] = attr;" not in result
        assert "var manual: i32 = (/* HIP device attribute:" not in result
        assert "var cleared: i32 = (/* HIP device attribute:" not in result

    def test_hip_device_scalar_query_reads_emit_metadata_expressions(self):
        code = """
        void host(int device, size_t* out) {
            size_t total = 0;
            size_t statusTotal = 0;
            int major = 0;
            int minor = 0;
            hipDeviceTotalMem(&total, device);
            out[0] = total;
            total = 1024;
            size_t manualTotal = total;
            hipDeviceComputeCapability(&major, &minor, device + 1);
            int packed = major * 10 + minor;
            major = 9;
            int manualMajor = major;
            minor++;
            int manualMinor = minor;
            hipError_t err = hipDeviceTotalMem(&statusTotal, device + 2);
            size_t fromStatus = statusTotal;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "// HIP get device total memory: output: total, device: device" in result
        assert (
            "out[0] = (/* HIP device query: totalMem, device: device */ 0);" in result
        )
        assert "total = 1024;" in result
        assert "var manualTotal: u64 = total;" in result
        assert (
            "// HIP get device compute capability: major output: major, "
            "minor output: minor, device: (device + 1)"
        ) in result
        assert (
            "var packed: i32 = (((/* HIP device query: "
            "computeCapability.major, device: (device + 1) */ 0) * 10) + "
            "(/* HIP device query: computeCapability.minor, "
            "device: (device + 1) */ 0));"
        ) in result
        assert "major = 9;" in result
        assert "var manualMajor: i32 = major;" in result
        assert "(minor++);" in result
        assert "var manualMinor: i32 = minor;" in result
        assert (
            "// HIP get device total memory: output: statusTotal, "
            "device: (device + 2)"
        ) in result
        assert "var err: hipError_t = hipSuccess;" in result
        assert (
            "var fromStatus: u64 = (/* HIP device query: totalMem, "
            "device: (device + 2) */ 0);"
        ) in result
        assert "out[0] = total;" not in result
        assert "var packed: i32 = ((major * 10) + minor);" not in result
        assert "var manualTotal: u64 = (/* HIP device query:" not in result
        assert "var manualMajor: i32 = (/* HIP device query:" not in result
        assert "var manualMinor: i32 = (/* HIP device query:" not in result
        assert "var fromStatus: u64 = statusTotal;" not in result

    def test_hip_device_current_and_count_reads_emit_metadata_expressions(self):
        code = """
        void host(int* out) {
            int current = -1;
            int count = 0;
            int statusCurrent = -1;
            int statusCount = 0;
            hipGetDevice(&current);
            out[0] = current;
            hipSetDevice(current);
            current = 3;
            int manualCurrent = current;
            hipGetDeviceCount(&count);
            int total = count;
            count++;
            int manualCount = count;
            hipError_t errDevice = hipGetDevice(&statusCurrent);
            int fromStatusCurrent = statusCurrent;
            hipError_t errCount = hipGetDeviceCount(&statusCount);
            int fromStatusCount = statusCount;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "// HIP get current device: output: current" in result
        assert "out[0] = (/* HIP device query: currentDevice */ 0);" in result
        assert "// HIP set device: current" in result
        assert "current = 3;" in result
        assert "var manualCurrent: i32 = current;" in result
        assert "// HIP get device count: output: count" in result
        assert "var total: i32 = (/* HIP device query: deviceCount */ 0);" in result
        assert "(count++);" in result
        assert "var manualCount: i32 = count;" in result
        assert "// HIP get current device: output: statusCurrent" in result
        assert "var errDevice: hipError_t = hipSuccess;" in result
        assert (
            "var fromStatusCurrent: i32 = " "(/* HIP device query: currentDevice */ 0);"
        ) in result
        assert "// HIP get device count: output: statusCount" in result
        assert "var errCount: hipError_t = hipSuccess;" in result
        assert (
            "var fromStatusCount: i32 = " "(/* HIP device query: deviceCount */ 0);"
        ) in result
        assert "out[0] = current;" not in result
        assert "var total: i32 = count;" not in result
        assert "var manualCurrent: i32 = (/* HIP device query:" not in result
        assert "var manualCount: i32 = (/* HIP device query:" not in result
        assert "var fromStatusCurrent: i32 = statusCurrent;" not in result
        assert "var fromStatusCount: i32 = statusCount;" not in result

    def test_hip_device_selection_limit_and_flag_reads_emit_metadata_expressions(
        self,
    ):
        """Test selected-device, limit, and flag outputs lower to metadata."""
        code = """
        void host(hipDeviceProp_t* props, char* pciBusId, int* out, size_t* sizes) {
            int device = 0;
            size_t limitValue = 0;
            size_t statusLimit = 0;
            unsigned int flags = 0;
            hipChooseDevice(&device, props);
            out[0] = device;
            device = 4;
            int manualDevice = device;
            hipError_t errDevice = hipDeviceGetByPCIBusId(&device, pciBusId);
            out[1] = device;
            device++;
            int manualBusDevice = device;
            hipDeviceGetLimit(&limitValue, hipLimitMallocHeapSize);
            sizes[0] = limitValue;
            hipDeviceSetLimit(hipLimitMallocHeapSize, limitValue);
            limitValue = 4096;
            size_t manualLimit = limitValue;
            hipError_t errLimit =
                hipDeviceGetLimit(&statusLimit, hipLimitPrintfFifoSize);
            size_t statusLimitValue = statusLimit;
            hipGetDeviceFlags(&flags);
            unsigned int capturedFlags = flags;
            hipSetDeviceFlags(flags);
            flags++;
            unsigned int manualFlags = flags;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "// HIP choose device: output: device, properties: props" in result
        assert "out[0] = (/* HIP device query: selectedDevice */ 0);" in result
        assert "device = 4;" in result
        assert "var manualDevice: i32 = device;" in result
        assert (
            "// HIP get device by PCI bus id: output: device, bus id: pciBusId"
            in result
        )
        assert "var errDevice: hipError_t = hipSuccess;" in result
        assert (
            "out[1] = (/* HIP device query: deviceByPCIBusId(pciBusId) */ 0);" in result
        )
        assert "(device++);" in result
        assert "var manualBusDevice: i32 = device;" in result
        assert (
            "// HIP get device limit: output: limitValue, "
            "limit: hipLimitMallocHeapSize"
        ) in result
        assert (
            "sizes[0] = (/* HIP device query: limit.hipLimitMallocHeapSize */ 0);"
            in result
        )
        assert (
            "// HIP set device limit: limit: hipLimitMallocHeapSize, "
            "value: limitValue"
        ) in result
        assert "limitValue = 4096;" in result
        assert "var manualLimit: u64 = limitValue;" in result
        assert (
            "// HIP get device limit: output: statusLimit, "
            "limit: hipLimitPrintfFifoSize"
        ) in result
        assert "var errLimit: hipError_t = hipSuccess;" in result
        assert (
            "var statusLimitValue: u64 = "
            "(/* HIP device query: limit.hipLimitPrintfFifoSize */ 0);"
        ) in result
        assert "// HIP get device flags: output: flags" in result
        assert (
            "var capturedFlags: u32 = (/* HIP device query: deviceFlags */ 0);"
            in result
        )
        assert "// HIP set device flags: flags" in result
        assert "(flags++);" in result
        assert "var manualFlags: u32 = flags;" in result
        assert "out[0] = device;" not in result
        assert "out[1] = device;" not in result
        assert "sizes[0] = limitValue;" not in result
        assert "var capturedFlags: u32 = flags;" not in result
        assert "var manualDevice: i32 = (/* HIP device query:" not in result
        assert "var manualBusDevice: i32 = (/* HIP device query:" not in result
        assert "var manualLimit: u64 = (/* HIP device query:" not in result
        assert "var manualFlags: u32 = (/* HIP device query:" not in result

    def test_hip_cache_and_shared_memory_config_reads_emit_metadata_expressions(
        self,
    ):
        """Test HIP cache/shared-memory config outputs lower to metadata."""
        code = """
        void host(int* out) {
            hipFuncCache_t deviceCache = hipFuncCachePreferNone;
            hipSharedMemConfig deviceShared = hipSharedMemBankSizeDefault;
            hipFuncCache_t contextCache = hipFuncCachePreferNone;
            hipSharedMemConfig contextShared = hipSharedMemBankSizeDefault;
            hipFuncCache_t statusCache = hipFuncCachePreferNone;
            hipSharedMemConfig statusShared = hipSharedMemBankSizeDefault;
            hipDeviceGetCacheConfig(&deviceCache);
            out[0] = deviceCache;
            hipDeviceSetCacheConfig(deviceCache);
            deviceCache = hipFuncCachePreferEqual;
            hipFuncCache_t manualDeviceCache = deviceCache;
            hipDeviceGetSharedMemConfig(&deviceShared);
            out[1] = deviceShared;
            hipDeviceSetSharedMemConfig(deviceShared);
            deviceShared = hipSharedMemBankSizeEightByte;
            hipSharedMemConfig manualDeviceShared = deviceShared;
            hipError_t errCache = hipCtxGetCacheConfig(&contextCache);
            out[2] = contextCache;
            hipCtxSetCacheConfig(contextCache);
            contextCache = hipFuncCachePreferL1;
            hipFuncCache_t manualContextCache = contextCache;
            hipError_t errShared = hipCtxGetSharedMemConfig(&contextShared);
            out[3] = contextShared;
            hipCtxSetSharedMemConfig(contextShared);
            contextShared = hipSharedMemBankSizeFourByte;
            hipSharedMemConfig manualContextShared = contextShared;
            hipError_t statusDeviceCache = hipDeviceGetCacheConfig(&statusCache);
            out[4] = statusCache;
            hipError_t statusDeviceShared =
                hipDeviceGetSharedMemConfig(&statusShared);
            out[5] = statusShared;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "// HIP get device cache config: output: deviceCache" in result
        assert "out[0] = (/* HIP device query: cacheConfig */ 0);" in result
        assert "// HIP set device cache config: deviceCache" in result
        assert "deviceCache = hipFuncCachePreferEqual;" in result
        assert "var manualDeviceCache: hipFuncCache_t = deviceCache;" in result
        assert "// HIP get device shared memory config: output: deviceShared" in result
        assert "out[1] = (/* HIP device query: sharedMemConfig */ 0);" in result
        assert "// HIP set device shared memory config: deviceShared" in result
        assert "deviceShared = hipSharedMemBankSizeEightByte;" in result
        assert "var manualDeviceShared: hipSharedMemConfig = deviceShared;" in result
        assert "// HIP context get cache config: output: contextCache" in result
        assert "var errCache: hipError_t = hipSuccess;" in result
        assert "out[2] = (/* HIP device query: context.cacheConfig */ 0);" in result
        assert "// HIP context set cache config: contextCache" in result
        assert "contextCache = hipFuncCachePreferL1;" in result
        assert "var manualContextCache: hipFuncCache_t = contextCache;" in result
        assert (
            "// HIP context get shared memory config: output: contextShared" in result
        )
        assert "var errShared: hipError_t = hipSuccess;" in result
        assert "out[3] = (/* HIP device query: context.sharedMemConfig */ 0);" in result
        assert "// HIP context set shared memory config: contextShared" in result
        assert "contextShared = hipSharedMemBankSizeFourByte;" in result
        assert "var manualContextShared: hipSharedMemConfig = contextShared;" in result
        assert "var statusDeviceCache: hipError_t = hipSuccess;" in result
        assert "out[4] = (/* HIP device query: cacheConfig */ 0);" in result
        assert "var statusDeviceShared: hipError_t = hipSuccess;" in result
        assert "out[5] = (/* HIP device query: sharedMemConfig */ 0);" in result
        assert "out[0] = deviceCache;" not in result
        assert "out[1] = deviceShared;" not in result
        assert "out[2] = contextCache;" not in result
        assert "out[3] = contextShared;" not in result
        assert "out[4] = statusCache;" not in result
        assert "out[5] = statusShared;" not in result
        assert (
            "var manualDeviceCache: hipFuncCache_t = (/* HIP device query:"
            not in result
        )
        assert (
            "var manualDeviceShared: hipSharedMemConfig = (/* HIP device query:"
            not in result
        )
        assert (
            "var manualContextCache: hipFuncCache_t = (/* HIP device query:"
            not in result
        )
        assert (
            "var manualContextShared: hipSharedMemConfig = (/* HIP device query:"
            not in result
        )

    def test_hip_context_scalar_output_reads_emit_metadata_expressions(self):
        code = """
        void host(hipCtx_t ctx, int* out) {
            hipDevice_t device;
            unsigned int apiVersion = 0;
            unsigned int flags = 0;
            unsigned int statusFlags = 0;
            int active = 0;
            int statusActive = 0;
            hipCtxGetDevice(&device);
            out[0] = device;
            device = 2;
            hipDevice_t manualDevice = device;
            hipError_t errApi = hipCtxGetApiVersion(ctx, &apiVersion);
            out[1] = apiVersion;
            apiVersion = 13;
            unsigned int manualApiVersion = apiVersion;
            hipCtxGetFlags(&flags);
            out[2] = flags;
            hipDevicePrimaryCtxSetFlags(device, flags);
            flags = 7;
            unsigned int manualContextFlags = flags;
            hipDevicePrimaryCtxGetState(device, &flags, &active);
            out[3] = flags;
            out[4] = active;
            hipDevicePrimaryCtxSetFlags(device, flags);
            flags = 9;
            active = 1;
            unsigned int manualPrimaryFlags = flags;
            int manualPrimaryActive = active;
            hipError_t errState =
                hipDevicePrimaryCtxGetState(
                    device + 1,
                    &statusFlags,
                    &statusActive
                );
            out[5] = statusFlags;
            out[6] = statusActive;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "// HIP context get device: output: device" in result
        assert "out[0] = (/* HIP device query: context.device */ 0);" in result
        assert "device = 2;" in result
        assert "var manualDevice: hipDevice_t = device;" in result
        assert (
            "// HIP context get API version: context: ctx, output: apiVersion" in result
        )
        assert "var errApi: hipError_t = hipSuccess;" in result
        assert "out[1] = (/* HIP device query: context.apiVersion(ctx) */ 0);" in result
        assert "apiVersion = 13;" in result
        assert "var manualApiVersion: u32 = apiVersion;" in result
        assert "// HIP context get flags: output: flags" in result
        assert "out[2] = (/* HIP device query: context.flags */ 0);" in result
        assert (
            "// HIP primary context set flags: device: device, flags: flags" in result
        )
        assert "flags = 7;" in result
        assert "var manualContextFlags: u32 = flags;" in result
        assert (
            "// HIP primary context get state: device: device, "
            "flags output: flags, active output: active"
        ) in result
        assert (
            "out[3] = (/* HIP device query: primaryContext.flags, "
            "device: device */ 0);"
        ) in result
        assert (
            "out[4] = (/* HIP device query: primaryContext.active, "
            "device: device */ 0);"
        ) in result
        assert "flags = 9;" in result
        assert "active = 1;" in result
        assert "var manualPrimaryFlags: u32 = flags;" in result
        assert "var manualPrimaryActive: i32 = active;" in result
        assert (
            "// HIP primary context get state: device: (device + 1), "
            "flags output: statusFlags, active output: statusActive"
        ) in result
        assert "var errState: hipError_t = hipSuccess;" in result
        assert (
            "out[5] = (/* HIP device query: primaryContext.flags, "
            "device: (device + 1) */ 0);"
        ) in result
        assert (
            "out[6] = (/* HIP device query: primaryContext.active, "
            "device: (device + 1) */ 0);"
        ) in result
        assert "out[0] = device;" not in result
        assert "out[1] = apiVersion;" not in result
        assert "out[2] = flags;" not in result
        assert "out[3] = flags;" not in result
        assert "out[4] = active;" not in result
        assert "out[5] = statusFlags;" not in result
        assert "out[6] = statusActive;" not in result
        assert "var manualDevice: hipDevice_t = (/* HIP device query:" not in result
        assert "var manualApiVersion: u32 = (/* HIP device query:" not in result
        assert "var manualContextFlags: u32 = (/* HIP device query:" not in result
        assert "var manualPrimaryFlags: u32 = (/* HIP device query:" not in result
        assert "var manualPrimaryActive: i32 = (/* HIP device query:" not in result

    def test_hip_driver_device_output_reads_emit_metadata_expressions(self):
        code = """
        void host(int ordinal, hipDevice_t peerDevice, int* out) {
            hipDevice_t device;
            hipDevice_t statusDevice;
            int canAccess = 0;
            int statusCanAccess = 0;
            int p2pAttribute = 0;
            int statusP2PAttribute = 0;
            unsigned int linkType = 0;
            unsigned int hopCount = 0;
            unsigned int statusLinkType = 0;
            unsigned int statusHopCount = 0;
            hipDeviceGet(&device, ordinal);
            out[0] = device;
            hipDeviceCanAccessPeer(&canAccess, device, peerDevice);
            out[1] = canAccess;
            canAccess = 0;
            int manualCanAccess = canAccess;
            hipDeviceGetP2PAttribute(
                &p2pAttribute,
                hipDevP2PAttrPerformanceRank,
                device,
                peerDevice
            );
            out[2] = p2pAttribute;
            p2pAttribute = 7;
            int manualP2PAttribute = p2pAttribute;
            hipExtGetLinkTypeAndHopCount(
                device,
                peerDevice,
                &linkType,
                &hopCount
            );
            out[3] = linkType;
            out[4] = hopCount;
            linkType = 3;
            hopCount = 4;
            unsigned int manualLinkType = linkType;
            unsigned int manualHopCount = hopCount;
            hipError_t errDevice = hipDeviceGet(&statusDevice, ordinal + 1);
            out[5] = statusDevice;
            hipError_t errCanAccess =
                hipDeviceCanAccessPeer(&statusCanAccess, device, peerDevice);
            out[6] = statusCanAccess;
            hipError_t errP2P =
                hipDeviceGetP2PAttribute(
                    &statusP2PAttribute,
                    hipDevP2PAttrAccessSupported,
                    device,
                    peerDevice
                );
            out[7] = statusP2PAttribute;
            hipError_t errLink =
                hipExtGetLinkTypeAndHopCount(
                    device,
                    peerDevice,
                    &statusLinkType,
                    &statusHopCount
                );
            out[8] = statusLinkType;
            out[9] = statusHopCount;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "// HIP get device handle: output: device, ordinal: ordinal" in result
        assert "out[0] = (/* HIP device query: deviceHandle(ordinal) */ 0);" in result
        assert (
            "// HIP device can access peer: output: canAccess, device: device, "
            "peer device: peerDevice"
        ) in result
        assert (
            "out[1] = (/* HIP device query: canAccessPeer(device, peerDevice) */ 0);"
            in result
        )
        assert "canAccess = 0;" in result
        assert "var manualCanAccess: i32 = canAccess;" in result
        assert (
            "// HIP get P2P attribute: output: p2pAttribute, "
            "attribute: hipDevP2PAttrPerformanceRank, source device: device, "
            "destination device: peerDevice"
        ) in result
        assert (
            "out[2] = (/* HIP device query: "
            "p2pAttribute.hipDevP2PAttrPerformanceRank(device, peerDevice) */ 0);"
            in result
        )
        assert "p2pAttribute = 7;" in result
        assert "var manualP2PAttribute: i32 = p2pAttribute;" in result
        assert (
            "// HIP get link type and hop count: device 1: device, "
            "device 2: peerDevice, link type output: linkType, "
            "hop count output: hopCount"
        ) in result
        assert (
            "out[3] = (/* HIP device query: linkType(device, peerDevice) */ 0);"
            in result
        )
        assert (
            "out[4] = (/* HIP device query: hopCount(device, peerDevice) */ 0);"
            in result
        )
        assert "linkType = 3;" in result
        assert "hopCount = 4;" in result
        assert "var manualLinkType: u32 = linkType;" in result
        assert "var manualHopCount: u32 = hopCount;" in result
        assert (
            "// HIP get device handle: output: statusDevice, ordinal: (ordinal + 1)"
            in result
        )
        assert "var errDevice: hipError_t = hipSuccess;" in result
        assert (
            "out[5] = (/* HIP device query: deviceHandle((ordinal + 1)) */ 0);"
            in result
        )
        assert "var errCanAccess: hipError_t = hipSuccess;" in result
        assert (
            "out[6] = (/* HIP device query: canAccessPeer(device, peerDevice) */ 0);"
            in result
        )
        assert "var errP2P: hipError_t = hipSuccess;" in result
        assert (
            "out[7] = (/* HIP device query: "
            "p2pAttribute.hipDevP2PAttrAccessSupported(device, peerDevice) */ 0);"
            in result
        )
        assert "var errLink: hipError_t = hipSuccess;" in result
        assert (
            "out[8] = (/* HIP device query: linkType(device, peerDevice) */ 0);"
            in result
        )
        assert (
            "out[9] = (/* HIP device query: hopCount(device, peerDevice) */ 0);"
            in result
        )
        assert "out[0] = device;" not in result
        assert "out[1] = canAccess;" not in result
        assert "out[2] = p2pAttribute;" not in result
        assert "out[3] = linkType;" not in result
        assert "out[4] = hopCount;" not in result
        assert "out[5] = statusDevice;" not in result
        assert "out[6] = statusCanAccess;" not in result
        assert "out[7] = statusP2PAttribute;" not in result
        assert "out[8] = statusLinkType;" not in result
        assert "out[9] = statusHopCount;" not in result
        assert "var manualCanAccess: i32 = (/* HIP device query:" not in result
        assert "var manualP2PAttribute: i32 = (/* HIP device query:" not in result
        assert "var manualLinkType: u32 = (/* HIP device query:" not in result
        assert "var manualHopCount: u32 = (/* HIP device query:" not in result

    def test_hip_device_context_array_outputs_clear_stale_metadata(self):
        code = """
        void queryDeviceContextArrayOutputs(
            hipDeviceptr_t devicePtr,
            hipCtx_t ctx,
            int ordinal,
            hipDevice_t peerDevice,
            char* pciBusId,
            hipDevice_t* devices,
            int* values,
            size_t* sizes,
            hipFuncCache_t* cacheConfigs,
            hipSharedMemConfig* sharedConfigs,
            unsigned int* flags,
            int* out
        ) {
            size_t staleSize = 0;

            hipMemGetAddressRange((void**)&devices, &staleSize, devicePtr);
            hipGetDevice(&devices[0]);
            out[0] = devices[0];
            hipDeviceGetByPCIBusId(&devices[1], pciBusId);
            out[1] = devices[1];
            hipDeviceGet(&devices[2], ordinal);
            out[2] = devices[2];
            hipCtxGetDevice(&devices[3]);
            out[3] = devices[3];

            hipMemGetAddressRange((void**)&values, &staleSize, devicePtr);
            hipGetDeviceCount(&values[0]);
            out[4] = values[0];
            hipDeviceGetAttribute(
                &values[1],
                hipDeviceAttributeWarpSize,
                ordinal
            );
            out[5] = values[1];
            hipDeviceComputeCapability(&values[2], &values[3], ordinal);
            out[6] = values[2];
            out[7] = values[3];
            hipDeviceCanAccessPeer(&values[4], devices[0], peerDevice);
            out[8] = values[4];
            hipDeviceGetP2PAttribute(
                &values[5],
                hipDevP2PAttrAccessSupported,
                devices[0],
                peerDevice
            );
            out[9] = values[5];

            hipMemGetAddressRange((void**)&sizes, &staleSize, devicePtr);
            hipDeviceTotalMem(&sizes[0], ordinal);
            out[10] = sizes[0];
            hipDeviceGetLimit(&sizes[1], hipLimitMallocHeapSize);
            out[11] = sizes[1];

            hipMemGetAddressRange((void**)&cacheConfigs, &staleSize, devicePtr);
            hipDeviceGetCacheConfig(&cacheConfigs[0]);
            out[12] = cacheConfigs[0];
            hipCtxGetCacheConfig(&cacheConfigs[1]);
            out[13] = cacheConfigs[1];

            hipMemGetAddressRange((void**)&sharedConfigs, &staleSize, devicePtr);
            hipDeviceGetSharedMemConfig(&sharedConfigs[0]);
            out[14] = sharedConfigs[0];
            hipCtxGetSharedMemConfig(&sharedConfigs[1]);
            out[15] = sharedConfigs[1];

            hipMemGetAddressRange((void**)&flags, &staleSize, devicePtr);
            hipGetDeviceFlags(&flags[0]);
            out[16] = flags[0];
            hipCtxGetApiVersion(ctx, &flags[1]);
            out[17] = flags[1];
            hipCtxGetFlags(&flags[2]);
            out[18] = flags[2];
            hipDevicePrimaryCtxGetState(devices[0], &flags[3], &values[6]);
            out[19] = flags[3];
            out[20] = values[6];
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "// HIP get current device: output: devices[0]" in result
        assert "out[0] = devices[0];" in result
        assert (
            "// HIP get device by PCI bus id: output: devices[1], " "bus id: pciBusId"
        ) in result
        assert "out[1] = devices[1];" in result
        assert (
            "// HIP get device handle: output: devices[2], ordinal: ordinal" in result
        )
        assert "out[2] = devices[2];" in result
        assert "// HIP context get device: output: devices[3]" in result
        assert "out[3] = devices[3];" in result
        assert "// HIP get device count: output: values[0]" in result
        assert "out[4] = values[0];" in result
        assert (
            "// HIP get device attribute: output: values[1], "
            "attribute: hipDeviceAttributeWarpSize, device: ordinal"
        ) in result
        assert "out[5] = values[1];" in result
        assert (
            "// HIP get device compute capability: major output: values[2], "
            "minor output: values[3], device: ordinal"
        ) in result
        assert "out[6] = values[2];" in result
        assert "out[7] = values[3];" in result
        assert (
            "// HIP device can access peer: output: values[4], "
            "device: devices[0], peer device: peerDevice"
        ) in result
        assert "out[8] = values[4];" in result
        assert (
            "// HIP get P2P attribute: output: values[5], "
            "attribute: hipDevP2PAttrAccessSupported, "
            "source device: devices[0], destination device: peerDevice"
        ) in result
        assert "out[9] = values[5];" in result
        assert (
            "// HIP get device total memory: output: sizes[0], device: ordinal"
            in result
        )
        assert "out[10] = sizes[0];" in result
        assert (
            "// HIP get device limit: output: sizes[1], "
            "limit: hipLimitMallocHeapSize"
        ) in result
        assert "out[11] = sizes[1];" in result
        assert "// HIP get device cache config: output: cacheConfigs[0]" in result
        assert "out[12] = cacheConfigs[0];" in result
        assert "// HIP context get cache config: output: cacheConfigs[1]" in result
        assert "out[13] = cacheConfigs[1];" in result
        assert (
            "// HIP get device shared memory config: output: sharedConfigs[0]" in result
        )
        assert "out[14] = sharedConfigs[0];" in result
        assert (
            "// HIP context get shared memory config: output: sharedConfigs[1]"
            in result
        )
        assert "out[15] = sharedConfigs[1];" in result
        assert "// HIP get device flags: output: flags[0]" in result
        assert "out[16] = flags[0];" in result
        assert (
            "// HIP context get API version: context: ctx, output: flags[1]" in result
        )
        assert "out[17] = flags[1];" in result
        assert "// HIP context get flags: output: flags[2]" in result
        assert "out[18] = flags[2];" in result
        assert (
            "// HIP primary context get state: device: devices[0], "
            "flags output: flags[3], active output: values[6]"
        ) in result
        assert "out[19] = flags[3];" in result
        assert "out[20] = values[6];" in result
        assert "memory.addressRange.base(devicePtr)" not in result
        assert "memory.addressRange.size(devicePtr)" not in result

    def test_hip_runtime_version_output_reads_emit_metadata_expressions(self):
        code = """
        void host(int* out) {
            int driverVersion = 0;
            int runtimeVersion = 0;
            int statusDriverVersion = 0;
            int statusRuntimeVersion = 0;
            void* proc = 0;
            unsigned int procFlags = 0;
            hipDriverProcAddressQueryResult procStatus;
            hipDriverGetVersion(&driverVersion);
            hipRuntimeGetVersion(&runtimeVersion);
            out[0] = driverVersion;
            out[1] = runtimeVersion;
            hipGetProcAddress(
                "hipMalloc",
                &proc,
                runtimeVersion,
                procFlags,
                &procStatus
            );
            driverVersion = 1;
            runtimeVersion = 2;
            int manualDriverVersion = driverVersion;
            int manualRuntimeVersion = runtimeVersion;
            hipError_t errDriver = hipDriverGetVersion(&statusDriverVersion);
            hipError_t errRuntime = hipRuntimeGetVersion(&statusRuntimeVersion);
            out[2] = statusDriverVersion;
            out[3] = statusRuntimeVersion;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "// HIP get driver version: output: driverVersion" in result
        assert "// HIP get runtime version: output: runtimeVersion" in result
        assert "out[0] = (/* HIP device query: driver.version */ 0);" in result
        assert "out[1] = (/* HIP device query: runtime.version */ 0);" in result
        assert (
            '// HIP get proc address: symbol: "hipMalloc", output: proc, '
            "version: runtimeVersion, flags: procFlags, "
            "status output: procStatus"
        ) in result
        assert "driverVersion = 1;" in result
        assert "runtimeVersion = 2;" in result
        assert "var manualDriverVersion: i32 = driverVersion;" in result
        assert "var manualRuntimeVersion: i32 = runtimeVersion;" in result
        assert "// HIP get driver version: output: statusDriverVersion" in result
        assert "// HIP get runtime version: output: statusRuntimeVersion" in result
        assert "var errDriver: hipError_t = hipSuccess;" in result
        assert "var errRuntime: hipError_t = hipSuccess;" in result
        assert "out[2] = (/* HIP device query: driver.version */ 0);" in result
        assert "out[3] = (/* HIP device query: runtime.version */ 0);" in result
        assert "out[0] = driverVersion;" not in result
        assert "out[1] = runtimeVersion;" not in result
        assert "out[2] = statusDriverVersion;" not in result
        assert "out[3] = statusRuntimeVersion;" not in result
        assert "var manualDriverVersion: i32 = (/* HIP device query:" not in result
        assert "var manualRuntimeVersion: i32 = (/* HIP device query:" not in result

    def test_hip_runtime_version_proc_array_outputs_clear_stale_metadata(self):
        code = """
        void queryVersionProcArrayOutputs(
            hipDeviceptr_t devicePtr,
            void** procs,
            hipDriverProcAddressQueryResult* statuses,
            int* versions,
            int* out
        ) {
            size_t staleSize = 0;
            unsigned int flags = 0;

            hipMemGetAddressRange((void**)&versions, &staleSize, devicePtr);
            hipDriverGetVersion(&versions[0]);
            out[0] = versions[0];
            hipRuntimeGetVersion(&versions[1]);
            out[1] = versions[1];

            hipMemGetAddressRange((void**)&procs, &staleSize, devicePtr);
            hipMemGetAddressRange((void**)&statuses, &staleSize, devicePtr);
            hipGetProcAddress(
                "hipMalloc",
                &procs[0],
                versions[1],
                flags,
                &statuses[0]
            );
            void* selected = procs[0];
            out[2] = statuses[0];
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "// HIP get driver version: output: versions[0]" in result
        assert "out[0] = versions[0];" in result
        assert "// HIP get runtime version: output: versions[1]" in result
        assert "out[1] = versions[1];" in result
        assert (
            '// HIP get proc address: symbol: "hipMalloc", output: procs[0], '
            "version: versions[1], flags: flags, status output: statuses[0]"
        ) in result
        assert "var selected: ptr<void> = procs[0];" in result
        assert "out[2] = statuses[0];" in result
        assert "memory.addressRange.base(devicePtr)" not in result
        assert "memory.addressRange.size(devicePtr)" not in result

    def test_hip_stream_scalar_output_reads_emit_metadata_expressions(self):
        code = """
        void host(hipStream_t stream, int* out) {
            int leastPriority = 0;
            int greatestPriority = 0;
            int statusLeastPriority = 0;
            int statusGreatestPriority = 0;
            unsigned int flags = 0;
            unsigned int statusFlags = 0;
            int priority = 0;
            int statusPriority = 0;
            hipStreamCaptureStatus captureStatus;
            hipStreamCaptureStatus statusCaptureStatus;
            unsigned long long captureId = 0;
            unsigned long long statusCaptureId = 0;
            size_t numDeps = 0;
            size_t statusNumDeps = 0;
            hipGraph_t graph;
            hipGraphNode_t* deps;
            hipDeviceGetStreamPriorityRange(&leastPriority, &greatestPriority);
            out[0] = leastPriority;
            out[1] = greatestPriority;
            leastPriority = 1;
            greatestPriority = 2;
            int manualLeastPriority = leastPriority;
            int manualGreatestPriority = greatestPriority;
            hipStreamGetFlags(stream, &flags);
            out[2] = flags;
            hipStreamUpdateCaptureDependencies(stream, deps, numDeps, flags);
            flags = 0;
            unsigned int manualFlags = flags;
            hipStreamGetPriority(stream, &priority);
            out[3] = priority;
            priority = 3;
            int manualPriority = priority;
            hipStreamIsCapturing(stream, &captureStatus);
            out[4] = captureStatus;
            hipStreamGetCaptureInfo(stream, &captureStatus, &captureId);
            out[5] = captureStatus;
            out[6] = captureId;
            hipStreamGetCaptureInfo_v2(
                stream,
                &captureStatus,
                &captureId,
                &graph,
                &deps,
                &numDeps
            );
            out[7] = captureStatus;
            out[8] = captureId;
            out[9] = numDeps;
            numDeps = 4;
            size_t manualNumDeps = numDeps;
            hipError_t errRange =
                hipDeviceGetStreamPriorityRange(
                    &statusLeastPriority,
                    &statusGreatestPriority
                );
            out[10] = statusLeastPriority;
            out[11] = statusGreatestPriority;
            hipError_t errFlags = hipStreamGetFlags(stream, &statusFlags);
            out[12] = statusFlags;
            hipError_t errPriority =
                hipStreamGetPriority(stream, &statusPriority);
            out[13] = statusPriority;
            hipError_t errCapture =
                hipStreamGetCaptureInfo_v2(
                    stream,
                    &statusCaptureStatus,
                    &statusCaptureId,
                    &graph,
                    &deps,
                    &statusNumDeps
                );
            out[14] = statusCaptureStatus;
            out[15] = statusCaptureId;
            out[16] = statusNumDeps;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "// HIP get stream priority range: least output: leastPriority, "
            "greatest output: greatestPriority"
        ) in result
        assert (
            "out[0] = (/* HIP device query: streamPriorityRange.least */ 0);" in result
        )
        assert (
            "out[1] = (/* HIP device query: streamPriorityRange.greatest */ 0);"
            in result
        )
        assert "leastPriority = 1;" in result
        assert "greatestPriority = 2;" in result
        assert "var manualLeastPriority: i32 = leastPriority;" in result
        assert "var manualGreatestPriority: i32 = greatestPriority;" in result
        assert "// HIP get stream flags: stream: stream, output: flags" in result
        assert "out[2] = (/* HIP device query: stream.flags(stream) */ 0);" in result
        assert (
            "// HIP stream update capture dependencies: stream: stream, "
            "dependencies: deps, count: numDeps, flags: flags"
        ) in result
        assert "flags = 0;" in result
        assert "var manualFlags: u32 = flags;" in result
        assert "// HIP get stream priority: stream: stream, output: priority" in result
        assert "out[3] = (/* HIP device query: stream.priority(stream) */ 0);" in result
        assert "priority = 3;" in result
        assert "var manualPriority: i32 = priority;" in result
        assert (
            "// HIP stream is capturing: stream: stream, output: captureStatus"
            in result
        )
        assert (
            "out[4] = (/* HIP device query: stream.captureStatus(stream) */ 0);"
            in result
        )
        assert (
            "// HIP stream capture info: stream: stream, "
            "status output: captureStatus, id output: captureId"
        ) in result
        assert (
            "out[5] = (/* HIP device query: stream.captureStatus(stream) */ 0);"
            in result
        )
        assert (
            "out[6] = (/* HIP device query: stream.captureId(stream) */ 0);" in result
        )
        assert (
            "// HIP stream capture info: stream: stream, "
            "status output: captureStatus, id output: captureId, "
            "graph output: graph, dependencies output: deps, "
            "dependency count output: numDeps"
        ) in result
        assert (
            "out[7] = (/* HIP device query: stream.captureStatus(stream) */ 0);"
            in result
        )
        assert (
            "out[8] = (/* HIP device query: stream.captureId(stream) */ 0);" in result
        )
        assert (
            "out[9] = (/* HIP device query: "
            "stream.captureDependencyCount(stream) */ 0);"
        ) in result
        assert "numDeps = 4;" in result
        assert "var manualNumDeps: u64 = numDeps;" in result
        assert "var errRange: hipError_t = hipSuccess;" in result
        assert (
            "out[10] = (/* HIP device query: streamPriorityRange.least */ 0);" in result
        )
        assert (
            "out[11] = (/* HIP device query: streamPriorityRange.greatest */ 0);"
            in result
        )
        assert "var errFlags: hipError_t = hipSuccess;" in result
        assert "out[12] = (/* HIP device query: stream.flags(stream) */ 0);" in result
        assert "var errPriority: hipError_t = hipSuccess;" in result
        assert (
            "out[13] = (/* HIP device query: stream.priority(stream) */ 0);" in result
        )
        assert "var errCapture: hipError_t = hipSuccess;" in result
        assert (
            "out[14] = (/* HIP device query: stream.captureStatus(stream) */ 0);"
            in result
        )
        assert (
            "out[15] = (/* HIP device query: stream.captureId(stream) */ 0);" in result
        )
        assert (
            "out[16] = (/* HIP device query: "
            "stream.captureDependencyCount(stream) */ 0);"
        ) in result
        assert "out[0] = leastPriority;" not in result
        assert "out[1] = greatestPriority;" not in result
        assert "out[2] = flags;" not in result
        assert "out[3] = priority;" not in result
        assert "out[4] = captureStatus;" not in result
        assert "out[6] = captureId;" not in result
        assert "out[9] = numDeps;" not in result
        assert "var manualLeastPriority: i32 = (/* HIP device query:" not in result
        assert "var manualGreatestPriority: i32 = (/* HIP device query:" not in result
        assert "var manualFlags: u32 = (/* HIP device query:" not in result
        assert "var manualPriority: i32 = (/* HIP device query:" not in result
        assert "var manualNumDeps: u64 = (/* HIP device query:" not in result

    def test_hip_stream_capture_outputs_clear_stale_metadata(self):
        code = """
        void inspectCapture(
            hipDeviceptr_t devicePtr,
            hipStream_t stream,
            unsigned long long* out
        ) {
            hipStreamCaptureMode mode;
            hipStreamCaptureStatus captureStatus;
            hipStreamCaptureStatus statusOnly;
            unsigned long long captureId = 0;
            size_t depCount = 0;
            hipGraph_t graph;
            hipGraphNode_t* deps;
            size_t staleSize = 0;

            hipMemGetAddressRange((void**)&mode, &staleSize, devicePtr);
            hipThreadExchangeStreamCaptureMode(&mode);
            out[0] = mode;

            hipMemGetAddressRange((void**)&statusOnly, &staleSize, devicePtr);
            hipStreamIsCapturing(stream, &statusOnly);
            out[1] = statusOnly;

            hipMemGetAddressRange((void**)&captureStatus, &staleSize, devicePtr);
            hipMemGetAddressRange((void**)&captureId, &staleSize, devicePtr);
            hipMemGetAddressRange((void**)&depCount, &staleSize, devicePtr);
            hipStreamGetCaptureInfo_v2(
                stream,
                &captureStatus,
                &captureId,
                &graph,
                &deps,
                &depCount
            );
            out[2] = captureStatus;
            out[3] = captureId;
            out[4] = depCount;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "// HIP exchange stream capture mode: output: mode" in result
        assert (
            "// HIP stream is capturing: stream: stream, output: statusOnly" in result
        )
        assert (
            "// HIP stream capture info: stream: stream, "
            "status output: captureStatus, id output: captureId, "
            "graph output: graph, dependencies output: deps, "
            "dependency count output: depCount"
        ) in result
        assert "out[0] = mode;" in result
        assert (
            "out[1] = (/* HIP device query: stream.captureStatus(stream) */ 0);"
            in result
        )
        assert (
            "out[2] = (/* HIP device query: stream.captureStatus(stream) */ 0);"
            in result
        )
        assert (
            "out[3] = (/* HIP device query: stream.captureId(stream) */ 0);" in result
        )
        assert (
            "out[4] = (/* HIP device query: "
            "stream.captureDependencyCount(stream) */ 0);"
        ) in result
        assert "memory.addressRange.base(devicePtr)" not in result
        assert "memory.addressRange.size(devicePtr)" not in result

    def test_hip_stream_event_array_outputs_clear_stale_metadata(self):
        code = """
        void queryStreamEventArrayOutputs(
            hipDeviceptr_t devicePtr,
            hipStream_t stream,
            hipEvent_t start,
            hipEvent_t stop,
            int* priorities,
            unsigned int* flagsOut,
            float* times,
            int* out
        ) {
            size_t staleSize = 0;

            hipMemGetAddressRange((void**)&priorities, &staleSize, devicePtr);
            hipDeviceGetStreamPriorityRange(&priorities[0], &priorities[1]);
            out[0] = priorities[0];
            out[1] = priorities[1];

            hipMemGetAddressRange((void**)&flagsOut, &staleSize, devicePtr);
            hipStreamGetFlags(stream, &flagsOut[0]);
            out[2] = flagsOut[0];

            hipMemGetAddressRange((void**)&priorities, &staleSize, devicePtr);
            hipStreamGetPriority(stream, &priorities[2]);
            out[3] = priorities[2];

            hipMemGetAddressRange((void**)&times, &staleSize, devicePtr);
            hipEventElapsedTime(&times[0], start, stop);
            float manualTime = times[0];
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "// HIP get stream priority range: least output: priorities[0], "
            "greatest output: priorities[1]"
        ) in result
        assert "out[0] = priorities[0];" in result
        assert "out[1] = priorities[1];" in result
        assert "// HIP get stream flags: stream: stream, output: flagsOut[0]" in result
        assert "out[2] = flagsOut[0];" in result
        assert (
            "// HIP get stream priority: stream: stream, output: priorities[2]"
            in result
        )
        assert "out[3] = priorities[2];" in result
        assert "// HIP event elapsed time: start -> stop, output: times[0]" in result
        assert "var manualTime: f32 = times[0];" in result
        assert "memory.addressRange.base(devicePtr)" not in result
        assert "memory.addressRange.size(devicePtr)" not in result

    def test_hip_occupancy_output_reads_emit_metadata_expressions(self):
        code = """
        void host(void* kernel, void* dynamicSmem, int* out) {
            int gridSize = 0;
            int blockSize = 0;
            int variableGridSize = 0;
            int variableBlockSize = 0;
            int flaggedGridSize = 0;
            int flaggedBlockSize = 0;
            int activeBlocks = 0;
            int flaggedActiveBlocks = 0;
            int statusGridSize = 0;
            int statusBlockSize = 0;
            int statusActiveBlocks = 0;
            hipOccupancyMaxPotentialBlockSize(
                &gridSize,
                &blockSize,
                kernel,
                0,
                0
            );
            out[0] = gridSize;
            out[1] = blockSize;
            hipOccupancyMaxActiveBlocksPerMultiprocessor(
                &activeBlocks,
                kernel,
                blockSize,
                0
            );
            out[2] = activeBlocks;
            gridSize = 1;
            blockSize = 2;
            activeBlocks = 3;
            int manualGridSize = gridSize;
            int manualBlockSize = blockSize;
            int manualActiveBlocks = activeBlocks;
            hipOccupancyMaxPotentialBlockSizeVariableSMem(
                &variableGridSize,
                &variableBlockSize,
                kernel,
                dynamicSmem,
                128
            );
            out[3] = variableGridSize;
            out[4] = variableBlockSize;
            hipOccupancyMaxPotentialBlockSizeVariableSMemWithFlags(
                &flaggedGridSize,
                &flaggedBlockSize,
                kernel,
                dynamicSmem,
                256,
                1
            );
            out[5] = flaggedGridSize;
            out[6] = flaggedBlockSize;
            hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
                &flaggedActiveBlocks,
                kernel,
                flaggedBlockSize,
                0,
                1
            );
            out[7] = flaggedActiveBlocks;
            hipError_t errPotential =
                hipOccupancyMaxPotentialBlockSize(
                    &statusGridSize,
                    &statusBlockSize,
                    kernel,
                    0,
                    0
                );
            out[8] = statusGridSize;
            out[9] = statusBlockSize;
            hipError_t errActive =
                hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
                    &statusActiveBlocks,
                    kernel,
                    statusBlockSize,
                    0,
                    1
                );
            out[10] = statusActiveBlocks;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "// HIP occupancy max potential block size: grid output: gridSize, "
            "block output: blockSize, kernel: kernel, dynamic shared memory: 0, "
            "block size limit: 0"
        ) in result
        assert (
            "out[0] = (/* HIP device query: "
            "occupancy.maxPotentialBlockSize.grid(kernel, 0, 0) */ 0);"
        ) in result
        assert (
            "out[1] = (/* HIP device query: "
            "occupancy.maxPotentialBlockSize.block(kernel, 0, 0) */ 0);"
        ) in result
        assert (
            "// HIP occupancy active blocks per multiprocessor: "
            "output: activeBlocks, kernel: kernel, block size: blockSize, "
            "dynamic shared memory: 0"
        ) in result
        assert (
            "out[2] = (/* HIP device query: "
            "occupancy.maxActiveBlocksPerMultiprocessor(kernel, blockSize, 0) */ 0);"
        ) in result
        assert "gridSize = 1;" in result
        assert "blockSize = 2;" in result
        assert "activeBlocks = 3;" in result
        assert "var manualGridSize: i32 = gridSize;" in result
        assert "var manualBlockSize: i32 = blockSize;" in result
        assert "var manualActiveBlocks: i32 = activeBlocks;" in result
        assert (
            "// HIP occupancy max potential block size: "
            "grid output: variableGridSize, block output: variableBlockSize, "
            "kernel: kernel, dynamic shared memory: dynamicSmem, "
            "block size limit: 128"
        ) in result
        assert (
            "out[3] = (/* HIP device query: "
            "occupancy.maxPotentialBlockSizeVariableSMem.grid("
            "kernel, dynamicSmem, 128) */ 0);"
        ) in result
        assert (
            "out[4] = (/* HIP device query: "
            "occupancy.maxPotentialBlockSizeVariableSMem.block("
            "kernel, dynamicSmem, 128) */ 0);"
        ) in result
        assert (
            "// HIP occupancy max potential block size: "
            "grid output: flaggedGridSize, block output: flaggedBlockSize, "
            "kernel: kernel, dynamic shared memory: dynamicSmem, "
            "block size limit: 256, flags: 1"
        ) in result
        assert (
            "out[5] = (/* HIP device query: "
            "occupancy.maxPotentialBlockSizeVariableSMemWithFlags.grid("
            "kernel, dynamicSmem, 256, 1) */ 0);"
        ) in result
        assert (
            "out[6] = (/* HIP device query: "
            "occupancy.maxPotentialBlockSizeVariableSMemWithFlags.block("
            "kernel, dynamicSmem, 256, 1) */ 0);"
        ) in result
        assert (
            "// HIP occupancy active blocks per multiprocessor: "
            "output: flaggedActiveBlocks, kernel: kernel, "
            "block size: flaggedBlockSize, dynamic shared memory: 0, flags: 1"
        ) in result
        assert (
            "out[7] = (/* HIP device query: "
            "occupancy.maxActiveBlocksPerMultiprocessorWithFlags("
            "kernel, flaggedBlockSize, 0, 1) */ 0);"
        ) in result
        assert "var errPotential: hipError_t = hipSuccess;" in result
        assert (
            "out[8] = (/* HIP device query: "
            "occupancy.maxPotentialBlockSize.grid(kernel, 0, 0) */ 0);"
        ) in result
        assert (
            "out[9] = (/* HIP device query: "
            "occupancy.maxPotentialBlockSize.block(kernel, 0, 0) */ 0);"
        ) in result
        assert "var errActive: hipError_t = hipSuccess;" in result
        assert (
            "out[10] = (/* HIP device query: "
            "occupancy.maxActiveBlocksPerMultiprocessorWithFlags("
            "kernel, statusBlockSize, 0, 1) */ 0);"
        ) in result
        assert "out[0] = gridSize;" not in result
        assert "out[1] = blockSize;" not in result
        assert "out[2] = activeBlocks;" not in result
        assert "out[3] = variableGridSize;" not in result
        assert "out[4] = variableBlockSize;" not in result
        assert "out[5] = flaggedGridSize;" not in result
        assert "out[6] = flaggedBlockSize;" not in result
        assert "out[7] = flaggedActiveBlocks;" not in result
        assert "out[8] = statusGridSize;" not in result
        assert "out[9] = statusBlockSize;" not in result
        assert "out[10] = statusActiveBlocks;" not in result
        assert "var manualGridSize: i32 = (/* HIP device query:" not in result
        assert "var manualBlockSize: i32 = (/* HIP device query:" not in result
        assert "var manualActiveBlocks: i32 = (/* HIP device query:" not in result

    def test_hip_occupancy_function_array_outputs_clear_stale_metadata(self):
        code = """
        void queryOccupancyFunctionArrayOutputs(
            hipDeviceptr_t devicePtr,
            void* kernel,
            void* dynamicSmem,
            hipFunction_t function,
            int* grids,
            int* blocks,
            int* active,
            int* values,
            hipFuncAttributes* attrs,
            int* out
        ) {
            size_t staleSize = 0;

            hipMemGetAddressRange((void**)&grids, &staleSize, devicePtr);
            hipMemGetAddressRange((void**)&blocks, &staleSize, devicePtr);
            hipOccupancyMaxPotentialBlockSize(
                &grids[0],
                &blocks[0],
                kernel,
                dynamicSmem,
                256
            );
            out[0] = grids[0];
            out[1] = blocks[0];

            hipMemGetAddressRange((void**)&active, &staleSize, devicePtr);
            hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
                &active[0],
                kernel,
                blocks[0],
                0,
                1
            );
            out[2] = active[0];

            hipMemGetAddressRange((void**)&values, &staleSize, devicePtr);
            hipFuncGetAttribute(
                &values[0],
                HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                function
            );
            out[3] = values[0];

            hipMemGetAddressRange((void**)&attrs, &staleSize, devicePtr);
            hipFuncGetAttributes(&attrs[0], function);
            out[4] = attrs[0].maxThreadsPerBlock;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "// HIP occupancy max potential block size: grid output: grids[0], "
            "block output: blocks[0], kernel: kernel, dynamic shared memory: "
            "dynamicSmem, block size limit: 256"
        ) in result
        assert "out[0] = grids[0];" in result
        assert "out[1] = blocks[0];" in result
        assert (
            "// HIP occupancy active blocks per multiprocessor: output: active[0], "
            "kernel: kernel, block size: blocks[0], dynamic shared memory: 0, "
            "flags: 1"
        ) in result
        assert "out[2] = active[0];" in result
        assert (
            "// HIP function get attribute: output: values[0], attribute: "
            "HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, function: function"
        ) in result
        assert "out[3] = values[0];" in result
        assert (
            "// HIP function get attributes: output: attrs[0], function: function"
            in result
        )
        assert "out[4] = attrs[0].maxThreadsPerBlock;" in result
        assert "memory.addressRange.base(devicePtr)" not in result
        assert "memory.addressRange.size(devicePtr)" not in result

    def test_hip_memory_event_output_reads_emit_metadata_expressions(self):
        code = """
        void host(
            hipEvent_t start,
            hipEvent_t stop,
            void* devicePtr,
            hipMemPool_t pool,
            float* times,
            size_t* sizes,
            int* attrs,
            unsigned long long* flags
        ) {
            float elapsedMs = 0.0f;
            float statusElapsedMs = 0.0f;
            size_t freeMem = 0;
            size_t totalMem = 0;
            void* basePtr;
            size_t rangeSize = 0;
            int pointerAttrValue = 0;
            int statusPointerAttrValue = 0;
            size_t pointerSize = 0;
            size_t statusPointerSize = 0;
            unsigned long long accessFlags = 0;
            unsigned long long poolAccessFlags = 0;
            unsigned int hostFlags = 0;
            size_t poolAttrValue = 0;
            size_t allocationGranularity = 0;
            hipMemLocation location;
            hipMemAllocationProp prop;
            hipEventElapsedTime(&elapsedMs, start, stop);
            times[0] = elapsedMs;
            elapsedMs = 1.0f;
            float manualElapsedMs = elapsedMs;
            hipMemGetInfo(&freeMem, &totalMem);
            sizes[0] = freeMem;
            sizes[1] = totalMem;
            hipMemGetAddressRange(&basePtr, &rangeSize, devicePtr);
            void* rangeBase = basePtr;
            sizes[2] = rangeSize;
            basePtr = devicePtr;
            rangeSize = 3;
            void* manualBase = basePtr;
            size_t manualRangeSize = rangeSize;
            hipPointerGetAttribute(
                &pointerAttrValue,
                hipPointerAttributeMemoryType,
                devicePtr
            );
            attrs[0] = pointerAttrValue;
            hipMemPtrGetInfo(devicePtr, &pointerSize);
            sizes[3] = pointerSize;
            hipMemGetAccess(&accessFlags, &location, devicePtr);
            flags[0] = accessFlags;
            hipMemPoolGetAttribute(pool, hipMemPoolAttrReleaseThreshold, &poolAttrValue);
            sizes[4] = poolAttrValue;
            hipMemPoolGetAccess(&poolAccessFlags, pool, &location);
            flags[1] = poolAccessFlags;
            hipHostGetFlags(&hostFlags, devicePtr);
            flags[2] = hostFlags;
            hipMemGetAllocationGranularity(
                &allocationGranularity,
                &prop,
                hipMemAllocationGranularityMinimum
            );
            sizes[5] = allocationGranularity;
            freeMem = 4;
            totalMem = 5;
            pointerAttrValue = 6;
            pointerSize = 7;
            accessFlags = 8;
            poolAttrValue = 9;
            poolAccessFlags = 10;
            hostFlags = 11;
            allocationGranularity = 12;
            size_t manualFreeMem = freeMem;
            size_t manualTotalMem = totalMem;
            int manualPointerAttrValue = pointerAttrValue;
            size_t manualPointerSize = pointerSize;
            unsigned long long manualAccessFlags = accessFlags;
            size_t manualPoolAttrValue = poolAttrValue;
            unsigned long long manualPoolAccessFlags = poolAccessFlags;
            unsigned int manualHostFlags = hostFlags;
            size_t manualAllocationGranularity = allocationGranularity;
            hipError_t errElapsed =
                hipEventElapsedTime(&statusElapsedMs, start, stop);
            times[1] = statusElapsedMs;
            hipError_t errPointerSize =
                hipMemPtrGetInfo(devicePtr, &statusPointerSize);
            sizes[6] = statusPointerSize;
            hipError_t errPointerAttr =
                hipPointerGetAttribute(
                    &statusPointerAttrValue,
                    hipPointerAttributeDevicePointer,
                    devicePtr
                );
            attrs[1] = statusPointerAttrValue;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "// HIP event elapsed time: start -> stop, output: elapsedMs" in result
        assert (
            "times[0] = (/* HIP device query: " "event.elapsedTime(start, stop) */ 0);"
        ) in result
        assert "elapsedMs = 1.0f;" in result
        assert "var manualElapsedMs: f32 = elapsedMs;" in result
        assert (
            "// HIP memory info: free output: freeMem, total output: totalMem" in result
        )
        assert "sizes[0] = (/* HIP device query: memory.info.free */ 0);" in result
        assert "sizes[1] = (/* HIP device query: memory.info.total */ 0);" in result
        assert (
            "// HIP driver memory address range: base output: basePtr, "
            "size output: rangeSize, pointer: devicePtr"
        ) in result
        assert (
            "var rangeBase: ptr<void> = (/* HIP device query: "
            "memory.addressRange.base(devicePtr) */ 0);"
        ) in result
        assert (
            "sizes[2] = (/* HIP device query: "
            "memory.addressRange.size(devicePtr) */ 0);"
        ) in result
        assert "basePtr = devicePtr;" in result
        assert "rangeSize = 3;" in result
        assert "var manualBase: ptr<void> = basePtr;" in result
        assert "var manualRangeSize: u64 = rangeSize;" in result
        assert (
            "// HIP pointer attribute: output: pointerAttrValue, "
            "attribute: hipPointerAttributeMemoryType, pointer: devicePtr"
        ) in result
        assert (
            "attrs[0] = (/* HIP device query: "
            "pointer.attribute(hipPointerAttributeMemoryType, devicePtr) */ 0);"
        ) in result
        assert (
            "// HIP memory pointer info: pointer: devicePtr, "
            "size output: pointerSize"
        ) in result
        assert (
            "sizes[3] = (/* HIP device query: " "memoryPointer.size(devicePtr) */ 0);"
        ) in result
        assert (
            "// HIP virtual memory get access: output: accessFlags, "
            "location: (&location), pointer: devicePtr"
        ) in result
        assert (
            "flags[0] = (/* HIP device query: "
            "virtualMemory.accessFlags(location, devicePtr) */ 0);"
        ) in result
        assert (
            "// HIP memory pool get attribute: pool: pool, "
            "attribute: hipMemPoolAttrReleaseThreshold, output: poolAttrValue"
        ) in result
        assert (
            "sizes[4] = (/* HIP device query: "
            "memoryPool.attribute(pool, hipMemPoolAttrReleaseThreshold) */ 0);"
        ) in result
        assert (
            "// HIP memory pool get access: output: poolAccessFlags, "
            "pool: pool, location: (&location)"
        ) in result
        assert (
            "flags[1] = (/* HIP device query: "
            "memoryPool.accessFlags(pool, location) */ 0);"
        ) in result
        assert "// HIP host memory flags: output: hostFlags, host: devicePtr" in result
        assert (
            "flags[2] = (/* HIP device query: " "hostMemory.flags(devicePtr) */ 0);"
        ) in result
        assert (
            "// HIP virtual memory allocation granularity: "
            "output: allocationGranularity, properties: (&prop), "
            "option: hipMemAllocationGranularityMinimum"
        ) in result
        assert (
            "sizes[5] = (/* HIP device query: "
            "virtualMemory.allocationGranularity("
            "prop, hipMemAllocationGranularityMinimum) */ 0);"
        ) in result
        assert "var manualFreeMem: u64 = freeMem;" in result
        assert "var manualTotalMem: u64 = totalMem;" in result
        assert "var manualPointerAttrValue: i32 = pointerAttrValue;" in result
        assert "var manualPointerSize: u64 = pointerSize;" in result
        assert "var manualAccessFlags: u64 = accessFlags;" in result
        assert "var manualPoolAttrValue: u64 = poolAttrValue;" in result
        assert "var manualPoolAccessFlags: u64 = poolAccessFlags;" in result
        assert "var manualHostFlags: u32 = hostFlags;" in result
        assert "var manualAllocationGranularity: u64 = allocationGranularity;" in result
        assert "var errElapsed: hipError_t = hipSuccess;" in result
        assert (
            "times[1] = (/* HIP device query: " "event.elapsedTime(start, stop) */ 0);"
        ) in result
        assert "var errPointerSize: hipError_t = hipSuccess;" in result
        assert (
            "sizes[6] = (/* HIP device query: " "memoryPointer.size(devicePtr) */ 0);"
        ) in result
        assert "var errPointerAttr: hipError_t = hipSuccess;" in result
        assert (
            "attrs[1] = (/* HIP device query: "
            "pointer.attribute(hipPointerAttributeDevicePointer, devicePtr) */ 0);"
        ) in result
        assert "times[0] = elapsedMs;" not in result
        assert "sizes[0] = freeMem;" not in result
        assert "sizes[1] = totalMem;" not in result
        assert "sizes[2] = rangeSize;" not in result
        assert "attrs[0] = pointerAttrValue;" not in result
        assert "sizes[3] = pointerSize;" not in result
        assert "flags[0] = accessFlags;" not in result
        assert "sizes[4] = poolAttrValue;" not in result
        assert "flags[1] = poolAccessFlags;" not in result
        assert "flags[2] = hostFlags;" not in result
        assert "sizes[5] = allocationGranularity;" not in result
        assert "times[1] = statusElapsedMs;" not in result
        assert "sizes[6] = statusPointerSize;" not in result
        assert "attrs[1] = statusPointerAttrValue;" not in result
        assert "var manualElapsedMs: f32 = (/* HIP device query:" not in result
        assert "var manualFreeMem: u64 = (/* HIP device query:" not in result
        assert "var manualPointerSize: u64 = (/* HIP device query:" not in result
        assert "var manualAccessFlags: u64 = (/* HIP device query:" not in result

    def test_hip_memory_pointer_array_outputs_clear_stale_metadata(self):
        code = """
        void host(
            void* devicePtr,
            void* hostPtr,
            hipMemPool_t pool,
            hipMemLocation* locations,
            hipMemAllocationProp* props,
            hipPointerAttribute_t* pointerAttrs,
            size_t* sizes,
            int* attrs,
            unsigned long long* accessFlags,
            int* out
        ) {
            size_t staleSize = 0;
            hipMemGetAddressRange((void**)&sizes, &staleSize, devicePtr);
            hipMemGetInfo(&sizes[0], &sizes[1]);
            out[0] = sizes[0];
            out[1] = sizes[1];

            hipMemGetAddressRange((void**)&pointerAttrs, &staleSize, devicePtr);
            hipPointerGetAttributes(&pointerAttrs[0], devicePtr);
            out[2] = pointerAttrs[0].memoryType;

            hipMemGetAddressRange((void**)&attrs, &staleSize, devicePtr);
            hipPointerGetAttribute(
                &attrs[0],
                hipPointerAttributeMemoryType,
                devicePtr
            );
            out[3] = attrs[0];

            hipMemGetAddressRange((void**)&sizes, &staleSize, devicePtr);
            hipMemPtrGetInfo(devicePtr, &sizes[2]);
            out[4] = sizes[2];

            hipMemGetAddressRange((void**)&accessFlags, &staleSize, devicePtr);
            hipMemGetAccess(&accessFlags[0], &locations[0], devicePtr);
            out[5] = accessFlags[0];

            hipMemGetAddressRange((void**)&sizes, &staleSize, devicePtr);
            hipMemPoolGetAttribute(
                pool,
                hipMemPoolAttrReleaseThreshold,
                &sizes[3]
            );
            out[6] = sizes[3];

            hipMemGetAddressRange((void**)&accessFlags, &staleSize, devicePtr);
            hipMemPoolGetAccess(&accessFlags[1], pool, &locations[1]);
            out[7] = accessFlags[1];

            hipMemGetAddressRange((void**)&attrs, &staleSize, devicePtr);
            hipHostGetFlags(&attrs[1], hostPtr);
            out[8] = attrs[1];

            hipMemGetAddressRange((void**)&attrs, &staleSize, devicePtr);
            hipMemRangeGetAttribute(
                &attrs[2],
                sizeof(int),
                hipMemRangeAttributePreferredLocation,
                devicePtr,
                256
            );
            out[9] = attrs[2];

            hipMemGetAddressRange((void**)&sizes, &staleSize, devicePtr);
            hipMemGetAllocationGranularity(
                &sizes[4],
                &props[0],
                hipMemAllocationGranularityMinimum
            );
            out[10] = sizes[4];
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "// HIP memory info: free output: sizes[0], total output: sizes[1]"
            in result
        )
        assert "out[0] = sizes[0];" in result
        assert "out[1] = sizes[1];" in result
        assert (
            "// HIP pointer attributes: output: pointerAttrs[0], " "pointer: devicePtr"
        ) in result
        assert "out[2] = pointerAttrs[0].memoryType;" in result
        assert (
            "// HIP pointer attribute: output: attrs[0], "
            "attribute: hipPointerAttributeMemoryType, pointer: devicePtr"
        ) in result
        assert "out[3] = attrs[0];" in result
        assert (
            "// HIP memory pointer info: pointer: devicePtr, " "size output: sizes[2]"
        ) in result
        assert "out[4] = sizes[2];" in result
        assert (
            "// HIP virtual memory get access: output: accessFlags[0], "
            "location: (&locations[0]), pointer: devicePtr"
        ) in result
        assert "out[5] = accessFlags[0];" in result
        assert (
            "// HIP memory pool get attribute: pool: pool, "
            "attribute: hipMemPoolAttrReleaseThreshold, output: sizes[3]"
        ) in result
        assert "out[6] = sizes[3];" in result
        assert (
            "// HIP memory pool get access: output: accessFlags[1], "
            "pool: pool, location: (&locations[1])"
        ) in result
        assert "out[7] = accessFlags[1];" in result
        assert "// HIP host memory flags: output: attrs[1], host: hostPtr" in result
        assert "out[8] = attrs[1];" in result
        assert (
            "// HIP memory range get attribute: output: attrs[2], "
            "output bytes: 4, "
            "attribute: hipMemRangeAttributePreferredLocation, "
            "pointer: devicePtr, range bytes: 256"
        ) in result
        assert "out[9] = attrs[2];" in result
        assert (
            "// HIP virtual memory allocation granularity: output: sizes[4], "
            "properties: (&props[0]), option: hipMemAllocationGranularityMinimum"
        ) in result
        assert "out[10] = sizes[4];" in result
        assert "memory.addressRange.base(devicePtr)" not in result
        assert "memory.addressRange.size(devicePtr)" not in result

    def test_hip_memory_pool_member_outputs_clear_stale_metadata(self):
        code = """
        struct PoolOutputs {
            hipMemPool_t pool;
            size_t attr;
            unsigned long long access;
            void* handle;
            hipMemPoolPtrExportData exportData;
            void* importedPtr;
        };

        void queryMemoryPoolMemberOutputs(
            hipDeviceptr_t devicePtr,
            hipMemPool_t pool,
            hipMemPoolProps* poolProps,
            hipMemLocation* location,
            int device,
            void* pointer,
            PoolOutputs* holder,
            void** ptrs,
            size_t* sizes,
            unsigned long long* flags
        ) {
            size_t staleSize = 0;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipMemPoolCreate(&holder->pool, poolProps);
            ptrs[0] = holder->pool;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipDeviceGetDefaultMemPool(&holder->pool, device);
            ptrs[1] = holder->pool;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipDeviceGetMemPool(&holder->pool, device);
            ptrs[2] = holder->pool;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipMemPoolGetAttribute(
                pool,
                hipMemPoolAttrReleaseThreshold,
                &holder->attr
            );
            sizes[0] = holder->attr;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipMemPoolGetAccess(&holder->access, pool, location);
            flags[0] = holder->access;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipMemPoolExportToShareableHandle(
                &holder->handle,
                pool,
                hipMemHandleTypePosixFileDescriptor,
                0
            );
            ptrs[3] = holder->handle;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipMemPoolExportPointer(&holder->exportData, pointer);
            ptrs[4] = holder->exportData.reserved[0];

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipMemPoolImportPointer(&holder->importedPtr, pool, &holder->exportData);
            ptrs[5] = holder->importedPtr;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        expected_comment_snippets = [
            "// HIP memory pool create: output: holder->pool, properties: poolProps",
            "// HIP get default memory pool: output: holder->pool, device: device",
            "// HIP get device memory pool: output: holder->pool, device: device",
            (
                "// HIP memory pool get attribute: pool: pool, "
                "attribute: hipMemPoolAttrReleaseThreshold, output: holder->attr"
            ),
            (
                "// HIP memory pool get access: output: holder->access, "
                "pool: pool, location: location"
            ),
            (
                "// HIP memory pool export to shareable handle: "
                "output: holder->handle, pool: pool, "
                "handle type: hipMemHandleTypePosixFileDescriptor, flags: 0"
            ),
            (
                "// HIP memory pool export pointer: output: holder->exportData, "
                "pointer: pointer"
            ),
            (
                "// HIP memory pool import pointer: output: holder->importedPtr, "
                "pool: pool, export data: (&holder->exportData)"
            ),
        ]
        for snippet in expected_comment_snippets:
            assert snippet in result
        for index, expression in [
            (0, "holder->pool"),
            (1, "holder->pool"),
            (2, "holder->pool"),
            (3, "holder->handle"),
            (4, "holder->exportData.reserved[0]"),
            (5, "holder->importedPtr"),
        ]:
            assert f"ptrs[{index}] = {expression};" in result
            assert f"ptrs[{index}] = (/* HIP device query:" not in result
        assert "sizes[0] = holder->attr;" in result
        assert "sizes[0] = (/* HIP device query:" not in result
        assert "flags[0] = holder->access;" in result
        assert "flags[0] = (/* HIP device query:" not in result
        assert "memory.addressRange.base(devicePtr)" not in result
        assert "memory.addressRange.size(devicePtr)" not in result

    def test_hip_symbol_range_function_output_reads_emit_metadata_expressions(self):
        code = """
        void host(
            void* symbol,
            void* devicePtr,
            hipFunction_t function,
            hipArray_t array,
            size_t* sizes,
            int* values,
            unsigned int* flagsOut
        ) {
            size_t symbolSize = 0;
            size_t statusSymbolSize = 0;
            int rangeValue = 0;
            int statusRangeValue = 0;
            int functionAttribute = 0;
            int statusFunctionAttribute = 0;
            unsigned int arrayFlags = 0;
            HIP_ARRAY_DESCRIPTOR descriptor;
            hipExtent extent;
            hipGetSymbolSize(&symbolSize, symbol);
            sizes[0] = symbolSize;
            symbolSize = 1;
            size_t manualSymbolSize = symbolSize;
            hipMemRangeGetAttribute(
                &rangeValue,
                sizeof(int),
                hipMemRangeAttributePreferredLocation,
                devicePtr,
                256
            );
            values[0] = rangeValue;
            rangeValue = 2;
            int manualRangeValue = rangeValue;
            hipFuncGetAttribute(
                &functionAttribute,
                hipFuncAttributeMaxThreadsPerBlock,
                function
            );
            values[1] = functionAttribute;
            functionAttribute = 3;
            int manualFunctionAttribute = functionAttribute;
            hipArrayGetInfo(&descriptor, &extent, &arrayFlags, array);
            flagsOut[0] = arrayFlags;
            arrayFlags = 4;
            unsigned int manualArrayFlags = arrayFlags;
            hipError_t errSymbol = hipGetSymbolSize(&statusSymbolSize, symbol);
            sizes[1] = statusSymbolSize;
            hipError_t errRange =
                hipMemRangeGetAttribute(
                    &statusRangeValue,
                    sizeof(int),
                    hipMemRangeAttributeLastPrefetchLocation,
                    devicePtr,
                    512
                );
            values[2] = statusRangeValue;
            hipError_t errFunction =
                hipFuncGetAttribute(
                    &statusFunctionAttribute,
                    hipFuncAttributeSharedSizeBytes,
                    function
                );
            values[3] = statusFunctionAttribute;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "// HIP get symbol size: output: symbolSize, symbol: symbol" in result
        assert "sizes[0] = (/* HIP device query: symbol.size(symbol) */ 0);" in result
        assert "symbolSize = 1;" in result
        assert "var manualSymbolSize: u64 = symbolSize;" in result
        assert (
            "// HIP memory range get attribute: output: rangeValue, "
            "output bytes: 4, "
            "attribute: hipMemRangeAttributePreferredLocation, "
            "pointer: devicePtr, range bytes: 256"
        ) in result
        assert (
            "values[0] = (/* HIP device query: "
            "memory.rangeAttribute("
            "hipMemRangeAttributePreferredLocation, devicePtr, 256) */ 0);"
        ) in result
        assert "rangeValue = 2;" in result
        assert "var manualRangeValue: i32 = rangeValue;" in result
        assert (
            "// HIP function get attribute: output: functionAttribute, "
            "attribute: hipFuncAttributeMaxThreadsPerBlock, function: function"
        ) in result
        assert (
            "values[1] = (/* HIP device query: "
            "function.attribute(hipFuncAttributeMaxThreadsPerBlock, function) */ 0);"
        ) in result
        assert "functionAttribute = 3;" in result
        assert "var manualFunctionAttribute: i32 = functionAttribute;" in result
        assert (
            "// HIP array get info: desc output: descriptor, "
            "extent output: extent, flags output: arrayFlags, array: array"
        ) in result
        assert (
            "flagsOut[0] = (/* HIP device query: array.info.flags(array) */ 0);"
            in result
        )
        assert "arrayFlags = 4;" in result
        assert "var manualArrayFlags: u32 = arrayFlags;" in result
        assert "var errSymbol: hipError_t = hipSuccess;" in result
        assert "sizes[1] = (/* HIP device query: symbol.size(symbol) */ 0);" in result
        assert "var errRange: hipError_t = hipSuccess;" in result
        assert (
            "values[2] = (/* HIP device query: "
            "memory.rangeAttribute("
            "hipMemRangeAttributeLastPrefetchLocation, devicePtr, 512) */ 0);"
        ) in result
        assert "var errFunction: hipError_t = hipSuccess;" in result
        assert (
            "values[3] = (/* HIP device query: "
            "function.attribute(hipFuncAttributeSharedSizeBytes, function) */ 0);"
        ) in result
        assert "sizes[0] = symbolSize;" not in result
        assert "values[0] = rangeValue;" not in result
        assert "values[1] = functionAttribute;" not in result
        assert "flagsOut[0] = arrayFlags;" not in result
        assert "sizes[1] = statusSymbolSize;" not in result
        assert "values[2] = statusRangeValue;" not in result
        assert "values[3] = statusFunctionAttribute;" not in result
        assert "var manualSymbolSize: u64 = (/* HIP device query:" not in result
        assert "var manualRangeValue: i32 = (/* HIP device query:" not in result
        assert "var manualFunctionAttribute: i32 = (/* HIP device query:" not in result
        assert "var manualArrayFlags: u32 = (/* HIP device query:" not in result

    def test_hip_function_attribute_member_reads_emit_metadata_expressions(self):
        code = """
        void host(hipFunction_t function, int* out) {
            hipFuncAttributes attrs;
            hipFuncAttributes statusAttrs;
            hipFuncGetAttributes(&attrs, function);
            out[0] = attrs.maxThreadsPerBlock;
            out[1] = attrs.sharedSizeBytes;
            int regs = attrs.numRegs;
            out[2] = attrs.binaryVersion;
            out[3] = attrs.cacheModeCA;
            out[4] = attrs.constSizeBytes;
            out[5] = attrs.maxDynamicSharedSizeBytes;
            out[6] = attrs.preferredShmemCarveout;
            out[7] = attrs.ptxVersion;
            attrs.maxThreadsPerBlock = 128;
            int manualMax = attrs.maxThreadsPerBlock;
            hipError_t err = hipFuncGetAttributes(&statusAttrs, function);
            out[8] = statusAttrs.localSizeBytes;
            statusAttrs.sharedSizeBytes++;
            int manualShared = statusAttrs.sharedSizeBytes;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "// HIP function get attributes: output: attrs, function: function"
            in result
        )
        assert (
            "out[0] = (/* HIP device query: "
            "function.attributes.maxThreadsPerBlock(function) */ 0);"
        ) in result
        assert (
            "out[1] = (/* HIP device query: "
            "function.attributes.sharedSizeBytes(function) */ 0);"
        ) in result
        assert (
            "var regs: i32 = (/* HIP device query: "
            "function.attributes.numRegs(function) */ 0);"
        ) in result
        for index, member in [
            (2, "binaryVersion"),
            (3, "cacheModeCA"),
            (4, "constSizeBytes"),
            (5, "maxDynamicSharedSizeBytes"),
            (6, "preferredShmemCarveout"),
            (7, "ptxVersion"),
        ]:
            assert (
                f"out[{index}] = (/* HIP device query: "
                f"function.attributes.{member}(function) */ 0);"
            ) in result
        assert "attrs.maxThreadsPerBlock = 128;" in result
        assert "var manualMax: i32 = attrs.maxThreadsPerBlock;" in result
        assert "var err: hipError_t = hipSuccess;" in result
        assert (
            "out[8] = (/* HIP device query: "
            "function.attributes.localSizeBytes(function) */ 0);"
        ) in result
        assert "(statusAttrs.sharedSizeBytes++);" in result
        assert "var manualShared: i32 = statusAttrs.sharedSizeBytes;" in result
        assert "out[0] = attrs.maxThreadsPerBlock;" not in result
        assert "out[1] = attrs.sharedSizeBytes;" not in result
        assert "var regs: i32 = attrs.numRegs;" not in result
        for index, member in [
            (2, "binaryVersion"),
            (3, "cacheModeCA"),
            (4, "constSizeBytes"),
            (5, "maxDynamicSharedSizeBytes"),
            (6, "preferredShmemCarveout"),
            (7, "ptxVersion"),
        ]:
            assert f"out[{index}] = attrs.{member};" not in result
        assert "out[8] = statusAttrs.localSizeBytes;" not in result
        assert "var manualMax: i32 = (/* HIP device query:" not in result
        assert "var manualShared: i32 = (/* HIP device query:" not in result

    def test_user_defined_hip_runtime_call_does_not_emit_runtime_comment(self):
        code = """
        void hipMemcpy(float* dst, float* src, int bytes, int kind) {
            return;
        }

        void host(float* d, float* h, int n) {
            hipMemcpy(d, h, n, 7);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert (
            "void hipMemcpy(ptr<f32> dst, ptr<f32> src, i32 bytes, i32 kind)" in result
        )
        assert "hipMemcpy(d, h, n, 7);" in result
        assert "// HIP memory copy: h -> d, bytes: n, kind: 7" not in result

    def test_hip_runtime_event_api_conversion(self):
        code = """
        void bench() {
            hipStream_t stream;
            hipEvent_t start;
            hipEvent_t stop;
            float ms;
            int device = 0;
            int count = 0;
            int gridSize = 0;
            int blockSize = 0;
            int activeBlocks = 0;
            int attr = 0;
            int major = 0;
            int minor = 0;
            int leastPriority = 0;
            int greatestPriority = 0;
            int priority = 0;
            unsigned int flags = 0;
            size_t total = 0;
            size_t limitValue = 0;
            size_t numDeps = 0;
            unsigned long long captureId = 0;
            int validDevices[2];
            char name[64];
            char pciBusId[32];
            hipUUID uuid;
            hipDriverProcAddressQueryResult queryStatus;
            hipStreamCaptureStatus captureStatus;
            hipGraph_t graph;
            hipGraphNode_t* deps;
            hipDeviceProp_t props;
            hipFuncCache_t cacheConfig;
            hipSharedMemConfig sharedConfig;
            void* kernel;
            void* callback;
            void* hostFn;
            void* userData;
            void* proc;
            unsigned long long procFlags = 0ull;
            hipGetDevice(&device);
            hipGetDeviceCount(&count);
            hipSetDevice(device);
            hipSetValidDevices(validDevices, 2);
            hipGetDeviceProperties(&props, device);
            hipDeviceGetAttribute(
                &attr, hipDeviceAttributeMaxThreadsPerBlock, device
            );
            hipDeviceGetName(name, 64, device);
            hipDeviceGetUuid(&uuid, device);
            hipDeviceTotalMem(&total, device);
            hipDeviceComputeCapability(&major, &minor, device);
            hipChooseDevice(&device, &props);
            hipDeviceGetPCIBusId(pciBusId, 32, device);
            hipDeviceGetByPCIBusId(&device, pciBusId);
            hipDeviceGetCacheConfig(&cacheConfig);
            hipDeviceSetCacheConfig(hipFuncCachePreferShared);
            hipDeviceGetSharedMemConfig(&sharedConfig);
            hipDeviceSetSharedMemConfig(hipSharedMemBankSizeFourByte);
            hipDeviceGetLimit(&limitValue, hipLimitMallocHeapSize);
            hipDeviceSetLimit(hipLimitMallocHeapSize, limitValue);
            hipDeviceReset();
            hipGetDeviceFlags(&flags);
            hipSetDeviceFlags(hipDeviceScheduleAuto);
            hipGetProcAddress(
                "hipMalloc", &proc, runtimeVersion, procFlags, &queryStatus
            );
            hipOccupancyMaxPotentialBlockSize(
                &gridSize, &blockSize, kernel, 0, 0
            );
            hipOccupancyMaxPotentialBlockSizeVariableSMem(
                &gridSize, &blockSize, kernel, 0, 256
            );
            hipOccupancyMaxPotentialBlockSizeVariableSMemWithFlags(
                &gridSize, &blockSize, kernel, 0, 256, 1
            );
            hipOccupancyMaxActiveBlocksPerMultiprocessor(
                &activeBlocks, kernel, blockSize, 0
            );
            hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
                &activeBlocks, kernel, blockSize, 0, 1
            );
            hipStreamCreate(&stream);
            hipStreamCreateWithFlags(&stream, hipStreamNonBlocking);
            hipDeviceGetStreamPriorityRange(&leastPriority, &greatestPriority);
            hipStreamGetFlags(stream, &flags);
            hipStreamGetPriority(stream, &priority);
            hipStreamAddCallback(stream, callback, userData, 0);
            hipLaunchHostFunc(stream, hostFn, userData);
            hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal);
            hipStreamIsCapturing(stream, &captureStatus);
            hipStreamGetCaptureInfo(stream, &captureStatus, &captureId);
            hipStreamGetCaptureInfo_v2(
                stream, &captureStatus, &captureId, &graph, &deps, &numDeps
            );
            hipStreamUpdateCaptureDependencies(stream, deps, numDeps, 0);
            hipStreamEndCapture(stream, &graph);
            hipEventCreate(&start);
            hipEventCreateWithFlags(&stop, hipEventDisableTiming);
            hipEventRecord(start, stream);
            hipStreamWaitEvent(stream, start, 0);
            hipEventSynchronize(stop);
            hipEventElapsedTime(&ms, start, stop);
            hipEventQuery(stop);
            hipEventDestroy(start);
            hipStreamDestroy(stream);
            hipError_t err = hipEventRecord(stop, stream);
            err = hipGetDeviceCount(&count);
            err = hipLaunchHostFunc(stream, hostFn, userData);
            err = hipDeviceGetAttribute(
                &attr, hipDeviceAttributeMaxThreadsPerBlock, device
            );
            err = hipSetValidDevices(validDevices, 2);
            err = hipDeviceGetUuid(&uuid, device);
            err = hipDeviceGetPCIBusId(pciBusId, 32, device);
            err = hipDeviceSetLimit(hipLimitMallocHeapSize, limitValue);
            err = hipDeviceReset();
            err = hipGetProcAddress(
                "hipMalloc", &proc, runtimeVersion, procFlags, &queryStatus
            );
            err = hipOccupancyMaxPotentialBlockSize(
                &gridSize, &blockSize, kernel, 0, 0
            );
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "// HIP stream create: stream" in result
        assert "// HIP stream create: stream, flags: hipStreamNonBlocking" in result
        assert (
            "// HIP get stream priority range: least output: leastPriority, "
            "greatest output: greatestPriority"
        ) in result
        assert "// HIP get stream flags: stream: stream, output: flags" in result
        assert "// HIP get stream priority: stream: stream, output: priority" in result
        assert (
            "// HIP stream add callback: stream: stream, callback: callback, "
            "user data: userData, flags: 0"
        ) in result
        assert (
            result.count(
                "// HIP launch host function: stream: stream, function: hostFn, "
                "user data: userData"
            )
            == 2
        )
        assert (
            "// HIP stream begin capture: stream: stream, mode: "
            "hipStreamCaptureModeGlobal"
        ) in result
        assert (
            "// HIP stream is capturing: stream: stream, output: captureStatus"
            in result
        )
        assert (
            "// HIP stream capture info: stream: stream, "
            "status output: captureStatus, id output: captureId"
        ) in result
        assert (
            "// HIP stream capture info: stream: stream, "
            "status output: captureStatus, id output: captureId, "
            "graph output: graph, dependencies output: deps, "
            "dependency count output: numDeps"
        ) in result
        assert (
            "// HIP stream update capture dependencies: stream: stream, "
            "dependencies: deps, count: numDeps, flags: 0"
        ) in result
        assert (
            "// HIP stream end capture: stream: stream, graph output: graph" in result
        )
        assert "// HIP event create: start" in result
        assert "// HIP event create: stop, flags: hipEventDisableTiming" in result
        assert "// HIP event record: start, stream: stream" in result
        assert "// HIP stream wait event: stream waits for start, flags: 0" in result
        assert "// HIP event synchronize: stop" in result
        assert "// HIP event elapsed time: start -> stop, output: ms" in result
        assert "// HIP event query: stop" in result
        assert "// HIP event destroy: start" in result
        assert "// HIP stream destroy: stream" in result
        assert "// HIP event record: stop, stream: stream" in result
        assert "// HIP get current device: output: device" in result
        assert result.count("// HIP get device count: output: count") == 2
        assert "// HIP set device: device" in result
        assert (
            result.count("// HIP set valid devices: devices: validDevices, count: 2")
            == 2
        )
        assert "// HIP get device properties: props, device: device" in result
        assert (
            result.count(
                "// HIP get device attribute: output: attr, "
                "attribute: hipDeviceAttributeMaxThreadsPerBlock, device: device"
            )
            == 2
        )
        assert (
            "// HIP get device name: output: name, length: 64, device: device" in result
        )
        assert result.count("// HIP get device UUID: output: uuid, device: device") == 2
        assert "// HIP get device total memory: output: total, device: device" in result
        assert (
            "// HIP get device compute capability: major output: major, "
            "minor output: minor, device: device"
        ) in result
        assert "// HIP choose device: output: device, properties: (&props)" in result
        assert (
            result.count(
                "// HIP get device PCI bus id: output: pciBusId, "
                "length: 32, device: device"
            )
            == 2
        )
        assert (
            "// HIP get device by PCI bus id: output: device, bus id: pciBusId"
            in result
        )
        assert "// HIP get device cache config: output: cacheConfig" in result
        assert "// HIP set device cache config: hipFuncCachePreferShared" in result
        assert "// HIP get device shared memory config: output: sharedConfig" in result
        assert (
            "// HIP set device shared memory config: hipSharedMemBankSizeFourByte"
            in result
        )
        assert (
            "// HIP get device limit: output: limitValue, limit: hipLimitMallocHeapSize"
            in result
        )
        assert (
            result.count(
                "// HIP set device limit: limit: hipLimitMallocHeapSize, "
                "value: limitValue"
            )
            == 2
        )
        assert result.count("// HIP device reset") == 2
        assert "// HIP get device flags: output: flags" in result
        assert "// HIP set device flags: hipDeviceScheduleAuto" in result
        assert (
            result.count(
                '// HIP get proc address: symbol: "hipMalloc", output: proc, '
                "version: runtimeVersion, flags: procFlags, "
                "status output: queryStatus"
            )
            == 2
        )
        assert (
            result.count(
                "// HIP occupancy max potential block size: grid output: gridSize, "
                "block output: blockSize, kernel: kernel, "
                "dynamic shared memory: 0, block size limit: 0"
            )
            == 2
        )
        assert (
            "// HIP occupancy max potential block size: grid output: gridSize, "
            "block output: blockSize, kernel: kernel, dynamic shared memory: 0, "
            "block size limit: 256"
        ) in result
        assert (
            "// HIP occupancy max potential block size: grid output: gridSize, "
            "block output: blockSize, kernel: kernel, dynamic shared memory: 0, "
            "block size limit: 256, flags: 1"
        ) in result
        assert (
            "// HIP occupancy active blocks per multiprocessor: "
            "output: activeBlocks, kernel: kernel, block size: blockSize, "
            "dynamic shared memory: 0"
        ) in result
        assert (
            "// HIP occupancy active blocks per multiprocessor: "
            "output: activeBlocks, kernel: kernel, block size: blockSize, "
            "dynamic shared memory: 0, flags: 1"
        ) in result
        assert "var err: hipError_t = hipSuccess;" in result
        assert "err = hipSuccess;" in result
        assert "var err: hipError_t = hipEventRecord(stop, stream);" not in result
        assert "hipStreamCreateWithFlags(" not in result
        assert "hipDeviceGetStreamPriorityRange(" not in result
        assert "hipStreamGetFlags(" not in result
        assert "hipStreamGetPriority(" not in result
        assert "hipStreamAddCallback(" not in result
        assert "hipLaunchHostFunc(" not in result
        assert "hipStreamBeginCapture(" not in result
        assert "hipStreamEndCapture(" not in result
        assert "hipStreamIsCapturing(" not in result
        assert "hipStreamGetCaptureInfo(" not in result
        assert "hipStreamGetCaptureInfo_v2(" not in result
        assert "hipStreamUpdateCaptureDependencies(" not in result
        assert "hipGetDevice(" not in result
        assert "hipGetDeviceCount(" not in result
        assert "hipSetDevice(" not in result
        assert "hipSetValidDevices(" not in result
        assert "hipGetDeviceProperties(" not in result
        assert "hipDeviceGetAttribute(" not in result
        assert "hipDeviceGetName(" not in result
        assert "hipDeviceGetUuid(" not in result
        assert "hipDeviceTotalMem(" not in result
        assert "hipDeviceComputeCapability(" not in result
        assert "hipChooseDevice(" not in result
        assert "hipDeviceGetPCIBusId(" not in result
        assert "hipDeviceGetByPCIBusId(" not in result
        assert "hipDeviceGetCacheConfig(" not in result
        assert "hipDeviceSetCacheConfig(" not in result
        assert "hipDeviceGetSharedMemConfig(" not in result
        assert "hipDeviceSetSharedMemConfig(" not in result
        assert "hipDeviceGetLimit(" not in result
        assert "hipDeviceSetLimit(" not in result
        assert "hipDeviceReset(" not in result
        assert "hipGetDeviceFlags(" not in result
        assert "hipSetDeviceFlags(" not in result
        assert "hipGetProcAddress(" not in result
        assert "hipOccupancyMaxPotentialBlockSize(" not in result
        assert "hipOccupancyMaxPotentialBlockSizeVariableSMem(" not in result
        assert "hipOccupancyMaxPotentialBlockSizeVariableSMemWithFlags(" not in result
        assert "hipOccupancyMaxActiveBlocksPerMultiprocessor(" not in result
        assert "hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(" not in result

    def test_hip_runtime_stream_create_with_flags_status_conversion(self):
        code = """
        void bench() {
            hipStream_t stream;
            hipError_t err = hipStreamCreateWithFlags(&stream, hipStreamNonBlocking);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "// HIP stream create: stream, flags: hipStreamNonBlocking" in result
        assert "var err: hipError_t = hipSuccess;" in result
        assert "hipStreamCreateWithFlags(" not in result

    def test_hip_stream_memory_operations_emit_metadata_and_status(self):
        code = """
        void stream_memory_ops(
            hipStream_t stream,
            unsigned int* ptr32,
            unsigned long long* ptr64,
            hipStreamBatchMemOpParams* params,
            bool retry
        ) {
            hipStreamWaitValue32(stream, ptr32, 7u, hipStreamWaitValueEq);
            hipStreamWriteValue32(stream, ptr32, 9u, 0);
            hipStreamWaitValue64(stream, ptr64, 11ull, hipStreamWaitValueGte);
            hipStreamWriteValue64(stream, ptr64, 13ull, 0);
            hipStreamBatchMemOp(stream, 2, params, 0);
            hipError_t err = hipStreamWaitValue32(stream, ptr32, 1u, 0);
            bool wrote = hipStreamWriteValue64(stream, ptr64, 2ull, 0) == hipSuccess;
            hipError_t selected = retry ? hipStreamBatchMemOp(stream, 2, params, 0) : hipStreamWriteValue32(stream, ptr32, 3u, 0);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert (
            "// HIP stream wait value32: stream: stream, address: ptr32, "
            "value: 7u, flags: hipStreamWaitValueEq"
        ) in result
        assert (
            "// HIP stream write value32: stream: stream, address: ptr32, "
            "value: 9u, flags: 0"
        ) in result
        assert (
            "// HIP stream wait value64: stream: stream, address: ptr64, "
            "value: 11ul, flags: hipStreamWaitValueGte"
        ) in result
        assert (
            "// HIP stream write value64: stream: stream, address: ptr64, "
            "value: 13ul, flags: 0"
        ) in result
        assert (
            "// HIP stream batch memory op: stream: stream, count: 2, "
            "params: params, flags: 0"
        ) in result
        assert (
            "// HIP stream wait value32: stream: stream, address: ptr32, "
            "value: 1u, flags: 0"
        ) in result
        assert "var err: hipError_t = hipSuccess;" in result
        assert (
            "var wrote: bool = "
            "((/* HIP stream write value64: stream: stream, address: ptr64, "
            "value: 2ul, flags: 0 */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var selected: hipError_t = "
            "(retry ? (/* HIP stream batch memory op: stream: stream, count: 2, "
            "params: params, flags: 0 */ hipSuccess) : "
            "(/* HIP stream write value32: stream: stream, address: ptr32, "
            "value: 3u, flags: 0 */ hipSuccess));"
        ) in result
        assert "hipStreamWaitValue32(" not in result
        assert "hipStreamWaitValue64(" not in result
        assert "hipStreamWriteValue32(" not in result
        assert "hipStreamWriteValue64(" not in result
        assert "hipStreamBatchMemOp(" not in result

    def test_hip_runtime_module_api_conversion(self):
        code = """
        void load_module(hipStream_t stream) {
            hipModule_t module;
            hipFunction_t function;
            hipFunction_t symbolFunction;
            hipFunction_t libraryFunction;
            hipFuncAttributes attrs;
            hipLibrary_t library;
            hipLibrary_t libraryFromKernel;
            hipKernel_t libraryKernel;
            hipKernel_t* libraryKernels;
            int attrValue;
            int device;
            unsigned int moduleFunctionCount;
            unsigned int libraryKernelCount;
            void* globalPtr;
            size_t globalBytes;
            size_t paramOffset;
            size_t paramSize;
            void** params;
            void** extra;
            void* launchParams;
            void* image;
            void* fatBinary;
            void* driverEntry;
            void* addressHandle;
            void* linkedImage;
            hipDeviceptr_t devicePtr;
            hipJitOption options;
            hipLibraryOption libraryOptions;
            void* optionValues;
            void* libraryOptionValues;
            hipEvent_t startEvent;
            hipEvent_t stopEvent;
            hipDriverEntryPointQueryResult driverStatus;
            textureReference* texRef;
            const char* kernelName;
            hipLinkState_t runtimeLinkState;
            hipJitInputType runtimeInputType;
            hiprtcProgram program;
            hiprtcLinkState linkState;
            hiprtcJIT_option jitOptions;
            hiprtcJITInputType inputType;
            const char* rtcSource;
            const char** rtcHeaders;
            const char** rtcIncludeNames;
            const char** rtcOptions;
            const char* loweredName;
            char* rtcLog;
            char* rtcCode;
            char* rtcBitcode;
            void* linkedBinary;
            size_t logSize;
            size_t codeSize;
            size_t bitcodeSize;
            int rtcMajor;
            int rtcMinor;
            hipModuleLoad(&module, "kernel.hsaco");
            hipModuleLoadData(&module, image);
            hipModuleLoadDataEx(&module, image, 1, &options, &optionValues);
            hipModuleLoadFatBinary(&module, fatBinary);
            hipModuleGetFunction(&function, module, "kernel");
            hipModuleGetFunctionCount(&moduleFunctionCount, module);
            hipGetFuncBySymbol(&symbolFunction, function);
            hipFuncGetAttribute(
                &attrValue, HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, function
            );
            hipFuncGetAttributes(&attrs, function);
            hipFuncSetAttribute(
                function, HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 1024
            );
            hipFuncSetCacheConfig(function, hipFuncCachePreferL1);
            hipFuncSetSharedMemConfig(function, hipSharedMemBankSizeEightByte);
            hipModuleGetGlobal(&globalPtr, &globalBytes, module, "symbol");
            hipModuleGetTexRef(&texRef, module, "tex");
            hipGetDriverEntryPoint("hipMalloc", &driverEntry, 0, &driverStatus);
            hipLibraryLoadFromFile(
                &library, "kernel.hipfb", &options, &optionValues, 1,
                &libraryOptions, &libraryOptionValues, 1
            );
            hipLibraryLoadData(
                &library, image, &options, &optionValues, 1, &libraryOptions,
                &libraryOptionValues, 1
            );
            hipLibraryGetKernel(&libraryKernel, library, "kernel");
            hipLibraryGetKernelCount(&libraryKernelCount, library);
            hipLibraryEnumerateKernels(libraryKernels, libraryKernelCount, library);
            hipKernelGetLibrary(&libraryFromKernel, libraryKernel);
            hipKernelGetName(&kernelName, libraryKernel);
            hipKernelGetParamInfo(libraryKernel, 0, &paramOffset, &paramSize);
            hipKernelGetFunction(&libraryFunction, libraryKernel);
            hipKernelGetAttribute(
                &attrValue, HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, libraryKernel,
                device
            );
            hipKernelSetAttribute(
                HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 2048,
                libraryKernel, device
            );
            hipLinkCreate(1, &options, &optionValues, &runtimeLinkState);
            hipLinkAddFile(
                runtimeLinkState, runtimeInputType, "kernel.bc", 0, &options,
                &optionValues
            );
            hipLinkAddData(
                runtimeLinkState, runtimeInputType, rtcCode, codeSize, "kernel", 0,
                &options, &optionValues
            );
            hipLinkComplete(runtimeLinkState, &linkedImage, &globalBytes);
            hipLinkDestroy(runtimeLinkState);
            hipMemGetHandleForAddressRange(
                addressHandle, devicePtr, globalBytes, hipMemRangeHandleTypeDmaBuf, 0
            );
            hipLibraryUnload(library);
            hipModuleLaunchKernel(
                function, 8, 1, 1, 64, 1, 1, 0, stream, params, extra
            );
            hipExtModuleLaunchKernel(
                function, 512, 1, 1, 64, 1, 1, 0, stream, params, extra,
                startEvent, stopEvent
            );
            hipHccModuleLaunchKernel(
                function, 512, 1, 1, 64, 1, 1, 0, stream, params, extra,
                startEvent, stopEvent
            );
            hipLaunchCooperativeKernel(function, 8, 64, params, 0, stream);
            hipLaunchCooperativeKernelMultiDevice(launchParams, 1, 0);
            hipModuleLaunchCooperativeKernel(
                function, 8, 1, 1, 64, 1, 1, 0, stream, params
            );
            hipModuleLaunchCooperativeKernelMultiDevice(launchParams, 1, 0);
            hipModuleUnload(module);
            hiprtcVersion(&rtcMajor, &rtcMinor);
            hiprtcCreateProgram(
                &program, rtcSource, "kernel.hip", 0, rtcHeaders, rtcIncludeNames
            );
            hiprtcCompileProgram(program, 1, rtcOptions);
            hiprtcGetProgramLogSize(program, &logSize);
            hiprtcGetProgramLog(program, rtcLog);
            hiprtcGetCodeSize(program, &codeSize);
            hiprtcGetCode(program, rtcCode);
            hiprtcGetBitcodeSize(program, &bitcodeSize);
            hiprtcGetBitcode(program, rtcBitcode);
            hiprtcAddNameExpression(program, "kernel");
            hiprtcGetLoweredName(program, "kernel", &loweredName);
            hiprtcLinkCreate(1, &jitOptions, &optionValues, &linkState);
            hiprtcLinkAddFile(
                linkState, inputType, "kernel.bc", 0, &jitOptions, &optionValues
            );
            hiprtcLinkAddData(
                linkState, inputType, rtcCode, codeSize, "kernel", 0, &jitOptions,
                &optionValues
            );
            hiprtcLinkComplete(linkState, &linkedBinary, &globalBytes);
            hiprtcLinkDestroy(linkState);
            hiprtcDestroyProgram(&program);
            hipError_t err = hipModuleGetFunction(&function, module, "kernel");
            err = hipLibraryGetKernel(&libraryKernel, library, "kernel");
            err = hipModuleLaunchKernel(
                function, 8, 1, 1, 64, 1, 1, 0, stream, params, extra
            );
            err = hipExtModuleLaunchKernel(
                function, 512, 1, 1, 64, 1, 1, 0, stream, params, extra,
                startEvent, stopEvent
            );
            err = hipLaunchCooperativeKernel(function, 8, 64, params, 0, stream);
            hiprtcResult rtc = hiprtcCreateProgram(
                &program, rtcSource, "kernel.hip", 0, rtcHeaders, rtcIncludeNames
            );
            rtc = hiprtcCompileProgram(program, 1, rtcOptions);
            const char* rtcMessage = hiprtcGetErrorString(rtc);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert '// HIP module load: output: module, file: "kernel.hsaco"' in result
        assert "// HIP module load: output: module, image: image" in result
        assert (
            "// HIP module load data ex: output: module, image: image, options: 1, "
            "option keys: (&options), option values: (&optionValues)"
        ) in result
        assert (
            "// HIP module load fat binary: output: module, fat binary: fatBinary"
            in result
        )
        assert (
            result.count(
                "// HIP module get function: output: function, module: module, "
                'name: "kernel"'
            )
            == 2
        )
        assert (
            "// HIP module get function count: output: moduleFunctionCount, "
            "module: module"
        ) in result
        assert (
            "// HIP get function by symbol: output: symbolFunction, symbol: function"
            in result
        )
        assert (
            "// HIP function get attribute: output: attrValue, "
            "attribute: HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, function: function"
        ) in result
        assert (
            "// HIP function get attributes: output: attrs, function: function"
            in result
        )
        assert (
            "// HIP function set attribute: function: function, "
            "attribute: HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, value: 1024"
        ) in result
        assert (
            "// HIP function set cache config: function: function, "
            "config: hipFuncCachePreferL1"
        ) in result
        assert (
            "// HIP function set shared memory config: function: function, "
            "config: hipSharedMemBankSizeEightByte"
        ) in result
        assert (
            "// HIP module get global: pointer output: globalPtr, "
            'size output: globalBytes, module: module, name: "symbol"'
        ) in result
        assert (
            "// HIP module get texture reference: output: texRef, module: module, "
            'name: "tex"'
        ) in result
        assert (
            '// HIP get driver entry point: symbol: "hipMalloc", output: driverEntry, '
            "flags: 0, status output: driverStatus"
        ) in result
        assert (
            '// HIP library load: output: library, file: "kernel.hipfb", '
            "jit options: (&options), jit option values: (&optionValues), "
            "jit option count: 1, library options: (&libraryOptions), "
            "library option values: (&libraryOptionValues), library option count: 1"
        ) in result
        assert (
            "// HIP library load: output: library, code: image, "
            "jit options: (&options), jit option values: (&optionValues), "
            "jit option count: 1, library options: (&libraryOptions), "
            "library option values: (&libraryOptionValues), library option count: 1"
        ) in result
        assert (
            result.count(
                "// HIP library get kernel: output: libraryKernel, "
                'library: library, name: "kernel"'
            )
            == 2
        )
        assert (
            "// HIP library get kernel count: output: libraryKernelCount, "
            "library: library"
        ) in result
        assert (
            "// HIP library enumerate kernels: output: libraryKernels, "
            "max kernels: libraryKernelCount, library: library"
        ) in result
        assert (
            "// HIP kernel get library: output: libraryFromKernel, "
            "kernel: libraryKernel"
        ) in result
        assert (
            "// HIP kernel get name: output: kernelName, kernel: libraryKernel"
            in result
        )
        assert (
            "// HIP kernel get parameter info: kernel: libraryKernel, "
            "param index: 0, offset output: paramOffset, size output: paramSize"
        ) in result
        assert (
            "// HIP kernel get function: output: libraryFunction, "
            "kernel: libraryKernel"
        ) in result
        assert (
            "// HIP kernel get attribute: output: attrValue, "
            "attribute: HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, "
            "kernel: libraryKernel, device: device"
        ) in result
        assert (
            "// HIP kernel set attribute: "
            "attribute: HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, "
            "value: 2048, kernel: libraryKernel, device: device"
        ) in result
        assert (
            "// HIP link create: options: 1, option keys: (&options), "
            "option values: (&optionValues), state output: runtimeLinkState"
        ) in result
        assert (
            "// HIP link add file: state: runtimeLinkState, "
            'input type: runtimeInputType, path: "kernel.bc", options: 0, '
            "option keys: (&options), option values: (&optionValues)"
        ) in result
        assert (
            "// HIP link add data: state: runtimeLinkState, "
            "input type: runtimeInputType, image: rtcCode, bytes: codeSize, "
            'name: "kernel", options: 0, option keys: (&options), '
            "option values: (&optionValues)"
        ) in result
        assert (
            "// HIP link complete: state: runtimeLinkState, "
            "binary output: linkedImage, size output: globalBytes"
        ) in result
        assert "// HIP link destroy: state: runtimeLinkState" in result
        assert (
            "// HIP memory get handle for address range: output: addressHandle, "
            "device pointer: devicePtr, bytes: globalBytes, "
            "handle type: hipMemRangeHandleTypeDmaBuf, flags: 0"
        ) in result
        assert "// HIP library unload: library" in result
        assert (
            result.count(
                "// HIP module launch kernel: function: function, "
                "grid: (8, 1, 1), block: (64, 1, 1), shared memory: 0, "
                "stream: stream, params: params, extra: extra"
            )
            == 2
        )
        assert (
            result.count(
                "// HIP extended module launch kernel: function: function, "
                "global work size: (512, 1, 1), local work size: (64, 1, 1), "
                "shared memory: 0, stream: stream, params: params, extra: extra, "
                "start event: startEvent, stop event: stopEvent"
            )
            == 2
        )
        assert (
            "// HIP HCC module launch kernel: function: function, "
            "global work size: (512, 1, 1), local work size: (64, 1, 1), "
            "shared memory: 0, stream: stream, params: params, extra: extra, "
            "start event: startEvent, stop event: stopEvent"
        ) in result
        assert (
            result.count(
                "// HIP cooperative kernel launch: function: function, grid: 8, "
                "block: 64, params: params, shared memory: 0, stream: stream"
            )
            == 2
        )
        assert (
            "// HIP cooperative multi-device launch: params: launchParams, "
            "devices: 1, flags: 0"
        ) in result
        assert (
            "// HIP module cooperative kernel launch: function: function, "
            "grid: (8, 1, 1), block: (64, 1, 1), shared memory: 0, "
            "stream: stream, params: params"
        ) in result
        assert (
            "// HIP module cooperative multi-device launch: params: launchParams, "
            "devices: 1, flags: 0"
        ) in result
        assert "// HIP module unload: module" in result
        assert (
            "// HIPRTC version: major output: rtcMajor, minor output: rtcMinor"
            in result
        )
        assert (
            result.count(
                "// HIPRTC create program: output: program, source: rtcSource, "
                'name: "kernel.hip", headers: 0, header sources: rtcHeaders, '
                "include names: rtcIncludeNames"
            )
            == 2
        )
        assert (
            result.count(
                "// HIPRTC compile program: program: program, options: 1, "
                "option values: rtcOptions"
            )
            == 2
        )
        assert (
            "// HIPRTC get program log size: program: program, output: logSize"
            in result
        )
        assert "// HIPRTC get program log: program: program, output: rtcLog" in result
        assert "// HIPRTC get code size: program: program, output: codeSize" in result
        assert "// HIPRTC get code: program: program, output: rtcCode" in result
        assert (
            "// HIPRTC get bitcode size: program: program, output: bitcodeSize"
            in result
        )
        assert "// HIPRTC get bitcode: program: program, output: rtcBitcode" in result
        assert (
            '// HIPRTC add name expression: program: program, expression: "kernel"'
            in result
        )
        assert (
            '// HIPRTC get lowered name: program: program, expression: "kernel", '
            "output: loweredName"
        ) in result
        assert (
            "// HIPRTC link create: options: 1, option keys: (&jitOptions), "
            "option values: (&optionValues), state output: linkState"
        ) in result
        assert (
            "// HIPRTC link add file: state: linkState, input type: inputType, "
            'path: "kernel.bc", options: 0, option keys: (&jitOptions), '
            "option values: (&optionValues)"
        ) in result
        assert (
            "// HIPRTC link add data: state: linkState, input type: inputType, "
            'image: rtcCode, bytes: codeSize, name: "kernel", options: 0, '
            "option keys: (&jitOptions), option values: (&optionValues)"
        ) in result
        assert (
            "// HIPRTC link complete: state: linkState, binary output: linkedBinary, "
            "size output: globalBytes"
        ) in result
        assert "// HIPRTC link destroy: state: linkState" in result
        assert "// HIPRTC destroy program: output: program" in result
        assert "var err: hipError_t = hipSuccess;" in result
        assert "err = hipSuccess;" in result
        assert "var rtc: hiprtcResult = HIPRTC_SUCCESS;" in result
        assert "rtc = HIPRTC_SUCCESS;" in result
        assert 'var rtcMessage: ptr<i8> = /* HIPRTC error string: rtc */ "";' in result
        assert "hipModuleLoad(" not in result
        assert "hipModuleLoadData(" not in result
        assert "hipModuleLoadDataEx(" not in result
        assert "hipModuleLoadFatBinary(" not in result
        assert "hipModuleGetFunction(" not in result
        assert "hipModuleGetFunctionCount(" not in result
        assert "hipGetFuncBySymbol(" not in result
        assert "hipFuncGetAttribute(" not in result
        assert "hipFuncGetAttributes(" not in result
        assert "hipFuncSetAttribute(" not in result
        assert "hipFuncSetCacheConfig(" not in result
        assert "hipFuncSetSharedMemConfig(" not in result
        assert "hipModuleGetGlobal(" not in result
        assert "hipModuleGetTexRef(" not in result
        assert "hipGetDriverEntryPoint(" not in result
        assert "hipLibraryLoadFromFile(" not in result
        assert "hipLibraryLoadData(" not in result
        assert "hipLibraryGetKernel(" not in result
        assert "hipLibraryGetKernelCount(" not in result
        assert "hipLibraryEnumerateKernels(" not in result
        assert "hipKernelGetLibrary(" not in result
        assert "hipKernelGetName(" not in result
        assert "hipKernelGetParamInfo(" not in result
        assert "hipKernelGetFunction(" not in result
        assert "hipKernelGetAttribute(" not in result
        assert "hipKernelSetAttribute(" not in result
        assert "hipLinkCreate(" not in result
        assert "hipLinkAddFile(" not in result
        assert "hipLinkAddData(" not in result
        assert "hipLinkComplete(" not in result
        assert "hipLinkDestroy(" not in result
        assert "hipMemGetHandleForAddressRange(" not in result
        assert "hipLibraryUnload(" not in result
        assert "hipModuleLaunchKernel(" not in result
        assert "hipExtModuleLaunchKernel(" not in result
        assert "hipHccModuleLaunchKernel(" not in result
        assert "hipLaunchCooperativeKernel(" not in result
        assert "hipLaunchCooperativeKernelMultiDevice(" not in result
        assert "hipModuleLaunchCooperativeKernel(" not in result
        assert "hipModuleLaunchCooperativeKernelMultiDevice(" not in result
        assert "hipModuleUnload(" not in result
        assert "hiprtcVersion(" not in result
        assert "hiprtcCreateProgram(" not in result
        assert "hiprtcDestroyProgram(" not in result
        assert "hiprtcCompileProgram(" not in result
        assert "hiprtcGetProgramLogSize(" not in result
        assert "hiprtcGetProgramLog(" not in result
        assert "hiprtcGetCodeSize(" not in result
        assert "hiprtcGetCode(" not in result
        assert "hiprtcGetBitcodeSize(" not in result
        assert "hiprtcGetBitcode(" not in result
        assert "hiprtcAddNameExpression(" not in result
        assert "hiprtcGetLoweredName(" not in result
        assert "hiprtcGetErrorString(" not in result
        assert "hiprtcLinkCreate(" not in result
        assert "hiprtcLinkAddFile(" not in result
        assert "hiprtcLinkAddData(" not in result
        assert "hiprtcLinkComplete(" not in result
        assert "hiprtcLinkDestroy(" not in result

    def test_hip_module_library_link_rtc_expression_contexts_emit_status(self):
        code = """
        hipError_t moduleLibraryLinkExpressions(hipStream_t stream, bool retry) {
            hipModule_t module;
            hipFunction_t function;
            hipFunction_t symbolFunction;
            hipFunction_t libraryFunction;
            hipFuncAttributes attrs;
            hipLibrary_t library;
            hipLibrary_t libraryFromKernel;
            hipKernel_t libraryKernel;
            hipKernel_t* libraryKernels;
            int attrValue;
            int device;
            unsigned int moduleFunctionCount;
            unsigned int libraryKernelCount;
            void* globalPtr;
            size_t globalBytes;
            size_t paramOffset;
            size_t paramSize;
            void** params;
            void** extra;
            void* image;
            void* fatBinary;
            void* driverEntry;
            void* addressHandle;
            void* linkedImage;
            hipDeviceptr_t devicePtr;
            hipJitOption options;
            hipLibraryOption libraryOptions;
            void* optionValues;
            void* libraryOptionValues;
            hipDriverEntryPointQueryResult driverStatus;
            textureReference* texRef;
            const char* kernelName;
            hipLinkState_t runtimeLinkState;
            hipJitInputType runtimeInputType;

            bool loadedFile = hipModuleLoad(&module, "kernel.hsaco") == hipSuccess;
            bool loadedData = hipModuleLoadData(&module, image) == hipSuccess;
            bool loadedDataEx =
                hipModuleLoadDataEx(
                    &module,
                    image,
                    1,
                    &options,
                    &optionValues
                ) == hipSuccess;
            bool loadedFat =
                hipModuleLoadFatBinary(&module, fatBinary) == hipSuccess;
            bool functionCountReady =
                hipModuleGetFunctionCount(&moduleFunctionCount, module) == hipSuccess;
            bool functionBySymbol =
                hipGetFuncBySymbol(&symbolFunction, function) == hipSuccess;
            bool functionAttribute =
                hipFuncGetAttribute(
                    &attrValue,
                    HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                    function
                ) == hipSuccess;
            bool functionAttributes =
                hipFuncGetAttributes(&attrs, function) == hipSuccess;
            bool functionAttributeSet =
                hipFuncSetAttribute(
                    function,
                    HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    1024
                ) == hipSuccess;
            bool functionCacheSet =
                hipFuncSetCacheConfig(function, hipFuncCachePreferL1) == hipSuccess;
            bool functionSharedSet =
                hipFuncSetSharedMemConfig(
                    function,
                    hipSharedMemBankSizeEightByte
                ) == hipSuccess;
            bool globalReady =
                hipModuleGetGlobal(
                    &globalPtr,
                    &globalBytes,
                    module,
                    "symbol"
                ) == hipSuccess;
            bool texReady = hipModuleGetTexRef(&texRef, module, "tex") == hipSuccess;
            bool entryReady =
                hipGetDriverEntryPoint(
                    "hipMalloc",
                    &driverEntry,
                    0,
                    &driverStatus
                ) == hipSuccess;
            bool libraryDataReady =
                hipLibraryLoadData(
                    &library,
                    image,
                    &options,
                    &optionValues,
                    1,
                    &libraryOptions,
                    &libraryOptionValues,
                    1
                ) == hipSuccess;
            bool kernelCountReady =
                hipLibraryGetKernelCount(&libraryKernelCount, library) == hipSuccess;
            bool kernelsEnumerated =
                hipLibraryEnumerateKernels(
                    libraryKernels,
                    libraryKernelCount,
                    library
                ) == hipSuccess;
            bool kernelLibraryReady =
                hipKernelGetLibrary(&libraryFromKernel, libraryKernel) == hipSuccess;
            bool kernelNameReady =
                hipKernelGetName(&kernelName, libraryKernel) == hipSuccess;
            bool kernelParamReady =
                hipKernelGetParamInfo(
                    libraryKernel,
                    0,
                    &paramOffset,
                    &paramSize
                ) == hipSuccess;
            bool kernelFunctionAttribute =
                hipKernelGetAttribute(
                    &attrValue,
                    HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                    libraryKernel,
                    device
                ) == hipSuccess;
            bool kernelAttributeSet =
                hipKernelSetAttribute(
                    HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    2048,
                    libraryKernel,
                    device
                ) == hipSuccess;
            bool linked =
                hipLinkComplete(
                    runtimeLinkState,
                    &linkedImage,
                    &globalBytes
                ) == hipSuccess;
            bool launched =
                hipModuleLaunchKernel(
                    function,
                    8,
                    1,
                    1,
                    64,
                    1,
                    1,
                    0,
                    stream,
                    params,
                    extra
                ) == hipSuccess;

            if (hipModuleGetFunction(&function, module, "kernel") != hipSuccess) {
                return hipModuleUnload(module);
            }
            if (hipLibraryLoadFromFile(&library, "kernel.hipfb", &options, &optionValues, 1, &libraryOptions, &libraryOptionValues, 1) == hipSuccess) {
                hipError_t selected = retry ? hipLibraryGetKernel(&libraryKernel, library, "kernel") : hipLibraryUnload(library);
                return selected;
            }
            if (hipLinkCreate(1, &options, &optionValues, &runtimeLinkState) == hipSuccess) {
                hipError_t selectedLink = retry ? hipLinkAddFile(runtimeLinkState, runtimeInputType, "kernel.bc", 0, &options, &optionValues) : hipLinkAddData(runtimeLinkState, runtimeInputType, image, globalBytes, "kernel", 0, &options, &optionValues);
                return selectedLink;
            }
            if (hipMemGetHandleForAddressRange(addressHandle, devicePtr, globalBytes, hipMemRangeHandleTypeDmaBuf, 0) == hipSuccess) {
                return hipLinkDestroy(runtimeLinkState);
            }
            return hipKernelGetFunction(&libraryFunction, libraryKernel);
        }

        hiprtcResult rtcExpressions(bool preferLog) {
            hiprtcProgram program;
            hiprtcLinkState linkState;
            hiprtcJIT_option jitOptions;
            hiprtcJITInputType inputType;
            const char* rtcSource;
            const char** rtcHeaders;
            const char** rtcIncludeNames;
            const char** rtcOptions;
            const char* loweredName;
            char* rtcLog;
            char* rtcCode;
            char* rtcBitcode;
            void* optionValues;
            void* linkedBinary;
            size_t globalBytes;
            size_t logSize;
            size_t codeSize;
            size_t bitcodeSize;
            int rtcMajor;
            int rtcMinor;

            bool versionReady = hiprtcVersion(&rtcMajor, &rtcMinor) == HIPRTC_SUCCESS;
            bool programReady =
                hiprtcCreateProgram(
                    &program,
                    rtcSource,
                    "kernel.hip",
                    0,
                    rtcHeaders,
                    rtcIncludeNames
                ) == HIPRTC_SUCCESS;
            bool logSized =
                hiprtcGetProgramLogSize(program, &logSize) == HIPRTC_SUCCESS;
            bool codeSized = hiprtcGetCodeSize(program, &codeSize) == HIPRTC_SUCCESS;
            bool bitcodeSized =
                hiprtcGetBitcodeSize(program, &bitcodeSize) == HIPRTC_SUCCESS;
            bool named =
                hiprtcAddNameExpression(program, "kernel") == HIPRTC_SUCCESS;

            if (hiprtcCompileProgram(program, 1, rtcOptions) != HIPRTC_SUCCESS) {
                return hiprtcDestroyProgram(&program);
            }
            if (hiprtcGetLoweredName(program, "kernel", &loweredName) == HIPRTC_SUCCESS) {
                hiprtcResult selectedRtc = preferLog ? hiprtcGetProgramLog(program, rtcLog) : hiprtcGetCode(program, rtcCode);
                return selectedRtc;
            }
            if (hiprtcLinkCreate(1, &jitOptions, &optionValues, &linkState) == HIPRTC_SUCCESS) {
                hiprtcResult selectedLink = preferLog ? hiprtcLinkAddFile(linkState, inputType, "kernel.bc", 0, &jitOptions, &optionValues) : hiprtcLinkAddData(linkState, inputType, rtcCode, codeSize, "kernel", 0, &jitOptions, &optionValues);
                return selectedLink;
            }
            if (hiprtcLinkComplete(linkState, &linkedBinary, &globalBytes) == HIPRTC_SUCCESS) {
                return hiprtcLinkDestroy(linkState);
            }
            return hiprtcGetBitcode(program, rtcBitcode);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "var loadedFile: bool = ((/* HIP module load: output: module, "
            'file: "kernel.hsaco" */ hipSuccess) == hipSuccess);'
        ) in result
        assert (
            "var functionBySymbol: bool = ((/* HIP get function by symbol: "
            "output: symbolFunction, symbol: function */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var entryReady: bool = ((/* HIP get driver entry point: symbol: "
            '"hipMalloc", output: driverEntry, flags: 0, status output: '
            "driverStatus */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var kernelNameReady: bool = ((/* HIP kernel get name: output: "
            "kernelName, kernel: libraryKernel */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var launched: bool = ((/* HIP module launch kernel: "
            "function: function, grid: (8, 1, 1), block: (64, 1, 1), "
            "shared memory: 0, stream: stream, params: params, extra: extra */ "
            "hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "if (((/* HIP module get function: output: function, module: module, "
            'name: "kernel" */ hipSuccess) != hipSuccess))'
        ) in result
        assert "return (/* HIP module unload: module */ hipSuccess);" in result
        assert (
            "var selected: hipError_t = (retry ? "
            "(/* HIP library get kernel: output: libraryKernel, library: library, "
            'name: "kernel" */ hipSuccess) : '
            "(/* HIP library unload: library */ hipSuccess));"
        ) in result
        assert (
            "var selectedLink: hipError_t = (retry ? "
            "(/* HIP link add file: state: runtimeLinkState, input type: "
            'runtimeInputType, path: "kernel.bc", options: 0, option keys: '
            "(&options), option values: (&optionValues) */ hipSuccess) : "
            "(/* HIP link add data: state: runtimeLinkState, input type: "
            'runtimeInputType, image: image, bytes: globalBytes, name: "kernel", '
            "options: 0, option keys: (&options), option values: "
            "(&optionValues) */ hipSuccess));"
        ) in result
        assert (
            "return (/* HIP kernel get function: output: libraryFunction, "
            "kernel: libraryKernel */ hipSuccess);"
        ) in result

        assert (
            "var versionReady: bool = ((/* HIPRTC version: major output: "
            "rtcMajor, minor output: rtcMinor */ HIPRTC_SUCCESS) == HIPRTC_SUCCESS);"
        ) in result
        assert (
            "var named: bool = ((/* HIPRTC add name expression: program: "
            'program, expression: "kernel" */ HIPRTC_SUCCESS) == HIPRTC_SUCCESS);'
        ) in result
        assert (
            "if (((/* HIPRTC compile program: program: program, options: 1, "
            "option values: rtcOptions */ HIPRTC_SUCCESS) != HIPRTC_SUCCESS))"
        ) in result
        assert (
            "return (/* HIPRTC destroy program: output: program */ " "HIPRTC_SUCCESS);"
        ) in result
        assert (
            "var selectedRtc: hiprtcResult = (preferLog ? "
            "(/* HIPRTC get program log: program: program, output: rtcLog */ "
            "HIPRTC_SUCCESS) : (/* HIPRTC get code: program: program, output: "
            "rtcCode */ HIPRTC_SUCCESS));"
        ) in result
        assert (
            "var selectedLink: hiprtcResult = (preferLog ? "
            "(/* HIPRTC link add file: state: linkState, input type: inputType, "
            'path: "kernel.bc", options: 0, option keys: (&jitOptions), option '
            "values: (&optionValues) */ HIPRTC_SUCCESS) : "
            "(/* HIPRTC link add data: state: linkState, input type: inputType, "
            'image: rtcCode, bytes: codeSize, name: "kernel", options: 0, '
            "option keys: (&jitOptions), option values: (&optionValues) */ "
            "HIPRTC_SUCCESS));"
        ) in result
        assert (
            "return (/* HIPRTC get bitcode: program: program, output: "
            "rtcBitcode */ HIPRTC_SUCCESS);"
        ) in result

        for function_name in [
            "hipModuleLoad",
            "hipModuleLoadData",
            "hipModuleLoadDataEx",
            "hipModuleLoadFatBinary",
            "hipModuleGetFunction",
            "hipModuleGetFunctionCount",
            "hipGetFuncBySymbol",
            "hipFuncGetAttribute",
            "hipFuncGetAttributes",
            "hipFuncSetAttribute",
            "hipFuncSetCacheConfig",
            "hipFuncSetSharedMemConfig",
            "hipModuleGetGlobal",
            "hipModuleGetTexRef",
            "hipGetDriverEntryPoint",
            "hipLibraryLoadFromFile",
            "hipLibraryLoadData",
            "hipLibraryGetKernel",
            "hipLibraryGetKernelCount",
            "hipLibraryEnumerateKernels",
            "hipKernelGetLibrary",
            "hipKernelGetName",
            "hipKernelGetParamInfo",
            "hipKernelGetFunction",
            "hipKernelGetAttribute",
            "hipKernelSetAttribute",
            "hipLinkCreate",
            "hipLinkAddFile",
            "hipLinkAddData",
            "hipLinkComplete",
            "hipLinkDestroy",
            "hipMemGetHandleForAddressRange",
            "hipLibraryUnload",
            "hipModuleLaunchKernel",
            "hipModuleUnload",
            "hiprtcVersion",
            "hiprtcCreateProgram",
            "hiprtcDestroyProgram",
            "hiprtcCompileProgram",
            "hiprtcGetProgramLogSize",
            "hiprtcGetProgramLog",
            "hiprtcGetCodeSize",
            "hiprtcGetCode",
            "hiprtcGetBitcodeSize",
            "hiprtcGetBitcode",
            "hiprtcAddNameExpression",
            "hiprtcGetLoweredName",
            "hiprtcLinkCreate",
            "hiprtcLinkAddFile",
            "hiprtcLinkAddData",
            "hiprtcLinkComplete",
            "hiprtcLinkDestroy",
        ]:
            assert f"{function_name}(" not in result

    def test_hip_module_library_handle_outputs_clear_stale_metadata(self):
        code = """
        void queryModuleHandles(
            hipModule_t module,
            const void* symbol,
            hipLibrary_t library,
            hipKernel_t kernel,
            hipDeviceptr_t devicePtr,
            void** ptrs
        ) {
            void* rawHandle = 0;
            size_t rangeSize = 0;
            hipMemGetAddressRange(&rawHandle, &rangeSize, devicePtr);
            hipModuleGetFunction(
                (void**)&rawHandle,
                module,
                "module_kernel"
            );
            ptrs[0] = rawHandle;
            hipMemGetAddressRange(&rawHandle, &rangeSize, devicePtr);
            hipGetFuncBySymbol((void**)&rawHandle, symbol);
            ptrs[1] = rawHandle;
            hipMemGetAddressRange(&rawHandle, &rangeSize, devicePtr);
            hipLibraryGetKernel(
                (void**)&rawHandle,
                library,
                "library_kernel"
            );
            ptrs[2] = rawHandle;
            hipMemGetAddressRange(&rawHandle, &rangeSize, devicePtr);
            hipKernelGetFunction((void**)&rawHandle, kernel);
            ptrs[3] = rawHandle;
            hipMemGetAddressRange(&rawHandle, &rangeSize, devicePtr);
            hipKernelGetLibrary((void**)&rawHandle, kernel);
            ptrs[4] = rawHandle;
            hipError_t err =
                hipModuleGetFunction(
                    (void**)&rawHandle,
                    module,
                    "status_kernel"
                );
            ptrs[5] = rawHandle;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "// HIP module get function: output: rawHandle, module: module, "
            'name: "module_kernel"'
        ) in result
        assert (
            "// HIP get function by symbol: output: rawHandle, symbol: symbol" in result
        )
        assert (
            "// HIP library get kernel: output: rawHandle, library: library, "
            'name: "library_kernel"'
        ) in result
        assert "// HIP kernel get function: output: rawHandle, kernel: kernel" in result
        assert "// HIP kernel get library: output: rawHandle, kernel: kernel" in result
        assert "var err: hipError_t = hipSuccess;" in result
        for index in range(6):
            assert f"ptrs[{index}] = rawHandle;" in result
        assert "ptrs[0] = (/* HIP device query:" not in result
        assert "memory.addressRange.base(devicePtr)" not in result

    def test_hip_module_library_kernel_array_outputs_clear_stale_metadata(self):
        code = """
        struct ModuleHandleOutputs {
            hipFunction_t function;
            textureReference* texRef;
            hipKernel_t kernel;
            hipLibrary_t library;
            const char* name;
        };

        void queryModuleHandleOutputs(
            hipModule_t module,
            const void* symbol,
            hipLibrary_t library,
            hipKernel_t kernel,
            hipDeviceptr_t devicePtr,
            hipFunction_t* functions,
            textureReference** refs,
            hipKernel_t* kernels,
            hipLibrary_t* libraries,
            const char** names,
            ModuleHandleOutputs* holder,
            void** ptrs
        ) {
            size_t staleSize = 0;

            hipMemGetAddressRange((void**)&functions, &staleSize, devicePtr);
            hipModuleGetFunction(&functions[0], module, "array_kernel");
            ptrs[0] = functions[0];

            hipMemGetAddressRange((void**)&functions, &staleSize, devicePtr);
            hipGetFuncBySymbol(&functions[1], symbol);
            ptrs[1] = functions[1];

            hipMemGetAddressRange((void**)&refs, &staleSize, devicePtr);
            hipModuleGetTexRef(&refs[0], module, "array_tex");
            ptrs[2] = refs[0];

            hipMemGetAddressRange((void**)&kernels, &staleSize, devicePtr);
            hipLibraryGetKernel(&kernels[0], library, "library_kernel");
            ptrs[3] = kernels[0];

            hipMemGetAddressRange((void**)&kernels, &staleSize, devicePtr);
            hipLibraryEnumerateKernels(kernels, 4, library);
            ptrs[4] = kernels[1];

            hipMemGetAddressRange((void**)&libraries, &staleSize, devicePtr);
            hipKernelGetLibrary(&libraries[0], kernel);
            ptrs[5] = libraries[0];

            hipMemGetAddressRange((void**)&names, &staleSize, devicePtr);
            hipKernelGetName(&names[0], kernel);
            ptrs[6] = names[0];

            hipMemGetAddressRange((void**)&functions, &staleSize, devicePtr);
            hipKernelGetFunction(&functions[2], kernel);
            ptrs[7] = functions[2];

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipModuleGetFunction(&holder->function, module, "member_kernel");
            ptrs[8] = holder->function;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipModuleGetTexRef(&holder->texRef, module, "member_tex");
            ptrs[9] = holder->texRef;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipLibraryGetKernel(&holder->kernel, library, "member_library_kernel");
            ptrs[10] = holder->kernel;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipKernelGetLibrary(&holder->library, kernel);
            ptrs[11] = holder->library;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipKernelGetName(&holder->name, kernel);
            ptrs[12] = holder->name;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipKernelGetFunction(&holder->function, kernel);
            ptrs[13] = holder->function;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        expected_snippets = [
            (
                "// HIP module get function: output: functions[0], "
                'module: module, name: "array_kernel"'
            ),
            "// HIP get function by symbol: output: functions[1], symbol: symbol",
            (
                "// HIP module get texture reference: output: refs[0], "
                'module: module, name: "array_tex"'
            ),
            (
                "// HIP library get kernel: output: kernels[0], library: library, "
                'name: "library_kernel"'
            ),
            (
                "// HIP library enumerate kernels: output: kernels, "
                "max kernels: 4, library: library"
            ),
            "// HIP kernel get library: output: libraries[0], kernel: kernel",
            "// HIP kernel get name: output: names[0], kernel: kernel",
            "// HIP kernel get function: output: functions[2], kernel: kernel",
            (
                "// HIP module get function: output: holder->function, "
                'module: module, name: "member_kernel"'
            ),
            (
                "// HIP module get texture reference: output: holder->texRef, "
                'module: module, name: "member_tex"'
            ),
            (
                "// HIP library get kernel: output: holder->kernel, "
                'library: library, name: "member_library_kernel"'
            ),
            "// HIP kernel get library: output: holder->library, kernel: kernel",
            "// HIP kernel get name: output: holder->name, kernel: kernel",
            "// HIP kernel get function: output: holder->function, kernel: kernel",
        ]
        for snippet in expected_snippets:
            assert snippet in result
        for index in range(14):
            assert f"ptrs[{index}] = " in result
            assert f"ptrs[{index}] = (/* HIP device query:" not in result
        assert "memory.addressRange.base(devicePtr)" not in result
        assert "memory.addressRange.size(devicePtr)" not in result

    def test_hip_module_library_kernel_scalar_outputs_replace_stale_metadata(self):
        code = """
        void queryModuleKernelScalars(
            hipModule_t module,
            hipLibrary_t library,
            hipKernel_t kernel,
            hipDeviceptr_t devicePtr,
            unsigned int* counts,
            int* values,
            size_t* sizes,
            const char** names
        ) {
            unsigned int moduleCount = 0;
            unsigned int kernelCount = 0;
            int attributeValue = 0;
            size_t paramOffset = 0;
            size_t paramSize = 0;
            const char* kernelName = 0;

            hipPointerGetAttribute(
                &moduleCount,
                hipPointerAttributeMemoryType,
                devicePtr
            );
            hipModuleGetFunctionCount(&moduleCount, module);
            counts[0] = moduleCount;

            hipPointerGetAttribute(
                &kernelCount,
                hipPointerAttributeMemoryType,
                devicePtr
            );
            hipLibraryGetKernelCount(&kernelCount, library);
            counts[1] = kernelCount;

            hipPointerGetAttribute(
                &attributeValue,
                hipPointerAttributeMemoryType,
                devicePtr
            );
            hipKernelGetAttribute(
                &attributeValue,
                HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                kernel,
                0
            );
            values[0] = attributeValue;

            hipMemGetAddressRange((void**)&kernelName, &paramSize, devicePtr);
            hipKernelGetName(&kernelName, kernel);
            names[0] = kernelName;

            hipGetSymbolSize(&paramOffset, kernelName);
            hipGetSymbolSize(&paramSize, kernelName);
            hipKernelGetParamInfo(kernel, 0, &paramOffset, &paramSize);
            sizes[0] = paramOffset;
            sizes[1] = paramSize;

            if (hipModuleGetFunctionCount(&moduleCount, module) == hipSuccess) {
                counts[2] = moduleCount;
            }
            if (hipKernelGetParamInfo(kernel, 1, &paramOffset, &paramSize) == hipSuccess) {
                sizes[2] = paramOffset;
                sizes[3] = paramSize;
            }
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "counts[0] = (/* HIP device query: module.functionCount(module) */ 0);"
            in result
        )
        assert (
            "counts[1] = (/* HIP device query: library.kernelCount(library) */ 0);"
            in result
        )
        assert (
            "values[0] = (/* HIP device query: "
            "kernel.attribute(HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, "
            "kernel, 0) */ 0);"
        ) in result
        assert "names[0] = kernelName;" in result
        assert (
            "sizes[0] = (/* HIP device query: " "kernel.param.offset(kernel, 0) */ 0);"
        ) in result
        assert (
            "sizes[1] = (/* HIP device query: " "kernel.param.size(kernel, 0) */ 0);"
        ) in result
        assert (
            "counts[2] = (/* HIP device query: module.functionCount(module) */ 0);"
            in result
        )
        assert (
            "sizes[2] = (/* HIP device query: " "kernel.param.offset(kernel, 1) */ 0);"
        ) in result
        assert (
            "sizes[3] = (/* HIP device query: " "kernel.param.size(kernel, 1) */ 0);"
        ) in result
        assert "counts[0] = (/* HIP device query: pointer.attribute" not in result
        assert "values[0] = (/* HIP device query: pointer.attribute" not in result
        assert "names[0] = (/* HIP device query:" not in result
        assert "symbol.size(kernelName)" not in result
        assert "memory.addressRange.base(devicePtr)" not in result

    def test_hip_module_kernel_array_member_scalar_outputs_clear_stale_metadata(
        self,
    ):
        """Test module/kernel scalar array/member outputs clear stale metadata."""
        code = """
        struct KernelScalarOutputs {
            unsigned int kernelCount;
            int attributeValue;
            size_t paramSize;
        };

        void queryModuleKernelArrayMemberScalars(
            hipModule_t module,
            hipLibrary_t library,
            hipKernel_t kernel,
            hipDeviceptr_t devicePtr,
            unsigned int* counts,
            size_t* sizes,
            const char** names,
            KernelScalarOutputs* holder,
            int* values
        ) {
            size_t staleSize = 0;

            hipMemGetAddressRange((void**)&counts, &staleSize, devicePtr);
            hipModuleGetFunctionCount(&counts[0], module);
            values[0] = counts[0];

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipLibraryGetKernelCount(&holder->kernelCount, library);
            values[1] = holder->kernelCount;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipKernelGetAttribute(
                &holder->attributeValue,
                HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                kernel,
                0
            );
            values[2] = holder->attributeValue;

            hipMemGetAddressRange((void**)&names, &staleSize, devicePtr);
            hipKernelGetName(&names[0], kernel);
            names[1] = names[0];

            hipGetSymbolSize(&sizes[0], names[0]);
            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipKernelGetParamInfo(kernel, 0, &sizes[0], &holder->paramSize);
            sizes[1] = sizes[0];
            sizes[2] = holder->paramSize;

            hipMemGetAddressRange((void**)&sizes, &staleSize, devicePtr);
            if (hipKernelGetParamInfo(kernel, 1, &sizes[3], &sizes[4]) == hipSuccess) {
                sizes[5] = sizes[3];
                sizes[6] = sizes[4];
            }
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        expected_snippets = [
            "// HIP module get function count: output: counts[0], module: module",
            (
                "// HIP library get kernel count: output: holder->kernelCount, "
                "library: library"
            ),
            (
                "// HIP kernel get attribute: output: holder->attributeValue, "
                "attribute: HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, "
                "kernel: kernel, device: 0"
            ),
            "// HIP kernel get name: output: names[0], kernel: kernel",
            (
                "// HIP kernel get parameter info: kernel: kernel, "
                "param index: 0, offset output: sizes[0], "
                "size output: holder->paramSize"
            ),
            (
                "if (((/* HIP kernel get parameter info: kernel: kernel, "
                "param index: 1, offset output: sizes[3], "
                "size output: sizes[4] */ hipSuccess) == hipSuccess))"
            ),
        ]
        for snippet in expected_snippets:
            assert snippet in result

        for index, expression in [
            (0, "counts[0]"),
            (1, "holder->kernelCount"),
            (2, "holder->attributeValue"),
        ]:
            assert f"values[{index}] = {expression};" in result
            assert f"values[{index}] = (/* HIP device query:" not in result
        for index, expression in [
            (1, "sizes[0]"),
            (2, "holder->paramSize"),
            (5, "sizes[3]"),
            (6, "sizes[4]"),
        ]:
            assert f"sizes[{index}] = {expression};" in result
            assert f"sizes[{index}] = (/* HIP device query:" not in result
        assert "names[1] = names[0];" in result
        assert "names[1] = (/* HIP device query:" not in result
        assert "symbol.size(names[0])" not in result
        assert "memory.addressRange.base(devicePtr)" not in result

    def test_hip_module_library_load_array_outputs_clear_stale_metadata(self):
        code = """
        struct RuntimeHandles {
            hipModule_t module;
            hipLibrary_t library;
            hipLinkState_t link;
            void* entry;
            hipDriverEntryPointQueryResult status;
        };

        void queryModuleLoadOutputs(
            hipDeviceptr_t devicePtr,
            const void* image,
            const void* fatBinary,
            hiprtcJIT_option* options,
            void** optionValues,
            RuntimeHandles* holder,
            hipModule_t* modules,
            hipLibrary_t* libraries,
            hipLinkState_t* links,
            void** entries,
            hipDriverEntryPointQueryResult* statuses,
            void** ptrs,
            int* values
        ) {
            size_t staleSize = 0;

            hipMemGetAddressRange((void**)&modules, &staleSize, devicePtr);
            hipModuleLoad(&modules[0], "kernel.hsaco");
            ptrs[0] = modules[0];

            hipMemGetAddressRange((void**)&modules, &staleSize, devicePtr);
            hipModuleLoadData(&modules[1], image);
            ptrs[1] = modules[1];

            hipMemGetAddressRange((void**)&modules, &staleSize, devicePtr);
            hipModuleLoadDataEx(
                &modules[2],
                image,
                1,
                options,
                optionValues
            );
            ptrs[2] = modules[2];

            hipMemGetAddressRange((void**)&modules, &staleSize, devicePtr);
            hipModuleLoadFatBinary(&modules[3], fatBinary);
            ptrs[3] = modules[3];

            hipMemGetAddressRange((void**)&libraries, &staleSize, devicePtr);
            hipLibraryLoadData(
                &libraries[0],
                image,
                options,
                optionValues,
                1,
                options,
                optionValues,
                1
            );
            ptrs[4] = libraries[0];

            hipMemGetAddressRange((void**)&libraries, &staleSize, devicePtr);
            hipLibraryLoadFromFile(
                &libraries[1],
                "kernel.hipfb",
                options,
                optionValues,
                1,
                options,
                optionValues,
                1
            );
            ptrs[5] = libraries[1];

            hipMemGetAddressRange((void**)&links, &staleSize, devicePtr);
            hipLinkCreate(1, options, optionValues, &links[0]);
            ptrs[6] = links[0];

            hipMemGetAddressRange((void**)&entries, &staleSize, devicePtr);
            hipMemGetAddressRange((void**)&statuses, &staleSize, devicePtr);
            hipGetDriverEntryPoint("hipMalloc", &entries[0], 0, &statuses[0]);
            ptrs[7] = entries[0];
            values[0] = statuses[0];

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipModuleLoad(&holder->module, "member.hsaco");
            ptrs[8] = holder->module;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipLibraryLoadData(
                &holder->library,
                image,
                options,
                optionValues,
                1,
                options,
                optionValues,
                1
            );
            ptrs[9] = holder->library;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipLinkCreate(1, options, optionValues, &holder->link);
            ptrs[10] = holder->link;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipGetDriverEntryPoint("hipLaunchKernel", &holder->entry, 0, &holder->status);
            ptrs[11] = holder->entry;
            values[1] = holder->status;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert '// HIP module load: output: modules[0], file: "kernel.hsaco"' in result
        assert "// HIP module load: output: modules[1], image: image" in result
        assert "// HIP module load data ex: output: modules[2], image: image" in result
        assert (
            "// HIP module load fat binary: output: modules[3], "
            "fat binary: fatBinary"
        ) in result
        assert "// HIP library load: output: libraries[0], code: image" in result
        assert (
            '// HIP library load: output: libraries[1], file: "kernel.hipfb"' in result
        )
        assert (
            "// HIP link create: options: 1, option keys: options, "
            "option values: optionValues, state output: links[0]"
        ) in result
        assert (
            '// HIP get driver entry point: symbol: "hipMalloc", '
            "output: entries[0], flags: 0, status output: statuses[0]"
        ) in result
        assert (
            '// HIP module load: output: holder->module, file: "member.hsaco"' in result
        )
        assert "// HIP library load: output: holder->library, code: image" in result
        assert "state output: holder->link" in result
        assert (
            '// HIP get driver entry point: symbol: "hipLaunchKernel", '
            "output: holder->entry, flags: 0, status output: holder->status"
        ) in result
        for index in range(8):
            assert f"ptrs[{index}] = " in result
        assert "ptrs[8] = holder->module;" in result
        assert "ptrs[9] = holder->library;" in result
        assert "ptrs[10] = holder->link;" in result
        assert "ptrs[11] = holder->entry;" in result
        assert "values[0] = statuses[0];" in result
        assert "values[1] = holder->status;" in result
        assert "memory.addressRange.base(devicePtr)" not in result

    def test_hip_link_complete_outputs_replace_stale_metadata(self):
        code = """
        void queryLinkOutputs(
            hipLibrary_t library,
            hipLinkState_t runtimeLinkState,
            hiprtcLinkState rtcLinkState,
            hipDeviceptr_t devicePtr,
            unsigned int maxKernels,
            void** ptrs,
            size_t* sizes
        ) {
            hipKernel_t* rawKernelBuffer = 0;
            void* linkedImage = 0;
            void* linkedRtcImage = 0;
            size_t runtimeSize = 0;
            size_t rtcSize = 0;

            hipMemGetAddressRange((void**)&rawKernelBuffer, &runtimeSize, devicePtr);
            hipLibraryEnumerateKernels(
                rawKernelBuffer,
                maxKernels,
                library
            );
            ptrs[0] = rawKernelBuffer;

            hipMemGetAddressRange(&linkedImage, &runtimeSize, devicePtr);
            hipLinkComplete(runtimeLinkState, &linkedImage, &runtimeSize);
            ptrs[1] = linkedImage;
            sizes[0] = runtimeSize;

            hipMemGetAddressRange(&linkedRtcImage, &rtcSize, devicePtr);
            hiprtcLinkComplete(rtcLinkState, &linkedRtcImage, &rtcSize);
            ptrs[2] = linkedRtcImage;
            sizes[1] = rtcSize;

            if (hipLinkComplete(runtimeLinkState, &linkedImage, &runtimeSize) == hipSuccess) {
                ptrs[3] = linkedImage;
                sizes[2] = runtimeSize;
            }
            if (hiprtcLinkComplete(rtcLinkState, &linkedRtcImage, &rtcSize) == HIPRTC_SUCCESS) {
                ptrs[4] = linkedRtcImage;
                sizes[3] = rtcSize;
            }
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "// HIP library enumerate kernels: output: rawKernelBuffer, "
            "max kernels: maxKernels, library: library"
        ) in result
        assert (
            "// HIP link complete: state: runtimeLinkState, "
            "binary output: linkedImage, size output: runtimeSize"
        ) in result
        assert (
            "// HIPRTC link complete: state: rtcLinkState, "
            "binary output: linkedRtcImage, size output: rtcSize"
        ) in result
        assert "ptrs[0] = rawKernelBuffer;" in result
        assert "ptrs[1] = linkedImage;" in result
        assert "ptrs[2] = linkedRtcImage;" in result
        assert "ptrs[3] = linkedImage;" in result
        assert "ptrs[4] = linkedRtcImage;" in result
        assert (
            "sizes[0] = (/* HIP device query: "
            "link.complete.size(runtimeLinkState) */ 0);"
        ) in result
        assert (
            "sizes[1] = (/* HIP device query: "
            "rtc.link.complete.size(rtcLinkState) */ 0);"
        ) in result
        assert (
            "sizes[2] = (/* HIP device query: "
            "link.complete.size(runtimeLinkState) */ 0);"
        ) in result
        assert (
            "sizes[3] = (/* HIP device query: "
            "rtc.link.complete.size(rtcLinkState) */ 0);"
        ) in result
        assert "ptrs[0] = (/* HIP device query:" not in result
        assert "ptrs[1] = (/* HIP device query:" not in result
        assert "ptrs[2] = (/* HIP device query:" not in result
        assert "memory.addressRange.base(devicePtr)" not in result
        assert "memory.addressRange.size(devicePtr)" not in result

    def test_hiprtc_size_outputs_replace_stale_metadata(self):
        code = """
        void queryRtcArtifactSizes(
            hiprtcProgram program,
            hipDeviceptr_t devicePtr,
            const void* symbol,
            size_t* sizes,
            void** ptrs
        ) {
            char* rtcLog = 0;
            char* rtcCode = 0;
            char* rtcBitcode = 0;
            void* rangeBase = 0;
            size_t logSize = 0;
            size_t codeSize = 0;
            size_t bitcodeSize = 0;

            hipGetSymbolSize(&logSize, symbol);
            hiprtcGetProgramLogSize(program, &logSize);
            sizes[0] = logSize;

            hipMemGetAddressRange(&rangeBase, &codeSize, devicePtr);
            hiprtcGetCodeSize(program, &codeSize);
            sizes[1] = codeSize;

            hipGetSymbolSize(&bitcodeSize, symbol);
            hiprtcGetBitcodeSize(program, &bitcodeSize);
            sizes[2] = bitcodeSize;

            hipMemGetAddressRange((void**)&rtcLog, &logSize, devicePtr);
            hiprtcGetProgramLog(program, rtcLog);
            ptrs[0] = rtcLog;

            hipMemGetAddressRange((void**)&rtcCode, &codeSize, devicePtr);
            hiprtcGetCode(program, rtcCode);
            ptrs[1] = rtcCode;

            hipMemGetAddressRange((void**)&rtcBitcode, &bitcodeSize, devicePtr);
            hiprtcGetBitcode(program, rtcBitcode);
            ptrs[2] = rtcBitcode;

            if (hiprtcGetProgramLogSize(program, &logSize) == HIPRTC_SUCCESS) {
                sizes[3] = logSize;
            }
            if (hiprtcGetCodeSize(program, &codeSize) == HIPRTC_SUCCESS) {
                sizes[4] = codeSize;
            }
            if (hiprtcGetBitcodeSize(program, &bitcodeSize) == HIPRTC_SUCCESS) {
                sizes[5] = bitcodeSize;
            }
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "// HIPRTC get program log size: program: program, output: logSize"
            in result
        )
        assert "// HIPRTC get code size: program: program, output: codeSize" in result
        assert (
            "// HIPRTC get bitcode size: program: program, output: bitcodeSize"
            in result
        )
        assert (
            "sizes[0] = (/* HIP device query: " "rtc.program.log.size(program) */ 0);"
        ) in result
        assert (
            "sizes[1] = (/* HIP device query: " "rtc.program.code.size(program) */ 0);"
        ) in result
        assert (
            "sizes[2] = (/* HIP device query: "
            "rtc.program.bitcode.size(program) */ 0);"
        ) in result
        assert (
            "sizes[3] = (/* HIP device query: " "rtc.program.log.size(program) */ 0);"
        ) in result
        assert (
            "sizes[4] = (/* HIP device query: " "rtc.program.code.size(program) */ 0);"
        ) in result
        assert (
            "sizes[5] = (/* HIP device query: "
            "rtc.program.bitcode.size(program) */ 0);"
        ) in result
        assert "ptrs[0] = rtcLog;" in result
        assert "ptrs[1] = rtcCode;" in result
        assert "ptrs[2] = rtcBitcode;" in result
        assert "symbol.size(symbol)" not in result
        assert "memory.addressRange.size(devicePtr)" not in result
        assert "memory.addressRange.base(devicePtr)" not in result

    def test_hiprtc_version_outputs_replace_stale_metadata(self):
        code = """
        void queryRtcVersion(hipDeviceptr_t devicePtr, int* values) {
            int major = 0;
            int minor = 0;
            int statusMajor = 0;
            int statusMinor = 0;

            hipPointerGetAttribute(
                &major, hipPointerAttributeMemoryType, devicePtr
            );
            hipPointerGetAttribute(
                &minor, hipPointerAttributeDevicePointer, devicePtr
            );
            hiprtcVersion(&major, &minor);
            values[0] = major;
            values[1] = minor;

            hipPointerGetAttribute(
                &statusMajor, hipPointerAttributeMemoryType, devicePtr
            );
            hipPointerGetAttribute(
                &statusMinor, hipPointerAttributeDevicePointer, devicePtr
            );
            if (hiprtcVersion(&statusMajor, &statusMinor) == HIPRTC_SUCCESS) {
                values[2] = statusMajor;
                values[3] = statusMinor;
            }
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "// HIPRTC version: major output: major, minor output: minor" in result
        assert (
            "if (((/* HIPRTC version: major output: statusMajor, minor output: "
            "statusMinor */ HIPRTC_SUCCESS) == HIPRTC_SUCCESS))"
        ) in result
        assert "values[0] = (/* HIP device query: rtc.version.major */ 0);" in result
        assert "values[1] = (/* HIP device query: rtc.version.minor */ 0);" in result
        assert "values[2] = (/* HIP device query: rtc.version.major */ 0);" in result
        assert "values[3] = (/* HIP device query: rtc.version.minor */ 0);" in result
        assert "values[0] = (/* HIP device query: pointer.attribute" not in result
        assert "values[1] = (/* HIP device query: pointer.attribute" not in result
        assert "values[2] = (/* HIP device query: pointer.attribute" not in result
        assert "values[3] = (/* HIP device query: pointer.attribute" not in result
        assert "values[0] = major;" not in result
        assert "values[1] = minor;" not in result
        assert "values[2] = statusMajor;" not in result
        assert "values[3] = statusMinor;" not in result

    def test_hiprtc_raw_outputs_clear_stale_metadata(self):
        code = """
        void queryRtcRawOutputs(
            hipDeviceptr_t devicePtr,
            const char* source,
            const char** headers,
            const char** includeNames,
            hiprtcJIT_option jitOptions,
            void* optionValues,
            void** ptrs
        ) {
            hiprtcProgram program;
            hiprtcLinkState linkState;
            const char* loweredName = 0;
            size_t staleSize = 0;

            hipMemGetAddressRange((void**)&program, &staleSize, devicePtr);
            hiprtcCreateProgram(
                &program,
                source,
                "kernel.hip",
                0,
                headers,
                includeNames
            );
            ptrs[0] = program;

            hipMemGetAddressRange((void**)&loweredName, &staleSize, devicePtr);
            hiprtcGetLoweredName(program, "kernel", &loweredName);
            ptrs[1] = loweredName;

            hipMemGetAddressRange((void**)&linkState, &staleSize, devicePtr);
            hiprtcLinkCreate(1, &jitOptions, &optionValues, &linkState);
            ptrs[2] = linkState;

            hipMemGetAddressRange((void**)&program, &staleSize, devicePtr);
            hiprtcDestroyProgram(&program);
            ptrs[3] = program;

            hipMemGetAddressRange((void**)&program, &staleSize, devicePtr);
            if (hiprtcCreateProgram(&program, source, "status.hip", 0, headers, includeNames) == HIPRTC_SUCCESS) {
                ptrs[4] = program;
            }

            hipMemGetAddressRange((void**)&loweredName, &staleSize, devicePtr);
            if (hiprtcGetLoweredName(program, "status", &loweredName) == HIPRTC_SUCCESS) {
                ptrs[5] = loweredName;
            }

            hipMemGetAddressRange((void**)&linkState, &staleSize, devicePtr);
            if (hiprtcLinkCreate(1, &jitOptions, &optionValues, &linkState) == HIPRTC_SUCCESS) {
                ptrs[6] = linkState;
            }

            hipMemGetAddressRange((void**)&program, &staleSize, devicePtr);
            if (hiprtcDestroyProgram(&program) == HIPRTC_SUCCESS) {
                ptrs[7] = program;
            }
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "// HIPRTC create program: output: program, source: source, "
            'name: "kernel.hip"'
        ) in result
        assert (
            "// HIPRTC get lowered name: program: program, expression: "
            '"kernel", output: loweredName'
        ) in result
        assert (
            "// HIPRTC link create: options: 1, option keys: (&jitOptions), "
            "option values: (&optionValues), state output: linkState"
        ) in result
        assert "// HIPRTC destroy program: output: program" in result
        for index, name in [
            (0, "program"),
            (1, "loweredName"),
            (2, "linkState"),
            (3, "program"),
            (4, "program"),
            (5, "loweredName"),
            (6, "linkState"),
            (7, "program"),
        ]:
            assert f"ptrs[{index}] = {name};" in result
            assert f"ptrs[{index}] = (/* HIP device query:" not in result
        assert "memory.addressRange.base(devicePtr)" not in result
        assert "memory.addressRange.size(devicePtr)" not in result

    def test_hiprtc_array_member_outputs_clear_stale_metadata(self):
        code = """
        struct RtcOutputs {
            hiprtcProgram program;
            const char* loweredName;
            hiprtcLinkState linkState;
            void* linkedBinary;
            size_t linkedSize;
            size_t codeSize;
        };

        void queryRtcArrayMemberOutputs(
            hipDeviceptr_t devicePtr,
            const char* source,
            const char** headers,
            const char** includeNames,
            hiprtcJIT_option jitOptions,
            void* optionValues,
            hiprtcProgram* programs,
            const char** names,
            hiprtcLinkState* links,
            void** binaries,
            size_t* sizes,
            RtcOutputs* holder,
            void** ptrs,
            size_t* values
        ) {
            size_t staleSize = 0;

            hipMemGetAddressRange((void**)&programs, &staleSize, devicePtr);
            hiprtcCreateProgram(
                &programs[0],
                source,
                "kernel.hip",
                0,
                headers,
                includeNames
            );
            ptrs[0] = programs[0];

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hiprtcDestroyProgram(&holder->program);
            ptrs[1] = holder->program;

            hipMemGetAddressRange((void**)&names, &staleSize, devicePtr);
            hiprtcGetLoweredName(programs[0], "kernel", &names[0]);
            ptrs[2] = names[0];

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hiprtcGetLoweredName(programs[0], "member", &holder->loweredName);
            ptrs[3] = holder->loweredName;

            hipMemGetAddressRange((void**)&links, &staleSize, devicePtr);
            hiprtcLinkCreate(1, &jitOptions, &optionValues, &links[0]);
            ptrs[4] = links[0];

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hiprtcLinkCreate(1, &jitOptions, &optionValues, &holder->linkState);
            ptrs[5] = holder->linkState;

            hipMemGetAddressRange((void**)&binaries, &staleSize, devicePtr);
            hipMemGetAddressRange((void**)&sizes, &staleSize, devicePtr);
            hiprtcLinkComplete(links[0], &binaries[0], &sizes[0]);
            ptrs[6] = binaries[0];
            values[0] = sizes[0];

            hipMemGetAddressRange((void**)&sizes, &staleSize, devicePtr);
            hiprtcGetCodeSize(programs[0], &sizes[1]);
            values[1] = sizes[1];

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hiprtcGetCodeSize(programs[0], &holder->codeSize);
            values[2] = holder->codeSize;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        expected_snippets = [
            (
                "// HIPRTC create program: output: programs[0], source: source, "
                'name: "kernel.hip"'
            ),
            "// HIPRTC destroy program: output: holder->program",
            (
                "// HIPRTC get lowered name: program: programs[0], expression: "
                '"kernel", output: names[0]'
            ),
            (
                "// HIPRTC get lowered name: program: programs[0], expression: "
                '"member", output: holder->loweredName'
            ),
            (
                "// HIPRTC link create: options: 1, option keys: (&jitOptions), "
                "option values: (&optionValues), state output: links[0]"
            ),
            (
                "// HIPRTC link create: options: 1, option keys: (&jitOptions), "
                "option values: (&optionValues), state output: holder->linkState"
            ),
            (
                "// HIPRTC link complete: state: links[0], "
                "binary output: binaries[0], size output: sizes[0]"
            ),
            "// HIPRTC get code size: program: programs[0], output: sizes[1]",
            (
                "// HIPRTC get code size: program: programs[0], "
                "output: holder->codeSize"
            ),
        ]
        for snippet in expected_snippets:
            assert snippet in result
        for index in range(7):
            assert f"ptrs[{index}] = " in result
            assert f"ptrs[{index}] = (/* HIP device query:" not in result
        for index in range(3):
            assert f"values[{index}] = " in result
            assert f"values[{index}] = (/* HIP device query:" not in result
        assert "memory.addressRange.base(devicePtr)" not in result
        assert "memory.addressRange.size(devicePtr)" not in result

    def test_hip_module_global_size_output_metadata_replaces_symbol_size(self):
        code = """
        void queryModuleGlobals(
            hipModule_t module,
            const void* symbol,
            size_t* sizes,
            void** ptrs,
            textureReference** refs
        ) {
            hipDeviceptr_t globalPtr;
            size_t globalBytes = 0;
            textureReference* moduleRef;
            textureReference* symbolRef;
            hipGetSymbolSize(&globalBytes, symbol);
            hipModuleGetGlobal(&globalPtr, &globalBytes, module, "device_symbol");
            ptrs[0] = globalPtr;
            sizes[0] = globalBytes;
            hipModuleGetGlobal(&globalPtr, &globalBytes, module, "other_symbol");
            sizes[1] = globalBytes;
            hipError_t err =
                hipModuleGetGlobal(
                    &globalPtr,
                    &globalBytes,
                    module,
                    "status_symbol"
                );
            sizes[2] = globalBytes;
            hipModuleGetTexRef(&moduleRef, module, "tex");
            refs[0] = moduleRef;
            hipGetTextureReference(&symbolRef, symbol);
            refs[1] = symbolRef;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "// HIP module get global: pointer output: globalPtr, "
            'size output: globalBytes, module: module, name: "device_symbol"'
        ) in result
        assert "ptrs[0] = globalPtr;" in result
        assert (
            "sizes[0] = (/* HIP device query: "
            'module.global.size(module, "device_symbol") */ 0);'
        ) in result
        assert (
            "sizes[1] = (/* HIP device query: "
            'module.global.size(module, "other_symbol") */ 0);'
        ) in result
        assert "var err: hipError_t = hipSuccess;" in result
        assert (
            "sizes[2] = (/* HIP device query: "
            'module.global.size(module, "status_symbol") */ 0);'
        ) in result
        assert (
            "// HIP module get texture reference: output: moduleRef, "
            'module: module, name: "tex"'
        ) in result
        assert "refs[0] = moduleRef;" in result
        assert (
            "// HIP get texture reference: output: symbolRef, symbol: symbol" in result
        )
        assert "refs[1] = symbolRef;" in result
        assert (
            "sizes[0] = (/* HIP device query: symbol.size(symbol) */ 0);" not in result
        )
        assert "textureReference.moduleRef" not in result
        assert "textureReference.symbolRef" not in result

    def test_hip_texture_reference_expression_contexts_emit_status(self):
        code = """
        hipError_t acceptStatus(hipError_t status) {
            return status;
        }

        hipError_t textureReferenceExpressions(
            textureReference* texRef,
            hipArray_t array,
            hipMipmappedArray_t mipArray,
            void* devicePtr,
            hipChannelFormatDesc* desc,
            void* symbol,
            bool useMip
        ) {
            size_t offset;
            textureReference* symbolRef;
            bool boundLinear =
                hipBindTexture(&offset, texRef, devicePtr, desc, 256) == hipSuccess;
            bool bound2D =
                hipBindTexture2D(
                    &offset,
                    texRef,
                    devicePtr,
                    desc,
                    16,
                    8,
                    64
                ) == hipSuccess;
            bool gotReference =
                hipGetTextureReference(&symbolRef, symbol) == hipSuccess;
            bool aligned =
                hipGetTextureAlignmentOffset(&offset, texRef) == hipSuccess;
            if (hipBindTextureToArray(texRef, array, desc) != hipSuccess) {
                return hipUnbindTexture(texRef);
            }
            hipError_t selected = useMip ? hipBindTextureToMipmappedArray(texRef, mipArray, desc) : hipBindTexture(&offset, texRef, devicePtr, desc, 512);
            return acceptStatus(hipGetTextureAlignmentOffset(&offset, texRef));
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "var boundLinear: bool = ((/* HIP texture reference bind: "
            "offset output: offset, texture: texRef, pointer: devicePtr, "
            "desc: desc, bytes: 256 */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var bound2D: bool = ((/* HIP texture reference bind 2D: "
            "offset output: offset, texture: texRef, pointer: devicePtr, "
            "desc: desc, width: 16, height: 8, pitch: 64 */ hipSuccess) "
            "== hipSuccess);"
        ) in result
        assert (
            "var gotReference: bool = ((/* HIP get texture reference: "
            "output: symbolRef, symbol: symbol */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var aligned: bool = ((/* HIP texture alignment offset query: "
            "output: offset, texture: texRef */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "if (((/* HIP texture reference bind array: texture: texRef, "
            "array: array, desc: desc */ hipSuccess) != hipSuccess))"
        ) in result
        assert (
            "return (/* HIP texture reference unbind: texRef */ hipSuccess);" in result
        )
        assert (
            "var selected: hipError_t = (useMip ? "
            "(/* HIP texture reference bind mipmapped array: texture: texRef, "
            "mipmapped array: mipArray, desc: desc */ hipSuccess) : "
            "(/* HIP texture reference bind: offset output: offset, texture: "
            "texRef, pointer: devicePtr, desc: desc, bytes: 512 */ hipSuccess));"
        ) in result
        assert (
            "return acceptStatus((/* HIP texture alignment offset query: "
            "output: offset, texture: texRef */ hipSuccess));"
        ) in result

        for function_name in [
            "hipBindTexture",
            "hipBindTexture2D",
            "hipBindTextureToArray",
            "hipBindTextureToMipmappedArray",
            "hipGetTextureReference",
            "hipGetTextureAlignmentOffset",
            "hipUnbindTexture",
        ]:
            assert f"{function_name}(" not in result

    def test_hip_texture_reference_get_set_expression_contexts_emit_status(self):
        code = """
        hipError_t acceptStatus(hipError_t status) {
            return status;
        }

        hipError_t textureReferenceGetSetExpressions(
            textureReference* texRef,
            hipArray_t array,
            hipMipmappedArray_t mipArray,
            hipDeviceptr_t devicePtr,
            HIP_ARRAY_DESCRIPTOR* arrayDesc,
            float* borderColor,
            bool useMip
        ) {
            size_t byteOffset;
            hipDeviceptr_t address;
            hipTextureAddressMode addressMode;
            hipTextureFilterMode filterMode;
            unsigned int flags;
            hipArray_Format format;
            int channels;
            int maxAniso;
            float bias;
            float minClamp;
            float maxClamp;
            hipArray_t gotArray;
            hipMipmappedArray_t gotMipArray;
            bool gotAddress =
                hipTexRefGetAddress(&address, texRef) == hipSuccess;
            bool gotMode =
                hipTexRefGetAddressMode(&addressMode, texRef, 1) == hipSuccess;
            bool gotArrayStatus =
                hipTexRefGetArray(&gotArray, texRef) == hipSuccess;
            bool gotBorder =
                hipTexRefGetBorderColor(borderColor, texRef) == hipSuccess;
            bool gotFilter =
                hipTexRefGetFilterMode(&filterMode, texRef) == hipSuccess;
            bool gotFlags =
                hipTexRefGetFlags(&flags, texRef) == hipSuccess;
            if (hipTexRefGetFormat(&format, &channels, texRef) != hipSuccess) {
                return hipTexRefSetAddressMode(texRef, 0, addressMode);
            }
            hipError_t addressStatus =
                hipTexRefSetAddress(&byteOffset, texRef, devicePtr, 1024);
            bool address2D =
                hipTexRefSetAddress2D(
                    texRef,
                    arrayDesc,
                    devicePtr,
                    128
                ) == hipSuccess;
            bool setArray =
                hipTexRefSetArray(texRef, array, flags) == hipSuccess;
            bool setBorder =
                hipTexRefSetBorderColor(texRef, borderColor) == hipSuccess;
            bool setFilter =
                hipTexRefSetFilterMode(texRef, filterMode) == hipSuccess;
            bool setFlags =
                hipTexRefSetFlags(texRef, flags) == hipSuccess;
            bool setFormat =
                hipTexRefSetFormat(texRef, format, channels) == hipSuccess;
            bool setAniso =
                hipTexRefSetMaxAnisotropy(texRef, maxAniso) == hipSuccess;
            hipError_t mipFilter = useMip ? hipTexRefSetMipmapFilterMode(texRef, filterMode) : hipTexRefGetMipmapFilterMode(&filterMode, texRef);
            hipError_t mipBias = useMip ? hipTexRefSetMipmapLevelBias(texRef, bias) : hipTexRefGetMipmapLevelBias(&bias, texRef);
            hipError_t mipClamp = useMip ? hipTexRefSetMipmapLevelClamp(texRef, minClamp, maxClamp) : hipTexRefGetMipmapLevelClamp(&minClamp, &maxClamp, texRef);
            hipError_t mipArrayStatus = useMip ? hipTexRefSetMipmappedArray(texRef, mipArray, flags) : hipTexRefGetMipMappedArray(&gotMipArray, texRef);
            return acceptStatus(useMip ? hipTexRefGetMaxAnisotropy(&maxAniso, texRef) : hipTexRefSetAddress(&byteOffset, texRef, devicePtr, 2048));
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        expected_snippets = [
            (
                "var gotAddress: bool = ((/* HIP texture reference get address: "
                "output: address, texture: texRef */ hipSuccess) == hipSuccess);"
            ),
            (
                "var gotMode: bool = ((/* HIP texture reference get address mode: "
                "output: addressMode, texture: texRef, dim: 1 */ hipSuccess) "
                "== hipSuccess);"
            ),
            (
                "var gotArrayStatus: bool = ((/* HIP texture reference get array: "
                "output: gotArray, texture: texRef */ hipSuccess) == hipSuccess);"
            ),
            (
                "var gotBorder: bool = ((/* HIP texture reference get border color: "
                "output: borderColor, texture: texRef */ hipSuccess) == hipSuccess);"
            ),
            (
                "var gotFilter: bool = ((/* HIP texture reference get filter mode: "
                "output: filterMode, texture: texRef */ hipSuccess) == hipSuccess);"
            ),
            (
                "var gotFlags: bool = ((/* HIP texture reference get flags: "
                "output: flags, texture: texRef */ hipSuccess) == hipSuccess);"
            ),
            (
                "if (((/* HIP texture reference get format: format output: format, "
                "channels output: channels, texture: texRef */ hipSuccess) "
                "!= hipSuccess))"
            ),
            (
                "return (/* HIP texture reference set address mode: "
                "texture: texRef, dim: 0, mode: addressMode */ hipSuccess);"
            ),
            (
                "// HIP texture reference set address: offset output: byteOffset, "
                "texture: texRef, pointer: devicePtr, bytes: 1024"
            ),
            "var addressStatus: hipError_t = hipSuccess;",
            (
                "var address2D: bool = ((/* HIP texture reference set address 2D: "
                "texture: texRef, desc: arrayDesc, pointer: devicePtr, pitch: 128 */ "
                "hipSuccess) == hipSuccess);"
            ),
            (
                "var setArray: bool = ((/* HIP texture reference set array: "
                "texture: texRef, array: array, flags: flags */ hipSuccess) "
                "== hipSuccess);"
            ),
            (
                "var setBorder: bool = ((/* HIP texture reference set border color: "
                "texture: texRef, color: borderColor */ hipSuccess) == hipSuccess);"
            ),
            (
                "var setFilter: bool = ((/* HIP texture reference set filter mode: "
                "texture: texRef, mode: filterMode */ hipSuccess) == hipSuccess);"
            ),
            (
                "var setFlags: bool = ((/* HIP texture reference set flags: "
                "texture: texRef, flags: flags */ hipSuccess) == hipSuccess);"
            ),
            (
                "var setFormat: bool = ((/* HIP texture reference set format: "
                "texture: texRef, format: format, components: channels */ hipSuccess) "
                "== hipSuccess);"
            ),
            (
                "var setAniso: bool = ((/* HIP texture reference set max anisotropy: "
                "texture: texRef, value: maxAniso */ hipSuccess) == hipSuccess);"
            ),
            (
                "var mipFilter: hipError_t = (useMip ? "
                "(/* HIP texture reference set mipmap filter mode: texture: texRef, "
                "mode: filterMode */ hipSuccess) : "
                "(/* HIP texture reference get mipmap filter mode: "
                "output: filterMode, texture: texRef */ hipSuccess));"
            ),
            (
                "var mipBias: hipError_t = (useMip ? "
                "(/* HIP texture reference set mipmap level bias: texture: texRef, "
                "bias: bias */ hipSuccess) : "
                "(/* HIP texture reference get mipmap level bias: output: bias, "
                "texture: texRef */ hipSuccess));"
            ),
            (
                "var mipClamp: hipError_t = (useMip ? "
                "(/* HIP texture reference set mipmap level clamp: texture: texRef, "
                "min: minClamp, max: maxClamp */ hipSuccess) : "
                "(/* HIP texture reference get mipmap level clamp: min output: "
                "minClamp, max output: maxClamp, texture: texRef */ hipSuccess));"
            ),
            (
                "var mipArrayStatus: hipError_t = (useMip ? "
                "(/* HIP texture reference set mipmapped array: texture: texRef, "
                "mipmapped array: mipArray, flags: flags */ hipSuccess) : "
                "(/* HIP texture reference get mipmapped array: output: "
                "gotMipArray, texture: texRef */ hipSuccess));"
            ),
            (
                "return acceptStatus((useMip ? "
                "(/* HIP texture reference get max anisotropy: output: maxAniso, "
                "texture: texRef */ hipSuccess) : "
                "(/* HIP texture reference set address: offset output: byteOffset, "
                "texture: texRef, pointer: devicePtr, bytes: 2048 */ hipSuccess)));"
            ),
        ]
        for snippet in expected_snippets:
            assert snippet in result

        for function_name in [
            "hipTexRefGetAddress",
            "hipTexRefGetAddressMode",
            "hipTexRefGetArray",
            "hipTexRefGetBorderColor",
            "hipTexRefGetFilterMode",
            "hipTexRefGetFlags",
            "hipTexRefGetFormat",
            "hipTexRefGetMaxAnisotropy",
            "hipTexRefGetMipmapFilterMode",
            "hipTexRefGetMipmapLevelBias",
            "hipTexRefGetMipmapLevelClamp",
            "hipTexRefGetMipMappedArray",
            "hipTexRefSetAddress",
            "hipTexRefSetAddress2D",
            "hipTexRefSetAddressMode",
            "hipTexRefSetArray",
            "hipTexRefSetBorderColor",
            "hipTexRefSetFilterMode",
            "hipTexRefSetFlags",
            "hipTexRefSetFormat",
            "hipTexRefSetMaxAnisotropy",
            "hipTexRefSetMipmapFilterMode",
            "hipTexRefSetMipmapLevelBias",
            "hipTexRefSetMipmapLevelClamp",
            "hipTexRefSetMipmappedArray",
        ]:
            assert f"{function_name}(" not in result

    def test_hip_texture_reference_output_reads_emit_metadata_expressions(self):
        code = """
        void queryTextureReference(
            textureReference* texRef,
            int* ints,
            unsigned int* flagsOut,
            float* floats,
            size_t* sizes
        ) {
            size_t alignment = 0;
            size_t statusAlignment = 0;
            hipTextureAddressMode addressMode;
            hipTextureFilterMode filterMode;
            hipTextureFilterMode mipFilterMode;
            unsigned int flags = 0;
            unsigned int statusFlags = 0;
            int maxAniso = 0;
            float mipBias = 0.0f;
            hipArray_Format format;
            int channels = 0;
            float minClamp = 0.0f;
            float maxClamp = 0.0f;
            float statusMinClamp = 0.0f;
            float statusMaxClamp = 0.0f;
            hipGetTextureAlignmentOffset(&alignment, texRef);
            sizes[0] = alignment;
            alignment = 4;
            size_t manualAlignment = alignment;
            hipTexRefGetAddressMode(&addressMode, texRef, 1);
            ints[0] = addressMode;
            addressMode = hipAddressModeClamp;
            hipTextureAddressMode manualAddressMode = addressMode;
            hipTexRefGetFilterMode(&filterMode, texRef);
            ints[1] = filterMode;
            hipTexRefGetFlags(&flags, texRef);
            flagsOut[0] = flags;
            flags = 7;
            unsigned int manualFlags = flags;
            hipTexRefGetMaxAnisotropy(&maxAniso, texRef);
            ints[2] = maxAniso;
            hipTexRefGetMipmapFilterMode(&mipFilterMode, texRef);
            ints[3] = mipFilterMode;
            hipTexRefGetMipmapLevelBias(&mipBias, texRef);
            floats[0] = mipBias;
            hipTexRefGetFormat(&format, &channels, texRef);
            ints[4] = format;
            ints[5] = channels;
            hipTexRefGetMipmapLevelClamp(&minClamp, &maxClamp, texRef);
            floats[1] = minClamp;
            floats[2] = maxClamp;
            hipError_t errAlignment =
                hipGetTextureAlignmentOffset(&statusAlignment, texRef);
            sizes[1] = statusAlignment;
            hipError_t errFlags = hipTexRefGetFlags(&statusFlags, texRef);
            flagsOut[1] = statusFlags;
            hipError_t errClamp =
                hipTexRefGetMipmapLevelClamp(
                    &statusMinClamp,
                    &statusMaxClamp,
                    texRef
                );
            floats[3] = statusMinClamp;
            floats[4] = statusMaxClamp;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "sizes[0] = "
            "(/* HIP device query: textureReference.alignmentOffset(texRef) */ 0);"
            in result
        )
        assert "alignment = 4;" in result
        assert "var manualAlignment: u64 = alignment;" in result
        assert (
            "ints[0] = (/* HIP device query: "
            "textureReference.addressMode(texRef, 1) */ 0);"
        ) in result
        assert "var manualAddressMode: hipTextureAddressMode = addressMode;" in result
        assert (
            "ints[1] = (/* HIP device query: "
            "textureReference.filterMode(texRef) */ 0);"
        ) in result
        assert (
            "flagsOut[0] = (/* HIP device query: "
            "textureReference.flags(texRef) */ 0);"
        ) in result
        assert "flags = 7;" in result
        assert "var manualFlags: u32 = flags;" in result
        assert (
            "ints[2] = (/* HIP device query: "
            "textureReference.maxAnisotropy(texRef) */ 0);"
        ) in result
        assert (
            "ints[3] = (/* HIP device query: "
            "textureReference.mipmapFilterMode(texRef) */ 0);"
        ) in result
        assert (
            "floats[0] = (/* HIP device query: "
            "textureReference.mipmapLevelBias(texRef) */ 0);"
        ) in result
        assert (
            "ints[4] = (/* HIP device query: " "textureReference.format(texRef) */ 0);"
        ) in result
        assert (
            "ints[5] = (/* HIP device query: "
            "textureReference.channelCount(texRef) */ 0);"
        ) in result
        assert (
            "floats[1] = (/* HIP device query: "
            "textureReference.mipmapLevelClamp.min(texRef) */ 0);"
        ) in result
        assert (
            "floats[2] = (/* HIP device query: "
            "textureReference.mipmapLevelClamp.max(texRef) */ 0);"
        ) in result
        assert "var errAlignment: hipError_t = hipSuccess;" in result
        assert (
            "sizes[1] = "
            "(/* HIP device query: textureReference.alignmentOffset(texRef) */ 0);"
            in result
        )
        assert "var errFlags: hipError_t = hipSuccess;" in result
        assert (
            "flagsOut[1] = (/* HIP device query: "
            "textureReference.flags(texRef) */ 0);"
        ) in result
        assert "var errClamp: hipError_t = hipSuccess;" in result
        assert (
            "floats[3] = (/* HIP device query: "
            "textureReference.mipmapLevelClamp.min(texRef) */ 0);"
        ) in result
        assert (
            "floats[4] = (/* HIP device query: "
            "textureReference.mipmapLevelClamp.max(texRef) */ 0);"
        ) in result
        assert "sizes[0] = alignment;" not in result
        assert "ints[0] = addressMode;" not in result
        assert "ints[1] = filterMode;" not in result
        assert "flagsOut[0] = flags;" not in result
        assert "ints[2] = maxAniso;" not in result
        assert "ints[3] = mipFilterMode;" not in result
        assert "floats[0] = mipBias;" not in result
        assert "ints[4] = format;" not in result
        assert "ints[5] = channels;" not in result
        assert "floats[1] = minClamp;" not in result
        assert "floats[2] = maxClamp;" not in result
        assert "sizes[1] = statusAlignment;" not in result
        assert "flagsOut[1] = statusFlags;" not in result
        assert "floats[3] = statusMinClamp;" not in result
        assert "floats[4] = statusMaxClamp;" not in result
        assert "var manualAlignment: u64 = (/* HIP device query:" not in result
        assert (
            "var manualAddressMode: hipTextureAddressMode = (/* HIP device query:"
            not in result
        )
        assert "var manualFlags: u32 = (/* HIP device query:" not in result

    def test_hip_texture_reference_pointer_outputs_and_border_color_metadata(self):
        code = """
        void queryTextureReferencePointerOutputs(
            textureReference* texRef,
            float* borderColor,
            size_t* sizes,
            void** ptrs,
            hipArray_t* arrays,
            hipMipmappedArray_t* mipmaps,
            float* floats
        ) {
            size_t alignment = 0;
            hipDeviceptr_t address;
            hipArray_t array;
            hipMipmappedArray_t mipmap;
            int index = 1;
            hipGetTextureAlignmentOffset(&alignment, texRef);
            hipTexRefGetAddress(&alignment, texRef);
            sizes[0] = alignment;
            hipGetTextureAlignmentOffset(&alignment, texRef);
            sizes[1] = alignment;
            hipTexRefGetAddress(&address, texRef);
            ptrs[0] = address;
            hipTexRefGetArray(&array, texRef);
            arrays[0] = array;
            hipTexRefGetMipMappedArray(&mipmap, texRef);
            mipmaps[0] = mipmap;
            hipTexRefGetBorderColor(borderColor, texRef);
            floats[0] = borderColor[0];
            floats[1] = borderColor[3];
            floats[2] = borderColor[index];
            borderColor[0] = 1.0f;
            floats[3] = borderColor[0];
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "// HIP texture reference get address: output: alignment, texture: texRef"
            in result
        )
        assert "sizes[0] = alignment;" in result
        assert (
            "sizes[0] = "
            "(/* HIP device query: textureReference.alignmentOffset(texRef) */ 0);"
            not in result
        )
        assert (
            "sizes[1] = "
            "(/* HIP device query: textureReference.alignmentOffset(texRef) */ 0);"
            in result
        )
        assert "ptrs[0] = address;" in result
        assert "arrays[0] = array;" in result
        assert "mipmaps[0] = mipmap;" in result
        assert (
            "floats[0] = (/* HIP device query: "
            "textureReference.borderColor[0](texRef) */ 0);"
        ) in result
        assert (
            "floats[1] = (/* HIP device query: "
            "textureReference.borderColor[3](texRef) */ 0);"
        ) in result
        assert "floats[2] = borderColor[index];" in result
        assert "borderColor[0] = 1.0f;" in result
        assert "floats[3] = borderColor[0];" in result
        assert "textureReference.address(texRef)" not in result
        assert "textureReference.array(texRef)" not in result
        assert "textureReference.mipmappedArray(texRef)" not in result

    def test_hip_texture_reference_array_outputs_clear_stale_metadata(self):
        code = """
        void queryTextureReferenceArrayOutputs(
            hipDeviceptr_t devicePtr,
            textureReference* texRef,
            hipChannelFormatDesc* desc,
            size_t* sizes,
            hipTextureAddressMode* addressModes,
            hipTextureFilterMode* filterModes,
            unsigned int* flagsOut,
            int* ints,
            float* floats,
            hipArray_Format* formats
        ) {
            size_t staleSize = 0;

            hipMemGetAddressRange((void**)&sizes, &staleSize, devicePtr);
            hipGetTextureAlignmentOffset(&sizes[0], texRef);
            sizes[2] = sizes[0];

            hipMemGetAddressRange((void**)&sizes, &staleSize, devicePtr);
            hipBindTexture(&sizes[1], texRef, devicePtr, desc, 256);
            sizes[3] = sizes[1];

            hipMemGetAddressRange((void**)&sizes, &staleSize, devicePtr);
            hipTexRefSetAddress(&sizes[4], texRef, devicePtr, 512);
            sizes[5] = sizes[4];

            hipMemGetAddressRange((void**)&addressModes, &staleSize, devicePtr);
            hipTexRefGetAddressMode(&addressModes[0], texRef, 1);
            addressModes[1] = addressModes[0];

            hipMemGetAddressRange((void**)&filterModes, &staleSize, devicePtr);
            hipTexRefGetFilterMode(&filterModes[0], texRef);
            filterModes[1] = filterModes[0];

            hipMemGetAddressRange((void**)&flagsOut, &staleSize, devicePtr);
            hipTexRefGetFlags(&flagsOut[0], texRef);
            flagsOut[1] = flagsOut[0];

            hipMemGetAddressRange((void**)&ints, &staleSize, devicePtr);
            hipTexRefGetMaxAnisotropy(&ints[0], texRef);
            ints[1] = ints[0];

            hipMemGetAddressRange((void**)&floats, &staleSize, devicePtr);
            hipTexRefGetMipmapLevelBias(&floats[0], texRef);
            floats[1] = floats[0];

            hipMemGetAddressRange((void**)&formats, &staleSize, devicePtr);
            hipMemGetAddressRange((void**)&ints, &staleSize, devicePtr);
            hipTexRefGetFormat(&formats[0], &ints[2], texRef);
            formats[1] = formats[0];
            ints[3] = ints[2];

            hipMemGetAddressRange((void**)&floats, &staleSize, devicePtr);
            hipTexRefGetMipmapLevelClamp(&floats[2], &floats[3], texRef);
            floats[4] = floats[2];
            floats[5] = floats[3];
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        expected_comment_snippets = [
            "HIP texture alignment offset query: output: sizes[0], texture: texRef",
            (
                "HIP texture reference bind: offset output: sizes[1], "
                "texture: texRef, pointer: devicePtr, desc: desc, bytes: 256"
            ),
            (
                "HIP texture reference set address: offset output: sizes[4], "
                "texture: texRef, pointer: devicePtr, bytes: 512"
            ),
            (
                "HIP texture reference get address mode: output: addressModes[0], "
                "texture: texRef, dim: 1"
            ),
            (
                "HIP texture reference get filter mode: output: filterModes[0], "
                "texture: texRef"
            ),
            "HIP texture reference get flags: output: flagsOut[0], texture: texRef",
            (
                "HIP texture reference get max anisotropy: output: ints[0], "
                "texture: texRef"
            ),
            (
                "HIP texture reference get mipmap level bias: output: floats[0], "
                "texture: texRef"
            ),
            (
                "HIP texture reference get format: format output: formats[0], "
                "channels output: ints[2], texture: texRef"
            ),
            (
                "HIP texture reference get mipmap level clamp: min output: "
                "floats[2], max output: floats[3], texture: texRef"
            ),
        ]
        for snippet in expected_comment_snippets:
            assert snippet in result
        for assignment in [
            "sizes[2] = sizes[0];",
            "sizes[3] = sizes[1];",
            "sizes[5] = sizes[4];",
            "addressModes[1] = addressModes[0];",
            "filterModes[1] = filterModes[0];",
            "flagsOut[1] = flagsOut[0];",
            "ints[1] = ints[0];",
            "floats[1] = floats[0];",
            "formats[1] = formats[0];",
            "ints[3] = ints[2];",
            "floats[4] = floats[2];",
            "floats[5] = floats[3];",
        ]:
            assert assignment in result
        assert "memory.addressRange.base(devicePtr)" not in result
        assert "memory.addressRange.size(devicePtr)" not in result

    def test_hip_texture_reference_member_outputs_clear_stale_metadata(self):
        code = """
        struct TextureRefOutputs {
            size_t alignment;
            size_t offset;
            hipTextureAddressMode addressMode;
            hipTextureFilterMode filterMode;
            unsigned int flags;
            int maxAniso;
            float mipBias;
            hipArray_Format format;
            int channels;
            float minClamp;
            float maxClamp;
        };

        void queryTextureReferenceMemberOutputs(
            hipDeviceptr_t devicePtr,
            textureReference* texRef,
            hipChannelFormatDesc* desc,
            TextureRefOutputs* holder,
            size_t* sizes,
            int* ints,
            float* floats,
            unsigned int* flagsOut
        ) {
            size_t staleSize = 0;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipGetTextureAlignmentOffset(&holder->alignment, texRef);
            sizes[0] = holder->alignment;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipBindTexture(&holder->offset, texRef, devicePtr, desc, 256);
            sizes[1] = holder->offset;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipTexRefSetAddress(&holder->offset, texRef, devicePtr, 512);
            sizes[2] = holder->offset;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipTexRefGetAddressMode(&holder->addressMode, texRef, 1);
            ints[0] = holder->addressMode;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipTexRefGetFilterMode(&holder->filterMode, texRef);
            ints[1] = holder->filterMode;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipTexRefGetFlags(&holder->flags, texRef);
            flagsOut[0] = holder->flags;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipTexRefGetMaxAnisotropy(&holder->maxAniso, texRef);
            ints[2] = holder->maxAniso;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipTexRefGetMipmapLevelBias(&holder->mipBias, texRef);
            floats[0] = holder->mipBias;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipTexRefGetFormat(&holder->format, &holder->channels, texRef);
            ints[3] = holder->format;
            ints[4] = holder->channels;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipTexRefGetMipmapLevelClamp(&holder->minClamp, &holder->maxClamp, texRef);
            floats[1] = holder->minClamp;
            floats[2] = holder->maxClamp;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        expected_comment_snippets = [
            (
                "HIP texture alignment offset query: output: holder->alignment, "
                "texture: texRef"
            ),
            (
                "HIP texture reference bind: offset output: holder->offset, "
                "texture: texRef, pointer: devicePtr, desc: desc, bytes: 256"
            ),
            (
                "HIP texture reference set address: offset output: holder->offset, "
                "texture: texRef, pointer: devicePtr, bytes: 512"
            ),
            (
                "HIP texture reference get address mode: output: holder->addressMode, "
                "texture: texRef, dim: 1"
            ),
            (
                "HIP texture reference get filter mode: output: holder->filterMode, "
                "texture: texRef"
            ),
            "HIP texture reference get flags: output: holder->flags, texture: texRef",
            (
                "HIP texture reference get max anisotropy: output: holder->maxAniso, "
                "texture: texRef"
            ),
            (
                "HIP texture reference get mipmap level bias: "
                "output: holder->mipBias, texture: texRef"
            ),
            (
                "HIP texture reference get format: format output: holder->format, "
                "channels output: holder->channels, texture: texRef"
            ),
            (
                "HIP texture reference get mipmap level clamp: "
                "min output: holder->minClamp, max output: holder->maxClamp, "
                "texture: texRef"
            ),
        ]
        for snippet in expected_comment_snippets:
            assert snippet in result
        for index, expression in [
            (0, "holder->alignment"),
            (1, "holder->offset"),
            (2, "holder->offset"),
        ]:
            assert f"sizes[{index}] = {expression};" in result
            assert f"sizes[{index}] = (/* HIP device query:" not in result
        for index, expression in [
            (0, "holder->addressMode"),
            (1, "holder->filterMode"),
            (2, "holder->maxAniso"),
            (3, "holder->format"),
            (4, "holder->channels"),
        ]:
            assert f"ints[{index}] = {expression};" in result
            assert f"ints[{index}] = (/* HIP device query:" not in result
        assert "flagsOut[0] = holder->flags;" in result
        assert "flagsOut[0] = (/* HIP device query:" not in result
        for index, expression in [
            (0, "holder->mipBias"),
            (1, "holder->minClamp"),
            (2, "holder->maxClamp"),
        ]:
            assert f"floats[{index}] = {expression};" in result
            assert f"floats[{index}] = (/* HIP device query:" not in result
        assert "memory.addressRange.base(devicePtr)" not in result
        assert "memory.addressRange.size(devicePtr)" not in result

    def test_hip_runtime_callback_activity_expression_conversion(self):
        code = """
        void inspect(hipFunction_t function, hipStream_t stream, void* hostFunction) {
            const char* apiName = hipApiName(1);
            const char* kernelName = hipKernelNameRef(function);
            const char* pointerKernelName =
                hipKernelNameRefByPtr(hostFunction, stream);
            int streamDevice = hipGetStreamDeviceId(stream);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert 'var apiName: ptr<i8> = /* HIP API name: 1 */ "";' in result
        assert (
            'var kernelName: ptr<i8> = /* HIP kernel name for function: function */ "";'
            in result
        )
        assert (
            "var pointerKernelName: ptr<i8> = /* HIP kernel name for host function: "
            'hostFunction, stream: stream */ "";'
        ) in result
        assert "var streamDevice: i32 = /* HIP stream device id: stream */ 0;" in result

        for function_name in [
            "hipApiName",
            "hipKernelNameRef",
            "hipKernelNameRefByPtr",
            "hipGetStreamDeviceId",
        ]:
            assert f"{function_name}(" not in result

    def test_hip_runtime_callback_activity_nested_expressions_convert(self):
        code = """
        const char* chooseName(const char* a, const char* b, bool useA) {
            return useA ? a : b;
        }

        int addOne(int value) {
            return value + 1;
        }

        void inspectNested(
            hipFunction_t function,
            hipStream_t stream,
            void* hostFunction,
            bool preferApi,
            int apiId,
            int expectedDevice
        ) {
            const char* selected =
                preferApi ? hipApiName(apiId) : hipKernelNameRef(function);
            const char* forwarded =
                chooseName(
                    hipKernelNameRef(function),
                    hipKernelNameRefByPtr(hostFunction, stream),
                    preferApi
                );
            bool streamMatches = hipGetStreamDeviceId(stream) == expectedDevice;
            int streamPlusOne = addOne(hipGetStreamDeviceId(stream));
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "var selected: ptr<i8> = (preferApi ? /* HIP API name: apiId */ "
            '"" : /* HIP kernel name for function: function */ "");'
        ) in result
        assert (
            "var forwarded: ptr<i8> = chooseName(/* HIP kernel name for "
            'function: function */ "", /* HIP kernel name for host function: '
            'hostFunction, stream: stream */ "", preferApi);'
        ) in result
        assert (
            "var streamMatches: bool = (/* HIP stream device id: stream */ "
            "0 == expectedDevice);"
        ) in result
        assert (
            "var streamPlusOne: i32 = addOne(/* HIP stream device id: stream */ 0);"
            in result
        )

        for function_name in [
            "hipApiName",
            "hipKernelNameRef",
            "hipKernelNameRefByPtr",
            "hipGetStreamDeviceId",
        ]:
            assert f"{function_name}(" not in result

    def test_hip_runtime_driver_context_api_conversion(self):
        code = """
        void configure_context(int ordinal) {
            hipDevice_t device;
            hipDevice_t peerDevice;
            hipCtx_t ctx;
            hipCtx_t current;
            int driverVersion = 0;
            int runtimeVersion = 0;
            int canAccess = 0;
            int p2pAttribute = 0;
            int active = 0;
            unsigned int flags = 0;
            unsigned int apiVersion = 0;
            unsigned int linkType = 0;
            unsigned int hopCount = 0;
            hipFuncCache_t cacheConfig;
            hipSharedMemConfig sharedConfig;

            hipInit(0);
            hipDriverGetVersion(&driverVersion);
            hipRuntimeGetVersion(&runtimeVersion);
            hipDeviceGet(&device, ordinal);
            hipDeviceGet(&peerDevice, 1);
            hipDeviceCanAccessPeer(&canAccess, device, peerDevice);
            hipDeviceGetP2PAttribute(
                &p2pAttribute, hipDevP2PAttrPerformanceRank, device, peerDevice
            );
            hipDeviceEnablePeerAccess(peerDevice, 0);
            hipDeviceDisablePeerAccess(peerDevice);
            hipExtGetLinkTypeAndHopCount(device, peerDevice, &linkType, &hopCount);
            hipCtxCreate(&ctx, 0, device);
            hipCtxPushCurrent(ctx);
            hipCtxGetCurrent(&current);
            hipCtxSetCurrent(current);
            hipCtxGetDevice(&device);
            hipCtxGetApiVersion(ctx, &apiVersion);
            hipCtxGetCacheConfig(&cacheConfig);
            hipCtxSetCacheConfig(hipFuncCachePreferShared);
            hipCtxGetSharedMemConfig(&sharedConfig);
            hipCtxSetSharedMemConfig(hipSharedMemBankSizeEightByte);
            hipCtxGetFlags(&flags);
            hipCtxSynchronize();
            hipCtxPopCurrent(&current);
            hipCtxDestroy(ctx);
            hipDevicePrimaryCtxRetain(&ctx, device);
            hipDevicePrimaryCtxSetFlags(device, flags);
            hipDevicePrimaryCtxGetState(device, &flags, &active);
            hipDevicePrimaryCtxRelease(device);
            hipDevicePrimaryCtxReset(device);
            hipError_t err = hipDeviceGet(&device, ordinal);
            err = hipDeviceGetP2PAttribute(
                &p2pAttribute, hipDevP2PAttrPerformanceRank, device, peerDevice
            );
            err = hipExtGetLinkTypeAndHopCount(
                device, peerDevice, &linkType, &hopCount
            );
            err = hipCtxSynchronize();
            err = hipDevicePrimaryCtxGetState(device, &flags, &active);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "// HIP initialize runtime: flags: 0" in result
        assert "// HIP get driver version: output: driverVersion" in result
        assert "// HIP get runtime version: output: runtimeVersion" in result
        assert (
            result.count("// HIP get device handle: output: device, ordinal: ordinal")
            == 2
        )
        assert "// HIP get device handle: output: peerDevice, ordinal: 1" in result
        assert (
            "// HIP device can access peer: output: canAccess, device: device, "
            "peer device: peerDevice"
        ) in result
        assert (
            result.count(
                "// HIP get P2P attribute: output: p2pAttribute, "
                "attribute: hipDevP2PAttrPerformanceRank, source device: device, "
                "destination device: peerDevice"
            )
            == 2
        )
        assert "// HIP enable peer access: peer device: peerDevice, flags: 0" in result
        assert "// HIP disable peer access: peer device: peerDevice" in result
        assert (
            result.count(
                "// HIP get link type and hop count: device 1: device, "
                "device 2: peerDevice, link type output: linkType, "
                "hop count output: hopCount"
            )
            == 2
        )
        assert "// HIP context create: output: ctx, flags: 0, device: device" in result
        assert "// HIP context push current: ctx" in result
        assert "// HIP context get current: output: current" in result
        assert "// HIP context set current: current" in result
        assert "// HIP context get device: output: device" in result
        assert (
            "// HIP context get API version: context: ctx, output: apiVersion" in result
        )
        assert "// HIP context get cache config: output: cacheConfig" in result
        assert "// HIP context set cache config: hipFuncCachePreferShared" in result
        assert "// HIP context get shared memory config: output: sharedConfig" in result
        assert (
            "// HIP context set shared memory config: hipSharedMemBankSizeEightByte"
            in result
        )
        assert "// HIP context get flags: output: flags" in result
        assert result.count("// HIP context synchronize") == 2
        assert "// HIP context pop current: output: current" in result
        assert "// HIP context destroy: ctx" in result
        assert "// HIP primary context retain: output: ctx, device: device" in result
        assert (
            "// HIP primary context set flags: device: device, flags: flags" in result
        )
        assert (
            result.count(
                "// HIP primary context get state: device: device, "
                "flags output: flags, active output: active"
            )
            == 2
        )
        assert "// HIP primary context release: device: device" in result
        assert "// HIP primary context reset: device: device" in result
        assert "var err: hipError_t = hipSuccess;" in result
        assert "err = hipSuccess;" in result

        for function_name in [
            "hipInit",
            "hipDriverGetVersion",
            "hipRuntimeGetVersion",
            "hipDeviceGet",
            "hipDeviceCanAccessPeer",
            "hipDeviceGetP2PAttribute",
            "hipDeviceEnablePeerAccess",
            "hipDeviceDisablePeerAccess",
            "hipExtGetLinkTypeAndHopCount",
            "hipCtxCreate",
            "hipCtxDestroy",
            "hipCtxPopCurrent",
            "hipCtxPushCurrent",
            "hipCtxSetCurrent",
            "hipCtxGetCurrent",
            "hipCtxGetDevice",
            "hipCtxGetApiVersion",
            "hipCtxGetCacheConfig",
            "hipCtxSetCacheConfig",
            "hipCtxGetSharedMemConfig",
            "hipCtxSetSharedMemConfig",
            "hipCtxGetFlags",
            "hipCtxSynchronize",
            "hipDevicePrimaryCtxRetain",
            "hipDevicePrimaryCtxRelease",
            "hipDevicePrimaryCtxReset",
            "hipDevicePrimaryCtxSetFlags",
            "hipDevicePrimaryCtxGetState",
        ]:
            assert f"{function_name}(" not in result

    def test_hip_driver_device_context_expression_contexts_emit_status(self):
        code = """
        hipError_t driverDeviceContextExpressions(int ordinal, bool reuse) {
            hipDevice_t device;
            hipDevice_t peerDevice;
            hipCtx_t ctx;
            hipCtx_t current;
            int driverVersion = 0;
            int runtimeVersion = 0;
            int currentDevice = 0;
            int deviceCount = 0;
            int validDevices[2];
            int canAccess = 0;
            int p2pAttribute = 0;
            int attr = 0;
            int major = 0;
            int minor = 0;
            int active = 0;
            unsigned int apiVersion = 0;
            unsigned int flags = 0;
            unsigned int linkType = 0;
            unsigned int hopCount = 0;
            unsigned long long procFlags = 0ull;
            size_t total = 0;
            size_t limitValue = 0;
            char deviceName[64];
            char pciBusId[32];
            void* proc;
            hipUUID uuid;
            hipDeviceProp_t props;
            hipFuncCache_t cacheConfig;
            hipFuncCache_t deviceCacheConfig;
            hipSharedMemConfig sharedConfig;
            hipSharedMemConfig deviceSharedConfig;
            hipDriverProcAddressQueryResult queryStatus;

            bool initialized = hipInit(0) == hipSuccess;
            bool driverVersioned = hipDriverGetVersion(&driverVersion) == hipSuccess;
            bool runtimeVersioned = hipRuntimeGetVersion(&runtimeVersion) == hipSuccess;
            bool currentReady = hipGetDevice(&currentDevice) == hipSuccess;
            bool countReady = hipGetDeviceCount(&deviceCount) == hipSuccess;
            bool deviceSelected = hipSetDevice(ordinal) == hipSuccess;
            bool validSet = hipSetValidDevices(validDevices, 2) == hipSuccess;
            bool gotDevice = hipDeviceGet(&device, ordinal) == hipSuccess;
            bool gotPeer = hipDeviceGet(&peerDevice, 1) == hipSuccess;
            bool propsReady = hipGetDeviceProperties(&props, device) == hipSuccess;
            bool attrReady =
                hipDeviceGetAttribute(
                    &attr,
                    hipDeviceAttributeMaxThreadsPerBlock,
                    device
                ) == hipSuccess;
            bool nameReady = hipDeviceGetName(deviceName, 64, device) == hipSuccess;
            bool uuidReady = hipDeviceGetUuid(&uuid, device) == hipSuccess;
            bool totalReady = hipDeviceTotalMem(&total, device) == hipSuccess;
            bool capabilityReady =
                hipDeviceComputeCapability(&major, &minor, device) == hipSuccess;
            bool chosen = hipChooseDevice(&device, &props) == hipSuccess;
            bool busReady =
                hipDeviceGetPCIBusId(pciBusId, 32, device) == hipSuccess;
            bool busLookup =
                hipDeviceGetByPCIBusId(&device, pciBusId) == hipSuccess;
            bool deviceCacheReady =
                hipDeviceGetCacheConfig(&deviceCacheConfig) == hipSuccess;
            bool deviceCacheSet =
                hipDeviceSetCacheConfig(hipFuncCachePreferShared) == hipSuccess;
            bool deviceSharedReady =
                hipDeviceGetSharedMemConfig(&deviceSharedConfig) == hipSuccess;
            bool deviceSharedSet =
                hipDeviceSetSharedMemConfig(hipSharedMemBankSizeFourByte) == hipSuccess;
            bool limitReady =
                hipDeviceGetLimit(&limitValue, hipLimitMallocHeapSize) == hipSuccess;
            bool limitSet =
                hipDeviceSetLimit(hipLimitMallocHeapSize, limitValue) == hipSuccess;
            bool deviceReset = hipDeviceReset() == hipSuccess;
            bool deviceFlagsReady = hipGetDeviceFlags(&flags) == hipSuccess;
            bool deviceFlagsSet =
                hipSetDeviceFlags(hipDeviceScheduleAuto) == hipSuccess;
            bool procReady =
                hipGetProcAddress(
                    "hipMalloc",
                    &proc,
                    runtimeVersion,
                    procFlags,
                    &queryStatus
                ) == hipSuccess;
            bool peerCheck =
                hipDeviceCanAccessPeer(&canAccess, device, peerDevice) == hipSuccess;
            bool p2pReady =
                hipDeviceGetP2PAttribute(
                    &p2pAttribute,
                    hipDevP2PAttrPerformanceRank,
                    device,
                    peerDevice
                ) == hipSuccess;
            bool peerEnabled =
                hipDeviceEnablePeerAccess(peerDevice, 0) == hipSuccess;
            bool peerDisabled =
                hipDeviceDisablePeerAccess(peerDevice) == hipSuccess;
            bool linkReady =
                hipExtGetLinkTypeAndHopCount(
                    device,
                    peerDevice,
                    &linkType,
                    &hopCount
                ) == hipSuccess;
            bool pushed = hipCtxPushCurrent(ctx) == hipSuccess;
            bool gotCurrent = hipCtxGetCurrent(&current) == hipSuccess;
            bool gotContextDevice = hipCtxGetDevice(&device) == hipSuccess;
            bool gotCache = hipCtxGetCacheConfig(&cacheConfig) == hipSuccess;
            bool setCache =
                hipCtxSetCacheConfig(hipFuncCachePreferShared) == hipSuccess;
            bool gotShared =
                hipCtxGetSharedMemConfig(&sharedConfig) == hipSuccess;
            bool setShared =
                hipCtxSetSharedMemConfig(hipSharedMemBankSizeEightByte) == hipSuccess;
            bool gotFlags = hipCtxGetFlags(&flags) == hipSuccess;
            bool synchronized = hipCtxSynchronize() == hipSuccess;
            bool popped = hipCtxPopCurrent(&current) == hipSuccess;
            bool primaryFlags =
                hipDevicePrimaryCtxSetFlags(device, flags) == hipSuccess;
            bool reset = hipDevicePrimaryCtxReset(device) == hipSuccess;
            if (hipCtxCreate(&ctx, 0, device) != hipSuccess) {
                return hipCtxDestroy(ctx);
            }
            if (hipCtxGetApiVersion(ctx, &apiVersion) == hipSuccess) {
                hipError_t selected = reuse ? hipCtxSetCurrent(current) : hipDevicePrimaryCtxRetain(&current, device);
                return selected;
            }
            if (hipDevicePrimaryCtxGetState(device, &flags, &active) == hipSuccess) {
                return hipDevicePrimaryCtxRelease(device);
            }
            return hipDevicePrimaryCtxReset(device);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "var initialized: bool = ((/* HIP initialize runtime: flags: 0 */ "
            "hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var currentReady: bool = ((/* HIP get current device: output: "
            "currentDevice */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var gotDevice: bool = ((/* HIP get device handle: output: device, "
            "ordinal: ordinal */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var propsReady: bool = ((/* HIP get device properties: props, "
            "device: device */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var deviceCacheReady: bool = ((/* HIP get device cache config: "
            "output: deviceCacheConfig */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var procReady: bool = ((/* HIP get proc address: symbol: "
            '"hipMalloc", output: proc, version: runtimeVersion, flags: '
            "procFlags, status output: queryStatus */ hipSuccess) == "
            "hipSuccess);"
        ) in result
        assert (
            "var peerCheck: bool = ((/* HIP device can access peer: output: "
            "canAccess, device: device, peer device: peerDevice */ hipSuccess) "
            "== hipSuccess);"
        ) in result
        assert (
            "var linkReady: bool = ((/* HIP get link type and hop count: device "
            "1: device, device 2: peerDevice, link type output: linkType, "
            "hop count output: hopCount */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var gotCache: bool = ((/* HIP context get cache config: output: "
            "cacheConfig */ hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "var synchronized: bool = ((/* HIP context synchronize */ "
            "hipSuccess) == hipSuccess);"
        ) in result
        assert (
            "if (((/* HIP context create: output: ctx, flags: 0, device: device "
            "*/ hipSuccess) != hipSuccess))"
        ) in result
        assert "return (/* HIP context destroy: ctx */ hipSuccess);" in result
        assert (
            "var selected: hipError_t = (reuse ? "
            "(/* HIP context set current: current */ hipSuccess) : "
            "(/* HIP primary context retain: output: current, device: device */ "
            "hipSuccess));"
        ) in result
        assert (
            "if (((/* HIP primary context get state: device: device, flags "
            "output: flags, active output: active */ hipSuccess) == hipSuccess))"
        ) in result
        assert (
            "return (/* HIP primary context release: device: device */ " "hipSuccess);"
        ) in result
        for function_name in [
            "hipInit",
            "hipDriverGetVersion",
            "hipRuntimeGetVersion",
            "hipGetDevice",
            "hipGetDeviceCount",
            "hipSetDevice",
            "hipSetValidDevices",
            "hipGetDeviceProperties",
            "hipDeviceGet",
            "hipDeviceCanAccessPeer",
            "hipDeviceGetP2PAttribute",
            "hipDeviceEnablePeerAccess",
            "hipDeviceDisablePeerAccess",
            "hipExtGetLinkTypeAndHopCount",
            "hipDeviceGetAttribute",
            "hipDeviceGetName",
            "hipDeviceGetUuid",
            "hipDeviceTotalMem",
            "hipDeviceComputeCapability",
            "hipChooseDevice",
            "hipDeviceGetPCIBusId",
            "hipDeviceGetByPCIBusId",
            "hipDeviceGetCacheConfig",
            "hipDeviceSetCacheConfig",
            "hipDeviceGetSharedMemConfig",
            "hipDeviceSetSharedMemConfig",
            "hipDeviceGetLimit",
            "hipDeviceSetLimit",
            "hipDeviceReset",
            "hipGetDeviceFlags",
            "hipSetDeviceFlags",
            "hipGetProcAddress",
            "hipCtxCreate",
            "hipCtxDestroy",
            "hipCtxPopCurrent",
            "hipCtxPushCurrent",
            "hipCtxSetCurrent",
            "hipCtxGetCurrent",
            "hipCtxGetDevice",
            "hipCtxGetApiVersion",
            "hipCtxGetCacheConfig",
            "hipCtxSetCacheConfig",
            "hipCtxGetSharedMemConfig",
            "hipCtxSetSharedMemConfig",
            "hipCtxGetFlags",
            "hipCtxSynchronize",
            "hipDevicePrimaryCtxRetain",
            "hipDevicePrimaryCtxRelease",
            "hipDevicePrimaryCtxReset",
            "hipDevicePrimaryCtxSetFlags",
            "hipDevicePrimaryCtxGetState",
        ]:
            assert f"{function_name}(" not in result

    def test_hip_context_raw_outputs_clear_stale_metadata(self):
        code = """
        void queryContextHandles(
            hipDeviceptr_t devicePtr,
            hipDevice_t device,
            unsigned int flags,
            void** ptrs
        ) {
            hipCtx_t ctx;
            hipCtx_t current;
            size_t staleSize = 0;

            hipMemGetAddressRange((void**)&ctx, &staleSize, devicePtr);
            hipCtxCreate(&ctx, flags, device);
            ptrs[0] = ctx;

            hipMemGetAddressRange((void**)&current, &staleSize, devicePtr);
            hipCtxGetCurrent(&current);
            ptrs[1] = current;

            hipMemGetAddressRange((void**)&current, &staleSize, devicePtr);
            hipCtxPopCurrent(&current);
            ptrs[2] = current;

            hipMemGetAddressRange((void**)&ctx, &staleSize, devicePtr);
            hipDevicePrimaryCtxRetain(&ctx, device);
            ptrs[3] = ctx;

            hipMemGetAddressRange((void**)&ctx, &staleSize, devicePtr);
            if (hipCtxCreate(&ctx, flags, device) == hipSuccess) {
                ptrs[4] = ctx;
            }

            hipMemGetAddressRange((void**)&current, &staleSize, devicePtr);
            if (hipCtxGetCurrent(&current) == hipSuccess) {
                ptrs[5] = current;
            }

            hipMemGetAddressRange((void**)&current, &staleSize, devicePtr);
            if (hipCtxPopCurrent(&current) == hipSuccess) {
                ptrs[6] = current;
            }

            hipMemGetAddressRange((void**)&ctx, &staleSize, devicePtr);
            if (hipDevicePrimaryCtxRetain(&ctx, device) == hipSuccess) {
                ptrs[7] = ctx;
            }
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "// HIP context create: output: ctx, flags: flags, device: device" in result
        )
        assert "// HIP context get current: output: current" in result
        assert "// HIP context pop current: output: current" in result
        assert "// HIP primary context retain: output: ctx, device: device" in result
        for index, name in [
            (0, "ctx"),
            (1, "current"),
            (2, "current"),
            (3, "ctx"),
            (4, "ctx"),
            (5, "current"),
            (6, "current"),
            (7, "ctx"),
        ]:
            assert f"ptrs[{index}] = {name};" in result
            assert f"ptrs[{index}] = (/* HIP device query:" not in result
        assert "memory.addressRange.base(devicePtr)" not in result
        assert "memory.addressRange.size(devicePtr)" not in result

    def test_hip_context_array_member_outputs_clear_stale_metadata(self):
        code = """
        struct ContextOutputs {
            hipCtx_t ctx;
            hipCtx_t current;
        };

        void queryContextArrayMemberOutputs(
            hipDeviceptr_t devicePtr,
            hipDevice_t device,
            unsigned int flags,
            hipCtx_t* contexts,
            ContextOutputs* holder,
            void** ptrs
        ) {
            size_t staleSize = 0;

            hipMemGetAddressRange((void**)&contexts, &staleSize, devicePtr);
            hipCtxCreate(&contexts[0], flags, device);
            ptrs[0] = contexts[0];

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipCtxGetCurrent(&holder->current);
            ptrs[1] = holder->current;

            hipMemGetAddressRange((void**)&contexts, &staleSize, devicePtr);
            hipCtxPopCurrent(&contexts[1]);
            ptrs[2] = contexts[1];

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipDevicePrimaryCtxRetain(&holder->ctx, device);
            ptrs[3] = holder->ctx;

            hipMemGetAddressRange((void**)&contexts, &staleSize, devicePtr);
            if (hipCtxCreate(&contexts[2], flags, device) == hipSuccess) {
                ptrs[4] = contexts[2];
            }

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            if (hipCtxGetCurrent(&holder->current) == hipSuccess) {
                ptrs[5] = holder->current;
            }

            hipMemGetAddressRange((void**)&contexts, &staleSize, devicePtr);
            if (hipCtxPopCurrent(&contexts[3]) == hipSuccess) {
                ptrs[6] = contexts[3];
            }

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            if (hipDevicePrimaryCtxRetain(&holder->ctx, device) == hipSuccess) {
                ptrs[7] = holder->ctx;
            }
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        expected_snippets = [
            (
                "// HIP context create: output: contexts[0], "
                "flags: flags, device: device"
            ),
            "// HIP context get current: output: holder->current",
            "// HIP context pop current: output: contexts[1]",
            "// HIP primary context retain: output: holder->ctx, device: device",
            (
                "if (((/* HIP context create: output: contexts[2], "
                "flags: flags, device: device */ hipSuccess) == hipSuccess))"
            ),
            (
                "if (((/* HIP context get current: output: holder->current */ "
                "hipSuccess) == hipSuccess))"
            ),
            (
                "if (((/* HIP context pop current: output: contexts[3] */ "
                "hipSuccess) == hipSuccess))"
            ),
            (
                "if (((/* HIP primary context retain: output: holder->ctx, "
                "device: device */ hipSuccess) == hipSuccess))"
            ),
        ]
        for snippet in expected_snippets:
            assert snippet in result
        for index in range(8):
            assert f"ptrs[{index}] = " in result
            assert f"ptrs[{index}] = (/* HIP device query:" not in result
        assert "memory.addressRange.base(devicePtr)" not in result
        assert "memory.addressRange.size(devicePtr)" not in result

    def test_hip_graph_raw_outputs_clear_stale_metadata(self):
        code = """
        void queryGraphHandles(
            hipDeviceptr_t devicePtr,
            hipStream_t stream,
            hipEvent_t event,
            void** ptrs
        ) {
            hipGraph_t graph;
            hipGraph_t clone;
            hipGraph_t captured;
            hipGraph_t embedded;
            hipGraphExec_t exec;
            hipGraphNode_t genericNode;
            hipGraphNode_t emptyNode;
            hipGraphNode_t hostNode;
            hipGraphNode_t kernelNode;
            hipGraphNode_t memcpyNode;
            hipGraphNode_t memsetNode;
            hipGraphNode_t childNode;
            hipGraphNode_t recordNode;
            hipGraphNode_t waitNode;
            hipGraphNode_t allocNode;
            hipGraphNode_t freeNode;
            hipGraphNode_t copy1DNode;
            hipGraphNode_t fromSymbolNode;
            hipGraphNode_t toSymbolNode;
            hipGraphNode_t cloneNode;
            hipGraphNode_t errorNode;
            hipGraphNode_t signalNode;
            hipGraphNode_t waitExternalNode;
            hipGraphNode_t driverMemcpyNode;
            hipGraphNode_t driverMemsetNode;
            hipGraphNode_t driverFreeNode;
            hipGraphNode_t* deps;
            hipGraphNode_t* capturedDeps;
            hipEvent_t recordEvent;
            hipEvent_t waitEvent;
            hipGraphNodeParams nodeParams;
            hipHostNodeParams hostParams;
            hipKernelNodeParams kernelParams;
            hipMemcpy3DParms copyParams;
            hipMemsetParams memsetParams;
            HIP_MEMCPY3D driverCopyParams;
            hipMemAllocNodeParams allocParams;
            hipGraphInstantiateParams instantiateParams;
            hipGraphExecUpdateResult updateResult;
            hipExternalSemaphoreSignalNodeParams signalParams;
            hipExternalSemaphoreWaitParams waitParams;
            hipStreamCaptureStatus captureStatus;
            unsigned long long captureId = 0;
            size_t capturedDepCount = 0;
            void* devicePtrValue;
            void* dst;
            void* src;
            void* symbol;
            hipCtx_t ctx;
            size_t numDeps = 0;
            size_t bytes = 64;
            size_t staleSize = 0;
            char log[64];

            hipMemGetAddressRange((void**)&graph, &staleSize, devicePtr);
            hipGraphCreate(&graph, 0);
            ptrs[0] = graph;

            hipMemGetAddressRange((void**)&clone, &staleSize, devicePtr);
            hipGraphClone(&clone, graph);
            ptrs[1] = clone;

            hipMemGetAddressRange((void**)&captured, &staleSize, devicePtr);
            hipStreamEndCapture(stream, &captured);
            ptrs[2] = captured;

            hipMemGetAddressRange((void**)&captured, &staleSize, devicePtr);
            hipMemGetAddressRange((void**)&capturedDeps, &staleSize, devicePtr);
            hipStreamGetCaptureInfo_v2(
                stream, &captureStatus, &captureId, &captured, &capturedDeps,
                &capturedDepCount
            );
            ptrs[3] = captured;
            ptrs[4] = capturedDeps;

            hipMemGetAddressRange((void**)&genericNode, &staleSize, devicePtr);
            hipGraphAddNode(&genericNode, graph, deps, numDeps, &nodeParams);
            ptrs[5] = genericNode;

            hipMemGetAddressRange((void**)&emptyNode, &staleSize, devicePtr);
            hipGraphAddEmptyNode(&emptyNode, graph, deps, numDeps);
            ptrs[6] = emptyNode;

            hipMemGetAddressRange((void**)&hostNode, &staleSize, devicePtr);
            hipGraphAddHostNode(&hostNode, graph, deps, numDeps, &hostParams);
            ptrs[7] = hostNode;

            hipMemGetAddressRange((void**)&kernelNode, &staleSize, devicePtr);
            hipGraphAddKernelNode(&kernelNode, graph, deps, numDeps, &kernelParams);
            ptrs[8] = kernelNode;

            hipMemGetAddressRange((void**)&memcpyNode, &staleSize, devicePtr);
            if (hipGraphAddMemcpyNode(&memcpyNode, graph, deps, numDeps, &copyParams) == hipSuccess) {
                ptrs[9] = memcpyNode;
            }

            hipMemGetAddressRange((void**)&memsetNode, &staleSize, devicePtr);
            hipGraphAddMemsetNode(
                &memsetNode, graph, deps, numDeps, &memsetParams
            );
            ptrs[10] = memsetNode;

            hipMemGetAddressRange((void**)&childNode, &staleSize, devicePtr);
            hipGraphAddChildGraphNode(&childNode, graph, deps, numDeps, clone);
            ptrs[11] = childNode;

            hipMemGetAddressRange((void**)&recordNode, &staleSize, devicePtr);
            hipGraphAddEventRecordNode(&recordNode, graph, deps, numDeps, event);
            ptrs[12] = recordNode;

            hipMemGetAddressRange((void**)&waitNode, &staleSize, devicePtr);
            hipGraphAddEventWaitNode(&waitNode, graph, deps, numDeps, event);
            ptrs[13] = waitNode;

            hipMemGetAddressRange((void**)&allocNode, &staleSize, devicePtr);
            hipGraphAddMemAllocNode(&allocNode, graph, deps, numDeps, &allocParams);
            ptrs[14] = allocNode;

            hipMemGetAddressRange((void**)&freeNode, &staleSize, devicePtr);
            hipGraphAddMemFreeNode(&freeNode, graph, deps, numDeps, devicePtrValue);
            ptrs[15] = freeNode;

            hipMemGetAddressRange((void**)&copy1DNode, &staleSize, devicePtr);
            hipGraphAddMemcpyNode1D(
                &copy1DNode, graph, deps, numDeps, dst, src, bytes,
                hipMemcpyDeviceToDevice
            );
            ptrs[16] = copy1DNode;

            hipMemGetAddressRange((void**)&fromSymbolNode, &staleSize, devicePtr);
            hipGraphAddMemcpyNodeFromSymbol(
                &fromSymbolNode, graph, deps, numDeps, dst, symbol, bytes, 4,
                hipMemcpyDeviceToDevice
            );
            ptrs[17] = fromSymbolNode;

            hipMemGetAddressRange((void**)&toSymbolNode, &staleSize, devicePtr);
            hipGraphAddMemcpyNodeToSymbol(
                &toSymbolNode, graph, deps, numDeps, symbol, src, bytes, 8,
                hipMemcpyDeviceToDevice
            );
            ptrs[18] = toSymbolNode;

            hipMemGetAddressRange((void**)&driverMemcpyNode, &staleSize, devicePtr);
            hipDrvGraphAddMemcpyNode(
                &driverMemcpyNode, graph, deps, numDeps, &driverCopyParams, ctx
            );
            ptrs[19] = driverMemcpyNode;

            hipMemGetAddressRange((void**)&driverMemsetNode, &staleSize, devicePtr);
            hipDrvGraphAddMemsetNode(
                &driverMemsetNode, graph, deps, numDeps, &memsetParams, ctx
            );
            ptrs[20] = driverMemsetNode;

            hipMemGetAddressRange((void**)&driverFreeNode, &staleSize, devicePtr);
            hipDrvGraphAddMemFreeNode(&driverFreeNode, graph, deps, numDeps, devicePtr);
            ptrs[21] = driverFreeNode;

            hipMemGetAddressRange((void**)&cloneNode, &staleSize, devicePtr);
            hipGraphNodeFindInClone(&cloneNode, kernelNode, clone);
            ptrs[22] = cloneNode;

            hipMemGetAddressRange((void**)&embedded, &staleSize, devicePtr);
            hipGraphChildGraphNodeGetGraph(childNode, &embedded);
            ptrs[23] = embedded;

            hipMemGetAddressRange((void**)&exec, &staleSize, devicePtr);
            hipGraphInstantiateWithFlags(&exec, graph, 0);
            ptrs[24] = exec;

            hipMemGetAddressRange((void**)&exec, &staleSize, devicePtr);
            hipMemGetAddressRange((void**)&errorNode, &staleSize, devicePtr);
            if (hipGraphInstantiate(&exec, graph, &errorNode, log, 64) == hipSuccess) {
                ptrs[25] = exec;
                ptrs[26] = errorNode;
            }

            hipMemGetAddressRange((void**)&exec, &staleSize, devicePtr);
            hipGraphInstantiateWithParams(&exec, graph, &instantiateParams);
            ptrs[27] = exec;

            hipMemGetAddressRange((void**)&errorNode, &staleSize, devicePtr);
            hipGraphExecUpdate(exec, graph, &errorNode, &updateResult);
            ptrs[28] = errorNode;

            hipMemGetAddressRange((void**)&signalNode, &staleSize, devicePtr);
            hipGraphAddExternalSemaphoresSignalNode(
                &signalNode, graph, deps, numDeps, &signalParams
            );
            ptrs[29] = signalNode;

            hipMemGetAddressRange((void**)&waitExternalNode, &staleSize, devicePtr);
            if (hipGraphAddExternalSemaphoresWaitNode(&waitExternalNode, graph, deps, numDeps, &waitParams) == hipSuccess) {
                ptrs[30] = waitExternalNode;
            }

            hipMemGetAddressRange((void**)&recordEvent, &staleSize, devicePtr);
            hipGraphEventRecordNodeGetEvent(recordNode, &recordEvent);
            ptrs[31] = recordEvent;

            hipMemGetAddressRange((void**)&waitEvent, &staleSize, devicePtr);
            hipGraphEventWaitNodeGetEvent(waitNode, &waitEvent);
            ptrs[32] = waitEvent;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        for index, name in [
            (0, "graph"),
            (1, "clone"),
            (2, "captured"),
            (3, "captured"),
            (4, "capturedDeps"),
            (5, "genericNode"),
            (6, "emptyNode"),
            (7, "hostNode"),
            (8, "kernelNode"),
            (9, "memcpyNode"),
            (10, "memsetNode"),
            (11, "childNode"),
            (12, "recordNode"),
            (13, "waitNode"),
            (14, "allocNode"),
            (15, "freeNode"),
            (16, "copy1DNode"),
            (17, "fromSymbolNode"),
            (18, "toSymbolNode"),
            (19, "driverMemcpyNode"),
            (20, "driverMemsetNode"),
            (21, "driverFreeNode"),
            (22, "cloneNode"),
            (23, "embedded"),
            (24, "exec"),
            (25, "exec"),
            (26, "errorNode"),
            (27, "exec"),
            (28, "errorNode"),
            (29, "signalNode"),
            (30, "waitExternalNode"),
            (31, "recordEvent"),
            (32, "waitEvent"),
        ]:
            assert f"ptrs[{index}] = {name};" in result
            assert f"ptrs[{index}] = (/* HIP device query:" not in result
        assert "memory.addressRange.base(devicePtr)" not in result
        assert "memory.addressRange.size(devicePtr)" not in result

    def test_hip_graph_scalar_outputs_clear_stale_metadata(self):
        code = """
        void queryGraphScalars(
            hipDeviceptr_t devicePtr,
            hipGraph_t graph,
            hipGraphExec_t exec,
            hipGraphNode_t node,
            hipGraphNode_t* nodes,
            hipGraphNode_t* fromNodes,
            hipGraphNode_t* toNodes,
            size_t* counts,
            int* values,
            unsigned long long* flagsOut
        ) {
            size_t staleSize = 0;
            size_t numNodes = 0;
            size_t numRoots = 0;
            size_t numEdges = 0;
            size_t numDeps = 0;
            size_t numDependent = 0;
            hipGraphNodeType nodeType;
            int enabled = 0;
            unsigned long long execFlags = 0;
            hipGraphExecUpdateResult updateResult;
            hipGraphNode_t errorNode;

            hipMemGetAddressRange((void**)&numNodes, &staleSize, devicePtr);
            hipGraphGetNodes(graph, nodes, &numNodes);
            counts[0] = numNodes;

            hipMemGetAddressRange((void**)&numRoots, &staleSize, devicePtr);
            if (hipGraphGetRootNodes(graph, nodes, &numRoots) == hipSuccess) {
                counts[1] = numRoots;
            }

            hipMemGetAddressRange((void**)&numEdges, &staleSize, devicePtr);
            hipGraphGetEdges(graph, fromNodes, toNodes, &numEdges);
            counts[2] = numEdges;

            hipMemGetAddressRange((void**)&numDeps, &staleSize, devicePtr);
            hipGraphNodeGetDependencies(node, nodes, &numDeps);
            counts[3] = numDeps;

            hipMemGetAddressRange((void**)&numDependent, &staleSize, devicePtr);
            if (hipGraphNodeGetDependentNodes(node, nodes, &numDependent) == hipSuccess) {
                counts[4] = numDependent;
            }

            hipMemGetAddressRange((void**)&nodeType, &staleSize, devicePtr);
            hipGraphNodeGetType(node, &nodeType);
            values[0] = nodeType;

            hipMemGetAddressRange((void**)&enabled, &staleSize, devicePtr);
            if (hipGraphNodeGetEnabled(exec, node, &enabled) == hipSuccess) {
                values[1] = enabled;
            }

            hipMemGetAddressRange((void**)&updateResult, &staleSize, devicePtr);
            hipGraphExecUpdate(exec, graph, &errorNode, &updateResult);
            values[2] = updateResult;

            hipMemGetAddressRange((void**)&execFlags, &staleSize, devicePtr);
            if (hipGraphExecGetFlags(exec, &execFlags) == hipSuccess) {
                flagsOut[0] = execFlags;
            }
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        expected_comment_snippets = [
            (
                "HIP graph get nodes: graph: graph, nodes output: nodes, "
                "count output: numNodes"
            ),
            (
                "HIP graph get root nodes: graph: graph, nodes output: nodes, "
                "count output: numRoots"
            ),
            (
                "HIP graph get edges: graph: graph, from output: fromNodes, "
                "to output: toNodes, count output: numEdges"
            ),
            (
                "HIP graph node get dependencies: node: node, "
                "nodes output: nodes, count output: numDeps"
            ),
            (
                "HIP graph node get dependent nodes: node: node, "
                "nodes output: nodes, count output: numDependent"
            ),
            "HIP graph node get type: node: node, output: nodeType",
            "HIP graph node get enabled: exec: exec, node: node, output: enabled",
            (
                "HIP graph exec update: exec: exec, graph: graph, "
                "error node output: errorNode, result output: updateResult"
            ),
            "HIP graph exec get flags: exec: exec, output: execFlags",
        ]
        for snippet in expected_comment_snippets:
            assert snippet in result
        for index, name in [
            (0, "numNodes"),
            (1, "numRoots"),
            (2, "numEdges"),
            (3, "numDeps"),
            (4, "numDependent"),
        ]:
            assert f"counts[{index}] = {name};" in result
            assert f"counts[{index}] = (/* HIP device query:" not in result
        for index, name in [
            (0, "nodeType"),
            (1, "enabled"),
            (2, "updateResult"),
        ]:
            assert f"values[{index}] = {name};" in result
            assert f"values[{index}] = (/* HIP device query:" not in result
        assert "flagsOut[0] = execFlags;" in result
        assert "flagsOut[0] = (/* HIP device query:" not in result
        assert "memory.addressRange.base(devicePtr)" not in result
        assert "memory.addressRange.size(devicePtr)" not in result

    def test_hip_graph_struct_outputs_clear_stale_metadata(self):
        code = """
        void queryGraphStructs(
            hipDeviceptr_t devicePtr,
            hipGraphNode_t kernelNode,
            hipGraphNode_t memcpyNode,
            hipGraphNode_t memsetNode,
            hipGraphNode_t hostNode,
            hipGraphNode_t allocNode,
            hipGraphNode_t freeNode,
            hipGraphNode_t signalNode,
            hipGraphNode_t waitNode,
            hipGraphNode_t driverMemcpyNode,
            int device,
            void** ptrs,
            size_t* sizes,
            int* values
        ) {
            size_t staleSize = 0;
            hipKernelNodeParams kernelParams;
            hipMemcpy3DParms copyParams;
            hipMemsetParams memsetParams;
            hipHostNodeParams hostParams;
            hipMemAllocNodeParams allocParams;
            hipKernelNodeAttrValue attrValue;
            hipExternalSemaphoreSignalNodeParams signalParams;
            hipExternalSemaphoreWaitNodeParams waitParams;
            HIP_MEMCPY3D driverCopyParams;
            void* freePtr;
            size_t graphBytes = 0;

            hipMemGetAddressRange((void**)&kernelParams, &staleSize, devicePtr);
            hipGraphKernelNodeGetParams(kernelNode, &kernelParams);
            ptrs[0] = kernelParams.func;

            hipMemGetAddressRange((void**)&copyParams, &staleSize, devicePtr);
            if (hipGraphMemcpyNodeGetParams(memcpyNode, &copyParams) == hipSuccess) {
                ptrs[1] = copyParams.srcPtr.ptr;
            }

            hipMemGetAddressRange((void**)&memsetParams, &staleSize, devicePtr);
            hipGraphMemsetNodeGetParams(memsetNode, &memsetParams);
            sizes[0] = memsetParams.width;

            hipMemGetAddressRange((void**)&hostParams, &staleSize, devicePtr);
            if (hipGraphHostNodeGetParams(hostNode, &hostParams) != hipSuccess) {
                ptrs[2] = hostParams.fn;
            }

            hipMemGetAddressRange((void**)&allocParams, &staleSize, devicePtr);
            hipGraphMemAllocNodeGetParams(allocNode, &allocParams);
            sizes[1] = allocParams.bytesize;

            hipMemGetAddressRange((void**)&freePtr, &staleSize, devicePtr);
            hipGraphMemFreeNodeGetParams(freeNode, &freePtr);
            ptrs[3] = freePtr;

            hipMemGetAddressRange((void**)&attrValue, &staleSize, devicePtr);
            hipGraphKernelNodeGetAttribute(
                kernelNode, hipKernelNodeAttributeCooperative, &attrValue
            );
            values[0] = attrValue.cooperative;

            hipMemGetAddressRange((void**)&signalParams, &staleSize, devicePtr);
            hipGraphExternalSemaphoresSignalNodeGetParams(
                signalNode, &signalParams
            );
            ptrs[4] = signalParams.extSemArray;

            hipMemGetAddressRange((void**)&waitParams, &staleSize, devicePtr);
            hipGraphExternalSemaphoresWaitNodeGetParams(waitNode, &waitParams);
            ptrs[5] = waitParams.extSemArray;

            hipMemGetAddressRange((void**)&driverCopyParams, &staleSize, devicePtr);
            hipDrvGraphMemcpyNodeGetParams(driverMemcpyNode, &driverCopyParams);
            ptrs[6] = driverCopyParams.srcDevice;

            hipMemGetAddressRange((void**)&graphBytes, &staleSize, devicePtr);
            hipDeviceGetGraphMemAttribute(
                device, hipGraphMemAttrUsedMemCurrent, &graphBytes
            );
            sizes[2] = graphBytes;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        expected_comment_snippets = [
            (
                "HIP graph kernel node get params: node: kernelNode, "
                "params: (&kernelParams)"
            ),
            (
                "HIP graph memcpy node get params: node: memcpyNode, "
                "params: (&copyParams)"
            ),
            (
                "HIP graph memset node get params: node: memsetNode, "
                "params: (&memsetParams)"
            ),
            (
                "HIP graph host node get params: node: hostNode, "
                "params: (&hostParams)"
            ),
            (
                "HIP graph memory alloc node get params: node: allocNode, "
                "params output: allocParams"
            ),
            (
                "HIP graph memory free node get params: node: freeNode, "
                "pointer output: freePtr"
            ),
            (
                "HIP graph kernel node get attribute: node: kernelNode, "
                "attribute: hipKernelNodeAttributeCooperative, output: attrValue"
            ),
            (
                "HIP graph external semaphore signal node get params: "
                "node: signalNode, params: (&signalParams)"
            ),
            (
                "HIP graph external semaphore wait node get params: "
                "node: waitNode, params: (&waitParams)"
            ),
            (
                "HIP driver graph memcpy node get params: "
                "node: driverMemcpyNode, params output: driverCopyParams"
            ),
            (
                "HIP device graph memory get attribute: device: device, "
                "attribute: hipGraphMemAttrUsedMemCurrent, output: graphBytes"
            ),
        ]
        for snippet in expected_comment_snippets:
            assert snippet in result

        for index, expression in [
            (0, "kernelParams.func"),
            (1, "copyParams.srcPtr.ptr"),
            (2, "hostParams.fn"),
            (3, "freePtr"),
            (4, "signalParams.extSemArray"),
            (5, "waitParams.extSemArray"),
            (6, "driverCopyParams.srcDevice"),
        ]:
            assert f"ptrs[{index}] = {expression};" in result
            assert f"ptrs[{index}] = (/* HIP device query:" not in result
        for index, expression in [
            (0, "memsetParams.width"),
            (1, "allocParams.bytesize"),
            (2, "graphBytes"),
        ]:
            assert f"sizes[{index}] = {expression};" in result
            assert f"sizes[{index}] = (/* HIP device query:" not in result
        assert "values[0] = attrValue.cooperative;" in result
        assert "values[0] = (/* HIP device query:" not in result
        assert "memory.addressRange.base(devicePtr)" not in result
        assert "memory.addressRange.size(devicePtr)" not in result

    def test_hip_graph_array_member_param_outputs_clear_stale_metadata(self):
        code = """
        struct GraphParamOutputs {
            hipHostNodeParams host;
            hipMemAllocNodeParams alloc;
            hipExternalSemaphoreSignalNodeParams signal;
            hipKernelNodeAttrValue attr;
            void* freePtr;
            size_t graphBytes;
        };

        void queryGraphParamOutputs(
            hipDeviceptr_t devicePtr,
            hipGraphNode_t kernelNode,
            hipGraphNode_t memcpyNode,
            hipGraphNode_t memsetNode,
            hipGraphNode_t hostNode,
            hipGraphNode_t allocNode,
            hipGraphNode_t freeNode,
            hipGraphNode_t signalNode,
            hipGraphNode_t waitNode,
            hipGraphNode_t driverMemcpyNode,
            int device,
            hipKernelNodeParams* kernelParams,
            hipMemcpy3DParms* copyParams,
            hipMemsetParams* memsetParams,
            hipExternalSemaphoreWaitParams* waitParams,
            HIP_MEMCPY3D* driverCopies,
            GraphParamOutputs* holder,
            void** ptrs,
            size_t* sizes,
            int* values
        ) {
            size_t staleSize = 0;

            hipMemGetAddressRange((void**)&kernelParams, &staleSize, devicePtr);
            hipGraphKernelNodeGetParams(kernelNode, &kernelParams[0]);
            ptrs[0] = kernelParams[0].func;

            hipMemGetAddressRange((void**)&copyParams, &staleSize, devicePtr);
            if (hipGraphMemcpyNodeGetParams(memcpyNode, &copyParams[1]) == hipSuccess) {
                ptrs[1] = copyParams[1].srcPtr.ptr;
            }

            hipMemGetAddressRange((void**)&memsetParams, &staleSize, devicePtr);
            hipGraphMemsetNodeGetParams(memsetNode, &memsetParams[2]);
            sizes[0] = memsetParams[2].width;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            if (hipGraphHostNodeGetParams(hostNode, &holder->host) != hipSuccess) {
                ptrs[2] = holder->host.fn;
            }

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipGraphMemAllocNodeGetParams(allocNode, &holder->alloc);
            sizes[1] = holder->alloc.bytesize;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipGraphMemFreeNodeGetParams(freeNode, &holder->freePtr);
            ptrs[3] = holder->freePtr;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipGraphKernelNodeGetAttribute(
                kernelNode, hipKernelNodeAttributeCooperative, &holder->attr
            );
            values[0] = holder->attr.cooperative;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipGraphExternalSemaphoresSignalNodeGetParams(
                signalNode, &holder->signal
            );
            ptrs[4] = holder->signal.extSemArray;

            hipMemGetAddressRange((void**)&waitParams, &staleSize, devicePtr);
            if (hipGraphExternalSemaphoresWaitNodeGetParams(waitNode, &waitParams[0]) == hipSuccess) {
                ptrs[5] = waitParams[0].extSemArray;
            }

            hipMemGetAddressRange((void**)&driverCopies, &staleSize, devicePtr);
            hipDrvGraphMemcpyNodeGetParams(driverMemcpyNode, &driverCopies[0]);
            ptrs[6] = driverCopies[0].srcDevice;

            hipMemGetAddressRange((void**)&holder, &staleSize, devicePtr);
            hipDeviceGetGraphMemAttribute(
                device, hipGraphMemAttrUsedMemCurrent, &holder->graphBytes
            );
            sizes[2] = holder->graphBytes;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        expected_comment_snippets = [
            (
                "HIP graph kernel node get params: node: kernelNode, "
                "params: (&kernelParams[0])"
            ),
            (
                "HIP graph memcpy node get params: node: memcpyNode, "
                "params: (&copyParams[1])"
            ),
            (
                "HIP graph memset node get params: node: memsetNode, "
                "params: (&memsetParams[2])"
            ),
            (
                "HIP graph host node get params: node: hostNode, "
                "params: (&holder->host)"
            ),
            (
                "HIP graph memory alloc node get params: node: allocNode, "
                "params output: holder->alloc"
            ),
            (
                "HIP graph memory free node get params: node: freeNode, "
                "pointer output: holder->freePtr"
            ),
            (
                "HIP graph kernel node get attribute: node: kernelNode, "
                "attribute: hipKernelNodeAttributeCooperative, output: holder->attr"
            ),
            (
                "HIP graph external semaphore signal node get params: "
                "node: signalNode, params: (&holder->signal)"
            ),
            (
                "HIP graph external semaphore wait node get params: "
                "node: waitNode, params: (&waitParams[0])"
            ),
            (
                "HIP driver graph memcpy node get params: "
                "node: driverMemcpyNode, params output: driverCopies[0]"
            ),
            (
                "HIP device graph memory get attribute: device: device, "
                "attribute: hipGraphMemAttrUsedMemCurrent, output: holder->graphBytes"
            ),
        ]
        for snippet in expected_comment_snippets:
            assert snippet in result

        for index, expression in [
            (0, "kernelParams[0].func"),
            (1, "copyParams[1].srcPtr.ptr"),
            (2, "holder->host.fn"),
            (3, "holder->freePtr"),
            (4, "holder->signal.extSemArray"),
            (5, "waitParams[0].extSemArray"),
            (6, "driverCopies[0].srcDevice"),
        ]:
            assert f"ptrs[{index}] = {expression};" in result
            assert f"ptrs[{index}] = (/* HIP device query:" not in result
        for index, expression in [
            (0, "memsetParams[2].width"),
            (1, "holder->alloc.bytesize"),
            (2, "holder->graphBytes"),
        ]:
            assert f"sizes[{index}] = {expression};" in result
            assert f"sizes[{index}] = (/* HIP device query:" not in result
        assert "values[0] = holder->attr.cooperative;" in result
        assert "values[0] = (/* HIP device query:" not in result
        assert "memory.addressRange.base(devicePtr)" not in result
        assert "memory.addressRange.size(devicePtr)" not in result

    def test_hip_runtime_graph_api_conversion(self):
        code = """
        void build_graph(hipStream_t stream, hipEvent_t event) {
            hipGraph_t graph;
            hipGraph_t clone;
            hipGraph_t child;
            hipGraphExec_t exec;
            hipGraphNode_t emptyNode;
            hipGraphNode_t hostNode;
            hipGraphNode_t kernelNode;
            hipGraphNode_t memcpyNode;
            hipGraphNode_t memsetNode;
            hipGraphNode_t childNode;
            hipGraphNode_t recordNode;
            hipGraphNode_t waitNode;
            hipGraphNode_t cloneNode;
            hipGraphNode_t errorNode;
            hipGraphNode_t* deps;
            hipGraphNode_t* nodes;
            hipGraphNode_t* fromNodes;
            hipGraphNode_t* toNodes;
            hipKernelNodeParams kernelParams;
            hipMemcpy3DParms copyParams;
            hipMemsetParams memsetParams;
            hipHostNodeParams hostParams;
            hipGraphExecUpdateResult updateResult;
            hipGraphNodeType nodeType;
            size_t numDeps = 0;
            size_t numNodes = 0;
            size_t numEdges = 0;
            unsigned int flags = 0;
            char log[128];

            hipGraphCreate(&graph, 0);
            hipGraphCreate(&child, 0);
            hipGraphClone(&clone, graph);
            hipGraphAddEmptyNode(&emptyNode, graph, deps, numDeps);
            hipGraphAddHostNode(&hostNode, graph, deps, numDeps, &hostParams);
            hipGraphAddKernelNode(&kernelNode, graph, deps, numDeps, &kernelParams);
            hipGraphAddMemcpyNode(&memcpyNode, graph, deps, numDeps, &copyParams);
            hipGraphAddMemsetNode(&memsetNode, graph, deps, numDeps, &memsetParams);
            hipGraphAddChildGraphNode(&childNode, graph, deps, numDeps, child);
            hipGraphAddEventRecordNode(&recordNode, graph, deps, numDeps, event);
            hipGraphAddEventWaitNode(&waitNode, graph, deps, numDeps, event);
            hipGraphAddDependencies(graph, fromNodes, toNodes, numDeps);
            hipGraphRemoveDependencies(graph, fromNodes, toNodes, numDeps);
            hipGraphGetNodes(graph, nodes, &numNodes);
            hipGraphGetRootNodes(graph, nodes, &numNodes);
            hipGraphGetEdges(graph, fromNodes, toNodes, &numEdges);
            hipGraphNodeGetDependencies(kernelNode, deps, &numDeps);
            hipGraphNodeGetDependentNodes(kernelNode, deps, &numDeps);
            hipGraphNodeFindInClone(&cloneNode, kernelNode, clone);
            hipGraphNodeGetType(kernelNode, &nodeType);
            hipGraphKernelNodeGetParams(kernelNode, &kernelParams);
            hipGraphKernelNodeSetParams(kernelNode, &kernelParams);
            hipGraphMemcpyNodeGetParams(memcpyNode, &copyParams);
            hipGraphMemcpyNodeSetParams(memcpyNode, &copyParams);
            hipGraphMemsetNodeGetParams(memsetNode, &memsetParams);
            hipGraphMemsetNodeSetParams(memsetNode, &memsetParams);
            hipGraphHostNodeGetParams(hostNode, &hostParams);
            hipGraphHostNodeSetParams(hostNode, &hostParams);
            hipGraphEventRecordNodeGetEvent(recordNode, &event);
            hipGraphEventRecordNodeSetEvent(recordNode, event);
            hipGraphEventWaitNodeGetEvent(waitNode, &event);
            hipGraphEventWaitNodeSetEvent(waitNode, event);
            hipGraphInstantiate(&exec, graph, &errorNode, log, 128);
            hipGraphInstantiateWithFlags(&exec, graph, flags);
            hipGraphLaunch(exec, stream);
            hipGraphExecUpdate(exec, graph, &errorNode, &updateResult);
            hipGraphExecKernelNodeSetParams(exec, kernelNode, &kernelParams);
            hipGraphExecMemcpyNodeSetParams(exec, memcpyNode, &copyParams);
            hipGraphExecMemsetNodeSetParams(exec, memsetNode, &memsetParams);
            hipGraphExecHostNodeSetParams(exec, hostNode, &hostParams);
            hipGraphExecChildGraphNodeSetParams(exec, childNode, child);
            hipGraphExecEventRecordNodeSetEvent(exec, recordNode, event);
            hipGraphExecEventWaitNodeSetEvent(exec, waitNode, event);
            hipError_t err = hipGraphLaunch(exec, stream);
            err = hipGraphExecDestroy(exec);
            hipGraphDestroyNode(emptyNode);
            hipGraphExecDestroy(exec);
            hipGraphDestroy(clone);
            hipGraphDestroy(child);
            hipGraphDestroy(graph);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "// HIP graph create: output: graph, flags: 0" in result
        assert "// HIP graph create: output: child, flags: 0" in result
        assert "// HIP graph clone: output: clone, source: graph" in result
        assert (
            "// HIP graph add empty node: output: emptyNode, graph: graph, "
            "dependencies: deps, count: numDeps"
        ) in result
        assert (
            "// HIP graph add host node: output: hostNode, graph: graph, "
            "dependencies: deps, count: numDeps, params: (&hostParams)"
        ) in result
        assert (
            "// HIP graph add kernel node: output: kernelNode, graph: graph, "
            "dependencies: deps, count: numDeps, params: (&kernelParams)"
        ) in result
        assert (
            "// HIP graph add memcpy node: output: memcpyNode, graph: graph, "
            "dependencies: deps, count: numDeps, params: (&copyParams)"
        ) in result
        assert (
            "// HIP graph add memset node: output: memsetNode, graph: graph, "
            "dependencies: deps, count: numDeps, params: (&memsetParams)"
        ) in result
        assert (
            "// HIP graph add child graph node: output: childNode, graph: graph, "
            "dependencies: deps, count: numDeps, child graph: child"
        ) in result
        assert (
            "// HIP graph add event record node: output: recordNode, graph: graph, "
            "dependencies: deps, count: numDeps, event: event"
        ) in result
        assert (
            "// HIP graph add event wait node: output: waitNode, graph: graph, "
            "dependencies: deps, count: numDeps, event: event"
        ) in result
        assert (
            "// HIP graph add dependencies: graph: graph, from: fromNodes, "
            "to: toNodes, count: numDeps"
        ) in result
        assert (
            "// HIP graph remove dependencies: graph: graph, from: fromNodes, "
            "to: toNodes, count: numDeps"
        ) in result
        assert (
            "// HIP graph get nodes: graph: graph, nodes output: nodes, "
            "count output: numNodes"
        ) in result
        assert (
            "// HIP graph get root nodes: graph: graph, nodes output: nodes, "
            "count output: numNodes"
        ) in result
        assert (
            "// HIP graph get edges: graph: graph, from output: fromNodes, "
            "to output: toNodes, count output: numEdges"
        ) in result
        assert (
            "// HIP graph node get dependencies: node: kernelNode, "
            "nodes output: deps, count output: numDeps"
        ) in result
        assert (
            "// HIP graph node get dependent nodes: node: kernelNode, "
            "nodes output: deps, count output: numDeps"
        ) in result
        assert (
            "// HIP graph node find in clone: output: cloneNode, "
            "original: kernelNode, clone graph: clone"
        ) in result
        assert (
            "// HIP graph node get type: node: kernelNode, output: nodeType" in result
        )
        assert (
            "// HIP graph kernel node get params: node: kernelNode, "
            "params: (&kernelParams)"
        ) in result
        assert (
            "// HIP graph kernel node set params: node: kernelNode, "
            "params: (&kernelParams)"
        ) in result
        assert (
            "// HIP graph memcpy node get params: node: memcpyNode, "
            "params: (&copyParams)"
        ) in result
        assert (
            "// HIP graph memcpy node set params: node: memcpyNode, "
            "params: (&copyParams)"
        ) in result
        assert (
            "// HIP graph memset node get params: node: memsetNode, "
            "params: (&memsetParams)"
        ) in result
        assert (
            "// HIP graph memset node set params: node: memsetNode, "
            "params: (&memsetParams)"
        ) in result
        assert (
            "// HIP graph host node get params: node: hostNode, params: (&hostParams)"
            in result
        )
        assert (
            "// HIP graph host node set params: node: hostNode, params: (&hostParams)"
            in result
        )
        assert (
            "// HIP graph event record node get event: node: recordNode, output: event"
            in result
        )
        assert (
            "// HIP graph event record node set event: node: recordNode, event: event"
            in result
        )
        assert (
            "// HIP graph event wait node get event: node: waitNode, output: event"
            in result
        )
        assert (
            "// HIP graph event wait node set event: node: waitNode, event: event"
            in result
        )
        assert (
            "// HIP graph instantiate: output: exec, graph: graph, "
            "error node output: errorNode, log buffer: log, log bytes: 128"
        ) in result
        assert (
            "// HIP graph instantiate with flags: output: exec, graph: graph, "
            "flags: flags"
        ) in result
        assert result.count("// HIP graph launch: exec: exec, stream: stream") == 2
        assert (
            "// HIP graph exec update: exec: exec, graph: graph, "
            "error node output: errorNode, result output: updateResult"
        ) in result
        assert (
            "// HIP graph exec set kernel node params: exec: exec, "
            "node: kernelNode, params: (&kernelParams)"
        ) in result
        assert (
            "// HIP graph exec set memcpy node params: exec: exec, "
            "node: memcpyNode, params: (&copyParams)"
        ) in result
        assert (
            "// HIP graph exec set memset node params: exec: exec, "
            "node: memsetNode, params: (&memsetParams)"
        ) in result
        assert (
            "// HIP graph exec set host node params: exec: exec, "
            "node: hostNode, params: (&hostParams)"
        ) in result
        assert (
            "// HIP graph exec set child graph node params: exec: exec, "
            "node: childNode, params: child"
        ) in result
        assert (
            "// HIP graph exec event record node set event: exec: exec, "
            "node: recordNode, event: event"
        ) in result
        assert (
            "// HIP graph exec event wait node set event: exec: exec, "
            "node: waitNode, event: event"
        ) in result
        assert result.count("// HIP graph exec destroy: exec") == 2
        assert "// HIP graph destroy node: emptyNode" in result
        assert "// HIP graph destroy: clone" in result
        assert "// HIP graph destroy: child" in result
        assert "// HIP graph destroy: graph" in result
        assert "var err: hipError_t = hipSuccess;" in result
        assert "err = hipSuccess;" in result

        for function_name in [
            "hipGraphCreate",
            "hipGraphDestroy",
            "hipGraphClone",
            "hipGraphAddEmptyNode",
            "hipGraphAddHostNode",
            "hipGraphAddKernelNode",
            "hipGraphAddMemcpyNode",
            "hipGraphAddMemsetNode",
            "hipGraphAddChildGraphNode",
            "hipGraphAddEventRecordNode",
            "hipGraphAddEventWaitNode",
            "hipGraphAddDependencies",
            "hipGraphRemoveDependencies",
            "hipGraphGetNodes",
            "hipGraphGetRootNodes",
            "hipGraphGetEdges",
            "hipGraphNodeGetDependencies",
            "hipGraphNodeGetDependentNodes",
            "hipGraphNodeFindInClone",
            "hipGraphNodeGetType",
            "hipGraphDestroyNode",
            "hipGraphInstantiate",
            "hipGraphInstantiateWithFlags",
            "hipGraphLaunch",
            "hipGraphExecUpdate",
            "hipGraphExecDestroy",
            "hipGraphKernelNodeGetParams",
            "hipGraphKernelNodeSetParams",
            "hipGraphMemcpyNodeGetParams",
            "hipGraphMemcpyNodeSetParams",
            "hipGraphMemsetNodeGetParams",
            "hipGraphMemsetNodeSetParams",
            "hipGraphHostNodeGetParams",
            "hipGraphHostNodeSetParams",
            "hipGraphEventRecordNodeGetEvent",
            "hipGraphEventRecordNodeSetEvent",
            "hipGraphEventWaitNodeGetEvent",
            "hipGraphEventWaitNodeSetEvent",
            "hipGraphExecKernelNodeSetParams",
            "hipGraphExecMemcpyNodeSetParams",
            "hipGraphExecMemsetNodeSetParams",
            "hipGraphExecHostNodeSetParams",
            "hipGraphExecChildGraphNodeSetParams",
            "hipGraphExecEventRecordNodeSetEvent",
            "hipGraphExecEventWaitNodeSetEvent",
        ]:
            assert f"{function_name}(" not in result

    def test_hip_runtime_extended_graph_api_conversion(self):
        code = """
        void tune_graph(hipStream_t stream) {
            hipGraph_t graph;
            hipGraph_t child;
            hipGraph_t embeddedGraph;
            hipGraphExec_t exec;
            hipGraphNode_t genericNode;
            hipGraphNode_t kernelNode;
            hipGraphNode_t copy1DNode;
            hipGraphNode_t fromSymbolNode;
            hipGraphNode_t toSymbolNode;
            hipGraphNode_t allocNode;
            hipGraphNode_t freeNode;
            hipGraphNode_t childNode;
            hipGraphNode_t signalNode;
            hipGraphNode_t waitNode;
            hipGraphNode_t* deps;
            hipGraphNodeParams nodeParams;
            hipGraphInstantiateParams instantiateParams;
            hipMemAllocNodeParams allocParams;
            hipExternalSemaphoreSignalNodeParams signalParams;
            hipExternalSemaphoreWaitNodeParams waitParams;
            hipKernelNodeAttrValue attrValue;
            hipStreamCaptureMode mode;
            hipUserObject_t userObject;
            hipHostFn_t destructor;
            void* depData;
            void* resource;
            void* devicePtr;
            void* dst;
            void* src;
            void* symbol;
            int device = 0;
            int enabled = 0;
            unsigned long long execFlags = 0;
            size_t numDeps = 0;
            size_t bytes = 64;

            hipStreamBeginCaptureToGraph(
                stream, graph, deps, depData, numDeps, hipStreamCaptureModeGlobal
            );
            hipThreadExchangeStreamCaptureMode(&mode);
            hipGraphAddNode(&genericNode, graph, deps, numDeps, &nodeParams);
            hipGraphNodeSetParams(genericNode, &nodeParams);
            hipGraphExecNodeSetParams(exec, genericNode, &nodeParams);
            hipGraphInstantiateWithParams(&exec, graph, &instantiateParams);
            hipGraphUpload(exec, stream);
            hipGraphExecGetFlags(exec, &execFlags);
            hipGraphAddMemAllocNode(&allocNode, graph, deps, numDeps, &allocParams);
            hipGraphMemAllocNodeGetParams(allocNode, &allocParams);
            hipGraphAddMemFreeNode(&freeNode, graph, deps, numDeps, devicePtr);
            hipGraphMemFreeNodeGetParams(freeNode, &devicePtr);
            hipGraphAddMemcpyNode1D(
                &copy1DNode, graph, deps, numDeps, dst, src, bytes,
                hipMemcpyDeviceToDevice
            );
            hipGraphMemcpyNodeSetParams1D(
                copy1DNode, dst, src, bytes, hipMemcpyDeviceToDevice
            );
            hipGraphExecMemcpyNodeSetParams1D(
                exec, copy1DNode, dst, src, bytes, hipMemcpyDeviceToDevice
            );
            hipGraphAddMemcpyNodeFromSymbol(
                &fromSymbolNode, graph, deps, numDeps, dst, symbol, bytes, 4,
                hipMemcpyDeviceToDevice
            );
            hipGraphMemcpyNodeSetParamsFromSymbol(
                fromSymbolNode, dst, symbol, bytes, 4, hipMemcpyDeviceToDevice
            );
            hipGraphExecMemcpyNodeSetParamsFromSymbol(
                exec, fromSymbolNode, dst, symbol, bytes, 4, hipMemcpyDeviceToDevice
            );
            hipGraphAddMemcpyNodeToSymbol(
                &toSymbolNode, graph, deps, numDeps, symbol, src, bytes, 8,
                hipMemcpyDeviceToDevice
            );
            hipGraphMemcpyNodeSetParamsToSymbol(
                toSymbolNode, symbol, src, bytes, 8, hipMemcpyDeviceToDevice
            );
            hipGraphExecMemcpyNodeSetParamsToSymbol(
                exec, toSymbolNode, symbol, src, bytes, 8, hipMemcpyDeviceToDevice
            );
            hipGraphChildGraphNodeGetGraph(childNode, &embeddedGraph);
            hipGraphKernelNodeCopyAttributes(kernelNode, genericNode);
            hipGraphKernelNodeSetAttribute(
                kernelNode, hipKernelNodeAttributeCooperative, &attrValue
            );
            hipGraphKernelNodeGetAttribute(
                kernelNode, hipKernelNodeAttributeCooperative, &attrValue
            );
            hipGraphNodeSetEnabled(exec, genericNode, 1);
            hipGraphNodeGetEnabled(exec, genericNode, &enabled);
            hipGraphAddExternalSemaphoresSignalNode(
                &signalNode, graph, deps, numDeps, &signalParams
            );
            hipGraphExternalSemaphoresSignalNodeGetParams(signalNode, &signalParams);
            hipGraphExternalSemaphoresSignalNodeSetParams(signalNode, &signalParams);
            hipGraphExecExternalSemaphoresSignalNodeSetParams(
                exec, signalNode, &signalParams
            );
            hipGraphAddExternalSemaphoresWaitNode(
                &waitNode, graph, deps, numDeps, &waitParams
            );
            hipGraphExternalSemaphoresWaitNodeGetParams(waitNode, &waitParams);
            hipGraphExternalSemaphoresWaitNodeSetParams(waitNode, &waitParams);
            hipGraphExecExternalSemaphoresWaitNodeSetParams(
                exec, waitNode, &waitParams
            );
            hipDeviceGetGraphMemAttribute(
                device, hipGraphMemAttrUsedMemCurrent, &bytes
            );
            hipDeviceSetGraphMemAttribute(
                device, hipGraphMemAttrReserveMemCurrent, &bytes
            );
            hipDeviceGraphMemTrim(device);
            hipGraphDebugDotPrint(graph, "graph.dot", 0);
            hipUserObjectCreate(&userObject, resource, destructor, 1, 0);
            hipUserObjectRetain(userObject, 1);
            hipGraphRetainUserObject(graph, userObject, 1, 0);
            hipGraphReleaseUserObject(graph, userObject, 1);
            hipUserObjectRelease(userObject, 1);
            hipError_t err = hipGraphUpload(exec, stream);
            err = hipGraphExecGetFlags(exec, &execFlags);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert (
            "// HIP stream begin capture to graph: stream: stream, graph: graph, "
            "dependencies: deps, dependency data: depData, count: numDeps, "
            "mode: hipStreamCaptureModeGlobal"
        ) in result
        assert "// HIP exchange stream capture mode: output: mode" in result
        assert (
            "// HIP graph add generic node: output: genericNode, graph: graph, "
            "dependencies: deps, count: numDeps, params: (&nodeParams)"
        ) in result
        assert (
            "// HIP graph generic node set params: node: genericNode, "
            "params: (&nodeParams)"
        ) in result
        assert (
            "// HIP graph exec generic node set params: exec: exec, "
            "node: genericNode, params: (&nodeParams)"
        ) in result
        assert (
            "// HIP graph instantiate with params: output: exec, graph: graph, "
            "params: (&instantiateParams)"
        ) in result
        assert result.count("// HIP graph upload: exec: exec, stream: stream") == 2
        assert (
            result.count("// HIP graph exec get flags: exec: exec, output: execFlags")
            == 2
        )
        assert (
            "// HIP graph add memory alloc node: output: allocNode, graph: graph, "
            "dependencies: deps, count: numDeps, params: (&allocParams)"
        ) in result
        assert (
            "// HIP graph memory alloc node get params: node: allocNode, "
            "params output: allocParams"
        ) in result
        assert (
            "// HIP graph add memory free node: output: freeNode, graph: graph, "
            "dependencies: deps, count: numDeps, pointer: devicePtr"
        ) in result
        assert (
            "// HIP graph memory free node get params: node: freeNode, "
            "pointer output: devicePtr"
        ) in result
        assert (
            "// HIP graph add memcpy 1D node: output: copy1DNode, graph: graph, "
            "dependencies: deps, count: numDeps, destination: dst, source: src, "
            "bytes: bytes, kind: hipMemcpyDeviceToDevice"
        ) in result
        assert (
            "// HIP graph memcpy 1D node set params: node: copy1DNode, "
            "destination: dst, source: src, bytes: bytes, kind: hipMemcpyDeviceToDevice"
        ) in result
        assert (
            "// HIP graph exec memcpy 1D node set params: exec: exec, "
            "node: copy1DNode, destination: dst, source: src, bytes: bytes, "
            "kind: hipMemcpyDeviceToDevice"
        ) in result
        assert (
            "// HIP graph add memcpy from symbol node: output: fromSymbolNode, "
            "graph: graph, dependencies: deps, count: numDeps, destination: dst, "
            "source: symbol, bytes: bytes, offset: 4, kind: hipMemcpyDeviceToDevice"
        ) in result
        assert (
            "// HIP graph memcpy from symbol node set params: node: fromSymbolNode, "
            "destination: dst, source: symbol, bytes: bytes, offset: 4, "
            "kind: hipMemcpyDeviceToDevice"
        ) in result
        assert (
            "// HIP graph exec memcpy from symbol node set params: exec: exec, "
            "node: fromSymbolNode, destination: dst, source: symbol, bytes: bytes, "
            "offset: 4, kind: hipMemcpyDeviceToDevice"
        ) in result
        assert (
            "// HIP graph add memcpy to symbol node: output: toSymbolNode, "
            "graph: graph, dependencies: deps, count: numDeps, destination: symbol, "
            "source: src, bytes: bytes, offset: 8, kind: hipMemcpyDeviceToDevice"
        ) in result
        assert (
            "// HIP graph memcpy to symbol node set params: node: toSymbolNode, "
            "destination: symbol, source: src, bytes: bytes, offset: 8, "
            "kind: hipMemcpyDeviceToDevice"
        ) in result
        assert (
            "// HIP graph exec memcpy to symbol node set params: exec: exec, "
            "node: toSymbolNode, destination: symbol, source: src, bytes: bytes, "
            "offset: 8, kind: hipMemcpyDeviceToDevice"
        ) in result
        assert (
            "// HIP graph child node get graph: node: childNode, output: embeddedGraph"
            in result
        )
        assert (
            "// HIP graph kernel node copy attributes: source: kernelNode, "
            "destination: genericNode"
        ) in result
        assert (
            "// HIP graph kernel node set attribute: node: kernelNode, "
            "attribute: hipKernelNodeAttributeCooperative, value: attrValue"
        ) in result
        assert (
            "// HIP graph kernel node get attribute: node: kernelNode, "
            "attribute: hipKernelNodeAttributeCooperative, output: attrValue"
        ) in result
        assert (
            "// HIP graph node set enabled: exec: exec, node: genericNode, value: 1"
            in result
        )
        assert (
            "// HIP graph node get enabled: exec: exec, node: genericNode, "
            "output: enabled"
        ) in result
        assert (
            "// HIP graph add external semaphore signal node: output: signalNode, "
            "graph: graph, dependencies: deps, count: numDeps, params: (&signalParams)"
        ) in result
        assert (
            "// HIP graph external semaphore signal node get params: node: signalNode, "
            "params: (&signalParams)"
        ) in result
        assert (
            "// HIP graph external semaphore signal node set params: node: signalNode, "
            "params: (&signalParams)"
        ) in result
        assert (
            "// HIP graph exec external semaphore signal node set params: exec: exec, "
            "node: signalNode, params: (&signalParams)"
        ) in result
        assert (
            "// HIP graph add external semaphore wait node: output: waitNode, "
            "graph: graph, dependencies: deps, count: numDeps, params: (&waitParams)"
        ) in result
        assert (
            "// HIP graph external semaphore wait node get params: node: waitNode, "
            "params: (&waitParams)"
        ) in result
        assert (
            "// HIP graph external semaphore wait node set params: node: waitNode, "
            "params: (&waitParams)"
        ) in result
        assert (
            "// HIP graph exec external semaphore wait node set params: exec: exec, "
            "node: waitNode, params: (&waitParams)"
        ) in result
        assert (
            "// HIP device graph memory get attribute: device: device, "
            "attribute: hipGraphMemAttrUsedMemCurrent, output: bytes"
        ) in result
        assert (
            "// HIP device graph memory set attribute: device: device, "
            "attribute: hipGraphMemAttrReserveMemCurrent, value: bytes"
        ) in result
        assert "// HIP device graph memory trim: device: device" in result
        assert (
            '// HIP graph debug dot print: graph: graph, path: "graph.dot", flags: 0'
            in result
        )
        assert (
            "// HIP user object create: output: userObject, resource: resource, "
            "destructor: destructor, initial refcount: 1, flags: 0"
        ) in result
        assert "// HIP user object retain: object: userObject, count: 1" in result
        assert (
            "// HIP graph retain user object: graph: graph, object: userObject, "
            "count: 1, flags: 0"
        ) in result
        assert (
            "// HIP graph release user object: graph: graph, object: userObject, "
            "count: 1"
        ) in result
        assert "// HIP user object release: object: userObject, count: 1" in result
        assert "var err: hipError_t = hipSuccess;" in result
        assert "err = hipSuccess;" in result

        for function_name in [
            "hipStreamBeginCaptureToGraph",
            "hipThreadExchangeStreamCaptureMode",
            "hipGraphAddNode",
            "hipGraphNodeSetParams",
            "hipGraphExecNodeSetParams",
            "hipGraphInstantiateWithParams",
            "hipGraphUpload",
            "hipGraphExecGetFlags",
            "hipGraphAddMemAllocNode",
            "hipGraphMemAllocNodeGetParams",
            "hipGraphAddMemFreeNode",
            "hipGraphMemFreeNodeGetParams",
            "hipGraphAddMemcpyNode1D",
            "hipGraphMemcpyNodeSetParams1D",
            "hipGraphExecMemcpyNodeSetParams1D",
            "hipGraphAddMemcpyNodeFromSymbol",
            "hipGraphMemcpyNodeSetParamsFromSymbol",
            "hipGraphExecMemcpyNodeSetParamsFromSymbol",
            "hipGraphAddMemcpyNodeToSymbol",
            "hipGraphMemcpyNodeSetParamsToSymbol",
            "hipGraphExecMemcpyNodeSetParamsToSymbol",
            "hipGraphChildGraphNodeGetGraph",
            "hipGraphKernelNodeCopyAttributes",
            "hipGraphKernelNodeSetAttribute",
            "hipGraphKernelNodeGetAttribute",
            "hipGraphNodeSetEnabled",
            "hipGraphNodeGetEnabled",
            "hipGraphAddExternalSemaphoresSignalNode",
            "hipGraphExternalSemaphoresSignalNodeGetParams",
            "hipGraphExternalSemaphoresSignalNodeSetParams",
            "hipGraphExecExternalSemaphoresSignalNodeSetParams",
            "hipGraphAddExternalSemaphoresWaitNode",
            "hipGraphExternalSemaphoresWaitNodeGetParams",
            "hipGraphExternalSemaphoresWaitNodeSetParams",
            "hipGraphExecExternalSemaphoresWaitNodeSetParams",
            "hipDeviceGetGraphMemAttribute",
            "hipDeviceSetGraphMemAttribute",
            "hipDeviceGraphMemTrim",
            "hipGraphDebugDotPrint",
            "hipUserObjectCreate",
            "hipUserObjectRetain",
            "hipGraphRetainUserObject",
            "hipGraphReleaseUserObject",
            "hipUserObjectRelease",
        ]:
            assert f"{function_name}(" not in result

    def test_hip_runtime_stream_create_with_priority_status_conversion(self):
        code = """
        void bench() {
            hipStream_t stream;
            hipStreamCreateWithPriority(&stream, hipStreamNonBlocking, 3);
            hipError_t err = hipStreamCreateWithPriority(
                &stream, hipStreamNonBlocking, 3
            );
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert (
            result.count(
                "// HIP stream create: stream, flags: hipStreamNonBlocking, "
                "priority: 3"
            )
            == 2
        )
        assert "var err: hipError_t = hipSuccess;" in result
        assert "hipStreamCreateWithPriority(" not in result

    def test_std_chrono_benchmark_expression_conversion(self):
        code = """
        void bench() {
            auto start = std::chrono::high_resolution_clock::now();
            kernel<<<1, 32>>>();
            auto stop = std::chrono::high_resolution_clock::now();
            auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                stop - start
            ).count();
            bool ordered = 1 < 2;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "var start: auto = std::chrono::high_resolution_clock::now();" in result
        assert "// Kernel launch: kernel<<<1, 32>>>()" in result
        assert "var stop: auto = std::chrono::high_resolution_clock::now();" in result
        assert (
            "var us: auto = std::chrono::duration_cast<std::chrono::microseconds>"
            "((stop - start)).count();"
        ) in result
        assert "var ordered: bool = (1 < 2);" in result

    def test_std_vector_host_buffer_conversion(self):
        code = """
        void host(float* d, int n) {
            std::vector<float> h(n);
            hipMemcpy(d, h.data(), h.size() * sizeof(float),
                      hipMemcpyHostToDevice);
            bool ordered = h.size() < n;
            std::chrono::high_resolution_clock::now();
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "var h: array<f32> = std::vector<float>(n);" in result
        assert (
            "// HIP memory copy: h.data() -> d, bytes: "
            "(h.size() * 4), kind: hipMemcpyHostToDevice"
        ) in result
        assert "var ordered: bool = (h.size() < n);" in result
        assert "std::chrono::high_resolution_clock::now();" in result

    def test_std_array_host_buffer_conversion(self):
        code = """
        void host(float* d) {
            std::array<float, 4> h{1.0f, 2.0f, 3.0f, 4.0f};
            std::array<float, 4> zeros{};
            hipMemcpy(d, h.data(), h.size() * sizeof(float),
                      hipMemcpyHostToDevice);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "var h: array<f32, 4> = {1.0f, 2.0f, 3.0f, 4.0f};" in result
        assert "var zeros: array<f32, 4> = {};" in result
        assert (
            "// HIP memory copy: (&h[0]) -> d, bytes: "
            "(4u * 4), kind: hipMemcpyHostToDevice"
        ) in result

    def test_host_index_fill_scalar_constructor_conversion(self):
        code = """
        void host(int n) {
            std::vector<float> h(n);
            for (int i = 0; i < n; ++i) {
                h[i] = float(i);
            }
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "for (var i: i32 = 0; (i < n); (++i)) {" in result
        assert "h[i] = f32(i);" in result

    def test_fixed_width_function_style_cast_conversion(self):
        code = """
        __global__ void normalize_indices(const int* src, int* dst) {
            const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;
            uint32_t tmp = uint32_t(i);
            dst[tmp] = src[i];
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert (
            "var i: i64 = ((i64(gl_WorkGroupSize.x) * gl_WorkGroupID.x) "
            "+ gl_LocalInvocationID.x);"
        ) in result
        assert "var tmp: u32 = u32(i);" in result
        assert "int64_t(" not in result
        assert "uint32_t(" not in result

    def test_rocm_docs_warp_size_std_fixed_width_types_conversion(self):
        # Reduced from the ROCm HIP C++ language extensions block_reduce example.
        code = """
        __global__ void block_reduce(
            int* input,
            std::uint64_t* mask,
            int* output,
            std::size_t size) {
            const std::uint32_t tid = threadIdx.x,
                                lid = threadIdx.x % warpSize,
                                bid = blockIdx.x;
            std::uint64_t warp_mask = 1ull << lid;
            if (tid < size && (mask[bid] & warp_mask)) {
                output[tid] = input[tid];
            }
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "@group(0) @binding(1) var<storage, read_write> mask: array<u64>" in result
        )
        assert "@group(0) @binding(3) var<uniform> size: u64" in result
        assert "var tid: u32 = gl_LocalInvocationID.x;" in result
        assert (
            "var lid: u32 = (gl_LocalInvocationID.x % int(gl_SubgroupSize));" in result
        )
        assert "var bid: u32 = gl_WorkGroupID.x;" in result
        assert "var warp_mask: u64 = (1ul << lid);" in result
        assert "std::uint" not in result
        assert "std::size_t" not in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_reference_host_helper_parameters_conversion(self):
        code = """
        void prepare(std::vector<float>& h) {
            std::fill(h.begin(), h.end(), 1.0f);
        }
        size_t count(const std::vector<float>& h) {
            return h.size();
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "void prepare(inout array<f32> h) {" in result
        assert "std::fill(h.begin(), h.end(), 1.0f);" in result
        assert "u64 count(array<f32> h) {" in result
        assert "return h.size();" in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_multi_declarator_host_setup_conversion(self):
        code = """
        void host(int n) {
            std::vector<float> a(n), b(n), c(n);
            float *d_a, *d_b;
            int x = 1, y = 2, z;
            float weights[2] = {1.0f, 2.0f}, bias = 3.0f;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "var a: array<f32> = std::vector<float>(n);" in result
        assert "var b: array<f32> = std::vector<float>(n);" in result
        assert "var c: array<f32> = std::vector<float>(n);" in result
        assert "var d_a: ptr<f32>;" in result
        assert "var d_b: ptr<f32>;" in result
        assert "var x: i32 = 1;" in result
        assert "var y: i32 = 2;" in result
        assert "var z: i32;" in result
        assert "var weights: array<f32, 2> = {1.0f, 2.0f};" in result
        assert "var bias: f32 = 3.0f;" in result

    def test_multi_declarator_for_initializer_conversion(self):
        code = """
        void host(float* a, float* b, int n) {
            for (int i = 0, j = n; i < j; ++i) {
                j--;
            }
            for (float *pa = a, *pb = b; pa != pb; ++pa) {
            }
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "var i: i32 = 0;" in result
        assert "var j: i32 = n;" in result
        assert "for (; (i < j); (++i)) {" in result
        assert "(j--);" in result
        assert "var pa: ptr<f32> = a;" in result
        assert "var pb: ptr<f32> = b;" in result
        assert "for (; (pa != pb); (++pa)) {" in result
        assert "for (var i: i32 = 0, var j:" not in result

    def test_multi_expression_for_update_conversion(self):
        code = """
        void host(int n) {
            for (int i = 0, j = n; i < j; ++i, --j) {
                sink(i);
            }
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "for (; (i < j); (++i), (--j)) {" in result
        assert "sink(i);" in result

    def test_auto_pointer_reference_local_declarations_conversion(self):
        code = """
        void host(std::vector<float>& h, float* data) {
            int value = 2;
            int scale = 3;
            value * scale;
            auto& x = h[0];
            auto* p = data;
            const auto* cp = data;
            auto *q = data, *r = data;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "(value * scale);" in result
        assert "var x: auto& = h[0];" in result
        assert "var p: ptr<auto> = data;" in result
        assert "var cp: ptr<auto> = data;" in result
        assert "var q: ptr<auto> = data;" in result
        assert "var r: ptr<auto> = data;" in result

    def test_public_rocm_graph_api_newline_after_parenthesized_deref_conversion(self):
        # Upstream: ROCm/rocm-examples,
        # HIP-Doc/Tutorials/graph_api/src/main_graph_creation.hip.
        code = """
        void host() {
            auto backwardLeafNode = *(
                std::find_if(std::begin(backwardFFTNodes),
                             std::end(backwardFFTNodes),
                             is_leaf));
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert (
            "var backwardLeafNode: auto = (*std::find_if("
            "std::begin(backwardFFTNodes), std::end(backwardFFTNodes), is_leaf));"
            in result
        )

    def test_device_lambda_expression_conversion(self):
        code = """
        void host() {
            auto folded = fold(values, 0,
                [&] __device__ (int acc, int x) { return (acc + x); });
            auto mapped = map(colors,
                [] __device__ (float3 color) -> float3 {
                    prepare(color);
                    return color;
                });
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert (
            "var folded: auto = fold(values, 0, "
            "lambda(i32 acc, i32 x, (acc + x)));" in result
        )
        assert (
            "var mapped: auto = map(colors, "
            "lambda(vec3<f32> color, { prepare(color); return color; }));" in result
        )

    def test_restrict_pointer_qualifier_conversion(self):
        code = """
        __global__ void kernel(const float* __restrict__ input,
                               float __restrict__* output) {
            output[threadIdx.x] = input[threadIdx.x];
        }
        void host(float* data) {
            float* __restrict__ p = data;
            const float* __restrict__ cp = data;
            float *__restrict__ a = data, *__restrict__ b = data;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "input: array<f32>" in result
        assert "output: array<f32>" in result
        assert "var p: ptr<f32> = data;" in result
        assert "var cp: ptr<f32> = data;" in result
        assert "var a: ptr<f32> = data;" in result
        assert "var b: ptr<f32> = data;" in result
        assert "__restrict__" not in result

    def test_rvalue_reference_declarations_conversion(self):
        code = """
        void consume(float&& value, const float&& other) {
            sink(value);
        }
        void host(std::vector<float>& h, float value, float other) {
            auto&& ref = value;
            const auto&& cref = other;
            float&& local = value;
            bool ok = true && false;
            for (auto&& x : h) {
                sink(x);
            }
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "void consume(f32 value, f32 other)" in result
        assert "var ref: auto& = value;" in result
        assert "var cref: auto& = other;" in result
        assert "var local: f32& = value;" in result
        assert "var ok: bool = (true && false);" in result
        assert "for x in h {" in result
        assert "&&" not in result.replace("(true && false)", "")

    def test_cpp_alternative_operators_codegen_reparse(self):
        # Sibling CUDA fixture provenance: NVIDIA/cutlass@1fc71b3,
        # examples/common/dist_gemm_helpers.h, uses C++ alternative `not`.
        code = """
        void host(bool ready, bool done, bool fallback, int mask, int flag) {
            bool keep = ready and not done or fallback;
            int bits = (mask bitand flag) bitor compl flag;
            mask and_eq flag;
            bits xor_eq 3;
            if (bits not_eq 0) {
                return;
            }
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "var keep: bool = ((ready && (!done)) || fallback);" in result
        assert "var bits: i32 = ((mask & flag) | (~flag));" in result
        assert "mask &= flag;" in result
        assert "bits ^= 3;" in result
        assert "if ((bits != 0)) {" in result
        assert " and " not in result
        assert " not " not in result
        assert "bitand" not in result
        assert "bitor" not in result
        assert "compl" not in result
        assert "not_eq" not in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_cpp_named_casts_conversion(self):
        code = """
        void host(const float* input, float* data, int i, int n) {
            float x = static_cast<float>(i);
            float* p = const_cast<float*>(input);
            hipMalloc(reinterpret_cast<void**>(&data), n * sizeof(float));
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "var x: f32 = f32(i);" in result
        assert "var p: ptr<f32> = ((f32*)input);" in result
        assert "// HIP memory allocate: data, bytes: (n * 4)" in result
        assert "static_cast" not in result
        assert "const_cast" not in result
        assert "reinterpret_cast" not in result

    def test_new_delete_host_allocation_conversion(self):
        code = """
        void host(int n) {
            float* h = new float[n];
            int* q = new int;
            float* p = new float(1.0f);
            h[0] = 1.0f;
            delete[] h;
            delete q;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result, message = hip_import_partial_output(codegen.generate, ast)

        assert "var h: ptr<f32> = new_array<f32>(n);" in result
        assert "var q: ptr<i32> = new<i32>();" in result
        assert "var p: ptr<f32> = new<f32>(1.0f);" in result
        assert "h[0] = 1.0f;" in result
        # A deallocation is refused rather than dropped.
        assert "HIP delete[] h: CrossGL has no device heap" in message
        assert "HIP delete q: CrossGL has no device heap" in message
        assert "delete" not in result

    def test_device_new_malloc_free_are_refused(self):
        # Device-side heap allocation has no CrossGL form, so it is refused
        # with the same typed diagnostic as `delete` (#4684) instead of
        # being written as calls CrossGL does not define.
        code = """
        struct P { float x; __device__ P(float v) : x(v) {} };
        __global__ void k(float* o) {
            P* p = new P(o[0]);
            float* a = new float(o[0]);
            float* b = new float[4];
            float* c = (float*)malloc(16);
            free(c);
            auto q = std::make_unique<float>(o[0]);
            o[0] = p->x + a[0] + b[0] + *q;
        }
        """
        ast = HipParser(HipLexer(code).tokenize()).parse()

        message = refused_hip_import(HipToCrossGLConverter().generate, ast)

        assert "HIP new P(o[0]): CrossGL has no device heap" in message
        assert "HIP new f32(o[0]): CrossGL has no device heap" in message
        assert "HIP new[] f32(4): CrossGL has no device heap" in message
        assert "HIP malloc(16): CrossGL has no device heap" in message
        assert "HIP free(c): CrossGL has no device heap" in message
        assert (
            "HIP std::make_unique<float>(o[0]): CrossGL has no device heap" in message
        )

    def test_device_new_is_refused_through_translate(self, tmp_path):
        # The import refusal fires before any target runs, so `--backend cgl`
        # fails closed instead of emitting `new<P>(...)` (#4684).
        source = tmp_path / "new.hip"
        source.write_text(
            "struct P { float x; __device__ P(float v) : x(v) {} };\n"
            "__global__ void k(float* o) {\n"
            "    P* p = new P(o[0]);\n"
            "    o[1] = p->x;\n"
            "}\n",
            encoding="utf-8",
        )
        for backend in ("cgl", "metal"):
            with pytest.raises(HipImportRefused) as refusal:
                translate(str(source), backend=backend)
            assert refusal.value.code == HipImportRefused.code
            assert "HIP new P(o[0]): CrossGL has no device heap" in str(refusal.value)

    def test_user_defined_device_malloc_and_free_are_not_refused(self):
        # A program's own __device__ malloc and free are ordinary calls, not
        # device heap calls, so they translate (#4684).
        code = """
        __device__ float free(float v) { return v * 2.0f; }
        __device__ float malloc(float v) { return v + 1.0f; }
        __global__ void k(float* o) {
            o[0] = free(o[0]) + malloc(o[1]);
        }
        """
        ast = HipParser(HipLexer(code).tokenize()).parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "f32 free(f32 v) {" in result
        assert "f32 malloc(f32 v) {" in result
        assert "o[0] = (free(o[0]) + malloc(o[1]));" in result

    def test_public_rocprim_placement_new_conversion_reparse(self):
        # Upstream: ROCm/rocPRIM
        # Commit: 6dbfc3bb464a3f159b6a649e1d862c171bca32dc
        # Path: rocprim/include/rocprim/types/uninitialized_array.hpp
        code = """
        __device__ int& emplace_int(int* ptr, int value) {
            return *new(ptr) int(value);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result, message = hip_import_partial_output(codegen.generate, ast)

        assert "HIP placement new(ptr) i32(value)" in message
        assert "new<i32>" not in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_unique_ptr_host_allocation_conversion(self):
        code = """
        void host(int n) {
            std::unique_ptr<float[]> h = std::make_unique<float[]>(n);
            std::unique_ptr<int> q = std::make_unique<int>();
            std::unique_ptr<float[]> owned(new float[n]);
            std::unique_ptr<const float[]> constants =
                std::make_unique<const float[]>(n);
            std::unique_ptr<unsigned int[]> ids =
                std::make_unique<unsigned int[]>(n);
            float* raw = h.get();
            consume(h.get(), q.get());
            consume(constants.get(), ids.get());
            Holder other;
            int value = other.get();
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "var h: ptr<f32> = new_array<f32>(n);" in result
        assert "var q: ptr<i32> = new<i32>();" in result
        assert "var owned: ptr<f32> = new_array<f32>(n);" in result
        assert "var constants: ptr<f32> = new_array<f32>(n);" in result
        assert "var ids: ptr<u32> = new_array<u32>(n);" in result
        assert "var raw: ptr<f32> = h;" in result
        assert "consume(h, q);" in result
        assert "consume(constants, ids);" in result
        assert "var value: i32 = other.get();" in result
        assert "std::unique_ptr" not in result
        assert "std::make_unique" not in result

    def test_non_std_unique_ptr_helpers_do_not_lower_to_host_allocation(self):
        code = """
        void host(int n) {
            auto p = my::make_unique<float[]>(n);
            my::unique_ptr<float[]> q =
                my::unique_ptr<float[]>(new float[n]);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "var p: auto = my::make_unique<float[]>(n);" in result
        assert (
            "var q: my::unique_ptr<float[]> = "
            "my::unique_ptr<float[]>(new_array<f32>(n));"
        ) in result
        assert "var p: auto = new_array<f32>(n);" not in result
        assert "var q: ptr<f32>" not in result

    def test_qualified_template_argument_spacing_conversion(self):
        code = """
        void host() {
            std::array<unsigned int, 4> ids{};
            std::vector<const unsigned int> flags;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "var ids: array<u32, 4> = {};" in result
        assert "var flags: array<u32>;" in result
        assert "unsignedint" not in result
        assert "constunsigned" not in result

    def test_nested_template_argument_conversion(self):
        code = """
        void host(int n) {
            std::vector<std::array<unsigned int, 4>> table;
            std::vector<std::vector<float>> rows;
            std::unique_ptr<const float*> pointer =
                std::make_unique<const float*>(nullptr);
            std::unique_ptr<float[], HostDeleter> owned =
                std::unique_ptr<float[], HostDeleter>(new float[n]);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "var table: array<array<u32, 4>>;" in result
        assert "var rows: array<array<f32>>;" in result
        assert "var pointer: ptr<ptr<f32>> = new<ptr<f32>>(nullptr);" in result
        assert "var owned: ptr<f32> = new_array<f32>(n);" in result
        assert "std::unique_ptr" not in result
        assert "unsignedint" not in result

    def test_type_alias_conversion(self):
        code = """
        using HostBuffer = std::unique_ptr<float[]>;
        typedef std::vector<std::array<unsigned int, 4>> Table;
        using namespace std;

        void host(int n) {
            using LocalBuffer = std::unique_ptr<float[], HostDeleter>;
            HostBuffer h = std::make_unique<float[]>(n);
            HostBuffer* hp = &h;
            LocalBuffer owned(new float[n]);
            Table table;
            consume(h.get(), owned.get());
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "typedef ptr<f32> HostBuffer;" not in result
        assert "typedef array<array<u32, 4>> Table;" not in result
        assert "typedef ptr<f32> LocalBuffer;" not in result
        assert "var h: ptr<f32> = new_array<f32>(n);" in result
        assert "var hp: ptr<ptr<f32>> = (&h);" in result
        assert "var owned: ptr<f32> = new_array<f32>(n);" in result
        assert "var table: array<array<u32, 4>>;" in result
        assert "consume(h, owned);" in result
        assert "using namespace" not in result

    def test_public_hipblaslt_scoped_type_alias_codegen_reparse(self):
        # Reduced from ROCm/hipBLASLt@3a609b06926c8227e753b62087555e1f435bf2d4,
        # clients/include/hipblaslt_random.hpp.
        code = """
        using hipblaslt_rng_t = std::mt19937;
        extern thread_local hipblaslt_rng_t t_hipblaslt_rng;
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)
        CrossGLParser(CrossGLLexer(result).tokens).parse()

        assert "typedef ptr<void> hipblaslt_rng_t;" in result
        assert "typedef std::mt19937" not in result
        assert "var t_hipblaslt_rng: hipblaslt_rng_t;" in result

    def test_public_hipblaslt_function_specialization_name_codegen_reparse(self):
        # Reduced from ROCm/hipBLASLt@3a609b06926c8227e753b62087555e1f435bf2d4,
        # clients/include/hipblaslt_random.hpp.
        code = """
        template <typename T>
        T random_generator() {
            return T(0);
        }

        template <>
        float random_generator<float>() {
            return 1.0f;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)
        CrossGLParser(CrossGLLexer(result).tokens).parse()

        assert "f32 random_generator()" in result
        assert "f32 random_generator<float>" not in result

    def test_typedef_multi_declarator_alias_conversion(self):
        code = """
        typedef float Real, *RealPtr;
        typedef float Tile[16];
        typedef std::unique_ptr<float[]> Buffer, *BufferPtr;

        void host(int n, Real x) {
            Real y = x;
            RealPtr p;
            Tile tile;
            Buffer h = std::make_unique<float[]>(n);
            BufferPtr hp = &h;
            consume(h.get());
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "typedef f32 Real;" not in result
        assert "typedef ptr<f32> RealPtr;" not in result
        assert "typedef array<f32, 16> Tile;" not in result
        assert "typedef ptr<f32> Buffer;" not in result
        assert "typedef ptr<ptr<f32>> BufferPtr;" not in result
        assert "void host(i32 n, f32 x)" in result
        assert "var y: f32 = x;" in result
        assert "var p: ptr<f32>;" in result
        assert "var tile: array<f32, 16>;" in result
        assert "var h: ptr<f32> = new_array<f32>(n);" in result
        assert "var hp: ptr<ptr<f32>> = (&h);" in result
        assert "consume(h);" in result
        assert "array<std::unique_ptr" not in result

    def test_type_alias_c_style_cast_conversion(self):
        code = """
        typedef unsigned int LaneMask;

        LaneMask helper(float x) {
            return (LaneMask)x;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "typedef u32 LaneMask;" not in result
        assert "u32 helper(f32 x)" in result
        assert "return u32(x);" in result
        assert "return LaneMask;" not in result
        assert "x;" not in result

    def test_cuda_samples_const_unknown_pointer_pointer_c_style_cast_conversion(self):
        code = """
        void compile_shader(char* data, int size) {
            glShaderSource(shader, 1, (const GLchar **)&data, &size);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert (
            "glShaderSource(shader, 1, ptr<ptr<GLchar>>((&data)), (&size));" in result
        )
        assert "const GLchar" not in result

    def test_range_based_for_loop_conversion(self):
        code = """
        void host(std::vector<float>& h) {
            for (auto& x : h) {
                x = 1.0f;
            }
            float sum = 0.0f;
            for (const auto& x : h) {
                sum += x;
            }
            for (float y : h) {
                sink(y);
            }
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert result.count("for x in h {") == 2
        assert "x = 1.0f;" in result
        assert "var sum: f32 = 0.0f;" in result
        assert "sum += x;" in result
        assert "for y in h {" in result
        assert "sink(y);" in result

    def test_multiline_initializer_and_packed_launch_conversion(self):
        code = """
        void host(float* data, int n) {
            dim3 grid(16);
            dim3 block(32);
            void* packedArgs[] = {
                &data,
                &n,
            };
            float matrix[2][2] = {
                {1.0f, 2.0f},
                {3.0f, 4.0f},
            };
            hipLaunchKernelGGL(kernel, grid, block, 0, 0, packedArgs);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "var packedArgs: array<ptr<void>, 2> = {(&data), (&n)};" in result
        assert (
            "var matrix: array<array<f32, 2>, 2> = " "{{1.0f, 2.0f}, {3.0f, 4.0f}};"
        ) in result
        assert "// Kernel launch: kernel<<<grid, block, 0, 0>>>()" in result
        assert "// Arguments: data, n" in result

    def test_fixed_array_initializer_conversion(self):
        code = """
        float weights[4] = {1.0f, 2.0f, 3.0f, 4.0f};

        struct Filter {
            float taps[3];
            float matrix[2][2];
        };

        __global__ void kernel(float input[4]) {
            float local[2] = {1.0f, 2.0f};
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "var weights: array<f32, 4> = {1.0f, 2.0f, 3.0f, 4.0f};" in result
        assert "array<f32, 3> taps;" in result
        assert "array<array<f32, 2>, 2> matrix;" in result
        # A parameter that is declared as an array is a pointer ([dcl.fct]/5).
        assert "var<storage, read_write> input: array<f32>" in result
        assert "var local: array<f32, 2> = {1.0f, 2.0f};" in result

    def test_designated_initializer_conversion(self):
        code = """
        struct Pair {
            float x;
            float y;
        };

        void host() {
            int values[4] = { [2] = 7, [0] = 1 };
            Pair point = { .y = 2.0f, .x = 1.0f };
            Pair points[2] = {
                [0].y = 2.0f,
                [1].x = 3.0f,
            };
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "var values: array<i32, 4> = i32[4](1, 0, 7, 0);" in result
        assert "var point: Pair = Pair(1.0f, 2.0f);" in result
        assert (
            "var points: array<Pair, 2> = "
            "Pair[2](Pair(0.0f, 2.0f), Pair(3.0f, 0.0f));"
        ) in result

    def test_kernel_pointer_parameters_lower_to_storage_arrays(self):
        code = """
        __global__ void kernel(float* data, const int* indices, float value) {
            data[indices[0]] = value;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "data: array<f32>" in result
        assert "indices: array<i32>" in result
        assert "array<ptr" not in result

    def test_kernel_pointer_parameters_roundtrip_to_rust(self, tmp_path):
        code = """
        __global__ void kernel(float* data, const int* indices, float value) {
            data[indices[0]] = value;
        }
        """
        source_path = tmp_path / "kernel.hip"
        source_path.write_text(code)

        result = translate(str(source_path), backend="rust", format_output=False)

        # The HIP importer binds the plain value as a uniform; the pointers are storage-buffer slices.
        assert (
            "pub fn kernel(#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] data: &mut [f32], "
            "#[spirv(storage_buffer, descriptor_set = 0, binding = 1)] indices: &[i32], "
            "#[spirv(uniform, descriptor_set = 0, binding = 2)] value: &f32)" in result
        )
        assert "let value: f32 = *value;" in result
        assert "data[indices[0] as usize] = value;" in result

    def test_native_kernel_roundtrip_to_hip_emits_native_types_and_builtins(
        self, tmp_path
    ):
        code = """
        #include <hip/hip_runtime.h>

        __global__ void scale_mask(float* out,
                                   const float* in,
                                   unsigned int* flags,
                                   unsigned int n,
                                   float scale) {
            unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
            if (tid < n) {
                float value = in[tid] * scale;
                flags[tid] = tid & 255u;
                out[tid] = value;
            }
        }
        """
        source_path = tmp_path / "scale_mask.hip"
        source_path.write_text(code, encoding="utf-8")

        result = translate(str(source_path), backend="hip", format_output=False)

        assert "__global__ void scale_mask(" in result
        assert "__launch_bounds__" not in result
        assert "float* out" in result
        assert "float* in_" in result
        assert "unsigned int* flags" in result
        assert "unsigned int n" in result
        assert "float scale" in result
        assert "unsigned int tid = (blockIdx.x * blockDim.x + threadIdx.x);" in result
        assert "float value = (in_[tid] * scale);" in result
        assert "flags[tid] = (tid & 255u);" in result
        assert not re.search(r"\b(?:f32|u32)\b", result)
        assert "gl_LocalInvocationID" not in result
        assert "gl_WorkGroupID" not in result
        assert "gl_WorkGroupSize" not in result

    def test_qualified_declaration_conversion(self):
        code = """
        static float cached = 1.0f;
        unsigned int mask = 3u;
        signed int signedMask = -1;
        long long wide = 2ll;
        unsigned long long uwide = 3ull;

        __global__ void kernel(unsigned int* out, const float scale, long long x) {
            const int local = 1;
            unsigned int idx = 2u;
            unsigned long long y = 1ull;
            long long z = (long long)x;
            static float tmp = 0.0f;
            out[0] = idx;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "var cached: f32 = 1.0f;" in result
        assert "var mask: u32 = 3u;" in result
        assert "var signedMask: i32 = (-1);" in result
        assert "var wide: i64 = 2l;" in result
        assert "var uwide: u64 = 3ul;" in result
        assert "out: array<u32>" in result
        assert "@group(0) @binding(1) var<uniform> scale: f32" in result
        assert "@group(0) @binding(2) var<uniform> x: i64" in result
        assert "var local: i32 = 1;" in result
        assert "var idx: u32 = 2u;" in result
        assert "var y: u64 = 1ul;" in result
        assert "var z: i64 = i64(x);" in result
        assert "var tmp: f32 = 0.0f;" in result

    def test_qualified_and_pointer_return_function_conversion(self):
        code = """
        unsigned int lane_mask() { return 3u; }
        float* get_data(float* data) { return data; }
        const float* get_const_data(const float* data) { return data; }
        static inline unsigned int helper(unsigned int x) { return x; }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "u32 lane_mask()" in result
        assert "ptr<f32> get_data(ptr<f32> data)" in result
        assert "ptr<f32> get_const_data(ptr<f32> data)" in result
        assert "u32 helper(u32 x)" in result

    def test_expression_statements_and_for_header_conversion(self):
        code = """
        void helper(float* data, int n) {
            int i = 0;
            i += 1;
            sink(i);
            for (int j = 0; j < n; j++) {
                sink(j);
            }
            __syncthreads();
            __threadfence();
            __threadfence_block();
            __threadfence_system();
            return;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "i += 1;" in result
        assert "sink(i);" in result
        assert "for (var j: i32 = 0; (j < n); (j++))" in result
        assert "sink(j);" in result
        assert "workgroupBarrier();" in result
        assert result.count("memoryBarrier();") == 3
        assert "__threadfence" not in result
        assert "None" not in result

    def test_c_style_for_structured_assignment_updates_conversion(self):
        code = """
        void helper(float* values, int n) {
            int value = 1;
            for (int i = 0; i < n; values[i] += value) {
                values[i] = value;
            }
            for (int j = 0; j < n; object.field = value) {
                sink(j);
            }
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "for (var i: i32 = 0; (i < n); values[i] += value) {" in result
        assert "values[i] = value;" in result
        assert "for (var j: i32 = 0; (j < n); object.field = value) {" in result
        assert "sink(j);" in result

    def test_assignment_expression_conversion(self):
        code = """
        void f() {
            int a = 0;
            int b = 0;
            int c = 0;
            a = b = c;
            int d = (a = b);
            sink(a = 1);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "a = b = c;" in result
        assert "var d: i32 = a = b;" in result
        assert "sink(a = 1);" in result
        assert "None" not in result

    def test_local_pointer_declarations_and_unary_pointer_conversion(self):
        code = """
        void helper(float* data, unsigned int* ids) {
            float* p = data;
            const float* cp = data;
            unsigned int* ip = ids;
            float x = 1.0f;
            float* q = &x;
            *p = *q;
            ip[0] = 1u;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "var p: ptr<f32> = data;" in result
        assert "var cp: ptr<f32> = data;" in result
        assert "var ip: ptr<u32> = ids;" in result
        assert "var q: ptr<f32> = (&x);" in result
        assert "(*p) = (*q);" in result
        assert "ip[0] = 1u;" in result
        assert "BinaryOpNode" not in result
        assert "UnaryOpNode" not in result

    def test_pointer_member_access_operator_conversion(self):
        code = """
        struct Item { int value; };
        void helper(Item* p, Item v) {
            int a = p->value;
            int b = v.value;
            p->value = b;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "var a: i32 = p->value;" in result
        assert "var b: i32 = v.value;" in result
        assert "p->value = b;" in result

    def test_bitwise_logical_and_shift_expression_conversion(self):
        code = """
        unsigned int helper(unsigned int a, unsigned int b) {
            unsigned int x = (a & b) | (a ^ b);
            unsigned int y = x << 2;
            unsigned int z = y >> 1;
            if (a > 0 && b > 0 || a == b) {
                z <<= 1;
                z >>= 1;
            }
            return z;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "var x: u32 = ((a & b) | (a ^ b));" in result
        assert "var y: u32 = (x << 2);" in result
        assert "var z: u32 = (y >> 1);" in result
        assert "if ((((a > 0) && (b > 0)) || (a == b))) {" in result
        assert "z <<= 1;" in result
        assert "z >>= 1;" in result
        assert "BinaryOpNode" not in result

    def test_numeric_literal_conversion(self):
        code = """
        unsigned int helper() {
            unsigned int mask = 0xffu;
            unsigned int bits = 0b1010u;
            unsigned int oct = 0777u;
            float x = 1e-3f;
            float y = .5f;
            float hex = 0x1.0p-14f;
            float separated = 0x1.ffff'ffp-1f;
            return mask | bits | oct;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "var mask: u32 = 0xffu;" in result
        assert "var bits: u32 = 0b1010u;" in result
        # 0777u is octal in C++; CrossGL spells octal 0o777u.
        assert "var oct: u32 = 0o777u;" in result
        assert "var x: f32 = 1e-3f;" in result
        assert "var y: f32 = .5f;" in result
        assert "var hex: f32 = 0x1.0p-14f;" in result
        assert "var separated: f32 = 0x1.ffffffp-1f;" in result
        assert "return ((mask | bits) | oct);" in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_boolean_null_and_character_literal_conversion(self):
        code = r"""
        bool helper(int* ptr) {
            bool yes = true;
            bool no = false;
            char c = 'x';
            char escaped = '\n';
            char hex = '\x7f';
            char oct = '\377';
            int* p = nullptr;
            int* q = NULL;
            return yes && !no;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "var yes: bool = true;" in result
        assert "var no: bool = false;" in result
        assert "var c: i8 = 'x';" in result
        assert "var escaped: i8 = '\\n';" in result
        assert "var hex: i8 = '\\x7f';" in result
        assert "var oct: i8 = '\\377';" in result
        assert "var p: ptr<i32> = nullptr;" in result
        assert "var q: ptr<i32> = nullptr;" in result
        assert "return (yes && (!no));" in result

    def test_control_flow_and_cast_expression_conversion(self):
        code = """
        int helper(float x, int n) {
            int i = 0;
            while (i < n) {
                i += 1;
            }
            do {
                i += 1;
            } while (i < n);
            switch (i) {
                case 1:
                    i += 2;
                    break;
                default:
                    i += 3;
                    break;
            }
            return i > 0 ? (int)x : n;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "while ((i < n)) {" in result
        assert "do {" in result
        assert "} while ((i < n));" in result
        assert "switch (i) {" in result
        assert "case 1:" in result
        assert "default:" in result
        assert "return ((i > 0) ? i32(x) : n);" in result
        assert "WhileNode" not in result
        assert "DoWhileNode" not in result
        assert "SwitchNode" not in result
        assert "TernaryOpNode" not in result
        assert "CastNode" not in result

    def test_empty_default_switch_codegen_emits_default_label(self):
        code = """
        void f(int value) {
            switch (value) {
                case 0:
                    break;
                default:
            }
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "switch (value) {" in result
        assert "case 0:" in result
        assert "default:" in result
        assert result.index("case 0:") < result.index("default:")

    def test_switch_codegen_preserves_default_before_later_case_order(self):
        code = """
        void f(int value) {
            switch (value) {
                default:
                    value += 1;
                case 1:
                    value += 2;
            }
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)

        assert "switch (value) {" in result
        assert "default:" in result
        assert "case 1:" in result
        assert result.index("default:") < result.index("case 1:")

    def test_public_rocm_conditional_alias_comparison_codegen_reparse(self):
        code = """
        template <typename InDataType, typename WeiDataType>
        void host(S s) {
            using ComputeType = std::conditional_t<
                sizeof(InDataType) < sizeof(WeiDataType),
                InDataType,
                WeiDataType>;
            if (s.log_level_ > 0) {
                sink();
            }
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)
        # CrossGL cannot compute a type with std::conditional_t; the body is refused rather than read as empty.
        with pytest.raises(CrossGLFunctionBodyParseError):
            CrossGLParser(CrossGLLexer(result).tokens).parse()

        assert "if ((s.log_level_ > 0)) {" in result

    def test_public_rocm_top_level_conditional_member_alias_codegen_reparse(self):
        # Reduced from ROCm/HIP docs/tools/example_codes/
        # template_warp_size_reduction.hip.
        code = """
        template<std::uint32_t WarpSize>
        using lane_mask_t = typename std::conditional<
            WarpSize == 32,
            std::uint32_t,
            std::uint64_t>::type;

        template<std::uint32_t WarpSize>
        __global__ void block_reduce(lane_mask_t<WarpSize>* mask) {
            lane_mask_t<WarpSize> value = mask[threadIdx.x];
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        codegen = HipToCrossGLConverter()
        result = codegen.generate(ast)
        CrossGLParser(CrossGLLexer(result).tokens).parse()

        assert "typedef conditional_t<WarpSize==32, u32, u64> lane_mask_t;" in result
        assert "array<lane_mask_t<WarpSize>>" in result

    def test_nested_class_struct_trailing_declarators_convert_and_reparse(self):
        code = """
        class Outer {
        public:
            struct Inner { int value; } item, other;
        };

        int probe() {
            Outer state;
            state.item.value = 3;
            state.other.value = 4;
            return state.item.value + state.other.value;
        }
        """
        ast = HipParser(HipLexer(code).tokenize()).parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "struct Inner {\n    i32 value;\n};" in result
        assert "struct Outer {\n    Inner item;\n    Inner other;\n};" in result
        assert "state.item.value = 3;" in result
        assert "state.other.value = 4;" in result
        assert "struct Outer {\n};" not in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_nested_anonymous_records_materialize_deterministically(self):
        code = """
        struct Outer {
            struct { int value; } inner;
            union { int selected; unsigned bits; } payload;
        };

        void host() {
            Outer state;
            state.inner.value = 1;
            state.payload.selected = state.inner.value;
        }
        """
        ast = HipParser(HipLexer(code).tokenize()).parse()

        result = HipToCrossGLConverter().generate(ast)
        assert result == HipToCrossGLConverter().generate(ast)
        assert "struct CrossGLAnonymous_Outer_inner_struct_" in result
        assert "struct CrossGLAnonymous_Outer_payload_union_" in result
        assert "CrossGLAnonymous_Outer_inner_struct_" in result
        assert "CrossGLAnonymous_Outer_payload_union_" in result
        assert "struct <anonymous>" not in result
        assert "hip_anonymous_union" not in result
        assert "state.inner.value = 1;" in result
        assert "state.payload.selected = state.inner.value;" in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_function_local_anonymous_records_materialize_deterministically(self):
        code = """
        void host(int input) {
            struct { int value; } left, right;
            union { int selected; unsigned bits; } payloads[2];
            left.value = input;
            right.value = left.value;
            payloads[1].selected = right.value;
        }
        """
        ast = HipParser(HipLexer(code).tokenize()).parse()

        result = HipToCrossGLConverter().generate(ast)
        assert result == HipToCrossGLConverter().generate(ast)
        definitions = {
            match.group(1): line
            for line in result.splitlines()
            if (
                match := re.search(r"\bstruct (CrossGLFunctionLocal_host_\w+) \{", line)
            )
        }
        struct_name = next(name for name in definitions if "_left_struct_" in name)
        union_name = next(name for name in definitions if "_payloads_union_" in name)
        assert definitions[union_name].startswith(
            "@union_layout(4, 4, little_endian, hip) struct "
        )
        assert result.index(f"struct {struct_name} {{") < result.index("void host(")
        assert result.index(f"struct {union_name} {{") < result.index("void host(")
        assert f"var left: {struct_name};" in result
        assert f"var right: {struct_name};" in result
        assert f"var payloads: array<{union_name}, 2>;" in result
        assert "struct None" not in result
        assert "struct <anonymous>" not in result
        assert "union <anonymous>" not in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_qualified_record_aliases_symbolic_enums_and_inheritance_convert(self):
        code = """
        class Base {
        public:
            using Scalar = int;
            enum Kind { Zero = 2, One = Zero + 1, Two } kind;
            Scalar base;
        };
        class Right { public: int right; };
        class Derived : public Base, public Right { public: Scalar own; };
        class Outer { public: class Inner { public: int value; } item; };
        using Qualified = Outer::Inner;

        Qualified pass(Qualified value) { return value; }
        int host() {
            Derived state;
            state.kind = Derived::Two;
            Outer outer;
            outer.item = pass(outer.item);
            return state.base + state.right + state.own + int(state.kind);
        }
        """
        ast = HipParser(HipLexer(code).tokenize()).parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "struct Derived {\n    i32 kind;\n    i32 base;\n    i32 right;\n    i32 own;\n};"
            in result
        )
        assert "Outer_Inner pass(Outer_Inner value)" in result
        assert "typedef Outer_Inner Qualified" not in result
        assert "state.kind = 4;" in result
        assert "Derived::Two" not in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_inherited_scoped_enum_field_and_alias_convert(self):
        code = """
        class Base {
        public:
            using Value = int;
            enum class Mode : int { First = 3, Second } mode;
            Value base;
        };
        class Derived : public Base { public: Value own; };
        int host() {
            Derived state;
            state.mode = Derived::Mode::Second;
            return state.base + state.own;
        }
        """
        ast = HipParser(HipLexer(code).tokenize()).parse()

        result = HipToCrossGLConverter().generate(ast)

        assert (
            "struct Derived {\n    i32 mode;\n    i32 base;\n    i32 own;\n};" in result
        )
        assert "state.mode = 4;" in result
        assert "Derived::Mode::Second" not in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_nested_enum_integer_division_and_remainder_use_cpp_semantics(self):
        code = """
        class Outer {
        public:
            enum Kind { Quotient = -7 / 3, Remainder = -7 % 3 } kind;
        };
        int host() {
            Outer state;
            state.kind = Outer::Remainder;
            return int(state.kind);
        }
        """
        ast = HipParser(HipLexer(code).tokenize()).parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "state.kind = -1;" in result
        assert "Outer::Remainder" not in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_methods_of_a_nested_record_are_called(self):
        code = """
            class Outer {
            public:
                class Inner {
                public:
                    int value;
                    int get() { return value; }
                } item;
            };
            int host() { Outer state; return state.item.get(); }
            """
        ast = HipParser(HipLexer(code).tokenize()).parse()

        crossgl = HipToCrossGLConverter().generate(ast)

        assert "Outer_Inner item;" in crossgl
        assert "return Outer_Inner_get(state.item);" in crossgl

    @pytest.mark.parametrize(
        ("code", "called", "body"),
        [
            (
                """
            class Base { public: int value; int get() { return value; } };
            class Derived : public Base { public: int own; };
            int host() { Derived state; return state.get() + state.own; }
            """,
                "return (Derived_get(state) + state.own);",
                "return this_.value;",
            ),
            (
                """
            class Base {
            public:
                static int twice(int value) { return value * 2; }
            };
            class Derived : public Base {};
            int host(int value) { return Derived::twice(value); }
            """,
                "_twice(value);",
                "return (value * 2);",
            ),
        ],
        ids=("inherited-instance", "inherited-static"),
    )
    def test_inherited_member_functions_are_called(self, code, called, body):
        ast = HipParser(HipLexer(code).tokenize()).parse()

        result = HipToCrossGLConverter().generate(ast)

        assert called in result
        assert body in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_inherited_nested_record_type_and_static_constant_convert(self):
        code = """
        class Base {
        public:
            class Item { public: int value; } item;
            static constexpr int Value = 3;
        };
        class Derived : public Base {};
        Derived::Item pass(Derived::Item value) { return value; }
        int host() {
            Derived state;
            state.item = pass(state.item);
            return state.item.value + Derived::Value;
        }
        """
        ast = HipParser(HipLexer(code).tokenize()).parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "Base_Item pass(Base_Item value)" in result
        assert "Derived::Item" not in result
        assert "Derived::Value" not in result
        assert "return (state.item.value + 3);" in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_unrepresentable_static_record_constant_use_fails_closed(self):
        code = """
        class State {
        public:
            static constexpr int Value = computed(3);
        };
        int host() { return State::Value; }
        """
        ast = HipParser(HipLexer(code).tokenize()).parse()

        with pytest.raises(ValueError, match="cannot be represented exactly"):
            HipToCrossGLConverter().generate(ast)

    @pytest.mark.parametrize(
        ("code", "message"),
        [
            (
                "class Derived : public Missing { public: int own; };",
                "unresolved base 'Missing'",
            ),
            (
                "class Base { public: int value; }; class Derived : virtual public Base {};",
                "virtual record inheritance is unsupported",
            ),
            (
                "class Base { public: int value; }; class Left : public Base {}; "
                "class Right : public Base {}; class Diamond : public Left, public Right {};",
                "colliding storage member names",
            ),
        ],
        ids=("unresolved", "virtual", "diamond"),
    )
    def test_unsafe_inheritance_fails_closed(self, code, message):
        ast = HipParser(HipLexer(code).tokenize()).parse()

        with pytest.raises(ValueError, match=message):
            HipToCrossGLConverter().generate(ast)

    def test_sibling_nested_records_of_one_name_stay_apart(self):
        code = """
        class Left { public: class Inner { public: int left; } item; };
        class Right { public: class Inner { public: int right; } item; };
        """
        ast = HipParser(HipLexer(code).tokenize()).parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "struct Left_Inner {\n    i32 left;\n};" in result
        assert "struct Right_Inner {\n    i32 right;\n};" in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    @pytest.mark.parametrize(
        ("name", "records", "helpers", "body", "feature"),
        [
            (
                "nontrivial-copy-constructor",
                "class State { public: int value; State(): value(0) {} "
                "State(const State& other): value(other.value+1) {} };",
                "",
                "State first; first.value=input[0]; State second=first; "
                "output[0]=second.value;",
                "constructor",
            ),
            (
                "conditional-result-method",
                "class State { public: int value; int get() const { return value; } };",
                "",
                "State left; State right; left.value=input[0]; "
                "right.value=input[1]; "
                "output[0]=(input[2] ? left : right).get();",
                "record method call",
            ),
            (
                "base-slicing-parameter",
                "class Base { public: int value; }; "
                "class Derived : public Base { public: int extra; };",
                "int read_base(Base value) { return value.value; }",
                "Derived state; state.value=input[0]; state.extra=input[1]; "
                "output[0]=read_base(state);",
                "derived-to-base argument",
            ),
            (
                "derived-to-base-initialization",
                "class Base { public: int value; }; "
                "class Derived : public Base { public: int extra; };",
                "",
                "Derived state; state.value=input[0]; state.extra=input[1]; "
                "Base base=state; output[0]=base.value;",
                "derived-to-base value",
            ),
            (
                "anonymous-union-overlap",
                "struct State { union { int signed_value; "
                "unsigned unsigned_value; }; };",
                "",
                "State state; state.signed_value=input[0]; "
                "output[0]=int(state.unsigned_value);",
                "union overlapping storage",
            ),
            (
                "mutable-static-through-alias",
                "class State { public: static int Value; }; "
                "int State::Value=13; using Alias=State;",
                "",
                "output[0]=Alias::Value+input[0];",
                "cannot be represented exactly",
            ),
            (
                "inherited-constructor",
                "class Base { public: int value; Base(int v): value(v+5) {} }; "
                "class Derived : public Base { public: using Base::Base; };",
                "",
                "Derived state(input[0]); output[0]=state.value;",
                "inherited record constructor",
            ),
        ],
    )
    def test_native_valid_record_lifecycle_and_layout_uses_fail_closed(
        self, tmp_path, name, records, helpers, body, feature
    ):
        source = (
            f"{records}\n{helpers}\n"
            "__global__ void probe(const int* input, int* output) {\n"
            f"  {body}\n"
            "}\n"
        )
        source_path = tmp_path / f"{name}.hip"
        source_path.write_text(source, encoding="utf-8")
        clang = shutil.which("clang++")
        if clang is not None:
            native = subprocess.run(
                [
                    clang,
                    "-x",
                    "c++",
                    "-std=c++17",
                    "-Werror",
                    "-D__global__=",
                    *HOST_STL_FLAGS,
                    "-fsyntax-only",
                    str(source_path),
                ],
                capture_output=True,
                check=False,
                text=True,
            )
            assert native.returncode == 0, native.stderr

        with pytest.raises((HipRecordSemanticError, ValueError)) as error:
            translate(
                str(source_path),
                backend="directx",
                source_backend="hip",
                format_output=False,
            )

        assert feature in str(error.value)
        if isinstance(error.value, HipRecordSemanticError):
            assert (
                error.value.project_diagnostic_code
                == "project.translate.hip-record-semantics-unsupported"
            )
            assert error.value.missing_capabilities == (
                "hip.record-lifecycle-layout-lowering",
            )

    @pytest.mark.parametrize(
        ("name", "source", "feature"),
        [
            (
                "contextual-bool-if",
                hip_record_probe_source(
                    "class Flag { public: int value; explicit operator bool() const "
                    "{ return value != 0; } };",
                    "",
                    "Flag flag; flag.value=input[0]; if (flag) { output[0]=1; } "
                    "else { output[0]=0; }",
                ),
                None,
            ),
            (
                "contextual-bool-while",
                hip_record_probe_source(
                    "class Flag { public: int value; explicit operator bool() const "
                    "{ return value != 0; } };",
                    "",
                    "Flag flag; flag.value=input[0]; while (flag) { output[0]=1; "
                    "break; }",
                ),
                None,
            ),
            (
                "contextual-bool-for",
                hip_record_probe_source(
                    "class Flag { public: int value; explicit operator bool() const "
                    "{ return value != 0; } };",
                    "",
                    "Flag flag; flag.value=input[0]; for (; flag; ) { output[0]=1; "
                    "break; }",
                ),
                None,
            ),
            (
                "contextual-bool-do-while",
                hip_record_probe_source(
                    "class Flag { public: int value; explicit operator bool() const "
                    "{ return value != 0; } };",
                    "",
                    "Flag flag; flag.value=input[0]; do { output[0]=flag.value; "
                    "flag.value=0; } while (flag);",
                ),
                None,
            ),
            (
                "contextual-bool-ternary",
                hip_record_probe_source(
                    "class Flag { public: int value; explicit operator bool() const "
                    "{ return value != 0; } };",
                    "",
                    "Flag flag; flag.value=input[0]; "
                    "output[0]=flag ? input[1] : input[2];",
                ),
                None,
            ),
            (
                "integral-switch",
                hip_record_probe_source(
                    "class Index { public: int value; operator int() const "
                    "{ return value+1; } };",
                    "",
                    "Index index; index.value=input[0]; switch (index) { case 1: "
                    "output[0]=7; break; default: output[0]=9; }",
                ),
                None,
            ),
            (
                "integral-array-index",
                hip_record_probe_source(
                    "class Index { public: int value; operator int() const "
                    "{ return value & 1; } };",
                    "",
                    "int values[2]={input[0],input[1]}; Index index; "
                    "index.value=input[2]; output[0]=values[index];",
                ),
                None,
            ),
            (
                "free-plus",
                hip_record_probe_source(
                    "struct State { int value; };",
                    "int operator+(const State& left, const State& right) "
                    "{ return left.value+right.value+1; }",
                    "State left{input[0]}; State right{input[1]}; "
                    "output[0]=left+right;",
                ),
                None,
            ),
            (
                "free-equality",
                hip_record_probe_source(
                    "struct State { int value; };",
                    "bool operator==(const State& left, const State& right) "
                    "{ return left.value+1==right.value; }",
                    "State left{input[0]}; State right{input[1]}; "
                    "output[0]=(left==right) ? 1 : 0;",
                ),
                None,
            ),
            (
                "member-compound-plus",
                hip_record_probe_source(
                    "struct State { int value; State& operator+=(const State& other) "
                    "{ value+=other.value+1; return *this; } };",
                    "",
                    "State left{input[0]}; State right{input[1]}; left+=right; "
                    "output[0]=left.value;",
                ),
                None,
            ),
            (
                "free-compound-plus",
                hip_record_probe_source(
                    "struct State { int value; };",
                    "State& operator+=(State& left, const State& right) "
                    "{ left.value+=right.value+1; return left; }",
                    "State left{input[0]}; State right{input[1]}; left+=right; "
                    "output[0]=left.value;",
                ),
                None,
            ),
            (
                "member-subscript",
                hip_record_probe_source(
                    "struct State { int values[2]; int& operator[](int index) "
                    "{ return values[index]; } };",
                    "",
                    "State state{{input[0],input[1]}}; " "output[0]=state[input[2]&1];",
                ),
                None,
            ),
            (
                "const-member-subscript",
                hip_record_probe_source(
                    "struct State { int values[2]; int operator[](int index) const "
                    "{ return values[index]+1; } };",
                    "",
                    "const State state{{input[0],input[1]}}; "
                    "output[0]=state[input[2]&1];",
                ),
                None,
            ),
            (
                "call-operator",
                hip_record_probe_source(
                    "struct State { int value; int operator()(int extra) const "
                    "{ return value+extra+1; } };",
                    "",
                    "State state{input[0]}; output[0]=state(input[1]);",
                ),
                None,
            ),
            (
                "unsigned-bitfield",
                hip_record_probe_source(
                    "struct State { unsigned value : 3; };",
                    "",
                    "State state{}; state.value=static_cast<unsigned>(input[0]); "
                    "output[0]=int(state.value);",
                ),
                None,
            ),
            (
                "signed-bitfield",
                hip_record_probe_source(
                    "struct State { signed int value : 3; };",
                    "",
                    "State state{}; state.value=input[0]; output[0]=state.value;",
                ),
                None,
            ),
            (
                "adjacent-bitfields",
                hip_record_probe_source(
                    "struct State { unsigned low : 4; unsigned high : 4; };",
                    "",
                    "State state{}; state.low=static_cast<unsigned>(input[0]); "
                    "state.high=static_cast<unsigned>(input[1]); "
                    "output[0]=int(state.low+state.high);",
                ),
                None,
            ),
            (
                "reference-member",
                hip_record_probe_source(
                    "struct State { int& value; };",
                    "",
                    "int local=input[0]; State state{local}; local+=1; "
                    "output[0]=state.value;",
                ),
                "reference member",
            ),
            (
                "const-reference-member",
                hip_record_probe_source(
                    "struct State { const int& value; };",
                    "",
                    "int local=input[0]; State state{local}; local+=1; "
                    "output[0]=state.value;",
                ),
                "reference member",
            ),
            (
                "aliased-reference-member",
                hip_record_probe_source(
                    "struct State { using Ref = int&; Ref value; };",
                    "",
                    "int local=input[0]; State state{local}; local+=1; "
                    "output[0]=state.value;",
                ),
                "reference member",
            ),
            (
                "nested-bitfield-member",
                hip_record_probe_source(
                    "struct Inner { unsigned value : 3; }; "
                    "struct State { Inner inner; };",
                    "",
                    "State state{}; state.inner.value=static_cast<unsigned>(input[0]); "
                    "output[0]=int(state.inner.value);",
                ),
                None,
            ),
            (
                "inherited-reference-member",
                hip_record_probe_source(
                    "struct Base { int& value; }; struct State : Base { int own; };",
                    "",
                    "int local=input[0]; State state{{local}, input[1]}; local+=1; "
                    "output[0]=state.value+state.own;",
                ),
                "reference member",
            ),
            (
                "scalar-control",
                hip_record_probe_source(
                    "",
                    "",
                    "int value=input[0]; if (value) { value+=1; } "
                    "while (value<0) { value+=1; } "
                    "output[0]=value ? value : input[1];",
                ),
                None,
            ),
            (
                "unused-conversion-operator-control",
                hip_record_probe_source(
                    "class State { public: int value; explicit operator bool() const "
                    "{ return value != 0; } };",
                    "",
                    "State state; state.value=input[0]; output[0]=state.value;",
                ),
                None,
            ),
            (
                "full-width-member-control",
                hip_record_probe_source(
                    "struct State { unsigned low; unsigned high; };",
                    "",
                    "State state{}; state.low=static_cast<unsigned>(input[0]); "
                    "state.high=static_cast<unsigned>(input[1]); "
                    "output[0]=int(state.low+state.high);",
                ),
                None,
            ),
            (
                "plain-array-index-control",
                hip_record_probe_source(
                    "",
                    "",
                    "int values[2]={input[0],input[1]}; int index=input[2]&1; "
                    "output[0]=values[index];",
                ),
                None,
            ),
            (
                "record-array-index-control",
                hip_record_probe_source(
                    "struct State { int value; };",
                    "",
                    "State values[2]={{input[0]},{input[1]}}; int index=input[2]&1; "
                    "output[0]=values[index].value;",
                ),
                None,
            ),
            (
                "unused-bitfield-control",
                hip_record_probe_source(
                    "struct State { unsigned value : 3; };",
                    "",
                    "output[0]=input[0]+1;",
                ),
                None,
            ),
            (
                "unused-reference-member-control",
                hip_record_probe_source(
                    "struct State { int& value; };",
                    "",
                    "output[0]=input[0]+1;",
                ),
                None,
            ),
            (
                "nontrivial-default-constructor",
                hip_record_probe_source(
                    "class State { public: int value; State(): value(7) {} };",
                    "",
                    "State state; output[0]=state.value;",
                ),
                None,
            ),
            (
                "nontrivial-value-constructor",
                hip_record_probe_source(
                    "class State { public: int value; State(int v): value(v*2) {} };",
                    "",
                    "State state(input[0]); output[0]=state.value;",
                ),
                None,
            ),
            (
                "default-member-initializer",
                hip_record_probe_source(
                    "struct State { int value=11; };",
                    "",
                    "State state; output[0]=state.value;",
                ),
                None,
            ),
            (
                "custom-assignment",
                (
                    "struct State { int value; State& operator=(const State& other) "
                    "{ value=other.value+1; return *this; } }; "
                    "__global__ void probe(int* output) { State left{1}; "
                    "State right{2}; left=right; output[0]=left.value; }"
                ),
                None,
            ),
            (
                "overloaded-plus",
                (
                    "struct State { int value; int operator+(int other) const "
                    "{ return value+other+1; } }; __global__ void probe(int* output) "
                    "{ State state{1}; output[0]=state+1; }"
                ),
                None,
            ),
            (
                "nested-default-constructor",
                (
                    "class Inner { public: int value; Inner(): value(9) {} }; "
                    "struct Outer { Inner item; }; __global__ void probe(int* output) "
                    "{ Outer state; output[0]=state.item.value; }"
                ),
                None,
            ),
            (
                "partial-default-member",
                (
                    "struct State { int left; int right=9; }; "
                    "__global__ void probe(int* output) { State state{1}; "
                    "output[0]=state.right; }"
                ),
                None,
            ),
            (
                "custom-conversion-operator",
                hip_record_probe_source(
                    "class State { public: int value; explicit operator int() const "
                    "{ return value+3; } };",
                    "",
                    "State state; state.value=input[0]; "
                    "output[0]=static_cast<int>(state);",
                ),
                None,
            ),
            (
                "implicit-conversion-variable",
                (
                    "class State { public: int value; operator int() const "
                    "{ return value+1; } }; __global__ void probe(int* output) "
                    "{ State state; state.value=1; int value=state; output[0]=value; }"
                ),
                None,
            ),
            (
                "implicit-conversion-binary",
                (
                    "class State { public: int value; operator int() const "
                    "{ return value+1; } }; __global__ void probe(int* output) "
                    "{ State state; state.value=1; output[0]=state+1; }"
                ),
                None,
            ),
            (
                "implicit-conversion-return",
                (
                    "class State { public: int value; operator int() const "
                    "{ return value+1; } }; int consume(State state) { return state; } "
                    "__global__ void probe(int* output) { State state; state.value=1; "
                    "output[0]=consume(state); }"
                ),
                None,
            ),
        ],
    )
    def test_native_valid_record_operator_and_layout_semantics(
        self, tmp_path, name, source, feature
    ):
        source_path = tmp_path / f"{name}.hip"
        source_path.write_text(source, encoding="utf-8")
        clang = shutil.which("clang++")
        if clang is not None:
            native = subprocess.run(
                [
                    clang,
                    "-x",
                    "c++",
                    "-std=c++17",
                    "-Werror",
                    "-D__global__=",
                    *HOST_STL_FLAGS,
                    "-fsyntax-only",
                    str(source_path),
                ],
                capture_output=True,
                check=False,
                text=True,
            )
            assert native.returncode == 0, native.stderr

        if feature is not None:
            with pytest.raises(HipRecordSemanticError, match=feature):
                translate(
                    str(source_path),
                    backend="directx",
                    source_backend="hip",
                    format_output=False,
                )
            return

        hlsl = translate(
            str(source_path),
            backend="directx",
            source_backend="hip",
            format_output=False,
        )
        assert "CSMain" in hlsl
        glslang = shutil.which("glslangValidator")
        if glslang is None:
            return
        hlsl_path = tmp_path / f"{name}.hlsl"
        spirv_path = tmp_path / f"{name}.spv"
        hlsl_path.write_text(hlsl, encoding="utf-8")
        validation = subprocess.run(
            [
                glslang,
                "-D",
                "-S",
                "comp",
                "-e",
                "CSMain",
                "-V",
                str(hlsl_path),
                "-o",
                str(spirv_path),
            ],
            capture_output=True,
            check=False,
            text=True,
        )
        assert validation.returncode == 0, validation.stdout + validation.stderr
        assert spirv_path.stat().st_size > 0

    def test_unused_record_lifecycle_declarations_remain_translatable(self):
        code = """
        class State {
        public:
            int value = 3;
            State(): value(7) {}
            ~State() {}
            explicit operator int() const { return value; }
        };
        int host(int value) { return value + 1; }
        """
        ast = HipParser(HipLexer(code).tokenize()).parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "struct State {\n    i32 value;\n};" in result
        assert "i32 host(i32 value)" in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_explicit_aggregate_member_overrides_default_initializer(self):
        code = """
        struct State { int value = 11; };
        int host(int value) {
            State state{value};
            return state.value;
        }
        """
        ast = HipParser(HipLexer(code).tokenize()).parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "var state: State = {value};" in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    @pytest.mark.parametrize(
        ("name", "source", "feature"),
        [
            (
                "destructor-use",
                "class State { public: int value; ~State() { value=0; } }; "
                "__global__ void probe(int* output) { State state; "
                "state.value=1; output[0]=state.value; }",
                "destructor",
            ),
            (
                "derived-return",
                "struct Base { int value; }; struct Derived : Base { int extra; }; "
                "Base make(Derived value) { return value; } "
                "__global__ void probe(int* output) { Derived state{{1},2}; "
                "Base base=make(state); output[0]=base.value; }",
                "derived-to-base value",
            ),
            (
                "derived-assignment",
                "struct Base { int value; }; struct Derived : Base { int extra; }; "
                "__global__ void probe(int* output) { Base base{1}; "
                "Derived state; state.value=2; state.extra=3; "
                "base=state; output[0]=base.value; }",
                "derived-to-base assignment",
            ),
        ],
    )
    def test_native_valid_adjacent_record_semantics_fail_closed(
        self, tmp_path, name, source, feature
    ):
        source_path = tmp_path / f"{name}.hip"
        source_path.write_text(source, encoding="utf-8")
        clang = shutil.which("clang++")
        if clang is not None:
            native = subprocess.run(
                [
                    clang,
                    "-x",
                    "c++",
                    "-std=c++17",
                    "-Werror",
                    "-D__global__=",
                    *HOST_STL_FLAGS,
                    "-fsyntax-only",
                    str(source_path),
                ],
                capture_output=True,
                check=False,
                text=True,
            )
            assert native.returncode == 0, native.stderr

        with pytest.raises(HipRecordSemanticError, match=feature):
            translate(
                str(source_path),
                backend="directx",
                source_backend="hip",
                format_output=False,
            )

    @pytest.mark.parametrize(
        ("name", "source", "feature"),
        [
            (
                "nested-mutable-static",
                "struct Inner { static int value; }; int Inner::value=1; "
                "struct Outer { Inner inner; }; __global__ void probe(int* output) "
                "{ Outer state; state.inner.value+=1; "
                "output[0]=state.inner.value; }",
                "static record state",
            ),
            (
                "derived-aggregate-initialization",
                "struct Base { int value; }; struct Derived : Base { int extra; }; "
                "__global__ void probe(int* output) { Derived state{{1},2}; "
                "output[0]=state.value+state.extra; }",
                "base subobject aggregate initialization",
            ),
        ],
    )
    def test_native_valid_nested_record_semantics_fail_closed(
        self, tmp_path, name, source, feature
    ):
        source_path = tmp_path / f"{name}.hip"
        source_path.write_text(source, encoding="utf-8")
        clang = shutil.which("clang++")
        if clang is not None:
            native = subprocess.run(
                [
                    clang,
                    "-x",
                    "c++",
                    "-std=c++17",
                    "-Werror",
                    "-D__global__=",
                    *HOST_STL_FLAGS,
                    "-fsyntax-only",
                    str(source_path),
                ],
                capture_output=True,
                check=False,
                text=True,
            )
            assert native.returncode == 0, native.stderr

        with pytest.raises(HipRecordSemanticError, match=feature):
            translate(
                str(source_path),
                backend="directx",
                source_backend="hip",
                format_output=False,
            )

    def test_union_array_objects_track_independent_active_members(self):
        code = """
        union Bits { int value; unsigned bits; };
        __global__ void probe(int* output) {
            Bits values[2];
            values[0].value = 1;
            values[1].bits = 2u;
            output[0] = values[0].value + int(values[1].bits);
        }
        """
        ast = HipParser(HipLexer(code).tokenize()).parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "values[0].value = 1;" in result
        assert "values[1].bits = 2u;" in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_union_shadowed_in_a_nested_block_tracks_its_own_active_member(self):
        # The nested block keeps its scope, so each union object has its own active member.
        code = """
        union Bits { int value; unsigned bits; };
        __global__ void probe(int* output) {
            Bits value;
            value.value = 1;
            {
                Bits value;
                value.bits = 2u;
                output[0] = int(value.bits);
            }
            output[1] = value.value;
        }
        """
        ast = HipParser(HipLexer(code).tokenize()).parse()

        result = HipToCrossGLConverter().generate(ast)

        compact = " ".join(result.split())
        assert (
            "{ var value: Bits; value.bits = 2u; output[0] = i32(value.bits); } "
            "output[1] = value.value;"
        ) in compact
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_dynamic_union_array_object_keeps_its_layout_contract(self):
        # A named union carries the union layout contract, so no member needs to be shown active.
        code = """
        union Bits { int value; unsigned bits; };
        __global__ void probe(int* output, int index) {
            Bits values[2];
            values[index].value = 1;
            output[0] = values[index].value;
        }
        """
        ast = HipParser(HipLexer(code).tokenize()).parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "@union_layout(4, 4, little_endian, hip) struct Bits {" in result
        assert "values[index].value = 1;" in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_inherited_fields_remain_translatable_without_base_aggregate_init(self):
        code = """
        struct Base { int value; };
        struct Derived : Base { int extra; };
        __global__ void probe(int* output) {
            Derived state;
            state.value = 1;
            state.extra = 2;
            output[0] = state.value + state.extra;
        }
        """
        ast = HipParser(HipLexer(code).tokenize()).parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "struct Derived {\n    i32 value;\n    i32 extra;\n};" in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_object_qualified_record_constexpr_is_folded(self):
        code = """
        struct Inner { static constexpr int value = 3; };
        struct Outer { Inner inner; };
        __global__ void probe(int* output) {
            Outer state;
            output[0] = state.inner.value;
        }
        """
        ast = HipParser(HipLexer(code).tokenize()).parse()

        result = HipToCrossGLConverter().generate(ast)

        assert "output[0] = 3;" in result
        assert "state.inner.value" not in result
        CrossGLParser(CrossGLLexer(result).tokens).parse()

    def test_native_valid_union_reference_alias_names_the_union(self, tmp_path):
        source_path = tmp_path / "union-reference-alias.hip"
        source_path.write_text(
            "union Bits { int value; unsigned bits; }; "
            "__global__ void probe(int* output) { Bits value; Bits& alias=value; "
            "alias.value=1; output[0]=int(value.bits); }",
            encoding="utf-8",
        )
        hlsl = translate(
            str(source_path),
            backend="directx",
            source_backend="hip",
            format_output=False,
        )
        assert "alias" not in hlsl

    @pytest.mark.parametrize(
        ("name", "source"),
        [
            (
                "union-helper-value-flow",
                "union Bits { int value; unsigned bits; }; "
                "int read(Bits value) { return int(value.bits); } "
                "__global__ void probe(int* output) { Bits value; value.value=1; "
                "output[0]=read(value); }",
            ),
            (
                "union-copy",
                "union Bits { int value; unsigned bits; }; "
                "__global__ void probe(int* output) { Bits value; value.value=1; "
                "Bits copy=value; output[0]=int(copy.bits); }",
            ),
            (
                "union-assignment",
                "union Bits { int value; unsigned bits; }; "
                "__global__ void probe(int* output) { Bits value; value.value=1; "
                "Bits copy; copy.bits=2u; copy=value; output[0]=int(copy.bits); }",
            ),
            (
                "union-return",
                "union Bits { int value; unsigned bits; }; "
                "Bits make() { Bits value; value.value=1; return value; } "
                "__global__ void probe(int* output) { Bits value=make(); "
                "output[0]=int(value.bits); }",
            ),
            (
                "union-ternary-copy",
                "union Bits { int value; unsigned bits; }; "
                "__global__ void probe(int* output, int condition) { "
                "Bits left; left.value=1; Bits right; right.bits=2u; "
                "Bits value=condition?left:right; output[0]=value.value; }",
            ),
            (
                "nested-union-copy",
                "union Bits { int value; unsigned bits; }; "
                "struct Outer { Bits bits; }; "
                "__global__ void probe(int* output) { Outer left; "
                "left.bits.value=1; Outer right=left; "
                "output[0]=int(right.bits.bits); }",
            ),
        ],
    )
    def test_native_valid_union_value_flows_keep_the_layout_contract(
        self, tmp_path, name, source
    ):
        source_path = tmp_path / f"{name}.hip"
        source_path.write_text(source, encoding="utf-8")
        clang = shutil.which("clang++")
        if clang is not None:
            native = subprocess.run(
                [
                    clang,
                    "-x",
                    "c++",
                    "-std=c++17",
                    "-Werror",
                    "-D__global__=",
                    *HOST_STL_FLAGS,
                    "-fsyntax-only",
                    str(source_path),
                ],
                capture_output=True,
                check=False,
                text=True,
            )
            assert native.returncode == 0, native.stderr

        crossgl = translate(
            str(source_path), backend="cgl", source_backend="hip", format_output=False
        )
        assert "@union_layout(4, 4, little_endian, hip) struct Bits {" in crossgl
        hlsl = translate(
            str(source_path),
            backend="directx",
            source_backend="hip",
            format_output=False,
        )
        assert "CrossGLUnionStorage" in hlsl

    @pytest.mark.parametrize(
        ("name", "source", "feature"),
        [
            (
                "local-record-reference-mutation",
                hip_record_probe_source(
                    "struct State { int value; };",
                    "",
                    "State state{input[0]}; State& alias=state; "
                    "alias.value+=input[1]; output[0]=state.value;",
                ),
                None,
            ),
            (
                "function-reference-mutation",
                hip_record_probe_source(
                    "struct State { int value; };",
                    "void increment(State& state, int delta) "
                    "{ state.value+=delta; }",
                    "State state{input[0]}; increment(state,input[1]); "
                    "output[0]=state.value;",
                ),
                None,
            ),
            (
                "reference-return",
                hip_record_probe_source(
                    "struct State { int value; };",
                    "State& identity(State& state) { return state; }",
                    "State state{input[0]}; State& alias=identity(state); "
                    "alias.value+=input[1]; output[0]=state.value;",
                ),
                None,
            ),
            (
                "nested-reference-parameter",
                hip_record_probe_source(
                    "struct Inner { int value; }; " "struct Outer { Inner inner; };",
                    "void increment(Inner& inner, int delta) "
                    "{ inner.value+=delta; }",
                    "Outer state{{input[0]}}; increment(state.inner,input[1]); "
                    "output[0]=state.inner.value;",
                ),
                None,
            ),
            (
                "polymorphic-resource",
                "struct State { virtual int read() const { return value; } "
                "int value; }; __global__ void probe(const State* states, "
                "int* output) { output[0]=states[1].value; }",
                "polymorphic record",
            ),
            (
                "virtual-destructor-resource",
                "struct State { virtual ~State() {} int value; }; "
                "__global__ void probe(const State* states, int* output) "
                "{ output[0]=states[1].value; }",
                "polymorphic record",
            ),
            (
                "polymorphic-base-resource",
                "struct Base { virtual int tag() const { return 1; } int base; }; "
                "struct State : Base { int value; }; "
                "__global__ void probe(const State* states, int* output) "
                "{ output[0]=states[1].base+states[1].value; }",
                "polymorphic record",
            ),
            (
                "nested-polymorphic-resource",
                "struct Poly { virtual int tag() const { return 1; } int payload; }; "
                "struct State { Poly poly; int value; }; "
                "__global__ void probe(const State* states, int* output) "
                "{ output[0]=states[1].poly.payload+states[1].value; }",
                "polymorphic record",
            ),
            (
                "record-alignas-resource",
                "struct alignas(16) State { int first; int second; }; "
                "__global__ void probe(const State* states, int* output) "
                "{ output[0]=states[1].second; }",
                None,
            ),
            (
                "member-alignas-resource",
                "struct State { int first; alignas(16) int second; }; "
                "__global__ void probe(const State* states, int* output) "
                "{ output[0]=states[1].second; }",
                None,
            ),
            (
                "pragma-packed-resource",
                "#pragma pack(push, 1)\n"
                "struct State { unsigned char tag; int value; };\n"
                "#pragma pack(pop)\n"
                "__global__ void probe(const State* states, int* output) "
                "{ output[0]=states[1].value; }",
                "packing of its structs",
            ),
            (
                "gnu-packed-resource",
                "struct __attribute__((packed)) State "
                "{ unsigned char tag; int value; }; "
                "__global__ void probe(const State* states, int* output) "
                "{ output[0]=states[1].value; }",
                "packing of its structs",
            ),
            (
                "bool-resource",
                "struct State { bool flag; }; "
                "__global__ void probe(const State* states, int* output) "
                "{ output[0]=states[1].flag ? 1 : 0; }",
                None,
            ),
            (
                "sizeof-record",
                hip_record_probe_source(
                    "struct alignas(16) State { int value; };",
                    "",
                    "output[0]=int(sizeof(State));",
                ),
                None,
            ),
            (
                "alignof-record",
                hip_record_probe_source(
                    "struct alignas(16) State { int value; };",
                    "",
                    "output[0]=int(alignof(State));",
                ),
                None,
            ),
            (
                "offsetof-record",
                hip_record_probe_source(
                    "struct State { int first; alignas(16) int second; };",
                    "",
                    "output[0]=int(__builtin_offsetof(State, second));",
                ),
                None,
            ),
            (
                "member-arrow",
                hip_record_probe_source(
                    "struct Payload { int value; }; "
                    "struct Box { Payload payload; Payload* operator->() "
                    "{ return &payload; } };",
                    "",
                    "Box box{{input[0]}}; output[0]=box->value;",
                ),
                "overloaded operator '->'",
            ),
            (
                "const-reference-control",
                hip_record_probe_source(
                    "struct State { int value; };",
                    "int read(const State& state) { return state.value; }",
                    "State state{input[0]}; output[0]=read(state);",
                ),
                None,
            ),
            (
                "by-value-control",
                hip_record_probe_source(
                    "struct State { int value; };",
                    "State increment(State state, int delta) "
                    "{ state.value+=delta; return state; }",
                    "State state{input[0]}; "
                    "State result=increment(state,input[1]); "
                    "output[0]=result.value;",
                ),
                None,
            ),
            (
                "plain-resource-control",
                "struct State { int first; int second; }; "
                "__global__ void probe(const State* states, int* output) "
                "{ output[0]=states[1].first+states[1].second; }",
                None,
            ),
            (
                "unused-virtual-control",
                hip_record_probe_source(
                    "struct State { virtual int unused() const "
                    "{ return value+1; } int value; };",
                    "",
                    "State state; state.value=input[0]; output[0]=state.value;",
                ),
                None,
            ),
            (
                "unused-arrow-control",
                hip_record_probe_source(
                    "struct State { int value; State* operator->() "
                    "{ return this; } };",
                    "",
                    "State state{input[0]}; output[0]=state.value;",
                ),
                None,
            ),
        ],
    )
    def test_native_valid_record_alias_abi_and_representation_semantics(
        self, tmp_path, name, source, feature
    ):
        source_path = tmp_path / f"{name}.hip"
        source_path.write_text(source, encoding="utf-8")
        clang = shutil.which("clang++")
        if clang is not None:
            native = subprocess.run(
                [
                    clang,
                    "-x",
                    "c++",
                    "-std=c++17",
                    "-Werror",
                    "-D__global__=",
                    *HOST_STL_FLAGS,
                    "-fsyntax-only",
                    str(source_path),
                ],
                capture_output=True,
                check=False,
                text=True,
            )
            assert native.returncode == 0, native.stderr

        if feature is not None:
            with pytest.raises(
                (HipRecordSemanticError, KernelBufferLayoutError), match=feature
            ):
                translate(
                    str(source_path),
                    backend="directx",
                    source_backend="hip",
                    format_output=False,
                )
            return

        hlsl = translate(
            str(source_path),
            backend="directx",
            source_backend="hip",
            format_output=False,
        )
        assert "CSMain" in hlsl
        glslang = shutil.which("glslangValidator")
        if glslang is None:
            return
        hlsl_path = tmp_path / f"{name}.hlsl"
        spirv_path = tmp_path / f"{name}.spv"
        hlsl_path.write_text(hlsl, encoding="utf-8")
        validation = subprocess.run(
            [
                glslang,
                "-D",
                "-S",
                "comp",
                "-e",
                "CSMain",
                "-V",
                str(hlsl_path),
                "-o",
                str(spirv_path),
            ],
            capture_output=True,
            check=False,
            text=True,
        )
        assert validation.returncode == 0, validation.stdout + validation.stderr
        assert spirv_path.stat().st_size > 0

    @pytest.mark.parametrize(
        ("name", "source", "feature"),
        [
            (
                "using-local-record-reference",
                hip_record_probe_source(
                    "struct State { int value; }; using Ref = State&;",
                    "",
                    "State state{input[0]}; Ref alias=state; "
                    "alias.value+=input[1]; output[0]=state.value;",
                ),
                None,
            ),
            (
                "using-reference-parameter",
                hip_record_probe_source(
                    "struct State { int value; }; using Ref = State&;",
                    "void increment(Ref state, int delta) { state.value+=delta; }",
                    "State state{input[0]}; increment(state,input[1]); "
                    "output[0]=state.value;",
                ),
                None,
            ),
            (
                "using-reference-return",
                hip_record_probe_source(
                    "struct State { int value; }; using Ref = State&;",
                    "Ref identity(Ref state) { return state; }",
                    "State state{input[0]}; Ref alias=identity(state); "
                    "alias.value+=input[1]; output[0]=state.value;",
                ),
                "non-const record reference",
            ),
            (
                "typedef-local-record-reference",
                hip_record_probe_source(
                    "struct State { int value; }; typedef State& Ref;",
                    "",
                    "State state{input[0]}; Ref alias=state; "
                    "alias.value+=input[1]; output[0]=state.value;",
                ),
                None,
            ),
            (
                "using-kernel-record-reference",
                "struct State { int value; }; using Ref = State&; "
                "__global__ void probe(Ref state, int* output) "
                "{ output[0]=state.value; }",
                "non-const kernel record reference",
            ),
            (
                "using-rvalue-record-reference",
                hip_record_probe_source(
                    "struct State { int value; }; using Ref = State&&;",
                    "",
                    "State state{input[0]}; "
                    "Ref alias=static_cast<State&&>(state); "
                    "alias.value+=input[1]; output[0]=state.value;",
                ),
                None,
            ),
            (
                "recursive-using-record-reference",
                hip_record_probe_source(
                    "struct State { int value; }; using Value = State; "
                    "using Ref = Value&; using Alias = Ref;",
                    "",
                    "State state{input[0]}; Alias alias=state; "
                    "alias.value+=input[1]; output[0]=state.value;",
                ),
                None,
            ),
            (
                "external-char-record",
                "struct State { char value; }; "
                "__global__ void probe(const State* states, int* output) "
                "{ output[0]=states[1].value; }",
                None,
            ),
            (
                "external-aliased-byte-record",
                "using Byte = unsigned char; struct State { Byte value; }; "
                "__global__ void probe(const State* states, int* output) "
                "{ output[0]=states[1].value; }",
                None,
            ),
            (
                "external-short-record",
                "struct State { short value; }; "
                "__global__ void probe(const State* states, int* output) "
                "{ output[0]=states[1].value; }",
                None,
            ),
            (
                "external-narrow-array-record",
                "struct State { unsigned short values[3]; }; "
                "__global__ void probe(const State* states, int* output) "
                "{ output[0]=states[1].values[2]; }",
                None,
            ),
            (
                "external-narrow-enum-record",
                "enum class Tiny : unsigned char { Zero=0, One=1 }; "
                "struct State { Tiny value; }; "
                "__global__ void probe(const State* states, int* output) "
                "{ output[0]=int(states[1].value); }",
                None,
            ),
            (
                "external-recursive-aliased-array-record",
                "using Word = unsigned short; using Words = Word[2]; "
                "struct Inner { Words values; }; struct State { Inner inner; }; "
                "__global__ void probe(const State* states, int* output) "
                "{ output[0]=states[1].inner.values[1]; }",
                None,
            ),
            (
                "external-nested-std-array-narrow-record",
                "#include <array>\n"
                "struct State { "
                "std::array<std::array<unsigned short, 2>, 2> values; }; "
                "__global__ void probe(const State* states, int* output) "
                "{ output[0]=states[1].values[0][0]; }",
                None,
            ),
            (
                "external-generic-vector-narrow-record",
                "template <typename T> struct vec2 { T x; T y; }; "
                "struct State { vec2<short> value; }; "
                "__global__ void probe(const State* states, int* output) "
                "{ output[0]=states[1].value.x; }",
                None,
            ),
            (
                "external-nested-std-array-bool-record",
                "#include <array>\n"
                "struct State { std::array<std::array<bool, 2>, 2> values; }; "
                "__global__ void probe(const State* states, int* output) "
                "{ output[0]=states[1].values[0][0] ? 1 : 0; }",
                None,
            ),
            (
                "external-signed-short-int-record",
                "struct State { signed short int value; }; "
                "__global__ void probe(const State* states, int* output) "
                "{ output[0]=states[1].value; }",
                None,
            ),
            (
                "external-reordered-narrow-integer-record",
                "struct State { short unsigned int first; char signed second; }; "
                "__global__ void probe(const State* states, int* output) "
                "{ output[0]=states[1].first+states[1].second; }",
                None,
            ),
            (
                "external-postfix-aligned-record",
                "struct State { int value; } __attribute__((aligned(16))); "
                "__global__ void probe(const State* states, int* output) "
                "{ output[0]=states[1].value; }",
                None,
            ),
            (
                "local-postfix-aligned-record-control",
                hip_record_probe_source(
                    "struct State { int value; } " "__attribute__((aligned(16)));",
                    "",
                    "State state{}; state.value=input[0]; output[0]=state.value;",
                ),
                None,
            ),
            (
                "const-reference-alias-control",
                hip_record_probe_source(
                    "struct State { int value; }; using Value = const State; "
                    "using ConstRef = Value&;",
                    "int read(ConstRef state) { return state.value; }",
                    "State state{input[0]}; output[0]=read(state);",
                ),
                None,
            ),
        ],
    )
    def test_native_valid_aliased_record_references_and_narrow_external_abi(
        self, tmp_path, name, source, feature
    ):
        source_path = tmp_path / f"{name}.hip"
        source_path.write_text(source, encoding="utf-8")
        clang = shutil.which("clang++")
        if clang is not None:
            native = subprocess.run(
                [
                    clang,
                    "-x",
                    "c++",
                    "-std=c++17",
                    "-Werror",
                    "-D__global__=",
                    *HOST_STL_FLAGS,
                    "-fsyntax-only",
                    str(source_path),
                ],
                capture_output=True,
                check=False,
                text=True,
            )
            assert native.returncode == 0, native.stderr

        if feature is not None:
            with pytest.raises(HipRecordSemanticError, match=feature):
                translate(
                    str(source_path),
                    backend="directx",
                    source_backend="hip",
                    format_output=False,
                )
            return

        hlsl = translate(
            str(source_path),
            backend="directx",
            source_backend="hip",
            format_output=False,
        )
        HLSLParser(HLSLLexer(hlsl).tokenize()).parse()
        glslang = shutil.which("glslangValidator")
        if glslang is None or "int16_t" in hlsl:
            # glslang's HLSL has no 16-bit integers. test_cuda_bool_buffers.py runs such members through DXC.
            return
        hlsl_path = tmp_path / f"{name}.hlsl"
        spirv_path = tmp_path / f"{name}.spv"
        hlsl_path.write_text(hlsl, encoding="utf-8")
        validation = subprocess.run(
            [
                glslang,
                "-D",
                "-S",
                "comp",
                "-e",
                "CSMain",
                "-V",
                str(hlsl_path),
                "-o",
                str(spirv_path),
            ],
            capture_output=True,
            check=False,
            text=True,
        )
        assert validation.returncode == 0, validation.stdout + validation.stderr
        assert spirv_path.stat().st_size > 0

    def test_native_valid_fixed_scalar_representation_queries_lower_to_constants(
        self, tmp_path
    ):
        source = """
        using Count = int;
        __global__ void probe(int* output) {
            int value = 7;
            output[0] = int(
                sizeof(bool) + sizeof(char) + sizeof(unsigned short) +
                sizeof(int) + sizeof(long long) + sizeof(float) +
                sizeof(double) + sizeof(Count) + sizeof(value) + alignof(float)
            );
        }
        """
        source_path = tmp_path / "fixed-scalar-representation-queries.hip"
        source_path.write_text(source, encoding="utf-8")

        clang = shutil.which("clang++")
        if clang is not None:
            native = subprocess.run(
                [
                    clang,
                    "-x",
                    "c++",
                    "-std=c++17",
                    "-Werror",
                    "-D__global__=",
                    *HOST_STL_FLAGS,
                    "-fsyntax-only",
                    str(source_path),
                ],
                capture_output=True,
                check=False,
                text=True,
            )
            assert native.returncode == 0, native.stderr

        hlsl = translate(
            str(source_path),
            backend="directx",
            source_backend="hip",
            format_output=False,
        )
        assert "sizeof" not in hlsl
        assert "alignof" not in hlsl
        HLSLParser(HLSLLexer(hlsl).tokenize()).parse()

        glslang = shutil.which("glslangValidator")
        if glslang is None:
            return
        hlsl_path = tmp_path / "fixed-scalar-representation-queries.hlsl"
        spirv_path = tmp_path / "fixed-scalar-representation-queries.spv"
        hlsl_path.write_text(hlsl, encoding="utf-8")
        validation = subprocess.run(
            [
                glslang,
                "-D",
                "-S",
                "comp",
                "-e",
                "CSMain",
                "-V",
                str(hlsl_path),
                "-o",
                str(spirv_path),
            ],
            capture_output=True,
            check=False,
            text=True,
        )
        assert validation.returncode == 0, validation.stdout + validation.stderr
        assert spirv_path.stat().st_size > 0


STRUCT_KEYWORD_MEMBER_HIP = """
struct Inner { float x; float y; };
struct Outer { struct Inner inner; int k; };
__global__ void probe(float* outp) {
    Outer o;
    o.inner.x = 1.0f; o.inner.y = 2.0f; o.k = 3;
    outp[threadIdx.x] = o.inner.y + (float)o.k;
}
"""


def test_hip_struct_keyword_member_names_the_earlier_record(tmp_path):
    source = tmp_path / "probe.hip"
    source.write_text(STRUCT_KEYWORD_MEMBER_HIP, encoding="utf-8")

    crossgl = translate(str(source), backend="cgl", save_shader=None)

    assert crossgl.count("struct Inner {") == 1
    assert "    Inner inner;" in crossgl


def test_hip_struct_keyword_member_declarators_share_the_earlier_record(tmp_path):
    source = tmp_path / "probe.hip"
    source.write_text(
        """
struct Inner { float x; };
struct Outer { struct Inner a; struct Inner b, c; struct Inner* p; };
__global__ void probe(float* outp) {
    Outer o; o.a.x = 1.0f; o.b.x = 2.0f; o.c.x = 3.0f;
    outp[threadIdx.x] = o.a.x + o.b.x + o.c.x;
}
""",
        encoding="utf-8",
    )

    crossgl = translate(str(source), backend="cgl", save_shader=None)

    assert crossgl.count("struct Inner {") == 1
    for member in ("Inner a;", "Inner b;", "Inner c;", "ptr<Inner> p;"):
        assert member in crossgl


def test_hip_struct_keyword_member_reaches_every_target(tmp_path):
    source = tmp_path / "probe.hip"
    source.write_text(STRUCT_KEYWORD_MEMBER_HIP, encoding="utf-8")

    metal = translate(str(source), backend="metal", save_shader=None)
    directx = translate(str(source), backend="directx", save_shader=None)
    vulkan = translate(str(source), backend="vulkan", save_shader=None)

    for text in (metal, directx):
        assert len(re.findall(r"struct Inner\s*\{", text)) == 1
        assert "Inner inner;" in text
    assert len(re.findall(r'OpName %\S+ "Inner"', vulkan)) == 1
    assert re.search(r'OpMemberName %\S+ 0 "inner"', vulkan)


def test_hip_function_local_struct_keyword_names_the_earlier_record(tmp_path):
    source = tmp_path / "probe.hip"
    source.write_text(
        """
struct Inner { float x; };
__global__ void probe(float* outp) {
    struct Inner a;
    a.x = 2.0f;
    outp[threadIdx.x] = a.x;
}
""",
        encoding="utf-8",
    )

    crossgl = translate(str(source), backend="cgl", save_shader=None)
    metal = translate(str(source), backend="metal", save_shader=None)

    assert crossgl.count("struct Inner {") == 1
    assert "var a: Inner;" in crossgl
    assert "probe_Inner" not in crossgl
    assert "probe_Inner" not in metal
    assert "Inner a;" in metal


@pytest.mark.parametrize(
    "source_text, record, declared",
    [
        (
            "struct Never;\nstruct Outer { struct Never n; float k; };\n"
            "__global__ void probe(float* outp) { Outer o; o.k = 3.0f; outp[0] = o.k; }\n",
            "Never",
            "'n' in 'Outer'",
        ),
        (
            "union Never;\n"
            "__global__ void probe(float* outp) { union Never v; outp[0] = 1.0f; }\n",
            "Never",
            "'v' in 'probe'",
        ),
        (
            "struct Never;\nstruct Never g;\n"
            "__global__ void probe(float* outp) { outp[0] = 1.0f; }\n",
            "Never",
            "'g'",
        ),
        (
            "struct Later;\nstruct Outer { struct Later n; float k; };\n"
            "struct Later { float x; };\n"
            "__global__ void probe(float* outp) { Outer o; o.k = 3.0f; outp[0] = o.k; }\n",
            "Later",
            "'n' in 'Outer'",
        ),
        (
            "struct Never;\n"
            "__device__ float use(struct Never n) { return 1.0f; }\n"
            "__global__ void probe(float* outp) { outp[0] = 1.0f; }\n",
            "Never",
            "'n' in 'use'",
        ),
        (
            "struct Node { struct Node n; float k; };\n"
            "__global__ void probe(float* outp) { outp[0] = 1.0f; }\n",
            "Node",
            "'n' in 'Node'",
        ),
    ],
)
def test_hip_record_without_a_body_is_refused_when_used_by_value(
    tmp_path, source_text, record, declared
):
    source = tmp_path / "probe.hip"
    source.write_text(source_text, encoding="utf-8")

    with pytest.raises(HipRecordSemanticError) as raised:
        translate(str(source), backend="cgl", save_shader=None)

    assert raised.value.record_name == record
    assert declared in str(raised.value)


@pytest.mark.parametrize(
    "source_text",
    [
        "struct Never;\nstruct Outer { struct Never* n; float k; };\n"
        "__global__ void probe(float* outp) { Outer o; o.k = 3.0f; outp[0] = o.k; }\n",
        "struct Later;\nstruct Later { float x; };\nstruct Outer { struct Later n; float k; };\n"
        "__global__ void probe(float* outp) { Outer o; o.k = 3.0f; outp[0] = o.k; }\n",
        "struct Never;\n"
        "__global__ void probe(float* outp, struct Never* p) { outp[0] = 1.0f; }\n",
        "struct Never;\n__device__ float use(struct Never n);\n"
        "__global__ void probe(float* outp) { outp[0] = 1.0f; }\n",
        "struct Node { struct Node* next; float k; };\n"
        "__global__ void probe(float* outp) { Node n; n.k = 1.0f; outp[0] = n.k; }\n",
    ],
)
def test_hip_record_without_a_body_stays_accepted_behind_a_pointer_or_once_completed(
    tmp_path, source_text
):
    source = tmp_path / "probe.hip"
    source.write_text(source_text, encoding="utf-8")

    assert translate(str(source), backend="cgl", save_shader=None)


def test_hip_record_with_a_body_and_declarators_is_still_declared(tmp_path):
    source = tmp_path / "probe.hip"
    source.write_text(
        """
struct Both { float a; } both;
__global__ void probe(float* outp) { both.a = 4.0f; outp[threadIdx.x] = both.a; }
""",
        encoding="utf-8",
    )

    crossgl = translate(str(source), backend="cgl", save_shader=None)

    assert "struct Both {" in crossgl
    assert "var both: Both;" in crossgl
