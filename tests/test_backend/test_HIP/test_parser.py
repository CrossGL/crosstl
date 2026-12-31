import pytest

from crosstl.backend.CUDA.local_memory_spaces import LocalMemorySpaceError
from crosstl.backend.HIP.HipAst import (
    ArrayAccessNode,
    AssignmentNode,
    AtomicOperationNode,
    BinaryOpNode,
    CastNode,
    DeleteNode,
    DesignatedInitializerNode,
    DoWhileNode,
    EnumNode,
    ForNode,
    FunctionCallNode,
    FunctionNode,
    HipAsmNode,
    HipBuiltinNode,
    IfNode,
    InitializerListNode,
    KernelLaunchNode,
    KernelNode,
    MemberAccessNode,
    NewNode,
    RangeForNode,
    ReturnNode,
    StructNode,
    SwitchNode,
    SyncNode,
    TernaryOpNode,
    TypeAliasNode,
    UnaryOpNode,
    VariableNode,
    WhileNode,
)
from crosstl.backend.HIP.HipLexer import HipLexer
from crosstl.backend.HIP.HipParser import HipParser, HipProgramNode
from crosstl.translator.refusals import HipSyntaxError


class TestHipParser:
    def parse_code(self, code):
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        return parser.parse()

    @pytest.mark.parametrize(
        "preceding",
        [
            "struct Header { int count, int32_t; };",
            "union Header { int int32_t; };",
            "class Header { enum { int32_t = 3 }; };",
            "enum class Kind { int32_t };",
            "enum struct Kind { int32_t };",
            "typedef enum class Kind { int32_t } Tag;",
            "namespace detail { constexpr int int32_t = 5; }",
        ],
    )
    def test_closed_scope_preserves_a_header_cast(self, preceding):
        code = (
            preceding + " __global__ void k(int* o) { int x = 7; o[0] = (int32_t)-x; }"
        )
        assigned = self.parse_code(code).statements[-1].body[-1].right
        assert isinstance(assigned, CastNode)

    @pytest.mark.parametrize(
        "code",
        [
            "enum { N = 3 }; void f() { int i = (N)-1; }",
            "namespace { int N = 3; } void f() { int i = (N)-1; }",
            "namespace d { int N = 3; } namespace d { void f() { int i = (N)-1; } }",
            "namespace d { int N = 3; namespace e { void f() { int i = (N)-1; } } }",
        ],
    )
    def test_visible_enumerator_or_namespace_variable_is_not_a_cast(self, code):
        value = self.parse_code(code).statements[-1].body[-1].value
        assert isinstance(value, BinaryOpNode)

    def test_template_prefix_without_declaration_raises_syntax_error_at_eof(self):
        with pytest.raises(SyntaxError):
            self.parse_code("template <typename T>")

    def test_missing_semicolon_after_expression_statement_errors(self):
        code = """
        void host() {
            sink()
        }
        """

        with pytest.raises(SyntaxError, match="Expected SEMICOLON"):
            self.parse_code(code)

    def test_missing_semicolon_error_reports_location_and_source_excerpt(self):
        code = "__global__ void k(float* x) {\n" "  x[0] = 1.0f\n" "}\n"
        tokens = HipLexer(code).tokenize()
        parser = HipParser(tokens, file_path="bad.hip", source=code)

        with pytest.raises(HipSyntaxError) as excinfo:
            parser.parse()

        error = excinfo.value
        assert error.span is not None
        assert (error.span.file, error.span.line, error.span.column) == (
            "bad.hip",
            2,
            14,
        )
        lines = str(error).splitlines()
        assert lines[0] == "bad.hip:2:14: Parse error: Expected SEMICOLON, got RBRACE"
        assert lines[1] == "2 |   x[0] = 1.0f"
        assert lines[2] == "  | " + " " * 13 + "^"
        assert error.to_json()["span"] == {
            "file": "bad.hip",
            "line": 2,
            "column": 14,
        }

    def test_unexpected_token_on_the_same_line_points_at_the_token(self):
        code = "__global__ void k(float* x) { x[0] = 1.0f }"
        tokens = HipLexer(code).tokenize()
        parser = HipParser(tokens, file_path="k.hip", source=code)

        with pytest.raises(HipSyntaxError) as excinfo:
            parser.parse()

        error = excinfo.value
        assert error.span is not None
        assert (error.span.file, error.span.line, error.span.column) == (
            "k.hip",
            1,
            code.index("}") + 1,
        )
        lines = str(error).splitlines()
        assert lines[0].startswith("k.hip:1:")
        assert lines[1] == f"1 | {code}"
        assert lines[2].rstrip().endswith("^")

    def test_unterminated_template_error_is_located_at_end_of_input(self):
        code = "template <typename T\n"
        tokens = HipLexer(code).tokenize()
        parser = HipParser(tokens, file_path="t.hip", source=code)

        with pytest.raises(HipSyntaxError) as excinfo:
            parser.parse()

        error = excinfo.value
        assert "Unterminated template argument list" in str(error)
        assert error.span is not None
        assert (error.span.file, error.span.line) == ("t.hip", 1)
        assert error.span.column == len("template <typename T") + 1

    def test_namespace_alias_metadata_is_preserved_for_codegen(self):
        code = """
        namespace hstd = std;
        namespace hhip = hip::std;

        __device__ float kernel(float x, float y) {
            return hstd::fminf(x, y) + hhip::fmaxf(x, y);
        }
        """

        ast = self.parse_code(code)
        value = ast.statements[0].body[0].value

        assert ast.namespace_aliases == {
            "hstd": "std",
            "hhip": "hip::std",
        }
        assert isinstance(value.left, FunctionCallNode)
        assert value.left.name == "hstd::fminf"
        assert isinstance(value.right, FunctionCallNode)
        assert value.right.name == "hhip::fmaxf"

    def test_nested_namespace_aliases_do_not_leak_into_file_scope_metadata(self):
        code = """
        namespace first {
            namespace local = std;

            __device__ float first_value(float x, float y) {
                return local::fminf(x, y);
            }
        }

        namespace second {
            namespace local = hip::std;

            __device__ float second_value(float x, float y) {
                return local::fmaxf(x, y);
            }
        }
        """

        ast = self.parse_code(code)

        assert ast.namespace_aliases == {}
        assert ast.statements[0].body[0].value.name == "local::fminf"
        assert ast.statements[1].body[0].value.name == "local::fmaxf"

    def test_missing_semicolon_between_assignments_errors(self):
        code = """
        void host() {
            x = 1 y = 2;
        }
        """

        with pytest.raises(SyntaxError, match="Expected SEMICOLON"):
            self.parse_code(code)

    def test_missing_semicolon_between_declarations_errors(self):
        code = """
        void host() {
            int x = 1 float y = 2;
        }
        """

        with pytest.raises(SyntaxError, match="Expected SEMICOLON"):
            self.parse_code(code)

    def test_for_initializer_declaration_keeps_internal_semicolon_parsing(self):
        code = """
        void host(int n) {
            for (int i = 0; i < n; i++) {
                sink(i);
            }
        }
        """
        ast = self.parse_code(code)

        loop = ast.statements[0].body[0]
        assert isinstance(loop, ForNode)
        assert isinstance(loop.init, VariableNode)
        assert loop.init.name == "i"
        assert isinstance(loop.body[0], FunctionCallNode)

    def test_for_header_expressions_can_continue_after_newlines(self):
        code = """
        __global__ void strided(float* out, unsigned int size) {
            for (unsigned int i = hipBlockDim_x * hipBlockIdx_x + hipThreadIdx_x;
                              i < size;
                              i += hipGridDim_x * hipBlockDim_x) {
                out[i] = i;
            }
        }
        """
        ast = self.parse_code(code)

        loop = ast.statements[0].body[0]
        assert isinstance(loop, ForNode)
        assert isinstance(loop.condition, BinaryOpNode)
        assert loop.condition.op == "<"
        assert isinstance(loop.update, AssignmentNode)
        assert loop.update.operator == "+="

    def test_cpp_stream_expression_can_continue_after_newline(self):
        code = """
        void host() {
            constexpr size_t elements_to_print = 10;
            std::cout << "First " << elements_to_print << " elements: "
                      << format_range(begin, end) << std::endl;
        }
        """
        ast = self.parse_code(code)

        body = ast.statements[0].body
        assert isinstance(body[1], BinaryOpNode)
        assert body[1].op == "<<"

    def test_templated_kernel_launch_can_start_on_next_line(self):
        code = """
        template <int width>
        __global__ void matrix_transpose_kernel(float* out, float* input) {
        }

        void host(float* out, float* input) {
            matrix_transpose_kernel<16>
                <<<grid_dim, block_dim, 0, hipStreamDefault>>>(out, input);
        }
        """
        ast = self.parse_code(code)

        launch = ast.statements[1].body[0]
        assert isinstance(launch, KernelLaunchNode)
        assert launch.kernel_name == "matrix_transpose_kernel<16>"

    def test_else_can_follow_block_on_next_line(self):
        code = """
        void host(unsigned int errors) {
            if (errors) {
                return;
            }
            else {
                report_success();
            }
        }
        """
        ast = self.parse_code(code)

        branch = ast.statements[0].body[0]
        assert isinstance(branch, IfNode)
        assert branch.else_body

    def test_hip_flat_builtin_alias_parsing(self):
        code = """
        __global__ void kernel(float* out) {
            out[hipThreadIdx_x] = hipBlockDim_y + warpSize;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        assignment = ast.statements[0].body[0]
        index = assignment.left.index
        left_value = assignment.right.left
        right_value = assignment.right.right

        assert isinstance(index, HipBuiltinNode)
        assert index.builtin_name == "threadIdx"
        assert index.component == "x"
        assert isinstance(left_value, HipBuiltinNode)
        assert left_value.builtin_name == "blockDim"
        assert left_value.component == "y"
        assert isinstance(right_value, HipBuiltinNode)
        assert right_value.builtin_name == "warpSize"
        assert right_value.component is None

    def test_cpp_alternative_operators_parse_as_canonical_operators(self):
        # Sibling CUDA fixture provenance: NVIDIA/cutlass@1fc71b3,
        # examples/common/dist_gemm_helpers.h, uses C++ alternative `not`.
        code = """
        void host(bool ready, bool done, bool fallback, int mask, int flag) {
            if (ready and not done or fallback) {
                mask and_eq flag;
            }
            int bits = (mask bitand flag) bitor compl flag;
            bits xor_eq 3;
            if (bits not_eq 0) {
                return;
            }
        }
        """
        ast = self.parse_code(code)

        body = ast.statements[0].body
        condition = body[0].condition
        assignment = body[0].if_body[0]
        bits = body[1]
        xor_assignment = body[2]
        inequality = body[3].condition

        assert isinstance(condition, BinaryOpNode)
        assert condition.op == "||"
        assert isinstance(condition.left, BinaryOpNode)
        assert condition.left.op == "&&"
        assert isinstance(condition.left.right, UnaryOpNode)
        assert condition.left.right.op == "!"
        assert isinstance(assignment, AssignmentNode)
        assert assignment.operator == "&="

        assert isinstance(bits.value, BinaryOpNode)
        assert bits.value.op == "|"
        assert bits.value.left.op == "&"
        assert isinstance(bits.value.right, UnaryOpNode)
        assert bits.value.right.op == "~"
        assert isinstance(xor_assignment, AssignmentNode)
        assert xor_assignment.operator == "^="
        assert isinstance(inequality, BinaryOpNode)
        assert inequality.op == "!="

    def test_public_hip_examples_typedef_struct_multi_alias_parsing(self):
        code = """
        typedef struct _GaussParms
        {
            float nsigma;
            float coefn;
        } GaussParms, *pGaussParms;
        """
        ast = self.parse_code(code)

        struct_node = ast.statements[0]
        pointer_alias = ast.statements[1]

        assert isinstance(struct_node, StructNode)
        assert struct_node.name == "GaussParms"
        assert [member.name for member in struct_node.members] == ["nsigma", "coefn"]

        assert isinstance(pointer_alias, TypeAliasNode)
        assert pointer_alias.name == "pGaussParms"
        assert pointer_alias.alias_type == "GaussParms *"

    def test_public_hip_examples_line_broken_cast_argument_parsing(self):
        code = """
        void host(float* vsq_d, float* next_s_d) {
            int gridSize = 256;
            int groupSize = 256;
            hipLaunchKernelGGL(rtm8, dim3(gridSize), dim3(groupSize), 0, 0,
                               (float*)vsq_d, (
                                   float*)next_s_d);
        }
        """
        ast = self.parse_code(code)

        launch = ast.statements[0].body[2]
        line_broken_cast = launch.args[1]

        assert isinstance(launch, KernelLaunchNode)
        assert isinstance(line_broken_cast, CastNode)
        assert line_broken_cast.target_type == "float *"
        assert line_broken_cast.expression == "next_s_d"

    def test_public_rocm_stb_va_arg_type_arguments_parse(self):
        # Reduced from ROCm/rocm-examples@adaf64a066eecb4ad90036dfd1838fc95bed9914,
        # HIP-Doc/Tutorials/Programming-Patterns/image_convolution/stb_image_write.h.
        code = """
        typedef unsigned int stbiw_uint32;

        void writefv(va_list v) {
            unsigned char byte = (unsigned char)((va_arg(v, int)) & 0xff);
            stbiw_uint32 word = va_arg(v, int);
        }
        """
        ast = self.parse_code(code)

        masked_byte = ast.statements[1].body[0].value.expression
        word = ast.statements[1].body[1]

        assert isinstance(masked_byte, BinaryOpNode)
        assert isinstance(masked_byte.left, FunctionCallNode)
        assert masked_byte.left.name == "va_arg"
        assert masked_byte.left.args == ["v", "int"]
        assert isinstance(word.value, FunctionCallNode)
        assert word.value.name == "va_arg"
        assert word.value.args == ["v", "int"]

    def test_public_rocm_stb_sbpush_macro_comma_expression_parse(self):
        # Reduced from ROCm/rocm-examples@d3ad835e46ff50412cf51086df7400fb3bbd1649,
        # HIP-Doc/Tutorials/Programming-Patterns/image_convolution/stb_image_write.h.
        code = r"""
        #define stbiw__sbraw(a) ((int *)(void *)(a)-2)
        #define stbiw__sbm(a) stbiw__sbraw(a)[0]
        #define stbiw__sbn(a) stbiw__sbraw(a)[1]
        #define stbiw__sbneedgrow(a, n) \
            ((a) == 0 || stbiw__sbn(a) + n >= stbiw__sbm(a))
        #define stbiw__sbmaybegrow(a, n) \
            (stbiw__sbneedgrow(a, (n)) ? stbiw__sbgrow(a, n) : 0)
        #define stbiw__sbgrow(a, n) \
            stbiw__sbgrowf((void **)&(a), (n), sizeof(*(a)))
        #define stbiw__sbpush(a, v) \
            (stbiw__sbmaybegrow(a, 1), (a)[stbiw__sbn(a)++] = (v))

        void write_byte(unsigned char **out, unsigned char byte) {
            stbiw__sbpush(*out, byte);
        }
        """
        ast = self.parse_code(code)

        comma_expr = ast.statements[0].body[0]

        assert isinstance(comma_expr, BinaryOpNode)
        assert comma_expr.op == ","
        assert isinstance(comma_expr.left, TernaryOpNode)
        assert isinstance(comma_expr.right, AssignmentNode)
        assert isinstance(comma_expr.right.left, ArrayAccessNode)
        assert comma_expr.right.operator == "="

    def test_public_hip_tests_noinline_before_extern_c_device_function(self):
        # Reduced from ROCm/hip-tests@a618b48f0a29cfbd8c990fa72ab772483f61d381,
        # catch/unit/deviceLib/DynamicAllocas.cc.
        code = """
        __noinline__ extern "C" __device__
        void process_array_with_aligned_32_byte_buffer(int* a, int* b) {
            a[0] = b[0];
        }
        """
        ast = self.parse_code(code)

        helper = ast.statements[0]

        assert isinstance(helper, FunctionNode)
        assert helper.name == "process_array_with_aligned_32_byte_buffer"
        assert helper.qualifiers == ["__noinline__", "extern", "__device__"]

    def test_public_hip_tests_coalesced_group_const_reference_declaration(self):
        # Reduced from ROCm/hip-tests@a618b48f0a29cfbd8c990fa72ab772483f61d381,
        # catch/unit/cooperativeGrps/coalesced_groups_shfl_down_old.cc.
        code = """
        __global__ void kernel_shfl_down(int* dResults) {
            coalesced_group const& g = coalesced_threads();
            dResults[0] = g.thread_rank();
        }
        """
        ast = self.parse_code(code)

        declaration = ast.statements[0].body[0]

        assert isinstance(declaration, VariableNode)
        assert declaration.vtype == "coalesced_group const &"
        assert declaration.name == "g"

    def test_public_rocprim_template_kernel_volatile_const_pointer_parameter(self):
        # Reduced from ROCm/rocPRIM@14cd5e3c27a4b9ae7d510823a450723a03985ac0,
        # test/rocprim/test_thread_algos.cpp.
        code = """
        template<class Type>
        __global__
        void thread_load_kernel(Type* volatile const device_input,
                                Type* device_output) {
            size_t index = blockIdx.x * blockDim.x + threadIdx.x;
            device_output[index] = device_input[index];
        }
        """
        ast = self.parse_code(code)

        kernel = ast.statements[0]

        assert isinstance(kernel, KernelNode)
        assert kernel.name == "thread_load_kernel"
        assert kernel.params[0] == {
            "type": "Type * volatile const",
            "name": "device_input",
        }

    def test_public_rocm_examples_device_global_variables_parse_as_globals(self):
        code = """
        __device__ auto load_callback_dev = load_callback;
        __device__ __constant__ constexpr float c0 = 299792458.0f;

        __device__ float add(float a, float b) {
            return a + b;
        }
        """
        ast = self.parse_code(code)

        callback = ast.statements[0]
        constant = ast.statements[1]
        function = ast.statements[2]

        assert isinstance(callback, VariableNode)
        assert callback.name == "load_callback_dev"
        assert callback.vtype == "auto"
        assert callback.qualifiers == ["__device__"]
        assert callback.value == "load_callback"

        assert isinstance(constant, VariableNode)
        assert constant.name == "c0"
        assert constant.vtype == "float"
        assert constant.qualifiers == ["__device__", "__constant__", "constexpr"]
        assert constant.value == "299792458.0f"

        assert isinstance(function, FunctionNode)
        assert function.name == "add"
        assert "__device__" in function.qualifiers

    def test_public_hipblaslt_thread_local_extern_declaration_parse(self):
        # Reduced from ROCm/hipBLASLt@3a609b06926c8227e753b62087555e1f435bf2d4,
        # clients/include/hipblaslt_random.hpp.
        code = """
        using hipblaslt_rng_t = std::mt19937;
        extern thread_local hipblaslt_rng_t t_hipblaslt_rng;
        extern thread_local int t_hipblaslt_rand_idx;
        """
        ast = self.parse_code(code)

        rng = ast.statements[1]
        rand_idx = ast.statements[2]

        assert isinstance(rng, VariableNode)
        assert rng.vtype == "hipblaslt_rng_t"
        assert rng.name == "t_hipblaslt_rng"
        assert rng.qualifiers == ["extern", "thread_local"]

        assert isinstance(rand_idx, VariableNode)
        assert rand_idx.vtype == "int"
        assert rand_idx.name == "t_hipblaslt_rand_idx"
        assert rand_idx.qualifiers == ["extern", "thread_local"]

    def test_cuda_samples_style_const_dim3_constructor_global_parses(self):
        code = """
        const dim3 windowSize(512, 512);
        const dim3 windowBlockSize(16, 16, 1);
        const dim3 windowGridSize(windowSize.x / windowBlockSize.x,
                                  windowSize.y / windowBlockSize.y);
        """
        ast = self.parse_code(code)

        window_size = ast.statements[0]

        assert isinstance(window_size, VariableNode)
        assert window_size.vtype == "const dim3"
        assert window_size.name == "windowSize"
        assert isinstance(window_size.value, FunctionCallNode)
        assert window_size.value.name == "dim3"
        assert window_size.value.args == ["512", "512"]

        window_grid_size = ast.statements[2]
        assert isinstance(window_grid_size, VariableNode)
        assert window_grid_size.name == "windowGridSize"
        assert isinstance(window_grid_size.value, FunctionCallNode)
        assert window_grid_size.value.name == "dim3"
        assert len(window_grid_size.value.args) == 2

    def test_public_rocm_hipfft_complex_pointer_declarators_parse(self):
        code = """
        void host() {
            hipfftDoubleComplex *d_data, *d_filter;
        }
        """
        ast = self.parse_code(code)

        body = ast.statements[0].body
        assert [declaration.vtype for declaration in body] == [
            "hipfftDoubleComplex *",
            "hipfftDoubleComplex *",
        ]
        assert [declaration.name for declaration in body] == ["d_data", "d_filter"]

    def test_public_rocm_composable_kernel_parameter_attribute_parse(self):
        code = """
        template <typename CLayout>
        int run_flatmm_example_with_layouts(
            int argc,
            [[maybe_unused]] const CLayout c_layout = CLayout{}) {
            return argc;
        }
        """
        ast = self.parse_code(code)

        function = ast.statements[0]
        assert isinstance(function, FunctionNode)
        assert [(param["type"], param["name"]) for param in function.params] == [
            ("int", "argc"),
            ("const CLayout", "c_layout"),
        ]
        assert "default" not in function.params[0]
        assert function.params[1]["default"] is not None

    def test_public_hpc_training_const_static_declarations_parse(self):
        code = """
        const static int BLOCKSIZE = 1024;
        const static int GRIDSIZE = 1024, N = 128e07;

        __global__ void reduction(double* output) {
            const static int LOCAL_SIZE = 256;
            __shared__ double local_sum[BLOCKSIZE];
            output[0] = LOCAL_SIZE;
        }
        """
        ast = self.parse_code(code)

        blocksize = ast.statements[0]
        gridsize = ast.statements[1]
        n_value = ast.statements[2]
        kernel = ast.statements[3]
        local_size = kernel.body[0]
        local_sum = kernel.body[1]

        assert isinstance(blocksize, VariableNode)
        assert blocksize.vtype == "const int"
        assert blocksize.qualifiers == ["static"]
        assert blocksize.name == "BLOCKSIZE"

        assert gridsize.vtype == "const int"
        assert gridsize.qualifiers == ["static"]
        assert gridsize.name == "GRIDSIZE"
        assert n_value.vtype == "const int"
        assert n_value.qualifiers == ["static"]
        assert n_value.name == "N"

        assert isinstance(kernel, KernelNode)
        assert local_size.vtype == "const int"
        assert local_size.qualifiers == ["static"]
        assert local_sum.vtype == "double[BLOCKSIZE]"
        assert local_sum.qualifiers == ["__shared__"]

    def test_shared_memory_declaration_with_alignas_parses(self):
        code = """
        __global__ void aligned_shared() {
            __shared__ alignas(16) float tile[32];
        }
        """
        ast = self.parse_code(code)

        tile = ast.statements[0].body[0]

        assert isinstance(tile, VariableNode)
        assert tile.name == "tile"
        assert tile.vtype == "float[32]"
        assert tile.qualifiers == ["__shared__"]

    def test_official_amd_aligned_struct_attribute_parses(self):
        code = """
        struct __align__(16) MyStruct {
            float4 data;
        };
        """
        ast = self.parse_code(code)

        aligned_struct = ast.statements[0]
        member = aligned_struct.members[0]

        assert isinstance(aligned_struct, StructNode)
        assert aligned_struct.name == "MyStruct"
        assert isinstance(member, VariableNode)
        assert member.name == "data"
        assert member.vtype == "float4"

    def test_public_rocm_stb_image_trailing_aligned_attribute_declarator_parse(self):
        code = """
        void load_image_tile() {
            unsigned char temp[16] __attribute__((aligned(16)));
            temp[0] = 1;
        }
        """
        ast = self.parse_code(code)

        temp = ast.statements[0].body[0]
        assignment = ast.statements[0].body[1]

        assert isinstance(temp, VariableNode)
        assert temp.name == "temp"
        assert temp.vtype == "unsigned char[16]"
        assert temp.value is None
        assert isinstance(assignment, AssignmentNode)

    def test_extern_shared_memory_declaration_with_post_type_qualifier_parses(self):
        code = """
        __global__ void dynamic_shared() {
            extern double __shared__ sdata[];
        }
        """
        ast = self.parse_code(code)

        sdata = ast.statements[0].body[0]

        assert isinstance(sdata, VariableNode)
        assert sdata.name == "sdata"
        assert sdata.vtype == "double[]"
        assert sdata.qualifiers == ["extern", "__shared__"]
        assert sdata.is_extern_shared_memory is True
        assert sdata.is_dynamic_shared_memory is True

    def test_rocm_dynamic_shared_macro_parses_as_extern_shared_array(self):
        code = """
        __global__ void dynamic_shared_macro() {
            HIP_DYNAMIC_SHARED(float, tile);
            tile[threadIdx.x] = 1.0f;
        }
        """
        ast = self.parse_code(code)

        declaration = ast.statements[0].body[0]
        assert isinstance(declaration, VariableNode)
        assert declaration.name == "tile"
        assert declaration.vtype == "float[]"
        assert declaration.qualifiers == ["extern", "__shared__"]
        assert declaration.is_extern_shared_memory is True
        assert declaration.is_dynamic_shared_memory is True

    def test_public_rocm_bit_extract_fixed_width_pointer_declarations_parse(self):
        code = """
        __global__ void bit_extract_kernel(
            uint32_t* d_output,
            const uint32_t* d_input,
            size_t size) {
            uint32_t *d_local, *d_shadow;
            d_output[0] = ((d_input[0] & 0xf00) >> 8);
        }
        """
        ast = self.parse_code(code)

        kernel = ast.statements[0]
        d_local, d_shadow, assignment = kernel.body

        assert kernel.params[0] == {"type": "uint32_t *", "name": "d_output"}
        assert kernel.params[1] == {"type": "const uint32_t *", "name": "d_input"}
        assert isinstance(d_local, VariableNode)
        assert d_local.vtype == "uint32_t *"
        assert d_local.name == "d_local"
        assert isinstance(d_shadow, VariableNode)
        assert d_shadow.vtype == "uint32_t *"
        assert d_shadow.name == "d_shadow"
        assert isinstance(assignment, AssignmentNode)
        assert assignment.right.op == ">>"

    def test_public_rocm_floyd_warshall_multiline_sizeof_type_operand_parse(self):
        code = """
        void host(unsigned int* verificationPathMatrix, int numNodes) {
            verificationPathMatrix = (unsigned int *) malloc(
                numNodes * numNodes * sizeof(
                    int));
        }
        """
        ast = self.parse_code(code)

        assignment = ast.statements[0].body[0]
        allocation = assignment.right.expression
        size_expr = allocation.args[0].right

        assert isinstance(assignment, AssignmentNode)
        assert isinstance(assignment.right, CastNode)
        assert assignment.right.target_type == "unsigned int *"
        assert isinstance(allocation, FunctionCallNode)
        assert allocation.name == "malloc"
        assert isinstance(size_expr, FunctionCallNode)
        assert size_expr.name == "sizeof"
        assert size_expr.args == ["int"]

    def test_public_hpc_training_template_constant_symbols_parse(self):
        code = """
        template <int R> __constant__ float d_dx[2 * R + 1];

        template <int R>
        __device__ float *scratch;

        using vec = __attribute__((__vector_size__(4 * sizeof(float)))) float;

        __inline__ int ceil(int x, int y) {
            return (x - 1) / y + 1;
        }

        template <int R>
        __global__ void stencil(float* out, int line, int
                slice) {
            out[0] = d_dx<R>[threadIdx.x];
        }
        """
        ast = self.parse_code(code)

        constant = ast.statements[0]
        scratch = ast.statements[1]
        vec_alias = ast.statements[2]
        ceil = ast.statements[3]
        kernel = ast.statements[4]
        assignment = kernel.body[0]

        assert isinstance(constant, VariableNode)
        assert constant.name == "d_dx"
        assert constant.vtype == "float[((2 * R) + 1)]"
        assert constant.qualifiers == ["__constant__"]

        assert isinstance(scratch, VariableNode)
        assert scratch.name == "scratch"
        assert scratch.vtype == "float *"
        assert scratch.qualifiers == ["__device__"]

        assert isinstance(vec_alias, TypeAliasNode)
        assert vec_alias.name == "vec"
        assert (
            "__attribute__((__vector_size__(4*sizeof(float))))" in vec_alias.alias_type
        )
        assert vec_alias.alias_type.endswith("float")

        assert isinstance(ceil, FunctionNode)
        assert ceil.name == "ceil"
        assert ceil.qualifiers == ["__inline__"]

        assert isinstance(kernel, KernelNode)
        assert kernel.params[1] == {"type": "int", "name": "line"}
        assert kernel.params[2] == {"type": "int", "name": "slice"}
        assert isinstance(assignment, AssignmentNode)
        assert isinstance(assignment.right, ArrayAccessNode)
        assert assignment.right.array == "d_dx<R>"
        assert isinstance(assignment.right.index, HipBuiltinNode)
        assert assignment.right.index.builtin_name == "threadIdx"
        assert assignment.right.index.component == "x"

    def test_public_rocm_bandwidth_enum_class_parse_as_top_level_declaration(self):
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
        ast = self.parse_code(code)

        enum = ast.statements[0]
        function = ast.statements[1]

        assert isinstance(enum, EnumNode)
        assert enum.name == "MemoryMode"
        assert enum.members == [("PAGED", None), ("PINNED", None)]
        assert enum.underlying_type == "unsigned int"
        assert enum.is_scoped is True
        assert function.params[0]["type"] == "const MemoryMode"
        assert function.params[0]["name"] == "memory_mode"

    def test_public_rocm_bandwidth_multiline_vector_return_type_parsing(self):
        code = """
        std::vector<double>
            run_bandwidth_host_device(const std::vector<size_t>& sizes,
                                      const unsigned int trails) {
            const size_t size_in_bytes = 256;
            const double bandwidth_achieved
                = ((size_in_bytes * trails) / 1e9) / elapsed;
        }
        """
        ast = self.parse_code(code)

        function = ast.statements[0]
        body = function.body

        assert isinstance(function, FunctionNode)
        assert function.return_type == "std::vector<double>"
        assert function.name == "run_bandwidth_host_device"
        assert body[1].vtype == "const double"
        assert body[1].name == "bandwidth_achieved"
        assert isinstance(body[1].value, BinaryOpNode)

    def test_cpp14_decltype_auto_device_function_parse(self):
        code = """
        template <typename T>
        __device__ decltype(auto) forward_value(T&& value) {
            decltype(value) copy = value;
            return copy;
        }
        """
        ast = self.parse_code(code)

        function = ast.statements[0]
        copy = function.body[0]

        assert isinstance(function, FunctionNode)
        assert function.return_type == "decltype(auto)"
        assert function.params == [{"type": "T &&", "name": "value"}]
        assert isinstance(copy, VariableNode)
        assert copy.vtype == "decltype(value)"
        assert copy.name == "copy"

    def test_public_rocm_template_braced_construction_and_global_calls_parse(self):
        code = """
        void host(float ref, float error) {
            auto block_sizes = std::vector<std::size_t>{0};
            float norm_ref = ::sqrtf((float)ref);
            float norm_error = ::sqrtf((float)error);
            bool ok = norm_ref > 0.0f ||
                      norm_error < 1.0f;
            double range = double(rangeMax - rangeMin) +
                           1.0;
        }
        """
        ast = self.parse_code(code)

        body = ast.statements[0].body
        assert body[0].name == "block_sizes"
        assert isinstance(body[0].value, FunctionCallNode)
        assert body[0].value.name == "std::vector<std::size_t>"
        assert isinstance(body[1].value, FunctionCallNode)
        assert body[1].value.name == "::sqrtf"
        assert isinstance(body[3].value, BinaryOpNode)
        assert body[3].value.op == "||"
        assert isinstance(body[4].value, BinaryOpNode)
        assert body[4].value.op == "+"

    def test_public_rocm_function_pointer_parameter_and_throw_parse(self):
        code = """
        template <typename T>
        std::string toString(
            T value,
            std::ios_base& (*r)(std::ios_base&) = std::dec) {
            throw std::string("failed");
        }
        """
        ast = self.parse_code(code)

        function = ast.statements[0]
        assert function.name == "toString"
        assert function.params[1]["name"] == "r"
        assert function.params[1]["type"] == "std::ios_base & (*)"
        assert isinstance(function.body[0], FunctionCallNode)
        assert function.body[0].name == "throw"

    def test_public_rocm_static_struct_instance_and_class_members_parse(self):
        code = """
        static struct sdkVersionStr
        {
            int major;
            inline sdkVersionStr() {
                major = 2;
            }
        } sdkVerStr;

        class HIPCommandArgs : public SDKCmdArgsParser
        {
        public:
            virtual ~HIPCommandArgs() {
            }

            HIPCommandArgs() {
                deviceId = 0;
            }

            int parseCommandLine(int argc, char** argv) {
                return 0;
            }
        };
        """
        ast = self.parse_code(code)

        static_struct = ast.statements[0]
        static_instance = ast.statements[1]
        class_node = ast.statements[2]
        assert isinstance(static_struct, StructNode)
        assert static_struct.name == "sdkVersionStr"
        assert isinstance(static_instance, VariableNode)
        assert static_instance.vtype == "struct sdkVersionStr"
        assert static_instance.name == "sdkVerStr"
        assert isinstance(class_node, StructNode)
        assert class_node.name == "HIPCommandArgs"
        member_names = [member.name for member in class_node.members]
        assert "~HIPCommandArgs" in member_names
        assert "HIPCommandArgs" in member_names
        assert "parseCommandLine" in member_names

    def test_nested_class_struct_trailing_declarators_are_flattened(self):
        code = """
        class Outer {
        public:
            struct Inner { int value; } item, other;
        };
        """
        ast = self.parse_code(code)

        outer = ast.statements[0]
        assert isinstance(outer, StructNode)
        assert outer.name == "Outer"
        assert all(not isinstance(member, list) for member in outer.members)
        assert len(outer.members) == 3

        inner, item, other = outer.members
        assert isinstance(inner, StructNode)
        assert inner.name == "Inner"
        assert [member.name for member in inner.members] == ["value"]
        assert isinstance(item, VariableNode)
        assert item.vtype == "struct Inner"
        assert item.name == "item"
        assert isinstance(other, VariableNode)
        assert other.vtype == "struct Inner"
        assert other.name == "other"

    @pytest.mark.parametrize("outer_keyword", ["class", "struct"])
    def test_nested_class_trailing_declarators_are_flattened_recursively(
        self, outer_keyword
    ):
        code = f"""
        {outer_keyword} Outer {{
        public:
            class Middle {{
            public:
                class Inner {{ public: int value; }} item;
            }} middle;
        }};
        """
        ast = self.parse_code(code)

        inner, middle, outer = ast.statements
        assert all(isinstance(item, StructNode) for item in ast.statements)
        assert outer.name == "Outer"
        (middle_object,) = outer.members
        assert middle.name == "Outer_Middle"
        assert getattr(middle, "is_class", False) is True
        assert middle_object.vtype == "Outer_Middle"
        assert middle_object.name == "middle"

        (inner_object,) = middle.members
        assert inner.name == "Outer_Middle_Inner"
        assert getattr(inner, "is_class", False) is True
        assert [member.name for member in inner.members] == ["value"]
        assert inner_object.vtype == "Outer_Middle_Inner"
        assert inner_object.name == "item"

    def test_class_trailing_declarators_are_preserved_at_top_level_and_locally(self):
        code = """
        class Item { public: int value; } first, items[2], *selected;

        int host() {
            class Local { public: int value; } left, right;
            return 0;
        }
        """
        ast = self.parse_code(code)

        item, first, items, selected, host = ast.statements
        assert isinstance(item, StructNode)
        assert getattr(item, "is_class", False) is True
        assert [(node.vtype, node.name) for node in (first, items, selected)] == [
            ("class Item", "first"),
            ("class Item[2]", "items"),
            ("class Item *", "selected"),
        ]
        local, left, right = host.body[:3]
        assert isinstance(local, StructNode)
        assert getattr(local, "is_class", False) is True
        assert [(node.vtype, node.name) for node in (left, right)] == [
            ("class Local", "left"),
            ("class Local", "right"),
        ]

    def test_class_forward_and_definition_without_objects_remain_records(self):
        ast = self.parse_code("class Forward; class Defined { public: int value; };")

        forward, defined = ast.statements
        assert isinstance(forward, StructNode)
        assert forward.name == "Forward"
        assert forward.members == []
        assert getattr(forward, "is_class", False) is True
        assert isinstance(defined, StructNode)
        assert defined.name == "Defined"
        assert [member.name for member in defined.members] == ["value"]
        assert getattr(defined, "is_class", False) is True

    def test_record_final_specifier_precedes_inheritance_and_trailing_objects(self):
        code = """
        class Base { public: int ignored; };
        class Outer {
        public:
            class Inner final : public Base { public: int value; } item;
        };
        struct FinalState final : Base { int value; } state;
        class Token { public: int value; } final;
        """
        ast = self.parse_code(code)

        base, inner, outer, final_state, state, token, final_object = ast.statements
        assert base.name == "Base"
        (item,) = outer.members
        assert inner.name == "Outer_Inner"
        assert getattr(inner, "is_class", False) is True
        assert getattr(inner, "is_final", False) is True
        assert [member.name for member in inner.members] == ["value"]
        assert item.vtype == "Outer_Inner"
        assert item.name == "item"
        assert final_state.name == "FinalState"
        assert getattr(final_state, "is_final", False) is True
        assert state.vtype == "struct FinalState"
        assert token.name == "Token"
        assert getattr(token, "is_final", False) is False
        assert final_object.vtype == "class Token"
        assert final_object.name == "final"

    def test_record_bitfield_widths_and_names_are_preserved(self):
        code = """
        struct State {
            unsigned low : 4, high : 4;
            signed int value : 3;
            unsigned : 0;
        };
        """
        ast = self.parse_code(code)

        members = ast.statements[0].members
        assert [(member.name, member.vtype) for member in members] == [
            ("low", "unsigned int"),
            ("high", "unsigned int"),
            ("value", "signed int"),
            ("", "unsigned int"),
        ]
        assert [member.bitfield_width for member in members] == ["4", "4", "3", "0"]

    def test_public_rocm_composable_kernel_struct_inheritance_parse(self):
        code = """
        struct topk_softmax_kargs : public ck_tile::TopkSoftmaxHostArgs
        {
            static constexpr ck_tile::index_t M_Tile = 128;
        };

        template <typename PrecType>
        struct GemmConfigComputeV3_2 : public GemmConfigBase
        {
            static constexpr ck_tile::index_t N_Tile = 256;
        };
        """
        ast = self.parse_code(code)

        first_struct = ast.statements[0]
        templated_struct = ast.statements[1]

        assert isinstance(first_struct, StructNode)
        assert first_struct.name == "topk_softmax_kargs"
        assert first_struct.members[0].qualifiers == ["static", "constexpr"]
        assert first_struct.members[0].vtype == "ck_tile::index_t"
        assert first_struct.members[0].name == "M_Tile"

        assert isinstance(templated_struct, StructNode)
        assert templated_struct.name == "GemmConfigComputeV3_2"
        assert templated_struct.members[0].name == "N_Tile"

    def test_inherited_record_method_nested_type_and_static_metadata_parse(self):
        code = """
        class Base {
        public:
            class Item { public: int value; } item;
            static constexpr int Value = 3;
            int get() { return item.value; }
            static int twice(int value) { return value * 2; }
        };
        class Derived : public Base { public: int own; };
        """
        ast = self.parse_code(code)

        item, base, derived = ast.statements
        item_object, constant, instance_method, static_method = base.members
        assert isinstance(item, StructNode)
        assert item.name == "Base_Item"
        assert isinstance(item_object, VariableNode)
        assert item_object.vtype == "Base_Item"
        assert constant.qualifiers == ["static", "constexpr"]
        assert constant.name == "Value"
        assert isinstance(instance_method, FunctionNode)
        assert instance_method.name == "get"
        assert isinstance(static_method, FunctionNode)
        assert static_method.name == "twice"
        assert static_method.qualifiers == ["static"]
        assert derived.base_classes == [
            {"type": "Base", "access": "public", "is_virtual": False}
        ]

    def test_public_hip_elaborated_struct_types_parse(self):
        code = """
        struct usageStatistics
        {
            std::uint64_t usedMemCurrent;
        };

        void cpu_timer_start(struct timespec *tstart_cpu);
        double cpu_timer_stop(struct timespec tstart_cpu);

        void getUsageStatistics(hipMemPool_t memPool,
                                struct usageStatistics *statistics)
        {
            size_t bytes = sizeof(struct usageStatistics);
            HIP_CHECK(hipMemPoolGetAttribute(
                memPool,
                hipMemPoolAttrUsedMemCurrent,
                &statistics->usedMemCurrent));
        }

        static int indexPlusValue_comp(const void *a, const void *b)
        {
            const struct indexPlusValue *da = (indexPlusValue *)a;
            const struct indexPlusValue *db = (indexPlusValue *)b;

            return da->idx < db->idx ? -1 : da->idx > db->idx;
        }
        """
        ast = self.parse_code(code)

        timer_start = ast.statements[1]
        timer_stop = ast.statements[2]
        usage_stats = ast.statements[3]
        comparator = ast.statements[4]

        assert timer_start.params[0] == {
            "type": "struct timespec *",
            "name": "tstart_cpu",
        }
        assert timer_stop.params[0] == {
            "type": "struct timespec",
            "name": "tstart_cpu",
        }
        assert usage_stats.params[1] == {
            "type": "struct usageStatistics *",
            "name": "statistics",
        }
        sizeof_decl = usage_stats.body[0]
        assert isinstance(sizeof_decl.value, FunctionCallNode)
        assert sizeof_decl.value.name == "sizeof"
        assert sizeof_decl.value.args == ["struct usageStatistics"]

        assert comparator.qualifiers == ["static"]
        assert comparator.body[0].vtype == "const struct indexPlusValue *"
        assert comparator.body[0].name == "da"
        assert isinstance(comparator.body[0].value, CastNode)
        assert comparator.body[0].value.target_type == "indexPlusValue *"
        assert comparator.body[1].vtype == "const struct indexPlusValue *"

    def test_public_rocm_runtime_compilation_adjacent_raw_kernel_string_parsing(self):
        code = r"""
        static constexpr auto saxpy_kernel{
            "#include \"test_header.h\"\n"
            "#include \"test_header1.h\"\n"
            R"(
        extern "C" __global__ void saxpy_kernel()
        {
        }
        )"};
        """
        ast = self.parse_code(code)

        declaration = ast.statements[0]
        initializer = declaration.value

        assert isinstance(declaration, VariableNode)
        assert isinstance(initializer, InitializerListNode)
        assert len(initializer.elements) == 1
        assert "test_header1.h" in initializer.elements[0]
        assert 'extern "C" __global__ void saxpy_kernel' in initializer.elements[0]

    def test_external_hipcub_struct_functor_operator_member_parse(self):
        # Upstream: ROCm/hipCUB@9534491be370165cd48e6d38c9f79720c8973e53,
        # hipcub/include/hipcub/backend/rocprim/thread/thread_operators.hpp,
        # struct CastOp.
        code = """
        template <typename B>
        struct CastOp
        {
            template<typename A>
            HIPCUB_HOST_DEVICE inline B operator()(A&& a) const
            {
                return (B)a;
            }
        };
        """
        ast = self.parse_code(code)

        functor = ast.statements[0]
        operator_call = functor.members[0]
        return_value = operator_call.body[0].value

        assert isinstance(functor, StructNode)
        assert functor.name == "CastOp"
        assert isinstance(operator_call, FunctionNode)
        assert operator_call.name == "operator()"
        assert operator_call.return_type == "B"
        assert operator_call.params == [{"type": "A &&", "name": "a"}]
        assert operator_call.qualifiers == ["HIPCUB_HOST_DEVICE", "inline"]
        assert isinstance(return_value, CastNode)
        assert return_value.target_type == "B"
        assert return_value.expression == "a"

    def test_public_rocprim_future_value_conversion_operators_parse(self):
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
        ast = self.parse_code(code)

        future_value = ast.statements[0]
        constructor = next(
            member
            for member in future_value.members
            if isinstance(member, FunctionNode) and member.name == "future_value"
        )
        data_member = future_value.members[-1]
        member_names = [getattr(member, "name", "") for member in future_value.members]

        assert isinstance(future_value, StructNode)
        assert future_value.name == "future_value"
        assert constructor.qualifiers == ["explicit", "ROCPRIM_HOST_DEVICE"]
        assert constructor.params == [{"type": "const Iter", "name": "iter"}]
        assert isinstance(data_member, VariableNode)
        assert data_member.vtype == "Iter"
        assert data_member.name == "iter_"
        assert "operator" not in member_names
        assert "T" not in member_names

    def test_public_rocm_hiprtc_string_literal_suffix_arguments_parse(self):
        # Upstream: ROCm/hip docs/tools/example_codes/lowered_names.cpp.
        code = """
        int main()
        {
            using namespace std::string_literals;
            kernel_names.emplace_back("&f1"s);
            kernel_names.emplace_back("N1::N2::f2"s);
            variable_names.emplace_back("&N1::N2::V2");
        }
        """
        ast = self.parse_code(code)

        first_call = ast.statements[0].body[0]
        second_call = ast.statements[0].body[1]
        third_call = ast.statements[0].body[2]

        assert isinstance(first_call, FunctionCallNode)
        assert isinstance(first_call.name, MemberAccessNode)
        assert first_call.name.object == "kernel_names"
        assert first_call.name.member == "emplace_back"
        assert first_call.args == ['"&f1"s']
        assert second_call.args == ['"N1::N2::f2"s']
        assert third_call.args == ['"&N1::N2::V2"']

    def test_public_rocm_opengl_interop_raw_shader_string_parsing(self):
        code = """
        constexpr const char* vertex_shader = R"(
        #version 330 core

        in float in_height;

        void main()
        {
            gl_Position = vec4(in_height, 0, 1, 1);
        }
        )";
        """
        ast = self.parse_code(code)

        declaration = ast.statements[0]

        assert isinstance(declaration, VariableNode)
        assert declaration.name == "vertex_shader"
        assert declaration.vtype == "const char *"
        assert declaration.value.startswith('R"(')
        assert "#version 330 core" in declaration.value

    def test_public_rocm_opengl_interop_unknown_pointer_return_type_parsing(self):
        code = """
        GLFWwindow* create_window(const int initial_width, const int initial_height)
        {
            return nullptr;
        }
        """
        ast = self.parse_code(code)

        function = ast.statements[0]

        assert isinstance(function, FunctionNode)
        assert function.return_type == "GLFWwindow *"
        assert function.name == "create_window"
        assert function.params[0] == {"type": "const int", "name": "initial_width"}

    def test_public_rocm_opengl_interop_unknown_pointer_local_declaration(self):
        code = """
        void host() {
            GLFWwindow* const window = create_window(initial_width, initial_height);
            foo * bar;
        }
        """
        ast = self.parse_code(code)

        declaration = ast.statements[0].body[0]
        expression = ast.statements[0].body[1]

        assert isinstance(declaration, VariableNode)
        assert declaration.vtype == "GLFWwindow * const"
        assert declaration.name == "window"
        assert isinstance(declaration.value, FunctionCallNode)
        assert isinstance(expression, BinaryOpNode)
        assert expression.op == "*"

    def test_public_rocm_opengl_interop_struct_constructor_body_parses_balanced(self):
        code = """
        struct renderer
        {
            GLuint vao;

            renderer()
            {
                glGenVertexArrays(1, &this->vao);
            }

            renderer(const renderer&) = delete;
        };

        int main() {
            return 0;
        }
        """
        ast = self.parse_code(code)

        struct = ast.statements[0]
        function = ast.statements[1]

        assert isinstance(struct, StructNode)
        assert struct.name == "renderer"
        assert len(struct.members) == 3
        assert struct.members[0].name == "vao"
        assert isinstance(struct.members[1], FunctionNode)
        assert struct.members[1].name == "renderer"
        assert struct.members[1].params == []
        assert isinstance(struct.members[1].body[0], FunctionCallNode)
        assert struct.members[1].body[0].name == "glGenVertexArrays"
        assert isinstance(struct.members[2], FunctionNode)
        assert struct.members[2].name == "renderer"
        assert struct.members[2].params == [{"type": "const renderer &", "name": ""}]
        assert struct.members[2].body is None
        assert isinstance(function, FunctionNode)
        assert function.name == "main"

    def test_public_rocm_macro_call_statement_can_omit_semicolon(self):
        code = """
        void host(int num_streams, hipStream_t* streams) {
            HIP_CHECK(hipGetLastError())
            HIP_CHECK(hipMemcpy(dst, src, size, hipMemcpyDeviceToHost));
            for(int i = 0; i < num_streams; i++)
            {
                HIP_CHECK(hipStreamDestroy(streams[i]))
            }
        }
        """
        ast = self.parse_code(code)

        first_call = ast.statements[0].body[0]
        second_call = ast.statements[0].body[1]
        loop = ast.statements[0].body[2]
        statement = loop.body[0]

        assert isinstance(first_call, FunctionCallNode)
        assert first_call.name == "HIP_CHECK"
        assert isinstance(second_call, FunctionCallNode)
        assert second_call.name == "HIP_CHECK"
        assert isinstance(loop, ForNode)
        assert isinstance(statement, FunctionCallNode)
        assert statement.name == "HIP_CHECK"

    def test_public_rocm_hipblaslt_templated_constructor_declaration(self):
        code = """
        int main() {
            runner<hipblasLtHalf, hipblasLtHalf, hipblasLtHalf, float, float>
                runner(1024, 512, 1024, 1, 1.f, 1.f, 32 * 1024 * 1024);
            runner.run([&runner] { gemm_ext(runner.handle); });
        }
        """
        ast = self.parse_code(code)

        declaration = ast.statements[0].body[0]
        run_call = ast.statements[0].body[1]

        assert isinstance(declaration, VariableNode)
        assert declaration.vtype == (
            "runner<hipblasLtHalf, hipblasLtHalf, hipblasLtHalf, float, float>"
        )
        assert declaration.name == "runner"
        assert isinstance(declaration.value, FunctionCallNode)
        assert declaration.value.name == declaration.vtype
        assert isinstance(run_call, FunctionCallNode)
        assert isinstance(run_call.name, MemberAccessNode)
        assert run_call.name.object == "runner"
        assert run_call.name.member == "run"

    def test_public_rocm_hipblaslt_and_math_union_declarations_parse(self):
        # Upstream: ROCm/rocm-examples@cf369da, Common/hipblaslt_utils.hpp
        # and HIP-Doc/Reference/HIP-Math-API/math/main.hip.
        code = """
        union compute_type_interface
        {
            float   f32;
            double  f64;
            int32_t i32;
        };

        int64_t ulp_diff(float a, float b)
        {
            union
            {
                float f;
                int32_t i;
            } ua{a}, ub{b};

            if (ua.i < 0) {
                ua.i = ub.i;
            }
            return ua.i;
        }
        """
        ast = self.parse_code(code)

        named_union = ast.statements[0]
        function = ast.statements[1]
        anonymous_union, ua, ub, branch, returned = function.body

        assert isinstance(named_union, StructNode)
        assert named_union.name == "compute_type_interface"
        assert getattr(named_union, "is_union", False) is True
        assert [(member.vtype, member.name) for member in named_union.members] == [
            ("float", "f32"),
            ("double", "f64"),
            ("int32_t", "i32"),
        ]

        assert isinstance(anonymous_union, StructNode)
        assert anonymous_union.name is None
        assert getattr(anonymous_union, "is_union", False) is True
        assert isinstance(ua, VariableNode)
        assert ua.vtype == "union <anonymous>"
        assert ua.name == "ua"
        assert ua.value.elements == ["a"]
        assert isinstance(ub, VariableNode)
        assert ub.vtype == "union <anonymous>"
        assert ub.name == "ub"
        assert ub.value.elements == ["b"]
        assert isinstance(branch, IfNode)
        assert returned.value.member == "i"

    def test_public_rocm_hipdnn_dependent_member_template_call_parse(self):
        # Upstream: ROCm/rocm-examples@cf369da, Common/hipdnn_utils.hpp.
        code = """
        template <typename F>
        bool run(F&& f)
        {
            bool allPassed = true;
            allPassed &= f.template operator()<float, float>(TensorLayout::NCHW);
            return allPassed;
        }
        """
        ast = self.parse_code(code)

        function = ast.statements[0]
        assignment = function.body[1]
        call = assignment.right

        assert isinstance(assignment, AssignmentNode)
        assert assignment.operator == "&="
        assert isinstance(call, FunctionCallNode)
        assert isinstance(call.name, MemberAccessNode)
        assert call.name.object == "f"
        assert call.name.member == "operator()<float, float>"
        assert call.args == ["TensorLayout::NCHW"]

    def test_public_gpu_template_scope_disambiguator_call_parse(self):
        # Inspired by public CUDA/HIP template kernels using
        # OPERATOR::template apply<T>(...) inside GPU wrappers.
        code = """
        template <typename OPERATOR>
        __global__ void call_operator() {
            OPERATOR::template apply<float>(threadIdx.x);
        }
        """
        ast = self.parse_code(code)

        call = ast.statements[0].body[0]

        assert isinstance(call, FunctionCallNode)
        assert call.name == "OPERATOR::apply<float>"
        assert isinstance(call.args[0], HipBuiltinNode)
        assert call.args[0].builtin_name == "threadIdx"

    def test_public_rocm_hiptensor_variable_template_condition_parse(self):
        # Upstream: ROCm/rocm-examples@cf369da, Common/hiptensor_utils.hpp.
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
        ast = self.parse_code(code)

        function = ast.statements[0]
        branch = function.body[0]
        condition = branch.condition

        assert isinstance(branch, IfNode)
        assert isinstance(condition, BinaryOpNode)
        assert condition.op == "||"
        assert condition.left == "std::is_same_v<T, float2>"
        assert condition.right == "std::is_same_v<T, double2>"
        assert isinstance(branch.if_body[0], FunctionCallNode)

    def test_public_rocm_rocprofiler_template_static_member_definition_parse(self):
        # Upstream: ROCm/rocm-examples@cf369da, Common/rocprofiler_utils.hpp.
        code = """
        template<typename T>
        std::mutex safe_printer_impl<T>::print_mutex_{};
        """
        ast = self.parse_code(code)

        definition = ast.statements[0]

        assert isinstance(definition, VariableNode)
        assert definition.vtype == "std::mutex"
        assert definition.name == "safe_printer_impl<T>::print_mutex_"
        assert isinstance(definition.value, InitializerListNode)
        assert definition.value.elements == []

    def test_public_rocm_hip_doc_constexpr_qualified_size_t_global(self):
        code = """
        constexpr std::size_t const_array_size = 32;
        __constant__ double const_array[const_array_size];

        void set_constant_memory(double* values) {
            HIP_CHECK(hipMemcpyToSymbol(
                const_array, values, const_array_size * sizeof(double)));
        }
        """
        ast = self.parse_code(code)

        size = ast.statements[0]
        const_array = ast.statements[1]
        call = ast.statements[2].body[0]

        assert isinstance(size, VariableNode)
        assert size.qualifiers == ["constexpr"]
        assert size.vtype == "std::size_t"
        assert size.name == "const_array_size"
        assert isinstance(const_array, VariableNode)
        assert const_array.vtype == "double[const_array_size]"
        assert const_array.qualifiers == ["__constant__"]
        assert isinstance(call, FunctionCallNode)
        assert call.name == "HIP_CHECK"

    def test_public_rocm_reduction_structured_binding_and_templated_lambda(self):
        code = """
        template<uint32_t WarpSize>
        void host(int dev_id, unsigned* front, std::size_t count) {
            auto [name, block_size, warp_size] = [dev_id]()
            {
                return std::make_tuple(std::string{prop.name}, 256, 64);
            }();

            auto kernel_op = [] __device__(unsigned lhs, unsigned rhs) {
                return max(lhs, rhs);
            };

            tmp::static_for<WarpSize, tmp::not_equal<0>, tmp::divide<2>>(
                [&]<int I>()
                {
                    sink(I);
                });

            HIP_CHECK(hipMalloc((void**)&front, sizeof(unsigned) * count));
        }
        """
        ast = self.parse_code(code)

        function = ast.statements[0]
        binding = function.body[0]
        kernel_op = function.body[1]
        static_for = function.body[2]
        hip_check = function.body[3]

        assert isinstance(binding, VariableNode)
        assert binding.vtype == "auto"
        assert binding.name == "[name, block_size, warp_size]"
        assert isinstance(binding.value, FunctionCallNode)
        assert isinstance(kernel_op.value, FunctionCallNode)
        assert kernel_op.value.name == "lambda"
        assert isinstance(static_for, FunctionCallNode)
        assert static_for.name == (
            "tmp::static_for<WarpSize, tmp::not_equal<0>, tmp::divide<2>>"
        )
        assert isinstance(static_for.args[0], FunctionCallNode)
        assert static_for.args[0].name == "lambda"
        assert isinstance(hip_check, FunctionCallNode)
        assert hip_check.name == "HIP_CHECK"

    def test_public_rocm_static_array_cpp_attributes_and_hip_qualifiers_parse(self):
        code = """
        namespace hip
        {
        template<class T, size_t Size>
        class static_array
        {
        public:
            using size_type       = size_t;
            using reference       = T&;

            [[nodiscard]] __device__ __host__ constexpr size_type size() const noexcept
            {
                return Size;
            }
            [[nodiscard]] __device__ __host__ constexpr reference front() noexcept
            {
                return _elems[0];
            }

            T _elems[Size];
        };

        template<size_t I, class T, size_t Size>
        [[nodiscard]] constexpr T& get(static_array<T, Size>& arr) noexcept
        {
            static_assert(I < Size, "array index out of bounds");
            return arr._elems[I];
        }
        }
        """
        ast = self.parse_code(code)

        static_array = ast.statements[0]
        get = ast.statements[1]
        size_type = static_array.members[0]
        reference = static_array.members[1]
        size = static_array.members[2]
        front = static_array.members[3]
        elems = static_array.members[4]

        assert isinstance(static_array, StructNode)
        assert static_array.name == "static_array"
        assert isinstance(size_type, TypeAliasNode)
        assert size_type.name == "size_type"
        assert size_type.alias_type == "size_t"
        assert isinstance(reference, TypeAliasNode)
        assert reference.name == "reference"
        assert reference.alias_type == "T &"
        assert isinstance(size, FunctionNode)
        assert size.name == "size"
        assert size.qualifiers == ["__device__", "__host__", "constexpr"]
        assert isinstance(front, FunctionNode)
        assert front.name == "front"
        assert front.qualifiers == ["__device__", "__host__", "constexpr"]
        assert isinstance(elems, VariableNode)
        assert elems.vtype == "T[Size]"
        assert elems.name == "_elems"
        assert isinstance(get, FunctionNode)
        assert get.return_type == "T &"
        assert get.name == "get"
        assert get.params[0] == {"type": "static_array<T, Size> &", "name": "arr"}

    def test_public_rocm_callback_specifier_and_post_name_parameter_attributes_parse(
        self,
    ):
        code = """
        static void VX_CALLBACK log_callback(vx_context    context [[maybe_unused]],
                                             vx_reference  ref [[maybe_unused]],
                                             vx_status     status [[maybe_unused]],
                                             const vx_char string[])
        {
            size_t len = strlen(string);
        }
        """
        ast = self.parse_code(code)

        callback = ast.statements[0]
        assert isinstance(callback, FunctionNode)
        assert callback.qualifiers == ["static", "VX_CALLBACK"]
        assert callback.name == "log_callback"
        assert callback.params == [
            {"type": "vx_context", "name": "context"},
            {"type": "vx_reference", "name": "ref"},
            {"type": "vx_status", "name": "status"},
            {"type": "const vx_char[]", "name": "string"},
        ]

    def test_dynamic_shared_memory_parsing_marks_extern_unsized_array(self):
        code = """
        __global__ void kernel() {
            extern __shared__ float shared[];
        }
        """
        ast = self.parse_code(code)

        declaration = ast.statements[0].body[0]
        assert isinstance(declaration, VariableNode)
        assert declaration.vtype == "float[]"
        assert declaration.qualifiers == ["extern", "__shared__"]
        assert declaration.is_extern_shared_memory is True
        assert declaration.is_dynamic_shared_memory is True

    def test_hip_device_property_member_names_can_match_builtin_tokens(self):
        code = """
        void host(hipDeviceProp_t* props_ptr) {
            hipDeviceProp_t props;
            int warp = props.warpSize;
            int pointer_warp = props_ptr->warpSize;
        }
        """
        ast = self.parse_code(code)

        body = ast.statements[0].body
        warp_value = body[1].value
        pointer_warp_value = body[2].value

        assert isinstance(warp_value, MemberAccessNode)
        assert warp_value.object == "props"
        assert warp_value.member == "warpSize"
        assert not warp_value.is_pointer
        assert isinstance(pointer_warp_value, MemberAccessNode)
        assert pointer_warp_value.object == "props_ptr"
        assert pointer_warp_value.member == "warpSize"
        assert pointer_warp_value.is_pointer

    def test_newline_split_initializer_and_builtin_named_members(self):
        code = """
        void host() {
            hipChannelFormatDesc channel_desc
                = hipCreateChannelDesc(8, 0, 0, 0, hipChannelFormatKindUnsigned);
            hipKernelNodeParams params{};
            params.gridDim = dim3(1, 1, 1);
            params.blockDim = dim3(32, 1, 1);
        }
        """
        ast = self.parse_code(code)

        body = ast.statements[0].body
        assert body[0].name == "channel_desc"
        assert isinstance(body[0].value, FunctionCallNode)
        assert body[0].value.name == "hipCreateChannelDesc"
        assert isinstance(body[2].left, MemberAccessNode)
        assert body[2].left.member == "gridDim"
        assert isinstance(body[3].left, MemberAccessNode)
        assert body[3].left.member == "blockDim"

    def test_public_rocm_graph_api_newline_split_vector_constructor_parse(self):
        code = """
        __global__ void create_phantom_kernel(ulonglong3 dim, float3 voxelDim) {
            auto const denorm = float3
            {
                ((dim.x - 1) * voxelDim.x) / 2.f,
                ((dim.y - 1) * voxelDim.y) / 2.f,
                ((dim.z - 1) * voxelDim.z) / 2.f
            };
        }
        """
        ast = self.parse_code(code)

        declaration = ast.statements[0].body[0]

        assert isinstance(declaration, VariableNode)
        assert declaration.vtype == "auto const"
        assert declaration.name == "denorm"
        assert isinstance(declaration.value, FunctionCallNode)
        assert declaration.value.name == "float3"
        assert len(declaration.value.args) == 3
        assert isinstance(declaration.value.args[0], BinaryOpNode)
        assert declaration.value.args[0].op == "/"

    def test_fixed_arrays_and_initializer_lists_parsing(self):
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

        assert isinstance(ast, HipProgramNode)
        assert ast.statements[0].vtype == "float[4]"
        assert isinstance(ast.statements[0].value, InitializerListNode)
        assert ast.statements[1].members[0].vtype == "float[3]"
        assert ast.statements[1].members[1].vtype == "float[2][2]"
        assert ast.statements[2].params[0]["type"] == "float[4]"
        assert ast.statements[2].body[0].vtype == "float[2]"
        assert isinstance(ast.statements[2].body[0].value, InitializerListNode)

    def test_long_long_and_short_int_declarations_parsing(self):
        code = """
        struct NarrowValues {
            signed short int signed_value;
            unsigned short int unsigned_value;
            short unsigned int reordered_unsigned;
            int short signed reordered_signed;
            char unsigned reordered_char;
        };

        void kernel() {
            long long int start = 0;
            unsigned long long int ticks = 1;
            signed short int delta = -1;
            unsigned short int count = 2;
        }
        """
        ast = self.parse_code(code)

        record = ast.statements[0]
        assert record.members[0].vtype == "signed short"
        assert record.members[0].name == "signed_value"
        assert record.members[1].vtype == "unsigned short"
        assert record.members[1].name == "unsigned_value"
        assert record.members[2].vtype == "unsigned short"
        assert record.members[2].name == "reordered_unsigned"
        assert record.members[3].vtype == "signed short"
        assert record.members[3].name == "reordered_signed"
        assert record.members[4].vtype == "unsigned char"
        assert record.members[4].name == "reordered_char"

        body = ast.statements[1].body
        assert body[0].vtype == "long long"
        assert body[0].name == "start"
        assert body[1].vtype == "unsigned long long"
        assert body[1].name == "ticks"
        assert body[2].vtype == "signed short"
        assert body[2].name == "delta"
        assert body[3].vtype == "unsigned short"
        assert body[3].name == "count"

    def test_cpp_function_declarator_spacing_and_qualifiers(self):
        code = """
        template <typename T>
        __global__
        __launch_bounds__(512, 4)
        void
        vector_square(T *C_d, size_t N) {
            C_d[0] = C_d[0];
        }

        __device__ void init_array(float * const a, const unsigned int arraySize) {
            return;
        }

        __host__ __device__ constexpr int round_up(int number, int multiple) {
            return number;
        }

        int main(void) {
            constexpr unsigned int size = 1;
            const unsigned blocks = 512;
            return 0;
        }
        """
        ast = self.parse_code(code)

        kernel = ast.statements[0]
        init_array = ast.statements[1]
        round_up = ast.statements[2]
        main = ast.statements[3]

        assert kernel.name == "vector_square"
        assert kernel.attributes == ["__launch_bounds__(512, 4)"]
        assert kernel.params[0]["type"] == "T *"
        assert init_array.params[0]["type"] == "float * const"
        assert init_array.params[1]["type"] == "const unsigned int"
        assert round_up.name == "round_up"
        assert "constexpr" in round_up.qualifiers
        assert main.params == []
        assert main.body[0].vtype == "unsigned int"
        assert "constexpr" in main.body[0].qualifiers
        assert main.body[1].vtype == "const unsigned int"

    def test_user_defined_atomic_name_is_not_parsed_as_builtin_atomic(self):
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

        helper = ast.statements[0]
        kernel = ast.statements[1]
        shadow_call = kernel.body[0].value
        builtin_call = kernel.body[1]

        assert helper.name == "hipAtomicExch"
        assert isinstance(shadow_call, FunctionCallNode)
        assert not isinstance(shadow_call, AtomicOperationNode)
        assert shadow_call.name == "hipAtomicExch"
        assert isinstance(builtin_call, AtomicOperationNode)

    def test_user_defined_atomic_name_declared_later_is_not_parsed_as_builtin_atomic(
        self,
    ):
        """Test later user-defined atomic names shadow HIP atomic parsing."""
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

        kernel = ast.statements[0]
        helper = ast.statements[1]
        shadow_call = kernel.body[0].value
        builtin_call = kernel.body[1]

        assert helper.name == "hipAtomicExch"
        assert isinstance(shadow_call, FunctionCallNode)
        assert not isinstance(shadow_call, AtomicOperationNode)
        assert shadow_call.name == "hipAtomicExch"
        assert isinstance(builtin_call, AtomicOperationNode)

    def test_multiline_initializer_lists_parsing(self):
        code = """
        void host(float* data, int n) {
            void* packedArgs[] = {
                &data,
                &n,
            };
            float matrix[2][2] = {
                {1.0f, 2.0f},
                {3.0f, 4.0f},
            };
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        body = ast.statements[0].body
        packed_args = body[0]
        assert packed_args.vtype == "void *[]"
        assert isinstance(packed_args.value, InitializerListNode)
        assert packed_args.value.elements[0].op == "&"
        assert packed_args.value.elements[0].operand == "data"
        assert packed_args.value.elements[1].op == "&"
        assert packed_args.value.elements[1].operand == "n"

        matrix = body[1]
        assert matrix.vtype == "float[2][2]"
        assert isinstance(matrix.value, InitializerListNode)
        assert isinstance(matrix.value.elements[0], InitializerListNode)
        assert isinstance(matrix.value.elements[1], InitializerListNode)
        assert matrix.value.elements[0].elements == ["1.0f", "2.0f"]
        assert matrix.value.elements[1].elements == ["3.0f", "4.0f"]

    def test_designated_initializer_lists_parsing(self):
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

        body = ast.statements[1].body
        values = body[0].value.elements
        assert isinstance(values[0], DesignatedInitializerNode)
        assert values[0].designators == [("index", "2")]
        assert values[0].value == "7"
        assert values[1].designators == [("index", "0")]
        assert values[1].value == "1"

        point = body[1].value.elements
        assert point[0].designators == [("field", "y")]
        assert point[0].value == "2.0f"
        assert point[1].designators == [("field", "x")]
        assert point[1].value == "1.0f"

        points = body[2].value.elements
        assert points[0].designators == [("index", "0"), ("field", "y")]
        assert points[0].value == "2.0f"
        assert points[1].designators == [("index", "1"), ("field", "x")]
        assert points[1].value == "3.0f"

    def test_constructor_style_vector_declarations_parsing(self):
        code = """
        void launch() {
            dim3 grid(16, 8, 1);
            dim3 block(32);
            float3 v(1.0f, 2.0f, 3.0f);
            uint4 ids = make_uint4(1u, 2u, 3u, 4u);
            uchar2 bytes(1, 2);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        body = ast.statements[0].body
        assert body[0].vtype == "dim3"
        assert body[0].name == "grid"
        assert isinstance(body[0].value, FunctionCallNode)
        assert body[0].value.name == "dim3"
        assert body[0].value.args == ["16", "8", "1"]
        assert body[1].value.args == ["32"]
        assert body[2].vtype == "float3"
        assert body[2].value.name == "float3"
        assert body[3].vtype == "uint4"
        assert body[3].value.name == "make_uint4"
        assert body[4].vtype == "uchar2"
        assert body[4].value.name == "uchar2"

    def test_rocm_docs_dim3_brace_initializers_parse_as_initializer_lists(self):
        # Source: ROCm HIP C++ language extensions, dim3.
        # URL: https://rocm.docs.amd.com/projects/HIP/en/develop/how-to/hip_cpp_language_extensions.html#dim3
        code = """
        void launch() {
            dim3 empty_braces{};
            dim3 explicit_empty = {};
            dim3 grid{16};
            dim3 block = {32, 2};
            dim3 volume{4, 8, 16};
        }
        """
        ast = self.parse_code(code)

        body = ast.statements[0].body
        for declaration in body:
            assert declaration.vtype == "dim3"
            assert isinstance(declaration.value, InitializerListNode)

        assert body[0].value.elements == []
        assert body[1].value.elements == []
        assert body[2].value.elements == ["16"]
        assert body[3].value.elements == ["32", "2"]
        assert body[4].value.elements == ["4", "8", "16"]

    def test_kernel_launch_parsing(self):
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

        launch = ast.statements[0].body[2]
        assert isinstance(launch, KernelLaunchNode)
        assert launch.kernel_name == "kernel"
        assert launch.blocks == "grid"
        assert launch.threads == "block"
        assert launch.shared_mem == "128"
        assert launch.stream == "stream"
        assert launch.args == ["data", "1"]

    def test_templated_kernel_launch_parsing(self):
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

        host = next(
            statement for statement in ast.statements if statement.name == "host"
        )
        launch = host.body[0]
        assert isinstance(launch, KernelLaunchNode)
        assert launch.kernel_name == "scale<float>"
        assert isinstance(launch.blocks, FunctionCallNode)
        assert launch.blocks.name == "dim3"
        assert launch.blocks.args == ["1"]
        assert isinstance(launch.threads, FunctionCallNode)
        assert launch.threads.name == "dim3"
        assert launch.threads.args == ["32"]
        assert launch.shared_mem is None
        assert launch.stream is None
        assert launch.args == ["data", "2.0f"]

    def test_public_rocm_reduction_hip_kernel_name_direct_launch_parsing(self):
        # Upstream: ROCm/rocm-examples@cf369da68f209c315074204bd0eb61d1a5c015d1,
        # Tutorials/reduction/include/Reduction/v1.hpp.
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
        ast = self.parse_code(code)

        launch = ast.statements[0].body[0]
        assert isinstance(launch, KernelLaunchNode)
        assert launch.kernel_name == "kernel<T, F>"
        assert isinstance(launch.blocks, FunctionCallNode)
        assert launch.blocks.name == "dim3"
        assert isinstance(launch.shared_mem, BinaryOpNode)
        assert launch.stream == "hipStreamDefault"
        assert launch.args == ["front", "back", "kernel_op", "zero_elem", "curr"]

    def test_braced_dim3_kernel_launch_parsing(self):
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

        host = next(
            statement for statement in ast.statements if statement.name == "host"
        )
        launch = host.body[0]
        assert isinstance(launch, KernelLaunchNode)
        assert isinstance(launch.blocks, FunctionCallNode)
        assert launch.blocks.name == "dim3"
        assert launch.blocks.args == ["1", "1", "1"]
        assert isinstance(launch.threads, FunctionCallNode)
        assert launch.threads.name == "dim3"
        assert launch.threads.args == ["32", "1", "1"]
        assert isinstance(host.body[1].value, FunctionCallNode)
        assert host.body[1].value.name == "dim3"
        assert host.body[1].value.args == ["64", "1", "1"]

    def test_computed_kernel_launch_config_parsing(self):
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

        launch = ast.statements[0].body[1]
        assert isinstance(launch, KernelLaunchNode)
        assert isinstance(launch.blocks, BinaryOpNode)
        assert launch.blocks.op == "/"
        assert launch.threads == "blockSize"
        assert isinstance(launch.shared_mem, BinaryOpNode)
        assert launch.shared_mem.op == "*"
        assert isinstance(launch.shared_mem.left, FunctionCallNode)
        assert launch.shared_mem.left.name == "sizeof"
        assert launch.shared_mem.left.args == ["float"]
        assert launch.stream == "stream"
        assert launch.args == ["data", "n"]

    def test_hip_launch_kernel_ggl_parsing(self):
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

        packed_args = ast.statements[0].body[2]
        assert packed_args.vtype == "void *[]"
        assert isinstance(packed_args.value, InitializerListNode)
        assert packed_args.value.elements[0].op == "&"
        assert packed_args.value.elements[0].operand == "data"
        assert packed_args.value.elements[1].operand == "n"

        launch = ast.statements[0].body[3]
        assert isinstance(launch, KernelLaunchNode)
        assert launch.kernel_name == "kernel"
        assert launch.blocks == "grid"
        assert launch.threads == "block"
        assert launch.shared_mem == "0"
        assert launch.stream == "0"
        assert launch.args == ["packedArgs"]

    def test_hip_launch_kernel_parenthesized_kernel_name_from_corpus(self):
        code = """
        void host(hipStream_t stream) {
            hipLaunchKernelGGL((NormKernel1), dim3(1), dim3(128), 0, stream, 1);
        }
        """

        ast = self.parse_code(code)

        launch = ast.statements[0].body[0]
        assert isinstance(launch, KernelLaunchNode)
        assert launch.kernel_name == "NormKernel1"
        assert isinstance(launch.blocks, FunctionCallNode)
        assert launch.blocks.name == "dim3"
        assert launch.blocks.args == ["1"]
        assert isinstance(launch.threads, FunctionCallNode)
        assert launch.threads.name == "dim3"
        assert launch.threads.args == ["128"]
        assert launch.shared_mem == "0"
        assert launch.stream == "stream"
        assert launch.args == ["1"]

    def test_hip_launch_kernel_api_parsing(self):
        code = """
        void host(float* data, int n, int stream) {
            dim3 grid(16);
            dim3 block(32);
            void* packedArgs[] = { &data, &n };
            hipLaunchKernel((const void*)kernel, grid, block, packedArgs, 0, stream);
            hipLaunchKernel(kernel);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        packed_args = ast.statements[0].body[2]
        assert packed_args.vtype == "void *[]"
        assert isinstance(packed_args.value, InitializerListNode)
        assert packed_args.value.elements[0].op == "&"
        assert packed_args.value.elements[0].operand == "data"
        assert packed_args.value.elements[1].operand == "n"

        launch = ast.statements[0].body[3]
        assert isinstance(launch, KernelLaunchNode)
        assert launch.kernel_name == "kernel"
        assert launch.blocks == "grid"
        assert launch.threads == "block"
        assert launch.shared_mem == "0"
        assert launch.stream == "stream"
        assert launch.args == ["packedArgs"]
        assert isinstance(ast.statements[0].body[4], FunctionCallNode)
        assert ast.statements[0].body[4].name == "hipLaunchKernel"

    def test_templated_hip_launch_kernel_ggl_parsing(self):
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

        host = next(
            statement for statement in ast.statements if statement.name == "host"
        )
        launch = host.body[0]
        assert isinstance(launch, KernelLaunchNode)
        assert launch.kernel_name == "scale<float>"
        assert isinstance(launch.blocks, FunctionCallNode)
        assert launch.blocks.name == "dim3"
        assert launch.blocks.args == ["1"]
        assert isinstance(launch.threads, FunctionCallNode)
        assert launch.threads.name == "dim3"
        assert launch.threads.args == ["32"]
        assert launch.shared_mem == "0"
        assert launch.stream == "0"
        assert launch.args == ["data", "2.0f"]

    def test_rocm_rocprim_hip_kernel_name_ggl_parsing(self):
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
        ast = self.parse_code(code)

        launch = ast.statements[0].body[0]
        assert isinstance(launch, KernelLaunchNode)
        assert launch.kernel_name == (
            "example_union_storage_types<block_size, items_per_thread, int>"
        )
        assert isinstance(launch.blocks, FunctionCallNode)
        assert launch.blocks.name == "dim3"
        assert launch.blocks.args == ["grid_size"]
        assert isinstance(launch.threads, FunctionCallNode)
        assert launch.threads.name == "dim3"
        assert launch.threads.args == ["block_size"]
        assert launch.shared_mem == "0"
        assert launch.stream == "0"
        assert launch.args == ["device_input", "device_output"]

    def test_hip_launch_kernel_casted_packed_args_parsing(self):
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

        packed_args = ast.statements[0].body[2]
        assert packed_args.vtype == "void * *"
        assert isinstance(packed_args.value, InitializerListNode)

        launch = ast.statements[0].body[3]
        assert isinstance(launch, KernelLaunchNode)
        assert launch.kernel_name == "kernel"
        assert len(launch.args) == 1
        assert isinstance(launch.args[0], CastNode)
        assert launch.args[0].target_type == "void * *"
        assert launch.args[0].expression == "packedArgs"

    def test_hip_launch_kernel_compound_literal_args_parsing(self):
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

        launch = ast.statements[0].body[2]
        assert isinstance(launch, KernelLaunchNode)
        assert len(launch.args) == 1
        assert isinstance(launch.args[0], CastNode)
        assert launch.args[0].target_type == "void * []"
        assert isinstance(launch.args[0].expression, InitializerListNode)
        assert launch.args[0].expression.elements[0].op == "&"
        assert launch.args[0].expression.elements[0].operand == "data"
        assert launch.args[0].expression.elements[1].operand == "n"

    def test_runtime_error_status_parsing(self):
        code = """
        void host(float* data, int n) {
            hipError_t err = hipMalloc((void**)&data, n * sizeof(float));
            if (err != hipSuccess) { return; }
            err = hipDeviceSynchronize();
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        body = ast.statements[0].body
        assert body[0].vtype == "hipError_t"
        assert isinstance(body[0].value, FunctionCallNode)
        assert body[0].value.name == "hipMalloc"
        assert isinstance(body[1], IfNode)
        assert body[1].condition.right == "hipSuccess"
        assert isinstance(body[2], AssignmentNode)
        assert isinstance(body[2].right, FunctionCallNode)
        assert body[2].right.name == "hipDeviceSynchronize"

    def test_cpp17_if_initializer_parsing(self):
        code = """
        int main() {
            if(auto err = hipDeviceSynchronize(); err != hipSuccess)
                return 1;
            return 0;
        }
        """
        ast = self.parse_code(code)

        block, after = ast.statements[0].body
        body = block.statements
        assert isinstance(body[0], VariableNode)
        assert body[0].vtype == "auto"
        assert body[0].name == "err"
        assert isinstance(body[0].value, FunctionCallNode)
        assert body[0].value.name == "hipDeviceSynchronize"
        assert isinstance(body[1], IfNode)
        assert body[1].condition.left == "err"
        assert body[1].condition.op == "!="
        assert body[1].condition.right == "hipSuccess"
        assert isinstance(body[1].if_body, ReturnNode)
        assert after.value == "0"

    def test_public_rocm_address_retrieval_multiline_if_initializer_parse(self):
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
        ast = self.parse_code(code)

        body = ast.statements[0].body[4].statements
        assert isinstance(body[0], VariableNode)
        assert body[0].vtype == "auto"
        assert body[0].name == "err"
        assert isinstance(body[0].value, FunctionCallNode)
        assert body[0].value.name == "hipGetProcAddress"
        assert isinstance(body[1], IfNode)
        assert body[1].condition.left == "err"
        assert body[1].condition.op == "!="
        assert body[1].condition.right == "hipSuccess"

    def test_std_chrono_benchmark_expressions_parsing(self):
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

        body = ast.statements[0].body
        assert body[0].vtype == "auto"
        assert body[0].value.name == "std::chrono::high_resolution_clock::now"
        assert isinstance(body[1], KernelLaunchNode)
        assert body[2].value.name == "std::chrono::high_resolution_clock::now"
        assert isinstance(body[3].value.name, MemberAccessNode)
        assert body[3].value.name.member == "count"
        duration_call = body[3].value.name.object
        assert (
            duration_call.name
            == "std::chrono::duration_cast<std::chrono::microseconds>"
        )
        assert isinstance(duration_call.args[0], BinaryOpNode)
        assert body[4].value.op == "<"

    def test_device_lambda_expression_parsing(self):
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

        body = ast.statements[0].body
        folded_lambda = body[0].value.args[2]
        assert isinstance(folded_lambda, FunctionCallNode)
        assert folded_lambda.name == "lambda"
        assert [(arg.vtype, arg.name) for arg in folded_lambda.args[:-1]] == [
            ("int", "acc"),
            ("int", "x"),
        ]
        assert isinstance(folded_lambda.args[-1], BinaryOpNode)

        mapped_lambda = body[1].value.args[1]
        assert isinstance(mapped_lambda, FunctionCallNode)
        assert mapped_lambda.name == "lambda"
        assert isinstance(mapped_lambda.args[0], VariableNode)
        assert mapped_lambda.args[0].vtype == "float3"
        assert mapped_lambda.args[0].name == "color"
        assert mapped_lambda.args[-1] == "{ prepare(color); return color; }"

    def test_std_vector_host_buffer_parsing(self):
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

        body = ast.statements[0].body
        assert body[0].vtype == "std::vector<float>"
        assert body[0].name == "h"
        assert body[0].value.name == "std::vector<float>"
        copy_call = body[1]
        assert isinstance(copy_call, FunctionCallNode)
        assert copy_call.name == "hipMemcpy"
        assert isinstance(copy_call.args[1].name, MemberAccessNode)
        assert copy_call.args[1].name.member == "data"
        assert isinstance(copy_call.args[2], BinaryOpNode)
        assert isinstance(copy_call.args[2].left.name, MemberAccessNode)
        assert copy_call.args[2].left.name.member == "size"
        assert body[2].value.op == "<"
        assert isinstance(body[3], FunctionCallNode)
        assert body[3].name == "std::chrono::high_resolution_clock::now"

    def test_std_array_host_buffer_parsing(self):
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

        body = ast.statements[0].body
        assert body[0].vtype == "std::array<float, 4>"
        assert body[0].name == "h"
        assert isinstance(body[0].value, InitializerListNode)
        assert body[0].value.elements == [
            "1.0f",
            "2.0f",
            "3.0f",
            "4.0f",
        ]
        assert body[1].vtype == "std::array<float, 4>"
        assert body[1].name == "zeros"
        assert isinstance(body[1].value, InitializerListNode)
        assert body[1].value.elements == []
        copy_call = body[2]
        assert isinstance(copy_call, FunctionCallNode)
        assert copy_call.name == "hipMemcpy"
        assert isinstance(copy_call.args[1].name, MemberAccessNode)
        assert copy_call.args[1].name.member == "data"
        assert isinstance(copy_call.args[2], BinaryOpNode)
        assert isinstance(copy_call.args[2].left.name, MemberAccessNode)
        assert copy_call.args[2].left.name.member == "size"

    def test_host_index_fill_scalar_constructor_parsing(self):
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

        body = ast.statements[0].body
        assert isinstance(body[1], ForNode)
        assignment = body[1].body[0]
        assert isinstance(assignment, AssignmentNode)
        assert isinstance(assignment.right, FunctionCallNode)
        assert assignment.right.name == "float"
        assert assignment.right.args == ["i"]

    def test_reference_host_helper_parameters_parsing(self):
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

        assert ast.statements[0].params[0]["type"] == "std::vector<float> &"
        assert ast.statements[1].return_type == "size_t"
        assert ast.statements[1].params[0]["type"] == "const std::vector<float> &"

    def test_pointer_parameter_declarator_reuses_base_type(self):
        code = """
        void prepare(__half *d_in1, *d_in2) {
            sink(d_in1, d_in2);
        }
        """

        ast = self.parse_code(code)

        function = ast.statements[0]
        assert function.params == [
            {"type": "__half *", "name": "d_in1"},
            {"type": "__half *", "name": "d_in2"},
        ]

    def test_public_rocm_fp16_pointer_declaration_list_parsing(self):
        # Upstream: ROCm/rocm-examples@cf369da,
        # HIP-Doc/Reference/Low-Precision-Floating-Point-Types/low_precision_float_fp16/main.hip.
        code = """
        int main() {
            __half *d_in1, *d_in2;
            std::vector<__half> in1_half(size), in2_half(size);
        }
        """

        ast = self.parse_code(code)

        body = ast.statements[0].body
        assert [declaration.vtype for declaration in body] == [
            "__half *",
            "__half *",
            "std::vector<__half>",
            "std::vector<__half>",
        ]
        assert [declaration.name for declaration in body] == [
            "d_in1",
            "d_in2",
            "in1_half",
            "in2_half",
        ]

    def test_public_rocm_vulkan_qualified_constructor_parameters_parsing(self):
        code = """
        base_dispatch::base_dispatch(PFN_vkGetInstanceProcAddr loader)
            : get_instance_proc_addr(loader), status(0)
        {
            this->get_instance_proc_addr = loader;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        constructor = ast.statements[0]
        assert constructor.name == "base_dispatch::base_dispatch"
        assert constructor.return_type == ""
        assert constructor.params == [
            {"type": "PFN_vkGetInstanceProcAddr", "name": "loader"}
        ]

    def test_default_parameter_values_are_kept_in_parameter_lists(self):
        code = """
        VkInstance create_instance(const bool with_validation = true,
                                   const int flags = make_flags(1, 2)) {
            return instance;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        function = ast.statements[0]
        assert [(param["type"], param["name"]) for param in function.params] == [
            ("const bool", "with_validation"),
            ("const int", "flags"),
        ]
        assert function.params[0]["default"] == "true"
        assert isinstance(function.params[1]["default"], FunctionCallNode)
        assert function.params[1]["default"].name == "make_flags"

    def test_resource_keyword_can_be_contextual_variable_name(self):
        code = """
        VkSurfaceKHR create_surface() {
            VkSurfaceKHR surface;
            sink(&surface);
            return surface;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        body = ast.statements[0].body
        assert body[0].vtype == "VkSurfaceKHR"
        assert body[0].name == "surface"
        assert body[2].value == "surface"

    def test_scoped_member_function_definition_with_trailing_const(self):
        code = """
        VkSurfaceFormatKHR graphics_context::find_surface_format() const {
            return format;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        function = ast.statements[0]
        assert function.return_type == "VkSurfaceFormatKHR"
        assert function.name == "graphics_context::find_surface_format"

    def test_restrict_pointer_qualifier_parsing(self):
        code = """
        __global__ void kernel(const float* __restrict__ input,
                               float __restrict__* output,
                               const double* __restrict public_input) {
            output[threadIdx.x] = input[threadIdx.x];
        }
        void host(float* data) {
            float* __restrict__ p = data;
            const float* __restrict__ cp = data;
            float *__restrict__ a = data, *__restrict__ b = data;
            double* __restrict public_ptr = public_input;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        assert [param["type"] for param in ast.statements[0].params] == [
            "const float * __restrict__",
            "float __restrict__ *",
            "const double * __restrict",
        ]

        body = ast.statements[1].body
        assert [var.vtype for var in body] == [
            "float * __restrict__",
            "const float * __restrict__",
            "float * __restrict__",
            "float * __restrict__",
            "double * __restrict",
        ]
        assert [var.name for var in body] == ["p", "cp", "a", "b", "public_ptr"]

    def test_multiline_parameter_lists_parsing(self):
        code = """
        void resource_lifecycle(
            hipResourceDesc* resourceDesc,
            hipTextureDesc* textureDesc
        ) {
            sink(resourceDesc, textureDesc);
        }

        __global__ void kernel(
            const float* input,
            float* output,
            int n
        ) {
            output[threadIdx.x] = input[threadIdx.x] + n;
        }
        """

        ast = self.parse_code(code)

        host = ast.statements[0]
        assert isinstance(host, FunctionNode)
        assert host.name == "resource_lifecycle"
        assert host.params == [
            {"type": "hipResourceDesc *", "name": "resourceDesc"},
            {"type": "hipTextureDesc *", "name": "textureDesc"},
        ]

        kernel = ast.statements[1]
        assert isinstance(kernel, KernelNode)
        assert kernel.name == "kernel"
        assert kernel.params == [
            {"type": "const float *", "name": "input"},
            {"type": "float *", "name": "output"},
            {"type": "int", "name": "n"},
        ]

    def test_rvalue_reference_declarations_parsing(self):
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

        assert [param["type"] for param in ast.statements[0].params] == [
            "float &&",
            "const float &&",
        ]

        body = ast.statements[1].body
        assert [stmt.vtype for stmt in body[:4]] == [
            "auto &&",
            "const auto &&",
            "float &&",
            "bool",
        ]
        assert body[3].value.op == "&&"
        assert isinstance(body[4], RangeForNode)
        assert body[4].vtype == "auto &&"

    def test_cpp_named_casts_parse_as_cast_nodes(self):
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

        body = ast.statements[0].body
        assert isinstance(body[0].value, CastNode)
        assert body[0].value.target_type == "float"
        assert body[0].value.expression == "i"
        assert isinstance(body[1].value, CastNode)
        assert body[1].value.target_type == "float*"
        assert body[1].value.expression == "input"
        assert isinstance(body[2].args[0], CastNode)
        assert body[2].args[0].target_type == "void**"
        assert body[2].args[0].expression.op == "&"
        assert body[2].args[0].expression.operand == "data"

    def test_new_delete_host_allocation_parsing(self):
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

        body = ast.statements[0].body
        assert isinstance(body[0].value, NewNode)
        assert body[0].value.target_type == "float"
        assert body[0].value.size == "n"
        assert body[0].value.is_array is True
        assert isinstance(body[1].value, NewNode)
        assert body[1].value.target_type == "int"
        assert body[1].value.args == []
        assert body[1].value.is_array is False
        assert body[2].value.args == ["1.0f"]
        assert isinstance(body[3], AssignmentNode)
        assert isinstance(body[4], DeleteNode)
        assert body[4].expression == "h"
        assert body[4].is_array is True
        assert isinstance(body[5], DeleteNode)
        assert body[5].expression == "q"
        assert body[5].is_array is False

    def test_public_rocprim_placement_new_pack_expansion_parsing(self):
        # Upstream: ROCm/rocPRIM
        # Commit: 6dbfc3bb464a3f159b6a649e1d862c171bca32dc
        # Path: rocprim/include/rocprim/types/uninitialized_array.hpp
        code = """
        template<typename T, typename... Args>
        __device__ T& emplace(unsigned int index, Args&&... args) {
            T* ptr = reinterpret_cast<T*>(&storage[0]) + index;
            return *new(ptr) T(std::forward<Args>(args)...);
        }
        """
        ast = self.parse_code(code)

        function = ast.statements[0]
        ptr = function.body[0]
        returned = function.body[1]
        placement_new = returned.value.operand
        pack_expansion = placement_new.args[0]

        assert function.params[1] == {"type": "Args && ...", "name": "args"}
        assert isinstance(ptr.value, BinaryOpNode)
        assert isinstance(returned.value, UnaryOpNode)
        assert returned.value.op == "*"
        assert isinstance(placement_new, NewNode)
        assert placement_new.target_type == "T"
        assert placement_new.placement_args == ["ptr"]
        assert isinstance(pack_expansion, FunctionCallNode)
        assert pack_expansion.name == HipParser.PACK_EXPANSION_FUNCTION_NAME
        assert pack_expansion.args[0].name == "std::forward<Args>"

    def test_unique_ptr_host_allocation_parsing(self):
        code = """
        void host(int n) {
            std::unique_ptr<float[]> h = std::make_unique<float[]>(n);
            std::unique_ptr<int> q = std::make_unique<int>();
            std::unique_ptr<float[]> owned(new float[n]);
            float* raw = h.get();
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        body = ast.statements[0].body
        assert body[0].vtype == "std::unique_ptr<float[]>"
        assert isinstance(body[0].value, FunctionCallNode)
        assert body[0].value.name == "std::make_unique<float[]>"
        assert body[0].value.args == ["n"]
        assert body[1].vtype == "std::unique_ptr<int>"
        assert body[1].value.name == "std::make_unique<int>"
        assert body[2].value.name == "std::unique_ptr<float[]>"
        assert isinstance(body[2].value.args[0], NewNode)
        assert body[2].value.args[0].is_array is True
        assert isinstance(body[3].value, FunctionCallNode)
        assert isinstance(body[3].value.name, MemberAccessNode)
        assert body[3].value.name.object == "h"
        assert body[3].value.name.member == "get"

    def test_qualified_template_argument_spacing_parsing(self):
        code = """
        void host(int n) {
            std::unique_ptr<const float[]> h =
                std::make_unique<const float[]>(n);
            std::array<unsigned int, 4> ids{};
            std::vector<const unsigned int> flags;
            auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                elapsed
            ).count();
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        body = ast.statements[0].body
        assert body[0].vtype == "std::unique_ptr<const float[]>"
        assert body[0].value.name == "std::make_unique<const float[]>"
        assert body[1].vtype == "std::array<unsigned int, 4>"
        assert body[2].vtype == "std::vector<const unsigned int>"
        assert body[3].value.name.member == "count"
        assert (
            body[3].value.name.object.name
            == "std::chrono::duration_cast<std::chrono::microseconds>"
        )

    def test_nested_template_argument_parsing(self):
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

        body = ast.statements[0].body
        assert body[0].vtype == "std::vector<std::array<unsigned int, 4>>"
        assert body[1].vtype == "std::vector<std::vector<float>>"
        assert body[2].vtype == "std::unique_ptr<const float*>"
        assert body[2].value.name == "std::make_unique<const float*>"
        assert body[3].vtype == "std::unique_ptr<float[], HostDeleter>"
        assert body[3].value.name == "std::unique_ptr<float[], HostDeleter>"
        assert isinstance(body[3].value.args[0], NewNode)

    def test_type_alias_parsing(self):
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

        assert isinstance(ast.statements[0], TypeAliasNode)
        assert ast.statements[0].name == "HostBuffer"
        assert ast.statements[0].alias_type == "std::unique_ptr<float[]>"
        assert isinstance(ast.statements[1], TypeAliasNode)
        assert ast.statements[1].name == "Table"
        assert (
            ast.statements[1].alias_type == "std::vector<std::array<unsigned int, 4>>"
        )

        body = ast.statements[2].body
        assert isinstance(body[0], TypeAliasNode)
        assert body[0].name == "LocalBuffer"
        assert body[0].alias_type == "std::unique_ptr<float[], HostDeleter>"
        assert body[1].vtype == "HostBuffer"
        assert body[2].vtype == "HostBuffer *"
        assert body[3].vtype == "LocalBuffer"
        assert body[4].vtype == "Table"
        assert body[5].name == "consume"

    def test_public_rocm_optical_flow_function_pointer_typedef_parsing(self):
        code = """
        typedef stbi_uc *(*resample_row_func)(stbi_uc *out,
                                              stbi_uc *in0,
                                              stbi_uc *in1,
                                              int w,
                                              int hs);
        """
        ast = self.parse_code(code)

        alias = ast.statements[0]
        assert isinstance(alias, TypeAliasNode)
        assert alias.name == "resample_row_func"
        assert alias.alias_type == "stbi_uc * (*)"

    def test_public_rocm_device_query_namespace_block_parsing(self):
        code = """
        namespace
        {
        constexpr unsigned int col_w = 26;

        double khz_to_mhz(size_t f)
        {
            return f / 1000.;
        }
        }

        namespace helpers
        {
        __device__ float add(float a, float b)
        {
            return a + b;
        }
        }

        int main()
        {
            return 0;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        assert len(ast.statements) == 4
        assert isinstance(ast.statements[0], VariableNode)
        assert ast.statements[0].name == "col_w"
        assert ast.statements[0].qualifiers == ["constexpr"]
        assert isinstance(ast.statements[1], FunctionNode)
        assert ast.statements[1].name == "khz_to_mhz"
        assert isinstance(ast.statements[2], FunctionNode)
        assert ast.statements[2].name == "add"
        assert "__device__" in ast.statements[2].qualifiers
        assert isinstance(ast.statements[3], FunctionNode)
        assert ast.statements[3].name == "main"

    def test_typedef_multi_declarator_alias_parsing(self):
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

        assert [(alias.name, alias.alias_type) for alias in ast.statements[:5]] == [
            ("Real", "float"),
            ("RealPtr", "float *"),
            ("Tile", "float[16]"),
            ("Buffer", "std::unique_ptr<float[]>"),
            ("BufferPtr", "std::unique_ptr<float[]> *"),
        ]

        function = ast.statements[5]
        assert function.params[1]["type"] == "Real"
        assert [stmt.vtype for stmt in function.body[:5]] == [
            "Real",
            "RealPtr",
            "Tile",
            "Buffer",
            "BufferPtr",
        ]
        assert function.body[5].name == "consume"

    def test_typedef_struct_alias_parsing(self):
        code = """
        typedef struct Existing *ExistingPtr;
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

        alias = ast.statements[0]
        pair = ast.statements[1]
        kernel = ast.statements[2]
        assert isinstance(alias, TypeAliasNode)
        assert alias.name == "ExistingPtr"
        assert alias.alias_type == "struct Existing *"
        assert isinstance(pair, StructNode)
        assert pair.name == "Pair"
        assert [(member.vtype, member.name) for member in pair.members] == [
            ("unsigned int", "x"),
            ("unsigned int", "y"),
        ]
        assert isinstance(kernel, KernelNode)
        assert kernel.params[0]["type"] == "Pair *"
        assert kernel.params[0]["name"] == "pairs"

    def test_type_alias_c_style_cast_parsing(self):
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

        body = ast.statements[1].body
        assert len(body) == 1
        assert isinstance(body[0], ReturnNode)
        assert isinstance(body[0].value, CastNode)
        assert body[0].value.target_type == "LaneMask"
        assert body[0].value.expression == "x"

    def test_cuda_samples_const_unknown_pointer_pointer_c_style_cast_parsing(self):
        code = """
        void compile_shader(char* data, int size) {
            glShaderSource(shader, 1, (const GLchar **)&data, &size);
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        call = ast.statements[0].body[0]
        shader_source = call.args[2]
        size_arg = call.args[3]

        assert isinstance(call, FunctionCallNode)
        assert isinstance(shader_source, CastNode)
        assert shader_source.target_type == "const GLchar * *"
        assert isinstance(shader_source.expression, UnaryOpNode)
        assert shader_source.expression.op == "&"
        assert shader_source.expression.operand == "data"
        assert isinstance(size_arg, UnaryOpNode)
        assert size_arg.op == "&"
        assert size_arg.operand == "size"

    def test_auto_pointer_reference_local_declarations_parsing(self):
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

        body = ast.statements[0].body
        assert isinstance(body[2], BinaryOpNode)
        assert [var.vtype for var in body[3:]] == [
            "auto &",
            "auto *",
            "const auto *",
            "auto *",
            "auto *",
        ]
        assert [var.name for var in body[3:]] == ["x", "p", "cp", "q", "r"]
        assert body[3].value.array == "h"
        assert body[3].value.index == "0"
        assert [var.value for var in body[4:]] == ["data", "data", "data", "data"]

    def test_public_rocm_graph_api_newline_after_parenthesized_deref_parse(self):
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
        ast = self.parse_code(code)

        declaration = ast.statements[0].body[0]
        dereference = declaration.value

        assert isinstance(declaration, VariableNode)
        assert declaration.name == "backwardLeafNode"
        assert isinstance(dereference, UnaryOpNode)
        assert dereference.op == "*"
        assert isinstance(dereference.operand, FunctionCallNode)
        assert dereference.operand.name == "std::find_if"
        assert dereference.operand.args[0].name == "std::begin"
        assert dereference.operand.args[1].name == "std::end"
        assert dereference.operand.args[2] == "is_leaf"

    def test_multi_declarator_host_setup_parsing(self):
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

        body = ast.statements[0].body
        assert [var.name for var in body] == [
            "a",
            "b",
            "c",
            "d_a",
            "d_b",
            "x",
            "y",
            "z",
            "weights",
            "bias",
        ]
        assert body[0].vtype == "std::vector<float>"
        assert body[0].value.name == "std::vector<float>"
        assert body[1].value.args == ["n"]
        assert body[3].vtype == "float *"
        assert body[4].vtype == "float *"
        assert body[5].value == "1"
        assert body[6].value == "2"
        assert body[7].value is None
        assert body[8].vtype == "float[2]"
        assert isinstance(body[8].value, InitializerListNode)
        assert body[9].vtype == "float"
        assert body[9].value == "3.0f"

    def test_multi_declarator_for_initializer_parsing(self):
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

        first_loop = ast.statements[0].body[0]
        assert isinstance(first_loop, ForNode)
        assert [var.name for var in first_loop.init] == ["i", "j"]
        assert [var.vtype for var in first_loop.init] == ["int", "int"]
        assert first_loop.init[0].value == "0"
        assert first_loop.init[1].value == "n"

        second_loop = ast.statements[0].body[1]
        assert isinstance(second_loop, ForNode)
        assert [var.name for var in second_loop.init] == ["pa", "pb"]
        assert [var.vtype for var in second_loop.init] == ["float *", "float *"]
        assert second_loop.init[0].value == "a"
        assert second_loop.init[1].value == "b"

    def test_multi_expression_for_update_parsing(self):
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

        loop = ast.statements[0].body[0]
        assert isinstance(loop, ForNode)
        assert isinstance(loop.update, list)
        assert len(loop.update) == 2
        assert isinstance(loop.update[0], UnaryOpNode)
        assert loop.update[0].op == "++"
        assert loop.update[0].operand == "i"
        assert isinstance(loop.update[1], UnaryOpNode)
        assert loop.update[1].op == "--"
        assert loop.update[1].operand == "j"

    def test_multi_expression_for_initializer_parsing(self):
        code = """
        void host(int n, int *val, int *out, int out_stride) {
            int i;
            int *v;
            int *o;
            for (i = 0, v = val, o = out; i < n; ++i, v += 8, o += out_stride) {
                sink(o[i]);
            }
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        loop = ast.statements[0].body[3]
        assert isinstance(loop, ForNode)
        assert isinstance(loop.init, list)
        assert len(loop.init) == 3
        assert [init.left for init in loop.init] == ["i", "v", "o"]
        assert [init.operator for init in loop.init] == ["=", "=", "="]

    def test_range_based_for_loop_parsing(self):
        code = """
        void host(std::vector<float>& h) {
            for (auto& x : h) {
                x = 1.0f;
            }
            for (const auto& x : h) {
                sink(x);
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

        loops = ast.statements[0].body
        assert all(isinstance(loop, RangeForNode) for loop in loops)
        assert [(loop.vtype, loop.name, loop.iterable) for loop in loops] == [
            ("auto &", "x", "h"),
            ("const auto &", "x", "h"),
            ("float", "y", "h"),
        ]

    def test_qualified_declarations_parsing(self):
        code = """
        static float cached = 1.0f;
        unsigned int mask = 3u;
        signed int signedMask = -1;
        long long wide = 2ll;
        unsigned long long uwide = 3ull;
        hipArray_t array;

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

        assert ast.statements[0].vtype == "float"
        assert ast.statements[1].vtype == "unsigned int"
        assert ast.statements[2].vtype == "signed int"
        assert ast.statements[3].vtype == "long long"
        assert ast.statements[4].vtype == "unsigned long long"
        assert ast.statements[5].vtype == "hipArray_t"
        assert ast.statements[6].params[0]["type"] == "unsigned int *"
        assert ast.statements[6].params[1]["type"] == "const float"
        assert ast.statements[6].params[2]["type"] == "long long"
        assert ast.statements[6].body[0].vtype == "const int"
        assert ast.statements[6].body[1].vtype == "unsigned int"
        assert ast.statements[6].body[2].vtype == "unsigned long long"
        assert ast.statements[6].body[3].vtype == "long long"
        assert ast.statements[6].body[3].value.target_type == "long long"
        assert ast.statements[6].body[4].vtype == "float"

    def test_qualified_and_pointer_return_functions_parsing(self):
        code = """
        unsigned int lane_mask() { return 3u; }
        float* get_data(float* data) { return data; }
        const float* get_const_data(const float* data) { return data; }
        static inline unsigned int helper(unsigned int x) { return x; }
        inline __device__ float scale(float value) { return value * 2.0f; }
        __forceinline__ __device__ float fast_add(float a, float b) { return a + b; }
        __noinline__ __device__ float slow_sub(float a, float b) { return a - b; }
        __launch_bounds__(256, 2) __global__ void bounded(float* data) {
            data[threadIdx.x] = 0.0f;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        assert ast.statements[0].return_type == "unsigned int"
        assert ast.statements[1].return_type == "float *"
        assert ast.statements[1].params[0]["type"] == "float *"
        assert ast.statements[2].return_type == "const float *"
        assert ast.statements[2].params[0]["type"] == "const float *"
        assert ast.statements[3].return_type == "unsigned int"
        assert "static" in ast.statements[3].qualifiers
        assert "inline" in ast.statements[3].qualifiers
        assert ast.statements[4].name == "scale"
        assert ast.statements[4].qualifiers == ["inline", "__device__"]
        assert ast.statements[5].name == "fast_add"
        assert "__forceinline__" in ast.statements[5].qualifiers
        assert "__device__" in ast.statements[5].qualifiers
        assert ast.statements[6].name == "slow_sub"
        assert "__noinline__" in ast.statements[6].qualifiers
        assert "__device__" in ast.statements[6].qualifiers
        assert ast.statements[7].name == "bounded"
        assert ast.statements[7].attributes == ["__launch_bounds__(256, 2)"]

    def test_builtin_token_names_can_be_regular_parameters(self):
        code = """
        __device__ int block_lookup(int blockIdx, int threadIdx) {
            return blockIdx + threadIdx;
        }
        """
        ast = self.parse_code(code)

        function = ast.statements[0]
        assert function.params == [
            {"type": "int", "name": "blockIdx"},
            {"type": "int", "name": "threadIdx"},
        ]
        assert isinstance(function.body[0], ReturnNode)

    def test_launch_bounds_after_return_type_kernel_parsing(self):
        code = """
        __global__ void __launch_bounds__(MAX_THREADS_PER_BLOCK, MIN_WARPS_PER_EXECUTION_UNIT)
        documented_kernel(float* out) {
            out[threadIdx.x] = 1.0f;
        }

        __global__ static __launch_bounds__(BlockSize) void reduction_kernel(float* out) {
            out[threadIdx.x] = 2.0f;
        }
        """
        ast = self.parse_code(code)

        documented_kernel = ast.statements[0]
        reduction_kernel = ast.statements[1]

        assert isinstance(documented_kernel, KernelNode)
        assert documented_kernel.name == "documented_kernel"
        assert documented_kernel.attributes == [
            "__launch_bounds__(MAX_THREADS_PER_BLOCK, MIN_WARPS_PER_EXECUTION_UNIT)"
        ]
        assert documented_kernel.params[0]["type"] == "float *"

        assert isinstance(reduction_kernel, KernelNode)
        assert reduction_kernel.name == "reduction_kernel"
        assert "static" in reduction_kernel.qualifiers
        assert reduction_kernel.attributes == ["__launch_bounds__(BlockSize)"]
        assert reduction_kernel.params[0]["type"] == "float *"

    def test_official_hip_post_parameter_work_group_size_attribute_parsing(self):
        code = """
        __global__ void dot(double *a, double *b, const int n)
            __attribute__((amdgpu_flat_work_group_size(1, 512))) {
            a[threadIdx.x] = b[threadIdx.x];
        }
        """
        ast = self.parse_code(code)

        kernel = ast.statements[0]

        assert isinstance(kernel, KernelNode)
        assert kernel.name == "dot"
        assert kernel.attributes == [
            "__attribute__((amdgpu_flat_work_group_size(1,512)))"
        ]
        assert kernel.params == [
            {"type": "double *", "name": "a"},
            {"type": "double *", "name": "b"},
            {"type": "const int", "name": "n"},
        ]
        assert isinstance(kernel.body[0], AssignmentNode)

    def test_rocwmma_kernel_macro_with_launch_bounds_from_corpus(self):
        code = """
        ROCWMMA_KERNEL void __launch_bounds__(256) gemm(float* out) {
            out[threadIdx.x] = 0.0f;
        }
        """

        ast = self.parse_code(code)
        kernel = ast.statements[0]

        assert isinstance(kernel, KernelNode)
        assert kernel.name == "gemm"
        assert kernel.attributes == ["__launch_bounds__(256)"]
        assert kernel.params[0]["type"] == "float *"

    def test_trailing_return_type_functions_from_rocm_corpus(self):
        code = """
        __device__ auto device_value(unsigned long long dim) -> float {
            return 0.0f;
        }

        auto host_value() -> unsigned long long {
            return 1ull;
        }
        """

        ast = self.parse_code(code)
        device_value = ast.statements[0]
        host_value = ast.statements[1]

        assert isinstance(device_value, FunctionNode)
        assert device_value.return_type == "float"
        assert "__device__" in device_value.qualifiers
        assert device_value.params[0]["type"] == "unsigned long long"
        assert isinstance(device_value.body[0], ReturnNode)

        assert isinstance(host_value, FunctionNode)
        assert host_value.return_type == "unsigned long long"
        assert isinstance(host_value.body[0], ReturnNode)

    def test_c_linkage_kernel_parsing(self):
        code = """
        extern "C"
        __global__ void vector_add(float* output, float* input1, float* input2, size_t size) {
            int i = threadIdx.x;
            if (i < size) {
                output[i] = input1[i] + input2[i];
            }
        }
        """
        ast = self.parse_code(code)

        kernel = ast.statements[0]
        assert isinstance(kernel, KernelNode)
        assert kernel.name == "vector_add"
        assert kernel.qualifiers == ["extern", "__global__"]
        assert kernel.linkage == "C"
        assert kernel.params == [
            {"type": "float *", "name": "output"},
            {"type": "float *", "name": "input1"},
            {"type": "float *", "name": "input2"},
            {"type": "size_t", "name": "size"},
        ]

    def test_c_linkage_block_parsing(self):
        code = """
        extern "C" {
        __global__ void kernel(float* out) {
            out[threadIdx.x] = 1.0f;
        }
        void launch_wrapper() {}
        }
        """
        ast = self.parse_code(code)

        kernel = ast.statements[0]
        wrapper = ast.statements[1]
        assert isinstance(kernel, KernelNode)
        assert kernel.qualifiers == ["extern", "__global__"]
        assert kernel.linkage == "C"
        assert isinstance(wrapper, FunctionNode)
        assert wrapper.qualifiers == ["extern"]
        assert wrapper.linkage == "C"

    def test_hip_opaque_and_declared_type_pointer_declarations_parsing(self):
        code = """
        struct Pair {
            float x;
        };

        hipGraph_t* getGraph(hipGraph_t* graph) {
            return graph;
        }

        Pair* choosePair(Pair* pair) {
            return pair;
        }

        void host() {
            hipGraph_t* graphPtr;
            hipGraphExec_t *execPtr = nullptr;
            Pair* pairPtr = choosePair(nullptr);
            const hipStream_t* streams = nullptr;
            graphPtr = getGraph(graphPtr);
        }

        void expressionHost() {
            foo * bar;
        }
        """

        ast = self.parse_code(code)

        assert ast.statements[0].name == "Pair"
        get_graph = ast.statements[1]
        assert get_graph.return_type == "hipGraph_t *"
        assert get_graph.params == [{"type": "hipGraph_t *", "name": "graph"}]

        choose_pair = ast.statements[2]
        assert choose_pair.return_type == "Pair *"
        assert choose_pair.params == [{"type": "Pair *", "name": "pair"}]

        host_body = ast.statements[3].body
        assert [stmt.vtype for stmt in host_body[:4]] == [
            "hipGraph_t *",
            "hipGraphExec_t *",
            "Pair *",
            "const hipStream_t *",
        ]
        assert host_body[0].name == "graphPtr"
        assert host_body[1].value == "nullptr"
        assert host_body[2].value.name == "choosePair"
        assert host_body[3].value == "nullptr"
        assert isinstance(host_body[4], AssignmentNode)

        expression = ast.statements[4].body[0]
        assert isinstance(expression, BinaryOpNode)
        assert expression.left == "foo"
        assert expression.op == "*"
        assert expression.right == "bar"

    def test_template_prefixed_kernel_parsing(self):
        code = """
        template <typename T>
        __global__ void fill(T* data, T value) {
            data[threadIdx.x] = value;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        kernel = ast.statements[0]
        assignment = kernel.body[0]

        assert isinstance(kernel, KernelNode)
        assert kernel.name == "fill"
        assert kernel.params == [
            {"type": "T *", "name": "data"},
            {"type": "T", "name": "value"},
        ]
        assert isinstance(assignment, AssignmentNode)
        assert isinstance(assignment.left, ArrayAccessNode)
        assert assignment.left.array == "data"

    def test_template_prefixed_host_function_parsing(self):
        code = """
        template <class T>
        __host__ T clampValue(T x) {
            return x;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        function = ast.statements[0]

        assert isinstance(function, FunctionNode)
        assert function.return_type == "T"
        assert function.name == "clampValue"
        assert "__host__" in function.qualifiers
        assert function.params == [{"type": "T", "name": "x"}]
        assert isinstance(function.body[0], ReturnNode)
        assert function.body[0].value == "x"

    def test_template_prefixed_leading_requires_clause_parsing(self):
        code = """
        template <class T>
        requires (sizeof(T) > 0)
        __device__ T id(T x) {
            return x;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        function = ast.statements[0]
        assert isinstance(function, FunctionNode)
        assert function.return_type == "T"
        assert function.name == "id"
        assert "__device__" in function.qualifiers
        assert function.params == [{"type": "T", "name": "x"}]
        assert isinstance(function.body[0], ReturnNode)
        assert function.body[0].value == "x"

    def test_cxx20_trailing_requires_clause_after_template_function_parameters(self):
        code = """
        template <class T>
        __device__ T id(T x) requires (sizeof(T) > 0) {
            return x;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        function = ast.statements[0]
        assert isinstance(function, FunctionNode)
        assert function.return_type == "T"
        assert function.name == "id"
        assert "__device__" in function.qualifiers
        assert function.params == [{"type": "T", "name": "x"}]
        assert isinstance(function.body[0], ReturnNode)
        assert function.body[0].value == "x"

    def test_template_prefixed_using_alias_with_dependent_type_parsing(self):
        code = """
        template <std::uint32_t WarpSize>
        using lane_mask_t = typename std::conditional<
            WarpSize == 32,
            std::uint32_t,
            std::uint64_t
        >::type;

        template <std::uint32_t WarpSize>
        __global__ void block_reduce(lane_mask_t<WarpSize> mask) {
        }
        """
        ast = self.parse_code(code)

        alias = ast.statements[0]
        kernel = ast.statements[1]

        assert isinstance(alias, TypeAliasNode)
        assert alias.name == "lane_mask_t"
        assert alias.alias_type == (
            "std::conditional<WarpSize==32, std::uint32_t, std::uint64_t>::type"
        )
        assert isinstance(kernel, KernelNode)
        assert kernel.params == [{"type": "lane_mask_t<WarpSize>", "name": "mask"}]

    def test_template_explicit_specialization_function_name_suffix_parsing(self):
        code = """
        template <>
        auto get_elimit<ck_tile::bf16_t>() {
            return 1;
        }
        """
        ast = self.parse_code(code)

        function = ast.statements[0]

        assert isinstance(function, FunctionNode)
        assert function.return_type == "auto"
        assert function.name == "get_elimit<ck_tile::bf16_t>"
        assert isinstance(function.body[0], ReturnNode)
        assert function.body[0].value == "1"

    def test_public_rocm_if_constexpr_condition_parsing(self):
        code = """
        template <typename T>
        int pick_type() {
            if constexpr(std::is_same_v<T, float>) {
                return 1;
            }
            else if constexpr(T::value) {
                return 2;
            }
            return 0;
        }
        """
        ast = self.parse_code(code)

        function = ast.statements[0]
        branch = function.body[0]

        assert isinstance(branch, IfNode)
        assert branch.condition == "std::is_same_v<T, float>"
        assert isinstance(branch.else_body, IfNode)
        assert branch.else_body.condition == "T::value"

    def test_public_rocm_optical_flow_static_const_declaration_split_parsing(self):
        code = """
        static
        const char *stbi__g_failure_reason;

        extern const char *stbi_failure_reason(void) {
            return stbi__g_failure_reason;
        }
        """
        ast = self.parse_code(code)

        declaration = ast.statements[0]
        function = ast.statements[1]

        assert isinstance(declaration, VariableNode)
        assert declaration.vtype == "const char *"
        assert declaration.name == "stbi__g_failure_reason"
        assert declaration.qualifiers == ["static"]
        assert isinstance(function, FunctionNode)
        assert function.return_type == "const char *"
        assert function.name == "stbi_failure_reason"

    def test_public_rocm_optical_flow_unsigned_cast_parsing(self):
        code = """
        void host(int r) {
            if ((unsigned)r > 255) {
                r = 255;
            }
        }
        """
        ast = self.parse_code(code)

        branch = ast.statements[0].body[0]
        assert isinstance(branch, IfNode)
        assert isinstance(branch.condition, BinaryOpNode)
        assert branch.condition.op == ">"
        assert isinstance(branch.condition.left, CastNode)
        assert branch.condition.left.target_type == "unsigned int"
        assert branch.condition.left.expression == "r"

    def test_public_rocm_optical_flow_goto_and_label_parse(self):
        code = """
        void host(int flag) {
            if (flag) {
                goto errorEnd;
            }
            flag = 0;
        errorEnd:
            return;
        }
        """
        ast = self.parse_code(code)

        body = ast.statements[0].body
        assert isinstance(body[0], IfNode)
        assert [jump.label for jump in body[0].if_body] == ["errorEnd"]
        assert isinstance(body[1], AssignmentNode)
        assert isinstance(body[2], ReturnNode)

    def test_public_rocm_scoped_using_declarations_are_skipped(self):
        code = """
        namespace client
        {
        namespace
        {
        using common::call_stack_t;
        using std::begin, std::end;
        using Alias = common::Thing;
        }
        }
        """
        ast = self.parse_code(code)

        alias = ast.statements[0]

        assert isinstance(alias, TypeAliasNode)
        assert alias.name == "Alias"
        assert alias.alias_type == "common::Thing"

    def test_public_rocm_template_struct_specialization_parsing(self):
        code = """
        template <typename T>
        struct DataTypeTraits;

        template <>
        struct DataTypeTraits<ck_tile::half_t>
        {
            using value_type = ck_tile::half_t;
            static constexpr const char* name = "fp16";
        };
        """
        ast = self.parse_code(code)

        forward_decl = ast.statements[0]
        specialization = ast.statements[1]

        assert isinstance(forward_decl, StructNode)
        assert forward_decl.name == "DataTypeTraits"
        assert isinstance(specialization, StructNode)
        assert specialization.name == "DataTypeTraits<ck_tile::half_t>"
        assert specialization.members[-1].name == "name"
        assert specialization.members[-1].qualifiers == ["static", "constexpr"]

    def test_public_rocm_qualified_operator_call_definition_parsing(self):
        code = """
        struct TensorLayout;
        struct SampleRunner {
            bool operator()(const TensorLayout& layout);
        };

        template <typename InputType>
        bool SampleRunner::operator()(const TensorLayout& layout)
        {
            const auto inputType = getDataTypeEnumFromType<InputType>();
            return true;
        }
        """
        ast = self.parse_code(code)

        function = ast.statements[2]

        assert isinstance(function, FunctionNode)
        assert function.name == "SampleRunner::operator()"
        assert function.params == [{"type": "const TensorLayout &", "name": "layout"}]
        assert function.body[0].vtype == "const auto"
        assert function.body[0].name == "inputType"
        assert function.body[0].value.name == "getDataTypeEnumFromType<InputType>"

    def test_generated_matrix_helper_free_operator_overload_parsing(self):
        code = """
        struct float2x2 { float m[4]; };

        __host__ __device__ inline float2x2 operator*(float lhs, const float2x2& rhs) {
            return rhs;
        }
        """
        ast = self.parse_code(code)

        function = ast.statements[1]
        assert isinstance(function, FunctionNode)
        assert function.name == "operator*"
        assert function.return_type == "float2x2"
        assert function.qualifiers == ["__host__", "__device__", "inline"]
        assert function.params == [
            {"type": "float", "name": "lhs"},
            {"type": "const float2x2 &", "name": "rhs"},
        ]

    def test_public_rocm_try_block_with_const_local_declarations_parsing(self):
        code = """
        int main() {
            try {
                const auto value = make_value();
                return value;
            }
            catch (...) {
                return -1;
            }
        }
        """
        ast = self.parse_code(code)

        body = ast.statements[0].body

        assert isinstance(body[0], VariableNode)
        assert body[0].vtype == "const auto"
        assert body[0].name == "value"
        assert isinstance(body[1], ReturnNode)
        assert isinstance(body[2], ReturnNode)

    def test_explicit_template_instantiation_parsing(self):
        code = """
        template float moe_smoothquant_<
            trait_<ck_tile::fp16_t, ck_tile::int8_t, 1, true>
        >(const S&, A);
        """
        ast = self.parse_code(code)

        function = ast.statements[0]

        assert isinstance(function, FunctionNode)
        assert function.return_type == "float"
        assert function.name == (
            "moe_smoothquant_<trait_<ck_tile::fp16_t, " "ck_tile::int8_t, 1, true>>"
        )
        assert function.qualifiers == ["template"]
        assert function.params == [
            {"type": "const S &", "name": ""},
            {"type": "A", "name": ""},
        ]
        assert function.body is None

    def test_braced_for_body_and_sync_statement_parsing(self):
        code = """
        void helper(int n) {
            for (int j = 0; j < n; j++) {
                sink(j);
            }
            __syncthreads();
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        body = ast.statements[0].body
        assert isinstance(body[0], ForNode)
        assert isinstance(body[0].init, VariableNode)
        assert body[0].init.name == "j"
        assert isinstance(body[0].body[0], FunctionCallNode)
        assert isinstance(body[1], SyncNode)

    def test_masked_syncwarp_parsing(self):
        code = """
        __global__ void kernel(unsigned int mask) {
            __syncwarp(mask);
            __syncwarp();
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        kernel = ast.statements[0]
        masked_sync = kernel.body[0]
        unmasked_sync = kernel.body[1]

        assert isinstance(kernel, KernelNode)
        assert isinstance(masked_sync, SyncNode)
        assert masked_sync.sync_type == "__syncwarp"
        assert masked_sync.args == ["mask"]
        assert isinstance(unmasked_sync, SyncNode)
        assert unmasked_sync.sync_type == "__syncwarp"
        assert unmasked_sync.args == []

    def test_rocm_docs_syncthreads_vote_intrinsics_parse_as_value_calls(self):
        code = """
        __global__ void vote(int* out, int n) {
            int idx = threadIdx.x;
            int count = __syncthreads_count(idx < n);
            int all_set = __syncthreads_and(idx < n);
            int any_set = __syncthreads_or(idx < n);
            out[idx] = count + all_set + any_set;
        }
        """
        ast = self.parse_code(code)

        kernel = ast.statements[0]
        count = kernel.body[1]
        all_set = kernel.body[2]
        any_set = kernel.body[3]

        assert isinstance(kernel, KernelNode)
        assert isinstance(count.value, FunctionCallNode)
        assert count.value.name == "__syncthreads_count"
        assert isinstance(all_set.value, FunctionCallNode)
        assert all_set.value.name == "__syncthreads_and"
        assert isinstance(any_set.value, FunctionCallNode)
        assert any_set.value.name == "__syncthreads_or"

    def test_inline_assembly_parsing(self):
        code = r"""
        __global__ void asmKernel(float* out, float in) {
            asm volatile("v_mov_b32_e32 %0, %1" : "=v"(out[0]) : "v"(in));
            asm __volatile__("s_waitcnt vmcnt(0)" ::: "memory");
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        kernel = ast.statements[0]
        asm_statements = [stmt for stmt in kernel.body if isinstance(stmt, HipAsmNode)]
        assert len(asm_statements) == 2
        assert asm_statements[0].is_volatile is True
        assert asm_statements[0].template == '"v_mov_b32_e32 %0, %1"'
        assert asm_statements[0].outputs[0].constraint == '"=v"'
        assert asm_statements[0].outputs[0].expression.array == "out"
        assert asm_statements[0].inputs[0].constraint == '"v"'
        assert asm_statements[0].inputs[0].expression == "in"
        assert asm_statements[1].outputs == []
        assert asm_statements[1].inputs == []
        assert asm_statements[1].clobbers == ['"memory"']

    def test_c_style_for_structured_assignment_updates_parsing(self):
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

        array_loop = ast.statements[0].body[1]
        assert isinstance(array_loop, ForNode)
        assert isinstance(array_loop.update, AssignmentNode)
        assert array_loop.update.operator == "+="
        assert isinstance(array_loop.update.left, ArrayAccessNode)
        assert array_loop.update.left.array == "values"
        assert array_loop.update.left.index == "i"

        member_loop = ast.statements[0].body[2]
        assert isinstance(member_loop, ForNode)
        assert isinstance(member_loop.update, AssignmentNode)
        assert member_loop.update.operator == "="
        assert isinstance(member_loop.update.left, MemberAccessNode)
        assert member_loop.update.left.object == "object"
        assert member_loop.update.left.member == "field"

    def test_assignment_expression_is_right_associative(self):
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

        body = ast.statements[0].body
        chained = body[3]
        assert isinstance(chained, AssignmentNode)
        assert chained.left == "a"
        assert chained.operator == "="
        assert isinstance(chained.right, AssignmentNode)
        assert chained.right.left == "b"
        assert chained.right.right == "c"

        initializer = body[4].value
        assert isinstance(initializer, AssignmentNode)
        assert initializer.left == "a"
        assert initializer.right == "b"

        call = body[5]
        assert isinstance(call, FunctionCallNode)
        assert isinstance(call.args[0], AssignmentNode)
        assert call.args[0].left == "a"
        assert call.args[0].right == "1"

    def test_local_pointer_declarations_and_unary_pointer_expressions(self):
        code = """
        void helper(float* data, unsigned int* ids) {
            float* p = data;
            const float* cp = data;
            unsigned int* ip = ids;
            float x = 1.0f;
            float* q = &x;
            *p = *q;
            ip[0] = 1u;
            a * b;
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        ast = parser.parse()

        body = ast.statements[0].body
        assert body[0].vtype == "float *"
        assert body[1].vtype == "const float *"
        assert body[2].vtype == "unsigned int *"
        assert isinstance(body[4].value, UnaryOpNode)
        assert body[4].value.op == "&"
        assert isinstance(body[5], AssignmentNode)
        assert isinstance(body[5].left, UnaryOpNode)
        assert body[5].left.op == "*"
        assert isinstance(body[5].right, UnaryOpNode)
        assert body[5].right.op == "*"
        assert isinstance(body[7], BinaryOpNode)

    def test_pointer_member_access_operator_parsing(self):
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

        body = ast.statements[1].body
        pointer_read = body[0].value
        value_read = body[1].value
        pointer_write = body[2].left

        assert isinstance(pointer_read, MemberAccessNode)
        assert pointer_read.object == "p"
        assert pointer_read.member == "value"
        assert pointer_read.is_pointer is True
        assert isinstance(value_read, MemberAccessNode)
        assert value_read.object == "v"
        assert value_read.member == "value"
        assert value_read.is_pointer is False
        assert isinstance(pointer_write, MemberAccessNode)
        assert pointer_write.object == "p"
        assert pointer_write.member == "value"
        assert pointer_write.is_pointer is True

    def test_bitwise_logical_and_shift_expression_parsing(self):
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

        body = ast.statements[0].body
        assert isinstance(body[0].value, BinaryOpNode)
        assert body[0].value.op == "|"
        assert body[0].value.left.op == "&"
        assert body[0].value.right.op == "^"
        assert body[1].value.op == "<<"
        assert body[2].value.op == ">>"
        assert body[3].condition.op == "||"
        assert body[3].condition.left.op == "&&"
        assert body[3].if_body[0].operator == "<<="
        assert body[3].if_body[1].operator == ">>="

    def test_numeric_literal_parsing(self):
        code = """
        unsigned int helper() {
            unsigned int mask = 0xffu;
            unsigned int max_extent = 0xFFFF'FFFF;
            unsigned int bits = 0b1010u;
            unsigned int lanes = 0b1010'0101u;
            unsigned int oct = 0777u;
            unsigned int count = 1'000u;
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

        body = ast.statements[0].body
        assert body[0].value == "0xffu"
        assert body[1].value == "0xFFFF'FFFF"
        assert body[2].value == "0b1010u"
        assert body[3].value == "0b1010'0101u"
        assert body[4].value == "0777u"
        assert body[5].value == "1'000u"
        assert body[6].value == "1e-3f"
        assert body[7].value == ".5f"
        assert body[8].value == "0x1.0p-14f"
        assert body[9].value == "0x1.ffff'ffp-1f"

    def test_boolean_null_and_character_literal_parsing(self):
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

        body = ast.statements[0].body
        assert body[0].value == "true"
        assert body[1].value == "false"
        assert body[2].value == "'x'"
        assert body[3].value == "'\\n'"
        assert body[4].value == "'\\x7f'"
        assert body[5].value == "'\\377'"
        assert body[6].value == "nullptr"
        assert body[7].value == "nullptr"
        assert body[8].value.op == "&&"

    def test_control_flow_and_cast_expression_parsing(self):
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

        body = ast.statements[0].body
        assert isinstance(body[1], WhileNode)
        assert isinstance(body[2], DoWhileNode)
        assert isinstance(body[3], SwitchNode)
        assert len(body[3].cases) == 1
        assert len(body[3].default_case) == 2
        assert isinstance(body[4].value, TernaryOpNode)
        assert isinstance(body[4].value.true_expr, CastNode)

    def test_empty_default_switch_parsing_preserves_default_case(self):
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

        switch = ast.statements[0].body[0]
        assert isinstance(switch, SwitchNode)
        assert len(switch.cases) == 1
        assert switch.default_case == []

    def test_switch_parsing_preserves_default_before_later_case_order(self):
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

        switch = ast.statements[0].body[0]
        assert isinstance(switch, SwitchNode)
        assert [case.value for case in switch.ordered_cases] == [None, "1"]
        assert len(switch.cases) == 1
        assert len(switch.default_case) == 1

    def test_switch_parsing_rejects_duplicate_default_labels(self):
        code = """
        void f(int value) {
            switch (value) {
                default:
                    value += 1;
                case 1:
                    value += 2;
                default:
                    value += 3;
            }
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)

        with pytest.raises(SyntaxError, match="duplicate default"):
            parser.parse()

    def test_public_rocm_conditional_alias_comparison_does_not_leak(self):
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

        body = ast.statements[0].body
        assert isinstance(body[0], TypeAliasNode)
        assert body[0].name == "ComputeType"
        assert body[0].alias_type == (
            "std::conditional_t<sizeof(InDataType)<sizeof(WeiDataType), "
            "InDataType, WeiDataType>"
        )
        assert isinstance(body[1], IfNode)
        assert isinstance(body[1].condition, BinaryOpNode)
        assert body[1].condition.op == ">"

    def test_anonymous_struct_trailing_declarators_are_preserved(self):
        ast = self.parse_code("""
            void host() {
                struct { int value; } left, right;
                left.value = 1;
                right.value = 2;
            }
            """)

        anonymous, left, right = ast.statements[0].body[:3]
        assert isinstance(anonymous, StructNode)
        assert anonymous.name is None
        assert [(member.vtype, member.name) for member in anonymous.members] == [
            ("int", "value")
        ]
        assert isinstance(left, VariableNode)
        assert left.vtype == "struct <anonymous>"
        assert left.name == "left"
        assert isinstance(right, VariableNode)
        assert right.vtype == "struct <anonymous>"
        assert right.name == "right"

    def test_anonymous_union_array_trailing_declarator_is_preserved(self):
        ast = self.parse_code("""
            void host() {
                union { int selected; unsigned bits; } payloads[2];
                payloads[1].selected = 1;
            }
            """)

        anonymous, payloads = ast.statements[0].body[:2]
        assert isinstance(anonymous, StructNode)
        assert anonymous.name is None
        assert getattr(anonymous, "is_union", False) is True
        assert [(member.vtype, member.name) for member in anonymous.members] == [
            ("int", "selected"),
            ("unsigned int", "bits"),
        ]
        assert isinstance(payloads, VariableNode)
        assert payloads.vtype == "union <anonymous>[2]"
        assert payloads.name == "payloads"

    def test_record_inheritance_metadata_preserves_access_virtual_and_final(self):
        ast = self.parse_code("""
            class Left { public: int left; };
            class Right { public: int right; };
            class Derived final : public Left, protected virtual Right {
            public:
                int own;
            };
            """)

        derived = ast.statements[2]
        assert isinstance(derived, StructNode)
        assert getattr(derived, "is_class", False) is True
        assert getattr(derived, "is_final", False) is True
        assert derived.base_classes == [
            {"type": "Left", "access": "public", "is_virtual": False},
            {"type": "Right", "access": "protected", "is_virtual": True},
        ]

    def test_nested_enum_trailing_declarators_and_symbolic_values_are_preserved(self):
        ast = self.parse_code("""
            class Outer {
            public:
                enum Kind : int { Zero = 2, One = Zero + 1, Two } kind, other;
                enum class Scoped : unsigned int { First = 4, Second } scoped;
                enum { Anonymous = 7 } anonymous;
            };
            """)

        outer = ast.statements[0]
        (
            kind,
            kind_field,
            other_field,
            scoped,
            scoped_field,
            anonymous,
            anonymous_field,
        ) = outer.members
        assert isinstance(kind, EnumNode)
        assert kind.name == "Kind"
        assert kind.underlying_type == "int"
        assert kind.is_scoped is False
        assert kind.members[0] == ("Zero", "2")
        assert kind.members[2] == ("Two", None)
        one_value = kind.members[1][1]
        assert isinstance(one_value, BinaryOpNode)
        assert (one_value.left, one_value.op, one_value.right) == ("Zero", "+", "1")
        assert [
            (kind_field.vtype, kind_field.name),
            (other_field.vtype, other_field.name),
        ] == [
            ("enum Kind", "kind"),
            ("enum Kind", "other"),
        ]
        assert isinstance(scoped, EnumNode)
        assert scoped.name == "Scoped"
        assert scoped.underlying_type == "unsigned int"
        assert scoped.is_scoped is True
        assert (scoped_field.vtype, scoped_field.name) == ("enum Scoped", "scoped")
        assert isinstance(anonymous, EnumNode)
        assert anonymous.name is None
        assert (anonymous_field.vtype, anonymous_field.name) == (
            "enum <anonymous>",
            "anonymous",
        )

    def test_record_lifecycle_declarations_preserve_semantic_markers(self):
        ast = self.parse_code("""
            class Base {
            public:
                Base() {}
                ~Base() {}
                explicit operator int() const { return 1; }
            };
            class Derived : public Base {
            public:
                using Base::Base;
            };
            """)

        base, derived = ast.statements
        constructor = next(
            member
            for member in base.members
            if isinstance(member, FunctionNode)
            and getattr(member, "is_record_constructor", False)
        )
        destructor = next(
            member
            for member in base.members
            if isinstance(member, FunctionNode)
            and getattr(member, "is_record_destructor", False)
        )
        conversion = next(
            member
            for member in base.members
            if isinstance(member, FunctionNode)
            and getattr(member, "is_conversion_operator", False)
        )
        inherited = next(
            member
            for member in derived.members
            if isinstance(member, FunctionNode)
            and getattr(member, "is_inherited_constructor", False)
        )

        assert (constructor.name, constructor.record_owner) == ("Base", "Base")
        assert (destructor.name, destructor.record_owner) == ("~Base", "Base")
        assert conversion.name == "operator int"
        assert conversion.conversion_target_type == "int"
        assert "explicit" in conversion.qualifiers
        assert inherited.name == "Base::Base"
        assert inherited.is_using_declaration is True

    def test_record_layout_attributes_pragma_pack_and_arrow_are_preserved(self):
        ast = self.parse_code("""
            struct alignas(16) Aligned {
                int first;
                alignas(32) int second;
            };
            union __attribute__((packed)) PackedUnion { int value; unsigned bits; };
            class __declspec(align(64)) AlignedClass { public: int value; };
            struct PostfixAligned { int value; } __attribute__((aligned(16)));
            union PostfixPacked { int value; unsigned bits; }
                __attribute__((packed));
            class PostfixAlignedClass { public: int value; }
                __declspec(align(32));
            #pragma pack(push, 1)
            struct Packed { unsigned char tag; int value; };
            #pragma pack(push, 2)
            struct NestedPacked { unsigned char tag; int value; };
            #pragma pack(pop)
            struct RestoredPacked { unsigned char tag; int value; };
            #pragma pack(pop)
            struct Natural { unsigned char tag; int value; };
            struct Payload { int value; };
            struct Box {
                Payload payload;
                Payload* operator->() { return &payload; }
            };
            """)

        records = {
            statement.name: statement
            for statement in ast.statements
            if isinstance(statement, StructNode)
        }
        assert records["Aligned"].attributes == ["alignas(16)"]
        assert records["Aligned"].members[1].attributes == ["alignas(32)"]
        assert records["PackedUnion"].attributes == ["__attribute__((packed))"]
        assert records["AlignedClass"].attributes == ["__declspec(align(64))"]
        assert records["PostfixAligned"].attributes == ["__attribute__((aligned(16)))"]
        assert records["PostfixPacked"].attributes == ["__attribute__((packed))"]
        assert records["PostfixAlignedClass"].attributes == ["__declspec(align(32))"]
        assert records["Packed"].attributes == ["pragma_pack(1)"]
        assert records["NestedPacked"].attributes == ["pragma_pack(2)"]
        assert records["RestoredPacked"].attributes == ["pragma_pack(1)"]
        assert records["Natural"].attributes == []
        arrow = next(
            member
            for member in records["Box"].members
            if isinstance(member, FunctionNode)
        )
        assert arrow.name == "operator->"
        assert arrow.return_type == "Payload *"

    def test_constant_local_variable_is_rejected(self):
        code = """
        __global__ void first(float* out) {
            __constant__ float local_table[4];
            out[0] = local_table[0];
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        with pytest.raises(LocalMemorySpaceError, match="'local_table'") as error:
            parser.parse()
        assert error.value.code == "project.translate.local-memory-space-invalid"

    @pytest.mark.parametrize(
        "body",
        [
            "__device__ float scratch;",
            "__managed__ float scratch;",
            "if (out) { __constant__ float scratch = 1.0f; }",
            "__constant__ float low = 0.0f, scratch = 1.0f;",
        ],
    )
    def test_static_storage_memory_space_locals_are_rejected(self, body):
        code = f"""
        __device__ float helper(float* out) {{
            {body}
            return out[0];
        }}
        """
        with pytest.raises(LocalMemorySpaceError, match="non-static local"):
            self.parse_code(code)

    def test_extern_constant_local_declaration_is_allowed(self):
        code = """
        __constant__ float table[4];

        __global__ void first(float* out) {
            extern __constant__ float table[4];
            out[0] = table[0];
        }
        """
        assert isinstance(self.parse_code(code), HipProgramNode)

    def test_global_constant_memory_still_parses(self):
        code = """
        __constant__ float global_table[4];

        __global__ void first(float* out) {
            out[0] = global_table[0];
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        parser.parse()

    def test_shared_local_variable_still_parses(self):
        code = """
        __global__ void first(float* out) {
            __shared__ float tile[4];
            out[0] = tile[0];
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        parser.parse()

    def test_static_constant_local_variable_is_allowed(self):
        code = """
        __global__ void first(float* out) {
            static __constant__ float local_table[4];
            out[0] = local_table[0];
        }
        """
        lexer = HipLexer(code)
        tokens = lexer.tokenize()
        parser = HipParser(tokens)
        parser.parse()


@pytest.mark.parametrize(
    "name", ["uint", "ushort", "ulong", "intptr_t", "uintptr_t", "ptrdiff_t", "Size"]
)
def test_local_values_hide_pointer_type_names(name):
    code = f"""
    void first() {{ {name} *p; }}
    void second(int {name}, int factor) {{ {name} * factor; }}
    """
    first, second = HipParser(HipLexer(code).tokenize()).parse().statements
    assert isinstance(first.body[0], VariableNode)
    assert first.body[0].vtype == f"{name} *"
    assert isinstance(second.body[0], BinaryOpNode)


@pytest.mark.parametrize(
    ("sign", "name"), [("unsigned", "uint"), ("signed", "intptr_t")]
)
def test_implicit_int_can_declare_an_integer_alias(sign, name):
    code = f"typedef {sign} {name}; void f() {{ {name} *p; }}"
    alias, function = HipParser(HipLexer(code).tokenize()).parse().statements
    assert (alias.name, alias.alias_type) == (name, f"{sign} int")
    assert function.body[0].vtype == f"{name} *"
