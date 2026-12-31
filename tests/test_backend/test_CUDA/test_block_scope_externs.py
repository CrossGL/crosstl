"""Block-scope ``extern`` declarations of ``__constant__``, ``__device__`` and ``__managed__`` variables."""

import pytest

import crosstl
from crosstl.backend.CUDA.CudaCrossGLCodeGen import CudaToCrossGLConverter
from crosstl.backend.CUDA.CudaLexer import CudaLexer
from crosstl.backend.CUDA.CudaParser import CudaParser
from crosstl.backend.HIP.HipCrossGLCodeGen import HipToCrossGLConverter
from crosstl.backend.HIP.HipLexer import HipLexer
from crosstl.backend.HIP.HipParser import HipParser
from crosstl.backend.import_refusals import ImportRefused


def parse_cuda(source):
    return CudaParser(CudaLexer(source).tokenize()).parse()


def parse_hip(source):
    return HipParser(HipLexer(source).tokenize()).parse()


def cuda_to_crossgl(source):
    return CudaToCrossGLConverter().generate(parse_cuda(source))


def hip_to_crossgl(source):
    return HipToCrossGLConverter().generate(parse_hip(source))


both_importers = pytest.mark.parametrize(
    "convert", [cuda_to_crossgl, hip_to_crossgl], ids=["cuda", "hip"]
)


@both_importers
@pytest.mark.parametrize("space", ["__constant__", "__device__", "__managed__"])
@pytest.mark.parametrize("defined_first", [True, False])
def test_extern_declaration_reads_the_module_variable(convert, space, defined_first):
    definition = f"{space} float table[4];\n"
    kernel = f"""
    __global__ void first(float* out) {{
        extern {space} float table[4];
        out[threadIdx.x] = table[threadIdx.x % 4];
    }}
    """
    with_extern = definition + kernel if defined_first else kernel + definition
    without_extern = with_extern.replace(f"extern {space} float table[4];", "")

    assert convert(with_extern) == convert(without_extern)


@both_importers
def test_extern_declarations_in_nested_statements_and_functions(convert):
    source = """
    __constant__ float a[4], b[4];

    __device__ float helper(int i) {
        extern __constant__ float a[], b[];
        return a[i] + b[i];
    }

    __global__ void first(float* out) {
        for (int i = 0; i < 4; ++i) {
            extern __constant__ float a[4];
            { float b = 1.0f; out[i] = a[i] + b; }
            { extern __constant__ float b[4]; out[i] += b[i]; }
        }
        if (threadIdx.x == 0) {
            float b = 2.0f;
            out[4] = b;
        } else {
            extern __constant__ float b[4];
            out[4] = b[0] + helper(1);
        }
    }
    """
    result = convert(source)

    assert result.count("var<uniform> a: array<f32, 4>;") == 1
    assert result.count("var<uniform> b: array<f32, 4>;") == 1
    assert result.count("var<uniform>") == 2


@both_importers
def test_extern_declaration_without_a_module_variable_is_refused(convert):
    source = """
    float host_only[4];

    __global__ void first(float* out) {
        extern __constant__ float table[4];
        extern __device__ float host_only[4];
        out[0] = table[0] + host_only[0];
    }
    """
    with pytest.raises(ImportRefused) as error:
        convert(source)

    assert "'table' in a function body names no namespace-scope" in str(error.value)
    assert "'host_only' in a function body names no namespace-scope" in str(error.value)


@both_importers
@pytest.mark.parametrize(
    "parameter, enclosing",
    [
        ("int unused", "float table = 1.0f; {"),
        ("int unused", "for (int table = 0; table < 4; ++table) {"),
        ("float* table", "{"),
    ],
    ids=["local", "loop-variable", "parameter"],
)
def test_extern_declaration_under_a_local_of_the_same_name_is_refused(
    convert, parameter, enclosing
):
    # Without the declaration, the uses that name the module's table would read the local.
    source = f"""
    __constant__ float table[4];

    __global__ void first(float* out, {parameter}) {{
        {enclosing}
            extern __constant__ float table[4];
            out[0] = table[0];
        }}
    }}
    """
    with pytest.raises(ImportRefused, match="'table' .* hides"):
        convert(source)


@both_importers
@pytest.mark.parametrize(
    "body",
    [
        "switch (tag) { case 0: int table = 7, other = 0; { EXTERN } break; }",
        "switch (tag) { case 0: int table; table = 7; case 1: { EXTERN } break; }",
        "switch (tag) { case 0: int table; table = 7; default: { EXTERN } }",
        "if (int table = out[1]) { EXTERN }",
        "if (int table = out[1]) { out[1] = 0; } else { EXTERN }",
        "if (int table = out[1]) { out[1] = 0; } else if (tag) { EXTERN }",
    ],
    ids=[
        "declaration-group-in-a-case",
        "earlier-case",
        "case-before-default",
        "if-condition",
        "if-condition-else",
        "if-condition-else-if",
    ],
)
def test_extern_declaration_in_the_scope_of_a_local_is_refused(convert, body):
    body = body.replace("EXTERN", "extern __device__ int table; out[0] = table;")
    source = f"""
    __device__ int table;

    __global__ void first(int* out, int tag) {{
        {body}
    }}
    """
    with pytest.raises(ImportRefused, match="'table' .* hides"):
        convert(source)


@both_importers
def test_extern_declaration_after_the_scope_of_a_local_reads_the_module_variable(
    convert,
):
    source = """
    __device__ int table;

    __global__ void first(int* out, int tag) {
        switch (tag) {
            case 0: { int table = 7; out[1] = table; } break;
            case 1: extern __device__ int table; out[0] = table; break;
        }
        if (int table = out[1]) { out[1] = table; }
        if (int table = 1; table) { out[1] = table; }
        { extern __device__ int table; out[2] = table; }
        if (int table = 1; table) { out[1] = 0; } extern __device__ int table;
        out[3] = table;
    }
    """
    assert convert(source) == convert(
        source.replace("extern __device__ int table;", "")
    )


@pytest.mark.parametrize(
    "parse, converter",
    [(parse_cuda, CudaToCrossGLConverter), (parse_hip, HipToCrossGLConverter)],
    ids=["cuda", "hip"],
)
@pytest.mark.parametrize(
    "parameter, reason", [("int table", "hides"), ("int unused", "names no")]
)
def test_refused_declaration_is_refused_again(parse, converter, parameter, reason):
    definition = "__device__ int table;" if reason == "hides" else ""
    program = parse(f"""
    {definition}
    __global__ void first(int* out, {parameter}) {{
        {{ extern __device__ int table; out[0] = table; }}
    }}
    """)
    for _ in range(2):
        with pytest.raises(ImportRefused, match=f"'table' .* {reason}"):
            converter().generate(program)


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_metal_output_reads_the_constant_buffer(tmp_path, suffix):
    source = tmp_path / f"first{suffix}"
    source.write_text("""
        __constant__ float table[4];

        __global__ void first(float* out) {
            extern __constant__ float table[4];
            out[threadIdx.x] = table[threadIdx.x % 4];
        }
        """)
    metal = crosstl.translate(str(source), backend="metal", format_output=False)

    assert "float table[4];" not in metal.split("kernel void", 1)[1]
    assert "table_block.table[" in metal
