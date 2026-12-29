"""Only exactly representable input fragments can widen to software float32 MMA."""

import pytest

from crosstl.translator import parse
from crosstl.translator.ast import CooperativeMatrixType
from crosstl.translator.codegen.cooperative_matrix_inputs import widen_fragment_inputs
from crosstl.translator.codegen.directx_codegen import HLSLCodeGen
from crosstl.translator.codegen.GLSL_codegen import GLSLCodeGen
from tests.kernel_value_helpers import run_code
from tests.test_translator.test_directx_cooperative_matrix import MATRIX


def _source(kind, mixed=False):
    vector = {"float16": "f16vec2", "bfloat16": "bfloat16vec2"}[kind]
    narrow = MATRIX.replace("Matrix<float,", "Matrix<" + kind + ",")
    left = MATRIX if mixed else narrow
    left_write = (
        """
      cooperative_matrix_element(left, 0) = 0.125;
      cooperative_matrix_element(left, 1) = -0.25;
    """
        if mixed
        else f"write({vector}(0.125, -0.25), left);"
    )
    return f"""shader Mat {{
        RWStructuredBuffer<float> outputWords @register(u0);
        void write({vector} pair, inout {narrow} tile) {{
            cooperative_matrix_element(tile, 0) = pair.x;
            cooperative_matrix_element(tile, 1) = pair.y;
        }}
        compute {{
            @numthreads(32, 1, 1)
            void main(uint lane @gl_LocalInvocationIndex) {{
                {left} left;
                {narrow} right;
                {MATRIX} accumulator;
                {MATRIX} result;
                {left_write}
                write({vector}(2.0068359375, -3.0068359375), right);
                cooperative_matrix_element(accumulator, 0) = 0.25;
                cooperative_matrix_element(accumulator, 1) = 0.125;
                cooperative_matrix_multiply_accumulate(result, left, right, accumulator);
                outputWords[lane * 2u] = cooperative_matrix_element(result, 0);
                outputWords[lane * 2u + 1u] = cooperative_matrix_element(result, 1);
            }}
        }}
    }}"""


@pytest.mark.parametrize("target", ["glsl", "hlsl"])
@pytest.mark.parametrize("kind", ["float16", "bfloat16"])
@pytest.mark.parametrize("mixed", [False, True])
def test_input_fragments_accumulate_in_float(tmp_path, target, kind, mixed):
    ast = parse(_source(kind, mixed))
    settings = dict(
        cooperative_matrix_software_lowering=True, software_subgroup_width=32
    )
    if target == "glsl":
        generator = GLSLCodeGen(**settings)
    else:
        generator = HLSLCodeGen(**settings, relative_wave_shuffle_out_of_range="self")
    code = generator.generate_stage(ast, "compute")
    assert any(
        isinstance(t, CooperativeMatrixType) and t.element_type.name == kind
        for t in ast.walk()
    )
    (after,) = run_code(tmp_path, target, code, [("f", [12.0] * 68)], 1)
    # Each left row sums to four alternating pairs of 1/8 and -1/4.
    # The right columns round to 2 and -3 in bfloat16, and to
    # 2.0078125 and -3.0078125 in binary16. Each gets its own accumulator.
    pair = [-0.75, 1.625] if kind == "bfloat16" else [-0.75390625, 1.62890625]
    assert after == pair * 32 + [12.0] * 4


@pytest.mark.parametrize(
    "before,after",
    [
        ("pair.x;", "1.25;"),
        ("pair.y;", "cooperative_matrix_element(tile, 0);"),
        ("result, left, right, accumulator", "right, left, right, accumulator"),
        ("result, left, right, accumulator", "result, left, right, right"),
        ("metal_thread_elements_reference_view", "unknown_provenance"),
        ("tile_4x4_row_pair", "unregistered_mapping"),
    ],
)
def test_unproven_fragments_keep_their_original_contract(before, after):
    source = _source("float16")
    assert before in source
    ast = parse(source.replace(before, after))
    lowered, exchange = widen_fragment_inputs(ast)
    assert lowered is ast and exchange is None
