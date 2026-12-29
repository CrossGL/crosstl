"""Software subgroup shuffles and matrix multiplication can reuse scratch."""

import pytest

from crosstl.translator import parse
from crosstl.translator.codegen.directx_codegen import HLSLCodeGen
from crosstl.translator.codegen.GLSL_codegen import GLSLCodeGen
from crosstl.translator.refusals import DirectXRefusal, OpenGLRefusal
from tests.kernel_value_helpers import run_code
from tests.test_translator.test_directx_cooperative_matrix import MATRIX


def _source(kind, count, extra=""):
    narrow = MATRIX.replace("Matrix<float,", "Matrix<" + kind + ",")
    vector = {"float16": "f16vec2", "bfloat16": "bfloat16vec2"}[kind]
    return f"""shader Exchange {{
        threadgroup {kind} samples[{count}];
        RWStructuredBuffer<float> outputWords @register(u0);
        void write({vector} pair, inout {narrow} tile) {{
            cooperative_matrix_element(tile, 0) = pair.x;
            cooperative_matrix_element(tile, 1) = pair.y;
        }}
        compute {{
            @numthreads(64, 1, 1)
            void main(uint lane @gl_LocalInvocationIndex) {{
                {MATRIX} left;
                {narrow} right;
                {MATRIX} accumulator;
                {MATRIX} result;
                cooperative_matrix_element(left, 0) = (lane < 32u ? 0.125 : 0.5);
                cooperative_matrix_element(left, 1) = -0.25;
                write({vector}(2.0068359375, -3.0068359375), right);
                samples[lane] = {kind}(lane);
                workgroupBarrier();
                {kind} reflected = samples[63u - lane];
                float previous = WaveShuffleXor(float(lane), 1u);
                cooperative_matrix_element(accumulator, 0) = previous;
                cooperative_matrix_element(accumulator, 1) = 0.125;
                {extra}
                cooperative_matrix_multiply_accumulate(result, left, right, accumulator);
                float first = cooperative_matrix_element(result, 0);
                outputWords[lane * 2u] = WaveShuffleXor(first, 1u);
                outputWords[lane * 2u + 1u] =
                    cooperative_matrix_element(result, 1) + float(reflected);
            }}
        }}
    }}"""


def _generator(target, profile=None):
    settings = dict(
        cooperative_matrix_software_lowering=True,
        software_subgroup_width=32,
        cooperative_matrix_mma_profile=profile,
    )
    if target == "glsl":
        return GLSLCodeGen(**settings)
    return HLSLCodeGen(**settings, relative_wave_shuffle_out_of_range="self")


@pytest.mark.parametrize("target", ["glsl", "hlsl"])
@pytest.mark.parametrize("kind", ["float16", "bfloat16"])
def test_exchange_preserves_shuffle_and_matrix_results(tmp_path, target, kind):
    code = _generator(target).generate_stage(parse(_source(kind, 16000)), "compute")
    # The tile and three exchange words per invocation fill 32 KiB exactly.
    assert code.count("[128];") == 1
    (after,) = run_code(tmp_path, target, code, [("f", [12.0] * 132)], 1)
    # The two shuffles cancel. The first subgroup sums to -1/2 per row
    # and the second sums to 1. Both retain the original shared tile.
    x, y = (2.0, -3.0) if kind == "bfloat16" else (2.0078125, -3.0078125)
    expected = []
    for lane in range(64):
        row = -0.5 if lane < 32 else 1.0
        expected.extend([lane + row * x, 0.125 + row * y + 63 - lane])
    assert after == expected + [12.0] * 4


@pytest.mark.parametrize("target", ["glsl", "hlsl"])
def test_exchange_is_selected_by_budget_and_preserves_barriers(target):
    generator = _generator(target)
    barrier = "barrier();" if target == "glsl" else "GroupMemoryBarrierWithGroupSync();"

    def emit(count):
        return generator.generate_stage(parse(_source("float16", count)), "compute")

    # One word beyond the ordinary limit, then exactly at the limit.
    compact, ordinary = emit(15746), emit(15744)
    assert "[128];" in compact and "[128];" not in ordinary
    assert compact.count(barrier) == ordinary.count(barrier) > 0
    # Half-word padding differs between native and packed tiles.
    assert "[128];" not in emit(15747)


@pytest.mark.parametrize(
    "target,refusal", [("glsl", OpenGLRefusal), ("hlsl", DirectXRefusal)]
)
@pytest.mark.parametrize("kind", ["float16", "bfloat16"])
def test_exchange_overflow_is_reported_before_driver_compilation(target, refusal, kind):
    # One word beyond 32 KiB even with three exchange words per lane.
    ast = parse(_source(kind, 16002))
    with pytest.raises(
        refusal, match="32004 bytes.*768 more.*32772 bytes.*32768 bytes"
    ):
        _generator(target).generate_stage(ast, "compute")


@pytest.mark.parametrize("target", ["glsl", "hlsl"])
def test_hardware_subgroups_need_no_software_exchange(target):
    ast = parse("""shader Hardware {
        threadgroup float16 samples[16002];
        RWStructuredBuffer<float> outputWords @register(u0);
        compute {
            @numthreads(64, 1, 1)
            void main(uint lane @gl_LocalInvocationIndex) {
                samples[lane] = float16(lane);
                workgroupBarrier();
                float16 reflected = samples[63u - lane];
                outputWords[lane] = WaveActiveSum(float(reflected));
            }
        }
    }""")
    generator = GLSLCodeGen() if target == "glsl" else HLSLCodeGen()
    code = generator.generate_stage(ast, "compute")
    assert ("subgroupAdd(" if target == "glsl" else "WaveActiveSum(") in code


@pytest.mark.parametrize("target", ["glsl", "hlsl"])
@pytest.mark.parametrize(
    "profile, extra",
    [
        ("fma-rne-flush", ""),
        (None, "result = cooperative_matrix_multiply(left, left);"),
        (
            None,
            "cooperative_matrix_multiply_accumulate(result, left, left, accumulator);",
        ),
    ],
)
def test_exchange_never_packs_profiled_or_wider_products(target, profile, extra):
    ast = parse(_source("float16", 16000, extra))
    code = _generator(target, profile).generate_stage(ast, "compute")
    assert "[128];" not in code
