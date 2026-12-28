"""Slang translation of Slang's ``hlsl`` module half-float atomics, cooperative vectors and descriptor-handle helpers."""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.backend.import_refusals import SlangImportRefused
from crosstl.translator.codegen.slang_codegen import SlangCodeGen
from crosstl.translator.codegen.slang_refusals import SlangLoweringRefused
from crosstl.translator.codegen.spirv_values import SPIRVBuiltinLoweringError
from crosstl.translator.diagnostics import TranslationDiagnostic
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser


def _generate(source: str) -> str:
    return SlangCodeGen().generate(Parser(Lexer(source).get_tokens()).parse())


def _check_slangc(tmp_path, code: str) -> None:
    slangc = shutil.which("slangc")
    if slangc is None:
        return
    shader = tmp_path / "probe.slang"
    shader.write_text(code, encoding="utf-8")
    result = subprocess.run(
        [
            slangc,
            str(shader),
            "-target",
            "spirv",
            "-entry",
            "main",
            "-stage",
            "compute",
            "-o",
            str(tmp_path / "out.spv"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


COOP_VEC_MATMUL = """
shader Probe {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* fin;
        buffer int* iin;
        buffer float* outp;
        uniform RWByteAddressBuffer u0;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            CoopVec<float, 4> a0 = CoopVec<float, 4>(fin[i], fin[i + 1u], fin[i + 2u], fin[i + 3u]);
            float r = coopVecMatMul<float, 4, 4, float>(
                a0,
                CoopVecComponentType.Float32,
                u0,
                iin[i],
                CoopVecComponentType.Float32,
                CoopVecMatrixLayout.RowMajor,
                false,
                1u
            )[0];
            outp[i] = r;
        }
    }
}
"""

COOP_VEC_COHERENT = """
shader Probe {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer int* iin;
        buffer float* outp;
        uniform float* u0;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            outp[i] = coopVecLoadCoherent<4, float>(u0, iin[i], MemoryScope.Device)[0];
        }
    }
}
"""

DESCRIPTOR_HANDLES = """
shader Probe {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer uint* uin;
        buffer float* outp;
        uniform DescriptorHandle<StructuredBuffer<float>> u0;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            DescriptorHandle<StructuredBuffer<float>> h = nonuniform(u0);
            float a = defaultGetDescriptorFromHandle(h, BindlessDescriptorOptions.None)[0];
            float b = getDescriptorFromExplicitHeapIndex<StructuredBuffer<float>>(uvec2(uin[i], 0u))[0];
            bool native = usesNativeSpirvDescriptorHandle<StructuredBuffer<float>>();
            outp[i] = native ? a : b;
        }
    }
}
"""

HALF_ATOMICS = """
shader Probe {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* fin;
        buffer uint* outp;
        uniform float16* a0;
        uniform f16vec2* b0;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            float16 old1;
            f16vec2 old2;
            InterlockedAddF16Emulated(a0, float16(fin[i]), old1);
            InterlockedAddF16x2(b0, f16vec2(float16(fin[i]), float16(fin[i + 1u])), old2);
            outp[i] = 0u;
        }
    }
}
"""


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            COOP_VEC_MATMUL,
            (
                "CoopVec<float, 4>",
                "coopVecMatMul<float, 4, 4, float>",
                "CoopVecMatrixLayout.RowMajor",
            ),
        ),
        (COOP_VEC_COHERENT, ("coopVecLoadCoherent<4, float>", "MemoryScope.Device")),
        (
            DESCRIPTOR_HANDLES,
            (
                "nonuniform(u0)",
                "defaultGetDescriptorFromHandle(",
                "getDescriptorFromExplicitHeapIndex<StructuredBuffer<float>>(",
                "usesNativeSpirvDescriptorHandle<StructuredBuffer<float>>()",
            ),
        ),
        (HALF_ATOMICS, ("InterlockedAddF16Emulated(", "InterlockedAddF16x2(")),
    ],
)
def test_slang_hlsl_functions_translate_to_slang(tmp_path, source, expected):
    code = _generate(source)
    for snippet in expected:
        assert snippet in code
    _check_slangc(tmp_path, code)


@pytest.mark.parametrize(
    "helper",
    [
        "defaultGetDescriptorFromHandle",
        "getDescriptorFromDynamicResourceHeap",
    ],
)
@pytest.mark.parametrize("wrap_nonuniform", [False, True])
def test_slang_descriptor_handle_lookup_round_trips_through_crossgl(
    tmp_path, helper, wrap_nonuniform
):
    operand = "nonuniform(u0)" if wrap_nonuniform else "u0"
    slang_in = tmp_path / "in.slang"
    slang_in.write_text(
        f"""
[[vk::binding(0, 0)]] RWStructuredBuffer<float> outp;
uniform DescriptorHandle<StructuredBuffer<float>> u0;
[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {{
    uint i = id.x;
    float r = {helper}({operand}, BindlessDescriptorOptions.None)[0];
    outp[i] = r;
}}
""",
        encoding="utf-8",
    )
    crossgl_code = crosstl.translate(
        str(slang_in), backend="cgl", source_backend="slang", format_output=False
    )
    assert "DescriptorHandle<StructuredBuffer<float>>(" in crossgl_code
    assert f"{helper}(" in crossgl_code

    cgl_path = tmp_path / "mid.cgl"
    cgl_path.write_text(crossgl_code, encoding="utf-8")
    slang_out = crosstl.translate(
        str(cgl_path), backend="slang", source_backend="cgl", format_output=False
    )
    expected_arg = (
        "nonuniform(DescriptorHandle<StructuredBuffer<float>>(u0))"
        if wrap_nonuniform
        else "DescriptorHandle<StructuredBuffer<float>>(u0)"
    )
    assert f"{helper}({expected_arg}, BindlessDescriptorOptions.None)[0]" in slang_out
    _check_slangc(tmp_path, slang_out)


@pytest.mark.parametrize(
    "helper",
    [
        "defaultGetDescriptorFromHandle",
        "getDescriptorFromDynamicResourceHeap",
    ],
)
def test_typed_descriptor_handle_lookups_refuse_raw_two_word_handles(tmp_path, helper):
    slang_in = tmp_path / "raw.slang"
    slang_in.write_text(
        f"""
[[vk::binding(0, 0)]] RWStructuredBuffer<float> outp;
uniform uint2 u0;
[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {{
    outp[id.x] = {helper}(u0, BindlessDescriptorOptions.None)[0];
}}
""",
        encoding="utf-8",
    )
    with pytest.raises(SlangImportRefused, match="DescriptorHandle"):
        crosstl.translate(
            str(slang_in), backend="cgl", source_backend="slang", format_output=False
        )

    cgl_path = tmp_path / "raw.cgl"
    cgl_path.write_text(
        f"""
shader Probe {{
    compute {{
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* outp;
        uniform uvec2 u0;
        void main() {{
            outp[gl_GlobalInvocationID.x] = {helper}(u0, BindlessDescriptorOptions.None)[0];
        }}
    }}
}}
""",
        encoding="utf-8",
    )
    with pytest.raises(SlangLoweringRefused, match="DescriptorHandle"):
        crosstl.translate(
            str(cgl_path), backend="slang", source_backend="cgl", format_output=False
        )


def test_descriptor_handle_lookup_option_arity(tmp_path):
    one_arg_cgl = tmp_path / "default_one_arg.cgl"
    one_arg_cgl.write_text(
        """
shader Probe {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* outp;
        uniform DescriptorHandle<StructuredBuffer<float>> u0;
        void main() {
            outp[gl_GlobalInvocationID.x] = defaultGetDescriptorFromHandle(u0)[0];
        }
    }
}
""",
        encoding="utf-8",
    )
    slang_out = crosstl.translate(
        str(one_arg_cgl), backend="slang", source_backend="cgl", format_output=False
    )
    assert "defaultGetDescriptorFromHandle(u0)[0]" in slang_out
    _check_slangc(tmp_path, slang_out)

    one_arg_slang = tmp_path / "default_one_arg.slang"
    one_arg_slang.write_text(
        """
[[vk::binding(0, 0)]] RWStructuredBuffer<float> outp;
uniform DescriptorHandle<StructuredBuffer<float>> u0;
[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    outp[id.x] = defaultGetDescriptorFromHandle(u0)[0];
}
""",
        encoding="utf-8",
    )
    round_cgl = crosstl.translate(
        str(one_arg_slang), backend="cgl", source_backend="slang", format_output=False
    )
    assert (
        "defaultGetDescriptorFromHandle(DescriptorHandle<StructuredBuffer<float>>(u0))[0]"
        in round_cgl
    )

    missing_opt_cgl = tmp_path / "dynamic_one_arg.cgl"
    missing_opt_cgl.write_text(
        """
shader Probe {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* outp;
        uniform DescriptorHandle<StructuredBuffer<float>> u0;
        void main() {
            outp[gl_GlobalInvocationID.x] = getDescriptorFromDynamicResourceHeap(u0)[0];
        }
    }
}
""",
        encoding="utf-8",
    )
    with pytest.raises(SlangLoweringRefused, match="requires 2 arguments"):
        crosstl.translate(
            str(missing_opt_cgl),
            backend="slang",
            source_backend="cgl",
            format_output=False,
        )

    missing_opt_slang = tmp_path / "dynamic_one_arg.slang"
    missing_opt_slang.write_text(
        """
[[vk::binding(0, 0)]] RWStructuredBuffer<float> outp;
uniform DescriptorHandle<StructuredBuffer<float>> u0;
[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    outp[id.x] = getDescriptorFromDynamicResourceHeap(u0)[0];
}
""",
        encoding="utf-8",
    )
    with pytest.raises(SlangImportRefused, match="requires 2 arguments"):
        crosstl.translate(
            str(missing_opt_slang),
            backend="cgl",
            source_backend="slang",
            format_output=False,
        )


@pytest.mark.parametrize("target", ["directx", "opengl", "metal", "vulkan"])
def test_non_slang_targets_refuse_slang_only_templated_calls(tmp_path, target):
    path = tmp_path / "desc.cgl"
    path.write_text(
        """
shader Probe {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* outp;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            outp[i] = getDescriptorFromExplicitHeapIndex<StructuredBuffer<float>>(uvec2(i, 0u))[0];
        }
    }
}
""",
        encoding="utf-8",
    )
    with pytest.raises((TranslationDiagnostic, SPIRVBuiltinLoweringError)):
        crosstl.translate(str(path), backend=target)
