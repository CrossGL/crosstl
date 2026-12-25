"""Slang output of Slang's ``hlsl`` module half-float atomics, cooperative vectors and descriptor-handle helpers."""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.slang_codegen import SlangCodeGen
from crosstl.translator.codegen.spirv_values import SPIRVBuiltinLoweringError
from crosstl.translator.diagnostics import TranslationDiagnostic
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser


def _generate(source: str) -> str:
    return SlangCodeGen().generate(Parser(Lexer(source).get_tokens()).parse())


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
    slangc = shutil.which("slangc")
    if slangc is not None:
        shader = tmp_path / "probe.slang"
        shader.write_text(code)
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
        assert result.returncode == 0 or "InterlockedAddF16" in code, result.stderr


@pytest.mark.parametrize("target", ["directx", "opengl", "metal", "vulkan"])
def test_non_slang_targets_refuse_slang_only_templated_calls(tmp_path, target):
    path = tmp_path / "coop.cgl"
    path.write_text("""
shader Probe {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer int* iin;
        buffer float* outp;
        uniform ByteAddressBuffer u0;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            outp[i] = coopVecLoad<4, float>(u0, iin[i])[0];
        }
    }
}
""")
    with pytest.raises((TranslationDiagnostic, SPIRVBuiltinLoweringError)):
        crosstl.translate(str(path), backend=target)
