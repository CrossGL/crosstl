"""A pixel shader's coverage input declared the GLSL or SPIR-V way, in the generated HLSL.

GLSL declares ``int gl_SampleMaskIn[]`` (GLSL 4.60 section 7.1.5), and the SPIR-V importer writes the ``SampleMask``
built-in as ``int gl_SampleMaskIn[1] @input @gl_SampleMaskIn``. The stage-interface pass passed it to the entry as an
``int[1]`` parameter named by the output built-in ``gl_SampleMask``, which the HLSL generator refuses on an input,
and DXIL requires a ``uint`` ``SV_Coverage`` anyway. The entry now receives the ``uint`` mask under a fresh name, and a
local of the declared type is initialised from it.
"""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.refusals import DirectXRefusal

SPIRV_IMPORT = """
shader main {
    fragment {
        float4 color @output @location(0);
        float2 uv @input @location(0);
        int gl_SampleMaskIn[1] @input @gl_SampleMaskIn @flat;
        void main() {
            color = float4(uv[0], uv[1], float((gl_SampleMaskIn[0] & 1)), 1.0);
            return;
        }
    }
}
"""

PARAMETER = """
shader Coverage {
    fragment {
        vec4 main(vec2 uv @ location(0), MASK) @ gl_FragColor {
            return vec4(uv, float(mask[0] & 1), 1.0);
        }
    }
}
"""


def _translate(tmp_path, source, name="coverage.cgl"):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="directx", format_output=False)


def test_spirv_style_stage_variable_reads_a_uint_coverage_parameter(tmp_path):
    code = _translate(tmp_path, SPIRV_IMPORT)
    assert "uint cgl_SampleMaskIn_coverage : SV_Coverage" in code
    assert "int cgl_SampleMaskIn[1] = {int(cgl_SampleMaskIn_coverage)};" in code
    assert "cgl_SampleMaskIn[0] & 1" in code


@pytest.mark.parametrize(
    ("declaration", "local"),
    [
        ("int mask[1] @ gl_SampleMaskIn", "int mask[1] = {int(mask_coverage)};"),
        ("uint mask[1] @ SV_Coverage", "uint mask[1] = {mask_coverage};"),
    ],
)
def test_one_word_array_parameters_read_a_uint_coverage_parameter(
    tmp_path, declaration, local
):
    code = _translate(tmp_path, PARAMETER.replace("MASK", declaration))
    assert "uint mask_coverage : SV_Coverage" in code
    assert local in code


def test_int_parameter_reads_a_uint_coverage_parameter(tmp_path):
    source = PARAMETER.replace("MASK", "int mask @ gl_SampleMaskIn").replace(
        "mask[0]", "mask"
    )
    code = _translate(tmp_path, source)
    assert "uint mask_coverage : SV_Coverage" in code
    assert "int mask = int(mask_coverage);" in code


def test_uint_parameter_keeps_its_semantic(tmp_path):
    source = PARAMETER.replace("MASK", "uint mask @ SV_Coverage").replace(
        "mask[0]", "mask"
    )
    code = _translate(tmp_path, source)
    assert "uint mask : SV_Coverage" in code
    assert "mask_coverage" not in code


def test_a_mask_of_more_than_one_word_stays_refused(tmp_path):
    source = PARAMETER.replace("MASK", "int mask[2] @ gl_SampleMaskIn")
    with pytest.raises(DirectXRefusal, match="SV_Coverage parameter 'mask'"):
        _translate(tmp_path, source)


def test_an_int_coverage_output_parameter_stays_refused(tmp_path):
    source = """
    shader CoverageOut {
        fragment {
            void main(vec2 uv @ location(0), out int mask @ SV_Coverage, out vec4 color @ gl_FragColor) {
                mask = 1;
                color = vec4(uv, 0.0, 1.0);
            }
        }
    }
    """
    with pytest.raises(DirectXRefusal, match="SV_Coverage parameter 'mask'"):
        _translate(tmp_path, source)


@pytest.mark.skipif(shutil.which("dxc") is None, reason="dxc is not available")
@pytest.mark.parametrize("spirv", [False, True], ids=["dxil", "spirv"])
def test_dxc_compiles_the_coverage_inputs(tmp_path, spirv):
    sources = {
        "stage": SPIRV_IMPORT,
        "array": PARAMETER.replace("MASK", "int mask[1] @ gl_SampleMaskIn"),
    }
    for name, source in sources.items():
        shader = tmp_path / f"{name}.hlsl"
        shader.write_text(_translate(tmp_path, source, f"{name}.cgl"), "utf-8")
        command = [shutil.which("dxc"), "-T", "ps_6_0", "-E", "PSMain", str(shader)]
        command += ["-spirv"] if spirv else []
        command += ["-Fo", str(tmp_path / f"{name}.bin")]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        assert result.returncode == 0, name + result.stdout + result.stderr
