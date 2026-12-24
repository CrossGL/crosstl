"""HLSL's [WaveSize(N)] on compute entry points in Slang and SPIR-V output."""

import re
import shutil
import subprocess

import pytest

import crosstl
import crosstl.translator
from crosstl.translator.codegen.slang_codegen import SlangCodeGen
from crosstl.translator.codegen.SPIRV_codegen import VulkanSPIRVCodeGen
from crosstl.translator.refusals import SlangRefusal, VulkanRefusal

HLSL = """
RWStructuredBuffer<uint> outp : register(u0);
[WaveSize(32)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { outp[id.x] = WaveActiveSum(id.x); }
"""
SLANG = HLSL.replace("[numthreads", '[shader("compute")]\n[numthreads')


def _compute(attributes):
    return f"""
    shader WaveSizeOutput {{
        compute {{
            layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
            buffer uint* values;
            void main(){attributes} {{
                values[gl_LocalInvocationID.x] = WaveActiveSum(1u);
            }}
        }}
    }}
    """


HELPER = """
shader WaveSizeHelper {
    uint twice(uint value) @ WaveSize(32) { return value * 2u; }
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer uint* values;
        void main() { values[0] = twice(1u); }
    }
}
"""

FRAGMENT = """
shader WaveSizeFragment {
    fragment {
        vec4 main() @ WaveSize(32) @ gl_FragColor { return vec4(1.0); }
    }
}
"""


def _generate(generator, source):
    return generator().generate(crosstl.translator.parse(source))


@pytest.mark.parametrize("name, source", [("ws.hlsl", HLSL), ("ws.slang", SLANG)])
def test_slang_output_writes_the_wave_size(tmp_path, name, source):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")

    generated = crosstl.translate(str(path), backend="slang")

    assert generated.count("[WaveSize(32)]") == 1
    # clang-format, when installed, joins the attributes and the signature on one line.
    assert re.search(
        r'\[WaveSize\(32\)\]\s*\[shader\("compute"\)\]\s*void main\(', generated
    )
    slangc = shutil.which("slangc")
    if slangc:
        output = tmp_path / "output.slang"
        output.write_text(generated, encoding="utf-8")
        command = [slangc, str(output), "-target", "hlsl", "-entry", "main"]
        result = subprocess.run(command, capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, result.stderr
        assert "[WaveSize(32)]" in result.stdout


@pytest.mark.parametrize("name, source", [("ws.hlsl", HLSL), ("ws.slang", SLANG)])
def test_spirv_output_guards_the_subgroup_size(tmp_path, name, source):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")

    generated = crosstl.translate(str(path), backend="vulkan")

    size = re.search(r"OpDecorate %(\d+) BuiltIn SubgroupSize", generated)[1]
    entry = re.search(r"OpEntryPoint GLCompute .*", generated)[0]
    assert f"%{size}" in entry.split()
    guard = re.search(
        rf"%(\d+) = OpLoad %\d+ %{size}\n"
        r"%(\d+) = OpINotEqual %\d+ %\1 %(\d+)\n"
        r"OpSelectionMerge %(\d+) None\n"
        r"OpBranchConditional %\2 %(\d+) %\4\n"
        r"%\5 = OpLabel\nOpReturn\n%\4 = OpLabel\n",
        generated,
    )
    assert guard is not None, generated
    assert re.search(rf"%{guard[3]} = OpConstant %\d+ 32\n", generated)
    assert guard.end() < generated.index("OpGroupNonUniformIAdd")


@pytest.mark.parametrize("size", [1, 2, 4, 128])
def test_spirv_output_guards_every_vulkan_subgroup_size(size):
    generated = _generate(VulkanSPIRVCodeGen, _compute(f" @ WaveSize({size})"))

    assert "BuiltIn SubgroupSize" in generated
    assert re.search(rf"OpConstant %\d+ {size}\n", generated)


def test_entries_without_a_wave_size_are_not_guarded():
    source = _compute("")

    assert "WaveSize" not in _generate(SlangCodeGen, source)
    spirv = _generate(VulkanSPIRVCodeGen, source)
    assert "SubgroupSize" not in spirv
    assert "OpSelectionMerge" not in spirv


@pytest.mark.parametrize(
    "generator, refusal",
    [(SlangCodeGen, SlangRefusal), (VulkanSPIRVCodeGen, VulkanRefusal)],
)
@pytest.mark.parametrize(
    "source, message",
    [
        (_compute(" @ WaveSize"), "requires exactly one"),
        (_compute(" @ WaveSize(16, 64)"), "requires exactly one"),
        (_compute(" @ WaveSize(16, 64, 32)"), "requires exactly one"),
        (_compute(" @ WaveSize(3)"), "must be an integer literal"),
        (_compute(" @ WaveSize(256)"), "must be an integer literal"),
        (_compute(" @ WaveSize(WIDTH)"), "must be an integer literal"),
        (_compute(" @ WaveSize(32) @ WaveSize(16)"), "must appear at most once"),
        (HELPER, "only valid on compute shader entry points"),
        (FRAGMENT, "only valid on compute shader entry points"),
    ],
)
def test_unsupported_wave_sizes_are_refused(generator, refusal, source, message):
    with pytest.raises(refusal, match=message) as raised:
        _generate(generator, source)

    assert "return semantic" not in str(raised.value)


@pytest.mark.parametrize("size", [1, 2])
def test_slang_refuses_lane_counts_slangc_rejects(size):
    with pytest.raises(SlangRefusal, match="4, 8, 16, 32, 64, or 128"):
        _generate(SlangCodeGen, _compute(f" @ WaveSize({size})"))
