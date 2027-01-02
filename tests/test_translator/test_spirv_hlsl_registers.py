"""HLSL ``register`` and ``vk::binding`` choose the Vulkan descriptor slots of the SPIR-V resources.

``[[vk::binding(X, Y)]]`` names the exact slot. ``register(Xn, spaceM)`` maps to descriptor set ``M`` and keeps
binding ``n`` when it is free; the register classes b, t, u and s share one binding namespace in Vulkan, so a
later class takes the next free binding. Resources are placed in class order, then register number, so the
slots do not depend on declaration order. Two resources that claim one register are rejected, as Direct3D
rejects them. With Vulkan specialization constants, an otherwise overlapping combined array can instead
name a single Vulkan binding.
"""

from __future__ import annotations

import re
import shutil
import struct
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.glsl_hlsl_resources import HlslRegisterOverlapError
from crosstl.translator.refusals import DirectXRefusal
from tests.kernel_value_helpers import vulkan_environment
from tests.test_translator.test_device_addresses import _need

DECLARATIONS = [
    "cbuffer Params : register(b0) { float4 tint; };",
    "Texture2D<float4> albedo : register(t0);",
    "SamplerState linearSampler : register(s0);",
    "RWStructuredBuffer<float4> o : register(u0);",
    "Texture2D<float4> shadow : register(t2, space1);",
    "[[vk::binding(7, 2)]] StructuredBuffer<float> weights : register(t1);",
]

MAIN = """[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    o[id.x] = tint * albedo.SampleLevel(linearSampler, float2(0.5, 0.5), 0)
        + shadow.Load(int3(0, 0, 0)) + weights[id.x];
}
"""

# b0 keeps binding 0; t0 and u0 find it taken and move to 1 and 2; s0 follows at 3. space1 is set 1, and
# vk::binding overrides the register.
EXPECTED_SLOTS = {
    "Params": (0, 0),
    "albedo": (0, 1),
    "o": (0, 2),
    "linearSampler": (0, 3),
    "shadow": (1, 2),
    "weights": (2, 7),
}


def _translate(tmp_path, source, backend="vulkan"):
    path = tmp_path / "shader.hlsl"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(
        str(path), backend=backend, source_backend="directx", format_output=False
    )


def _names(code):
    return {
        match.group(1): match.group(2)
        for match in re.finditer(r'OpName (%\w+) "([^"]*)"', code)
    }


def _slots(code):
    names = _names(code)
    decorations = {}
    for match in re.finditer(r"OpDecorate (%\w+) (DescriptorSet|Binding) (\d+)", code):
        decorations.setdefault(match.group(1), {})[match.group(2)] = int(match.group(3))
    slots = {}
    for variable, decoration in decorations.items():
        name = names.get(variable)
        if name is None:
            raise AssertionError(f"Descriptor variable {variable} has no OpName")
        slots[name] = (decoration["DescriptorSet"], decoration["Binding"])
    return slots


def _validate(tmp_path, code):
    assembler, validator = shutil.which("spirv-as"), shutil.which("spirv-val")
    if assembler is None or validator is None:
        return
    asm = tmp_path / "shader.spvasm"
    asm.write_text(code, encoding="utf-8")
    binary = tmp_path / "shader.spv"
    subprocess.run(
        [assembler, "--target-env", "vulkan1.1", str(asm), "-o", str(binary)],
        capture_output=True,
        check=True,
    )
    result = subprocess.run(
        [validator, "--target-env", "vulkan1.1", str(binary)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]


def test_hlsl_registers_choose_descriptor_slots(tmp_path):
    code = _translate(tmp_path, "\n".join(DECLARATIONS) + "\n" + MAIN)
    assert _slots(code) == EXPECTED_SLOTS
    _validate(tmp_path, code)


def test_hlsl_register_slots_do_not_depend_on_declaration_order(tmp_path):
    forward = _slots(_translate(tmp_path, "\n".join(DECLARATIONS) + "\n" + MAIN))
    backward = _slots(
        _translate(tmp_path, "\n".join(reversed(DECLARATIONS)) + "\n" + MAIN)
    )
    assert forward == backward == EXPECTED_SLOTS


def test_resource_array_holds_consecutive_registers(tmp_path):
    source = """Texture2D<float4> layers[3] : register(t1);
Texture2D<float4> extra : register(t4);
SamplerState linearSampler : register(s1);
RWStructuredBuffer<float4> o : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    o[id.x] = layers[2].SampleLevel(linearSampler, float2(0.5, 0.5), 0) + extra.Load(int3(0, 0, 0));
}
"""
    slots = _slots(_translate(tmp_path, source))
    # One binding holds the three descriptors of t1..t3; u0 keeps 0, and s1 finds 1 taken.
    assert slots == {
        "layers": (0, 1),
        "extra": (0, 4),
        "o": (0, 0),
        "linearSampler": (0, 2),
    }


@pytest.mark.parametrize(
    "declarations",
    [
        "Texture2D<float4> a : register(t0);\nTexture2D<float4> b : register(t0);",
        "Texture2D<float4> a[2] : register(t0);\nTexture2D<float4> b : register(t1);",
    ],
    ids=["same-register", "inside-array"],
)
def test_two_resources_on_one_register_are_rejected(tmp_path, declarations):
    source = f"""{declarations}
RWStructuredBuffer<float4> o : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {{
    o[id.x] = a[0].Load(int3(0, 0, 0)) + b.Load(int3(0, 0, 0));
}}
"""
    if "a[2]" not in declarations:
        source = source.replace("a[0].Load", "a.Load")
    with pytest.raises(HlslRegisterOverlapError, match="both claim register t"):
        _translate(tmp_path, source)


# DXC -spirv uses descriptor arrays for these two tables. D3D would consume
# t4..t6 for tex, leaving no room for the next buffer at t5.
VULKAN_TABLES = [
    "[[vk::constant_id(0)]] const uint bias = 0;",
    "Texture2D<float4> tex[3] : register(t4, space1);",
    "SamplerState states[3] : register(s4, space1);",
    "StructuredBuffer<float4> addend : register(t5, space1);",
    "RWStructuredBuffer<float4> results : register(u0);",
]

SAMPLE_TABLE = """
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    results[id.x] = tex[2].SampleLevel(states[2], float2(0.5, 0.5), 0) + addend[bias];
}
"""


@pytest.mark.parametrize("reverse", [False, True])
def test_vulkan_combined_descriptor_array_uses_one_binding(tmp_path, reverse):
    declarations = VULKAN_TABLES[::-1] if reverse else VULKAN_TABLES
    source = "\n".join(declarations) + SAMPLE_TABLE
    code = _translate(tmp_path, source)
    assert _slots(code) == {
        "tex": (1, 4),
        "states": (1, 4),
        "addend": (1, 5),
        "results": (0, 0),
    }
    assert "SpecId 0" in code
    _validate(tmp_path, code)


@pytest.mark.parametrize(
    "before, after",
    [
        ("s4, space1", "s4, space2"),
        ("s4, space1", "s7, space1"),
        ("states[3]", "states[4]"),
        ("t5, space1", "t4, space1"),
        ("u0", "u4, space1"),
        ("u0", "u5, space1"),
        ("[[vk::constant_id(0)]] ", ""),
    ],
)
def test_ambiguous_hlsl_arrays_still_report_overlaps(tmp_path, before, after):
    source = "\n".join(VULKAN_TABLES).replace(before, after) + SAMPLE_TABLE
    with pytest.raises(HlslRegisterOverlapError):
        _translate(tmp_path, source)


def test_nonoverlapping_registers_still_keep_separate_samplers(tmp_path):
    source = "\n".join(VULKAN_TABLES).replace("t5,", "t7,") + SAMPLE_TABLE
    code = _translate(tmp_path, source)
    assert _slots(code) == {
        "tex": (1, 4),
        "states": (1, 5),
        "addend": (1, 7),
        "results": (0, 0),
    }
    _validate(tmp_path, code)


@pytest.mark.parametrize("reverse", [False, True])
def test_glsl_combines_the_table_but_preserves_buffer_bindings(tmp_path, reverse):
    declarations = VULKAN_TABLES[::-1] if reverse else VULKAN_TABLES
    source = ("\n".join(declarations) + SAMPLE_TABLE).replace(", space1", "")
    code = _translate(tmp_path, source, "opengl")
    assert "layout(binding = 4) uniform sampler2D tex[3];" in code
    assert "binding = 5) readonly buffer addendBuffer" in code
    assert "textureLod(tex[2]," in code
    assert "constant_id = 0" in code
    if compiler := shutil.which("glslangValidator"):
        shader = tmp_path / "shader.comp"
        shader.write_text(code)
        subprocess.run(
            [
                compiler,
                "-V",
                "--target-env",
                "vulkan1.1",
                shader,
                "-o",
                tmp_path / "glsl.spv",
            ],
            check=True,
        )


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("space", ["", ", space1"])
def test_directx_marks_relocated_buffers_and_skips_fixed_registers(
    tmp_path, reverse, space
):
    declarations = [
        *VULKAN_TABLES,
        "StructuredBuffer<float4> fixedTerm : register(t7, space1);",
    ]
    if reverse:
        declarations.reverse()
    source = ("\n".join(declarations) + SAMPLE_TABLE).replace(", space1", space)
    code = _translate(tmp_path, source, "directx")
    assert f"tex[3] : register(t4{space})" in code
    assert f"states[3] : register(s4{space})" in code
    assert f"fixedTerm : register(t7{space});" in code
    assert (
        f"addend : register(t8{space}) /* Vulkan set {int(bool(space))} binding 5 */"
        in code
    )
    if compiler := shutil.which("dxc"):
        shader = tmp_path / "result.hlsl"
        shader.write_text(code)
        subprocess.run(
            [
                compiler,
                "-T",
                "cs_6_5",
                "-E",
                "CSMain",
                shader,
                "-Fo",
                tmp_path / "result.dxil",
            ],
            check=True,
        )


@pytest.mark.parametrize("target", ["vulkan", "opengl", "directx"])
@pytest.mark.parametrize(
    "before, after",
    [
        ("states[2]", "states[1]"),
        ("[[vk::constant_id(0)]] ", ""),
        ("t5", "t4"),
        ("StructuredBuffer<float4> addend", "Buffer<float4> addend"),
        ("s4", "s5"),
        ("states[3]", "states[4]"),
        ("Texture2D", "Texture2D<float4> earlier[2] : register(t3); Texture2D"),
    ],
)
def test_ambiguous_tables_still_conflict_in_all_outputs(
    tmp_path, target, before, after
):
    source = ("\n".join(VULKAN_TABLES) + SAMPLE_TABLE).replace(", space1", "")
    refusal = DirectXRefusal if target == "directx" else HlslRegisterOverlapError
    message = "both claim register" if target == "vulkan" else "overlaps"
    with pytest.raises(refusal, match=message):
        _translate(tmp_path, source.replace(before, after), target)


def test_vulkan_table_and_adjacent_buffer_match_dxc(tmp_path):
    env = _need("spirv-as", "spirv-val", "dxc")
    source = "\n".join(VULKAN_TABLES) + SAMPLE_TABLE
    assembly = tmp_path / "translated.spvasm"
    assembly.write_text(_translate(tmp_path, source))
    original, translated = tmp_path / "dxc.spv", tmp_path / "translated.spv"
    subprocess.run(
        [
            "dxc",
            "-spirv",
            "-fspv-target-env=vulkan1.1",
            "-T",
            "cs_6_5",
            "-E",
            "main",
            tmp_path / "shader.hlsl",
            "-Fo",
            original,
        ],
        check=True,
    )
    subprocess.run(
        ["spirv-as", "--target-env", "vulkan1.1", assembly, "-o", translated],
        check=True,
    )

    # Set 1, binding 4 holds three 1x1 RGBA32F images with samplers.
    manifest = tmp_path / "images"
    manifest.write_text("1 4 1 3 109 1 1 1 1 1 1 1 1 0 pixels\n")
    (tmp_path / "pixels").write_bytes(struct.pack("<12f", *range(12)))
    addend = tmp_path / "terms"
    addend.write_bytes(struct.pack("<8f", 0, 0, 0, 0, 2, -1, 0.5, 3))
    guard = b"\xa5" * 16
    for binary in (original, translated):
        subprocess.run(["spirv-val", "--target-env", "vulkan1.1", binary], check=True)
        out = binary.with_suffix(".out")
        out.write_bytes(guard * 2)
        run = subprocess.run(
            [
                env["CROSSTL_CONFORMANCE_VKRUN"],
                binary,
                "main",
                "1",
                "1",
                "1",
                f"0:inout:{out}",
                f"1.5:in:{addend}",
                f"res:{manifest}",
                "spec0:00000001",
            ],
            capture_output=True,
            text=True,
            env=vulkan_environment(env),
        )
        if run.returncode == 3:
            pytest.skip(run.stdout or run.stderr)
        assert run.returncode == 0, run.stdout + run.stderr
        assert out.read_bytes() == struct.pack("<4f", 10, 8, 10.5, 14) + guard


@pytest.mark.parametrize("backend", ["directx", "opengl", "vulkan"])
def test_nonuniform_table_indices_must_match(tmp_path, backend):
    source = ("\n".join(VULKAN_TABLES) + SAMPLE_TABLE).replace(", space1", "")
    source = source.replace("[2]", "[NonUniformResourceIndex(id.y)]")
    code = _translate(tmp_path, source, backend)
    if backend == "directx":
        assert "addend : register(t7) /* Vulkan set 0 binding 5 */" in code
    elif backend == "opengl":
        assert "sampler2D tex[3]" in code and "nonuniformEXT(" in code
    else:
        assert _slots(code)["tex"] == _slots(code)["states"] == (0, 4)
    refusal = DirectXRefusal if backend == "directx" else HlslRegisterOverlapError
    with pytest.raises(refusal):
        _translate(tmp_path, source.replace("id.y", "id.z", 1), backend)
