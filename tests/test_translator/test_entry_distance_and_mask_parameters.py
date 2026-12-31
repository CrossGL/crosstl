"""Clip distances, cull distances and an ``inout`` sample mask as entry point parameters, in SPIR-V and Slang."""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl

READS = """float4 main(float4 p : SV_Position, float2 c : SV_ClipDistance0, float e : SV_ClipDistance1,
            float k : SV_CullDistance) : SV_Target { return float4(c, e, k); }
"""
MEMBERS = """struct O { float4 p : SV_Position; float2 c : SV_ClipDistance0; float e : SV_ClipDistance1; };
O main(uint i : SV_VertexID) { O o; o.p = i; o.c = i; o.c.y += 1; o.e = 1; return o; }
"""
WRITES = """void main(uint i : SV_VertexID, out float4 p : SV_Position, out float e : SV_ClipDistance1,
          out float2 c : SV_ClipDistance0, out float k : SV_CullDistance) {
    p = i; c = i; e = 1; k = 4;
    if (i == 3) { e = 2; return; }
    c.x = 5;
}
"""
MASK = """float4 main(float4 p : SV_Position, inout uint coverage : SV_Coverage) : SV_Target {
    if (p.x > 4) return 0;
    coverage &= 3;
    return 1;
}
"""
CONSTRUCTED = """shader M {
    struct O { vec4 p @gl_Position; vec2 c @gl_ClipDistance; float e @gl_ClipDistance1; };
    vertex { O main(uint i @gl_VertexID) { O o = O(vec4(1.0), vec2(1.0, 2.0), 3.0); return o; } }
}
"""


def _run(command, cwd):
    if shutil.which(command[0]) is None:
        return None
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr + result.stdout
    return result.stdout


def _translate(tmp_path, source, target, stage):
    path = tmp_path / ("in.cgl" if source.startswith("shader") else f"in.{stage}.hlsl")
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), target, format_output=False)
    if target == "vulkan":
        (tmp_path / "out.spvasm").write_text(code, encoding="utf-8")
        assembled = "spirv-as out.spvasm --target-env vulkan1.3 -o out.spv".split()
        if _run(assembled, tmp_path) is not None:
            _run("spirv-val --target-env vulkan1.3 out.spv".split(), tmp_path)
    else:
        (tmp_path / "out.slang").write_text(code, encoding="utf-8")
        entry = {"vertex": "VSMain", "fragment": "PSMain"}[stage]
        entry = entry if entry in code else "main"
        _run(
            f"slangc out.slang -target spirv -stage {stage} -entry {entry} -o out.spv".split(),
            tmp_path,
        )
    return code


@pytest.mark.parametrize("target", ["vulkan", "slang"])
@pytest.mark.parametrize(
    "source, stage",
    [
        (READS, "fragment"),
        (MEMBERS, "vertex"),
        (WRITES, "vertex"),
        (MASK, "fragment"),
        (CONSTRUCTED, "vertex"),
    ],
    ids=["reads", "members", "writes", "mask", "constructed"],
)
def test_outputs_are_valid(tmp_path, target, source, stage):
    _translate(tmp_path, source, target, stage)


def test_spirv_joins_the_distances_by_semantic_index(tmp_path):
    code = _translate(tmp_path, WRITES, "vulkan", "vertex")
    names = {}
    for builtin, size in (("ClipDistance", 3), ("CullDistance", 1)):
        (variable,) = re.findall(rf"OpDecorate (%\d+) BuiltIn {builtin}\n", code)
        pointer = re.search(rf"{variable} = OpVariable (%\d+) Output", code)[1]
        array = re.search(rf"{pointer} = OpTypePointer Output (%\d+)", code)[1]
        length = re.search(rf"{array} = OpTypeArray %\d+ (%\d+)", code)[1]
        assert re.search(rf"{length} = OpConstant %\d+ {size}\n", code)
        names[builtin] = variable
    # Both ways out of the entry point write every element: c.x, c.y, e.
    clip = names["ClipDistance"]
    assert len(re.findall(rf"OpAccessChain %\d+ {clip} %\d+\n", code)) == 6


def test_slang_passes_vectors_as_arrays(tmp_path):
    code = _translate(tmp_path, READS, "slang", "fragment")
    assert "float c_distances[2] : SV_ClipDistance," in code
    assert "float e : SV_ClipDistance1" in code
    assert "float2 c = float2(c_distances[0], c_distances[1]);" in code


def test_slang_members_keep_their_name_and_type(tmp_path):
    single = MEMBERS.replace(" float e : SV_ClipDistance1;", "").replace("o.e = 1;", "")
    code = _translate(tmp_path, single, "slang", "vertex")
    assert "float cgl_c[2] : SV_ClipDistance;" in code
    assert "property float2 c" in code
    assert "o.c.y += 1" in code


@pytest.mark.parametrize("target", ["vulkan", "slang"])
def test_an_inout_mask_is_an_input_and_an_output(tmp_path, target):
    code = _translate(tmp_path, MASK, target, "fragment")
    assert (
        code.count("BuiltIn SampleMask" if target == "vulkan" else ": SV_Coverage") == 2
    )
    if target == "slang":
        assert code.count("coverage_out = coverage;") == 2
