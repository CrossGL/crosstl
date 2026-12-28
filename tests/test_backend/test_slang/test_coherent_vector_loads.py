"""A pointer-based Slang cooperative read must retain its memory scope."""

import re
import shutil
import subprocess

import pytest

import crosstl


def _translate(path, source, backend):
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend, format_output=False)


def _check_load(tmp_path, source, scope):
    path = tmp_path / "module.slang"
    path.write_text(source, encoding="utf-8")
    binary = path.with_suffix(".spv")
    subprocess.run(
        [
            "slangc",
            str(path),
            "-target",
            "spirv",
            "-profile",
            "spirv_1_5",
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run(["spirv-val", "--target-env", "vulkan1.2", str(binary)], check=True)
    text = subprocess.check_output(["spirv-dis", str(binary)], text=True)
    assert "OpDecorate %offsets Binding 1\n" in text
    assert "OpDecorate %outp Binding 2\n" in text
    assert sorted(re.findall(r"OpDecorate %\w+ Binding (\d+)", text)) == ["0", "1", "2"]
    loads = [line for line in text.splitlines() if "OpCooperativeVectorLoadNV " in line]
    assert len(loads) == 1
    assert "MakePointerVisible" in loads[0] and "NonPrivatePointer" in loads[0]
    scope_id = loads[0].split()[-1]
    assert re.search(rf"{scope_id} = OpConstant %\w+ {scope}\b", text)


@pytest.mark.parametrize(
    ("scope", "scope_value", "element", "indexed"),
    [
        ("Device", 1, "float", True),
        ("Workgroup", 2, "float", False),
        ("Subgroup", 3, "int", False),
    ],
)
def test_coherent_load_keeps_memory_scope_and_original_pointer(
    tmp_path, scope, scope_value, element, indexed
):
    read = f"coopVecLoadCoherent<4, {element}>(ptr, offsets[i], MemoryScope.{scope})"
    use = (
        f"outp[i] = {read}[1];"
        if indexed
        else f"CoopVec<{element}, 4> v = {read}; outp[i] = v[1] + v[3];"
    )
    source = f"""
RWStructuredBuffer<int> offsets;
RWStructuredBuffer<{element}> outp;
uniform {element}* ptr;
[shader("compute")]
[numthreads(1,1,1)]
void main(uint3 id : SV_DispatchThreadID) {{
    uint i = id.x;
    {use}
}}
"""
    direct = _translate(tmp_path / "load.slang", source, "slang")
    cgl = _translate(tmp_path / "load.slang", source, "cgl")
    roundtrip = _translate(tmp_path / "load.cgl", cgl, "slang")
    for shader in (direct, roundtrip):
        assert shader.count("coopVecLoadCoherent<") == 1
        assert f"MemoryScope.{scope}" in shader
        if indexed:
            assert "cgl_unpack_" not in shader
    if all(shutil.which(name) for name in ("slangc", "spirv-val", "spirv-dis")):
        for shader in (source, direct, roundtrip):
            _check_load(tmp_path, shader, scope_value)
