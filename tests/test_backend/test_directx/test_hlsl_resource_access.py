"""HLSL structures in byte-address buffers, and the ``mips`` and ``sample`` subscripts of textures."""

import re
import shutil
import subprocess

import pytest

import crosstl

STRUCTURE = """
struct Inner { int count; float weights[2]; };
struct Record { float3 position; uint kind; float2x3 basis; bool flags[2]; Inner inner; };
ByteAddressBuffer source : register(t0);
RWByteAddressBuffer target : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint address = id.x * 64;
    Record record = source.Load<Record>(address += 16);
    record.kind += 1;
    target.Store<Record>(address, record);
    target.Store(0, record);
}
"""


def translate(tmp_path, source, backend, stage="cs", entry="main"):
    path = tmp_path / "program.hlsl"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    if backend == "directx" and shutil.which("dxc") is not None:
        shader = tmp_path / "output.hlsl"
        shader.write_text(code, encoding="utf-8")
        command = ["dxc", "-T", f"{stage}_6_2", "-E", entry, str(shader)]
        run = subprocess.run(command, capture_output=True, text=True, check=False)
        assert run.returncode == 0, run.stderr
    return code


def test_a_structure_moves_member_by_member(tmp_path):
    code = translate(tmp_path, STRUCTURE, "crossgl")
    assert "source_load_Record(address += 16)" in code
    assert code.count("target_store_Record(") == 3
    assert "source_store_Record" not in code
    load = code[code.index("source_load_Record(uint address)") :]
    load = load[: load.index("return value;")]
    offsets = {"position": 0, "kind": 12, "basis": 16, "flags": 40, "inner": 48}
    for member, offset in offsets.items():
        first = next(line for line in load.splitlines() if f"value.{member}" in line)
        assert ("address +" not in first) if offset == 0 else f"{offset}u" in first
    assert "value.inner.weights[1]" in load and "56u" in load


@pytest.mark.parametrize("backend", ["directx", "opengl", "vulkan", "metal"])
def test_structure_accesses_reach_other_targets(tmp_path, backend):
    code = translate(tmp_path, STRUCTURE, backend, entry="CSMain")
    assert "Load<" not in code and "Store<" not in code


def test_a_row_major_member_is_read_row_by_row(tmp_path):
    codes = [
        translate(tmp_path, STRUCTURE.replace("float2x3 basis", member), "crossgl")
        for member in ("float2x3 basis", "row_major float2x3 basis")
    ]
    counts = [len(re.findall(r"value\.basis\S* = ", code)) for code in codes]
    assert codes[0] != codes[1]
    assert sorted(counts) == [3, 6]


def test_a_half_member_takes_two_bytes(tmp_path):
    source = STRUCTURE.replace("uint kind;", "uint kind; float16_t h;")
    code = translate(tmp_path, source, "crossgl")
    assert "value.h = asfloat16(uint16(buffer_load(source, address + 16u)));" in code
    assert "buffer_load2(source, address + 20u)" in code


def test_members_without_bytes_are_refused(tmp_path):
    source = STRUCTURE.replace("uint kind;", "uint kind; Texture2D<float4> t;")
    with pytest.raises(Exception, match="Load<Record>"):
        translate(tmp_path, source, "crossgl")


def test_one_word_spirv_accesses_take_a_byte_address(tmp_path):
    source = """
    ByteAddressBuffer source : register(t0);
    RWByteAddressBuffer target : register(u0);
    [numthreads(1, 1, 1)]
    void main(uint3 id : SV_DispatchThreadID) {
        target.Store(id.y, source.Load(id.x));
    }
    """
    code = translate(tmp_path, source, "vulkan")
    divided = re.findall(r"(%\w+) = OpUDiv %\w+ %\w+ (%\w+)", code)
    assert len(divided) == 2 and len({divisor for _, divisor in divided}) == 1
    assert re.search(rf"{re.escape(divided[0][1])} = OpConstant %\w+ 4\b", code)
    for index, _ in divided:
        assert re.search(rf"OpAccessChain %\w+ %\w+ %\w+ {re.escape(index)}\b", code)


TEXTURES = """
Texture2D colour : register(t0);
Texture2DArray<float2> layers : register(t1);
Texture1D<float> line_ : register(t2);
Texture2DMSArray<float4> samples : register(t3);
Texture2D many[4] : register(t4);
float4 main(float4 p : SV_Position, nointerpolation uint level : LEVEL) : SV_Target {
    float4 r = colour.mips[1][uint2(3, 4)] + samples.sample[level][uint3(1, 2, 0)];
    r.xy += layers.mips[level][uint3(1, 2, 3)];
    r.x += line_.mips[level + 1][5] + colour.mips[2][p.xy].z;
    return r + many[2].mips[1][uint2(5, 6)];
}
"""


def test_mips_and_sample_subscripts_become_texel_fetches(tmp_path):
    code = translate(tmp_path, TEXTURES, "crossgl")
    for fetch in (
        "texelFetch(colour, uvec2(3, 4), 1)",
        "texelFetch(samples, uvec3(1, 2, 0), level)",
        "texelFetch(layers, uvec3(1, 2, 3), level).xy",
        "texelFetch(line_, 5, level + 1).x",
        "texelFetch(colour, ivec2(p.xy), 2).z",
        "texelFetch(many[2], uvec2(5, 6), 1)",
    ):
        assert fetch in code
    assert "mips" not in code


@pytest.mark.parametrize("backend", ["directx", "opengl", "vulkan", "metal"])
def test_mips_and_sample_subscripts_reach_other_targets(tmp_path, backend):
    # A one-dimensional Metal texture has a single level.
    source = TEXTURES.replace("line_.mips[level + 1]", "line_.mips[0]")
    code = translate(tmp_path, source, backend, "ps", "PSMain")
    assert "mips" not in code
