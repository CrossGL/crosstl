"""``ResourceDescriptorHeap`` and ``SamplerDescriptorHeap`` keep their meaning, and become unsized arrays in SPIR-V."""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic

HEADER = """struct Ids { uint a, b, c, d; }; ConstantBuffer<Ids> ids : register(b0);
struct P { float4 tint; uint next; };
RWStructuredBuffer<float4> o : register(u0);
Texture2D<float4> pick(uint i) { return ResourceDescriptorHeap[i]; }
float4 read(Texture2D<float4> t, SamplerState s) { return t.SampleLevel(s, float2(0.5, 0.5), 0); }
[numthreads(1, 1, 1)] void main(uint3 t : SV_DispatchThreadID) {
"""
BODIES = {
    "declarations": (
        """
        Texture2D<float4> tex = ResourceDescriptorHeap[ids.a];
        SamplerState s = SamplerDescriptorHeap[0];
        RWTexture2D<float4> img = ResourceDescriptorHeap[NonUniformResourceIndex(ids.b + t.x)];
        ConstantBuffer<P> block = ResourceDescriptorHeap[ids.c];
        RWByteAddressBuffer bytes = ResourceDescriptorHeap[ids.d];
        Buffer<uint> texels = ResourceDescriptorHeap[7];
        img[t.xy] = tex.SampleLevel(s, float2(0, 0), 0) * block.tint;
        bytes.Store(0, texels[block.next]);"""
    ),
    "other uses": (
        """
        Texture2D<uint> late;
        late = ResourceDescriptorHeap[ids.b];
        if (t.x > 4) late = ResourceDescriptorHeap[ids.c];
        StructuredBuffer<P> list = ResourceDescriptorHeap[late[uint2(0, 0)]];
        o[0] = read(ResourceDescriptorHeap[ids.a], SamplerDescriptorHeap[1]) + pick(3).Load(int3(1, 2, 0));
        o[1] = ((Texture2D<float4>)ResourceDescriptorHeap[t.y]).Load(int3(0, 0, 0)) + list[2].tint;"""
    ),
}


def _translate(tmp_path, source, target, suffix="hlsl"):
    path = tmp_path / f"heap.{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


def _run(command):
    if shutil.which(command[0]) is None:
        pytest.skip(f"{command[0]} is not available")
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr + done.stdout


@pytest.mark.parametrize("body", BODIES)
def test_the_arrays_of_a_heap_share_its_binding(tmp_path, body):
    code = _translate(tmp_path, HEADER + BODIES[body] + "}", "vulkan")
    names = dict(re.findall(r'OpName %(\w+) "(\w+)"', code))
    bindings = {
        names[value]: binding
        for value, binding in re.findall(r"OpDecorate %(\w+) Binding (\d+)", code)
    }
    heaps = {
        heap: {bindings[name] for name in bindings if name.startswith(heap)}
        for heap in ("ResourceDescriptorHeap", "SamplerDescriptorHeap")
    }
    assert heaps == {"ResourceDescriptorHeap": {"2"}, "SamplerDescriptorHeap": {"3"}}
    assert ("NonUniform\n" in code) == (body == "declarations")
    assembly, module = tmp_path / "heap.spvasm", tmp_path / "heap.spv"
    assembly.write_text(code, encoding="utf-8")
    _run(["spirv-as", "--target-env", "vulkan1.0", str(assembly), "-o", str(module)])
    _run(["spirv-val", "--target-env", "vulkan1.0", str(module)])


@pytest.mark.parametrize("body", BODIES)
@pytest.mark.parametrize("target", ["directx", "slang"])
def test_languages_with_heaps_keep_them(tmp_path, target, body):
    code = _translate(tmp_path, HEADER + BODIES[body] + "}", target)
    assert "ResourceDescriptorHeap[" in code and "SamplerDescriptorHeap[" in code
    path = tmp_path / ("out.hlsl" if target == "directx" else "out.slang")
    path.write_text(code, encoding="utf-8")
    if target == "directx":
        _run(["dxc", "-T", "cs_6_6", "-E", "CSMain", str(path)])
    else:
        _run(
            ["slangc", str(path), "-target", "spirv", "-profile", "sm_6_6"]
            + ["-entry", "main", "-stage", "compute", "-o", str(tmp_path / "s.spv")]
        )


def test_slang_programs_read_the_heaps(tmp_path):
    source = """RWStructuredBuffer<float4> o; struct P { float4 tint; }
    Texture2D<float4> pick(uint i) { return ResourceDescriptorHeap[i]; }
    [shader("compute")] [numthreads(1, 1, 1)] void main(uint3 t : SV_DispatchThreadID) {
        SamplerState s = SamplerDescriptorHeap[0];
        o[0] = pick(3).SampleLevel(s, float2(0, 0), 0) + Texture2D<float4>(ResourceDescriptorHeap[t.x]).Load(int3(0));
        o[1] = ((StructuredBuffer<P>)ResourceDescriptorHeap[t.y])[2].tint;
    }"""
    code = _translate(tmp_path, source, "slang", "slang")
    assert "pick(3).SampleLevel(s, float2(0, 0), 0)" in code
    assert "Texture2D<float4> ResourceDescriptorHeap_texture2D(uint index)" in code
    assert "OpTypeRuntimeArray" in _translate(tmp_path, source, "vulkan", "slang")


def test_a_local_constant_buffer_of_an_array_is_its_index(tmp_path):
    source = """struct P { float4 tint; }; ConstantBuffer<P> blocks[3] : register(b0);
    RWStructuredBuffer<float4> o : register(u0);
    [numthreads(1, 1, 1)] void main(uint3 t : SV_DispatchThreadID) {
        ConstantBuffer<P> block = blocks[t.x];
        { ConstantBuffer<P> block = blocks[2]; o[1] = block.tint; }
        o[0] = block.tint;
    }"""
    code = _translate(tmp_path, source, "opengl")
    assert "blocks[block_index].tint" in code and "blocks[block_index_].tint" in code
    assert "OpAccessChain" in _translate(tmp_path, source, "vulkan")


def test_a_program_that_declares_the_name_keeps_its_own(tmp_path):
    source = """Texture2D<float4> ResourceDescriptorHeap[4] : register(t0); RWStructuredBuffer<float4> o : register(u0);
    [numthreads(1, 1, 1)] void main() { o[0] = ResourceDescriptorHeap[1].Load(int3(0, 0, 0)); }"""
    assert "ResourceDescriptorHeap_" not in _translate(tmp_path, source, "vulkan")


def test_an_element_without_a_type_is_refused(tmp_path):
    source = HEADER + "o[0] = ResourceDescriptorHeap[1]; }"
    with pytest.raises(TranslationDiagnostic, match="nothing names its type"):
        _translate(tmp_path, source, "vulkan")
