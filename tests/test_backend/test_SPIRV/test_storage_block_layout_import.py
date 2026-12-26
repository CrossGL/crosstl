"""The SPIR-V importer keeps a storage block's explicit offsets, or refuses a layout CrossGL storage cannot declare.

CrossGL lays storage buffers out by std430 rules (ADR 0005). The importer used to keep only a storage block's member
types, so ``layout(offset = 16) float b`` (``OpMemberDecorate %Src 1 Offset 16``) was read from byte 4 on every
output, and ``layout(std140) buffer`` or ``layout(scalar) buffer`` arrays and structs from std430 offsets.
"""

import os
import re
import shutil
import struct
import subprocess

import pytest

import crosstl
from crosstl.backend.SPIRV.block_layout_import import SpirvBlockLayoutUnsupportedError

# struct Src { float a; float b; float c; } in a storage block, plus an output block Dst { float v[]; }.
FLAT = """               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main"
               OpExecutionMode %main LocalSize 1 1 1
               OpName %Src "Src"
               OpMemberName %Src 0 "a"
               OpMemberName %Src 1 "b"
               OpMemberName %Src 2 "c"
               OpName %src "src"
               OpName %Dst "Dst"
               OpMemberName %Dst 0 "v"
               OpName %dst "dst"
               OpDecorate %Src {block}
               OpMemberDecorate %Src 0 Offset 0
               OpMemberDecorate %Src 1 Offset {b}
               OpMemberDecorate %Src 2 Offset {c}
               OpDecorate %src DescriptorSet 0
               OpDecorate %src Binding 0
               OpDecorate %Dst Block
               OpMemberDecorate %Dst 0 Offset 0
               OpDecorate %rt ArrayStride 4
               OpDecorate %dst DescriptorSet 0
               OpDecorate %dst Binding 1
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
      %float = OpTypeFloat 32
        %int = OpTypeInt 32 1
      %int_0 = OpConstant %int 0
      %int_1 = OpConstant %int 1
      %int_2 = OpConstant %int 2
        %Src = OpTypeStruct %float %float %float
    %ptr_src = OpTypePointer {storage} %Src
        %src = OpVariable %ptr_src {storage}
         %rt = OpTypeRuntimeArray %float
        %Dst = OpTypeStruct %rt
    %ptr_dst = OpTypePointer StorageBuffer %Dst
        %dst = OpVariable %ptr_dst StorageBuffer
    %ptr_fls = OpTypePointer {storage} %float
    %ptr_fld = OpTypePointer StorageBuffer %float
       %main = OpFunction %void None %fn
      %entry = OpLabel
         %pb = OpAccessChain %ptr_fls %src %int_1
          %b = OpLoad %float %pb
         %pc = OpAccessChain %ptr_fls %src %int_2
          %c = OpLoad %float %pc
          %s = OpFAdd %float %b %c
         %po = OpAccessChain %ptr_fld %dst %int_0 %int_0
               OpStore %po %s
               OpReturn
               OpFunctionEnd
"""

STORAGE_BUFFER = {"block": "Block", "storage": "StorageBuffer"}
BUFFER_BLOCK = {"block": "BufferBlock", "storage": "Uniform"}

# struct S { float a; <member> b; } held by a runtime array in a storage block. {decorations} decorates S's members,
# the array of S and, for an array member, the member's own array.
NESTED = """               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main"
               OpExecutionMode %main LocalSize 1 1 1
               OpName %S "S"
               OpMemberName %S 0 "a"
               OpMemberName %S 1 "b"
               OpName %Src "Src"
               OpMemberName %Src 0 "s"
               OpName %src "src"
               OpName %Dst "Dst"
               OpMemberName %Dst 0 "v"
               OpName %dst "dst"
{decorations}
               OpDecorate %Src Block
               OpMemberDecorate %Src 0 Offset 0
               OpDecorate %src DescriptorSet 0
               OpDecorate %src Binding 0
               OpDecorate %Dst Block
               OpMemberDecorate %Dst 0 Offset 0
               OpDecorate %rt ArrayStride 4
               OpDecorate %dst DescriptorSet 0
               OpDecorate %dst Binding 1
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
      %float = OpTypeFloat 32
       %half = OpTypeFloat 16
        %int = OpTypeInt 32 1
       %uint = OpTypeInt 32 0
      %int_0 = OpConstant %int 0
      %int_1 = OpConstant %int 1
     %uint_4 = OpConstant %uint 4
    %v3float = OpTypeVector %float 3
    %v2float = OpTypeVector %float 2
     %v2half = OpTypeVector %half 2
    %mat3 = OpTypeMatrix %v3float 3
     %farr = OpTypeArray %float %uint_4
          %S = OpTypeStruct %float {member}
      %rt_S = OpTypeRuntimeArray %S
        %Src = OpTypeStruct %rt_S
    %ptr_src = OpTypePointer StorageBuffer %Src
        %src = OpVariable %ptr_src StorageBuffer
         %rt = OpTypeRuntimeArray %float
        %Dst = OpTypeStruct %rt
    %ptr_dst = OpTypePointer StorageBuffer %Dst
        %dst = OpVariable %ptr_dst StorageBuffer
    %ptr_fls = OpTypePointer StorageBuffer %float
       %main = OpFunction %void None %fn
      %entry = OpLabel
         %pa = OpAccessChain %ptr_fls %src %int_0 %int_1 %int_0
          %a = OpLoad %float %pa
         %po = OpAccessChain %ptr_fls %dst %int_0 %int_0
               OpStore %po %a
               OpReturn
               OpFunctionEnd
"""


def import_crossgl(tmp_path, text):
    path = tmp_path / "probe.spvasm"
    path.write_text(text)
    return crosstl.translate(str(path), backend="cgl")


def nested(member, member_offset, element_stride, extra=""):
    decorations = (
        "               OpMemberDecorate %S 0 Offset 0\n"
        f"               OpMemberDecorate %S 1 Offset {member_offset}\n"
        f"               OpDecorate %rt_S ArrayStride {element_stride}\n"
        f"{extra}"
    )
    return NESTED.format(decorations=decorations.rstrip("\n"), member=member)


@pytest.mark.parametrize("kind", [STORAGE_BUFFER, BUFFER_BLOCK])
def test_std430_storage_offsets_keep_the_default_layout(tmp_path, kind):
    crossgl = import_crossgl(tmp_path, FLAT.format(b=4, c=8, **kind))
    assert "@offset" not in crossgl, crossgl
    assert "float b;" in crossgl and "float c;" in crossgl, crossgl


@pytest.mark.parametrize("kind", [STORAGE_BUFFER, BUFFER_BLOCK])
def test_storage_member_offsets_past_std430_import_as_explicit_offsets(tmp_path, kind):
    # GLSL: buffer Src { float a; layout(offset = 16) float b; float c; }: c follows b at byte 20.
    crossgl = import_crossgl(tmp_path, FLAT.format(b=16, c=20, **kind))
    assert (
        "        float a;\n        float b @offset(16);\n        float c;\n" in crossgl
    )
    assert "<Src> src @set(0) @binding(0);" in crossgl, crossgl


def test_each_moved_storage_member_takes_its_own_offset(tmp_path):
    crossgl = import_crossgl(tmp_path, FLAT.format(b=16, c=32, **STORAGE_BUFFER))
    assert "float b @offset(16);\n        float c @offset(32);" in crossgl, crossgl


@pytest.mark.parametrize(
    ("b", "c", "detail"),
    [
        (2, 8, "member 1 has Offset 2, not 4"),  # misaligned for a float
        (8, 4, "member 2 has Offset 4, not 12"),  # overlaps b
    ],
)
def test_storage_offsets_std430_cannot_place_are_refused(tmp_path, b, c, detail):
    with pytest.raises(SpirvBlockLayoutUnsupportedError, match=detail):
        import_crossgl(tmp_path, FLAT.format(b=b, c=c, **STORAGE_BUFFER))


@pytest.mark.parametrize(
    ("member", "member_offset", "element_stride", "extra"),
    [
        ("%v3float", 16, 32, ""),
        ("%v2float", 8, 16, ""),
        ("%v2half", 4, 8, ""),
        (
            "%mat3",
            16,
            64,
            "               OpMemberDecorate %S 1 ColMajor\n"
            "               OpMemberDecorate %S 1 MatrixStride 16\n",
        ),
        ("%farr", 4, 20, "               OpDecorate %farr ArrayStride 4\n"),
    ],
)
def test_std430_nested_storage_structs_import_unchanged(
    tmp_path, member, member_offset, element_stride, extra
):
    crossgl = import_crossgl(
        tmp_path, nested(member, member_offset, element_stride, extra)
    )
    assert "@offset" not in crossgl, crossgl
    assert "<Src> src @set(0) @binding(0);" in crossgl, crossgl


@pytest.mark.parametrize(
    ("member", "member_offset", "element_stride", "extra", "layout"),
    [
        # layout(scalar) buffer, or a DXC structured buffer: a vec3 aligned to 4 bytes.
        ("%v3float", 4, 16, "", "scalar"),
        # layout(std140) buffer: an array element padded to 16 bytes.
        (
            "%farr",
            16,
            80,
            "               OpDecorate %farr ArrayStride 16\n",
            "std140",
        ),
    ],
)
def test_scalar_and_std140_storage_blocks_are_marked(
    tmp_path, member, member_offset, element_stride, extra, layout
):
    crossgl = import_crossgl(
        tmp_path, nested(member, member_offset, element_stride, extra)
    )
    assert f"src @set(0) @binding(0) @buffer_layout({layout});" in crossgl, crossgl


@pytest.mark.parametrize(
    ("member", "member_offset", "element_stride", "extra", "detail"),
    [
        (
            "%mat3",
            12,
            48,
            "               OpMemberDecorate %S 1 ColMajor\n"
            "               OpMemberDecorate %S 1 MatrixStride 12\n",
            r"member 0\[\]\.1 has MatrixStride 12, not 16",
        ),
        ("%v3float", 16, 28, "", "member 0 has ArrayStride 28, not 32"),
    ],
)
def test_storage_layouts_without_a_name_are_refused(
    tmp_path, member, member_offset, element_stride, extra, detail
):
    with pytest.raises(SpirvBlockLayoutUnsupportedError, match=detail):
        import_crossgl(tmp_path, nested(member, member_offset, element_stride, extra))


def _vulkan_runtime():
    try:
        from tests.conformance.runtimes import provision
    except ImportError:
        return None
    for runtime in ("vulkan-lavapipe", "vulkan-moltenvk"):
        try:
            provisioned = provision(runtime)
        except Exception:
            continue
        if provisioned.available and provisioned.mode == "host":
            env = dict(provisioned.env)
            if env.get("CROSSTL_CONFORMANCE_VKRUN"):
                return env
    return None


def test_spirv_round_trip_reads_the_member_at_its_explicit_offset(tmp_path):
    """SPIR-V -> CrossGL -> SPIR-V keeps ``b`` at byte 16 and ``c`` at 20, and a Vulkan run reads them there."""
    crossgl = import_crossgl(tmp_path, FLAT.format(b=16, c=20, **STORAGE_BUFFER))
    (tmp_path / "probe.cgl").write_text(crossgl)
    code = crosstl.translate(str(tmp_path / "probe.cgl"), backend="vulkan")
    # The id is a number unless spirv-dis names it.
    struct_id = re.search(r'OpName (%\w+) "Src_std430_\d+"', code)[1]
    offsets = re.findall(rf"OpMemberDecorate {struct_id} \d Offset (\d+)", code)
    assert sorted(offsets) == ["0", "16", "20"], code
    env = _vulkan_runtime()
    if env is None or not shutil.which("spirv-as"):
        pytest.skip("no host Vulkan runtime with vkrun, or no spirv-as")
    (tmp_path / "out.spvasm").write_text(code)
    subprocess.run(
        ["spirv-as", "--target-env", "vulkan1.1", "out.spvasm", "-o", "out.spv"],
        cwd=tmp_path,
        check=True,
    )
    src_file, dst_file = tmp_path / "src.bin", tmp_path / "dst.bin"
    # a at 0, filler at 4..15 where std430 would put b and c, b at 16, c at 20.
    src_file.write_bytes(struct.pack("<8f", 1.0, 100.0, 200.0, 300.0, 2.0, 3.0, 0, 0))
    dst_file.write_bytes(struct.pack("<4f", 0, 0, 0, 0))
    run = subprocess.run(
        [
            env["CROSSTL_CONFORMANCE_VKRUN"],
            str(tmp_path / "out.spv"),
            "main",
            "1",
            "1",
            "1",
            f"0:inout:{src_file}",
            f"1:inout:{dst_file}",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, **env},
    )
    assert run.returncode == 0 and run.stdout.startswith("ok"), run.stdout + run.stderr
    assert struct.unpack("<4f", dst_file.read_bytes())[0] == 5.0
