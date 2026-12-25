"""Values that a translated SPIR-V module has to keep, run on Vulkan."""

import pytest

from tests.test_translator.test_memory_views import _results

HEAD = """; SPIR-V
; Version: 1.3
               OpCapability Shader
               {capabilities}
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main"
               OpExecutionMode %main LocalSize 1 1 1
               {names}
               OpDecorate %words ArrayStride 4
               OpMemberDecorate %B 0 Offset 0
               OpDecorate %B Block
               OpDecorate %b DescriptorSet 0
               OpDecorate %b Binding 0
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
       %uint = OpTypeInt 32 0
        %int = OpTypeInt 32 1
      %local = OpTypePointer Function %uint
          {types}
      %words = OpTypeRuntimeArray %uint
          %B = OpTypeStruct %words
      %ptr_B = OpTypePointer StorageBuffer %B
   %ptr_uint = OpTypePointer StorageBuffer %uint

          %b = OpVariable %ptr_B StorageBuffer
     %uint_0 = OpConstant %uint 0
     %uint_1 = OpConstant %uint 1
     %uint_2 = OpConstant %uint 2
     %uint_3 = OpConstant %uint 3
     %uint_4 = OpConstant %uint 4
     %uint_5 = OpConstant %uint 5
     %uint_7 = OpConstant %uint 7
  %minus_two = OpConstant %uint 4294967294
"""
MAIN = """
       %main = OpFunction %void None %fn
      %label = OpLabel
"""
END = """
               OpReturn
               OpFunctionEnd
"""


def _element(name, index):
    return f"%{name} = OpAccessChain %ptr_uint %b %uint_0 %uint_{index}\n"


def _run(tmp_path, body, buffer, target="vulkan", names="", types="", capabilities=""):
    head = HEAD.format(names=names, types=types, capabilities=capabilities)
    [words] = _results(tmp_path, target, head + body, ".spvasm", [buffer])
    return words


@pytest.mark.parametrize(
    "opcode,expected",
    [
        ("OpAtomicSMax", 5),
        ("OpAtomicSMin", 4294967294),
        ("OpAtomicUMax", 4294967294),
        ("OpAtomicUMin", 5),
    ],
)
@pytest.mark.parametrize("target", ["vulkan", "opengl", "directx"])
def test_an_atomic_extremum_compares_as_it_says(tmp_path, target, opcode, expected):
    body = (
        MAIN
        + _element("p", 0)
        + _element("q", 1)
        + f"%old = {opcode} %uint %p %uint_1 %uint_0 %minus_two\n"
        + "OpStore %q %old\n"
        + END
    )
    assert _run(tmp_path, body, [5, 0], target) == [expected, 5]


def test_a_value_may_share_the_name_of_a_variable(tmp_path):
    body = (
        MAIN
        + "%x = OpVariable %local Function\n"
        + _element("p", 0)
        + _element("q", 1)
        + "%first = OpLoad %uint %p\n"
        + "OpStore %p %uint_7\n"
        + "%next = OpIAdd %uint %first %uint_1\n"
        + "OpStore %x %next\n"
        + "%again = OpLoad %uint %x\n"
        + "%sum = OpIMul %uint %again %first\n"
        + "OpStore %q %sum\n"
        + END
    )
    names = 'OpName %x "x"\nOpName %first "x"'
    assert _run(tmp_path, body, [5, 0], names=names) == [7, 30]


def test_a_64_bit_constant_shifts_in_64_bits(tmp_path):
    body = (
        MAIN
        + _element("p", 0)
        + _element("q", 1)
        + "%count = OpLoad %uint %p\n"
        + "%wide = OpShiftLeftLogical %ulong %one %count\n"
        + "%back = OpShiftRightLogical %ulong %wide %uint_3\n"
        + "%low = OpUConvert %uint %back\n"
        + "OpStore %q %low\n"
        + END
    )
    words = _run(
        tmp_path,
        body,
        [33, 0],
        types="%ulong = OpTypeInt 64 0\n%one = OpConstant %ulong 1",
        capabilities="OpCapability Int64",
    )
    assert words == [33, 1 << 30]


@pytest.mark.parametrize("target", ["vulkan", "directx"])
def test_a_parameter_is_written_through_a_second_call(tmp_path, target):
    body = (
        """
        %one = OpFunction %void None %pointer_fn
         %p1 = OpFunctionParameter %local
         %l1 = OpLabel
         %v1 = OpLoad %uint %p1
         %n1 = OpIAdd %uint %v1 %uint_3
               OpStore %p1 %n1
               OpReturn
               OpFunctionEnd
        %two = OpFunction %void None %pointer_fn
         %p2 = OpFunctionParameter %local
         %l2 = OpLabel
         %c1 = OpFunctionCall %void %one %p2
         %c2 = OpFunctionCall %void %one %p2
               OpReturn
               OpFunctionEnd
        """
        + MAIN
        + "%x = OpVariable %local Function %uint_1\n"
        + _element("q", 1)
        + "%call = OpFunctionCall %void %two %x\n"
        + "%after = OpLoad %uint %x\n"
        + "OpStore %q %after\n"
        + END
    )
    words = _run(
        tmp_path,
        body,
        [0, 0],
        target,
        types="" "%pointer_fn = OpTypeFunction %void %local",
    )
    assert words == [0, 7]


def test_a_negative_literal_keeps_its_sign_in_a_shift(tmp_path):
    source = """shader S {
    layout(set = 0, binding = 0) buffer B { uint d[]; };
    compute {
        layout(local_size_x = 1) in;
        void main() {
            uint count = d[0];
            int k = -8 >> count;
            d[1] = asuint(-8 >> count);
            d[2] = asuint(k);
        }
    }
}
"""
    [words] = _results(tmp_path, "vulkan", source, ".cgl", [[1, 0, 0]])
    assert words == [1, 0xFFFFFFFC, 0xFFFFFFFC]


@pytest.mark.parametrize(
    "opcode,expected", [("OpBitFieldUExtract", 255), ("OpBitFieldSExtract", 4294967295)]
)
def test_a_field_of_a_constant_is_read_as_the_opcode_says(tmp_path, opcode, expected):
    body = (
        MAIN
        + _element("p", 0)
        + _element("q", 1)
        + "%width = OpLoad %uint %p\n"
        + f"%field = {opcode} %uint %low_byte %uint_0 %width\n"
        + "OpStore %q %field\n"
        + END
    )
    words = _run(tmp_path, body, [8, 0], types="%low_byte = OpConstant %uint 255")
    assert words == [8, expected]


def test_a_quantized_value_is_the_nearest_half(tmp_path):
    body = (
        MAIN
        + _element("p", 0)
        + _element("q", 1)
        + "%bits = OpLoad %uint %p\n"
        + "%value = OpBitcast %float %bits\n"
        + "%rounded = OpQuantizeToF16 %float %value\n"
        + "%back = OpBitcast %uint %rounded\n"
        + "OpStore %q %back\n"
        + END
    )
    words = _run(tmp_path, body, [0x3F800100, 0], types="%float = OpTypeFloat 32")
    assert words == [0x3F800100, 0x3F800000]


@pytest.mark.parametrize("target", ["vulkan", "directx"])
def test_a_cast_of_128_bits_keeps_the_order_of_the_words(tmp_path, target):
    body = (
        MAIN
        + "".join(
            _element(f"p{i}", i) + f"%w{i} = OpLoad %uint %p{i}\n" for i in range(4)
        )
        + _element("q", 4)
        + _element("r", 5)
        + "%words4 = OpCompositeConstruct %v4uint %w0 %w1 %w2 %w3\n"
        + "%longs = OpBitcast %v2ulong %words4\n"
        + "%second = OpCompositeExtract %ulong %longs 1\n"
        + "%shifted = OpShiftRightLogical %ulong %second %uint_1\n"
        + "%low = OpUConvert %uint %shifted\n"
        + "OpStore %q %low\n"
        + "%again = OpBitcast %v4uint %longs\n"
        + "%third = OpCompositeExtract %uint %again 2\n"
        + "OpStore %r %third\n"
        + END
    )
    words = _run(
        tmp_path,
        body,
        [1, 2, 4, 5, 0, 0],
        target,
        types="%ulong = OpTypeInt 64 0\n%v2ulong = OpTypeVector %ulong 2\n"
        "%v4uint = OpTypeVector %uint 4",
        capabilities="OpCapability Int64",
    )
    assert words == [1, 2, 4, 5, 0x80000002, 4]


@pytest.mark.parametrize("target", ["vulkan", "opengl", "wgsl"])
def test_the_bits_of_a_call_are_not_converted(tmp_path, target):
    source = """shader S {
    layout(set = 0, binding = 0) buffer B { uint d[]; };
    compute {
        layout(local_size_x = 1) in;
        void main() {
            uint value = d[0];
            d[1] = asuint(findMSB(value));
            d[2] = uint(asint(atomicAdd(d[3], 1u)) + 1);
            d[4] = asuint(bitCount(value) - 40);
        }
    }
}
"""
    [words] = _results(tmp_path, target, source, ".cgl", [[256, 0, 0, 4, 0]])
    assert words == [256, 8, 5, 5, 0xFFFFFFFF - 38]


def test_the_result_of_an_atomic_takes_no_later_name(tmp_path):
    source = """shader S {
    layout(set = 0, binding = 0) buffer B { uint d[]; };
    compute {
        layout(local_size_x = 1) in;
        void main() {
            uint first = atomicAdd(d[0], 1u) + 1u;
            uint cgl_atomicAdd_original = first + 2u;
            d[1] = cgl_atomicAdd_original;
        }
    }
}
"""
    [words] = _results(tmp_path, "slang", source, ".cgl", [[4, 0]])
    assert words == [5, 7]


@pytest.mark.parametrize("target", ["vulkan", "directx", "wgsl"])
def test_the_widest_64_bit_constants(tmp_path, target):
    body = (
        MAIN
        + _element("p", 0)
        + _element("q", 1)
        + _element("r", 2)
        + "%low = OpLoad %uint %p\n"
        + "%wide = OpUConvert %ulong %low\n"
        + "%signed = OpBitcast %long %wide\n"
        + "%sum = OpIAdd %ulong %wide %top\n"
        + "%high = OpShiftRightLogical %ulong %sum %thirty_two\n"
        + "%word = OpUConvert %uint %high\n"
        + "OpStore %q %word\n"
        + "%less = OpIAdd %long %signed %least\n"
        + "%bits = OpBitcast %ulong %less\n"
        + "%upper = OpShiftRightLogical %ulong %bits %thirty_two\n"
        + "%last = OpUConvert %uint %upper\n"
        + "OpStore %r %last\n"
        + END
    )
    words = _run(
        tmp_path,
        body,
        [1, 0, 0],
        target,
        types="%ulong = OpTypeInt 64 0\n%long = OpTypeInt 64 1\n"
        "%top = OpConstant %ulong 18446744073709551614\n"
        "%least = OpConstant %long -9223372036854775808\n"
        "%thirty_two = OpConstant %uint 32",
        capabilities="OpCapability Int64",
    )
    assert words == [1, 0xFFFFFFFF, 0x80000000]
