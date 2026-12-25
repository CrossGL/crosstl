"""A SPIR-V ``switch`` with only a ``default``, which compilers wrap around early exits, as plain statements."""

import pytest

from tests.test_backend.test_SPIRV.test_module_values import (
    END,
    HEAD,
    MAIN,
    _element,
    _run,
)
from tests.test_translator.test_memory_views import _translate

TYPES = "%bool = OpTypeBool\n"

# for (i = 0; ; i++) { if (i >= limit) leave; if (i == 2) continue; sum += i; if (sum > 100) leave; }
LOOP = (
    MAIN
    + "%i = OpVariable %local Function %uint_0\n%sum = OpVariable %local Function %uint_0\n"
    + _element("p", 0)
    + _element("q", 1)
    + """
      %limit = OpLoad %uint %p
               OpBranch %head
       %head = OpLabel
               OpLoopMerge %exit %next None
               OpBranch %body
       %body = OpLabel
               OpSelectionMerge %next None
               OpSwitch %uint_0 %case
       %case = OpLabel
         %i1 = OpLoad %uint %i
       %more = OpULessThan %bool %i1 %limit
               OpSelectionMerge %go None
               OpBranchConditional %more %go %stop
       %stop = OpLabel
               OpBranch %exit
         %go = OpLabel
        %two = OpIEqual %bool %i1 %uint_2
               OpSelectionMerge %add None
               OpBranchConditional %two %skip %add
       %skip = OpLabel
               OpBranch %next
        %add = OpLabel
         %s1 = OpLoad %uint %sum
         %s2 = OpIAdd %uint %s1 %i1
               OpStore %sum %s2
               OpBranch %next
       %next = OpLabel
         %i2 = OpLoad %uint %i
         %i3 = OpIAdd %uint %i2 %uint_1
               OpStore %i %i3
               OpBranch %head
       %exit = OpLabel
         %s3 = OpLoad %uint %sum
               OpStore %q %s3
    """
    + END
)

# A switch of two cases inside the single one leaves the loop too, so its flag is still needed.
NESTED = (
    MAIN
    + "%i = OpVariable %local Function %uint_0\n"
    + _element("p", 0)
    + _element("q", 1)
    + """
      %limit = OpLoad %uint %p
               OpBranch %head
       %head = OpLabel
               OpLoopMerge %exit %next None
               OpBranch %body
       %body = OpLabel
               OpSelectionMerge %next None
               OpSwitch %uint_0 %case
       %case = OpLabel
         %i1 = OpLoad %uint %i
               OpSelectionMerge %after None
               OpSwitch %i1 %other 3 %three
      %three = OpLabel
               OpBranch %exit
      %other = OpLabel
               OpBranch %after
      %after = OpLabel
         %i2 = OpIAdd %uint %i1 %uint_1
               OpStore %i %i2
               OpBranch %next
       %next = OpLabel
         %i3 = OpLoad %uint %i
       %more = OpULessThan %bool %i3 %limit
               OpBranchConditional %more %head %exit
       %exit = OpLabel
         %i4 = OpLoad %uint %i
               OpStore %q %i4
    """
    + END
)

# uint pick(uint x) { if (x < 2) return 7; if (x < 4) return 3; return x; }
EARLY = (
    """
       %pick = OpFunction %uint None %pick_fn
          %x = OpFunctionParameter %uint
      %start = OpLabel
     %result = OpVariable %local Function
               OpSelectionMerge %done None
               OpSwitch %uint_0 %case
       %case = OpLabel
      %small = OpULessThan %bool %x %uint_2
               OpSelectionMerge %big None
               OpBranchConditional %small %first %big
      %first = OpLabel
               OpStore %result %uint_7
               OpBranch %done
        %big = OpLabel
     %medium = OpULessThan %bool %x %uint_4
               OpSelectionMerge %large None
               OpBranchConditional %medium %second %large
     %second = OpLabel
               OpStore %result %uint_3
               OpBranch %done
      %large = OpLabel
               OpStore %result %x
               OpBranch %done
       %done = OpLabel
      %value = OpLoad %uint %result
               OpReturnValue %value
               OpFunctionEnd
    """
    + MAIN
    + _element("p", 0)
    + _element("q", 1)
    + "%in = OpLoad %uint %p\n%out = OpFunctionCall %uint %pick %in\nOpStore %q %out\n"
    + END
)


@pytest.mark.parametrize("target", ["vulkan", "opengl", "directx", "wgsl"])
@pytest.mark.parametrize("limit,expected", [(0, 0), (2, 1), (5, 8)])
def test_a_loop_body_with_early_exits(tmp_path, target, limit, expected):
    words = _run(tmp_path, LOOP, [limit, 9], target, types=TYPES)
    assert words == [limit, expected]


@pytest.mark.parametrize("limit,expected", [(2, 2), (3, 3), (7, 3)])
def test_a_switch_inside_the_body_leaves_the_loop(tmp_path, limit, expected):
    words = _run(tmp_path, NESTED, [limit, 9], types=TYPES)
    assert words == [limit, expected]


@pytest.mark.parametrize("target", ["vulkan", "directx"])
@pytest.mark.parametrize("value,expected", [(1, 7), (3, 3), (5, 5)])
def test_a_function_with_early_returns(tmp_path, target, value, expected):
    types = TYPES + "%pick_fn = OpTypeFunction %uint %uint"
    words = _run(tmp_path, EARLY, [value, 0], target, types=types)
    assert words == [value, expected]


def test_no_switch_is_left(tmp_path):
    for index, (body, types) in enumerate(
        ((LOOP, ""), (EARLY, "%pick_fn = OpTypeFunction %uint %uint"))
    ):
        head = HEAD.format(names="", types=TYPES + types, capabilities="")
        folder = tmp_path / str(index)
        folder.mkdir()
        code = _translate(folder, head + body, "directx", ".spvasm")
        assert "switch" not in code, code
        assert "leave_" not in code, code
