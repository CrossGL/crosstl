"""How far apart the two compilers of a translation matrix cell may round a result."""

import numpy as np
import pytest

from tools.coverage import execution, lowering
from tools.coverage.model import PAIR, Feature, Result

from .execution_cases import fake_harness


def module(element: str, *body: str) -> str:
    """A SPIR-V module that reads one float buffer and writes a buffer of ``element``."""
    return "\n".join(
        [
            "OpDecorate %fin Binding 0",
            "OpDecorate %outp Binding 1",
            "%float = OpTypeFloat 32",
            "%uint = OpTypeInt 32 0",
            "%v3float = OpTypeVector %float 3",
            "%mat3 = OpTypeMatrix %v3float 3",
            "%pair = OpTypeStruct %float %uint",
            "%read = OpTypeRuntimeArray %float",
            "%read_block = OpTypeStruct %read",
            "%read_pointer = OpTypePointer StorageBuffer %read_block",
            "%fin = OpVariable %read_pointer StorageBuffer",
            f"%written = OpTypeRuntimeArray {element}",
            "%written_block = OpTypeStruct %written",
            "%written_pointer = OpTypePointer StorageBuffer %written_block",
            "%outp = OpVariable %written_pointer StorageBuffer",
            *body,
        ]
    )


LENGTH = "%20 = OpExtInst %float %1 Length %19"
DOT = "%20 = OpDot %float %18 %19"
PRODUCT = "%20 = OpMatrixTimesVector %v3float %18 %19"
FLOOR = "%20 = OpExtInst %float %1 Floor %19"


@pytest.mark.parametrize("element", ["%float", "%v3float", "%mat3"])
def test_a_function_that_need_not_round_correctly_may_take_other_steps(element):
    # Either module may hold the instruction: rust-gpu expands glam's length, and glslang keeps GLSL's.
    plain = module(element, FLOOR)
    for inexact in (module(element, body) for body in (LENGTH, DOT, PRODUCT)):
        assert execution.rounding([inexact, plain]) == execution._ROUNDING
        assert execution.rounding([plain, inexact]) == execution._ROUNDING
    assert execution.rounding([plain, plain]) == 0.0


@pytest.mark.parametrize("element", ["%uint", "%pair"])
def test_a_probe_that_writes_integers_keeps_every_word(element):
    # 0x80000000 is the smallest int, not a negative zero.
    texts = [module(element, LENGTH)] * 2
    assert execution.rounding(texts) is None


@pytest.mark.parametrize("direction", ["input", PAIR])
@pytest.mark.parametrize("element", ["%uint", "%pair", "%v3float"])
def test_spirv_readback_uses_the_native_buffer_type(monkeypatch, direction, element):
    # The translation cannot relax the comparison by changing the type it writes.
    native = 'OpEntryPoint GLCompute %main "main"\n' + module(element, LENGTH)
    translated = native.replace(
        f"OpTypeRuntimeArray {element}", "OpTypeRuntimeArray %v3float"
    )
    # The fake compiler supplies assembly even on hosts without the GLSL toolchain.
    monkeypatch.setattr(lowering, "can_lower", lambda language: language == "glsl")
    monkeypatch.setattr(execution, "as_spirv", lambda language, source, **kw: source)
    probe = Result(
        Feature("spirv", "function", "probe", None),
        direction,
        "supported",
        sources=(native, translated),
        into="glsl" if direction == PAIR else "",
    )
    fake_harness(
        monkeypatch, "preserved", 0xFFFFFFFE, "vulkan-lavapipe", native_word=0xFFFFFFFF
    )
    [result], used = execution.run([probe])
    assert used == ["vulkan-lavapipe"]
    assert result.runtime == "vulkan-lavapipe"
    assert result.outcome == ("supported" if element == "%v3float" else "wrong")


def words(*values):
    return np.array(values, dtype=np.float32).view(np.uint32)


def test_rounded_floats_match_and_other_ones_do_not():
    native = words(8.44843006, 0.25770280, 0.0, np.nan, np.inf)
    rounded = words(8.44843102, 0.25770277, -0.0, np.nan, np.inf)
    assert "3 output words differ" in execution.difference(native, rounded)
    assert "2 output words differ" in execution.difference(native, rounded, within=0.0)
    assert execution.difference(native, rounded, within=execution._ROUNDING) == ""
    for word, value in ((0, 8.449), (1, 0.2578), (2, 0.0001), (3, 1.0), (4, 1e38)):
        other = rounded.copy()
        other[word] = words(value)[0]
        assert "1 output words differ" in execution.difference(
            native, other, within=execution._ROUNDING
        )


def test_a_word_only_one_probe_writes_is_no_rounding():
    # The harness fills the buffer with 0xa5a5a5a5, which is a float of -3e-16: a translation that leaves out the
    # padding of a three-component vector writes a result there.
    native = np.array([0xA5A5A5A5], dtype=np.uint32)
    for within in (0.0, execution._ROUNDING):
        assert "1 output words differ" in execution.difference(
            native, words(0.0), within=within
        )
        assert execution.difference(native, native, within=within) == ""
