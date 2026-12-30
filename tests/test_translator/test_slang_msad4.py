"""Slang's own msad4 and the distinct Direct3D operation on the same words."""

import pytest

import crosstl
from crosstl.translator.semantics.hlsl_intrinsic_helpers import PREFIX
from tests.kernel_value_helpers import run_code

KERNEL = """StructuredBuffer<uint> a : register(t0);
RWStructuredBuffer<uint> o : register(u1);
[numthreads(1, 1, 1)]
void main() {
    uint4 sums = msad4(a[0], uint2(a[1], a[2]), uint4(1, 2, 3, 4));
    for (int i = 0; i < 4; i++) o[i] = sums[i];
}
"""


def emit(tmp_path, source):
    path = tmp_path / f"kernel.{source}"
    code = KERNEL
    if source == "cgl":
        original = tmp_path / "original.slang"
        original.write_text(code, encoding="utf-8")
        code = crosstl.translate(str(original), backend="cgl", format_output=False)
    path.write_text(code, encoding="utf-8")
    return crosstl.translate(str(path), backend="slang", format_output=False)


@pytest.mark.parametrize("source", ["slang", "cgl"])
def test_slang_msad4_keeps_the_native_call(tmp_path, source):
    code = emit(tmp_path, source)
    assert "msad4(" in code
    assert PREFIX + "msad4" not in code


@pytest.mark.parametrize("words", [[1, 2, 3], [0x00020304, 0x05060708, 0x01010101]])
def test_slang_and_hlsl_msad4_results(tmp_path, words):
    def run(code):
        buffers = [("I", words), ("I", [0] * 4)]
        return run_code(tmp_path, "slang", code, buffers, 1)[1]

    native = run(KERNEL)
    for source in ("slang", "cgl"):
        assert run(emit(tmp_path, source)) == native

    # Direct3D skips zero reference bytes in each of four overlapping windows.
    reference = words[0].to_bytes(4, "little")
    data = b"".join(word.to_bytes(4, "little") for word in words[1:])
    expected = [
        i + 1 + sum(abs(r - s) for r, s in zip(reference, data[i:]) if r)
        for i in range(4)
    ]
    assert run(emit(tmp_path, "hlsl")) == expected
