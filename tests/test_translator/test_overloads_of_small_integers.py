"""Overloads for a small integer and for ``int``: arithmetic gives ``int``, a plain value keeps its type."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

TARGETS = [*(target for target in VALUE_TARGETS if target != "rust"), "metal"]

OVERLOADS = """
FUNCTION int chosen(float x) { return 1; }
FUNCTION int chosen(unsigned short x) { return 2; }
FUNCTION int chosen(int x) { return 3; }
FUNCTION int chosen(signed char x) { return 4; }
FUNCTION int chosen(unsigned int x) { return 5; }
"""
SOURCES = {
    ".cu": (
        "typedef unsigned short T;\ntypedef signed char Q;\nstruct S { US v; };\n"
        + OVERLOADS.replace("FUNCTION", "__device__")
        + """
__global__ void k(const unsigned short* us, const signed char* sc, const int* i, int* o) {
    US A = us[0], B = us[1]; SC C = sc[0], D = sc[1]; S s; s.v = A;
CALLS
}
"""
    ),
    ".metal": (
        "#include <metal_stdlib>\nusing namespace metal;\n"
        "typedef unsigned short T;\ntypedef char Q;\nstruct S { US v; };\n"
        + OVERLOADS.replace("FUNCTION ", "").replace("signed char", "char")
        + """
kernel void k(device const ushort* us [[buffer(0)]], device const char* sc [[buffer(1)]],
              device const int* i [[buffer(2)]], device int* o [[buffer(3)]]) {
    US A = us[0], B = us[1]; SC C = sc[0], D = sc[1]; S s; s.v = A;
CALLS
}
"""
    ),
}
# The overload that each argument calls. Metal's functions of two small integers return the small type, CUDA's int.
CALLS = {
    "A": 2,
    "A + B": 3,
    "-A": 3,
    "~A": 3,
    "A << 1": 3,
    "A & B": 3,
    "A * 2": 3,
    "(T)(A + B)": 2,
    "i[0] > 1 ? A : B": 2,
    "s.v": 2,
    "s.v * s.v": 3,
    "A++": 2,
    "B += A": 2,
    "C": 4,
    "C + D": 3,
    "-C": 3,
}
LIBRARY_CALLS = {
    ".cu": {"min(A, B)": 3, "abs(A)": 3, "max(C, D)": 3},
    ".metal": {"min(A, B)": 2, "abs(A)": 2, "max(C, D)": 4},
}


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("named", [False, True], ids=["plain", "typedef"])
@pytest.mark.parametrize("suffix", list(SOURCES))
def test_arithmetic_calls_the_int_overload(tmp_path, suffix, named, target):
    calls = {**CALLS, **LIBRARY_CALLS[suffix]}
    lines = "\n".join(
        f"    o[{index}] = chosen({argument});" for index, argument in enumerate(calls)
    )
    signed = "signed char" if suffix == ".cu" else "char"
    source = (
        SOURCES[suffix]
        .replace("US ", "T " if named else "unsigned short ")
        .replace("SC ", "Q " if named else f"{signed} ")
        .replace("CALLS", lines)
    )
    options = {"source_options": {"threadgroup_size": [1, 1, 1]}}
    if target == "metal":
        path = tmp_path / f"kernel{suffix}"
        path.write_text(source)
        source = crosstl.translate(str(path), "metal", format_output=False, **options)
        suffix, target = ".metal", "vulkan"
    if target != "slang":
        options["narrow_buffer_layout"] = "source"
    buffers = [("H", [3, 8]), ("b", [1, 2, 0, 0]), ("i", [2]), ("i", [0] * len(calls))]
    results = kernel_values(
        tmp_path,
        source,
        target,
        buffers,
        1,
        suffix=suffix,
        dx_layout=target == "directx",
        **options,
    )[3]
    assert dict(zip(calls, results)) == calls
