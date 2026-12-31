"""CUDA's and HIP's scalar intrinsics on other targets: the words that programs compute on Mesa's Vulkan driver.

The expected words come from Python's arithmetic, or from the definitions in ROCm's ``amd_device_functions.h``.
"""

from __future__ import annotations

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic
from tests.test_translator.test_memory_views import _results

TARGETS = ("directx", "opengl", "slang", "vulkan")


def _longs(*values):
    return [w for v in values for w in ((v & 0xFFFFFFFF), (v >> 32) & 0xFFFFFFFF)]


@pytest.mark.parametrize("target", TARGETS)
def test_minimums_take_the_type_their_name_gives(tmp_path, target):
    source = """__global__ void run(int* i, unsigned* u, long long* l) {
  u[0] = umin(i[0], i[1]); u[1] = umax(i[0], i[1]);
  l[0] = llmin(i[0], i[1]); l[1] = llmax(i[0], i[1]); l[2] = llabs(l[2]); l[3] = labs(i[0]);
  l[4] = (long long)ullmin(l[4], 9); l[5] = (long long)ullmax(l[4], l[0]);
}"""
    _, u, long_ = _results(
        tmp_path,
        target,
        source,
        ".cu",
        [[0xFFFFFFFE, 5], [0, 0], _longs(0, 0, -(1 << 40), 0, -1, 0)],
    )
    assert u == [5, 0xFFFFFFFE]
    assert long_ == _longs(-2, 5, 1 << 40, 2, 9, -2)


def _search(mask, base, offset, bits):
    """``__fns32`` and ``__fns64`` as ROCm's header writes them."""
    every = (1 << bits) - 1
    mask &= every
    if offset == 0:
        mask, offset, negative = mask & (1 << base), 1, False
    else:
        negative = offset < 0
        if negative:
            mask = int(f"{mask:0{bits}b}"[::-1], 2)
            base, offset = bits - 1 - base, -offset
    places = [n for n in range(base, bits) if mask >> n & 1]
    if len(places) < offset:
        return 0xFFFFFFFF
    place = places[offset - 1]
    return bits - 1 - place if negative else place


@pytest.mark.parametrize("target", TARGETS)
def test_hip_bit_fields_and_searches(tmp_path, target):
    source = """__global__ void run(const unsigned long long* m, const int* a, unsigned long long* w, unsigned* u, int* i) {
  w[0] = __bitinsert_u64(m[0], m[1], 36, 9); w[1] = __bitextract_u64(m[0], 30, 7);
  w[2] = __bitinsert_u64(m[0], m[1], 5, 0); w[3] = __bitextract_u64(m[0], 5, 0);
  u[0] = __bitinsert_u32(a[0], a[1], 4, 8); u[1] = __bitinsert_u32(a[0], a[1], 40, 3);
  for (int n = 0; n < 8; n++) { i[2 * n] = __fns32(m[0], a[2 * n + 2], a[2 * n + 3]); i[2 * n + 1] = __fns64(m[0], a[2 * n + 2], a[2 * n + 3]); }
}"""
    m = [0xF0F1_2345_8000_00F3, 0x1234_5678_9ABC_DEF1]
    searches = [(0, 1), (0, 5), (3, 2), (31, -1), (31, -9), (4, 0), (3, 0), (20, -3)]
    a = [0x12345678, 0xFFFFFFA5] + [n & 0xFFFFFFFF for pair in searches for n in pair]
    _, _, w, u, i = _results(
        tmp_path,
        target,
        source,
        ".hip",
        [_longs(*m), a, [0] * 8, [0] * 2, [0] * 16],
    )

    def insert(value, field, start, bits):
        mask = (1 << bits) - 1
        return value & ~(mask << start) | (field & mask) << start

    assert w == _longs(insert(*m, 36, 9), m[0] >> 30 & 127, m[0], 0)
    assert u == [insert(a[0], a[1], 4, 8), insert(a[0], a[1], 8, 3)]
    assert i == [
        _search(m[0], base, offset, bits)
        for base, offset in searches
        for bits in (32, 64)
    ]


@pytest.mark.parametrize("target", TARGETS)
def test_hip_lane_masks_and_permutes(tmp_path, target):
    source = """__global__ void run(int* o) {
  int lane = (int)__lane_id(); int at = 8 * lane;
  o[at] = (int)__lanemask_lt(); o[at + 1] = (int)__lanemask_eq(); o[at + 2] = (int)__lanemask_gt();
  o[at + 3] = (int)__mbcnt_hi(~0u, __mbcnt_lo(0x5u, 7u));
  o[at + 4] = __hip_ds_bpermute(4 * (3 - lane), 100 + lane);
  o[at + 5] = __hip_ds_permute(lane < 2 ? 4 : 12, 200 + lane);
  o[at + 6] = (int)__hip_ds_bpermutef(4, 1.0f + lane); o[at + 7] = (int)__ballot64(lane != 2);
}"""
    path = tmp_path / "source.hip"
    path.write_text(source)
    text = crosstl.translate(str(path), backend="cgl")
    # Four invocations share one subgroup of Mesa's driver, whose subgroups have four or more lanes.
    text = text.replace("@host_workgroup_size", "@workgroup_size(4, 1, 1)")
    (o,) = _results(tmp_path, target, text, ".cgl", [[0] * 32])
    rows = [o[8 * lane : 8 * lane + 8] for lane in range(4)]
    assert [row[:3] for row in rows] == [
        [0, 1, 14],
        [1, 2, 12],
        [3, 4, 8],
        [7, 8, 0],
    ]
    assert [row[3] for row in rows] == [7, 8, 8, 9]
    assert [row[4] for row in rows] == [103, 102, 101, 100]
    assert [row[5] for row in rows] == [0, 201, 0, 203]
    assert [row[6] for row in rows] == [2, 2, 2, 2]
    assert [row[7] for row in rows] == [11] * 4


@pytest.mark.parametrize("target", ["directx", "metal", "slang"])
def test_unknown_functions_are_refused(tmp_path, target):
    """A name with two underscores that no target knows was copied into HLSL, MSL and Slang."""
    path = tmp_path / "source.hip"
    path.write_text("__global__ void run(int* i) { i[0] = __smid(); }")
    with pytest.raises(TranslationDiagnostic, match="call to '?__smid"):
        crosstl.translate(str(path), backend=target)


@pytest.mark.parametrize("target", TARGETS)
def test_hip_adds_to_a_float_without_a_result(tmp_path, target):
    source = "__global__ void run(float* values) { CALL(&values[1], values[0]); }"
    codes = []
    for name in ("atomicAdd", "atomicAddNoRet"):
        path = tmp_path / f"{name}.hip"
        path.write_text(source.replace("CALL", name))
        codes.append(crosstl.translate(str(path), backend=target, format_output=False))
    assert codes[0] == codes[1]
