"""Mojo's standard-library and MAX GPU functions, SIMD methods and helper parameters imported into CrossGL.

The expected forms were compared with Mojo itself: a program that applies each ``std.bit`` and ``std.math`` function
to zero, extreme and negative operands gives the same bits natively and imported, on GLSL, HLSL and SPIR-V.
"""

from __future__ import annotations

import pytest

import crosstl
from crosstl.backend.import_refusals import MojoImportRefused

_HEADER = """from max.gpu import global_idx, block_dim, lane_id, warp_id, WARP_SIZE
from max.gpu.memory import AddressSpace
from max.gpu.primitives import block, warp
from max.gpu.primitives.warp import sum as warp_total
from max.gpu.sync import *
from std.atomic import Atomic, Ordering, fence
from std.bit import *
from std.math import *
from std.memory import stack_allocation

"""


def _import(tmp_path, body, prelude=""):
    path = tmp_path / "kernel.mojo"
    path.write_text(
        _HEADER
        + prelude
        + "def probe(fin: UnsafePointer[Float32, MutAnyOrigin], iin: UnsafePointer[Int32, MutAnyOrigin], "
        + "outp: UnsafePointer[Int32, MutAnyOrigin]):\n"
        + "    var i: Int = global_idx.x\n"
        + "    var a: Int32 = iin[i]\n    var u: UInt32 = UInt32(a)\n    var x: Float32 = fin[i]\n"
        + "    var v = SIMD[DType.int32, 2](a, 3)\n    var m = v.lt(5)\n"
        + "".join(f"    {line}\n" for line in body.splitlines())
    )
    return crosstl.translate(str(path), backend="cgl", format_output=False)


def _onward(tmp_path, crossgl, backend):
    path = tmp_path / "imported.cgl"
    path.write_text(crossgl)
    return crosstl.translate(str(path), backend=backend)


@pytest.mark.parametrize(
    ("source", "crossgl"),
    [
        ("pop_count(a)", "bitCount(a)"),
        ("bit_reverse(a)", "bitfieldReverse(a)"),
        ("bit_not(a)", "(~a)"),
        ("bit_width(a)", "(findMSB(a) + 1)"),
        ("count_leading_zeros(a)", "(31 - findMSB(uint(a)))"),
        ("count_leading_zeros(u)", "uint((31 - findMSB(u)))"),
        ("count_leading_zeros(v)[0]", "(ivec2(31) - findMSB(uvec2(v)))[0]"),
        ("count_trailing_zeros(u)", "uint(bitCount(~u & (u - 1u)))"),
        ("log2_floor(a)", "findMSB(max(a, 0))"),
        ("log2_ceil(a)", "(findMSB((max(a, 1) - 1)) + 1)"),
        ("next_power_of_two(a)", "(1 << (findMSB((max(a, 1) - 1)) + 1))"),
        ("prev_power_of_two(a)", "((a > 0) ? (1 << findMSB(a)) : 0)"),
        ("rotate_bits_left[shift=3](u)", "((u << 3u) | (u >> 29u))"),
        ("rotate_bits_right[shift=3](u)", "((u << 29u) | (u >> 3u))"),
        ("rotate_bits_left[shift=32](u)", "= u;"),
        ("mulwide(a, a)", "(int64_t(a) * int64_t(a))"),
        ("recip(x)", "(1.0 / x)"),
        ("ceildiv(x, 2.0)", "ceil(x / 2.0)"),
        ("divmod(x, 2.0)[0]", "divmodQuotient(x, float(2.0))"),
        ("divmod(x, 2.0)[1]", "divmodRemainder(x, float(2.0))"),
        ("divmod(u, 7)[1]", "(u % 7)"),
        ("align_down(u, 16)", "((u / 16) * 16)"),
        ("inf[dtype=DType.float32]()", "uintBitsToFloat(0x7F800000u)"),
        (
            "iota[dtype=DType.int32, width=2](a)",
            "ivec2((int(a) + int(0)), (int(a) + int(1)))",
        ),
    ],
)
def test_bit_and_math_functions(tmp_path, source, crossgl):
    imported = _import(tmp_path, f"var r = {source}\noutp[i] = Int32(1)")
    assert crossgl in imported


def test_scalb_preserves_vector_and_named_operands(tmp_path):
    imported = _import(
        tmp_path,
        "var p = SIMD[DType.float32, 2](x, 1.5)\n"
        "var q = scalb(p, p)\n"
        "var r = scalb(arg1=2.0, arg0=x)\n"
        "outp[i] = Int32(q[0] + r)",
    )
    assert "scalb(p, p)" in imported
    assert "scalb(x, float(2.0))" in imported
    mojo = _onward(tmp_path, imported, "mojo")
    assert "scalb(p, p)" in mojo
    assert "scalb(x, Float32(2.0))" in mojo


def test_float_divmod_projects_once_and_keeps_vector_and_named_operands(tmp_path):
    imported = _import(
        tmp_path,
        "var p = SIMD[DType.float32, 2](x, 1.5)\n"
        "var q = divmod(p, p)[0]\n"
        "var r = divmod(denominator=2.0, numerator=read_value(x))[1]\n"
        "outp[i] = Int32(q[0] + r)",
        "def read_value(v: Float32) -> Float32:\n    return v\n\n",
    )
    assert "divmodQuotient(p, p)" in imported
    assert "divmodRemainder(read_value(x), float(2.0))" in imported
    assert imported.count("read_value(x)") == 1
    mojo = _onward(tmp_path, imported, "mojo")
    assert "divmod(p, p)[0]" in mojo
    assert "divmod(read_value(x), Float32(2.0))[1]" in mojo


def test_two_divmod_calls_cannot_be_reordered(tmp_path):
    with pytest.raises(MojoImportRefused, match="evaluation order"):
        _import(
            tmp_path,
            "var q = divmod(next_value(x), next_value(x))[0]\noutp[i] = Int32(q)",
            "def next_value(v: Float32) -> Float32:\n    return v\n\n",
        )


@pytest.mark.parametrize(
    "operands",
    [
        "x, advance(x)",
        "advance(x), x",
        "denominator=x, numerator=advance(x)",
    ],
)
def test_divmod_cannot_move_a_read_across_a_call_that_mutates_it(tmp_path, operands):
    with pytest.raises(MojoImportRefused, match="evaluation order"):
        _import(
            tmp_path,
            f"var r = divmod({operands})[1]\noutp[i] = Int32(r)",
            "def advance(mut v: Float32) -> Float32:\n    v += 1.0\n    return v\n\n",
        )


def test_a_program_function_cannot_capture_a_divmod_projection(tmp_path):
    with pytest.raises(MojoImportRefused, match="hides a divmod projection"):
        _import(
            tmp_path,
            "outp[i] = Int32(divmod(x, x)[0])",
            "def divmodQuotient(v: Float32) -> Float32:\n    return v\n\n",
        )


def test_signed_floor_division_corrects_the_truncated_quotient(tmp_path):
    imported = _import(
        tmp_path, "outp[i] = divmod(a, 3)[0] + divmod(a, 3)[1] + divmod(3, a)[0]"
    )
    assert "((3 / a) - ((((3 % a) != 0) && ((3 < 0) != (a < 0))) ? 1 : 0))" in imported
    assert "((a / 3) - (((a % 3) < 0) ? 1 : 0))" in imported
    assert "((a % 3) + (((a % 3) < 0) ? 3 : 0))" in imported


@pytest.mark.parametrize(
    ("source", "crossgl"),
    [
        ("v.cast[DType.float32]()", "vec2(v)"),
        ("x.cast[DType.int32]()", "int(x)"),
        ("v.lt(SIMD[DType.int32, 2](1, 2))", "lessThan(v, ivec2(1, 2))"),
        ("v.ge(4)", "greaterThanEqual(v, ivec2(4))"),
        ("a.ne(4)", "(a != 4)"),
        ("m.reduce_and()", "all(m)"),
        ("(~m).reduce_or()", "any(not(m))"),
        ("m.eq(m)", "equal(m, m)"),
        ("v.reduce_add()", "(v.x + v.y)"),
        ("v.reduce_max()", "max(v.x, v.y)"),
        ("m.select(v, 0)", "mix(ivec2(0), v, m)"),
        ("a.lt(3).select(a, 3)", "((a < 3) ? a : 3)"),
        ("x.fma(2.0, 1.0)", "fma(x, 2.0, 1.0)"),
        ("v == v", "all(equal(v, v))"),
        ("v != v", "any(notEqual(v, v))"),
    ],
)
def test_simd_methods(tmp_path, source, crossgl):
    assert crossgl in _import(tmp_path, f"var r = {source}\noutp[i] = Int32(1)")


@pytest.mark.parametrize(
    ("source", "crossgl"),
    [
        ("lane_id()", "WaveGetLaneIndex()"),
        ("warp_id()", "gl_SubgroupID"),
        ("WARP_SIZE", "WaveGetLaneCount()"),
        ("warp.sum(x)", "WaveActiveSum(x)"),
        ("warp.sum(v)", "WaveActiveSum((v.x + v.y))"),
        ("warp_total(x)", "WaveActiveSum(x)"),
        ("warp.lane_group_max[num_lanes=8](x)", "WaveClusteredMax(x, 8u)"),
        ("warp.lane_group_min[num_lanes=WARP_SIZE](x)", "WaveActiveMin(x)"),
        ("warp.prefix_sum(x)", "WavePrefixInclusiveSum(x)"),
        ("warp.prefix_sum[exclusive=True](x)", "WavePrefixSum(x)"),
        ("warp.reduce[shuffle=warp.shuffle_xor](x, largest)", "WaveActiveMax(x)"),
        ("warp.broadcast(x)", "WaveReadLaneAt(x, 0u)"),
        (
            "warp.shuffle_up(x, 2)",
            "WaveReadLaneAt(x, ((WaveGetLaneIndex() >= 2u) ? (WaveGetLaneIndex() - 2u) : WaveGetLaneIndex()))",
        ),
        ("warp.vote[ret_type=DType.uint32](x > 0.0)", "WaveActiveBallot((x > 0.0)).x"),
        (
            "warp.match_any[mask_type=DType.uint32](x)",
            "WaveMatch(floatBitsToUint(x)).x",
        ),
    ],
)
def test_warp_functions(tmp_path, source, crossgl):
    prelude = (
        "def largest[dtype: DType, width: SIMDLength](p: SIMD[dtype, width], q: SIMD[dtype, width])"
        " -> SIMD[dtype, width]:\n    return max(p, q)\n\n"
    )
    imported = _import(tmp_path, f"var r = {source}\noutp[i] = Int32(1)", prelude)
    assert crossgl in imported
    assert "largest" not in imported


@pytest.mark.parametrize("name", ["sm_id", "processor"])
def test_sm_id_reads_the_nvidia_multiprocessor_index(tmp_path, name):
    alias = "" if name == "sm_id" else f" as {name}"
    imported = _import(
        tmp_path,
        f"var current: Int = {name}()\noutp[i] = Int32(current - 1)",
        f"from max.gpu import sm_id{alias}\n\n",
    )
    assert "int current = int(gl_SMIDNV);" in imported
    assert "sm_id()" in _onward(tmp_path, imported, "mojo")


def test_a_local_sm_id_is_not_a_register_read(tmp_path):
    imported = _import(
        tmp_path,
        "outp[i] = sm_id()",
        "def sm_id() -> Int32:\n    return 7\n\n",
    )
    assert "outp[i] = sm_id();" in imported
    assert "gl_SMIDNV" not in imported


def test_warp_match_all_compares_ballots_at_the_requested_mask_width(tmp_path):
    prelude = (
        "def mojo_match_all(u: UInt32) -> UInt32:\n    return u\n\n"
        "def advance(mut x: Float32) -> Float32:\n    x += 1.0\n    return x\n\n"
    )
    body = (
        "var r = warp.match_all[mask_type=DType.uint32](advance(x))\n"
        "var s = warp.match_all[mask_type=DType.uint32](a)\n"
        "outp[i] = Int32(r | s | mojo_match_all(u))"
    )
    imported = _import(tmp_path, body, prelude)
    assert imported.count("advance(x)") == 1
    assert "mojo_match_all_(uint(floatBitsToUint(advance(x))))" in imported
    assert "mojo_match_all_(uint(a))" in imported
    assert "mojo_match_all(u)" in imported
    # For a wave64 with only bit 47 disagreeing, both low words are all ones.
    # A whole-wave equality check would incorrectly return zero.
    assert imported.count("uint mojo_match_all_(uint bits)") == 1
    assert "WaveReadLaneFirst(bits)" in imported
    assert "WaveActiveBallot(bits == first).x" in imported
    assert "WaveActiveBallot(true).x" in imported
    assert "matched == active ? active : 0u" in imported
    assert "WaveActiveAllEqual" not in imported


@pytest.mark.parametrize("parameters", ["", "[mask_type=DType.uint64]"])
def test_warp_match_all_does_not_narrow_an_unknown_or_wide_mask(tmp_path, parameters):
    with pytest.raises(MojoImportRefused, match="mask_type is not DType.uint32"):
        _import(tmp_path, f"outp[i] = Int32(warp.match_all{parameters}(x))")


def test_a_local_cannot_capture_the_warp_match_helper(tmp_path):
    imported = _import(
        tmp_path,
        "var mojo_match_all = a\n"
        "var r = warp.match_all[mask_type=DType.uint32](u)\n"
        "outp[i] = Int32(r) + mojo_match_all",
    )
    assert "uint mojo_match_all_(uint bits)" in imported
    assert "mojo_match_all_(uint(u))" in imported


def test_a_user_function_cannot_capture_a_warp_match_ballot(tmp_path):
    with pytest.raises(MojoImportRefused, match="hides a lane operation"):
        _import(
            tmp_path,
            "outp[i] = Int32(warp.match_all[mask_type=DType.uint32](x))",
            "def WaveActiveBallot(x: Bool) -> UInt32:\n    return UInt32(x)\n\n",
        )


@pytest.mark.parametrize(
    ("statement", "crossgl"),
    [
        ("syncwarp()", "subgroupBarrier();"),
        ("fence()", "memoryBarrier();"),
        ("s_waitcnt_barrier()", "barrier();"),
        (
            "Atomic.max[ordering=Ordering.RELAXED](outp + i, a)",
            "atomicMax(outp[i], a);",
        ),
        (
            "_ = Atomic.fetch_add[ordering=Ordering.RELAXED](outp + 2, a)",
            "atomicAdd(outp[2], a);",
        ),
        (
            "Atomic.store[ordering=Ordering.RELAXED](outp, a)",
            "atomicStore(outp[0], a);",
        ),
        (
            "_ = Atomic.fetch_sub[ordering=Ordering.RELAXED]((outp + i).bitcast[Atomic[Int32]]()[], a)",
            "atomicSub(outp[i], a);",
        ),
    ],
)
def test_synchronization_and_atomic_statements(tmp_path, statement, crossgl):
    imported = _import(tmp_path, statement)
    assert crossgl in imported
    assert "_ =" not in imported


def test_a_sequentially_consistent_atomic_is_ordered_by_barriers(tmp_path):
    imported = " ".join(
        _import(
            tmp_path, "var old = Atomic.fetch_add(outp + i, a)\noutp[0] = old"
        ).split()
    )
    assert (
        "memoryBarrier(); int old = atomicAdd(outp[i], a); memoryBarrier();" in imported
    )


def test_compare_exchange_updates_its_expected_argument(tmp_path):
    order = "[success_ordering=Ordering.RELAXED, failure_ordering=Ordering.RELAXED]"
    imported = " ".join(
        _import(
            tmp_path,
            f"_ = Atomic.compare_exchange{order}(outp + i, a, 20)\n"
            f"var done = Atomic.compare_exchange{order}(outp + i, a, 30)\n"
            "outp[0] = a if done else 0",
        ).split()
    )
    assert "a = atomicCompareExchange(outp[i], a, 20);" in imported
    assert (
        "int mojo_exchanged_1 = atomicCompareExchange(outp[i], a, 30); "
        "bool done = (mojo_exchanged_1 == a); a = mojo_exchanged_1;" in imported
    )


def test_a_range_loops_variable_is_an_integer(tmp_path):
    body = "var n: Int32 = 0\nfor k in range(4):\n    n += Int32(pop_count(k))\noutp[i] = n"
    assert "bitCount(k)" in _import(tmp_path, body)


def test_a_scheduling_hint_leaves_no_statement(tmp_path):
    imported = _import(tmp_path, "schedule_barrier()\noutp[i] = 0")
    assert "schedule" not in imported
    assert ";;" not in imported


def test_helpers_take_pointers_and_generic_values(tmp_path):
    prelude = (
        "def scale(p: UnsafePointer[Int32, MutAnyOrigin], k: Int32):\n    p[] = p[] * k\n\n"
        "def first(t: UnsafePointer[Int32, MutUntrackedOrigin, address_space=AddressSpace.SHARED]) -> Int32:\n"
        "    return t[0]\n\n"
        "def twice(w: SIMD) -> type_of(w):\n    return w + w\n\n"
        "def total[dtype: DType, width: SIMDLength](p: SIMD[dtype, width], q: SIMD[dtype, width])"
        " -> SIMD[dtype, width]:\n    return p + q\n\n"
    )
    body = (
        "var tile = stack_allocation[2, Int32, address_space=AddressSpace.SHARED]()\n"
        "tile[0] = a\nscale(outp + i, 3)\n"
        "outp[i] = first(tile) + twice(a) + twice(v)[1] + total(a, a)"
    )
    imported = _import(tmp_path, body, prelude)
    assert "void scale(ptr<int> p, int k)" in imported
    assert "p[0] = (p[0] * k);" in imported
    assert "int first(threadgroup int* t)" in imported
    assert "generic<T> T twice(T w)" in imported
    assert "generic<T> T total(T p, T q)" in imported
    for backend in ("cuda", "opengl"):
        assert "SIMD" not in _onward(tmp_path, imported, backend)


@pytest.mark.parametrize(
    ("source", "reason"),
    [
        ("scalb(Float64(x), Float64(x))", "Float32 values only"),
        ("sm_id(1)", "takes no arguments"),
        ("block.sum[block_size=n](x)", "no literal number"),
        ("pop_count(a.cast[DType.int64]())", "take 32-bit integers"),
        ("ceildiv(unknown(), unknown())", "not known"),
        ("byte_swap(helper(a))", "operand twice"),
        ("warp.lane_group_sum[num_lanes=8, stride=2](x)", "not consecutive"),
        ("warp.reduce[shuffle=warp.shuffle_xor](x, helper)", "'helper' is not"),
        ("divmod(x, 2.0)", "returns a Tuple"),
        ("Atomic.fetch_add(outp + i, a) + 1", "part of an expression"),
        ("Atomic.load(UnsafePointer(to=a))", "not an element of a buffer"),
    ],
)
def test_calls_without_a_crossgl_form_are_refused(tmp_path, source, reason):
    prelude = "def helper(k: Int32) -> Int32:\n    return k\n\n"
    with pytest.raises(MojoImportRefused, match=reason):
        _import(tmp_path, f"var r = {source}\noutp[i] = Int32(1)", prelude)


def test_a_function_of_the_program_wins_over_a_library_name(tmp_path):
    prelude = "def pop_count(k: Int32) -> Int32:\n    return k + 1\n\n"
    imported = _import(tmp_path, "outp[i] = pop_count(a)", prelude)
    assert "outp[i] = pop_count(a);" in imported


def test_a_method_of_the_programs_own_structure_is_not_a_simd_method(tmp_path):
    prelude = (
        "@fieldwise_init\nstruct Pair(Copyable, Movable):\n    var p: Int32\n    var q: Int32\n\n"
        "    def lt(self, k: Int32) -> Int32:\n        return self.p + k\n\n"
    )
    code = _import(tmp_path, "var s = Pair(a, a)\noutp[i] = s.lt(3)", prelude)
    assert "outp[i] = Pair_lt(s, 3);" in code
