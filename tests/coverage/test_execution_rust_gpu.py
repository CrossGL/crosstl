"""The exact words a translation of a Rust probe may write where rust-gpu computes another value than the function's
definition: i32's saturating_add_unsigned and saturating_sub_unsigned, whose overflow flag rust-gpu sets when the
unsigned operand is 0."""

import numpy as np
import pytest

from tools.coverage import execution, probes
from tools.coverage.model import Feature, Param, Result, Signature, Type

INT = Type("int")
UINT = Type("uint")
INT3 = Type("int", (3,))
UINT3 = Type("uint", (3,))
INT_MAX = np.iinfo(np.int32).max
INT_MIN = np.iinfo(np.int32).min


def method(name, result, *params, language="rust"):
    signature = Signature(result, tuple(Param(param) for param in params))
    return Feature(language, "function", name, signature)


ADD = method("IVec3::saturating_add_unsigned", INT3, INT3, UINT3)
SUB = method("IVec3::saturating_sub_unsigned", INT3, INT3, UINT3)


@pytest.mark.parametrize(
    "name, result",
    [("Float::classify", "FpCategory"), ("Float::integer_decode", "(u64, i16, i8)")],
)
def test_float_bit_probes_read_both_signs_and_all_exponent_boundaries(name, result):
    feature = method(name, Type.other(result), Type("float"))
    values = execution.probe_inputs(feature, "fin")
    assert values.dtype == np.float32
    positive, negative = values[:7], values[7:14]
    assert not np.signbit(positive).any() and np.signbit(negative).all()
    assert np.array_equal(negative, -positive, equal_nan=True)
    limits = np.finfo(np.float32)
    assert positive[0] == 0
    assert positive[1] == limits.smallest_subnormal
    assert positive[2] == np.nextafter(limits.tiny, np.float32(0))
    assert positive[3] == limits.tiny
    assert positive[4] == limits.max
    assert np.isposinf(positive[5]) and np.isnan(positive[6])
    ordinary = execution.inputs("fin")
    assert np.array_equal(values[14:], ordinary[14:])
    assert np.array_equal(
        execution.probe_inputs(feature, "iin"), execution.inputs("iin")
    )
    for other in (
        method("Float::abs", Type("float"), Type("float")),
        method(name, UINT, Type("float"), language="glsl"),
    ):
        assert np.array_equal(execution.probe_inputs(other, "fin"), ordinary)


@pytest.mark.parametrize("name", ["saturating_div", "wrapping_div"])
def test_integer_division_probes_never_trap_on_a_zero_divisor(name):
    feature = method(f"IVec3::{name}", INT3, INT3, INT3)
    source = probes.build(feature, "rust").source
    assert "let a1: IVec3 = IVec3::new(iin[i + 3], iin[i + 4], iin[i + 5]);" in source
    data = execution.probe_inputs(feature, "iin")
    assert all(data[i + j] != 0 for i in range(execution.THREADS) for j in (3, 4, 5))
    if name == "saturating_div":
        assert (data[0], data[3]) == (INT_MIN, -1)
        assert data[1] == 0
    assert np.array_equal(data, execution.probe_inputs(feature, "iin"))


def test_checked_integer_division_exercises_both_undefined_quotients():
    checked = method("IVec3::checked_div", Type.other("Option<IVec3>"), INT3, INT3)
    data = execution.probe_inputs(checked, "iin")
    assert 0 in data[3 : execution.THREADS + 5]
    assert (INT_MIN, -1) in set(zip(data, data[3:]))
    assert np.array_equal(data, execution.probe_inputs(checked, "iin"))
    assert np.array_equal(
        execution.inputs("iin"),
        execution.probe_inputs(
            method("IVec3::checked_div", INT3, INT3, INT3, language="slang"), "iin"
        ),
    )


def test_the_rust_probe_reads_both_operands_from_i_and_stores_a_4_vector():
    source = probes.build(ADD, "rust").source
    assert "let a0: IVec3 = IVec3::new(iin[i + 0], iin[i + 1], iin[i + 2]);" in source
    assert "let a1: UVec3 = UVec3::new(uin[i + 0], uin[i + 1], uin[i + 2]);" in source
    assert "outp: &mut [IVec4]" in source
    assert "outp[i] = r.extend(outp[i].w);" in source


@pytest.mark.parametrize(("feature", "sign"), [(ADD, 1), (SUB, -1)])
def test_the_exact_words_saturate_each_component_and_leave_the_padding(feature, sign):
    words = execution.saturations(feature)
    assert len(words) == 4 * execution.THREADS
    values = words.view(np.int32).reshape(execution.THREADS, 4)
    signed, unsigned = execution.inputs("iin"), execution.inputs("uin")
    for i in (0, 17, 63):
        for k in range(3):
            exact = int(signed[i + k]) + sign * int(unsigned[i + k])
            assert values[i, k] == min(max(exact, INT_MIN), INT_MAX)
        assert words[4 * i + 3] == execution._UNWRITTEN
    # The inputs hold zero operands, which is where rust-gpu's native probe writes another value.
    assert (unsigned[: execution.THREADS + 2] == 0).any()


def test_a_scalar_method_writes_one_word_per_invocation():
    scalar = method("i32::saturating_sub_unsigned", INT, INT, UINT)
    words = execution.saturations(scalar).view(np.int32)
    signed, unsigned = execution.inputs("iin"), execution.inputs("uin")
    assert len(words) == execution.THREADS
    assert words[5] == int(signed[5]) - int(unsigned[5])


def test_a_translation_may_write_the_exact_saturation_where_rust_gpu_overflows():
    exact = execution.saturations(ADD)
    translated = np.zeros(execution.THREADS * execution.WORDS, dtype=np.uint32)
    translated[: len(exact)] = exact
    # rust-gpu's native probe saturates every component whose unsigned operand is 0.
    native = translated.copy()
    unsigned = execution.inputs("uin")
    zero = np.zeros((execution.THREADS, 4), dtype=bool)
    elements = np.arange(execution.THREADS)[:, None] + np.arange(3)[None, :]
    zero[:, :3] = unsigned[elements] == 0
    native[: len(exact)][zero.reshape(-1)] = np.uint32(INT_MAX)
    assert execution.difference(native, translated).startswith(execution.DIVERGED)
    assert execution.difference(native, translated, exact) == ""
    # The native probe's own words still match, and any other word still differs.
    assert execution.difference(native, native, exact) == ""
    other = translated.copy()
    other[1] ^= 1
    assert "1 output words differ" in execution.difference(native, other, exact)


def test_only_a_rust_probe_lowered_to_spirv_has_exact_saturations():
    native = "%r = OpIAdd %v3int %a0 %a1"
    assert np.array_equal(
        execution.exact_words(SUB, "spirv", native), execution.saturations(SUB)
    )
    assert execution.exact_words(SUB, "hlsl", native) is None
    other = method("saturating_add_unsigned", INT3, INT3, UINT3, language="slang")
    assert execution.exact_words(other, "spirv", native) is None


@pytest.mark.parametrize(
    "feature",
    [
        # i32::saturating_add takes rust-gpu's saturating lowering, which is exact.
        method("IVec3::saturating_add", INT3, INT3, INT3),
        method("UVec3::saturating_add_signed", UINT3, UINT3, INT3),
        method("IVec3::saturating_add_unsigned", INT3, INT3, INT3),
        method("IVec3::saturating_add_unsigned", INT3, INT3, Type("uint", (2,))),
        method(
            "IVec3::saturating_add_unsigned",
            Type("int", (3, 3)),
            Type("int", (3, 3)),
            Type("uint", (3, 3)),
        ),
        Feature("rust", "function", "IVec3::saturating_sub_unsigned", None),
    ],
)
def test_other_rust_methods_must_write_the_native_probe_s_words(feature):
    assert execution.saturations(feature) is None
    assert execution.exact_words(feature, "spirv", "") is None


@pytest.mark.parametrize("name", ["cbrt", "powi"])
def test_negative_bases_require_the_real_result_even_if_rust_gpu_agrees(name):
    value = Type("float")
    params = (value, INT) if name == "powi" else (value,)
    feature = method(f"Float::{name}", value, *params)
    result = Result(feature, "output", "supported")
    expected = execution.exact_words(feature, "spirv", "")
    negatives = np.flatnonzero(
        execution.probe_inputs(feature, "fin")[: len(expected)] < 0
    )
    good = np.append(expected, np.uint32(0x12345678))
    native = good.copy()
    native.view(np.float32)[negatives] = np.nan
    record = {"outcome": "preserved", "runtime": "vulkan-lavapipe"}

    def judge(words):
        outputs = {"00000-native": native, "00000-translated": words}
        return execution._judge(
            result,
            record,
            record,
            outputs,
            False,
            "",
            True,
            expected,
            None,
            0,
            floating=True,
        )

    assert judge(good).outcome == "supported"
    for wrong in (np.nan, np.inf, 0.0):
        index = negatives[-1]
        native.view(np.float32)[index] = wrong
        copied = good.copy()
        copied[index] = native[index]
        bad = judge(copied)
        assert bad.outcome == "wrong"
        assert execution.failure(bad.detail) == execution.DIVERGED
        assert "GLSL.std.450 Pow" in bad.detail and f"word {index}" in bad.detail

    guard = good.copy()
    guard[-1] += np.uint32(1)
    assert judge(guard).outcome == "wrong"


def test_an_infinite_exact_value_does_not_give_a_finite_translation_infinite_tolerance():
    native = np.array([np.nan], np.float32).view(np.uint32)
    written = np.array([np.finfo(np.float32).max], np.float32).view(np.uint32)
    exact = np.array([np.inf], np.float32).view(np.uint32)
    assert execution.difference(native, written, exact, exact_within=1e-6)
    assert not execution.difference(native, exact, exact, exact_within=1e-6)


@pytest.mark.parametrize("name", ["cbrt", "exp_m1", "ln_1p", "powi"])
def test_a_translation_may_write_the_exact_value_of_a_function_rust_gpu_approximates(
    name,
):
    parameters = (Type("float"), INT) if name == "powi" else (Type("float"),)
    feature = method(f"Float::{name}", Type("float"), *parameters)
    exact = execution.exact_words(feature, "spirv", "")
    values = exact.view(np.float32)
    x = float(execution.inputs("fin")[1])
    power = float(execution.inputs("iin")[1])
    expected = {
        "cbrt": np.cbrt(x),
        "exp_m1": np.expm1(x),
        "ln_1p": np.log1p(x) if x >= -1 else np.nan,
        "powi": x**power,
    }[name]
    assert np.isclose(values[1], expected, rtol=1e-6, equal_nan=True)

    # rust-gpu's native probe writes NaN for a negative base, and another value where precision is lost.
    native = np.full(execution.THREADS * execution.WORDS, np.nan, np.float32)
    native = native.view(np.uint32)
    translated = native.copy()
    translated[: len(exact)] = exact
    finite = np.isfinite(values)
    translated[: len(exact)][finite] += 1
    assert execution.difference(native, translated, exact)
    assert execution.difference(native, translated, exact, None, 1e-6) == ""
    translated[: len(exact)][finite] += 100
    assert execution.difference(native, translated, exact, None, 1e-6)
    assert execution.functions(method(f"Vec3::{name}", INT3, INT3)) is None


def test_checked_word_comparison_rejects_false_none_and_different_nan_payloads():
    # Native rust-gpu can return None for a valid zero sum. The exact result is required, including the tag.
    pad = execution._UNWRITTEN
    native = np.array([0, 0, 0, 0, pad], dtype=np.uint32)
    exact = np.array([0, 0, 0, 1], dtype=np.uint32)
    correct = np.append(exact, np.uint32(pad))
    assert not execution.difference(native, correct, exact, checked_vector=True)
    assert "word 3" in execution.difference(native, native, exact, checked_vector=True)
    for i in range(len(correct)):
        corrupt = correct.copy()
        corrupt[i] ^= np.uint32(1)
        assert f"word {i}" in execution.difference(
            native, corrupt, exact, checked_vector=True
        )
    # -1 and -2 both encode float NaNs but remain different integer results.
    a, b = np.array([0xFFFFFFFF, 0xFFFFFFFE], dtype=np.uint32).reshape(2, 1)
    assert not execution.difference(a, b)
    assert "word 0" in execution.difference(a, b, checked_vector=True)


@pytest.mark.parametrize(
    "name, second, sign",
    [
        ("checked_add", INT3, 1),
        ("checked_sub", INT3, -1),
        ("checked_add_unsigned", UINT3, 1),
        ("checked_sub_unsigned", UINT3, -1),
    ],
)
def test_checked_sums_require_every_component_and_the_option_tag(name, second, sign):
    feature = method(f"IVec3::{name}", Type.other("Option<IVec3>"), INT3, second)
    words = execution.exact_words(feature, "spirv", "")
    signed = execution.probe_inputs(feature, "iin")
    other, start = (
        (signed, 3) if second == INT3 else (execution.probe_inputs(feature, "uin"), 0)
    )
    assert set(words[3::4]) == {0, 1}
    for i in range(execution.THREADS):
        exact = [
            int(signed[i + k]) + sign * int(other[i + start + k]) for k in range(3)
        ]
        valid = all(INT_MIN <= value <= INT_MAX for value in exact)
        expected = [*exact, 1] if valid else [0, 0, 0, 0]
        assert words[4 * i : 4 * i + 4].view(np.int32).tolist() == expected
    unsigned = method(f"UVec3::{name}", Type.other("Option<UVec3>"), UINT3, second)
    assert execution.exact_words(unsigned, "spirv", "") is None


@pytest.mark.parametrize("name", ["Vec3::normalize_and_length", "Vec3::try_normalize"])
def test_normalization_probes_include_ordinary_and_unrepresentable_lengths(name):
    result = "(Vec3, f32)" if name.endswith("_length") else "Option<Vec3>"
    feature = method(name, Type.other(result), Type("float", (3,)))
    values = execution.probe_inputs(feature, "fin")
    assert values.dtype == np.float32 and np.isfinite(values).all()
    with np.errstate(under="ignore", over="ignore"):
        sizes = [np.linalg.norm(values[i : i + 3]) for i in (0, 3, 5, 8)]
    assert sizes == [0, 5, 0, np.inf]
    assert values[7] != 0 and np.isfinite(values[10])
    ordinary = execution.inputs("fin")
    assert np.array_equal(values[13:], ordinary[13:])
    other = method("Vec3::normalize", Type("float", (3,)), Type("float", (3,)))
    assert np.array_equal(execution.probe_inputs(other, "fin"), ordinary)
