"""Both sides of each comparison and the ties must be observable."""

from dataclasses import replace

import numpy as np
import pytest

from tests.conformance import runner
from tools.coverage import (
    execution,
    lowering,
    probes,
    scalar_operators,
    validators,
    webgl,
)
from tools.coverage.model import Result, Signature, Type

from .construct_grammar import construct_feature


@pytest.fixture(scope="module")
def healthy_controls():
    # A feature can have several mutations of the same original program.
    # Keep only a successful original-vs-original result, local to this worker.
    return {}


def _flags(name, samples):
    s = samples - 8
    if name == "signed-comparison":
        return s < 3, s >= -2, s == 4, s != 0
    if name == "unsigned-comparison":
        u = s.astype(np.uint32)
        return u < 4, u >= 0x80000000, u > 5, u <= 2
    f = s.astype(np.float32) * 0.5
    return f < 0.5, f >= 1.0, f == 1.5, f != -2.0


@pytest.mark.parametrize(
    "name,thresholds",
    [
        ("signed-comparison", (3, -2, 4, 0)),
        ("unsigned-comparison", (4, -(1 << 31), 5, 2)),
        ("float-comparison", (1, 2, 3, -4)),
    ],
)
def test_every_threshold_is_hit_without_changing_any_expected_mask(name, thresholds):
    feature = construct_feature("hlsl", name)
    data = execution.probe_inputs(feature, "iin")
    count = execution.THREADS
    before = execution.inputs("iin")[:count]
    samples = data[:count]
    assert set(thresholds).issubset(samples.astype(np.int64) - 8)
    flags = np.asarray(_flags(name, samples))
    assert np.all(flags.any(axis=1)) and np.all((~flags).any(axis=1))
    np.testing.assert_array_equal(flags, _flags(name, before))
    if name == "float-comparison":
        np.testing.assert_array_equal(flags[0], (before - 8) * 0.5 < 0.25)
    words, operation, active, _ = scalar_operators.reference(
        name, data, count, execution.WORDS, execution._UNWRITTEN
    )
    assert operation == name and active == count
    expected = np.dot([1, 2, 4, 8], flags).astype(np.float32)
    np.testing.assert_array_equal(words[:count], expected.view(np.uint32))
    assert len(words) == count * execution.WORDS
    assert np.all(words[count:] == execution._UNWRITTEN)


def test_boolean_vector_conversions_keep_the_original_masks_and_both_signs():
    name = "bool-vector-conversion"
    feature = construct_feature("hlsl", name)
    assert scalar_operators.accepts(feature)
    assert not scalar_operators.accepts(replace(feature, category="operator"))
    count = execution.THREADS
    old = execution.inputs("iin")
    values = execution.probe_inputs(feature, "fin")
    indices = execution.probe_inputs(feature, "iin")
    np.testing.assert_array_equal(values, execution.inputs("fin"))
    assert np.flatnonzero(old != indices).tolist() == [3, 4]
    assert indices[3:5].tolist() == [-4, -(1 << 31)]

    def states(inputs):
        return {(k, v < 0, v == 0, v > 1) for k, v in zip(inputs[:count], values)}

    assert states(old) < states(indices)

    # Packing six separate bits retains both zero components and the
    # true component. Compute this independently from the arithmetic sum.
    def packed(f, k):
        flags = [bool(f), False, bool(k), False, f > 1.0, True]
        return sum(1 << i for i, bit in enumerate(flags) if bit)

    original = [packed(f, k) for f, k in zip(values[:count], old)]
    expected = scalar_operators.expected(name, (values, indices), count)
    np.testing.assert_array_equal(expected.view(np.float32), original)
    assert set(original) == {33, 37, 49, 53}
    for i in (3, 4):
        changed = expected.copy()
        changed[i] ^= 1
        assert f"word {i}," in scalar_operators.mismatch(
            name, (values, indices), changed, count
        )
    ramp = np.arange(16, dtype=np.int32)
    scalar_operators.seed(name, ramp, count)
    np.testing.assert_array_equal(ramp, np.arange(16))


def test_vector_comparison_keeps_every_mask_and_both_input_arrays():
    name = "vector-comparison"
    feature = construct_feature("hlsl", name)
    f, k = (execution.inputs(key) for key in ("fin", "iin"))
    count = execution.THREADS
    less, low = f[:count] < 0, k[:count] < 8
    masks = (
        less.astype(int) + 2 * (less | low) + 4 * (less & low) + 8 * (k[:count] == 4)
    )
    assert set(masks) == {0, 2, 3, 7, 10, 15}
    for key, values in (("fin", f), ("iin", k)):
        np.testing.assert_array_equal(execution.probe_inputs(feature, key), values)
        np.testing.assert_array_equal(execution.direct_inputs(name, key), values)
    np.testing.assert_array_equal(
        scalar_operators.expected(name, (f, k), count).view(np.float32), masks
    )
    # All 59 lanes with unequal second components used to hide
    # damage to the first. The remaining five exercise all(eq).
    assert np.count_nonzero(k[:count] != 4) == 59
    for i in range(count):
        changed = masks.astype(np.float32)
        changed[i] += 16 if k[i] != 4 else -8
        mismatch = scalar_operators.mismatch(
            name, (f, k), changed.view(np.uint32), count
        )
        assert f"word {i}," in mismatch


def test_boolean_logic_preserves_every_combination_and_both_input_arrays():
    name = "bool-vector-logic"
    feature = construct_feature("hlsl", name)
    assert scalar_operators.accepts(feature)
    assert not scalar_operators.accepts(replace(feature, category="type"))
    data = tuple(execution.inputs(k) for k in ("fin", "iin"))
    for k, array in zip(("fin", "iin"), data):
        np.testing.assert_array_equal(execution.probe_inputs(feature, k), array)
        np.testing.assert_array_equal(execution.direct_inputs(name, k), array)
    # Rows correspond to a negative and a nonnegative float. Columns
    # are the even and odd index cases below and above the threshold.
    table = {True: (54, 114, 12, 80), False: (51, 119, 17, 77)}
    states = [(f < 0, 2 * int(k > 2) + k % 2) for f, k in zip(*data)]
    count = execution.THREADS
    assert len(set(states[:count])) == 8
    expected = [table[negative][j] for negative, j in states[:count]]
    words = scalar_operators.expected(name, data, count)
    np.testing.assert_array_equal(words.view(np.float32), expected)
    assert not scalar_operators.mismatch(name, data, words, count)
    for index in range(count):
        corrupted = words.copy()
        corrupted[index] ^= 1
        assert f"word {index}," in scalar_operators.mismatch(
            name, data, corrupted, count
        )

    def receipt(f, k):
        result, _, active, rule = scalar_operators.reference(
            name,
            (f, k),
            count,
            execution.WORDS,
            execution._UNWRITTEN,
            native=("source", "module"),
        )
        assert active == count
        np.testing.assert_array_equal(result[:active], words)
        assert np.all(result[active:] == execution._UNWRITTEN)
        return rule

    f, k = data
    floats = f.copy()
    floats[0] *= 2
    indices = k.copy()
    indices[0] -= 2
    # Both uploads and their padding distinguish native proofs, even
    # if the active comparisons and all their expected masks coincide.
    tail = k.copy()
    tail[-1] ^= 2
    assert (
        len(
            {
                receipt(f, k),
                receipt(floats, k),
                receipt(f, indices),
                receipt(floats, indices),
                receipt(f, tail),
            }
        )
        == 5
    )


def test_integer_vector_ties_preserve_every_distinct_operand_and_mask():
    name = "integer-vector-comparison"
    feature = construct_feature("hlsl", name)
    old = execution.inputs("iin")
    data = execution.probe_inputs(feature, "iin")
    count = execution.THREADS
    assert set(old[:count]) <= set(data[:count]) == set(range(16))
    changes = np.flatnonzero(old != data)
    np.testing.assert_array_equal(changes, [3, 4])
    np.testing.assert_array_equal(data[changes], [3, 5])
    np.testing.assert_array_equal(data[count:], old[count:])
    np.testing.assert_array_equal(execution.direct_inputs(name, "iin"), data)
    ramp = np.arange(16, dtype=np.int32)
    direct = ramp.copy()
    scalar_operators.seed(name, direct, len(direct))
    np.testing.assert_array_equal(direct, ramp)
    original = np.asarray(webgl.scalar_results("operator")[name][::4])
    # lt.y and all(eq) are always true. all(ne) and the four new flags
    # are always false. The lower eight bits retain the original mask.
    expected = [
        115,
        115,
        115,
        51,
        118,
        118,
        126,
        126,
        126,
        126,
        110,
        110,
        110,
        110,
        110,
        110,
    ]
    np.testing.assert_array_equal(original, expected)
    for samples in (old[:count], data[:count], ramp):
        words = scalar_operators.expected(name, samples, len(samples))
        np.testing.assert_array_equal(words.view(np.float32), original[samples])


def test_no_input_changes_for_other_resources_or_nonmatching_probes():
    feature = construct_feature("glsl", "unsigned-comparison")
    for buffer in ("fin", "uin"):
        np.testing.assert_array_equal(
            execution.probe_inputs(feature, buffer), execution.inputs(buffer)
        )
    for changes in (
        dict(category="function"),
        dict(stage="fragment"),
        dict(signature=Signature(Type("bool"), ())),
        dict(target="vulkan"),
        dict(name="integer-division"),
    ):
        altered = replace(feature, **changes)
        assert not scalar_operators.accepts(altered)
        np.testing.assert_array_equal(
            execution.probe_inputs(altered, "iin"), execution.inputs("iin")
        )


def test_reference_fingerprint_requires_the_same_shader_inputs_and_expected_words(
    monkeypatch,
):
    data = execution.inputs("iin")

    def rule(source="source", module="module", inputs=data):
        return scalar_operators.reference(
            "signed-comparison",
            inputs,
            execution.THREADS,
            execution.WORDS,
            execution._UNWRITTEN,
            native=(source, module),
        )[-1]

    original = rule()
    assert rule() == original
    assert rule("changed") != original
    assert rule(module="changed") != original
    assert rule("sourcem", "odule") != original
    # An unused word changes the upload but not the expected predicates.
    changed = data.copy()
    changed[-1] += 1
    assert rule(inputs=changed) != original
    expected = scalar_operators.expected("signed-comparison", data, execution.THREADS)
    expected[-1] ^= 1
    monkeypatch.setattr(scalar_operators, "expected", lambda *_: expected)
    assert rule() != original


@pytest.mark.parametrize("language", ["glsl", "hlsl", "rust", "mojo", "wgsl"])
def test_comparison_constant_is_reachable_in_both_directions(language):
    feature = construct_feature(language, "float-comparison")
    for dialect in (language, "crossgl"):
        source = probes.build(feature, dialect).source
        assert "f < 0.5" in source


@pytest.mark.parametrize(
    "name",
    [
        "chained-assignment",
        "integer-literal-limits",
        "vector-shift",
        "vector-bitwise",
        "unsigned-vector-arithmetic",
        "non-square-matrix",
        "array-copy",
        "diagonal-matrix",
        "matrix-array",
        "matrix-from-vectors",
        "matrix-indexing",
        "vector-compound-assignment",
    ],
)
def test_exact_summary_keeps_the_original_result_on_every_input(name):
    feature = construct_feature("hlsl", name)
    assert scalar_operators.accepts(feature)
    other = "operator" if feature.category == "type" else "type"
    assert not scalar_operators.accepts(replace(feature, category=other))
    samples = execution.inputs("iin")
    np.testing.assert_array_equal(execution.probe_inputs(feature, "iin"), samples)
    np.testing.assert_array_equal(execution.direct_inputs(name, "iin"), samples)
    ramp = np.arange(16, dtype=np.int32)
    values = scalar_operators.expected(name, ramp, 16).view(np.float32)
    np.testing.assert_array_equal(
        values, webgl.scalar_results(feature.category)[name][::4]
    )
    # The first 64 words are the original weighted sum. No new output blocks.
    words, _, count, _ = scalar_operators.reference(
        name, samples, execution.THREADS, execution.WORDS, execution._UNWRITTEN
    )
    assert count == execution.THREADS
    np.testing.assert_array_equal(
        words[:count].view(np.float32), values[samples[:count]]
    )
    assert np.all(words[count:] == execution._UNWRITTEN)


@pytest.mark.parametrize(
    "name,old,new",
    [
        # The first row in HLSL corresponds to the formerly unread elements.
        ("matrix-vector-product", "(1.0, fin[i]));", "(1.0, fin[i])); v.x = 0.0;"),
        (
            "matrix-vector-product",
            "(1.0, fin[i]));",
            "(1.0, fin[i])); v.x = asfloat(asuint(v.x) ^ 1u);",
        ),
        ("diagonal-matrix", " + d;", " + d; e[0][1] = 1.0;"),
        ("diagonal-matrix", " + d;", " + d; e[0][0] = asfloat(asuint(e[0][0]) ^ 1u);"),
        # Adding w and then subtracting twice w after doubling can cancel.
        *[
            (
                "vector-compound-assignment",
                "v += w;",
                f"v += w; v.{lane} = asfloat(asuint(v.{lane}) ^ 1u);",
            )
            for lane in "xyzw"
        ],
        # The last component of the second column used to go unread.
        ("matrix-from-vectors", "float2(1.0, 3.0)", "float2(1.0, 0.0)"),
        (
            "matrix-from-vectors",
            "float2(1.0, 3.0)",
            "float2(1.0, 3.0000002384185791015625)",
        ),
        # Check the copy before b[0] is overwritten, and both untouched middle elements.
        ("array-copy", "first = b[0]", "first = b[1]"),
        ("array-copy", "b[0] = 9.0;", "b[1] = b[0]; b[0] = 9.0;"),
        ("array-copy", "b[0] = 9.0;", "b[2] = b[3]; b[0] = 9.0;"),
        # The second row only contributes to v.y in the matrix-vector product.
        ("non-square-matrix", "float2 w", "v.y = 0.0; float2 w"),
        ("non-square-matrix", "float2 w", "v = v.xzz; float2 w"),
        ("non-square-matrix", "float2 w", "v.y = asfloat(0x41100001u); float2 w"),
        ("non-square-matrix", "float2 w", "v.z = 0.0; float2 w"),
        # None of these low-order changes can alter the shifted summaries.
        ("integer-literal-limits", "hi = 2147483647", "hi = 2147483646"),
        ("integer-literal-limits", "-2147483647 - 1", "-2147483646 - 1"),
        ("integer-literal-limits", "4294967295u", "4294967294u"),
        ("integer-literal-limits", "0x80000000u", "0x80000001u"),
        # Preserve the fifth literal's conversion to a negative integer.
        ("integer-literal-limits", "0xFFFFFFF0u", "0xFFFFFFF1u"),
        ("vector-comparison", "float r = 0.0;", "eq = eq.yx; float r = 0.0;"),
        ("vector-comparison", "all(eq)", "false"),
        # A positive-only test gives the same answers on every old upload.
        ("bool-vector-conversion", "(bool2)k", "k > 0"),
        # e.y alone is hidden by all(e) on 26 lanes. Another 10 hide
        # d.x behind any(d). Change a visible bit on the remaining lanes.
        (
            "bool-vector-logic",
            "float r = 0.0;",
            "if (!e.x && e.y) { e.y = false; } "
            "else if (d.y && d.x) { d.x = false; } "
            "else { n.x = !n.x; } float r = 0.0;",
        ),
        # One fault per lane. The first two conditions exercise both ties.
        # Other lanes test the hidden components or the true constants.
        (
            "integer-vector-comparison",
            "float r = 0.0;",
            "if (iin[i] == 3) { ne.x = true; } "
            "else if (iin[i] == 5) { gt.x = true; } "
            "else if (i < 10u) { gt.y = true; } "
            "else if (i < 20u) { ge.y = true; } "
            "else if (i < 30u) { le.y = true; } "
            "else if (i < 40u) { ne.y = true; } "
            "else if (i < 50u) { lt.y = false; } "
            "else if (i < 57u) { eq.x = false; } "
            "else { eq.y = false; } float r = 0.0;",
        ),
        # Cover all 53 masked bit positions individually, then change both
        # unsigned vectors, both signed component pairs and each retained field.
        (
            "vector-shift",
            "bool intact",
            "if (i < 29u) { v.y ^= 1u << i; } "
            "else if (i < 53u) { w.x ^= 256u << (i - 29u); } "
            "else if (i < 56u) { v.y ^= 1u; w.x ^= 512u; } "
            "else if (i < 58u) { l.x += 1; l.y -= 1; } "
            "else if (i < 60u) { r.x += 1; r.y += 1; } "
            "else if (i < 62u) { v.y ^= 536870912u; } "
            "else { w.x ^= 1u; } bool intact",
        ),
        # Check each omitted bit and both pairs of compensating changes on
        # disjoint lanes. Every lane must fail, including the low-bit control.
        (
            "vector-bitwise",
            "bool intact",
            "if (i < 32u) { e.y ^= 256u << (i % 4u); } "
            "else if (i < 44u) { c.x += 16; c.y -= 1; } "
            "else if (i < 56u) { d.x += 16; d.y -= 1; } "
            "else { e.y ^= 1u; } bool intact",
        ),
        # Changing the multiplier input can leave both divisions intact.
        ("unsigned-vector-arithmetic", "4294967295u", "4294967294u"),
        ("unsigned-vector-arithmetic", "uint2(4u, 3u)", "uint2(4u, 2u)"),
        ("unsigned-vector-arithmetic", "bool intact", "d.y ^= 1u; bool intact"),
        ("unsigned-vector-arithmetic", "bool intact", "d.y ^= 16777216u; bool intact"),
        # Reading only v.y == w.y missed both x components, matching y
        # corruption, and changes to j after the vector assignment.
        ("chained-assignment", "float2(1.0, float(j))", "float2(0.0, float(j))"),
        ("chained-assignment", "float(j)", "float(j + 1)"),
        (
            "chained-assignment",
            "bool stored",
            "v.x = asfloat(0x3f800001u); bool stored",
        ),
        ("chained-assignment", "bool stored", "w.x = 2.0; bool stored"),
        ("chained-assignment", "bool stored", "j += 1; bool stored"),
        ("chained-assignment", "bool stored", "w.y += 1.0; bool stored"),
        ("signed-comparison", "a < 3", "a <= 3"),
        # Bit one of masked was invisible after OR with the XOR result.
        ("bitwise-logic", "a & 6", "a & 4"),
        ("bitwise-logic", "a ^ 5", "(a ^ 5) & 255"),
        ("bitwise-logic", "~a", "~(a & 255)"),
        ("bitwise-logic", "masked | flipped", "masked ^ flipped"),
        # Neither a middle bit of c nor a common error in b and d affects
        # the original unsigned-negation summary.
        ("unsigned-negation", "-(a + 1u) + 5u", "(-(a + 1u) + 5u) ^ 16u"),
        ("unsigned-negation", "uint d = ~a + 1u", "b ^= 16u; uint d = (~a + 1u) ^ 16u"),
        ("unsigned-negation", "~a + 1u", "(~a + 1u) ^ 16u"),
        # None of these changed the conversion summary on any input.
        ("unsigned-float-conversion", "uint(big)", "(uint(big) ^ 1u)"),
        ("unsigned-float-conversion", "u + 2147483648u", "(u + 2147483648u) ^ 1u"),
        ("unsigned-float-conversion", "float(v)", "(float(v) + 256.0)"),
        # The summary still checks truncation of the fractional operand.
        ("unsigned-float-conversion", "2.75", "2.5"),
        ("unsigned-comparison", "a >= 2147483648u", "a > 2147483648u"),
        ("float-comparison", "f < 0.5", "f <= 0.5"),
        ("unsigned-division", "a / 3u", "uint(int(a) / 3)"),
        ("unsigned-division", "a % 5u", "uint(int(a) % 5)"),
        ("unsigned-division", "a / 3u", "((a / 3u) & 0x3fffffffu)"),
        ("unsigned-division", "uint(iin[i])", "(uint(iin[i]) & 255u)"),
        ("unsigned-shift", "a >> 28u", "8u"),
        ("unsigned-shift", "a >> 28u", "(a & 0xbfffffffu) >> 28u"),
        ("unsigned-shift", "uint(iin[i]) <<", "(uint(iin[i]) & 0xfffffu) <<"),
        # Both casts used to see only values between -8 and 7.
        (
            "signed-to-unsigned",
            "iin[i] - 8",
            "(((iin[i] - 8) + 32768) & 65535) - 32768",
        ),
        ("signed-to-unsigned", "int(a)", "((int(a & 65535u) ^ 32768) - 32768)"),
        ("integer-to-float", "float(uint(iin[i]))", "float(iin[i])"),
        (
            "integer-to-float",
            "float(uint(iin[i]))",
            "float(uint(iin[i]) & 0x7fffffffu)",
        ),
        ("integer-to-float", "float(a)", "float(uint(a))"),
        # Change only the low mantissa bit of the first upper-range result.
        (
            "integer-to-float",
            "float(uint(iin[i]))",
            "float(uint(iin[i]) - (iin[i] == -512 ? 256u : 0u))",
        ),
    ],
)
def test_hlsl_wrong_operator_requires_a_good_reference(
    monkeypatch, healthy_controls, name, old, new
):
    if not validators.available("spirv") or not lowering.can_lower("hlsl"):
        pytest.skip("requires DXC and SPIR-V tools")
    device = "vulkan-lavapipe"
    if not runner.select_runtimes(device, ["spirv"])["spirv"][0][1].available:
        pytest.skip("requires the software Vulkan device")
    monkeypatch.delenv(execution.executed.EXECUTIONS, raising=False)
    feature = construct_feature("hlsl", name)
    original = probes.build(feature, "hlsl").source
    altered = original.replace(old, new)
    assert original != altered
    cases = [
        Result(feature, "input", "supported", sources=(native, translated))
        for native in (original, altered)
        for translated in (original, altered)
    ]
    key = (device, feature, original)
    good = healthy_controls.get(key)
    # Always compile and dispatch every pair containing an altered shader.
    results, used = execution.run(
        cases if good is None else cases[1:], device, workers=1
    )
    assert used == [device]
    if good is not None:
        results = [good, *results]
    good, wrong, bad_reference, both_wrong = results
    assert good.runtime == wrong.runtime == device
    assert good.outcome == "supported" and wrong.outcome == "wrong"
    healthy_controls[key] = good
    for broken in (bad_reference, both_wrong):
        assert broken.outcome == "supported" and not broken.runtime
        assert "its native probe diverged from the expected output" in broken.unrun
        rule = {
            "array-copy": "array copies",
            "diagonal-matrix": "diagonal matrix sums",
            "vector-compound-assignment": "vector compound assignments",
            "matrix-from-vectors": "matrix columns",
            "matrix-vector-product": "matrix-vector products",
            "non-square-matrix": "rectangular matrix products",
            "bool-vector-conversion": "boolean vector conversions",
            "bool-vector-logic": "boolean vector logic",
            "vector-comparison": "floating vector comparisons",
            "integer-vector-comparison": "integer vector comparisons",
            "vector-shift": "shifted vector components",
            "vector-bitwise": "bitwise vector components",
            "unsigned-vector-arithmetic": "unsigned vector arithmetic",
            "integer-literal-limits": "integer literal boundaries",
            "chained-assignment": "chained assignments",
            "bitwise-logic": "bitwise intermediates",
            "unsigned-negation": "unsigned negations",
            "unsigned-float-conversion": "float and unsigned conversions",
            "unsigned-division": "unsigned quotient and remainder",
            "unsigned-shift": "unsigned shifts",
            "integer-to-float": "signed and unsigned integer conversions",
            "signed-to-unsigned": "signed and unsigned integer casts",
        }.get(name, "comparison mask")
        assert name in broken.unrun and rule in broken.unrun
        if name in ("unsigned-division", "bool-vector-conversion"):
            assert "word 3," in broken.unrun
    if name == "vector-comparison":
        differences = 5 if old == "all(eq)" else 59
        assert f"\n{differences} output words differ." in wrong.detail
    if name == "bool-vector-conversion":
        assert "\n2 output words differ." in wrong.detail
    if name in (
        "bool-vector-logic",
        "integer-vector-comparison",
        "vector-bitwise",
        "vector-shift",
    ):
        assert f"\n{execution.THREADS} output words differ." in wrong.detail
