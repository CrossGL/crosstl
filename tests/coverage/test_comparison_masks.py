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


@pytest.mark.parametrize(
    "name", ("matrix-product", "vector-matrix-product", "matrix-compound-assignment")
)
def test_weighted_product_matches_direct_multiplication(name):
    n = execution.THREADS
    ramp = np.arange(n, dtype=np.int32) % 16
    for language in ("hlsl", "slang", "rust", "wgsl"):
        if language == "rust" and name == "vector-matrix-product":
            assert not scalar_operators.accepts(
                replace(construct_feature("hlsl", name), language=language)
            )
            continue
        feature = construct_feature(language, name)
        assert scalar_operators.accepts(feature)
        assert not scalar_operators.accepts(replace(feature, group=""))
        assert not scalar_operators.accepts(replace(feature, spelling="alternative"))
        assert scalar_operators.input_names(feature) == ("iin",)
        np.testing.assert_array_equal(
            execution.probe_inputs(feature, "iin"), execution.inputs("iin")
        )
    assert not scalar_operators.accepts(construct_feature("glsl", name))

    # Use the input matrices directly, independently of the host polynomial.
    expected = []
    for f in ramp:
        m = np.array([[f, 2], [1, 3]], dtype=np.float32)
        if name == "matrix-compound-assignment":
            other = np.array([[1, 0], [2, 1]], dtype=np.float32)
            final = (m @ other) * 2 - other
            vector = np.ones(2, dtype=np.float32) @ final
            fields = np.concatenate((final.T.flatten(), vector))
            weights = np.array([1, 16, 256, 4096, 65536, 1048576], dtype=np.float32)
            expected.append(fields @ weights)
            continue
        vector = np.array([1, f], dtype=np.float32)
        if name == "matrix-product":
            other = np.array([[1, 0.5], [f, 2]], dtype=np.float32)
            x, y = m @ other @ vector
        else:
            x, y = vector @ m
        expected.append(x + 2 * y)
    words, _, active, _ = scalar_operators.reference(
        name, ramp, n, execution.WORDS, execution._UNWRITTEN
    )
    assert active == n
    if name == "matrix-compound-assignment":
        assert max(expected) == 12_670_181
        assert 2**24 - max(expected) > execution._ROUNDING * 2**24
    else:
        assert max(expected) <= 504.5
    np.testing.assert_array_equal(
        words[:n], np.asarray(expected, dtype=np.float32).view(np.uint32)
    )
    assert np.all(words[n:] == execution._UNWRITTEN)


@pytest.mark.parametrize(
    "name",
    ("swizzle", "matrix-resize", "vector-scalar-product"),
)
def test_an_integer_input_cannot_stand_in_for_the_required_float(tmp_path, name):
    feature = construct_feature("hlsl", name)
    native = probes.build(construct_feature("hlsl", "matrix-negation"), "hlsl").source
    translated = probes.build(feature, "hlsl").source
    assert execution.input_buffers(native) == ("iin",)
    assert execution.input_buffers(translated) == ("fin",)
    row = Result(feature, "input", "supported", sources=(native, translated))
    assert execution._execute("hlsl", [(0, row)], {}, tmp_path, False) == (
        {},
        {0: f"the {name} probe needs a float input"},
    )


def test_vector_array_keeps_the_original_sum_and_both_input_buffers():
    name = "vector-array"
    count = execution.THREADS
    values, indices = (execution.inputs(key) for key in ("fin", "iin"))
    for language in ("hlsl", "slang", "rust", "wgsl"):
        feature = construct_feature(language, name)
        assert scalar_operators.accepts(feature, runtime="vulkan-lavapipe")
        assert not scalar_operators.accepts(feature, runtime="d3d12-warp")
        assert not scalar_operators.accepts(replace(feature, group=""))
        assert not scalar_operators.accepts(replace(feature, category="operator"))
        assert scalar_operators.input_names(feature) == ("fin", "iin")
        np.testing.assert_array_equal(execution.probe_inputs(feature, "fin"), values)
        np.testing.assert_array_equal(execution.probe_inputs(feature, "iin"), indices)
    assert not scalar_operators.accepts(construct_feature("glsl", name))

    lanes = np.arange(count)
    selected = indices[:count] % 3
    points = np.empty((count, 3, 2), dtype=np.float32)
    for slot in range(3):
        points[:, slot, 0] = values[:count] + slot
        points[:, slot, 1] = indices[:count] * slot
    points[lanes, selected, 1] += 100

    def packed():
        return (
            points[:, 0, 0]
            + points[:, 1, 1] * 10
            + points[:, 2, 0] * 1024
            + points[lanes, selected, 1]
        )

    old = packed()
    words, _, active, _ = scalar_operators.reference(
        name, (values, indices), count, execution.WORDS, execution._UNWRITTEN
    )
    np.testing.assert_array_equal(words[:count], old.view(np.uint32))
    assert active == count and np.all(words[count:] == execution._UNWRITTEN)
    assert max(abs(old)) < 8192 < 16777216 * (1 - execution._ROUNDING)

    # The first five mutations below are invisible in the old sum. With
    # index zero, moving the write to slot two also leaves the sum intact.
    assert selected[:6].tolist() == [1, 1, 2, 1, 1, 0] and indices[5] == 0
    points[0, 1, 0] = 0
    points[1, 1, 0] = points[1, 2, 0]
    points[2, 0, 1] += 1
    points[3, 2, 1] += 1
    points[4, 0, 1] += 2
    points[4, 2, 1] -= 2
    points[5, 0, 1] -= 100
    points[5, 2, 1] += 100
    selected[5] = 2
    np.testing.assert_array_equal(packed(), old)


def test_vector_unary_components_can_cancel_in_the_original_sum():
    name = "vector-unary-operators"
    count = execution.THREADS
    values, indices = (execution.inputs(key) for key in ("fin", "iin"))
    for language in ("hlsl", "slang", "rust", "wgsl"):
        feature = construct_feature(language, name)
        assert scalar_operators.accepts(feature, runtime="vulkan-lavapipe")
        assert not scalar_operators.accepts(feature, runtime="d3d12-warp")
        assert not scalar_operators.accepts(replace(feature, group=""))
        assert scalar_operators.input_names(feature) == ("fin", "iin")
        np.testing.assert_array_equal(execution.probe_inputs(feature, "fin"), values)
        np.testing.assert_array_equal(execution.probe_inputs(feature, "iin"), indices)
    assert not scalar_operators.accepts(construct_feature("glsl", name))

    n = -np.column_stack((values[:count], np.full(count, -2, np.float32)))
    a = np.column_stack((indices[:count], np.full(count, -3, np.int32)))
    b, c = -a, ~a

    def packed():
        # Fold the constant second components before adding the varying terms.
        y = n[:, 1] * 16 + b[:, 1] * 4096 + c[:, 1] * 1048576
        return (
            n[:, 0]
            + y.astype(np.float32)
            + b[:, 0].astype(np.float32) * 256
            + c[:, 0].astype(np.float32) * 65536
        )

    old = packed()
    words, _, active, _ = scalar_operators.reference(
        name, (values, indices), count, execution.WORDS, execution._UNWRITTEN
    )
    np.testing.assert_array_equal(words[:count], old.view(np.uint32))
    assert active == count and np.all(words[count:] == execution._UNWRITTEN)
    assert 16777216 - float(max(old)) > execution._ROUNDING * 16777216

    # Every component below changes. The paired errors and low floating
    # bits all disappear when the probe only stores its weighted sum.
    b[0, 0] += 256
    c[0, 0] -= 1
    n.view(np.uint32)[1, 0] ^= 1
    b[2, 0] += 16
    b[2, 1] -= 1
    n.view(np.uint32)[3, 1] ^= 1
    c[9, 0] += 16
    c[9, 1] -= 1
    np.testing.assert_array_equal(packed(), old)


def test_vector_scalar_arithmetic_preserves_each_rounded_sum():
    name = "vector-scalar-arithmetic"
    count = execution.THREADS
    values, indices = (execution.inputs(key) for key in ("fin", "iin"))
    for language in ("hlsl", "slang", "rust", "wgsl"):
        feature = construct_feature(language, name)
        assert scalar_operators.accepts(feature)
        assert not scalar_operators.accepts(replace(feature, group=""))
        assert not scalar_operators.accepts(replace(feature, spelling="other"))
        assert scalar_operators.input_names(feature) == ("fin", "iin")
        np.testing.assert_array_equal(execution.probe_inputs(feature, "fin"), values)
        np.testing.assert_array_equal(execution.probe_inputs(feature, "iin"), indices)
    assert not scalar_operators.accepts(construct_feature("glsl", name))

    s = (1 << (indices[:count] & 3)).astype(np.float32)
    v = np.column_stack((values[:count], s))
    a, c = 1 - v, v + 3
    b = 16 / np.column_stack((s, np.full_like(s, 2)))
    k = np.column_stack((indices[:count], np.full_like(indices[:count], 7)))
    e, g = 20 - k, 1 + k

    def packed():
        integers = e[:, 0] + g[:, 0] * 32 + e[:, 1] - g[:, 1]
        return (
            a[:, 0]
            + c[:, 0] * 2
            + (a[:, 1] + b[:, 0] * 8 + c[:, 1] * 256) * 4
            + integers.astype(np.float32) * np.float32(16384)
            + b[:, 1] * 0.5
        )

    old = packed()
    sentinel = 16777216
    assert sentinel - float(max(old)) > execution._ROUNDING * sentinel
    words, _, active, _ = scalar_operators.reference(
        name, (values, indices), count, execution.WORDS, execution._UNWRITTEN
    )
    assert active == count
    np.testing.assert_array_equal(words[:count], old.view(np.uint32))
    assert np.all(words[count:] == execution._UNWRITTEN)

    # All nine faults below reach a distinct component yet retain the old result.
    e[0, 0] += 32
    g[0, 0] -= 1
    a[1, 0] += 2
    c[1, 0] -= 1
    e[2, 1] += 1
    g[2, 1] += 1
    flipped = ((a, 0), (b, 0), (b, 1), (a, 1), (c, 0), (c, 1))
    for lane, (result, axis) in enumerate(flipped, 3):
        before = result[lane, axis]
        result.view(np.uint32)[lane, axis] ^= 1
        assert result[lane, axis] != before
    np.testing.assert_array_equal(packed(), old)

    # Adding all the weights in binary64 and rounding only once gives
    # 938503.4375. Each compiler rounds the intermediate addition first.
    boundary = (np.array([-3.5314557552337646], np.float32), np.array([0], np.int32))
    assert scalar_operators.expected(name, boundary, 1).view(np.float32)[0] == 938503.5


def test_both_scalar_products_retain_the_original_vector_sum():
    name = "vector-scalar-product"
    count = execution.THREADS
    values = execution.inputs("fin")
    for language in ("hlsl", "slang", "rust", "wgsl"):
        feature = construct_feature(language, name)
        assert scalar_operators.accepts(feature)
        assert scalar_operators.input_names(feature) == ("fin",)
        assert not scalar_operators.accepts(replace(feature, group=""))
        assert not scalar_operators.accepts(replace(feature, spelling="other"))
        np.testing.assert_array_equal(execution.probe_inputs(feature, "fin"), values)
    assert not scalar_operators.accepts(construct_feature("glsl", name))

    for ramp in (values[:count], np.linspace(-4, 4, count, dtype=np.float32)):
        v = np.column_stack((ramp, np.ones_like(ramp))) * np.float32(4)
        w = np.float32(0.5) * v
        original = w[:, 0] + w[:, 1]
        assert np.all((-6 <= original) & (original <= 10))
        assert 32 - max(original) > execution._ROUNDING * 64
        words, _, active, _ = scalar_operators.reference(
            name, ramp, count, execution.WORDS, execution._UNWRITTEN
        )
        assert active == count
        np.testing.assert_array_equal(words[:count], original.view(np.uint32))
        assert np.all(words[count:] == execution._UNWRITTEN)


def test_matrix_negation_keeps_the_five_term_sum():
    name = "matrix-negation"
    count = execution.THREADS
    ramp = np.arange(count, dtype=np.int32) % 16
    for language in ("hlsl", "slang", "rust", "wgsl"):
        feature = construct_feature(language, name)
        assert scalar_operators.accepts(feature)
        assert not scalar_operators.accepts(replace(feature, group=""))
        assert not scalar_operators.accepts(replace(feature, spelling="alternative"))
        assert scalar_operators.input_names(feature) == ("iin",)
        np.testing.assert_array_equal(
            execution.probe_inputs(feature, "iin"), execution.inputs("iin")
        )
    assert not scalar_operators.accepts(construct_feature("glsl", name))

    expected = []
    for f in ramp:
        m = np.array([[f, 1], [1, 3]], dtype=np.float32)
        n = -m
        p = -(m * 2) + n
        fields = np.array([n[0, 0], n[0, 1], n[1, 1], p[1, 1], p[0, 0]])
        expected.append(fields @ np.array([1, 16, 256, 4096, 65536], dtype=np.float32))
    words, _, active, _ = scalar_operators.reference(
        name, ramp, count, execution.WORDS, execution._UNWRITTEN
    )
    assert active == count and (min(expected), max(expected)) == (-2_986_783, -37_648)
    assert 2**22 - max(expected) > execution._ROUNDING * 2**22
    np.testing.assert_array_equal(words[:count], np.asarray(expected).view(np.uint32))
    assert np.all(words[count:] == execution._UNWRITTEN)


def test_resize_sum_keeps_the_original_terms_and_one_order_per_runtime():
    name = "matrix-resize"
    n = execution.THREADS
    values = execution.inputs("fin")
    for language in ("hlsl", "slang", "rust", "wgsl"):
        feature = construct_feature(language, name)
        assert scalar_operators.accepts(feature)
        assert not scalar_operators.accepts(replace(feature, group=""))
        assert not scalar_operators.accepts(replace(feature, spelling="alternative"))
        assert scalar_operators.input_names(feature) == ("fin",)
        np.testing.assert_array_equal(execution.probe_inputs(feature, "fin"), values)
    assert not scalar_operators.accepts(construct_feature("glsl", name))
    # Evaluate the original weighted terms in source order. The matrix
    # guards also read the other 22 entries.
    ordered = values[:n]
    for factor, weight in zip(
        (1, 3, 4, 8, 1, 0, 0, 8, 5, 1, 0, 0),
        (2, 4, 8, 16, 512, 1024, 2048, 4096, 8192, 65536, 131072, 262144),
    ):
        ordered = np.float32(ordered + np.float32(factor * weight))
    combined = np.float32(values[:n].astype(np.float64) + 139950)
    assert list(np.flatnonzero(ordered != combined)) == [
        6,
        11,
        18,
        26,
        33,
        37,
        40,
        44,
        51,
        56,
    ]
    for strict, want in ((False, combined), (True, ordered)):
        words, _, count, _ = scalar_operators.reference(
            name, values, n, execution.WORDS, execution._UNWRITTEN, ordered_adds=strict
        )
        assert count == n
        assert np.all(np.abs(want - 262144) > 122000)
        np.testing.assert_array_equal(words[:n], want.view(np.uint32))
        assert np.all(words[n:] == execution._UNWRITTEN)


def test_vector_conditional_retains_the_weighted_store_on_both_branches():
    name = "vector-conditional"
    value, index = (execution.inputs(key) for key in ("fin", "iin"))
    n = execution.THREADS
    choices = index[:n] > 7
    assert {7, 8} <= set(index[:n])
    assert choices[0] and not choices[3] and choices[26]
    a = np.column_stack((value[:n], np.ones(n, np.float32)))
    b = np.column_stack((np.full(n, 2, np.float32), value[:n] * 4))
    r = np.where(choices[:, None], a, b)

    def packed(v):
        return (16 * v[:, 0] + v[:, 1]).view(np.uint32)

    want = packed(r)
    assert np.max(np.abs(want.view(np.float32))) <= 65
    # The required device controls below would pass with only the old sum.
    for lane, which in ((26, 0), (0, 1), (3, 1)):
        altered = r.copy()
        altered.view(np.uint32)[lane, which] ^= 1
        assert altered[lane, which] != r[lane, which]
        np.testing.assert_array_equal(packed(altered), want)
    paired = r + np.array([0.0625, -1.0], np.float32)
    assert np.all(paired != r)
    np.testing.assert_array_equal(packed(paired), want)
    for language in ("hlsl", "slang", "rust", "wgsl"):
        feature = construct_feature(language, name)
        assert scalar_operators.accepts(feature)
        assert not scalar_operators.accepts(replace(feature, group=""))
        assert not scalar_operators.accepts(replace(feature, spelling="alternative"))
        assert scalar_operators.input_names(feature) == ("fin", "iin")
        for key, data in (("fin", value), ("iin", index)):
            np.testing.assert_array_equal(execution.probe_inputs(feature, key), data)
    words, _, count, _ = scalar_operators.reference(
        name, (value, index), n, execution.WORDS, execution._UNWRITTEN
    )
    assert count == n
    np.testing.assert_array_equal(words[:n], want)
    assert np.all(words[n:] == execution._UNWRITTEN)


def test_extended_swizzles_keep_the_original_sum_and_every_float_input():
    size = execution.THREADS
    data = execution.inputs("fin")
    active = data[:size]
    # Rebuild the two selections directly, including the sum of two constants.
    v = np.column_stack((active, np.ones(size), np.full(size, 2), np.full(size, 3)))
    reverse, pair = v[:, ::-1], v[:, :2]
    want = np.stack(
        (reverse[:, 0] + pair[:, 1], reverse[:, 3], 2 * pair[:, 0], -active)
    )
    assert np.all(want[0] == 4)
    assert np.unique(want).size == 1 + 3 * size
    assert np.all(np.abs(want) < 256)
    for language in ("hlsl", "slang", "rust", "wgsl"):
        f = construct_feature(language, "swizzle")
        assert scalar_operators.accepts(f)
        assert scalar_operators.input_names(f) == ("fin",)
        assert not scalar_operators.accepts(replace(f, group=""))
        assert not scalar_operators.accepts(replace(f, spelling="alternate"))
        np.testing.assert_array_equal(execution.probe_inputs(f, "fin"), data)
    for language in ("glsl", "gles", "spirv", "metal", "opencl", "webgl"):
        assert not scalar_operators.accepts(construct_feature(language, "swizzle"))
    words, _, count, _ = scalar_operators.reference(
        "swizzle", data, size, execution.WORDS, execution._UNWRITTEN
    )
    assert count == want.size
    np.testing.assert_array_equal(
        words[:count], want.astype(np.float32).ravel().view(np.uint32)
    )
    assert np.all(words[count:] == execution._UNWRITTEN)


def test_vector_truncation_keeps_the_original_sum_and_both_inputs():
    name = "vector-truncation"
    feature = construct_feature("hlsl", name)
    f, k = (execution.inputs(key) for key in ("fin", "iin"))
    for key, data in (("fin", f), ("iin", k)):
        np.testing.assert_array_equal(execution.probe_inputs(feature, key), data)
        np.testing.assert_array_equal(execution.direct_inputs(name, key), data)

    size = execution.THREADS
    values = f[:size]
    indices = k[:size]
    j = np.column_stack((indices, np.full(size, 5)))
    c = np.column_stack((indices * 2, np.full(size, 7)))
    sums = values + 2 * 4 + 3 * 16
    sums += (j @ [1, 16]) * 64
    sums += (c @ [1, 32]) * 8192
    assert np.all((0 < sums) & (sums < 4194304))
    expected = scalar_operators.expected(name, (f, k), size)
    np.testing.assert_array_equal(expected.view(np.float32), sums)


def test_vector_conversion_keeps_the_original_sum_and_both_inputs():
    name = "vector-conversion"
    feature = construct_feature("hlsl", name)
    f, k = (execution.inputs(key) for key in ("fin", "iin"))
    for key, data in (("fin", f), ("iin", k)):
        np.testing.assert_array_equal(execution.probe_inputs(feature, key), data)
        np.testing.assert_array_equal(execution.direct_inputs(name, key), data)

    size = execution.THREADS
    a = np.column_stack((k[:size], np.full(size, -5, np.int32)))
    u = a.astype(np.uint32)
    assert np.all(u[:, 0] == k[:size]) and np.all(u[:, 1] == 4294967291)
    assert np.all(u[:, 0] >> 28 == 0)
    t = np.trunc(np.column_stack((f[:size] * 4, np.full(size, -2.75))))
    w = (a != 0).astype(int)
    sums = (
        a @ [1, 16] + t @ [256, 4096] + (u[:, 1] >> 28) * 65536 + w @ [1048576, 2097152]
    )
    assert np.all((0 < sums) & (sums < 1 << 23))
    expected = scalar_operators.expected(name, (f, k), size)
    np.testing.assert_array_equal(expected.view(np.float32), sums)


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
    expected = scalar_operators.expected

    def changed_expected(name, inputs, threads, *, ordered_adds=False):
        words = expected(name, inputs, threads, ordered_adds=ordered_adds)
        words[-1] ^= 1
        return words

    monkeypatch.setattr(scalar_operators, "expected", changed_expected)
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
        # Each change leaves the weighted sum intact.
        (
            "vector-conditional",
            "7 ? a : b;",
            "7 ? a : b; if (i == 26u) { r.x = asfloat(asuint(r.x) ^ 1u); }",
        ),
        (
            "vector-conditional",
            "7 ? a : b;",
            "7 ? a : b; if (i == 0u || i == 3u) { r.y = asfloat(asuint(r.y) ^ 1u); }",
        ),
        ("vector-conditional", "7 ? a : b;", "7 ? a : b; r.x += 0.0625; r.y -= 1.0;"),
        # The sum stays 4 if x is lost, y and w are swapped or the reverse
        # selection loses the middle components. Observe each output block.
        ("swizzle", "fin[i], 1.0, 2.0, 3.0", "0.0, 1.0, 2.0, 3.0"),
        ("swizzle", "fin[i], 1.0, 2.0, 3.0", "fin[i], 3.0, 2.0, 1.0"),
        ("swizzle", "rev = v.wzyx;", "rev = v.wyzx;"),
        ("swizzle", "outp[i + 64u] = rev.w;", ""),
        ("swizzle", "outp[i + 128u] = 2.0 * duo.x;", ""),
        ("swizzle", "outp[i + 192u] = intact ? -v.x : 256.0;", ""),
        # Low-bit changes vanish in the sum, b.xy is unused, and a
        # simultaneous change to either pair can preserve the sum exactly.
        (
            "vector-truncation",
            "float r =",
            "if (i < 8u) { a.x = asfloat(asuint(a.x) ^ 1u); } "
            "else if (i < 16u) { a.y = asfloat(asuint(a.y) ^ 1u); } "
            "else if (i < 24u) { b.x += 1.0; } "
            "else if (i < 32u) { b.y = 0.0; } "
            "else if (i < 40u) { b.z = asfloat(asuint(b.z) ^ 1u); } "
            "else if (i < 52u) { j.x += 16; j.y -= 1; } "
            "else { c.x += 32.0; c.y -= 1.0; } float r =",
        ),
        ("vector-conversion", "uint2 h =", "u.x ^= 1u; uint2 h ="),
        ("vector-conversion", "uint2 h =", "u.y ^= 1u; uint2 h ="),
        ("vector-conversion", "float r =", "h.x ^= 1u; float r ="),
        ("vector-conversion", "float r =", "h.y ^= 1u; float r ="),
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
        # Each alteration leaves the original weighted matrix sum unchanged.
        (
            "matrix-resize",
            "float3x2 n =",
            "if (i == 26u) { a[0][0] = asfloat(asuint(a[0][0]) ^ 1u); } float3x2 n =",
        ),
        ("matrix-resize", "float3x2 n =", "b = transpose(b); float3x2 n ="),
        ("matrix-resize", "float3x2 n =", "c[1][3] = 1.0; float3x2 n ="),
        ("matrix-resize", "(float3x2)m;", "(float3x2)m; n[1][0] = 0.0;"),
        # The new row has the same dot product with (1, f). The
        # matrix product itself is wrong, even before weighting v.
        ("matrix-product", "1.0, 0.5, f, 2.0", "1.0 + f, -0.5, f, 2.0"),
        ("matrix-product", "outp[i] = v.x", "v.x += 2.0; v.y -= 1.0; outp[i] = v.x"),
        # This row changes both components except where f is zero.
        ("vector-matrix-product", "f, 2.0, 1.0, 3.0", "f, 2.0, 3.0, 2.0"),
        (
            "vector-matrix-product",
            "outp[i] = v.x",
            "if (i == 0u) { v.x = asfloat(asuint(v.x) ^ 1u); } "
            "if (i == 2u) { v.y = asfloat(asuint(v.y) ^ 1u); } outp[i] = v.x",
        ),
        # Independently flip one low bit per field. The first eight
        # fields no longer contribute to the weighted sum.
        pytest.param(
            "matrix-compound-assignment",
            "outp[i] = m[0][0]",
            "".join(
                f"if (i == {lane}u) {{ {field} = asfloat(asuint({field}) ^ 1u); }} "
                for lane, field in enumerate(
                    [
                        f"{matrix}[{row}][{col}]"
                        for matrix in "psm"
                        for row in range(2)
                        for col in range(2)
                    ]
                    + ["v.x", "v.y"]
                )
            )
            + "outp[i] = m[0][0]",
            id="compound-matrix-low-bits",
        ),
        # The changes cancel in both the matrix and vector terms.
        (
            "matrix-compound-assignment",
            "m -= n;",
            "m -= n; m[1][0] += 16.0; m[0][1] -= 1.0;",
        ),
        # Flip one low bit in each of eight components, then change each of
        # the three omitted entries and two pairs with cancelling errors.
        pytest.param(
            "matrix-negation",
            "outp[i] = n[0][0]",
            "".join(
                f"if (i == {lane}u) {{ {field} = asfloat(asuint({field}) ^ 1u); }} "
                for lane, field in enumerate(
                    f"{matrix}[{row}][{col}]"
                    for matrix in "np"
                    for row in range(2)
                    for col in range(2)
                )
            )
            + "if (i == 8u) n[1][0] += 1.0; "
            "if (i == 9u) p[0][1] += 1.0; "
            "if (i == 10u) p[1][0] += 1.0; "
            "if (i == 11u) { n[0][0] += 16.0; n[0][1] -= 1.0; } "
            "if (i == 12u) { p[1][1] += 16.0; p[0][0] -= 1.0; } "
            "if (i == 13u) p[0][0] += 1.0; "
            # A restored value and an equivalent expression stay correct.
            "if (i == 14u) { n[1][0] += 1.0; n[1][0] -= 1.0; } "
            "if (i == 15u) p[1][0] *= 1.0; outp[i] = n[0][0]",
            id="matrix-negation-components",
        ),
        # Equal sums can hide a swap, a single changed component or a
        # pair of compensating errors. Exercise v and w independently.
        pytest.param(
            "vector-scalar-product",
            "outp[i] = w.x + w.y;",
            "if (i == 0u) { w.x = asfloat(asuint(w.x) + 1u); "
            "w.y = asfloat(asuint(w.y) - 2u); } "
            "if (i == 1u) v = v.yx; "
            "if (i == 2u) w = w.yx; "
            "if (i == 3u) { v = v.yx; w = w.yx; } "
            "if (i == 4u) w.y = 0.0; "
            "if (i == 5u) w.y = asfloat(asuint(w.y) ^ 1u); "
            "if (i == 6u) w.x = asfloat(asuint(w.x) ^ 1u); "
            "if (i == 7u) v.x = asfloat(asuint(v.x) ^ 1u); "
            "if (i == 8u) v.y = asfloat(asuint(v.y) ^ 1u); "
            "if (i == 9u) { w = w.yx; w = w.yx; } "
            "if (i == 10u) w = v * 0.5; "
            "outp[i] = w.x + w.y;",
            id="vector-scalar-product-components",
        ),
        pytest.param(
            "vector-array",
            "pts[j].y = pts[j].y + 100.0;",
            "if (i == 5u) j = 2; pts[j].y = pts[j].y + 100.0; "
            "if (i == 0u) pts[1].x = 0.0; "
            "if (i == 1u) pts[1].x = pts[2].x; "
            "if (i == 2u) pts[0].y += 1.0; "
            "if (i == 3u) pts[2].y += 1.0; "
            "if (i == 4u) { pts[0].y += 2.0; pts[2].y -= 2.0; } "
            "if (i == 6u) pts[0].x = asfloat(asuint(pts[0].x) ^ 1u); "
            "if (i == 7u) pts[1].x = asfloat(asuint(pts[1].x) ^ 1u); "
            "if (i == 8u) pts[2].x = asfloat(asuint(pts[2].x) ^ 1u); "
            "if (i == 9u) pts[1].y += 1.0; "
            "if (i == 10u) pts[j].y += 1.0; "
            "if (i == 11u) { pts[0].y += 2.0; pts[0].y -= 2.0; } "
            "if (i == 12u) pts[1].x = 1.0 + fin[i];",
            id="vector-array-components",
        ),
        pytest.param(
            "vector-unary-operators",
            "int2 c = ~a;",
            "int2 c = ~a; "
            "if (i == 0u) { b.x += 256; c.x -= 1; } "
            "if (i == 1u) n.x = asfloat(asuint(n.x) ^ 1u); "
            "if (i == 2u) b.x += 1; "
            "if (i == 3u) c.x -= 1; "
            "if (i == 4u) n.x += 2.0; "
            "if (i == 5u) n.x = 0.0 - v.x; "
            "if (i == 6u) { b.x += 1; b.x -= 1; }",
            id="vector-unary-operator-components",
        ),
        pytest.param(
            "vector-scalar-arithmetic",
            "int2 g = 1 + k;",
            "int2 g = 1 + k; "
            "if (i == 0u) { e.x += 32; g.x -= 1; } "
            "if (i == 1u) { a.x += 2.0; c.x -= 1.0; } "
            "if (i == 2u) { e.y += 1; g.y += 1; } "
            "if (i == 3u) a.x = asfloat(asuint(a.x) ^ 1u); "
            "if (i == 4u) b.x = asfloat(asuint(b.x) ^ 1u); "
            "if (i == 5u) b.y = asfloat(asuint(b.y) ^ 1u); "
            "if (i == 6u) a.y = asfloat(asuint(a.y) ^ 1u); "
            "if (i == 7u) c.x = asfloat(asuint(c.x) ^ 1u); "
            "if (i == 8u) c.y = asfloat(asuint(c.y) ^ 1u); "
            "if (i == 9u) b.x *= 0.5; "
            "if (i == 10u) e.x += 1; "
            "if (i == 11u) { e.x += 1; e.x -= 1; } "
            "if (i == 12u) a.x = 1.0 - v.x;",
            id="vector-scalar-arithmetic-components",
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
            "vector-conversion": "numeric vector conversions",
            "swizzle": "swizzled vector components",
            "matrix-resize": "resized matrix components",
            "matrix-negation": "negated matrix components",
            "vector-scalar-product": "vector-scalar products",
            "vector-array": "vector array components",
            "vector-unary-operators": "vector unary components",
            "vector-scalar-arithmetic": "vector-scalar arithmetic",
            "matrix-compound-assignment": "compound matrix assignments",
            "matrix-product": "matrix products",
            "vector-matrix-product": "vector-matrix products",
            "vector-conditional": "selected vector components",
            "vector-truncation": "truncated vector components",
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
    if name == "vector-array":
        # One checked word per faulty lane. Restored and equivalent
        # components keep the original result.
        assert "\n11 output words differ." in wrong.detail
        for result in (bad_reference, both_wrong):
            assert "0x4b800000 at word 0," in result.unrun
    if name == "vector-unary-operators":
        # Cancelling integers, one low bit and three gross errors. The two
        # equivalent rewrites and all untouched lanes must still compare equal.
        assert "\n5 output words differ." in wrong.detail
        for result in (bad_reference, both_wrong):
            assert "0x4b800000 at word 0," in result.unrun
    if name == "vector-scalar-arithmetic":
        # Nine hidden errors, two errors the sum already reported and two
        # equivalent rewrites. The other 51 lanes must remain unchanged.
        assert "\n11 output words differ." in wrong.detail
        for result in (bad_reference, both_wrong):
            assert "0x4b800000 at word 0," in result.unrun
    if name == "vector-scalar-product":
        assert "\n9 output words differ." in wrong.detail
        for result in (bad_reference, both_wrong):
            assert "0x42000000 at word 0," in result.unrun
    if name == "matrix-negation":
        assert "\n14 output words differ." in wrong.detail
        for result in (bad_reference, both_wrong):
            assert "0x4a800000 at word 0," in result.unrun
    if name == "matrix-compound-assignment":
        changed = 14 if "asuint" in new else execution.THREADS
        assert f"\n{changed} output words differ." in wrong.detail
        for result in (bad_reference, both_wrong):
            assert "0x4b800000 at word 0," in result.unrun
    if name in ("matrix-product", "vector-matrix-product"):
        changed = execution.THREADS
        if name == "vector-matrix-product":
            changed = (
                2
                if "asuint" in new
                else np.count_nonzero(execution.inputs("iin")[:changed])
            )
        assert f"\n{changed} output words differ." in wrong.detail
        for result in (bad_reference, both_wrong):
            assert "0x45000000 at word 0," in result.unrun
    if name == "matrix-resize":
        first = 26 if "asuint" in new else 0
        assert f"0x48800000 at word {first}," in bad_reference.unrun
        assert f"0x48800000 at word {first}," in both_wrong.unrun
        assert (
            f"\n{1 if first else execution.THREADS} output words differ."
            in wrong.detail
        )
    if name == "vector-conditional":
        first = 26 if "asuint(r.x)" in new else 0
        changed = 1 if first else 2 if "asuint" in new else execution.THREADS
        assert f"word {first}," in bad_reference.unrun
        assert f"word {first}," in both_wrong.unrun
        assert f"\n{changed} output words differ." in wrong.detail
    if name == "swizzle":
        lost_x = new.startswith("0.0,")
        first = 64 if lost_x or "64u" in old else 128 if "128u" in old else 192
        assert f"word {first}," in bad_reference.unrun
        assert f"word {first}," in both_wrong.unrun
        assert (
            f"\n{(3 if lost_x else 1) * execution.THREADS} output words differ."
            in wrong.detail
        )
    if name == "vector-comparison":
        differences = 5 if old == "all(eq)" else 59
        assert f"\n{differences} output words differ." in wrong.detail
    if name == "bool-vector-conversion":
        assert "\n2 output words differ." in wrong.detail
    if name in (
        "bool-vector-logic",
        "vector-conversion",
        "vector-truncation",
        "integer-vector-comparison",
        "vector-bitwise",
        "vector-shift",
    ):
        assert f"\n{execution.THREADS} output words differ." in wrong.detail
