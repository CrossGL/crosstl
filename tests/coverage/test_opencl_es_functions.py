"""OpenCL C scalar kernels must return all 64 original words on ES."""

import os
from dataclasses import replace

import pytest

from tools.coverage import (
    execution,
    gles_from_opencl,
    gles_opencl_functions,
    issues,
    pairs,
    probes,
    validators,
)
from tools.coverage.model import Feature, Param, Result, Signature, Type


def _members(name):
    casts = {
        "as_float": "intBitsToFloat",
        "as_int": "floatBitsToInt",
        "as_uint": "floatBitsToUint",
    }
    argument = "int" if name == "as_float" else "float"
    result = {"as_int": "int", "as_uint": "uint"}.get(name, "float")
    arity = 3 if name == "fma" else 2 if name in {"step", "distance"} else 1
    group = {"step": "common", "distance": "geometric"}.get(name, "math")
    spelling = "roundEven" if name == "rint" else name
    f = Feature(
        "opencl",
        "function",
        name,
        Signature(Type(result), (Param(Type(argument)),) * arity),
        group="as-type" if name in casts else group,
        crossgl=casts.get(name, spelling),
    )
    # The ES catalog uses the first vector OpBitcast as the common partner.
    partner = "floatBitsToInt" if name in casts else spelling
    output = (
        Type("float")
        if name == "distance"
        else Type("int" if name in casts else "float", (3,))
    )
    return f, Feature(
        "gles",
        "function",
        partner,
        Signature(output, (Param(Type("float", (3,))),) * arity),
        group="geometric-functions" if name == "distance" else "common-functions",
        crossgl=partner,
    )


def test_unverified_profiles_and_aliased_access_are_ineligible():
    feature, partner = _members("step")
    assert gles_from_opencl.matches(feature, partner)
    for changes in (
        {"category": "operator"},
        {"stage": "fragment"},
        {"target": "vulkan"},
        {"group": "unknown"},
        {"signature": None},
        {"crossgl": "smoothstep"},
    ):
        assert not gles_from_opencl.matches(feature, replace(partner, **changes))
        assert not gles_from_opencl.matches(replace(feature, **changes), partner)
    source = probes.build(feature, "opencl").source
    row = Result(feature, "pair", "supported", into="gles", sources=(source, "shader"))
    assert execution.executable(row)
    for before, after in (
        ("fin[i + 1u]", "fin[i + 2u]"),
        ("float a1 = fin[i + 1u];", "fin[i + 1u] = 0.0f; float a1 = a0;"),
        ("float a0 = fin[i + 0u];", "float a0 = *(&fin[i + 0u]);"),
        ("float* outp", "uint* outp"),
    ):
        assert before in source
        damaged = replace(row, sources=(source.replace(before, after), "shader"))
        assert not execution.executable(damaged)


@pytest.mark.parametrize("name", ["as_float", "as_int", "as_uint"])
def test_bits_are_not_compared_as_floats(name):
    feature, _ = _members(name)
    _, words = gles_opencl_functions.samples(name)
    assert words[0] == 0 and words[7] == 0x80000000
    assert words[19] == 0x7F800001 and words[30] == 0xFFC0DEAD
    assert gles_from_opencl._expected(feature, words.tolist())
    for index, mask in ((7, 0x80000000), (19, 0x400000), (30, 1)):
        changed = words.tolist()
        changed[index] ^= mask
        assert not gles_from_opencl._expected(feature, changed)


def test_rounding_signs_ties_and_equal_operands_have_fixed_answers():
    _, rounded = gles_opencl_functions.samples("rint")
    assert rounded[:8].tolist() == [
        0,
        0x80000000,
        0,
        0x80000000,
        0x40000000,
        0xC0000000,
        0x40000000,
        0xC0000000,
    ]
    _, step = gles_opencl_functions.samples("step")
    _, distance = gles_opencl_functions.samples("distance")
    assert step[16] == 0x3F800000 and step[17] == 0
    assert distance[16] == 0 and distance[17] == 0x40000000


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"),
    reason="requires PoCL and llvmpipe",
)
def test_native_function_words_detect_missing_stores_and_changed_payloads():
    failures = {
        "as_float": "uintBitsToFloat(floatBitsToUint(r) ^ 1u)",
        "as_int": "r ^ 1",
        "as_uint": "r ^ 1u",
        "ceil": "abs(r)",
        "floor": "abs(r)",
        "trunc": "abs(r)",
        "rint": "roundEven(a0 + 0.5)",
        "distance": "a1 - a0",
        "step": "step(a1, a0)",
    }
    rows = []
    for name, bad in failures.items():
        feature, partner = _members(name)
        row = pairs.run_pair(feature, "opencl", "gles", partner)
        assert execution.executable(row), row
        native, target = row.sources
        assert validators.validate("opencl", native, "compute", "probe").accepted
        store = "outp[i] = r;"
        assert store in target
        if name.startswith("as_"):
            value = "r" if name == "as_float" else "a0"
            bad = f"isnan({value}) ? ({bad}) : r"
        rows.extend(
            (
                row,
                replace(
                    row, sources=(native, target.replace(store, f"outp[i] = {bad};"))
                ),
                replace(
                    row,
                    sources=(
                        native,
                        target.replace(
                            store, "if (gl_GlobalInvocationID.x != 63u) " + store
                        ),
                    ),
                ),
                replace(row, sources=(native.replace(store, "outp[i] = 0;"), target)),
                replace(
                    row, sources=(native, target.replace("(i + 0u)", "(i + 1000u)"))
                ),
            )
        )
    checked, devices = execution.run(rows, gles_from_opencl.RUNTIME)
    assert set(devices) == set(gles_from_opencl.DEVICES)
    for at in range(0, len(rows), 5):
        good, mutated, missing, reference, unsafe = checked[at : at + 5]
        assert (
            good.runtime == gles_from_opencl.RUNTIME and good.outcome == "supported"
        ), good
        for wrong in (mutated, missing):
            assert wrong.outcome == "wrong" and "Word " in wrong.detail, wrong
            assert issues.device_check(wrong.detail) == (
                "runtime",
                gles_from_opencl.RUNTIME,
            )
        assert "Word 63" in missing.detail
        if good.feature.name.startswith("as_"):
            assert "Word 19" in mutated.detail
        assert not reference.runtime and "native probe diverged" in reference.unrun
        assert not unsafe.runtime and "indexing" in unsafe.unrun


def test_fma_requires_all_three_inputs_and_a_single_rounding():
    import numpy as np

    from tools.coverage import opencl_from_gles

    cl, es = _members("fma")
    assert gles_from_opencl.matches(cl, es)
    assert not opencl_from_gles.matches(es, cl)
    for feature in (cl, es):
        bad = replace(
            feature,
            signature=replace(feature.signature, params=feature.signature.params[:2]),
        )
        arguments = (bad, es) if feature == cl else (cl, bad)
        assert not gles_from_opencl.matches(*arguments)

    source = probes.build(cl, "opencl").source
    check = gles_opencl_functions.ternary_bounded
    body = source.split("uint i = get_global_id(0);")[1]
    assert check(body)
    for bad in ("fin[i + 3u]", "fin[i + i]", "fin[i + 2u]++", "*(&fin[i + 2u])"):
        assert not check(body.replace("fin[i + 2u]", bad))

    (x,), words = gles_opencl_functions.samples("fma")
    # These small dyadics fit exactly in binary64, including the sum.
    a, b, c = (x[i : i + 64] for i in range(3))
    fused = (a.astype(np.float64) * b + c).astype(np.float32)
    split = a * b + c
    np.testing.assert_array_equal(words, fused.view(np.uint32))
    assert words[[0, 32]].tolist() == [0xB2800000, 0x32800000]
    assert np.flatnonzero(split != fused).tolist() == [0, 32]


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PoCL and llvmpipe"
)
def test_fma_reports_the_original_es_readback_even_when_the_driver_splits(tmp_path):
    from tools.coverage import linking

    cl, es = _members("fma")
    probe = probes.build(cl, "opencl")
    assert validators.validate("opencl", probe.source, "compute", probe.entry).accepted
    row = pairs.run_pair(cl, "opencl", "gles", es)
    assert execution.executable(row) and row.sources[0] == probe.source, row
    src, out = row.sources
    store = "outp[i] = r;"
    assert store in out
    # Keep the exact compiled program. Observe it independently of the
    # comparison so the expected verdict tracks a driver that does fuse.
    raw, identity = linking._link_chunk(
        "opengles",
        [
            {
                "id": 0,
                "feature": "fma",
                "opencl_pair": out,
                "inputs": ["fin"],
                "output": "float",
                "first_binding": 0,
            }
        ],
        tmp_path / "raw",
    )
    assert identity == gles_from_opencl.DEVICES[1]
    got = raw[0]["words"]
    _, words = gles_opencl_functions.samples("fma")
    assert len(got) == len(words)
    changes = [i for i, w in enumerate(words) if w != got[i]]

    def changed(value):
        return replace(row, sources=(src, out.replace(store, f"outp[i] = {value};")))

    # All intermediates of this rearrangement are exact for the test inputs.
    correct = changed("(a0 - 1.0) * a1 + (a1 + a2)")
    bad = changed("a0")
    unsafe = replace(row, sources=(src, out.replace("i + 2u", "i + 3u")))
    wrong_native = src.replace("fma(a0, a1, a2)", "a0")
    assert wrong_native != src
    both = replace(
        bad,
        direct=replace(row.direct, source=wrong_native),
        sources=(wrong_native, bad.sources[1]),
    )
    verified, used = execution.run(
        [row, correct, bad, unsafe, both], gles_from_opencl.RUNTIME
    )
    assert set(used) == set(gles_from_opencl.DEVICES)
    actual, good, wrong, missing, reference = verified
    for item in (actual, good, wrong):
        assert item.runtime == gles_from_opencl.RUNTIME, item
    assert actual.sources == row.sources
    if changes:
        assert all(i in (0, 32) and got[i] == 0 for i in changes)
        i = changes[0]
        assert actual.outcome == "wrong" and execution.DIVERGED in actual.detail, actual
        assert (
            f"Word {i}: expected 0x{words[i]:08x}, got 0x{got[i]:08x}" in actual.detail
        )
    else:
        assert actual.outcome == "supported", actual
    assert good.outcome == "supported", good
    assert wrong.outcome == "wrong" and "Word 0:" in wrong.detail, wrong
    assert not missing.runtime and "indexing" in missing.unrun, missing
    assert (
        not reference.runtime and "native probe diverged" in reference.unrun
    ), reference
