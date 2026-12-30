"""The original ES functions have vector signatures even for a scalar OpenCL matrix partner."""

import os
from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import execution
from tools.coverage import opencl_es_vectors as vectors
from tools.coverage import opencl_from_gles as host
from tools.coverage import pairs, probes
from tools.coverage.model import DirectCompute, Feature, Param, Result, Signature, Type


def _members(name):
    bitcast = "BitsTo" in name
    arg = {"intBitsToFloat": "int", "uintBitsToFloat": "uint"}.get(name, "float")
    result = {"floatBitsToInt": "int", "floatBitsToUint": "uint"}.get(name, "float")
    arity = 2 if name in ("distance", "step", "cross") else 1
    es = Feature(
        "gles",
        "function",
        name,
        Signature(
            Type(result, () if name == "distance" else (3,)),
            (Param(Type(arg, (3,))),) * arity,
        ),
        group=(
            "geometric-functions"
            if name in ("cross", "distance")
            else (
                "exponential-functions"
                if name in ("sqrt", "inversesqrt")
                else "common-functions"
            )
        ),
        crossgl=name,
    )
    if name == "cross":
        v = Type("float", (4,))
        return es, Feature(
            "opencl",
            "function",
            name,
            Signature(v, (Param(v), Param(v))),
            group="geometric",
            crossgl=name,
        )
    # The matrix chooses as_float for the four OpBitcast variants.
    cl = Feature(
        "opencl",
        "function",
        (
            "as_float"
            if bitcast
            else {"roundEven": "rint", "inversesqrt": "rsqrt"}.get(name, name)
        ),
        Signature(Type("float"), (Param(Type("int" if bitcast else "float")),) * arity),
        group=(
            "as-type"
            if bitcast
            else {"step": "common", "distance": "geometric"}.get(name, "math")
        ),
        crossgl="intBitsToFloat" if bitcast else name,
    )
    return es, cl


@pytest.mark.parametrize("name", sorted(vectors.FUNCTIONS))
def test_complete_typed_source_and_all_defined_words(name):
    es, cl = _members(name)
    assert host.matches(es, cl)
    assert not host.matches(replace(es, signature=cl.signature), cl)
    assert not host.matches(es, replace(cl, group="unknown"))
    source = probes.build(es, "gles").source
    row = Result(
        es,
        "pair",
        "supported",
        into="opencl",
        direct=DirectCompute(es, source),
        sources=(source, "kernel"),
    )
    assert execution.executable(row)
    (values,), initial, expected = vectors.samples(name)
    assert len(expected) == 64 * (1 if name == "distance" else 3)
    result = {"version": "ES", "words": expected.tolist()}
    assert not host._unverified(row, result)
    for i in (0, 1, 2, len(expected) - 1):
        altered = expected.copy()
        altered[i] ^= 1
        assert f"Word {i}:" in host._unverified(
            row, {**result, "words": altered.tolist()}
        )
    assert host._unverified(row, {**result, "words": result["words"][:-1]})
    assert initial.size == 8 + 64 * (1 if name == "distance" else 4)
    if name == "distance":
        assert set(expected.view(np.float32)) == {0, 3, 4, 5, 12, 13}
        return
    # A driver is free to write the fourth word of each vec3. The next
    # vector, starting at word four, and all eight tail guards are distinct.
    raw = initial[:-8].reshape(64, 4)
    raw[:, :3] = expected.reshape(64, 3)
    raw[:, 3] = np.arange(64, dtype=np.uint32)
    assert np.array_equal(vectors.components(name, raw.ravel()), expected)
    if "BitsTo" in name:
        assert expected[17 * 3 + 2] == 0x7F800001
        assert expected[29 * 3 + 1] == 0xFFC0DEAD
        assert expected[7 * 3] == 0x80000000
        assert np.array_equal(
            expected.reshape(64, 3)[:, 2], values.view(np.uint32)[2:66]
        )


def test_shared_neighbor_reads_cannot_become_writes_or_aliases():
    read = "    float3 a0 = ((float3)(b0[(i + 0u)], b0[(i + 1u)], b0[(i + 2u)]));"
    body = read + "\n    b1[i] = ceil(a0);\n}"
    assert vectors.kernel_bounded(body, "ceil")
    for change in ("b0[(i + 6u)]", "++b0[(i + 0u)]", "*(&b0[(i + 0u)])", "b0[i]"):
        assert not vectors.kernel_bounded(body.replace("b0[(i + 0u)]", change), "ceil")
    for write in ("b1[i+1]", "b0[i]", "*(&b1[i])"):
        assert not vectors.kernel_bounded(body.replace("b1[i]", write), "ceil")


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PoCL and llvmpipe"
)
def test_real_vec3_transfers_rounding_and_distance():
    cases = []
    for name, change in (
        (
            "intBitsToFloat",
            "if ((as_uint(r.z)&0x7fffffffu)>0x7f800000u) r.z=as_float(as_uint(r.z)^1u);",
        ),
        ("floatBitsToUint", "r = r.zyx;"),
        ("roundEven", "if(as_uint(r.y)==0x80000000u) r.y=0.0f;"),
        ("step", "r.x=0.0f;"),
        ("distance", "r = distance(a0.xy, a1.xy);"),
    ):
        es, cl = _members(name)
        row = pairs.run_pair(es, "gles", "opencl", cl)
        assert execution.executable(row), row
        src, out = row.sources
        store = "b1[i] = r;"
        assert store in out
        cases.extend(
            (row, replace(row, sources=(src, out.replace(store, change + " " + store))))
        )
    checked, used = execution.run(cases, host.RUNTIME)
    assert set(used) == set(host.DEVICES)
    for good, bad in zip(checked[::2], checked[1::2]):
        assert good.outcome == "supported" and good.runtime == host.RUNTIME, good
        assert bad.outcome == "wrong" and execution.DIVERGED in bad.detail, bad


def test_cross_uses_native_operand_stride_and_every_defined_component():
    from tools.coverage import gles_from_opencl as forward
    from tools.coverage import gles_opencl_functions as functions

    es, cl = _members("cross")
    assert forward.matches(cl, es)
    assert not forward.matches(replace(cl, signature=es.signature), es)
    assert not forward.matches(cl, replace(es, signature=cl.signature))
    (values,), words = functions.samples("cross")
    assert forward._count("cross") == len(words) == 256
    for width, result in ((4, words), (3, vectors.samples("cross")[2])):
        expected = np.cross(
            [values[i : i + 3] for i in range(64)],
            [values[i + width : i + width + 3] for i in range(64)],
        )
        assert np.all(expected != 0)
        assert len(np.unique(expected, axis=0)) == 64
        assert all(len(set(row)) == 3 for row in expected)
        data = result.reshape(64, width)
        np.testing.assert_array_equal(data[:, :3], expected.view(np.uint32))
        if width == 4:
            assert not data[:, 3].any()
            data[-1, 3] = 0x80000000
            assert not forward._expected(cl, data.ravel())

    kernel = probes.build(cl, "opencl").source
    assert forward._interface(kernel, "cross") == (("fin",), "vec4")
    for before, after in (
        ("float4* outp", "float3* outp"),
        ("fin[i + 7u]", "fin[i + 8u]"),
        ("fin[i + 0u]", "++fin[i + 0u]"),
        ("fin[i + 1u]", "*(&fin[i + 1u])"),
        ("outp[i]", "outp[i + 1u]"),
    ):
        assert before in kernel
        assert forward._interface(kernel.replace(before, after), "cross") is None


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PoCL and llvmpipe"
)
def test_cross_products_on_both_devices():
    from tools.coverage import validators

    es, cl = _members("cross")
    rows = []
    for source, target in ((es, cl), (cl, es)):
        lang = source.language
        raw = probes.build(source, lang)
        assert validators.validate(lang, raw.source, "compute", raw.entry).accepted
        row = pairs.run_pair(source, lang, target.language, target)
        assert execution.executable(row) and row.sources[0] == raw.source, row
        rows.append((row, ""))
        src, out = row.sources
        store = "outp[i] = r;" if lang == "opencl" else "b1[i] = r;"
        assert store in out
        for index, channel in enumerate("xyzw" if lang == "opencl" else "xyz"):
            value = "-0.0" if channel == "w" else "0.0"
            change = out.replace(store, f"r.{channel} = {value}f; " + store)
            rows.append((replace(row, sources=(src, change)), f"Word {index}:"))
        rows.append((replace(row, sources=(src, out.replace(store, ""))), "Word 0:"))
        unknown = out.replace("i + 0u", "i + 72u")
        assert unknown != out
        rows.append((replace(row, sources=(src, unknown)), "unverified"))
        # Both programs compute the opposite cross product. The independent
        # host reference must reject them even if their results agree.
        swapped = src.replace("cross(a0, a1)", "cross(a1, a0)")
        other = out.replace("cross(a0, a1)", "cross(a1, a0)").replace(
            "cross(a0.xyz, a1.xyz)", "cross(a1.xyz, a0.xyz)"
        )
        assert swapped != src and other != out
        rows.append((replace(row, sources=(src, other)), "Word 0:"))
        faulty = replace(
            row, direct=replace(row.direct, source=swapped), sources=(swapped, other)
        )
        rows.append((faulty, "native probe diverged"))

    _check_readbacks(rows)


def _check_readbacks(rows):
    results, used = execution.run([row for row, _ in rows], ",".join(host.DEVICES))
    assert set(used) == set(host.DEVICES)
    assert len(results) == len(rows)
    for (row, message), result in zip(rows, results):
        if message in {"unverified", "native probe diverged"}:
            assert not result.runtime and message in result.unrun, result
            continue
        devices = host.DEVICES if row.into == "opencl" else host.DEVICES[::-1]
        assert result.runtime == "-to-".join(devices), result
        if message:
            assert result.outcome == "wrong" and message in result.detail, result
        else:
            assert result.outcome == "supported", result


@pytest.mark.parametrize("name", ["sqrt", "inversesqrt"])
def test_root_inputs_are_exact_in_both_directions(name):
    from tools.coverage import gles_from_opencl as forward
    from tools.coverage import gles_opencl_functions as functions

    es, cl = _members(name)
    assert forward.matches(cl, es)
    assert not forward.matches(cl, replace(es, group="common-functions"))
    assert not forward.matches(replace(cl, crossgl="other"), es)
    (x,), words = functions.samples(cl.name)
    (inputs,), _, packed = vectors.samples(name)
    assert words.size == 64
    assert {2.0**-126, 2.0**126} <= set(x[:64])
    np.testing.assert_array_equal(inputs.view(np.uint32), x.view(np.uint32))
    if name == "sqrt":
        assert words[:2].tolist() == [0, 0x80000000]
        exact = np.sqrt(x.astype(np.float64))
    else:
        assert np.all(x > 0)
        exact = 1.0 / np.sqrt(x.astype(np.float64))
    assert np.isfinite(exact).all()
    np.testing.assert_array_equal(exact, exact.astype(np.float32))
    raw = exact.astype(np.float32).view(np.uint32)
    np.testing.assert_array_equal(raw[:64], words)
    for i in range(3):
        np.testing.assert_array_equal(packed[i::3], raw[i : i + 64])


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PoCL and llvmpipe"
)
def test_sqrt_and_reciprocal_root_bits_on_both_devices():
    from tools.coverage import validators

    rows = []
    for name in ("sqrt", "inversesqrt"):
        es, cl = _members(name)
        for source, target in ((es, cl), (cl, es)):
            lang = source.language
            probe = probes.build(source, lang)
            assert validators.validate(
                lang, probe.source, "compute", probe.entry
            ).accepted
            row = pairs.run_pair(source, lang, target.language, target)
            assert execution.executable(row) and row.sources[0] == probe.source, row
            rows.append((row, ""))
            src, out = row.sources
            kernel = lang == "gles"
            store = "b1[i] = r;" if kernel else "outp[i] = r;"
            assert store in out
            fault = (
                "r.z = as_float(as_uint(r.z) ^ 1u);"
                if kernel
                else "if (r > 0.0) r = uintBitsToFloat(floatBitsToUint(r) ^ 1u);"
            )
            rows.append(
                (
                    replace(
                        row, sources=(src, out.replace(store, fault + " " + store))
                    ),
                    "Word 2:" if kernel or name == "sqrt" else "Word 0:",
                )
            )
            if name == "sqrt":
                # Mesa can eliminate abs(sqrt(x)). Clear the actual sign
                # bit so that this control reliably corrupts -0.
                mutation = (
                    "r = as_float3(as_uint3(r) & 0x7fffffffu);"
                    if kernel
                    else "r = uintBitsToFloat(floatBitsToUint(r) & 0x7fffffffu);"
                )
                wrong = out.replace(store, mutation + " " + store)
                rows.append((replace(row, sources=(src, wrong)), "Word 1:"))
            else:
                # An ordinary square root is valid arithmetic on these inputs,
                # but matching faulty shaders cannot validate each other.
                bad_source = src.replace(source.name + "(a0)", "sqrt(a0)")
                bad_target = out.replace(target.name + "(a0)", "sqrt(a0)")
                assert bad_source != src and bad_target != out
                broken = replace(
                    row,
                    direct=replace(row.direct, source=bad_source),
                    sources=(bad_source, bad_target),
                )
                rows.append((broken, "native probe diverged"))
    _check_readbacks(rows)
