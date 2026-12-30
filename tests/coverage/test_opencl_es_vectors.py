"""The original ES functions have vector signatures even for a scalar OpenCL matrix partner."""

import os
from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import execution
from tools.coverage import opencl_es_vectors as vectors
from tools.coverage import opencl_from_gles as host
from tools.coverage import pairs, probes, validators
from tools.coverage.model import DirectCompute, Feature, Param, Result, Signature, Type


def _members(name):
    bitcast = "BitsTo" in name
    arg = {"intBitsToFloat": "int", "uintBitsToFloat": "uint"}.get(name, "float")
    result = {"floatBitsToInt": "int", "floatBitsToUint": "uint"}.get(name, "float")
    arity = (
        3
        if name == "smoothstep"
        else 2 if name in ("distance", "step", "cross", "pow") else 1
    )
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
                if name in ("sqrt", "inversesqrt", "exp2", "log2", "pow")
                else "common-functions"
            )
        ),
        crossgl=name,
    )
    if name == "fract":
        f = Type("float")
        return es, Feature(
            "opencl",
            "function",
            name,
            Signature(f, (Param(f), Param(f, "out"))),
            group="math",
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
            else {
                "step": "common",
                "smoothstep": "common",
                "distance": "geometric",
            }.get(name, "math")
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


def test_fract_preserves_distinct_source_signatures_and_rounding():
    from tools.coverage import gles_from_opencl as forward
    from tools.coverage import gles_opencl_functions as functions

    es, cl = _members("fract")
    assert forward.matches(cl, es)
    for bad in (
        replace(cl, signature=Signature(Type("float"), (Param(Type("float")),))),
        replace(cl, signature=es.signature),
        replace(cl, crossgl="other"),
    ):
        assert not host.matches(es, bad)
        assert not forward.matches(bad, es)
    (x,), expected = functions.samples("fract")
    (v,), _, packed = vectors.samples("fract")
    np.testing.assert_array_equal(v.view(np.uint32), x.view(np.uint32))
    # ES subtracts floor directly. For -2**-26 the subtraction rounds to
    # 1. OpenCL returns the binary32 predecessor of 1 and stores -1.
    assert packed[:6].tolist() == [0, 0, 0x32800000, 0, 0x32800000, 0x3F800000]
    assert expected[:8].tolist() == [
        0,
        0,
        0x80000000,
        0x80000000,
        0x32800000,
        0,
        0x3F7FFFFF,
        0xBF800000,
    ]
    assert expected.size == forward._count("fract") == 128
    native = probes.build(cl, "opencl").source
    assert forward._interface(native, "fract") == (("fin",), "vec2")
    for bad in ("&fin[i]", "&a0", "outp"):
        assert forward._interface(native.replace("&a1", bad), "fract") is None
    for i in (0, 1, 2, 3, 126, 127):
        broken = expected.copy()
        broken[i] ^= 0x80000000
        assert not forward._expected(cl, broken.tolist())


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PoCL and llvmpipe"
)
def test_es_fract_runs_the_original_vector_helper_and_rejects_bad_memory():
    es, cl = _members("fract")
    row = pairs.run_pair(es, "gles", "opencl", cl)
    assert execution.executable(row)
    src, out = row.sources
    assert src == probes.build(es, "gles").source
    assert validators.validate("gles", src, "compute").accepted
    assert "return x - floor(x);" in out
    broken = out.replace("floor(x)", "trunc(x)")
    missing = out.replace("b1[i] = r;", "")
    assert missing != out
    bad_source = src.replace("fract(a0)", "(a0 - trunc(a0))")
    assert bad_source != src
    both = replace(
        row,
        direct=replace(row.direct, source=bad_source),
        sources=(bad_source, broken),
    )
    cases = [
        (row, ""),
        (replace(row, sources=(src, broken)), "Word 5:"),
        (replace(row, sources=(src, missing)), "Word 0:"),
        (both, "native probe diverged"),
    ]
    for value in ("x + b0[0]", "get_global_id(0)", "*(&x)"):
        unsafe = out.replace("x - floor(x)", value)
        assert not host._bounded(unsafe, ["fin"], "fract")
    cases.append((replace(row, sources=(src, unsafe)), "unverified"))
    _check_readbacks(cases)


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PoCL and llvmpipe"
)
def test_opencl_fract_requires_both_zero_signs_from_the_original(tmp_path):
    from tools.coverage import gles_from_opencl as forward
    from tools.coverage import gles_opencl_functions as functions
    from tools.coverage import linking, opencl_compute

    es, cl = _members("fract")
    row = pairs.run_pair(cl, "opencl", "gles", es)
    assert execution.executable(row)
    src, out = row.sources
    assert src == probes.build(cl, "opencl").source
    assert validators.validate("opencl", src, "compute", "probe").accepted
    inputs, expected = functions.samples("fract")
    initial = np.full(expected.size + 8, execution._UNWRITTEN, np.uint32)
    native = opencl_compute._dispatch(opencl_compute._device(), src, inputs, initial)
    assert native is not None
    # Independently exercise the generated ES result even if PoCL loses
    # the sign of fract(-0) and cannot serve as a reference on this host.
    store = "outp[i] = vec2(r, float(a1));"
    assert store in out
    variants = (
        out,
        out.replace(store, "outp[i] = vec2(r, 0.0);"),
        out.replace(store, "outp[i] = vec2(0.0, a1);"),
    )
    raw, identity = linking._link_chunk(
        "opengles",
        [
            {
                "id": i,
                "feature": "fract",
                "opencl_pair": shader,
                "inputs": ["fin"],
                "output": "vec2",
                "first_binding": 0,
            }
            for i, shader in enumerate(variants)
        ],
        tmp_path / "raw",
    )
    assert identity == forward.DEVICES[1]
    np.testing.assert_array_equal(raw[0]["words"], expected)
    assert not forward._expected(cl, raw[1]["words"])
    assert not forward._expected(cl, raw[2]["words"])
    (result,), _ = execution.run([row], forward.RUNTIME)
    changes = np.flatnonzero(native != expected)
    if changes.size:
        assert changes.tolist() == [2] and native[2] == 0
        assert not result.runtime
        assert "native probe diverged" in result.unrun
        assert "Word 2: expected 0x80000000, got 0x00000000" in result.unrun
    else:
        assert result.runtime == forward.RUNTIME and result.outcome == "supported"


@pytest.mark.parametrize("name", ["exp2", "log2", "pow"])
def test_power_inputs_have_exact_normal_answers_or_zero(name):
    from tools.coverage import gles_from_opencl as forward
    from tools.coverage import gles_opencl_functions as functions

    es, cl = _members(name)
    assert forward.matches(cl, es)
    assert not forward.matches(cl, replace(es, group="common-functions"))
    unary, binary = _members("exp2"), _members("pow")
    other_es, other_cl = unary if name == "pow" else binary
    assert not host.matches(replace(es, signature=other_es.signature), cl)
    assert not forward.matches(replace(cl, signature=other_cl.signature), es)
    (x,), words = functions.samples(name)
    if name == "pow":
        restricted = replace(cl, name="powr", crossgl="powr")
        assert forward.matches(restricted, es)
        assert not forward.matches(restricted, _members("step")[0])
        assert not host.matches(es, restricted)
        (positive,), expected = functions.samples("powr")
        np.testing.assert_array_equal(positive, x)
        np.testing.assert_array_equal(expected, words)
    (y,), _, packed = vectors.samples(name)
    for width, data, result in ((1, x, words), (3, y, packed)):
        lanes = np.arange(execution.THREADS)[:, None] + np.arange(width)
        base = data[lanes].astype(np.float64)
        if name == "pow":
            exponent = data[lanes + width].astype(np.float64)
            assert (base > 0).all()
            assert {0.25, 0.5, 1, 2, 4, 8, 16} <= set(exponent.ravel())
            assert ((base == 16) & (exponent == 0.25)).any()
            assert ((base == 4) & (exponent == 0.5)).any()
            exact = np.power(base, exponent)
        elif name == "exp2":
            assert {-126, 0, 127} <= set(base.ravel())
            exact = np.exp2(base)
        else:
            assert {2.0**-126, 1, 2.0**127} <= set(base.ravel())
            exact = np.log2(base)
        assert np.isfinite(exact).all()
        assert np.all((exact == 0) | (np.abs(exact) >= 2.0**-126))
        np.testing.assert_array_equal(exact, exact.astype(np.float32))
        np.testing.assert_array_equal(
            result, exact.astype(np.float32).view(np.uint32).ravel()
        )


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PoCL and llvmpipe"
)
def test_exact_powers_on_both_devices():
    rows = []
    for name, call, fault in (
        ("exp2", "exp2(a0)", "exp2(a0 * 0.5f)"),
        ("log2", "log2(a0)", "(-log2(a0))"),
        ("pow", "pow(a0, a1)", "pow(a1, a0)"),
    ):
        es, cl = _members(name)
        routes = [(es, cl), (cl, es)]
        if name == "pow":
            routes.append((replace(cl, name="powr", crossgl="powr"), es))
        for source, target in routes:
            lang = source.language
            raw = probes.build(source, lang)
            assert validators.validate(lang, raw.source, "compute", raw.entry).accepted
            row = pairs.run_pair(source, lang, target.language, target)
            assert execution.executable(row) and row.sources[0] == raw.source, row
            rows.append((row, ""))
            src, out = row.sources
            native = call.replace(name, source.name)
            assert native in src and call in out
            bad_src = src.replace(native, fault.replace(name, source.name))
            bad_out = out.replace(call, fault)
            rows.append((replace(row, sources=(src, bad_out)), "Word 0:"))
            both = replace(
                row,
                direct=replace(row.direct, source=bad_src),
                sources=(bad_src, bad_out),
            )
            rows.append((both, "native probe diverged"))
            kernel = lang == "gles"
            store = "b1[i] = r;" if kernel else "outp[i] = r;"
            assert store in out
            flip = (
                "r.z = as_float(as_uint(r.z) ^ 1u);"
                if kernel
                else "r = uintBitsToFloat(floatBitsToUint(r) ^ 1u);"
            )
            changed = out.replace(store, flip + " " + store)
            rows.append(
                (
                    replace(row, sources=(src, changed)),
                    "Word 2:" if kernel else "Word 0:",
                )
            )
    _check_readbacks(rows)


def test_smoothstep_edges_are_ordered_in_every_overlapping_window():
    from tools.coverage import gles_from_opencl as forward
    from tools.coverage import gles_opencl_functions as functions

    es, cl = _members("smoothstep")
    assert forward.matches(cl, es)
    assert not forward.matches(cl, _members("step")[0])
    assert not host.matches(es, _members("step")[1])
    uploads, scalar = functions.samples("smoothstep")
    (data,), _, packed = vectors.samples("smoothstep")
    assert len(uploads) == 3
    for width, inputs, words in ((1, uploads, scalar), (3, [data], packed)):
        idx = np.arange(64)[:, None] + np.arange(width)
        for row, values in zip(words.reshape(-1, 64, width), inputs):
            a, b, x = (values[idx + k * width].astype(np.float64) for k in range(3))
            assert (b > a).all()
            t = np.clip((x - a) / (b - a), 0, 1)
            expected = t * t * (3 - 2 * t)
            np.testing.assert_array_equal(
                row, expected.astype(np.float32).view(np.uint32)
            )
        assert set(words.view(np.float32)) == {0, 5 / 32, 27 / 32, 1}
    assert forward._complete({"words": scalar.tolist()}, "smoothstep")
    for count in (0, 64, 128, 191, 193):
        assert not forward._complete({"words": [0] * count}, "smoothstep")


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PoCL and llvmpipe"
)
def test_smoothstep_checks_each_scalar_upload_and_each_vector_region():
    rows = []
    es, cl = _members("smoothstep")
    expression = "smoothstep(a0, a1, a2)"
    for source, target in ((es, cl), (cl, es)):
        lang = source.language
        probe = probes.build(source, lang)
        assert validators.validate(lang, probe.source, "compute", probe.entry).accepted
        row = pairs.run_pair(source, lang, target.language, target)
        assert execution.executable(row) and row.sources[0] == probe.source, row
        rows.append((row, ""))
        src, out = row.sources
        vector = lang == "gles"
        store = "b1[i] = r;" if vector else "outp[i] = r;"
        component = "r.z" if vector else "r"
        assert store in out and expression in src and expression in out
        # The newly supplied values first appear in z of the last
        # three vectors or at the end of each separate scalar upload.
        for value, word in zip(
            ("0.0", "0.15625", "0.84375", "1.0"),
            (185, 188, 191, 2) if vector else (63, 127, 191, 0),
        ):
            change = f"if ({component} == {value}f) {component} = 0.5f; "
            bad = out.replace(store, change + store)
            rows.append((replace(row, sources=(src, bad)), f"Word {word}:"))
        # Omit just the final store. A prior upload's output cannot mask it.
        missing = out.replace(store, f"if ({component} != 0.84375f) " + store)
        rows.append(
            (
                replace(row, sources=(src, missing)),
                "Word 189:" if vector else "Word 191:",
            )
        )
        fault = "step(a1, a2)"
        bad_src, bad_out = src.replace(expression, fault), out.replace(
            expression, fault
        )
        rows.append(
            (
                replace(row, sources=(src, bad_out)),
                "Word 188:" if vector else "Word 127:",
            )
        )
        both = replace(
            row, direct=replace(row.direct, source=bad_src), sources=(bad_src, bad_out)
        )
        rows.append((both, "native probe diverged"))
        slot = "i + 8u" if vector else "i + 2u"
        unsafe = out.replace(slot, "i + 9u")
        assert unsafe != out
        rows.append((replace(row, sources=(src, unsafe)), "unverified"))
    _check_readbacks(rows)
