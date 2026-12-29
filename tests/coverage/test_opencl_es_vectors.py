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
    arity = 2 if name in ("distance", "step") else 1
    es = Feature(
        "gles",
        "function",
        name,
        Signature(
            Type(result, () if name == "distance" else (3,)),
            (Param(Type(arg, (3,))),) * arity,
        ),
        group="geometric-functions" if name == "distance" else "common-functions",
        crossgl=name,
    )
    # The matrix chooses as_float for the four OpBitcast variants.
    cl = Feature(
        "opencl",
        "function",
        "as_float" if bitcast else "rint" if name == "roundEven" else name,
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
