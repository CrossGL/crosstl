"""Atomics on ``float`` buffer elements in CUDA, HIP, OpenCL C and Mojo output, which have only some of them."""

import re

import pytest

import crosstl
from tools.coverage import validators

SOURCE = """shader S {
    RWStructuredBuffer<float> b @register(u0);
    compute {
        @numthreads(1, 1, 1)
        void main() {
            float low = atomicMin(b[0], 1.0);
            atomicMax(b[1], low);
            atomicAdd(b[2], 1.5);
            atomicSub(b[3], 0.5);
            b[4] = atomicExchange(b[5], 2.0);
            b[6] = atomicCompSwap(b[7], 1.0, 3.0);
        }
    }
}
"""


@pytest.mark.parametrize("target", ["cuda", "hip", "opencl", "mojo"])
def test_every_operation_is_written(tmp_path, target):
    path = tmp_path / "atomics.cgl"
    path.write_text(SOURCE, encoding="utf-8")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    exchanges = {
        "cuda": r"atomicCAS\(",
        "hip": r"atomicCAS\(",
        "opencl": r"atomic_cmpxchg\(",
        "mojo": r"compare_exchange\(",
    }[target]
    assert len(re.findall(exchanges, code)) >= 3
    if validators.available(target):
        verdict = validators.validate(target, code, "compute")
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize("operation", ["atomicAnd", "atomicOr", "atomicXor"])
@pytest.mark.parametrize("target", ["cuda", "hip", "opencl", "mojo"])
def test_bitwise_operations_stay_refused(tmp_path, target, operation):
    path = tmp_path / "atomics.cgl"
    path.write_text(re.sub(r"atomicMin", operation, SOURCE), encoding="utf-8")
    with pytest.raises(ValueError, match=operation):
        crosstl.translate(str(path), backend=target, format_output=False)
