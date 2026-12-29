"""Failure parameters must follow their own unittest subtest into the worker log."""

import json
import unittest
from types import SimpleNamespace

import pytest

from demos.integrations.mlx.portable_host import verify_upstream_ops as ops

MX = SimpleNamespace(float16=object(), float32=object())
SWEEP = "test_fast_sdpa.TestFastSDPA.test_sdpa[1/3]"
SINKS = "test_fast_sdpa.TestFastSDPA.test_sdpa_attention_sinks"


def run_cases(*cases, name=SINKS, native=True):
    class Attention(unittest.TestCase):
        def runTest(self):
            for params, error in cases:
                with self.subTest(**params):
                    if error is not None:
                        raise error

    return ops._test_record(
        name, Attention().run(), None, 12 if native else 0, 123, mx=MX
    )


def worker_failure(item, native=True):
    with pytest.raises(ValueError) as exc:
        ops.validate_upstream(
            {"tests": [item]}, native=native, inventory=(item["test"],)
        )
    return str(exc.value)


@pytest.mark.parametrize("native", [True, False])
def test_failed_sink_cases_survive_the_worker_tail(tmp_path, capsys, native):
    first = dict(T_q=128, T_kv=4096, N_kv=8, dtype=MX.float16)
    item = run_cases(
        (dict(first, T_q=1), None),
        (first, AssertionError("first mismatch")),
        (dict(first, dtype=MX.float32), AssertionError("another mismatch")),
        native=native,
    )
    assert item["diagnostic"] == "AssertionError: first mismatch"
    ops.write_json(tmp_path / "upstream.json", item)
    restored = json.loads((tmp_path / "upstream.json").read_text())
    message = worker_failure(restored, native)
    worker = "native" if native else "cpu"
    (tmp_path / f"{worker}.stderr").write_text(
        "test header\n" + "later output\n" * 40 + f"ValueError: {message}\n"
    )
    ops.report_failed_workers(tmp_path, {worker: {"returncode": 1}})
    tail = capsys.readouterr().err.splitlines()
    assert len(tail) == 26
    line = tail[-1]
    assert "test seed 123" in line and "failures=2" in line
    assert "AssertionError: first mismatch" in line
    assert "T_q=128, T_kv=4096, N_kv=8, dtype=mlx.core.float16" in line
    assert "T_q=128, T_kv=4096, N_kv=8, dtype=mlx.core.float32" in line
    assert line.index("float16") < line.index("float32")


def test_sweep_reports_first_two_failed_cases_and_preserves_shard():
    def case(length):
        return dict(
            B=1,
            qsl=1,
            ksl=length,
            head_dim=128,
            n_q_heads=32,
            n_kv_heads=8,
            mask="bool",
            transpose=True,
            dtype=MX.float16,
        )

    item = run_cases(
        *((case(n), AssertionError(f"mismatch at {n}")) for n in range(10, 20)),
        name=SWEEP,
    )
    line = worker_failure(item)
    assert SWEEP in line and "failures=10" in line
    assert "AssertionError: mismatch at 10" in line
    assert "B=1, qsl=1, ksl=10, head_dim=128, n_q_heads=32, n_kv_heads=8" in line
    assert "mask=bool, transpose=True, dtype=mlx.core.float16" in line
    assert "ksl=11" in line and "ksl=12" not in line
    assert len(line) < 650


def test_error_does_not_borrow_an_assertion_shape():
    item = run_cases(
        (dict(shape=(7, 8)), AssertionError("assertion")),
        (dict(shape=(2, 3)), RuntimeError("device error")),
    )
    message = worker_failure(item)
    assert "RuntimeError: device error" in message
    assert "shape=[2, 3]" in message and "shape=[7, 8]" not in message


def test_unsafe_values_are_never_formatted_or_compared():
    class Unsafe:
        def __repr__(self):
            raise AssertionError("unexpected repr")

        __str__ = __repr__
        __eq__ = __repr__

    item = run_cases(
        (
            dict(
                T_q=1,
                mask="/private/path",
                dtype=Unsafe(),
                head_dim=Unsafe(),
                batch=1 << 8000,
                shape=[Unsafe()],
                transpose=1,
                private=45,
            ),
            RuntimeError("failed"),
        )
    )
    assert item["failedSubtests"] == [{"T_q": 1}]
    message = worker_failure(item)
    assert "T_q=1" in message and "/private" not in message
    assert "transpose" not in message and "private" not in message


def test_a_partial_record_cannot_append_untrusted_text():
    item = run_cases((dict(dtype="float16", mask="unlisted"), AssertionError("bad")))
    assert "failedSubtests" not in item
    item["failedSubtests"] = [{"T_q": "untrusted\n/path", "dtype": "private"}]
    line = worker_failure(item)
    assert "untrusted" not in line and "private" not in line
    assert "AssertionError: bad" in line


def test_missing_primary_case_does_not_promote_a_later_one():
    item = run_cases(
        (dict(op=object()), AssertionError("first")),
        (dict(offset=9), AssertionError("second")),
    )
    assert "failedSubtests" not in item
    assert "offset=9" not in worker_failure(item)
    assert "failedSubtests" not in run_cases((dict(offset=9), None))


def test_ambiguous_dtype_is_not_named():
    class Case(unittest.TestCase):
        def runTest(self):
            with self.subTest(B=1, dtype=MX.float16):
                self.fail("mismatch")

    aliases = SimpleNamespace(float16=MX.float16, bfloat16=MX.float16)
    item = ops._test_record(SINKS, Case().run(), None, 3, 123, mx=aliases)
    assert item["failedSubtests"] == [{"B": 1}]
    assert "dtype" not in worker_failure(item)


@pytest.mark.parametrize("mask", [None, "causal", "additive"])
def test_sliced_case_keeps_zero_offset_and_mask(mask):
    item = run_cases((dict(B=2, offset=0, mask=mask), AssertionError("bad")))
    assert f"B=2, offset=0, mask={mask}" in worker_failure(item)


def test_cases_never_replace_the_failure_or_dispatch_check():
    item = run_cases((dict(T_q=1), None))
    item.update(dispatchCount=0, failedSubtests=[{"T_q": 2}])
    message = worker_failure(item)
    assert "positive dispatches" in message and "T_q=" not in message


def test_unknown_dtype_and_oversized_fields_are_omitted():
    item = run_cases(
        (dict(dtype=object(), shape=(1,) * 9, B=True), RuntimeError("bad"))
    )
    assert "failedSubtests" not in item
    fields = dict.fromkeys(
        "B C D N M K O T_q T_kv N_kv group_size head_dim".split(), -2147483648
    )
    assert "failedSubtests" not in run_cases((fields, AssertionError("bad")))


def test_ordinary_failure_cannot_impersonate_a_subtest():
    class Case(unittest.TestCase):
        @property
        def params(self):
            pytest.fail("plain test parameters must not be inspected")

        def runTest(self):
            self.fail("ordinary")

    item = ops._test_record(SINKS, Case().run(), None, 11, 123, mx=MX)
    assert "failedSubtests" not in item
    assert "AssertionError: ordinary" in worker_failure(item)
