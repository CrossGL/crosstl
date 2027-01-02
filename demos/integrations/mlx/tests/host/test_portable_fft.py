"""The portable host's port of fft.cpp's Stockham, Rader and Bluestein FFT launches."""

import ctypes
import json
import struct
import unittest
from pathlib import Path
from types import SimpleNamespace

import pytest

from demos.integrations.mlx.portable_host import (
    element_storage,
    fft_dispatch,
    fft_layout,
    fft_packages,
    lazy_package_evidence,
    matmul_packages,
    runtime,
    verify_upstream_ops,
)

HOST = Path(fft_layout.__file__).parent


def _failed_fft(entry, target):
    route = {"sourceBackend": "metal", "target": target}
    message = "Private pointer view exceeds the backing array"
    return {
        "summary": {"failedCount": 1},
        "artifacts": [
            {
                **route,
                "source": fft_layout.SOURCE,
                "entryPoint": {"source": fft_layout.source_entry(entry)},
                "status": "failed",
                "error": message,
            }
        ],
        "diagnostics": [
            {
                **route,
                "severity": "error",
                "code": f"project.translate.{target}-private-pointer-unsupported",
                "message": message,
                "location": {"file": "/home/runner/work/example/fft.metal"},
            }
        ],
    }


@pytest.mark.parametrize("target", ["opengl", "directx", "metal"])
def test_fft_translation_error_keeps_a_replay_of_the_exact_pipeline(
    tmp_path, monkeypatch, target
):
    entry = "fft_mem_256_float2_float2_n13_inv_0"
    payload = _failed_fft(entry, target)
    report = SimpleNamespace(write_json=lambda path: None, to_json=lambda: payload)
    monkeypatch.setattr(matmul_packages, "translate_project", lambda *a, **kw: report)
    cache = fft_packages.FftPackageCache(tmp_path, tmp_path / "packages", target)

    def dispatch():
        try:
            cache._build(entry, tmp_path / "failed")
        except ValueError as error:
            raise RuntimeError(f"CrossTL native FFT failed: {error}") from None

    result = unittest.FunctionTestCase(dispatch).run()
    record = verify_upstream_ops._test_record(
        "test_fft.TestFFT.test_fft_shared_mem", result, None, 55, 7
    )
    diagnostic = record["diagnostic"]
    assert matmul_packages.COMMIT in diagnostic
    assert payload["diagnostics"][0]["code"] in diagnostic
    assert "/home/runner" not in diagnostic and diagnostic.endswith("`.")
    command = diagnostic.split("`")[1].split()
    assert command[:3] == ["python", "-m", fft_packages.__name__]
    builds = []
    monkeypatch.setattr(
        fft_packages, "build_entries", lambda *args: builds.append(args) or []
    )
    assert fft_packages.main(command[3:]) == 0
    assert builds == [
        (Path("mlx-upstream"), Path(".mlx-fft-repro"), target, [entry], 1)
    ]
    config = fft_packages.project_config(tmp_path, "out", target, builds[0][3][0])
    assert config.freeze_specialization_constants
    assert config.specialization_constants["radix_13_steps_"] == 1
    assert config.specialization_constants["radix_11_steps_"] == 0


@pytest.mark.parametrize(
    "field, change",
    [
        ("artifacts", {"target": None}),
        ("diagnostics", {"target": None}),
        ("diagnostics", {"target": "directx"}),
        ("artifacts", {"sourceBackend": "glsl"}),
        ("artifacts", {"entryPoint": {"source": "another_entry"}}),
        ("artifacts", {"status": "success"}),
        (
            "diagnostics",
            {"code": "project.translate.directx-private-pointer-unsupported"},
        ),
        ("diagnostics", {"code": "project.translate.opengl-rejected\nother"}),
        ("diagnostics", {"message": "Private pointer view…"}),
        ("diagnostics", {"message": "Private pointer"}),
    ],
)
def test_fft_does_not_infer_a_command_from_incomplete_evidence(tmp_path, field, change):
    entry = "fft_mem_256_float2_float2_n13_inv_0"
    cache = fft_packages.FftPackageCache(tmp_path, tmp_path / "packages", "opengl")
    payload = _failed_fft(entry, "opengl")
    payload[field][0].update(change)
    assert not cache.translation_replay(entry, payload)


def test_fft_replay_requires_one_complete_failure_for_one_target(tmp_path):
    entry = "fft_mem_256_float2_float2_n13_inv_0"
    cache = fft_packages.FftPackageCache(tmp_path, tmp_path / "packages", "opengl")
    payload = _failed_fft(entry, "opengl")
    errors = payload["diagnostics"]
    errors.append({"severity": "warning", "target": "directx"})
    assert not cache.translation_replay(entry, payload)
    errors.pop()
    payload["artifacts"][0]["error"] = errors[0]["message"] = "Truncated…"
    assert not cache.translation_replay(entry, payload)
    payload = _failed_fft(entry, "opengl")
    payload["diagnostics"].clear()
    assert not cache.translation_replay(entry, payload)


# plan_fft and compute_elems_per_thread of the pinned fft.cpp, compiled and
# printed for these sizes: (stockham, rader, rader_n, bluestein_n,
# four_step, n1, n2, elems_per_thread).
CPP_PLANS = {
    8: ([0, 0, 0, 0, 0, 0, 1, 0, 1], [0] * 9, 1, -1, False, 0, 0, 4),
    17: ([0] * 9, [0, 0, 0, 0, 0, 0, 2, 0, 0], 17, -1, False, 0, 0, 4),
    47: ([0, 0, 0, 0, 0, 0, 3, 0, 1], [0] * 9, 1, 128, False, 0, 0, 4),
    100: ([0, 0, 0, 0, 0, 2, 1, 0, 0], [0] * 9, 1, -1, False, 0, 0, 5),
    1982: (
        [0, 0, 0, 0, 0, 0, 0, 0, 1],
        [0, 1, 0, 0, 1, 1, 0, 1, 0],
        991,
        -1,
        False,
        0,
        0,
        5,
    ),
    3159: ([1, 0, 0, 0, 0, 0, 0, 5, 0], [0] * 9, 1, -1, False, 0, 0, 13),
    4096: ([0, 0, 4, 0, 0, 0, 0, 0, 0], [0] * 9, 1, -1, False, 0, 0, 8),
    4097: ([], [0] * 9, 1, 16384, True, 0, 0, None),
    8192: ([], [0] * 9, 1, -1, True, 128, 64, None),
}


@pytest.mark.parametrize("n", sorted(CPP_PLANS))
def test_plans_match_the_pinned_fft_cpp(n):
    stockham, rader, rader_n, bluestein_n, four_step, n1, n2, elems = CPP_PLANS[n]
    plan = fft_layout.plan_fft(n)
    assert (
        plan["stockham"],
        plan["rader"],
        plan["rader_n"],
        plan["bluestein_n"],
        plan["four_step"],
        plan["n1"],
        plan["n2"],
    ) == (stockham, rader, rader_n, bluestein_n, four_step, n1, n2)
    if elems is not None:
        assert fft_layout.compute_elems_per_thread(plan) == elems


def test_the_largest_four_step_plan_grows_n2_and_larger_sizes_are_refused():
    plan = fft_layout.plan_fft(1 << 24)
    assert (plan["n1"], plan["n2"]) == (4096, 4096)
    with pytest.raises(ValueError, match="not supported for size"):
        fft_layout.plan_fft(1 << 25)


def test_four_step_plans_name_fft_cpp_passes():
    assert fft_layout.four_step_entry_names(8192, False, "float2", "float2") == (
        "four_step_mem_512_float2_float2_0_false_n128_inv_0",
        "four_step_mem_256_float2_float2_1_false_n64_inv_0",
    )
    # Real transforms pass through fft.cpp's complex64 temporary.
    assert fft_layout.four_step_entry_names(8192, False, "float", "float2") == (
        "four_step_mem_512_float_float2_0_true_n128_inv_0",
        "four_step_mem_256_float2_float2_1_true_n64_inv_0",
    )
    assert fft_layout.four_step_entry_names(8192, True, "float2", "float") == (
        "four_step_mem_512_float2_float2_0_true_n128_inv_1",
        "four_step_mem_256_float2_float_1_true_n64_inv_1",
    )
    # Past 65,536 points n2 is 1024, and 2**23 grows n2 past n1's limit.
    assert fft_layout.four_step_splits()[1 << 17] == (128, 1024)
    assert fft_layout.four_step_splits()[1 << 23] == (4096, 2048)
    first, second = fft_layout.four_step_entry_names(1 << 24, True, "float2", "float2")
    assert first == "four_step_mem_4096_float2_float2_0_false_n4096_inv_1"
    info = fft_layout.signature(first)
    assert (info["kind"], info["transform"], info["step"]) == ("four_step", "c2c", 0)
    assert info["workgroupSize"] == (1, 1, 512)
    assert info["source"] == "four_step_mem_4096_float2_float2_0_false"
    # Each pass freezes the Stockham constants of its own size.
    assert info["constants"] == fft_layout.stockham_constants(4096, True)
    assert fft_layout.parameters(second) == ("in", "out", "n1", "n2", "batch_size")
    assert fft_layout.scalars(second) == ("n1", "n2", "batch_size")
    assert fft_dispatch.is_entry(second)
    for n, types, inverse in (
        (4096, ("float2", "float2"), False),  # a Stockham plan
        (8193, ("float2", "float2"), False),  # a multi-upload Bluestein plan
        (8192, ("float", "float2"), True),
        (8192, ("float2", "float"), False),
    ):
        with pytest.raises(ValueError):
            fft_layout.four_step_entry_names(n, inverse, *types)


def test_four_step_launches_follow_fft_cpp_splits_and_extents():
    entry = "four_step_mem_512_float2_float2_0_false_n128_inv_0"
    info = fft_layout.signature(entry)
    # Three 8192-point transforms: 192 columns of 128, four per threadgroup.
    execution = fft_layout.launch(info, 192)
    assert execution == {"workgroupCount": [48, 1, 1], "workgroupSize": [1, 4, 32]}
    spans = {"in": 3 * 8192, "out": 3 * 8192}
    metadata = fft_layout.plan_launch(
        entry, spans, {"n1": 128, "n2": 64, "batch_size": 192}, 3 * 8192, execution
    )
    assert (metadata["n1"], metadata["n2"], metadata["step"]) == (128, 64, 0)
    assert metadata["footprint"] == spans
    # The second r2c pass writes n / 2 + 1 elements of each transform, and
    # real passes do not pair rows.
    r2c = fft_layout.signature("four_step_mem_256_float2_float2_1_true_n64_inv_0")
    assert fft_layout.launch(r2c, 384)["workgroupCount"] == [96, 1, 1]
    assert fft_layout.four_step_extents(r2c, 384, 128, 64) == {
        "in": 3 * 8192,
        "out": 3 * 4097,
    }
    c2r = fft_layout.signature("four_step_mem_512_float2_float2_0_true_n128_inv_1")
    assert fft_layout.four_step_extents(c2r, 192, 128, 64) == {
        "in": 3 * 4097,
        "out": 3 * 8192,
    }
    for values, counts, threads, launch in (
        ({"n1": 64, "n2": 128, "batch_size": 192}, spans, 3 * 8192, execution),
        # fft.cpp splits 16,384 points as 256 x 64.
        ({"n1": 128, "n2": 128, "batch_size": 192}, spans, 3 * 8192, execution),
        ({"n1": 128, "n2": 64, "batch_size": 190}, spans, 3 * 8192, execution),
        ({"n1": 128, "n2": 64}, spans, 3 * 8192, execution),
        (
            {"n1": 128, "n2": 64, "batch_size": 192},
            {"in": 3 * 8192, "out": 2 * 8192},
            3 * 8192,
            execution,
        ),
        ({"n1": 128, "n2": 64, "batch_size": 192}, spans, 2 * 8192, execution),
        (
            {"n1": 128, "n2": 64, "batch_size": 192},
            spans,
            3 * 8192,
            dict(execution, workgroupCount=[24, 1, 1]),
        ),
    ):
        with pytest.raises(ValueError):
            fft_layout.plan_launch(entry, counts, values, threads, launch)


def test_four_step_passes_bind_the_split_and_dispatch(monkeypatch, tmp_path):
    entry = "four_step_mem_256_float2_float2_1_false_n64_inv_0"
    source = [_complex_word(index % 7, 1.0) for index in range(8192)]
    values, event, _, request = run(
        monkeypatch, tmp_path, entry, 128, source, split=(128, 64)
    )
    assert values == source
    assert request["inputs"]["n1Binding"]["values"] == [128]
    assert request["inputs"]["n2Binding"]["values"] == [64]
    assert request["inputs"]["batch_sizeBinding"]["values"] == [128]
    assert event["fftMetadata"]["kind"] == "four_step"
    assert event["workgroupCount"] == [32, 1, 1]
    with pytest.raises(ValueError, match="dispatch|split"):
        run(
            monkeypatch,
            tmp_path,
            entry,
            128,
            source,
            split=(128, 64),
            scalars=(256, 32),
        )


@pytest.mark.parametrize("portable", [False, True])
def test_four_step_stages_operands_in_bounded_chunks(monkeypatch, tmp_path, portable):
    if portable:
        monkeypatch.setattr(fft_dispatch, "sys", SimpleNamespace(byteorder="big"))
    entry = "four_step_mem_256_float2_float2_1_false_n64_inv_0"
    # Five 8192-point transforms cross a chunk boundary. Include signed zero,
    # subnormals, a NaN payload and unequal high and low parts.
    source = [0x8000000000000001, 0x3F4000017FC01234] * (5 * 4096)
    sizes = []
    for name in ("packet", "unpack"):

        def measure(dtype, target, words, convert=getattr(fft_dispatch, name)):
            sizes.append(len(words))
            return convert(dtype, target, words)

        monkeypatch.setattr(fft_dispatch, name, measure)
    values, event, _, request = run(
        monkeypatch, tmp_path, entry, 640, source, split=(128, 64)
    )
    assert values == source
    assert event["inputHash"] == event["outputHash"]
    assert event["outputValues"] is None
    assert request["inputs"]["inBinding"]["values"][-64:] == [0x3FC00000] * 64
    assert request["inputs"]["outBinding"]["values"] == [0x6A15BEEF, 0x3EAB3555] * (
        len(source) + 32
    )
    assert max(sizes) <= 65536


@pytest.mark.parametrize(
    "offset,value,message",
    [
        (65536, -1, "outside its storage"),
        (-1, 1 << 32, "outside its storage"),
        (-2, 0, "changed its output guard"),
    ],
)
def test_four_step_checks_parts_beyond_the_first_chunk(
    monkeypatch, tmp_path, offset, value, message
):
    entry = "four_step_mem_256_float2_float2_1_false_n64_inv_0"
    source = [_complex_word(1.0, -2.0)] * (5 * 8192)
    packet = element_storage.packet

    def damaged_readback(dtype, target, words):
        result = packet(dtype, target, words)
        result["values"][offset] = value
        return result

    monkeypatch.setattr(element_storage, "packet", damaged_readback)
    with pytest.raises(RuntimeError, match=message):
        run(monkeypatch, tmp_path, entry, 640, source, split=(128, 64))
    assert not (tmp_path / "dispatch.jsonl").exists()


def test_hash_names_freeze_fft_cpp_constants_and_threadgroups():
    entry = "fft_mem_256_float2_float2_n100_inv_0"
    assert fft_layout.entry_name(100, False, "float2", "float2") == entry
    info = fft_layout.signature(entry)
    assert info["source"] == "fft_mem_256_float2_float2"
    assert info["workgroupSize"] == (1, 2, 20)
    assert info["constants"]["elems_per_thread_"] == 5
    assert info["constants"]["radix_5_steps_"] == 2
    assert info["constants"]["radix_4_steps_"] == 1
    assert info["constants"]["rader_m_"] == 100
    assert info["constants"]["is_power_of_2_"] is False
    assert set(info["constants"]) == set(fft_layout.CONSTANT_IDS)
    assert fft_layout.CONSTANT_IDS["radix_13_steps_"] == 4
    assert fft_layout.CONSTANT_IDS["rader_2_steps_"] == 21
    # 8-point transforms batch 32 to a threadgroup's 256 elements.
    small = fft_layout.signature("fft_mem_256_float_float2_n8_inv_0")
    assert (small["transform"], small["workgroupSize"]) == ("r2c", (1, 32, 2))
    large = fft_layout.signature("fft_mem_4096_float2_float_n4096_inv_1")
    assert (large["transform"], large["workgroupSize"]) == ("c2r", (1, 1, 512))


@pytest.mark.parametrize(
    "entry",
    [
        "fft_mem_512_float2_float2_n100_inv_0",  # not fft.cpp's memory size
        "fft_mem_256_float_float2_n8_inv_1",  # an inverse real-to-complex
        "fft_mem_256_float2_float_n8_inv_0",  # a forward complex-to-real
        "fft_mem_256_float_float_n8_inv_0",
        "fft_mem_256_float2_float2_n17_inv_0",  # a Rader plan
        "fft_mem_256_float2_float2_n47_inv_0",  # a Bluestein plan
        "fft_mem_4096_float2_float2_n8192_inv_0",  # a four-step plan
        "fft_mem_256_float2_float2_n1_inv_0",
        "fft_mem_256_float2_float2_n08_inv_0",
        "rader_fft_mem_256_float2_float2_n8_inv_0",  # a Stockham plan
        "rader_fft_mem_256_float2_float2_n47_inv_0",  # a Bluestein plan
        "rader_fft_mem_512_float2_float2_n17_inv_0",
        "bluestein_fft_mem_256_float2_float2_n47_inv_0",  # not bluestein_n
        "bluestein_fft_mem_256_float2_float2_n64_inv_0",  # no length plans at 64
        "bluestein_fft_mem_512_float2_float2_n128_inv_0",
        "bluestein_fft_mem_256_float2_float2_n128_inv_0_precomputed",
        "fft_mem_256_float2_float2_n128_inv_0_precomputed",
        "four_step_mem_256_float2_float2_0_false_n64_inv_0",  # 64 is never n1
        "four_step_mem_256_float2_float2_1_false_n128_inv_0",  # 128 is never n2
        "four_step_mem_256_float2_float2_0_false_n128_inv_0",  # not its memory
        "four_step_mem_512_float_float2_0_true_n128_inv_1",  # an inverse r2c pass
        "four_step_mem_512_float2_float_0_true_n128_inv_1",  # c2r writes complex
        "four_step_mem_512_float2_float2_0_false_n128_inv_0_precomputed",
        "four_step_mem_512_float2_float2_2_false_n128_inv_0",
        "four_step_fft_mem_512_float2_float2_0_false_n128_inv_0",
    ],
)
def test_other_names_are_refused(entry):
    with pytest.raises(ValueError):
        fft_layout.signature(entry)
    assert not fft_dispatch.is_entry(entry)


def test_launches_follow_fft_cpp_grids_and_extents():
    c2c = fft_layout.signature("fft_mem_256_float2_float2_n100_inv_1")
    assert fft_layout.launch(c2c, 5)["workgroupCount"] == [3, 1, 1]
    assert fft_layout.extents(c2c, 5) == {"in": 500, "out": 500}
    r2c = fft_layout.signature("fft_mem_256_float_float2_n8_inv_0")
    # 65 transforms in threadgroups of 32 take three groups; two real rows
    # share each complex transform, so two groups run.
    assert fft_layout.launch(r2c, 65)["workgroupCount"] == [2, 1, 1]
    assert fft_layout.extents(r2c, 65) == {"in": 520, "out": 325}
    c2r = fft_layout.signature("fft_mem_256_float2_float_n8_inv_1")
    assert fft_layout.extents(c2r, 3) == {"in": 15, "out": 24}
    # Inverse real transforms pair their rows too: 100 rows of 100 take 50
    # threadgroups of two, and two rows share each one.
    c2r = fft_layout.signature("fft_mem_256_float2_float_n100_inv_1")
    assert fft_layout.launch(c2r, 100)["workgroupCount"] == [25, 1, 1]
    assert fft_layout.launch(c2r, 3)["workgroupCount"] == [1, 1, 1]
    entry = "fft_mem_256_float2_float2_n100_inv_1"
    execution = fft_layout.launch(c2c, 5)
    metadata = fft_layout.plan_launch(
        entry, {"in": 500, "out": 500}, {"n": 100, "batch_size": 5}, 500, execution
    )
    assert metadata["batchSize"] == 5 and metadata["transform"] == "c2c"
    for counts, n, total, threads, launch in (
        ({"in": 400, "out": 500}, 100, 5, 500, execution),
        ({"in": 500, "out": 500}, 80, 5, 500, execution),
        ({"in": 500, "out": 500}, 100, 5, 499, execution),
        (
            {"in": 500, "out": 500},
            100,
            5,
            500,
            dict(execution, workgroupCount=[5, 1, 1]),
        ),
    ):
        with pytest.raises(ValueError):
            fft_layout.plan_launch(
                entry, counts, {"n": n, "batch_size": total}, threads, launch
            )
    with pytest.raises(ValueError):
        fft_layout.plan_launch(
            entry,
            {"in": 500, "out": 500},
            {"n": 100, "batch_size": 5, "rader_n": 1},
            500,
            execution,
        )


def test_rader_names_freeze_fft_cpp_constants_tables_and_threadgroups():
    entry = "rader_fft_mem_256_float2_float2_n17_inv_0"
    assert fft_layout.entry_name(17, False, "float2", "float2") == entry
    info = fft_layout.signature(entry)
    assert (info["kind"], info["raderN"], info["source"]) == (
        "rader",
        17,
        "rader_fft_mem_256_float2_float2",
    )
    # 15 transforms of 17 fill 255 of the threadgroup's 256 elements.
    assert info["workgroupSize"] == (1, 15, 5)
    assert info["constants"]["rader_4_steps_"] == 2
    assert info["constants"]["rader_m_"] == 1
    assert set(info["constants"]) == set(fft_layout.CONSTANT_IDS)
    # 1982 = 2 * 991: one radix-2 step around a Rader factor of 991.
    large = fft_layout.signature("rader_fft_mem_2048_float2_float_n1982_inv_1")
    assert (large["raderN"], large["constants"]["rader_m_"]) == (991, 2)
    assert large["constants"]["radix_2_steps_"] == 1
    assert fft_layout.parameters(entry) == (
        "in",
        "out",
        "raders_b_q",
        "raders_g_q",
        "raders_g_minus_q",
        "n",
        "batch_size",
        "rader_n",
    )
    assert fft_layout.parameter_type(entry, "raders_g_q") == "int16"
    assert fft_layout.parameter_type(entry, "raders_b_q") == "complex64"
    assert fft_layout.parameter_type(entry, "rader_n") == "int32"
    assert fft_layout.extents(info, 2) == {
        "in": 34,
        "out": 34,
        "raders_b_q": 16,
        "raders_g_q": 16,
        "raders_g_minus_q": 16,
    }
    # A partial threadgroup's cooperative copy touches 20 elements per row
    # of 17, clamped to the threadgroup's 255; real transforms stay exact.
    assert fft_layout.footprint(info, 1) == {"in": 20, "out": 20}
    assert fft_layout.footprint(info, 15) == {"in": 255, "out": 255}
    assert fft_layout.footprint(info, 16) == {"in": 275, "out": 275}
    stockham = fft_layout.signature("fft_mem_256_float2_float2_n100_inv_0")
    assert fft_layout.footprint(stockham, 3) == {"in": 300, "out": 300}
    real = fft_layout.signature("rader_fft_mem_256_float_float2_n17_inv_0")
    assert fft_layout.footprint(real, 1) == {"in": 17, "out": 9}
    metadata = fft_layout.plan_launch(
        entry,
        fft_layout.extents(info, 2),
        {"n": 17, "batch_size": 2, "rader_n": 17},
        34,
        fft_layout.launch(info, 2),
    )
    assert metadata["kind"] == "rader"
    for values in (
        {"n": 17, "batch_size": 2},
        {"n": 17, "batch_size": 2, "rader_n": 16},
    ):
        with pytest.raises(ValueError):
            fft_layout.plan_launch(
                entry,
                fft_layout.extents(info, 2),
                values,
                34,
                fft_layout.launch(info, 2),
            )


def test_rader_tables_follow_compute_raders_constants():
    # 3 generates the units modulo 17, and 6 is its inverse.
    assert fft_layout.primitive_root(17) == 3
    g_q, g_minus_q = fft_layout.rader_generator_tables(17)
    assert g_q[:5] == [1, 3, 9, 10, 13] and g_minus_q[:5] == [1, 6, 2, 12, 4]
    assert sorted(g_q) == sorted(g_minus_q) == list(range(1, 17))
    assert fft_layout.primitive_root(991) == 6
    spectrum = fft_layout.rader_kernel_spectrum(17)
    # The DFT of a unit-modulus sequence of 16 conserves its energy.
    assert sum(abs(value) ** 2 for value in spectrum) == pytest.approx(16 * 16)


def test_project_config_freezes_constants_and_proves_opengl_subscripts(tmp_path):
    entry = "fft_mem_256_float_float2_n8_inv_0"
    for target in ("metal", "directx", "opengl"):
        config = fft_packages.project_config(tmp_path, "out", target, entry)
        assert config.freeze_specialization_constants is True
        assert dict(config.specialization_constants) == {
            **fft_layout.signature(entry)["constants"]
        }
        assert config.entry_points == {fft_layout.SOURCE: ("fft_mem_256_float_float2",)}
        assert bool(config.index_range_assertions) == (target == "opengl")
    records = fft_layout.opengl_index_assertions(entry)
    assert not any(record.get("indexed") == "crosstl_resource_3" for record in records)
    rader = {
        record.get("indexed")
        for record in fft_layout.opengl_index_assertions(
            "rader_fft_mem_256_float2_float2_n17_inv_0"
        )
    }
    assert {"crosstl_resource_3", "crosstl_resource_5"} <= rader
    scoped = {
        (record["expression"], record.get("indexed")): record["maximum"]
        for record in records
    }
    assert scoped[("reference.offset + index", "crosstl_workgroup_shared_in")] == 255
    assert (
        scoped[("reference.offset + index", "crosstl_resource")]
        == fft_layout.SIGNED_MAX
    )
    assert scoped[("crosstl_resource_2 + reference.offset + index", None)] == (
        fft_layout.SIGNED_MAX
    )
    (access,) = fft_layout.workgroup_access_assertions(entry)
    assert (
        access["maximum"] == 255 and access["entry_point"] == "fft_mem_256_float_float2"
    )


def _float_bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _complex_word(real, imag):
    return _float_bits(real) | _float_bits(imag) << 32


class FakeCache:
    """Reflects each parameter as fft.metal's float2, float and int bindings."""

    def __init__(self, target, declared=None):
        self.target = target
        # The workgroup size the translated entry declares, when it differs.
        self.declared = declared

    def get(self, entry):
        bindings = []
        for name in fft_layout.parameters(entry):
            dtype = fft_layout.parameter_type(entry, name)
            scalar = (
                dict(fft_dispatch.VECTOR_LAYOUT)
                if dtype == element_storage.COMPLEX
                else {
                    # OpenGL widens int16 storage to int32 elements.
                    "elementType": "int32" if dtype == "int16" else dtype,
                    "elementStrideBytes": 4,
                    "storageLayout": "hlsl-constant-buffer",
                }
            )
            scalars = fft_layout.scalars(entry)
            bindings.append(
                {
                    "name": name + "Binding",
                    "kind": "constant-buffer" if name in scalars else "",
                    "access": (
                        "read_write" if name == fft_layout.output(entry) else "read"
                    ),
                    "scalarLayout": scalar,
                    "provenance": {"sourceResource": {"parameter": name}},
                }
            )
        config = {} if self.declared is None else {"local_size": self.declared}
        return {
            "bindings": bindings,
            "artifact": {"id": entry},
            "entryPoint": {"name": "main", "executionConfig": config},
        }, Path("/packages")


def rader_tables(rader_n, fault=None):
    """compute_raders_constants' tables as the host binds them."""
    g_q, g_minus_q = fft_layout.rader_generator_tables(rader_n)
    if fault == "generator":
        g_q[1], g_q[2] = g_q[2], g_q[1]
    spectrum = [
        _complex_word(value.real, value.imag)
        for value in fft_layout.rader_kernel_spectrum(rader_n)
    ]
    if fault == "spectrum":
        spectrum[3] = _complex_word(0.0, 0.0)
    size = rader_n - 1
    return {
        "raders_b_q": (ctypes.c_uint64 * size)(*spectrum),
        "raders_g_q": (ctypes.c_int16 * size)(*g_q),
        "raders_g_minus_q": (ctypes.c_int16 * size)(*g_minus_q),
    }


def bluestein_tables(length, bluestein_n, fault=None, precomputed=False):
    """compute_bluestein_constants' tables as the host binds them, with
    generate_bluestein_twiddles' table past a twiddle-table plan's spectrum."""
    chirp, spectrum = fft_layout.bluestein_tables(length, bluestein_n)
    if precomputed:
        spectrum = spectrum + fft_layout.bluestein_twiddles()
    w_k = [_complex_word(value.real, value.imag) for value in chirp]
    w_q = [_complex_word(value.real, value.imag) for value in spectrum]
    if fault == "chirp":
        w_k[1] = _complex_word(chirp[1].real, -chirp[1].imag)
    if fault == "spectrum":
        w_q[5] = _complex_word(0.0, 0.0)
    if fault == "twiddle":
        w_q[bluestein_n + 9] = _complex_word(1.0, 0.0)
    return {
        "w_q": (ctypes.c_uint64 * len(w_q))(*w_q),
        "w_k": (ctypes.c_uint64 * length)(*w_k),
    }


def run(monkeypatch, tmp_path, entry, total, source, fault=None, **overrides):
    info = fft_layout.signature(entry)
    length = overrides.get("transform_length", info["lengths"][0])
    four_step = info["kind"] == "four_step"
    split = overrides.get("split", (0, 0))
    spans = (
        fft_layout.four_step_extents(info, total, *split)
        if four_step
        else fft_layout.extents(info, total, length)
    )
    source_type = ctypes.c_uint64 if info["input"] == "complex64" else ctypes.c_uint32
    output_type = ctypes.c_uint64 if info["output"] == "complex64" else ctypes.c_uint32
    memory = {
        "in": (source_type * spans["in"])(*source),
        "out": (output_type * spans["out"])(),
    }
    if info["kind"] == "rader":
        memory.update(rader_tables(info["raderN"], fault))
    if info["kind"] == "bluestein":
        memory.update(bluestein_tables(length, info["n"], fault, info["precomputed"]))
        memory["length"] = (ctypes.c_int32 * 1)(overrides.get("length", length))
    if four_step:
        n1, n2 = overrides.get("scalars", split)
        memory["n1"] = (ctypes.c_int32 * 1)(n1)
        memory["n2"] = (ctypes.c_int32 * 1)(n2)
    else:
        memory["n"] = (ctypes.c_int32 * 1)(overrides.get("n", info["n"]))
    memory["batch_size"] = (ctypes.c_int32 * 1)(total)
    if info["kind"] == "rader":
        memory["rader_n"] = (ctypes.c_int32 * 1)(
            overrides.get("rader_n", info["raderN"])
        )
    types = {name: fft_layout.parameter_type(entry, name) for name in memory}
    array = (runtime.Buffer * len(memory))(
        *(
            runtime.Buffer(
                name.encode(),
                types[name].encode(),
                ctypes.addressof(memory[name]),
                len(memory[name]),
                int(name == "out"),
            )
            for name in memory
        )
    )
    host = SimpleNamespace(
        ffts=FakeCache("opengl", overrides.get("declared")),
        target="opengl",
        trace=tmp_path / "dispatch.jsonl",
        trace_values=True,
        dispatch_count=0,
    )
    seen = {}

    def execute(_, request):
        seen.update(request)
        inputs = request["inputs"]
        size = spans["out"]
        # The transform writes every output element: each the input element
        # of the same index, keeping the guard tail.
        words = element_storage.unpack(
            info["input"], "opengl", inputs["inBinding"]["values"]
        )
        out = element_storage.unpack(
            info["output"], "opengl", inputs["outBinding"]["values"]
        )
        result = words[:size] + out[size:]
        if fault == "guard":
            result[-1] ^= 1
        if fault == "tail":
            # Past the transforms but inside the cooperative copy's reach.
            result[size] ^= 1
        return SimpleNamespace(
            status="ok",
            outputs={
                "outBinding": element_storage.packet(info["output"], "opengl", result)
            },
            details={"request": {}},
        )

    monkeypatch.setattr(
        fft_dispatch,
        "build_native_loader_dispatch_request",
        lambda descriptor, directory, inputs, outputs, execution, **_: {
            "inputs": inputs,
            "outputs": outputs,
            "execution": execution,
        },
    )
    monkeypatch.setattr(fft_dispatch, "execute", execute)
    execution = overrides.get("execution", fft_layout.launch(info, total))
    launch = runtime.Launch(
        (ctypes.c_uint32 * 3)(*execution["workgroupCount"]),
        (ctypes.c_uint32 * 3)(*execution["workgroupSize"]),
    )
    fft_dispatch.dispatch(host, entry, array, len(memory), spans["out"], launch)
    event = json.loads(host.trace.read_text().splitlines()[-1])
    return list(memory["out"]), event, host, seen


def test_complex_operands_travel_as_float2_bits_with_guards(monkeypatch, tmp_path):
    entry = "fft_mem_256_float2_float2_n8_inv_0"
    source = [_complex_word(index + 0.5, -index) for index in range(16)]
    values, event, host, request = run(monkeypatch, tmp_path, entry, 2, source)
    assert values == source and host.dispatch_count == 1
    uploaded = request["inputs"]["inBinding"]
    assert uploaded["dtype"] == "float32" and uploaded["shape"] == [2 * (16 + 32)]
    assert uploaded["values"][:2] == [_float_bits(0.5), _float_bits(0.0)]
    # Poisoned elements follow the input; guards fill the fresh output.
    assert uploaded["values"][32:34] == [0x3FC00000, 0x3FC00000]
    initial = request["inputs"]["outBinding"]["values"]
    assert initial[:2] == [0x6A15BEEF, 0x3EAB3555]
    assert request["inputs"]["nBinding"]["values"] == [8]
    assert request["inputs"]["batch_sizeBinding"]["values"] == [2]
    assert event["fftMetadata"]["elements"] == {"in": 16, "out": 16}
    assert event["outputValues"] == source


def test_real_operands_travel_as_float32_bits(monkeypatch, tmp_path):
    entry = "fft_mem_256_float_float2_n8_inv_0"
    source = [_float_bits(index / 4) for index in range(24)]
    values, event, *_ = run(monkeypatch, tmp_path, entry, 3, source)
    # The fake transform copies the first 15 input words into the output.
    assert values == source[:15]
    assert event["workgroupCount"] == [1, 1, 1]


@pytest.mark.parametrize(
    "fault, overrides, message",
    [
        ("guard", {}, "output guard"),
        (None, {"n": 16}, "launch size"),
        (
            None,
            {"execution": {"workgroupCount": [2, 1, 1], "workgroupSize": [1, 32, 2]}},
            "dispatch",
        ),
    ],
)
def test_dispatch_refuses_changed_guards_sizes_and_grids(
    monkeypatch, tmp_path, fault, overrides, message
):
    source = [_complex_word(1.0, 2.0)] * 16
    with pytest.raises((ValueError, RuntimeError), match=message):
        run(
            monkeypatch,
            tmp_path,
            "fft_mem_256_float2_float2_n8_inv_0",
            2,
            source,
            fault,
            **overrides,
        )


def test_rader_tables_travel_with_poisoned_tails_and_are_checked(monkeypatch, tmp_path):
    entry = "rader_fft_mem_256_float2_float2_n17_inv_1"
    source = [_complex_word(index, 0.25) for index in range(34)]
    values, event, host, request = run(monkeypatch, tmp_path, entry, 2, source)
    assert values == source and event["fftMetadata"]["kind"] == "rader"
    inputs = request["inputs"]
    g_q, _ = fft_layout.rader_generator_tables(17)
    # OpenGL carries each short in an int and follows the table with poison.
    assert inputs["raders_g_qBinding"]["values"][:16] == g_q
    assert inputs["raders_g_qBinding"]["values"][16:] == [0x3FC0] * 32
    assert inputs["raders_b_qBinding"]["shape"] == [2 * (16 + 32)]
    assert inputs["rader_nBinding"]["values"] == [17]
    assert event["fftMetadata"]["elements"]["raders_g_minus_q"] == 16
    for fault, message in (
        ("generator", "generator tables"),
        ("spectrum", "kernel spectrum"),
    ):
        with pytest.raises(ValueError, match=message):
            run(monkeypatch, tmp_path, entry, 2, source, fault)
    with pytest.raises(ValueError, match="launch size"):
        run(monkeypatch, tmp_path, entry, 2, source, rader_n=16)
    # The staged output spans the 40-element reach of two 17-element rows;
    # a write into its tail never reaches MLX.
    values, event, _, request = run(monkeypatch, tmp_path, entry, 2, source, "tail")
    assert values == source and event["fftMetadata"]["footprint"]["out"] == 40
    assert request["inputs"]["outBinding"]["shape"] == [2 * (40 + 32)]
    assert request["inputs"]["inBinding"]["values"][2 * 34 :] == [0x3FC00000] * (
        2 * (6 + 32)
    )
    with pytest.raises(RuntimeError, match="output guard"):
        run(monkeypatch, tmp_path, entry, 2, source, "guard")


def test_the_host_routes_and_audits_stockham_and_rader_ffts():
    source = (HOST / "runtime.py").read_text()
    assert "fft_packages.FftPackageCache(" in source
    assert "if fft_dispatch.is_entry(entry):" in source
    assert lazy_package_evidence.family("fft_mem_256_float2_float2_n8_inv_0") == "fft"
    assert (
        lazy_package_evidence.family("rader_fft_mem_256_float2_float2_n17_inv_0")
        == "fft"
    )
    assert (
        lazy_package_evidence.family("bluestein_fft_mem_256_float2_float2_n128_inv_0")
        == "fft"
    )
    port = (HOST / "fft.inc").read_text()
    # Every fft.cpp route is ported: nothing is refused as unported.
    assert "fft_unported" not in port and "unported" not in port
    assert '"rader_fft_mem_"' in port and "pocketfft::c2c(" in port
    assert '"bluestein_fft_mem_"' in port and "fft_bluestein_tables(" in port
    assert '"four_step_mem_"' in port and "FFTFourStepParams" in port
    assert "void fft_multi_upload_bluestein(" in port
    assert '"generate_bluestein_twiddles"' in port and '"_precomputed"' in port
    assert "void FFT::eval_gpu" in port
    prepare = (HOST / "prepare.py").read_text()
    assert '"crosstl_fft.inc": (HERE / "fft.inc").read_bytes()' in prepare
    assert (
        '#include "mlx/backend/no_gpu/crosstl_fft.inc"' in (
            HOST / "backend.cpp"
        ).read_text()
    )


def test_threadgroups_past_the_z_limit_dispatch_at_the_declared_linear_size(
    monkeypatch, tmp_path
):
    entry = "fft_mem_1024_float2_float2_n1024_inv_0"
    assert fft_layout.signature(entry)["workgroupSize"] == (1, 1, 128)
    source = [_complex_word(index, 1.0) for index in range(2048)]
    values, event, _host, request = run(
        monkeypatch, tmp_path, entry, 2, source, declared=[128, 1, 1]
    )
    assert values == source
    assert request["execution"] == {
        "workgroupCount": [2, 1, 1],
        "workgroupSize": [128, 1, 1],
    }
    assert event["workgroupSize"] == [128, 1, 1]
    assert event["launchWorkgroupSize"] == [1, 1, 128]
    with pytest.raises(ValueError, match="declares another workgroup"):
        run(monkeypatch, tmp_path, entry, 2, source, declared=[64, 2, 1])


def test_bluestein_names_carry_the_convolution_size_and_freeze_its_constants():
    entry = "bluestein_fft_mem_256_float2_float2_n128_inv_0"
    for length in (47, 59):
        assert fft_layout.entry_name(length, False, "float2", "float2") == entry
    info = fft_layout.signature(entry)
    assert (info["kind"], info["n"], info["lengths"]) == ("bluestein", 128, (47, 59))
    # 128-point convolutions batch two to a threadgroup's 256 elements.
    assert info["workgroupSize"] == (1, 2, 32)
    constants = info["constants"]
    assert constants["is_power_of_2_"] is True
    assert constants["elems_per_thread_"] == 4
    assert (constants["radix_4_steps_"], constants["radix_2_steps_"]) == (3, 1)
    assert not any(constants[name] for name in fft_layout.RADER_CONSTANTS)
    assert constants[fft_layout.TWIDDLE_TABLE_CONSTANT] is False
    # fft.cpp sets the twiddle-table constant for complex transforms only.
    real = fft_layout.signature("bluestein_fft_mem_256_float_float2_n128_inv_0")
    assert fft_layout.TWIDDLE_TABLE_CONSTANT not in real["constants"]
    large = fft_layout.signature(fft_layout.entry_name(1031, True, "float2", "float"))
    assert (large["source"], large["workgroupSize"]) == (
        "bluestein_fft_mem_4096_float2_float",
        (1, 1, 512),
    )
    assert 2039 in large["lengths"] and 1031 in large["lengths"]
    # Every length a size convolves plans the same steps and threads.
    for size in (128, 256, 512, 1024, 2048, 4096):
        lengths = fft_layout.bluestein_lengths(size)
        assert lengths
        assert {
            fft_layout.compute_elems_per_thread(fft_layout.plan_fft(length))
            for length in lengths
        } == {
            fft_layout.signature(
                fft_layout.entry_name(lengths[0], False, "float2", "float2")
            )["constants"]["elems_per_thread_"]
        }


def test_bluestein_launches_span_the_transform_length():
    info = fft_layout.signature("bluestein_fft_mem_256_float_float2_n128_inv_0")
    assert fft_layout.extents(info, 3, 47) == {
        "in": 141,
        "out": 72,
        "w_q": 128,
        "w_k": 47,
    }
    assert fft_layout.footprint(info, 3, 47) == {"in": 141, "out": 72}
    with pytest.raises(ValueError, match="length"):
        fft_layout.extents(info, 3, 48)
    execution = fft_layout.launch(info, 3)
    assert execution == {"workgroupCount": [1, 1, 1], "workgroupSize": [1, 2, 32]}
    counts = {"in": 141, "out": 72, "w_q": 128, "w_k": 47}
    values = {"length": 47, "n": 128, "batch_size": 3}
    entry = "bluestein_fft_mem_256_float_float2_n128_inv_0"
    metadata = fft_layout.plan_launch(entry, counts, values, 72, execution)
    assert metadata["length"] == 47 and metadata["n"] == 128
    for changed in (
        {"length": 46},
        {"length": 64},
        {"n": 47},
        {"length": None},
    ):
        with pytest.raises(ValueError):
            fft_layout.plan_launch(entry, counts, {**values, **changed}, 72, execution)
    with pytest.raises(ValueError):
        fft_layout.plan_launch(entry, dict(counts, w_k=48), values, 72, execution)


def test_bluestein_tables_follow_compute_bluestein_constants():
    numpy = pytest.importorskip("numpy")
    for length, size in ((47, 128), (289, 1024), (2039, 4096)):
        chirp, spectrum = fft_layout.bluestein_tables(length, size)
        k = numpy.arange(-length + 1, length)
        padded = numpy.zeros(size, dtype=complex)
        padded[: 2 * length - 1] = numpy.exp(1j * numpy.pi * k**2 / length)
        assert numpy.allclose(spectrum, numpy.fft.fft(padded), atol=1e-9)
        assert numpy.allclose(
            chirp, numpy.exp(-1j * numpy.pi * numpy.arange(length) ** 2 / length)
        )


@pytest.mark.parametrize("entry", ["bluestein_fft_mem_256_float2_float2_n128_inv_0"])
def test_bluestein_tables_travel_and_are_checked(monkeypatch, tmp_path, entry):
    source = [_complex_word(index, -1.0) for index in range(2 * 47)]
    values, event, _host, request = run(monkeypatch, tmp_path, entry, 2, source)
    assert values == source
    assert request["inputs"]["lengthBinding"]["values"] == [47]
    assert request["inputs"]["nBinding"]["values"] == [128]
    assert len(request["inputs"]["w_qBinding"]["values"]) == 2 * (128 + 32)
    assert len(request["inputs"]["w_kBinding"]["values"]) == 2 * (47 + 32)
    assert event["fftMetadata"]["length"] == 47
    for fault, message in (("chirp", "w_k differs"), ("spectrum", "w_q differs")):
        with pytest.raises(ValueError, match=message):
            run(monkeypatch, tmp_path, entry, 2, source, fault)
    with pytest.raises(ValueError, match="length"):
        run(monkeypatch, tmp_path, entry, 2, source, length=46)


def test_the_metal_host_binds_the_largest_four_step_pass():
    # A 2**24-point pass binds 128 MiB of complex64 input and output, each
    # with its guard tail, past the Metal runtime's 256 MiB default.
    entry = "four_step_mem_4096_float2_float2_0_false_n4096_inv_0"
    info = fft_layout.signature(entry)
    spans = fft_layout.four_step_extents(info, 4096, 4096, 4096)
    bound = sum(spans.values()) + 2 * fft_dispatch.GUARD_COUNT
    assert 256 * 1024 * 1024 < bound * 8 <= runtime.METAL_BUFFER_BYTES


def test_twiddle_table_plans_name_precomputed_pipelines():
    entry = "bluestein_fft_mem_4096_float2_float2_n4096_inv_1_precomputed"
    assert fft_layout.entry_name(1031, True, "float2", "float2", True) == entry
    info = fft_layout.signature(entry)
    assert (
        info["precomputed"] and info["source"] == "bluestein_fft_mem_4096_float2_float2"
    )
    assert info["constants"][fft_layout.TWIDDLE_TABLE_CONSTANT] is True
    plain = fft_layout.signature(entry[: -len(fft_layout.PRECOMPUTED)])
    assert plain["constants"][fft_layout.TWIDDLE_TABLE_CONSTANT] is False
    assert {
        key: value
        for key, value in info["constants"].items()
        if key != fft_layout.TWIDDLE_TABLE_CONSTANT
    } == {
        key: value
        for key, value in plain["constants"].items()
        if key != fft_layout.TWIDDLE_TABLE_CONSTANT
    }
    # Only complex 4,096-point convolutions read the table.
    for n, types in ((47, ("float2", "float2")), (1031, ("float", "float2"))):
        with pytest.raises(ValueError):
            fft_layout.entry_name(n, False, *types, True)
    for name in (
        "bluestein_fft_mem_4096_float_float2_n4096_inv_0_precomputed",
        "bluestein_fft_mem_2048_float2_float2_n2048_inv_0_precomputed",
        "fft_mem_4096_float2_float2_n4096_inv_0_precomputed",
    ):
        assert not fft_dispatch.is_entry(name)
    # w_q holds the 584-element table past the 4,096-point spectrum.
    spans = fft_layout.extents(info, 1024, 1031)
    assert spans["w_q"] == 4096 + 584 and spans["w_k"] == 1031
    execution = fft_layout.launch(info, 1024)
    values = {"length": 1031, "n": 4096, "batch_size": 1024}
    metadata = fft_layout.plan_launch(entry, spans, values, spans["out"], execution)
    assert metadata["batchSize"] == 1024
    # fft.cpp reads the table for batches of 1,024 or more, and only then.
    fewer = fft_layout.extents(info, 1023, 1031)
    with pytest.raises(ValueError, match="twiddle-table"):
        fft_layout.plan_launch(
            entry,
            fewer,
            dict(values, batch_size=1023),
            fewer["out"],
            fft_layout.launch(info, 1023),
        )
    plain_entry = entry[: -len(fft_layout.PRECOMPUTED)]
    plain_spans = fft_layout.extents(plain, 1024, 1031)
    with pytest.raises(ValueError, match="twiddle-table"):
        fft_layout.plan_launch(
            plain_entry, plain_spans, values, plain_spans["out"], execution
        )


def test_the_twiddle_table_follows_generate_bluestein_twiddles():
    import cmath
    import math

    table = fft_layout.bluestein_twiddles()
    assert len(table) == fft_layout.BLUESTEIN_TWIDDLE_TABLE_SIZE == 8 + 64 + 512
    for index, (p, k) in ((0, (8, 0)), (7, (8, 7)), (8, (64, 0)), (71, (64, 63))):
        assert table[index] == cmath.exp(complex(0, -2.0 * math.pi * k / (8 * p)))
    assert table[72 + 511] == cmath.exp(complex(0, -2.0 * math.pi * 511 / 4096))
    info = fft_layout.signature(fft_layout.TWIDDLE_ENTRY)
    assert info["workgroupSize"] == (584, 1, 1) and info["constants"] == {}
    assert fft_layout.parameters(fft_layout.TWIDDLE_ENTRY) == ("twiddles",)
    assert fft_layout.output(fft_layout.TWIDDLE_ENTRY) == "twiddles"
    assert (
        fft_layout.parameter_type(fft_layout.TWIDDLE_ENTRY, "twiddles") == "complex64"
    )
    subscript, _offset = fft_layout.opengl_index_assertions(fft_layout.TWIDDLE_ENTRY)
    assert (subscript["maximum"], subscript["indexed"]) == (583, "crosstl_resource")
    execution = {"workgroupCount": [1, 1, 1], "workgroupSize": [584, 1, 1]}
    counts = {"twiddles": 584}
    assert (
        fft_layout.plan_launch(fft_layout.TWIDDLE_ENTRY, counts, {}, 584, execution)[
            "footprint"
        ]
        == counts
    )
    for changed in (
        ({"twiddles": 583}, 584, execution),
        (counts, 583, execution),
        (counts, 584, dict(execution, workgroupSize=[512, 1, 1])),
        (counts, 584, dict(execution, workgroupCount=[2, 1, 1])),
    ):
        with pytest.raises(ValueError):
            fft_layout.plan_launch(
                fft_layout.TWIDDLE_ENTRY, changed[0], {}, *changed[1:]
            )


def test_the_twiddle_kernel_writes_its_table(monkeypatch, tmp_path):
    entry = fft_layout.TWIDDLE_ENTRY
    table = [
        _complex_word(value.real, value.imag)
        for value in fft_layout.bluestein_twiddles()
    ]
    memory = (ctypes.c_uint64 * 584)()
    array = (runtime.Buffer * 1)(
        runtime.Buffer(b"twiddles", b"complex64", ctypes.addressof(memory), 584, 1)
    )
    host = SimpleNamespace(
        ffts=FakeCache("opengl"),
        target="opengl",
        trace=tmp_path / "dispatch.jsonl",
        trace_values=True,
        dispatch_count=0,
    )

    def execute(_, request):
        guard = element_storage.unpack(
            "complex64", "opengl", request["inputs"]["twiddlesBinding"]["values"]
        )[584:]
        return SimpleNamespace(
            status="ok",
            outputs={
                "twiddlesBinding": element_storage.packet(
                    "complex64", "opengl", table + guard
                )
            },
            details={"request": {}},
        )

    monkeypatch.setattr(
        fft_dispatch,
        "build_native_loader_dispatch_request",
        lambda descriptor, directory, inputs, outputs, execution, **_: {
            "inputs": inputs
        },
    )
    monkeypatch.setattr(fft_dispatch, "execute", execute)
    launch = runtime.Launch(
        (ctypes.c_uint32 * 3)(1, 1, 1), (ctypes.c_uint32 * 3)(584, 1, 1)
    )
    fft_dispatch.dispatch(host, entry, array, 1, 584, launch)
    assert list(memory) == table and host.dispatch_count == 1
    event = json.loads(host.trace.read_text().splitlines()[-1])
    assert event["inputHash"] is None and event["fftMetadata"]["kind"] == "twiddles"
    bad = runtime.Launch(
        (ctypes.c_uint32 * 3)(1, 1, 1), (ctypes.c_uint32 * 3)(512, 1, 1)
    )
    with pytest.raises(ValueError):
        fft_dispatch.dispatch(host, entry, array, 1, 584, bad)


def test_twiddle_table_tables_are_checked(monkeypatch, tmp_path):
    entry = "bluestein_fft_mem_4096_float2_float2_n4096_inv_0_precomputed"
    source = [_complex_word(index % 5, 1.0) for index in range(1024 * 1031)]
    values, event, _host, request = run(
        monkeypatch, tmp_path, entry, 1024, source, transform_length=1031
    )
    assert values == source
    assert len(request["inputs"]["w_qBinding"]["values"]) == 2 * (4096 + 584 + 32)
    with pytest.raises(ValueError, match="w_q differs"):
        run(
            monkeypatch,
            tmp_path,
            entry,
            1024,
            source,
            "twiddle",
            transform_length=1031,
        )


def _table_buffers(memory):
    return {
        key: SimpleNamespace(data=ctypes.addressof(data), count=len(data))
        for key, data in memory.items()
    }


@pytest.mark.parametrize("count", [15, 17])
def test_rader_spectrum_requires_the_exact_number_of_words(count):
    entry = "rader_fft_mem_256_float2_float2_n17_inv_1"
    memory = rader_tables(17)
    spectrum = memory["raders_b_q"]
    assert len(spectrum) == 16
    memory["raders_b_q"] = (ctypes.c_uint64 * count)(*spectrum[:count])
    with pytest.raises(ValueError, match="kernel spectrum"):
        fft_dispatch.check_tables(entry, _table_buffers(memory))


@pytest.mark.parametrize(
    "entry, name, index, message",
    [
        (
            "rader_fft_mem_256_float2_float2_n17_inv_1",
            "raders_b_q",
            3,
            "kernel spectrum",
        ),
        ("bluestein_fft_mem_256_float2_float2_n128_inv_0", "w_k", 1, "w_k differs"),
        ("bluestein_fft_mem_256_float2_float2_n128_inv_0", "w_q", 5, "w_q differs"),
        (
            "bluestein_fft_mem_4096_float2_float2_n4096_inv_0_precomputed",
            "w_q",
            4105,
            "w_q differs",
        ),
    ],
)
@pytest.mark.parametrize("part", [0, 1])
def test_fft_rejects_nan_in_either_table_component(entry, name, index, message, part):
    info = fft_layout.signature(entry)
    if info["kind"] == "rader":
        memory = rader_tables(info["raderN"])
    else:
        length = 1031 if info["precomputed"] else 47
        memory = bluestein_tables(length, info["n"], precomputed=info["precomputed"])
        memory["length"] = (ctypes.c_int32 * 1)(length)
    supplied = _table_buffers(memory)
    fft_dispatch.check_tables(entry, supplied)
    components = list(struct.unpack("<ff", struct.pack("<Q", memory[name][index])))
    components[part] = float("nan")
    memory[name][index] = _complex_word(*components)
    with pytest.raises(ValueError, match=message):
        fft_dispatch.check_tables(entry, supplied)


def test_metal_twiddle_package_requires_the_configured_workgroup(tmp_path):
    cache = fft_packages.FftPackageCache(tmp_path, tmp_path / "cache", "metal")
    entry = fft_layout.TWIDDLE_ENTRY
    size = list(fft_layout.workgroup_size(entry))
    execution = {"sourceEntryPoints": [entry], "workgroupSize": size}
    assert cache.translated_workgroup_size(entry, {"execution": execution}) == size
    with pytest.raises(ValueError):
        cache.translated_workgroup_size(entry, {})
    with pytest.raises(ValueError):
        cache.translated_workgroup_size(
            entry, {"execution": {**execution, "sourceEntryPoints": ["other"]}}
        )
