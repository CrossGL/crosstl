import argparse
import hashlib
import json
import platform
import re
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
import yaml

from demos.integrations.mlx.ci_conditions import job_condition
from demos.integrations.mlx.portable_host import (
    gather_layout,
    gather_packages,
    trace_records,
    upstream_module_groups,
    upstream_subtest_shards,
    upstream_test_seeds,
    verify,
    verify_bitwise,
    verify_random,
    verify_scatter,
    verify_selection,
    verify_slice_updates,
    verify_upstream_ops,
)

ops = verify_upstream_ops


def shard_record(name, *, native):
    _, shard, count = upstream_subtest_shards.parse(name)
    if shard is None:
        return {}
    total = 240 if native else 0
    selected = upstream_subtest_shards.expected_selection(shard, count, total)
    return {
        "subtests": {
            "shard": shard,
            "count": count,
            "total": total,
            "selected": selected,
        }
    }


def records(*, native):
    skipped = set() if native else set(ops.GPU_ONLY_TESTS)
    if platform.system() == "Windows":
        skipped |= ops.WINDOWS_SKIPPED_TESTS
    silent = ops.NO_DISPATCH_TESTS | skipped
    return {
        "tests": [
            {
                "test": name,
                "testsRun": 1,
                "failures": 0,
                "errors": 0,
                "skips": int(name in skipped),
                "dispatchCount": 3 if native and name not in silent else 0,
                **shard_record(name, native=native),
            }
            for name in ops.UPSTREAM_TESTS
        ]
    }


@pytest.mark.parametrize("count", [-1, 1.0, True, 0, None])
def test_a_warm_dispatch_count_must_be_a_positive_integer(count):
    record = records(native=True)
    test = next(item for item in record["tests"] if item["test"] in ops.WARMED_TESTS)
    test["warmDispatchCount"] = count
    with pytest.raises(ValueError, match="warmDispatchCount"):
        ops.validate_upstream(record, native=True)


@pytest.mark.parametrize("native, warmed", [(False, True), (True, False)])
def test_only_the_designated_native_kernel_may_claim_warm_dispatches(native, warmed):
    record = records(native=native)
    test = next(
        item for item in record["tests"] if (item["test"] in ops.WARMED_TESTS) == warmed
    )
    test["warmDispatchCount"] = 1
    with pytest.raises(ValueError, match="warmDispatchCount"):
        ops.validate_upstream(record, native=native)


@pytest.mark.parametrize("native", [False, True])
def test_gguf_tests_must_skip_only_on_windows(monkeypatch, native):
    assert ops.WINDOWS_SKIPPED_TESTS <= set(ops.UPSTREAM_TESTS)
    systems = {}
    for system in ("Windows", "Linux"):
        monkeypatch.setattr(platform, "system", lambda system=system: system)
        systems[system] = records(native=native)
        ops.validate_upstream(systems[system], native=native)
    for system, other in (("Windows", "Linux"), ("Linux", "Windows")):
        monkeypatch.setattr(platform, "system", lambda system=system: system)
        with pytest.raises(ValueError, match="test_load_gguf_quantized"):
            ops.validate_upstream(systems[other], native=native)


@pytest.mark.parametrize("native", [False, True])
def test_upstream_gpu_only_tests_skip_only_on_the_cpu(native):
    assert ops.GPU_ONLY_TESTS <= set(ops.UPSTREAM_TESTS)
    assert not ops.GPU_ONLY_TESTS & ops.NO_DISPATCH_TESTS
    record = records(native=native)
    ops.validate_upstream(record, native=native)
    for item in record["tests"]:
        if item["test"] in ops.GPU_ONLY_TESTS:
            # A CPU run must skip it; a native run must not.
            item["skips"] = int(native)
            with pytest.raises(ValueError, match="Unchanged upstream test failed"):
                ops.validate_upstream(record, native=native)
            item["skips"] = int(not native)


def test_upstream_op_tests_without_dispatches_are_exact():
    assert ops.NO_DISPATCH_TESTS == {
        "test_fast.TestFast.test_layer_norm_dim_check",
        "test_reduce.TestReduce.test_zero_size",
        "test_fft.TestFFT.test_fft_throws",
        "test_conv.TestConv.test_basic_grad_shapes",
        "test_fast_gated_delta.TestGatedDelta.test_gated_delta_dtypes",
        "test_einsum.TestEinsum.test_simple_path",
        "test_einsum.TestEinsum.test_longer_paths",
    }
    assert ops.NO_DISPATCH_TESTS <= set(ops.UPSTREAM_TESTS)
    for native in (True, False):
        ops.validate_upstream(records(native=native), native=native)
    for name in sorted(ops.NO_DISPATCH_TESTS):
        record = records(native=True)
        for item in record["tests"]:
            if item["test"] == name:
                # These checks must never reach a kernel.
                item["dispatchCount"] = 1
        with pytest.raises(ValueError, match=name):
            ops.validate_upstream(record, native=True)


def test_einsum_dispatches_are_required_only_for_evaluated_results():
    prefix = "test_einsum.TestEinsum.test_"
    searches = {prefix + "simple_path", prefix + "longer_paths"}
    methods = {name for name in ops.GROUPS["modules"] if name.startswith(prefix)}
    assert len(methods) == 12 and searches < methods
    for name in sorted(methods):
        dispatches = int(name not in searches)
        passed = unittest.FunctionTestCase(lambda: None).run()
        item = ops._test_record(name, passed, None, dispatches, 1)
        record = {"tests": [item]}
        ops.validate_upstream(record, native=True, inventory=(name,))
        item["dispatchCount"] = 1 - dispatches
        with pytest.raises(ValueError, match=name):
            ops.validate_upstream(record, native=True, inventory=(name,))


def test_upstream_op_inventory_is_unique_and_not_run_elsewhere():
    assert len(ops.UPSTREAM_TESTS) == len(set(ops.UPSTREAM_TESTS)) == 605
    assert all(
        name.startswith(
            (
                "test_ops.TestOps.test_",
                "test_reduce.TestReduce.test_",
                "test_bf16.TestBF16.test_",
                "test_fast.TestFast.test_",
                "test_blas.TestBlas.test_",
                "test_quantized.TestQuantized.test_",
                "test_losses.TestLosses.test_",
                "test_einsum.TestEinsum.test_",
                "test_init.TestInit.test_",
                "test_linalg.TestLinalg.test_",
                "test_tree.TestTreeUtils.test_",
                "test_fft.TestFFT.test_",
                "test_conv.TestConv.test_",
                "test_conv_transpose.TestConvTranspose.test_",
                "test_array.TestArray.test_",
                "test_array.TestEquality.test_",
                "test_array.TestInequality.test_",
                "test_autograd.TestAutograd.test_",
                "test_compile.TestCompile.test_",
                "test_nn.TestBase.test_",
                "test_nn.TestLayers.test_",
                "test_vmap.TestVmap.test_",
                "test_eval.TestEval.test_",
                "test_threads.TestThreads.test_",
                "test_export_import.TestExportImport.test_",
                "test_load.TestLoad.test_",
                "test_optimizers.TestOptimizers.test_",
                "test_optimizers.TestSchedulers.test_",
                "test_random.TestRandom.test_",
                "test_device.TestDevice.test_",
                "test_device.TestStream.test_",
                "test_memory.TestMemory.test_",
                "test_constants.TestConstants.test_",
                "test_upsample.TestUpsample.test_",
                "test_fast_sdpa.TestFastSDPA.test_",
                "test_fast_gated_delta.TestGatedDelta.test_",
            )
        )
        for name in ops.UPSTREAM_TESTS
    )
    tail = (
        ops.MODULE_TESTS
        + ops.CONV_TESTS
        + ops.ARRAY_TESTS
        + ops.AUTOGRAD_TESTS
        + ops.COMPILE_TESTS
        + upstream_module_groups.NN_TESTS
        + upstream_module_groups.TRANSFORM_TESTS
        + upstream_module_groups.SERIALIZATION_TESTS
        + upstream_module_groups.TRAINING_TESTS
        + upstream_module_groups.ROPE_TESTS
        + upstream_module_groups.FFT_TESTS
        + upstream_module_groups.HADAMARD_TESTS
        + upstream_module_groups.GATED_DELTA_TESTS
        + upstream_module_groups.GATED_DELTA_VJP_TESTS
        + upstream_module_groups.SDPA_TESTS
        + upstream_module_groups.ATTENTION_TESTS
        + upstream_module_groups.ATTENTION_2_TESTS
        + upstream_module_groups.ATTENTION_3_TESTS
        + upstream_module_groups.ATTENTION_SWEEP_TESTS
        + upstream_module_groups.CUSTOM_KERNEL_TESTS
        + upstream_module_groups.TORCH_CONV_TESTS
        + upstream_module_groups.TORCH_LAYER_TESTS
        + upstream_module_groups.TORCH_UPSAMPLE_TESTS
    )
    assert ops.UPSTREAM_TESTS[-len(tail) :] == tail
    elsewhere = (
        set(verify.UPSTREAM_TESTS)
        | set(verify_random.UPSTREAM_TESTS)
        | {verify_selection.UPSTREAM_TEST}
        | set(verify_scatter.UPSTREAM_TESTS)
        | set(verify_slice_updates.UPSTREAM_TESTS)
    )
    assert not elsewhere & set(ops.UPSTREAM_TESTS)


def test_every_target_runs_every_upstream_op_test_in_order():
    # The host translates each scan with its launch's exact sizes, which
    # bound OpenGL's strided reverse rows, and OpenGL's base-two and decimal
    # logarithms run through the profiled base-two helper, so test_scans and
    # test_unary_ops_from_non_array run. Both targets schedule the sorted
    # gather's row tiles and run the arg reductions of every width.
    assert ops.TARGET_EXCLUSIONS == {}
    sorted_gather = {
        "test_blas.TestBlas.test_gather_mm_sorted",
        "test_blas.TestBlas.test_gather_mm_sorted_vjp",
    }
    arg_reductions = {
        "test_ops.TestOps.test_argmin_argmax",
        "test_reduce.TestReduce.test_arg_reduce",
        "test_bf16.TestBF16.test_arg_reduction_ops",
    }
    assert sorted_gather < set(ops.GROUPS["blas-gather"])
    for target in ("metal", "directx", "opengl"):
        assert ops.upstream_tests(target, "blas-gather") == ops.GROUPS["blas-gather"]
    assert ops.upstream_tests("metal") == ops.UPSTREAM_TESTS
    assert ops.upstream_tests("directx") == ops.UPSTREAM_TESTS
    opengl = ops.upstream_tests("opengl")
    assert opengl == ops.UPSTREAM_TESTS and len(opengl) == 605
    assert {
        "test_ops.TestOps.test_scans",
        "test_ops.TestOps.test_unary_ops_from_non_array",
    } <= set(opengl)
    assert (arg_reductions | sorted_gather) <= set(opengl)
    record = {"tests": records(native=True)["tests"]}
    ops.validate_upstream(record, native=True, inventory=opengl)
    record["tests"] = [
        item
        for item in record["tests"]
        if item["test"] != "test_ops.TestOps.test_scans"
    ]
    with pytest.raises(ValueError, match="inventory"):
        ops.validate_upstream(record, native=True, inventory=opengl)


def test_upstream_op_groups_partition_the_inventory():
    assert list(ops.GROUPS) == [
        "operations",
        "normalization",
        "reductions",
        "blas",
        "reduction-dtypes",
        "reduction-permutations",
        "blas-wide",
        "blas-gather",
        "blas-gather-blocks",
        "blas-gather-quantized",
        "blas-masked",
        "sorting",
        "modules",
        "conv",
        "array",
        "autograd",
        "compile",
        "nn",
        "transforms",
        "serialization",
        "training",
        "rope",
        "fft",
        "gated-delta",
        "gated-delta-vjp",
        "sdpa",
        "attention",
        "attention-2",
        "attention-3",
        "attention-sweep-1",
        "attention-sweep-2",
        "attention-sweep-3",
        "custom-kernels",
        "torch-conv",
        "torch-layers",
        "torch-upsample",
    ]
    assert all(
        len(ops.GROUP_TESTS[group]) == 1
        for group in (
            "reduction-dtypes",
            "reduction-permutations",
            "blas-gather-blocks",
            "blas-masked",
        )
    )
    for group, tests in ops.GROUP_TESTS.items():
        assert ops.GROUPS[group] == tests
    combined = [name for group in ops.GROUPS.values() for name in group]
    assert sorted(combined) == sorted(ops.UPSTREAM_TESTS)
    assert len(combined) == len(set(combined))
    assert all(name.startswith("test_fast.") for name in ops.GROUPS["normalization"])
    assert len(ops.GROUPS["normalization"]) == 9
    assert len(ops.GROUPS["reductions"]) == 11
    assert not set(ops.GROUPS["reductions"]) & {
        name for tests in ops.GROUP_TESTS.values() for name in tests
    }
    assert all(name.startswith("test_reduce.") for name in ops.GROUPS["reductions"])
    blas = {
        "blas": 19,
        "blas-wide": 2,
        "blas-gather": 7,
        "blas-gather-blocks": 1,
        "blas-gather-quantized": 2,
        "blas-masked": 1,
    }
    # The gathered group also runs the quantized gathered product's gradient,
    # and the gathered quantized products run in a group of their own.
    quantized = tuple(
        "test_quantized.TestQuantized." + name
        for name in (
            "test_gather_matmul_grad",
            "test_gather_qmm",
            "test_gather_qmm_matrix_path",
        )
    )
    for group, count in blas.items():
        assert len(ops.GROUPS[group]) == count
        names = [name for name in ops.GROUPS[group] if name not in quantized]
        assert all(name.startswith("test_blas.") for name in names)
    assert ops.GROUPS["blas-gather"][-1:] == quantized[:1]
    assert ops.GROUPS["blas-gather-quantized"] == quantized[1:]
    assert not any(
        name.startswith(
            (
                "test_fast.",
                "test_reduce.",
                "test_blas.",
                *{name.split(".")[0] + "." for name in ops.MODULE_TESTS},
            )
        )
        for name in ops.GROUPS["operations"]
    )
    # The module tests run together, and only they run in their group.
    assert ops.GROUPS["modules"] == ops.MODULE_TESTS
    assert len(ops.MODULE_TESTS) == 53
    assert [name for name in ops.MODULE_TESTS if "cross_entropy" in name] == [
        "test_losses.TestLosses.test_binary_cross_entropy",
        "test_losses.TestLosses.test_cross_entropy",
        "test_fast.TestFast.test_cross_entropy",
        "test_fast.TestFast.test_cross_entropy_grad",
    ]
    assert ops.upstream_tests("opengl", "modules") == ops.MODULE_TESTS
    assert ops.GROUPS["conv"] == ops.CONV_TESTS and len(ops.CONV_TESTS) == 11
    # The transposed convolutions' unfold tiling joins them; the pinned suite
    # runs it only where mx.metal.is_available().
    assert ops.CONV_TESTS[-1] == (
        "test_conv_transpose.TestConvTranspose.test_conv_transpose_unfold_tiling"
    )
    assert ops.CONV_TESTS[-1] in ops.METAL_PATH_TESTS
    assert ops.upstream_tests("directx", "conv") == ops.CONV_TESTS
    # The array, autograd and compile modules each run alone in their group.
    for group, tests, module, count in (
        ("array", ops.ARRAY_TESTS, "test_array.", 43),
        ("autograd", ops.AUTOGRAD_TESTS, "test_autograd.", 45),
        ("compile", ops.COMPILE_TESTS, "test_compile.", 55),
    ):
        assert ops.GROUPS[group] == tests and len(tests) == count
        assert all(name.startswith(module) for name in tests)
        assert ops.upstream_tests("opengl", group) == tests
    # The GPU methods of whole modules run by module family, each family in
    # a group of its own.
    for group, modules, count in (
        ("nn", ("test_nn.",), 41),
        ("transforms", ("test_vmap.", "test_eval.", "test_threads."), 38),
        ("serialization", ("test_export_import.", "test_load."), 33),
        (
            "training",
            (
                "test_optimizers.",
                "test_random.",
                "test_bf16.",
                "test_device.",
                "test_memory.",
                "test_constants.",
            ),
            35,
        ),
        ("rope", ("test_fast.", "test_upsample."), 9),
        # The Walsh-Hadamard transforms of test_ops run with the FFTs.
        ("fft", ("test_fft.", "test_ops."), 14),
        ("gated-delta", ("test_fast_gated_delta.",), 2),
        ("gated-delta-vjp", ("test_fast_gated_delta.",), 1),
        ("sdpa", ("test_fast_sdpa.",), 6),
        ("attention", ("test_fast_sdpa.",), 4),
        ("attention-2", ("test_fast_sdpa.",), 6),
        ("attention-3", ("test_fast_sdpa.",), 2),
        ("attention-sweep-1", ("test_fast_sdpa.",), 1),
        ("attention-sweep-2", ("test_fast_sdpa.",), 1),
        ("attention-sweep-3", ("test_fast_sdpa.",), 1),
        (
            "custom-kernels",
            ("test_fast.", "test_eval.", "test_export_import."),
            13,
        ),
        ("torch-conv", ("test_conv.", "test_conv_transpose."), 18),
        (
            "torch-layers",
            ("test_bf16.", "test_nn.", "test_optimizers.", "test_upsample."),
            5,
        ),
        ("torch-upsample", ("test_upsample.",), 2),
    ):
        tests = upstream_module_groups.GROUPS[group]
        assert ops.GROUPS[group] == tests and len(tests) == count
        assert {name.split(".")[0] + "." for name in tests} == set(modules)
        assert ops.upstream_tests("opengl", group) == tests
    # The rotary embedding tests are test_fast methods, but not normalization.
    assert not set(ops.GROUPS["rope"]) & set(ops.GROUPS["normalization"])
    # Every slice update reduction's gradient and both shapeless tests that
    # count reduced elements with NumberOfElements run here.
    assert {
        "test_autograd.TestAutograd.test_slice_update_" + name + "_vjp"
        for name in ("add", "max", "min", "multiply")
    } <= set(ops.AUTOGRAD_TESTS)
    assert {
        "test_compile.TestCompile.test_shapeless_mean",
        "test_compile.TestCompile.test_shapeless_compile_reduce_after_gather",
    } <= set(ops.COMPILE_TESTS)
    # Both tests that slice at array start indices reach the translated
    # dynamic offset kernel.
    assert "test_ops.TestOps.test_dynamic_slicing" in ops.GROUPS["operations"]
    assert (
        "test_autograd.TestAutograd.test_jvp_with_partly_traced_inputs"
        in ops.AUTOGRAD_TESTS
    )
    # Boolean-mask assignment, its vmap and a jvp through it reach the
    # translated masked_assign kernel.
    assert {
        "test_array.TestArray.test_setitem_with_boolean_mask",
        "test_autograd.TestAutograd.test_jvp_with_constant_inputs",
        "test_vmap.TestVmap.test_vmap_masked_scatter",
    } <= set(ops.UPSTREAM_TESTS)
    for target in ("metal", "directx", "opengl"):
        grouped = [
            name for group in ops.GROUPS for name in ops.upstream_tests(target, group)
        ]
        assert sorted(grouped) == sorted(ops.upstream_tests(target))
        for group in ops.GROUPS:
            selected = ops.upstream_tests(target, group)
            assert list(selected) == [
                name for name in ops.upstream_tests(target) if name in selected
            ]
    with pytest.raises(ValueError, match="Unknown upstream op group"):
        ops.upstream_tests("metal", "fast")
    # The operation tests own the rejection check and the indexing requirement.
    assert ops.negative_checks(None) == ops.negative_checks("operations")
    assert ops.negative_checks("operations") == ops.NEGATIVE_CHECKS
    for group in set(ops.GROUPS) - {"operations"}:
        assert ops.negative_checks(group) == {}
        assert not ops.requires_indexing(group)
    assert ops.requires_indexing(None) and ops.requires_indexing("operations")


def test_upstream_op_workers_receive_their_group(tmp_path, monkeypatch):
    commands = []

    def run(command, **_):
        commands.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(ops.subprocess, "run", run)
    args = ops.parse(
        [
            *(
                item
                for name in (
                    "mlx-root",
                    "packages",
                    "random",
                    "bitwise",
                    "selection",
                    "absolute",
                    "integer64",
                    "slice-updates",
                    "output-dir",
                )
                for item in ("--" + name, str(tmp_path / name))
            ),
            "--reductions",
            str(tmp_path / "reductions"),
            "--group",
            "normalization",
        ]
    )
    assert args.group == "normalization"
    ops.run_worker(args, tmp_path, "native")
    (command,) = commands
    assert command[command.index("--group") + 1] == "normalization"
    assert command[command.index("--worker") + 1] == "native"
    assert "--seed" not in command
    args.group = None
    args.seed = (1 << 64) - 1
    ops.run_worker(args, tmp_path, "cpu")
    assert "--group" not in commands[-1]
    assert commands[-1][commands[-1].index("--seed") + 1] == str((1 << 64) - 1)


def test_a_failed_worker_reports_the_run_seed_for_replay(tmp_path, monkeypatch):
    args = SimpleNamespace(
        output_dir=tmp_path / "evidence",
        group="compile",
        seed=0,
        packages=tmp_path,
        mlx_root=tmp_path,
    )
    monkeypatch.setattr(ops, "verify_prepared", lambda _: {})
    monkeypatch.setattr(ops, "package_target", lambda _: "opengl")
    monkeypatch.setattr(ops, "upstream_test_sources", lambda *_: {})
    monkeypatch.setattr(ops, "load_indexes", lambda _: ("opengl", {}, ()))
    name = "test_compile.TestCompile.test_compile_many_inputs"
    test_seed = upstream_test_seeds.test_seed(args.seed, name)

    def worker(_, output, mode):
        (output / f"{mode}.stderr").write_text(f"test seed {test_seed}")
        return {"returncode": int(mode == "native")}

    monkeypatch.setattr(ops, "run_worker", worker)
    with pytest.raises(RuntimeError, match="--seed 0 ") as caught:
        ops.verify(args)
    evidence = json.loads((args.output_dir / "evidence.json").read_text())
    assert evidence["seed"] == 0 and not evidence["passed"]
    assert evidence["error"] == str(caught.value)
    assert str(test_seed) not in evidence["error"]


def test_a_test_with_a_time_limit_finds_its_kernel_translated():
    host = SimpleNamespace(dispatch_count=5)

    def evaluate(value):
        assert value == [2.0]
        host.dispatch_count += 1

    mx = SimpleNamespace(
        array=_Array,
        compile=lambda function: function,
        eval=evaluate,
    )
    assert set(ops.WARMED_TESTS) <= set(ops.UPSTREAM_TESTS)
    for name in ops.WARMED_TESTS:
        assert ops.warm_dispatches(mx, None, name) == 0
        assert ops.warm_dispatches(mx, host, name) == 1
    assert ops.warm_dispatches(mx, host, "test_ops.TestOps.test_softmax") == 0


class _Array(list):
    def __add__(self, value):
        return [item + value for item in self]


def test_upstream_tests_replay_from_the_recorded_run_seed():
    seeds = upstream_test_seeds
    names = ops.upstream_tests("metal", "attention-2")
    derived = [seeds.test_seed(7, name) for name in names]
    # Each test's seed depends on the run seed and its own name only, so a
    # test replays alone, and the CPU and native workers draw the same inputs.
    assert derived == [seeds.test_seed(7, name) for name in reversed(names)][::-1]
    assert len(set(derived)) == len(names)
    assert all(0 <= value < 1 << 64 for value in derived)
    assert seeds.test_seed(8, names[0]) != derived[0]
    assert seeds.parse_seed(str((1 << 64) - 1)) == (1 << 64) - 1
    for text in ("-1", str(1 << 64)):
        with pytest.raises(argparse.ArgumentTypeError):
            seeds.parse_seed(text)


def test_fixed_input_tests_draw_the_inputs_of_their_recorded_run_seed():
    seeds = upstream_test_seeds
    assert seeds.FIXED_RUN_SEEDS == {
        "test_ops.TestOps.test_softmax": 0,
        "test_blas.TestBlas.test_segmented_mm": 1,
        "test_blas.TestBlas.test_block_masked_matmul": 2,
        "test_ops.TestOps.test_divmod": 0,
        "test_ops.TestOps.test_scans": 0,
        "test_quantized.TestQuantized.test_gather_matmul_grad": 0,
        "test_fast.TestFast.test_layer_norm_grad_no_bias": 0,
    }
    assert set(seeds.FIXED_RUN_SEEDS) <= set(ops.upstream_tests("metal"))
    assert seeds.test_seed(0, "test_ops.TestOps.test_softmax") == 13239174713553859637
    for name, run_seed in seeds.FIXED_RUN_SEEDS.items():
        fixed = seeds.test_seed(run_seed, name)
        assert {seeds.test_seed(seed, name) for seed in (1, 7, (1 << 64) - 1)} == {
            fixed
        }
    # The seed is the recorded run seed's own derivation, so the stock MLX
    # measurement replays with the same inputs.
    digest = hashlib.sha256(b"2:test_blas.TestBlas.test_block_masked_matmul")
    assert seeds.test_seed(9, "test_blas.TestBlas.test_block_masked_matmul") == (
        int.from_bytes(digest.digest()[:8], "little")
    )
    # Every other test still draws the inputs of the run seed.
    other = "test_ops.TestOps.test_sort"
    assert seeds.test_seed(7, other) != seeds.test_seed(0, other)


SHARDED_MODULE = """
import unittest
from itertools import product

VISITED = []


class Sweep(unittest.TestCase):
    def test_cases(self):
        for left, right in product(range(4), "ab"):
            with self.subTest(left=left, right=right):
                VISITED.append((left, right))
                self.assertLess(left, 4)

    @unittest.skip("needs a GPU")
    def test_skipped(self):
        for case in product(range(3)):
            VISITED.append(case)
"""


def test_upstream_test_shards_run_each_subtest_once_in_order(tmp_path, monkeypatch):
    shards = upstream_subtest_shards
    names = shards.shard_names("sharded_sweep.Sweep.test_cases", 3)
    assert names == tuple(f"sharded_sweep.Sweep.test_cases[{k}/3]" for k in (1, 2, 3))
    assert shards.parse(names[1]) == ("sharded_sweep.Sweep.test_cases", 2, 3)
    assert shards.parse("a.B.test_c") == ("a.B.test_c", None, None)
    for name in ("a.B.test_c[0/3]", "a.B.test_c[4/3]", "a.B.test_c[1/1]", "a.B.c[1/x]"):
        with pytest.raises(ValueError, match="Malformed"):
            shards.parse(name)
    with pytest.raises(ValueError, match="two shards"):
        shards.shard_names("a.B.test_c", 1)
    (tmp_path / "sharded_sweep.py").write_text(SHARDED_MODULE, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    from itertools import product

    import sharded_sweep

    original = sharded_sweep.product
    ran = []
    for name in names:
        sharded_sweep.VISITED.clear()
        result, tally = ops.run_upstream_test(name)
        assert result.wasSuccessful() and result.testsRun == 1
        assert sharded_sweep.product is original
        ran.extend(sharded_sweep.VISITED)
        _, shard, _ = shards.parse(name)
        assert tally == {
            "shard": shard,
            "count": 3,
            "total": 8,
            "selected": len(range(shard - 1, 8, 3)),
        }
        shards.validate(name, tally, ran=True)
    # The shards interleave, so together they run every case exactly once.
    assert sorted(ran) == sorted(product(range(4), "ab"))
    assert len(ran) == len(set(ran)) == 8
    # A method skipped as a whole draws no case.
    sharded_sweep.VISITED.clear()
    result, tally = ops.run_upstream_test("sharded_sweep.Sweep.test_skipped[1/2]")
    assert len(result.skipped) == 1 and not sharded_sweep.VISITED
    shards.validate("sharded_sweep.Sweep.test_skipped[1/2]", tally, ran=False)
    with pytest.raises(ValueError, match="wrong subtests"):
        shards.validate("sharded_sweep.Sweep.test_skipped[1/2]", tally, ran=True)
    # An unsharded test runs whole and records no tally.
    sharded_sweep.VISITED.clear()
    result, tally = ops.run_upstream_test("sharded_sweep.Sweep.test_cases")
    assert tally is None and len(sharded_sweep.VISITED) == 8
    shards.validate("sharded_sweep.Sweep.test_cases", None, ran=True)
    with pytest.raises(ValueError, match="unsharded"):
        shards.validate("sharded_sweep.Sweep.test_cases", {"total": 8}, ran=True)


@pytest.mark.parametrize(
    "fault", ["missing", "shard", "count", "total", "selected", "keys", "type"]
)
def test_upstream_test_shard_records_must_cover_their_share(fault):
    name = upstream_module_groups.ATTENTION_SWEEP_TESTS[1]
    record = records(native=True)
    item = next(item for item in record["tests"] if item["test"] == name)
    assert item["subtests"] == {"shard": 2, "count": 3, "total": 240, "selected": 80}
    ops.validate_upstream(record, native=True)
    if fault == "missing":
        del item["subtests"]
    elif fault == "keys":
        item["subtests"]["extra"] = 1
    elif fault == "type":
        item["subtests"]["total"] = 240.0
    elif fault == "total":
        # A shard that drew no case did not run its share.
        item["subtests"].update(total=0, selected=0)
    else:
        item["subtests"][fault] += 1
    with pytest.raises(ValueError, match="shard"):
        ops.validate_upstream(record, native=True)


def test_upstream_sweep_shards_cover_test_sdpa_in_their_own_groups():
    sweep = upstream_module_groups.ATTENTION_SWEEP_TESTS
    assert len(sweep) == upstream_module_groups.SWEEP_SHARDS == 3
    assert {upstream_subtest_shards.parse(name)[0] for name in sweep} == {
        "test_fast_sdpa.TestFastSDPA.test_sdpa"
    }
    assert [upstream_subtest_shards.parse(name)[1:] for name in sweep] == [
        (1, 3),
        (2, 3),
        (3, 3),
    ]
    assert "test_fast_sdpa.TestFastSDPA.test_sdpa" not in ops.UPSTREAM_TESTS
    assert set(sweep) <= ops.GPU_ONLY_TESTS
    for index, name in enumerate(sweep, start=1):
        assert ops.GROUPS[f"attention-sweep-{index}"] == (name,)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize(
    "fault", ["none", "missing", "reordered", "failure", "skip", "dispatch", "run"]
)
def test_upstream_op_results_cannot_skip_or_replace_tests(native, fault):
    record = records(native=native)
    tests = record["tests"]
    if fault == "missing":
        tests.pop()
    elif fault == "reordered":
        tests[0], tests[1] = tests[1], tests[0]
    elif fault == "failure":
        tests[3]["failures"] = 1
    elif fault == "skip":
        # The last test that both workers must run.
        next(
            item for item in reversed(tests) if item["test"] not in ops.GPU_ONLY_TESTS
        )["skips"] = 1
    elif fault == "dispatch":
        # Native tests must reach a translated kernel; CPU tests must not.
        tests[2]["dispatchCount"] = 0 if native else 1
    elif fault == "run":
        tests[4]["testsRun"] = 0
    if fault == "none":
        ops.validate_upstream(record, native=native)
    else:
        with pytest.raises(ValueError):
            ops.validate_upstream(record, native=native)


@pytest.mark.parametrize("error", [AssertionError, RuntimeError])
def test_an_early_fft_failure_reaches_the_worker_tail(tmp_path, capsys, error):
    name = "test_fft.TestFFT.test_fft_shared_mem"
    later = "test_fft.TestFFT.test_fft_into_ifft"

    def mismatch():
        raise error("unexpected bin " + "7" * 2000 + "\narray contents")

    result = unittest.FunctionTestCase(mismatch).run()
    failed = ops._test_record(name, result, None, 27, 12345)
    passed = ops._test_record(
        later, unittest.FunctionTestCase(lambda: None).run(), None, 9, 67890
    )
    assert "diagnostic" not in passed
    assert len(failed["diagnostic"]) <= 400
    with pytest.raises(ValueError) as caught:
        ops.validate_upstream(
            {"tests": [failed, passed]}, native=True, inventory=(name, later)
        )
    # The worker keeps running the rest of the group before validation.
    (tmp_path / "native.stderr").write_text(
        "traceback from the first test\n"
        + "OK\n" * 40
        + f"ValueError: {caught.value}\n"
    )
    ops.report_failed_workers(tmp_path, {"native": {"returncode": 1}})
    tail = capsys.readouterr().err.splitlines()
    assert len(tail) == 26
    message = tail[-1]
    assert name in message and "test seed 12345" in message
    assert "dispatchCount=27" in message
    assert ("failures=1" if error is AssertionError else "errors=1") in message
    assert f"{error.__name__}: unexpected bin" in message
    assert len(message) < 700


def _failed_indexing(entry, target, relative):
    route = {"sourceBackend": "metal", "target": target}
    reason = "Cannot preserve aggregate resource references: pointer-contract-mismatch"
    return {
        "summary": {"failedCount": 1},
        "artifacts": [
            {
                **route,
                "source": relative,
                "entryPoint": {"source": entry},
                "status": "failed",
                "error": reason,
            }
        ],
        "diagnostics": [
            {
                **route,
                "severity": "error",
                "code": "project.translate.resource-aggregate-unsupported",
                "message": reason,
                "location": {"file": relative},
            }
        ],
    }


@pytest.mark.parametrize("target", ["directx", "opengl", "metal"])
@pytest.mark.parametrize(
    "family,entry",
    [
        ("scatter", "scattercomplex64int32_sum_1_updc_true_nwork1_int"),
        ("gather", "gatherfloat32int32_1_1_int"),
        ("axis gather", "gather_axisfloat32int32_intcc"),
        ("axis scatter", "scatter_axisuint32int64_sum_intncc"),
    ],
)
def test_native_indexing_replay_preserves_the_specialization(
    tmp_path, monkeypatch, target, family, entry
):
    def translate(config, **kwargs):
        (relative,) = config.include_patterns
        payload = _failed_indexing(entry, target, relative)
        return SimpleNamespace(write_json=lambda path: None, to_json=lambda: payload)

    monkeypatch.setattr(gather_packages, "source", lambda *args: "wrapper")
    monkeypatch.setattr(gather_packages, "translate_project", translate)
    cache = gather_packages.GatherPackageCache(tmp_path, tmp_path / "cache", target)

    def dispatch():
        try:
            cache._build(
                entry,
                tmp_path,
                {"maximumIndex": gather_layout.MAX_STORAGE_ELEMENTS - 1},
            )
        except ValueError as error:
            raise RuntimeError(f"CrossTL native {family} failed: {error}") from None

    name = "test_array.TestArray.test_array_at_complex_add_gpu"
    result = unittest.FunctionTestCase(dispatch).run()
    record = ops._test_record(name, result, None, 3, 7)
    with pytest.raises(ValueError) as caught:
        ops.validate_upstream({"tests": [record]}, native=True, inventory=(name,))
    diagnostic = record["diagnostic"]
    assert diagnostic in str(caught.value)
    assert (
        "Cannot preserve aggregate resource references: pointer-contract-mismatch"
        in diagnostic
    )
    assert gather_packages.COMMIT in diagnostic and diagnostic.endswith("`.")
    assert ".gather-translate-" not in diagnostic
    command = diagnostic.split("`")[1].split()
    assert command[:3] == ["python", "-m", gather_packages.__name__]
    calls = []
    monkeypatch.setattr(
        gather_packages.GatherPackageCache,
        "get",
        lambda cache, name, bound: calls.append(
            (cache.root, cache.target, name, bound)
        ),
    )
    assert gather_packages.main(command[3:]) == 0
    assert calls == [
        (
            Path("mlx-upstream").resolve(),
            target,
            entry,
            gather_layout.MAX_STORAGE_ELEMENTS - 1,
        )
    ]


@pytest.mark.parametrize(
    "field,change",
    [
        ("artifacts", {"status": "success"}),
        ("artifacts", {"source": "other.metal"}),
        ("artifacts", {"entryPoint": {"source": "another"}}),
        ("artifacts", {"sourceBackend": "glsl"}),
        ("artifacts", {"target": None}),
        ("diagnostics", {"target": None}),
        ("diagnostics", {"target": "opengl"}),
        ("diagnostics", {"location": {"file": "other.metal"}}),
        (
            "diagnostics",
            {"code": "project.translate.opengl-private-pointer-unsupported"},
        ),
        ("diagnostics", {"code": "project.package.failed"}),
        ("diagnostics", {"message": "Cannot preserve..."}),
    ],
)
def test_indexing_replay_requires_one_matching_translation_error(field, change):
    entry = "scattercomplex64int32_sum_1_updc_true_nwork1_int"
    args = ("gather.metal", entry, "directx")
    payload = _failed_indexing(entry, "directx", "gather.metal")
    payload[field][0].update(change)
    if "message" in change:
        payload["artifacts"][0]["error"] = change["message"]
    assert not gather_packages._translation_replay(payload, *args)


def test_indexing_replay_keeps_the_command_intact_with_a_long_error():
    entry = "scattercomplex64uint64_sum_10_updc_false_nwork32_int"
    payload = _failed_indexing(entry, "directx", "gather.metal")
    message = "/home/runner/path/" + "a" * 500
    payload["artifacts"][0]["error"] = payload["diagnostics"][0]["message"] = message
    args = (payload, "gather.metal", entry, "directx")
    replay = gather_packages._translation_replay(*args)
    assert "/home/runner" not in replay and replay.endswith(f"--entry {entry}`.\n")
    payload["diagnostics"].append({"severity": "warning", "target": "metal"})
    assert not gather_packages._translation_replay(*args)
    payload["diagnostics"][1] = payload["diagnostics"][0]
    assert not gather_packages._translation_replay(*args)


def test_an_indexing_host_error_is_not_a_translation_diagnostic(monkeypatch):
    def incompatible_source(cache):
        raise ValueError("Wrong pinned MLX revision")

    monkeypatch.setattr(
        gather_packages.GatherPackageCache, "_require_source", incompatible_source
    )
    with pytest.raises(ValueError, match="^Wrong pinned MLX revision$"):
        gather_packages.main(
            ["--target", "directx", "--entry", "gatherfloat32int32_1_1_int"]
        )


def test_a_missing_dispatch_names_the_expected_count_without_a_traceback():
    name = "test_fft.TestFFT.test_fft_shared_mem"
    result = unittest.FunctionTestCase(lambda: None).run()
    item = ops._test_record(name, result, None, 0, 42)
    with pytest.raises(ValueError) as caught:
        ops.validate_upstream({"tests": [item]}, native=True, inventory=(name,))
    assert "failures=0, errors=0" in str(caught.value)
    assert "dispatchCount=0" in str(caught.value)
    assert "positive dispatches" in str(caught.value)


_LINK = (
    "RuntimeError: CrossTL native compiled kernel failed: "
    "OpenGL compute shader compilation or linking failed: GLSL Linker failed"
)


def _worker_failure(name, trace, seed):
    result = SimpleNamespace(
        testsRun=1, failures=[], errors=[(name, trace)], skipped=[]
    )
    return ops._test_record(name, result, None, 24, seed)


def test_both_storage_limits_reach_the_worker_log_without_shader_text():
    names = [
        f"test_compile.TestCompile.test_compile_many_{kind}"
        for kind in ("inputs", "outputs")
    ]
    records = []
    for name, count in zip(names, (23, 26)):
        detail = f"error: Too many compute shader storage blocks ({count}/16)"
        trace = f"{_LINK}\n\nProgram\n=======\n{detail}\n/private/shader\n"
        item = _worker_failure(name, trace, count)
        assert item["diagnostic"] == f"{_LINK}. {detail}"
        records.append(item)
    with pytest.raises(ValueError) as caught:
        ops.validate_upstream({"tests": records}, native=True, inventory=names)
    message = str(caught.value)
    assert all(name in message for name in names)
    assert "test seed 26" in message and "(23/16)" in message and "(26/16)" in message
    assert "/private" not in message and "\n" not in message


@pytest.mark.parametrize(
    "detail",
    [
        "error: Too many compute shader storage blocks (23/",
        "error: Too many compute shader storage blocks (12/16)",
        "error: Too many compute shader storage blocks (23/16) at /a/file",
        "error: Too many compute shader storage blocks (23/16)\n"
        "error: Too many compute shader storage blocks (26/16)",
    ],
)
def test_an_ambiguous_linker_limit_leaves_the_original_error_intact(detail):
    assert _worker_failure("test", f"{_LINK}\n{detail}", 1)["diagnostic"] == _LINK
    assert (
        _worker_failure("test", f"RuntimeError: CPU\n{detail}", 1)["diagnostic"]
        == "RuntimeError: CPU"
    )


def test_an_assertion_names_only_a_matching_live_mlx_function():
    class Function:
        __name__ = "tanh"
        __module__ = "mlx.core"

        def __str__(self):
            return f"<nanobind.nb_func object at 0x{id(self):016X}>"

    fn = Function()
    reason = "AssertionError: array(False, dtype=bool) is not true : "
    trace = f"{reason}{fn}\n"
    assert ops._diagnostic(trace, SimpleNamespace(tanh=fn)) == reason + "mlx.core.tanh"
    for module in (None, SimpleNamespace(sin=fn), SimpleNamespace(tanh=Function())):
        assert ops._diagnostic(trace, module) == reason + "<nanobind.nb_func>"
    fn.__module__ = "another.module"
    assert (
        ops._diagnostic(trace, SimpleNamespace(tanh=fn))
        == reason + "<nanobind.nb_func>"
    )


def test_secondary_failures_are_bounded_and_do_not_repeat_arbitrary_tracebacks():
    names = tuple(f"test_{i}" for i in range(7))
    tests = [
        _worker_failure(name, f"RuntimeError: detail for {name}", 42) for name in names
    ]
    tests[1].update(errors=0, skips=1)
    with pytest.raises(ValueError) as caught:
        ops.validate_upstream({"tests": tests}, native=True, inventory=names)
    message = str(caught.value)
    assert "detail for test_0" in message
    assert "Also failed test_2" in message and "Also failed test_3" in message
    assert "detail for test_2" not in message and "test_1" not in message
    assert "test_4" not in message and "3 more" in message


@pytest.mark.parametrize("failed", ["cpu", "native", "both"])
def test_failed_workers_show_both_results_for_the_same_input(tmp_path, capsys, failed):
    name = "test_blas.TestBlas.test_matvec_unaligned"
    seed = 17279484932854086186
    test_seed = upstream_test_seeds.test_seed(seed, name)
    workers = {}
    for mode in ("cpu", "native"):
        bad = failed in (mode, "both")
        workers[mode] = {"returncode": int(bad)}
        (tmp_path / f"{mode}.stderr").write_text("original error")
        (tmp_path / mode).mkdir()
        row = dict(
            test=name,
            testsRun=1,
            failures=int(bad and mode == "cpu"),
            errors=int(bad and mode == "native"),
            skips=0,
            seed=test_seed,
            dispatchCount=0 if mode == "cpu" else 21,
            diagnostic="do not copy raw results",
        )
        (tmp_path / mode / "upstream.json").write_text(json.dumps({"tests": [row]}))
    ops.report_failed_workers(tmp_path, workers, tests=[name], seed=seed)
    text = capsys.readouterr().err
    assert f"{name} (test seed {test_seed})" in text
    assert f"cpu failures={workers['cpu']['returncode']} errors=0 dispatches=0" in text
    assert (
        f"native failures=0 errors={workers['native']['returncode']} dispatches=21"
        in text
    )
    assert text.count("original error") == (2 if failed == "both" else 1)
    assert "do not copy" not in text


@pytest.mark.parametrize(
    "change",
    [
        None,
        "truncated",
        "duplicate",
        {"test": "unrelated"},
        {"testsRun": True},
        {"seed": 9},
        {"skips": 1},
        {"testsRun": 0},
        {"errors": False},
        {"dispatchCount": -1},
        {"failures": "0"},
    ],
)
def test_unmatched_worker_results_leave_the_original_error(tmp_path, capsys, change):
    name = "test_blas.TestBlas.test_matvec_unaligned"
    seed = 42
    test_seed = upstream_test_seeds.test_seed(seed, name)
    workers = {"cpu": {"returncode": 1}, "native": {"returncode": 0}}
    (tmp_path / "cpu.stderr").write_text("original error")
    row = dict(
        test=name,
        testsRun=1,
        failures=0,
        errors=0,
        skips=0,
        seed=test_seed,
        dispatchCount=1,
    )
    (tmp_path / "cpu").mkdir()
    (tmp_path / "cpu/upstream.json").write_text(
        json.dumps({"tests": [dict(row, failures=1, dispatchCount=0)]})
    )
    if change is not None:
        (tmp_path / "native").mkdir()
        if isinstance(change, dict):
            row.update(change)
        encoded = json.dumps({"tests": [row, row] if change == "duplicate" else [row]})
        (tmp_path / "native/upstream.json").write_text(
            encoded[:5] if change == "truncated" else encoded
        )
    ops.report_failed_workers(tmp_path, workers, tests=[name], seed=seed)
    assert capsys.readouterr().err.splitlines() == [
        "MLX upstream ops cpu worker exited 1; last 1 stderr lines:",
        "  original error",
    ]


def test_failed_workers_print_their_stderr_tail(tmp_path, capsys):
    (tmp_path / "cpu.stderr").write_text("cpu ok\n")
    (tmp_path / "native.stderr").write_text(
        "".join(f"line {i}\n" for i in range(40))
        + "ValueError: Unchanged upstream test failed\n"
    )
    ops.report_failed_workers(
        tmp_path, {"cpu": {"returncode": 0}, "native": {"returncode": 1}}, lines=3
    )
    err = capsys.readouterr().err.splitlines()
    assert err == [
        "MLX upstream ops native worker exited 1; last 3 stderr lines:",
        "  line 38",
        "  line 39",
        "  ValueError: Unchanged upstream test failed",
    ]


def event(entry, size=1, target="metal"):
    return {"entry": entry, "workgroupSize": [size, 1, 1], "target": target}


@pytest.fixture
def audit(monkeypatch, tmp_path):
    seen = {}

    def artifacts(events, directory, index, *, variants, mlx_root=None):
        seen.setdefault(directory.name, []).extend(e["entry"] for e in events)
        assert variants == directory.name.startswith("red")
        assert mlx_root is (tmp_path if variants else None)

    monkeypatch.setattr(ops, "verify_artifacts", artifacts)
    monkeypatch.setattr(
        ops,
        "verify_native_identity",
        lambda trace, target: seen.setdefault("native", []).extend(
            e["entry"] for e in trace
        ),
    )

    def lazy(event, packages, modules):
        assert packages.target == "metal"
        assert modules == tmp_path / "evidence/native/native-modules"
        seen.setdefault("lazy", []).append(event["entry"])
        # Scans cover their native execution; small reductions do not.
        return event["entry"].startswith("contig_scan_")

    monkeypatch.setattr(ops.lazy_package_evidence, "audit_event", lazy)

    def vectors(event, cache):
        assert cache.target == "metal"
        seen.setdefault("vectors", []).append(event["entry"])

    monkeypatch.setattr(ops.elementwise_evidence, "audit_event", vectors)
    monkeypatch.setattr(ops.random_evidence, "audit_event", lambda np, e: None)
    monkeypatch.setattr(
        ops.random_evidence, "verify_packages", lambda e, root, d, target: None
    )
    monkeypatch.setattr(ops, "variant_keys", lambda index: set(index["descriptors"]))
    monkeypatch.setattr(
        ops.divmod_evidence,
        "audit_event",
        lambda e: seen.setdefault("divmod_evidence", []).append(e["entry"]),
    )
    for name in ("gather_evidence", "scatter_axis_evidence", "scatter_evidence"):
        monkeypatch.setattr(
            getattr(ops, name),
            "audit_event",
            lambda np, e, name=name: seen.setdefault(name, []).append(e["entry"]),
        )
    args = SimpleNamespace(
        mlx_root=tmp_path,
        output_dir=tmp_path / "evidence",
        random=tmp_path / "random",
        reductions=[tmp_path / "red-init", tmp_path / "red-checked"],
        **{name: tmp_path / name for name in ("packages", *ops.INDEXED_FAMILIES)},
    )
    indexes = {
        "packages": {"descriptors": {"vv_Equalint32": {}}},
        "bitwise": {"descriptors": {"vv_BitwiseAndbool_": {}}},
        "selection": {"descriptors": {"v_Selectfloat32": {}}},
        "absolute": {"descriptors": {"v_Absfloat32float32": {}}},
        "integer64": {"descriptors": {"vv_Addint64": {}}},
        "slice_updates": {"descriptors": {"slice_update_maxfloat32": {}}},
    }
    reductions = [
        {"descriptors": {"w32/init_reduce_andbool_": {}}},
        {"descriptors": {"w32/all_reduce_andbool_": {}}},
    ]
    return SimpleNamespace(args=args, indexes=indexes, reductions=reductions, seen=seen)


def test_upstream_op_trace_ties_every_dispatch_to_one_package(audit):
    trace = [
        event("vv_Equalint32"),
        event(ops.ENTRIES[0]),
        event("vv_BitwiseAndbool_"),
        event("v_Selectfloat32"),
        event("v_Absfloat32float32"),
        event("vv_Addint64"),
        event("slice_update_maxfloat32"),
        event("init_reduce_andbool_", 32),
        event("all_reduce_andbool_", 32),
        event("gatherint32int32_2_1_int"),
        event("scatterfloat32int32_none_2_updc_true_nwork1_int"),
        event("g3_DivModuint16"),
        event("contig_scan_inclusive_sum_int32_int32"),
        event("row_reduce_small_1_reduce_sumint32", 32),
        event("col_reduce_small_1_reduce_sumint32", 32),
        event("vv_Addfloat16"),
        event("v_Absint8int8"),
    ]
    count = ops.audit_trace(
        None, audit.args, trace, "metal", audit.indexes, audit.reductions
    )
    assert count == 2
    assert audit.seen["packages"] == ["vv_Equalint32"]
    assert audit.seen["integer64"] == ["vv_Addint64"]
    assert audit.seen["slice_updates"] == ["slice_update_maxfloat32"]
    assert audit.seen["red-checked"] == ["all_reduce_andbool_"]
    assert audit.seen["gather_evidence"] == ["gatherint32int32_2_1_int"]
    assert audit.seen["scatter_evidence"] == [
        "scatterfloat32int32_none_2_updc_true_nwork1_int"
    ]
    assert audit.seen["divmod_evidence"] == ["g3_DivModuint16"]
    assert audit.seen["lazy"] == [
        "contig_scan_inclusive_sum_int32_int32",
        "row_reduce_small_1_reduce_sumint32",
        "col_reduce_small_1_reduce_sumint32",
    ]
    # Lazy vectors are audited once, including their native modules.
    assert audit.seen["vectors"] == ["vv_Addfloat16", "v_Absint8int8"]
    assert not {"vv_Addfloat16", "v_Absint8int8"} & set(audit.seen["native"])
    # Scans' own audit covers native execution; small reductions keep it.
    assert "contig_scan_inclusive_sum_int32_int32" not in audit.seen["native"]
    assert {
        "row_reduce_small_1_reduce_sumint32",
        "col_reduce_small_1_reduce_sumint32",
        "vv_Addint64",
    } <= set(audit.seen["native"])


def test_upstream_op_trace_audit_streams_and_records_compact_events(audit):
    long_values = list(range(trace_records.COMPACT_TRACE_LIMIT + 1))
    events = [
        event("gatherint32int32_2_1_int"),
        {**event("vv_Equalint32"), "inputs": {"a": {"values": long_values}}},
    ]
    seen = []
    # A generator can be read only once: every check sees each event then.
    count = ops.audit_trace(
        None,
        audit.args,
        (dict(item) for item in events),
        "metal",
        audit.indexes,
        audit.reductions,
        record=seen.append,
    )
    assert count == 1
    assert seen == [trace_records.compact_trace_values(item) for item in events]
    assert seen[1]["inputs"]["a"]["values"]["compactedValues"]["length"] == len(
        long_values
    )
    assert audit.seen["packages"] == ["vv_Equalint32"]
    assert audit.seen["gather_evidence"] == ["gatherint32int32_2_1_int"]


GATHERED_MATRIX_ENTRIES = (
    # GatherMM's group offsets share the general gather prefix.
    "gather_mm_offsets",
    "gemv_gather_float32_bm4_bn1_sm1_sn32_tm4_tn4",
    "gemv_t_gather_float32_bm1_bn8_sm1_sn32_tm4_tn4",
    "steel_gather_mm_nn_float32_float32_bm64_bn64_bk16_wm2_wn2_has_batch_n"
    "_align_M_n_align_N_n_align_K_t",
    "steel_segmented_mm_tn_float32_float32_bm64_bn64_bk16_wm2_wn2"
    "_segments_contiguous_n_align_M_n_align_N_n",
)


def test_upstream_op_gathered_matrix_kernels_reach_only_the_lazy_audit(audit):
    trace = [event(entry) for entry in GATHERED_MATRIX_ENTRIES]
    for entry in GATHERED_MATRIX_ENTRIES:
        assert ops.indexing_auditor(entry) is None
    assert ops.indexing_auditor("gatherint32int32_2_1_int") is not None
    count = ops.audit_trace(
        None,
        audit.args,
        trace,
        "metal",
        audit.indexes,
        audit.reductions,
        require_indexing=False,
    )
    assert count == 0
    assert audit.seen["lazy"] == list(GATHERED_MATRIX_ENTRIES)
    assert "gather_evidence" not in audit.seen


def test_upstream_op_divmod_dispatch_must_use_the_package_target(audit):
    with pytest.raises(ValueError, match="DivMod dispatch targets another backend"):
        ops.audit_trace(
            None,
            audit.args,
            [event("gatherint32int32_2_1_int"), event("vv_DivModint32", 1, "opengl")],
            "metal",
            audit.indexes,
            audit.reductions,
        )


@pytest.mark.parametrize(
    ("entry", "auditor"),
    [
        ("gather_axisfloat32int32_true_true_true_int", "gather_evidence"),
        ("scatter_axisfloat32int32_none_true_true", "scatter_axis_evidence"),
        ("scatteruint32int64_sum_1_updc_false_nwork4_int", "scatter_evidence"),
    ],
)
def test_upstream_op_indexing_entries_reach_their_evidence_check(audit, entry, auditor):
    ops.audit_trace(
        None,
        audit.args,
        [event("vv_Equalint32"), event(entry)],
        "metal",
        audit.indexes,
        audit.reductions,
    )
    assert audit.seen[auditor] == [entry]


def test_upstream_op_trace_requires_an_indexing_dispatch(audit):
    with pytest.raises(ValueError, match="did not reach gather or scatter"):
        ops.audit_trace(
            None,
            audit.args,
            [event("vv_Equalint32")],
            "metal",
            audit.indexes,
            audit.reductions,
        )
    # The normalization group reaches no indexing kernel; its dispatches must
    # still each belong to one package.
    assert (
        ops.audit_trace(
            None,
            audit.args,
            [event("vv_Equalint32")],
            "metal",
            audit.indexes,
            audit.reductions,
            require_indexing=ops.requires_indexing("normalization"),
        )
        == 0
    )
    with pytest.raises(ValueError, match="unknown or ambiguous package"):
        ops.audit_trace(
            None,
            audit.args,
            [event("vv_Equalint32"), event("vv_Unknownint32")],
            "metal",
            audit.indexes,
            audit.reductions,
            require_indexing=False,
        )


def test_upstream_op_indexing_dispatch_must_use_the_package_target(audit):
    with pytest.raises(ValueError, match="targets another backend"):
        ops.audit_trace(
            None,
            audit.args,
            [event("vv_Equalint32"), event("gatherint32int32_2_1_int", 1, "opengl")],
            "metal",
            audit.indexes,
            audit.reductions,
        )


def test_upstream_op_indexing_audit_failures_fail_the_trace(audit, monkeypatch):
    def reject(np, event):
        raise ValueError("Gather readback and MLX result disagree")

    monkeypatch.setattr(ops.gather_evidence, "audit_event", reject)
    with pytest.raises(ValueError, match="readback"):
        ops.audit_trace(
            None,
            audit.args,
            [event("gatherint32int32_2_1_int")],
            "metal",
            audit.indexes,
            audit.reductions,
        )


@pytest.mark.parametrize(
    "unknown",
    [
        event("row_reduce_looped_1_32_32_reduce_sumint32"),
        event("all_reduce_andbool_", 256),
        # The 64-bit vectors have no work-per-thread instantiation.
        event("vvn_Addint64"),
    ],
)
def test_upstream_op_trace_rejects_unindexed_families(audit, unknown):
    with pytest.raises(ValueError, match="unknown or ambiguous"):
        ops.audit_trace(
            None,
            audit.args,
            [event("vv_Equalint32"), event("gatherint32int32_2_1_int"), unknown],
            "metal",
            audit.indexes,
            audit.reductions,
        )


def test_upstream_op_trace_rejects_a_package_in_two_families(audit):
    audit.indexes["bitwise"]["descriptors"]["vv_Equalint32"] = {}
    with pytest.raises(ValueError, match="unknown or ambiguous"):
        ops.audit_trace(
            None,
            audit.args,
            [event("vv_Equalint32"), event("gatherint32int32_2_1_int")],
            "metal",
            audit.indexes,
            audit.reductions,
        )


def test_upstream_op_ci_runs_on_all_three_platforms_with_the_job_families():
    workflow = yaml.safe_load(
        Path(".github/workflows/demo-project-testing.yml").read_text()
    )
    job = workflow["jobs"]["upstream-ops-host"]
    # The plan's jobs output names the job when its groups run: the nightly
    # run, a dispatch and a ci:full pull request (ci_plan.is_upstream_leg).
    assert job["if"] == job_condition("upstream-ops-host")
    assert "upstream-ops-host" in workflow["jobs"]["result"]["needs"]
    matrix = job["strategy"]["matrix"]
    assert {row["target"] for row in matrix["include"]} == {
        "metal",
        "directx",
        "opengl",
    }
    assert set(matrix["target"]) == {"metal", "directx", "opengl"}
    # Every group runs in its own job on every platform.
    assert matrix["group"] == list(ops.GROUPS)
    assert "${{ matrix.group }}" in job["name"]
    names = [step.get("name") for step in job["steps"]]
    step = job["steps"][names.index("Execute unchanged upstream op tests")]
    assert not step.get("continue-on-error") and not step.get("if")
    assert "set -euo pipefail" in step["run"]
    assert "portable_host.verify_upstream_ops" in step["run"]
    assert '--group "${{ matrix.group }}"' in step["run"]
    retained = job["steps"][names.index("Retain upstream op execution evidence")]
    assert "${{ matrix.group }}" in retained["with"]["name"]
    deadline = int(re.search(r"--timeout-seconds (\d+)", step["run"]).group(1))
    # The workers' own bounds leave the audit time inside the step's deadline.
    assert sum(ops.TIMEOUTS.values()) + 60 <= deadline
    deadlines = [
        int(seconds)
        for item in job["steps"]
        for seconds in re.findall(r"--timeout-seconds (\d+)", item.get("run", ""))
    ]
    assert sum(deadlines) + 1800 < job["timeout-minutes"] * 60
    root = ".mlx-portable-upstream-ops/"
    flags = [("--packages", "base/packages"), ("--random", "random-packages")]
    flags += [
        ("--" + name.replace("_", "-"), name.replace("_", "-") + "-packages")
        for name in ops.INDEXED_FAMILIES
    ]
    flags += [
        ("--reductions", "init-packages"),
        ("--reductions", "all-reductions"),
        ("--reductions", "row-reductions"),
        ("--reductions", "column-reductions"),
    ]
    for flag, directory in flags:
        assert f"{flag} {root}{directory}" in step["run"]
        # Every package directory is translated earlier in the same job.
        producer = next(
            i
            for i, item in enumerate(job["steps"])
            if f"--output-dir {root}{directory}" in item.get("run", "")
            or item.get("with", {}).get("path") == root + "base"
        )
        assert producer < names.index(step["name"])
    configure = job["steps"][names.index("Configure the upstream op reductions")]["run"]
    assert "--family all --on-demand" in configure
    assert "--family row --on-demand" in configure
    # Softmax over a leading axis composes column maxima and sums.
    assert "--family column" in configure
    retain = names.index("Retain upstream op execution evidence")
    assert names.index(step["name"]) < retain
    # Only the PyTorch-reference groups install torch, as a pinned CPU wheel,
    # before the build and the tests.
    torch = job["steps"][names.index("Install the pinned PyTorch CPU reference")]
    assert torch["if"] == "startsWith(matrix.group, 'torch-')"
    assert '"torch==2.14.1"' in torch["run"]
    assert "--index-url https://download.pytorch.org/whl/cpu" in torch["run"]
    assert "--extra-index-url" not in torch["run"]
    assert names.index(torch["name"]) < names.index("Build adapted upstream MLX")
    assert [group for group in ops.GROUPS if group.startswith("torch-")] == list(
        upstream_module_groups.TORCH_GROUPS
    )


def test_torch_reference_tests_refuse_to_run_without_torch(monkeypatch):
    groups = upstream_module_groups.TORCH_GROUPS
    assert ops.TORCH_TESTS == {name for group in groups for name in ops.GROUPS[group]}
    find_spec = ops.importlib.util.find_spec
    monkeypatch.setattr(
        ops.importlib.util,
        "find_spec",
        lambda name, *args: None if name == "torch" else find_spec(name, *args),
    )
    for group in groups:
        with pytest.raises(RuntimeError, match="PyTorch reference tests need torch"):
            ops.require_reference_modules(ops.upstream_tests("opengl", group))
    # One reference test is enough to require torch; other groups never do.
    with pytest.raises(RuntimeError, match="need torch"):
        ops.require_reference_modules(
            ops.GROUPS["conv"] + upstream_module_groups.TORCH_LAYER_TESTS[:1]
        )
    for group in ops.GROUPS:
        if group not in groups:
            ops.require_reference_modules(ops.upstream_tests("opengl", group))


@pytest.mark.parametrize("fault", ["none", "w256", "target", "selection-target"])
def test_upstream_op_indexes_require_checked_reductions_and_one_target(
    tmp_path, monkeypatch, fault
):
    args = SimpleNamespace(
        random=tmp_path / "random",
        reductions=[tmp_path / "init", tmp_path / "checked"],
        **{name: tmp_path / name for name in ("packages", *ops.INDEXED_FAMILIES)},
    )
    for name in ("packages", *ops.INDEXED_FAMILIES):
        (tmp_path / name).mkdir()
        target = (
            "opengl" if fault == "selection-target" and name == "selection" else "metal"
        )
        (tmp_path / name / "index.json").write_text(
            json.dumps({"target": target, "descriptors": {}})
        )
    keys = {
        "init": {"w32/init_reduce_andbool_"},
        "checked": set(ops.REQUIRED_REDUCTIONS),
    }
    if fault == "w256":
        keys["checked"].discard("w256/all_reduce_andbool_")
    loaded = []

    def reductions(path, target):
        loaded.append(target)
        if fault == "target":
            raise ValueError("reduction packages target another backend")
        return {"keys": keys[path.name]}

    monkeypatch.setattr(ops, "load_reductions", reductions)
    monkeypatch.setattr(ops, "variant_keys", lambda index: index["keys"])
    monkeypatch.setattr(ops, "load_random", lambda path, target: {ops.ENTRIES[0]: {}})
    if fault == "none":
        target, indexes, _ = ops.load_indexes(args)
        assert target == "metal" and set(indexes) == set(ops.FAMILIES)
        assert loaded == ["metal", "metal"]
    else:
        with pytest.raises(ValueError):
            ops.load_indexes(args)


def test_upstream_op_traces_keep_only_the_recomputed_values():
    retained = ops.RETAINED_VALUES
    for entry in (
        "gatherint32int32_2_1_int",
        "scatter_axisint32int64_none_intcc",
        "vv_DivModint32",
        "all_reduce_andbool_",
        "init_reduce_sumint32",
        "argmin_bfloat16",
        "argmax_uint64",
        "row_reduce_small_1_reduce_sumfloat16",
        "row_reduce_small_2_reduce_prodint64",
        "col_reduce_small_1_reduce_maxfloat16",
        "col_reduce_small_1_reduce_sumcomplex64",
        "rms_loopedfloat32",
        "vjp_layer_normbfloat16_now",
    ):
        assert entry.startswith(retained), entry
    # Random records keep their keys and digest only the recomputed storage.
    for entry in (
        *ops.ENTRIES,
        "ggn2_dynamic_copyint64int64",
        "vv_Addint64",
        "contig_scan_inclusive_sum_int32_int32",
        "row_reduce_small_1_reduce_sumint32",
        "row_reduce_looped_1_reduce_sumfloat16",
        "col_reduce_looped_1_32_32_reduce_sumfloat16",
    ):
        assert not entry.startswith(retained), entry


def _audited_host(audit, tmp_path):
    host = SimpleNamespace(trace=tmp_path / "compact.jsonl", trace_values=True)
    # The native worker's output directory holds its retained modules.
    host.trace_audit = ops.trace_audit(
        None,
        audit.args,
        "metal",
        audit.indexes,
        audit.args.output_dir / "native/native-modules",
    )
    return host


def test_concurrent_dispatches_keep_their_own_identity_checks(
    audit, tmp_path, monkeypatch
):
    host = _audited_host(audit, tmp_path)
    path = host.trace
    first, second = Event(), Event()
    checked = event("gatherint32int32_2_1_int")
    pending = event("vv_Equalint32")

    def open_trace(*args, **kwargs):
        if not first.is_set():
            # Pause the first callback after its audit but before its append.
            first.set()
            assert second.wait(10)
        return path.open(*args, **kwargs)

    def write_second():
        assert first.wait(10)
        lock = getattr(host.trace_audit, "write_lock", None)
        if lock is not None and lock.locked():
            # The second dispatch has to wait for the first append. Without
            # the lock it can append first, reversing the audit order.
            second.set()
        trace_records.write_trace(host, pending)
        second.set()

    host.trace = SimpleNamespace(open=open_trace)
    with ThreadPoolExecutor(max_workers=1) as pool:
        other = pool.submit(write_second)
        trace_records.write_trace(host, checked)
        other.result()

    events = list(trace_records.TraceStream(path))
    summary = host.trace_audit.summary()
    assert events == [checked, pending]
    lines = path.read_text(encoding="utf-8").encode()
    assert summary["sha256"] == hashlib.sha256(lines).hexdigest()
    assert summary["owners"] == [1, 0]
    assert summary["identities"] == [False, True]
    ops.audit_compact_trace(
        audit.args, events, "metal", audit.indexes, audit.reductions, summary
    )
    assert audit.seen["native"] == ["vv_Equalint32"]

    # The gather audit cannot stand in for the second dispatch's missing identity.
    events[1]["artifact"] = {"sizeBytes": 3, "hash": {}, "packagePath": "out.metal"}
    monkeypatch.setattr(
        ops, "verify_native_identity", verify_bitwise.verify_native_identity
    )
    with pytest.raises(ValueError, match="identity is incomplete"):
        ops.audit_compact_trace(
            audit.args, events, "metal", audit.indexes, audit.reductions, summary
        )


def test_upstream_op_worker_audit_writes_only_compact_records(audit, tmp_path):
    long_values = list(range(trace_records.COMPACT_TRACE_LIMIT + 1))
    events = [
        event("gatherint32int32_2_1_int"),
        {**event("vv_Equalint32"), "inputs": {"a": {"values": long_values}}},
        event("contig_scan_inclusive_sum_int32_int32"),
    ]
    host = _audited_host(audit, tmp_path)
    for item in events:
        trace_records.write_trace(host, dict(item))
    lines = "".join(json.dumps(item) + "\n" for item in events).encode()
    summary = host.trace_audit.summary()
    assert {key: summary[key] for key in ("records", "bytes", "sha256")} == {
        "records": 3,
        "bytes": len(lines),
        "sha256": hashlib.sha256(lines).hexdigest(),
    }
    compact = trace_records.TraceStream(host.trace)
    assert list(compact) == [trace_records.compact_trace_values(e) for e in events]
    assert compact.bytes < len(lines)
    # The scan's own check covered its native identity.
    assert audit.seen["lazy"] == ["contig_scan_inclusive_sum_int32_int32"]
    assert summary["owners"] == [1, 0, 1]
    assert summary["identities"] == [False, True, False]
    assert summary["indexing"] == 1 and summary["error"] is None
    count = ops.audit_compact_trace(
        audit.args,
        trace_records.TraceStream(host.trace),
        "metal",
        audit.indexes,
        audit.reductions,
        json.loads(json.dumps(summary)),
    )
    assert count == 1
    assert audit.seen["packages"] == ["vv_Equalint32"]
    assert audit.seen["native"] == ["vv_Equalint32"]


def test_upstream_op_worker_audit_failure_refuses_later_records(
    audit, monkeypatch, tmp_path
):
    def fail(np, event):
        raise ValueError("gather result differs")

    monkeypatch.setattr(ops.gather_evidence, "audit_event", fail)
    host = _audited_host(audit, tmp_path)
    with pytest.raises(ValueError, match="gather result differs"):
        trace_records.write_trace(host, event("gatherint32int32_2_1_int"))
    # An upstream test may expect an exception; the audit stays failed.
    with pytest.raises(RuntimeError, match="trace audit failed"):
        trace_records.write_trace(host, event("vv_Equalint32"))
    assert not host.trace.exists()
    summary = host.trace_audit.summary()
    assert summary["error"] == "gatherint32int32_2_1_int: gather result differs"
    with pytest.raises(ValueError, match="trace audit failed"):
        ops.audit_compact_trace(
            audit.args, [], "metal", audit.indexes, audit.reductions, summary
        )


@pytest.mark.parametrize("fault", ["record", "owner", "indexing"])
def test_upstream_op_compact_trace_must_match_its_audit(audit, tmp_path, fault):
    host = _audited_host(audit, tmp_path)
    for entry in ("gatherint32int32_2_1_int", "vv_Equalint32"):
        trace_records.write_trace(host, event(entry))
    summary = host.trace_audit.summary()
    events = list(trace_records.TraceStream(host.trace))
    if fault == "record":
        events.pop()
    elif fault == "owner":
        summary["owners"][1] = 1
    else:
        summary["indexing"] = 0
    message = {
        "record": "differs from its audit",
        "owner": "unknown or ambiguous package",
        "indexing": "did not reach gather or scatter",
    }[fault]
    with pytest.raises(ValueError, match=message):
        ops.audit_compact_trace(
            audit.args, events, "metal", audit.indexes, audit.reductions, summary
        )
