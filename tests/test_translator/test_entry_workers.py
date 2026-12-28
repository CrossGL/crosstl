"""Opt-in GLSL entry generation keeps source order, diagnostics and stage aliases."""

import os
import pickle

import pytest

import crosstl
from crosstl.translator.ast import StageMap

from .test_translation_artifacts import ONE_KERNEL, TWO_KERNELS, _source


def test_stage_map_round_trip_keeps_duplicate_stages_and_aliases():
    first, second = {"value": 7}, {"value": 9}
    stages = StageMap()
    stages.append("compute", first)
    stages.append("compute", second)
    stages["fragment"] = second
    saved = pickle.loads(pickle.dumps(stages))
    assert list(saved.items()) == list(stages.items())
    assert saved["compute"] is saved.all_for_stage("compute")[0]
    assert saved["fragment"] is saved.all_for_stage("compute")[1]
    saved.append("compute", {"value": 11})
    assert len(saved.all_for_stage("compute")) == 3
    assert len(stages.all_for_stage("compute")) == 2


def test_parallel_metal_entries_keep_stage_order_and_generated_text(
    tmp_path, monkeypatch
):
    path = _source(tmp_path, TWO_KERNELS)
    expected = crosstl.translate_artifacts(path, "glsl", format_output=False)
    from crosstl import _crosstl

    parent = os.getpid()
    original = _crosstl._generate_for_target

    def unexpected(*args, **kwargs):
        if os.getpid() == parent:
            pytest.fail("a successful worker entry was regenerated")
        return original(*args, **kwargs)

    monkeypatch.setattr(_crosstl, "_generate_for_target", unexpected)
    actual = crosstl.translate_artifacts(
        path, "glsl", format_output=False, max_workers=2
    )
    assert actual == expected
    assert [a.entry_point for a in actual] == ["add_one", "double_it"]


def test_parallel_cuda_order_and_entry_selection(tmp_path):
    path = _source(
        tmp_path,
        "__global__ void triple(int* a) { a[0] *= 3; }\n"
        "__global__ void twice(int* a) { a[0] *= 2; }",
        "batch.cu",
    )
    expected = crosstl.translate_artifacts(path, "glsl", format_output=False)
    assert (
        crosstl.translate_artifacts(path, "glsl", format_output=False, max_workers=2)
        == expected
    )
    names = ["twice", "triple"]
    codes = crosstl.translate_entries(
        path, "glsl", names, format_output=False, max_workers=2
    )
    assert list(codes) == names
    assert codes == {a.entry_point: a.code for a in expected}


def test_parallel_error_keeps_first_entry_diagnostic(tmp_path):
    path = _source(tmp_path, TWO_KERNELS)
    names = ["add_one", "unknown", "second_missing"]
    errors = []
    for workers in (1, 2):
        with pytest.raises(ValueError) as error:
            crosstl.translate_entries(
                path, "glsl", names, format_output=False, max_workers=workers
            )
        errors.append(
            (type(error.value), str(error.value), getattr(error.value, "reason", ""))
        )
    assert errors[0] == errors[1]
    assert "unknown" in errors[0][1]


@pytest.mark.parametrize("workers", [0, -1, 1.5, True, None])
def test_invalid_worker_count_is_rejected_before_reading(workers):
    with pytest.raises(ValueError, match="max_workers"):
        crosstl.translate_artifacts("missing.cu", "hlsl", max_workers=workers)
    with pytest.raises(ValueError, match="max_workers"):
        crosstl.translate_entries("missing.cu", "glsl", [], max_workers=workers)


def test_default_and_single_entry_paths_do_not_spawn(tmp_path, monkeypatch):
    from concurrent import futures

    def unexpected(*args, **kwargs):
        pytest.fail("unnecessary worker pool")

    monkeypatch.setattr(futures, "ProcessPoolExecutor", unexpected)
    one = _source(tmp_path, ONE_KERNEL, "one.metal")
    two = _source(tmp_path, TWO_KERNELS)
    assert len(crosstl.translate_artifacts(two, "glsl", format_output=False)) == 2
    assert (
        len(
            crosstl.translate_artifacts(one, "glsl", format_output=False, max_workers=2)
        )
        == 1
    )
    assert (
        len(
            crosstl.translate_artifacts(two, "hlsl", format_output=False, max_workers=2)
        )
        == 1
    )


def test_worker_refusal_keeps_the_entry_specific_word_retry(tmp_path):
    from .test_memory_views import ENTRIES

    path = _source(tmp_path, ENTRIES)
    names = ["plain", "viewed"]
    serial = crosstl.translate_entries(path, "glsl", names, format_output=False)
    parallel = crosstl.translate_entries(
        path, "glsl", names, format_output=False, max_workers=2
    )
    assert parallel == serial
    assert "cgl_load" in parallel["viewed"]
    assert "uintBitsToFloat(" in parallel["plain"]


@pytest.mark.parametrize(
    "suffix, signature",
    (
        ("hip", 'extern "C" __global__ void {}(int* p)'),
        ("cl", "__kernel void {}(__global int* p)"),
    ),
)
def test_macro_expansion_keeps_compute_entry_order(tmp_path, suffix, signature):
    source = (
        "#define OP(name, value) "
        + signature.format("name")
        + " { p[0] += value; }\nOP(second, 2)\nOP(first, 1)\n"
    )
    path = _source(tmp_path, source, f"expanded.{suffix}")
    result = crosstl.translate_artifacts(
        path, "opengl", format_output=False, max_workers=2
    )
    assert [a.entry_point for a in result] == ["second", "first"]
    assert result == crosstl.translate_artifacts(path, "glsl", format_output=False)


def test_custom_generator_stays_in_the_calling_process():
    from types import SimpleNamespace

    from crosstl.entry_workers import parallel_entries
    from crosstl.translator.codegen.GLSL_codegen import GLSLCodeGen

    class Custom(GLSLCodeGen):
        pass

    target = SimpleNamespace(normalized_backend="opengl")
    assert parallel_entries(Custom(), target, ["a", "b"], 2) == {}
