"""Rust ray callers require the dedicated Vulkan 1.2 profile and checked slice access."""

import os
from dataclasses import replace
from pathlib import Path

import pytest

from tests.conformance import runtimes
from tests.conformance.interface import InterfaceChanged
from tools.coverage import (
    execution,
    lowering,
    runner,
    rustgpu,
    validators,
    vulkan_callables,
    vulkan_draws,
)
from tools.coverage.model import PAIR, Result

from .construct_grammar import construct_feature

NAME = "ray-callable-data"


def test_only_callers_receive_the_rust_ray_profile():
    feature = construct_feature("rust", NAME)
    assert feature.target == rustgpu.CALLABLE_CORE
    assert construct_feature("rust", "ray-payload").target == ""
    assert construct_feature("rust", "ray-shader-record").target == ""
    row = Result(feature, "input", "supported", sources=("native", "translated"))
    assert vulkan_draws.accepts(row)
    assert vulkan_draws.accepts(replace(row, direction="output"))
    for target in ("", rustgpu.MESH_CORE, rustgpu.OPTIMIZED):
        assert not vulkan_draws.accepts(
            replace(row, feature=replace(feature, target=target))
        )
    for language in vulkan_callables.LANGUAGES:
        other = construct_feature(language, NAME)
        pair = replace(row, direction=PAIR, into=language)
        assert vulkan_draws.accepts(pair)
        reverse = replace(pair, feature=other, into="rust")
        assert not vulkan_draws.accepts(reverse)
        assert vulkan_draws.accepts(
            replace(reverse, partner_target=rustgpu.CALLABLE_CORE)
        )


def test_missing_profile_and_host_size_rewrites_cannot_reach_the_compiler(
    tmp_path, monkeypatch
):
    def lower(*args):
        pytest.fail("An unverified profile or source cannot be compiled")

    c = vulkan_callables._compile
    assert c(tmp_path, "rust", "source", lower)[0] is None
    monkeypatch.setattr(validators, "host_sized_rust", lambda _: "edited")
    assert c(tmp_path, "rust", "source", lower, rustgpu.CALLABLE_CORE)[0] is None


# The length is taken from the output slice. Only an in-bounds index can
# reach the store. The operand is known to be smaller than eight.
_GUARD = """%26 = OpArrayLength %17 %2 0
%31 = OpULessThan %22 %18 %26
OpSelectionMerge %32 None
OpBranchConditional %31 %33 %34
%33 = OpLabel
OpBranch %32
%34 = OpLabel
OpReturn
%32 = OpLabel
"""


def _guard(text):
    from tests.conformance.vulkan_resources import _definitions

    module = "%17 = OpTypeInt 32 0\n%18 = OpConstant %17 0\n" + text
    return vulkan_callables._rust_body(
        [line.split() for line in text.splitlines()], _definitions(module), "%2"
    )


@pytest.mark.parametrize(
    "before,after",
    [
        ("%2 0", "%2 1"),
        ("%2 0", "%3 0"),
        ("%18 %26", "%18 %99"),
        ("OpULessThan", "OpSLessThan"),
        ("%31 %33 %34", "%31 %34 %33"),
        ("%31 %33 %34", "%30 %33 %34"),
        ("OpBranch %32", "OpBranch %34"),
        ("OpReturn", "OpStore %2 %18"),
    ],
)
def test_rust_guard_must_branch_to_the_correct_arm(before, after):
    assert _guard(_GUARD) == []
    assert before in _GUARD
    with pytest.raises(InterfaceChanged):
        _guard(_GUARD.replace(before, after))


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="needs a Vulkan device"
)
def test_real_rust_payload_return_and_counter_are_independent():
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if (
        not lowering.can_lower("rust")
        or not lowering.can_lower("glsl")
        or not validators.available("spirv")
    ):
        pytest.skip("requires the Rust and GLSL compilers and SPIR-V tools")
    row = runner.run_output(construct_feature("rust", NAME), "rust")
    assert row.outcome == "supported" and row.sources
    native, translated = row.sources
    call = "spirv_std::arch::execute_callable::<_, 0>(data)"
    assert all("color.x" in text and call in text for text in row.sources)
    jobs = [
        row,
        replace(row, sources=(native, translated.replace("color.x", "color.y"))),
        replace(row, sources=(native, translated.replace(call, call + "; " + call))),
        replace(row, sources=(native.replace("color.x", "color.y"), translated)),
    ]
    (passed, wrong, twice, bad_reference), used = execution.run(
        jobs, runtime.id, workers=1
    )
    assert used == [runtime.id]
    assert passed.runtime == runtime.id and passed.outcome == "supported"
    for row, detail in ((wrong, "caller word 0"), (twice, "callable trace word 1 ")):
        assert row.runtime == runtime.id and row.outcome == "wrong"
        assert (
            execution.failure(row.detail) == execution.DIVERGED and detail in row.detail
        )
    assert not bad_reference.runtime and "native probe diverged" in bad_reference.unrun


@pytest.mark.parametrize(
    "validated,produced", [(False, True), (True, False), (True, True)]
)
def test_submit_the_exact_validated_rust_module(
    tmp_path, monkeypatch, validated, produced
):
    calls = []

    def compile_probe(stage, profile, args, scratch):
        calls.append(("compile", stage, profile))
        root = Path(scratch)
        assert (root / "probe.rs").read_text() == "unchanged"
        assert args == ["probe.rs", "--out-dir", "."]
        if produced:
            (root / "probe.spv").write_bytes(b"original")
        return validators.Verdict(validated, "validator diagnostic")

    def inspect(binary, *, rust):
        assert rust
        assert binary.read_bytes() == b"original"
        calls.append(("inspect", binary.name))
        return (binary, "main"), {}

    monkeypatch.setattr(lowering, "can_lower", lambda language: language == "rust")
    monkeypatch.setattr(validators, "compile_rust", compile_probe)
    monkeypatch.setattr(vulkan_callables, "_inspect", inspect)
    module, error = vulkan_callables._compile(
        tmp_path / "dir", "rust", "unchanged", pytest.fail, rustgpu.CALLABLE_CORE
    )
    assert calls[0] == ("compile", "ray-generation", rustgpu.CALLABLE_CORE)
    if validated and produced:
        assert module == (tmp_path / "dir" / "probe.spv", "main")
        assert not error and calls[1:] == [("inspect", "probe.spv")]
    else:
        assert not module and len(calls) == 1
        assert (
            error["outcome"] == "unavailable"
            and "validator diagnostic" in error["message"]
        )
