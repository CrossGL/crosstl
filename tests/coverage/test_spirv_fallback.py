"""The Metal matrix can consume a checked Linux input, never inherit its verdict."""

import sys
from dataclasses import replace
from pathlib import Path

import pytest

from tools.coverage import __main__ as cli
from tools.coverage import (
    constructs,
    features,
    lowering,
    pairs,
    probes,
    report,
    runner,
    spirv_fallback,
    validators,
)
from tools.coverage.model import Result

from .construct_grammar import construct_feature

ASSEMBLY = 'OpEntryPoint GLCompute %main "main"\n'
HLSL = construct_feature("spirv", "default-argument")
SLANG = construct_feature("spirv", "pointer-local")
ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ".github/workflows/coverage.yml"


def _original(feature, assembly=ASSEMBLY):
    return Result(feature, "input", "supported", sources=(assembly, "round trip"))


@pytest.fixture
def checkout(monkeypatch):
    read = Path.read_bytes
    files = {}

    def change(path, content):
        files[ROOT / path] = content
        spirv_fallback._recipe.cache_clear()

    monkeypatch.setattr(
        Path, "read_bytes", lambda path: files[path] if path in files else read(path)
    )
    spirv_fallback._recipe.cache_clear()
    yield change
    spirv_fallback._recipe.cache_clear()


@pytest.fixture
def apple(monkeypatch):
    monkeypatch.setattr(lowering, "can_lower", lambda language: language == "glsl")
    monkeypatch.setattr(validators, "version", lambda tool: f"{tool} v1")
    monkeypatch.setattr(validators, "missing", lambda language, target="": "")
    calls = []

    def validate(language, source, stage, entry, *args):
        calls.append((language, source, stage, entry))
        return validators.Verdict(True)

    monkeypatch.setattr(validators, "validate", validate)
    return calls


@pytest.mark.parametrize("feature,tool", [(HLSL, "dxc"), (SLANG, "slangc")])
def test_metal_matrix_compiles_the_translation_of_a_revalidated_input(
    apple, monkeypatch, tmp_path, feature, tool, checkout
):
    target = construct_feature("metal", feature.name)
    partner = Result(
        target, "output", "supported", semantic=constructs.semantic_id(target)
    )
    linux = report.build([_original(feature)], ["spirv"], ["input"])
    assert linux["validators"][tool] == f"{tool} v1"
    # A new readback test landed between the published Linux row and the Metal matrix.
    raw = (ROOT / WORKFLOW).read_bytes()
    marker = b"Check texture, image and counter readbacks on Mesa"
    prefix, step = raw.split(marker, 1)
    command = b"python -m tools.pytest_required -q -rs\n"
    extra = b"          tests/conformance/test_vulkan_draw.py::test_another_draw\n"
    assert command in step
    checkout(WORKFLOW, prefix + marker + step.replace(command, command + extra, 1))
    metal = report.build([partner], ["metal"], ["output"])
    for name, text in report.site(report.merge([linux, metal])).items():
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(text)
    native = probes.build(target, "metal")
    translated = "kernel void translated() {}"

    def translate(source, suffix, backend, importer):
        assert (source, suffix, backend, importer) == (
            ASSEMBLY,
            ".spvasm",
            "metal",
            "vulkan",
        )
        return translated

    monkeypatch.setattr(runner, "translate", translate)
    monkeypatch.setattr(
        features,
        "load",
        lambda language, **kw: [feature if language == "spirv" else target],
    )
    result = tmp_path / "pairs.json"
    args = [
        "run",
        "--pairs",
        str(tmp_path / "coverage.json"),
        "--backend",
        "metal",
        "--strict",
        "--offline",
        "--jobs",
        "1",
        "--output",
        str(result),
    ]
    assert cli.main(args) == 0
    [cell] = report.load(result)["pairs"]
    [verdict] = cell["features"]
    assert verdict["outcome"] == "supported"
    assert not verdict.get("runtime") and "native_spirv" not in verdict
    assert apple == [
        ("spirv", ASSEMBLY, "compute", "main"),
        ("metal", native.source, "compute", native.entry),
        ("metal", translated, "compute", ""),
    ]

    def reject(language, source, *args):
        return validators.Verdict(source != translated, "Metal compiler rejection")

    monkeypatch.setattr(validators, "validate", reject)
    assert cli.main(args) == 0
    [cell] = report.load(result)["pairs"]
    [verdict] = cell["features"]
    assert (
        verdict["outcome"] == "wrong"
        and "Metal compiler rejection" in verdict["detail"]
    )
    assert verdict["rejected"]["source"] == ASSEMBLY


def test_unsupported_and_unrelated_inputs_are_never_retained(apple, monkeypatch):
    eligible = _original(HLSL)
    assert not spirv_fallback.retain(
        [
            replace(eligible, direction="output"),
            replace(eligible, outcome="untested"),
            replace(eligible, outcome="wrong"),
            replace(eligible, sources=()),
            replace(eligible, feature=replace(HLSL, stage="vertex")),
            replace(eligible, feature=replace(HLSL, language="hlsl")),
            _original(construct_feature("spirv", "barrier-in-loop")),
            _original(HLSL, "x" * (spirv_fallback.MAX_BYTES + 1)),
        ]
    )
    monkeypatch.setattr(spirv_fallback, "MAX_PROBES", 1)
    assert list(spirv_fallback.retain([eligible, _original(SLANG)])) == [HLSL.key]


def test_stale_modules_or_compilers_cannot_supply_a_probe(apple, monkeypatch):
    versions = {"dxc": "dxc v1"}
    stamp = spirv_fallback.retain([_original(HLSL)])[HLSL.key]
    recover = spirv_fallback.recover
    assert not recover(HLSL, stamp, {})
    assert not recover(HLSL, stamp, {"dxc": "dxc v2"})
    assert not recover(SLANG, stamp, {"slangc": "slangc v1"})
    assert not recover(HLSL, stamp, None)
    for corrupted in (
        None,
        {},
        dict(stamp, sha256=[stamp["sha256"]]),
        dict(stamp, sha256="other", workflow="unchanged", validated=True),
        dict(stamp, assembly=None),
        dict(stamp, assembly=ASSEMBLY + " "),
    ):
        assert not recover(HLSL, corrupted, versions)
    for source in (
        ASSEMBLY.replace("GLCompute", "Vertex"),
        ASSEMBLY.replace('"main"', '"other"'),
        ASSEMBLY * 2,
    ):
        stale = spirv_fallback.retain([_original(HLSL, source)])[HLSL.key]
        assert not recover(HLSL, stale, versions)

    original = probes.build(replace(HLSL, language="hlsl"), "hlsl")
    with monkeypatch.context() as change:
        change.setattr(
            probes, "build", lambda *_: replace(original, source=original.source + " ")
        )
        assert not recover(HLSL, stamp, versions)
    with monkeypatch.context() as change:
        change.setattr(spirv_fallback, "_recipe", lambda _: ("other flags",))
        assert not recover(HLSL, stamp, versions)
    monkeypatch.setattr(lowering, "can_lower", lambda _: True)
    assert not recover(HLSL, stamp, versions)
    assert not apple


def test_legacy_workflow_fingerprints_require_the_original_bytes(
    apple, monkeypatch, checkout
):
    raw = (ROOT / WORKFLOW).read_bytes()
    with monkeypatch.context() as missing:
        missing.setitem(sys.modules, "yaml", None)
        legacy = spirv_fallback.retain([_original(HLSL)])[HLSL.key]
    checkout(WORKFLOW, raw)
    assert legacy != spirv_fallback.retain([_original(HLSL)])[HLSL.key]
    assert spirv_fallback.recover(HLSL, legacy, {"dxc": "dxc v1"})
    checkout(WORKFLOW, raw + b"\n# changed\n")
    assert not spirv_fallback.recover(HLSL, legacy, {"dxc": "dxc v1"})
    assert len(apple) == 1


def test_only_known_mesa_translator_checks_leave_the_recipe_unchanged():
    raw = (ROOT / WORKFLOW).read_bytes()
    writes = (
        b"tests/test_translator/test_private_view_writes.py",
        b"tests/test_translator/test_union_buffer_lane_writes.py::test_concurrent_subword_updates_keep_every_lane_and_guard",
        b"tests/test_translator/test_union_shared_byte_writes.py",
        b"tests/test_translator/test_barrier_exits.py::test_the_invocations_that_stay_compute_what_they_did",
        b"tests/test_translator/test_barrier_exits.py::test_pointers_formed_after_an_early_return_follow_their_index",
        b"tests/test_translator/test_barrier_exits.py::test_partial_columns_keep_the_entire_group_at_the_barrier",
    )
    before = raw
    for selector in writes:
        line = b"          " + selector + b"\n"
        assert before.count(line) == 1
        before = before.replace(line, b"")
    fingerprint = spirv_fallback._workflow
    assert fingerprint(raw) == fingerprint(before)
    split = b"          --next-group -q -rs\n"
    assert raw.count(split) >= 3
    for flags in (
        b"",
        b"          --next-group -q -x\n",
        b"          --collect-only\n",
    ):
        assert fingerprint(raw.replace(split, flags, 1)) != fingerprint(raw)
    for unsupported in (
        b"tests/test_translator/test_other.py",
        writes[0] + b"::test_extra",
        writes[1].split(b"::")[0],
        writes[2] + b" && postprocess",
        writes[2] + b" --collect-only",
        writes[3].split(b"::")[0],
        writes[4] + b"[rust]",
        writes[5].replace(b"test_partial_columns", b"test_other_columns"),
    ):
        assert fingerprint(raw.replace(writes[2], unsupported)) != fingerprint(before)

    # The lavapipe step has its own test list. A new translator command there
    # still changes the recipe even if the very same file runs on Mesa.
    other = b"Check SPIR-V interfaces and readbacks on lavapipe"
    prefix, step = raw.split(other, 1)
    command = b"python -m tools.pytest_required -q -rs\n"
    extra = b"          " + writes[0] + b"\n"
    assert fingerprint(
        prefix + other + step.replace(command, command + extra, 1)
    ) != fingerprint(raw)


def test_compiler_and_validation_changes_require_a_fresh_input(apple, checkout):
    # A sibling job can define an anchor used by the producer. Changing that
    # shared step matters even though running another sibling test does not.
    raw = b"""
env: {SLANG_VERSION: '2026.20'}
jobs:
  plan: {runs-on: ubuntu-24.04}
  rust:
    steps:
      - &compiler
        uses: ./install-linux-dxc
        with: {pinned: 'true'}
      - run: test-rust
  linux:
    steps:
      - *compiler
      - name: Check SPIR-V interfaces and readbacks on lavapipe
        run: >-
          python -m tools.pytest_required -q -rs
          'tests/coverage/test_execution.py::test_interface[wgsl]'
          tests/coverage/test_election.py::test_works
      - run: python -m tools.coverage run --strict
  metal: {needs: plan, runs-on: xcode-27}
"""
    versions = {"dxc": "dxc v1", "slangc": "slangc v1"}
    checkout(WORKFLOW, raw)
    kept = spirv_fallback.retain([_original(HLSL), _original(SLANG)])
    checkout(
        WORKFLOW,
        raw.replace(b"test-rust", b"test-rust-more").replace(
            b"test_works", b"test_other"
        ),
    )
    for feature in (HLSL, SLANG):
        assert spirv_fallback.recover(feature, kept[feature.key], versions)
    apple.clear()
    for old, new in (
        (b"2026.20", b"2026.21"),
        (b"'2026.20'", b"2026.20"),
        (b"pinned: 'true'", b"pinned: 'false'"),
        (b"--strict", b"--other-flags"),
        (b"-q -rs", b"-q -rs --something"),
        (b"test_works", b"test_works && other-command"),
        (b"xcode-27", b"xcode-28"),
        (b"needs: plan", b"needs: rust"),
        (b"  linux:\n", b"  linux:\n    env: {PATH: changed}\n"),
        (b"  linux:\n", b"  linux: {}\n  linux:\n"),
    ):
        checkout(WORKFLOW, raw.replace(old, new))
        for feature in (HLSL, SLANG):
            assert not spirv_fallback.recover(feature, kept[feature.key], versions)
    assert not apple


@pytest.mark.parametrize(
    "feature,tool,path",
    [
        (HLSL, "dxc", ".github/actions/install-linux-dxc/action.yml"),
        (SLANG, "slangc", ".github/actions/install-slangc/action.yml"),
        (HLSL, "dxc", ".github/actions/install-shader-validators/action.yml"),
        (SLANG, "slangc", "tools/coverage/lowering.py"),
        (HLSL, "dxc", "tools/coverage/spirv_input.py"),
        (SLANG, "slangc", "tools/coverage/validators.py"),
    ],
)
def test_local_recipe_sources_remain_part_of_the_stamp(
    apple, checkout, feature, tool, path
):
    stamp = spirv_fallback.retain([_original(feature)])[feature.key]
    checkout(path, (ROOT / path).read_bytes() + b" ")
    assert not spirv_fallback.recover(feature, stamp, {tool: f"{tool} v1"})
    assert not apple


def test_only_the_metal_worker_can_use_a_published_module(apple, monkeypatch):
    stamp = spirv_fallback.retain([_original(HLSL)])[HLSL.key]
    saved = stamp, {"dxc": "dxc v1"}
    other = construct_feature("hlsl", HLSL.name)
    assert pairs.run_pair(HLSL, "spirv", "hlsl", other, saved).outcome == "untested"
    assert not apple
    monkeypatch.setattr(
        validators, "validate", lambda *_: validators.Verdict(False, "bad input")
    )
    partner = construct_feature("metal", HLSL.name)
    assert pairs.run_pair(HLSL, "spirv", "metal", partner, saved).outcome == "untested"
    monkeypatch.setattr(validators, "available", lambda *_: False)
    assert not spirv_fallback.recover(HLSL, *saved)
