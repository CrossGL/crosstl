"""Original HLSL, Slang and WGSL scalar buffers beside named PoCL arguments."""

import os
from dataclasses import replace

import pytest

from tools.coverage import (
    execution,
    glsl_opencl_desktop,
    opencl_compute,
    opencl_named,
    pairs,
    probes,
    report,
    validators,
)
from tools.coverage import vulkan_to_opencl as host
from tools.coverage.model import PAIR, DirectCompute, Feature, Result

_ORIGINS = ("hlsl", "slang", "wgsl")
_ARRAY = Feature(
    "opencl", "type", "array-initializer", None, "OpTypeArray OpConstantComposite"
)
_POINTS = Feature("opencl", "type", "vector-array", None, "OpTypeArray OpTypeVector")
_UNARY = Feature(
    "opencl", "operator", "vector-unary-operators", None, "OpFNegate OpNot"
)
_ARITHMETIC = Feature(
    "opencl", "operator", "vector-scalar-arithmetic", None, "OpFSub OpFDiv"
)
_SCALE = Feature(
    "opencl", "operator", "vector-scalar-product", None, "OpVectorTimesScalar"
)
_LOGIC = Feature(
    "opencl", "control-flow", "short-circuit-logic", None, "OpLogicalAnd OpLogicalOr"
)


def _raw(language, target=_ARRAY):
    source = replace(target, language=language)
    original = probes.build(source, language)
    return Result(
        source,
        PAIR,
        "supported",
        into="opencl",
        sources=(original.source, "kernel"),
        direct=DirectCompute(source, original.source),
    )


def _changed(row, source):
    return replace(
        row, sources=(source, row.sources[1]), direct=DirectCompute(row.feature, source)
    )


@pytest.mark.parametrize("language", _ORIGINS)
def test_only_preserved_sources_and_private_invocation_addresses(language):
    row = _raw(language)
    source, _ = row.sources
    assert host.matches(row.feature, _ARRAY) and execution.executable(row)
    assert opencl_named.inputs(language, source) == ["iin"]
    assert not host.matches(row.feature, replace(_ARRAY, stage="vertex"))
    assert not host.matches(row.feature, replace(_ARRAY, name="array"))
    assert not host.accepts(replace(row, reference="opencl"))
    assert not host.accepts(replace(row, partner_target="vulkan"))
    assert not host.accepts(replace(row, direct=None))
    assert not host.accepts(replace(row, storage_offset=1))
    assert not host.accepts(replace(row, sources=(source + "\n", "kernel")))
    for other in set(_ORIGINS) - {language}:
        assert not host.accepts(_changed(row, _raw(other).sources[0]))
    binding = {
        "hlsl": ("register(u1)", "register(u0)"),
        "slang": ("float> outp;", "float> outp : register(u3);"),
        "wgsl": ("@group(0)", "@group(1)"),
    }
    for old, new in (
        binding[language],
        ("1, 1, 1", "1, 2, 1"),
        ("id.x;", "id.y;"),
        ("iin[i]", "iin[0]"),
        ("outp[i]", "outp[i+1]"),
        ("outp[i]", "id.x = 0; outp[i]"),
        ("outp[i]", "i++; outp[i]"),
        ("outp[i]", "unsafe(&(iin[i])); outp[i]"),
        ("outp[i]", "outp /* hidden */ [i]"),
    ):
        assert old in source
        assert not host.accepts(_changed(row, source.replace(old, new)))


@pytest.mark.parametrize("language", _ORIGINS)
def test_no_opengl_replay_or_translation_without_a_native_compiler(
    language, monkeypatch
):
    row = _raw(language)
    monkeypatch.setattr(host.lowering, "can_lower", lambda lang: lang != language)
    monkeypatch.setattr(
        opencl_compute, "_batch", lambda *_: pytest.fail("ran without a reference")
    )
    (missing,), used = execution.run([row], host.RUNTIME)
    assert (
        not used and not missing.runtime and validators.TOOLS[language] in missing.unrun
    )
    assert execution.idle([missing]) == [f"{language} to opencl"]
    for selection in (glsl_opencl_desktop.RUNTIME, *host.DEVICES):
        (skipped,), used = execution.run([row], selection)
        assert not used and skipped.unrun == host.NOT_SELECTED
        assert not execution.idle([skipped])


def test_last_word_and_truncated_receipts_on_both_devices(tmp_path, monkeypatch):
    row = _raw("slang")
    valid = host.shared.scalar_words(row.feature).tolist()
    assert len(valid) == 64
    bad = valid.copy()
    bad[-1] ^= 1
    exact = {"words": valid, "version": "source", "matched": True}

    def compare(receipt):
        ((_, result),) = host.compare([(0, row)], {0: receipt}, tmp_path, host.DEVICES)
        return result

    monkeypatch.setattr(
        opencl_compute,
        "_batch",
        lambda *_: pytest.fail("dispatched on missing or wrong last input"),
    )
    for words in (valid[:-1], bad):
        result = compare({**exact, "words": words})
        assert not result.runtime and result.unrun
        if words == bad:
            assert "Word 63:" in result.unrun
    monkeypatch.setattr(
        opencl_compute,
        "_batch",
        lambda *_: {0: {"words": valid[:-1], "version": "target"}},
    )
    short = compare(exact)
    assert not short.runtime and "no translated" in short.unrun
    monkeypatch.setattr(
        opencl_compute, "_batch", lambda *_: {0: {"words": bad, "version": "target"}}
    )
    changed = compare(exact)
    assert changed.runtime == host.RUNTIME and changed.outcome == "wrong"
    assert "Word 63:" in changed.detail


def _pair(language, target):
    source = replace(target, language=language)
    original = probes.build(source, language)
    assert validators.validate(
        language, original.source, "compute", original.entry
    ).accepted
    row = pairs.run_pair(source, language, "opencl", target)
    assert execution.executable(row) and row.sources[0] == original.source
    assert row.validator == "clang"
    return row


def _controls(language):
    row = _pair(language, _ARRAY)
    source, kernel = row.sources
    logic = _pair(language, _LOGIC)
    yield row, ""
    yield logic, ""
    wrapped = _pair(
        language,
        Feature(
            "opencl", "operator", "unsigned-wraparound", None, "OpIAdd OpIMul OpISub"
        ),
    )
    yield wrapped, ""
    raw, translated = wrapped.sources
    offset = {"hlsl": 64, "slang": 128, "wgsl": 192}[language]
    target = next(
        line for line in translated.splitlines() if f"outp[(i + {offset}u)] =" in line
    )
    yield (
        replace(wrapped, sources=(raw, translated.replace(target, ""))),
        f"Word {offset}:",
    )
    store = next(line for line in kernel.splitlines() if "outp[i] = " in line)
    for before, after, reason in (
        ("8.0f", "9.0f", "Word 3:"),
        (store, "", "Word 0:"),
        (store, store + " if (i == 63u) outp[i] = 0.0f;", "unverified OpenCL"),
        (store, store + " iin[i]++;", execution._BROKEN["memory-corruption"]),
        ("outp[i]", "outp[0]", "unverified OpenCL"),
        ("get_global_id(0)", "get_global_id(2)", "unverified OpenCL"),
        ("int* iin", "uint* iin", "unverified OpenCL"),
    ):
        assert before in kernel
        yield replace(row, sources=(source, kernel.replace(before, after))), reason
    source2, kernel2 = logic.sources
    signature = "__global float* fin, __global int* iin"
    assert signature in kernel2
    swapped = kernel2.replace(signature, "__global int* iin, __global float* fin")
    yield replace(logic, sources=(source2, swapped)), "unverified OpenCL"
    # An identical bad array in the kernel and the reference proves neither.
    bad = source.replace("8.0", "9.0")
    assert bad != source
    yield (
        _changed(replace(row, sources=(source, kernel.replace("8.0f", "9.0f"))), bad),
        "native probe diverged",
    )
    changed = source.replace("outp[i] =", "iin[i] = 19; outp[i] =")
    assert changed != source
    yield _changed(row, changed), "native probe changed"


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"),
    reason="requires DXC, slangc, naga, lavapipe and PoCL",
)
def test_unchanged_sources_and_fresh_buffers_across_compiler_environments(monkeypatch):
    from tests.conformance import runner

    monkeypatch.setenv("CROSSTL_CONFORMANCE_MESA", "host")
    cases = [case for language in _ORIGINS for case in _controls(language)]
    suite = runner.run_suite
    environments = {}

    def checked(members, targets, configs, selection, path, *, reference, environment):
        assert targets == ["spirv"] and configs == ["strict"] and reference
        for case in members:
            lang = case.id.split("-", 1)[0]
            text = case.src.read_text()
            row = cases[int(case.id.split("-")[1])][0]
            expected = 256 if row.feature.name == "unsigned-wraparound" else 64
            assert case.threads == 64 and case.group == 1
            assert case.out_count == len(case.out_init) == expected
            assert environment == validators.spirv_environment([text])
            environments[lang] = environment
        return suite(
            members,
            targets,
            configs,
            selection,
            path,
            reference=reference,
            environment=environment,
        )

    monkeypatch.setattr(runner, "run_suite", checked)
    results, used = execution.run([row for row, _ in cases], host.RUNTIME, workers=1)
    assert set(used) == set(host.DEVICES) and len(results) == len(cases)
    assert set(environments) == set(_ORIGINS)
    assert not execution.idle(results, runtimes=host.RUNTIME)
    assert {
        "spirv-as",
        "spirv-dis",
        "spirv-val",
        "dxc",
        "slangc",
        "naga",
        "clang",
    } <= execution.comparison_tools(results)
    for (original, reason), result in zip(cases, results):
        assert result.sources == original.sources
        if reason.startswith(("native ", "unverified ")):
            assert not result.runtime and reason in result.unrun, result
        else:
            assert result.runtime == host.RUNTIME
            assert result.outcome == ("wrong" if reason else "supported")
            assert reason in result.detail
    for cell in report._pairs(results, [(lang, "opencl") for lang in _ORIGINS], True):
        assert cell["executions"] == {host.RUNTIME: 7}


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"),
    reason="requires DXC, slangc, naga, lavapipe and PoCL",
)
def test_opencl_reports_swaps_that_preserve_the_sum(monkeypatch):
    monkeypatch.setenv("CROSSTL_CONFORMANCE_MESA", "host")
    rows = []
    for language, swap in (
        ("hlsl", "v = v.yx;"),
        ("slang", "w = w.yx;"),
        ("wgsl", "v = v.yx; w = w.yx;"),
    ):
        row = _pair(language, _SCALE)
        source, kernel = row.sources
        store = "outp[i] = (w.x + w.y);"
        assert kernel.count(store) == 1
        changed = kernel.replace(store, f"{swap} {store}")
        rows.extend((row, replace(row, sources=(source, changed))))

    results, used = execution.run(rows, host.RUNTIME, workers=1)
    assert set(used) == set(host.DEVICES) and len(results) == len(rows)
    for clean, altered in zip(results[::2], results[1::2]):
        assert clean.runtime == altered.runtime == host.RUNTIME
        assert clean.outcome == "supported"
        assert altered.outcome == "wrong" and "got 0x42000000" in altered.detail


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"),
    reason="requires DXC, slangc, naga, lavapipe and PoCL",
)
def test_opencl_reports_scalar_arithmetic_with_unchanged_sum(monkeypatch):
    changes = (
        ("hlsl", "e.x += 32; g.x -= 1;"),
        ("slang", "e.y += 1; g.y += 1;"),
        ("wgsl", "a.x += 2.0f; c.x -= 1.0f;"),
    )
    _assert_changed_components(monkeypatch, _ARITHMETIC, changes)


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"),
    reason="requires DXC, slangc, naga, lavapipe and PoCL",
)
def test_opencl_reports_unary_changes_with_unchanged_sum(monkeypatch):
    changes = (
        ("hlsl", "n.x += 16.0f; n.y -= 1.0f;"),
        ("slang", "b.x += 16; b.y -= 1;"),
        ("wgsl", "c.x += 16; c.y -= 1;"),
    )
    _assert_changed_components(monkeypatch, _UNARY, changes)


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"),
    reason="requires DXC, slangc, naga, lavapipe and PoCL",
)
def test_opencl_reports_unobserved_array_components(monkeypatch):
    changes = (
        ("hlsl", "pts[1].x = pts[2].x;"),
        ("slang", "if (iin[i] % 3 != 0) pts[0].y += 1.0f;"),
        ("wgsl", "if (iin[i] % 3 != 2) pts[2].y += 1.0f;"),
    )
    _assert_changed_components(monkeypatch, _POINTS, changes)


def _assert_changed_components(monkeypatch, target, changes):
    monkeypatch.setenv("CROSSTL_CONFORMANCE_MESA", "host")
    rows = []
    for language, change in changes:
        row = _pair(language, target)
        source, kernel = row.sources
        store = "outp[i] = "
        assert kernel.count(store) == 2
        changed = kernel.replace(store, f"{change} {store}", 1)
        rows.extend((row, replace(row, sources=(source, changed))))

    results, used = execution.run(rows, host.RUNTIME, workers=1)
    assert set(used) == set(host.DEVICES) and len(results) == len(rows)
    for clean, altered in zip(results[::2], results[1::2]):
        assert clean.runtime == altered.runtime == host.RUNTIME
        assert clean.outcome == "supported"
        assert altered.outcome == "wrong" and "got 0x4b800000" in altered.detail


def test_rust_scalar_arithmetic_requires_both_named_buffers():
    from tools.coverage import runner

    row = _raw("rust", _ARITHMETIC)
    assert host.accepts(row)
    probe = probes.build(row.feature, "rust")
    kernel = runner.translate(
        probe.source,
        probe.suffix,
        runner.OUTPUT_BACKENDS["opencl"],
        runner.INPUT_BACKENDS["rust"],
    )
    assert "16777216.0f" in kernel
    assert opencl_named.bounded(
        kernel, ["fin", "iin"], language="rust", name=_ARITHMETIC.name
    )
    assert not opencl_named.bounded(
        kernel, ["iin", "fin"], language="rust", name=_ARITHMETIC.name
    )


def test_rust_scalar_products_keep_their_private_opencl_layout():
    from tools.coverage import runner

    row = _raw("rust", _SCALE)
    assert host.accepts(row)
    probe = probes.build(row.feature, "rust")
    kernel = runner.translate(
        probe.source,
        probe.suffix,
        runner.OUTPUT_BACKENDS["opencl"],
        runner.INPUT_BACKENDS["rust"],
    )
    assert "32.0f" in kernel
    assert opencl_named.bounded(kernel, ["fin"], language="rust", name=_SCALE.name)
    changed = kernel.replace("outp[i]", "outp[0]")
    assert not opencl_named.bounded(changed, ["fin"], language="rust", name=_SCALE.name)


def test_rust_storage_slices_and_their_opencl_arguments_are_not_interchangeable():
    from tools.coverage import runner

    origin = "rust"
    row = _raw(origin, _LOGIC)
    source, _ = row.sources
    names = ["fin", "iin"]
    assert host.matches(row.feature, _LOGIC)
    assert opencl_named.inputs(origin, source) == names
    assert execution.executable(row)
    for before, after in (
        ("threads(1)", "threads(2)"),
        ("global_invocation_id", "local_invocation_id"),
        ("id.x as usize", "id.y as usize"),
        ("descriptor_set = 0", "descriptor_set = 2"),
        ("binding = 2", "binding = 1"),
        ("&[f32]", "&mut [f32]"),
        ("&[i32]", "&[u32]"),
        ("&mut [f32]", "&[f32]"),
        ("fin[i]", "fin[i+1]"),
        ("outp[i]", "outp[0]"),
        ("outp[i]", "let alias = &mut outp[i]; *alias"),
        ("outp[i]", "let alias = &mut (outp[i]); *alias"),
        ("outp[i]", "#[cfg(debug_assertions)] outp[i]"),
        ("outp[i]", "unsafe { *ptr }"),
        ("outp[i]", "let i = 1; outp[i]"),
    ):
        assert before in source
        assert not host.accepts(_changed(row, source.replace(before, after)))
    raw = probes.build(row.feature, origin)
    kernel = runner.translate(
        source,
        raw.suffix,
        runner.OUTPUT_BACKENDS["opencl"],
        runner.INPUT_BACKENDS[origin],
    )
    assert opencl_named.bounded(kernel, names, language=origin)
    for language in _ORIGINS:
        assert not opencl_named.bounded(kernel, names, language=language)
    signature = "__global const float* fin, __global const int* iin"
    for before, after in (
        (signature, "__global const int* iin, __global const float* fin"),
        ("const float* fin", "float* fin"),
        ("float* outp", "const float* outp"),
        ("int* iin", "uint* iin"),
        ("void probe(", "void compute_main("),
        ("(1, 1, 1)", "(2, 1, 1)"),
        ("outp[i]", "outp[i+1]"),
        ("get_global_id(0)", "get_global_id(2)"),
    ):
        assert before in kernel
        assert not opencl_named.bounded(
            kernel.replace(before, after), names, language=origin
        )


def test_rust_dynamic_access_requires_a_private_vec4_and_both_clamped_indices():
    target = Feature(
        "opencl", "type", "vector-dynamic-index", None, "OpTypeVector OpAccessChain"
    )
    row = _raw("rust", target)
    source = row.sources[0]
    assert host.accepts(row)
    for before, after in (
        ("Vec4::new", "Vec2::new"),
        ("iin[i] & 3", "iin[i] & 7"),
        ("(k + 1) & 3", "(k + 1)"),
        ("unsafe { vector_insert_dynamic", "unsafe { other"),
        ("v.z != 4.0", "v[k + 4] != 4.0"),
        ("outp[i] = 1024.0;", "outp[i + 1] = 1024.0;"),
        ("fin[i]", "fin[0]"),
        ("let k =", "let mut k ="),
    ):
        assert before in source
        assert not host.accepts(_changed(row, source.replace(before, after)))


# SPIR-V uses the compiler input and assembly together in test_opencl_spirv.
@pytest.mark.parametrize("language", ("glsl", *opencl_named.LANGUAGES))
def test_wraparound_blocks_must_belong_to_the_invocation(language, monkeypatch):
    from tools.coverage import opencl_from_gles, runner

    target = Feature(
        "opencl", "operator", "unsigned-wraparound", None, "OpIAdd OpIMul OpISub"
    )
    row = _raw(language, target)
    assert host.accepts(row)
    raw = probes.build(row.feature, language)
    kernel = runner.translate(
        raw.source,
        raw.suffix,
        runner.OUTPUT_BACKENDS["opencl"],
        runner.INPUT_BACKENDS[language],
    )

    def bounded(source, name=target.name):
        if language == "glsl":
            return opencl_from_gles._bounded(source, ["iin"], name)
        return opencl_named.bounded(source, ["iin"], language=language, name=name)

    assert bounded(kernel)
    assert not bounded(kernel, "unsigned-shift")
    for invalid in (1, 63, 65, 191, 193, 256):
        source = raw.source.replace("i + 64", f"i + {invalid}")
        assert source != raw.source and not host.accepts(_changed(row, source))
        offset = "((uint)(64))" if language == "rust" else "64u"
        broken = kernel.replace(offset, offset.replace("64", str(invalid)))
        assert broken != kernel and not bounded(broken)
    monkeypatch.setattr(execution, "THREADS", 32)
    assert not host.accepts(row)
    assert not bounded(kernel)
