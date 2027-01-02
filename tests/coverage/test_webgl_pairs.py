"""Test exact fragment comparisons between two real APIs, including missing evidence."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from tools.coverage import (
    execution,
    issues,
    linking,
    pairs,
    probes,
    publish,
    report,
    runner,
    validators,
    webgl,
    webgl_pairs,
)
from tools.coverage.model import Feature, Result


def _feature(name="integer-arithmetic"):
    category = next(
        k
        for k in ("operator", "control-flow", "type")
        if name in webgl.scalar_results(k)
    )
    return Feature("webgl", category, name, None)


def _example(target="gles"):
    f = _feature()
    return Result(
        f,
        "pair",
        "supported",
        into=target,
        sources=(runner._row_probe(f, "webgl").source, "target"),
    )


def test_only_projected_webgl_scalar_pairs_use_two_devices():
    row = _example()
    assert execution.executable(row) and not execution.unlowered([row])
    assert not linking.linkable(row) and not execution.runs_pair("webgl", "gles")
    for change in (
        dict(direction="output"),
        dict(into="wgsl"),
        dict(validator="", partner_target="vulkan"),
        dict(reference="gles"),
        dict(outcome="wrong"),
        dict(sources=(probes.build(row.feature, "webgl").source, "target")),
    ):
        assert not execution.executable(replace(row, **change))
    for change in (
        dict(stage="vertex"),
        dict(category="function"),
        dict(name="other"),
        dict(target="vulkan"),
        dict(extension="GL_EXT_foo"),
    ):
        f = replace(row.feature, **change)
        assert not execution.executable(replace(row, feature=f))
        assert not webgl_pairs.matches(f, replace(row.feature, language="gles"))
        assert not webgl_pairs.matches(row.feature, replace(f, language="gles"))


@pytest.mark.parametrize("name,category", sorted(webgl_pairs.ORIGINALS.items()))
@pytest.mark.parametrize("target", ("glsl", "gles"))
def test_graphics_pairs_use_both_unmodified_programs(
    monkeypatch, name, category, target
):
    stage = "vertex" if name in webgl.VERTEX else "fragment"
    feature = Feature("webgl", category, name, None, stage=stage)
    other = replace(feature, language=target)
    assert webgl_pairs.matches(feature, other)
    for change in (
        dict(target="vulkan"),
        dict(stage="compute"),
        dict(stage="fragment" if stage == "vertex" else "vertex"),
        dict(category="function"),
        dict(spelling="alias"),
        dict(extension="GL_EXT_other"),
    ):
        assert not webgl_pairs.matches(feature, replace(other, **change))
        assert not webgl_pairs.matches(replace(feature, **change), other)
    saved, checked = {}, []
    monkeypatch.setattr(validators, "available", lambda *args: True)
    monkeypatch.setattr(
        runner, "_keep", lambda f, d, l, n, text: saved.update({n: text})
    )

    def validate(language, source, stage, *args):
        checked.append((language, source, stage))
        return validators.Verdict(True)

    monkeypatch.setattr(runner, "_validated", validate)
    row = pairs.run_pair(feature, "webgl", target, other)
    assert execution.executable(row)
    suffix = "vert" if stage == "vertex" else "frag"
    assert row.sources == (saved[f"probe.{suffix}"], saved[f"translated.{suffix}"])
    assert not row.companion_sources and not any("projected" in key for key in saved)
    for language, shader in zip(("webgl", target), row.sources, strict=True):
        assert (language, shader, stage) in checked
    assert not execution.executable(
        replace(row, feature=replace(feature, stage="compute"))
    )
    assert not execution.executable(replace(row, sources=(row.sources[0], "")))
    assert not execution.executable(replace(row, companion_sources=row.sources))
    assert not execution.executable(replace(row, partner_target="vulkan"))


@pytest.mark.parametrize(
    "name", ("vertex", "vertex-index", "instance-index", "point-size")
)
def test_feedback_needs_all_instances_and_the_trailing_guard(name):
    stage = Feature("webgl", webgl_pairs.VERTICES[name], name, None, stage="vertex")
    row = Result(
        stage, "pair", "supported", into="gles", sources=("native", "translated")
    )
    values = list(webgl._positions(name))
    assert len(values) == 6 * (5 if name == "point-size" else 4) + 4
    assert values[-4:] == [-99] * 4
    valid = {"values": values}
    for missing in (1, 4, 5, 12):
        short = {"values": values[:-missing]}
        for pair in ([valid, short], [short, valid]):
            result = webgl._judge(row, "Mesa", pair, device=webgl_pairs.device("gles"))
            assert not result.runtime and "incomplete readback" in result.unrun
    # Equal vertex results do not establish position invariance by themselves.
    assert not execution.executable(
        replace(
            row, feature=replace(stage, name="invariant-position", category="graphics")
        )
    )


def test_witness_writes_cannot_hide_other_body_or_guard_changes():
    for name in ("early-return", "short-circuit-logic"):
        feature = _feature(name)
        raw = probes.build(feature, "webgl").source
        visible = runner._row_probe(feature, "webgl").source
        assert pairs._same_body(raw, visible, name)
        assert not pairs._same_body(raw, visible.replace("if (", "if (false && "), name)
        assert not pairs._same_body(
            raw,
            visible.replace(
                "color = vec4(outp", "color = vec4(0.0); color = vec4(outp", 1
            ),
            name,
        )
        if name == "short-circuit-logic":
            assert not pairs._same_body(
                raw, visible.replace("    outp[0] = -99.0;\n", ""), name
            )


def test_pair_generation_keeps_both_originals_and_checks_the_projected_body(
    monkeypatch,
):
    feature = _feature()
    target = replace(feature, language="glsl")
    files = {}
    saved = []
    monkeypatch.setattr(
        runner, "_keep", lambda f, d, l, n, text: files.update({n: text})
    )
    monkeypatch.setattr(validators, "available", lambda *args: True)

    def validate(language, source, stage, *args):
        saved.append((language, stage, source))
        return validators.Verdict(True)

    monkeypatch.setattr(runner, "_validated", validate)

    def run():
        return pairs.run_pair(feature, "webgl", "glsl", target)

    row = run()
    assert execution.executable(row), row
    for filename in ("probe.frag", "translated.frag"):
        assert "color = vec4(outp[0]" not in files[filename]
    assert row.sources == (files["projected.frag"], files["translated-projected.frag"])
    for i, lang in enumerate(("webgl", "glsl")):
        assert (lang, "fragment", row.sources[i]) in saved
        assert (lang, "fragment", files[("probe.frag", "translated.frag")[i]]) in saved
    translated = runner.translate

    def change(source, *args, **kwargs):
        shader = translated(source, *args, **kwargs)
        return (
            shader.replace("iin[i]", "iin[1]")
            if "color = vec4(outp[0]" in source
            else shader
        )

    monkeypatch.setattr(runner, "translate", change)
    different = run()
    assert different.outcome == "supported" and "changes" in different.unrun
    assert not execution.executable(different)
    assert files["translated.frag"] != files["translated-projected.frag"]


@pytest.mark.parametrize("target", ("glsl", "gles"))
def test_structure_selections_use_the_browser_probe_before_and_after_projection(
    monkeypatch, target
):
    feature = _feature("struct-conditional")
    partner = replace(feature, language=target)
    files = {}
    monkeypatch.setattr(
        runner, "_keep", lambda f, d, l, n, text: files.update({n: text})
    )
    monkeypatch.setattr(validators, "available", lambda *args: True)
    monkeypatch.setattr(runner, "_validated", lambda *args: validators.Verdict(True))

    row = pairs.run_pair(feature, "webgl", target, partner)
    assert execution.executable(row), row.unrun
    native, translated = row.sources
    assert native == runner._row_probe(feature, "webgl").source
    assert "? (r = p).a : (r = q).a" in native
    assert "? (s = q).b : (s = p).b" in native
    assert pairs._same_body(files["probe.frag"], native, feature.name)
    assert pairs._same_body(files["translated.frag"], translated, feature.name)
    for change in ("iin[i] > 7", "iin[i] & 1", "s.b + 4.0"):
        assert not pairs._same_body(
            files["probe.frag"], native.replace(change, "0"), feature.name
        )


@pytest.mark.parametrize("target", ("glsl", "gles"))
def test_the_selector_needs_both_contexts_and_always_reexecutes_the_translation(
    monkeypatch, target
):
    row = _example(target)
    expected = webgl.scalar_results("operator")[row.feature.name]
    runtime = webgl_pairs.device(target)
    gl = webgl_pairs.DEVICES[target]
    calls = []

    def native(items):
        assert [r.sources for i, r in items] == [(row.sources[0],)]
        return "Chromium", [[{"values": expected}]]

    def read(api, jobs, root):
        assert api == linking.CONTEXTS[target][0]
        calls.append(jobs[0]["webgl_pair"])
        values = expected.copy()
        if calls[-1] == "mutated":
            values[-1] = 4
        return {0: {"values": values, "version": "GL under test"}}, gl

    monkeypatch.setattr(webgl, "_readbacks", native)
    monkeypatch.setattr(linking, "_link_chunk", read)
    cache = SimpleNamespace(
        forget_unused=lambda: None,
        lookup=lambda *args: pytest.fail("unexpected SPIR-V cache lookup"),
    )
    monkeypatch.setattr(execution, "_kept", lambda *_: cache)
    for selector in (
        webgl.RUNTIME,
        gl,
        "vulkan-lavapipe",
        webgl_pairs.device("glsl" if target == "gles" else "gles"),
    ):
        (missing,), used = execution.run([replace(row, runtime=runtime)], selector)
        assert not missing.runtime and not used and not calls
        assert missing.unrun == webgl_pairs.NOT_SELECTED and not execution.idle(
            [missing], runtimes=selector
        )
    for selector in (runtime, f"{webgl.RUNTIME},{gl}", "available"):
        (ok,), used = execution.run([row], selector)
        assert ok.runtime == runtime and set(used) == {webgl.RUNTIME, gl}
        assert not ok.linked and not execution.idle([ok])
    (wrong,), _ = execution.run(
        [replace(row, sources=(row.sources[0], "mutated"))], runtime
    )
    assert calls == ["target"] * 3 + ["mutated"]
    assert wrong.outcome == "wrong" and "Component 63" in wrong.detail
    assert issues.device_check(wrong.detail) == ("runtime", runtime)
    (cell,) = report._pairs([wrong], [], execute=True)
    assert cell["executes"] and cell["executions"] == {runtime: 1}
    assert "projected fragment colors" in publish.cell_markdown(
        cell, {"commit": "d" * 40, "date": "2026-01-01"}
    )


@pytest.mark.parametrize(
    "failure",
    ("browser", "native", "both", "renderer", "missing", "truncated", "guard"),
)
def test_incomplete_or_equally_faulty_readbacks_earn_no_execution(monkeypatch, failure):
    row = _example()
    good = webgl.scalar_results("operator")[row.feature.name]
    bad = good[:-1] + [4]

    def native(items):
        if failure == "browser":
            raise RuntimeError("no browser")
        return "Chromium", [
            [{"values": bad if failure in ("native", "both") else good}]
        ]

    def translated(api, jobs, root):
        assert failure != "browser"
        values = (
            good[:-1] if failure == "truncated" else bad if failure == "both" else good
        )
        d = {"version": "OpenGL ES", "values": values}
        if failure == "guard":
            d = {"unrun": "guard pixel changed", "version": "OpenGL ES"}
        return ({} if failure == "missing" else {0: d}), (
            "opengl-llvmpipe" if failure == "renderer" else "opengles-llvmpipe"
        )

    monkeypatch.setattr(webgl, "_readbacks", native)
    monkeypatch.setattr(linking, "_link_chunk", translated)
    (missing,), used = execution.run([row], webgl_pairs.device("gles"))
    assert not missing.runtime and not used and missing.unrun
    assert missing.outcome == "supported" and execution.idle([missing]) == [
        "webgl to gles"
    ]


def test_std140_word_uploads_preserve_sign_nonfinite_values_stride_and_guards():
    import struct

    from tools.coverage import webgl_pair_draw, webgl_vectors

    for name, field in (
        ("intBitsToFloat", "iin"),
        ("uintBitsToFloat", "uin"),
        ("isnan", "fin"),
        ("floatBitsToUint", "fin"),
    ):
        rows, _ = webgl_vectors.cases()[name]
        for k, values in enumerate(rows):
            data = webgl_pair_draw._uniforms([field], {field: rows}, k, name)
            words = struct.unpack("128I", data)
            assert words[::4][:3] == tuple(word & 0xFFFFFFFF for word in values)
            assert words[12] == 8 + (k + 4) % 16
            assert all(word == 0 for j, word in enumerate(words) if j % 4)
    assert webgl_pair_draw._version(False, "packHalf2x16") == "#version 420 core\n"
    assert webgl_pair_draw._version(False, "packUnorm2x16") == "#version 400 core\n"
    assert webgl_pair_draw._version(True, "packHalf2x16") == "#version 300 es\n"


def test_only_the_webgl_translation_has_mesa_padding_and_the_expected_register_view():
    from tools.coverage import webgl_pair_draw as draw
    from tools.coverage import webgl_uniforms

    inputs = SimpleNamespace(binding=0, index=3, size=512)
    params = SimpleNamespace(binding=0, index=0, size=48)
    blocks = {"Uniforms": inputs, "Params": params}
    spec = webgl_uniforms.parameters("uniform-std140-array", "input")
    assert spec["size"] == 9 and draw._block_size(spec) == 48
    layout = draw._layout(blocks, ["fin"], spec)
    assert layout["e[0]"] == (0x1406, 2, 0, 0, 16, 0, 0)
    assert layout["d"] == (0x1406, 1, 0, 32, 0, 0, 0)
    assert layout["fin[0]"] == (0x1406, 32, 3, 0, 16, 0, 0)
    for changes in (dict(binding=1), dict(index=3), dict(size=36), dict(size=64)):
        bad = SimpleNamespace(**{**vars(params), **changes})
        assert draw._layout({**blocks, "Params": bad}, ["fin"], spec) is None
    blocks.pop("Params")
    assert draw._layout(blocks, ["fin"], spec) is None

    spec = webgl_uniforms.parameters("uniform-row-major-array", "input")
    assert spec["fields"][0][0] == "m[0]"
    params.size = 64
    inputs.size = 1024
    layout = draw._layout({**blocks, "Params": params}, ["fin", "iin"], spec)
    assert "m[0]" not in layout
    assert layout["crossgl_cbuffer_registers[0]"] == (0x8DC8, 4, 0, 0, 16, 0, 0)


def test_sampler_resources_cover_their_declared_mips_faces_channels_and_units():
    from tools.coverage import webgl_pair_textures as draw
    from tools.coverage import webgl_textures

    field = draw.field(webgl_textures.descriptor("array-of-textures"))
    assert field == ("tex[0]", (0x8B5E, 2, -1, -1, -1, -1, 0))
    assert draw.field(webgl_textures.descriptor("texture-3d"))[1][0] == 0x8B5F
    assert draw.field(webgl_textures.descriptor("texture-cube"))[1][0] == 0x8B60
    assert draw.field(webgl_textures.descriptor("texture-2d-array"))[1][0] == 0x8DC1
    pixels = draw._pixels(0, 0, 8, 5, 0, 3)
    assert len(pixels) == 3 * 5 * 8 * 4
    assert list(pixels[-4:]) == [120 / 256, -240 / 256, 1 + 120 / 256, 1 - 120 / 256]
    assert draw._pixels(1, 0, 8, 5, 0, 1)[0] == 65 / 256
    assert draw._pixels(0, 3, 1, 1, 0, 1)[0] == 193 / 256
    assert draw._pixels(0, 0, 5, 5, 5, 1)[0] == 201 / 256


@pytest.mark.parametrize("target", ["glsl", "gles"])
@pytest.mark.parametrize(
    "name,tolerance",
    [("cos", 2**-12), ("asin", 2**-19), ("atan", 2**-19), ("pow", 2**-19)],
)
def test_highp_math_requires_two_independently_accurate_originals(
    target, name, tolerance
):
    from tools.coverage import webgl_vectors

    feature = Feature("webgl", "function", name, None, crossgl=name, stage="fragment")
    row = Result(feature, "pair", "supported", into=target)
    device = webgl_pairs.device(target)
    _, expected = webgl_vectors.cases()[name]

    def changed(factor):
        values = expected.copy()
        values[62] *= 1 + factor * tolerance
        return values

    def judge(browser, original, translated):
        pair = [{"values": browser}, {"original": original, "values": translated}]
        return webgl._judge(row, "browser and GL", pair, device=device)

    original = changed(0.25)
    good = judge(expected, original, original)
    assert good.runtime == device and good.outcome == "supported"
    assert "1 of 64 components" in good.detail
    # Matching the browser is insufficient if the same shader gives a
    # different result from the translation on the target driver.
    different = judge(expected, original, expected)
    assert different.outcome == "wrong" and "Component 62 " in different.detail
    # Both references meet their independent host limits but their distance
    # exceeds the allowed native difference.
    split = judge(changed(-0.75), changed(0.75), changed(0.75))
    assert not split.runtime and "against the browser" in split.unrun
    outside = changed(2)
    bad_browser = judge(outside, original, original)
    assert not bad_browser.runtime and "native probe diverged" in bad_browser.unrun
    for invalid in (
        None,
        original[:-1],
        original + [0],
        outside,
        original[:-1] + [2],
        original[:-2] + [float("nan"), 3],
    ):
        bad = judge(
            expected, invalid, invalid if invalid and len(invalid) == 64 else original
        )
        assert not bad.runtime and bad.unrun


@pytest.mark.parametrize("target", ["glsl", "gles"])
def test_math_draws_send_the_same_unmodified_projection_to_both_devices(
    monkeypatch, target
):
    from tools.coverage import webgl_vectors

    name = "pow"
    signature = next(
        sig for sig, names in webgl_vectors._OVERLOADS.items() if name in names
    )
    f = Feature("webgl", "function", name, signature, crossgl=name, stage="fragment")
    native = probes.build(
        f, "webgl", fragment_color=webgl.projection(f, pair=True)
    ).source
    row = Result(f, "pair", "supported", into=target, sources=(native, "translation"))
    assert execution.executable(row)
    _, expected = webgl_vectors.cases()[name]
    uploads = []

    def browser(items):
        assert [r.sources for i, r in items] == [(native,)]
        return "Chromium", [[{"values": expected}]]

    def driver(api, jobs, root):
        assert api == linking.CONTEXTS[target][0]
        (job,) = jobs
        assert job["original"] == native and job["webgl_pair"] == "translation"
        assert job["names"] == ["fin"] and job["samples"] == webgl._samples(f)
        uploads.append(job)
        reply = {"values": expected, "version": "Mesa"}
        if len(uploads) == 1:
            reply["original"] = expected
        return {job["id"]: reply}, webgl_pairs.DEVICES[target]

    monkeypatch.setattr(webgl, "_readbacks", browser)
    monkeypatch.setattr(linking, "_link_chunk", driver)
    (good,), _ = execution.run([row])
    assert good.runtime == webgl_pairs.device(target) and good.outcome == "supported"
    (missing,), _ = execution.run([row])
    assert not missing.runtime and "incomplete same-device WebGL" in missing.unrun
