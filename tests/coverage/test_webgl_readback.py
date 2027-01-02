"""Browser readbacks require two WebGL draws and an independently checked native result."""

import json
import os
import re
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tools.coverage import execution, linking, probes, runner, webgl
from tools.coverage.model import Feature, Result

# Each edit changes an observable result, including the second target, back faces
# and second instance. Dropping the flat qualifier can instead fail program linking.
_MUTATIONS = {
    "fragment": ("vec4(uv,", "vec4(uv.yx,"),
    "fragment-coordinate": ("gl_FragCoord.z", "1.0"),
    "fragment-depth": ("0.25", "0.375"),
    "front-facing": ("gl_FrontFacing", "true"),
    "discard": ("discard;", ";"),
    "flat-interpolation": ("flat in", "in"),
    "centroid-interpolation": ("centroid in", "in"),
    "view-index": ("gl_ViewID_OVR", "0u"),
    "multiple-render-targets": ("uv.y, uv.x", "uv.x, uv.y"),
    "point-coordinate": ("gl_PointCoord", "gl_PointCoord.yx"),
    "vertex": ("* 2.0", "* 1.0"),
    "invariant-position": ("* 2.0", "* 1.0"),
    "vertex-index": ("gl_VertexID", "0"),
    "instance-index": ("gl_InstanceID", "0"),
    "point-size": ("gl_PointSize = 2.0", "gl_PointSize = 1.0"),
}


def _readback_features():
    """Use pinned ANGLE and SPIR-V inputs in the required browser job.

    The ordinary test shards run offline, without the upstream source cache.
    Exercise their projections with the local construct table and overloads.
    The browser job checks both tables against the real feature catalog.
    """
    from tools.coverage import constructs, features, webgl_textures, webgl_vectors

    rows = [
        Feature(
            "webgl", c.category, c.name, None, group=" ".join(c.anchors), stage=c.stage
        )
        for c in constructs.CURATED
        if c.category in {"control-flow", "type", "resource"}
        and c.stage == "compute"
        and constructs.spells(c.name, "webgl")
    ]
    signatures = {
        name: signature
        for signature, names in webgl_vectors._OVERLOADS.items()
        for name in names
    }
    signatures.update(webgl_textures._FUNCTIONS)
    rows.extend(
        Feature(
            "webgl", "function", name, signatures[name], crossgl=name, stage="fragment"
        )
        for name in sorted(signatures)
    )
    if not os.environ.get(webgl.PACKAGE):
        return rows
    catalog = features.load("webgl", offline=True)
    pinned = {(f.category, f.name): f for f in catalog}
    for row in rows:
        feature = pinned[row.category, row.name]
        assert replace(feature, group=row.group) == row
    return catalog


def _row(name="fragment", stage="fragment"):
    category = (
        "stage"
        if name == stage
        else "control-flow" if name == "discard" else "graphics"
    )
    feature = Feature("webgl", category, name, None, stage=stage)
    return Result(feature, "input", "supported", sources=("native", "translated"))


def test_browser_execution_is_separate_from_the_opengl_es_link(monkeypatch):
    row = _row()
    assert execution.executable(row)
    assert linking.linkable(row)
    for other in (
        _row("fragment", "vertex"),
        _row("invariant-position", "fragment"),
        _row("centroid-interpolation", "vertex"),
        _row("view-index", "vertex"),
        _row("abs", "fragment"),
        replace(row, outcome="refused"),
        replace(row, sources=("one",)),
        replace(row, into="gles"),
    ):
        assert not execution.executable(other)
    monkeypatch.setattr(
        webgl, "_readbacks", lambda _: pytest.fail("unexpected WebGL draw")
    )
    (unchanged,), used = execution.run([row], "opengles-llvmpipe")
    assert unchanged == row and not used


@pytest.mark.parametrize(
    ("name", "length"), [("centroid-interpolation", 64), ("view-index", 128)]
)
def test_webgl_multisampling_and_views_require_complete_readbacks(name, length):
    row = _row(name)
    assert execution.executable(row)
    assert not execution.executable(replace(row, direction="pair", into="gles"))
    for change in (dict(category="stage"), dict(target="other"), dict(stage="vertex")):
        assert not webgl.accepts(replace(row, feature=replace(row.feature, **change)))
    values = list(webgl._pixels(name))
    assert len(values) == length
    if name == "view-index":
        assert values[2:64:4] == [0] * 16 and values[66::4] == [1] * 16
    else:
        assert values[3::4].count(0.25) == 4 and values[3::4].count(0) == 6
    complete = {"values": values}
    for partial in ({"values": values[:-4]}, {"unrun": "no attachment"}):
        for pair in ([partial, complete], [complete, partial]):
            checked = webgl._judge(row, "device", pair)
            assert not checked.runtime and checked.unrun


def test_missing_browser_does_not_earn_execution_credit(monkeypatch):
    monkeypatch.delenv(webgl.PACKAGE, raising=False)
    (result,), used = execution.run([_row()], webgl.RUNTIME)
    assert webgl.PACKAGE in result.unrun and not used
    assert result.outcome == "supported" and not result.runtime
    assert execution.idle([result]) == ["webgl"]


@pytest.mark.parametrize(
    "version, renderer",
    [
        ("WebGL 1.0", "ANGLE SwiftShader"),
        ("WebGL 2.0", "ANGLE llvmpipe"),
        ("WebGL 2.0", None),
    ],
)
def test_other_contexts_cannot_claim_swiftshader_readback(
    monkeypatch, tmp_path, version, renderer
):
    (tmp_path / "index.mjs").write_text("")
    monkeypatch.setenv(webgl.PACKAGE, str(tmp_path))
    monkeypatch.setattr(webgl.shutil, "which", lambda program: program)
    values = list(webgl._pixels("fragment"))
    data = {
        "version": version,
        "renderer": renderer,
        "browser": "test",
        "results": [[{"values": values}, {"values": values}]],
    }
    monkeypatch.setattr(
        webgl.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout=json.dumps(data)),
    )
    (result,), used = execution.run([_row()], webgl.RUNTIME)
    assert "expected WebGL 2 on SwiftShader" in result.unrun
    assert not used and not result.runtime


@pytest.mark.parametrize(
    "pair", [[], [{}], [{}, {}], [{"values": []}, {"rejected": "syntax error"}]]
)
def test_incomplete_or_invalid_native_evidence_stays_unmeasured(pair):
    result = webgl._judge(_row(), "device", pair)
    assert result.outcome == "supported" and result.unrun and not result.runtime


def test_incomplete_translation_feedback_does_not_match_or_establish_a_wrong_result():
    data = list(webgl._positions("point-size"))
    assert len(data) == 34 and data[-4:] == [-99] * 4
    row = _row("point-size", "vertex")
    missing = webgl._judge(row, "device", [{"values": data}, {"values": data[:-1]}])
    assert not missing.runtime and "incomplete readback" in missing.unrun
    changed = webgl._judge(
        row, "device", [{"values": data}, {"values": data[:-1] + [0]}]
    )
    assert changed.outcome == "wrong" and execution.DIVERGED in changed.detail


def test_identical_webgl_references_keep_independent_translation_evidence(monkeypatch):
    if not os.environ.get(webgl.PACKAGE):
        pytest.skip("WebGL 2 browser worker is not configured")
    from tools.coverage import issues, report

    feature = next(f for f in _vector_features() if f.name == "floor")
    first = _uniform_row(feature, "input")
    second = _uniform_row(feature, "output")
    native, shader = second.sources
    assert first.sources[0] == native
    wrong = replace(
        second, sources=(native, shader.replace("outp[i] = r;", "outp[i] = r.zyx;"))
    )
    # Same source but different actual bytes must cause a fresh reference draw.
    changed = replace(first, feature=replace(feature))
    original = webgl._samples

    def samples(f):
        values = original(f)
        if f is changed.feature:
            return {"fin": [(row[0] + 1, *row[1:]) for row in values["fin"]]}
        return values

    monkeypatch.setattr(webgl, "_samples", samples)
    invalid = replace(
        first, sources=(native.replace("floor(a0)", "missing(a0)"), shader)
    )
    checked, used = execution.run(
        [first, wrong, changed, invalid, second], webgl.RUNTIME
    )
    assert used == [webgl.RUNTIME]
    passed, altered, diverged, rejected, recovered = checked
    assert all(
        r.runtime == webgl.RUNTIME and r.outcome == "supported"
        for r in (passed, recovered)
    )
    assert (
        altered.outcome == "wrong"
        and execution.failure(altered.detail) == execution.DIVERGED
    )
    assert "native probe diverged" in diverged.unrun and "invalid" in rejected.unrun
    assert not diverged.runtime and not rejected.runtime

    def bugs(*rows):
        data = report.build(list(rows), ["webgl"], ["input", "output"], execute=True)
        return [a.key for a in issues.plan(data, []) if a.key.startswith("wrong/")]

    (bug,) = bugs(passed, altered)
    assert bug.startswith("wrong/webgl/output/")
    assert not bugs(diverged, rejected)


def _generated():
    for name, edit in _MUTATIONS.items():
        row = _row(name, "vertex" if name in webgl.VERTEX else "fragment")
        native = probes.build(row.feature, "webgl")
        imported = runner.translate(
            native.source, native.suffix, "cgl", runner.INPUT_BACKENDS["webgl"]
        )
        crossgl = probes.build(row.feature, "crossgl-es")
        for direction, source in (("input", imported), ("output", crossgl.source)):
            emitted = runner.translate(source, ".cgl", "webgl", "cgl")
            altered = emitted.replace(*edit)
            invalid = native.source.replace(*edit)
            assert altered != emitted and invalid != native.source
            for pair in (
                (native.source, emitted),
                (native.source, altered),
                (native.source, emitted + "\ninvalid!"),
                (invalid, invalid),
            ):
                yield replace(row, direction=direction, sources=pair)


def _clear_stores(row):
    native, translated = row.sources

    def store(source, clear):
        output = re.search(r"out vec4 (\w+);", source)[1]
        assert source.count("discard;") == 1
        return source.replace("discard;", f"{output} = vec4({clear}); return;")

    for clear in ("-1.0, -2.0, -3.0, -4.0", "-5.0, -6.0, -7.0, -8.0"):
        bad = store(translated, clear)
        yield replace(row, sources=(native, bad))
        yield replace(row, sources=(store(native, clear), bad))


def test_discard_requires_both_backgrounds_and_the_stored_half():
    row = _row("discard")
    values = list(webgl._pixels("discard"))
    assert len(values) == 128
    for offset in range(0, 64, 16):
        assert values[offset : offset + 8] == [-1, -2, -3, -4] * 2
        assert values[offset + 64 : offset + 72] == [-5, -6, -7, -8] * 2
        assert values[offset + 8 : offset + 16] == values[offset + 72 : offset + 80]
    full, truncated = {"values": values}, {"values": values[:64]}
    for pair in ([truncated, full], [full, truncated]):
        result = webgl._judge(row, "Chromium", pair)
        assert not result.runtime and "incomplete readback" in result.unrun


def test_webgl_draws_and_transform_feedback_in_both_directions(isolated_webgl):
    if not os.environ.get(webgl.PACKAGE):
        pytest.skip("WebGL 2 browser worker is not configured")
    assert set(_MUTATIONS) == webgl.VERTEX | webgl.FRAGMENT
    originals = list(_generated())
    assert len(originals) == 8 * len(_MUTATIONS)
    stores = [
        r
        for row in originals[::4]
        if row.feature.name == "discard"
        for r in _clear_stores(row)
    ]
    assert len(stores) == 8
    results, used = execution.run(originals + stores, webgl.RUNTIME)
    assert used == [webgl.RUNTIME], results[0].unrun
    assert len(results) == len(originals) + len(stores)
    for i in range(len(originals), len(results), 2):
        changed, invalid = results[i : i + 2]
        assert changed.outcome == "wrong" and changed.runtime == webgl.RUNTIME
        assert execution.failure(changed.detail) == execution.DIVERGED
        assert not invalid.runtime and "native probe diverged" in invalid.unrun
        component = 64 if (i - len(originals)) % 4 == 0 else 0
        assert f"Component {component} " in changed.detail
    for index in range(0, len(originals), 4):
        matched, altered, rejected, invalid = results[index : index + 4]
        assert (
            matched.outcome == "supported" and matched.runtime == webgl.RUNTIME
        ), matched
        assert "Chromium" in matched.detail and "SwiftShader" in matched.detail
        assert not matched.linked and linking.linkable(matched)
        assert altered.outcome == "wrong" and altered.runtime == webgl.RUNTIME, altered
        if matched.feature.name == "centroid-interpolation":
            assert "Component 12 " in altered.detail
        if matched.feature.name == "view-index":
            assert "Component 66 " in altered.detail
        if matched.feature.name != "flat-interpolation":
            assert execution.failure(altered.detail) == execution.DIVERGED
        assert (
            rejected.outcome == "wrong"
            and execution.failure(rejected.detail) == execution.REJECTED
        )
        assert not invalid.runtime and "native probe" in invalid.unrun


def _scalar(name, direction, category="operator"):
    return _uniform_row(Feature("webgl", category, name, None), direction)


def _uniform_row(feature, direction):
    if direction == "input":
        native = runner._row_probe(feature, "webgl")
        source = runner.translate(
            native.source, native.suffix, "cgl", runner.INPUT_BACKENDS["webgl"]
        )
    else:
        native = runner._output_reference(feature, "webgl")
        source = runner._row_probe(feature, "crossgl-es").source
    emitted = runner.translate(source, ".cgl", "webgl", "cgl")
    return Result(feature, direction, "supported", sources=(native.source, emitted))


def test_observable_operator_results_are_scoped_to_the_webgl_rows():

    assert len(webgl.scalar_results("operator")) == 50
    for name, expected in webgl.scalar_results("operator").items():
        assert len(expected) == 64 and len(set(expected[::4])) > 1
        feature = Feature("webgl", "operator", name, None)
        for dialect in ("webgl", "crossgl-es"):
            ordinary = probes.build(feature, dialect)
            observable = runner._row_probe(feature, dialect)
            assert observable.suffix == ordinary.suffix
            assert "vec4(outp[0]" not in ordinary.source
            assert "vec4(outp[0]" in observable.source
        pair = Result(
            feature, "pair", "supported", into="glsl", sources=("probe", "target")
        )
        assert not execution.executable(pair)
    for feature, dialect in (
        (Feature("gles", "operator", "integer-arithmetic", None), "gles"),
        (Feature("webgl", "operator", "integer-arithmetic", None), "crossgl"),
        (Feature("webgl", "stage", "vertex", None, stage="vertex"), "webgl"),
    ):
        assert runner._row_probe(feature, dialect) == probes.build(feature, dialect)


def _product_faults(rows):
    # Each edit leaves all sixteen scalar results unchanged. At the selected
    # samples, flipping the low bit of the second lane rounds away in the sum.
    edits = {
        "matrix-product": ("v", "iin[i] == 3", 14),
        "vector-matrix-product": ("v", "iin[i] == 4", 18),
        "vector-scalar-product": ("w", "fin[i] == -3.75", 2),
    }
    for row in rows:
        if row.feature.name not in edits:
            continue
        vector, condition, slot = edits[row.feature.name]
        native, shader = row.sources
        place = "outp[i] = "
        assert place in native and place in shader
        swap = "w = w.yx; " if vector == "w" else "v += vec2(2.0, -1.0); "
        changed = shader.replace(place, swap + place)
        yield replace(row, sources=(native, changed)), 1
        yield replace(row, sources=(native.replace(place, swap + place), changed)), None
        y = vector + ".y"
        flip = f"if ({condition}) {y} = uintBitsToFloat(floatBitsToUint({y}) ^ 1u); "
        yield replace(row, sources=(native, shader.replace(place, flip + place))), slot


def _negation_faults(rows):
    # Check the three omitted components separately, plus a shared error
    # that cancels in the sum. Neither side may vouch for the other.
    for row in rows:
        if row.feature.name != "matrix-negation":
            continue
        native, shader = row.sources
        place = "outp[i] = "
        assert place in native and place in shader
        if row.direction == "input":
            for slot, field in ((1, "n[1][0]"), (2, "p[0][1]")):
                changed = shader.replace(place, field + " += 1.0; " + place)
                yield replace(row, sources=(native, changed)), slot
        else:
            changed = shader.replace(place, "p[1][0] += 1.0; " + place)
            yield replace(row, sources=(native, changed)), 3
            cancel = "p[0][0] += 1.0; p[1][1] -= 16.0; " + place
            bad = tuple(source.replace(place, cancel) for source in row.sources)
            yield replace(row, sources=bad), None


def _matrix_arithmetic_faults(rows):
    for row in rows:
        if row.feature.name != "matrix-arithmetic":
            continue
        native, shader = row.sources
        place = "outp[i] = "
        assert place in native and place in shader
        # Change two entries before computing the sum, keeping red unchanged.
        cancel = "r[1][0] += 10.0; r[1][1] -= 1.0; " + place
        changed = shader.replace(place, cancel)
        yield replace(row, sources=(native, changed)), 1
        yield replace(row, sources=(native.replace(place, cancel), changed)), None

        # With red already computed, each matrix entry must be observed
        # independently on the last pixel, including the constant 18.
        color = "color = vec4(outp[0],"
        assert color in native and color in shader
        for field, slot in (
            ("r[0][0]", 61),
            ("r[0][1]", 62),
            ("r[1][0]", 63),
            ("r[1][1]", 61),
        ):
            flip = f"if (iin[i] == 15) {field} = uintBitsToFloat(floatBitsToUint({field}) ^ 1u); "
            changed = shader.replace(color, flip + color)
            yield replace(row, sources=(native, changed)), slot
            bad = native.replace(color, flip + color)
            yield replace(row, sources=(bad, shader)), None


def _matrix_update_faults(rows):
    # All edits preserve the scalar, even when both programs share the error.
    for row in rows:
        if row.feature.name != "matrix-compound-assignment":
            continue
        native, shader = row.sources
        place = "outp[i] = "
        assert place in native and place in shader
        if row.direction == "input":
            cancel = "m[0][0] += 16.0; m[0][1] -= 1.0; " + place
            changed = shader.replace(place, cancel)
            yield replace(row, sources=(native, changed)), 1
            bad = tuple(source.replace(place, cancel) for source in row.sources)
            yield replace(row, sources=bad), None
        else:
            cancel = "v.x += 16.0; v.y -= 1.0; " + place
            yield replace(row, sources=(native, shader.replace(place, cancel))), 2
            flip = "if (iin[i] == 8) v.x = uintBitsToFloat(floatBitsToUint(v.x) ^ 1u); "
            yield (
                replace(row, sources=(native, shader.replace(place, flip + place))),
                34,
            )


def _vector_and_index_faults(rows):
    # Damage each guard separately. Its sentinel must appear before the
    # component that compensates for the error in the scalar.
    edits = {
        "vector-compound-assignment": (
            ("added = false; v.z -= 128.0;", "v.w -= 1.0; v.z += 16.0;"),
            ("v.y", "v.z"),
        ),
        "indexed-compound-assignment": (
            ("a[0] += 256.0; a[2] -= 1.0;", "a[3] += 16.0; k -= 1;"),
            ("a[2]", "a[3]"),
        ),
    }
    for row in rows:
        if row.feature.name not in edits:
            continue
        guards, fields = edits[row.feature.name]
        native, shader = row.sources
        place = "outp[i] = "
        assert place in native and place in shader
        if row.direction == "input":
            for damage in guards:
                changed = shader.replace(place, damage + " " + place)
                yield replace(row, sources=(native, changed)), 1
            bad = tuple(
                source.replace(place, guards[1] + " " + place) for source in row.sources
            )
            yield replace(row, sources=bad), None
        else:
            for field, sample, slot in ((fields[0], 9, 38), (fields[1], 8, 35)):
                flip = f"if (iin[i] == {sample}) {field} = uintBitsToFloat(floatBitsToUint({field}) ^ 1u); "
                yield (
                    replace(row, sources=(native, shader.replace(place, flip + place))),
                    slot,
                )


def _chain_faults(rows):
    for row in rows:
        if row.feature.name != "chained-assignment":
            continue
        native, shader = row.sources
        place = "outp[i] = "
        assert place in native and place in shader
        if row.direction == "input":
            # Leave stored unchanged for the last four edits. The color must
            # reveal each bad copy even when the original flag is true.
            for damage, slot in (
                ("stored = false; c += 2048.0;", 1),
                ("j += 1;", 1),
                ("k += 1; c -= 64.0;", 1),
                ("v.x += 1.0;", 2),
                ("w.y += 1.0;", 3),
            ):
                altered = shader.replace(place, damage + " " + place)
                yield replace(row, sources=(native, altered)), slot
            both = tuple(
                src.replace(place, "if (iin[i] == 15) v.y += 1.0; " + place)
                for src in row.sources
            )
            yield replace(row, sources=both), None
        else:
            for field, slot in (("a", 33), ("b", 34), ("c", 35)):
                flip = f"if (iin[i] == 8) {field} = uintBitsToFloat(floatBitsToUint({field}) ^ 1u); "
                altered = shader.replace(place, flip + place)
                yield replace(row, sources=(native, altered)), slot


def test_webgl_operators_use_every_sample_and_the_declared_uniform_layout(
    isolated_webgl,
):
    if not os.environ.get(webgl.PACKAGE):
        pytest.skip("WebGL 2 browser worker is not configured")

    cases = [
        _scalar(name, direction)
        for name in webgl.scalar_results("operator")
        for direction in ("input", "output")
    ]
    faults = list(_product_faults(cases))
    assert len(faults) == 3 * 2 * 3
    negation = list(_negation_faults(cases))
    assert len(negation) == 4
    faults.extend(negation)
    arithmetic = list(_matrix_arithmetic_faults(cases))
    assert len(arithmetic) == 20
    faults.extend(arithmetic)
    updates = list(_matrix_update_faults(cases))
    assert len(updates) == 4
    faults.extend(updates)
    other_updates = list(_vector_and_index_faults(cases))
    assert len(other_updates) == 10
    faults.extend(other_updates)
    chains = list(_chain_faults(cases))
    assert len(chains) == 9
    faults.extend(chains)
    row = _scalar("negation", "input")
    native, translated = row.sources
    # Only the last pixel changes. Both shader programs still read their uniforms.
    last = translated.replace(
        "vec4(outp[0],", "vec4(outp[0] + (iin[0] == 15 ? 1.0 : 0.0),"
    )
    moved = translated.replace(
        "float fin[32];\n    int iin[32];", "int iin[32];\n    float fin[32];"
    )
    shortened = translated.replace("int iin[32];", "int iin[31];")
    invalid = native.replace("outp[i] = ", "outp[i] = 1.0 + ")
    assert all(changed != translated for changed in (last, moved, shortened))
    cases += [
        replace(row, sources=(native, changed)) for changed in (last, moved, shortened)
    ]
    cases.append(replace(row, sources=(invalid, invalid)))
    for name, old, new in (
        ("unsigned-comparison", "a >= 2147483648u", "a > 2147483648u"),
        ("float-comparison", "f < 0.5", "f <= 0.5"),
    ):
        row = _scalar(name, "input")
        native, translated = row.sources
        assert old in translated
        cases.append(replace(row, sources=(native, translated.replace(old, new))))
    results, used = execution.run(cases + [row for row, _ in faults], webgl.RUNTIME)
    assert used == [webgl.RUNTIME], results[0].unrun
    for result, (_, slot) in zip(results[len(cases) :], faults, strict=True):
        if slot is None:
            assert not result.runtime and "native probe diverged" in result.unrun
        else:
            assert result.runtime == webgl.RUNTIME and result.outcome == "wrong"
            assert f"Component {slot} " in result.detail
    results = results[: len(cases)]
    for result in results[:-6]:
        assert result.runtime == webgl.RUNTIME and result.outcome == "supported", result
    value, offset, length, reference, unsigned, floating = results[-6:]
    assert unsigned.outcome == "wrong" and "Component 12 " in unsigned.detail
    assert floating.outcome == "wrong" and "Component 36 " in floating.detail
    assert value.outcome == "wrong" and "Component 60" in value.detail
    for rebound in (offset, length):
        assert rebound.outcome == "wrong" and execution.REBOUND in rebound.detail
    assert not reference.runtime and "native probe" in reference.unrun


@pytest.mark.parametrize("category, count", [("control-flow", 57), ("type", 55)])
def test_webgl_observes_only_complete_projections(category, count):
    expected = webgl.scalar_results(category)
    measured = set()
    for feature in _readback_features():
        if feature.category != category or feature.stage != "compute":
            continue
        regular = probes.build(feature, "webgl")
        pair = Result(
            feature,
            "pair",
            "supported",
            into="gles",
            sources=(regular.source, "target"),
        )
        assert not execution.executable(pair)
        native = runner._row_probe(feature, "webgl")
        if feature.name == "early-return":
            color = webgl.projection(feature)
            assert not webgl.projection(replace(feature, stage="vertex"))
            assert not webgl.projection(replace(feature, target="other"))
            assert color not in regular.source
            for dialect in ("webgl", "crossgl-es"):
                text = runner._row_probe(feature, dialect).source
                assert text.count(color) == 2
                assert (
                    text.index("outp[i] = 0.0;")
                    < text.index(color)
                    < text.index("return")
                    < text.index("outp[i] = fin[i];")
                    < text.rindex(color)
                )
        assert native.suffix == regular.suffix and native.source != regular.source
        values = expected[feature.name]
        assert len(values) == 64
        assert len(set(zip(*[values[i::4] for i in range(4)]))) > 1
        measured.add(feature.name)
    assert measured == set(expected)
    assert len(measured) == count
    if category == "control-flow":
        assert expected["short-circuit-logic"][:24:4] == [1, 2, 2, -99, -99, 2]


def test_structure_branches_are_only_the_webgl_output_reference():
    from .construct_grammar import construct_feature

    feature = construct_feature("webgl", "struct-conditional")
    native = runner._row_probe(feature, "webgl")
    crossgl = runner._row_probe(feature, "crossgl-es")
    reference = runner._output_reference(feature, "webgl")
    assert native.source.count("?") == crossgl.source.count("?") == 2
    assert "? (r = p).a : (r = q).a" in native.source
    assert "? (s = q).b : (s = p).b" in native.source
    original = probes.build(feature, "webgl")
    for probe in (original, crossgl):
        assert "? p : q" in probe.source and "? q : p" in probe.source
    assert "Pair r = q;" in reference.source and "Pair s = p;" in reference.source
    assert reference.source.count("if (") == 2 and "?" not in reference.source
    for probe in (native, crossgl, reference):
        assert "s.b = s.b + 4.0;" in probe.source
        assert webgl.projection(feature) in probe.source
    for other in (replace(feature, target="other"), replace(feature, language="gles")):
        assert runner._output_reference(other, "webgl") == runner._row_probe(
            other, "webgl"
        )


def _check_uniform_mutations(category, mutations, *, output_mutations=()):
    if not os.environ.get(webgl.PACKAGE):
        pytest.skip("WebGL 2 browser worker is not configured")

    if category == "function":
        features = _vector_features()
    else:
        features = [
            Feature("webgl", category, name, None)
            for name in webgl.scalar_results(category)
        ]
    cases = [
        _uniform_row(feature, direction)
        for feature in features
        for direction in ("input", "output")
    ]
    rows = {(row.direction, row.feature.name): row for row in cases}
    for direction, changes in (("input", mutations), ("output", output_mutations)):
        for name, old, new, _ in changes:
            row = rows[direction, name]
            native, shader = row.sources
            assert old in shader
            cases.append(replace(row, sources=(native, shader.replace(old, new))))
    mutations = [*mutations, *output_mutations]
    results, used = execution.run(cases, webgl.RUNTIME)
    assert used == [webgl.RUNTIME], results[0].unrun
    for row in results[: -len(mutations)]:
        assert row.runtime == webgl.RUNTIME and row.outcome == "supported", row
    for result, (_, _, _, slot) in zip(results[-len(mutations) :], mutations):
        assert (
            result.outcome == "wrong"
            and execution.failure(result.detail) == execution.DIVERGED
        )
        assert f"Component {slot} " in result.detail


def test_webgl_checks_control_flow_and_writebacks(isolated_webgl):
    # Mutate one branch, the unwritten sentinel, and two writebacks without
    # changing either shader's scalar projection for the writeback cases.
    mutations = [
        ("switch", "outp[i] = 3.0;", "outp[i] = 4.0;", 4),
        ("early-return", "outp[i] = 0.0;", "outp[i] = 5.0;", 0),
        ("early-return", "outp[i] = fin[i];", "outp[i] = -fin[i];", 8),
        ("early-return", "return;", ";", 0),
        ("short-circuit-logic", "-99.0", "-98.0", 12),
        (
            "conditional-side-effect",
            "vec4(outp[0], float(k),",
            "vec4(outp[0], float(k)+1.0,",
            1,
        ),
        (
            "out-parameter-forwarding",
            "vec4(outp[0], a, b,",
            "vec4(outp[0], a, b+1.0,",
            2,
        ),
    ]
    selections = [
        ("struct-conditional", "iin[i] > 7", "iin[i] > 8", 32),
        ("struct-conditional", "iin[i] & 1", "iin[i] & 0", 4),
        ("struct-conditional", "s.b + 4.0", "s.b + 3.0", 0),
        ("struct-conditional", "r.a, s.b, q.b", "r.a, s.b, q.b + 1.0", 3),
    ]
    _check_uniform_mutations(
        "control-flow", [*mutations, *selections], output_mutations=selections
    )


def test_webgl_checks_value_copies_and_indexed_lanes(isolated_webgl):
    # Each bit flip is lost from the scalar sum on the chosen input. The
    # color channel must reveal it even if all other components are correct.
    def flip(field, sample, channel):
        store = "outp[i] ="
        change = f"{field} = uintBitsToFloat(floatBitsToUint({field}) ^ 1u);"
        return (
            "vector-array",
            store,
            f"if (iin[i] == {sample}) {change} {store}",
            sample * 4 + channel,
        )

    mutations = [
        ("array-copy", "b[0] = 9.0;", "b[0] = 8.0;", 0),
        ("swizzle", "v.x, v.x, v.x);", "v.x, v.x, v.w);", 3),
        ("matrix-indexing", "c.x, c.y, m[0][0]", "c.x, c.y, m[1][0]", 3),
        # At input 1 the selected column is (2, 3). Each change leaves the
        # old sum unchanged. Catch it in the scalar before the extra channels.
        *[
            (
                "matrix-indexing",
                "bool first =",
                f"if (iin[i] == 1) {{ {change} }} bool first =",
                4,
            )
            for change in (
                "c.x = uintBitsToFloat(floatBitsToUint(c.x) ^ 1u);",
                "c.y = uintBitsToFloat(floatBitsToUint(c.y) ^ 1u);",
                "c += vec2(1.0, -2.0);",
            )
        ],
        # Leave one element unscaled. The two stores matter on
        # different inputs and neither is part of an extra color channel.
        ("matrix-array", "bool first =", "ms[0][1][0] = 1.0; bool first =", 0),
        ("matrix-array", "bool first =", "ms[1][0][1] = 5.0; bool first =", 4),
        # A constant selector passes on even inputs. Reversing it fails at once.
        ("matrix-array", "iin[i] & 1", "iin[i] & 0", 4),
        ("matrix-array", "iin[i] & 1", "(iin[i] ^ 1) & 1", 0),
        ("struct-array-copy", "a[j].b, b[j].b,", "a[j].b, a[j].b,", 2),
    ]
    _check_uniform_mutations(
        "type",
        [
            *mutations,
            # Check the original sum even when all extra channels agree.
            ("vector-array", "outp[i] =", "outp[i] = 2.0 +", 0),
            flip("pts[0].x", 0, 1),
            flip("pts[1].y", 5, 2),
            flip("pts[2].x", 4, 3),
        ],
        output_mutations=[
            flip("pts[1].x", 2, 1),
            flip("pts[0].y", 3, 2),
            flip("pts[2].y", 8, 3),
        ],
    )


def _vector_features():
    from tools.coverage import webgl_vectors

    return [
        f
        for f in _readback_features()
        if f.category == "function" and f.name in webgl_vectors.cases()
    ]


def test_webgl_functions_only_project_observable_rows():
    from tools.coverage import webgl_vectors

    examples = webgl_vectors.cases()
    features = _vector_features()
    assert len(features) == len(examples) == 74
    for feature in features:
        unknown = replace(feature, signature=None)
        assert not webgl.projection(unknown)
        alternate = replace(feature, signature=replace(feature.signature, params=()))
        assert not webgl.projection(alternate)
        samples, pixels = examples[feature.name]
        assert len(samples) == 16 and len(pixels) == 64
        assert len(set(zip(*[pixels[i::4] for i in range(4)]))) > 1
        for dialect in ("webgl", "crossgl-es"):
            regular = probes.build(feature, dialect)
            row = runner._row_probe(feature, dialect)
            assert regular.suffix == row.suffix
            assert webgl.projection(feature) not in regular.source
            assert webgl.projection(feature) in row.source
            if feature.name in {"dFdx", "dFdy", "fwidth"}:
                assert "gl_FragCoord" not in regular.source
                assert "gl_FragCoord.x" in row.source and "gl_FragCoord.y" in row.source
                assert all(v != 0 for v in pixels)
        pair = Result(
            feature,
            "pair",
            "supported",
            into="gles",
            sources=(probes.build(feature, "webgl").source, "target"),
        )
        assert not execution.executable(pair)

    # Rotate the incident direction through all axes and include total reflection.
    assert all(set(examples["refract"][1][i::4]) == {-1, 0} for i in range(3))
    assert all(set(examples["equal"][1][i::4]) == {0, 1} for i in range(3))


def test_webgl_vector_lanes_matrix_columns_and_out_arguments(isolated_webgl):
    mutations = [
        ("floor", "outp[i] = r;", "outp[i] = r.zxy;", 0),
        ("dFdx", "dFdx(", "dFdy(", 0),
        ("dFdy", "gl_FragCoord.y", "gl_FragCoord.x", 0),
        ("fwidth", "fwidth(", "dFdx(", 0),
        ("atan", "atan(a0, a1)", "atan(a1, a0)", 0),
        ("pow", "pow(a0, a1)", "pow(a0, abs(a1))", 0),
        ("normalize", "normalize(a0)", "normalize(a0).yzx", 0),
        ("log2", "log2(a0)", "log(a0)", 0),
        (
            "cos",
            "outp[i] = r;",
            "outp[i] = uintBitsToFloat(floatBitsToUint(r) ^ uvec3(0u, 0u, 1u));",
            2,
        ),
        ("greaterThan", "r.z", "!r.z", 2),
        ("transpose", "outp[0], r[1]", "outp[0], r[0]", 2),
        ("modf", "1.0, 16.0, 256.0", "1.0, 16.0, 0.0", 3),
        ("mix", "fin[(i + 6u)]", "fin[(i + 5u)]", 4),
    ]
    mutations.extend(
        [
            ("floatBitsToInt", "outp[i] = r;", "outp[i] = r ^ ivec3(0, 0, 1);", 2),
            (
                "floatBitsToUint",
                "outp[i] = r;",
                "outp[i] = r ^ uvec3(0u, 2147483648u, 0u);",
                3,
            ),
            ("isinf", "isinf(a0)", "isnan(a0)", 1),
            (
                "uintBitsToFloat",
                "uintBitsToFloat(a0)",
                "uintBitsToFloat(a0 ^ uvec3(2147483648u, 0u, 0u))",
                0,
            ),
            ("packHalf2x16", "outp[i] = r;", "outp[i] = r ^ 65536u;", 1),
            ("unpackSnorm2x16", "uin[(i + 0u)]", "uin[(i + 31u)]", 0),
        ]
    )
    _check_uniform_mutations("function", mutations)


def test_webgl_bits_require_the_exact_uniform_and_fragment_target():
    from tools.coverage import webgl_vectors

    feature = next(f for f in _vector_features() if f.name == "uintBitsToFloat")
    native = runner._row_probe(feature, "webgl").source
    row = Result(feature, "input", "supported", sources=(native, "target"))
    assert execution.executable(row)
    for changed in (
        replace(feature, target="spirv"),
        replace(feature, stage="vertex"),
        replace(feature, language="gles"),
    ):
        assert not webgl.projection(changed)
        assert not webgl.accepts(replace(row, feature=changed))
    assert not webgl.accepts(replace(row, direction="pair"))
    assert not execution.executable(
        replace(row, sources=(native.replace("uin[", "iin["), "target"))
    )
    samples, pixels = webgl_vectors.cases()[feature.name]
    assert pixels[:4] == [0, samples[0][1], samples[0][2], 0x40400000]
    assert pixels[4] == 0x80000000
    for name in ("isinf", "isnan"):
        values = webgl_vectors.cases()[name][1]
        assert all(set(values[lane::4]) == {0, 1} for lane in range(3))


def _params_rows():
    from tools.coverage import webgl_uniforms

    return {f.name: f for f in _readback_features() if f.name in webgl_uniforms.NAMES}


def test_webgl_parameter_blocks_require_a_complete_row_and_the_expected_stage():
    from tools.coverage import webgl_pairs, webgl_uniforms

    features = _params_rows()
    assert len(features) == len(webgl_uniforms.NAMES) == 26
    for name, feature in features.items():
        native = runner._row_probe(feature, "webgl").source
        row = Result(feature, "input", "supported", sources=(native, "target"))
        assert execution.executable(row)
        assert not execution.executable(replace(row, into="wgsl", direction="pair"))
        for target in ("gles", "glsl"):
            partner = replace(feature, language=target)
            assert webgl_pairs.matches(feature, partner)
            assert not webgl_pairs.matches(feature, replace(partner, stage="vertex"))
            assert not webgl_pairs.matches(feature, replace(partner, target="vulkan"))
            pair = replace(row, into=target, direction="pair")
            assert execution.executable(pair)
            for other in (
                probes.build(feature, "webgl").source,
                native.replace("uniform Params {", "uniform Other {"),
                native.replace("[32]", "[31]"),
            ):
                assert not execution.executable(
                    replace(pair, sources=(other, "target"))
                )
        assert not webgl.projection(replace(feature, stage="vertex"))
        assert not webgl.projection(replace(feature, target="other"))
        assert not execution.executable(
            replace(row, sources=(probes.build(feature, "webgl").source, "target"))
        )
        assert not execution.executable(
            replace(
                row,
                sources=(
                    native.replace("uniform Params {", "uniform Other {"),
                    "target",
                ),
            )
        )
        params = webgl_uniforms.parameters(name, "input")
        assert len(params["rows"]) == 16 and all(
            len(words) == params["size"] for words in params["rows"]
        )
        values = webgl_uniforms.expected(name)
        assert len(values) == 64 and len(set(values[::4])) > 1


def test_webgl_parameter_values_and_reflected_layouts(isolated_webgl):
    if not os.environ.get(webgl.PACKAGE):
        pytest.skip("WebGL 2 browser worker is not configured")
    rows = {
        (name, d): _uniform_row(f, d)
        for name, f in _params_rows().items()
        for d in ("input", "output")
    }
    mutations = [
        ("uniform-matrix2", "input", "m[1][0]", "m[0][1]", execution.DIVERGED),
        ("uniform-unsigned", "input", "u2 % 1000u", "u2 % 1001u", execution.DIVERGED),
        ("uniform-struct-copy", "input", "tint.y", "tint.z", execution.DIVERGED),
        ("uniform-bool-vector", "input", "!g.x", "g.x", execution.DIVERGED),
        ("uniform-array", "output", "w[4]", "w[5]", execution.REBOUND),
        ("uniform-struct-array", "input", "lights[2]", "lights[3]", execution.REBOUND),
        (
            "uniform-row-major-matrix",
            "input",
            "layout(row_major) mat3 m",
            "mat3 m",
            execution.REBOUND,
        ),
        (
            "uniform-row-major-array",
            "input",
            "crossgl_cbuffer_registers[4]",
            "crossgl_cbuffer_registers[5]",
            execution.REBOUND,
        ),
        (
            "uniform-cbuffer-vector",
            "output",
            "crossgl_cbuffer_registers[2]",
            "crossgl_cbuffer_registers[3]",
            execution.REBOUND,
        ),
    ]
    probes = list(rows.values())
    for name, d, old, new, _ in mutations:
        row = rows[name, d]
        native, shader = row.sources
        assert old in shader
        probes.append(replace(row, sources=(native, shader.replace(old, new))))
    row = rows["uniform-buffer", "output"]
    native, shader = row.sources
    probes.append(
        replace(
            row, sources=(native.replace("fin[i] * scale", "fin[i] + scale"), shader)
        )
    )
    results, used = execution.run(probes, webgl.RUNTIME)
    assert used == [webgl.RUNTIME], results[0].unrun
    assert len(results) == len(probes)
    for result in results[: len(rows)]:
        assert result.runtime == webgl.RUNTIME and result.outcome == "supported", result
    for result, (_, _, _, _, failure) in zip(results[len(rows) : -1], mutations):
        assert (
            result.outcome == "wrong" and execution.failure(result.detail) == failure
        ), result
    assert not results[-1].runtime and "native probe diverged" in results[-1].unrun


def _texture_rows():
    from tools.coverage import webgl_textures

    return {f.name: f for f in _readback_features() if f.name in webgl_textures.NAMES}


def test_webgl_texture_rows_require_the_expected_stage_and_exact_overload():
    from tools.coverage import webgl_pairs, webgl_textures

    features = _texture_rows()
    assert len(features) == len(webgl_textures.NAMES) == 22
    for name, feature in features.items():
        native = runner._row_probe(feature, "webgl").source
        row = Result(feature, "input", "supported", sources=(native, "target"))
        assert execution.executable(row)
        for lang in ("gles", "glsl"):
            pair = replace(row, into=lang, direction="pair")
            stage = (
                "fragment"
                if name in {
                    "texture",
                    "textureProj",
                    "textureOffset",
                    "textureProjOffset",
                }
                else "compute"
            )
            dest = replace(feature, language=lang, stage=stage)
            eligible = not name.endswith("Offset")
            assert webgl_pairs.matches(feature, dest)
            assert execution.executable(pair) == eligible
            assert not webgl_pairs.matches(feature, replace(dest, stage="vertex"))
            assert not execution.executable(
                replace(pair, sources=(probes.build(feature, "webgl").source, "target"))
            )
            if feature.signature:
                assert not webgl_pairs.matches(feature, replace(dest, signature=None))
        assert not webgl.projection(replace(feature, stage="vertex"))
        assert not webgl.projection(replace(feature, target="other"))
        assert not webgl.projection(replace(feature, category="type"))
        if feature.signature:
            alternate = replace(feature.signature, params=())
            assert not webgl.projection(replace(feature, signature=alternate))
            assert not webgl.projection(replace(feature, counterpart=alternate))
        samples, pixels = webgl_textures.cases(name)
        assert len(pixels) == 64 and len(set(pixels[::4])) > 1
        for dialect in ("webgl", "crossgl-es"):
            ordinary = probes.build(feature, dialect).source
            assert f"color = {webgl.projection(feature)};" not in ordinary
            if name.endswith("Offset"):
                assert "ivec2(1, -1)" in runner._row_probe(feature, dialect).source
                assert "ivec2(1, -1)" not in ordinary
        if name == "texelFetchOffset":
            for x, y, level in samples["iin"]:
                assert 0 <= x < x + 1 < 8 >> level and 0 <= y - 1 < y < 4 >> level


def test_webgl_texture_bindings_projections_mips_and_texels(isolated_webgl):
    if not os.environ.get(webgl.PACKAGE):
        pytest.skip("WebGL 2 browser worker is not configured")
    rows = {
        (name, d): _uniform_row(f, d)
        for name, f in _texture_rows().items()
        for d in ("input", "output")
    }
    mutations = [
        ("texelFetchOffset", "input", "ivec2(1, (-1))", "ivec2(0)", execution.DIVERGED),
        (
            "textureProj",
            "output",
            "textureProj(u0, a1)",
            "texture(u0, a1.xy)",
            execution.DIVERGED,
        ),
        ("textureLod", "input", "u0, a1, a2", "u0, a1, 3.0 - a2", execution.DIVERGED),
        ("textureGrad", "output", "a2, a3", "vec2(0.0), a3", execution.DIVERGED),
        ("textureGrad", "input", "a2, a3", "a2, vec2(0.0)", execution.DIVERGED),
        ("textureSize", "output", "u0, a1", "u0, 3 - a1", execution.DIVERGED),
        ("texture-2d-array", "output", "0.5, 1.0", "0.5, 2.0", execution.DIVERGED),
        ("texture-3d", "input", "0.5, 0.5", "0.5, 0.125", execution.DIVERGED),
        ("texture-cube", "input", "0.5, 1.0", "0.5, -1.0", execution.DIVERGED),
        ("array-of-textures", "output", ").y", ").x", execution.DIVERGED),
        ("texture", "input", "outp[i] = r;", "outp[i] = r.rgbb;", execution.DIVERGED),
        ("texture", "input", "u0", "other", execution.REBOUND),
        ("texture", "output", "[32]", "[31]", execution.REBOUND),
    ]
    cases = list(rows.values())
    for name, d, old, new, _ in mutations:
        row = rows[name, d]
        native, shader = row.sources
        assert old in shader
        cases.append(replace(row, sources=(native, shader.replace(old, new))))
    row = rows["array-of-textures", "output"]
    native, shader = row.sources
    changed = shader.replace("tex[2]", "tex[3]").replace("tex[1]", "tex[2]")
    cases.append(replace(row, sources=(native, changed)))
    cases.append(replace(row, sources=(native.replace(").y", ").x"), shader)))
    results, used = execution.run(cases, webgl.RUNTIME)
    assert used == [webgl.RUNTIME], results[0].unrun
    assert len(results) == len(cases)
    for result in results[: len(rows)]:
        assert result.runtime == webgl.RUNTIME and result.outcome == "supported", result
    failures = [m[-1] for m in mutations] + [execution.REBOUND]
    for result, failure in zip(results[len(rows) : -1], failures):
        assert (
            result.outcome == "wrong" and execution.failure(result.detail) == failure
        ), result
    assert not results[-1].runtime and "native probe diverged" in results[-1].unrun


@pytest.mark.parametrize(
    ("name", "tolerance"),
    [("cos", 2**-12), ("asin", 2**-19), ("atan", 2**-19), ("exp", 2**-19)],
)
def test_webgl_math_requires_an_accurate_native_draw_and_exact_translation(
    name, tolerance
):
    from tools.coverage import webgl_vectors

    feature = next(f for f in _vector_features() if f.name == name)
    row = Result(
        feature,
        "output",
        "supported",
        sources=(runner._row_probe(feature, "webgl").source, "target"),
    )
    assert execution.executable(row)
    for change in (dict(stage="vertex"), dict(target="other"), dict(category="type")):
        assert not webgl.accepts(replace(row, feature=replace(feature, **change)))
    _, expected = webgl_vectors.cases()[name]
    native = expected.copy()
    native[62] *= 1 + 0.5 * tolerance

    def judge(a, b):
        return webgl._judge(row, "browser", [{"values": a}, {"values": b}])

    assert judge(native, native).runtime == webgl.RUNTIME
    # Even two independently accurate draws must agree with each other.
    different = judge(native, expected)
    assert different.outcome == "wrong" and "Component 62 " in different.detail
    for slot, wrong in (
        (62, expected[62] * (1 + 2 * tolerance)),
        (62, float("nan")),
        (62, None),
        (63, 3.0000001),
    ):
        bad = native.copy()
        bad[slot] = wrong
        result = judge(bad, bad)
        assert not result.runtime and "native probe diverged" in result.unrun
        assert f"Component {slot} " in result.unrun


def test_webgl_invariant_requires_the_same_live_position_member():
    from tools.coverage import webgl_invariant

    assembly = (
        'OpEntryPoint Vertex %3 "main" %36\n'
        "OpMemberDecorate %46 0 Invariant\n"
        "OpMemberDecorate %46 0 BuiltIn Position\n"
        "%32 = OpTypePointer Output %46\n"
        "%36 = OpVariable %32 Output\n"
    )
    assert webgl_invariant._member(assembly) is True
    assert (
        webgl_invariant._member(assembly.replace("0 Invariant", "1 Invariant")) is False
    )
    assert (
        webgl_invariant._member(assembly.replace("%46 0 Invariant", "%40 0 Invariant"))
        is False
    )
    fake = assembly.replace(
        "OpMemberDecorate %46 0 Invariant",
        'OpName %3 "OpMemberDecorate %46 0 Invariant"',
    )
    assert webgl_invariant._member(fake) is False
    for missing in (
        assembly.replace("Variable %32", "Variable %33"),
        assembly.replace("Vertex", "Fragment"),
        assembly.replace('"main" %36', '"main" %360'),
    ):
        assert webgl_invariant._member(missing) is None
    for unreadable in (None, "", assembly, "0x07230203,broken"):
        assert webgl_invariant.position(unreadable) is None


def test_webgl_invariance_is_checked_even_when_positions_match(isolated_webgl):
    if not os.environ.get(webgl.PACKAGE):
        pytest.skip("WebGL 2 browser worker is not configured")
    from tools.coverage import issues, report

    row = _row("invariant-position", "vertex")
    native = probes.build(row.feature, "webgl").source
    dropped = native.replace("invariant gl_Position;", "")
    assert dropped != native
    row = replace(row, sources=(native, dropped))
    identity, comparisons = webgl._readbacks([(0, row)])
    (pair,) = comparisons
    assert (
        pair[0]["values"]
        == pair[1]["values"]
        == list(webgl._positions("invariant-position"))
    )
    result = webgl._judge(row, identity, pair)
    assert result.runtime == webgl.RUNTIME and result.outcome == "wrong"
    assert execution.failure(result.detail) == execution.LOST_INVARIANCE
    actions = issues.plan(
        report.build([result], ["webgl"], ["input"], execute=True), []
    )
    assert any(a.key.startswith("wrong/webgl/input/") for a in actions)
    missing = {"values": pair[0]["values"]}
    for unknown in ([missing, pair[1]], [pair[0], missing], [pair[1], pair[0]]):
        unchecked = webgl._judge(row, identity, unknown)
        assert (
            not unchecked.runtime
            and "no verified invariant position" in unchecked.unrun
        )


def test_projected_functions_require_the_exact_overload_and_preserve_the_body():
    from tools.coverage import pairs, webgl_pairs

    catalog = {f.name: f for f in _vector_features()}
    measured = set()
    for f in catalog.values():
        target = replace(f, language="gles", stage="compute")
        if not webgl_pairs.matches(f, target):
            continue
        measured.add(f.name)
        raw = probes.build(f, "webgl").source
        color = webgl.projection(f, pair=True)
        visible = probes.build(f, "webgl", fragment_color=color).source
        assert pairs._same_body(raw, visible, f.name, function=True)
        assert not pairs._same_body(
            raw, visible.replace("outp[i]", "outp[1]"), f.name, function=True
        )
        row = Result(f, "pair", "supported", into="gles", sources=(visible, "target"))
        assert execution.executable(row)
        assert not execution.executable(replace(row, sources=(raw, "target")))
        assert not webgl_pairs.matches(f, replace(target, stage="fragment"))
        assert not webgl_pairs.matches(f, replace(target, signature=None))
        assert not webgl_pairs.matches(replace(f, stage="compute"), target)
        assert not webgl_pairs.matches(replace(f, crossgl="other"), target)
    assert len(measured) == 66
    assert {
        "modf",
        "outerProduct",
        "isnan",
        "uintBitsToFloat",
        "acos",
        "pow",
    } <= measured
    assert not measured.intersection({"dFdx", "fwidth", "matrixCompMult", "clamp"})
    assert "?" in webgl.projection(catalog["isnan"])
    assert "?" not in webgl.projection(catalog["isnan"], pair=True)


def test_webgl_derivatives_require_the_uniform_body_and_the_varying_argument():
    from tools.coverage import pairs, webgl_pairs, webgl_vectors

    catalog = {f.name: f for f in _vector_features()}
    for name in ("dFdx", "dFdy", "fwidth"):
        feature = catalog[name]
        target = replace(feature, language="gles")
        assert webgl_pairs.matches(feature, target)
        assert not webgl_pairs.matches(feature, replace(target, stage="compute"))
        assert not webgl_pairs.matches(feature, replace(target, signature=None))
        raw = probes.build(feature, "webgl").source
        color = webgl.projection(feature, pair=True)
        original = probes.build(
            feature, "webgl", fragment_color=color, keep_webgl_arguments=True
        ).source
        companion = probes.build(feature, "webgl", fragment_color=color).source
        assert pairs._same_body(raw, original, name, function=True)
        assert not pairs._same_body(raw, companion, name, function=True)
        row = Result(
            feature, "pair", "supported", into="gles", sources=(original, "shader")
        )
        assert not execution.executable(row)
        assert execution.executable(
            replace(row, companion_sources=(companion, "other"))
        )
        for other in (
            original,
            companion.replace("gl_FragCoord.y", "gl_FragCoord.x"),
            companion.replace("outp[i]", "outp[1]"),
        ):
            assert not execution.executable(
                replace(row, companion_sources=(other, "other"))
            )
        uniform = webgl_vectors.derivative_pixels(name, uniform=True)
        varying = webgl_vectors.derivative_pixels(name, uniform=False)
        assert len(uniform) == len(varying) == 64
        assert uniform[3::4] == varying[3::4] and len(set(uniform[3::4])) == 16
        for lane in range(3):
            assert not any(uniform[lane::4])
            assert all(varying[lane::4])
