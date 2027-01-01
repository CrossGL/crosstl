"""Keep a bad OpenGL ES original distinct from a wrong WebGL translation."""

from dataclasses import replace

from tools.coverage import report, webgl
from tools.coverage import webgl_from_gles as host
from tools.coverage import webgl_pairs
from tools.coverage.model import Feature, Result
from tools.tracker import engine
from tools.tracker.model import Issue, items_of
from tools.tracker.sources import coverage, probes


def _draw(name, *, source=False, target=False):
    feature = Feature("gles", webgl_pairs.FRAGMENTS[name], name, None, stage="fragment")
    row = Result(feature, "pair", "supported", into="webgl")
    a, b = (list(webgl._pixels(name)) for _ in range(2))
    # The last component of the final draw can be past index 99.
    if source:
        a[-1] = 8.5
    if target:
        b[-1] = 8.5
    controls = {}
    if name == "view-index":
        controls["multiview"] = True
    elif name == "centroid-interpolation":
        row = replace(
            row, sources=("#version 320 es\noriginal", "#version 300 es\ntranslation")
        )
        controls["centroid"] = True
    records = [{"values": a, **controls}, {"values": b, **controls}]
    if controls:
        records[1]["control"] = list(webgl._pixels(name))
    return webgl._judge(
        row,
        "OpenGL ES and Chromium",
        records,
        device=host.RUNTIME,
    )


def _report(*rows):
    return {"backends": [], "pairs": report._pairs(list(rows), [], True)}


def _source(*rows):
    return probes.matrix(_report(*rows), "o/r")


def _targets(*rows):
    return [
        f for f in coverage.matrix(_report(*rows), "o/r").findings if not f.structural
    ]


def test_each_glsl_es_fragment_needs_its_own_confirmed_recovery(monkeypatch):
    from tools.coverage import webgl_centroid

    # The compiler tree is checked separately by the live comparison.
    def qualified(source, *, translated_webgl=False):
        return source == (
            "#version 300 es\ntranslation"
            if translated_webgl
            else "#version 320 es\noriginal"
        )

    monkeypatch.setattr(webgl_centroid, "qualified", qualified)
    names = sorted(host.FRAGMENTS)
    broken = [_draw(name, source=True) for name in names]
    joint = [_draw(name, source=True, target=True) for name in names]
    good = [_draw(name) for name in names]
    target = [_draw(name, target=True) for name in names]
    assert all(not r.runtime and r.outcome == "supported" for r in broken + joint)
    scan = _source(*broken)
    (found,) = scan.findings
    assert found.key == f"pair-check/gles/runtime/{host.RUNTIME}"
    assert items_of(found.body) == {
        f"runtime/{host.RUNTIME}/gles/webgl/{webgl_pairs.FRAGMENTS[name]}/{name}"
        for name in names
    }
    assert "GLSL ES fragment on llvmpipe" in found.body
    assert "WebGL translation remains unmeasured" in found.body
    assert (
        "--backend webgl" in found.body and f"--runtimes {host.RUNTIME}" in found.body
    )
    assert _source(*joint).findings == scan.findings
    assert not _targets(*broken) and not _targets(*joint)
    assert not _source(*target).findings
    (wrong,) = _targets(*target)
    assert wrong.key.startswith("matrix/webgl/")
    assert len(items_of(wrong.body)) == len(names)

    issue = Issue(1, found.key, "open", found.title, found.body, found.labels)
    for later in (
        broken,
        joint,
        good[1:],
        [replace(r, runtime="") for r in good],
        [replace(r, runtime=webgl_pairs.device("gles")) for r in good],
    ):
        assert not engine.plan([_source(*later)], [issue])[0]
    (edit,) = engine.plan([_source(*broken[1:], good[0])], [issue])[0]
    assert edit.kind == "edit" and edit.key == issue.key
    partial = engine.applied([issue], [(edit, issue.number, issue.id)])
    assert not engine.plan([_source(*good[2:])], partial)[0]
    (close,) = engine.plan([_source(*good[1:])], partial)[0]
    assert close.kind == "close" and close.key == issue.key


def test_glsl_es_source_evidence_is_specific_to_the_device_case_and_component():
    failure = _draw("fragment-depth", source=True)
    assert "Component 255 is 8.5, expected 1." in failure.unrun
    for damaged in (
        failure.unrun.replace(host.RUNTIME, webgl.RUNTIME),
        failure.unrun.replace("255", "256"),
        failure.unrun.replace("255", "0255"),
        failure.unrun.replace("8.5", "1.0"),
        failure.unrun.replace("8.5", "NaN"),
        failure.unrun.replace("8.5", "8.50001"),
        failure.unrun.replace("expected 1.", "expected 2."),
        failure.unrun.replace("native probe", "translation"),
        failure.unrun + "\nextra",
    ):
        assert not _source(replace(failure, unrun=damaged)).findings
    for changes in (
        {"category": "stage"},
        {"name": "view-index"},
        {"name": "fragment"},
    ):
        assert not _source(
            replace(failure, feature=replace(failure.feature, **changes))
        ).findings
    for conflict in (
        {"validator": "dxc"},
        {"withheld": ["missing contexts"]},
        {"unrun": [failure.unrun, f"on {host.RUNTIME}, incomplete WebGL 2 readback"]},
        {"runtime": host.RUNTIME},
    ):
        data = _report(failure)
        data["pairs"][0]["features"][0].update(conflict)
        assert not probes.matrix(data, "o/r").findings


def test_native_vertex_feedback_and_fragment_pixels_share_only_the_source_report():
    name = "point-size"
    row = Result(
        Feature("gles", "graphics", name, None, stage="vertex"),
        "pair",
        "supported",
        into="webgl",
    )
    expected = list(webgl._positions(name))
    damaged = expected.copy()
    damaged[19] = 3.0

    def judge(native, translated):
        return webgl._judge(
            row,
            "OpenGL ES and Chromium",
            [{"values": native}, {"values": translated}],
            device=host.RUNTIME,
        )

    good = judge(expected, expected)
    bad = judge(damaged, expected)
    both = judge(damaged, damaged)
    wrong = judge(expected, damaged)
    fragment = _draw("fragment", source=True)
    assert bad.unrun == both.unrun and "Component 19 is 3.0, expected 2." in bad.unrun
    (vertex,) = _source(bad).findings
    assert "vertex feedback" in vertex.body and "fragment" not in vertex.body
    assert not _source(wrong).findings
    (target,) = _targets(wrong)
    assert target.key.startswith("matrix/webgl/")
    assert not _targets(bad, both)
    (mixed,) = _source(bad, fragment).findings
    assert mixed.key == vertex.key == f"pair-check/gles/runtime/{host.RUNTIME}"
    assert items_of(mixed.body) == items_of(vertex.body) | items_of(
        _source(fragment).findings[0].body
    )
    assert "vertex feedback" in mixed.body and "fragment" in mixed.body
    issue = Issue(1, mixed.key, "open", mixed.title, mixed.body, mixed.labels)
    assert not engine.plan([_source(both, fragment)], [issue])[0]
    for runtime in ("", webgl_pairs.device("gles")):
        scan = _source(replace(good, runtime=runtime), fragment)
        (pending,) = engine.plan([scan], [issue])[0]
        assert pending.kind == "edit" and items_of(pending.body) == items_of(mixed.body)
        history = engine.applied([issue], [(pending, issue.number, issue.id)])
        assert not engine.plan([scan], history)[0]
    (edit,) = engine.plan([_source(good, fragment)], [issue])[0]
    assert edit.kind == "edit" and items_of(edit.body) == items_of(
        _source(fragment).findings[0].body
    )
    assert not _source(
        replace(bad, unrun=bad.unrun.replace("expected 2.", "expected 1."))
    ).findings


def test_missing_multiview_support_cannot_file_or_resolve_a_shader_failure():
    native = _draw("view-index", source=True)
    translated = _draw("view-index", target=True)
    matched = _draw("view-index")
    for scan, issue_row in (
        (_source, native),
        (lambda row: coverage.matrix(_report(row), "o/r"), translated),
    ):
        (found,) = (f for f in scan(issue_row).findings if not f.structural)
        issue = Issue(7, found.key, "open", found.title, found.body, found.labels)
        for reason in (
            "GL_OVR_multiview2 is unavailable",
            "inconclusive WebGL view-index control",
        ):
            pending = replace(matched, runtime="", unrun=f"on {host.RUNTIME}, {reason}")
            measured = scan(pending)
            assert not any(not f.structural for f in measured.findings)
            assert not any(
                edit.number == 7 for edit in engine.plan([measured], [issue])[0]
            )
        actions = engine.plan([scan(matched)], [issue])[0]
        assert [item.kind for item in actions if item.number == 7] == ["close"]


def _function(name, draw, *, source=False, target=False):
    from tools.coverage import webgl_es_functions

    feature = Feature("gles", "function", name, None, stage="fragment", crossgl=name)
    row = Result(feature, "pair", "supported", into="webgl")
    expected = webgl_es_functions.expected(name, draw)
    a, b = list(expected), list(expected)
    if source:
        a[-1] = 8.5
    if target:
        b[-1] = 8.5
    return webgl._judge(
        row,
        "OpenGL ES and Chromium",
        [{"values": a}, {"values": b}],
        device=host.RUNTIME,
        projection=draw,
    )


def test_reverse_fragment_functions_require_the_right_draw_and_verified_component():
    from tools.coverage import webgl_es_functions

    for name in sorted(webgl_es_functions.NAMES):
        roles = ["original", "projected"]
        if name.endswith("Offset"):
            roles.append("offset")
        if not name.startswith("texture"):
            roles.append("gradient")
        for role in roles:
            row = _function(name, role, source=True)
            (issue,) = _source(row).findings
            assert issue.key == f"pair-check/gles/runtime/{host.RUNTIME}"
            assert f"{name} {role} draw." in issue.body
            assert _source(
                _function(name, role, source=True, target=True)
            ).findings == [issue]
            assert not _targets(row)
            damage = _function(name, role, target=True)
            assert not _source(damage).findings
            assert len(_targets(damage)) == 1
            detail = row.unrun
            for bad in (
                detail.replace(f"{name} {role} draw.", ""),
                detail.replace(name + " ", "other "),
                detail.replace(role + " draw.", "unrelated draw."),
                detail.replace("Component 63", "Component 64"),
                detail.replace(", expected ", ", expected 20"),
                detail.replace("8.5,", "nan,"),
                detail.replace(host.RUNTIME, webgl_pairs.device("gles")),
            ):
                assert bad != detail
                assert not _source(replace(row, unrun=bad)).findings


def test_mixed_fragment_and_function_recovery_needs_both_originals():
    broken = _function("dFdx", "gradient", source=True)
    value = _draw("fragment", source=True)
    (issue,) = _source(broken, value).findings
    assert len(items_of(issue.body)) == 2
    history = [Issue(8, issue.key, "open", issue.title, issue.body, issue.labels)]
    assert not engine.plan([_source(value, broken)], history)[0]
    good = _draw("fragment")
    (edit,) = engine.plan([_source(broken, good)], history)[0]
    assert edit.kind == "edit" and edit.key == issue.key
    assert items_of(edit.body) == {f"runtime/{host.RUNTIME}/gles/webgl/function/dFdx"}
    partial = engine.applied(history, [(edit, 8, 0)])
    for absent in (
        "",
        host.NOT_SELECTED,
        f"on {host.RUNTIME}, incomplete WebGL 2 readback",
    ):
        assert not engine.plan([_source(good, replace(broken, unrun=absent))], partial)[
            0
        ]
    (close,) = engine.plan([_source(good, _function("dFdx", "gradient"))], partial)[0]
    assert close.kind == "close" and close.number == 8
