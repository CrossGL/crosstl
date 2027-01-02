"""A native WebGL compiler failure belongs to the probe and its actual device."""

from dataclasses import replace

from tools.coverage import report, runner, webgl, webgl_pairs, webgl_vectors
from tools.coverage.model import Feature, Result
from tools.tracker import engine
from tools.tracker.model import Issue, items_of
from tools.tracker.sources import probes

# Captured while compiling the unmodified struct-conditional probe in Chromium.
_DIAGNOSTIC = (
    "ERROR: 0:21: '?:' : ternary operator is not allowed for structures in ESSL 1.0 and webgl\n"
    "ERROR: 0:22: '?:' : ternary operator is not allowed for structures in ESSL 1.0 and webgl"
)


def _scan(*rows):
    data = report.build(list(rows), ["webgl"], ["input", "output"], execute=True)
    return probes.rows(data, "o/r")


def test_browser_rejection_requires_both_webgl_readbacks_to_recover():
    feature = Feature("webgl", "control-flow", "struct-conditional", None)
    native = runner._row_probe(feature, "webgl").source
    rows = [
        Result(
            feature,
            direction,
            "supported",
            linked="opengles-llvmpipe",
            sources=(native, native),
        )
        for direction in ("input", "output")
    ]
    rejected = [{"rejected": _DIAGNOSTIC}, {"rejected": _DIAGNOSTIC}]
    failures = [webgl._judge(row, "device", rejected) for row in rows]
    assert all(f.outcome == "supported" and not f.runtime for f in failures)
    (finding,) = _scan(*failures).findings
    assert finding.key == "probe/webgl/runtime/webgl2-swiftshader"
    assert items_of(finding.body) == {
        f"runtime/{webgl.RUNTIME}/webgl/{direction}/control-flow/struct-conditional"
        for direction in ("input", "output")
    }
    assert "ternary operator is not allowed" in finding.body
    issue = Issue(1, finding.key, "open", finding.title, finding.body, finding.labels)
    passed = [replace(row, runtime=webgl.RUNTIME) for row in rows]
    # A legal output reference recovers only the output. A rejection of
    # the original WebGL source still belongs to the same open issue.
    (edit,) = engine.plan([_scan(failures[0], passed[1])], [issue])[0]
    assert edit.kind == "edit" and edit.key == issue.key
    assert items_of(edit.body) == {
        f"runtime/{webgl.RUNTIME}/webgl/input/control-flow/struct-conditional"
    }
    for reason in (
        "missing browser",
        "browser process timed out",
        "no floating-point framebuffer",
    ):
        no_run = webgl._judge(rows[1], "device", [{"unrun": reason}, {}])
        scan = _scan(passed[0], no_run)
        assert not scan.findings
        assert not engine.plan([scan], [issue])[0]
    (close,) = engine.plan([_scan(*passed)], [issue])[0]
    assert close.kind == "close"


def test_a_failed_browser_reference_needs_the_same_measured_pair_to_close():
    feature = Feature("webgl", "control-flow", "struct-conditional", None)
    runtime = webgl_pairs.device("gles")
    row = Result(feature, "pair", "supported", into="gles")
    invalid = replace(
        row,
        unrun=f"on {runtime}, its native probe did not run (invalid)\n{_DIAGNOSTIC}",
    )

    def matrix(r, diagnosed=None):
        return probes.matrix(
            {"pairs": report._pairs([r], [], True)}, "o/r", diagnosed=diagnosed
        )

    def function(name):
        return replace(invalid, feature=Feature("webgl", "function", name, None))

    (vector,) = matrix(function("isnan")).findings
    assert items_of(vector.body) == {f"runtime/{runtime}/webgl/gles/function/isnan"}
    params = replace(
        invalid, feature=Feature("webgl", "resource", "uniform-array", None)
    )
    (block,) = matrix(params).findings
    assert items_of(block.body) == {
        f"runtime/{runtime}/webgl/gles/resource/uniform-array"
    }
    texture = replace(params, feature=replace(params.feature, name="texture-cube"))
    (resource,) = matrix(texture).findings
    assert items_of(resource.body) == {
        f"runtime/{runtime}/webgl/gles/resource/texture-cube"
    }
    (sampler,) = matrix(function("textureGrad")).findings
    assert items_of(sampler.body) == {
        f"runtime/{runtime}/webgl/gles/function/textureGrad"
    }
    (offset,) = matrix(function("textureOffset")).findings
    assert items_of(offset.body) == {
        f"runtime/{runtime}/webgl/gles/function/textureOffset"
    }
    (derivative,) = matrix(function("dFdx")).findings
    assert items_of(derivative.body) == {f"runtime/{runtime}/webgl/gles/function/dFdx"}
    coords = replace(
        invalid,
        feature=Feature(
            "webgl", "graphics", "fragment-coordinate", None, stage="fragment"
        ),
    )
    (graphics,) = matrix(coords).findings
    assert items_of(graphics.body) == {
        f"runtime/{runtime}/webgl/gles/graphics/fragment-coordinate"
    }
    assert not matrix(
        replace(coords, feature=replace(coords.feature, category="function"))
    ).findings
    vertex = replace(
        invalid,
        feature=Feature("webgl", "graphics", "instance-index", None, stage="vertex"),
    )
    (feedback,) = matrix(vertex).findings
    assert items_of(feedback.body) == {
        f"runtime/{runtime}/webgl/gles/graphics/instance-index"
    }
    (invariant,) = matrix(
        replace(vertex, feature=replace(vertex.feature, name="invariant-position"))
    ).findings
    assert invariant.key == f"pair-check/webgl/runtime/{runtime}"
    assert items_of(invariant.body) == {
        f"runtime/{runtime}/webgl/gles/graphics/invariant-position"
    }
    assert not matrix(
        replace(vertex, feature=replace(vertex.feature, name="clip-distance"))
    ).findings
    (math,) = matrix(function("acos")).findings
    assert items_of(math.body) == {f"runtime/{runtime}/webgl/gles/function/acos"}
    for name in ("mix", "clamp"):
        assert not matrix(function(name)).findings
    (finding,) = matrix(invalid).findings
    assert finding.key == f"pair-check/webgl/runtime/{runtime}"
    assert "Chromium" in finding.body and "SPIR-V validator" not in finding.body
    assert items_of(finding.body) == {
        f"runtime/{runtime}/webgl/gles/control-flow/struct-conditional"
    }
    assert f"--runtimes {runtime}" in finding.body
    issue = Issue(1, finding.key, "open", finding.title, finding.body, finding.labels)
    for other in (
        replace(row, runtime=webgl.RUNTIME),
        replace(row, runtime="opengles-llvmpipe"),
        replace(row, runtime=webgl_pairs.device("glsl")),
        replace(invalid, unrun="missing browser"),
        replace(invalid, unrun=invalid.unrun.replace(_DIAGNOSTIC, "missing driver")),
    ):
        check = matrix(other)
        assert not check.findings and not engine.plan([check], [issue])[0]
    recovered = matrix(replace(row, runtime=runtime))
    assert [plan.kind for plan in engine.plan([recovered], [issue])[0]] == ["close"]

    # One native compiler rejection in a row and a generated pair is one finding.
    direct = replace(
        invalid,
        into="",
        direction="input",
        unrun=invalid.unrun.replace(runtime, webgl.RUNTIME),
    )
    diagnosed = set()
    measured = report.build([direct], ["webgl"], ["input"], execute=True)
    assert probes.rows(measured, "o/r", diagnosed=diagnosed).findings
    assert not matrix(invalid, diagnosed).findings


def _math(target, name="asin", *, valid=False):
    """First Mesa discrepancies from the unmodified highp WebGL references."""
    feature = Feature("webgl", "function", name, None, crossgl=name, stage="fragment")
    row = Result(feature, "pair", "supported", into=target)
    expected = webgl_vectors.cases()[name][1]
    native = expected.copy()
    if not valid:
        slot, value = {
            "asin": (0, -1.2157654762268066),
            "atan": (1, -0.18998761475086212),
        }[name]
        native[slot] = value
    return webgl._judge(
        row,
        "browser and GL",
        [{"values": expected}, {"original": native, "values": native}],
        device=webgl_pairs.device(target),
    )


def _matrix(*rows):
    return probes.matrix({"pairs": report._pairs(list(rows), [], True)}, "o/r")


def test_native_math_discrepancies_are_grouped_by_the_exact_comparison():
    cases = [_math(t, n) for t in ("glsl", "gles") for n in ("asin", "atan")]
    assert all(not r.runtime and r.outcome == "supported" for r in cases)
    cells = report._pairs(cases, [], True)
    assert all(c["executed"] == 0 and c["counts"]["supported"] == 2 for c in cells)
    scan = _matrix(*cases)
    assert len(scan.findings) == 2
    for target in ("glsl", "gles"):
        device = webgl_pairs.device(target)
        (finding,) = (
            f for f in scan.findings if f.key == f"pair-check/webgl/runtime/{device}"
        )
        assert items_of(finding.body) == {
            f"runtime/{device}/webgl/{target}/function/{name}"
            for name in ("asin", "atan")
        }
        assert "unchanged WebGL" in finding.body and "host arithmetic" in finding.body
        assert f"--backend {target}" in finding.body
        assert "asin` (1/524288)" in finding.body and "atan` (1/524288)" in finding.body
        assert (
            "python -m tools.coverage run --backend webgl --direction input "
            "--feature asin --feature atan --execute --runtimes webgl2-swiftshader "
            "--keep browser-probes --output browser-check.json"
        ) in finding.body
        assert (
            f"--feature asin --feature atan --execute --runtimes {device}"
            in finding.body
        )
        assert "SPIR-V validator" not in finding.body
        issue = Issue(
            1, finding.key, "open", finding.title, finding.body, finding.labels
        )
        assert not engine.plan(
            [_matrix(*(r for r in cases if r.into == target))], [issue]
        )[0]
        good = [_math(target, name, valid=True) for name in ("asin", "atan")]
        assert not engine.plan([_matrix(good[0])], [issue])[0]
        (update,) = engine.plan([_matrix(good[0], _math(target, "atan"))], [issue])[0]
        assert update.kind == "edit" and update.key == issue.key
        assert "--direction input --feature atan --execute" in update.body
        assert "--feature asin" not in update.body
        assert items_of(update.body) == {
            f"runtime/{device}/webgl/{target}/function/atan"
        }
        (close,) = engine.plan([_matrix(*good)], [issue])[0]
        assert close.kind == "close" and close.key == issue.key


def test_the_browser_control_uses_only_unverified_math_and_shows_each_limit():
    target = "gles"
    feature = Feature("webgl", "function", "cos", None, crossgl="cos", stage="fragment")
    row = Result(feature, "pair", "supported", into=target)
    expected = webgl_vectors.cases()["cos"][1]
    native = expected.copy()
    native[7] = 3.01
    bad = webgl._judge(
        row,
        "browser and GL",
        [{"values": expected}, {"original": native, "values": native}],
        device=webgl_pairs.device(target),
    )
    (finding,) = _matrix(bad, _math(target), _math(target, "atan", valid=True)).findings
    assert "cos` (1/4096)" in finding.body and "asin` (1/524288)" in finding.body
    assert "fourth channel must match exactly" in finding.body
    assert "--direction input --feature asin --feature cos --execute" in finding.body
    assert "--feature atan" not in finding.body


def test_native_math_requires_matching_reference_arithmetic_and_device():
    row = _math("gles")
    (finding,) = _matrix(row).findings
    issue = Issue(1, finding.key, "open", finding.title, finding.body, finding.labels)
    device = webgl_pairs.device("gles")
    expected = str(webgl_vectors.cases()["asin"][1][0])
    for case in (
        replace(row, feature=replace(row.feature, name="atan")),
        replace(row, feature=replace(row.feature, category="type")),
        replace(row, feature=replace(row.feature, language="glsl")),
        replace(row, into="glsl"),
        replace(row, runtime=device),
        replace(row, runtime_failures={device: "timeout"}),
        replace(row, validation_timeout="glslangValidator"),
        replace(row, unrun="incomplete same-device WebGL readback"),
        replace(row, unrun=row.unrun.replace("component 0", "component 64")),
        replace(row, unrun=row.unrun.replace("component 0", "component 00")),
        replace(row, unrun=row.unrun.replace("host arithmetic", "the browser")),
        replace(row, unrun=row.unrun.replace(expected, "-10.0")),
        replace(row, unrun=row.unrun.replace("-1.2157654762268066", expected)),
        replace(row, unrun=row.unrun.replace("-1.2157654762268066", "nan")),
        replace(row, unrun=row.unrun[:-1]),
        _math("glsl", valid=True),
    ):
        scan = _matrix(case)
        assert not scan.findings and not engine.plan([scan], [issue])[0], case

    data = {"pairs": report._pairs([row], [], True)}
    reasons = data["pairs"][0]["features"][0]["unrun"]
    reasons.append(row.unrun)
    assert probes.matrix(data, "o/r").findings == [finding]
    reasons.append(f"on {device}, incomplete native readback")
    conflict = probes.matrix(data, "o/r")
    assert not conflict.findings and not engine.plan([conflict], [issue])[0]


def test_a_new_math_gap_keeps_the_same_driver_issue_and_the_prior_browser_failure():
    device = webgl_pairs.device("gles")
    row = Result(
        Feature("webgl", "control-flow", "struct-conditional", None),
        "pair",
        "supported",
        into="gles",
    )
    invalid = replace(
        row, unrun=f"on {device}, its native probe did not run (invalid)\n{_DIAGNOSTIC}"
    )
    (original,) = _matrix(invalid).findings
    issue = Issue(
        1, original.key, "open", original.title, original.body, original.labels
    )
    bad = _math("gles")
    (updated,) = _matrix(invalid, bad).findings
    assert updated.key == issue.key
    assert (
        "--feature asin" in updated.body
        and "--feature struct-conditional" in updated.body
    )
    assert "host arithmetic" in updated.body and "SPIR-V validator" not in updated.body
    (edit,) = engine.plan([_matrix(bad)], [issue])[0]
    assert edit.kind == "edit" and edit.key == issue.key
    assert items_of(edit.body) == items_of(updated.body)
    partial = engine.applied([issue], [(edit, issue.number, issue.id)])
    good = _math("gles", valid=True)
    assert not engine.plan([_matrix(good)], partial)[0]
    (close,) = engine.plan([_matrix(good, replace(row, runtime=device))], partial)[0]
    assert close.kind == "close" and close.key == issue.key


def _scalar(target, category="type", name="vector-array", *, slot=0, actual=-1685.75):
    feature = Feature("webgl", category, name, None)
    native = runner._row_probe(feature, "webgl").source
    row = Result(
        feature, "pair", "supported", into=target, sources=(native, "translation")
    )
    assert webgl_pairs.accepts(row)
    expected = webgl.scalar_results(category)[name]
    original = expected.copy()
    if actual is not None:
        original[slot] = actual
    return webgl._judge(
        row,
        "browser and GL",
        [{"values": original}, {"values": expected}],
        device=webgl_pairs.device(target),
    )


def test_the_same_webgl_native_readback_has_one_report_per_unverified_route():
    # A native write to the middle y-component produced these first-pixel
    # values in Chromium while both original Mesa targets matched the host.
    rows = [_scalar(t) for t in ("gles", "glsl")]
    assert all(
        r.unrun.endswith("Component 0 is -1685.75, expected -1695.75.") for r in rows
    )
    data = {"pairs": report._pairs(rows, [], True)}
    assert all(
        c["executed"] == 0 and c["counts"]["supported"] == 1 for c in data["pairs"]
    )
    scan = probes.matrix(data, "o/r")
    assert len(scan.findings) == 2
    for r in rows:
        device = webgl_pairs.device(r.into)
        (failure,) = (
            f for f in scan.findings if f.key == f"pair-check/webgl/runtime/{device}"
        )
        assert items_of(failure.body) == {
            f"runtime/{device}/webgl/{r.into}/type/vector-array"
        }
        assert "Chromium" in failure.body and "unmeasured" in failure.body
        assert f"--backend {r.into}" in failure.body
        assert f"--feature vector-array --execute --runtimes {device}" in failure.body
        issue = Issue(
            1, failure.key, "open", failure.title, failure.body, failure.labels
        )
        for other in (
            r,
            _scalar("glsl" if r.into == "gles" else "gles", actual=None),
            replace(r, unrun="missing device"),
        ):
            assert engine.plan([_matrix(other)], [issue]) == ([], 0)
        (closed,) = engine.plan([_matrix(_scalar(r.into, actual=None))], [issue])[0]
        assert closed.kind == "close" and closed.key == issue.key

    direct = replace(
        rows[0],
        direction="input",
        into="",
        unrun=rows[0].unrun.replace(webgl_pairs.device("gles"), webgl.RUNTIME),
    )
    diagnosed = set()
    assert probes.rows(
        report.build([direct], ["webgl"], ["input"], execute=True),
        "o/r",
        diagnosed=diagnosed,
    ).findings
    assert not probes.matrix(data, "o/r", diagnosed=diagnosed).findings
    different = _scalar("gles", actual=-1685.5)
    assert (
        _matrix(different).findings
        == probes.matrix(
            {"pairs": report._pairs([different], [], True)}, "o/r", diagnosed=diagnosed
        ).findings
    )


def test_webgl_scalar_attribution_requires_the_reported_component_and_device():
    row = _scalar("glsl")
    device = webgl_pairs.device(row.into)
    source = f"pair-check/webgl/runtime/{device}"
    for r in (
        row,
        _scalar("glsl", "operator", "integer-arithmetic", actual=123),
        _scalar("glsl", "control-flow", "short-circuit-logic", slot=63, actual=4),
    ):
        (finding,) = _matrix(r).findings
        assert finding.key == source
    for reason in (
        row.unrun.replace("-1695.75", "-1695"),
        row.unrun.replace("-1685.75", "-1695.75"),
        row.unrun.replace("-1685.75", "nan"),
        row.unrun.replace("-1685.75", "1e+40"),
        row.unrun.replace("-1685.75", "-1685.7499999999998"),
        row.unrun.replace("Component 0", "Component 00"),
        row.unrun.replace("Component 0", "Component 64"),
        row.unrun + " extra",
        row.unrun.replace(device, webgl_pairs.device("gles")),
    ):
        assert not any(
            f.key.startswith("pair-check/webgl/")
            for f in _matrix(replace(row, unrun=reason)).findings
        )
    for r in (
        replace(row, feature=replace(row.feature, language="glsl")),
        replace(row, feature=replace(row.feature, category="operator")),
        replace(row, runtime=device),
        replace(row, runtime_failures={device: "timeout"}),
        replace(row, validation_timeout="glslangValidator"),
        replace(
            row,
            unrun=f"on {device}, the translation did not run (invalid)\nERROR: 0:7: bad expression",
        ),
    ):
        assert all(f.key != source for f in _matrix(r).findings)
    data = {"pairs": report._pairs([row], [], True)}
    reasons = data["pairs"][0]["features"][0]["unrun"]
    reasons.append(row.unrun)
    assert probes.matrix(data, "o/r").findings == _matrix(row).findings
    reasons.append(f"on {device}, incomplete native readback")
    assert all(f.key != source for f in probes.matrix(data, "o/r").findings)


def test_webgl_scalar_replay_keeps_earlier_discrepancies_and_real_target_failures_separate():
    for target in ("gles", "glsl"):
        device = webgl_pairs.device(target)
        old = _matrix(_math(target), _math(target, "atan")).findings[0]
        prior = Issue(1, old.key, "open", old.title, old.body, old.labels)
        scalar = _scalar(target)
        denied = replace(
            scalar,
            feature=Feature("webgl", "control-flow", "struct-conditional", None),
            unrun=f"on {device}, its native probe did not run (invalid)\n{_DIAGNOSTIC}",
        )
        translation = replace(
            scalar,
            feature=Feature("webgl", "type", "array-copy", None),
            unrun=f"on {device}, the translation did not run (invalid)\nERROR: 0:7: bad expression",
        )
        rows = [_math(target), _math(target, "atan"), denied, scalar, translation]
        both = _matrix(*rows)
        assert not any(f.previous for f in both.findings)
        assert _matrix(*reversed(rows)).findings == both.findings
        target_failure, edit = sorted(
            engine.plan([both], [prior])[0], key=lambda action: action.kind
        )
        assert edit.kind == "edit" and edit.number == 1 and edit.key == prior.key
        assert items_of(edit.body) == items_of(prior.body) | {
            f"runtime/{device}/webgl/{target}/control-flow/struct-conditional",
            f"runtime/{device}/webgl/{target}/type/vector-array",
        }
        assert all(
            f"--feature {f}" in edit.body
            for f in ("struct-conditional", "asin", "atan", "vector-array")
        )
        assert "Chromium rejected" in edit.body and "host arithmetic" in edit.body
        assert "bad expression" not in edit.body
        assert (
            target_failure.kind == "create"
            and target_failure.key == f"pair-check/{target}/runtime/{device}"
        )
        assert items_of(target_failure.body) == {
            f"runtime/{device}/webgl/{target}/type/array-copy"
        }
        active = engine.applied([prior], [(edit, 1, 1), (target_failure, 2, 2)])
        assert not engine.plan([both], active)[0]
        assert not engine.plan([_matrix(_scalar(target, actual=None))], active)[0]
        # The scalar alone can be the only fresh evidence in a later sample.
        (partial,) = engine.plan([_matrix(scalar)], [prior])[0]
        assert partial.key == prior.key and items_of(partial.body) == items_of(
            prior.body
        ) | {f"runtime/{device}/webgl/{target}/type/vector-array"}


def test_an_untouched_report_of_the_same_browser_failure_keeps_its_issue_number():
    row = _scalar("glsl")
    scan = _matrix(row)
    (current,) = scan.findings
    (old,) = current.previous
    assert old.key == f"pair-check/glsl/runtime/{webgl_pairs.device('glsl')}"
    assert old.title.startswith("Restore GLSL matrix comparisons")
    assert items_of(old.body) == items_of(current.body)
    issue = Issue(7, old.key, "open", old.title, old.body, old.labels, unclaimed=True)
    (rename,) = engine.plan([scan], [issue])[0]
    assert (
        rename.kind == "edit"
        and rename.key == current.key
        and rename.number == issue.number
    )
    active = engine.applied([issue], [(rename, issue.number, issue.id)])
    assert not engine.plan([scan], active)[0]
    for held in (
        replace(issue, unclaimed=False),
        replace(issue, body=issue.body + "\ntriage"),
    ):
        assert all(a.number != issue.number for a in engine.plan([scan], [held])[0])


def test_multiview_support_alone_cannot_close_a_failed_browser_pair():
    feature = Feature("webgl", "graphics", "view-index", None, stage="fragment")
    # Chromium rejected a misspelled gl_ViewID_OVR on the real two-view draw.
    error = {"rejected": "ERROR: 0:7: 'gl_ViewID_OVRX' : undeclared identifier"}
    native = {"values": list(webgl._pixels(feature.name))}
    translated = dict(native, multiview=True)

    def scan(row):
        return probes.matrix({"pairs": report._pairs([row], [], True)}, "o/r")

    for target, renderer in webgl_pairs.DEVICES.items():
        device = webgl_pairs.device(target)
        row = Result(feature, "pair", "supported", into=target)
        invalid = webgl._judge(
            row, "Chromium and Mesa", [error, translated], device=device
        )
        failure = scan(invalid)
        (finding,) = failure.findings
        assert finding.key == f"pair-check/webgl/runtime/{device}"
        assert items_of(finding.body) == {
            f"runtime/{device}/webgl/{target}/graphics/view-index"
        }
        issue = Issue(
            9, finding.key, "open", finding.title, finding.body, finding.labels
        )
        assert not engine.plan([failure], [issue])[0]
        for held in (
            replace(row, unrun=f"on {renderer}, GL_OVR_multiview2 is unavailable"),
            webgl._judge(row, "Chromium and Mesa", [native, native], device=device),
            webgl._judge(
                row,
                "Chromium and Mesa",
                [native, dict(translated, values=native["values"][:64])],
                device=device,
            ),
        ):
            assert not held.runtime and held.unrun
            partial = scan(held)
            assert not partial.findings and not engine.plan([partial], [issue])[0]
        recovered = webgl._judge(
            row, "Chromium and Mesa", [native, translated], device=device
        )
        (close,) = engine.plan([scan(recovered)], [issue])[0]
        assert (close.kind, close.number) == ("close", 9)
