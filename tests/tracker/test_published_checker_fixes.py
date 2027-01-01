"""Coverage publication must prove the exact markers used by each checker."""

import json
from collections import Counter

import pytest

from tests.coverage.issue_cases import backend_row, feature_entry
from tests.tracker.test_published_fixes import COMMIT, OTHER, PUBLICATION, Repo, ticket
from tools.coverage import execution, report
from tools.tracker import __main__ as cli
from tools.tracker import engine
from tools.tracker.model import MARKER, items_marker, items_of
from tools.tracker.sources import coverage

DEVICE = "vulkan-lavapipe"
PROBE = f"probe/hlsl/runtime/{DEVICE}"
PAIR = f"pair-check/wgsl/runtime/{DEVICE}"
ROW_RUN = f"runtime/row/hlsl/input/{DEVICE}"
PAIR_RUN = f"runtime/pair/hlsl/wgsl/{DEVICE}"


def measured(*features, pair=False):
    row = backend_row("hlsl", "input", list(features))
    counts = Counter(f["runtime"] for f in features if f.get("runtime"))
    row.update(
        executes=True,
        executed=sum(counts.values()),
        executions=dict(counts),
        runtime=", ".join(sorted(counts)),
        validator="dxc",
    )
    if pair:
        del row["language"], row["direction"]
        row.update(source="hlsl", target="wgsl", validator="naga")
    return row


def publish(tmp_path, monkeypatch, data, *tickets):
    monkeypatch.setenv("GITHUB_SHA", COMMIT)
    repo = Repo(*tickets)
    monkeypatch.setattr(cli, "GitHub", lambda _: repo)
    path = tmp_path / "coverage.json"
    path.write_text(json.dumps(data))
    assert (
        cli.main(
            [
                "--repository",
                "o/r",
                "coverage-fixes",
                str(path),
                "--publication",
                PUBLICATION,
                "--apply",
            ]
        )
        == 0
    )
    assert all(a.kind == "close" and a.reason == "completed" for a in repo.changes)
    return {a.number for a in repo.changes}


def original(key, item, number=1):
    return ticket(number, key, body=MARKER.format(key) + "\n" + items_marker([item]))


def checked(category="type", name="matrix-resize"):
    return feature_entry(name, "supported", category) | {"runtime": DEVICE}


def published(*rows, pairs=()):
    return {
        "backends": rows,
        "pairs": pairs,
        "commit": COMMIT,
        "matrix": {"commit": COMMIT},
    }


@pytest.mark.parametrize("pair", [False, True])
def test_publication_retires_the_daily_runtime_fault_only_after_a_complete_readback(
    tmp_path, monkeypatch, pair
):
    def single(feature):
        row = measured(feature, pair=pair)
        return published(pairs=[row]) if pair else published(row)

    bad = checked()
    del bad["runtime"]
    bad["runtime_failures"] = {DEVICE: "timeout"}
    actions, pending = engine.plan(
        coverage.scan(single(bad), "o/r", published=True), []
    )
    assert not pending
    (action,) = actions
    assert action.key == (PAIR_RUN if pair else ROW_RUN)
    assert items_of(action.body) == {"type/matrix-resize"}
    old = ticket(1, action.key, title=action.title, body=action.body)
    assert not publish(tmp_path, monkeypatch, single(bad), old)
    assert publish(tmp_path, monkeypatch, single(checked()), old) == {1}


@pytest.mark.parametrize("pair", [False, True])
@pytest.mark.parametrize(
    "interruption",
    [
        "missing",
        "compiler",
        "different",
        "conflict",
        "timeout",
        "runtime-error",
        "rejected",
        "stale",
        "wrong",
        "unknown",
        "category",
        "duplicate",
        "count",
        "other-route",
        "complete",
    ],
)
def test_probe_and_runtime_keys_require_the_same_device_program_and_checked_category(
    tmp_path, monkeypatch, pair, interruption
):
    route = "hlsl/wgsl" if pair else "hlsl/input"
    old = [
        original(
            PAIR if pair else PROBE, f"runtime/{DEVICE}/{route}/type/matrix-resize"
        ),
        original(PAIR_RUN if pair else ROW_RUN, "type/matrix-resize", 2),
    ]
    feature = checked()
    if interruption == "compiler":
        del feature["runtime"]
    if interruption == "different":
        feature["runtime"] = "other-device"
    if interruption == "conflict":
        feature["unrun"] = [f"on {DEVICE}, the translation did not run (timeout)"]
    if interruption == "category":
        feature["category"] = "operator"
    if interruption == "timeout":
        feature["validation_timeout"] = "naga" if pair else "dxc"
    if interruption == "runtime-error":
        feature["runtime_failures"] = {DEVICE: "runtime-error"}
    if interruption == "rejected":
        feature["rejected"] = True
    other = checked("operator", "another")
    content = [other] if interruption == "missing" else [other, feature]
    if interruption == "duplicate":
        content.append(feature.copy())
    row = measured(*content, pair=pair)
    if interruption == "count":
        row["executions"][DEVICE] -= 1
    if interruption in ("wrong", "unknown"):
        feature["outcome"] = interruption
    alternate = measured(checked(), pair=not pair)
    if interruption == "other-route":
        if pair:
            row["source"] = "slang"
        else:
            row["direction"] = "output"
    data = (
        published(alternate, pairs=[row]) if pair else published(row, pairs=[alternate])
    )
    if interruption == "stale":
        (data["matrix"] if pair else data)["commit"] = OTHER
    expected = {1, 2} if interruption == "complete" else set()
    assert publish(tmp_path, monkeypatch, data, *old) == expected


def _mixed_hlsl(passed, failure):
    def row(device):
        feature = feature_entry("round", "supported") | {"runtime": device}
        if device != passed:
            feature.update(
                outcome="wrong",
                detail=f"on {device}, the translation {failure}\nMismatch",
            )
        return measured(feature)

    return report._with_executions(row(DEVICE), row("d3d12-warp"))


@pytest.mark.parametrize("passed", [DEVICE, "d3d12-warp"])
@pytest.mark.parametrize("failure", [execution.REJECTED, execution.DIVERGED])
def test_hlsl_publication_retires_only_the_recovered_device(
    tmp_path, monkeypatch, passed, failure
):
    devices = [DEVICE, "d3d12-warp"]

    merged = _mixed_hlsl(passed, failure)
    assert merged["score"] == 0 and merged["counts"]["wrong"] == merged["executed"] == 1
    data = report.loads(report.dumps(published(merged)))
    issues = [
        original("probe/hlsl/validator", "validator/dxc/hlsl/input/function/round", 5),
        original("refusal/hlsl/input/math/no-spelling", "hlsl/input/round", 6),
    ]
    for i, device in enumerate(devices):
        issues.extend(
            [
                original(
                    f"probe/hlsl/runtime/{device}",
                    f"runtime/{device}/hlsl/input/function/round",
                    2 * i + 1,
                ),
                original(
                    f"runtime/row/hlsl/input/{device}", "function/round", 2 * i + 2
                ),
            ]
        )
    expected = {1, 2} if passed == DEVICE else {3, 4}
    assert publish(tmp_path, monkeypatch, data, *issues) == expected
    # Repeating the same publication cannot resolve any remaining issue.
    pending = [issue for issue in issues if issue["number"] not in expected]
    assert not publish(tmp_path, monkeypatch, data, *pending)


@pytest.mark.parametrize(
    "invalid",
    [
        "legacy",
        "incomplete",
        "conflict",
        "count",
        "duplicate",
        "rejected",
        "timeout",
        "wrong",
        "unknown",
    ],
)
def test_hlsl_publication_requires_an_unambiguous_pass_on_the_named_device(
    tmp_path, monkeypatch, invalid
):
    other = "d3d12-warp"
    merged = _mixed_hlsl(DEVICE, execution.DIVERGED)
    (result,) = merged["features"]
    if invalid == "legacy":
        del result["runtime_verdicts"]
    elif invalid == "incomplete":
        del result["runtime_verdicts"][other]
    elif invalid == "conflict":
        result["unrun"] = [f"on {DEVICE}, the translation did not run (timeout)"]
    elif invalid == "count":
        merged["executions"][DEVICE] = 0
    elif invalid == "duplicate":
        merged["features"].append(feature_entry("round", "untested"))
    elif invalid == "rejected":
        result["rejected"] = True
    elif invalid == "timeout":
        result["validation_timeout"] = "dxc"
    elif invalid == "wrong":
        result["runtime_verdicts"][DEVICE] = result["detail"].replace(other, DEVICE)
    else:
        result["runtime_verdicts"][DEVICE] = "unknown"
    old = [
        original(PROBE, f"runtime/{DEVICE}/hlsl/input/function/round"),
        original(ROW_RUN, "function/round", 2),
    ]
    assert not publish(tmp_path, monkeypatch, published(merged), *old)


def test_only_named_category_proves_a_pass_among_overloaded_names(
    tmp_path, monkeypatch
):
    # The runtime recorded the type. An operator of the same name has no verdict.
    passed = checked()
    failed = feature_entry("matrix-resize", "untested", "operator")
    data = published(measured(passed, failed))
    tickets = [
        original(PROBE, f"runtime/{DEVICE}/hlsl/input/type/matrix-resize"),
        original(ROW_RUN, "operator/matrix-resize", 2),
        original("refusal/hlsl/input/old", "hlsl/input/matrix-resize", 3),
    ]
    assert publish(tmp_path, monkeypatch, data, *tickets) == {1}
    data = published(measured(passed, checked("operator")))
    assert publish(tmp_path, monkeypatch, data, *tickets) == {1, 2}
    # The category-free issue has unambiguous evidence again.
    assert publish(tmp_path, monkeypatch, published(measured(passed)), *tickets) == {
        1,
        3,
    }


def test_a_supported_label_cannot_override_conflicting_compiler_evidence(
    tmp_path, monkeypatch
):
    legacy = original("refusal/hlsl/input/old", "hlsl/input/matrix-resize")
    for conflict in ({"validation_timeout": "dxc"}, {"rejected": True}):
        assert not publish(
            tmp_path, monkeypatch, published(measured(checked() | conflict)), legacy
        )


def test_timeout_needs_the_checker_from_the_original_marker(tmp_path, monkeypatch):
    old = original(
        "probe/hlsl/validator", "validator/dxc/hlsl/input/type/matrix-resize"
    )
    feature = feature_entry("matrix-resize", "supported", "type")
    for override in ({"validator": "slangc"}, {"validation_timeout": "dxc"}):
        assert not publish(
            tmp_path, monkeypatch, published(measured(feature | override)), old
        )
    assert publish(tmp_path, monkeypatch, published(measured(feature)), old) == {1}


def test_driver_link_marker_requires_that_context_and_the_count(tmp_path, monkeypatch):
    context = "opengl-llvmpipe"
    old = original(
        "probe/glsl/runtime/" + context, f"linked/{context}/glsl/input/function/sin"
    )
    linked = feature_entry("sin", "supported") | {"linked": context}
    row = backend_row("glsl", "input", [linked]) | {"linked": 1, "linker": context}
    for override in ({"linker": "other-device"}, {"linked": 0}):
        assert not publish(tmp_path, monkeypatch, published(row | override), old)
    assert publish(tmp_path, monkeypatch, published(row), old) == {1}


@pytest.mark.parametrize("pair", [False, True])
def test_marker_digests_require_the_original_programs_in_the_same_publication(
    tmp_path, monkeypatch, pair
):
    from tools.tracker import text
    from tools.tracker.sources.probes import observations

    key = "matrix/wgsl/old" if pair else PROBE
    prefix = "hlsl/wgsl" if pair else "hlsl/input/type"
    items = {f"runtime/{DEVICE}/{prefix}/{name}" for name in ("x", "y")}
    (batch,) = (m for m in observations(items) if m.startswith("batch/"))
    one = text.digest(f"runtime/{DEVICE}/{prefix}/y")

    def data(*features):
        row = measured(*features, pair=pair)
        return published(pairs=[row]) if pair else published(row)

    x, y = checked(name="x"), checked(name="y")
    for marker in (one, batch):
        old = original(key, marker)
        assert not publish(tmp_path, monkeypatch, data(x), old)
        assert not publish(tmp_path, monkeypatch, data(x, y, y.copy()), old)
        assert not publish(
            tmp_path, monkeypatch, data(x, y | {"validation_timeout": "dxc"}), old
        )
        assert publish(tmp_path, monkeypatch, data(y), old) == (
            {1} if marker == one else set()
        )
        assert publish(tmp_path, monkeypatch, data(x, y), old) == {1}


def test_spirv_checker_publication_covers_both_commands_only_on_the_matching_route(
    tmp_path, monkeypatch
):
    old = original(
        "pair-check/spirv-as", "validator/spirv-as/hlsl/spirv/type/matrix-resize"
    )
    result = feature_entry("matrix-resize", "supported", "type")
    pair = measured(result, pair=True) | {"target": "spirv", "validator": "spirv-val"}
    for change in (
        {"validator": "spirv-as"},
        {"source": "gles"},
        {"features": [result, result]},
    ):
        assert not publish(tmp_path, monkeypatch, published(pairs=[pair | change]), old)
    assert publish(tmp_path, monkeypatch, published(pairs=[pair]), old) == {1}
