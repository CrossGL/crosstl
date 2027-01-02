"""A row and a matrix cell can fail the same comparison with different words."""

import pytest

from tests.coverage.issue_cases import backend_row, coverage_report, feature_entry
from tools.coverage import execution
from tools.tracker import engine
from tools.tracker.model import items_of
from tools.tracker.sources import coverage

DEVICE = "vulkan-lavapipe"
NAME = "subgroup-size"
EXPECTED = "0x411187f6"
ROW_WORD = "0x412187f6"
CELL_WORD = "0x40e30fec"


def _detail(word, checked=False):
    reference = "the exact checked result is" if checked else "the native probe writes"
    suffix = "'s exact checked result" if checked else ""
    return (
        f"on {DEVICE} as SPIR-V from glslangValidator, the translation {execution.DIVERGED}{suffix}\n"
        f"64 output words differ. The first, word 0, is {word}; {reference} {EXPECTED}."
    )


def _row(direction, detail):
    feature = feature_entry(NAME, "wrong" if detail else "supported", "compute", detail)
    if direction == "output":
        feature["semantic"] = f"construct:compute/{NAME}"
    feature["runtime"] = DEVICE
    row = backend_row("glsl" if direction == "input" else "gles", direction, [feature])
    return dict(row, executes=True, executed=1, runtime=DEVICE, executions={DEVICE: 1})


def _report(direct, translated, direction="input"):
    doc = coverage_report(_row(direction, direct))
    if direction == "output":
        doc["backends"].append(_row("input", ""))
    cell = _row("input", translated)
    del cell["language"], cell["direction"]
    doc["pairs"] = [dict(cell, source="glsl", target="gles")]
    return doc


@pytest.mark.parametrize("direction", ["input", "output"])
@pytest.mark.parametrize("checked", [False, True])
def test_different_outputs_keep_the_measured_matrix_issue(direction, checked):
    # These are the first words from GLSL and GLSL to ES with +1 and -2 injected, respectively.
    row = _detail(ROW_WORD, checked)
    cell = _detail(CELL_WORD, checked)
    assert not coverage.own_gaps(_report(cell, cell, direction))
    scan = coverage.matrix(_report(row, cell, direction), "o/r")
    (finding,) = (f for f in scan.findings if not f.structural)
    assert finding.direct_evidence and "priority:high" in finding.labels
    assert items_of(finding.body) == {f"runtime/{DEVICE}/glsl/gles/{NAME}"}
    assert cell in finding.body and ROW_WORD not in finding.body
    assert (
        scan.findings == coverage.matrix(_report("", cell, direction), "o/r").findings
    )


def test_one_matching_row_still_accounts_for_the_failure():
    doc = _report(_detail(ROW_WORD), _detail(CELL_WORD))
    assert coverage.own_gaps(doc)
    doc["backends"].append(_row("output", _detail(CELL_WORD)))
    assert not coverage.own_gaps(doc)


@pytest.mark.parametrize("entry", ["backends", "pairs"])
@pytest.mark.parametrize("damage", ["counts", "unrun", "device", "timeout"])
def test_an_unconfirmed_runtime_cannot_split_the_report(entry, damage):
    doc = _report(_detail(ROW_WORD), _detail(CELL_WORD))
    row = doc[entry][0]
    feature = row["features"][0]
    if damage == "counts":
        row["executions"][DEVICE] = 0
    elif damage == "unrun":
        feature["unrun"] = [f"on {DEVICE}, timed out"]
    elif damage == "device":
        row.update(executions={"d3d12-warp": 1}, runtime="d3d12-warp")
        feature["runtime"] = "d3d12-warp"
    else:
        feature["runtime_failures"] = {DEVICE: "timeout"}
    assert not coverage.own_gaps(doc)


@pytest.mark.parametrize(
    "before, after",
    [
        (EXPECTED, "0x411187f7"),
        ("word 0", "word 1"),
        (CELL_WORD, EXPECTED),
        ("64 output", "0 output"),
        ("writes", "would write"),
        ("writes", "writes\n"),
    ],
)
def test_readbacks_must_compare_the_same_word_and_reference(before, after):
    cell = _detail(CELL_WORD).replace(before, after)
    assert not coverage.own_gaps(_report(_detail(ROW_WORD), cell))


def test_only_a_measured_pass_closes_the_separate_report():
    row, cell = _detail(ROW_WORD), _detail(CELL_WORD)
    scan = coverage.matrix(_report(row, cell), "o/r")
    (finding,) = (f for f in scan.findings if not f.structural)
    actions, deferred = engine.plan([scan], [])
    assert not deferred
    state = engine.applied([], [(action, i, i) for i, action in enumerate(actions, 1)])
    assert engine.plan([scan], state) == ([], 0)
    # Missing data and an identical row failure both fail to establish a fix.
    missing = _report(row, "")
    missing["pairs"][0].pop("executions")
    for doc in [missing, _report(row, row)]:
        changes, _ = engine.plan([coverage.matrix(doc, "o/r")], state)
        assert not any(a.kind == "close" and a.key == finding.key for a in changes)
    changes, _ = engine.plan([coverage.matrix(_report(row, ""), "o/r")], state)
    assert any(a.kind == "close" and a.key == finding.key for a in changes)


def test_a_second_device_can_confirm_a_distinct_failure_but_counts_alone_cannot():
    alternate = (
        _detail(ROW_WORD)
        .replace(DEVICE, "d3d12-warp")
        .replace(" as SPIR-V from glslangValidator", "")
    )
    doc = _report(alternate, _detail(CELL_WORD))
    row = doc["backends"][0]
    original = row["features"][0]
    original["runtime"] = row["runtime"] = f"d3d12-warp, {DEVICE}"
    row["executions"]["d3d12-warp"] = 1
    verdicts = {"d3d12-warp": alternate, DEVICE: _detail(ROW_WORD)}
    original["runtime_verdicts"] = verdicts
    assert coverage.own_gaps(doc)
    verdicts[DEVICE] = _detail(CELL_WORD).replace("64 output", "1 output")
    assert not coverage.own_gaps(doc)


def _depth_detail(target, value, original="a"):
    return (
        f"on {DEVICE} as SPIR-V from glslangValidator, the translation {execution.DIVERGED}\n"
        "4 output words differ. The first, word 64, is 0x3ec00000; the native probe writes 0x3f800000.\n"
        f"Vulkan depth comparison glsl to {target} discard (reference {original * 64}, result {value * 64})."
    )


def _depth_report(direct, paired):
    doc = _report(direct, paired)
    for cell in [*doc["backends"], *doc["pairs"]]:
        cell["features"][0].update(name="discard", category="control-flow")
    return doc


def test_equal_first_depth_words_can_hide_an_independent_translation_failure():
    # The original shader and every color match. The wrong D32 words are
    # 64, 65, 68, 69 for GLSL and 64, 68, 72, 76 for the ES translation.
    row = _depth_detail("glsl", "b")
    cell = _depth_detail("gles", "c")
    assert row.splitlines()[:2] == cell.splitlines()[:2]
    different_first = cell.replace("4 output", "3 output").replace("word 64", "word 68")
    assert coverage.own_gaps(_depth_report(row, different_first))
    assert not coverage.own_gaps(
        _depth_report(row.rpartition("\n")[0], different_first)
    )
    scan = coverage.matrix(_depth_report(row, cell), "o/r")
    (finding,) = (f for f in scan.findings if not f.structural)
    assert finding.direct_evidence
    assert items_of(finding.body) == {f"runtime/{DEVICE}/glsl/gles/discard"}
    assert cell in finding.body and row not in finding.body
    actions, deferred = engine.plan([scan], [])
    assert not deferred
    state = engine.applied([], [(a, i, i) for i, a in enumerate(actions, 1)])
    assert engine.plan([scan], state) == ([], 0)
    for other in (_depth_detail("gles", "b"), cell.splitlines()[0], cell[:-1]):
        current = coverage.matrix(_depth_report(row, other), "o/r")
        assert not any(
            a.key == finding.key and a.kind == "close"
            for a in engine.plan([current], state)[0]
        )
    healthy = coverage.matrix(_depth_report(row, ""), "o/r")
    assert any(
        a.key == finding.key and a.kind == "close"
        for a in engine.plan([healthy], state)[0]
    )


def test_an_unverified_or_matching_depth_readback_still_shares_the_report():
    direct = _depth_detail("glsl", "b")
    paired = _depth_detail("gles", "c")
    legacy = direct.rpartition("\n")[0]
    for row, cell in (
        (direct, _depth_detail("gles", "b")),
        (direct, _depth_detail("gles", "c", "d")),
        (direct, legacy),
        (legacy, paired),
        (legacy, legacy),
        (direct, paired.replace("c" * 64, "")),
        (direct.replace("a" * 64, ""), paired),
        (direct, paired.replace("to gles", "to glsl")),
        (direct, paired.replace("glsl to", "hlsl to")),
        (direct, paired.replace("discard", "fragment-depth")),
        (direct, paired.replace("word 64", "word 63")),
        (direct, paired.replace("4 output", "17 output")),
        (direct, paired[:-1]),
        (direct, paired + "\nmore"),
    ):
        assert not coverage.own_gaps(_depth_report(row, cell))
    unsupported = _depth_report(direct, _depth_detail("webgl", "c"))
    unsupported["pairs"][0]["target"] = "webgl"
    assert not coverage.own_gaps(unsupported)
    other_tool = _depth_report(
        *(d.replace("glslangValidator", "dxc") for d in (direct, paired))
    )
    assert not coverage.own_gaps(other_tool)
    wrong_profile = _depth_report(direct, paired)
    for item in [*wrong_profile["backends"], *wrong_profile["pairs"]]:
        item["features"][0]["category"] = "function"
    assert not coverage.own_gaps(wrong_profile)
