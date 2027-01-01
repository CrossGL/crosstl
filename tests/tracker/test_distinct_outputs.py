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
