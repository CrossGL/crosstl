"""Milestones, epics and where each issue belongs."""

from dataclasses import replace
from pathlib import Path

import pytest

from tools.labels import load as load_labels
from tools.tracker import engine, organise, roadmap
from tools.tracker.model import Issue
from tools.tracker.sources import conformance, corpus, coverage, fuzz, runs

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def plan():
    return roadmap.load(ROOT / roadmap.CONFIG)


def issue(number=1, key="", labels=(), **extra):
    return Issue(number, key, "open", "t", "b", tuple(labels), id=number * 10, **extra)


def place(plan, **extra):
    return roadmap.places([issue(**extra)], plan).get(1)


def test_every_name_the_roadmap_uses_exists(plan):
    labels = {label.name for label in load_labels()}
    assert {label for epic in plan.epics for label in epic.labels} <= labels
    titles = {title for title, _ in plan.milestones}
    assert titles == {
        coverage.ROWS,
        coverage.MATRIX,
        corpus.MILESTONE,
        corpus.SPEED,
        conformance.MILESTONE,
        fuzz.MILESTONE,
        runs.MILESTONE,
    }
    keys = {epic.issue_key for epic in plan.epics}
    assert {"epic/quality", "epic/performance"} <= keys


def test_every_language_and_backend_label_has_an_epic(plan):
    for language in coverage.runner.OUTPUT_BACKENDS:
        assert plan.epic_of(language) != roadmap.ROOT, language
    covered = {label for epic in plan.epics for label in epic.labels}
    backends = {l.name for l in load_labels() if l.name.startswith("backend:")}
    assert backends <= covered


@pytest.mark.parametrize(
    "key,parents,milestone",
    [
        ("probe/rust/validator", ("epic/rust",), "Every feature"),
        ("pair-check/metal", ("epic/quality",), "Every language pair"),
        ("demo/metal", ("epic/projects",), "Production ready"),
        ("tracking/webgl/output", ("epic/glsl",), "Every feature"),
        ("tracking/crossgl/ir", ("epic/crossgl",), "Every feature"),
        ("wrong/rust/input/1", ("tracking/rust/input", "epic/rust"), "Every feature"),
        ("pair/cuda/metal", ("matrix/metal", "epic/metal"), "Every language pair"),
        ("matrix/hlsl", ("epic/hlsl",), "Every language pair"),
        ("matrix/hlsl/1", ("matrix/hlsl", "epic/hlsl"), "Every language pair"),
        ("construct/mojo/inout-parameter", ("epic/mojo",), "Same results"),
        ("corpus/cuda", ("epic/cuda",), "Real programs"),
        ("conformance", ("epic/quality",), "Same results"),
    ],
)
def test_a_managed_issue_is_placed_by_its_key(plan, key, parents, milestone):
    assert place(plan, key=key, labels=("backend:crossgl",)) == (parents, milestone)


@pytest.mark.parametrize(
    "labels,parents,milestone",
    [
        (("bug", "backend:mojo", "area:codegen"), ("epic/mojo",), "Same results"),
        (("enhancement", "backend:webgl"), ("epic/glsl",), "Every feature"),
        (("bug", "area:ci", "backend:metal"), ("epic/quality",), "Production ready"),
        (("performance", "backend:metal"), ("epic/performance",), "Fast and small"),
        (("enhancement", "area:runtime"), ("epic/projects",), "Production ready"),
        (("bug",), (), "Same results"),
        ((), (), ""),
    ],
)
def test_an_issue_a_person_wrote_is_placed_by_its_labels(
    plan, labels, parents, milestone
):
    assert place(plan, labels=labels) == (parents, milestone)


def test_epics_and_questions_are_not_placed(plan):
    assert place(plan, key="epic/metal") is None
    assert place(plan, key="roadmap") is None
    assert place(plan, labels=("question", "backend:metal")) is None


class Repository:
    """An in-memory GitHub with milestones."""

    repository = "o/r"

    def __init__(self, issues):
        self.issues = list(issues)
        self.titles = {}

    def _change(self, number, **fields):
        self.issues = [
            replace(i, **fields) if i.number == number else i for i in self.issues
        ]

    def milestones(self):
        return self.titles

    def set_milestone(self, title, description):
        self.titles.setdefault(title, len(self.titles) + 1)

    def managed(self):
        return [i for i in self.issues if i.key]

    def open_issues(self):
        return [i for i in self.issues if i.state == "open"]

    def apply(self, action):
        number = action.number or max(i.number for i in self.issues) + 1
        self.issues = engine.applied(self.issues, [(action, number, number * 10)])
        return number, number * 10

    def place(self, number, milestone):
        self._change(number, milestone=milestone)

    def remove_label(self, number, name):
        (found,) = (i for i in self.issues if i.number == number)
        self._change(number, labels=tuple(l for l in found.labels if l != name))

    def link(self, parent, child):
        self._change(child // 10, has_parent=True)


def test_organising_fills_in_what_is_missing_once(plan):
    placed = issue(
        3, labels=("bug", "backend:metal"), milestone="Mine", has_parent=True
    )
    repository = Repository(
        [
            issue(1, labels=("bug", "backend:metal", "needs triage", "priority:low")),
            issue(2, labels=("backend:hip", "needs triage")),
            placed,
        ]
    )
    before = list(repository.issues)
    lines = []
    organise.organise(repository, plan, log=lines.append)
    assert repository.issues == before and lines

    organise.organise(repository, plan, apply=True, log=lambda line: None)
    state = {i.number: i for i in repository.issues}
    assert state[1].milestone == "Same results" and state[1].has_parent
    assert "needs triage" not in state[1].labels
    assert "needs triage" in state[2].labels
    assert state[3] == placed
    epics = [i for i in repository.issues if i.key.startswith("epic/")]
    assert len(epics) == len(plan.epics) and all(i.has_parent for i in epics)
    assert organise.organise(repository, plan, apply=True, log=lambda line: None) == 0
