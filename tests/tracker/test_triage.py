"""Labels from the issue forms, and ``/take`` and ``/drop``."""

from pathlib import Path

import pytest
import yaml

from tools.labels import load as load_labels
from tools.tracker import client, triage
from tools.tracker.model import MARKER

FORMS = Path(__file__).resolve().parents[2] / ".github" / "ISSUE_TEMPLATE"


class FakeGitHub(client.GitHub):
    PAUSE = 0.0

    def __init__(self, item):
        super().__init__("o/r")
        self.item = {"state": "open", "labels": [], "assignees": []} | item
        self.calls = []

    def _api(self, method, path, payload=None):
        if method == "GET":
            assert path == "issues/5"
            return self.item
        self.calls.append((method, path, payload))
        return {}


def test_the_forms_offer_the_languages_that_have_a_label():
    declared = {label.name for label in load_labels()}
    assert set(triage.LANGUAGES.values()) <= declared
    fields = {}
    for path in FORMS.glob("*_*.yml"):
        for field in yaml.safe_load(path.read_text(encoding="utf-8"))["body"]:
            label = field.get("attributes", {}).get("label")
            if label in triage.FIELDS:
                fields[label] = set(field["attributes"]["options"]) - {"Other"}
    assert fields == dict.fromkeys(triage.FIELDS, set(triage.LANGUAGES))


def test_a_new_issue_gets_the_labels_of_its_languages():
    body = (
        "### CrossTL version\n\n1.0\n\n### Source language\n\nGLSL ES (WebGL)\n\n"
        "### Target language\n\nMetal\n\n### Input\n\n```text\n### Source language\n\nMojo\n```\n"
    )
    assert triage.form_labels(body.replace("\n", "\r\n"))[:2] == [
        "backend:webgl",
        "backend:metal",
    ]
    assert triage.form_labels("### Languages\n\nHLSL, OpenCL C\n") == [
        "backend:hlsl",
        "backend:opencl",
    ]
    assert triage.form_labels(None) == []
    github = FakeGitHub({"body": body, "labels": [{"name": "backend:metal"}]})
    triage.label(github, 5)
    ((_, path, payload),) = github.calls
    assert path == "issues/5/labels"
    assert payload["labels"][0] == "backend:webgl"
    assert payload["labels"][-1] == "needs triage"


def test_an_issue_a_workflow_filed_or_a_maintainer_sorted_is_not_untriaged():
    filed = FakeGitHub({"body": MARKER.format("corpus/1")})
    assert triage.label(filed, 5) == []
    sorted_ = FakeGitHub({"body": "", "labels": [{"name": "priority:low"}]})
    assert triage.label(sorted_, 5) == []
    assert filed.calls == sorted_.calls == []


@pytest.mark.parametrize(
    "body,expected",
    [
        ("/take", "take"),
        ("I would like this one.\r\n/take\r\n", "take"),
        ("/drop  ", "drop"),
        ("please /take it", ""),
        ("/takeover", ""),
        (None, ""),
    ],
)
def test_a_command_is_a_line_of_its_own(body, expected):
    assert triage.command(body) == expected


def claim(item, body="/take", login="ada"):
    github = FakeGitHub(item)
    return triage.claim(github, 5, login, 77, body), github.calls


def test_taking_an_issue_assigns_it_and_dropping_gives_it_back():
    assert claim({}) == (
        "assigned",
        [
            ("POST", "issues/5/assignees", {"assignees": ["ada"]}),
            ("POST", "issues/comments/77/reactions", {"content": "+1"}),
        ],
    )
    held = {"assignees": [{"login": "ada"}]}
    done, calls = claim(held, "/drop")
    assert done == "dropped"
    assert calls[0] == ("DELETE", "issues/5/assignees", {"assignees": ["ada"]})


def test_an_issue_someone_has_is_not_taken_from_them():
    done, calls = claim({"assignees": [{"login": "grace"}]})
    assert done == "taken"
    ((_, path, payload),) = calls
    assert path == "issues/5/comments"
    assert "already assigned to grace" in payload["body"]
    # Named without an @, so asking does not notify them.
    assert "@grace" not in payload["body"]


@pytest.mark.parametrize(
    "item,body",
    [
        ({"state": "closed"}, "/take"),
        ({"pull_request": {}}, "/take"),
        ({"assignees": [{"login": "grace"}]}, "/drop"),
        ({"assignees": [{"login": "ada"}]}, "/take"),
        ({}, "nice"),
    ],
)
def test_other_comments_change_nothing(item, body):
    assert claim(item, body) == ("nothing", [])
