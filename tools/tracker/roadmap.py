"""The milestones and epics of ``.github/roadmap.yml``, and where each issue belongs among them."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .model import MARKER, Finding, Issue, Scan
from .sources import conformance, corpus, coverage, runs

CONFIG = Path(".github/roadmap.yml")
ROOT = "roadmap"
_FOOTER = (
    "\n\nNew here? Start with a"
    " [good first issue](https://github.com/{repository}/issues?q=is%3Aopen+label%3A%22good+first+issue%22+no%3Aassignee)"
    " or one that is marked"
    " [help wanted](https://github.com/{repository}/issues?q=is%3Aopen+label%3A%22help+wanted%22+no%3Aassignee),"
    " and say in a comment that you are taking it.\n\n"
    "_The title and description come from [`.github/roadmap.yml`]"
    "(https://github.com/{repository}/blob/main/.github/roadmap.yml); edits here are overwritten._\n"
)


def _unwrap(text: str) -> str:
    """``text`` with each paragraph on one line, because GitHub breaks an issue's lines where the source does."""
    return "\n\n".join(" ".join(part.split()) for part in text.strip().split("\n\n"))


@dataclass(frozen=True)
class Epic:
    key: str
    title: str
    body: str
    labels: tuple[str, ...]
    languages: tuple[str, ...] = ()

    @property
    def issue_key(self) -> str:
        return f"epic/{self.key}"


@dataclass(frozen=True)
class Roadmap:
    # Titles and descriptions, in order.
    milestones: tuple[tuple[str, str], ...]
    title: str
    body: str
    epics: tuple[Epic, ...]

    def epic_of(self, language: str) -> str:
        """The key of the epic issue that collects ``language``."""
        return next(
            (epic.issue_key for epic in self.epics if language in epic.languages), ROOT
        )

    def scan(self, repository: str) -> Scan:
        """The roadmap issue and its epics as findings."""
        footer = _FOOTER.format(repository=repository)

        def finding(
            key: str, title: str, body: str, labels: tuple[str, ...], parent=""
        ):
            return Finding(
                key,
                title,
                MARKER.format(key)
                + "\n"
                + body.replace("{repository}", repository)
                + footer,
                ("epic", *labels),
                parent=parent,
                structural=True,
            )

        steps = [
            f"{number}. [{title}](https://github.com/{repository}/milestones): {description}"
            for number, (title, description) in enumerate(self.milestones, 1)
        ]
        root = f"{self.body}\n\n### Milestones\n\n" + "\n".join(steps)
        findings = [finding(ROOT, self.title, root, ())]
        for epic in self.epics:
            labels = tuple(l for l in epic.labels if l.startswith("backend:"))
            findings.append(
                finding(epic.issue_key, epic.title, epic.body, labels, parent=ROOT)
            )
        return Scan("roadmap", findings)


def load(path: Path = CONFIG) -> Roadmap:
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    roadmap = Roadmap(
        tuple(
            (item["title"], " ".join(item["description"].split()))
            for item in data["milestones"]
        ),
        data["roadmap"]["title"],
        _unwrap(data["roadmap"]["body"]),
        tuple(
            Epic(
                item["key"],
                item["title"],
                _unwrap(item["body"]),
                tuple(item.get("labels", ())),
                tuple(item.get("languages", ())),
            )
            for item in data["epics"]
        ),
    )
    keys = [epic.key for epic in roadmap.epics]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{path.name}: two epics share a key")
    return roadmap


def _by_key(key: str, roadmap: Roadmap) -> tuple[tuple[str, ...], str] | None:
    """The parents to try and the milestone of an issue a workflow manages, from what its key says it measures."""
    kind, _, rest = key.partition("/")
    parts = rest.split("/")
    epic = roadmap.epic_of(parts[0])
    if kind in ("probe", "tracking"):
        return (epic,), coverage.ROWS
    if kind == "pair-check":
        return ("epic/quality",), coverage.MATRIX
    if kind in ("wrong", "refusal") and len(parts) > 2:
        return (f"tracking/{parts[0]}/{parts[1]}", epic), coverage.ROWS
    if kind == "pair" and len(parts) == 2:
        target = parts[1]
        return (f"matrix/{target}", roadmap.epic_of(target)), coverage.MATRIX
    if kind == "matrix":
        return ((f"matrix/{parts[0]}", epic) if len(parts) > 1 else (epic,)), (
            coverage.MATRIX
        )
    if kind == "construct":
        return (epic,), coverage.RESULTS
    if kind == "demo":
        return ("epic/projects",), runs.MILESTONE
    if kind == "corpus" and epic != ROOT:
        return (epic,), corpus.MILESTONE
    if key == "conformance":
        return ("epic/quality",), conformance.MILESTONE
    if kind == "latency":
        return ("epic/performance",), corpus.SPEED
    return None


def _by_labels(issue: Issue, roadmap: Roadmap) -> tuple[tuple[str, ...], str]:
    """The epic and milestone of an issue a person wrote; empty where its labels do not say."""
    epics = [epic for epic in roadmap.epics if set(epic.labels) & set(issue.labels)]
    parent = epics[0].issue_key if epics else ""
    labels = set(issue.labels)
    if parent == "epic/performance":
        milestone = corpus.SPEED
    elif parent in ("epic/quality", "epic/projects"):
        milestone = runs.MILESTONE
    elif "bug" in labels:
        milestone = conformance.MILESTONE
    elif parent and "enhancement" in labels:
        milestone = coverage.ROWS
    else:
        milestone = ""
    return (parent,) if parent else (), milestone


def places(
    issues: Iterable[Issue], roadmap: Roadmap
) -> dict[int, tuple[tuple[str, ...], str]]:
    """The parents to try and the milestone of each issue by number. Epics and questions have none."""
    found = {}
    for issue in issues:
        if (
            issue.key == ROOT
            or issue.key.startswith("epic/")
            or "question" in issue.labels
        ):
            continue
        found[issue.number] = _by_key(issue.key, roadmap) or _by_labels(issue, roadmap)
    return found
