"""Make the repository's labels match ``.github/labels.yml``, and label new pull requests by path.

``python -m tools.labels`` prints the changes; ``--apply`` makes them. Labels missing from the file are deleted,
which removes them from their issues, so ``renamed-from`` lists the old names whose issues should keep the label.
GitHub compares label names without regard to case, and so does this module.

``--pull-requests`` instead labels every open pull request that has no labels with the labels whose ``paths``
match one of its files. It reads file names through the API and never fetches a pull request's code.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from urllib.parse import quote

import yaml

CONFIG = Path(__file__).resolve().parents[1] / ".github" / "labels.yml"
COLOR = re.compile(r"^[0-9a-f]{6}$")
# A short file would delete most labels on the next push; refuse it rather than trust it.
MINIMUM = 10
# A read that fails in GitHub or on the way there is tried again after each of these waits, in seconds.
RETRIES = (2, 10, 30)
_TRANSIENT = re.compile(
    r"HTTP (?:429|5\d\d)|connection reset|stream error|timeout|EOF", re.IGNORECASE
)


@dataclass(frozen=True)
class Label:
    name: str
    color: str
    description: str = ""
    renamed_from: tuple[str, ...] = ()
    # fnmatch patterns over lower-cased repository paths; a pull request that changes a match gets the label.
    paths: tuple[str, ...] = ()


@dataclass(frozen=True)
class Change:
    """``create``, ``update`` (name, color or description) or ``delete`` one label, or ``merge`` an old label
    into an existing one by adding the new label to its issues and deleting the old one.
    """

    kind: str
    name: str
    label: Label | None = None

    def describe(self) -> str:
        if self.kind == "create":
            return f"create {self.label.name!r}"
        if self.kind == "delete":
            return f"delete {self.name!r}"
        if self.kind == "merge":
            return f"merge {self.name!r} into {self.label.name!r}"
        if self.name != self.label.name:
            return f"rename {self.name!r} to {self.label.name!r}"
        return f"update {self.name!r}"


def load(path: Path = CONFIG) -> list[Label]:
    labels = []
    seen: set[str] = set()
    for entry in yaml.safe_load(path.read_text(encoding="utf-8")):
        label = Label(
            str(entry["name"]),
            str(entry["color"]).lower(),
            str(entry.get("description", "")),
            tuple(str(old) for old in entry.get("renamed-from", ())),
            tuple(str(pattern) for pattern in entry.get("paths", ())),
        )
        if not COLOR.match(label.color):
            raise ValueError(
                f"{label.name}: color {label.color!r} is not six hex digits"
            )
        if len(label.description) > 100:
            raise ValueError(
                f"{label.name}: GitHub allows 100 characters of description"
            )
        for pattern in label.paths:
            if pattern != pattern.lower():
                raise ValueError(
                    f"{label.name}: path {pattern!r} would never match a lower-cased path"
                )
        for name in (label.name, *label.renamed_from):
            if name.lower() in seen:
                raise ValueError(f"{name!r} appears twice in {path.name}")
            seen.add(name.lower())
        labels.append(label)
    if len(labels) < MINIMUM:
        raise ValueError(
            f"{path.name} lists {len(labels)} labels; expected at least {MINIMUM}"
        )
    return labels


def plan(wanted: Iterable[Label], existing: Iterable[Label]) -> list[Change]:
    """The changes that turn ``existing`` into ``wanted``: creations and edits in file order, then deletions."""
    current = {label.name.lower(): label for label in existing}
    changes: list[Change] = []
    for label in wanted:
        old = current.pop(label.name.lower(), None)
        renamed = [
            current.pop(name.lower())
            for name in label.renamed_from
            if name.lower() in current
        ]
        if old is None and renamed:
            old = renamed.pop(0)
        if old is None:
            changes.append(Change("create", label.name, label))
        elif (old.name, old.color, old.description) != (
            label.name,
            label.color,
            label.description,
        ):
            changes.append(Change("update", old.name, label))
        changes.extend(Change("merge", alias.name, label) for alias in renamed)
    changes.extend(
        Change("delete", name)
        for name in sorted(label.name for label in current.values())
    )
    return changes


def labels_for(files: Iterable[str], labels: Iterable[Label]) -> list[str]:
    """The names, in file order, of the labels with a ``paths`` pattern that matches one of ``files``."""
    files = [name.lower() for name in files]
    return [
        label.name
        for label in labels
        if any(fnmatchcase(name, pattern) for name in files for pattern in label.paths)
    ]


class GitHubError(RuntimeError):
    pass


class GitHub:
    """Label calls through the ``gh`` command line, which reads ``GH_TOKEN``."""

    def __init__(
        self,
        repository: str,
        run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    ):
        self.repository = repository
        self._run = run

    def _api(self, method: str, path: str, payload: dict | None = None):
        command = ["gh", "api", "--method", method, f"repos/{self.repository}/{path}"]
        if payload is not None:
            command += ["--input", "-"]
        waits = iter(RETRIES if method == "GET" else ())
        while True:
            done = self._run(
                command,
                input=None if payload is None else json.dumps(payload),
                capture_output=True,
                text=True,
                check=False,
            )
            if not done.returncode:
                return json.loads(done.stdout) if done.stdout.strip() else None
            wait = next(waits, None) if _TRANSIENT.search(done.stderr) else None
            if wait is None:
                raise GitHubError(f"gh api {method} {path}: {done.stderr.strip()}")
            time.sleep(wait)

    def _pages(self, path: str) -> list[dict]:
        items: list[dict] = []
        page = 1
        while True:
            batch = self._api(
                "GET", f"{path}{'&' if '?' in path else '?'}per_page=100&page={page}"
            )
            items += batch
            if len(batch) < 100:
                return items
            page += 1

    def labels(self) -> list[Label]:
        return [
            Label(item["name"], item["color"].lower(), item.get("description") or "")
            for item in self._pages("labels")
        ]

    def unlabelled_pull_requests(self) -> list[int]:
        return [
            item["number"]
            for item in self._pages("pulls?state=open")
            if not item["labels"]
        ]

    def pull_request_files(self, number: int) -> list[str]:
        """The paths a pull request changes, with the old path of each rename."""
        files = []
        for item in self._pages(f"pulls/{number}/files"):
            files.append(item["filename"])
            if item.get("previous_filename"):
                files.append(item["previous_filename"])
        return files

    def add_labels(self, number: int, names: list[str]) -> None:
        self._api("POST", f"issues/{number}/labels", {"labels": names})

    def apply(self, change: Change) -> None:
        label = change.label
        if change.kind == "create":
            self._api(
                "POST",
                "labels",
                {
                    "name": label.name,
                    "color": label.color,
                    "description": label.description,
                },
            )
        elif change.kind == "update":
            self._api(
                "PATCH",
                f"labels/{quote(change.name, safe='')}",
                {
                    "new_name": label.name,
                    "color": label.color,
                    "description": label.description,
                },
            )
        else:
            if change.kind == "merge":
                for issue in self._pages(
                    f"issues?state=all&labels={quote(change.name, safe='')}"
                ):
                    self._api(
                        "POST",
                        f"issues/{issue['number']}/labels",
                        {"labels": [label.name]},
                    )
            self._api("DELETE", f"labels/{quote(change.name, safe='')}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tools.labels", description=__doc__.splitlines()[0]
    )
    parser.add_argument(
        "--repo", default="CrossGL/crosstl", help="owner/name (default: %(default)s)"
    )
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument(
        "--apply", action="store_true", help="make the changes instead of printing them"
    )
    parser.add_argument(
        "--pull-requests",
        action="store_true",
        help="label open pull requests that have no labels from the paths they change",
    )
    args = parser.parse_args(argv)

    github = GitHub(args.repo)
    if args.pull_requests:
        return label_pull_requests(github, load(args.config), args.apply)
    changes = plan(load(args.config), github.labels())
    for change in changes:
        print(("" if args.apply else "would ") + change.describe())
        if args.apply:
            github.apply(change)
    print(
        f"{len(changes)} label change{'' if len(changes) == 1 else 's'}{'' if args.apply else ' planned'}"
    )
    return 0


def label_pull_requests(github: GitHub, labels: list[Label], apply: bool) -> int:
    """Label every pull request whose files GitHub lists; the exit code is 1 if it refused to list some."""
    count = failed = 0
    for number in github.unlabelled_pull_requests():
        try:
            files = github.pull_request_files(number)
        except GitHubError as error:
            # GitHub can fail for one pull request only, and the others still need their labels.
            print(f"cannot read #{number}: {error}", file=sys.stderr)
            failed += 1
            continue
        names = labels_for(files, labels)
        if not names:
            continue
        print(f"{'' if apply else 'would '}label #{number}: {', '.join(names)}")
        if apply:
            github.add_labels(number, names)
        count += 1
    print(
        f"{count} pull request{'' if count == 1 else 's'} {'labelled' if apply else 'to label'}"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
