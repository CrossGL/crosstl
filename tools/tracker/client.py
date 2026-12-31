"""The GitHub REST calls the tracker needs, through the ``gh`` command line."""

from __future__ import annotations

import re
import subprocess
import time
from pathlib import Path
from urllib.parse import quote

from tools.coverage.github import GitHub as CoverageGitHub
from tools.coverage.github import GitHubError

from .model import LABEL, Action, Issue, key_of

LABELS = (LABEL, "coverage", "epic")
# A read that fails in GitHub or on the way there is tried again after each of these waits, in seconds.
RETRIES = (2, 10, 30)
_TRANSIENT = re.compile(
    r"HTTP (?:429|5\d\d)|connection reset|stream error|timeout|EOF", re.IGNORECASE
)


def issue_from(item: dict) -> Issue:
    return Issue(
        item["number"],
        key_of(item.get("body")),
        item["state"],
        item["title"],
        item.get("body") or "",
        tuple(label["name"] for label in item["labels"]),
        item.get("state_reason") or "" if item["state"] == "closed" else "",
        item["id"],
        (item.get("milestone") or {}).get("title", ""),
        bool(item.get("parent_issue_url")),
        (item.get("sub_issues_summary") or {}).get("total", 0),
        unclaimed=(
            (item.get("user") or {}).get("login") == "github-actions[bot]"
            and item.get("assignees") == []
            and not item.get("assignee")
            and item.get("comments") == 0
            and not item.get("locked")
        ),
    )


class GitHub(CoverageGitHub):
    def __init__(self, repository: str):
        super().__init__(repository)
        self._milestones: dict[str, int] | None = None

    def _api(self, method: str, path: str, payload: dict | None = None):
        for wait in RETRIES if method == "GET" else ():
            try:
                return super()._api(method, path, payload)
            except GitHubError as error:
                if not _TRANSIENT.search(str(error)):
                    raise
                time.sleep(wait)
        return super()._api(method, path, payload)

    def current_coverage(self, commit: str, publication: str) -> bool:
        """Both branches must still identify the measurement we are about to use."""
        return all(
            self._api("GET", f"git/ref/heads/{name}")["object"]["sha"] == expected
            for name, expected in (("coverage", publication), ("main", commit))
        )

    def changed_paths(self, base: str, head: str) -> frozenset[str] | None:
        """Files changed since a measured ancestor, or None when the comparison may be truncated."""
        comparison = self._api("GET", f"compare/{base}...{head}?per_page=1")
        if (
            comparison["status"] != "ahead"
            or comparison["merge_base_commit"]["sha"] != base
        ):
            raise GitHubError(
                "The measured commit is not an ancestor of the current checkout"
            )
        entries = comparison["files"]
        if not isinstance(entries, list):
            raise GitHubError("Missing changed files in the commit comparison")
        # GitHub returns at most 300 changed files, all on the first page.
        if len(entries) >= 300:
            return None
        paths = set()
        for entry in entries:
            paths.add(entry["filename"])
            if entry["status"] == "renamed":
                paths.add(entry["previous_filename"])
        if not all(isinstance(path, str) and path for path in paths):
            raise GitHubError("Invalid path in the commit comparison")
        return frozenset(paths)

    def pages(self, path: str, limit: int = 0) -> list[dict]:
        """Every item of a list endpoint, or those of its first ``limit`` pages."""
        items: list[dict] = []
        page = 1
        while True:
            joiner = "&" if "?" in path else "?"
            batch = self._api("GET", f"{path}{joiner}per_page=100&page={page}")
            items += batch
            if len(batch) < 100 or page == limit:
                return items
            page += 1

    def managed(self) -> list[Issue]:
        """Every issue with a marker, open or closed.

        GitHub's list filtered by label can miss an issue for some time after its creation, so the newest issues are
        read without a filter as well.
        """
        found: dict[int, Issue] = {}
        batches = [self.pages(f"issues?state=all&labels={name}") for name in LABELS]
        batches.append(self.pages("issues?state=all&sort=created&direction=desc", 2))
        for item in (item for batch in batches for item in batch):
            if "pull_request" not in item and key_of(item.get("body")):
                found[item["number"]] = issue_from(item)
        return list(found.values())

    def open_issues(self) -> list[Issue]:
        return [
            issue_from(item)
            for item in self.pages("issues?state=open")
            if "pull_request" not in item
        ]

    def milestones(self) -> dict[str, int]:
        if self._milestones is None:
            self._milestones = {
                item["title"]: item["number"]
                for item in self.pages("milestones?state=all")
            }
        return self._milestones

    def set_milestone(self, title: str, description: str) -> None:
        """Create the milestone, or give the existing one this description."""
        number = self.milestones().get(title)
        payload = {"title": title, "description": description}
        if number is None:
            created = self._api("POST", "milestones", payload)
            self.milestones()[title] = created["number"]
        else:
            self._api("PATCH", f"milestones/{number}", payload)

    def apply(self, action: Action) -> tuple[int, int]:
        """Carry out ``action``; returns the issue's number and database id."""
        fields: dict = {}
        if action.milestone:
            number = self.milestones().get(action.milestone)
            if number is not None:
                fields["milestone"] = number
        if action.kind == "create":
            created = self._api(
                "POST",
                "issues",
                {
                    "title": action.title,
                    "body": action.body,
                    "labels": list(action.labels),
                    **fields,
                },
            )
            return created["number"], created["id"]
        duplicate = action.kind == "close" and action.reason == "duplicate"
        if duplicate:
            if not action.duplicate_of or not action.duplicate_of[1]:
                raise ValueError("A duplicate needs the original issue ID")
            fields["duplicate_issue_id"] = action.duplicate_of[1]
        if action.comment and not duplicate:
            self._api(
                "POST",
                f"issues/{action.number}/comments",
                {"body": action.comment},
            )
        if action.kind == "close":
            fields |= {"state": "closed", "state_reason": action.reason}
        elif action.kind == "reopen":
            fields["state"] = "open"
        if action.kind in ("edit", "reopen"):
            if action.title:
                fields["title"] = action.title
            if action.body:
                fields["body"] = action.body
        if fields:
            self._api("PATCH", f"issues/{action.number}", fields)
        # A failed duplicate close must leave the report eligible for another attempt.
        if duplicate and action.comment:
            self.comment(action.number, action.comment)
        if action.labels:
            self._api(
                "POST",
                f"issues/{action.number}/labels",
                {"labels": list(action.labels)},
            )
        return action.number, 0

    def place(self, number: int, milestone: str) -> None:
        self._api(
            "PATCH", f"issues/{number}", {"milestone": self.milestones()[milestone]}
        )

    def add_labels(self, number: int, names: list[str]) -> None:
        self._api("POST", f"issues/{number}/labels", {"labels": names})

    def remove_label(self, number: int, name: str) -> None:
        self._api("DELETE", f"issues/{number}/labels/{quote(name, safe='')}")

    def issue(self, number: int) -> dict:
        return self._api("GET", f"issues/{number}")

    def assign(self, number: int, login: str) -> None:
        self._api("POST", f"issues/{number}/assignees", {"assignees": [login]})

    def unassign(self, number: int, login: str) -> None:
        self._api("DELETE", f"issues/{number}/assignees", {"assignees": [login]})

    def comments(self, number: int) -> list[dict]:
        return self.pages(f"issues/{number}/comments")

    def comment(self, number: int, body: str) -> None:
        self._api("POST", f"issues/{number}/comments", {"body": body})

    def react(self, comment: int, content: str) -> None:
        self._api("POST", f"issues/comments/{comment}/reactions", {"content": content})

    def link(self, parent: int, child: int) -> None:
        """Make the issue with database id ``child`` a sub-issue of issue ``parent``."""
        self._api("POST", f"issues/{parent}/sub_issues", {"sub_issue_id": child})

    def scheduled_runs(self, workflow: str, count: int) -> list[dict]:
        """The newest completed scheduled runs of ``workflow`` on main."""
        return self.completed_runs(workflow, "schedule", count)

    def completed_runs(self, workflow: str, event: str, count: int) -> list[dict]:
        """Filter by event on the server so frequent pushes cannot hide a scheduled run."""
        found = self._api(
            "GET",
            f"actions/workflows/{workflow}/runs?event={event}&branch=main&status=completed&per_page={count}",
        )
        return found["workflow_runs"]

    def download(self, run: int, pattern: str, folder: Path) -> bool:
        """Download all matching artifacts. The error output can contain signed URLs."""
        result = subprocess.run(
            [
                "gh",
                "run",
                "download",
                str(run),
                "--repo",
                self.repository,
                "--pattern",
                pattern,
                "--dir",
                str(folder),
            ],
            capture_output=True,
            check=False,
        )
        return result.returncode == 0

    def jobs(self, run: int) -> list[dict]:
        """Read a complete job list before deciding whether a scheduled failure has recovered."""
        return self._jobs(run, active=False)

    def active_schedule(
        self, workflow: str, latest: int
    ) -> tuple[dict, list[dict]] | None:
        """Look at the next schedule for ordering only. Discard a cancelled or superseded read."""
        path = (
            f"actions/workflows/{workflow}/runs?event=schedule&branch=main&per_page=2"
        )

        def current():
            runs = self._api("GET", path)["workflow_runs"]
            if (
                len(runs) != 2
                or runs[1]["id"] != latest
                or runs[1].get("run_attempt") != 1
                or runs[1].get("status") != "completed"
                or runs[1].get("conclusion") != "failure"
            ):
                return None
            run = runs[0]
            if (
                type(run["id"]) is int
                and run["id"] > latest
                and run.get("status") in ("queued", "in_progress")
                and run["conclusion"] is None
                and run.get("run_attempt") == 1
            ):
                return run
            return None

        run = current()
        if not run:
            return None
        jobs = self._jobs(run["id"], active=True)
        again = current()
        if again and again["id"] == run["id"] and again["head_sha"] == run["head_sha"]:
            return again, jobs
        return None

    def _jobs(self, run: int, *, active: bool) -> list[dict]:
        jobs: dict[int, dict] = {}
        expected = None
        page = 1
        while True:
            if active and page > 20:
                raise GitHubError(f"Run {run} exceeds the optional ordering budget")
            # A hundred jobs with their steps can exceed a megabyte.
            found = self._api(
                "GET",
                f"actions/runs/{run}/jobs?filter=latest&per_page=50&page={page}",
            )
            if not isinstance(found, dict):
                raise GitHubError(f"Missing job list for run {run}")
            count = found.get("total_count")
            batch = found.get("jobs")
            if (
                type(count) is not int
                or count < 0
                or not isinstance(batch, list)
                or (expected is not None and count != expected)
            ):
                raise GitHubError(f"Invalid or changing job count for run {run}")
            if active and count > 1000:
                raise GitHubError(f"Run {run} exceeds the optional ordering budget")
            expected = count
            for job in batch:
                if not isinstance(job, dict) or not job.get("name"):
                    raise GitHubError(f"Invalid job in run {run}")
                number = job.get("id")
                # A rerun can start between page requests. Job names can repeat, but IDs cannot.
                finished = job.get("status") == "completed" and job.get("conclusion")
                if (
                    type(number) is not int
                    or number < 1
                    or number in jobs
                    or job.get("run_id", run) != run
                    or not (active or finished)
                ):
                    raise GitHubError(f"Duplicate or incomplete job in run {run}")
                jobs[number] = job
            if len(jobs) == expected:
                return list(jobs.values())
            if not batch or len(jobs) > expected:
                raise GitHubError(f"Inconsistent job list for run {run}")
            page += 1
