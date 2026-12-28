"""The GitHub client issue reconciliation (:mod:`.issues`) applies its plans through."""

from __future__ import annotations

import json
import subprocess
import time

from .issues import LABEL, LIMITATION, Action, Issue, marker_key


class GitHubError(RuntimeError):
    pass


class GitHub:
    """The few REST calls reconciliation needs, through the ``gh`` command line, which reads ``GH_TOKEN``."""

    # GitHub asks clients to wait at least a second between requests that change something; its secondary rate
    # limit stops a run that closes or comments on many issues at once.
    PAUSE = 1.0

    def __init__(self, repository: str):
        self.repository = repository
        self._changed = -self.PAUSE

    def _api(self, method: str, path: str, payload: dict | None = None):
        if method != "GET":
            time.sleep(max(0.0, self._changed + self.PAUSE - time.monotonic()))
            self._changed = time.monotonic()
        command = ["gh", "api", "--method", method, f"repos/{self.repository}/{path}"]
        return self._gh(command, payload, f"{method} {path}")

    def _query(self, query: str, variables: dict) -> dict:
        """The ``data`` of a GraphQL query, which only reads."""
        payload = {"query": query, "variables": variables}
        found = self._gh(["gh", "api", "graphql"], payload, "graphql")
        return found["data"]

    @staticmethod
    def _gh(command: list[str], payload: dict | None, what: str):
        if payload is not None:
            command = [*command, "--input", "-"]
        done = subprocess.run(
            command,
            input=None if payload is None else json.dumps(payload),
            capture_output=True,
            text=True,
            check=False,
        )
        if done.returncode:
            raise GitHubError(f"gh api {what}: {done.stderr.strip()}")
        return json.loads(done.stdout) if done.stdout.strip() else None

    # The pull request or commit behind an issue's latest closing; REST issue events leave it out for pull requests.
    _CLOSER = """query($owner: String!, $name: String!, $number: Int!) {
  repository(owner: $owner, name: $name) {
    issue(number: $number) {
      timelineItems(last: 1, itemTypes: [CLOSED_EVENT]) {
        nodes { ... on ClosedEvent { closer {
          ... on PullRequest { mergeCommit { oid } }
          ... on Commit { oid }
        } } }
      }
    }
  }
}"""

    def closing_commit(self, number: int) -> str:
        """The commit that closed issue ``number`` last: the merge commit of the pull request that fixed it, or the
        commit whose message did; ``""`` when a person or a workflow closed it without one.
        """
        owner, name = self.repository.split("/", 1)
        data = self._query(
            self._CLOSER, {"owner": owner, "name": name, "number": number}
        )
        nodes = data["repository"]["issue"]["timelineItems"]["nodes"]
        closer = (nodes[-1].get("closer") if nodes else None) or {}
        return (closer.get("mergeCommit") or {}).get("oid") or closer.get("oid") or ""

    def contains(self, head: str, commit: str) -> bool:
        """Whether ``commit`` is ``head`` or one of its ancestors."""
        found = self._api("GET", f"compare/{commit}...{head}?per_page=1")
        return found["status"] in ("ahead", "identical")

    def managed(self) -> list[Issue]:
        """Every issue, open or closed, that has the ``coverage`` label and a marker.

        The list GitHub filters by label can leave out an issue created minutes ago, and a run that misses one files
        it again (#5320 to #5324 are one issue filed by five runs in a row). So the newest issues are read without a
        filter too.
        """
        found: dict[int, Issue] = {}
        page = 1
        while True:
            batch = self._api(
                "GET", f"issues?state=all&labels={LABEL}&per_page=100&page={page}"
            )
            found |= self._marked(batch)
            if len(batch) < 100:
                break
            page += 1
        newest = self._api(
            "GET", "issues?state=all&sort=created&direction=desc&per_page=100"
        )
        return list((found | self._marked(newest)).values())

    @staticmethod
    def _marked(items: list[dict]) -> dict[int, Issue]:
        return {
            item["number"]: Issue(
                item["number"],
                issue_key,
                item["state"],
                item["title"],
                item.get("body") or "",
                tuple(label["name"] for label in item["labels"]),
                item.get("state_reason") or "",
                unclaimed=(
                    (item.get("user") or {}).get("login") == "github-actions[bot]"
                    and item.get("assignees") == []
                    and not item.get("assignee")
                    and item.get("comments") == 0
                    and not item.get("locked")
                    and not (item.get("sub_issues_summary") or {}).get("total")
                ),
            )
            for item in items
            if (issue_key := marker_key(item.get("body")))
            and "pull_request" not in item
        }

    def _duplicate(self, action: Action) -> int | None:
        """Recheck both issues before linking the duplicate by the representative's database ID."""
        number, original = action.number, action.duplicate_of
        if not number or not original or number == original:
            raise GitHubError("A duplicate needs a distinct representative")
        target = self._api("GET", f"issues/{original}")
        copy = self._api("GET", f"issues/{number}")
        if target.get("number") != original or copy.get("number") != number:
            return None
        identifier = target.get("id")
        current = self._marked([target, copy])
        if type(identifier) is not int or identifier <= 0:
            raise GitHubError(f"Missing database ID for issue #{original}")
        for expected in (original, number):
            issue = current.get(expected)
            if (
                issue is None
                or issue.state != "open"
                or issue.key != action.key
                or LABEL not in issue.labels
                or LIMITATION in issue.labels
            ):
                return None
        duplicate = current[number]
        if (
            not duplicate.unclaimed
            or duplicate.title != action.title
            or duplicate.body != action.body
        ):
            return None
        self._api(
            "PATCH",
            f"issues/{number}",
            {
                "state": "closed",
                "state_reason": "duplicate",
                "duplicate_issue_id": identifier,
            },
        )
        # A failed PATCH must leave the copy eligible for another attempt.
        if action.comment:
            self._api("POST", f"issues/{number}/comments", {"body": action.comment})
        return number

    def apply(self, action: Action) -> int | None:
        """Carry out ``action``. A duplicate that changed after planning stays untouched."""
        if action.kind == "close" and action.reason == "duplicate":
            return self._duplicate(action)
        if action.kind == "create":
            created = self._api(
                "POST",
                "issues",
                {
                    "title": action.title,
                    "body": action.body,
                    "labels": list(action.labels),
                },
            )
            return created["number"]
        number = action.number
        if action.comment:
            self._api("POST", f"issues/{number}/comments", {"body": action.comment})
        update: dict = {"title": action.title, "body": action.body}
        if action.kind == "close":
            update |= {"state": "closed", "state_reason": action.reason}
        elif action.kind == "reopen":
            update |= {"state": "open"}
        self._api("PATCH", f"issues/{number}", update)
        if action.labels:
            self._api(
                "POST", f"issues/{number}/labels", {"labels": list(action.labels)}
            )
        return number
