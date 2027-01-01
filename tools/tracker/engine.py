"""Compare findings with the issues on GitHub and carry out the difference.

:func:`plan` is pure, so a dry run prints what an applied run would do. An issue closed by a person as not planned, or
one with the ``limitation`` label, is a decision and is never reopened. Issues are closed, never deleted.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Callable, Iterable
from dataclasses import replace

from . import text
from .client import GitHub, issue_from
from .model import (
    INVITATIONS,
    LABEL,
    LIMITATION,
    MARKER,
    TRIAGE,
    Action,
    Finding,
    Issue,
    Scan,
    items_marker,
    items_of,
)

# New issues per run. The rest wait for the next run, highest impact first, so watchers are not flooded.
NEW_ISSUES = 25
# The workflow includes this preview and the issue changes in one job summary.
_PREVIEW_LIMIT = 200
# GitHub allows 100 sub-issues for one parent.
CHILDREN = 100
_PRIORITY = {"priority:high": 0, "priority:medium": 1, "priority:low": 2}
_DECIDED = ("not_planned", "duplicate")


def _preference(issue: Issue) -> tuple[int, int]:
    if issue.state == "open":
        return (0, issue.number)
    return (2 if issue.reason in _DECIDED else 1, issue.number)


def by_key(issues: Iterable[Issue]) -> tuple[dict[str, Issue], list[Issue]]:
    """The issue that stands for each key, and the open issues that repeat one.

    An open issue comes before a closed one, and an older one before a newer one. GitHub's issue list can lag behind
    a creation, so two runs close together can file the same key twice.
    """
    chosen: dict[str, Issue] = {}
    copies = []
    for issue in sorted((i for i in issues if i.key), key=_preference):
        if issue.key not in chosen:
            chosen[issue.key] = issue
        elif issue.state == "open":
            copies.append(issue)
    return chosen, copies


def settled(issue: Issue) -> bool:
    """Whether a person has decided that the closed ``issue`` stays closed."""
    return issue.state == "closed" and (
        issue.reason in _DECIDED or LIMITATION in issue.labels
    )


def _maintained(label: str) -> bool:
    return not label.startswith(TRIAGE) and label not in INVITATIONS


def _matches_report(issue: Issue, expected: Finding | Issue) -> bool:
    if issue.title != expected.title:
        return False
    existing, desired = issue.body.strip(), expected.body.strip()
    if existing == desired:
        return True
    # Rechecking an issue before retiring a duplicate still requires its exact body.
    if isinstance(expected, Finding) and issue.key.startswith("run/"):
        from .sources.runs import same_failure

        return same_failure(existing, desired)
    return False


def _ensure(finding: Finding, issue: Issue) -> Action | None:
    """The action that brings ``issue`` in line with ``finding``, or None when it already is."""
    if settled(issue):
        return None
    missing = tuple(
        label
        for label in finding.labels
        if _maintained(label) and label not in issue.labels
    )
    milestone = "" if issue.milestone else finding.milestone
    if issue.state == "closed":
        return Action(
            "reopen",
            finding.key,
            issue.number,
            finding.title,
            finding.body,
            missing,
            milestone,
            "This was measured again, so the issue is reopened.",
        )
    if _matches_report(issue, finding) and not missing and not milestone:
        return None
    return Action(
        "edit",
        finding.key,
        issue.number,
        finding.title,
        finding.body,
        missing,
        milestone,
    )


def _rank(finding: Finding) -> tuple:
    priority = min((_PRIORITY.get(label, 3) for label in finding.labels), default=3)
    return (
        not finding.structural,
        priority,
        not finding.direct_evidence,
        -finding.weight,
        finding.order_prefix or finding.key,
        finding.key,
    )


def _retain(finding: Finding, missing: frozenset[str]) -> Finding | None:
    """Show fresh failures without forgetting earlier failures a partial run could not check."""
    if not missing:
        return finding
    current = items_of(finding.body)
    pending = missing - current
    if pending and finding.key in ("probe/rust/validator", "pair-check/spirv-val"):
        # A repeated outage can now supply the profile the earlier marker lacked.
        # Retain distinct profiles, without listing the same missing checker twice.
        pending -= {
            "validator/spirv-val/" + item.split("/", 2)[2]
            for item in current
            if item.startswith("validator/spirv-val:")
        }
    if not pending:
        return finding
    marker = items_marker(current)
    combined = items_marker(current | pending)
    names = dict(finding.pending_names)
    lines = [
        combined,
        "These earlier failures still need a result from another run.",
        "",
        *text.bullets(
            (text.code(text.short(names.get(item, item))) for item in sorted(pending)),
            10,
        ),
        "",
    ]
    note = "\n".join(lines)
    body = finding.body
    if marker in body:
        body = body.replace(marker, note, 1)
    else:
        body = note + "\n" + body
    if len(body) > text.BODY_LIMIT:
        # The marker and the earlier measurements must survive an update even if the sample table grows.
        head, _, rest = body.partition(combined)
        omitted = (
            "\n\nSome examples are omitted to keep the full measurement history.\n\n"
        )
        room = text.BODY_LIMIT - len(head) - len(combined) - len(omitted)
        if room < 1_000:
            warnings.warn(
                f"Keeping {finding.key} unchanged because its evidence is too large"
            )
            return None
        # Reproductions and the contribution instructions normally follow the list of programs.
        tail = rest[rest.rfind("\n### Reproduce") :]
        if len(tail) <= 1 or len(tail) > room // 2:
            tail = rest[-min(3_500, room // 2) :].partition("\n")[2]
        sample = rest[: room - len(tail)].rsplit("\n", 1)[0]
        body = head + combined + sample + omitted + tail
    return replace(finding, body=body)


def _issue_items(issue: Issue) -> frozenset[str]:
    items = items_of(issue.body)
    if (
        issue.key.startswith(("probe/", "pair-check/"))
        and " is not installed" in issue.body
    ):
        from .sources.probes import previous_validator_items

        return previous_validator_items(issue.key, issue.body, items)
    if issue.key.startswith("corpus/"):
        from .sources.corpus import previous_items

        return previous_items(issue.body, items)
    return items


def _pending(scans: Iterable[Scan], issue: Issue) -> frozenset[str] | None:
    try:
        items = _issue_items(issue)
    except ValueError:
        warnings.warn(
            f"Keeping #{issue.number} unchanged because its evidence is unreadable"
        )
        return None
    if not items and issue.key.startswith("run/"):
        from .sources.runs import previous_steps

        items = previous_steps(issue.key, issue.body)
        if items is None:
            return None
    # Existing corpus latency issues predate separate timing evidence. A translation with no clock
    # reading must not resolve an earlier timeout when the tracker first sees those markers.
    if issue.key.startswith("latency/"):
        items = frozenset(i if i.startswith("time/") else "time/" + i for i in items)
    if issue.key.startswith(("matrix/", "construct/")):
        from .sources.coverage import legacy_summary_measured, previous_matrix_items

        if not items and issue.key.startswith("matrix/") and issue.key.count("/") == 1:
            scans = tuple(scans)
            if not scans or not all(
                legacy_summary_measured(issue, scan) for scan in scans
            ):
                return None
        items = previous_matrix_items(issue.key, issue.body, items)
        if items is None:
            return None
    return frozenset().union(*(scan.pending(items) for scan in scans))


def _untouched(issue: Issue, old: Finding | Issue) -> bool:
    """A label or parent added by triage does not change who owns the report."""
    return (
        issue.state == "open"
        and issue.unclaimed
        and not issue.children
        and LABEL in issue.labels
        and LIMITATION not in issue.labels
        and issue.key == old.key
        and _matches_report(issue, old)
    )


def _previous(finding: Finding, managed: dict[str, Issue]) -> list[Issue]:
    """Only combine untouched reports for jobs and steps this finding saw fail again."""
    matches = []
    for old in finding.previous:
        issue = managed.get(old.key)
        if issue is not None and _untouched(issue, old):
            matches.append(issue)
    return sorted(matches, key=lambda issue: issue.number)


def plan(
    scans: Iterable[Scan], issues: Iterable[Issue], new: int = NEW_ISSUES
) -> tuple[list[Action], int]:
    """The actions that bring ``issues`` in line with ``scans``, and how many new issues wait for a later run."""
    actions, deferred, _ = _plan(scans, issues, new)
    return actions, len(deferred)


def _keep_cell_key(finding: Finding, managed: dict[str, Issue]) -> Finding:
    """Never move a report to a different program because their logs share a generic ending."""
    if not finding.previous_cell_key or finding.key in managed:
        return finding
    previous = managed.get(finding.previous_cell_key)
    if previous is None:
        return finding
    try:
        items = _issue_items(previous)
    except ValueError:
        return finding
    if not items or items != items_of(finding.body):
        return finding
    return replace(
        finding,
        key=previous.key,
        body=finding.body.replace(
            MARKER.format(finding.key), MARKER.format(previous.key), 1
        ),
    )


def _plan(
    scans: Iterable[Scan], issues: Iterable[Issue], new: int
) -> tuple[list[Action], list[Finding], list[Scan]]:
    """Return the actions, deferred findings and the scans under the keys selected for this run."""
    managed, copies = by_key(issues)
    scans = [
        replace(
            scan,
            findings=[_keep_cell_key(f, managed) for f in scan.findings_for(managed)],
        )
        for scan in scans
    ]
    wanted: dict[str, Finding] = {}
    for scan in scans:
        for finding in scan.findings:
            if scan.create_only and (
                finding.key in managed
                or any(old.key in managed for old in finding.previous)
            ):
                continue
            if finding.key in wanted:
                raise ValueError(f"two findings share the key {finding.key}")
            # Historical coverage can reveal new work, but the translator or its checker may have changed.
            if scan.create_only and finding.direct_evidence:
                finding = replace(finding, direct_evidence=False)
            wanted[finding.key] = finding
    actions = [
        Action(
            "close",
            issue.key,
            issue.number,
            issue.title,
            comment=f"Duplicate of #{managed[issue.key].number}.",
            reason="duplicate",
            duplicate_of=(managed[issue.key].number, managed[issue.key].id),
        )
        for issue in copies
        if issue.key in wanted or any(scan.owns(issue.key) for scan in scans)
    ]
    created = 0
    deferred = []
    for finding in sorted(wanted.values(), key=_rank):
        for key in finding.references:
            linked = managed.get(key)
            if linked is not None and linked.state == "open":
                finding = replace(
                    finding,
                    body=finding.body.replace(text.code(key), f"#{linked.number}"),
                )
        issue = managed.get(finding.key)
        previous = _previous(finding, managed)
        if issue is None and previous:
            issue = previous.pop(0)
        if issue is not None:
            if issue.state == "open":
                owners = [scan for scan in scans if scan.owns(issue.key)]
                pending = _pending(owners, issue)
                if pending is None:
                    continue
                finding = _retain(finding, pending)
                if finding is None:
                    continue
            action = _ensure(finding, issue)
            if action is not None:
                if issue.key != finding.key:
                    action = replace(action, original=issue)
                actions.append(action)
            # Update the representative before retiring individual reports. A closed group may have been
            # deliberately closed, or its reopening may be blocked by a more recent fix.
            if issue.state == "open":
                actions.extend(
                    Action(
                        "close",
                        finding.key,
                        old.number,
                        old.title,
                        comment=f"Duplicate of #{issue.number}.",
                        reason="duplicate",
                        original=old,
                        duplicate_of=(issue.number, issue.id),
                    )
                    for old in previous
                )
        elif finding.structural or (finding.file and created < new):
            created += not finding.structural
            actions.append(
                Action(
                    "create",
                    finding.key,
                    title=finding.title,
                    body=finding.body,
                    labels=finding.labels,
                    milestone=finding.milestone,
                )
            )
        elif finding.file:
            deferred.append(finding)
    # A repeated failure may already be moving to its grouped key. Its previous
    # report is not a recovery, even if ownership prevented the move.
    repeated: dict[str, set[str]] = {}
    for finding in wanted.values():
        for prior in finding.previous:
            if prior.key in managed:
                repeated.setdefault(prior.key, set()).update(items_of(prior.body))
    for issue in sorted(managed.values(), key=lambda i: i.number):
        if issue.state != "open" or issue.key in wanted:
            continue
        owners = [scan for scan in scans if scan.owns(issue.key)]
        # Every scan that could have found it again must have looked, and one comment is enough.
        if not owners:
            continue
        pending = _pending(owners, issue)
        if pending == frozenset():
            if issue.key in repeated and repeated[issue.key] & items_of(issue.body):
                continue
            actions.append(
                Action(
                    "close",
                    issue.key,
                    issue.number,
                    issue.title,
                    comment=owners[0].fixed,
                    reason="completed",
                )
            )
        elif pending and issue.key.partition("/")[0] == "conformance":
            from .sources.conformance import remaining_inputs

            if body := remaining_inputs(issue.body, pending):
                actions.append(
                    Action("edit", issue.key, issue.number, issue.title, body)
                )
    return actions, deferred, scans


def links(parents: dict[int, tuple[str, ...]], issues: Iterable[Issue]) -> list[Action]:
    """The sub-issue links to add: every open issue without a parent that has one in ``parents``, by number.

    ``parents`` holds the keys to try in order; one that has :data:`CHILDREN` sub-issues, open and closed, is full. An
    issue that already has a parent keeps it, so moving one by hand lasts.
    """
    issues = list(issues)
    managed, _ = by_key(issues)
    room = {key: CHILDREN - issue.children for key, issue in managed.items()}
    found = []
    for issue in sorted(issues, key=lambda i: i.number):
        if issue.state != "open" or issue.has_parent:
            continue
        for parent in parents.get(issue.number, ()):
            if parent != issue.key and room.get(parent, 0) > 0:
                room[parent] -= 1
                found.append(
                    Action("link", issue.key, issue.number, issue.title, parent=parent)
                )
                break
    return found


def applied(
    issues: Iterable[Issue], done: Iterable[tuple[Action, int, int]]
) -> list[Issue]:
    """The issues after each ``(action, number, id)`` in ``done``."""
    state = {issue.number: issue for issue in issues}
    for action, number, identifier in done:
        old = state.get(number)
        if old is None:
            state[number] = Issue(
                number,
                action.key,
                "open",
                action.title,
                action.body,
                action.labels,
                id=identifier,
                milestone=action.milestone,
            )
            continue
        state[number] = replace(
            old,
            key=action.key if action.kind == "edit" else old.key,
            state={"close": "closed", "reopen": "open"}.get(action.kind, old.state),
            reason=action.reason if action.kind == "close" else "",
            title=action.title or old.title,
            body=action.body or old.body,
            labels=tuple(dict.fromkeys(old.labels + action.labels)),
            milestone=old.milestone or action.milestone,
        )
    return list(state.values())


def _outdated(action: Action, commit: str, github: GitHub) -> bool:
    """Whether reopening waits because a fix the measured ``commit`` lacks closed the issue."""
    if action.kind != "reopen" or not commit:
        return False
    try:
        closer = github.closing_commit(action.number)
        return bool(closer) and not github.contains(commit, closer)
    except RuntimeError:
        # GitHub could not say, so the measurement decides.
        return False


def _preview(
    deferred: list[Finding], sources: dict[str, Scan], log: Callable[[str], None]
) -> None:
    """Index deferred issues without copying titles, diagnostics or artifact paths into the job summary."""
    log(f"{len(deferred)} more new issues wait for a later run")
    log("Filing order Priority Evidence     Weight Revision     Issue key")
    for rank, finding in enumerate(deferred[:_PREVIEW_LIMIT], 1):
        scan = sources[finding.key]
        priority = next(
            (p.removeprefix("priority:") for p in _PRIORITY if p in finding.labels),
            "-",
        )
        evidence = "direct" if finding.direct_evidence else "other"
        if scan.create_only:
            evidence = "historical"
        commit = scan.commit
        revision = (
            commit[:12]
            if isinstance(commit, str) and re.fullmatch("[0-9a-f]{40}", commit)
            else "-"
        )
        weight = finding.weight
        if type(weight) is not int or not 0 <= weight < 100_000_000:
            weight = "-"
        key = finding.key
        if len(key) > 100 or not re.fullmatch(
            r"\w[\w.+-]*(?:/\w[\w.+-]*)*", key, re.ASCII
        ):
            key = "-"
        log(
            f"deferred {rank:>3} {priority:<8} {evidence:<10} "
            f"{weight:>8} {revision:<12} {key}"
        )
    if len(deferred) > _PREVIEW_LIMIT:
        log(
            f"{len(deferred) - _PREVIEW_LIMIT} more deferred issues are outside this preview"
        )
    log(
        "Use --show KEY with the measured artifact and the source options in .github/TESTING.md."
    )
    log("For scheduled jobs, --runs reads the latest workflow history.")


def reconcile(
    scans: list[Scan],
    github: GitHub,
    *,
    new: int = NEW_ISSUES,
    apply: bool = False,
    log: Callable[[str], None] = print,
) -> list[Action]:
    """Plan, and carry the plan out when ``apply`` is set; returns the actions."""
    known = github.managed()
    planned, deferred, scans = _plan(scans, known, new)
    sources = {finding.key: scan for scan in scans for finding in scan.findings}
    actions: list[Action] = []
    done = []
    blocked = set()
    for action in planned:
        if action.key in blocked:
            continue
        if apply and action.duplicate_of:
            number, identifier = action.duplicate_of
            current = issue_from(github.issue(number))
            if (
                current.id != identifier
                or current.state != "open"
                or current.key != action.key
            ):
                log(f"{'skip':<9} #{number} is no longer the open representative")
                continue
        if apply and action.original is not None:
            current = issue_from(github.issue(action.number))
            if current.id != action.original.id or not _untouched(
                current, action.original
            ):
                log(f"{'skip':<9} #{action.number} changed during planning")
                if action.kind == "edit":
                    blocked.add(action.key)
                continue
        source = sources.get(action.key)
        if _outdated(action, source.commit if source else "", github):
            log(f"{'skip':<9} #{action.number} was fixed after the measured commit")
            continue
        actions.append(action)
        log(action.describe())
        if apply:
            done.append((action, *github.apply(action)))
    state = applied(known, done)
    created = {action.key for action, _, _ in done if action.kind == "create"}
    parents = {
        f.key: (f.parent,)
        for scan in scans
        for f in scan.findings
        if f.parent and (not scan.create_only or f.key in created)
    }
    actions += link(
        {issue.number: parents[issue.key] for issue in state if issue.key in parents},
        state,
        github,
        apply=apply,
        log=log,
    )
    if deferred:
        _preview(deferred, sources, log)
    return actions


def link(
    parents: dict[int, tuple[str, ...]],
    issues: list[Issue],
    github: GitHub,
    *,
    apply: bool,
    log: Callable[[str], None],
) -> list[Action]:
    """Add the sub-issue links of :func:`links`."""
    managed, _ = by_key(issues)
    identifiers = {issue.number: issue.id for issue in issues}
    added = links(parents, issues)
    for action in added:
        log(action.describe())
        if apply:
            github.link(managed[action.parent].number, identifiers[action.number])
    return added
