"""Put every open issue in a milestone and under an epic (:mod:`.roadmap`)."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from . import engine
from .roadmap import Roadmap, places

if TYPE_CHECKING:
    from .client import GitHub

UNTRIAGED = "needs triage"


def organise(
    github: GitHub,
    roadmap: Roadmap,
    *,
    apply: bool = False,
    log: Callable[[str], None] = print,
) -> int:
    """Fill in what is missing and return the number of changes. A milestone or parent someone set stays."""
    changes = 0
    existing = github.milestones()
    for title, description in roadmap.milestones:
        if title not in existing:
            log(f"milestone {title}")
            changes += 1
        if apply:
            github.set_milestone(title, description)
    changes += len(
        engine.reconcile(
            [roadmap.scan(github.repository)], github, apply=apply, log=log
        )
    )
    issues = github.open_issues()
    wanted = places(issues, roadmap)
    for issue in issues:
        _, milestone = wanted.get(issue.number, ((), ""))
        if milestone and not issue.milestone:
            log(f"{'place':<9} #{issue.number:<6} in {milestone}")
            changes += 1
            if apply:
                github.place(issue.number, milestone)
        if UNTRIAGED in issue.labels and any(
            label.startswith("priority:") for label in issue.labels
        ):
            log(f"{'triaged':<9} #{issue.number}")
            changes += 1
            if apply:
                github.remove_label(issue.number, UNTRIAGED)
    # The managed issues include closed tracking issues, under which an open one can still sit.
    known = {issue.number: issue for issue in [*github.managed(), *issues]}
    changes += len(
        engine.link(
            {number: parents for number, (parents, _) in wanted.items()},
            list(known.values()),
            github,
            apply=apply,
            log=log,
        )
    )
    return changes
