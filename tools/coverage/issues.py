"""Reconcile the coverage tracking and bug issues with a coverage report.

There is one tracking issue per language and direction, plus one for CrossGL IR expressiveness, and one bug issue per
cause of ``wrong`` results in a language and direction (:func:`causes_of`), so one translator bug that breaks many probes
is one issue. Each cell of the translation matrix from one of :data:`PAIR_LANGUAGES` to another has a tracking issue
too; cells are measured nightly, so a report without them leaves those issues alone. Every managed issue carries a
hidden marker, ``<!-- crosstl-coverage key=... -->``, and nothing here edits or closes an issue without one.

:func:`plan` is pure: it compares the report with the managed issues and returns the actions, so a dry run prints
what an applied run would do. :func:`reconcile` applies a plan, then plans once more without filing new bugs, so the
tracking issues link the bugs the run filed and a second run on the same report changes nothing. Bodies carry no
commit or date, so a new measurement edits an issue only when its results change. Issues are closed, never deleted.
"""

from __future__ import annotations

import hashlib
import re
import shlex
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from ..tracker.model import ITEMS, items_marker, items_of
from . import chart, decorations, entries, execution, ir, linking, placeholders, publish
from .causes import Causes, diagnostic, grouped, headline
from .model import MATRIX_AGE_HOURS, kept_folder
from .report import device_check, execution_verdicts, link_verdicts, timed_out

if TYPE_CHECKING:
    from .github import GitHub

LABEL = "coverage"
# A person closes an issue with this label when a target cannot express what it asks for. It is not reopened.
LIMITATION = "limitation"
NEW_BUGS = 10
BODY_LIMIT = 60_000
DETAIL_LIMIT = 2_000
MARKER = "<!-- crosstl-coverage key={} -->"
_MARKER = re.compile(r"<!-- crosstl-coverage key=([^\s>]+) -->")
# A bug issue also records the features it covers, so a later run can tell a fix from a result it could not measure.
FEATURES = "<!-- crosstl-coverage features={} -->"
_FEATURES = re.compile(r"<!-- crosstl-coverage features=(.*?) -->")
_UNSAFE = re.compile(r"[^\w.:+-]")
# Bug titles stay short; the body has the whole diagnostic.
TITLE_LIMIT = 120
# A bug issue names this many of the features that share its cause.
LISTED = 40

TOOLS = {
    "cuda": "nvcc",
    "gles": "glslang",
    "glsl": "glslang",
    "hip": "hipcc",
    "hlsl": "DXC",
    "metal": "the Metal compiler",
    "mojo": "the Mojo compiler",
    "opencl": "clang",
    "rust": "rust-gpu",
    "slang": "slangc",
    "spirv": "spirv-val",
    "webgl": "glslang",
    "wgsl": "naga",
}
AREA = {"output": "area:codegen", "input": "area:frontend"}
# The GLSL generator writes GLSL ES too, so a gles issue carries the GLSL backend label; .github/labels.yml has none
# of its own.
BACKEND_LABELS = {"gles": "backend:glsl"}
# Each translation matrix cell from one of these languages to another has a tracking issue (:func:`pair_key`).
PAIR_LANGUAGES = ("cuda", "glsl", "hlsl", "metal")


@dataclass(frozen=True)
class Issue:
    number: int
    key: str
    state: str
    title: str
    body: str
    labels: tuple[str, ...] = ()
    # Why a closed issue was closed: ``completed``, ``not_planned`` or ``duplicate``.
    reason: str = ""
    # A duplicate can be retired only if the report is still unclaimed and nobody has commented on it.
    unclaimed: bool = False

    @property
    def settled(self) -> bool:
        """Whether a person decided that this closed issue stays closed. The reason ``not_planned`` does not say so,
        because this module closes issues with it too."""
        return self.state == "closed" and (
            self.reason == "duplicate" or LIMITATION in self.labels
        )


@dataclass(frozen=True)
class Action:
    """One change to an issue. Most actions set the title, body and labels. Closing a duplicate links to the
    original, leaves the copy's content alone and posts the comment only once the close succeeds.
    """

    kind: str
    key: str
    title: str
    body: str
    labels: tuple[str, ...] = ()
    number: int | None = None
    comment: str = ""
    reason: str = ""
    # The representative's issue number. The client reads its database ID immediately before closing the copy.
    duplicate_of: int | None = None

    def describe(self) -> str:
        target = f"#{self.number}" if self.number else "new issue"
        extra = f" ({self.reason})" if self.reason else ""
        return f"{self.kind:<6} {target:<10} {self.title}{extra}"


@dataclass
class _Plan:
    managed: dict[str, Issue]
    repository: str
    actions: list[Action] = field(default_factory=list)
    # Features of open bugs for which this publication gives no comparable verdict.
    pending: dict[str, list[str]] = field(default_factory=dict)

    def ensure(
        self, key: str, title: str, body: str, labels: tuple[str, ...], comment: str
    ) -> None:
        """Bring the issue for ``key`` to an open state with this title and body, creating it if needed.

        ``comment`` explains a reopening; existing labels are kept and missing ones added. A settled issue is left as
        it is.
        """
        issue = self.managed.get(key)
        if issue is None:
            self.actions.append(Action("create", key, title, body, labels))
            return
        if issue.settled:
            return
        missing = tuple(label for label in labels if label not in issue.labels)
        if issue.state == "closed":
            self.actions.append(
                Action("reopen", key, title, body, missing, issue.number, comment)
            )
        elif (issue.title, issue.body) != (title, body) or missing:
            self.actions.append(Action("edit", key, title, body, missing, issue.number))

    def close(
        self, issue: Issue, title: str, body: str, comment: str, reason: str
    ) -> None:
        if issue.state == "open":
            self.actions.append(
                Action(
                    "close",
                    issue.key,
                    title,
                    body,
                    (),
                    issue.number,
                    comment,
                    reason,
                    duplicate_of=(
                        self.managed[issue.key].number
                        if reason == "duplicate"
                        else None
                    ),
                )
            )


def key(*parts: str) -> str:
    return "/".join(_UNSAFE.sub("_", part) for part in parts)


def marker_key(body: str | None) -> str:
    """The key in an issue body's marker, or ``""`` when the issue is not managed here."""
    found = _MARKER.search(body or "")
    return found.group(1) if found else ""


def _rows(report: dict) -> list[dict]:
    """Rows with a score; a row that measured nothing, or a language that is not offered, leaves its issues alone."""
    return [
        row
        for row in report["backends"]
        if row.get("offered") and row.get("score") is not None
    ]


def _gaps(row: dict) -> list[dict]:
    return [f for f in row["features"] if f["outcome"] in ("refused", "wrong")]


def _name(row: dict) -> str:
    language, direction = publish.label(row)
    return f"{language} {direction}"


def _destination(language: str) -> str:
    """Where an input probe of ``language`` is translated to, and whose check the translation must pass."""
    tool = TOOLS.get(language, language)
    return f"back to code that {tool} accepts"


def _anchor(row: dict) -> str:
    return re.sub(r"[^a-z0-9 -]", "", _name(row).lower()).replace(" ", "-")


def _coverage_url(repository: str, row: dict | None = None) -> str:
    url = f"https://github.com/{repository}/blob/coverage/COVERAGE.md"
    return f"{url}#{_anchor(row)}" if row else url


def tracking_key(row: dict) -> str:
    return key("tracking", row["language"], row["direction"])


def _covered(body: str | None) -> list[str]:
    found = _FEATURES.search(body or "")
    return found.group(1).split(",") if found and found.group(1) else []


def _row_checks(row: dict) -> set[tuple[str, tuple[str, str]]]:
    """A passing check or a changed failure on the same device can supersede the previous finding."""
    observed = set()
    for field, verdicts in (("linked", link_verdicts), ("runtime", execution_verdicts)):
        if field == "runtime" and not row.get("runtime"):
            continue
        for feature, device in verdicts(row):
            check = (field, device)
            if (
                feature["outcome"] == "supported"
                or device_check(feature.get("detail") or "") == check
            ):
                observed.add((feature["name"], check))
    return observed


def _reported_check(issue: Issue) -> tuple[str, str] | None:
    """The diagnostic names the runtime, unlike the normalized bug title."""
    return device_check(
        (issue.body or "").replace("\r\n", "\n").partition("```text\n")[2]
    )


def _retain_unmeasured(plan: _Plan, row: dict) -> None:
    """Keep open reports on this route until the affected probes have evidence on the same device."""
    prefix = key("wrong", row["language"], row["direction"]) + "/"
    unmeasured = {
        f["name"]
        for f in row["features"]
        if f["outcome"] not in ("supported", "refused", "wrong")
    }
    observed = None
    for issue in plan.managed.values():
        if issue.state != "open" or not issue.key.startswith(prefix):
            continue
        body = (issue.body or "").replace("\r\n", "\n")
        check = _reported_check(issue)
        names = _covered(body)
        if not check and " --execute --keep probes" not in body:
            if missing := [name for name in names if name in unmeasured]:
                plan.pending[issue.key] = missing
            continue
        if observed is None:
            observed = _row_checks(row)
        missing = [name for name in names if not check or (name, check) not in observed]
        if missing or not names:
            plan.pending[issue.key] = missing


def bug_key(row: dict, text: str) -> str:
    """The key of the bug issue for the wrong results of ``row`` whose cause is ``text`` (:func:`causes_of`)."""
    digest = hashlib.sha256(text.encode()).hexdigest()[:12]
    return key("wrong", row["language"], row["direction"], digest)


def tracking_title(row: dict) -> str:
    gaps = row["counts"]["refused"] + row["counts"]["wrong"]
    noun = "gap" if gaps == 1 else "gaps"
    if row["language"] == ir.LANGUAGE:
        return f"CrossGL IR expressiveness: {chart.percent(row)} ({gaps} {noun})"
    return f"{_name(row)} coverage: {chart.percent(row)} ({gaps} {noun})"


def tracking_labels(row: dict) -> tuple[str, ...]:
    if row["language"] == ir.LANGUAGE:
        return (LABEL, f"backend:{ir.LANGUAGE}", "area:frontend")
    return (
        LABEL,
        BACKEND_LABELS.get(row["language"], f"backend:{row['language']}"),
        f"direction:{row['direction']}",
        AREA[row["direction"]],
    )


def bug_labels(row: dict) -> tuple[str, ...]:
    return ("bug", *tracking_labels(row))


def _summary(row: dict, repository: str) -> str:
    counts = row["counts"]
    tally = (
        f"{counts['supported']} supported, {counts['refused']} refused, {counts['wrong']} wrong and "
        f"{counts['untested']} untested"
    )
    link = f"[COVERAGE.md]({_coverage_url(repository, row)})"
    if row["language"] == ir.LANGUAGE:
        return (
            f"CrossGL can express {chart.percent(row)} of the semantic features measured across the "
            f"backends: {tally}. A semantic feature is expressible when the CrossGL probe of at least one backend "
            "feature that lowers to it translates correctly to that backend, or to valid SPIR-V that lowers to it. "
            "A gap here asks for an IR feature "
            f"in `crosstl/translator`. {link} lists every feature."
        )
    tool = TOOLS.get(row["language"], row["language"])
    if row["direction"] == "input":
        rule = (
            f"CrossTL imports its generated {chart.name(row['language'])} probe, which {tool} accepts, "
            f"and translates it {_destination(row['language'])}"
        )
    else:
        rule = f"CrossTL translates its generated CrossGL probe and {tool} accepts the output"
    return (
        f"{_name(row)} scores {chart.percent(row)}: {tally} features. A feature is supported when {rule}. "
        f"{link} lists every feature and the pinned feature list."
    )


def _gap_note(row: dict, explanation: str) -> str:
    if any(timed_out(row, f) for f in row["features"]):
        return (
            "Compiler timeouts on generated shaders remain in the score. The validator checks track "
            "these separately until the compiler returns a verdict."
        )
    return explanation


def tracking_body(row: dict, repository: str, bugs: dict[str, int]) -> str:
    """The tracking issue body: a summary, then the gaps grouped by category, each with its diagnostic.

    ``bugs`` maps bug keys to existing issue numbers, which are linked from the matching wrong results.
    """
    lines = [
        MARKER.format(tracking_key(row)),
        _summary(row, repository),
        "",
        "The coverage workflow keeps this issue up to date and closes it when every measured feature is supported, "
        "so edits to this description are overwritten. "
        + _gap_note(
            row, "Each wrong result of a backend also has its own `bug` issue."
        ),
    ]
    links: dict[str, list[str]] = {}
    for text, features in grouped(row):
        if number := bugs.get(bug_key(row, text)):
            for feature in features:
                links.setdefault(feature["name"], []).append(f"#{number}")

    def link(feature: dict) -> str:
        numbers = links.get(feature["name"])
        return " (" + ", ".join(numbers) + ")" if numbers else ""

    return _checklist(lines, row, link, "COVERAGE.md")


def _checklist(
    lines: list[str], row: dict, link: Callable[[dict], str], rest: str
) -> str:
    """An issue body: ``lines``, then ``gaps`` as a checklist grouped by category, each with its diagnostic.

    ``link`` gives the text that follows a gap's outcome. Gaps past :data:`BODY_LIMIT` are counted and left to ``rest``.
    """
    gaps = sorted(_gaps(row), key=lambda f: (f["category"], f["name"]))
    used = sum(len(line) + 1 for line in lines)
    category = ""
    for index, feature in enumerate(gaps):
        item = (
            [f"### {feature['category']}", ""]
            if feature["category"] != category
            else []
        )
        detail = f": {publish.cell(feature['detail'])}" if feature.get("detail") else ""
        label = (
            "validation pending"
            if timed_out(row, feature)
            else feature["outcome"] + link(feature)
        )
        item.append(f"- [ ] `{feature['name']}` {label}{detail}")
        cost = sum(len(line) + 1 for line in item) + 2
        if used + cost > BODY_LIMIT:
            lines += ["", f"{len(gaps) - index} more gaps are listed in {rest}."]
            break
        if item[0].startswith("### "):
            lines.append("")
        lines += item
        used += cost
        category = feature["category"]
    return "\n".join(lines) + "\n"


def _fence(text: str) -> str:
    text = text.strip()
    if len(text) > DETAIL_LIMIT:
        text = text[: DETAIL_LIMIT - 1].rstrip() + "…"
    return text.replace("```", "'''")


def bug_title(row: dict, text: str, features: list[dict]) -> str:
    """The title of the bug for ``features``, whose cause is ``text``; one feature's title keeps its name."""
    first = features[0]
    summary = headline(diagnostic(first) if len(features) == 1 else text)
    if len(summary) > TITLE_LIMIT:
        summary = summary[: TITLE_LIMIT - 1].rstrip() + "…"
    return f"{_name(row)}: {summary}"


def bug_body(
    row: dict,
    text: str,
    features: list[dict],
    repository: str,
    *,
    pending: tuple[str, ...] = (),
) -> str:
    """The bug issue body for the ``features`` of ``row`` whose cause is ``text``."""
    language, direction = row["language"], row["direction"]
    tool = TOOLS.get(language, language)
    if direction == "input":
        # A SPIR-V round trip must also keep the feature's instruction (:mod:`.spirv_input`).
        rejects = (
            f"produces code that {tool} rejects or that no longer calls the feature's instruction"
            if language == "spirv"
            else f"produces code that {tool} rejects"
        )
        what = (
            f"CrossTL imports the generated {chart.name(language)} probe, which {tool} accepts, but the "
            f"round trip through CrossGL fails without a typed diagnostic or {rejects}."
        )
    else:
        # A SPIR-V translation of a NaN-aware instruction must also handle NaN (:mod:`.spirv_input`).
        rejects = (
            f"produces code that {tool} rejects or that ignores the NaN operands the feature's instruction handles"
            if language == "spirv"
            else f"produces code that {tool} rejects"
        )
        what = (
            "CrossTL translates the generated CrossGL probe but fails without a typed diagnostic or "
            f"{rejects}."
        )
    first = features[0]
    linked = linking.found(first.get("detail") or "")
    ran = execution.failure(first.get("detail") or "")
    check = device_check(first.get("detail") or "") if ran else None
    executed = linked or bool(ran)
    if linked:
        probe = "CrossGL probe" if direction == "output" else "probe"
        native = f"native {chart.name(language)} probe"
        what = (
            f"CrossTL translates the generated {probe} and {tool} accepts the result, but Mesa's OpenGL driver "
            f"rejects it or cannot link it, where it links the {native}."
        )
    elif executed:
        probe = "CrossGL probe" if direction == "output" else "probe"
        native = f"native {chart.name(language)} probe"
        if ran == execution.REBOUND:
            failure = f"it does not bind the buffers the {native} binds, so it cannot run in its place"
        elif ran == execution.LOST_BARRIER:
            failure = f"it {ran}. The {native} passed, and the translated shader was withheld to avoid a data race"
        elif ran in (execution.LOST_FENCE, execution.LOST_SUBGROUP):
            failure = f"it {ran}. The {native} passed. The translated shader was withheld before dispatch"
        elif ran == execution.REJECTED:
            failure = f"the runtime that runs the {native} rejects it"
        else:
            failure = f"run, it does not compute what the {native} computes"
        what = f"CrossTL translates the generated {probe} and {tool} accepts the result, but {failure}."
    elif placeholders.PLACEHOLDER in (first.get("detail") or "").partition("\n")[0]:
        probe = "CrossGL probe" if direction == "output" else "probe"
        what = (
            f"CrossTL translates the generated {probe} and {tool} accepts the result, but CrossTL wrote a "
            "placeholder for the feature instead of raising a typed diagnostic."
        )
    elif entries.OUTPUT in (first.get("detail") or "").partition("\n")[0]:
        what = (
            f"{tool} accepts the translated {chart.name(language)} module, but its kernel "
            "cannot write the output buffer as the probe requires. The check compares the generated sources."
        )
    elif entries.MISSING in (first.get("detail") or "").partition("\n")[0]:
        what = (
            f"{tool} accepts the translated {chart.name(language)} module, but the probe's shader entry point "
            "is missing. A library without that entry point cannot run in its place."
        )
    elif first.get("detail") == entries.EMPTY_IMPORT:
        what = (
            f"{tool} accepts the native {chart.name(language)} probe, but CrossTL returns no CrossGL code "
            "for the round trip."
        )
    elif language == "metal" and (first.get("detail") or "").startswith(
        "after the round trip: the host interface changes: "
        if direction == "input"
        else "the host interface differs from the native Metal probe's: "
    ):
        # metal_reflection compares interfaces only after both sources compile to AIR.
        translated = (
            "round trip through CrossGL"
            if direction == "input"
            else "translation of the CrossGL probe"
        )
        what = (
            f"The Metal compiler accepts both the native probe and the {translated}. "
            "Their AIR metadata shows that the entry points expose different host interfaces. "
            "Reproducing this check requires the Metal compiler."
        )
    elif decorations.LOSES in (first.get("detail") or "").partition("\n")[0]:
        # The translation validates but drops an anchor of the feature (:mod:`.decorations`).
        keeps = (
            "does not keep everything the feature needs once compiled, such as a built-in, a decoration, a "
            "capability or an execution mode"
        )
        if direction == "input":
            what = (
                f"CrossTL imports the generated {chart.name(language)} probe, which {tool} accepts, and the "
                f"round trip through CrossGL produces code that {tool} accepts, but that code {keeps}."
            )
        else:
            what = f"CrossTL translates the generated CrossGL probe into code that {tool} accepts, but that code {keeps}."
    count = len(features)
    subject = (
        f"The coverage probe for `{first['name']}` ({_name(row)}, {first.get('group') or first['category']}) "
        "gives a wrong result."
        if count == 1
        else f"The coverage probes for {count} {_name(row)} features give a wrong result with the same diagnostic."
    )
    names = [f["name"] for f in features]
    unseen = sorted(set(pending).difference(names))
    lines = [
        MARKER.format(bug_key(row, text)),
        FEATURES.format(",".join([*names, *unseen])),
        f"{subject} {what}",
        "",
        "```text",
        _fence(first.get("detail") or "no diagnostic was recorded"),
        "```",
        "",
    ]
    if count > 1:
        shown = ", ".join(f"`{f['name']}`" for f in features[:LISTED])
        rest = f" and {count - LISTED} more" if count > LISTED else ""
        lines += [f"Affected features: {shown}{rest}.", ""]
    if unseen:
        shown = ", ".join(f"`{name}`" for name in unseen[:LISTED])
        rest = f" and {len(unseen) - LISTED} more" if len(unseen) > LISTED else ""
        verdict = "the same device check" if executed else "a compiler verdict"
        lines += [f"Still awaiting {verdict} for {shown}{rest}.", ""]
    lines += [
        "Reproduce it with:",
        "",
        "```bash",
        f"python -m tools.coverage run --backend {language} --direction {direction} --feature {shlex.quote(first['name'])}"
        + (" --execute" if executed else "")
        + " --keep probes"
        + (f" --runtimes {check[1]}" if check else ""),
        "```",
        "",
        f"`probes/{kept_folder(language, direction, first['name'])}/` then holds the probe and, if CrossTL produced "
        "one, its translation.",
        "",
        f"The coverage workflow closes this issue when no probe fails this way. [COVERAGE.md]({_coverage_url(repository, row)}) "
        "has the current results.",
    ]
    return "\n".join(lines) + "\n"


def _ir_waiting(plan: _Plan, rows: list[dict]) -> bool:
    """An output bug awaiting its device check cannot prove its IR group recovered."""
    awaiting = set()
    for row in rows:
        if row["direction"] != "output":
            continue
        language = row["language"]
        prefix = key("wrong", language, "output") + "/"
        for issue_key, names in plan.pending.items():
            if issue_key.startswith(prefix):
                awaiting.update((language, name) for name in names)
    if not awaiting:
        return False
    for members in ir.groups(rows).values():
        # Another member or a validated SPIR-V expression still establishes
        # expressibility even when the original backend remains unmeasured.
        if any(
            f.get("expressed")
            or (f["outcome"] == "supported" and (lang, f["name"]) not in awaiting)
            for lang, f in members
        ):
            awaiting.difference_update((lang, f["name"]) for lang, f in members)
    # A probe missing from this snapshot cannot prove a recovery either.
    return bool(awaiting)


def _tracking(plan: _Plan, row: dict, bugs: dict[str, int]) -> None:
    prefix = key("wrong", row["language"], row["direction"]) + "/"
    if not (row["counts"]["refused"] or row["counts"]["wrong"]) and any(
        issue_key.startswith(prefix) for issue_key in plan.pending
    ):
        return
    _track(
        plan,
        tracking_key(row),
        tracking_title(row),
        tracking_body(row, plan.repository, bugs),
        tracking_labels(row),
        _name(row),
        row["counts"]["refused"] + row["counts"]["wrong"],
    )


def _track(
    plan: _Plan,
    issue_key: str,
    title: str,
    body: str,
    labels: tuple[str, ...],
    name: str,
    gaps: int,
) -> None:
    """Keep the tracking issue ``issue_key`` open while ``name`` has ``gaps``, and closed once it has none."""
    issue = plan.managed.get(issue_key)
    if gaps:
        plan.ensure(
            issue_key,
            title,
            body,
            labels,
            f"{name} has {gaps} {'gap' if gaps == 1 else 'gaps'} again, so this issue is reopened.",
        )
    elif issue is not None:
        if issue.state == "open":
            plan.close(
                issue,
                title,
                body,
                "Every measured feature is supported now, so this issue is closed as completed.",
                "completed",
            )
        elif (issue.title, issue.body) != (title, body):
            plan.actions.append(
                Action("edit", issue.key, title, body, (), issue.number)
            )


def _matrix_commit(report: dict) -> str | None:
    """An unstamped run measured its own cells. An unreadable publication cannot establish their revision."""
    if "matrix" not in report:
        return report.get("commit") or ""
    stamp = report["matrix"]
    commit = stamp.get("commit") if isinstance(stamp, dict) else None
    return (
        commit
        if isinstance(commit, str) and re.fullmatch("[0-9a-f]{40}", commit)
        else None
    )


def _pair_cells(report: dict) -> list[dict]:
    """The measured translation matrix cells between two of :data:`PAIR_LANGUAGES`, which get tracking issues."""
    if _matrix_commit(report) is None:
        return []
    return [
        cell
        for cell in report.get("pairs", [])
        if cell["source"] in PAIR_LANGUAGES
        and cell["target"] in PAIR_LANGUAGES
        and cell["source"] != cell["target"]
        and cell.get("score") is not None
    ]


def pair_key(cell: dict) -> str:
    return key("pair", cell["source"], cell["target"])


def _pair_name(cell: dict) -> str:
    return f"{chart.name(cell['source'])} to {chart.name(cell['target'])}"


def pair_title(cell: dict) -> str:
    gaps = cell["counts"]["refused"] + cell["counts"]["wrong"]
    noun = "gap" if gaps == 1 else "gaps"
    score = f"{cell['score']:.1f} %"
    return f"{_pair_name(cell)} translation coverage: {score} ({gaps} {noun})"


def pair_labels(cell: dict) -> tuple[str, ...]:
    """A cell's gap is in the source's frontend or in the target's code generator, so both lanes see its issue."""
    return (LABEL, f"backend:{cell['source']}", f"backend:{cell['target']}")


def _pair_item(name: str, detail: str) -> str:
    check = device_check(detail)
    return f"{check[0]}/{check[1]}/{name}" if check else name


def _pair_gaps(cell: dict) -> set[str]:
    return {_pair_item(f["name"], f.get("detail") or "") for f in _gaps(cell)}


def _pair_previous(issue: Issue) -> frozenset[str] | None:
    """Earlier pair issues have just a checklist, including each failed driver's diagnostic."""
    body = issue.body.replace("\r\n", "\n")
    if ITEMS.partition("{}")[0] in body:
        try:
            return items_of(body) or None
        except ValueError:
            # A damaged inventory is not proof of recovery. Do not block other routes.
            return None
    previous = frozenset(
        _pair_item(name, detail)
        for name, detail in re.findall(
            r"^- \[[ xX]\] `([^`\n]+)` (?:refused|wrong)(?:: ([^\n]*))?$",
            body,
            re.MULTILINE,
        )
    )
    # A legacy checklist whose tail was omitted did not record the omitted identities.
    # Never turn that omission into a passing verdict for those probes.
    if "more gaps are listed in the cell's page." in body:
        return None
    # A reopened, already complete report legitimately has no checklist.
    return (
        previous if previous or " supported, 0 refused, 0 wrong and " in body else None
    )


def _pair_pending(cell: dict, previous: frozenset[str]) -> frozenset[str]:
    """A static verdict or another device cannot retire a failed execution or driver check."""
    observed = {
        f["name"]
        for f in cell["features"]
        if f["outcome"] in ("supported", "refused", "wrong")
    }
    observed.update(
        f"{kind}/{device}/{name}" for name, (kind, device) in _row_checks(cell)
    )
    # A repeated diagnosis is already listed in this run's checklist, even on an older
    # publication without reliable per-device totals.
    return previous - observed - _pair_gaps(cell)


def pair_body(
    cell: dict, repository: str, pending: frozenset[str] = frozenset()
) -> str:
    """The tracking issue body of a translation matrix cell: a summary, then its gaps grouped by category."""
    source, target = chart.name(cell["source"]), chart.name(cell["target"])
    counts = cell["counts"]
    tally = (
        f"{counts['supported']} supported, {counts['refused']} refused, {counts['wrong']} wrong and "
        f"{counts['untested']} untested"
    )
    base = f"https://github.com/{repository}/blob/coverage"
    tool = TOOLS.get(cell["target"], cell["target"])
    lines = [
        MARKER.format(pair_key(cell)),
        f"{_pair_name(cell)} scores {cell['score']:.1f} %: {tally} features. A feature is supported when CrossTL "
        f"translates the native {source} probe straight to {target} in one call and {tool} accepts the output. "
        f"[The cell's page]({base}/{publish.page(cell)}) lists every gap, and "
        f"[COVERAGE.md]({base}/COVERAGE.md#translation-matrix) has the whole matrix.",
        "",
        "The coverage workflow measures the matrix nightly and whenever a push to main finds it more than "
        f"{MATRIX_AGE_HOURS} hours old, keeps this issue up to date and closes it when every "
        "measured feature is supported, so edits to this description are overwritten. "
        + _gap_note(
            cell,
            f"A gap is in the {source} frontend or the {target} code generator; "
            f"the {source} input and {target} output rows show which.",
        ),
    ]
    if items := _pair_gaps(cell) | pending:
        # The visible checklist can be truncated. Keep every identity for the next run.
        lines.insert(1, items_marker(items))
    if pending:
        lines += ["", "### Previously failed checks awaiting another measurement", ""]
        for item in sorted(pending)[:20]:
            kind, _, rest = item.partition("/")
            device, _, name = rest.partition("/")
            if kind in ("runtime", "linked") and name:
                check = "execution" if kind == "runtime" else "link"
                lines.append(
                    f"- `{publish.cell(name)}` {check} on `{publish.cell(device)}`"
                )
            else:
                lines.append(f"- `{publish.cell(item)}`")
        if len(pending) > 20:
            lines.append(f"- {len(pending) - 20} more checks")
    return _checklist(lines, cell, lambda feature: "", "the cell's page")


def _pair(plan: _Plan, cell: dict) -> None:
    issue_key = pair_key(cell)
    issue = plan.managed.get(issue_key)
    title = pair_title(cell)
    gaps = cell["counts"]["refused"] + cell["counts"]["wrong"]
    pending = frozenset()
    if issue and issue.state == "open":
        previous = _pair_previous(issue)
        if previous is None:
            return
        pending = _pair_pending(cell, previous)
        if pending:
            if not gaps and pending == previous:
                return
            noun = "gap" if gaps == 1 else "gaps"
            title = f"{_pair_name(cell)} translation coverage: {gaps} {noun}, {len(pending)} awaiting recheck"
    _track(
        plan,
        issue_key,
        title,
        pair_body(cell, plan.repository, pending),
        pair_labels(cell),
        _pair_name(cell),
        gaps + len(pending),
    )


def _stale(
    plan: _Plan, row: dict, causes: Causes
) -> Iterator[tuple[Issue, list[str], set[str]]]:
    """The row's bug issues whose cause no probe has any more, oldest first.

    Each comes with its features that the row still lists and the keys of the causes those features fail with now.
    An issue with an untested feature is left out: a result that could not be measured says nothing about the bug.
    """
    successor: dict[str, list] = {}
    present = set()
    for text, group in causes:
        current = bug_key(row, text)
        present.add(current)
        for feature in group:
            successor.setdefault(feature["name"], []).append(
                (current, device_check(feature.get("detail")))
            )
    prefix = key("wrong", row["language"], row["direction"]) + "/"
    outcomes = {f["name"]: f["outcome"] for f in row["features"]}
    for issue in sorted(plan.managed.values(), key=lambda i: i.number):
        if (
            not issue.key.startswith(prefix)
            or issue.key in present
            or issue.key in plan.pending
        ):
            continue
        covered = [n for n in _covered(issue.body) if n in outcomes]
        if "untested" not in (outcomes[n] for n in covered):
            check = _reported_check(issue)
            yield (
                issue,
                covered,
                {
                    current
                    for name in covered
                    for current, device in successor.get(name, ())
                    if not check or device == check
                },
            )


def _adopt(plan: _Plan, row: dict, causes: Causes) -> None:
    """Give an open bug issue whose features all fail with one other cause, which has no issue yet, that cause's key.

    Its next edit rewrites the marker, so a cause that changes or merges with others keeps its oldest issue.
    """
    # A compiler failure can hide an older execution failure without replacing it.
    _retain_unmeasured(plan, row)
    for issue, _, failing in list(_stale(plan, row, causes)):
        if issue.state == "open" and len(failing) == 1:
            (new,) = failing
            if new not in plan.managed:
                del plan.managed[issue.key]
                plan.managed[new] = replace(issue, key=new)


def _retire(plan: _Plan, row: dict, causes: Causes) -> None:
    """Close the row's stale bug issues (:func:`_stale`).

    One whose features still fail with other causes is closed in favour of the issues for those causes once they all
    have one.
    """
    tracking = plan.managed.get(tracking_key(row))
    see = f" The remaining gaps are on #{tracking.number}." if tracking else ""
    for issue, covered, failing in list(_stale(plan, row, causes)):
        if failing:
            if not failing <= plan.managed.keys():
                continue
            numbers = sorted(plan.managed[k].number for k in failing)
            links = ", ".join(f"#{number}" for number in numbers)
            comment = f"Its probes still fail, now tracked in {links}, so this issue is closed."
            plan.close(issue, issue.title, issue.body, comment, "not_planned")
        elif covered:
            comment = f"No {_name(row)} probe fails this way any more, so this issue is closed."
            plan.close(issue, issue.title, issue.body, comment + see, "completed")
        else:
            comment = "Its features are no longer in the pinned feature list, so this issue is closed."
            plan.close(issue, issue.title, issue.body, comment, "not_planned")


def _bugs(plan: _Plan, rows: list[tuple[dict, Causes]], new_bugs: int) -> None:
    # New bugs are taken one row at a time, so a capped run files issues for every language rather than the first.
    wanted: list[tuple[int, int, dict, str, list[dict]]] = []
    for order, (row, causes) in enumerate(rows):
        wanted += [
            (rank, order, row, text, group) for rank, (text, group) in enumerate(causes)
        ]
        _retire(plan, row, causes)
    created = 0
    for _, _, row, text, group in sorted(wanted, key=lambda w: (w[0], w[1])):
        issue_key = bug_key(row, text)
        if issue_key not in plan.managed:
            if created >= new_bugs:
                continue
            created += 1
        plan.ensure(
            issue_key,
            bug_title(row, text, group),
            bug_body(
                row,
                text,
                group,
                plan.repository,
                pending=tuple(plan.pending.get(issue_key, ())),
            ),
            bug_labels(row),
            "A probe fails this way again, so this issue is reopened.",
        )


def _bug_evidence(row: dict) -> dict:
    """Only the bug planner sees timeouts as unmeasured. Keep every gap in the score and checklist."""
    if not any(timed_out(row, feature) for feature in row["features"]):
        return row
    return {
        **row,
        "features": [
            {**f, "outcome": "untested"} if timed_out(row, f) else f
            for f in row["features"]
        ],
    }


def plan(
    report: dict,
    issues: Iterable[Issue],
    repository: str = "CrossGL/crosstl",
    new_bugs: int = NEW_BUGS,
) -> list[Action]:
    """The actions that bring the managed ``issues`` in line with ``report``.

    When two issues carry the same key, one is managed: an open one rather than a closed one, then the older one. The
    unclaimed copies of a measured report can be closed as duplicates.
    """
    managed: dict[str, Issue] = {}
    copies: list[Issue] = []
    for issue in sorted(issues, key=lambda i: (i.state != "open", i.settled, i.number)):
        if issue.key and managed.setdefault(issue.key, issue) is not issue:
            copies.append(issue)
    state = _Plan(managed, repository)
    rows = _rows(report)
    cells = _pair_cells(report)
    backend_rows = (
        _bug_evidence(row) for row in rows if row["language"] != ir.LANGUAGE
    )
    measured = [(row, grouped(row)) for row in backend_rows]
    observed = {tracking_key(row) for row in rows} | {pair_key(cell) for cell in cells}
    observed.update(
        bug_key(row, text) for row, groups in measured for text, _ in groups
    )
    for issue in copies:
        if (
            not issue.unclaimed
            or issue.key not in observed
            or any(
                LABEL not in candidate.labels or LIMITATION in candidate.labels
                for candidate in (issue, managed[issue.key])
            )
        ):
            continue
        state.close(
            issue,
            issue.title,
            issue.body,
            f"Duplicate of #{managed[issue.key].number}.",
            "duplicate",
        )
    for row, causes in measured:
        _adopt(state, row, causes)
    bugs = {k: i.number for k, i in state.managed.items() if k.startswith("wrong/")}
    for row in rows:
        if (
            row["language"] == ir.LANGUAGE
            and state.pending
            and not _gaps(row)
            and _ir_waiting(state, rows)
        ):
            continue
        _tracking(state, row, bugs)
    for cell in cells:
        _pair(state, cell)
    _bugs(state, measured, new_bugs)
    return state.actions


def applied(issues: Iterable[Issue], done: Iterable[tuple[Action, int]]) -> list[Issue]:
    """The managed ``issues`` once each action in ``done`` has changed the issue with the number paired with it.

    A ``create`` adds an open issue under its new number. The other kinds set the key, title and body, add the
    action's labels to those the issue has, and change the state as their kind says.
    """
    state = {issue.number: issue for issue in issues}
    for action, number in done:
        old = state.get(number)
        if action.kind == "create" or old is None:
            state[number] = Issue(
                number, action.key, "open", action.title, action.body, action.labels
            )
            continue
        labels = old.labels + tuple(
            label for label in action.labels if label not in old.labels
        )
        state[number] = replace(
            old,
            key=action.key,
            state={"close": "closed", "reopen": "open"}.get(action.kind, old.state),
            reason=action.reason if action.kind == "close" else old.reason,
            title=action.title,
            body=action.body,
            labels=labels,
        )
    return list(state.values())


def _superseded(action: Action, report: dict, github: GitHub) -> str:
    """Why ``action`` must not run, or ``""`` when it can.

    A reopening waits when a merged fix closed the issue and the report measured ``commit``, which does not contain
    that fix: a run that started before the merge must not undo it. A run on a commit with the fix decides again.
    """
    pair = action.key.startswith("pair/")
    commit = _matrix_commit(report) if pair else report.get("commit")
    if action.kind != "reopen" or not commit or action.number is None:
        return ""
    try:
        closer = github.closing_commit(action.number)
        if not closer or github.contains(commit, closer):
            return ""
    except RuntimeError:
        if pair and "matrix" in report:
            return f"could not verify the closing commit against matrix revision {commit[:12]}"
        # GitHub could not say, so the measurement decides as it does for an issue nothing closed.
        return ""
    return f"closed by {closer[:12]}, which the measured commit {commit[:12]} does not contain"


def reconcile(
    report: dict,
    github: GitHub,
    *,
    new_bugs: int = NEW_BUGS,
    dry_run: bool = False,
    log: Callable[[str], None] = print,
) -> list[Action]:
    """Plan and, unless ``dry_run``, apply, logging each action as it happens; returns the actions.

    A reopening of an issue that a fix newer than the report closed is left out and logged (:func:`_superseded`).
    """
    if report.get("pairs") and _matrix_commit(report) is None:
        log("skip   Pair issues have no valid matrix revision in this publication.")
    # Why each reopening checked so far waits, or "" when it goes ahead; the follow-up plan asks again.
    checked: dict[int | None, str] = {}

    done: list[tuple[Action, int]] = []
    skipped = set()

    def perform(planned: list[Action]) -> list[Action]:
        kept = []
        for action in planned:
            why = checked.get(action.number) if action.kind == "reopen" else ""
            if why is None:
                why = checked[action.number] = _superseded(action, report, github)
                if why:
                    log(f"{'skip':<6} {f'#{action.number}':<10} {action.title} ({why})")
            if why or action.number in skipped:
                continue
            if not dry_run:
                number = github.apply(action)
                if action.duplicate_of and number is None:
                    skipped.add(action.number)
                    log(
                        f"{'skip':<6} #{action.number} is no longer an unclaimed duplicate"
                    )
                    continue
                done.append((action, number))
            log(action.describe())
            kept.append(action)
        return kept

    known = github.managed()
    cells = {pair_key(cell) for cell in _pair_cells(report)}
    for issue in known:
        if (
            issue.key in cells
            and issue.state == "open"
            and _pair_previous(issue) is None
        ):
            log(
                f"skip   #{issue.number} has an incomplete pair checklist. "
                "Restore the failed checks from issue history before reconciling."
            )
    actions = perform(plan(report, known, github.repository, new_bugs))
    if any(action.kind == "create" for action, _ in done):
        # New bug issues have numbers now. The issue list can lag behind a creation, so use this run's changes.
        actions += perform(plan(report, applied(known, done), github.repository, 0))
    return actions
