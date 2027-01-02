"""Scheduled workflows that keep failing on main.

A single failure can be a flaky runner. Report repeated failures, allowing a single cancelled job between
two observed failures of the same step. Recovery requires every step known to have failed to pass.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from tools.coverage.github import GitHubError

from .. import text
from ..model import LABEL, MARKER, Finding, Scan, items_marker, items_of, make_key

MILESTONE = "Production ready"
STREAK = 2
_FAILED = {"failure", "timed_out", "startup_failure"}
# The job that only sums up the others.
_SUMMARY = re.compile(r"\bresult$", re.IGNORECASE)
_SCHEDULE = re.compile(r"^  schedule:", re.MULTILINE)


def scheduled(folder: Path) -> list[Path]:
    """The workflow files with a schedule."""
    return [
        path
        for path in sorted(folder.glob("*.yml"))
        if _SCHEDULE.search(path.read_text(encoding="utf-8"))
    ]


def _title(path: Path) -> str:
    found = re.search(r"^name: (.+)$", path.read_text(encoding="utf-8"), re.MULTILINE)
    return found.group(1).strip("\"' ") if found else path.stem


def failures(jobs: list[dict]) -> dict[str, str]:
    """The failed jobs of a run and the first step that failed in each."""
    found = {}
    for job in jobs:
        if job["conclusion"] in _FAILED and not _SUMMARY.search(job["name"]):
            steps = [
                step["name"]
                for step in job.get("steps") or ()
                if step.get("conclusion") in _FAILED
            ]
            # Two instances can share a display name. Only attribute a step when both agree.
            name = job["name"]
            first = steps[0] if steps else ""
            found[name] = first if found.get(name, first) == first else ""
    return found


def _key(path: Path, job: str) -> str:
    return make_key("run", path.stem, text.digest(job))


def _mlx_guidance(path: Path, job: str, step: str) -> tuple[str, ...]:
    """Identify the scheduled route without guessing which worker or transform failed."""
    if (
        path.name != "demo-project-testing.yml"
        or step != "Execute unchanged upstream op tests"
    ):
        return ()
    match = re.fullmatch(
        r"MLX upstream op tests \((opengl|directx|metal), ([a-z][a-z0-9-]{0,63})\)", job
    )
    if not match:
        return ()
    route = {"opengl": "OpenGL (GLSL)", "directx": "DirectX (HLSL)", "metal": "Metal"}
    guidance = (
        f"- This job tests MLX Metal kernels on {route[match[1]]}. Check the CPU and native worker results separately.",
        "- Take the run seed from the top-level `seed` in the artifact's `evidence/evidence.json`. "
        f"Pass it as `--seed` to `verify_upstream_ops` with the same packages and `--group {match[2]}`. "
        "The `test seed` in a worker log applies to one test.",
    )
    if match[2] == "array":
        family, module = "gather or scatter", "gather_packages"
        detail = "The entry selects the indexing specialization. The command rebuilds it without running the array test."
    elif match[2] == "fft":
        family, module = "FFT", "fft_packages"
        detail = "The source entry alone omits the transform length and direction."
    elif re.fullmatch(r"attention(?:-[23]|-sweep-[123])?", match[2]):
        return guidance + (
            "- Look for `Failed subtest` beside the worker error or `failedSubtests` in "
            "`evidence/cpu/upstream.json` or `evidence/native/upstream.json`. When present, the first "
            "set of parameters belongs to that error. A later `FAIL` header may describe a different case.",
        )
    else:
        return guidance
    return guidance + (
        f"- For a native {family} translation failure, look for `Reproduce with` in the linked step. "
        f"Check out the reported MLX revision in `mlx-upstream` and run the complete `{module}` "
        f"command from the CrossTL root. Its target must be `{match[1]}`. "
        "If the command is missing or incomplete, inspect `evidence/native.stderr` in the artifacts. "
        f"{detail}",
    )


_UPLOAD = "Retain upstream op execution evidence"


def _skipped_upload(run: dict, job: dict, failed: dict) -> bool:
    """Only a completed upload step from the failed attempt can establish a skip."""
    steps = job.get("steps") or ()
    uploads = [s for s in steps if s.get("name") == _UPLOAD]
    number = failed.get("number")
    attempt = run.get("run_attempt")
    return (
        run.get("path") == ".github/workflows/demo-project-testing.yml"
        and run.get("event") == "schedule"
        and run.get("head_branch") == job.get("head_branch") == "main"
        and run.get("head_sha") == job.get("head_sha")
        and type(attempt) is int
        and attempt > 0
        and type(job.get("run_attempt")) is int
        and job.get("run_attempt") == attempt
        and all(item.get("status") == "completed" for item in (run, job, failed))
        and sum(s.get("name") == failed.get("name") for s in steps) == 1
        and len(uploads) == 1
        and uploads[0].get("status") == "completed"
        and uploads[0].get("conclusion") == "skipped"
        and type(number) is int
        and type(uploads[0].get("number")) is int
        and 0 < number < uploads[0]["number"]
    )


@dataclass(frozen=True)
class _Example:
    failure: str
    artifacts: str
    commit: str
    skipped_upload: bool

    def lines(self, path: Path, job: str, step: str) -> list[str]:
        guidance = _mlx_guidance(path, job, step)
        if guidance and self.skipped_upload:
            return [
                f"{self.failure} for {self.commit}.",
                f"- {text.code(_UPLOAD)} was skipped. Open {text.code(step)} in the linked job log "
                "and check the final messages from the worker and runner.",
            ]
        return [f"{self.failure} and {self.artifacts} for {self.commit}.", *guidance]


def _examples(run: dict, jobs: list[dict], repository: str) -> dict[str, _Example]:
    """Point to one observed failure without fetching logs or trusting URLs in job data."""
    number, sha = run["id"], run.get("head_sha")
    if (
        type(number) is not int
        or number < 1
        or not isinstance(sha, str)
        or not re.fullmatch("[0-9a-f]{40}", sha)
        or not re.fullmatch(r"[\w.-]+/[\w.-]+", repository)
    ):
        return {}
    base = f"https://github.com/{repository}/actions/runs/{number}"
    names = Counter(job["name"] for job in jobs)
    examples = {}
    for job in jobs:
        name, identifier = job["name"], job.get("id")
        if (
            names[name] != 1
            or job["conclusion"] not in _FAILED
            or type(identifier) is not int
            or identifier < 1
            or job.get("run_id") != number
            or job.get("head_sha", sha) != sha
        ):
            continue
        failed = next(
            (s for s in job.get("steps") or () if s.get("conclusion") in _FAILED),
            {},
        )
        step = failed.get("number")
        anchor = f"#step:{step}:1" if type(step) is int and step > 0 else ""
        examples[name] = _Example(
            f"- [Example failure]({base}/job/{identifier}{anchor})",
            f"[run artifacts]({base}#artifacts)",
            text.code(sha),
            _skipped_upload(run, job, failed),
        )
    return examples


_EXAMPLE = re.compile(
    r"(?<=### Where to look\n\n)^- \[Example failure\]\("
    r"(?P<run>https://github\.com/(?P<repo>[\w.-]+/[\w.-]+)/actions/runs/[1-9][0-9]*)"
    r"/job/[1-9][0-9]*(?:#step:[1-9][0-9]*:1)?\)"
    r"(?: and \[run artifacts\]\((?P=run)#artifacts\)"
    rf"|(?= [^\n]*\n- {re.escape(text.code(_UPLOAD))} was skipped\.))"
    r" for `[0-9a-f]{40}`\.\n",
    re.MULTILINE,
)


def same_failure(existing: str, proposed: str) -> bool:
    """Keep the example that led to the issue if only the run, job or commit changed."""
    example = _EXAMPLE.search(existing)
    if (
        not example
        or f"https://github.com/{example['repo']}/actions/workflows/" not in proposed
    ):
        return False
    return _EXAMPLE.sub("", existing, count=1) == _EXAMPLE.sub("", proposed, count=1)


def previous_steps(key: str, body: str) -> frozenset[str] | None:
    """Older individual job reports named their failed steps only in the opening paragraph."""
    paragraph = body.replace("\r\n", "\n").partition("\n\n")[0]
    job = re.search(
        r"^The job `([^`\n]+)` of .* scheduled runs on `main`(?:, in the step `([^`\n]+)`)?\.$",
        paragraph,
        re.MULTILINE,
    )
    # A grouped report without its item marker, or an edited job name, cannot establish recovery.
    if not job or key.rpartition("/")[2] != text.digest(job[1]):
        return None
    steps = [job[2]] if job[2] else []
    for prefix in (
        "The runs first failed in different steps, ",
        "One run first failed in ",
    ):
        if mixed := paragraph.partition("\n" + prefix)[2]:
            steps.extend(re.findall(r"`([^`\n]+)`", mixed))
    return frozenset(text.digest(job[1], step) for step in steps)


_Shards = dict[tuple[str, str], tuple[str, str]]


def _target_shards(
    identifier: str, name: str, groups: list, targets: list, steps: list
) -> _Shards:
    """A group-prefix condition identifies a shared step, never every failure of its jobs."""
    shards = {}
    names = [step.get("name") for step in steps]
    for step in steps:
        check = step.get("name")
        condition = re.fullmatch(
            r"startsWith\(matrix\.group, '([\w-]+)'\)", str(step.get("if"))
        )
        if not condition or not check or names.count(check) != 1:
            continue
        family = condition[1]
        # Require an explicit base group and its named variants in this matrix.
        members = [g for g in groups if g == family or str(g).startswith(f"{family}-")]
        if family not in members or len(members) < 2:
            continue
        for target in targets:
            for group in members:
                job = f"{name} ({target}, {group})"
                shards[job, check] = (identifier, f"{family} ({target})")
    return shards


def _shards(path: Path) -> _Shards:
    """Map declared matrix jobs and shared steps to their reporting families."""
    suffix = " (${{ matrix.os }}, ${{ matrix.group }})"
    target_suffix = " (${{ matrix.target }}, ${{ matrix.group }})"
    source = path.read_text(encoding="utf-8")
    if suffix not in source and target_suffix not in source:
        return {}
    # Only the planning action installs PyYAML. Triage and claim commands use the standard library.
    import yaml

    shards = {}
    for identifier, spec in yaml.safe_load(source)["jobs"].items():
        name = spec.get("name", "")
        matrix = spec.get("strategy", {}).get("matrix", {})
        if not isinstance(matrix, dict) or not isinstance(matrix.get("group"), list):
            continue
        groups = matrix["group"]
        if name.endswith(target_suffix) and isinstance(matrix.get("target"), list):
            shards.update(
                _target_shards(
                    identifier,
                    name.removesuffix(target_suffix),
                    groups,
                    matrix["target"],
                    spec.get("steps", []),
                )
            )
        platforms = matrix.get("os")
        if not name.endswith(suffix) or not isinstance(platforms, list):
            continue
        families = defaultdict(list)
        for group in groups:
            family, _, number = str(group).rpartition("-")
            if family and number.isdecimal():
                families[family].append(group)
        for family, members in families.items():
            if len(members) < 2 or set(members) != {
                f"{family}-{i}" for i in range(len(members))
            }:
                continue
            for os in platforms:
                for group in members:
                    job = f"{name.removesuffix(suffix)} ({os}, {group})"
                    shards[job, ""] = (identifier, family)
    return shards


def _finding(
    path: Path,
    job: str,
    step: str,
    repository: str,
    *,
    matrix: str = "",
    members: tuple[str, ...] = (),
    mixed_steps: tuple[str, ...] = (),
    pending_names: tuple[tuple[str, str], ...] = (),
    interrupted: bool = False,
    example: _Example | None = None,
    legacy: bool = False,
    previous: tuple[Finding, ...] = (),
) -> Finding:
    workflow = _title(path)
    history = (
        f"https://github.com/{repository}/actions/workflows/{path.name}"
        "?query=event%3Aschedule+branch%3Amain"
    )
    attempts = "scheduled attempts with a result" if interrupted else "scheduled runs"
    if matrix:
        key = make_key("run", path.stem, "matrix", text.digest(matrix, job, step))
        title = f"{workflow} {job} shards fail in {step}"
        markers = [
            MARKER.format(key),
            items_marker(text.digest(name, step) for name in members),
        ]
        description = [
            f"The following jobs in the {text.code(matrix)} matrix of [{workflow}]({history}) failed in "
            f"{text.code(step)} in each of the last {STREAK} {attempts} on `main`.",
            "",
            *text.bullets((text.code(name) for name in members), 30),
        ]
        done = "Every affected job runs the step successfully on a scheduled run."
    else:
        key = _key(path, job)
        title = f"{workflow}: the scheduled job {job} keeps failing on main"
        markers = [MARKER.format(key)]
        steps = (step,) if step else mixed_steps
        if steps and not legacy:
            markers.append(items_marker(text.digest(job, name) for name in steps))
        description = [
            f"The job {text.code(job)} of the [{workflow}]({history}) workflow failed in each of its last"
            f" {STREAK} {attempts} on `main`"
            + (f", in the step {text.code(step)}." if step else "."),
        ]
        if len(mixed_steps) == 1:
            description.append(
                f"One run first failed in {text.code(mixed_steps[0])}. "
                "The other run did not identify a single failing step."
            )
        elif mixed_steps:
            names = text.names(text.code(s) for s in mixed_steps)
            description.append(f"The runs first failed in different steps, {names}.")
        done = "The next scheduled run passes this job. Fix what it found; do not skip the check."
    if interrupted:
        description.append(
            "A cancelled attempt between the failures did not count as a result."
        )
    return Finding(
        key,
        text.short(title),
        text.body(
            markers,
            [
                description,
                [
                    "### Where to look",
                    "",
                    *(example.lines(path, job, step) if example else []),
                    f"- The [scheduled runs]({history}): open the newest and the job's log",
                    f"- The workflow: `.github/workflows/{path.name}`, whose first comment says what it checks",
                    "- `.github/TESTING.md` describes every workflow and how to run its checks locally",
                ],
                [
                    "### Done when",
                    "",
                    done,
                ],
            ],
            repository,
            "each affected job passes" if matrix else "a scheduled run passes the job",
        ),
        (
            LABEL,
            "bug",
            "ci-failure",
            "area:ci",
            "priority:high",
            "effort:medium",
            "help wanted",
        ),
        parent="epic/quality",
        milestone=MILESTONE,
        weight=10,
        pending_names=pending_names,
        previous=previous,
    )


def _passed(entries: list[dict]) -> set[str]:
    """Require explicit success for every job or step sharing the same display name."""
    names = {entry["name"] for entry in entries}
    return names - {
        entry["name"] for entry in entries if entry.get("conclusion") != "success"
    }


def _passed_steps(jobs: list[dict], passed: set[str]) -> set[str]:
    """A skipped step or a duplicate job missing the step cannot prove recovery."""
    by_job: dict[str, set[str]] = {}
    for job in jobs:
        name = job["name"]
        if name in passed:
            steps = _passed(job.get("steps") or [])
            by_job[name] = by_job.get(name, steps) & steps
    return {text.digest(job, step) for job, steps in by_job.items() for step in steps}


def _steps(run: dict, jobs: list[dict], conclusions: set[str]) -> set[tuple[str, str]]:
    """Only uniquely named jobs and steps from the measured attempt can bridge an interruption."""
    counts = Counter(job["name"] for job in jobs)
    result = set()
    for job in jobs:
        name = job["name"]
        if (
            counts[name] != 1
            or _SUMMARY.search(name)
            or job["conclusion"] not in conclusions
            or job.get("run_id") != run["id"]
            or job.get("run_attempt") != 1
            or job.get("head_branch") != "main"
            or job.get("head_sha") != run["head_sha"]
            or job.get("status") != "completed"
        ):
            continue
        steps = job.get("steps") or []
        stopped = [s for s in steps if s.get("conclusion") in _FAILED | {"cancelled"}]
        if len(stopped) != 1:
            continue
        step = stopped[0]
        if (
            step.get("name")
            and step.get("status") == "completed"
            and step["conclusion"] in conclusions
            and sum(s.get("name") == step["name"] for s in steps) == 1
        ):
            result.add((name, step["name"]))
    return result


def _interrupted(
    path: Path,
    history: list[dict],
    batches: list[list[dict]],
    jobs: Callable[[int], list[dict]],
) -> set[str]:
    """One cancelled leg in a failed workflow is neither a pass nor a failure."""
    if len(batches) != 2 or len(history) < 3:
        return set()
    recent = history[:3]
    workflow = recent[0].get("workflow_id")
    if (
        not workflow
        or len({run.get("id") for run in recent}) != 3
        or any(
            not run.get("id")
            or run.get("workflow_id") != workflow
            or run.get("path") != f".github/workflows/{path.name}"
            or run.get("event") != "schedule"
            or run.get("head_branch") != "main"
            or not run.get("head_sha")
            or run.get("run_attempt") != 1
            or run.get("status") != "completed"
            or run.get("conclusion") not in _FAILED
            for run in recent
        )
    ):
        return set()
    current, middle, earlier = recent
    matches = _steps(middle, batches[1], {"cancelled"})
    if not matches:
        return set()
    matches &= _steps(current, batches[0], _FAILED)
    if not matches:
        return set()
    try:
        previous = jobs(earlier["id"])
    except GitHubError as error:
        print(f"::warning::Could not check interrupted jobs in {path.name}: {error}")
        return set()
    return {name for name, _ in matches & _steps(earlier, previous, _FAILED)}


def _step_names(job: str, batches: list[list[dict]]) -> tuple[tuple[str, str], ...]:
    """A skipped step can name an earlier failure, but never establish recovery."""
    attempts = []
    for batch in batches:
        jobs = [entry for entry in batch if entry["name"] == job]
        if len(jobs) != 1:
            return ()
        names = defaultdict(list)
        for step in jobs[0].get("steps") or ():
            label = step.get("name")
            if isinstance(label, str) and label:
                names[text.digest(job, label)].append(label)
        attempts.append(
            {(key, labels[0]) for key, labels in names.items() if len(labels) == 1}
        )
    # Only display the same unambiguous, unabridged check name from both attempts.
    return tuple(
        sorted(
            (key, name)
            for key, name in set.intersection(*attempts)
            if text.short(name) == name and "`" not in name
        )
    )


def _repeated(
    path: Path,
    batches: list[list[dict]],
    shards: _Shards,
    repository: str,
    examples: dict[str, _Example],
    interrupted: set[str],
) -> list[Finding]:
    findings = []
    groups = defaultdict(list)
    failed = [failures(batch) for batch in batches]
    repeated = set.intersection(*(set(batch) for batch in failed))
    for name in sorted(repeated | interrupted):
        steps = {batch[name] for batch in failed if name in batch}
        step = failed[0][name] if len(steps) == 1 else ""
        shard = shards.get((name, "")) or shards.get((name, step))
        if not shard:
            # A timeout can omit the failed step. Keep each known step for recovery,
            # without claiming that it failed in both runs.
            mixed = tuple(sorted(steps - {""})) if not step else ()
            findings.append(
                _finding(
                    path,
                    name,
                    step,
                    repository,
                    mixed_steps=mixed,
                    pending_names=_step_names(name, batches),
                    interrupted=name in interrupted,
                    example=examples.get(name),
                )
            )
        elif step:
            matrix, family = shard
            groups[matrix, family, step].append(name)
    for (matrix, family, step), members in sorted(groups.items()):
        previous = []
        for name in members:
            previous.append(_finding(path, name, step, repository, legacy=True))
            if (name, step) in shards:
                # Target groups may have individual reports from after step markers were introduced.
                previous.append(_finding(path, name, step, repository))
        findings.append(
            _finding(
                path,
                family,
                step,
                repository,
                matrix=matrix,
                members=tuple(members),
                interrupted=not interrupted.isdisjoint(members),
                example=next(
                    (examples[name] for name in members if name in examples), None
                ),
                previous=tuple(previous),
            )
        )
    return findings


def _prefer_repeated(path, repository, findings, recent, batches, active):
    """Break ties within one workflow, without measuring recovery from an unfinished run."""
    if len(findings) < 2 or active is None:
        return findings

    def eligible(run):
        return (
            run.get("workflow_id")
            and run["workflow_id"] == recent[0]["workflow_id"]
            and run.get("path") == f".github/workflows/{path.name}"
            and run.get("event") == "schedule"
            and run.get("head_branch") == "main"
            and run.get("repository", {}).get("full_name") == repository
            and run.get("head_repository", {}).get("full_name") == repository
            and re.fullmatch("[0-9a-f]{40}", run.get("head_sha", ""))
            and run.get("run_attempt") == 1
        )

    try:
        if len({run["id"] for run in recent}) != len(recent) or any(
            not eligible(run)
            or run.get("status") != "completed"
            or run.get("conclusion") != "failure"
            for run in recent
        ):
            return findings
        # Only identical, unambiguous failing steps can influence the order.
        # A timeout or an intervening cancellation contributes no preference.
        matched = set.intersection(
            *(_steps(run, jobs, {"failure"}) for run, jobs in zip(recent, batches))
        )
        if not matched:
            return findings
        latest = recent[0]
        pending = active(path.name, latest["id"])
        if not pending:
            return findings
        run, jobs = pending
        if (
            not eligible(run)
            or run["id"] <= latest["id"]
            or run["run_number"] <= latest["run_number"]
            or run["created_at"] <= latest["created_at"]
            or run["status"] not in ("queued", "in_progress")
            or run["conclusion"] is not None
        ):
            return findings
        matched &= _steps(run, jobs, {"failure"})
    except (GitHubError, AttributeError, LookupError, TypeError, ValueError) as error:
        print(f"::warning::Using the ordinary filing order for {path.name}: {error}")
        return findings

    confirmed = {text.digest(job, step) for job, step in matched}
    prefix = make_key("run", path.stem) + "/"
    return [
        (
            replace(finding, order_prefix=prefix)
            if (items := items_of(finding.body)) and items <= confirmed
            else finding
        )
        for finding in findings
    ]


def scan(
    workflows: list[Path],
    runs: Callable[[str, int], list[dict]],
    jobs: Callable[[int], list[dict]],
    repository: str,
    *,
    active: Callable[[str, int], tuple[dict, list[dict]] | None] | None = None,
) -> list[Scan]:
    """``runs`` and ``jobs`` are the client's calls that list a workflow's scheduled runs and a run's jobs."""
    scans = []
    for path in workflows:
        history = runs(path.name, 10)
        finished = [r for r in history if r["conclusion"] != "cancelled"]
        latest = finished[:STREAK]
        findings = []
        measured = set()
        observed = set()
        if latest and latest[0]["conclusion"] in _FAILED | {"success"}:
            current = jobs(latest[0]["id"])
            # A green workflow can skip the affected job. A red one can pass it.
            passed = _passed(current)
            measured.update(_key(path, name) for name in passed)
            observed = _passed_steps(current, passed)
            shards = _shards(path)
            if shards:
                measured.add(f"{make_key('run', path.stem, 'matrix')}/")
            if len(latest) == STREAK and all(
                run["conclusion"] in _FAILED for run in latest
            ):
                batches = [current] + [jobs(run["id"]) for run in latest[1:]]
                # Align the window with the first job batch. Ignore newer cancelled workflows,
                # but keep any cancellations between measurements in the interruption check.
                start = history.index(latest[0])
                findings = _repeated(
                    path,
                    batches,
                    shards,
                    repository,
                    _examples(latest[0], current, repository),
                    _interrupted(path, history[start:], batches, jobs),
                )
                findings = _prefer_repeated(
                    path, repository, findings, history[:STREAK], batches, active
                )
                measured.update(finding.key for finding in findings)
        scans.append(
            Scan(
                "scheduled runs",
                findings,
                tuple(sorted(measured)),
                "The job passed in a scheduled run again, so the issue is closed.",
                commit=latest[0].get("head_sha", "") if latest else "",
                observed=frozenset(observed),
            )
        )
    return scans
