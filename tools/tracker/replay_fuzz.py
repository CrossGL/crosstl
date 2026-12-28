"""Confirm historical fuzz crashes on the current checkout before handing them to the tracker."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKER = "tests.conformance.fuzz.worker"
MAX_INPUT = 2 * 1024 * 1024
BUDGET_SECONDS = 300
_ROUTE = re.compile(r"([a-z][a-z0-9]*)(?:->([a-z][a-z0-9]*))?")


def _job(folder: Path, signature: str, filename: str, importers: dict) -> dict:
    """Never mount the downloaded artifact in the worker."""
    route, status, detail = signature.split("|", 2)
    match = _ROUTE.fullmatch(route)
    if status != "crash" or not detail or not match:
        raise ValueError("Not a replayable crash")
    importer, backend = match.groups()
    if signature not in importers[importer]["newSignatures"]:
        raise ValueError("Contradictory importer")
    name = re.fullmatch(rf"{importer}-([0-9a-f]{{12}})(\.[A-Za-z0-9.]+)", filename)
    if not name:
        raise ValueError("Invalid reproducer name")
    directory = folder / "findings"
    path = directory / filename
    if (
        directory.is_symlink()
        or path.is_symlink()
        or not path.is_file()
        or path.stat().st_size > MAX_INPUT
    ):
        raise ValueError("Missing or unsafe reproducer")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest()[:12] != name[1]:
        raise ValueError("Reproducer digest mismatch")
    source = data.decode("utf-8")
    job = {"importer": importer, "backend": backend or "cgl"}
    if importer == "preprocessor":
        return {**job, "kind": "preprocess", "unit": json.loads(source)}
    return {**job, "kind": "translate", "extension": name[2], "source": source}


def isolated(job: dict, packages: Path) -> dict:
    """Expose only source code, dependencies and temporary scratch space."""
    command = [
        "docker",
        "run",
        "--rm",
        "-i",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit=64",
        "--memory=1g",
        "--cpus=1",
        "--user=65534:65534",
        "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=64m",
        "--workdir=/work",
        f"--volume={ROOT / 'crosstl'}:/work/crosstl:ro",
        f"--volume={ROOT / 'tests'}:/work/tests:ro",
        f"--volume={packages.resolve()}:/deps:ro",
        "--env=PYTHONPATH=/deps",
        "python:3.12-slim",
        "timeout",
        "-k",
        "2",
        "30",
        "python",
        "-B",
        "-m",
        WORKER,
    ]
    result = subprocess.run(
        command,
        input=json.dumps(job) + "\n",
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env={"PATH": os.defpath, "HOME": "/nonexistent"},
        timeout=60,
        check=True,
    )
    ready, outcome = result.stdout.splitlines()
    if json.loads(ready) != {"ready": True}:
        raise ValueError("Worker did not start")
    return json.loads(outcome)


def verify(folder: Path, current: str, packages: Path) -> None:
    """A historical campaign must reproduce each signature independently."""
    revision = folder / "commit.txt"
    if folder.is_symlink() or revision.is_symlink():
        raise ValueError("Invalid revision file")
    measured = revision.read_text(encoding="utf-8").strip()
    if not all(re.fullmatch("[0-9a-f]{40}", sha) for sha in (current, measured)):
        raise ValueError("Missing campaign or checkout revision")
    if current == measured:
        return

    (report,) = folder.rglob("summary.json")
    if report.is_symlink() or not report.resolve().is_relative_to(folder.resolve()):
        raise ValueError("Unsafe report path")
    summary = json.loads(report.read_text(encoding="utf-8"))
    findings = summary["new"]
    if not findings:
        return
    confirmed = {}
    unverified = 0
    deadline = time.monotonic() + BUDGET_SECONDS
    for signature, filename in sorted(findings.items()):
        if time.monotonic() >= deadline:
            unverified += 1
            continue
        try:
            job = _job(report.parent, signature, filename, summary["importers"])
            outcome = isolated(job, packages)
            if outcome["status"] == "crash" and outcome.get("signature") == signature:
                confirmed[signature] = filename
            elif outcome["status"] not in ("accepted", "refused", "rejected"):
                unverified += 1
        except (KeyError, OSError, TypeError, ValueError, subprocess.SubprocessError):
            unverified += 1

    print(f"Confirmed {len(confirmed)} of {len(findings)} older fuzz signatures.")
    if unverified:
        print(f"::warning::Skipped {unverified} unverified fuzz signatures.")
    # Keep the original evidence alongside the filtered report, with only one copy of each input.
    report.replace(report.with_name("campaign.json"))
    revision.replace(folder / "campaign-commit.txt")
    filtered = {**summary, "new": confirmed}
    report.write_text(json.dumps(filtered) + "\n", encoding="utf-8")
    revision.write_text(current + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("current")
    parser.add_argument("packages", type=Path)
    args = parser.parse_args()
    verify(args.folder, args.current, args.packages)
