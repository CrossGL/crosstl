"""Translate the third-party corpus to every target, check each artifact natively and score the result.

Every (unit, target) cell gets one outcome:

- ``usable``: the target's checker accepts the artifact, it declares an entry point and carries no fallback marker;
- ``degraded``: accepted, but a fallback marker shows a lost construct, or no entry point survived;
- ``refused``: CrossTL raised a typed diagnostic;
- ``invalid``: the target's checker rejects the artifact;
- ``translator-error``, ``timeout``, ``worker-crash``: an untyped exception, the time limit, or a dead process;
- ``validator-timeout``, ``unvalidated``, ``harness-error``: the cell could not be checked.

A cell is feasible when the target profile can express every stage of the unit, partial when it can express
some, and infeasible otherwise. The GLSL checker uses Vulkan for ray, task and mesh stages. Usable shares
are computed over feasible cells. Translation latency is measured
inside a persistent worker around ``crosstl.translate`` alone, and its median, p95 and maximum wall time and its
p95 CPU time per source language are checked against ``budgets.json``. The scoreboard records one outcome code per cell; a run fails when a cell in its scope
is worse than recorded, a cell cannot be checked, or a latency budget is exceeded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import queue
import re
import signal
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from ..toolchains import CACHE, profile
from . import checks
from .manifest import HERE, MANIFEST, STAGES, load, manifest_digest, rebuild

REPOSITORY = HERE.parents[2]
BUDGETS = HERE / "budgets.json"
SCOREBOARDS = HERE / "scoreboards"
SCHEMA = 1
TARGETS = ("metal", "hlsl", "glsl", "essl", "spirv")
BACKENDS = {
    "metal": "metal",
    "hlsl": "directx",
    "glsl": "opengl",
    "essl": "webgl",
    "spirv": "vulkan",
}
SOURCE_BACKENDS = {
    "cuda": "cuda",
    "glsl": "opengl",
    "hlsl": "directx",
    "metal": "metal",
    "spirv": "vulkan",
}
EXTENSIONS = {
    "metal": ".metal",
    "hlsl": ".hlsl",
    "glsl": ".glsl",
    "essl": ".essl.glsl",
    "spirv": ".spvasm",
}
GRAPHICS = {"vertex", "fragment"}
# Stages each target language can express (MSL 4: no geometry stage; its tessellation and ray tracing use other
# programming models; desktop GLSL 4.60 core has no mesh or ray-tracing stages; GLSL ES 3.00 is WebGL 2).
TARGET_STAGES = {
    "metal": {"compute", "mesh", "task"} | GRAPHICS,
    "hlsl": set(STAGES),
    "glsl": {"compute", "geometry", "tess_control", "tess_eval"} | GRAPHICS,
    "essl": set(GRAPHICS),
    "spirv": set(STAGES),
}
CODES = {
    "usable": "U",
    # A file too large to translate whole in the time limit: the kernels of its sample are usable (kernel_samples.py).
    "sampled": "S",
    "refused": "R",
    "degraded": "D",
    "invalid": "I",
    "translator-error": "E",
    "timeout": "T",
    "worker-crash": "C",
    "validator-timeout": "V",
    "unvalidated": "N",
    "harness-error": "H",
}
OUTCOMES = {code: outcome for outcome, code in CODES.items()}
# Lower is better. A typed refusal beats any output that is wrong or unusable; unchecked cells rank last.
RANK = {
    **{"U": 0, "S": 1, "R": 2, "D": 3, "I": 4, "E": 5, "T": 5, "C": 5},
    **{"V": 6, "N": 6, "H": 6},
}
UNCHECKED = {"V", "N", "H"}


def feasibility(stages, target):
    """Language support alone, with desktop core rules for GLSL."""
    expressible = set(stages) & TARGET_STAGES[target]
    if expressible == set(stages):
        return "feasible"
    return "partial" if expressible else "infeasible"


def checked_feasibility(stages, target):
    """Use the corpus checker's stage profile even if translation stops before compilation."""
    if target == "glsl" and checks.glsl_environment(stages):
        return "feasible"
    return feasibility(stages, target)


def cell_id(unit, target):
    return f"{unit.id}|{target}"


class Worker:
    """One persistent translation process; a timed-out or dead process is replaced before the next job."""

    def __init__(self, timeout, module="tests.conformance.corpus.worker"):
        self.timeout = timeout
        self.module = module
        self.child = None
        self.lines = None

    def _start(self):
        environment = {**os.environ, "PYTHONPATH": str(REPOSITORY)}
        self.child = subprocess.Popen(
            [sys.executable, "-m", self.module],
            cwd=REPOSITORY,
            env=environment,
            start_new_session=os.name == "posix",
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
        )
        self.lines = queue.Queue()
        threading.Thread(
            target=self._read, args=(self.child, self.lines), daemon=True
        ).start()
        ready = self.lines.get(timeout=300)
        if ready is None:
            raise RuntimeError(f"The worker {self.module} exited during start-up")

    @staticmethod
    def _read(child, lines):
        for line in child.stdout:
            lines.put(line)
        lines.put(None)

    def stop(self):
        if self.child is None:
            return
        if os.name == "posix":
            # A timeout must stop the entry processes as well as the parent
            # before its replacement can start writing the next artifact.
            try:
                os.killpg(self.child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        elif self.child.poll() is None:
            self.child.kill()
        code = self.child.wait()
        self.child = None
        return code

    def translate(self, job):
        if self.child is None or self.child.poll() is not None:
            self.stop()
            self._start()
        self.child.stdin.write(json.dumps(job) + "\n")
        self.child.stdin.flush()
        try:
            line = self.lines.get(timeout=self.timeout)
        except queue.Empty:
            self.stop()
            return {"status": "timeout", "seconds": float(self.timeout)}
        if line is None:
            code = self.stop()
            return {
                "status": "worker-crash",
                "message": f"worker exited with status {code}",
            }
        return json.loads(line)


def load_translations(journal):
    """Translation results already appended to ``journal`` by an earlier, possibly interrupted, run."""
    done = {}
    if journal is not None and journal.is_file():
        for line in journal.read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue  # a line cut short when the run was killed
            done[entry.pop("id")] = entry
    return done


def _sample_receipt(entry, request):
    """A changed or incomplete selection must never resume as the whole file."""
    selection = (
        request.get("sampleSource"),
        request["kernelSample"],
        entry["status"],
        entry.get("kernels"),
        entry.get("entryArtifacts"),
    )
    return hashlib.sha256(json.dumps(selection, sort_keys=True).encode()).hexdigest()


def _same_selection(entry, request):
    count = request.get("kernelSample")
    if entry.get("kernelSample") != count:
        return False
    if count:
        return entry.get("sampleReceipt") == _sample_receipt(entry, request)
    # Older samples recorded only the total kernel count. Older failures
    # did not record whether the worker was sampling.
    return (
        entry.get("kernels") is None
        and "sampleReceipt" not in entry
        and (
            entry.get("status") == "translated"
            or "kernelSample" in entry
            or "kernelSample" not in request
        )
    )


def translate_all(jobs, workers, timeout, progress=None, journal=None):
    """Run every job on ``workers`` persistent processes; the longest-expected jobs start first.

    Each result is appended to ``journal`` as it arrives, and jobs already recorded there are not run again, so
    an interrupted measurement resumes where it stopped.
    """
    results, lock = load_translations(journal), threading.Lock()
    artifacts = {job["id"]: Path(job["artifact"]) for job in jobs}
    requests = {job["id"]: job for job in jobs}
    # A recorded translation counts only while its artifacts are still on disk.
    results = {
        identity: entry
        for identity, entry in results.items()
        if identity in artifacts
        and entry.get("entryWorkers", 1) == requests[identity].get("entryWorkers", 1)
        and entry.get("sourceOptions", {})
        == requests[identity].get("sourceOptions", {})
        and _same_selection(entry, requests[identity])
        and (
            entry.get("status") != "translated"
            or all(
                path.is_file()
                for path in translated_artifacts(entry, artifacts[identity])
            )
        )
    }
    pending = queue.Queue()
    for job in sorted(
        jobs, key=lambda job: (job["sourceLanguage"] != "metal", job["id"])
    ):
        if job["id"] not in results:
            pending.put(job)
    handle = journal.open("a", encoding="utf-8") if journal is not None else None
    if (
        handle is not None
        and handle.tell()
        and not journal.read_bytes().endswith(b"\n")
    ):
        handle.write("\n")  # end the line a killed run left unfinished

    def drain():
        worker = Worker(timeout)
        try:
            while True:
                try:
                    job = pending.get_nowait()
                except queue.Empty:
                    return
                result = worker.translate(job)
                if "entryWorkers" in job:
                    result["entryWorkers"] = job["entryWorkers"]
                if job.get("sourceOptions"):
                    result["sourceOptions"] = job["sourceOptions"]
                if "kernelSample" in job:
                    result["kernelSample"] = job["kernelSample"]
                    if job["kernelSample"]:
                        result["sampleReceipt"] = _sample_receipt(result, job)
                with lock:
                    results[job["id"]] = result
                    if handle is not None:
                        handle.write(json.dumps({"id": job["id"], **result}) + "\n")
                        handle.flush()
                    if progress:
                        progress(len(results), len(jobs))
        finally:
            worker.stop()

    threads = [threading.Thread(target=drain) for _ in range(max(1, workers))]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        if handle is not None:
            handle.close()
    return results


def translated_artifacts(translation, artifact):
    """The artifacts of a translated cell: one, or one per entry when the target holds one entry per stage."""
    entries = translation.get("entryArtifacts")
    if entries:
        return [Path(entry["artifact"]) for entry in entries]
    return [Path(artifact)]


def check_translation(translation, artifact, target, stages):
    """The native verdict of a translated cell; an entry-per-artifact cell is accepted only if every entry is."""
    entries = translation.get("entryArtifacts")
    if not entries:
        return checks.check(artifact, target, stages)
    commands, logs = [], []
    for entry in entries:
        verdict = checks.check(entry["artifact"], target, (entry["stage"],))
        commands.extend(verdict["commands"])
        if verdict["verdict"] != "accepted":
            log = f"entry {entry['entry']}: {verdict['log']}"
            return {**verdict, "commands": commands, "log": log}
        logs.append(verdict["log"])
    return {"verdict": "accepted", "commands": commands, "log": "\n".join(logs)}


def classify(translation, verdict, artifact, target, *, stages=(), entry=None):
    """Outcome of one cell from its translation result and native verdict."""
    status = translation["status"]
    if status != "translated":
        return status
    if verdict["verdict"] == "accepted":
        paths = translated_artifacts(translation, artifact)
        # Every artifact must declare its entry point.
        usable = all(
            checks.count_entries(
                path.read_text(errors="replace"), target, stages=stages, entry=entry
            )
            > 0
            for path in paths
        )
        if translation.get("markers", 0) != 0 or not usable:
            return "degraded"
        return "sampled" if translation.get("kernels") else "usable"
    return {
        "rejected": "invalid",
        "timeout": "validator-timeout",
        "unavailable": "unvalidated",
    }.get(verdict["verdict"], "harness-error")


def _keep_full_checks(unit, recorded):
    """A host that has checked the whole file must keep checking it, including when timing it again."""
    if not unit.kernel_samples:
        return unit
    samples = {
        target: count
        for target, count in unit.kernel_samples.items()
        if recorded.get(cell_id(unit, target)) != CODES["usable"]
    }
    return replace(unit, kernel_samples=samples)


def translation_job(unit, target, output, *, entry_workers=1):
    """The request of a worker process to translate ``unit`` for ``target`` into ``output``."""
    artifact = output / "artifacts" / unit.slice / f"{unit.path}{EXTENSIONS[target]}"
    return {
        "id": cell_id(unit, target),
        "source": str(unit.file),
        "sourceLanguage": unit.language,
        "sourceBackend": SOURCE_BACKENDS[unit.language],
        "backend": BACKENDS[target],
        "artifact": str(artifact),
        "includeDirs": list(unit.include_dirs),
        "defines": unit.defines,
        "sourceOptions": unit.source_options,
        **(
            {"entryWorkers": entry_workers}
            if target == "glsl" and entry_workers > 1
            else {}
        ),
        "kernelSample": unit.kernel_samples.get(target),
        **({"sampleSource": unit.sha256} if target in unit.kernel_samples else {}),
    }


def first_errors(log, limit=5):
    """The first ``limit`` different errors that a checker's ``log`` names, without their places in the file."""
    found = {}
    for line in (log or "").splitlines():
        match = re.search(r"\berror:\s*(.+)", line, re.IGNORECASE)
        if match:
            found.setdefault(match[1].strip()[:300])
    return list(found)[:limit]


def measure(
    units,
    targets,
    output,
    workers,
    timeout,
    progress=None,
    resume=False,
    *,
    entry_workers=1,
):
    """Translate, check and classify every (unit, target) cell; returns the cell records.

    Translation results are journalled in ``translations.jsonl``; ``resume`` keeps the ones already there.
    """
    journal = output / "translations.jsonl"
    if not resume and journal.exists():
        journal.unlink()
    jobs, cells = [], {}
    for unit in units:
        for target in targets:
            job = translation_job(unit, target, output, entry_workers=entry_workers)
            cells[job["id"]] = (unit, target, Path(job["artifact"]))
            jobs.append(job)
    translations = translate_all(jobs, workers, timeout, progress, journal)

    def one(identity):
        unit, target, artifact = cells[identity]
        translation = translations[identity]
        verdict = (
            check_translation(translation, artifact, target, unit.stages)
            if translation["status"] == "translated"
            else {"verdict": None, "commands": [], "log": ""}
        )
        # Record the request even if the worker failed before it could name
        # its selected entries. A selection that spans the whole file still
        # gives a full verdict, as in classify().
        sample = None
        if translation.get("kernelSample") and (
            translation["status"] != "translated" or translation.get("kernels")
        ):
            sample = {
                "count": translation["kernelSample"],
                "sha256": unit.sha256,
                "entries": [
                    entry["entry"] for entry in translation.get("entryArtifacts", ())
                ],
            }
        record = {
            "cell": identity,
            "slice": unit.slice,
            "unit": unit.path,
            "language": unit.language,
            "tag": unit.tag,
            "target": target,
            "stages": list(unit.stages),
            "feasibility": checked_feasibility(unit.stages, target),
            "outcome": classify(
                translation,
                verdict,
                artifact,
                target,
                stages=unit.stages,
                entry=unit.entry,
            ),
            "seconds": translation.get("seconds"),
            "cpuSeconds": translation.get("cpuSeconds"),
            "entryWorkers": translation.get("entryWorkers", 1),
            "markers": translation.get("markers"),
            # Of a file that is measured by a sample: the kernels it holds.
            "kernels": translation.get("kernels"),
            "sample": sample,
            "diagnosticCode": translation.get("diagnosticCode"),
            "exception": translation.get("exception"),
            # A diagnostic starts with its reason; a checker's log ends with its errors.
            "message": (
                (translation.get("message") or "")[:600]
                or (verdict["log"] or "")[-600:]
            ),
            "errors": first_errors(verdict["log"]),
            "commands": verdict["commands"],
        }
        return record

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return list(pool.map(one, sorted(cells)))


def percentile(values, fraction):
    """Nearest-rank percentile; ``None`` for no values."""
    ordered = sorted(values)
    if not ordered:
        return None
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def _wall_seconds(record, timeout):
    """Charge the full timeout for a missing measurement, crash or timeout."""
    if record["outcome"] in ("timeout", "worker-crash") or record["seconds"] is None:
        return timeout
    return record["seconds"]


def summarize(records, timeout):
    pairs = defaultdict(Counter)
    seconds = defaultdict(list)
    cpu_seconds = defaultdict(list)
    for record in records:
        pair = f"{record['language']}->{record['target']}"
        pairs[pair][record["feasibility"]] += 1
        if record["feasibility"] == "feasible":
            pairs[pair][record["outcome"]] += 1
        value = _wall_seconds(record, timeout)
        seconds[record["language"]].append(value)
        seconds[pair].append(value)
        # CPU time exists only for a translation that returned; a timeout is charged the limit here too.
        cpu = record.get("cpuSeconds")
        cpu_seconds[record["language"]].append(
            cpu
            if record["outcome"] not in ("timeout", "worker-crash") and cpu is not None
            else timeout
        )
    summary = {}
    for pair, counts in sorted(pairs.items()):
        feasible = counts["feasible"]
        summary[pair] = {
            **{name: counts[name] for name in ("feasible", "partial", "infeasible")},
            "outcomes": {name: counts[name] for name in CODES if counts[name]},
            "usableShare": round(counts["usable"] / feasible, 4) if feasible else None,
            "p95Seconds": round(percentile(seconds[pair], 0.95), 4),
        }
    latency = {
        language: {
            "cells": len(values),
            "p50Seconds": round(percentile(values, 0.5), 4),
            "p95Seconds": round(percentile(values, 0.95), 4),
            "maxSeconds": round(max(values), 4),
            "p95CpuSeconds": round(percentile(cpu_seconds[language], 0.95), 4),
        }
        for language, values in sorted(seconds.items())
        if "->" not in language
    }
    return {"pairs": summary, "latency": latency}


def encode(records, manifest):
    """Scoreboard cells: per slice and target, one outcome code per unit in manifest order ('-' unmeasured)."""
    by_cell = {record["cell"]: CODES[record["outcome"]] for record in records}
    cells = {}
    for name, entry in manifest["slices"].items():
        for target in TARGETS:
            row = "".join(
                by_cell.get(f"{name}:{unit['path']}|{target}", "-")
                for unit in entry["units"]
            )
            if row.strip("-"):
                cells.setdefault(name, {})[target] = row
    return cells


def decode(cells, manifest):
    decoded = {}
    for name, targets in cells.items():
        units = manifest["slices"][name]["units"]
        for target, row in targets.items():
            if len(row) != len(units):
                raise ValueError(
                    f"Scoreboard row {name}/{target} does not match the manifest"
                )
            for unit, code in zip(units, row):
                if code != "-":
                    decoded[f"{name}:{unit['path']}|{target}"] = code
    return decoded


def compare(baseline, records, manifest):
    """Failures and improvements of this run's cells against the recorded scoreboard."""
    if baseline.get("manifestSHA256") != manifest_digest():
        return ["The scoreboard was recorded for a different corpus manifest"], []
    expected = decode(baseline["cells"], manifest)
    failures, better = [], []
    for record in records:
        actual, recorded = CODES[record["outcome"]], expected.get(record["cell"])
        if actual in UNCHECKED:
            failures.append(
                f"Unchecked {record['cell']}: {record['outcome']}: {record['message'][-200:]}"
            )
        elif recorded is None:
            failures.append(f"Unrecorded cell {record['cell']}: {record['outcome']}")
        elif RANK[actual] > RANK[recorded]:
            errors = "".join(f"\n    {line}" for line in record.get("errors") or ())
            failures.append(
                f"Regression {record['cell']}: {OUTCOMES[recorded]} -> {record['outcome']}{errors}"
            )
        elif actual != recorded:
            better.append(
                f"Improved {record['cell']}: {OUTCOMES[recorded]} -> {record['outcome']}"
            )
    return failures, better


# Each latency budget key with the clock and the statistic it bounds. The median bounds the typical translation and
# the maximum the worst one; the p95 bounds the tail.
LATENCY_BUDGETS = (
    ("p50Seconds", "wall", "p50"),
    ("p95Seconds", "wall", "p95"),
    ("maxSeconds", "wall", "max"),
    ("p95CpuSeconds", "CPU", "p95"),
)


def check_budgets(summary, budgets):
    """Wall-time budgets bound what a user waits; CPU-time budgets catch a slowdown on a loaded runner."""
    failures = []
    for language, measured in summary["latency"].items():
        for key, kind, statistic in LATENCY_BUDGETS:
            if key not in budgets:
                continue
            limit = budgets[key].get(language)
            if limit is None:
                failures.append(
                    f"No {kind} {statistic} latency budget for source language {language}"
                )
            elif measured.get(key) is not None and measured[key] > limit:
                failures.append(
                    f"Latency budget exceeded for {language}: {kind} {statistic} {measured[key]} s > {limit} s"
                )
    return failures


def _repeat_plan(records, budgets, timeout):
    """Return the order of the rechecks and the passes each median still needs."""
    latency = summarize(records, timeout)["latency"]
    tail = {}
    median = {}
    median_shortfall = {}
    for language, measured in latency.items():
        for key, _kind, _statistic in LATENCY_BUDGETS:
            limit = budgets.get(key, {}).get(language)
            if limit is None or measured[key] <= limit:
                continue
            field = "cpuSeconds" if key == "p95CpuSeconds" else "seconds"
            candidates = median if key == "p50Seconds" else tail
            if key == "p50Seconds":
                # The nearest-rank median needs half the cells at or below the
                # limit. Keep timeouts and crashes in that denominator.
                median_shortfall[language] = math.ceil(measured["cells"] / 2) - sum(
                    _wall_seconds(record, timeout) <= limit
                    for record in records
                    if record["language"] == language
                )
            for record in records:
                if (
                    record["language"] == language
                    and record["outcome"] not in ("timeout", "worker-crash")
                    and (record.get(field) or 0) > limit
                ):
                    candidates[record["cell"]] = record

    # Recheck every p95 and maximum candidate first. For the median alone
    # start just above the limit. Each cell gets at most one repeat.
    order = sorted(
        median.keys() - tail.keys(), key=lambda cell: (median[cell]["seconds"], cell)
    )
    plan = [(tail[cell], True) for cell in sorted(tail)]
    plan.extend((median[cell], False) for cell in order)
    return plan, median_shortfall


def time_again(
    records, units, output, budgets, timeout, worker=Worker, *, deadline=None
):
    """Retime slow translations in isolation and return the number attempted.

    The workers of a run share the caches and the clock speed of the machine, and a hosted runner shares both with
    other machines, which adds to the wall and the CPU time of a translation and never takes from it. The lower of
    two times is closer to what the translation costs.
    """
    plan, median_shortfall = _repeat_plan(records, budgets, timeout)
    if not plan:
        return 0
    found = {unit.id: unit for unit in units}

    def job(record):
        return translation_job(
            found[record["cell"].rsplit("|", 1)[0]],
            record["target"],
            output / "again",
            entry_workers=record.get("entryWorkers", 1),
        )

    def out_of_time():
        if deadline is not None and time.perf_counter() >= deadline:
            print(
                "No time for more repeats. Keeping first-pass measurements for the remaining cells.",
                file=sys.stderr,
                flush=True,
            )
            return True
        return False

    if out_of_time():
        return 0
    repeated = 0
    process = worker(timeout)
    try:
        # A new process imports the readers and generators during its first translation.
        process.translate(job(plan[0][0]))
        for record, required_for_tail in plan:
            language = record["language"]
            if not required_for_tail and median_shortfall[language] <= 0:
                continue
            if out_of_time():
                break
            before = _wall_seconds(record, timeout)
            result = process.translate(job(record))
            repeated += 1
            if repeated % 25 == 0:
                print(f"repeated {repeated} translations", file=sys.stderr, flush=True)
            # An earlier refusal or a worker crash cannot improve a successful
            # translation's time. Keep the original measurements in that case.
            expected = "refused" if record["outcome"] == "refused" else "translated"
            if result.get("status") != expected or (
                expected == "refused"
                and result.get("diagnosticCode") != record.get("diagnosticCode")
            ):
                continue
            for field in ("seconds", "cpuSeconds"):
                if result.get(field) is not None and record.get(field) is not None:
                    record[field] = min(record[field], result[field])
            if language in median_shortfall:
                limit = budgets["p50Seconds"][language]
                if _wall_seconds(record, timeout) <= limit < before:
                    median_shortfall[language] -= 1
    finally:
        process.stop()
    return repeated


def pair_shares(cells, manifest):
    """Usable share per (source, target) pair over the feasible cells of a decoded scoreboard."""
    stages = {
        f"{name}:{unit['path']}": (entry["language"], unit["stages"])
        for name, entry in manifest["slices"].items()
        for unit in entry["units"]
    }
    counts = defaultdict(Counter)
    for identity, code in cells.items():
        unit, target = identity.rsplit("|", 1)
        language, unit_stages = stages[unit]
        if checked_feasibility(unit_stages, target) == "feasible":
            counts[f"{language}->{target}"][OUTCOMES[code]] += 1
    return {
        pair: {
            "feasible": sum(found.values()),
            "outcomes": dict(sorted(found.items())),
            "usableShare": round(found["usable"] / sum(found.values()), 4),
        }
        for pair, found in sorted(counts.items())
    }


def scoreboard(records, manifest, previous=None):
    """The committed scoreboard: earlier cells outside this run are kept, this run's cells replace theirs."""
    cells = decode(previous["cells"], manifest) if previous else {}
    cells.update({record["cell"]: CODES[record["outcome"]] for record in records})
    merged = [
        {"cell": identity, "outcome": OUTCOMES[code]}
        for identity, code in cells.items()
    ]
    return {
        "schemaVersion": SCHEMA,
        "manifestSHA256": manifest_digest(),
        "codes": OUTCOMES,
        "cells": encode(merged, manifest),
        "pairs": pair_shares(cells, manifest),
    }


def parse_arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=CACHE / "corpus")
    parser.add_argument("--slices", help="Comma-separated slice names (default: all)")
    parser.add_argument(
        "--units", help="Comma-separated unit paths, to measure only those programs"
    )
    parser.add_argument("--targets", default=",".join(TARGETS))
    parser.add_argument(
        "--limit", type=int, help="First N units per slice (a smoke subset)"
    )
    parser.add_argument(
        "--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2)
    )
    parser.add_argument(
        "--entry-workers",
        type=int,
        default=1,
        help="Maximum processes per multi-entry GLSL translation (POSIX, default 1)",
    )
    parser.add_argument("--timeout", type=float)
    parser.add_argument(
        "--repeat-until-seconds",
        type=int,
        help="Stop starting optional second measurements this many seconds after startup",
    )
    parser.add_argument(
        "--scoreboard", type=Path, default=SCOREBOARDS / f"{profile()}.json"
    )
    parser.add_argument("--update-scoreboard", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Keep the translations an interrupted run journalled in OUTPUT/translations.jsonl",
    )
    parser.add_argument("--budgets", type=Path, default=BUDGETS)
    parser.add_argument(
        "--no-gate",
        action="store_true",
        help="Measure only; do not compare or check budgets",
    )
    args = parser.parse_args(argv)
    if args.repeat_until_seconds is not None and args.repeat_until_seconds <= 0:
        parser.error("--repeat-until-seconds must be positive")
    if args.entry_workers < 1:
        parser.error("--entry-workers must be a positive integer")
    if args.entry_workers > 1 and os.name != "posix":
        parser.error("parallel entry timing requires POSIX child CPU accounting")
    return args


def main(argv=None):
    args = parse_arguments(argv)
    deadline = (
        time.perf_counter() + args.repeat_until_seconds
        if args.repeat_until_seconds is not None
        else None
    )
    targets = [t for t in args.targets.split(",") if t]
    unknown = set(targets) - set(TARGETS)
    if unknown:
        raise SystemExit(f"Unknown targets: {sorted(unknown)}")
    manifest = load(MANIFEST)
    budgets = json.loads(args.budgets.read_text())
    timeout = args.timeout or budgets["timeoutSeconds"]
    slices = [name for name in (args.slices or "").split(",") if name] or None
    units, problems = rebuild(args.cache, manifest, slices)
    if problems:
        for problem in problems:
            print(problem, file=sys.stderr)
        return 1
    if args.units:
        wanted = set(args.units.split(","))
        missing = wanted - {unit.path for unit in units}
        if missing:
            raise SystemExit(f"No such units: {sorted(missing)}")
        units = [unit for unit in units if unit.path in wanted]
    if args.limit:
        kept = Counter()
        units = [
            u for u in units if kept.update([u.slice]) or kept[u.slice] <= args.limit
        ]
    previous = (
        json.loads(args.scoreboard.read_text()) if args.scoreboard.is_file() else None
    )
    if previous and previous.get("manifestSHA256") != manifest_digest():
        previous_cells = None
    else:
        previous_cells = previous
    if previous_cells:
        recorded = decode(previous_cells["cells"], manifest)
        units = [_keep_full_checks(unit, recorded) for unit in units]
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    def progress(done, total):
        if done % 250 == 0 or done == total:
            print(f"translated {done}/{total} cells", file=sys.stderr, flush=True)

    records = measure(
        units,
        targets,
        args.output,
        args.workers,
        timeout,
        progress,
        args.resume,
        entry_workers=args.entry_workers,
    )
    repeated = 0
    if not args.no_gate:
        print(
            f"checked {len(records)} cells in {time.perf_counter() - started:.1f} s",
            file=sys.stderr,
            flush=True,
        )
        repeated = time_again(
            records, units, args.output, budgets, timeout, deadline=deadline
        )
        if repeated:
            print(f"timed {repeated} slow translations again", file=sys.stderr)
    summary = summarize(records, timeout)
    with (args.output / "results.jsonl").open("w") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    run = {
        "profile": profile(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "workers": args.workers,
        "entryWorkers": args.entry_workers,
        "timeoutSeconds": timeout,
        "units": len(units),
        "targets": targets,
        "wallSeconds": round(time.perf_counter() - started, 1),
        "resumed": args.resume,
        "timedAgain": repeated,
        "manifestSHA256": manifest_digest(),
        **summary,
    }
    (args.output / "summary.json").write_text(
        json.dumps(run, indent=2, sort_keys=True) + "\n"
    )
    for pair, data in summary["pairs"].items():
        print(
            f"{pair:16s} feasible {data['feasible']:4d} usable {data['usableShare']} p95 {data['p95Seconds']} s"
        )
    # The candidate is the committed scoreboard with this run's cells replaced; commit it to record a change.
    board = (
        json.dumps(
            scoreboard(records, manifest, previous_cells), indent=1, sort_keys=True
        )
        + "\n"
    )
    (args.output / f"{profile()}.json").write_text(board)
    if args.update_scoreboard:
        args.scoreboard.parent.mkdir(parents=True, exist_ok=True)
        args.scoreboard.write_text(board)
        print(f"Updated {args.scoreboard}")
        return 0
    if args.no_gate:
        return 0
    if previous is None:
        print(
            f"No corpus scoreboard at {args.scoreboard} for profile {profile()}",
            file=sys.stderr,
        )
        return 1
    failures, better = compare(previous, records, manifest)
    failures += check_budgets(summary, budgets)
    for message in better:
        print(message)
    for message in failures:
        print(message, file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
