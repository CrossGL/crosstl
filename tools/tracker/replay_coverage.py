"""Recheck a few historical compiler failures without running a compiler in the issue writer."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

from tools.coverage import pairs, report, runner

from . import replay_fuzz

MAX_CHECKS = 4
BUDGET_SECONDS = 60
_SHA = re.compile("[0-9a-f]{40}")
_DIGEST = re.compile("[0-9a-f]{64}")


def _job(cell: dict, feature: dict) -> dict | None:
    if feature.get("outcome") != "wrong" or not feature.get("rejected"):
        return None
    probe = feature["rejected"]
    if not isinstance(probe, dict) or not all(
        isinstance(probe.get(field), str) for field in ("source", "suffix", "sha256")
    ):
        return None
    if (
        not _DIGEST.fullmatch(probe["sha256"])
        or not re.fullmatch(r"(?:\.[A-Za-z0-9]{1,16}){1,2}", probe["suffix"])
        or not 0 < len(probe["source"].encode()) <= pairs.MAX_REPLAY_BYTES
        or feature.get("runtime")
        or feature.get("runtime_failures")
    ):
        return None
    source = runner.INPUT_BACKENDS.get(cell["source"])
    target = runner.OUTPUT_BACKENDS.get(cell["target"])
    if (
        not source
        or not target
        or not all(
            isinstance(feature.get(field), str) and feature[field]
            for field in ("category", "name")
        )
    ):
        return None
    return {
        "kind": "coverage",
        "extension": probe["suffix"],
        "source": probe["source"],
        "importer": source,
        "backend": target,
        "source_options": (
            runner.reported_import_options(cell["source"], feature) or None
        ),
    }


def _key(cell: dict, feature: dict) -> str:
    # Bind a replay to the route, feature, diagnostic and exact input and output.
    data = json.dumps([cell["source"], cell["target"], feature], sort_keys=True)
    return hashlib.sha256(data.encode()).hexdigest()


def verify(data: dict, current: str, packages: Path) -> dict:
    """Send only bounded shader text to isolated workers. An inconclusive check changes nothing."""
    measured = data.get("matrix", {}).get("commit", "")
    if measured == current or not all(
        _SHA.fullmatch(sha) for sha in (measured, current)
    ):
        return {}
    changed = {}
    checked = skipped = inconclusive = 0
    deadline = time.monotonic() + BUDGET_SECONDS
    for cell in data.get("pairs", []):
        for feature in cell["features"]:
            job = _job(cell, feature)
            if not job:
                continue
            if checked >= MAX_CHECKS or time.monotonic() >= deadline:
                skipped += 1
                continue
            checked += 1
            try:
                result = replay_fuzz.isolated(job, packages)
                digest = result.get("sha256", "")
                if result.get("status") != "accepted" or not _DIGEST.fullmatch(digest):
                    inconclusive += 1
                elif digest != feature["rejected"]["sha256"]:
                    changed[_key(cell, feature)] = digest
            except (
                AttributeError,
                OSError,
                TypeError,
                ValueError,
                subprocess.SubprocessError,
            ):
                inconclusive += 1
    if checked:
        print(
            f"Replayed {checked} rejected translations. {len(changed)} outputs changed."
        )
    if skipped or inconclusive:
        print(
            f"::warning::Retained {skipped} unchecked and {inconclusive} inconclusive compiler diagnoses."
        )
    return (
        {"measured": measured, "current": current, "changed": changed}
        if changed
        else {}
    )


def project(data: dict, current: str, proof: dict) -> dict | None:
    """Leave the original publication intact. A changed shader awaits native revalidation."""
    stamp = data.get("matrix", {}).get("commit", "")
    if (
        not _SHA.fullmatch(current)
        or not _SHA.fullmatch(stamp)
        or current == stamp
        or proof.get("measured") != stamp
        or proof.get("current") != current
    ):
        return None
    output = []
    filtered = False
    for cell in data.get("pairs", []):
        keep = []
        for feature in cell["features"]:
            if _job(cell, feature):
                digest = proof["changed"].get(_key(cell, feature), "")
                if (
                    _DIGEST.fullmatch(digest)
                    and digest != feature["rejected"]["sha256"]
                ):
                    filtered = True
                    continue
            keep.append(feature)
        if len(keep) == len(cell["features"]):
            output.append(cell)
        else:
            output.append({**cell, **pairs.scored(keep), "features": keep})
    return {**data, "pairs": output} if filtered else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coverage", type=Path)
    parser.add_argument("current")
    parser.add_argument("packages", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    checks = verify(report.load(args.coverage), args.current, args.packages)
    if checks:
        args.output.write_text(json.dumps(checks) + "\n", encoding="utf-8")
