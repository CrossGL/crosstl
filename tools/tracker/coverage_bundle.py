"""Keep intact coverage measurements from one CI artifact, without combining runs."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import replace
from pathlib import Path

from .model import Scan


def _run() -> list[str]:
    values = [
        os.environ.get(k, "")
        for k in ("GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "GITHUB_SHA")
    ]
    if not (
        all(re.fullmatch("[1-9][0-9]*", item) for item in values[:2])
        and re.fullmatch("[0-9a-f]{40}", values[2])
    ):
        raise ValueError("Expected the collecting workflow run, attempt and revision")
    return values


def _read(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular measurement file")
    return path.read_bytes()


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def collect(folder: Path) -> None:
    """Record the downloaded files separately, before the issue writer runs."""
    root = folder / "coverage"
    if not root.exists():
        return
    receipt = folder / "coverage-inputs.json"
    try:
        if root.is_symlink():
            raise ValueError("Unexpected coverage directory")
        files = {}
        for subdir in ("features", "features/pairs"):
            directory = root / subdir
            if directory.is_symlink():
                raise ValueError("Unexpected coverage directory")
            for path in directory.glob("*.json"):
                if path.is_file() and not path.is_symlink():
                    files[path.relative_to(root).as_posix()] = _digest(_read(path))
        index = _digest(_read(root / "coverage.json"))
        data = {"run": _run(), "index": index, "files": files}
    except (OSError, ValueError):
        # Do not accidentally opt into the older, unmarked format on a failed capture.
        print("::warning::Could not verify the published coverage inputs.")
        data = {}
    receipt.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")


def _entry(entry: dict, folder: Path, files: dict, pair: bool) -> dict:
    from tools.coverage import report

    owners = ("source", "target") if pair else ("language", "direction")
    pattern = report.CELL_FILE if pair else report.FEATURE_FILE
    name = entry["file"]
    path = folder / name
    if path.is_symlink() or not path.is_file() or not files.get(name):
        raise ValueError("Missing coverage feature file")
    stored = report._linked(entry, folder, pattern, owners, expected_sha256=files[name])
    if len(set(stored["columns"])) != len(stored["columns"]):
        raise ValueError("Repeated coverage column")
    if not isinstance(stored["details"], list) or not all(
        isinstance(value, str) for value in stored["details"]
    ):
        raise ValueError("Invalid coverage diagnostic table")
    if "detail" in stored["columns"]:
        column = stored["columns"].index("detail")
        for values in stored["features"]:
            number = values[column]
            if number is not None and (type(number) is not int or number < 0):
                raise ValueError("Invalid coverage diagnostic index")
    row = report._features(stored)
    score = report.Score()
    for feature in row["features"]:
        if not all(
            isinstance(feature[k], str) and feature[k] for k in ("name", "category")
        ):
            raise ValueError("Missing feature identity")
        score.add(feature["outcome"])
    expected = None if score.percent is None else round(score.percent, 1)
    if score.counts != row["counts"] or row["score"] != expected:
        raise ValueError("Inconsistent feature totals")
    return row


def load(index: Path, receipt: Path, *, allow_partial: bool) -> tuple[dict, bool]:
    """A damaged file never supplies evidence, even for its other features."""
    from tools.coverage import report

    if any(
        p.is_symlink()
        for p in (
            index.parent,
            index.parent / "features",
            index.parent / "features/pairs",
        )
    ):
        raise ValueError("Unexpected coverage directory")
    proof = json.loads(_read(receipt))
    raw = _read(index)
    if (
        proof["run"] != _run()
        or proof["index"] != _digest(raw)
        or not isinstance(proof["files"], dict)
    ):
        raise ValueError("Coverage index or collecting run changed")
    data = json.loads(raw)
    if (
        data["schema"] != report.SCHEMA
        or not re.fullmatch("[0-9a-f]{40}", data["commit"])
        or (
            "pairs" in data
            and not re.fullmatch("[0-9a-f]{40}", data["matrix"]["commit"])
        )
    ):
        raise ValueError("Expected a stamped coverage index")

    owners = {
        (r["language"], r["direction"]) for r in data["backends"] if r.get("offered")
    }
    if any(
        (c["source"], "input") not in owners or (c["target"], "output") not in owners
        for c in data.get("pairs", ())
    ):
        raise ValueError("Missing direct coverage owner")
    missing = set()
    broken = []
    seen = set()
    for section in ("backends", "pairs"):
        if section == "pairs" and section not in data:
            continue
        rows = []
        for entry in data[section]:
            pair = section == "pairs"
            if not pair and entry.get("offered") is False and "file" not in entry:
                rows.append(entry)
                continue
            expected = (
                report.cell_file(entry)
                if pair
                else f"features/{entry['language']}-{entry['direction']}.json"
            )
            pattern = report.CELL_FILE if pair else report.FEATURE_FILE
            if (
                not pattern.fullmatch(expected)
                or entry["file"] != expected
                or expected in seen
            ):
                raise ValueError("Unexpected or repeated coverage file")
            seen.add(expected)
            try:
                rows.append(_entry(entry, index.parent, proof["files"], pair))
            except (OSError, ValueError, LookupError, TypeError, AttributeError):
                if not allow_partial:
                    raise
                if not pair:
                    missing.add(entry["language"])
                broken.append(expected)
        data[section] = rows
    if proof["files"].keys() - seen:
        raise ValueError("Coverage index omits collected files")
    if broken:
        print(
            f"::warning::Could not verify {len(broken)} coverage files, including {broken[0]}. "
            "Checking independent failures only. Existing issues remain unchanged."
        )
        # Direct issues cover both directions. A missing row may already
        # account for an error in any translation to or from that language.
        usable = {row for row in owners if row[0] not in missing}
        data["backends"] = [r for r in data["backends"] if r["language"] not in missing]
        if "pairs" in data:
            data["pairs"] = [
                c
                for c in data["pairs"]
                if (c["source"], "input") in usable
                and (c["target"], "output") in usable
            ]
    return data, bool(broken)


def independent(scans: list[Scan]) -> list[Scan]:
    """Incomplete groups cannot describe a whole target or attribute shared pair checks."""
    return [
        replace(
            scan,
            create_only=True,
            findings=[
                finding
                for finding in scan.findings
                if not finding.structural
                and finding.key.startswith(
                    ("probe/", "refusal/", "runtime/", "matrix/")
                )
            ],
        )
        for scan in scans
    ]
