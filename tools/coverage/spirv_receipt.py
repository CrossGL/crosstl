"""Pass only the current Linux run's bounded SPIR-V input modules to Metal."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

from . import report, spirv_fallback, validators

RECEIPT = "CROSSTL_COVERAGE_SPIRV_INPUTS"
_LIMIT = 2 * spirv_fallback.MAX_PROBES * spirv_fallback.MAX_BYTES


def _identity() -> list[str]:
    revision = os.environ.get("GITHUB_SHA", "")
    run = os.environ.get("GITHUB_RUN_ID", "")
    attempt = os.environ.get("GITHUB_RUN_ATTEMPT", "")
    if (
        not re.fullmatch("[0-9a-f]{40}", revision)
        or revision != report._commit()
        or not all(re.fullmatch("[1-9][0-9]*", value) for value in (run, attempt))
    ):
        raise ValueError("run, attempt or checkout mismatch")
    return [run, attempt, revision]


def _inputs(features):
    return {
        feature.key: feature for feature in features if spirv_fallback.eligible(feature)
    }


def write(path: Path) -> None:
    """Run the ordinary input checks for just the probes macOS cannot build."""
    from . import features, runner

    identity = _identity()
    if path.exists():
        raise FileExistsError("refusing to reuse an earlier SPIR-V transfer")
    inputs = _inputs(features.load("spirv", offline=True))
    if not 0 < len(inputs) <= spirv_fallback.MAX_PROBES:
        raise ValueError("unexpected SPIR-V input count")
    jobs = [(feature, "input", "spirv") for feature in inputs.values()]
    modules = spirv_fallback.retain(runner.run(jobs, workers=1))
    versions = {tool: validators.version(tool) for tool in ("dxc", "slangc")}
    if modules.keys() != inputs.keys() or not all(versions.values()):
        print(
            "::warning::Incomplete Linux SPIR-V inputs. The full row will report the missing checks."
        )
        return
    path.write_text(
        json.dumps({"identity": identity, "versions": versions, "modules": modules}),
        encoding="ascii",
    )


def read(catalog) -> dict:
    """Reject an entire incomplete transfer. Never replace the published row's verdicts."""
    location = os.environ.get(RECEIPT)
    if not location:
        return {}
    try:
        with Path(location).open("rb") as stream:
            raw = stream.read(_LIMIT + 1)
        if len(raw) > _LIMIT:
            raise ValueError
        data = json.loads(raw)
        if (
            not isinstance(data, dict)
            or set(data) != {"identity", "versions", "modules"}
            or data["identity"] != _identity()
            # Require the producer's encoding, including a single value for each key.
            or json.dumps(data).encode("ascii") != raw
        ):
            raise ValueError
        versions, modules = data["versions"], data["modules"]
        inputs = _inputs(catalog("spirv"))
        if (
            not 0 < len(inputs) <= spirv_fallback.MAX_PROBES
            or not isinstance(versions, dict)
            or set(versions) != {"dxc", "slangc"}
            or not isinstance(modules, dict)
            or modules.keys() != inputs.keys()
        ):
            raise ValueError
        for key, feature in inputs.items():
            module = modules[key]
            if (
                not isinstance(module, dict)
                or set(module) != {"assembly", "sha256"}
                or not spirv_fallback.verify(feature, module, versions)
            ):
                raise ValueError
    except (OSError, ValueError, RecursionError, subprocess.TimeoutExpired):
        print(
            "::warning::No complete, verified SPIR-V transfer. Checking the published inputs."
        )
        return {}
    return {key: (module, versions) for key, module in modules.items()}


if __name__ == "__main__":
    write(Path(sys.argv[1]))
