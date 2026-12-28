"""Tint, the WGSL compiler of Dawn (the WebGPU implementation in Chromium), which checks WGSL with naga.

Tint runs through Dawn's Node.js bindings, the npm package ``webgpu``, on Dawn's null backend, so it needs Node.js but
no GPU. ``CROSSTL_COVERAGE_WEBGPU`` names the directory of the installed package; ``tools/coverage/webgpu`` pins it,
with every dependency's integrity hash in its lockfile::

    npm ci --prefix <dir> --ignore-scripts    # after copying package.json and package-lock.json to <dir>
    export CROSSTL_COVERAGE_WEBGPU=<dir>/node_modules/webgpu

``webgpu/tint.mjs`` reports Tint's errors for the files it is given. ``webgpu/compare.mjs`` runs selected WGSL
probes and their translations directly on a Vulkan adapter.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).with_name("webgpu") / "tint.mjs"
VARIABLE = "CROSSTL_COVERAGE_WEBGPU"


def package() -> Path | None:
    """The installed webgpu package, or ``None`` when it is not configured."""
    configured = os.environ.get(VARIABLE)
    if not configured:
        return None
    found = Path(configured)
    return found if (found / "index.js").is_file() else None


def command() -> tuple[str, ...]:
    """The command that checks the WGSL files appended to it, or ``()`` when Node.js or the package is missing."""
    found, node = package(), shutil.which("node")
    if not (found and node):
        return ()
    return (node, str(SCRIPT), str(found))


def version() -> str:
    """The package's version, which pins the Dawn build and so Tint's, or an empty string."""
    found = package()
    if not found:
        return ""
    try:
        release = json.loads((found / "package.json").read_text())["version"]
    except (OSError, ValueError, KeyError):
        return ""
    return f"tint (npm webgpu {release})"


def compare(
    sources: tuple[str, str], words: list[int] | None = None
) -> tuple[bool | None, str]:
    """Compare WGSL on WebGPU with one input word per invocation, or None for subgroup election.

    A missing device or unusable native result gives no verdict. Only a rejected or different
    translation counts as wrong.
    """
    from .validators import host_workgroup_constants

    args = command()
    if not args:
        return None, "Dawn is unavailable"
    node, _, package_dir = args
    try:
        checked = subprocess.run(
            [node, str(SCRIPT.with_name("compare.mjs")), package_dir],
            input=json.dumps((*sources, words, host_workgroup_constants(sources[1]))),
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return None, str(error)
    if checked.returncode == 0:
        return True, ""
    diagnostic = checked.stderr.strip().splitlines()
    return (False if checked.returncode == 3 else None), (
        diagnostic[-1] if diagnostic else f"Dawn exited with {checked.returncode}"
    )
