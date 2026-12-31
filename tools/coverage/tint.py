"""Tint, the WGSL compiler of Dawn (the WebGPU implementation in Chromium), which checks WGSL with naga.

Tint runs through Dawn's Node.js bindings, the npm package ``webgpu``, on Dawn's null backend, so it needs Node.js but
no GPU. ``CROSSTL_COVERAGE_WEBGPU`` names the directory of the installed package; ``tools/coverage/webgpu`` pins it,
with every dependency's integrity hash in its lockfile::

    npm ci --prefix <dir> --ignore-scripts    # after copying package.json and package-lock.json to <dir>
    export CROSSTL_COVERAGE_WEBGPU=<dir>/node_modules/webgpu

``webgpu/tint.mjs`` reports Tint's errors for the files it is given. ``webgpu/compare.mjs`` and
``webgpu/samples.mjs`` run selected compute and fragment probes directly on a Vulkan adapter.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).with_name("webgpu") / "tint.mjs"
VARIABLE = "CROSSTL_COVERAGE_WEBGPU"
NAGA_ELECTION_ERROR = "error: no definition in scope for identifier: `subgroupElect`"

# Run the same calibration on both devices separately from the original election
# and its translation. Keep the probe's declared input, output and workgroup size.
ELECTION_LAYOUT = """enable subgroups;
@group(0) @binding(0) var<storage, read_write> fin: array<f32>;
@group(0) @binding(1) var<storage, read_write> outp: array<i32>;
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>,
        @builtin(subgroup_size) width: u32,
        @builtin(subgroup_invocation_id) lane: u32) {
    outp[id.x] = i32(width * 256u + lane);
}
"""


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

    checked, error = _run((*sources, words, host_workgroup_constants(sources[1])))
    if checked is None:
        return None, error
    if checked.returncode == 0:
        return True, ""
    return (False if checked.returncode == 3 else None), error


def readback(source: str, words: list[int], count: int) -> tuple[list[int] | None, str]:
    """Run the WGSL reference alone and return every output word, including the guards."""
    return _readback((source, None, words, {}, count), count)


def translation(
    source: str, words: list[int], count: int, *, single_group: bool = False
) -> tuple[list[int] | None, str]:
    """Read all the WGSL translation's output words, then the input buffer after dispatch."""
    from .validators import host_workgroup_constants

    request = (None, source, words, host_workgroup_constants(source), count)
    if single_group:
        request += (None, True)
    return _readback(request, count + len(words))


def election(source: str, count: int) -> tuple[list[int] | None, str]:
    """Return the original election readback followed by the subgroup layout, both with guards."""
    return _readback((source, None, None, {}, count, ELECTION_LAYOUT), 2 * count)


def _readback(payload, count: int) -> tuple[list[int] | None, str]:
    checked, error = _run(payload)
    if checked is None or checked.returncode:
        return None, error
    try:
        data = json.loads(checked.stdout)
    except ValueError:
        data = None
    if not _words(data, count):
        return None, "invalid WebGPU readback"
    return data, ""


def _words(data, count):
    return (
        isinstance(data, list)
        and len(data) == count
        and all(type(word) is int and 0 <= word <= 0xFFFFFFFF for word in data)
    )


def sample_images(sources, *, output, depth):
    """Two 6 by 6 RGBA32F draws per shader, including the one-pixel border."""
    checked, error = _run((*sources, output, depth), script="samples.mjs")
    if checked is None or checked.returncode:
        if (
            checked is not None
            and checked.returncode == 2
            and error.startswith("invalid WebGPU reference:")
        ):
            error = f"its native probe did not run (invalid)\n{error}"
        return None, None, error
    try:
        images = json.loads(checked.stdout)
    except ValueError:
        images = None
    count = 2 * 6 * 6 * 4
    failure = "invalid WebGPU texture readback"
    if not isinstance(images, list) or len(images) != 2 or not _words(images[0], count):
        return None, None, failure
    native, translated = images
    if _words(translated, count):
        return native, translated, ""
    if (
        isinstance(translated, dict)
        and set(translated) == {"rejected"}
        and isinstance(translated["rejected"], str)
        and translated["rejected"].strip()
    ):
        return native, None, "invalid WebGPU translation: " + translated["rejected"]
    return None, None, failure


def _run(payload, *, script="compare.mjs"):
    args = command()
    if not args:
        return None, "Dawn is unavailable"
    node, _, package_dir = args
    try:
        checked = subprocess.run(
            [node, str(SCRIPT.with_name(script)), package_dir],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return None, str(error)
    if checked.returncode == 0:
        return checked, ""
    diagnostic = checked.stderr.strip().splitlines()
    return checked, (
        diagnostic[-1] if diagnostic else f"Dawn exited with {checked.returncode}"
    )
