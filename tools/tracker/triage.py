"""Label a new issue from its form, and handle ``/take`` and ``/drop`` comments.

Both run on text anyone can write. It is only compared with the fixed words below and never run or printed.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from .model import key_of
from .organise import UNTRIAGED

if TYPE_CHECKING:
    from .client import GitHub

# The options of the language fields in .github/ISSUE_TEMPLATE, and their labels.
LANGUAGES = {
    "CrossGL": "backend:crossgl",
    "CUDA": "backend:cuda",
    "GLSL": "backend:glsl",
    "GLSL ES (WebGL)": "backend:webgl",
    "HIP": "backend:hip",
    "HLSL": "backend:hlsl",
    "Metal": "backend:metal",
    "Mojo": "backend:mojo",
    "OpenCL C": "backend:opencl",
    "Rust": "backend:rust",
    "Slang": "backend:slang",
    "SPIR-V": "backend:spirv",
    "WGSL": "backend:wgsl",
}
FIELDS = ("Source language", "Target language", "Languages")
_FIELD = re.compile(r"^### (.+?)\s*\n+(.*?)(?=^### |\Z)", re.MULTILINE | re.DOTALL)
_COMMAND = re.compile(r"^/(take|drop)\s*$", re.MULTILINE)


def form_labels(body: str | None) -> list[str]:
    """The backend labels of the languages chosen in an issue form."""
    chosen: list[str] = []
    for title, answer in _FIELD.findall((body or "").replace("\r\n", "\n")):
        if title in FIELDS:
            # Longest first, so "GLSL ES (WebGL)" is not read as "GLSL".
            for option in answer.strip().split(","):
                label = LANGUAGES.get(option.strip())
                if label and label not in chosen:
                    chosen.append(label)
    return chosen


def label(github: GitHub, number: int) -> list[str]:
    """Label the issue ``number``, which a person has just opened."""
    item = github.issue(number)
    if key_of(item.get("body")) or "pull_request" in item:
        return []
    present = {entry["name"] for entry in item["labels"]}
    wanted = form_labels(item.get("body"))
    if not any(name.startswith("priority:") for name in present):
        wanted.append(UNTRIAGED)
    missing = [name for name in wanted if name not in present]
    if missing:
        github.add_labels(number, missing)
    return missing


def command(body: str | None) -> str:
    found = _COMMAND.search((body or "").replace("\r\n", "\n"))
    return found.group(1) if found else ""


def claim(github: GitHub, number: int, login: str, comment: int, body: str) -> str:
    """Carry out a ``/take`` or ``/drop`` comment by ``login``; returns what was done."""
    wanted = command(body)
    if not wanted:
        return "nothing"
    item = github.issue(number)
    if item["state"] != "open" or "pull_request" in item:
        return "nothing"
    holders = [person["login"] for person in item.get("assignees") or ()]
    if wanted == "drop":
        if login not in holders:
            return "nothing"
        github.unassign(number, login)
        github.react(comment, "+1")
        return "dropped"
    if login in holders:
        return "nothing"
    if holders:
        github.comment(
            number,
            f"This issue is already assigned to {', '.join(holders)}. If it has gone quiet, ask here whether they are"
            " still on it. The [other open issues]"
            f"(https://github.com/{github.repository}/issues?q=is%3Aopen+label%3A%22help+wanted%22+no%3Aassignee)"
            " have nobody yet.",
        )
        return "taken"
    github.assign(number, login)
    github.react(comment, "+1")
    return "assigned"
