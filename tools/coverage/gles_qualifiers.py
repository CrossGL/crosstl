"""Require the exact GLSL ES module's qualifiers as well as its observed draw results."""

import re
import subprocess

from . import validators


def intermediate_tree(source, stage):
    command = validators.command("glslangValidator")
    if not command:
        raise RuntimeError("missing glslangValidator for the GLSL ES intermediate tree")
    try:
        result = subprocess.run(
            [*command, "-i", "--stdin", "-S", stage],
            input=source,
            text=True,
            capture_output=True,
            timeout=validators.TIMEOUT,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(f"glslangValidator did not run: {error}") from error
    log = result.stdout
    # Unlike Vulkan lowering this preserves ES 3.00 and the driver's preprocessor path.
    version = source.splitlines()[0].split()[1]
    if (
        result.returncode
        or f"Shader version: {version}" not in log.splitlines()
        or "Function Definition: main(" not in log
        or "Linker Objects" not in log
    ):
        raise RuntimeError("missing glslang intermediate tree for the exact ES stage")
    return log


def qualified(source, name):
    if name == "invariant-position":
        tree = intermediate_tree(source, "vert")
        match = re.search(
            r"(?:'gl_Position'|gl_Position: direct index for structure) \( (invariant )?gl_Position highp 4-component vector of float Position\)",
            tree,
        )
        if not match:
            raise RuntimeError("missing gl_Position type in the ES vertex tree")
        return bool(match[1])
    if name == "conservative-depth":
        tree = intermediate_tree(source, "frag")
        return "using depth_greater" in tree.splitlines()
    raise ValueError(name)


NATIVE_MISSING = {
    "conservative-depth": "native fragment tree lacks depth_greater",
    "invariant-position": "native vertex tree lacks invariant gl_Position",
}


def check(source, name, *, native):
    """Supplement a complete driver readback where dropping a guarantee can leave identical words."""
    if name not in NATIVE_MISSING:
        return None
    from . import execution

    try:
        if qualified(source, name):
            return None
    except RuntimeError as error:
        role = "its native probe" if native else "the translation"
        return {"unrun": f"cannot verify {role}: {error}"}
    if native:
        return {"unrun": NATIVE_MISSING[name]}
    reason = (
        execution.LOST_INVARIANCE
        if name == "invariant-position"
        else execution.LOST_CONSERVATIVE_DEPTH
    )
    return {
        "wrong": f"{reason}\nThe exact GLSL ES intermediate tree omits the qualifier."
    }
