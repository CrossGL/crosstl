"""Exercise installed compilers locally and require the pinned set on the Linux coverage runner."""

import os
import shutil
import subprocess

import pytest

NAGA = ("naga", "out.wgsl")


def validate(code, tmp_path, command=NAGA):
    required = os.environ.get("CROSSTL_REQUIRE_WGSL_VALIDATORS") == "1"
    commands = [command]
    # Validate the binaries from both Slang and the assembler on the pinned runner.
    if required and command[-1] == "out.spv":
        commands.append(("spirv-val", "out.spv"))
    for tool, *_ in commands:
        if not shutil.which(tool):
            if required:
                pytest.fail(f"Missing WGSL translation validator {tool}")
            return

    name = next(argument for argument in command[1:] if argument.startswith("out."))
    (tmp_path / name).write_text(code, encoding="utf-8")
    for args in commands:
        result = subprocess.run(args, cwd=tmp_path, capture_output=True, text=True)
        if result.returncode:
            pytest.fail(
                f"{args[0]} rejected {name}\n{result.stdout}{result.stderr}\n{code}"
            )
