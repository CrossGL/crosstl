"""Translate a source to OpenCL C and check the result with Clang's OpenCL C 3.0 front end."""

import re
import shutil
import subprocess

import crosstl

CLANG = shutil.which("clang")
FLAGS = "-x cl -cl-std=CL3.0 -target spir64 -Xclang -finclude-default-header -fsyntax-only".split()


def translate(tmp_path, source, name, checks=""):
    """The OpenCL C text of ``source`` with single spaces; ``checks`` is compiled after it when Clang is installed."""
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend="opencl", format_output=False)
    if CLANG is not None:
        output = tmp_path / "translated.cl"
        output.write_text(f"{code}\n{checks}\n", encoding="utf-8")
        result = subprocess.run(
            [CLANG, *FLAGS, str(output)], capture_output=True, text=True, timeout=120
        )
        assert result.returncode == 0, result.stderr + code
    return re.sub(r"\s+", " ", code)


def offsets(structure, members, size=None):
    """C assertions that ``members`` of ``structure`` have these byte offsets, and the structure this size."""
    lines = [
        f'_Static_assert(__builtin_offsetof({structure}, {member}) == {offset}, "{member}");'
        for member, offset in members.items()
    ]
    if size is not None:
        lines.append(f'_Static_assert(sizeof({structure}) == {size}, "size");')
    return "\n".join(lines)
