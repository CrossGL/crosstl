"""Apple's Metal compiler for tests of Metal text; it exists on macOS only."""

import shutil
import subprocess


def compile_where_available(tmp_path, source):
    """Compile ``source`` and fail with the compiler's messages, or do nothing without a compiler."""
    if shutil.which("xcrun") is None:
        return
    (tmp_path / "compiled.metal").write_text(source, encoding="utf-8")
    result = subprocess.run(
        ["xcrun", "-sdk", "macosx", "metal", "-c", "compiled.metal", "-o", "out.air"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    if "unable to find utility" not in result.stderr:
        assert result.returncode == 0, result.stderr + source
