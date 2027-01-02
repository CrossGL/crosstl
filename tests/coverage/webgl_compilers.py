"""Check independent GL partners for one WebGL test with unlinked glslang inputs."""

from __future__ import annotations

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.coverage import probes, runner, validators

_HEADERS = {"glsl": "#version 460\n", "gles": "#version 320 es\n"}


def _batch(command, language, suffix, sources):
    # glslang without -l parses each file separately and lists each input
    # once. Only a complete, clean receipt can populate the per-test cache.
    if not 2 <= len(sources) <= 32:
        return
    with TemporaryDirectory(prefix="crosstl-gl-partners-") as scratch:
        names = []
        for i, text in enumerate(sources.values()):
            name = f"{i}/probe{suffix}"
            path = Path(scratch, name)
            path.parent.mkdir()
            path.write_text(text)
            names.append(name)
        try:
            checked = validators._run_compiler(
                [*command, *names], cwd=scratch, env=None, timeout=validators.TIMEOUT
            )
        except (OSError, subprocess.TimeoutExpired, UnicodeError):
            return

    verdict = validators.Verdict(checked.returncode == 0)
    if (
        not verdict.accepted
        or checked.stderr != ""
        or checked.stdout != "".join(name + "\n" for name in names)
    ):
        return
    for path in sources:
        if not path.exists():
            runner._store_verdict(path, language, verdict)


def check_partners(language, partners):
    """Warm only ordinary target reference probes. All other checks run normally."""
    if language not in _HEADERS or not runner._verdicts:
        return
    command = validators.command("glslangValidator")
    if len(command) != 1 or not validators.version("glslangValidator"):
        return
    groups = {}
    for feature in partners:
        stage = feature.stage
        if (
            feature.language != language
            or feature.target
            or stage not in ("compute", "fragment", "vertex")
        ):
            continue
        try:
            probe = probes.build(feature, language)
        except probes.ProbeError:
            continue
        source = probe.source
        if (
            probe.language != language
            or probe.entry != "main"
            or probe.suffix != validators.suffix(language, stage)
            or not source.startswith(_HEADERS[language])
            or "#" in source[1:]
            or "__FILE__" in source
            or "\0" in source
            or validators.host_sized_glsl(source) != source
        ):
            continue
        path = runner._verdict_path(language, source, stage, probe.entry, "")
        if path is not None and not path.exists():
            groups.setdefault(probe.suffix, {})[path] = source

    for suffix, sources in groups.items():
        _batch(command, language, suffix, sources)
