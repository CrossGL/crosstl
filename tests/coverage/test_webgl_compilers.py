"""The mixed WebGL tests can share a compiler invocation, never a shader namespace."""

import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from tests.coverage.webgl_compilers import check_partners
from tools.coverage import probes, runner, validators
from tools.coverage.model import Feature


def _shaders(monkeypatch, root, language="glsl"):
    version = "460" if language == "glsl" else "320 es"
    programs = {}
    for name, kind, value in (("one", "int", "1"), ("two", "float", "2.0")):
        text = (
            f"#version {version}\nlayout(local_size_x=1) in;\n"
            f"const {kind} amount = {value};\nvoid main() {{}}\n"
        )
        if name == "one":
            text += "const float first_only = 1.0;\n"
        programs[name] = probes.Probe(language, text, "main", ".comp")
    monkeypatch.setattr(runner, "_verdicts", str(root))
    monkeypatch.setattr(probes, "build", lambda feature, lang: programs[feature.name])
    features = [Feature(language, "type", name, None) for name in programs]
    return programs, features


def _cached(language, programs):
    return [
        runner._verdict(language, p.source, "compute", "main", "")
        for p in programs.values()
    ]


@pytest.mark.parametrize("language", ("glsl", "gles"))
def test_each_partner_keeps_its_own_declarations_and_diagnostics(
    language, tmp_path, monkeypatch
):
    if not validators.available(language):
        pytest.skip("requires glslangValidator")
    programs, partners = _shaders(monkeypatch, tmp_path, language)

    def individually():
        return [
            validators.validate(language, p.source, "compute", "main")
            for p in programs.values()
        ]

    good = individually()
    assert all(v.accepted for v in good)
    for index, order in enumerate((partners, partners[::-1])):
        folder = tmp_path / str(index)
        folder.mkdir()
        monkeypatch.setattr(runner, "_verdicts", str(folder))
        check_partners(language, order)
        assert len(list(folder.iterdir())) == 2
        assert _cached(language, programs) == good
        source = programs["one"].source
        for stage, entry, profile in (
            ("fragment", "main", ""),
            ("compute", "alternate", ""),
            ("compute", "main", "vulkan"),
        ):
            assert not runner._verdict_path(
                language, source, stage, entry, profile
            ).exists()

    # Neither a previous declaration nor a previous cache entry can
    # establish a reference that only compiles alongside another file.
    text = programs["two"].source.replace("= 2.0", "= first_only")
    programs["two"] = replace(programs["two"], source=text)
    assert [v.accepted for v in _cached(language, programs)] == [True, False]
    for index, order in enumerate((partners, partners[::-1])):
        folder = tmp_path / f"broken-{index}"
        folder.mkdir()
        monkeypatch.setattr(runner, "_verdicts", str(folder))
        check_partners(language, order)
        assert not list(folder.iterdir())
        assert _cached(language, programs) == individually()

    # Leave extra directives to each shader's ordinary validator.
    folder = tmp_path / "macros"
    folder.mkdir()
    monkeypatch.setattr(runner, "_verdicts", str(folder))
    for name, value in (("one", "1"), ("two", "2.0")):
        text = programs[name].source.partition("\n")[0]
        programs[name] = replace(
            programs[name],
            source=f"{text}\n#define SAME {value}\nlayout(local_size_x=1) in;\nvoid main() {{ float x = float(SAME); }}\n",
        )
    check_partners(language, partners)
    assert not list(folder.iterdir())
    separate = individually()
    assert all(v.accepted for v in separate)
    assert _cached(language, programs) == separate


@pytest.mark.parametrize(
    "fault",
    (
        "omitted",
        "duplicate",
        "reversed",
        "other",
        "diagnostic",
        "stderr",
        "truncated",
        "failed",
        "timeout",
        "absent",
    ),
)
def test_an_incomplete_receipt_cannot_cache_any_partner(fault, tmp_path, monkeypatch):
    programs, partners = _shaders(monkeypatch, tmp_path)
    monkeypatch.setattr(validators, "command", lambda tool: ("glslangValidator",))
    monkeypatch.setattr(validators, "version", lambda tool: "test-version")
    monkeypatch.setattr(runner, "_checker", lambda *args: "checker")
    calls = []

    def run(argv, *, cwd, env, timeout):
        calls.append(argv)
        compiler, *files = argv
        assert compiler == "glslangValidator" and env is None
        assert timeout == validators.TIMEOUT
        assert len(files) == len(set(files)) == len(programs)
        assert [Path(cwd, name).read_text() for name in files] == [
            p.source for p in programs.values()
        ]
        if fault == "timeout":
            raise subprocess.TimeoutExpired(argv, timeout)
        if fault == "absent":
            raise FileNotFoundError()
        lines = {
            "omitted": files[:1],
            "duplicate": [files[0]] * 2,
            "reversed": files[::-1],
            "other": [files[0], "unrelated.comp"],
            "diagnostic": [*files, "not a receipt"],
        }.get(fault, files)
        receipt = "".join(f"{name}\n" for name in lines)
        return subprocess.CompletedProcess(
            argv,
            1 if fault == "failed" else 0,
            receipt.rstrip() if fault == "truncated" else receipt,
            "error" if fault == "stderr" else "",
        )

    monkeypatch.setattr(validators, "_run_compiler", run)
    check_partners("glsl", partners)
    assert len(calls) == 1
    assert not list(tmp_path.iterdir())


def test_only_ordinary_partners_can_be_grouped(tmp_path, monkeypatch):
    programs, partners = _shaders(monkeypatch, tmp_path)
    monkeypatch.setattr(validators, "command", lambda tool: ("glslangValidator",))
    monkeypatch.setattr(validators, "version", lambda tool: "test-version")
    monkeypatch.setattr(runner, "_checker", lambda *args: "checker")

    def unexpected(*a, **kw):
        pytest.fail("an unverified batch must use independent validation")

    monkeypatch.setattr(validators, "_run_compiler", unexpected)
    a, b = partners
    check_partners("wgsl", partners)
    check_partners("glsl", [a, a])
    for changed in (
        replace(b, language="gles"),
        replace(b, stage="vertex"),
        replace(b, target="vulkan"),
    ):
        check_partners("glsl", [a, changed])
    original = programs["two"]
    for changed in (
        replace(original, entry="other"),
        replace(original, suffix=".frag"),
        replace(original, source="#version 450\nvoid main() {}"),
        replace(original, source=original.source + "\n__FILE__"),
        replace(original, source=original.source + "\0"),
    ):
        programs["two"] = changed
        check_partners("glsl", partners)
    programs["two"] = original
    with monkeypatch.context() as unknown:
        unknown.setattr(validators, "version", lambda tool: "")
        check_partners("glsl", partners)
    with monkeypatch.context() as disabled:
        disabled.setattr(runner, "_verdicts", None)
        check_partners("glsl", partners)
    for command in ((), ("glslangValidator", "-l")):
        monkeypatch.setattr(validators, "command", lambda tool: command)
        check_partners("glsl", partners)
    assert not list(tmp_path.iterdir())
