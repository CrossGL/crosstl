"""Retain the original GLES function pair and separately verify every color projection."""

from dataclasses import replace

import pytest

from tools.coverage import execution, pairs, runner, validators
from tools.coverage import webgl_es_functions as functions
from tools.coverage import webgl_from_gles as host
from tools.coverage.model import Feature, Param, Signature, Type

_DERIVATIVES = {"dFdx", "dFdy", "fwidth"}
_TEXTURES = {"texture", "textureOffset", "textureProj", "textureProjOffset"}


def _features(name):
    vec = Type("float", (3,))
    signature = Signature(vec, (Param(vec),))
    if name.startswith("texture"):
        coords = vec if "Proj" in name else Type("float", (2,))
        offset = (Param(Type("int", (2,)), "const"),) if name.endswith("Offset") else ()
        signature = Signature(
            Type("float", (4,)),
            (Param(Type.other("sampler2D")), Param(coords), *offset),
        )
    es = Feature("gles", "function", name, signature, stage="fragment", crossgl=name)
    return es, replace(es, language="webgl")


@pytest.fixture
def checked(monkeypatch):
    calls = []

    def validate(language, source, stage, *args):
        calls.append((language, source, stage))
        return validators.Verdict(True)

    monkeypatch.setattr(validators, "available", lambda *_: True)
    monkeypatch.setattr(runner, "_validated", validate)
    return calls


def _row(name):
    es, other = _features(name)
    return pairs.run_pair(es, "gles", "webgl", other)


@pytest.mark.parametrize("name", sorted(_DERIVATIVES | _TEXTURES))
def test_both_compilers_see_every_fragment(name, checked):
    es, other = _features(name)
    assert host.matches(es, other)
    row = _row(name)
    assert execution.executable(row), row
    assert len(row.sources) == len(row.projected_colors) == 2
    assert bool(row.companion_sources) == (
        name in _DERIVATIVES or name.endswith("Offset")
    )
    for sources in (row.sources, row.projected_colors, row.companion_sources):
        if sources:
            assert ("gles", sources[0], "fragment") in checked
            assert ("webgl", sources[1], "fragment") in checked
    color = "vec4(outp[0], a0.x)" if name in _DERIVATIVES else "outp[0]"
    for original, visible in zip(row.sources, row.projected_colors):
        assert original.count("color = vec4(0.0);") == 1
        assert original.replace("color = vec4(0.0);", f"color = {color};") == visible
    for option in (
        {"category": "stage"},
        {"stage": "compute"},
        {"target": "extra"},
        {"signature": None},
        {"counterpart": "alias"},
        {"language": "glsl"},
        {"crossgl": "alias"},
    ):
        assert not host.matches(replace(es, **option), other)
        assert not host.matches(es, replace(other, **option))
        assert not host.accepts(replace(row, feature=replace(es, **option)))


@pytest.mark.parametrize("name", sorted(_DERIVATIVES | _TEXTURES))
def test_neither_equal_zeros_nor_matching_rewrites_prove_the_call(name, checked):
    row = _row(name)
    assert host.accepts(row)
    replacements = [
        ("fin[32]", "fin[31]"),
        (
            "outp[i] = r;",
            "outp[i] = r.yzx;" if name in _DERIVATIVES else "outp[i] = r.yzxw;",
        ),
        ("+ 0u", "+ 1u"),
    ]
    if name in _DERIVATIVES:
        replacements.append((name + "(", "dFdy(" if name == "dFdx" else "dFdx("))
    else:
        replacements.extend(
            [("sampler2D u0", "sampler2D other"), ("(u0, a1", "(u0, -a1")]
        )
    for field in ("sources", "projected_colors", "companion_sources"):
        src = getattr(row, field)
        if not src:
            continue
        assert not host.accepts(replace(row, **{field: ()}))
        for old, new in replacements:
            for index in (0, 1):
                bad = list(src)
                assert bad[index].count(old) == 1
                bad[index] = bad[index].replace(old, new)
                assert not host.accepts(replace(row, **{field: tuple(bad)}))
    for old, new in replacements:
        changed = {
            field: tuple(s.replace(old, new) for s in getattr(row, field))
            for field in ("sources", "projected_colors", "companion_sources")
        }
        assert not host.accepts(replace(row, **changed))
    if row.companion_sources:
        assert not host.accepts(replace(row, companion_sources=row.projected_colors))
    for swapped in (
        replace(row, partner_target="tint"),
        replace(row, reference="glsl"),
        replace(row, into="glsl"),
    ):
        assert not host.accepts(swapped)
    (idle,), used = execution.run([replace(row, runtime=host.RUNTIME)], "none")
    assert not idle.runtime and not used and idle.unrun == host.NOT_SELECTED


@pytest.mark.parametrize("label", ["projected", "projected-offset"])
@pytest.mark.parametrize("language", ["gles", "webgl"])
def test_rejected_projection_cannot_earn_an_execution(
    label, language, checked, monkeypatch
):
    def validate(lang, source, stage, *args):
        visible = "color = outp[0];" in source
        shifted = "ivec2(1," in source
        reject = (
            lang == language and visible and shifted == (label == "projected-offset")
        )
        return validators.Verdict(
            not reject, "deliberate projection error" if reject else ""
        )

    monkeypatch.setattr(runner, "_validated", validate)
    withheld = _row("textureOffset")
    assert withheld.outcome == "supported"
    assert not execution.executable(withheld)
    assert "deliberate projection error" in withheld.unrun


@pytest.mark.parametrize("missing", ["original", "projected", "gradient"])
@pytest.mark.parametrize("device", host.DEVICES)
def test_no_missing_draw_can_be_replaced_by_the_other_two(
    checked, monkeypatch, missing, device
):
    from tools.coverage import linking, webgl

    row = _row("dFdx")

    def result(source, which):
        role = next(
            kind for program, kind in host._passes(row) if source in program.sources
        )
        values = list(functions.expected(row.feature.name, role))
        if (role, which) == (missing, device):
            values.pop()
        return {"values": values, "version": "OpenGL ES 3.2 Mesa"}

    def native(api, jobs, root):
        return {
            job["id"]: result(job["webgl_pair"], host.DEVICES[0]) for job in jobs
        }, host.DEVICES[0]

    def browser(items):
        return (
            "Chromium",
            [[result(r.sources[0], host.DEVICES[1])] for _, r in items],
            "",
        )

    monkeypatch.setattr(linking, "_link_chunk", native)
    monkeypatch.setattr(webgl, "read_batch", browser)
    (seen,), used = execution.run([replace(row, runtime=host.RUNTIME)], host.RUNTIME)
    assert not seen.runtime and not used and "incomplete readback" in seen.unrun


def test_sampler_binding_and_projection_are_independent_requirements(
    checked, monkeypatch
):
    row = _row("textureProjOffset")
    for before, after in (
        ("binding = 8", "binding = 7"),
        ("binding = 0", "binding = 1"),
    ):
        bad = {
            field: (source.replace(before, after), other)
            for field in ("sources", "projected_colors", "companion_sources")
            for source, other in (getattr(row, field),)
        }
        assert not host.accepts(replace(row, **bad))
    translate = runner.translate

    def changed(*args, **kwargs):
        # Even when the same substitution is made in both translations,
        # matching projected bodies no longer attest to the original function.
        return translate(*args, **kwargs).replace("dFdx(a0)", "dFdy(a0)")

    monkeypatch.setattr(runner, "translate", changed)
    withheld = _row("dFdx")
    assert (
        not execution.executable(withheld)
        and "unexpected ES function" in withheld.unrun
    )
