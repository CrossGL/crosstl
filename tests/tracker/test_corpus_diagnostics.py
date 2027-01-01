"""Keep corpus reports stable across compiler runs and informative across programs."""

import copy

import pytest

from tools.tracker import engine
from tools.tracker.model import items_of

from .test_corpus_issues import findings, issued
from .test_sources import cell


def _glsl(folder, *, name="cgl_memory_vec3_16", target="glsl", structured=True):
    suffix = ".essl.glsl" if target == "essl" else ".glsl"
    path = f"{folder}/Shaders.metal{suffix}"
    detail = f"{path}:291: '{name}' : no matching overloaded function found"
    return cell(
        "Shaders.metal",
        target,
        "invalid",
        f"{path}\nERROR: {detail}\n",
        language="metal",
        commands=[f"glslangValidator -S comp {path}"],
        errors=[detail] if structured else [],
    )


@pytest.mark.parametrize("target,prefix", [("glsl", "glslang"), ("essl", "webgl")])
@pytest.mark.parametrize("structured", [False, True])
def test_a_new_specialized_copy_does_not_rewrite_the_issue(target, prefix, structured):
    def report(folder, **options):
        return findings(
            [_glsl(folder, target=target, structured=structured, **options)]
        )

    first = report(f"/tmp/crosstl-{prefix}-rfb5aze3")
    folder = f"/home/runner/work/_temp/crosstl-{prefix}-ada5x2x8"
    previous = issued(first)
    (issue,) = (f for f in first[0].findings if not f.structural)
    assert "cgl_memory_vec3_16" in issue.title
    assert "/tmp" not in issue.title + issue.body
    assert ".glsl:291:" in issue.body
    assert engine.plan(report(folder), previous) == ([], 0)
    (action,), deferred = engine.plan(report(folder, name="cgl_alt_type"), previous)
    assert not deferred and (action.kind, action.key) == ("edit", issue.key)
    assert "cgl_alt_type" in action.body


def test_paths_in_the_program_and_unrelated_diagnostics_are_kept():
    folder = "/tmp/crosstl-glslang-rfb5aze3"
    record = _glsl(folder)
    record["errors"].append(f"{folder}/shader.inc:17: expected a declaration")
    original = copy.deepcopy(record)
    (issue,) = (f for f in findings([record])[0].findings if not f.structural)
    assert f"{folder}/shader.inc:17:" in issue.body
    assert record == original
    for command in ([], ["glslangValidator -S comp /project/Shaders.metal.glsl"]):
        (other,) = (
            f
            for f in findings([dict(record, commands=command)])[0].findings
            if not f.structural
        )
        assert f"{folder}/Shaders.metal.glsl:291:" in other.body
        assert other.key == issue.key


def _dxc(unit, size, structured):
    reason = f"Total Thread Group Shared Memory storage is {size}, exceeded 32768."
    return cell(
        unit,
        "hlsl",
        "invalid",
        f"error: validation errors\r\nerror: {reason}\nValidation failed.\n",
        language="metal",
        errors=["validation errors", reason] if structured else [],
    )


@pytest.mark.parametrize("structured", [False, True])
def test_dxc_validation_banners_do_not_hide_another_programs_error(structured):
    first = _dxc("Candle.metal", 53760, structured)
    second = _dxc("MLX.metal", 40448, structured)
    scan = findings([first, second])
    (issue,) = (f for f in scan[0].findings if not f.structural)
    assert issue.key == "corpus/3b40c05e132f"
    assert items_of(issue.body) == {"check/" + f["cell"] for f in (first, second)}
    assert "53760" not in issue.title and "40448" not in issue.title
    assert any(
        "Candle.metal" in line and "53760" in line for line in issue.body.splitlines()
    )
    assert any(
        "MLX.metal" in line and "40448" in line for line in issue.body.splitlines()
    )
    previous = issued(scan)
    assert engine.plan(findings([second, first]), previous) == ([], 0)
    changed = findings([first, _dxc("MLX.metal", 45056, structured)])
    (action,), deferred = engine.plan(changed, previous)
    assert not deferred and (action.kind, action.key) == ("edit", issue.key)
    assert "45056" in action.body and "40448" not in action.body
    assert items_of(action.body) == items_of(issue.body)


def test_a_single_dxc_issue_leads_with_the_specific_reason():
    row = _dxc("MLX.metal", 40448, True)
    (issue,) = (f for f in findings([row])[0].findings if not f.structural)
    assert "storage is 40448, exceeded 32768" in issue.title
    banner = dict(row, errors=["validation errors"], message="error: validation errors")
    (old,) = (f for f in findings([banner])[0].findings if not f.structural)
    assert old.key == issue.key and "validation errors" in old.title
