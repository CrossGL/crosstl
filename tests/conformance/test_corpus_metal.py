"""A Metal library can compile even when an expected ray-tracing entry is gone."""

from pathlib import Path

import pytest

import crosstl

from .corpus import checks, run, worker
from .corpus.manifest import Unit


def shader(primitive="triangle", name="anyhit_main", result="CrossGLAnyHit"):
    return f"""
[[intersection({primitive}, triangle_data, instancing, world_space_data)]]
{result} {name}(uint index [[primitive_id]]) {{ return {{}}; }}
"""


ANY_HIT = shader()
INTERSECTION = shader("bounding_box", "intersection_main", "CrossGLReportedHit")
CALLABLE = "[[visible]] void callable_main() {}"


@pytest.mark.parametrize(
    "suffix,stage,body",
    [
        ("rahit", "ray_any_hit", "ignoreIntersectionEXT;"),
        ("rint", "ray_intersection", "reportIntersectionEXT(1.0, 0u);"),
    ],
)
def test_metal_ray_translation_defines_the_expected_entry(
    tmp_path, suffix, stage, body
):
    path = tmp_path / f"probe.{suffix}"
    path.write_text(
        "#version 460\n#extension GL_EXT_ray_tracing : require\n"
        f"void main() {{ {body} }}\n"
    )
    unit = Unit("s", "glsl", "held-out", path.name, "0" * 64, (stage,), path, "main")
    job = run.translation_job(unit, "metal", tmp_path)
    result = worker.translate_job(job, crosstl.translate_artifacts)
    assert result["status"] == "translated", result
    artifact = Path(job["artifact"])
    assert (
        checks.count_entries(
            artifact.read_text(), "metal", stages=unit.stages, entry=unit.entry
        )
        == 1
    )
    verdict = checks.check(artifact, "metal", unit.stages)
    assert verdict["verdict"] in {"accepted", "unavailable"}, verdict
    assert run.classify(
        result, verdict, artifact, "metal", stages=unit.stages, entry=unit.entry
    ) == ("usable" if verdict["verdict"] == "accepted" else "unvalidated")


def measure(
    tmp_path,
    monkeypatch,
    code,
    stage="ray_any_hit",
    *,
    entry="main",
    verdict="accepted",
    markers=0,
):
    unit = Unit(
        "s", "glsl", "held-out", "hit", "0" * 64, (stage,), tmp_path / "hit", entry
    )

    def translate(jobs, *args):
        path = Path(jobs[0]["artifact"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code)
        return {jobs[0]["id"]: {"status": "translated", "markers": markers}}

    def compile_metal(path, target, stages):
        assert target == "metal" and stages == (stage,)
        return {"verdict": verdict, "log": "", "commands": []}

    monkeypatch.setattr(run, "translate_all", translate)
    monkeypatch.setattr(checks, "check", compile_metal)
    (record,) = run.measure([unit], ["metal"], tmp_path, workers=1, timeout=10)
    return record["outcome"]


@pytest.mark.parametrize(
    "code, stage, entry",
    [
        (ANY_HIT, "ray_any_hit", "main"),
        (INTERSECTION, "ray_intersection", "main"),
        (shader(name="anyhit_filter"), "ray_any_hit", "filter"),
        (shader(name="anyhit_main_2"), "ray_any_hit", "main"),
        (CALLABLE, "ray_callable", "main"),
    ],
)
def test_dispatch_entry_matches_the_source(tmp_path, monkeypatch, code, stage, entry):
    assert measure(tmp_path, monkeypatch, code, stage, entry=entry) == "usable"


@pytest.mark.parametrize(
    "code",
    [
        INTERSECTION,
        shader("bounding_box"),
        shader(name="helper"),
        shader(name="anyhit_main_1"),
        shader(name="anyhit_main_extra"),
        ANY_HIT.replace("intersection", "visible"),
        CALLABLE,
        "[[visible]] void anyhit_main() {}",
        '[[host_name("anyhit_main")]] kernel void helper() {}',
        ANY_HIT.split("{", 1)[0] + ";\nvoid helper() {}",
        ANY_HIT + shader().replace("uint index", "float index"),
        ANY_HIT + "void anyhit_main(float value) {}",
        ANY_HIT + shader(name="anyhit_main_2"),
        "/* " + ANY_HIT + " */",
        "// " + ANY_HIT.replace("\n", " "),
        'constant char* source = "' + ANY_HIT.replace("\n", " ") + '";',
        "#if 0\n" + ANY_HIT + "#endif\n",
        "#define UNUSED " + ANY_HIT.replace("\n", " "),
        "struct Unused {" + ANY_HIT + "};",
        "#if 0\n" + ANY_HIT + "#endif\n" + CALLABLE,
    ],
)
def test_unrelated_or_ambiguous_library_stays_degraded(tmp_path, monkeypatch, code):
    assert measure(tmp_path, monkeypatch, code) == "degraded"


@pytest.mark.parametrize(
    "verdict,outcome",
    [
        ("timeout", "validator-timeout"),
        ("rejected", "invalid"),
        ("unavailable", "unvalidated"),
    ],
)
def test_native_verdict_still_required(tmp_path, monkeypatch, verdict, outcome):
    assert measure(tmp_path, monkeypatch, ANY_HIT, verdict=verdict) == outcome


def test_marker_or_wrong_entry_does_not_gain_credit(tmp_path, monkeypatch):
    assert measure(tmp_path, monkeypatch, ANY_HIT, markers=1) == "degraded"
    assert measure(tmp_path, monkeypatch, ANY_HIT, entry="other") == "degraded"
    assert measure(tmp_path, monkeypatch, ANY_HIT, entry=None) == "degraded"
    assert measure(tmp_path, monkeypatch, ANY_HIT, "ray_callable") == "degraded"


def test_terrain_patch_vertex_has_the_render_pipeline_modes():
    from .corpus.manifest import GLSLANG_STAGE, load

    source = load()["slices"]["apple-metal"]
    (row,) = (
        u for u in source["units"] if u["path"].endswith("/AAPLTerrainRenderer.metal")
    )
    # AAPLTerrainRenderer.mm configures fractional odd on the shared Terrain
    # and Terrain Shadow descriptor and retains the default clockwise winding.
    assert row["sourceOptions"] == {
        "domain_partitioning": "fractional_odd",
        "domain_output_topology": "triangle_cw",
    }
    assert GLSLANG_STAGE["tessellation_evaluation"] == "tese"
