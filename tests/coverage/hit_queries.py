"""Check ray hit shaders in both directions and across translation pairs."""

from dataclasses import replace

import pytest

from tests.conformance import runtimes
from tools.coverage import execution, lowering, probes, runner, validators, vulkan_draws
from tools.coverage.model import PAIR, Feature, Signature, Type


def query_feature(name, language):
    if name in (
        "WorldRayOrigin",
        "WorldRayDirection",
        "ObjectRayOrigin",
        "ObjectRayDirection",
    ):
        result = Type("float", (3,))
    elif name in ("DispatchRaysIndex", "DispatchRaysDimensions"):
        result = Type("uint", (3,))
    elif name in (
        "HitKind",
        "RayFlags",
        "InstanceID",
        "InstanceIndex",
        "GeometryIndex",
        "PrimitiveIndex",
    ):
        result = Type("uint")
    else:
        result = Type("float")
    return Feature(
        language,
        "function",
        name,
        Signature(result, ()),
        group="intrinsics" if language == "hlsl" else "hlsl",
        crossgl=name,
        stage="closest-hit",
    )


def hit_rows(tmp_path, names, feature):
    jobs = []
    for name in names:
        for language, other in (("hlsl", "slang"), ("slang", "hlsl")):
            f = feature(name, language)
            jobs.extend((f, side, language) for side in ("input", "output"))
            jobs.append((f, PAIR, other, feature(name, other)))
    assert len(jobs) == 6 * len(names)
    return checked_hit_rows(tmp_path, jobs)


def checked_hit_rows(tmp_path, jobs):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not all(lowering.can_lower(lang) for lang in ("hlsl", "slang", "glsl")):
        pytest.skip("requires DXC, slangc and glslang")
    if not validators.available("spirv"):
        pytest.skip("requires SPIR-V tools")

    rows = runner.run(jobs, workers=1, keep=tmp_path)
    assert len(rows) == len(jobs)
    for row, job in zip(rows, jobs):
        assert row.feature == job[0] and row.direction == job[1]
        assert row.into == (job[2] if job[1] == PAIR else "")
        assert row.outcome == "supported" and vulkan_draws.accepts(row)
    return runtime, rows


def query_rows(tmp_path, *names):
    runtime, rows = hit_rows(tmp_path, names, query_feature)
    for row in rows:
        language = row.feature.language
        leg = "to-" + row.into if row.direction == PAIR else row.direction
        folder = tmp_path / (language + "-" + leg) / row.feature.name
        original = probes.build(row.feature, "crossgl" if leg == "output" else language)
        assert "outp" in original.source
        assert (folder / ("probe" + original.suffix)).read_text() == original.source
        native, translated = row.sources
        assert "StructuredBuffer" not in native + translated
        call = row.feature.name + "()"
        assert call in native and call in translated
        assert (folder / ("draw-native." + language)).read_text() == native
        assert (
            folder / ("draw-translated." + (row.into or language))
        ).read_text() == translated
    return runtime, rows


def check_packed_query(tmp_path, name, builtin, *, bits, substitute):
    runtime, rows = query_rows(tmp_path, name)
    assert len(rows) == 6

    # A forced bit must fail on exactly one of the two launches.
    def forced(row, bit, *, both=False):
        native, translated = row.sources
        old = str(0x3F800000)
        new = str(0x3F800000 | bit)
        assert old in translated
        if both:
            assert "0x3f800000u" in native
            native = native.replace("0x3f800000u", new + "u")
        return replace(row, sources=(native, translated.replace(old, new)))

    native, translated = rows[1].sources
    checks, used = execution.run(
        [
            *rows,
            forced(rows[2], bits[0]),
            forced(rows[5], bits[1]),
            forced(rows[0], bits[1], both=True),
            replace(
                rows[1], sources=(native, translated.replace(name + "()", substitute))
            ),
        ],
        runtime.id,
        workers=1,
    )
    assert used == [runtime.id]
    assert len(checks) == 10
    for row in checks[:6]:
        assert row.runtime == runtime.id and row.outcome == "supported"
    for row, seed in zip(checks[6:8], ("9.25", "-5.0")):
        assert row.runtime == runtime.id and row.outcome == "wrong"
        assert execution.failure(row.detail) == execution.DIVERGED
        assert f"Reply {seed}, caller word 3" in row.detail
    assert not checks[8].runtime and "native probe diverged" in checks[8].unrun
    assert not checks[9].runtime and builtin in checks[9].unrun
