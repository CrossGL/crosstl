"""The shape of the source probe a translation matrix cell translates, and the cells no probe shape can measure.

A cell into WebGL, which has no storage buffers, translates the source's uniform-shaped probe of a function
(:mod:`tools.coverage.uniform_probes`); a Metal tessellation evaluation cell into GLSL is untested, since Metal leaves
the modes GLSL states in the shader to the render pipeline.
"""

import pytest

from tools.coverage import __main__ as cli
from tools.coverage import (
    features,
    lowering,
    pairs,
    probes,
    report,
    runner,
    spirv_input,
    uniform_probes,
    validators,
)
from tools.coverage.model import PAIR, Feature, Param, Result, Signature, Type
from tools.coverage.upstream import UpstreamError

FLOAT = Type("float")
DERIVATIVE = Signature(FLOAT, (Param(FLOAT),))
DPDX = {"semantic": "OpDPdx"}
DISCARD = {"semantic": "construct:control-flow/discard"}
TESSELLATION = {"semantic": "construct:stage/tessellation-evaluation"}
# Each source language's feature for dFdx, the storage buffer its native probe declares and the uniform its
# uniform-shaped probe declares instead.
DERIVATIVES = {
    "glsl": ("dFdx", "buffer B", "uniform B0 { float fin[32]; }"),
    "gles": ("dFdx", "buffer B", "uniform B0 { float fin[32]; }"),
    "hlsl": ("ddx", "StructuredBuffer", "cbuffer B0 : register(b0) { float fin[32]; }"),
    "slang": (
        "ddx",
        "StructuredBuffer",
        "cbuffer B0 : register(b0) { float fin[32]; }",
    ),
    "metal": ("dfdx", "device ", "constant U_fin& u_fin [[buffer(0)]]"),
    "wgsl": ("dpdx", "var<storage", "var<uniform> fin: array<vec4<f32>, 8>"),
    "spirv": ("OpDPdx", "StorageBuffer", "Uniform"),
}
WEBGL_DFDX = Feature("webgl", "function", "dFdx", DERIVATIVE, stage="fragment")


def row(language, direction, *features):
    return {
        "language": language,
        "direction": direction,
        "offered": True,
        "features": [
            {"name": name, "category": category, "outcome": "supported", **extra}
            for name, category, extra in features
        ],
    }


def rows():
    return [
        row(
            "glsl",
            "input",
            ("dFdx", "function", DPDX),
            ("discard", "control-flow", DISCARD),
        ),
        row(
            "glsl",
            "output",
            ("dFdx", "function", DPDX),
            ("discard", "control-flow", DISCARD),
            ("tessellation-evaluation", "stage", TESSELLATION),
        ),
        row(
            "metal",
            "input",
            ("dfdx", "function", DPDX),
            ("tessellation-evaluation", "stage", TESSELLATION),
        ),
        row(
            "metal",
            "output",
            ("dfdx", "function", DPDX),
            ("tessellation-evaluation", "stage", TESSELLATION),
        ),
        row(
            "webgl",
            "output",
            ("dFdx", "function", DPDX),
            ("discard", "control-flow", DISCARD),
        ),
        row("spirv", "output", ("tessellation-evaluation", "stage", TESSELLATION)),
    ]


CATALOG = {
    "glsl": [
        Feature("glsl", "function", "dFdx", DERIVATIVE, stage="fragment"),
        Feature("glsl", "control-flow", "discard", None, stage="fragment"),
        Feature(
            "glsl",
            "stage",
            "tessellation-evaluation",
            None,
            stage="tessellation-evaluation",
        ),
    ],
    "metal": [
        Feature("metal", "function", "dfdx", DERIVATIVE, stage="fragment"),
        Feature(
            "metal",
            "stage",
            "tessellation-evaluation",
            None,
            stage="tessellation-evaluation",
        ),
    ],
    "webgl": [
        WEBGL_DFDX,
        Feature("webgl", "control-flow", "discard", None, stage="fragment"),
    ],
    "spirv": [
        Feature(
            "spirv",
            "stage",
            "tessellation-evaluation",
            None,
            stage="tessellation-evaluation",
        )
    ],
}


def test_a_function_into_webgl_is_translated_from_its_uniform_shaped_probe():
    measured = pairs.plan(rows(), ["webgl"], CATALOG.__getitem__)
    assert not measured.results
    assert sorted((job[0].name, job[0].language, job[2]) for job in measured.jobs) == [
        ("dFdx", "glsl", "webgl"),
        ("dfdx", "metal", "webgl"),
        ("discard", "glsl", "webgl"),
    ]
    glsl_dfdx, discard, metal_dfdx = (
        CATALOG["glsl"][0],
        CATALOG["glsl"][1],
        CATALOG["metal"][0],
    )
    assert pairs.uniform_shaped(glsl_dfdx, "glsl", "webgl")
    assert pairs.uniform_shaped(metal_dfdx, "metal", "webgl")
    # A construct's probe is a program of its own, and a target with storage buffers translates the native probe.
    assert not pairs.uniform_shaped(discard, "glsl", "webgl")
    assert not pairs.uniform_shaped(metal_dfdx, "metal", "glsl")
    assert not pairs.uniform_shaped(WEBGL_DFDX, "webgl", "webgl")


def test_the_split_matrix_validates_metal_to_webgl_once_on_the_metal_host(
    monkeypatch, tmp_path, capsys
):
    source = tmp_path / "rows.json"
    report.write({"backends": rows()}, source)
    monkeypatch.setattr(
        features, "load", lambda language, offline=False: CATALOG[language]
    )
    monkeypatch.setattr(validators, "version", lambda tool: "test")
    checked = []

    def run(jobs, workers, keep):
        checked.extend((f.language, target, f.name) for f, _, target, _ in jobs)
        return [Result(f, PAIR, "supported", into=target) for f, _, target, _ in jobs]

    monkeypatch.setattr(runner, "run", run)
    args = ["run", "--pairs", str(source), "--group-by-compiler", "--strict"]
    monkeypatch.setattr(
        validators, "command", lambda tool: (tool,) if tool == "metal" else ()
    )
    assert cli.main([*args, "--backend", "metal"]) == 2
    assert "webgl (glslangValidator)" in capsys.readouterr().err
    assert not checked
    reports = []
    for backend in ("webgl", "metal"):
        installed = {validators.TOOLS["webgl"], validators.TOOLS[backend]}
        monkeypatch.setattr(
            validators, "command", lambda tool: (tool,) if tool in installed else ()
        )
        path = tmp_path / f"{backend}.json"
        assert cli.main([*args, "--backend", backend, "--output", str(path)]) == 0
        reports.append(report.load(path))
    [linux, apple] = reports
    assert {(c["source"], c["target"]) for c in linux["pairs"]} == {("glsl", "webgl")}
    assert {(c["source"], c["target"]) for c in apple["pairs"]} == {
        ("glsl", "metal"),
        ("metal", "webgl"),
    }
    assert apple["validators"].keys() >= {"metal", "glslangValidator"}
    expected = pairs.plan(rows(), ["metal", "webgl"], CATALOG.__getitem__)
    assert sorted(checked) == sorted(
        (f.language, target, f.name) for f, _, target, _ in expected.jobs
    )
    merged = report.merge(reports)
    assert [(c["source"], c["target"]) for c in merged["pairs"]] == expected.cells
    assert cli.main(["run", "--group-by-compiler"]) == 2
    assert "needs --pairs" in capsys.readouterr().err


# The group each source's feature list files its derivative under. With DERIVATIVES this gives the feature
# features.load returns, so the probe-shape tests need no cached upstream sources;
# test_the_derivative_features_are_the_pinned_ones checks the copies against the sources when they are cached.
DERIVATIVE_GROUPS = {
    "glsl": "fragment-processing-functions",
    "gles": "fragment-processing-functions",
    "hlsl": "intrinsics",
    "slang": "hlsl",
    "metal": "graphics",
    "wgsl": "builtin functions",
    "spirv": "core-derivative",
}


def _derivative(source):
    vector = Type("float", (2,) if source in ("hlsl", "slang") else (3,))
    return Feature(
        source,
        "function",
        DERIVATIVES[source][0],
        Signature(vector, (Param(vector),)),
        group=DERIVATIVE_GROUPS[source],
        crossgl="dFdx",
        stage="fragment",
        spelling="dFdx" if source == "spirv" else "",
    )


@pytest.mark.parametrize("source", sorted(DERIVATIVES))
def test_the_derivative_features_are_the_pinned_ones(source):
    try:
        loaded = {f.name: f for f in features.load(source, offline=True)}
    except UpstreamError:
        pytest.skip(f"the {source} feature sources are not cached")
    assert loaded[DERIVATIVES[source][0]] == _derivative(source)


def _pinned(source):
    if source == "spirv" and not lowering.can_lower("glsl"):
        pytest.skip("SPIR-V probes are lowered from GLSL with glslangValidator")
    feature = _derivative(source)
    assert not pairs.outside(feature, "webgl")
    return feature


def _build(feature, source, uniforms):
    if source == "spirv":
        return spirv_input.build(feature, uniforms=uniforms)
    return probes.build(feature, source, uniforms=uniforms)


@pytest.mark.parametrize("source", sorted(DERIVATIVES))
def test_a_uniform_shaped_probe_has_no_storage_buffer(source):
    feature = _pinned(source)
    name, storage, uniform = DERIVATIVES[source]
    native = _build(feature, source, False)
    shaped = _build(feature, source, True)
    assert storage in native.source
    assert storage not in shaped.source and uniform in shaped.source
    assert (shaped.entry, shaped.suffix) == (native.entry, native.suffix)
    if source != "spirv":
        # The call and its result are the native probe's; the result goes to a local array of one element.
        call = next(line for line in native.source.splitlines() if f"{name}(" in line)
        assert call.strip() in shaped.source
        assert "outp[i] = r;" in shaped.source
        local = "var outp: array<" if source == "wgsl" else " outp[1];"
        assert local in shaped.source and "outp[]" not in shaped.source


@pytest.mark.parametrize("source", sorted(DERIVATIVES))
def test_the_source_compiler_accepts_the_uniform_shaped_probe(source):
    feature = _pinned(source)
    if not validators.available(source, feature.target):
        pytest.skip(f"{validators.missing(source, feature.target)} is not installed")
    shaped = _build(feature, source, True)
    assert pairs._shaped_rejection(feature, source, shaped) == ""


@pytest.mark.parametrize("source", ["glsl", "gles", "spirv", "metal"])
def test_a_uniform_shaped_cell_into_webgl_is_supported(source):
    feature = _pinned(source)
    for language, target in ((source, feature.target), ("webgl", "")):
        if not validators.available(language, target):
            pytest.skip(f"{validators.missing(language, target)} is not installed")
    result = pairs.run_pair(feature, source, "webgl", WEBGL_DFDX)
    assert (result.outcome, result.direction, result.into) == (
        "supported",
        PAIR,
        "webgl",
    ), result.detail


def test_a_source_without_a_uniform_shaped_dialect_is_untested(monkeypatch):
    monkeypatch.delitem(uniform_probes.DIALECTS, "rust", raising=False)
    feature = Feature(
        "rust", "method", "Derivative::dfdx", DERIVATIVE, stage="fragment"
    )
    result = pairs.run_pair(feature, "rust", "webgl", WEBGL_DFDX)
    assert (result.outcome, result.into) == ("untested", "webgl")
    assert result.detail == (
        "the rust probe reads and writes storage buffers, and GLSL ES 3.00 has no storage buffers: its storage "
        "qualifiers have no buffer (section 4.3); no uniform-shaped rust probe yet"
    )


@pytest.mark.parametrize(
    "name, operation",
    [
        ("Derivative::dfdx", "dFdx"),
        ("Derivative::dfdy", "dFdy"),
        ("Derivative::fwidth", "fwidth"),
        ("SampledImage::sample", "texture"),
    ],
)
def test_rust_uniform_fragment_probes_reach_webgl(name, operation):
    try:
        source = {f.name: f for f in features.load("rust", offline=True)}[name]
        partner = {f.name: f for f in features.load("webgl", offline=True)}[operation]
    except UpstreamError:
        pytest.skip("the Rust or WebGL feature sources are not cached")
    native = probes.build(source, "rust")
    shaped = probes.build(source, "rust", uniforms=True)
    assert "storage_buffer" in native.source and "storage_buffer" not in shaped.source
    assert (
        "#[spirv(uniform, descriptor_set = 0, binding = 0)] fin: &[Vec4; 8]"
        in shaped.source
    )
    assert "fin[0].x" in shaped.source and "outp[i] = r;" in shaped.source
    if operation == "texture":
        assert "Vec2::new(fin[0].x, fin[0].y)" in shaped.source
        assert "binding = 8)] u0: &SampledImage" in shaped.source
        assert "*color = outp[i];" in shaped.source
    else:
        assert "*color = Vec4::splat(outp[i]);" in shaped.source
    translated = runner.translate(shaped.source, shaped.suffix, "webgl", "rust")
    assert f" = {operation}(" in translated and "outp[i] = r;" in translated
    color = "outp[i]" if operation == "texture" else "vec4(outp[i])"
    assert f"fragColor = {color};" in translated
    assert "vec4 fin[8];" in translated
    for feature in (source, partner):
        if not validators.available(feature.language, feature.target):
            pytest.skip(
                f"{validators.missing(feature.language, feature.target)} is not installed"
            )
    result = pairs.run_pair(source, "rust", "webgl", partner)
    assert result.outcome == "supported", result.detail


def test_rust_uniform_probes_preserve_the_packed_vector_stride_and_input_limit():
    dialect = uniform_probes.DIALECTS["rust"]
    assert dialect.read("fin", 5) == "fin[1].y"
    assert dialect.read("fin", 31) == "fin[7].w"
    with pytest.raises(probes.ProbeError, match="float inputs"):
        dialect.fragment([("u32", "uin"), ("f32", "outp")], [])
    with pytest.raises(probes.ProbeError, match="Vec4 result"):
        dialect.fragment([("f32", "fin"), ("i32", "outp")], [])


def test_only_a_fragment_function_has_a_uniform_shaped_probe():
    compute = Feature("glsl", "function", "sin", DERIVATIVE, stage="compute")
    with pytest.raises(probes.ProbeError, match="fragment shader of a function"):
        probes.build(compute, "glsl", uniforms=True)
    with pytest.raises(probes.ProbeError, match="fragment shader of a function"):
        probes.build(CATALOG["glsl"][1], "glsl", uniforms=True)


def test_a_uniform_shaped_probe_the_source_cannot_check_is_untested(monkeypatch):
    feature = CATALOG["glsl"][0]
    shaped = probes.build(feature, "glsl", uniforms=True)
    monkeypatch.setattr(
        validators, "missing", lambda language, target="": "glslangValidator"
    )
    monkeypatch.setattr(validators, "available", lambda language, target="": False)
    assert pairs._shaped_rejection(feature, "glsl", shaped) == (
        "glslangValidator is not installed to check the uniform-shaped glsl probe"
    )
    monkeypatch.setattr(validators, "available", lambda language, target="": True)
    monkeypatch.setattr(
        runner,
        "_native_verdict",
        lambda feature, language, source, entry: (
            feature,
            validators.Verdict(False, "ERROR: 0:3: 'B0'"),
        ),
    )
    assert pairs._shaped_rejection(feature, "glsl", shaped) == (
        "the uniform-shaped glsl probe is rejected: ERROR: 0:3: 'B0'"
    )
    # run_pair reports either reason as untested, before it translates anything.
    monkeypatch.setattr(runner, "translate", lambda *args: pytest.fail("translated"))
    result = pairs.run_pair(feature, "glsl", "webgl", WEBGL_DFDX)
    assert (result.outcome, result.detail) == (
        "untested",
        "the uniform-shaped glsl probe is rejected: ERROR: 0:3: 'B0'",
    )


def test_a_uniform_shaped_probe_reads_no_more_than_the_uniform_array():
    dialect = uniform_probes.DIALECTS["wgsl"]
    assert dialect.read("fin", 5) == "fin[(i + 5u) / 4u][(i + 5u) % 4u]"
    assert uniform_probes.DIALECTS["metal"].read("iin", 1) == "u_iin.iin[i + 1u]"
    for language in uniform_probes.DIALECTS:
        with pytest.raises(probes.ProbeError, match="more than 32 elements"):
            uniform_probes.DIALECTS[language].read("fin", 32)


def test_metal_tessellation_into_glsl_is_untested_for_its_pipeline_modes():
    tessellation = CATALOG["metal"][1]
    reason = pairs.unmeasurable(tessellation, "metal", "glsl")
    assert "tessellationPartitionMode" in reason and "section 4.4.1.1" in reason
    assert pairs.unmeasurable(tessellation, "metal", "gles") == reason
    # SPIR-V states the modes on either tessellation stage, so the evaluation stage alone translates.
    assert pairs.unmeasurable(tessellation, "metal", "spirv") == ""
    assert pairs.unmeasurable(tessellation, "glsl", "glsl") == ""
    measured = pairs.plan(rows(), ["spirv"], CATALOG.__getitem__)
    assert [(job[0].name, job[2]) for job in measured.jobs] == [
        ("tessellation-evaluation", "spirv")
    ]
    measured = pairs.plan(rows(), ["glsl"], CATALOG.__getitem__)
    untested = [
        r for r in measured.results if r.feature.name == "tessellation-evaluation"
    ]
    assert [(r.outcome, r.into, r.detail) for r in untested] == [
        ("untested", "glsl", reason)
    ]
