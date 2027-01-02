import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from .corpus import checks, manifest, run
from .corpus.kernel_samples import spread
from .corpus.manifest import Unit, load, project_files, rebuild
from .corpus.worker import markers, translate_job

COMPUTE_GLSL = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Data { uint values[]; };
void main() { values[gl_GlobalInvocationID.x] += 1u; }
"""


def test_manifest_is_complete_and_scoped():
    data = load()
    assert set(data["projects"]) == {
        "apple-metal-samples",
        "candle",
        "llama-cpp",
        "mlx",
        "pytorch",
        "sascha-vulkan",
        "vulkan-samples",
    }
    languages = {entry["language"] for entry in data["slices"].values()}
    assert languages == set(manifest.LANGUAGES)
    for spec in data["projects"].values():
        assert len(spec["commit"]) == 40 and spec["licence"] and spec["licenceFiles"]
    total = 0
    for name, entry in data["slices"].items():
        paths = [unit["path"] for unit in entry["units"]]
        assert paths == sorted(set(paths)), name
        for unit in entry["units"]:
            assert len(unit["sha256"]) == 64 and set(unit["stages"]) <= set(
                manifest.STAGES
            )
            assert (
                not Path(unit["path"]).is_absolute()
                and ".." not in Path(unit["path"]).parts
            )
        total += len(paths)
    assert total == 1694
    # Every source language is translated from by its own CrossTL frontend.
    assert set(run.SOURCE_BACKENDS) == set(manifest.LANGUAGES)
    origin = {unit["path"] for unit in data["slices"]["sascha-glsl"]["units"]}
    assert {
        unit["source"] for unit in data["slices"]["sascha-spirv"]["units"]
    } <= origin


def test_project_files_cover_licences_units_and_support():
    data = load()
    files = project_files(data, "candle")
    assert {"LICENSE-MIT", "LICENSE-APACHE"} <= set(files)
    for name in ("candle-metal", "candle-cuda"):
        slice_ = data["slices"][name]
        units = {unit["path"] for unit in slice_["units"]}
        assert units <= set(files)
        assert all(files[path] for path in units)
        # Support files (the units' include closure) are fetched and verified too.
        assert all(files[path] == digest for path, digest in slice_["support"].items())


def _git(repo, *arguments):
    subprocess.run(
        ["git", "-C", str(repo), *arguments], check=True, capture_output=True
    )


@pytest.fixture
def pinned_project(tmp_path):
    """A local repository with one GLSL unit, an include and a licence, pinned at its first commit."""
    origin = tmp_path / "origin"
    (origin / "shaders" / "inc").mkdir(parents=True)
    (origin / "shaders" / "add.comp").write_text(
        '#include "inc/common.glsl"\n' + COMPUTE_GLSL
    )
    (origin / "shaders" / "inc" / "common.glsl").write_text("// shared\n")
    (origin / "shaders" / "unlisted.comp").write_text(COMPUTE_GLSL)
    (origin / "LICENSE").write_text("MIT\n")
    _git(tmp_path, "init", "-q", str(origin))
    _git(origin, "add", ".")
    _git(
        origin,
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@example.com",
        "commit",
        "-q",
        "-m",
        "pin",
    )
    _git(origin, "config", "uploadpack.allowFilter", "true")
    _git(origin, "config", "uploadpack.allowAnySHA1InWant", "true")
    commit = subprocess.run(
        ["git", "-C", str(origin), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    data = {
        "schemaVersion": 1,
        "projects": {
            "demo": {
                "repository": origin.as_uri(),
                "commit": commit,
                "licence": "MIT",
                "licenceFiles": ["LICENSE"],
            }
        },
        "slices": {
            "demo-glsl": {
                "project": "demo",
                "language": "glsl",
                "tag": "held-out",
                "support": {
                    "shaders/inc/common.glsl": manifest.sha256(
                        origin / "shaders" / "inc" / "common.glsl"
                    )
                },
                "units": [
                    {
                        "path": "shaders/add.comp",
                        "sha256": manifest.sha256(origin / "shaders" / "add.comp"),
                        "stages": ["compute"],
                        "entry": "main",
                        "includeDirs": ["shaders"],
                    }
                ],
            }
        },
    }
    return data, origin


def test_rebuild_checks_out_exactly_the_pinned_files(tmp_path, pinned_project):
    data, _ = pinned_project
    units, problems = rebuild(tmp_path / "cache", data)
    assert problems == []
    (unit,) = units
    assert unit.id == "demo-glsl:shaders/add.comp" and unit.stages == ("compute",)
    root = tmp_path / "cache" / "sources" / "demo"
    assert unit.file == root / "shaders" / "add.comp"
    assert unit.include_dirs == (str(root / "shaders"),)
    assert (root / "shaders" / "inc" / "common.glsl").is_file()
    assert not (root / "shaders" / "unlisted.comp").exists()
    # A second rebuild reuses the checkout and still verifies it.
    assert rebuild(tmp_path / "cache", data)[1] == []


def test_rebuild_fails_closed_on_changed_or_missing_files(tmp_path, pinned_project):
    data, _ = pinned_project
    entry = data["slices"]["demo-glsl"]
    entry["units"][0]["sha256"] = "0" * 64
    entry["support"]["shaders/inc/missing.glsl"] = "1" * 64
    _, problems = rebuild(tmp_path / "cache", data)
    assert "demo: changed shaders/add.comp" in problems
    assert "demo: missing shaders/inc/missing.glsl" in problems
    with pytest.raises(ValueError, match="Unknown corpus slices"):
        rebuild(tmp_path / "cache", data, ["nope"])


def test_sparse_patterns_are_anchored_and_escaped():
    assert manifest._sparse_pattern("a/b.frag") == "/a/b.frag"
    assert manifest._sparse_pattern("a b/[x]*.h") == "/a\\ b/\\[x]\\*.h"


def test_feasibility_follows_target_stage_support():
    assert run.feasibility(("compute",), "essl") == "infeasible"
    assert run.feasibility(("vertex", "fragment"), "essl") == "feasible"
    assert run.feasibility(("compute", "ray_intersection"), "metal") == "partial"
    assert run.feasibility(("geometry",), "metal") == "infeasible"
    assert run.feasibility(("mesh",), "glsl") == "infeasible"
    assert run.checked_feasibility(("mesh", "fragment"), "glsl") == "partial"
    assert run.checked_feasibility(("ray_intersection",), "metal") == "infeasible"
    assert run.checked_feasibility(("vertex", "fragment"), "glsl") == "feasible"
    assert all(
        run.feasibility((stage,), "spirv") == "feasible" for stage in manifest.STAGES
    )


def test_corpus_counts_glsl_stages_checked_with_vulkan(monkeypatch, tmp_path):
    stages = sorted(manifest.RAY_TRACING | {"mesh", "task"})
    units = [
        Unit("s", "hlsl", "held-out", stage, "0" * 64, (stage,), tmp_path / stage)
        for stage in stages
    ]

    def decline(jobs, *args):
        return {
            job["id"]: {"status": "refused", "diagnosticCode": "project.translate.x"}
            for job in jobs
        }

    monkeypatch.setattr(run, "translate_all", decline)
    rows = run.measure(units, ["glsl", "essl"], tmp_path, workers=1, timeout=10)
    for row in rows:
        assert checks.glsl_environment(row["stages"]) == ["--target-env", "vulkan1.2"]
        assert row["outcome"] == "refused"
        expected = "feasible" if row["target"] == "glsl" else "infeasible"
        assert row["feasibility"] == expected

    source = {
        "language": "hlsl",
        "units": [{"path": stage, "stages": [stage]} for stage in stages],
    }
    cells = {row["cell"]: "R" for row in rows}
    pairs = run.pair_shares(cells, {"slices": {"s": source}})
    assert set(pairs) == {"hlsl->glsl"}
    assert pairs["hlsl->glsl"]["outcomes"] == {"refused": len(stages)}


def test_classification_requires_acceptance_entry_and_no_fallback(tmp_path):
    artifact = tmp_path / "out.spvasm"
    artifact.write_text('OpCapability Shader\nOpEntryPoint GLCompute %main "main"\n')
    accepted = {"verdict": "accepted"}
    assert (
        run.classify(
            {"status": "translated", "markers": 0}, accepted, artifact, "spirv"
        )
        == "usable"
    )
    assert (
        run.classify(
            {"status": "translated", "markers": 2}, accepted, artifact, "spirv"
        )
        == "degraded"
    )
    artifact.write_text("OpCapability Shader\n")
    assert (
        run.classify(
            {"status": "translated", "markers": 0}, accepted, artifact, "spirv"
        )
        == "degraded"
    )
    for verdict, outcome in (
        ("rejected", "invalid"),
        ("timeout", "validator-timeout"),
        ("unavailable", "unvalidated"),
        ("harness-error", "harness-error"),
    ):
        assert (
            run.classify(
                {"status": "translated"}, {"verdict": verdict}, artifact, "spirv"
            )
            == outcome
        )
    for status in ("refused", "translator-error", "timeout", "worker-crash"):
        assert (
            run.classify({"status": status}, {"verdict": None}, artifact, "spirv")
            == status
        )


def test_fallback_markers_and_entry_points():
    assert markers("; WARNING: lowered to 0\nfoo // WARNING x\n") == 2
    assert markers("float placeholder = 0;") == 1
    assert markers("void main() {}") == 0
    assert checks.count_entries("// void main() {}\n", "glsl") == 0
    assert checks.count_entries("void main() {}", "essl") == 1
    assert checks.count_entries("kernel void add(device float* a) {}", "metal") == 1
    assert (
        checks.count_entries(
            "[[object, max_total_threads_per_threadgroup(1)]] void object_main() {}",
            "metal",
        )
        == 1
    )
    vertex = '[shader("vertex")]\nfloat4 VSMain() : SV_Position'
    assert checks.hlsl_entries(vertex, ("vertex",)) == [("VSMain", "vertex")]
    assert checks.count_entries(vertex, "hlsl") == 1
    fragment = '[shader("pixel")] float4 PSMain() : SV_Target { return 0; }'
    assert checks.count_entries(vertex + " { return 0; }\n" + fragment, "hlsl") == 2
    assert checks.count_entries('OpEntryPoint Fragment %1 "main"', "spirv") == 1


def test_hlsl_entry_discovery():
    text = '[numthreads(8, 1, 1)]\nvoid CSMain(uint3 id : SV_DispatchThreadID) {}\n[shader("pixel")]\nfloat4 shade() : SV_Target { return 0; }'
    assert checks.hlsl_entries(text, ("compute",)) == [
        ("CSMain", "compute"),
        ("shade", "fragment"),
    ]
    assert checks.hlsl_entries(
        "float4 main() : SV_Target { return 0; }", ("fragment",)
    ) == [("main", "fragment")]
    assert (
        checks.hlsl_entries(
            "float4 main() : SV_Target { return 0; }", ("vertex", "fragment")
        )
        == []
    )


PRINTF_VERTEX_HLSL = """float4 main(float4 position : POSITION) : SV_Position {
    // printf reports the position in a debug build.
    printf("Position = %v4f", position);
    return position;
}
"""


def test_printf_intrinsic_detection_ignores_declared_functions_and_comments():
    assert checks.calls_printf_intrinsic(PRINTF_VERTEX_HLSL)
    assert checks.calls_printf_intrinsic('uint f(uint v) { return printf("%u", v); }')
    declared = "void printf(uint v) {}\nvoid f() { printf(1u); }"
    assert not checks.calls_printf_intrinsic(declared)
    assert not checks.calls_printf_intrinsic("// printf(1u);\nvoid f() {}")


def test_hlsl_printf_artifacts_are_checked_as_spirv(tmp_path):
    if not checks.tool("dxc").available:
        pytest.skip(checks.tool("dxc").reason)
    printing = tmp_path / "printing.hlsl"
    printing.write_text(PRINTF_VERTEX_HLSL)
    plain = tmp_path / "plain.hlsl"
    plain.write_text(PRINTF_VERTEX_HLSL.replace("printf(", "(void)("))

    verdict = checks.check(printing, "hlsl", ("vertex",))
    assert verdict["verdict"] == "accepted", verdict["log"]
    assert "-spirv" in verdict["commands"][0].split()
    dxil = checks.check(plain, "hlsl", ("vertex",))
    assert "-spirv" not in dxil["commands"][0].split()


def test_hlsl_with_hit_objects_is_checked_as_shader_model_6_9():
    assert checks.hlsl_shader_model("dx::HitObject h = dx::HitObject::MakeNop();") == (
        "6_9"
    )
    assert checks.hlsl_shader_model("dx::MaybeReorderThread(1u, 1u);") == "6_9"
    assert checks.hlsl_shader_model("// dx::HitObject\nvoid f() {}") == "6_6"


def test_hlsl_with_triangle_corners_is_checked_by_the_preview_of_shader_model_6_10(
    monkeypatch, tmp_path
):
    corners = "float3 f() { return TriangleObjectPositions().p0; }"
    assert checks.hlsl_shader_model(corners) == "6_10"
    query = "float3 p = q.CommittedTriangleObjectPositions().p1;"
    assert checks.hlsl_shader_model(query) == "6_10"
    assert checks.hlsl_shader_model(f"// {query}") == "6_6"
    assert checks.hlsl_shader_model("[GroupSharedLimit(40000)]") == "6_10"

    asked = []

    def no_tool(name):
        asked.append(name)
        return SimpleNamespace(available=False, reason=f"{name} was not found")

    monkeypatch.setattr(checks, "tool", no_tool)
    source = tmp_path / "corners.hlsl"
    source.write_text(corners)
    assert checks.check(source, "hlsl", ("ray_closest_hit",))["verdict"] == (
        "unavailable"
    )
    assert set(asked) == {"dxc-preview"}


def test_the_corpus_workflow_installs_the_preview_compiler():
    path = Path(__file__).parents[2] / ".github" / "workflows" / "corpus.yml"
    steps = yaml.safe_load(path.read_text())["jobs"]["corpus"]["steps"]
    installs = [
        step
        for step in steps
        if step.get("uses") == "./.github/actions/install-dxc-preview"
    ]
    assert [step["if"] for step in installs] == ["runner.os == 'Linux'"]
    run = next(step for step in steps if "SLICES" in step.get("env", {}))
    assert run["env"]["CROSSTL_CONFORMANCE_DXC_PREVIEW"] == (
        "${{ env.CROSSTL_COVERAGE_DXC_PREVIEW }}"
    )


def test_glsl_environment_checks_ray_and_mesh_stages_with_vulkan_rules():
    # GL_EXT_ray_tracing and GL_EXT_mesh_shader exist only for SPIR-V generation; every other stage keeps the
    # OpenGL rules.
    assert checks.glsl_environment(["ray_generation"]) == ["--target-env", "vulkan1.2"]
    assert checks.glsl_environment(["ray_closest_hit", "ray_any_hit"]) == [
        "--target-env",
        "vulkan1.2",
    ]
    assert checks.glsl_environment(["mesh"]) == ["--target-env", "vulkan1.2"]
    assert checks.glsl_environment(["task"]) == ["--target-env", "vulkan1.2"]
    assert checks.glsl_environment(["fragment"]) == []
    assert checks.glsl_environment(["mesh", "fragment"]) == []
    # Only a mesh stage writes an input for each primitive.
    per_primitive = "layout(location = 1) perprimitiveEXT flat in uint colour;"
    assert checks.glsl_environment(["fragment"], per_primitive) == [
        "--target-env",
        "vulkan1.2",
    ]


def test_glsl_environment_checks_buffer_references_with_vulkan_rules():
    # GL_EXT_buffer_reference is defined for Vulkan alone.
    block = "layout(buffer_reference, std430) buffer Node { vec4 value; };"
    assert checks.glsl_environment(["vertex"], block) == ["--target-env", "vulkan1.2"]
    plain = "layout(std430, binding = 0) buffer Node { vec4 value; };"
    assert checks.glsl_environment(["vertex"], plain) == []


def test_glsl_specialization_macros_are_defined_after_version(tmp_path):
    artifact = tmp_path / "unit.glsl"
    text = (
        "// record\n#version 450 core\n"
        "/* CrossGL specialization metadata: name=has_map; constant_id=0;\n"
        " * required_override=true; encoding_default=false;\n"
        " * source_macro=CROSSGL_SPECIALIZE_has_map */\n"
        "void main() {}\n"
    )
    artifact.write_text(text)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    source = Path(checks.glsl_specialized_source(artifact, text, scratch))
    assert source.read_text().splitlines()[1:4] == [
        "#version 450 core",
        "#define CROSSGL_SPECIALIZE_has_map false",
        "#line 3",
    ]
    plain = "#version 450 core\nvoid main() {}\n"
    assert checks.glsl_specialized_source(artifact, plain, scratch) == artifact


def test_glsl_host_workgroup_size_macros_get_the_encoded_default(tmp_path):
    artifact = tmp_path / "unit.glsl"
    text = (
        "#version 450 core\n"
        "#elif defined(CROSSGL_WORKGROUP_SIZE_X) && \\\n"
        "    defined(CROSSGL_WORKGROUP_SIZE_Y) && defined(CROSSGL_WORKGROUP_SIZE_Z)\n"
        "void main() {}\n"
    )
    artifact.write_text(text)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    source = Path(checks.glsl_specialized_source(artifact, text, scratch))
    assert source.read_text().splitlines()[1:5] == [
        "#define CROSSGL_WORKGROUP_SIZE_X 1",
        "#define CROSSGL_WORKGROUP_SIZE_Y 1",
        "#define CROSSGL_WORKGROUP_SIZE_Z 1",
        "#line 2",
    ]


def test_essl_artifacts_must_declare_glsl_es_300(tmp_path):
    desktop = tmp_path / "desktop.essl.glsl"
    desktop.write_text("#version 450\nvoid main() {}\n")
    result = checks.check_essl(desktop, ["vertex"])
    assert result["verdict"] == "rejected"
    assert "#version 300 es" in result["log"]

    es = tmp_path / "es.essl.glsl"
    es.write_text("#version 300 es\nvoid main() { gl_Position = vec4(0.0); }\n")
    if checks.tool("glslangValidator").available:
        verdict = checks.check_essl(es, ["vertex"])
        assert verdict["verdict"] == "accepted"
        assert len(verdict["commands"]) == 1 and "-S vert" in verdict["commands"][0]


def test_spirv_environment_follows_module_version():
    assert checks.spirv_environment("; SPIR-V\n; Version: 1.0\n") == "vulkan1.1"
    assert checks.spirv_environment("; Version: 1.5\n") == "vulkan1.2"
    assert checks.spirv_environment("; Version: 1.6\n") == "vulkan1.3"
    assert checks.spirv_environment("OpCapability Shader\n") == "vulkan1.1"


def test_spirv_features_enable_what_the_module_declares(tmp_path):
    def features(text):
        module = tmp_path / "unit.spvasm"
        module.write_text(text)
        return checks.spirv_features(module, text)

    declared = "OpExecutionModeId %2 LocalSizeId %7 %8 %9\n"
    assert features(declared) == ["--allow-localsizeid"]
    assert features("OpExecutionMode %2 LocalSize 1 1 1\n") == []
    scalar = 'OpSourceExtension "GL_EXT_scalar_block_layout"\n'
    assert features(scalar) == ["--scalar-block-layout"]


def _records(outcomes):
    data = load()
    units = data["slices"]["candle-metal"]["units"][: len(outcomes)]
    return [
        {
            "cell": f"candle-metal:{unit['path']}|spirv",
            "language": "metal",
            "target": "spirv",
            "feasibility": "feasible",
            "outcome": outcome,
            "seconds": 0.5,
            "message": "",
        }
        for unit, outcome in zip(units, outcomes)
    ]


def test_scoreboard_round_trip_and_regression_rules():
    data = load()
    baseline = run.scoreboard(
        _records(["usable", "refused", "invalid", "degraded"]), data
    )
    row = baseline["cells"]["candle-metal"]["spirv"]
    assert row.startswith("URID") and set(row[4:]) == {"-"}
    assert len(row) == len(data["slices"]["candle-metal"]["units"])
    assert baseline["pairs"]["metal->spirv"]["usableShare"] == 0.25
    failures, better = run.compare(
        baseline, _records(["usable", "refused", "refused", "refused"]), data
    )
    assert failures == [] and len(better) == 2
    failures, _ = run.compare(
        baseline, _records(["refused", "usable", "invalid", "timeout"]), data
    )
    assert [f.split(":")[0] for f in failures] == [
        "Regression candle-metal",
        "Regression candle-metal",
    ]
    failures, _ = run.compare(baseline, _records(["unvalidated"]), data)
    assert failures[0].startswith("Unchecked")
    failures, _ = run.compare(
        {**baseline, "manifestSHA256": "x"}, _records(["usable"]), data
    )
    assert failures == ["The scoreboard was recorded for a different corpus manifest"]
    merged = run.scoreboard(_records(["refused"]), data, baseline)
    assert merged["cells"]["candle-metal"]["spirv"].startswith("RRID")
    with pytest.raises(ValueError, match="does not match the manifest"):
        run.decode({"candle-metal": {"spirv": "U"}}, data)


def test_a_sample_ranks_between_a_usable_file_and_a_refusal():
    data = load()
    baseline = run.scoreboard(
        _records(["usable", "sampled", "refused", "timeout"]), data
    )
    failures, better = run.compare(
        baseline, _records(["sampled", "refused", "sampled", "sampled"]), data
    )
    assert [f.rsplit(": ", 1)[1] for f in failures] == [
        "usable -> sampled",
        "sampled -> refused",
    ]
    assert [b.rsplit(": ", 1)[1] for b in better] == [
        "refused -> sampled",
        "timeout -> sampled",
    ]
    assert baseline["pairs"]["metal->spirv"]["usableShare"] == 0.25


def test_a_regression_names_the_first_errors_of_the_compiler():
    log = "a.metal:3:4: error: no member named 'x'\na.metal:9:4: error: no member named 'x'\nb: error: expected ';'"
    errors = run.first_errors(log)
    assert errors == ["no member named 'x'", "expected ';'"]
    assert run.first_errors(None) == []
    data = load()
    baseline = run.scoreboard(_records(["usable"]), data)
    records = _records(["invalid"])
    records[0]["errors"] = errors
    failures, _ = run.compare(baseline, records, data)
    assert failures[0].endswith(
        "usable -> invalid\n    no member named 'x'\n    expected ';'"
    )


def test_latency_counts_timeouts_at_the_limit_and_checks_budgets():
    assert run.percentile([], 0.95) is None
    assert run.percentile(list(range(1, 101)), 0.95) == 95
    assert run.percentile([1, 2, 3], 0.5) == 2
    records = [
        {
            "language": "metal",
            "target": "spirv",
            "feasibility": "feasible",
            "outcome": "usable",
            "seconds": 0.5,
        }
        for _ in range(19)
    ]
    records.append({**records[0], "outcome": "timeout", "seconds": None})
    summary = run.summarize(records, timeout=300)
    assert summary["latency"]["metal"]["maxSeconds"] == 300
    assert summary["latency"]["metal"]["p95Seconds"] == 0.5
    assert summary["pairs"]["metal->spirv"]["usableShare"] == 0.95
    assert run.check_budgets(summary, {"p95Seconds": {"metal": 1}}) == []
    summary["latency"]["metal"]["p95Seconds"] = 2
    assert run.check_budgets(summary, {"p95Seconds": {"metal": 1}})[0].startswith(
        "Latency budget exceeded"
    )
    assert run.check_budgets(summary, {"p95Seconds": {}})[0].startswith(
        "No wall p95 latency budget"
    )
    # The median and the maximum have budgets of their own; the timed-out cell is the maximum.
    assert summary["latency"]["metal"]["p50Seconds"] == 0.5
    assert run.check_budgets(summary, {"p50Seconds": {"metal": 0.5}}) == []
    assert run.check_budgets(summary, {"p50Seconds": {"metal": 0.4}}) == [
        "Latency budget exceeded for metal: wall p50 0.5 s > 0.4 s"
    ]
    assert run.check_budgets(summary, {"maxSeconds": {"metal": 10}}) == [
        "Latency budget exceeded for metal: wall max 300 s > 10 s"
    ]
    assert run.check_budgets(summary, {"maxSeconds": {}}) == [
        "No wall max latency budget for source language metal"
    ]
    # CPU time is charged the limit for the timed-out cell as well, and has its own budget.
    assert summary["latency"]["metal"]["p95CpuSeconds"] == 300
    assert run.check_budgets(summary, {"p95CpuSeconds": {"metal": 1}})[0].startswith(
        "Latency budget exceeded for metal: CPU p95"
    )


def test_a_translation_over_its_budget_is_timed_again_alone(tmp_path):
    """Other work on the machine only adds time, so a cell counts with the lower of two times."""
    times = {"slow.cu": (2.0, 1.5), "noisy.cu": (0.4, 0.3)}
    started = []

    class Again:
        def __init__(self, timeout):
            assert timeout == 300

        def translate(self, job):
            started.append(Path(job["source"]).name)
            assert "again" in Path(job["artifact"]).parts
            seconds, cpu_seconds = times[started[-1]]
            return {
                "status": "translated",
                "seconds": seconds,
                "cpuSeconds": cpu_seconds,
            }

        def stop(self):
            started.append("stopped")

    units = [
        Unit("slice", "cuda", "tuning", name, "", ("compute",), tmp_path / name)
        for name in ("quick.cu", "slow.cu", "noisy.cu")
    ]
    records = [
        {
            "cell": run.cell_id(unit, "metal"),
            "language": "cuda",
            "target": "metal",
            "feasibility": "feasible",
            "outcome": "usable",
            "seconds": seconds,
            "cpuSeconds": seconds,
        }
        for unit, seconds in zip(units, (0.1, 1.8, 3.0))
    ]
    within = {"p95CpuSeconds": {"cuda": 4}, "maxSeconds": {"cuda": 4}}
    assert run.time_again(records, units, tmp_path, within, 300, Again) == 0
    assert started == []

    budgets = {"p95CpuSeconds": {"cuda": 1}, "maxSeconds": {"cuda": 1}}
    assert run.time_again(records, units, tmp_path, budgets, 300, Again) == 2
    # The first translation of a new process also imports the package, so it is not timed.
    assert started == ["noisy.cu", "noisy.cu", "slow.cu", "stopped"]
    assert [record["seconds"] for record in records] == [0.1, 1.8, 0.4]
    assert [record["cpuSeconds"] for record in records] == [0.1, 1.5, 0.3]
    failures = run.check_budgets(run.summarize(records, 300), budgets)
    assert failures == [
        "Latency budget exceeded for cuda: wall max 1.8 s > 1 s",
        "Latency budget exceeded for cuda: CPU p95 1.5 s > 1 s",
    ]


def test_committed_budgets_and_scoreboards_match_the_manifest():
    budgets = json.loads(run.BUDGETS.read_text())
    assert budgets["timeoutSeconds"] > 0
    for key, _kind, _statistic in run.LATENCY_BUDGETS:
        assert set(budgets[key]) == set(manifest.LANGUAGES), key
    # A source language that every target translates within the translation-time goal keeps that goal as its
    # budget: a median of 0.5 s and no translation over 10 s.
    for language in ("glsl", "hlsl", "spirv"):
        assert budgets["p50Seconds"][language] <= 0.5
        assert budgets["maxSeconds"][language] <= 10
    data = load()
    for path in sorted(run.SCOREBOARDS.glob("*.json")):
        board = json.loads(path.read_text())
        assert board["manifestSHA256"] == manifest.manifest_digest(), path.name
        cells = run.decode(board["cells"], data)
        assert board["pairs"] == run.pair_shares(cells, data), path.name


def test_every_corpus_workflow_leg_has_a_committed_scoreboard():
    # corpus.yml names each leg's scoreboard ci-<system>-<machine>: its Linux leg runs on an x86_64 Ubuntu runner and
    # its Metal leg on an arm64 macOS runner. A leg without a committed scoreboard fails before it compares any cell.
    workflow = (
        Path(__file__).parents[2] / ".github" / "workflows" / "corpus.yml"
    ).read_text()
    assert "ci-{platform.system()}-{platform.machine()}" in workflow
    assert '"os": "ubuntu-24.04"' in workflow and '"os": "xcode-27"' in workflow
    for profile in ("ci-linux-x86_64", "ci-darwin-arm64"):
        assert (run.SCOREBOARDS / f"{profile}.json").is_file(), profile


def test_worker_translates_and_times_one_unit(tmp_path):
    source = tmp_path / "add.comp"
    source.write_text(COMPUTE_GLSL)
    worker = run.Worker(timeout=120)
    try:
        result = worker.translate(
            {
                "id": "x",
                "source": str(source),
                "sourceBackend": "opengl",
                "backend": "vulkan",
                "artifact": str(tmp_path / "out" / "add.spvasm"),
            }
        )
        assert result["status"] == "translated" and result["seconds"] > 0
        assert "OpEntryPoint" in (tmp_path / "out" / "add.spvasm").read_text()
        missing = worker.translate(
            {
                "id": "y",
                "source": str(tmp_path / "absent.comp"),
                "sourceBackend": "opengl",
                "backend": "vulkan",
                "artifact": str(tmp_path / "out" / "absent.spvasm"),
            }
        )
        assert (
            missing["status"] in ("refused", "translator-error")
            and missing["id"] == "y"
        )
    finally:
        worker.stop()


TWO_METAL_KERNELS = """#include <metal_stdlib>
using namespace metal;
kernel void add_one(device uint *data [[buffer(0)]], uint i [[thread_position_in_grid]]) { data[i] += 1u; }
kernel void double_it(device float *data [[buffer(0)]], uint i [[thread_position_in_grid]]) { data[i] *= 2.0f; }
"""


def test_worker_translates_each_entry_where_a_unit_holds_one_per_stage(tmp_path):
    """GLSL refuses a whole file with two kernels, so the corpus cell translates and checks each entry alone."""
    source = tmp_path / "two.metal"
    source.write_text(TWO_METAL_KERNELS)
    artifact = tmp_path / "out" / "two.metal.comp"
    worker = run.Worker(timeout=120)
    try:
        result = worker.translate(
            {
                "id": "two",
                "source": str(source),
                "sourceBackend": "metal",
                "backend": "opengl",
                "artifact": str(artifact),
            }
        )
    finally:
        worker.stop()
    assert result["status"] == "translated" and result["markers"] == 0
    entries = result["entryArtifacts"]
    assert [(e["stage"], e["entry"]) for e in entries] == [
        ("compute", "add_one"),
        ("compute", "double_it"),
    ]
    assert not artifact.exists()
    paths = run.translated_artifacts(result, artifact)
    assert [path.name for path in paths] == [
        "two.metal.0.add_one.comp",
        "two.metal.1.double_it.comp",
    ]
    texts = [path.read_text() for path in paths]
    assert all(text.count("void main()") == 1 for text in texts)
    assert "1u" in texts[0] and "2.0" in texts[1] and "2.0" not in texts[0]
    accepted = {"verdict": "accepted"}
    assert run.classify(result, accepted, artifact, "glsl") == "usable"
    paths[1].write_text("#version 450\n")
    # An entry artifact without an entry point degrades the whole cell.
    assert run.classify(result, accepted, artifact, "glsl") == "degraded"


def test_a_sample_is_spread_over_the_file_and_the_same_each_time():
    names = [f"k{index}" for index in range(100)]
    assert spread(names, 5) == ["k0", "k25", "k50", "k74", "k99"]
    assert spread(names, 1) == ["k0"]
    assert spread(names[:3], 8) == ["k0", "k1", "k2"]


@pytest.mark.parametrize("backend, target", (("directx", "hlsl"), ("opengl", "glsl")))
def test_worker_translates_a_sample_of_a_large_file(tmp_path, backend, target):
    """Each kernel of the sample is its own artifact, and the cell is ``sampled``, not ``usable``."""
    source = tmp_path / "many.metal"
    kernels = [
        f"kernel void k{n}(device float *data [[buffer(0)]], uint i [[thread_position_in_grid]])"
        f" {{ data[i] += {n}.0f; }}"
        for n in range(9)
    ]
    source.write_text(
        "\n".join(["#include <metal_stdlib>", "using namespace metal;", *kernels])
    )
    artifact = tmp_path / "out" / f"many.{target}"
    job = {
        "id": "many",
        "source": str(source),
        "sourceBackend": "metal",
        "backend": backend,
        "artifact": str(artifact),
        "kernelSample": 3,
        "entryWorkers": 2,
    }
    worker = run.Worker(timeout=120)
    try:
        result = worker.translate(job)
        source.write_text("float helper(float x) { return x; }\n")
        empty = worker.translate(job)
    finally:
        worker.stop()
    assert (result["status"], result["kernels"]) == ("translated", 9)
    assert [entry["entry"] for entry in result["entryArtifacts"]] == ["k0", "k4", "k8"]
    accepted = {"verdict": "accepted"}
    assert run.classify(result, accepted, artifact, target) == "sampled"
    rejected = {"verdict": "rejected"}
    assert run.classify(result, rejected, artifact, target) == "invalid"
    assert empty["status"] == "translator-error" and "No kernels" in empty["message"]


@pytest.mark.parametrize(
    "project,path,target,board",
    [
        ("mlx", "mlx/backend/metal/kernels/gemv.metal", "hlsl", "ci-linux-x86_64"),
        (
            "ggml-metal",
            "ggml/src/ggml-metal/kernels/mul_mv_mma.metal",
            "glsl",
            "ci-linux-x86_64",
        ),
        (
            "pytorch-mps",
            "aten/src/ATen/native/mps/kernels/Copy.metal",
            "hlsl",
            "ci-linux-x86_64",
        ),
        (
            "mlx",
            "mlx/backend/metal/kernels/steel/attn/kernels/steel_attention.metal",
            "metal",
            "ci-darwin-arm64",
        ),
    ],
)
def test_full_translation_on_one_host_does_not_replace_another_hosts_sample(
    project, path, target, board, monkeypatch, tmp_path
):
    data = load()
    group = data["slices"][project]
    (entry,) = (unit for unit in group["units"] if unit["path"] == path)
    # The other host's real scoreboard can later graduate to full checks, too.
    other = "hlsl" if target == "metal" else "metal"
    source = manifest._unit(
        project, group, {**entry, "kernelSamples": {target: 8, other: 3}}, tmp_path
    )
    cell = f"{source.id}|{target}"
    sampled = tmp_path / "sampled.json"
    sampled.write_text(
        json.dumps(run.scoreboard([{"cell": cell, "outcome": "sampled"}], data))
    )
    jobs = []

    def measure(units, *_, entry_workers):
        (chosen,) = units
        jobs.append(run.translation_job(chosen, target, tmp_path))
        assert chosen.kernel_samples[other] == 3
        return []

    monkeypatch.setattr(run, "rebuild", lambda *_: ([source], []))
    monkeypatch.setattr(run, "measure", measure)
    for path_to_board in (run.SCOREBOARDS / f"{board}.json", sampled):
        assert (
            run.main(
                [
                    "--output",
                    str(tmp_path / path_to_board.stem),
                    "--no-gate",
                    "--scoreboard",
                    str(path_to_board),
                    "--targets",
                    target,
                ]
            )
            == 0
        )
    assert [job["kernelSample"] for job in jobs] == [None, 8]
    assert source.kernel_samples[target] == 8
    baseline = json.loads((run.SCOREBOARDS / f"{board}.json").read_text())
    failures, _ = run.compare(baseline, [{"cell": cell, "outcome": "sampled"}], data)
    assert len(failures) == 1 and cell in failures[0]


def test_samples_are_only_for_kernels_of_known_targets():
    samples = [
        (unit, entry["language"])
        for entry in load()["slices"].values()
        for unit in entry["units"]
        if "kernelSamples" in unit
    ]
    assert samples
    for unit, language in samples:
        assert language == "metal" and unit["stages"] == ["compute"]
        assert set(unit["kernelSamples"]) <= set(run.TARGETS)


def test_entry_artifacts_are_checked_one_stage_at_a_time(tmp_path, monkeypatch):
    seen = []

    def check(path, target, stages):
        seen.append((Path(path).name, target, tuple(stages)))
        accepted = "bad" not in str(path)
        return {
            "verdict": "accepted" if accepted else "rejected",
            "commands": [str(path)],
            "log": "" if accepted else "syntax error",
        }

    monkeypatch.setattr(checks, "check", check)
    translation = {
        "status": "translated",
        "entryArtifacts": [
            {"entry": "a", "stage": "vertex", "artifact": str(tmp_path / "u.0.a.glsl")},
            {
                "entry": "b",
                "stage": "fragment",
                "artifact": str(tmp_path / "u.1.bad.glsl"),
            },
        ],
    }
    verdict = run.check_translation(
        translation, tmp_path / "u.glsl", "glsl", ("vertex", "fragment")
    )
    assert seen == [
        ("u.0.a.glsl", "glsl", ("vertex",)),
        ("u.1.bad.glsl", "glsl", ("fragment",)),
    ]
    assert (
        verdict["verdict"] == "rejected" and verdict["log"] == "entry b: syntax error"
    )
    assert verdict["commands"] == [
        str(tmp_path / "u.0.a.glsl"),
        str(tmp_path / "u.1.bad.glsl"),
    ]


@pytest.mark.parametrize(
    "recorded,request_count",
    [
        ({"kernelSample": 8, "kernels": 50}, None),
        ({"kernelSample": 8, "kernels": 50}, 16),
        ({"kernels": 50}, None),
        ({}, 8),
    ],
)
def test_resume_requires_the_requested_kernel_sample(
    tmp_path, monkeypatch, recorded, request_count
):
    artifact = tmp_path / "last.metal"
    artifact.write_text("// earlier translation")
    journal = tmp_path / "translations.jsonl"
    journal.write_text(
        json.dumps({"id": "unit", "status": "translated", **recorded}) + "\n"
    )
    job = {
        "id": "unit",
        "sourceLanguage": "metal",
        "artifact": str(artifact),
        "kernelSample": request_count,
    }
    measured = []

    def translate(self, current):
        measured.append(current["kernelSample"])
        artifact.write_text("// fresh translation")
        return {"status": "translated", "seconds": 0.75}

    monkeypatch.setattr(run.Worker, "translate", translate)
    fresh = run.translate_all([job], 1, 60, journal=journal)
    assert fresh["unit"]["seconds"] == 0.75
    assert run.translate_all([job], 1, 60, journal=journal) == fresh
    assert measured == [request_count]


def test_resumed_samples_keep_the_request_and_only_reuse_intact_selections(
    tmp_path, monkeypatch
):
    from dataclasses import replace

    source = tmp_path / "many.metal"
    source.write_text("// fixture")
    unit = Unit(
        "mlx",
        "metal",
        "compute",
        source.name,
        "a" * 64,
        ("compute",),
        source,
        kernel_samples={"glsl": 2},
    )
    launches = []
    status = "translated"
    total = 8

    def translate(self, request):
        launches.append(request["kernelSample"])
        if status != "translated":
            return {"status": status}
        outputs = []
        for name in ("one", "last"):
            path = tmp_path / f"{name}.comp"
            path.write_text(COMPUTE_GLSL)
            outputs.append({"entry": name, "artifact": str(path), "stage": "compute"})
        return {
            "status": "translated",
            **({"kernels": total} if total > len(outputs) else {}),
            "entryArtifacts": outputs,
            "markers": 0,
        }

    monkeypatch.setattr(run.Worker, "translate", translate)
    monkeypatch.setattr(
        checks, "check", lambda *_: {"verdict": "accepted", "commands": [], "log": ""}
    )

    def measure(u):
        (row,) = run.measure([u], ["glsl"], tmp_path, 1, 120, resume=True)
        return row

    first = measure(unit)
    assert first["outcome"] == "sampled"
    assert first["sample"] == {
        "count": 2,
        "sha256": unit.sha256,
        "entries": ["one", "last"],
    }
    assert measure(unit) == first
    assert launches == [2]
    journal = tmp_path / "translations.jsonl"
    recorded = json.loads(journal.read_text())
    entries = recorded["entryArtifacts"]
    damaged = [
        {"entryArtifacts": entries[:1]},
        {"entryArtifacts": [entries[0], entries[0]]},
        {"entryArtifacts": [entries[0], dict(entries[1], entry="unselected")]},
        {
            "entryArtifacts": [
                entries[0],
                dict(entries[1], artifact=entries[0]["artifact"]),
            ]
        },
        {"kernels": None},
        {"kernels": 7},
    ]
    for n, change in enumerate(damaged, start=2):
        journal.write_text(json.dumps({**recorded, **change}) + "\n")
        assert measure(unit) == first
        assert launches == [2] * n
    (tmp_path / "last.comp").unlink()
    assert measure(unit) == first
    assert launches == [2] * (len(damaged) + 2)
    changed = replace(unit, sha256="b" * 64)
    status = "translator-error"
    failed = measure(changed)
    assert failed["outcome"] == status
    assert failed["sample"] == {"count": 2, "sha256": changed.sha256, "entries": []}
    assert measure(changed) == failed
    assert launches == [2] * (len(damaged) + 3)
    whole = replace(changed, kernel_samples={})
    assert measure(whole)["sample"] is None
    assert launches == [2] * (len(damaged) + 3) + [None]

    # A request covering every kernel still measures a full file.
    status = "translated"
    total = 2
    complete = measure(changed)
    assert complete["sample"] is None and complete["outcome"] == "usable"
    assert measure(changed) == complete
    assert launches[-2:] == [None, 2]


def test_interrupted_translation_resumes_from_its_journal(tmp_path):
    source = tmp_path / "add.comp"
    source.write_text(COMPUTE_GLSL)

    def job(name):
        return {
            "id": name,
            "source": str(source),
            "sourceLanguage": "glsl",
            "sourceBackend": "opengl",
            "backend": "vulkan",
            "artifact": str(tmp_path / "out" / f"{name}.spvasm"),
        }

    kept = tmp_path / "out" / "kept.spvasm"
    kept.parent.mkdir()
    kept.write_text("; recorded earlier\n")
    journal = tmp_path / "translations.jsonl"
    # 'kept' has its artifact and is reused; 'lost' lost its artifact and the cut-short line is ignored.
    journal.write_text(
        json.dumps({"id": "kept", "status": "translated", "seconds": 0.5})
        + "\n"
        + json.dumps({"id": "lost", "status": "translated", "seconds": 0.5})
        + "\n"
        + '{"id": "cut'
    )
    results = run.translate_all([job("kept"), job("lost")], 1, 120, journal=journal)
    assert results["kept"] == {"status": "translated", "seconds": 0.5}
    assert (
        results["lost"]["status"] == "translated" and results["lost"]["seconds"] != 0.5
    )
    assert kept.read_text() == "; recorded earlier\n"
    assert set(run.load_translations(journal)) == {"kept", "lost"}


def test_units_option_measures_only_the_named_programs(tmp_path, monkeypatch):
    slice_ = manifest.load(manifest.MANIFEST)["slices"]["candle-metal"]
    units = [
        Unit(
            "candle-metal",
            slice_["language"],
            slice_["tag"],
            entry["path"],
            entry["sha256"],
            tuple(entry["stages"]),
            tmp_path / entry["path"],
        )
        for entry in slice_["units"][:3]
    ]
    measured = []

    def measure(chosen, *_, entry_workers):
        assert entry_workers == 1
        measured.extend(unit.path for unit in chosen)
        return []

    monkeypatch.setattr(run, "rebuild", lambda *_: (units, []))
    monkeypatch.setattr(run, "measure", measure)
    command = ["--output", str(tmp_path / "out"), "--no-gate", "--units"]
    assert run.main([*command, units[1].path]) == 0
    assert measured == [units[1].path]
    with pytest.raises(SystemExit, match="No such units: .'missing.metal'."):
        run.main([*command, "missing.metal"])


def test_unit_identity():
    unit = Unit("s", "glsl", "held-out", "a/b.comp", "0" * 64, ("compute",), Path("/x"))
    assert unit.id == "s:a/b.comp" and run.cell_id(unit, "spirv") == "s:a/b.comp|spirv"


def test_mlx_nax_units_declare_the_layout_they_assume(tmp_path):
    # The MLX neural accelerator kernels index cooperative tensors by the
    # 16x16 fragment lane layout instead of reading each element coordinate,
    # so the corpus must pass the source option that names that layout.
    data = load()
    units = data["slices"]["mlx"]["units"]
    declared = {
        unit["path"]: unit["sourceOptions"] for unit in units if "sourceOptions" in unit
    }
    assert declared
    assert all("nax" in Path(path).name for path in declared)
    assert all(
        options == {"cooperative_tensor_layout": "fragments_16x16"}
        for options in declared.values()
    )
    assert len(declared) == 9

    seen = {}

    class Artifact:
        entry_point = None
        code = "kernel void k() {}"

    def translate(source, backend, **options):
        seen.update(options)
        return (Artifact(),)

    result = translate_job(
        {
            "source": "kernel.metal",
            "sourceBackend": "metal",
            "backend": "opengl",
            "artifact": str(tmp_path / "out.glsl"),
            "sourceOptions": {"cooperative_tensor_layout": "fragments_16x16"},
        },
        translate,
    )
    assert result["status"] == "translated"
    assert seen["source_options"] == {"cooperative_tensor_layout": "fragments_16x16"}


@pytest.mark.parametrize("returned", [(), ("k0",), ("k0", "k1"), ("k0", "k2", "k1")])
def test_a_sample_requires_the_exact_selected_entries(monkeypatch, returned):
    import crosstl
    from crosstl import translation_artifacts

    from .corpus.kernel_samples import translate_sample

    def discover(*args, **kwargs):
        return [("compute", name) for name in ("k0", "k1", "k2")]

    def translate(source, backend, names, **kwargs):
        assert names == ["k0", "k2"]
        return dict.fromkeys(returned, "void main() {}")

    monkeypatch.setattr(
        translation_artifacts, "discovered_repeated_stage_entries", discover
    )
    monkeypatch.setattr(crosstl, "translate_entries", translate)
    with pytest.raises(ValueError, match="selected kernels"):
        translate_sample("many.metal", "opengl", 2)


def test_msaa_callers_link_the_pinned_tonemap_source(tmp_path):
    data = load()
    entry = data["slices"]["apple-metal"]
    names = {"AAPLIMResolve.metal", "AAPLShaders.metal", "AAPLTileBasedResolve.metal"}
    library = next(
        row["path"]
        for row in entry["units"]
        if row["path"].endswith("/AAPLShaderCommon.metal")
        and "ImprovingEdgeRenderingQualityWithMultisampleAntialiasingMSAA" in row[
            "path"
        ]
    )
    assert project_files(data, entry["project"])[library]
    found = set()
    for row in entry["units"]:
        path = Path(row["path"])
        if path.parent != Path(library).parent:
            continue
        unit = manifest._unit("apple-metal", entry, row, tmp_path)
        if row["path"] == library:
            assert "linked_sources" not in unit.source_options
            continue
        found.add(path.name)
        assert row["sourceOptions"]["linked_sources"] == library
        job = run.translation_job(unit, "hlsl", tmp_path)
        assert job["sourceOptions"]["linked_sources"] == str(tmp_path / library)
    assert found == names


@pytest.mark.parametrize("link", ["missing.metal", "self"])
def test_linked_sources_must_name_another_pinned_unit(tmp_path, link):
    data = load()
    row = data["slices"]["apple-metal"]["units"][0]
    row["sourceOptions"] = {"linked_sources": row["path"] if link == "self" else link}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="linked_sources"):
        load(path)


def test_resume_distinguishes_linked_and_unlinked_translations(tmp_path):
    source = tmp_path / "resolve.metal"
    library = tmp_path / "common.metal"
    source.write_text("""
        float adjust(float x);
        kernel void resolve(device float* output [[buffer(0)]]) {
            output[0] = adjust(0.5f);
        }
    """)
    library.write_text("float adjust(float x) { return x * 0.75f; }")
    unit = Unit(
        "s",
        "metal",
        "held-out",
        source.name,
        manifest.sha256(source),
        ("compute",),
        source,
    )
    job = run.translation_job(unit, "hlsl", tmp_path)
    journal = tmp_path / "translations.jsonl"

    def translate(options):
        request = dict(job, sourceOptions=options)
        return run.translate_all([request], 1, 120, journal=journal)[job["id"]]

    linked = {"linked_sources": str(library)}
    assert (
        translate({})["diagnosticCode"]
        == "project.translate.external-function-unsupported"
    )
    result = translate(linked)
    assert result["status"] == "translated"
    assert "0.75" in Path(job["artifact"]).read_text()
    # On resume the journal uses the worker's id as its dictionary key.
    assert result.pop("id") == job["id"]
    assert translate(linked) == result
    assert translate({})["status"] == "refused"
    assert len(journal.read_text().splitlines()) == 3
