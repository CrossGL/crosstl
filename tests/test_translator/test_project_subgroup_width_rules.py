import copy
import json
import textwrap
from dataclasses import replace

import pytest

import crosstl.project as project_api
import crosstl.project.pipeline as project_pipeline


def _write_fixture(repo):
    shader_dir = repo / "shaders"
    shader_dir.mkdir(parents=True)
    (shader_dir / "wave.metal").write_text(
        textwrap.dedent("""
            #include <metal_stdlib>
            using namespace metal;

            template <int WIDTH, int Y>
            [[kernel]] void wave(
                device uint* output [[buffer(0)]],
                uint index [[thread_position_in_grid]],
                uint lane [[thread_index_in_simdgroup]]) {
                output[index] = lane + uint(WIDTH + Y);
            }

            #define instantiate_kernel(name, func, ...) template [[host_name(name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>;
            instantiate_kernel("wave32", wave, 32, 1)
            instantiate_kernel("wave64", wave, 64, 2)
            """).strip() + "\n",
        encoding="utf-8",
    )


def _config(repo, *, targets=("directx",), with_workgroup=False):
    kwargs = {}
    if with_workgroup:
        kwargs["workgroup_size_rules"] = {"shaders/wave.metal": ["WIDTH", "Y", "1"]}
    return project_api.ProjectConfig(
        root=repo,
        targets=targets,
        output_dir="out",
        subgroup_width_rules={"shaders/wave.metal": "WIDTH"},
        **kwargs,
    )


def _diagnostic(payload, code):
    return next(item for item in payload["diagnostics"] if item["code"] == code)


def _wrap_materialization(monkeypatch, mutate):
    original = project_pipeline._project_template_materialization_for_artifact

    def wrapped(**kwargs):
        result = original(**kwargs)
        if result is None:
            return None
        metadata = copy.deepcopy(result.metadata)
        mutate(metadata)
        return replace(result, metadata=metadata)

    monkeypatch.setattr(
        project_pipeline,
        "_project_template_materialization_for_artifact",
        wrapped,
    )


def test_subgroup_width_rules_without_a_workgroup_size_leave_it_to_the_host(tmp_path):
    # The lane index depends on how the host's threadgroup splits into SIMD-groups, so one-invocation
    # workgroups would change every lane but the first. HLSL reads the size from macros the host defines
    # when it compiles the shader; GLSL lets the host set it when it creates the pipeline.
    repo = tmp_path / "repo"
    repo.mkdir()
    _write_fixture(repo)

    payload = project_api.translate_project(
        _config(repo, targets=("directx", "opengl"), with_workgroup=False),
        format_output=False,
    ).to_json()

    by_target = payload["summary"]["artifactsByTarget"]
    assert by_target["directx"]["failedCount"] == 0
    assert (
        by_target["directx"]["translatedCount"] == by_target["directx"]["artifactCount"]
    )
    assert by_target["opengl"] == {
        "artifactCount": 2,
        "translatedCount": 2,
        "failedCount": 0,
    }
    codes = {item["code"] for item in payload["diagnostics"]}
    assert "project.translate.workgroup-size-host-defined" not in codes
    (hlsl,) = (repo / "out" / "directx").rglob("*.hlsl")
    text = hlsl.read_text(encoding="utf-8")
    numthreads = (
        "[numthreads(CROSSGL_WORKGROUP_SIZE_X, CROSSGL_WORKGROUP_SIZE_Y, "
        "CROSSGL_WORKGROUP_SIZE_Z)]"
    )
    assert text.count(numthreads) == 2
    assert "[WaveSize(32)]" in text and "[WaveSize(64)]" in text


def test_subgroup_width_rules_emit_exact_directx_contract(
    tmp_path, with_workgroup=True
):
    repo = tmp_path / "repo"
    repo.mkdir()
    _write_fixture(repo)

    report = project_api.translate_project(
        _config(repo, with_workgroup=with_workgroup),
        format_output=False,
        validate=True,
    )
    payload = report.to_json()

    assert payload["project"]["subgroupWidthRules"] == {"shaders/wave.metal": "WIDTH"}
    assert payload["project"]["subgroupWidthRuleCount"] == 1
    assert payload["summary"]["translatedCount"] == 1
    assert payload["summary"]["failedCount"] == 0
    artifact = payload["artifacts"][0]
    entries = artifact["execution"]["entryPoints"]
    assert [entry["sourceEntryPoint"] for entry in entries] == ["wave32", "wave64"]
    assert {entry["sourceEntryPoint"]: entry["subgroupWidth"] for entry in entries} == {
        "wave32": 32,
        "wave64": 64,
    }
    assert all(
        entry["subgroupWidthRule"] == {
            "expression": "WIDTH",
            "path": 'project.subgroup_width_rules["shaders/wave.metal"]',
            "sourcePattern": "shaders/wave.metal",
        }
        for entry in entries
    )
    if with_workgroup:
        assert {
            entry["sourceEntryPoint"]: entry["workgroupSize"] for entry in entries
        } == {"wave32": [32, 1, 1], "wave64": [64, 2, 1]}

    enforcement = artifact["execution"]["subgroupWidthEnforcement"]
    assert enforcement["mechanism"] == "hlsl-wave-size-attribute"
    assert enforcement["minimumShaderModel"] == "6.6"
    assert {item["profile"] for item in enforcement["entryProfiles"]} == {"cs_6_6"}
    generated_path = repo / artifact["path"]
    generated = generated_path.read_text(encoding="utf-8")
    assert generated.count("[WaveSize(32)]") == 1
    assert generated.count("[WaveSize(64)]") == 1
    assert {
        profile
        for _entry, profile in project_pipeline._directx_dxc_entry_profiles(
            generated_path, artifact=artifact
        )
    } == {"cs_6_6"}

    report_path = repo / "report.json"
    report.write_json(report_path)
    assert project_api.validate_project_report(report_path)["success"] is True


def test_subgroup_width_rule_join_is_independent_of_record_order(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    _write_fixture(repo)
    baseline = project_api.translate_project(
        _config(repo), format_output=False
    ).to_json()

    def reverse_records(metadata):
        metadata["specializations"] = list(reversed(metadata["specializations"]))

    _wrap_materialization(monkeypatch, reverse_records)
    reordered = project_api.translate_project(
        _config(repo), format_output=False
    ).to_json()

    assert (
        reordered["artifacts"][0]["execution"] == baseline["artifacts"][0]["execution"]
    )


def test_subgroup_width_validation_isolated_from_entry_workgroup_rules(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _write_fixture(repo)
    config = project_api.ProjectConfig(
        root=repo,
        targets=("directx",),
        output_dir="out",
        entry_workgroup_size_rules={
            "shaders/wave.metal": {
                "wave3*": ("WIDTH", "Y", "1"),
                "wave64": ("WIDTH", "Y", "1"),
            }
        },
        subgroup_width_rules={"shaders/wave.metal": "WIDTH"},
    )

    report = project_api.translate_project(
        config,
        format_output=False,
        validate=True,
    )
    payload = report.to_json()

    assert payload["summary"]["translatedCount"] == 1
    assert payload["summary"]["failedCount"] == 0
    entries = payload["artifacts"][0]["execution"]["entryPoints"]
    assert {
        entry["sourceEntryPoint"]: entry["rule"]["entryPattern"] for entry in entries
    } == {"wave32": "wave3*", "wave64": "wave64"}
    assert {entry["subgroupWidth"] for entry in entries} == {32, 64}

    report_path = repo / "entry-and-subgroup-report.json"
    report.write_json(report_path)
    assert project_api.validate_project_report(report_path)["success"] is True
    manifest = project_api.build_runtime_artifact_manifest(report_path)
    assert manifest["success"] is True
    assert manifest["summary"]["artifactCount"] == 1
    assert manifest["summary"]["entryPointCount"] == 2


def test_subgroup_width_rules_emit_guarded_opengl_contracts(
    tmp_path, with_workgroup=True
):
    repo = tmp_path / "repo"
    repo.mkdir()
    _write_fixture(repo)

    report = project_api.translate_project(
        _config(repo, targets=("opengl",), with_workgroup=with_workgroup),
        format_output=False,
        validate=True,
    )
    payload = report.to_json()

    assert payload["summary"]["translatedCount"] == 2
    assert payload["summary"]["failedCount"] == 0
    assert len(payload["artifacts"]) == 2
    assert {artifact["entryPoint"]["source"] for artifact in payload["artifacts"]} == {
        "wave32",
        "wave64",
    }
    for artifact in payload["artifacts"]:
        execution = artifact["execution"]
        assert execution["sourceEntryPoints"] == [artifact["entryPoint"]["source"]]
        assert len(execution["entryPoints"]) == 1
        entry = execution["entryPoints"][0]
        assert entry["targetEntryPoint"] == "main"
        expected_width = 32 if entry["sourceEntryPoint"] == "wave32" else 64
        assert entry["subgroupWidth"] == expected_width
        if with_workgroup:
            expected_y = 1 if expected_width == 32 else 2
            assert entry["workgroupSize"] == [expected_width, expected_y, 1]
        assert execution["subgroupWidthEnforcement"] == {
            "mechanism": "glsl-subgroup-size-guard",
            "shaderExtension": "GL_KHR_shader_subgroup_basic",
            "hostExtension": "GL_KHR_shader_subgroup",
            "hostQuery": "GL_SUBGROUP_SIZE_KHR",
            "artifactMarker": "CROSSTL_REQUIRED_SUBGROUP_WIDTH",
            "mismatchBehavior": "reject-before-dispatch",
        }
        generated = (repo / artifact["path"]).read_text(encoding="utf-8")
        marker = f"#define CROSSTL_REQUIRED_SUBGROUP_WIDTH {expected_width}u"
        guard = "if (gl_SubgroupSize != CROSSTL_REQUIRED_SUBGROUP_WIDTH)"
        assert generated.count(marker) == 1
        assert generated.count(guard) == 1
        assert generated.index(guard) < generated.index("output_[index] =")

    report_path = repo / "opengl-report.json"
    report.write_json(report_path)
    assert project_api.validate_project_report(report_path)["success"] is True


@pytest.mark.parametrize(
    ("target", "reason"),
    [
        ("metal", "target-not-supported"),
        ("vulkan", "target-not-supported"),
        ("cuda", "target-not-supported"),
        ("hip", "target-not-supported"),
        ("mojo", "target-not-supported"),
        ("rust", "target-not-supported"),
        ("slang", "target-not-supported"),
        ("webgl", "target-not-supported"),
        ("wgsl", "target-not-supported"),
    ],
)
def test_subgroup_width_rules_fail_closed_without_target_enforcement(
    tmp_path, target, reason
):
    repo = tmp_path / "repo"
    repo.mkdir()
    _write_fixture(repo)

    payload = project_api.translate_project(
        _config(repo, targets=(target,)), format_output=False
    ).to_json()

    assert payload["summary"]["translatedCount"] == 0
    assert payload["summary"]["failedCount"] == 1
    artifact = payload["artifacts"][0]
    assert artifact["status"] == "failed"
    assert not (repo / artifact["path"]).exists()
    diagnostic = _diagnostic(
        payload, "project.translate.subgroup-width-enforcement-unsupported"
    )
    assert diagnostic["checkKind"] == "execution-specialization"
    assert diagnostic["details"]["executionSpecialization"]["reason"] == reason
    assert diagnostic["missingCapabilities"] == [
        "execution.subgroup-width-specialization"
    ]


@pytest.mark.parametrize(
    ("expression", "reason"),
    [
        ("UNKNOWN", "unknown-identifier"),
        ("WIDTH / 0", "division-by-zero"),
        ("0", "non-positive-result"),
        ("3", "target-width-unsupported"),
    ],
)
def test_subgroup_width_rules_reject_invalid_results(tmp_path, expression, reason):
    repo = tmp_path / "repo"
    repo.mkdir()
    _write_fixture(repo)
    config = project_api.ProjectConfig(
        root=repo,
        targets=["directx"],
        output_dir="out",
        subgroup_width_rules={"shaders/wave.metal": expression},
    )

    payload = project_api.translate_project(config, format_output=False).to_json()

    assert payload["summary"]["failedCount"] == 1
    diagnostic = next(
        item
        for item in payload["diagnostics"]
        if item["code"]
        in {
            "project.translate.subgroup-width-invalid",
            "project.translate.subgroup-width-rule-invalid",
        }
    )
    assert diagnostic["details"]["executionSpecialization"]["reason"] == reason
    assert not (repo / payload["artifacts"][0]["path"]).exists()


def test_subgroup_width_report_rejects_rehashed_materialization_tampering(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _write_fixture(repo)
    payload = project_api.translate_project(
        _config(repo), format_output=False
    ).to_json()
    artifact = payload["artifacts"][0]
    execution = artifact["execution"]
    entry = execution["entryPoints"][0]
    entry["parameters"]["WIDTH"] = "64"
    entry["subgroupWidth"] = 64
    entry["identity"] = project_pipeline._workgroup_rule_entry_identity(
        source=artifact["source"],
        source_hash=artifact["sourceHash"],
        target=artifact["target"],
        variant=None,
        entry=entry,
    )
    execution["identity"] = project_pipeline._subgroup_rule_execution_identity(
        source=artifact["source"],
        source_hash=artifact["sourceHash"],
        target=artifact["target"],
        variant=None,
        execution=execution,
    )
    report_path = repo / "tampered.json"
    report_path.write_text(json.dumps(payload), encoding="utf-8")

    validation = project_api.validate_project_report(report_path)

    assert validation["success"] is False
    invalid = _diagnostic(validation, "project.validate.invalid-report")
    assert "must match its template materialization" in invalid["message"]


@pytest.mark.parametrize("container", ("entry", "enforcement", "profile"))
def test_subgroup_width_report_rejects_rehashed_unknown_contract_fields(
    tmp_path, container
):
    repo = tmp_path / "repo"
    repo.mkdir()
    _write_fixture(repo)
    payload = project_api.translate_project(
        _config(repo), format_output=False
    ).to_json()
    artifact = payload["artifacts"][0]
    execution = artifact["execution"]
    entry = execution["entryPoints"][0]
    if container == "entry":
        entry["unexpected"] = "value"
        entry["identity"] = project_pipeline._workgroup_rule_entry_identity(
            source=artifact["source"],
            source_hash=artifact["sourceHash"],
            target=artifact["target"],
            variant=None,
            entry=entry,
        )
    elif container == "enforcement":
        execution["subgroupWidthEnforcement"]["unexpected"] = "value"
    else:
        execution["subgroupWidthEnforcement"]["entryProfiles"][0][
            "unexpected"
        ] = "value"
    execution["identity"] = project_pipeline._subgroup_rule_execution_identity(
        source=artifact["source"],
        source_hash=artifact["sourceHash"],
        target=artifact["target"],
        variant=None,
        execution=execution,
    )
    report_path = repo / f"unknown-{container}.json"
    report_path.write_text(json.dumps(payload), encoding="utf-8")

    validation = project_api.validate_project_report(report_path)

    assert validation["success"] is False
    invalid = _diagnostic(validation, "project.validate.invalid-report")
    assert ".unexpected is not allowed" in invalid["message"]


def test_subgroup_width_report_replays_generated_wave_size_contract(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _write_fixture(repo)
    payload = project_api.translate_project(
        _config(repo, with_workgroup=True), format_output=False
    ).to_json()
    artifact = payload["artifacts"][0]
    generated_path = repo / artifact["path"]
    generated = generated_path.read_text(encoding="utf-8")
    assert generated.count("[WaveSize(32)]") == 1
    generated_path.write_text(
        generated.replace("[WaveSize(32)]", "[WaveSize(16)]", 1),
        encoding="utf-8",
    )
    artifact["generatedHash"] = project_pipeline._source_hash(generated_path)
    artifact["generatedSizeBytes"] = generated_path.stat().st_size
    report_path = repo / "wave-size-tampered.json"
    report_path.write_text(json.dumps(payload), encoding="utf-8")

    validation = project_api.validate_project_report(report_path)

    assert validation["success"] is False
    diagnostic = _diagnostic(
        validation, "project.validate.subgroup-width-contract-mismatch"
    )
    assert diagnostic["details"]["executionSpecialization"]["reason"] == (
        "target-output-mismatch"
    )
    assert validation["validation"]["artifacts"][0]["status"] == "failed"


def test_subgroup_width_rules_report_unmatched_source_patterns(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _write_fixture(repo)
    config = project_api.ProjectConfig(
        root=repo,
        targets=["directx"],
        output_dir="out",
        subgroup_width_rules={"shaders/missing-*.metal": "32"},
        workgroup_size_rules={"shaders/wave.metal": ["WIDTH", "Y", "1"]},
    )

    report = project_api.translate_project(config, format_output=False)
    payload = report.to_json()

    diagnostic = _diagnostic(
        payload, "project.config.subgroup-width-rule-pattern-unmatched"
    )
    assert diagnostic["details"] == {
        "expression": "32",
        "pattern": "shaders/missing-*.metal",
    }
    assert diagnostic["missingCapabilities"] == [
        "execution.subgroup-width-specialization"
    ]
    assert payload["summary"]["translatedCount"] == 1
    # The workgroup rule gives the lane partition; no subgroup-width contract is attached.
    execution = payload["artifacts"][0]["execution"]
    assert "subgroupWidthEnforcement" not in execution
    assert all("subgroupWidth" not in entry for entry in execution["entryPoints"])
    report_path = repo / "unmatched-rule.json"
    report.write_json(report_path)
    validation = project_api.validate_project_report(report_path)
    assert "project.validate.invalid-report" not in validation["diagnosticsByCode"]
    assert validation["diagnosticsByCode"][diagnostic["code"]] == 1


@pytest.mark.parametrize(
    "rules",
    [
        {"": "32"},
        {"shaders/wave.metal": ""},
        {"shaders/wave.metal": True},
    ],
)
def test_project_config_rejects_malformed_subgroup_width_rules(tmp_path, rules):
    repo = tmp_path / "repo"
    repo.mkdir()

    with pytest.raises(ValueError, match="subgroup_width_rules"):
        project_api.ProjectConfig(root=repo, subgroup_width_rules=rules)


def test_directx_exact_wave_size_profile_boundary():
    source = textwrap.dedent("""
        [WaveSize(32)]
        [numthreads(32, 1, 1)]
        void CSMain(uint3 tid : SV_DispatchThreadID) {}
        """)

    assert project_pipeline._directx_dxc_profile_for_source("cs_6_0", source) == (
        "cs_6_6"
    )
    assert project_pipeline._directx_dxc_profile_for_source("cs_6_5", source) == (
        "cs_6_6"
    )
    assert project_pipeline._directx_dxc_profile_for_source("cs_6_6", source) == (
        "cs_6_6"
    )
