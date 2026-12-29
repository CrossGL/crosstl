import copy
import json
import os
import re
import sys
import textwrap
from dataclasses import replace
from pathlib import Path

import pytest

import crosstl.project as project_api
import crosstl.project.pipeline as project_pipeline


def _write_two_entry_fixture(repo):
    shader_dir = repo / "shaders"
    shader_dir.mkdir(parents=True)
    (shader_dir / "tiled.metal").write_text(
        textwrap.dedent("""
            #include <metal_stdlib>
            using namespace metal;

            template <int N>
            uint add_tile_width(uint value) {
                return value + uint(N);
            }

            template <typename T, int BM, int BN>
            [[kernel]] void tiled(
                device T* output [[buffer(0)]],
                uint index [[thread_position_in_grid]],
                uint3 group_size [[threads_per_threadgroup]]) {
                uint value = add_tile_width<BN>(
                    group_size.x + group_size.y + group_size.z);
                output[index] = T(value + uint(BM));
            }

            #define instantiate_kernel(name, func, ...) template [[host_name(name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>;
            instantiate_kernel("tile_small", tiled, float, 1, 2)
            instantiate_kernel("tile_large", tiled, float, 2, 4)
            """).strip() + "\n",
        encoding="utf-8",
    )


def _write_mixed_entry_fixture(repo):
    shader_dir = repo / "shaders"
    shader_dir.mkdir(parents=True)
    (shader_dir / "mixed.metal").write_text(
        textwrap.dedent("""
            #include <metal_stdlib>
            using namespace metal;

            template <typename T, int BM, int BN>
            [[kernel]] void tiled(
                device T* output [[buffer(0)]],
                uint3 group_size [[threads_per_threadgroup]]) {
                output[0] = T(group_size.x + group_size.y + group_size.z);
            }

            template <typename T, int k_lanes>
            [[kernel]] void wide(
                device T* output [[buffer(0)]],
                uint3 group_size [[threads_per_threadgroup]]) {
                output[0] = T(group_size.x + group_size.y + group_size.z);
            }

            #define instantiate_kernel(name, func, ...) template [[host_name(name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>;
            instantiate_kernel("tile_small", tiled, float, 1, 2)
            instantiate_kernel("wide_float_kl32", wide, float, 32)
            """).strip() + "\n",
        encoding="utf-8",
    )


def _write_ordinary_two_entry_fixture(repo):
    shader_dir = repo / "shaders"
    shader_dir.mkdir(parents=True)
    (shader_dir / "ordinary.metal").write_text(
        textwrap.dedent("""
            #include <metal_stdlib>
            using namespace metal;

            kernel void first(
                device uint* output [[buffer(0)]],
                uint3 group_size [[threads_per_threadgroup]]) {
                output[0] = group_size.x;
            }

            kernel void second(
                device uint* output [[buffer(0)]],
                uint3 group_size [[threads_per_threadgroup]]) {
                output[0] = group_size.y;
            }
            """).strip() + "\n",
        encoding="utf-8",
    )


def _rule_config(repo, *, targets=("directx", "opengl"), output_dir="out"):
    return project_api.ProjectConfig(
        root=repo,
        targets=targets,
        output_dir=output_dir,
        workgroup_size_rules={
            "shaders/tiled.metal": ["32", "BN", "BM"],
        },
    )


def _diagnostic(payload, code):
    return next(item for item in payload["diagnostics"] if item["code"] == code)


def _refresh_artifact_rollups(payload):
    artifacts = payload["artifacts"]
    summary = payload["summary"]
    summary["artifactCount"] = len(artifacts)
    summary["translatedCount"] = sum(
        artifact.get("status") == "translated" for artifact in artifacts
    )
    summary["failedCount"] = sum(
        artifact.get("status") == "failed" for artifact in artifacts
    )
    summary["artifactsBySourceBackend"] = (
        project_pipeline._artifact_counts_by_source_backend(artifacts)
    )
    summary["artifactsByVariant"] = project_pipeline._artifact_counts_by_variant(
        artifacts
    )
    summary["artifactsByTarget"] = project_pipeline._artifact_counts_by_target(
        artifacts
    )
    summary.update(project_pipeline._artifact_provenance_rollups(artifacts))
    summary.update(project_pipeline._source_map_rollups(artifacts))

    matrix = project_pipeline._expected_artifact_matrix_metadata(
        payload["project"], payload["units"], artifacts
    )
    inspected = project_pipeline._inspection_artifact_matrix_summary(
        matrix,
        artifacts,
        project=payload["project"],
        units=payload["units"],
    )
    payload["artifactMatrix"] = {
        field: inspected[field]
        for field in project_pipeline.REPORT_ARTIFACT_MATRIX_FIELDS
    }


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


def test_project_workgroup_rules_emit_directx_library_and_opengl_entries(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _write_two_entry_fixture(repo)
    (repo / "crosstl.toml").write_text(
        textwrap.dedent("""
            [project]
            source_roots = ["shaders"]
            targets = ["directx", "opengl"]
            output_dir = "out"

            [project.workgroup_size_rules]
            "shaders/tiled.metal" = ["32", "BN", "BM"]
            """).strip() + "\n",
        encoding="utf-8",
    )

    report = project_api.translate_project(
        project_api.load_project_config(repo),
        format_output=False,
        validate=True,
    )
    payload = report.to_json()

    assert payload["project"]["workgroupSizeRules"] == {
        "shaders/tiled.metal": ["32", "BN", "BM"]
    }
    assert payload["project"]["workgroupSizeRuleCount"] == 1
    assert payload["summary"]["translatedCount"] == 3
    assert payload["summary"]["failedCount"] == 0

    directx = next(
        artifact for artifact in payload["artifacts"] if artifact["target"] == "directx"
    )
    directx_entries = directx["execution"]["entryPoints"]
    assert [entry["sourceEntryPoint"] for entry in directx_entries] == [
        "tile_large",
        "tile_small",
    ]
    assert {
        entry["sourceEntryPoint"]: entry["workgroupSize"] for entry in directx_entries
    } == {
        "tile_large": [32, 4, 2],
        "tile_small": [32, 2, 1],
    }
    assert [entry["targetEntryPoint"] for entry in directx_entries] == [
        "CSMain_2",
        "CSMain",
    ]
    assert all(
        entry["parameters"] == {
            "BM": "2" if entry["sourceEntryPoint"] == "tile_large" else "1",
            "BN": "4" if entry["sourceEntryPoint"] == "tile_large" else "2",
            "T": "float",
        }
        for entry in directx_entries
    )
    assert all(
        set(entry["parameterSources"].values()) == {"source-instantiation"}
        for entry in directx_entries
    )
    assert any(
        "hostName" not in record
        for record in directx["templateMaterialization"]["specializations"]
    )
    directx_source = (repo / directx["path"]).read_text(encoding="utf-8")
    assert "[numthreads(32, 2, 1)]" in directx_source
    assert "[numthreads(32, 4, 2)]" in directx_source

    opengl = [
        artifact for artifact in payload["artifacts"] if artifact["target"] == "opengl"
    ]
    assert len(opengl) == 2
    assert {artifact["entryPoint"]["source"] for artifact in opengl} == {
        "tile_large",
        "tile_small",
    }
    assert all(
        artifact["entryPoint"] == {
            "source": artifact["execution"]["sourceEntryPoints"][0],
            "target": "main",
            "stage": "compute",
        }
        for artifact in opengl
    )
    assert all(len(artifact["execution"]["entryPoints"]) == 1 for artifact in opengl)
    assert all(
        artifact["execution"]["entryPoints"][0]["targetEntryPoint"] == "main"
        for artifact in opengl
    )
    assert all(
        {
            record["hostName"]
            for record in artifact["templateMaterialization"]["specializations"]
            if "hostName" in record
        }
        == {"tile_large", "tile_small"}
        for artifact in opengl
    )
    for artifact in opengl:
        generated = (repo / artifact["path"]).read_text(encoding="utf-8")
        assert "void main(" in generated
        size = artifact["execution"]["entryPoints"][0]["workgroupSize"]
        assert (
            "layout(local_size_x = "
            f"{size[0]}, local_size_y = {size[1]}, local_size_z = {size[2]}) in;"
        ) in generated

    report_path = repo / "report.json"
    report.write_json(report_path)
    assert project_api.validate_project_report(report_path)["success"] is True
    runtime = project_api.build_runtime_artifact_manifest(report_path)
    assert runtime["summary"]["artifactCount"] == 3
    assert (
        sum(artifact["dispatch"]["workgroupCount"] for artifact in runtime["artifacts"])
        == 4
    )
    assert all(artifact["execution"] is not None for artifact in runtime["artifacts"])


def test_project_workgroup_rules_record_metal_host_dispatch_contract(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _write_two_entry_fixture(repo)

    report = project_api.translate_project(
        _rule_config(repo, targets=("metal",)),
        format_output=False,
        validate=True,
    )
    payload = report.to_json()

    assert payload["summary"]["translatedCount"] == 1
    assert payload["summary"]["failedCount"] == 0
    artifact = payload["artifacts"][0]
    assert artifact["target"] == "metal"
    assert artifact["execution"]["sourceEntryPoints"] == [
        "tile_large",
        "tile_small",
    ]
    assert {
        entry["targetEntryPoint"]: entry["workgroupSize"]
        for entry in artifact["execution"]["entryPoints"]
    } == {
        "tile_large": [32, 4, 2],
        "tile_small": [32, 2, 1],
    }
    generated = (repo / artifact["path"]).read_text(encoding="utf-8")
    assert "kernel void tile_large" in generated
    assert "kernel void tile_small" in generated
    assert "[[threads_per_threadgroup]]" in generated
    assert "numthreads" not in generated
    assert "local_size_" not in generated

    report_path = repo / "metal-report.json"
    report.write_json(report_path)
    assert project_api.validate_project_report(report_path)["success"] is True


def test_project_entry_workgroup_rules_override_mixed_template_families(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _write_mixed_entry_fixture(repo)
    (repo / "crosstl.toml").write_text(
        textwrap.dedent("""
            [project]
            source_roots = ["shaders"]
            targets = ["directx", "opengl"]
            output_dir = "out"

            [project.workgroup_size_rules]
            "shaders/mixed.metal" = ["32", "BN", "BM"]

            [project.entry_workgroup_size_rules."shaders/mixed.metal"]
            "wide_*" = ["32", "k_lanes / 8", "1"]
            """).strip() + "\n",
        encoding="utf-8",
    )

    report = project_api.translate_project(
        project_api.load_project_config(repo),
        format_output=False,
        validate=True,
    )
    payload = report.to_json()

    assert payload["project"]["entryWorkgroupSizeRules"] == {
        "shaders/mixed.metal": {
            "wide_*": ["32", "k_lanes / 8", "1"],
        }
    }
    assert payload["project"]["entryWorkgroupSizeRuleCount"] == 1
    assert payload["summary"]["translatedCount"] == 3
    assert payload["summary"]["failedCount"] == 0

    directx = next(
        artifact for artifact in payload["artifacts"] if artifact["target"] == "directx"
    )
    entries = {
        entry["sourceEntryPoint"]: entry
        for entry in directx["execution"]["entryPoints"]
    }
    assert {name: entry["workgroupSize"] for name, entry in entries.items()} == {
        "tile_small": [32, 2, 1],
        "wide_float_kl32": [32, 4, 1],
    }
    assert "entryPattern" not in entries["tile_small"]["rule"]
    assert entries["wide_float_kl32"]["rule"] == {
        "components": ["32", "k_lanes / 8", "1"],
        "sourcePattern": "shaders/mixed.metal",
        "entryPattern": "wide_*",
        "path": (
            'project.entry_workgroup_size_rules["shaders/mixed.metal"]' '["wide_*"]'
        ),
    }
    assert directx["execution"]["provenance"] == {
        "kind": "materialized-template-entry-rules",
        "path": 'project.entry_workgroup_size_rules["shaders/mixed.metal"]',
    }
    generated = (repo / directx["path"]).read_text(encoding="utf-8")
    assert "[numthreads(32, 2, 1)]" in generated
    assert "[numthreads(32, 4, 1)]" in generated

    opengl = [
        artifact for artifact in payload["artifacts"] if artifact["target"] == "opengl"
    ]
    assert len(opengl) == 2
    assert {
        artifact["entryPoint"]["source"]: artifact["execution"]["entryPoints"][0][
            "workgroupSize"
        ]
        for artifact in opengl
    } == {
        "tile_small": [32, 2, 1],
        "wide_float_kl32": [32, 4, 1],
    }

    report_path = repo / "mixed-report.json"
    report.write_json(report_path)
    assert project_api.validate_project_report(report_path)["success"] is True


def test_project_entry_workgroup_rules_reject_unmatched_entry_pattern(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _write_mixed_entry_fixture(repo)
    report = project_api.translate_project(
        project_api.ProjectConfig(
            root=repo,
            targets=["directx"],
            workgroup_size_rules={"shaders/mixed.metal": [32, "BN", "BM"]},
            entry_workgroup_size_rules={
                "shaders/mixed.metal": {
                    "missing_*": [32, "k_lanes / 8", 1],
                }
            },
        ),
        format_output=False,
    ).to_json()

    diagnostic = _diagnostic(
        report,
        "project.translate.workgroup-size-entry-rule-unmatched",
    )
    assert diagnostic["details"]["executionSpecialization"]["reason"] == (
        "configured-entry-pattern-unmatched"
    )
    assert report["summary"]["failedCount"] == 1


def test_project_entry_workgroup_rule_report_rejects_rehashed_selector_tampering(
    tmp_path,
):
    repo = tmp_path / "repo"
    repo.mkdir()
    _write_mixed_entry_fixture(repo)
    report = project_api.translate_project(
        project_api.ProjectConfig(
            root=repo,
            targets=["directx"],
            workgroup_size_rules={"shaders/mixed.metal": [32, "BN", "BM"]},
            entry_workgroup_size_rules={
                "shaders/mixed.metal": {
                    "wide_*": [32, "k_lanes / 8", 1],
                }
            },
        ),
        format_output=False,
    )
    payload = report.to_json()
    artifact = payload["artifacts"][0]
    execution = artifact["execution"]
    entry = next(
        item
        for item in execution["entryPoints"]
        if item["sourceEntryPoint"] == "wide_float_kl32"
    )
    entry["rule"]["entryPattern"] = "tile_*"
    entry["identity"] = project_pipeline._workgroup_rule_entry_identity(
        source=artifact["source"],
        source_hash=artifact["sourceHash"],
        target=artifact["target"],
        variant=None,
        entry=entry,
    )
    execution["identity"] = project_pipeline._workgroup_rule_execution_identity(
        source=artifact["source"],
        source_hash=artifact["sourceHash"],
        target=artifact["target"],
        variant=None,
        source_entry_points=execution["sourceEntryPoints"],
        entry_points=execution["entryPoints"],
        provenance=execution["provenance"],
    )
    report_path = repo / "tampered-entry-rule.json"
    report_path.write_text(json.dumps(payload), encoding="utf-8")

    validation = project_api.validate_project_report(report_path)

    assert validation["success"] is False
    invalid = _diagnostic(validation, "project.validate.invalid-report")
    assert "entryPattern must match" in invalid["message"]


def test_project_workgroup_size_materializes_each_host_named_entry(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _write_two_entry_fixture(repo)
    size = [8, 4, 2]
    report = project_api.translate_project(
        project_api.ProjectConfig(
            root=repo,
            targets=["directx", "opengl"],
            output_dir="out",
            workgroup_size=size,
        ),
        format_output=False,
        validate=True,
    )
    payload = report.to_json()

    assert payload["summary"]["translatedCount"] == 3
    assert payload["summary"]["failedCount"] == 0
    directx = next(
        artifact for artifact in payload["artifacts"] if artifact["target"] == "directx"
    )
    opengl = [
        artifact for artifact in payload["artifacts"] if artifact["target"] == "opengl"
    ]
    assert directx["execution"]["sourceEntryPoints"] == [
        "tile_large",
        "tile_small",
    ]
    assert len(directx["execution"]["entryPoints"]) == 2
    assert len(opengl) == 2
    assert all(len(artifact["execution"]["entryPoints"]) == 1 for artifact in opengl)

    for artifact in payload["artifacts"]:
        execution = artifact["execution"]
        assert "workgroupSize" not in execution
        assert execution["provenance"] == {
            "kind": "project-config",
            "path": "project.workgroup_size",
        }
        assert all(entry["workgroupSize"] == size for entry in execution["entryPoints"])
        assert all("rule" not in entry for entry in execution["entryPoints"])
        generated = (repo / artifact["path"]).read_text(encoding="utf-8")
        if artifact["target"] == "directx":
            assert generated.count("[numthreads(8, 4, 2)]") == 2
        else:
            assert (
                "layout(local_size_x = 8, local_size_y = 4, local_size_z = 2) in;"
                in generated
            )

    report_path = repo / "project-report.json"
    report.write_json(report_path)
    assert project_api.validate_project_report(report_path)["success"] is True


def test_project_workgroup_size_variants_keep_host_entry_identities_and_replay(
    tmp_path,
):
    repo = tmp_path / "repo"
    repo.mkdir()
    _write_two_entry_fixture(repo)
    expected_sizes = {
        "tile_a": [16, 4, 2],
        "tile_b": [32, 2, 1],
    }
    config = project_api.ProjectConfig(
        root=repo,
        targets=["directx", "opengl"],
        output_dir="out",
        variants={
            name: {"workgroup_size": size} for name, size in expected_sizes.items()
        },
    )

    report = project_api.translate_project(
        config,
        format_output=False,
        validate=True,
    )
    payload = report.to_json()

    assert payload["summary"]["translatedCount"] == 6
    assert payload["summary"]["failedCount"] == 0
    assert len({artifact["path"] for artifact in payload["artifacts"]}) == 6
    assert (
        sum(artifact["target"] == "directx" for artifact in payload["artifacts"]) == 2
    )
    assert sum(artifact["target"] == "opengl" for artifact in payload["artifacts"]) == 4

    entry_identities = []
    execution_identities = []
    for artifact in payload["artifacts"]:
        variant = artifact["variant"]
        size = expected_sizes[variant]
        execution = artifact["execution"]
        assert execution["provenance"] == {
            "kind": "project-variant",
            "path": f"project.variants.{variant}.workgroup_size",
            "variant": variant,
        }
        expected_entry_count = 2 if artifact["target"] == "directx" else 1
        assert len(execution["entryPoints"]) == expected_entry_count
        assert all(entry["workgroupSize"] == size for entry in execution["entryPoints"])
        assert all("rule" not in entry for entry in execution["entryPoints"])
        entry_identities.extend(
            entry["identity"]["value"] for entry in execution["entryPoints"]
        )
        execution_identities.append(execution["identity"]["value"])

        generated = (repo / artifact["path"]).read_text(encoding="utf-8")
        if artifact["target"] == "directx":
            attribute = f"[numthreads({size[0]}, {size[1]}, {size[2]})]"
            assert generated.count(attribute) == 2
        else:
            assert (
                "layout(local_size_x = "
                f"{size[0]}, local_size_y = {size[1]}, local_size_z = {size[2]}) in;"
            ) in generated

    assert len(entry_identities) == len(set(entry_identities)) == 8
    assert len(execution_identities) == len(set(execution_identities)) == 6
    baseline_identities = {
        artifact["path"]: (
            artifact["execution"]["identity"],
            [entry["identity"] for entry in artifact["execution"]["entryPoints"]],
        )
        for artifact in payload["artifacts"]
    }
    repeated = project_api.translate_project(config, format_output=False).to_json()
    assert {
        artifact["path"]: (
            artifact["execution"]["identity"],
            [entry["identity"] for entry in artifact["execution"]["entryPoints"]],
        )
        for artifact in repeated["artifacts"]
    } == baseline_identities

    report_path = repo / "variant-report.json"
    report.write_json(report_path)
    assert project_api.validate_project_report(report_path)["success"] is True
    runtime = project_api.build_runtime_artifact_manifest(report_path)
    assert runtime["summary"]["artifactCount"] == 6
    assert (
        sum(artifact["dispatch"]["workgroupCount"] for artifact in runtime["artifacts"])
        == 8
    )


def test_project_workgroup_size_keeps_ordinary_multi_entry_aggregate_closed(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _write_ordinary_two_entry_fixture(repo)
    payload = project_api.translate_project(
        project_api.ProjectConfig(
            root=repo,
            targets=["directx", "opengl"],
            output_dir="out",
            workgroup_size=[8, 4, 2],
        ),
        format_output=False,
    ).to_json()

    assert payload["summary"]["translatedCount"] == 0
    assert payload["summary"]["failedCount"] == 2
    assert all(artifact["status"] == "failed" for artifact in payload["artifacts"])
    assert all(
        "templateMaterialization" not in artifact for artifact in payload["artifacts"]
    )
    diagnostics = [
        diagnostic
        for diagnostic in payload["diagnostics"]
        if diagnostic["code"] == "project.translate.workgroup-size-entry-ambiguous"
    ]
    assert {diagnostic["target"] for diagnostic in diagnostics} == {
        "directx",
        "opengl",
    }
    assert all(
        diagnostic["details"]["executionSpecialization"] == {
            "reason": "aggregate-entry-size-unproven",
            "sourceEntryPoints": ["first", "second"],
            "workgroupSize": [8, 4, 2],
        }
        for diagnostic in diagnostics
    )


def test_project_workgroup_rule_report_rejects_missing_opengl_split(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _write_two_entry_fixture(repo)
    payload = project_api.translate_project(
        _rule_config(repo, targets=("opengl",)), format_output=False
    ).to_json()
    payload["artifacts"] = [
        artifact
        for artifact in payload["artifacts"]
        if artifact["entryPoint"]["source"] == "tile_small"
    ]
    _refresh_artifact_rollups(payload)
    report_path = repo / "missing-split.json"
    report_path.write_text(json.dumps(payload), encoding="utf-8")

    validation = project_api.validate_project_report(report_path)

    assert validation["success"] is False
    invalid = _diagnostic(validation, "project.validate.invalid-report")
    assert (
        "artifacts must include units[0].path shaders/tiled.metal target opengl"
        in invalid["message"]
    )


def test_project_workgroup_rule_reuses_one_materialized_ast_per_target(
    tmp_path, monkeypatch
):
    repo = tmp_path / "repo"
    repo.mkdir()
    _write_two_entry_fixture(repo)
    ast_calls = []
    original_ast = project_pipeline._crossgl_ast_for_project_target

    def record_ast(**kwargs):
        ast_calls.append((kwargs["target"], kwargs["source_is_materialized"]))
        return original_ast(**kwargs)

    def reject_second_materialization(**_kwargs):
        raise AssertionError("materialized project input was materialized again")

    monkeypatch.setattr(project_pipeline, "_crossgl_ast_for_project_target", record_ast)
    monkeypatch.setattr(
        project_pipeline,
        "materialize_metal_source_for_target",
        reject_second_materialization,
    )

    payload = project_api.translate_project(
        _rule_config(repo), format_output=False
    ).to_json()

    assert payload["summary"]["translatedCount"] == 3
    assert ast_calls == [("directx", True), ("opengl", True)]


def test_project_workgroup_rules_give_each_vulkan_entry_its_local_size(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _write_two_entry_fixture(repo)

    payload = project_api.translate_project(
        _rule_config(repo, targets=("vulkan",)),
        format_output=False,
    ).to_json()

    assert payload["summary"]["translatedCount"] == 1, payload["diagnostics"]
    assert payload["summary"]["failedCount"] == 0
    (artifact,) = payload["artifacts"]
    entries = artifact["execution"]["entryPoints"]
    assert {
        entry["sourceEntryPoint"]: (entry["targetEntryPoint"], entry["workgroupSize"])
        for entry in entries
    } == {
        "tile_large": ("tile_large", [32, 4, 2]),
        "tile_small": ("tile_small", [32, 2, 1]),
    }
    generated = (repo / artifact["path"]).read_text(encoding="utf-8")
    entry_ids = {
        name: function_id
        for function_id, name in re.findall(
            r'OpEntryPoint GLCompute %(\d+) "(\w+)"', generated
        )
    }
    local_sizes = {
        function_id: tuple(int(value) for value in size)
        for function_id, *size in re.findall(
            r"OpExecutionMode %(\d+) LocalSize (\d+) (\d+) (\d+)", generated
        )
    }
    assert {name: local_sizes[entry_ids[name]] for name in entry_ids} == {
        "tile_large": (32, 4, 2),
        "tile_small": (32, 2, 1),
    }


@pytest.mark.parametrize(
    "target",
    ("cuda", "hip", "mojo", "rust", "slang", "webgl", "wgsl"),
)
def test_project_workgroup_rule_rejects_unsupported_target(tmp_path, target):
    repo = tmp_path / "repo"
    repo.mkdir()
    _write_two_entry_fixture(repo)

    report = project_api.translate_project(
        _rule_config(repo, targets=("directx", target)),
        format_output=False,
    )
    payload = report.to_json()

    assert payload["summary"]["translatedCount"] == 1
    assert payload["summary"]["failedCount"] == 1
    directx = next(
        artifact for artifact in payload["artifacts"] if artifact["target"] == "directx"
    )
    unsupported = next(
        artifact for artifact in payload["artifacts"] if artifact["target"] == target
    )
    assert directx["status"] == "translated"
    assert unsupported["status"] == "failed"
    assert not (repo / unsupported["path"]).exists()

    diagnostic = _diagnostic(
        payload,
        "project.translate.workgroup-size-rule-unsupported-target",
    )
    assert diagnostic["checkKind"] == "execution-specialization"
    assert diagnostic["details"] == {
        "executionSpecialization": {
            "reason": "target-not-supported",
            "rule": {
                "components": ["32", "BN", "BM"],
                "path": 'project.workgroup_size_rules["shaders/tiled.metal"]',
                "sourcePattern": "shaders/tiled.metal",
                "supportedTargets": ["directx", "metal", "opengl", "vulkan"],
                "target": target,
            },
            "sourceEntryPoints": [],
        },
        "sourcePath": "shaders/tiled.metal",
        "targetArtifact": unsupported["path"],
    }

    report_path = repo / "report.json"
    report.write_json(report_path)
    validation = project_api.validate_project_report(report_path)
    assert validation["success"] is False
    assert (
        "project.validate.invalid-report" not in validation["diagnosticsByCode"]
    ), validation["diagnostics"]
    assert (
        validation["diagnosticsByCode"][
            "project.translate.workgroup-size-rule-unsupported-target"
        ]
        == 1
    )


def test_project_workgroup_rule_join_is_independent_of_record_order(
    tmp_path, monkeypatch
):
    repo = tmp_path / "repo"
    repo.mkdir()
    _write_two_entry_fixture(repo)
    baseline = project_api.translate_project(
        _rule_config(repo, targets=("directx",)),
        format_output=False,
    ).to_json()

    def reverse_records(metadata):
        metadata["specializations"] = list(reversed(metadata["specializations"]))

    _wrap_materialization(monkeypatch, reverse_records)
    reordered = project_api.translate_project(
        _rule_config(repo, targets=("directx",)),
        format_output=False,
    ).to_json()

    assert reordered["summary"]["translatedCount"] == 1
    assert (
        reordered["artifacts"][0]["execution"] == baseline["artifacts"][0]["execution"]
    )


def test_project_workgroup_rule_checks_overflow_without_changing_metal_folding():
    expression = "9223372036854775807 + 1 - 1"

    assert (
        project_pipeline._metal_evaluate_integer_constant_expression(expression, {})
        == "9223372036854775807"
    )
    with pytest.raises(
        project_pipeline._ProjectWorkgroupRuleExpressionError,
        match="overflowed signed 64-bit arithmetic",
    ):
        project_pipeline._evaluate_project_bounded_integer_expression(expression, {})


@pytest.mark.parametrize(
    ("expression", "reason"),
    [
        ("BN()", "call-unsupported"),
        ("BN.x", "member-access-unsupported"),
        ("UNKNOWN", "unknown-identifier"),
        ("1.5", "non-integral-expression"),
        ("9223372036854775807 + 1", "overflow"),
        ("BN / 0", "division-by-zero"),
        ("0", "non-positive-result"),
    ],
)
def test_project_workgroup_rule_rejects_invalid_expressions(
    tmp_path, expression, reason
):
    repo = tmp_path / "repo"
    repo.mkdir()
    _write_two_entry_fixture(repo)
    config = project_api.ProjectConfig(
        root=repo,
        targets=["directx"],
        output_dir="out",
        workgroup_size_rules={
            "shaders/tiled.metal": [expression, "1", "1"],
        },
    )

    payload = project_api.translate_project(config, format_output=False).to_json()

    assert payload["summary"]["failedCount"] == 1
    diagnostic = _diagnostic(payload, "project.translate.workgroup-size-rule-invalid")
    assert diagnostic["details"]["executionSpecialization"]["reason"] == reason
    assert not (repo / payload["artifacts"][0]["path"]).exists()


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("missing", "entry-materialization-missing"),
        ("duplicate", "duplicate-entry-materialization"),
        ("helper-only", "helper-only-materialization"),
        ("conflicting", "conflicting-entry-materialization"),
        ("unmatched", "host-materialization-unmatched"),
    ],
)
def test_project_workgroup_rule_rejects_invalid_materialization_joins(
    tmp_path, monkeypatch, case, reason
):
    repo = tmp_path / "repo"
    repo.mkdir()
    _write_two_entry_fixture(repo)

    def mutate(metadata):
        records = metadata["specializations"]
        host_records = [record for record in records if "hostName" in record]
        helpers = [record for record in records if "hostName" not in record]
        by_host = {record["hostName"]: record for record in host_records}
        if case == "missing":
            metadata["specializations"] = [by_host["tile_small"], *helpers]
        elif case == "duplicate":
            metadata["specializations"] = [
                *records,
                copy.deepcopy(by_host["tile_small"]),
            ]
        elif case == "helper-only":
            helper_entry = copy.deepcopy(by_host["tile_small"])
            helper_entry.pop("hostName")
            metadata["specializations"] = [
                helper_entry,
                by_host["tile_large"],
                *helpers,
            ]
        elif case == "conflicting":
            shared = copy.deepcopy(by_host["tile_small"])
            shared["materializedName"] = "tile_large"
            metadata["specializations"] = [shared, *helpers]
        else:
            ghost = copy.deepcopy(by_host["tile_small"])
            ghost["hostName"] = "tile_ghost"
            ghost["materializedName"] = "tile_ghost"
            metadata["specializations"] = [*records, ghost]
        metadata["specializationCount"] = len(metadata["specializations"])

    _wrap_materialization(monkeypatch, mutate)
    payload = project_api.translate_project(
        _rule_config(repo, targets=("directx",)), format_output=False
    ).to_json()

    assert payload["summary"]["failedCount"] == 1
    diagnostic = _diagnostic(
        payload, "project.translate.workgroup-size-materialization-invalid"
    )
    assert diagnostic["details"]["executionSpecialization"]["reason"] == reason


def test_project_workgroup_rule_reports_target_limits(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _write_two_entry_fixture(repo)
    config = project_api.ProjectConfig(
        root=repo,
        targets=["directx"],
        output_dir="out",
        workgroup_size_rules={
            "shaders/tiled.metal": ["1024", "BN", "BM"],
        },
    )

    payload = project_api.translate_project(config, format_output=False).to_json()

    diagnostic = _diagnostic(payload, "project.translate.workgroup-size-invalid")
    assert diagnostic["details"]["executionSpecialization"]["reason"] == (
        "thread-count-limit-exceeded"
    )
    assert payload["summary"]["failedCount"] == 1


def test_project_workgroup_rule_report_rejects_rehashed_parameter_tampering(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _write_two_entry_fixture(repo)
    report = project_api.translate_project(
        _rule_config(repo, targets=("directx",)), format_output=False
    )
    payload = report.to_json()
    artifact = payload["artifacts"][0]
    execution = artifact["execution"]
    entry = execution["entryPoints"][0]
    entry["parameters"]["BN"] = "3"
    entry["workgroupSize"] = [32, 3, 2]
    entry["identity"] = project_pipeline._workgroup_rule_entry_identity(
        source=artifact["source"],
        source_hash=artifact["sourceHash"],
        target=artifact["target"],
        variant=None,
        entry=entry,
    )
    execution["identity"] = project_pipeline._workgroup_rule_execution_identity(
        source=artifact["source"],
        source_hash=artifact["sourceHash"],
        target=artifact["target"],
        variant=None,
        source_entry_points=execution["sourceEntryPoints"],
        entry_points=execution["entryPoints"],
        provenance=execution["provenance"],
    )
    report_path = repo / "tampered.json"
    report_path.write_text(json.dumps(payload), encoding="utf-8")

    validation = project_api.validate_project_report(report_path)

    assert validation["success"] is False
    invalid = _diagnostic(validation, "project.validate.invalid-report")
    assert "must match its template materialization" in invalid["message"]


def test_project_workgroup_rule_report_rejects_constant_provenance_rehash(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _write_two_entry_fixture(repo)
    config = project_api.ProjectConfig(
        root=repo,
        targets=["directx"],
        output_dir="out",
        workgroup_size=[8, 4, 2],
        workgroup_size_rules={
            "shaders/tiled.metal": ["32", "BN", "BM"],
        },
    )
    payload = project_api.translate_project(config, format_output=False).to_json()
    artifact = payload["artifacts"][0]
    execution = artifact["execution"]
    execution["provenance"] = {
        "kind": "project-config",
        "path": "project.workgroup_size",
    }
    for entry in execution["entryPoints"]:
        entry.pop("rule")
        entry["workgroupSize"] = [8, 4, 2]
        entry["identity"] = project_pipeline._workgroup_rule_entry_identity(
            source=artifact["source"],
            source_hash=artifact["sourceHash"],
            target=artifact["target"],
            variant=None,
            entry=entry,
        )
    execution["identity"] = project_pipeline._workgroup_rule_execution_identity(
        source=artifact["source"],
        source_hash=artifact["sourceHash"],
        target=artifact["target"],
        variant=None,
        source_entry_points=execution["sourceEntryPoints"],
        entry_points=execution["entryPoints"],
        provenance=execution["provenance"],
    )
    report_path = repo / "constant-provenance.json"
    report_path.write_text(json.dumps(payload), encoding="utf-8")

    validation = project_api.validate_project_report(report_path)

    assert validation["success"] is False
    invalid = _diagnostic(validation, "project.validate.invalid-report")
    assert "provenance.kind must be materialized-template-rule" in invalid["message"]


@pytest.mark.parametrize(
    "rules",
    [
        {"shaders/tiled.metal": ["32", "BN"]},
        {"shaders/tiled.metal": ["32", True, "BM"]},
        {"": ["32", "BN", "BM"]},
    ],
)
def test_project_config_rejects_malformed_workgroup_size_rules(tmp_path, rules):
    repo = tmp_path / "repo"
    repo.mkdir()

    with pytest.raises(ValueError, match="workgroup_size_rules"):
        project_api.ProjectConfig(root=repo, workgroup_size_rules=rules)


@pytest.mark.parametrize(
    "rules",
    [
        {"shaders/mixed.metal": {}},
        {"shaders/mixed.metal": {"": [32, "K", 1]}},
        {"shaders/mixed.metal": {"wide_*": [32, "K"]}},
        {"shaders/mixed.metal": {"wide_*": [32, True, 1]}},
    ],
)
def test_project_config_rejects_malformed_entry_workgroup_size_rules(
    tmp_path,
    rules,
):
    repo = tmp_path / "repo"
    repo.mkdir()

    with pytest.raises(ValueError, match="entry_workgroup_size_rules"):
        project_api.ProjectConfig(root=repo, entry_workgroup_size_rules=rules)


def _selected_entry_config(repo, target, *, discovered=False):
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "entries.metal").write_text(
        """#include <metal_stdlib>
using namespace metal;
template <int K>
kernel void fill(device float* output [[buffer(0)]],
                 uint3 index [[thread_position_in_grid]],
                 uint3 group [[threads_per_threadgroup]]) {
    output[index.x + 1u] = float(index.x * K + group.x + 3u * group.y + 7u * group.z);
}
template [[host_name("fill_small")]] kernel void fill<2>(device float*, uint3, uint3);
template [[host_name("fill_large")]] kernel void fill<3>(device float*, uint3, uint3);
""",
        encoding="utf-8",
    )
    return project_api.ProjectConfig(
        root=repo,
        targets=(target,),
        output_dir="out",
        entry_points={} if discovered else {"*.metal": ("fill_large", "fill_small")},
        translate_discovered_entry_points=("entries.metal",) if discovered else (),
        entry_workgroup_size_rules={
            "*.metal": {"fill_s*": ("K + 1", 1, 1), "fill_l*": ("K + 1", 1, 1)}
        },
    )


def _check_selected_entry_sizes(payload):
    assert payload["summary"]["failedCount"] == 0, payload["diagnostics"]
    assert payload["summary"]["translatedCount"] == 2
    observed = {}
    for artifact in payload["artifacts"]:
        entries = artifact["execution"]["entryPoints"]
        assert len(entries) == 1
        entry = entries[0]
        assert entry["sourceEntryPoint"] == artifact["entryPoint"]["source"]
        observed[entry["sourceEntryPoint"]] = entry["workgroupSize"]
        assert entry["parameters"]["K"] == (
            "2" if entry["sourceEntryPoint"] == "fill_small" else "3"
        )
    assert observed == {"fill_small": [3, 1, 1], "fill_large": [4, 1, 1]}


@pytest.mark.parametrize("target", ("metal", "directx", "opengl"))
@pytest.mark.parametrize("workers", (1, 2))
@pytest.mark.parametrize("discovered", (False, True))
def test_selected_entry_workgroup_rules_keep_project_scope(
    tmp_path, target, workers, discovered
):
    config = _selected_entry_config(tmp_path / "repo", target, discovered=discovered)
    report = project_api.translate_project(
        config, max_workers=workers, format_output=False, validate=True
    )
    _check_selected_entry_sizes(report.to_json())
    path = tmp_path / "report.json"
    report.write_json(path)
    assert project_api.validate_project_report(path)["success"]


@pytest.mark.parametrize("target", ("metal", "directx", "opengl"))
@pytest.mark.parametrize("workers", (1, 2))
def test_selected_entry_rules_keep_variant_artifacts_separate(
    tmp_path, target, workers
):
    config = _selected_entry_config(tmp_path / "repo", target)
    config = replace(config, variants={"first": {"MODE": "1"}, "second": {"MODE": "2"}})
    report = project_api.translate_project(
        config, max_workers=workers, format_output=False
    )
    payload = report.to_json()
    assert payload["summary"]["failedCount"] == 0, payload["diagnostics"]
    assert payload["summary"]["translatedCount"] == 4
    for variant in ("first", "second"):
        artifacts = [
            item for item in payload["artifacts"] if item["variant"] == variant
        ]
        assert len(artifacts) == 2
        assert {
            item["entryPoint"]["source"]: item["execution"]["entryPoints"][0][
                "workgroupSize"
            ]
            for item in artifacts
        } == {"fill_small": [3, 1, 1], "fill_large": [4, 1, 1]}
    assert len({item["path"] for item in payload["artifacts"]}) == 4
    path = tmp_path / "report.json"
    report.write_json(path)
    assert project_api.validate_project_report(path)["success"]


@pytest.mark.parametrize("target", ("metal", "directx", "opengl"))
@pytest.mark.parametrize("workers", (1, 2))
def test_selected_entry_rules_survive_checkpoint_resume(
    tmp_path, target, workers, monkeypatch
):
    config = _selected_entry_config(tmp_path / "repo", target)
    checkpoint = tmp_path / "checkpoint.json"
    completed_reports = []

    def interrupt_before_completion(self, payload):
        completed_reports.append(payload)
        raise KeyboardInterrupt("interrupted before final checkpoint publication")

    with monkeypatch.context() as patch:
        patch.setattr(
            project_pipeline.ProjectTranslationCheckpointRecorder,
            "write_complete",
            interrupt_before_completion,
        )
        with pytest.raises(KeyboardInterrupt, match="before final checkpoint"):
            project_api.translate_project(
                config,
                max_workers=workers,
                format_output=False,
                checkpoint_path=checkpoint,
            )
    assert len(completed_reports) == 1
    interrupted = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert interrupted["state"] == "interrupted"
    assert interrupted["plan"]["completedCount"] == 2
    _check_selected_entry_sizes(completed_reports[0])

    def unexpected_translation(**kwargs):
        pytest.fail("Completed entry-scoped artifacts should be restored")

    monkeypatch.setattr(
        project_pipeline,
        "_project_template_materialization_for_artifact",
        unexpected_translation,
    )
    restored = project_api.translate_project(
        config,
        max_workers=workers,
        format_output=False,
        checkpoint_path=checkpoint,
        resume=True,
    )
    _check_selected_entry_sizes(restored.to_json())
    assert restored.to_json()["artifacts"] == completed_reports[0]["artifacts"]
    assert json.loads(checkpoint.read_text(encoding="utf-8"))["state"] == "complete"


@pytest.mark.parametrize("discovered", (False, True))
@pytest.mark.parametrize(
    "fault", ("unknown-rule", "excluded-entry", "resolved-selection", "sibling-size")
)
def test_selected_entry_rule_report_rejects_tampering(tmp_path, discovered, fault):
    config = _selected_entry_config(tmp_path / "repo", "opengl", discovered=discovered)
    payload = project_api.translate_project(config, format_output=False).to_json()
    _check_selected_entry_sizes(payload)
    if fault == "unknown-rule":
        payload["project"]["entryWorkgroupSizeRules"]["*.metal"]["absent_*"] = [
            "1",
            "1",
            "1",
        ]
    elif fault == "excluded-entry":
        payload["project"]["entryPointSelections"] = {"*.metal": ["fill_small"]}
        payload["project"]["resolvedEntryPointSelections"] = {"*.metal": ["fill_small"]}
    elif fault == "resolved-selection":
        payload["project"]["resolvedEntryPointSelections"] = {"*.metal": ["fill_small"]}
    else:
        artifact = payload["artifacts"][0]
        execution = artifact["execution"]
        entry = execution["entryPoints"][0]
        entry["workgroupSize"] = [
            3 if entry["sourceEntryPoint"] == "fill_large" else 4,
            1,
            1,
        ]
        entry["identity"] = project_pipeline._workgroup_rule_entry_identity(
            source=artifact["source"],
            source_hash=artifact["sourceHash"],
            target=artifact["target"],
            variant=artifact.get("variant"),
            entry=entry,
        )
        execution["identity"] = project_pipeline._workgroup_rule_execution_identity(
            source=artifact["source"],
            source_hash=artifact["sourceHash"],
            target=artifact["target"],
            variant=artifact.get("variant"),
            source_entry_points=execution["sourceEntryPoints"],
            entry_points=execution["entryPoints"],
            provenance=execution["provenance"],
        )
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    validation = project_api.validate_project_report(path)
    assert not validation["success"], validation
    message = _diagnostic(validation, "project.validate.invalid-report")["message"]
    expected = {
        "unknown-rule": "all match template materializations: absent_*",
        "excluded-entry": "all match template materializations: fill_l*",
        "resolved-selection": (
            "resolvedEntryPointSelections must match configured selectors"
        ),
        "sibling-size": "workgroupSize must match its evaluated rule",
    }
    assert expected[fault] in message
    assert not project_api.build_runtime_artifact_manifest(path)["success"]


@pytest.mark.parametrize("workers", (1, 2))
@pytest.mark.parametrize(
    "fault", ("unknown-pattern", "missing-rule", "invalid-size", "unselected-entry")
)
def test_selected_entry_rules_keep_invalid_rule_diagnostics(tmp_path, workers, fault):
    config = _selected_entry_config(tmp_path / "repo", "opengl")
    rules = dict(config.entry_workgroup_size_rules["*.metal"])
    if fault == "unknown-pattern":
        rules["missing_*"] = (1, 1, 1)
    elif fault == "missing-rule":
        del rules["fill_l*"]
    elif fault == "invalid-size":
        rules["fill_l*"] = (0, 1, 1)
    else:
        config = replace(config, entry_points={"*.metal": ("fill_small",)})
    config = replace(config, entry_workgroup_size_rules={"*.metal": rules})
    report = project_api.translate_project(
        config, max_workers=workers, format_output=False
    ).to_json()
    assert report["summary"]["failedCount"] > 0
    errors = [item for item in report["diagnostics"] if item["severity"] == "error"]
    assert errors
    if fault != "invalid-size":
        assert all(
            item["code"] == "project.translate.workgroup-size-entry-rule-unmatched"
            for item in errors
        )
    if fault in {"unknown-pattern", "unselected-entry"}:
        assert report["summary"]["translatedCount"] == 0


def test_selected_entry_rules_execute(tmp_path):
    if os.environ.get("CROSTL_REQUIRE_ENTRY_WORKGROUP_RULES") != "1":
        pytest.skip(
            "set CROSTL_REQUIRE_ENTRY_WORKGROUP_RULES=1 for native entry rule checks"
        )
    from tests.runtime_helpers import _validate
    from tests.test_translator.test_native_loader_dispatch_integration import _executor

    target = {"darwin": "metal", "linux": "opengl", "win32": "directx"}[sys.platform]
    config = _selected_entry_config(tmp_path / "repo", target)
    report = project_api.translate_project(config, format_output=False)
    _check_selected_entry_sizes(report.to_json())
    path = tmp_path / "report.json"
    report.write_json(path)
    manifest = project_api.build_runtime_artifact_manifest(path)
    assert manifest["success"], manifest
    path = tmp_path / "artifacts.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    package = tmp_path / "package"
    assert project_api.build_runtime_package(path, package)["success"]
    loader = project_api.build_runtime_loader_manifest(package / "runtime-package.json")
    assert loader["success"] and len(loader["loadUnits"]) == 2
    executor = _executor(target)
    try:
        for unit in loader["loadUnits"]:
            descriptor = project_api.build_native_loader_abi_descriptor(
                loader, load_unit_id=unit["id"]
            )
            entry = unit["entryPoint"]["source"]
            k = 2 if entry == "fill_small" else 3
            width, count, guard = k + 1, 3 * (k + 1), 1234567.0
            work = tmp_path / entry
            work.mkdir()
            _validate(package / descriptor["artifact"]["packagePath"], work, target)
            assert len(descriptor["bindings"]) == 1
            binding = descriptor["bindings"][0]
            assert binding["scalarLayout"]["elementType"] == "float32"
            initial = [guard] * (count + 9)
            expected = (
                [guard]
                + [float(index * k + width + 10) for index in range(count)]
                + [guard] * 8
            )
            value = {"dtype": "float32", "shape": [len(initial)], "values": initial}
            outputs = {binding["name"]: {**value, "values": expected}}
            request = project_api.build_native_loader_dispatch_request(
                descriptor,
                package,
                {binding["name"]: value},
                outputs,
                {"workgroupCount": [3, 1, 1], "workgroupSize": [width, 1, 1]},
                expected_target=target,
            )
            assert executor.is_available(request).available
            result = executor.run(request)
            (work / "evidence.json").write_text(
                json.dumps(
                    {
                        "descriptor": descriptor,
                        "expected": outputs,
                        "plan": request.execution_plan.to_json(),
                        "status": result.status,
                        "outputs": result.outputs,
                        "details": result.details,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            assert result.status == "ok", result.details
            assert result.outputs[binding["name"]]["values"] == expected
    finally:
        close = getattr(executor.runtime_adapter.runtime, "close", None)
        if close:
            close()


def test_ci_requires_selected_entry_workgroup_execution():
    from tests import workflow_text

    workflow = (
        Path(__file__).resolve().parents[2]
        / ".github/workflows/demo-project-testing.yml"
    ).read_text()
    step = workflow_text.workflow_job_step_section(
        workflow, "portable-host", "Validate collective helper arguments"
    )
    comparison = workflow_text.workflow_job_step_section(
        workflow, "portable-host", "Compare WARP arithmetic across codegen revisions"
    )
    selector = "tests/test_translator/test_project_workgroup_rules.py::test_selected_entry_rules_execute"
    assert step.count(selector) == 1
    assert selector not in comparison and workflow.count(selector) == 1
    assert 'CROSTL_REQUIRE_ENTRY_WORKGROUP_RULES: "1"' in step
    assert "CROSTL_REQUIRE_ENTRY_WORKGROUP_RULES" not in comparison
    assert "--timeout-seconds 600" in step
    assert "continue-on-error" not in step and "if:" not in step
    assert (
        "if: failure() && runner.os == 'Windows' && !matrix.warp_qualification "
        "&& steps.collective-helpers.outcome == 'failure'" in comparison
    )
    assert "continue-on-error" not in comparison
