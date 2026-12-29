"""WebGL stage refusals decided from source entry points, before template materialization.

A Metal compute library cannot translate to WebGL 2, which has only vertex and fragment shaders, but the refusal came
from the WebGL generator after the Metal importer had materialized every template: minutes for the MLX and PyTorch
kernel libraries of the corpus, past its time limit. Entry discovery finds the same refusal in under a second.
"""

import pytest

import crosstl
import crosstl._crosstl as crosstl_module
import crosstl.project.pipeline as pipeline
from crosstl.translator.codegen.stage_refusals import StageUnsupportedError
from tests.stage_entry_helpers import translate_each_entry

COMPUTE = """#include <metal_stdlib>
using namespace metal;
template <typename T>
kernel void scale(device T* data [[buffer(0)]], uint id [[thread_position_in_grid]]) {
    data[id] = data[id] * T(2);
}
template [[host_name("scale_float")]] kernel void scale<float>(device float*, uint);
kernel void fill(device float* data [[buffer(0)]], uint id [[thread_position_in_grid]]) {
    data[id] = 1.0f;
}
"""

GRAPHICS_AND_COMPUTE = """#include <metal_stdlib>
using namespace metal;
vertex float4 vs(uint vid [[vertex_id]]) { return float4(float(vid), 0.0, 0.0, 1.0); }
fragment float4 fs() { return float4(1.0); }
kernel void fill(device float* data [[buffer(0)]], uint id [[thread_position_in_grid]]) {
    data[id] = 1.0f;
}
"""


def write(tmp_path, source, name="kernels.metal"):
    path = tmp_path / name
    path.write_text(source)
    return str(path)


def refusal(path):
    with pytest.raises(StageUnsupportedError) as caught:
        crosstl.translate(path, backend="webgl", format_output=False)
    return caught.value


def test_compute_only_metal_source_is_refused_before_materialization(
    tmp_path, monkeypatch
):
    def materialize(**_kwargs):
        raise AssertionError("the Metal source was materialized")

    monkeypatch.setattr(pipeline, "materialize_metal_source_for_target", materialize)
    error = refusal(write(tmp_path, COMPUTE))
    assert error.code == "project.translate.webgl-stage-unsupported"
    assert error.stages == ("compute",)
    assert error.missing_capabilities == ("webgl.stage.compute",)


def test_early_refusal_matches_the_generator_refusal(tmp_path, monkeypatch):
    path = write(tmp_path, COMPUTE)
    early = refusal(path)
    monkeypatch.setattr(
        crosstl_module, "refuse_infeasible_entry_stages", lambda *a, **k: None
    )
    late = refusal(path)
    assert str(early) == str(late)
    assert early.code == late.code
    assert early.stages == late.stages


class Materialized(Exception):
    pass


def materialize_marker(monkeypatch):
    def materialize(**_kwargs):
        raise Materialized

    monkeypatch.setattr(pipeline, "materialize_metal_source_for_target", materialize)


def test_a_selected_entry_point_takes_the_full_translation(tmp_path, monkeypatch):
    materialize_marker(monkeypatch)
    with pytest.raises(Materialized):
        crosstl.translate(
            write(tmp_path, COMPUTE),
            backend="webgl",
            format_output=False,
            entry_point="fill",
        )


def test_a_failed_discovery_takes_the_full_translation(tmp_path, monkeypatch):
    from crosstl.translator.source_registry import (
        SOURCE_REGISTRY,
        register_default_sources,
    )

    register_default_sources()

    def fail(*_args, **_kwargs):
        raise RuntimeError("discovery failed")

    monkeypatch.setattr(
        type(SOURCE_REGISTRY.get("metal")), "discover_entry_points", fail
    )
    materialize_marker(monkeypatch)
    with pytest.raises(Materialized):
        crosstl.translate(
            write(tmp_path, COMPUTE), backend="webgl", format_output=False
        )


def test_a_source_with_a_vertex_or_fragment_entry_translates_as_before(tmp_path):
    # The generator keeps the stages WebGL declares; the precheck only refuses when there are none.
    code = crosstl.translate(
        write(tmp_path, GRAPHICS_AND_COMPUTE), backend="webgl", format_output=False
    )
    assert "#version 300 es" in code


def test_other_targets_are_not_prechecked(tmp_path):
    artifacts = translate_each_entry(
        write(tmp_path, COMPUTE), "opengl", format_output=False
    )
    assert len(artifacts) == 2
    assert all("local_size_x" in code for code in artifacts.values())


def test_project_translation_reports_the_stage_refusal(tmp_path):
    # A compute kernel that also reinterprets a pointer: WebGL refuses it for its stage.
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "reinterpret.metal").write_text(
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "[[kernel]] void read_byte(const device uint32_t* words [[buffer(0)]],\n"
        "    device uint8_t* out_values [[buffer(1)]], uint gid [[thread_position_in_grid]]) {\n"
        "  const device uint8_t* bytes = (const device uint8_t*)words;\n"
        "  out_values[gid] = bytes[gid];\n"
        "}\n",
        encoding="utf-8",
    )
    payload = pipeline.translate_project(
        repo, targets=["webgl"], output_dir="out", format_output=False
    ).to_json()
    assert payload["summary"]["translatedCount"] == 0
    assert payload["summary"]["failedCount"] == 1
    codes = [item["code"] for item in payload["diagnostics"]]
    assert "project.translate.webgl-stage-unsupported" in codes


@pytest.mark.parametrize("extension", [".cu", ".hip"])
def test_compute_definitions_are_refused_before_import(
    tmp_path, extension, monkeypatch
):
    # The only visible entry comes from an include and a macro.
    (tmp_path / "active.h").write_text(
        "#if ENABLED\n#define ENTRY __global__\nENTRY void fill(int *x) { x[0] = 1; }\n#endif\n"
    )
    source = '#include "active.h"\n'
    path = write(tmp_path, source, "input" + extension)

    def imported(*args, **kwargs):
        raise Materialized

    monkeypatch.setattr(crosstl_module, "imported_crossgl", imported)
    with pytest.raises(StageUnsupportedError) as caught:
        crosstl.translate_artifacts(
            path, "webgl", include_paths=[str(tmp_path)], defines={"ENABLED": "1"}
        )
    assert caught.value.code == "project.translate.webgl-stage-unsupported"
    assert caught.value.stages == ("compute",)
    assert caught.value.missing_capabilities == ("webgl.stage.compute",)
    for options in (
        {"defines": {"ENABLED": "0"}},
        {"entry_point": "fill", "defines": {"ENABLED": "1"}},
    ):
        with pytest.raises(Materialized):
            crosstl.translate(path, "webgl", include_paths=[str(tmp_path)], **options)


@pytest.mark.parametrize("extension", [".cu", ".hip"])
def test_a_compute_library_is_parsed_once_and_still_imported(
    tmp_path, extension, monkeypatch
):
    from crosstl.translator.source_registry import SourceSpec

    source = """
// __global__ void unused() {}
__global__ void declared(int *x);
__device__ int add_one(int x) { return x + 1; }
"""
    path = write(tmp_path, source, "library" + extension)
    parse = SourceSpec.parse
    calls = []

    def count(spec, *args, **kwargs):
        if spec.name in {"cuda", "hip"}:
            calls.append(spec.name)
        return parse(spec, *args, **kwargs)

    monkeypatch.setattr(SourceSpec, "parse", count)
    result = crosstl.translate(path, "webgl", format_output=False)
    assert "add_one" in result
    assert len(calls) == 1


@pytest.mark.parametrize("extension", [".cu", ".hip"])
def test_compute_stage_diagnostic_matches_the_generator(
    tmp_path, extension, monkeypatch
):
    path = write(
        tmp_path, "__global__ void fill(int *x) { x[0] = 1; }", "fill" + extension
    )
    early = refusal(path)
    monkeypatch.setattr(crosstl_module, "check_kernel_stages", lambda *_: None)
    assert str(early) == str(refusal(path))
