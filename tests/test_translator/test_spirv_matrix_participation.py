"""Subgroup participation is a control-flow property, independent of SPIR-V validation."""

import json
import shutil
import subprocess

import pytest

from crosstl.project import ProjectConfig, translate_project, validate_project_report
from crosstl.project.translation_checkpoint import (
    ProjectTranslationCheckpointError,
    ProjectTranslationCheckpointRecorder,
    load_project_translation_checkpoint,
)
from crosstl.translator import parse
from crosstl.translator.codegen.SPIRV_codegen import VulkanSPIRVCodeGen
from crosstl.translator.codegen.spirv_matrix_participation import (
    UnverifiedMatrixParticipation,
)

PROFILE = "vulkan-khr-cooperative-matrix"
MATRIX = "CooperativeMatrix<float,8,8,subgroup,matrix_a>"
LOAD = "cooperative_matrix_load(m, input, 8);"
STORE = "cooperative_matrix_store(output, m, 8);"
LANE = "gl_LocalInvocationIndex"
HELPER = f"""
    void tile(uint n) {{
        {MATRIX} m;
        if (n != 0u) {{ {LOAD} {STORE} }}
    }}
    void nested(uint n) {{ tile(n + 1u); }}
"""


def _shader(body, helper=""):
    return f"""
    shader Test {{
        compute {{
            layout(local_size_x=32, local_size_y=1, local_size_z=1) in;
            layout(set=0,binding=0) buffer float* input;
            layout(set=0,binding=1) buffer float* output;
            layout(constant_id = 3) const uint passes = 2u;
            {helper}
            void main() {{ {MATRIX} m; {body} }}
        }}
    }}
    """


def _generate(source):
    return VulkanSPIRVCodeGen(target_profile=PROFILE).generate(parse(source))


def _validate(tmp_path, assembly):
    if not shutil.which("spirv-as") or not shutil.which("spirv-val"):
        return
    path = tmp_path / "test.spv"
    subprocess.run(
        ["spirv-as", "--target-env", "vulkan1.1", "-o", str(path), "-"],
        input=assembly,
        text=True,
        check=True,
    )
    subprocess.run(["spirv-val", "--target-env", "vulkan1.1", str(path)], check=True)


@pytest.mark.parametrize(
    "body",
    [
        LOAD,
        f"if (passes > 0u) {{ {LOAD} }}",
        f"if (gl_SubgroupID == 1u) {{ {LOAD} }}",
        f"if (gl_WorkGroupID.x == 1u) {{ {LOAD} }}",
        f"if (gl_NumSubgroups > 1u) {{ {LOAD} }}",
        f"if (gl_SubgroupSize == 32u) {{ {LOAD} }}",
        f"for (uint i=0u; i<passes; i++) {{ if(i==1u) {{continue;}} {LOAD} {STORE} }}",
        f"uint i=0u; while(i<passes) {{ {LOAD} ++i; if (i>2u) {{break;}} }}",
        f"uint i=0u; do {{ {LOAD} ++i; }} while(i<passes);",
        f"if ({LANE}==0u) {{ uint t=1u; }} {LOAD}",
        f"if (gl_WorkGroupID.x>0u) {{return;}} {LOAD}",
        f"for(uint i=0u;i<3u;++i){{if({LANE}==0u) {{break;}}}} {LOAD}",
    ],
)
def test_scope_uniform_regions_compile(tmp_path, body):
    assembly = _generate(_shader(body))
    assert "OpCooperativeMatrixLoadKHR" in assembly
    _validate(tmp_path, assembly)


@pytest.mark.parametrize(
    "call",
    ["tile(1u);", "nested(gl_WorkGroupID.x);", "if(passes > 1u){ nested(passes); }"],
)
def test_uniform_call_chain(tmp_path, call):
    assembly = _generate(_shader(call, HELPER))
    assert "OpCooperativeMatrixLoadKHR" in assembly
    assert "OpCooperativeMatrixStoreKHR" in assembly
    _validate(tmp_path, assembly)


@pytest.mark.parametrize(
    "body",
    [
        f"if({LANE} > 0u) {{ {LOAD} }}",
        f"uint n={LANE}; if(n>0u) {{ {LOAD} }}",
        f"uint n=2u; if({LANE}>0u) {{ n=1u; }} if(n>0u) {{ {LOAD} }}",
        f"if({LANE}>0u) {{return;}} {LOAD}",
        f"for(uint i=0u; i<{LANE}; ++i) {{ {LOAD} }}",
        f"for(uint i=0u; i<passes; ++i) {{ {LOAD} if({LANE}==0u){{break;}} }}",
        f"for(uint i=0u; i<passes; ++i) {{ if({LANE}==0u){{continue;}} {LOAD} }}",
        f"for(uint i=0u; i<passes; ++i) {{ if({LANE}==0u){{return;}} }} {LOAD}",
        f"uint n=passes; for(uint i=0u; i<n; ++i) {{ {LOAD} n={LANE}; }}",
        f"tile({LANE});",
        f"nested({LANE});",
        f"tile(1u); tile({LANE});",
        f"if ({LANE}>0u) {{ nested(1u); }}",
    ],
)
def test_a_lane_can_miss_an_instruction(body):
    with pytest.raises(UnverifiedMatrixParticipation, match=LANE) as error:
        _generate(_shader(body, HELPER))
    assert error.value.operation == "load"
    assert error.value.missing_capabilities == (
        "spirv.cooperative_matrix.load-uniform-control-flow",
    )


def test_structural_validation_cannot_prove_participation(tmp_path):
    # Both builtins are uint inputs. A change to the BuiltIn decoration is
    # enough to turn a uniform branch into a divergent one.
    body = f"if (gl_SubgroupID == 1u) {{ m=cooperative_matrix_fill<{MATRIX}>(1.0); }}"
    uniform = _generate(_shader(body))
    assert "BuiltIn SubgroupId" in uniform
    changed = uniform.replace("BuiltIn SubgroupId", "BuiltIn LocalInvocationIndex")
    _validate(tmp_path, changed)
    with pytest.raises(UnverifiedMatrixParticipation, match=LANE) as error:
        _generate(_shader(body.replace("gl_SubgroupID", LANE)))
    assert error.value.operation == "fill"


@pytest.mark.parametrize("workers", [1, 2])
def test_project_distinguishes_unverified_operations_from_translated_shaders(
    tmp_path, workers
):
    (tmp_path / "valid.cgl").write_text(
        _shader("nested(passes);", HELPER), encoding="utf-8"
    )
    (tmp_path / "invalid.cgl").write_text(
        _shader(f"nested({LANE});", HELPER), encoding="utf-8"
    )
    config = ProjectConfig(
        root=tmp_path, include_patterns=("*.cgl",), targets=(PROFILE,), output_dir="out"
    )
    payload = translate_project(
        config, format_output=False, max_workers=workers
    ).to_json()
    assert payload["summary"]["translatedCount"] == 1
    (diagnostic,) = payload["diagnostics"]
    assert diagnostic["code"] == "project.translate.spirv-cooperative-matrix-unverified"
    detail = diagnostic["details"]["cooperativeMatrix"]
    assert detail["operation"] == "load"
    assert detail["uniformity"] == "unverified"
    assert detail["controllingExpression"] == LANE
    assert not (tmp_path / diagnostic["details"]["targetArtifact"]).exists()
    valid = next(a for a in payload["artifacts"] if a["status"] == "translated")
    assert valid["provenance"]["targetProfile"] == PROFILE
    assembly = (tmp_path / valid["path"]).read_text(encoding="utf-8")
    assert "OpCooperativeMatrixLoadKHR" in assembly
    assert "OpCooperativeMatrixStoreKHR" in assembly
    _validate(tmp_path, assembly)


def test_zero_argument_helper_in_uniform_control(tmp_path):
    helper = f"void load_matrix() {{ {MATRIX} tile; cooperative_matrix_load(tile, input, 8); }}"
    assembly = _generate(_shader("load_matrix();", helper))
    assert "OpCooperativeMatrixLoadKHR" in assembly
    _validate(tmp_path, assembly)


@pytest.mark.parametrize(
    "body",
    [
        f"uint n=1u; if(n>0u){{{LOAD}}} n={LANE};",
        f"uint n=passes; if({LANE}==0u){{uint n={LANE};}} if(n>0u){{{LOAD}}}",
        f"for(uint i=0u;i<{LANE};++i){{ }} for(uint i=0u;i<passes;++i){{{LOAD}}}",
        f"if (is_enabled(gl_SubgroupID)) {{{LOAD}}}",
        f"if (gl_NumWorkGroups.x>0u) {{{LOAD}}}",
    ],
)
def test_independent_scope_and_uniform_helpers(tmp_path, body):
    assembly = _generate(_shader(body, "bool is_enabled(uint x) { return x == 0u; }"))
    assert "OpCooperativeMatrixLoadKHR" in assembly
    _validate(tmp_path, assembly)


@pytest.mark.parametrize(
    "body,helper,reason",
    [
        (f"if(gl_SubgroupInvocationID>0u){{{LOAD}}}", "", "gl_SubgroupInvocationID"),
        (f"if({LANE}==0u){{ discard; }} {LOAD}", "", LANE),
        (f"clip(float({LANE})); {LOAD}", "", LANE),
        (
            f"terminateLane(); {LOAD}",
            f"void terminateLane() {{ if({LANE}==0u) {{discard;}} }}",
            LANE,
        ),
        (
            f"bool b=({LANE}==0u) && doLoad();",
            f"bool doLoad() {{ {MATRIX} a; cooperative_matrix_load(a,input,8); return true; }}",
            LANE,
        ),
        (
            f"bool b=({LANE}!=0u) || doLoad();",
            f"bool doLoad() {{ {MATRIX} a; cooperative_matrix_load(a,input,8); return true; }}",
            LANE,
        ),
        (
            f"bool b={LANE}!=0u ? false : doLoad();",
            f"bool doLoad() {{ {MATRIX} a; cooperative_matrix_load(a,input,8); return true; }}",
            LANE,
        ),
        (
            f"if(enabled()){{{LOAD}}}",
            f"bool enabled(){{ return {LANE}>0u; }}",
            "enabled",
        ),
        (
            f"float whole=0.0; float rem=modf(float({LANE}),whole); if(whole>0.0){{{LOAD}}}",
            "",
            "modf",
        ),
        (
            f"uint n=1u; change(n); if(n==0u){{{LOAD}}}",
            f"void change(inout uint n){{ n={LANE}; }}",
            "change",
        ),
        (f"if (input[0] > 0.0) {{{LOAD}}}", "", "input"),
        (f"uint n=0u; while(n<3u){{ if({LANE}==0u) {{ ++n; }} {LOAD} }}", "", LANE),
    ],
)
def test_control_dependencies_and_termination(body, helper, reason):
    with pytest.raises(UnverifiedMatrixParticipation, match=reason) as error:
        _generate(_shader(body, helper))
    assert error.value.operation == "load"


def test_divergent_matrix_copy():
    with pytest.raises(UnverifiedMatrixParticipation, match=LANE) as error:
        _generate(_shader(f"{LOAD} {MATRIX} n; if ({LANE}==0u) {{ n=m; }}"))
    assert error.value.operation == "access"


def test_project_cannot_overwrite_a_different_profile(tmp_path):
    (tmp_path / "entry.cgl").write_text(_shader(LOAD), encoding="utf-8")
    config = ProjectConfig(
        root=tmp_path,
        include_patterns=("*.cgl",),
        targets=(PROFILE, "vulkan"),
        output_dir="out",
    )
    with pytest.raises(ValueError, match="one Vulkan profile"):
        translate_project(config, format_output=False)


def test_profile_provenance_survives_report_validation_and_checkpoint_resume(tmp_path):
    (tmp_path / "entry.cgl").write_text(_shader(LOAD), encoding="utf-8")
    config = ProjectConfig(
        root=tmp_path,
        include_patterns=("*.cgl",),
        targets=("vulkan",),
        output_dir="out",
    )
    checkpoint = tmp_path / "checkpoint.json"
    report = translate_project(config, targets=PROFILE, checkpoint_path=checkpoint)
    assert report.to_json()["summary"]["translatedCount"] == 1
    path = tmp_path / "report.json"
    report.write_json(path)
    verification = validate_project_report(path)
    assert verification["success"], verification
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["artifacts"][0]["provenance"]["targetProfile"] = "unknown"
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert not validate_project_report(path)["success"]
    saved = load_project_translation_checkpoint(checkpoint)
    recorder = ProjectTranslationCheckpointRecorder(
        checkpoint,
        saved["projectIdentity"],
        saved["plan"]["jobs"],
        started_at=saved["startedAt"],
        completed=saved["plan"]["completed"],
        initial_diagnostics=saved["diagnostics"][: saved["initialDiagnosticCount"]],
    )
    recorder.write_interrupted(None, RuntimeError("translation interrupted"))
    with pytest.raises(
        ProjectTranslationCheckpointError, match="project-identity-mismatch"
    ):
        translate_project(
            config, targets="vulkan", checkpoint_path=checkpoint, resume=True
        )
    resumed = translate_project(
        config, targets=PROFILE, checkpoint_path=checkpoint, resume=True
    )
    assert resumed.to_json()["artifacts"][0]["provenance"]["targetProfile"] == PROFILE


def test_project_keeps_native_matrix_operations_before_semantic_lowering(tmp_path):
    # A complete product also has a software implementation. Selecting a native
    # profile must keep the operation visible to the participation check.
    shader = """
    shader Product {
        compute {
            layout(local_size_x=32,local_size_y=1,local_size_z=1) in;
            layout(set=0,binding=0) buffer float* input;
            layout(set=0,binding=1) buffer float* output;
            void product(uint n) {
                CooperativeMatrix<float,8,8,subgroup> a;
                CooperativeMatrix<float,8,8,subgroup> b;
                CooperativeMatrix<float,8,8,subgroup> r;
                cooperative_matrix_load(a,input,8);
                cooperative_matrix_load(b,input+64,8);
                if(n==0u) {
                    r = cooperative_matrix_multiply(a,b);
                    cooperative_matrix_store(output,r,8);
                }
            }
            void main() { product(gl_SubgroupID); }
        }
    }
    """
    (tmp_path / "good.cgl").write_text(shader, encoding="utf-8")
    (tmp_path / "bad.cgl").write_text(
        shader.replace("gl_SubgroupID", LANE), encoding="utf-8"
    )
    config = ProjectConfig(
        root=tmp_path, include_patterns=("*.cgl",), targets=(PROFILE,), output_dir="out"
    )
    payload = translate_project(config, max_workers=2).to_json()
    assert payload["summary"]["translatedCount"] == 1, payload["diagnostics"]
    (diagnostic,) = payload["diagnostics"]
    assert diagnostic["details"]["cooperativeMatrix"]["operation"] == "multiply"
    assert diagnostic["details"]["cooperativeMatrix"]["controllingExpression"] == LANE
    assert not (tmp_path / "out/vulkan/bad.spvasm").exists()
    assembly = (tmp_path / "out/vulkan/good.spvasm").read_text(encoding="utf-8")
    assert assembly.count("OpCooperativeMatrixLoadKHR") == 2
    assert assembly.count("OpCooperativeMatrixMulAddKHR") == 1
    assert assembly.count("OpCooperativeMatrixStoreKHR") == 1
    _validate(tmp_path, assembly)
