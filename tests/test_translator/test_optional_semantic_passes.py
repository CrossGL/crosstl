"""The initial vocabulary can rule out a resource pass, including on a shader with no resources."""

import pytest

from crosstl.translator import parse
from crosstl.translator.codegen.texture_residency import (
    TextureResidencyUnsupportedError,
)
from crosstl.translator.semantics import RuleReport
from crosstl.translator.semantics.hit_objects import HitObjectUnsupportedError
from crosstl.translator.semantics.implicit_lod import ImplicitLodStageUnsupportedError
from crosstl.translator.semantics.passes import resources, stages
from crosstl.translator.semantics.program_words import program_words
from crosstl.translator.semantics.texture_operands import TextureOperandUnsupportedError
from crosstl.translator.semantics.written_stage_inputs import copy_written_stage_inputs


def _stage(kind, body):
    return parse(f"shader Test {{ {kind} {{ @stage_entry void run() {{ {body} }} }} }}")


def test_numeric_kernel_skips_unrelated_resource_and_hit_object_scans(monkeypatch):
    def unrelated(*args):
        pytest.fail("ran an unrelated semantic pass")

    for module, names in [
        (stages, ["split_hit_object_declarations", "lower_hit_objects"]),
        (
            resources,
            [
                "check_texture_operands",
                "legalize_implicit_lod",
                "refuse_texture_lod_clamp",
                "refuse_texture_residency",
            ],
        ),
    ]:
        for name in names:
            monkeypatch.setattr(module, name, unrelated)
    program = _stage("compute", "int result = 5;")
    report = RuleReport("cgl", "opengl", words=program_words(program))
    stages.run(program, report)
    resources.run(program, report)


@pytest.mark.parametrize("read_words", [True, False])
@pytest.mark.parametrize(
    "group, target, stage, body, error",
    [
        (
            resources,
            "opengl",
            "vertex",
            "float x = dFdx(1.0);",
            ImplicitLodStageUnsupportedError,
        ),
        (
            resources,
            "opengl",
            "vertex",
            "float x = fwidth(1.0);",
            ImplicitLodStageUnsupportedError,
        ),
        (
            resources,
            "wgsl",
            "compute",
            "textureSamplePosition(x, 0);",
            TextureOperandUnsupportedError,
        ),
        (
            resources,
            "opengl",
            "compute",
            "textureResidency();",
            TextureResidencyUnsupportedError,
        ),
        (
            stages,
            "opengl",
            "compute",
            "dx::MaybeReorderThread(1u);",
            HitObjectUnsupportedError,
        ),
    ],
)
def test_an_operation_alone_still_requires_its_diagnostic(
    group, target, stage, body, error, read_words
):
    program = _stage(stage, body)
    report = RuleReport(
        "cgl", target, words=program_words(program) if read_words else None
    )
    with pytest.raises(error):
        group.run(program, report)


def test_stage_local_output_parameters_do_not_leak_to_the_other_stages():
    program = parse("""shader Inputs {
        void update(int x) {}
        @compute void first(int value) { update(value); }
        @compute void second(int value) { update(value); }
        compute {
            void change(inout int x) { ++x; }
            @stage_entry void writer(int value) { change(value); }
        }
        compute {
            void change(int x) {}
            @stage_entry void reader(int value) { change(value); }
        }
    }""")
    copy_written_stage_inputs(program, "opengl")
    writer, reader = program.stages.values()
    assert writer.entry_point.body.statements[0].name == "value_copy"
    assert len(reader.entry_point.body.statements) == 1
    assert {
        f.name: len(f.body.statements) for f in program.functions if f.name != "update"
    } == {"first": 1, "second": 1}
