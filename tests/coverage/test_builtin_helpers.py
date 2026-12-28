"""The probes that read a compute built-in in a helper function (:mod:`tools.coverage.templates.builtin_helpers`)."""

import pytest

from tools.coverage import constructs, crossgl, execution, probes, templates
from tools.coverage.templates.base import ABSENT, Template
from tools.coverage.templates.builtin_helpers import BUILTINS, NAMES, builtin_probes

from .construct_grammar import GRAMMAR, construct_feature


def test_every_compute_built_in_has_a_helper_probe_with_its_anchor():
    universe = {c.name: c for c in constructs.universe(GRAMMAR)}
    for builtin in BUILTINS:
        helper = universe[f"{builtin}-in-helper"]
        assert helper.category == "compute"
        assert helper.anchors == ("OpFunctionCall", *universe[builtin].anchors)


@pytest.mark.parametrize(
    ("language", "name"),
    [
        (language, name)
        for language, table in templates.TEMPLATES.items()
        for name in (*BUILTINS, *NAMES)
        if name in table and table[name] is not ABSENT
    ],
)
def test_direct_and_helper_probes_read_the_same_input_as_crossgl(language, name):
    feature = construct_feature(language, name)
    for dialect in (language, "crossgl"):
        source = probes.build(feature, dialect).source
        assert execution.input_buffers(source) == ("fin",), dialect
        assert "outp[i] = fin[i] + " in source, dialect


def test_the_crossgl_probe_reads_the_built_in_in_the_helper():
    template = crossgl.CONSTRUCTS["workgroup-size-in-helper"]
    assert template.body == "outp[i] = fin[i] + builtin_value();"
    assert template.declarations == (
        "float builtin_value() {\n    return float(gl_WorkGroupSize.x);\n}"
    )


@pytest.mark.parametrize(
    ("language", "name", "helper", "body"),
    [
        (
            "metal",
            "workgroup-size-in-helper",
            "float builtin_value(uint3 size) {\n    return float(size.x);\n}",
            "outp[i] = fin[i] + builtin_value(size);",
        ),
        (
            "hlsl",
            "local-invocation-id-in-helper",
            "float builtin_value(uint3 lid) {\n    return float(lid.x);\n}",
            "outp[i] = fin[i] + builtin_value(lid);",
        ),
        (
            "wgsl",
            "subgroup-size-in-helper",
            "fn builtin_value(width: u32) -> f32 {\n    return f32(width);\n}",
            "outp[i] = fin[i] + builtin_value(width);",
        ),
        (
            "rust",
            "workgroup-id-in-helper",
            "fn builtin_value(group: UVec3) -> f32 {\n    group.x as f32\n}",
            "outp[i] = fin[i] + builtin_value(group);",
        ),
        (
            "cuda",
            "workgroup-size-in-helper",
            "__device__ float builtin_value() {\n    return float(blockDim.x);\n}",
            "outp[i] = fin[i] + builtin_value();",
        ),
        (
            "mojo",
            "workgroup-id-in-helper",
            "def builtin_value() -> Float32:\n    return Float32(block_idx.x)",
            "outp[i] = fin[i] + builtin_value()",
        ),
    ],
)
def test_an_entry_parameter_is_passed_to_the_helper(language, name, helper, body):
    template = templates.TEMPLATES[language][name]
    assert (template.declarations, template.body) == (helper, body)
    # The kernel keeps the parameter its built-in's probe declares, and the prelude that probe needs.
    builtin = templates.TEMPLATES[language][name.removesuffix("-in-helper")]
    assert (template.params, template.prelude) == (builtin.params, builtin.prelude)


def test_the_statements_before_the_store_move_into_the_helper():
    cuda = templates.TEMPLATES["cuda"]["subgroup-id-in-helper"]
    assert cuda.declarations.splitlines()[1].strip().startswith("uint index = ")
    assert cuda.body == "outp[i] = fin[i] + builtin_value();"


def test_a_built_in_the_language_lacks_has_no_helper_probe():
    for language in ("hlsl", "wgsl", "rust"):
        assert templates.TEMPLATES[language]["workgroup-size-in-helper"] is ABSENT
    assert all(templates.TEMPLATES["webgl"][name] is ABSENT for name in NAMES)
    names = {f.name for f in constructs.features("hlsl", GRAMMAR)}
    assert "local-invocation-id-in-helper" in names
    assert "workgroup-size-in-helper" not in names


def test_a_built_in_without_a_probe_yet_has_no_helper_probe_yet():
    assert builtin_probes({}, "glsl") == {}


def test_only_a_probe_that_stores_one_value_has_a_helper():
    with pytest.raises(ValueError, match="stores one value"):
        builtin_probes({"workgroup-id": Template("outp[0] = 1.0;")}, "glsl")


def test_the_helper_probe_is_a_kernel_of_its_language():
    probe = probes.build(
        construct_feature("metal", "workgroup-size-in-helper"), "metal"
    )
    assert "float builtin_value(uint3 size) {" in probe.source
    assert "uint3 size [[threads_per_threadgroup]]" in probe.source
    assert "outp[i] = fin[i] + builtin_value(size);" in probe.source
