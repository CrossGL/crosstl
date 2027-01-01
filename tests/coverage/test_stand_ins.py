"""Matrix cells whose source language no runtime here runs: the target's own probe of a construct stands in for it."""

from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import (
    execution,
    lowering,
    pairs,
    probes,
    publish,
    report,
    runner,
    storage_writes,
    validators,
)
from tools.coverage.model import PAIR, Feature, Param, Result, Signature, Type

from .construct_grammar import construct_feature

GLSL_SOURCE = "layout(std430) buffer B { float fin[]; }; void main() { fout = fin[0]; }"
PRESERVED = {"outcome": "preserved", "runtime": "vulkan-lavapipe"}
STRUCT = "struct-buffer-packing"


def stood_in(source, target="glsl", name=STRUCT, sources=(GLSL_SOURCE,) * 2):
    return Result(
        construct_feature(source, name),
        PAIR,
        "supported",
        sources=sources,
        into=target,
        reference=target,
    )


def judged(result, words=(1, 3), rebound=""):
    outputs = {
        "00000-native": np.array([1, 2], dtype=np.uint32),
        "00000-translated": np.array(words, dtype=np.uint32),
    }
    return execution._judge(
        result, PRESERVED, dict(PRESERVED), outputs, False, rebound, True, None, None, 0
    )


def test_only_a_source_without_a_runtime_beside_the_target_has_a_stand_in():
    for source in ("cuda", "hip", "metal", "mojo", "opencl"):
        assert execution.stands_in(source, "hlsl")
        assert execution.stands_in(source, "spirv")
        assert not execution.runs_pair(source, "hlsl")
        # Neither end of these runs on the Vulkan runtime.
        assert not execution.stands_in(source, "webgl")
        assert not execution.stands_in(source, "cuda")
    assert not execution.stands_in("glsl", "hlsl")


@pytest.mark.parametrize("language", ["cuda", "hip", "metal", "mojo", "opencl"])
@pytest.mark.parametrize("name", ["local-invocation-index", "num-subgroups-in-helper"])
def test_a_compute_builtin_reads_the_same_input_as_its_stand_in(language, name):
    feature = construct_feature(language, name)
    native = pairs.stand_in(feature, language, "glsl", construct_feature("glsl", name))
    source = probes.build(feature, language).source
    assert (
        execution.input_buffers(source) == execution.input_buffers(native) == ("fin",)
    )
    assert "fin[i] +" in source and "fin[i] +" in native


def test_a_construct_is_compared_with_the_target_s_own_probe_of_it():
    metal, hlsl = (
        construct_feature(language, STRUCT) for language in ("metal", "hlsl")
    )
    native = pairs.stand_in(metal, "metal", "hlsl", hlsl)
    assert "RWStructuredBuffer<Packed> outp" in native
    # The probes of a source that runs beside the target are compared with each other.
    assert pairs.stand_in(hlsl, "slang", "hlsl", hlsl) == ""
    assert pairs.stand_in(metal, "metal", "webgl", hlsl) == ""
    # OpenCL C's float3 takes 16 bytes, so its probe of the packed layout computes something else.
    opencl = construct_feature("opencl", STRUCT)
    assert pairs.stand_in(opencl, "opencl", "hlsl", hlsl) == ""
    plain = construct_feature("opencl", "struct-buffer")
    partner = construct_feature("hlsl", "struct-buffer")
    assert pairs.stand_in(plain, "opencl", "hlsl", partner)


@pytest.mark.parametrize(
    "name",
    [
        "sampled-texture",
        "texture-1d",
        "texture-1d-array",
        "texture-2d-array",
        "texture-3d",
        "texture-argument",
        "texture-in-helper",
    ],
)
def test_opencl_texture_probes_use_the_same_sampler_as_the_rust_stand_in(name):
    feature = construct_feature("opencl", name)
    probe = probes.build(feature, "opencl")
    native = pairs.stand_in(feature, "opencl", "rust", construct_feature("rust", name))
    translated = runner.translate(probe.source, probe.suffix, "rust", "opencl")
    # The Vulkan harness binds nearest filtering and repeat addressing. A fixed OpenCL sampler
    # would apply its own state instead, through explicit texel fetches in Rust output.
    for source in (native, translated):
        assert ": &Sampler" in source
        if name == "texture-1d-array":
            assert "OpSampledImage" in source
        else:
            assert ".sample_by_lod(" in source


@pytest.mark.parametrize("source", ("metal", "mojo", "opencl"))
@pytest.mark.parametrize("target", ("hlsl", "slang", "rust", "wgsl"))
def test_swizzle_stand_in_keeps_the_single_source_store(source, target):
    feature = construct_feature(source, "swizzle")
    partner = construct_feature(target, "swizzle")
    native = probes.build(partner, target).source
    reference = pairs.stand_in(feature, source, target, partner)
    assert "outp[i] = " in reference and "outp[i + " not in reference
    assert reference == probes.build(feature, target).source
    assert native.count("outp[i + ") == 3
    assert probes.build(partner, "crossgl").source.count("outp[i + ") == 3


@pytest.mark.parametrize("source", ("cuda", "hip", "metal", "mojo", "opencl"))
@pytest.mark.parametrize("target", ("hlsl", "slang", "rust", "wgsl"))
def test_vector_conditional_stand_in_preserves_the_original_selection(source, target):
    name = "vector-conditional"
    feature = construct_feature(source, name)
    partner = construct_feature(target, name)
    reference = pairs.stand_in(feature, source, target, partner)
    assert "outp[i] = " in reference and "outp[i] = 128.0;" not in reference
    assert reference == probes.build(feature, target).source
    for dialect in (target, "crossgl"):
        checked = probes.build(partner, dialect).source
        assert "r.x * 16.0 + r.y" in checked
        assert "outp[i] = 128.0;" in checked


@pytest.mark.parametrize("target", ("hlsl", "slang", "rust", "wgsl"))
def test_matrix_resize_stand_in_preserves_the_original_weighted_sum(target):
    feature = construct_feature("metal", "matrix-resize")
    partner = construct_feature(target, "matrix-resize")
    reference = pairs.stand_in(feature, "metal", target, partner)
    assert reference == probes.build(feature, target).source
    assert reference.count("outp[i] = ") == 1 and " * 262144.0;" in reference
    for dialect in (target, "crossgl"):
        checked = probes.build(partner, dialect).source
        assert " * 262144.0;" in checked
        assert checked.count("outp[i] = 262144.0;") == 4


@pytest.mark.parametrize("target", ("hlsl", "slang", "wgsl", "rust"))
def test_matrix_product_stand_ins_keep_the_original_multiply(target):
    names = ["matrix-product", "matrix-compound-assignment"]
    if target != "rust":
        names.append("vector-matrix-product")
    for name in names:
        feature = construct_feature("metal", name)
        partner = construct_feature(target, name)
        original = pairs.stand_in(feature, "metal", target, partner)
        assert original == probes.build(feature, target).source
        assert original.count("outp[i] = ") == 1
        if name == "matrix-compound-assignment":
            assert "v.y * 1048576.0;" in original
            for dialect in (target, "crossgl"):
                checked = probes.build(partner, dialect).source
                assert "v.y * 1048576.0;" in checked
                assert checked.index(" p = m;") < checked.index("m *= 2.0;")
                assert checked.index(" s = m;") < checked.index("m -= n;")
                assert "outp[i] = 16777216.0;" in checked
            continue
        assert "v.x + 2.0 * v.y" in original
        if name == "matrix-product":
            assert (
                "mul(mul(m, n)," if target in ("hlsl", "slang") else "(m * n) *"
            ) in original
        for dialect in (target, "crossgl"):
            checked = probes.build(partner, dialect).source
            assert "v.x + 2.0 * v.y" in checked and "outp[i] = 2048.0;" in checked


@pytest.mark.parametrize("target", ("hlsl", "slang", "wgsl", "rust"))
def test_array_stand_ins_keep_the_original_indexed_write(target):
    name = "vector-array"
    partner = construct_feature(target, name)
    for language in ("cuda", "hip", "metal", "mojo", "opencl"):
        feature = construct_feature(language, name)
        source = pairs.stand_in(feature, language, target, partner)
        assert source == probes.build(feature, target).source
        assert source.count("outp[i] = ") == 1 and "1024.0 + pts[j].y;" in source
    for dialect in (target, "crossgl"):
        checked = probes.build(partner, dialect).source
        assert checked.index("1024.0 + pts[j].y;") < checked.index(
            "outp[i] = 16777216.0;"
        )


@pytest.mark.parametrize("target", ("hlsl", "slang", "wgsl", "rust"))
def test_unary_stand_ins_keep_the_original_sum(target):
    name = "vector-unary-operators"
    partner = construct_feature(target, name)
    for language in ("metal", "mojo", "opencl"):
        feature = construct_feature(language, name)
        source = pairs.stand_in(feature, language, target, partner)
        assert source == probes.build(feature, target).source
        assert source.count("outp[i] = ") == 1 and "1048576.0" in source
    for dialect in (target, "crossgl"):
        checked = probes.build(partner, dialect).source
        assert checked.index("1048576.0") < checked.index("outp[i] = 16777216.0;")


@pytest.mark.parametrize("target", ("hlsl", "slang", "wgsl", "rust"))
def test_scalar_arithmetic_stand_ins_keep_the_original_sum(target):
    name = "vector-scalar-arithmetic"
    partner = construct_feature(target, name)
    for language in ("metal", "mojo", "opencl"):
        feature = construct_feature(language, name)
        source = pairs.stand_in(feature, language, target, partner)
        assert source == probes.build(feature, target).source
        assert source.count("outp[i] = ") == 1 and " + b.y * 0.5;" in source
    for dialect in (target, "crossgl"):
        checked = probes.build(partner, dialect).source
        assert " + b.y * 0.5;" in checked
        assert "outp[i] = 16777216.0;" in checked


@pytest.mark.parametrize("target", ("hlsl", "slang", "wgsl", "rust"))
def test_scalar_product_stand_ins_keep_the_original_sum(target):
    name = "vector-scalar-product"
    partner = construct_feature(target, name)
    for language in ("metal", "mojo", "opencl"):
        feature = construct_feature(language, name)
        source = pairs.stand_in(feature, language, target, partner)
        assert source == probes.build(feature, target).source
        assert source.count("outp[i] = ") == 1 and "w.x + w.y;" in source
    for dialect in (target, "crossgl"):
        checked = probes.build(partner, dialect).source
        assert "w.x + w.y;" in checked
        assert "outp[i] = 32.0;" in checked


@pytest.mark.parametrize("target", ("hlsl", "slang", "wgsl", "rust"))
def test_matrix_negation_stand_ins_keep_the_original_sum(target):
    name = "matrix-negation"
    original = construct_feature("metal", name)
    partner = construct_feature(target, name)
    source = pairs.stand_in(original, "metal", target, partner)
    assert source == probes.build(original, target).source
    assert source.count("outp[i] = ") == 1 and " * 65536.0;" in source
    for dialect in (target, "crossgl"):
        checked = probes.build(partner, dialect).source
        assert " * 65536.0;" in checked
        assert "outp[i] = 4194304.0;" in checked


def test_a_function_has_no_stand_in():
    # Two languages need not round a function alike.
    scalar = Type("float")
    signature = Signature(scalar, (Param(scalar),))
    metal, hlsl = (
        Feature(language, "function", "exp", signature, crossgl="exp")
        for language in ("metal", "hlsl")
    )
    assert pairs.stand_in(metal, "metal", "hlsl", hlsl) == ""


def test_a_diverging_translation_says_which_probe_it_was_compared_with():
    result = judged(stood_in("metal"))
    assert result.outcome == "wrong"
    first, *_, last = result.detail.splitlines()
    assert first == (
        "on vulkan-lavapipe as SPIR-V from glslangValidator, the translation "
        + execution.DIVERGED
    )
    assert last == (
        f"{execution.STAND_IN}, because no metal probe runs on this runtime."
    )
    same = judged(stood_in("metal"), words=(1, 2))
    assert (same.outcome, same.runtime) == ("supported", "vulkan-lavapipe")


def test_a_binding_the_source_does_not_state_is_not_wrong():
    # A CUDA kernel's parameters and constant variables have no binding numbers, a Metal kernel's do.
    slots = "Expected SPIR-V binding slots [0, 1], found [1, 2]"
    cuda = judged(stood_in("cuda"), rebound=slots)
    assert (cuda.outcome, cuda.runtime) == ("supported", "")
    assert execution.REBOUND in cuda.unrun and slots in cuda.unrun
    metal = judged(stood_in("metal"), rebound=slots)
    assert metal.outcome == "wrong"
    assert execution.REBOUND in metal.detail and execution.STAND_IN in metal.detail


def test_only_a_measured_view_with_an_explicit_format_can_contradict_the_host():
    result = replace(
        stood_in("opencl", name="unorm-storage-image"), storage_format="rgba8"
    )
    ran = dict(PRESERVED, execution={"status": "executed"}, storageSHA256="a" * 64)
    changed = {
        "outcome": "interface-changed",
        "message": (
            "Expected one 2D rgba8 storage image, found 1 2D rgba32f storage image"
        ),
        "storageFormatMismatch": "rgba8",
    }

    def check(row=result, native=ran, translated=changed):
        return execution._judge(
            row, native, translated, {}, False, "", True, None, None, 0
        )

    wrong = check()
    assert wrong.outcome == "wrong" and wrong.runtime == ran["runtime"]
    assert execution.REBOUND in wrong.detail and execution.STAND_IN in wrong.detail
    assert changed["message"] in wrong.detail
    for unmeasured in (
        check(replace(result, storage_format="")),
        check(replace(result, storage_format="r32f")),
        check(native=PRESERVED),
        check(native=dict(ran, storageSHA256="")),
        check(native=dict(ran, outcome="diverged")),
        check(native=dict(ran, execution={"status": "timeout"})),
        check(translated=dict(changed, storageFormatMismatch="")),
        check(
            translated={"outcome": "interface-changed", "message": changed["message"]}
        ),
    ):
        assert unmeasured.outcome == "supported" and not unmeasured.runtime
        assert unmeasured.unrun


@pytest.mark.parametrize(
    "language,name,offset",
    [
        ("cuda", "uniform-buffer", 1),
        ("cuda", "global-constant", 0),
        ("hip", "reserved-global-name", 2),
        ("opencl", "constant-expression", 4),
        ("opencl", "shared-sampler", 0),
        ("metal", "constant-array", 0),
    ],
)
def test_storage_parameters_follow_only_program_scope_constant_bindings(
    language, name, offset
):
    original = probes.build(construct_feature(language, name), language).source
    assert pairs._storage_offset(language, original) == offset


@pytest.mark.parametrize("compiled", [False, True])
def test_both_ends_run_under_direct3d_s_layout(monkeypatch, tmp_path, compiled):
    lowered = []

    def lower(language, source, entry, *, dx_layout, **options):
        lowered.append((language, dx_layout))
        if compiled and len(lowered) == 1:
            return "; SPIR-V", ""
        return "", "fatal error: generated SPIR-V is invalid\n" + "line\n" * 10

    monkeypatch.setattr(lowering, "lower", lower)
    _, skipped = execution._execute(
        "metal", [(0, stood_in("metal", "hlsl"))], {}, tmp_path, True
    )
    assert lowered == [("hlsl", True), ("hlsl", True)]
    if compiled:
        lines = skipped[0].splitlines()
        assert lines[0] == "dxc writes no SPIR-V for the translation"
        assert lines[1] == "fatal error: generated SPIR-V is invalid"
        assert len(lines) == execution._QUOTED_LINES + 2
        assert lines[-1] == f"{execution.STAND_IN}."
    else:
        assert skipped == {0: "dxc writes no SPIR-V for it"}


def test_a_stand_in_cell_runs_as_spirv_apart_from_the_target_s_row(monkeypatch):
    passes = []

    def run_pass(language, items, runtimes, root, workers, via_spirv):
        passes.append((language, root.name, via_spirv, len(items)))
        return {}, "", {}

    monkeypatch.setattr(execution, "_pass", run_pass)
    row = Result(
        construct_feature("glsl", STRUCT),
        "output",
        "supported",
        sources=(GLSL_SOURCE,) * 2,
    )
    compiled_only = replace(stood_in("metal"), sources=(), reference="")
    execution.run([stood_in("metal"), row, compiled_only])
    assert ("metal", "metal-to-glsl-spirv", True, 1) in passes
    assert ("glsl", "glsl", False, 1) in passes
    assert len([p for p in passes if p[0] == "metal"]) == 1


def test_a_stand_in_cell_in_which_nothing_ran_is_not_a_missing_runtime(monkeypatch):
    monkeypatch.setattr(lowering, "can_lower", lambda language: True)
    assert execution.idle([stood_in("cuda")]) == []


def test_the_report_and_the_cell_s_page_say_what_ran():
    ran = replace(stood_in("metal"), runtime="vulkan-lavapipe")
    data = report.build([ran], ["glsl"], [], execute=True, cells=[("metal", "glsl")])
    [cell] = data["pairs"]
    assert (cell["executes"], cell["executed"]) == (True, 1)
    page = publish.cell_markdown(cell, data)
    assert "The compute probes of its language constructs also ran on a runtime" in page
    assert "compared with GLSL's own" in page
    assert "1 on vulkan-lavapipe" in page
    assert cell["features"][0]["runtime"] == "vulkan-lavapipe"
    pending = {**cell, "executed": 0}
    assert "also ran" not in publish.cell_markdown(pending, data)
    [other] = report.build([], ["metal"], [], cells=[("cuda", "metal")])["pairs"]
    assert not other["executes"]


def _spirv_runtime():
    try:
        from tests.conformance import runner as harness

        selection = harness.select_runtimes("available", ["spirv"])
    except Exception:
        return False
    return any(available.available for _, available in selection.get("spirv", []))


@pytest.mark.parametrize("language", ["cuda", "hip"])
def test_only_the_quantized_surface_probe_requests_an_unsigned_byte_view(language):
    feature = construct_feature(language, "unorm-storage-image")
    assert "surf2Dwrite(make_uchar4(" in probes.build(feature, language).source
    assert storage_writes.surface_format(feature) == "rgba8ui"
    assert not storage_writes.surface_format(replace(feature, category="function"))
    assert not storage_writes.surface_format(replace(feature, language="opencl"))
    for name in ("storage-image", "integer-storage-image"):
        assert not storage_writes.surface_format(construct_feature(language, name))


@pytest.mark.skipif(
    not (validators.available("glsl") and lowering.can_lower("glsl")),
    reason="glslang or spirv-dis is not installed",
)
@pytest.mark.skipif(not _spirv_runtime(), reason="no Vulkan runtime")
@pytest.mark.parametrize("language", ["cuda", "hip"])
def test_surface_store_uses_raw_bytes_beside_the_normalized_reference(language):
    name = "unorm-storage-image"
    feature = construct_feature(language, name)
    result = pairs.run_pair(feature, language, "glsl", construct_feature("glsl", name))
    assert result.outcome == "supported" and result.reference == "glsl"
    assert result.storage_format == "rgba8ui"
    native, translated = result.sources
    assert "layout(rgba8," in native and "layout(rgba8ui," in translated

    def changed(before, after):
        assert before in translated
        return replace(result, sources=(native, translated.replace(before, after)))

    controls = [
        changed("255.0", "245.0"),
        changed("ivec2(0, 0)", "ivec2(1, 0)"),
        changed("outp[i] = 0.0", "outp[i] = 1.0"),
        changed("layout(rgba8ui,", "layout(rgba32ui,"),
    ]
    bad_reference = native.replace("vec4(fin[i])", "vec4(0.0)")
    assert bad_reference != native
    failed_reference = replace(
        controls[-1], sources=(bad_reference, controls[-1].sources[1])
    )
    (same, *faults, unknown, unmeasured), _ = execution.run(
        [result, *controls, replace(result, storage_format=""), failed_reference],
        workers=1,
    )
    assert same.outcome == "supported" and same.runtime, same.unrun
    for wrong in faults:
        assert wrong.outcome == "wrong" and wrong.runtime == same.runtime, wrong.unrun
        assert execution.STAND_IN in wrong.detail
    assert execution.REBOUND in faults[-1].detail and "rgba32ui" in faults[-1].detail
    assert unknown.outcome == "supported" and not unknown.runtime
    assert execution.REBOUND in unknown.unrun
    assert unmeasured.outcome == "supported" and not unmeasured.runtime
    assert unmeasured.unrun


@pytest.mark.skipif(
    not (validators.available("glsl") and lowering.can_lower("glsl")),
    reason="glslang or spirv-dis is not installed",
)
@pytest.mark.skipif(not _spirv_runtime(), reason="no Vulkan runtime")
@pytest.mark.parametrize(
    "name, view, other",
    [
        ("unorm-storage-image", "rgba8", "rgba32f"),
        ("integer-storage-image", "r32ui", "rgba32ui"),
    ],
)
def test_the_vulkan_comparison_keeps_an_explicit_opencl_image_view(name, view, other):
    result = pairs.run_pair(
        construct_feature("opencl", name),
        "opencl",
        "glsl",
        construct_feature("glsl", name),
    )
    assert result.outcome == "supported" and result.storage_format == view
    native, translated = result.sources
    changed = translated.replace(f"layout({view},", f"layout({other},")
    assert changed != translated
    mismatch = replace(result, sources=(native, changed))
    (same, wrong, unknown), _ = execution.run(
        [result, mismatch, replace(mismatch, storage_format="")], workers=1
    )
    assert same.outcome == "supported" and same.runtime, same.unrun
    assert wrong.outcome == "wrong" and wrong.runtime == same.runtime, wrong.unrun
    assert execution.STAND_IN in wrong.detail
    assert execution.REBOUND in wrong.detail and other in wrong.detail
    assert unknown.outcome == "supported" and not unknown.runtime
    assert execution.REBOUND in unknown.unrun


@pytest.mark.skipif(
    not (validators.available("glsl") and lowering.can_lower("glsl")),
    reason="glslang or spirv-dis is not installed",
)
@pytest.mark.skipif(not _spirv_runtime(), reason="no Vulkan runtime")
@pytest.mark.parametrize(
    "language,name,offset",
    [
        ("cuda", "uniform-buffer", 1),
        ("hip", "reserved-global-name", 2),
        ("opencl", "constant-expression", 4),
    ],
)
def test_kernel_constants_do_not_change_the_stand_in_or_mask_a_bad_binding(
    language, name, offset
):
    result = pairs.run_pair(
        construct_feature(language, name),
        language,
        "glsl",
        construct_feature("glsl", name),
    )
    assert result.outcome == "supported" and result.storage_offset == offset
    reference, translated = result.sources
    binding = f"binding = {offset + len(execution.input_buffers(reference))})"
    assert translated.count(binding) == translated.count("outp[i] = ") == 1
    moved = translated.replace(binding, "binding = 9)")
    changed = translated.replace("outp[i] = ", "outp[i] = 1.0 + ")
    cases = [
        replace(result, sources=(reference, text))
        for text in (translated, moved, changed)
    ]
    (same, rebound, diverged), _ = execution.run(cases, workers=1)
    assert same.outcome == "supported" and same.runtime, same.unrun
    assert rebound.outcome == "supported" and not rebound.runtime
    assert execution.REBOUND in rebound.unrun
    assert diverged.outcome == "wrong" and diverged.runtime
    assert (
        execution.DIVERGED in diverged.detail and execution.STAND_IN in diverged.detail
    )


@pytest.mark.skipif(
    not (validators.available("glsl") and lowering.can_lower("glsl")),
    reason="glslang or spirv-dis is not installed",
)
@pytest.mark.skipif(not _spirv_runtime(), reason="no Vulkan runtime")
@pytest.mark.parametrize(
    ("language", "name", "before", "after"),
    [
        ("metal", STRUCT, "  float b;", "  float pad;\n  float b;"),
        ("mojo", "local-invocation-index", "outp[i] = ", "outp[i] = 1.0 + "),
    ],
)
def test_a_translation_to_glsl_writes_what_glsl_s_own_probe_writes(
    language, name, before, after
):
    source = construct_feature(language, name)
    glsl = construct_feature("glsl", name)
    result = pairs.run_pair(source, language, "glsl", glsl)
    assert (result.outcome, result.reference) == ("supported", "glsl"), result.detail
    native, translated = result.sources
    # Both a different member offset and an off-by-one index compile.
    assert translated.count(before) == 1
    other = replace(result, sources=(native, translated.replace(before, after)))
    (same, diverged), _ = execution.run([result, other], workers=1)
    assert same.outcome == "supported" and same.runtime, same.unrun
    assert diverged.outcome == "wrong"
    assert (
        execution.DIVERGED in diverged.detail and execution.STAND_IN in diverged.detail
    )


@pytest.mark.parametrize("name", ["subgroup-size", "subgroup-size-in-helper"])
def test_cuda_numeric_warp_size_uses_a_fixed_width(name):
    cuda = construct_feature("cuda", name)
    source = probes.build(cuda, "cuda").source
    assert source.count("warpSize") == 1
    if name.endswith("-in-helper"):
        assert "return float(warpSize);" in source
        assert "outp[i] = fin[i] + builtin_value();" in source
    else:
        assert "outp[i] = fin[i] + float(warpSize);" in source
    glsl = construct_feature("glsl", name)
    reference = pairs.stand_in(cuda, "cuda", "glsl", glsl)
    assert "outp[i] = fin[i] + 32.0;" in reference
    hip = construct_feature("hip", name)
    assert "gl_SubgroupSize" in pairs.stand_in(hip, "hip", "glsl", glsl)


@pytest.mark.parametrize(
    "name", ["subgroup-id", "subgroup-invocation-id", "num-subgroups"]
)
@pytest.mark.parametrize("language", ["cuda", "opencl"])
def test_grouping_probes_keep_their_target_builtins(name, language):
    for probe in (name, f"{name}-in-helper"):
        feature = construct_feature(language, probe)
        glsl = construct_feature("glsl", probe)
        assert (
            pairs.stand_in(feature, language, "glsl", glsl)
            == probes.build(glsl, "glsl").source
        )


@pytest.mark.skipif(not _spirv_runtime(), reason="no Vulkan runtime")
@pytest.mark.parametrize("target", ["glsl", "hlsl"])
@pytest.mark.parametrize("name", ["subgroup-size", "subgroup-size-in-helper"])
def test_cuda_warp_size_checks_the_width_and_input_on_vulkan(target, name):
    if not (validators.available(target) and lowering.can_lower(target)):
        pytest.skip(f"{target} SPIR-V compiler or spirv-dis is not installed")
    cuda = construct_feature("cuda", name)
    partner = construct_feature(target, name)
    result = pairs.run_pair(cuda, "cuda", target, partner)
    assert (result.outcome, result.reference) == ("supported", target), result.detail
    native, translated = result.sources

    def changed(before, after):
        assert translated.count(before) == 1
        return replace(result, sources=(native, translated.replace(before, after)))

    checks = [result, changed("float(32)", "float(31)"), changed("fin[i]", "0.0")]
    (same, width, load), _ = execution.run(checks, workers=1)
    assert same.outcome == "supported" and same.runtime, same.unrun
    for broken in (width, load):
        assert broken.outcome == "wrong", broken.unrun
        assert execution.DIVERGED in broken.detail


@pytest.mark.parametrize("name", ["subgroup-size", "subgroup-size-in-helper"])
def test_opencl_size_counts_the_work_items_in_the_required_group(name, monkeypatch):
    opencl = construct_feature("opencl", name)
    glsl = construct_feature("glsl", name)
    probe = probes.build(opencl, "opencl")
    assert probe.source.count("get_sub_group_size()") == 1
    assert "reqd_work_group_size(1, 1, 1)" in probe.source
    if name.endswith("-in-helper"):
        assert "return (float)get_sub_group_size();" in probe.source
        assert "outp[i] = fin[i] + builtin_value();" in probe.source
    else:
        assert "outp[i] = fin[i] + (float)get_sub_group_size();" in probe.source
    reference = pairs.stand_in(opencl, "opencl", "glsl", glsl)
    assert "outp[i] = fin[i] + 1.0;" in reference
    assert "gl_SubgroupSize" not in reference
    assert "one work-item" in judged(stood_in("opencl", name=name)).detail

    # A larger workgroup can span several subgroups of device-dependent width.
    larger = replace(
        probe, source=probe.source.replace("size(1, 1, 1)", "size(8, 1, 1)")
    )
    monkeypatch.setattr(probes, "build", lambda *args: larger)
    assert not pairs.stand_in(opencl, "opencl", "glsl", glsl)


@pytest.mark.skipif(not _spirv_runtime(), reason="no Vulkan runtime")
@pytest.mark.parametrize("target", ["glsl", "hlsl"])
@pytest.mark.parametrize("name", ["subgroup-size", "subgroup-size-in-helper"])
def test_opencl_subgroup_size_checks_the_width_and_load_on_vulkan(target, name):
    if not (validators.available(target) and lowering.can_lower(target)):
        pytest.skip(f"{target} SPIR-V compiler or spirv-dis is not installed")
    opencl = construct_feature("opencl", name)
    result = pairs.run_pair(opencl, "opencl", target, construct_feature(target, name))
    assert (result.outcome, result.reference) == ("supported", target), result.detail
    native, translated = result.sources

    def changed(before, after):
        assert translated.count(before) == 1
        return replace(result, sources=(native, translated.replace(before, after)))

    checks = [result, changed("min(", "1u + min("), changed("fin[i]", "0.0")]
    (same, width, load), _ = execution.run(checks, workers=1)
    assert same.outcome == "supported" and same.runtime, same.unrun
    for broken in (width, load):
        assert broken.outcome == "wrong", broken.unrun
        assert execution.DIVERGED in broken.detail
        assert "one work-item" in broken.detail
