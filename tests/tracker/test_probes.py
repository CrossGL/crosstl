"""A missing verdict can be investigated independently of translation defects."""

import shlex
from collections import Counter
from dataclasses import replace

import pytest

from tests.coverage.issue_cases import backend_row, coverage_report, feature_entry
from tools.coverage import report
from tools.coverage.model import Feature, Result
from tools.tracker import coverage_revisions, engine, text
from tools.tracker.model import Issue, items_of
from tools.tracker.sources import probes

REJECTED = "the probe itself is rejected: unsupported intrinsic"
INVALID = "on vulkan-lavapipe, its native probe did not run (invalid)\ninvalid layout"
MISSING = "slangc or spirv-dis is not installed"
COUNTER = "native counter probe failed the host check: computes different results from the native probe\n"
IMAGE = "native image probe failed the host check: computes different results from the native probe\n"
SHARED = "native shared probe failed the host check: computes different results from the native probe\n"
PIXELS = "native fragment pixels differ from the expected framebuffer"
VERTICES = "native vertex feedback differs from the expected values"
GEOMETRY = "native geometry feedback differs from the expected values"
TESSELLATION = (
    "native tessellation evaluation feedback differs from the expected values"
)


def _row(*features, language="rust", direction="output"):
    row = backend_row(language, direction, list(features))
    runtimes = Counter(
        name.strip()
        for feature in features
        for name in feature.get("runtime", "").split(",")
        if name.strip()
    )
    linked = [f["linked"] for f in features if f.get("linked")]
    return {
        **row,
        "executes": True,
        "executions": dict(runtimes),
        "executed": sum(bool(f.get("runtime")) for f in features),
        "linker": ", ".join(sorted(set(linked))),
        "linked": len(linked),
    }


def _untested(name, reason=REJECTED):
    return feature_entry(name, "untested", detail=reason)


def _supported(name, **fields):
    return {**feature_entry(name, "supported"), **fields}


def _rows(*rows):
    return probes.rows(coverage_report(*rows), "o/r")


def _issue(finding):
    return Issue(1, finding.key, "open", finding.title, finding.body, finding.labels)


def _plan(scan, issue):
    actions, waiting = engine.plan([scan], [issue])
    assert not waiting
    return actions


def test_unscored_rows_and_unmeasured_ir_share_one_validator_issue():
    output = _row(_untested("sqrt"))
    source = _row(_untested("sqrt"), direction="input")
    ir = _row(
        {**_untested("root"), "members": ["rust/sqrt"]},
        language="crossgl",
        direction="ir",
    )
    assert output["score"] is None
    scan = _rows(output, ir, source)
    (finding,) = scan.findings
    assert finding.key == "probe/rust/validator"
    assert finding.weight == 2
    assert "backend:crossgl" in finding.labels
    assert "backend:rust" in finding.labels
    assert items_of(finding.body) == {
        "rust/input/function/sqrt",
        "rust/output/function/sqrt",
    }
    assert "--backend rust --direction input --feature sqrt" in finding.body
    assert scan.findings == _rows(source, ir, output).findings
    assert _plan(scan, _issue(finding)) == []
    assert _plan(_rows(_row(_supported("sqrt"))), _issue(finding)) == []
    (close,) = _plan(
        _rows(_row(_supported("sqrt")), _row(_supported("sqrt"), direction="input")),
        _issue(finding),
    )
    assert close.kind == "close"


def test_known_exclusions_and_translation_failures_do_not_create_probe_issues():
    row = _row(
        _untested(
            "reserved",
            "reserved by the GLSL.std.450 specification, not a valid instruction",
        ),
        _untested("modf", "alternative encoding of Modf, chosen by the compiler"),
        _supported(
            "clock",
            unrun=[
                "on vulkan-lavapipe, it reads a clock or a ray query, which no second run repeats"
            ],
        ),
        _supported("mesh", unrun=["llvmpipe's OpenGL has no mesh stage"]),
        _supported(
            "half", unrun=["on vulkan-lavapipe, its SPIR-V declares a 16-bit float"]
        ),
        feature_entry("bad", "wrong", detail=REJECTED),
        feature_entry("refused", "refused", detail=REJECTED),
    )
    assert _rows(row).findings == []


def test_unbuilt_parameter_probes_group_with_validation_and_their_ir_members():
    from tools.coverage.dialect import Dialect, ProbeError
    from tools.coverage.model import Type

    def missing(name, parameter):
        with pytest.raises(ProbeError) as error:
            Dialect().type(Type("uint", opaque=parameter))
        return _untested(name, str(error.value))

    output = _row(
        missing("async_work_group_copy", "event_t"),
        missing("reserve_write_pipe", "write_only pipe int"),
        missing("to_global", "__global int *"),
        missing("get_kernel_work_group_size", "void (^block)(void)"),
        language="opencl",
    )
    ir = _row(
        {**_untested("operation"), "members": ["opencl/async_work_group_copy"]},
        language="crossgl",
        direction="ir",
    )
    scan = _rows(output, ir)
    (finding,) = scan.findings
    assert finding.key == "probe/opencl/validator" and finding.weight == 4
    assert "backend:crossgl" in finding.labels
    assert "backend:opencl" in finding.labels
    assert (
        "--backend opencl --direction output --feature async_work_group_copy"
        in finding.body
    )
    assert "tools/coverage/dialect.py" in finding.body
    issue = _issue(finding)
    assert _plan(scan, issue) == []
    names = [f["name"] for f in output["features"]]
    checked = [_supported(name) for name in names]
    assert (
        _plan(_rows(_row(*checked, language="opencl", direction="input")), issue) == []
    )
    assert _plan(_rows(_row(*checked[:-1], language="opencl")), issue) == []
    mixed = _row(*checked[:-1], _untested(names[-1]), language="opencl")
    (edit,) = _plan(_rows(mixed), issue)
    assert edit.kind == "edit" and edit.key == issue.key
    assert items_of(edit.body) == {f"opencl/output/function/{names[-1]}"}
    (close,) = _plan(_rows(_row(*checked, language="opencl")), issue)
    assert close.kind == "close"


def test_construction_reports_require_an_explicit_untested_parameter_type():
    message = "no probe for parameters of type atomic_int"
    row = _row(
        _untested("missing-type", "no probe for parameters of type "),
        _untested("truncated", message + "\ncompiler output"),
        _untested("quoted", "unsupported device: " + message),
        _untested("not-applicable", "no probe for this stage"),
        feature_entry("declined", "refused", detail=message),
        feature_entry("broken", "wrong", detail=message),
    )
    assert _rows(row).findings == []
    resource = _row(_untested("image_load", message), _untested("compiler"))
    (finding,) = _rows(resource).findings
    assert finding.key == "probe/rust/validator" and finding.weight == 2
    assert "backend:crossgl" not in finding.labels


def test_native_execution_requires_the_same_probe_and_device_even_after_compilation():
    first = _supported("abs", runtime="d3d12-warp", unrun=[INVALID, INVALID])
    second = _supported("cos", unrun=[INVALID])
    scan = _rows(_row(first, second, language="hlsl"))
    (finding,) = scan.findings
    assert finding.key == "probe/hlsl/runtime/vulkan-lavapipe"
    assert (
        finding.weight == 2 and "--execute --runtimes vulkan-lavapipe" in finding.body
    )
    issue = _issue(finding)
    for partial in (
        _rows(),
        _rows(_row(_supported("abs"), language="hlsl")),
        _rows(_row(_supported("abs", runtime="d3d12-warp"), language="hlsl")),
    ):
        assert _plan(partial, issue) == []
    (update,) = _plan(_rows(_row(first, language="hlsl")), issue)
    assert update.kind == "edit"
    assert items_of(update.body) == items_of(issue.body)
    fixed = _row(
        _supported("abs", runtime="d3d12-warp, vulkan-lavapipe"),
        _supported("cos", runtime="vulkan-lavapipe"),
        language="hlsl",
    )
    (close,) = _plan(_rows(fixed), issue)
    assert close.kind == "close"


def test_alternate_slang_compilers_explain_an_unmeasured_vulkan_probe(tmp_path):
    def result(name, target):
        feature = Feature("slang", "function", name, None, target=target)
        return Result(feature, "input", "supported", validator="slangc", unrun=INVALID)

    cuda = result("cudaBlockIdx", "cuda")
    hlsl = result("InterlockedCompareExchangeFloatBitwise", "hlsl")
    entries = [report._verdict(r) for r in (cuda, hlsl)]
    assert [f["validation_target"] for f in entries] == ["cuda", "hlsl"]
    for other in (
        result("abs", ""),
        replace(cuda, into="hlsl"),
        replace(cuda, outcome="untested"),
        replace(cuda, validator=""),
    ):
        assert "validation_target" not in report._verdict(other)

    def row(*features):
        return {
            **_row(*features, language="slang", direction="input"),
            "validator": "slangc",
        }

    data = coverage_report(row(*entries))
    for name, contents in report.site(data).items():
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(contents)
    scan = probes.rows(report.load(tmp_path / "coverage.json"), "o/r")
    (finding,) = scan.findings
    assert finding.key == "probe/slang/runtime/vulkan-lavapipe"
    assert "checked as HLSL by dxc" in finding.body
    assert "checked as CUDA by nvcc" in finding.body
    assert finding.weight == 2
    issue = _issue(finding)
    assert not _plan(scan, issue)
    legacy = [{k: v for k, v in f.items() if k != "validation_target"} for f in entries]
    (old,) = _rows(row(*legacy)).findings
    assert items_of(old.body) == items_of(finding.body)
    for target in (None, [], "unknown", "cuda\nuntrusted"):
        (unrelated,) = _rows(row(dict(entries[0], validation_target=target))).findings
        assert "checked as" not in unrelated.body and "untrusted" not in unrelated.body
    (mismatch,) = _rows(row(dict(entries[0], validator="other"))).findings
    assert "checked as" not in mismatch.body
    assert not _plan(_rows(row(_supported(cuda.feature.name))), issue)
    measured = [dict(f, unrun=[], runtime="vulkan-lavapipe") for f in entries]
    (close,) = _plan(_rows(row(*measured)), issue)
    assert close.kind == "close"


def test_runtime_array_layout_failures_wait_for_exact_readbacks():
    device = "vulkan-lavapipe"
    name = "RuntimeArray::index"
    problem = (
        f"on {device}, its native probe did not run (harness-error)\n"
        "Unexpected Vulkan interface: storage binding 0 must be a runtime array of u32 with byte stride four"
    )
    failed = _row(_supported(name, unrun=[problem]), direction="input")
    (finding,) = _rows(failed).findings
    assert finding.key == "probe/rust/runtime/vulkan-lavapipe"
    assert "storage binding 0" in finding.body
    issue = _issue(finding)
    passed = _supported(name, runtime=device)
    assert _plan(_rows(failed), issue) == []
    assert _plan(_rows(_row(passed, direction="output")), issue) == []
    assert _plan(_rows(_row(_supported(name), direction="input")), issue) == []
    (close,) = _plan(_rows(_row(passed, direction="input")), issue)
    assert close.kind == "close"


def test_linking_and_execution_on_one_device_give_distinct_verdicts():
    device = "opengl-llvmpipe"
    failure = f"on {device}, its native probe is rejected by the OpenGL driver"
    (finding,) = _rows(_row(_supported("x", unrun=[failure]), language="glsl")).findings
    issue = _issue(finding)
    assert "/linked/" in issue.key
    run = _row(_supported("x", runtime=device), language="glsl")
    assert _plan(_rows(run), issue) == []
    linked = _row(_supported("x", linked=device), language="glsl")
    assert _plan(_rows(linked), issue)[0].kind == "close"


def test_setup_and_driver_failures_retain_reproduction_and_first_diagnostic():
    row = _row(
        _untested(
            "x", "needs the OptiX SDK headers, which the CUDA toolkit does not include"
        ),
        _supported("y", unrun=["on vulkan-lavapipe, slangc writes no SPIR-V for it"]),
        _supported(
            "z",
            unrun=["on vulkan-lavapipe, the translation did not run (harness-error)"],
        ),
        language="slang",
    )
    runtime, validator = _rows(row).findings
    assert runtime.weight == 2 and "priority:medium" in runtime.labels
    assert "no SPIR-V" in runtime.body
    assert "OptiX" in validator.body
    assert _rows(_row(_untested("x", "dxc is not installed"))).findings


@pytest.mark.parametrize(
    "language,device,name,reason",
    [
        (
            "wgsl",
            "webgpu-vulkan",
            "shared-memory",
            "invalid native readback at lane 63",
        ),
        ("wgsl", "webgpu-vulkan", "subgroupElect", "invalid native readback"),
        (
            "gles",
            "opengles-llvmpipe",
            "addition",
            "its native probe leaves output lanes unwritten",
        ),
        (
            "gles",
            "opengles-llvmpipe",
            "addition",
            "its native probe did not produce a valid readback",
        ),
        ("gles", "opengles-llvmpipe", "addition", "the harness recorded no readback"),
        (
            "opencl",
            "opencl-pocl",
            "addition",
            "native probe did not produce a complete bounded output",
        ),
        (
            "opencl",
            "opencl-pocl",
            "addition",
            "native probe changed an input or a guard",
        ),
        ("opencl", "opencl-pocl", "addition", "native probe interrupted"),
        (
            "opencl",
            "opencl-pocl",
            "short-circuit-logic",
            "native conditional writes differ from the expected pattern",
        ),
        (
            "gles",
            "opengles-llvmpipe",
            "short-circuit-logic",
            "native conditional writes differ from the expected pattern",
        ),
    ],
)
def test_direct_readbacks_need_the_original_device_and_directions(
    language, device, name, reason
):
    link = {"linked": device} if language == "gles" else {}
    failed = _supported(name, unrun=[f"on {device}, {reason}"], **link)

    def rows(feature):
        return [
            _row(feature, language=language, direction=d) for d in ("input", "output")
        ]

    scan = _rows(*rows(failed))
    (finding,) = scan.findings
    assert finding.key == f"probe/{language}/runtime/{device}"
    assert finding.weight == 2
    assert reason in finding.body and f"--execute --runtimes {device}" in finding.body
    for damaged in ({"executes": False}, {"executed": -1}, {"executed": True}):
        assert not _rows(rows(failed)[0] | damaged).findings
    if link:
        assert not _rows(rows(failed)[0] | {"linked": 0}).findings
    issue = _issue(finding)
    assert _plan(scan, issue) == []
    assert _plan(_rows(*rows(_supported(name, **link))), issue) == []
    assert _plan(_rows(*rows(_supported(name, runtime="another", **link))), issue) == []
    restored = rows(_supported(name, runtime=device, **link))
    assert _plan(_rows(restored[0]), issue) == []
    assert _plan(_rows(*restored), issue)[0].kind == "close"


@pytest.mark.parametrize(
    "language,group,device,module",
    [
        ("hlsl", "intrinsics", "d3d12-warp", "signed DXIL from dxc"),
        ("hlsl", "intrinsics", "vulkan-lavapipe", "SPIR-V from dxc"),
        ("slang", "hlsl", "vulkan-lavapipe", "SPIR-V from slangc"),
        ("rust", "arch", "vulkan-lavapipe", "SPIR-V from rust-gpu"),
    ],
)
@pytest.mark.parametrize("role", ["its native probe", "the translation"])
def test_unverified_memory_fence_needs_an_attempted_row_and_the_original_profile(
    language, group, device, module, role
):
    def row(feature):
        return _row(feature, language=language)

    name = "device_memory_barrier" if language == "rust" else "DeviceMemoryBarrier"
    reason = f"on {device}, {role} lacks verified {name} ordering before the store in {module}"
    passed = _supported(name, group=group)
    missing = passed | {"unrun": [reason]}
    scan = _rows(row(missing))
    (finding,) = scan.findings
    assert finding.key == f"probe/{language}/runtime/{device}"
    assert reason in finding.body and f"--execute --runtimes {device}" in finding.body
    for damaged in ({"executes": False}, {"executed": True}, {"executed": -1}):
        assert not _rows(row(missing) | damaged).findings
    for changed in (
        {"group": "other"},
        {"category": "resource"},
        {"name": "other"},
        {"runtime": device},
        {"unrun": [reason.replace(module, "unidentified")]},
        {"unrun": [reason.replace(device, "other")]},
    ):
        assert not _rows(row(missing | changed)).findings
    issue = _issue(finding)
    for feature in (missing, passed, passed | {"runtime": "other"}):
        assert _plan(_rows(row(feature)), issue) == []
    (action,) = _plan(_rows(row(passed | {"runtime": device})), issue)
    assert action.kind == "close"


@pytest.mark.parametrize(
    "language,device,message",
    [
        ("opencl", "opencl-pocl", "no PoCL CPU device with a compiler"),
        ("opencl", "opencl-pocl", "no result from the OpenCL worker"),
        ("opencl", "opencl-pocl", "native probe failed: unsupported extension"),
        ("wgsl", "webgpu-vulkan", "Dawn is unavailable"),
        ("wgsl", "webgpu-vulkan", "invalid native readback at lane unknown"),
        (
            "gles",
            "opengles-llvmpipe",
            "the translation needs a different dispatch or resources",
        ),
        ("gles", "opengles-llvmpipe", "its native probe leaves output lanes unwritten"),
        (
            "opencl",
            "opencl-pocl",
            "native probe did not produce a complete bounded output",
        ),
        ("opencl", "other", "native probe changed an input or a guard"),
        ("wgsl", "opencl-pocl", "native probe interrupted"),
    ],
)
def test_missing_hosts_and_legacy_conditional_skips_leave_no_readback_issue(
    language, device, message
):
    feature = _supported(
        "short-circuit-logic",
        linked=device if language == "gles" else "",
        unrun=[f"on {device}, {message}"],
    )
    assert not _rows(_row(feature, language=language)).findings


@pytest.mark.parametrize(
    "name,group",
    [
        ("atom_add", "atomic"),
        ("atom_cmpxchg", "atomic"),
        ("atomic_cmpxchg", "atomic"),
        ("atomic_load", "c11-atomic"),
        ("atomic_compare_exchange_strong", "c11-atomic"),
    ],
)
def test_pocl_reports_only_checked_native_atomic_updates(name, group):
    device = "opencl-pocl"
    reason = f"on {device}, native atomic update did not produce the expected changes"
    failed = _supported(name, group=group, unrun=[reason])

    def scan(**changes):
        return _rows(_row(failed | changes, language="opencl"))

    (finding,) = scan().findings
    assert finding.key == "probe/opencl/runtime/opencl-pocl"
    assert reason in finding.body
    assert not _matrix(_runtime_cell("opencl", failed)).findings
    assert not scan(group="unknown").findings
    assert not scan(category="resource").findings
    assert not scan(name="atomic_compare_exchange_weak").findings
    assert not scan(unrun=[reason.replace(device, "vulkan-lavapipe")]).findings
    assert not scan(runtime=device).findings
    issue = _issue(finding)
    layout = scan(
        unrun=[f"on {device}, cannot verify the signed atomic layout: unsupported"]
    )
    assert not layout.findings and not _plan(layout, issue)
    assert _plan(scan(unrun=[], runtime=device), issue)[0].kind == "close"


@pytest.mark.parametrize(
    "name,group,unchecked,reason",
    [
        (
            "modf",
            "math",
            "mod",
            "native OpenCL math results differ from the expected pair\n"
            "Native word 9 is 0x00000000, expected -0 within 0.",
        ),
        (
            "remquo",
            "math",
            "remainder",
            "native OpenCL math results differ from the expected pair\n"
            "Native word 1 is 0x00000000, expected 2 within 0.",
        ),
        (
            "as_float",
            "as-type",
            "as_half",
            "native as_type result differs from the original word\n"
            "Native word 1 is 0x00000000, expected 0x00800000.",
        ),
        (
            "as_char",
            "as-type",
            "as_short",
            "native as_type result differs from the original word\n"
            "Native word 23 is 0x00000080, expected 0xffffff80.",
        ),
        (
            "convert_char_sat_rte",
            "explicit-conversions",
            "convert_long_sat_rte",
            "native conversion differs from the expected integer words",
        ),
        (
            "convert_long_sat_rte",
            "explicit-conversions",
            "convert_int_sat_rte",
            "native 64-bit OpenCL result differs from the expected words\n"
            "Native word 1 is 0x00000100, expected 0x00000000.",
        ),
        (
            "upsample",
            "integer",
            "mul_hi",
            "native 64-bit OpenCL result differs from the expected words",
        ),
        (
            "mul_hi",
            "integer",
            "upsample",
            "native signed integer result differs from the expected word",
        ),
        (
            "dot_acc_sat_4x8packed_su_int",
            "cl_khr_integer_dot_product",
            "dot_acc_sat",
            "native packed byte dot product differs from the expected word",
        ),
        (
            "isunordered",
            "relational",
            "vector_mask",
            "native relational result differs from the expected word",
        ),
        (
            "work_group_reduce_max",
            "work-group",
            "work_group_barrier",
            "native work-item or workgroup result differs from the host grid",
        ),
        (
            "convert_float_rtp",
            "explicit-conversions",
            "convert_double_rtp",
            "native signed integer conversion differs from the expected binary32 words",
        ),
        (
            "round",
            "math",
            "floor",
            "native rounded value differs from the expected binary32 word\n"
            "Native word 66 is 0x00000000, expected 0x3f800000.",
        ),
        (
            "rint",
            "math",
            "trunc",
            "native rounded value differs from the expected binary32 word",
        ),
        (
            "get_global_linear_id",
            "work-item",
            "get_num_sub_groups",
            "native work-item or workgroup result differs from the host grid",
        ),
        (
            "sub_group_shuffle_xor",
            "cl_khr_subgroup_shuffle",
            "sub_group_reduce_add",
            "native subgroup result differs from the verified lane layout",
        ),
        (
            "vstoren",
            "vector-data-load-and-store",
            "vstore_halfn",
            "native vector result differs from the expected words\n"
            "Native word 3 is 0x3f800000, expected 0x40000000.",
        ),
        (
            "shuffle2",
            "miscellaneous-vector",
            "shuffle4",
            "native vector result differs from the expected words",
        ),
        (
            "cross",
            "geometric",
            "dot",
            "native vector result differs from the expected words",
        ),
        (
            "as_double",
            "as-type",
            "as_half",
            "native binary64 result differs from the expected words\n"
            "Native word 1 is 0x00000001, expected 0x00000000.",
        ),
        (
            "convert_double_rte",
            "explicit-conversions",
            "convert_float_rte",
            "native binary64 result differs from the expected words",
        ),
        (
            "get_image_dim",
            "image-read-and-write",
            "get_image_num_samples",
            "native image query differs from the host descriptor\n"
            "Native word 255 is 0x00000004, expected 0x00000005.",
        ),
        (
            "write_imageui",
            "image-read-and-write",
            "write_imageh",
            "native OpenCL image results differ from the expected texels\n"
            "Native word 88 is 0x80000011, expected 0x80000010. Image texel (9, 1), channel R.",
        ),
    ],
)
def test_pocl_reference_only_recovers_on_checked_device(name, group, unchecked, reason):
    device = "opencl-pocl"
    message = f"on {device}, {reason}"
    failed = _supported(name, group=group, unrun=[message])

    def scan(**changes):
        return _rows(_row(failed | changes, language="opencl"))

    (finding,) = scan().findings
    assert finding.key == "probe/opencl/runtime/opencl-pocl"
    assert message in finding.body
    assert not _matrix(_runtime_cell("opencl", failed)).findings
    assert not scan(name=unchecked).findings
    assert not scan(group="integer" if group == "as-type" else "as-type").findings
    assert not scan(category="operator").findings
    assert not scan(unrun=[message.replace(device, "vulkan-lavapipe")]).findings
    assert not scan(runtime=device).findings
    issue = _issue(finding)
    assert not _plan(scan(), issue)
    assert not _plan(scan(unrun=[]), issue)
    assert not _plan(scan(unrun=[], runtime="vulkan-lavapipe"), issue)
    unavailable = scan(
        unrun=[
            f"on {device}, cannot verify a single PoCL subgroup with consecutive lane IDs"
        ]
    )
    assert not unavailable.findings and not _plan(unavailable, issue)
    assert _plan(scan(unrun=[], runtime=device), issue)[0].kind == "close"


@pytest.mark.parametrize(
    "name,category,group",
    [
        (
            "invocation-id-in-helper",
            "compute",
            "OpFunctionCall BuiltIn.GlobalInvocationId",
        ),
        ("buffer-in-helper", "resource", "OpFunctionCall StorageClass.StorageBuffer"),
        (
            "local-invocation-id-in-helper",
            "compute",
            "OpFunctionCall BuiltIn.LocalInvocationId",
        ),
        (
            "local-invocation-index-in-helper",
            "compute",
            "OpFunctionCall BuiltIn.LocalInvocationIndex",
        ),
        ("workgroup-id-in-helper", "compute", "OpFunctionCall BuiltIn.WorkgroupId"),
        ("workgroup-size-in-helper", "compute", "OpFunctionCall BuiltIn.WorkgroupSize"),
        ("num-workgroups-in-helper", "compute", "OpFunctionCall BuiltIn.NumWorkgroups"),
        ("local-invocation-id", "compute", "BuiltIn.LocalInvocationId"),
        ("local-invocation-index", "compute", "BuiltIn.LocalInvocationIndex"),
        ("workgroup-id", "compute", "BuiltIn.WorkgroupId"),
        ("workgroup-size", "compute", "BuiltIn.WorkgroupSize"),
        ("num-workgroups", "compute", "BuiltIn.NumWorkgroups"),
        (
            "buffer-element-argument",
            "resource",
            "OpFunctionCall OpAccessChain StorageClass.StorageBuffer",
        ),
        ("shared-memory", "compute", "StorageClass.Workgroup OpControlBarrier"),
        (
            "shared-memory-in-helper",
            "compute",
            "OpFunctionCall StorageClass.Workgroup OpControlBarrier",
        ),
        ("barrier-in-loop", "compute", "OpLoopMerge OpControlBarrier"),
        (
            "shared-vector-array",
            "compute",
            "StorageClass.Workgroup OpTypeVector OpControlBarrier",
        ),
        (
            "shared-struct-array",
            "compute",
            "StorageClass.Workgroup OpTypeStruct OpControlBarrier",
        ),
        (
            "shared-2d-array",
            "compute",
            "StorageClass.Workgroup OpTypeArray OpControlBarrier",
        ),
        (
            "read-only-buffer",
            "resource",
            "StorageClass.StorageBuffer Decoration.NonWritable",
        ),
        (
            "vector-buffer",
            "resource",
            "StorageClass.StorageBuffer OpTypeVector Decoration.ArrayStride",
        ),
        (
            "struct-buffer",
            "resource",
            "StorageClass.StorageBuffer OpTypeStruct Decoration.Offset",
        ),
        (
            "struct-buffer-copy",
            "resource",
            "StorageClass.StorageBuffer OpTypeStruct OpCompositeExtract",
        ),
        (
            "nested-struct-buffer",
            "resource",
            "StorageClass.StorageBuffer OpTypeStruct Decoration.Offset",
        ),
        (
            "struct-array-buffer",
            "resource",
            "StorageClass.StorageBuffer OpTypeArray Decoration.ArrayStride",
        ),
    ],
)
def test_pocl_helper_mismatch_requires_the_direct_profile_and_device(
    name, category, group
):
    device = "opencl-pocl"
    label = "workgroup" if group.startswith("BuiltIn.") else "helper"
    if group.endswith("OpControlBarrier"):
        label = "shared-memory"
    elif group.startswith("StorageClass.StorageBuffer "):
        label = "storage-buffer"
    reason = f"on {device}, native OpenCL {label} result differs from the expected output\nNative word 1 is 0x00000000, expected 0x41400000."
    failed = _supported(name, category=category, group=group, unrun=[reason])

    def scan(**changes):
        return _rows(
            *(
                _row(failed | changes, language="opencl", direction=d)
                for d in ("input", "output")
            )
        )

    (finding,) = scan().findings
    assert finding.key == "probe/opencl/runtime/opencl-pocl" and finding.weight == 2
    assert reason in finding.body
    issue = _issue(finding)
    assert not _plan(scan(), issue)
    assert not _matrix(_runtime_cell("opencl", failed)).findings
    for other in {"helper", "workgroup", "shared-memory", "storage-buffer"} - {label}:
        assert not scan(
            unrun=[reason.replace(f" {label} result", f" {other} result")]
        ).findings
    assert not scan(category="function").findings
    assert not scan(group="other").findings
    assert not scan(unrun=[reason.replace(device, "vulkan-lavapipe")]).findings
    assert not scan(runtime=device).findings
    assert not _plan(scan(unrun=[]), issue)
    assert not _plan(scan(unrun=[], runtime="vulkan-lavapipe"), issue)
    partial = _rows(
        _row(
            failed | {"runtime": device, "unrun": []},
            language="opencl",
            direction="input",
        ),
        _row(failed | {"unrun": []}, language="opencl", direction="output"),
    )
    assert all(action.kind != "close" for action in _plan(partial, issue))
    assert _plan(scan(unrun=[], runtime=device), issue)[0].kind == "close"


def _matrix(*cells):
    return probes.matrix(
        coverage_report() | {"matrix": {"commit": "m"}, "pairs": cells}, "o/r"
    )


def _cell(target, *features):
    return {"target": target, "source": "spirv", "features": features}


def _runtime_cell(target, *features, source="spirv"):
    row = _row(*features)
    return {
        **_cell(target, *features),
        "source": source,
        "executes": True,
        "executed": row["executed"],
        "executions": row["executions"],
    }


def test_only_confirmed_buffer_load_reference_failures_belong_to_hlsl():
    host = "vulkan-lavapipe"
    failed = f"on {host}, its native probe diverged from the expected output\nnative Buffer.Load lane 0, texel 11, component 0: expected 0x3ee00000, observed 0x40440000"
    target = f"on {host}, the translation did not run (harness-error)\nTranslation not dispatched: unexpected Buffer.Load storage layout at binding 4"

    def observed(reason="", *, other="wgsl", name="Buffer.Load", **fields):
        feature = _supported(
            name, category="method", unrun=[reason] if reason else [], **fields
        )
        return _matrix(_runtime_cell(other, feature, source="hlsl"))

    (finding,) = observed(failed).findings
    assert finding.key == f"pair-check/hlsl/runtime/{host}"
    assert items_of(finding.body) == {f"runtime/{host}/hlsl/wgsl/method/Buffer.Load"}
    issue = _issue(finding)
    assert not _plan(observed(failed), issue)
    assert not _plan(observed(), issue)
    assert not _plan(observed(runtime="d3d12-warp"), issue)
    assert not _plan(observed(runtime=host, other="rust"), issue)
    assert _plan(observed(runtime=host), issue)[0].kind == "close"
    assert observed(target).findings[0].key == f"pair-check/wgsl/runtime/{host}"
    assert (
        observed(failed, name="RWBuffer.Load").findings[0].key
        == f"pair-check/wgsl/runtime/{host}"
    )
    assert (
        observed(failed, other="rust").findings[0].key
        == f"pair-check/rust/runtime/{host}"
    )


def test_typed_reads_share_only_the_same_native_shader_and_payload():
    host = "vulkan-lavapipe"
    name = "RWBuffer.Load"
    failure = (
        f"on {host}, its native probe diverged from the expected output\n"
        f"the native {name} wrote 0x40800000 at word 19, expected 0x40600000 "
        f"(indexed RGBA32F texels and untouched padding, reference {'a' * 64})"
    )

    def failed(reason):
        return _supported(name, category="method", unrun=[reason])

    def cell(target, feature):
        return _runtime_cell(target, feature, source="hlsl")

    targets = ("gles", "glsl", "rust")
    failed_cells = [cell(target, failed(failure)) for target in targets]
    initial = _matrix(*failed_cells)
    (finding,) = initial.findings
    assert finding.key == f"pair-check/hlsl/runtime/{host}"
    assert items_of(finding.body) == {
        f"runtime/{host}/hlsl/{target}/method/{name}" for target in targets
    }
    issue = _issue(finding)
    assert not _plan(initial, issue)
    good = _supported(name, category="method", runtime=host)
    success = [cell(target, good) for target in targets]
    (edit,) = _plan(_matrix(*success[:2], failed_cells[2]), issue)
    assert edit.kind == "edit" and edit.key == finding.key
    assert items_of(edit.body) == {f"runtime/{host}/hlsl/rust/method/{name}"}
    assert not _plan(_matrix(*success[:2]), issue)
    assert _plan(_matrix(*success), issue)[0].kind == "close"

    diagnosed = set()
    probes.rows(
        coverage_report(_row(failed(failure), language="hlsl")),
        "o/r",
        diagnosed=diagnosed,
    )

    def blocked(reason):
        report = coverage_report() | {"pairs": [cell("rust", failed(reason))]}
        return probes.matrix(report, "o/r", diagnosed=diagnosed).findings

    assert not blocked(failure)
    other = failure.replace("a" * 64, "b" * 64)
    assert blocked(other)[0].key == finding.key
    conflict = _matrix(failed_cells[0], cell("rust", failed(other)))
    assert {f.key for f in conflict.findings} == {
        f"pair-check/{target}/runtime/{host}" for target in ("gles", "rust")
    }
    for reason in (
        failure.replace("a" * 64, "unknown"),
        failure.replace("0x40800000", "0x40600000"),
        failure.replace("word 19", "word 256"),
        failure.replace("word 19", "word 1024").replace("0x40600000", "0xa5a5a5a5"),
        f"on {host}, the translation did not run (harness-error)\nTranslation not dispatched: expected typed resource",
    ):
        assert blocked(reason)[0].key == f"pair-check/rust/runtime/{host}"


def test_get_dimensions_needs_the_same_native_module_and_buffers_to_share_a_diagnosis():
    host = "vulkan-lavapipe"
    name = "RWStructuredBuffer.GetDimensions"
    failed = (
        f"on {host}, its native probe diverged from the expected output\n"
        f"the native {name} wrote 0x00000005 at word 1, expected 0x00000004 "
        f"(buffer dimensions, reference {'a' * 64})"
    )

    def feature(reason):
        return _supported(name, category="method", unrun=[reason])

    def observe(direct, paired):
        diagnosed = set()
        probes.rows(
            coverage_report(_row(feature(direct), language="hlsl")),
            "o/r",
            diagnosed=diagnosed,
        )
        cell = _runtime_cell("wgsl", feature(paired), source="hlsl")
        return probes.matrix(
            coverage_report() | {"pairs": [cell]}, "o/r", diagnosed=diagnosed
        )

    assert not observe(failed, failed).findings
    changed = failed.replace("a" * 64, "b" * 64)
    scan = observe(failed, changed)
    (finding,) = scan.findings
    assert finding.key == f"pair-check/hlsl/runtime/{host}"
    assert items_of(finding.body) == {f"runtime/{host}/hlsl/wgsl/method/{name}"}
    issue = _issue(finding)
    assert not _plan(scan, issue)

    def measured(runtime):
        return _matrix(
            _runtime_cell(
                "wgsl",
                _supported(name, category="method", runtime=runtime),
                source="hlsl",
            )
        )

    assert not _plan(measured("d3d12-warp"), issue)
    assert _plan(measured(host), issue)[0].kind == "close"
    for missing in (
        failed.replace("a" * 64, "missing"),
        failed.replace("word 1", "word 2"),
        failed.replace("0x00000005", "0x00000004"),
        failed.replace("0x00000004", "0x00000008"),
        f"on {host}, its native probe changed an input or the output guard",
    ):
        assert observe(missing, missing).findings[0].key == finding.key
    target = f"on {host}, the translation did not run (harness-error)\nTranslation not dispatched: missing buffer"
    assert observe(failed, target).findings[0].key == f"pair-check/wgsl/runtime/{host}"


def test_unverified_typed_address_sweep_does_not_claim_either_pass_or_native_failure():
    host = "vulkan-lavapipe"
    reason = f"on {host}, the translation did not run with all 64 texel indices\nexpected a single RGBA32F texel buffer at binding 8"
    pending = _supported("RWBuffer.Load", category="method", unrun=[reason])
    (direct,) = _rows(_row(pending, language="hlsl")).findings
    assert direct.key == f"probe/hlsl/runtime/{host}"

    def check(feature):
        return _matrix(_runtime_cell("gles", feature, source="hlsl"))

    (pair,) = check(pending).findings
    assert pair.key == f"pair-check/gles/runtime/{host}"
    issue = _issue(pair)
    assert not _plan(check(pending), issue)
    assert not check(pending | {"name": "Buffer.Load"}).findings
    assert not check(pending | {"category": "function"}).findings
    assert not check(pending | {"unrun": [reason.partition("\n")[0]]}).findings
    clear = pending | {"unrun": [], "runtime": host}
    assert not _plan(check(clear | {"runtime": "d3d12-warp"}), issue)
    assert _plan(check(clear), issue)[0].kind == "close"


def test_desktop_sampler_reference_needs_both_draws_to_recover():
    from tools.coverage import execution, opengl_sampler_pairs

    host = opengl_sampler_pairs.RUNTIME
    failure = opengl_sampler_pairs.comparison(
        [
            {
                "wrong": (
                    f"{execution.DIVERGED}\nGradient draw 1, pixel (2, 4), channel 3 differs."
                )
            }
        ]
    )
    failed = _supported(
        "textureProjOffset",
        group="texture-functions",
        linked=host,
        unrun=[f"on {host}, {failure['unrun']}"],
    )
    linked = failed | {"unrun": []}
    passed = linked | {"runtime": host}

    def scan(native, output):
        return _rows(
            _row(native, language="glsl", direction="input"),
            _row(output, language="glsl"),
        )

    both = scan(failed, failed)
    (finding,) = both.findings
    assert finding.key == f"probe/glsl/runtime/{host}"
    assert items_of(finding.body) == {
        f"runtime/{host}/glsl/{side}/function/textureProjOffset"
        for side in ("input", "output")
    }
    issue = _issue(finding)
    assert not _plan(both, issue)
    assert not _plan(scan(passed, linked), issue)
    assert not _plan(scan(passed, passed | {"runtime": "vulkan-lavapipe"}), issue)
    (closed,) = _plan(scan(passed, passed), issue)
    assert closed.kind == "close"


def test_a_failed_native_mat4_keeps_all_six_target_measurements_together():
    host = "vulkan-lavapipe"
    targets = ("gles", "glsl", "hlsl", "slang", "spirv", "wgsl")
    reason = (
        f"on {host}, its native probe diverged from the expected output\n"
        "the native Mat4::abs wrote 0xbf800000 at word 15, expected 0x3f800000 (all four columns)"
    )
    failed = _supported("Mat4::abs", unrun=[reason])

    def scan(*features):
        return _matrix(
            *(_runtime_cell(t, f, source="rust") for t, f in zip(targets, features))
        )

    report = scan(*([failed] * len(targets)))
    (finding,) = report.findings
    assert finding.key == f"pair-check/rust/runtime/{host}"
    assert items_of(finding.body) == {
        f"runtime/{host}/rust/{target}/function/Mat4::abs" for target in targets
    }
    issue = _issue(finding)
    assert not _plan(report, issue)
    ok = _supported("Mat4::abs", runtime=host)
    measured = [ok] * (len(targets) - 1)
    assert not _plan(scan(*measured), issue)
    assert not _plan(scan(*measured, _supported("Mat4::abs")), issue)
    assert not _plan(
        scan(*measured, _supported("Mat4::abs", runtime="d3d12-warp")), issue
    )
    (closed,) = _plan(scan(*measured, ok), issue)
    assert closed.kind == "close"

    for feature in (
        failed | {"category": "construct"},
        failed | {"name": "Mat4::inverse"},
        failed | {"unrun": [reason.replace(host, "d3d12-warp")]},
        failed | {
            "unrun": [
                f"on {host}, its native probe changed an input or the output guard"
            ]
        },
        failed | {
            "unrun": [
                f"on {host}, the translation did not run (invalid)\ninvalid layout"
            ]
        },
    ):
        (other,) = scan(feature).findings
        assert other.key.startswith("pair-check/gles/runtime/")


def test_one_slang_reference_failure_keeps_every_affected_matrix_route():
    host = "vulkan-lavapipe"
    targets = ("gles", "glsl", "hlsl", "rust")
    compiler = "slangc (HLSL) then dxc"
    reason = (
        f"on {host}, its native probe diverged from the expected output\n"
        f"the native dst via {compiler} wrote 0x00000000 at word 255, expected 0x3f800000"
    )
    missing = _supported("dst", reference_compiler=compiler, unrun=[reason])

    def scan(*features):
        return _matrix(
            *(
                _runtime_cell(target, feature, source="slang")
                for target, feature in zip(targets, features)
            )
        )

    failed = scan(*([missing] * 4))
    (finding,) = failed.findings
    assert finding.key == f"pair-check/slang/runtime/{host}"
    assert items_of(finding.body) == {
        f"runtime/{host}/slang/{target}/function/dst" for target in targets
    }
    assert compiler in finding.body and "native reference shader ran" in finding.body
    issue = _issue(finding)
    assert not _plan(failed, issue)
    passed = _supported("dst", reference_compiler=compiler, runtime=host)
    legacy = _supported("dst", unrun=[f"on {host}, slangc writes no SPIR-V for it"])
    assert not _plan(scan(legacy, legacy, legacy, legacy), issue)
    assert not _plan(scan(passed, passed, passed), issue)
    assert not _plan(scan(passed, passed, passed, legacy), issue)
    (closed,) = _plan(scan(*([passed] * 4)), issue)
    assert closed.kind == "close"

    # Older records and distinct target failures retain their original checker.
    for feature in (
        _supported("dst", unrun=[reason]),
        missing | {"reference_compiler": "slangc"},
        missing | {"name": "dot"},
        missing | {
            "unrun": [
                f"on {host}, the translation did not run (invalid)\ninvalid layout"
            ]
        },
    ):
        (other,) = scan(feature).findings
        assert other.key == f"pair-check/gles/runtime/{host}"


@pytest.mark.parametrize(
    "category,name,reason",
    [
        (
            "function",
            "atomicAdd",
            "native atomic update differs from the expected words",
        ),
        (
            "function",
            "atomicCompSwap",
            "native atomic return differs from the expected words",
        ),
        (
            "compute",
            "atomic-compare-exchange",
            "native shared atomic results differ from the expected values",
        ),
        (
            "compute",
            "barrier-in-loop",
            SHARED + "The results differ from the other lane's shared values.",
        ),
        (
            "compute",
            "shared-2d-array",
            "native shared probe failed the host check: writes outside its output buffer or into its input buffer",
        ),
        ("stage", "fragment", PIXELS),
        ("graphics", "front-facing", PIXELS),
        ("graphics", "conservative-depth", "native fragment tree lacks depth_greater"),
        (
            "graphics",
            "invariant-position",
            "native vertex tree lacks invariant gl_Position",
        ),
        ("control-flow", "discard", PIXELS),
        ("stage", "vertex", VERTICES),
        ("graphics", "vertex-index", VERTICES),
        ("graphics", "instance-index", VERTICES),
        ("graphics", "point-size", VERTICES),
        ("graphics", "clip-distance", VERTICES),
        ("graphics", "cull-distance", VERTICES),
        ("stage", "geometry", GEOMETRY),
        ("graphics", "geometry-input-lines", GEOMETRY),
        ("graphics", "geometry-input-triangles", GEOMETRY),
        ("graphics", "geometry-input-lines-adjacency", GEOMETRY),
        ("graphics", "geometry-input-triangles-adjacency", GEOMETRY),
        ("graphics", "geometry-output-line-strip", GEOMETRY),
        ("graphics", "geometry-output-triangle-strip", GEOMETRY),
        ("graphics", "geometry-invocations", GEOMETRY),
        ("stage", "tessellation-evaluation", TESSELLATION),
        ("graphics", "tessellation-domain-quads", TESSELLATION),
        ("graphics", "tessellation-domain-isolines", TESSELLATION),
        ("graphics", "tessellation-level-input", TESSELLATION),
        ("graphics", "tessellation-patch-input", TESSELLATION),
        ("graphics", "tessellation-point-mode", TESSELLATION),
        ("graphics", "tessellation-spacing-fractional-even", TESSELLATION),
        ("graphics", "tessellation-spacing-fractional-odd", TESSELLATION),
        ("graphics", "tessellation-winding-cw", TESSELLATION),
        (
            "function",
            "atomicCounter",
            "its native probe has an invalid layout: expected one atomic counter at binding and offset zero",
        ),
        (
            "function",
            "atomicCounterIncrement",
            "native counter probe failed the host check: writes outside its output buffer or into its input buffer",
        ),
        (
            "function",
            "atomicCounterIncrement",
            COUNTER
            + "From 4294967295 the returned word and counter are (4294967295, 4294967295), expected (4294967295, 0).",
        ),
        (
            "function",
            "atomicCounterDecrement",
            COUNTER
            + "From 0 the returned word and counter are (0, 4294967295), expected (4294967295, 4294967295).",
        ),
        (
            "resource",
            "uniform-buffer",
            "native probe did not respond to the uniform inputs",
        ),
        (
            "resource",
            "uniform-bool",
            "its native probe has an invalid layout: expected one uniform block at binding 3",
        ),
        (
            "resource",
            "uniform-buffer",
            "its native probe has an invalid layout: unexpected uniform block size of 80 bytes",
        ),
        (
            "function",
            "textureSize",
            "native probe did not reflect the supplied texture data or dimensions",
        ),
        (
            "resource",
            "sampled-texture",
            "its native probe has an invalid layout: unexpected sampler type, array length or texture unit",
        ),
        (
            "resource",
            "array-of-images",
            "its native probe has an invalid layout: expected 2 r32f image(s) at unit 4",
        ),
        (
            "function",
            "imageAtomicAdd",
            IMAGE + "The returned words differ from the previous image contents.",
        ),
        (
            "function",
            "imageLoad",
            "its native probe has an invalid layout: expected 1 rgba32f image(s) at unit 8",
        ),
        (
            "function",
            "imageLoad",
            IMAGE + "The returned RGBA words differ from the supplied image.",
        ),
        (
            "function",
            "imageSize",
            IMAGE + "The returned dimensions differ from the supplied image extent.",
        ),
        ("function", "imageStore", IMAGE + "Expected a zero output word."),
        (
            "function",
            "imageStore",
            IMAGE
            + "Image texel (1, 2) in image 0 is [-32.5 -35.5 -34.5 -33.5], expected [-35.5 -34.5 -33.5 -32.5].",
        ),
        (
            "function",
            "imageSize",
            "native image probe failed the host check: writes outside its output buffer or into its input buffer",
        ),
        (
            "resource",
            "storage-image",
            "native image probe failed the host check: computes different results from the native probe\n"
            "Image texel (0, 0) in image 0 is [0. 0. 0. 0.], expected [-2.25 -2.25 -2.25 -2.25].",
        ),
        (
            "resource",
            "read-write-image",
            "native image probe failed the host check: writes outside its output buffer or into its input buffer",
        ),
    ],
)
def test_gles_host_checks_require_the_matching_linked_reference(category, name, reason):
    device = "opengles-llvmpipe"
    message = f"on {device}, {reason}"
    failed = _supported(
        name, category=category, linked=device, unrun=[message, message]
    )

    def scan(**changes):
        return _rows(_row(failed | changes, language="gles"))

    (finding,) = scan().findings
    assert finding.key == f"probe/gles/runtime/{device}"
    assert finding.weight == 1 and reason in finding.body
    assert not _matrix(_runtime_cell("gles", failed)).findings
    assert not scan(name="sqrt").findings
    assert not scan(category="operator").findings
    assert not scan(linked="").findings
    assert not scan(runtime=device).findings
    assert not scan(unrun=[message.replace(device, "vulkan-lavapipe")]).findings
    issue = _issue(finding)
    assert _plan(scan(), issue) == []
    assert _plan(scan(unrun=[]), issue) == []
    assert _plan(scan(unrun=[], runtime=device), issue)[0].kind == "close"


@pytest.mark.parametrize(
    "name,reason",
    [
        ("uniform-buffer", "its native probe has an invalid layout: unknown"),
        ("uniform-buffer", "the translation needs a different dispatch or resources"),
        ("storage-image", "missing ES image context or input buffers"),
        ("storage-image", "native image probe failed the host check: device lost"),
        (
            "storage-image",
            "native image probe failed the host check: computes different results from the native probe",
        ),
        ("storage-image", "native probe did not respond to the uniform inputs"),
    ],
)
def test_skips_and_incomplete_gles_host_checks_are_not_diagnoses(name, reason):
    device = "opengles-llvmpipe"
    feature = _supported(
        name, category="resource", linked=device, unrun=[f"on {device}, {reason}"]
    )
    assert not _rows(_row(feature, language="gles")).findings


@pytest.mark.parametrize(
    "reason",
    [
        "the translation needs a different dispatch or resources",
        SHARED,
        SHARED + "The results differ from the other lane",
        SHARED + "Expected a zero output word.",
        "native shared atomic results differ from the expected values",
    ],
)
def test_unverified_shared_memory_exchanges_are_not_diagnoses(reason):
    device = "opengles-llvmpipe"
    feature = _supported(
        "shared-memory",
        category="compute",
        linked=device,
        unrun=[f"on {device}, {reason}"],
    )
    assert not _rows(_row(feature, language="gles")).findings


@pytest.mark.parametrize(
    "reason",
    [
        "its native probe lacks workgroup synchronization before the shared read",
        SHARED + "The results differ from the published workgroup word.",
        "native shared probe failed the host check: writes outside its output buffer or into its input buffer",
    ],
)
def test_failed_gles_barrier_needs_the_link_and_then_the_same_workgroup_readback(
    reason,
):
    device = "opengles-llvmpipe"
    failed = _supported(
        "barrier",
        group="shader-invocation-control-functions",
        linked=device,
        unrun=[f"on {device}, {reason}"],
    )

    def scan(entry, direction="output"):
        return _rows(_row(entry, language="gles", direction=direction))

    current = scan(failed)
    (finding,) = current.findings
    assert finding.key == f"probe/gles/runtime/{device}"
    assert items_of(finding.body) == {f"runtime/{device}/gles/output/function/barrier"}
    issue = _issue(finding)
    assert not _plan(current, issue)
    for changes in (
        {"group": "shader-memory-control-functions"},
        {"category": "compute"},
        {"linked": ""},
        {"unrun": [f"on {device}, {reason}..."]},
        {"unrun": []},
    ):
        partial = scan(failed | changes)
        assert not partial.findings and not _plan(partial, issue)
    healthy = failed | {"unrun": [], "runtime": device}
    assert not _plan(scan(healthy, "input"), issue)
    (closed,) = _plan(scan(healthy), issue)
    assert closed.kind == "close"


@pytest.mark.parametrize(
    "reason",
    [
        "the translation needs a different fragment interface",
        "missing ES fragment context",
        "native fragment pixels differ",
        PIXELS + "\nunrelated diagnostic",
    ],
)
def test_unverified_fragment_pixels_are_not_diagnoses(reason):
    device = "opengles-llvmpipe"
    feature = _supported(
        "fragment-coordinate",
        category="graphics",
        linked=device,
        unrun=[f"on {device}, {reason}"],
    )
    assert not _rows(_row(feature, language="gles")).findings


@pytest.mark.parametrize(
    "name,reason",
    [
        (
            "vertex-index",
            "vertex feedback requires the ES context and position interface",
        ),
        ("vertex-index", "its native probe returned incomplete vertex feedback"),
        ("vertex-index", VERTICES + "\nunrelated diagnostic"),
        ("vertex-index", "native vertex tree lacks invariant gl_Position"),
        ("conservative-depth", "native vertex tree lacks invariant gl_Position"),
        ("invariant-position", "native fragment tree lacks depth_greater"),
        ("invariant-position", "native vertex tree lacks invariant gl_Position\nextra"),
        ("vertex-index", PIXELS),
        ("vertex-index", GEOMETRY),
        (
            "geometry-invocations",
            "geometry feedback requires the ES context and position interface",
        ),
        (
            "geometry-invocations",
            "its native probe returned incomplete geometry feedback",
        ),
        ("geometry-invocations", GEOMETRY + "\nunrelated diagnostic"),
        ("geometry-invocations", VERTICES),
        ("geometry-invocations", PIXELS),
        ("geometry-invocations", TESSELLATION),
        (
            "tessellation-point-mode",
            "tessellation-evaluation feedback requires the ES context and position interface",
        ),
        (
            "tessellation-point-mode",
            "its native probe returned incomplete tessellation-evaluation feedback",
        ),
        ("tessellation-point-mode", TESSELLATION + "\nunrelated diagnostic"),
        ("tessellation-point-mode", GEOMETRY),
        ("tessellation-point-mode", VERTICES),
        ("tessellation-point-mode", PIXELS),
    ],
)
def test_transform_feedback_needs_the_matching_native_mismatch(name, reason):
    device = "opengles-llvmpipe"
    feature = _supported(
        name,
        category="graphics",
        linked=device,
        unrun=[f"on {device}, {reason}"],
    )
    assert not _rows(_row(feature, language="gles")).findings


@pytest.mark.parametrize(
    "name,reason",
    [
        (
            "imageLoad",
            "its native probe has an invalid layout: expected 1 rgba32f image(s) at unit 4",
        ),
        (
            "imageSize",
            "its native probe has an invalid layout: expected 1 r32ui image(s) at unit 8",
        ),
        ("imageLoad", IMAGE + "Expected a zero output word."),
        (
            "imageSize",
            IMAGE + "The returned RGBA words differ from the supplied image.",
        ),
        (
            "imageStore",
            IMAGE + "The returned dimensions differ from the supplied image extent.",
        ),
        (
            "imageStore",
            IMAGE
            + "Image texel (1, 2) in image 1 is [1. 2. 3. 4.], expected [1. 3. 2. 4.].",
        ),
        (
            "imageStore",
            IMAGE + "Image texel (1, 2) in image 0 is [1. 2.], expected [1. 3. 2. 4.].",
        ),
        (
            "imageStore",
            IMAGE
            + "Image texel (1, 2) in image 0 is [1. 2. 3. 4.], expected [1 2 3 4].",
        ),
        (
            "imageStore",
            IMAGE
            + "Image texel (1, 2) in image 0 is [1. 2. ... 4.], expected [1 2 3 4].",
        ),
    ],
)
def test_image_function_reports_require_the_exact_resource_and_host_check(name, reason):
    device = "opengles-llvmpipe"
    feature = _supported(name, linked=device, unrun=[f"on {device}, {reason}"])
    assert not _rows(_row(feature, language="gles")).findings


@pytest.mark.parametrize(
    "reason",
    [
        "missing ES counter context or input buffers",
        "native shared atomic results differ from the expected values",
        COUNTER,
        COUNTER + "From 0 the returned word and counter are (0, 0), expected",
        COUNTER + "From 0 the returned word and counter are (0, 0), expected (1, 1).",
        COUNTER + "From 0 the returned word and counter are (0, 1), expected (0, 1).",
        COUNTER
        + "From 0 the returned word and counter are (4294967296, 1), expected (0, 1).",
        COUNTER + "From 1 the returned word and counter are (1, 0), expected (1, 2).",
    ],
)
def test_gles_counter_report_requires_a_confirmed_mismatch(reason):
    device = "opengles-llvmpipe"
    feature = _supported(
        "atomicCounterIncrement", linked=device, unrun=[f"on {device}, {reason}"]
    )
    assert not _rows(_row(feature, language="gles")).findings


TRANSLATED = INVALID.replace("its native probe", "the translation")


def test_matrix_keeps_a_failed_check_beside_an_independent_wrong_result():
    mixed = "vulkan-lavapipe-to-webgpu-vulkan"
    name = "specialization-array-size"
    source = _supported(name, category="compute", runtime=mixed)
    wrong = {
        **source,
        "outcome": "wrong",
        "detail": (
            f"on {mixed}, the translation computes different results from the native probe\n64 output words differ."
        ),
        "unrun": [TRANSLATED],
    }

    def scan(feature, **fields):
        return _matrix(_runtime_cell("wgsl", feature, source="glsl") | fields)

    (same_check,) = scan(dict(source, unrun=[TRANSLATED])).findings
    dual = scan(wrong)
    assert dual.findings == [same_check]
    assert same_check.key == "pair-check/wgsl/runtime/vulkan-lavapipe"
    assert items_of(same_check.body) == {
        f"runtime/vulkan-lavapipe/glsl/wgsl/compute/{name}"
    }
    assert "--runtimes vulkan-lavapipe " in same_check.body
    assert f"runtime/{mixed}/glsl/wgsl/compute/{name}" in dual.observed
    issue = _issue(same_check)
    assert _plan(dual, issue) == []
    assert _plan(scan(source), issue) == []
    (close,) = _plan(scan(dict(source, runtime="vulkan-lavapipe")), issue)
    assert close.kind == "close"

    for unverified in (
        scan(wrong, executed=0),
        scan(wrong, executions={mixed: 2}),
        scan(dict(wrong, runtime="vulkan-lavapipe")),
        scan(dict(wrong, detail="the target compiler rejects this shader")),
        scan(dict(wrong, runtime_failures={"vulkan-lavapipe": "timeout"})),
        scan(dict(wrong, unrun=[TRANSLATED, f"on {mixed}, timeout"])),
        scan(
            dict(
                wrong,
                unrun=[
                    "on vulkan-lavapipe, its native probe did not run (driver-rejected)"
                ],
            )
        ),
    ):
        assert not unverified.findings
        assert _plan(unverified, issue) == []


def test_invalid_reference_spirv_follows_the_source_checker_across_targets():
    reason = INVALID.replace(
        "invalid layout", "error: line 33: Invalid explicit layout decorations"
    )
    missing = _supported("shared-memory", category="compute", unrun=[reason])
    cells = [
        _runtime_cell(target, missing, source="wgsl") for target in ("glsl", "hlsl")
    ]
    (finding,) = _matrix(*cells).findings
    assert finding.key == "pair-check/wgsl/runtime/vulkan-lavapipe"
    assert "WGSL" in finding.title
    assert "native reference" in finding.body
    assert "--backend glsl --pairs published/coverage.json" in finding.body
    assert "--runtimes vulkan-lavapipe" in finding.body
    assert items_of(finding.body) == {
        f"runtime/vulkan-lavapipe/wgsl/{target}/compute/shared-memory"
        for target in ("glsl", "hlsl")
    }
    assert finding.recheck_after
    # A translated WGSL module rejected by the same validator belongs on the same report.
    emitted = _runtime_cell("wgsl", _supported("tile", unrun=[TRANSLATED]))
    (combined,) = _matrix(emitted, *cells).findings
    assert combined.key == finding.key and combined.weight == 3
    assert combined.recheck_after and combined.independent
    assert combined.independent.weight == 1
    assert combined.independent == _matrix(emitted).findings[0]
    commands = [
        line for line in combined.body.splitlines() if line.startswith("python ")
    ]
    assert len(commands) == 2
    assert "--backend wgsl" in commands[0] and "--feature tile" in commands[0]
    assert "--backend glsl" in commands[1] and "--feature shared-memory" in commands[1]
    assert "--keep reference-probes --output reference-check.json" in commands[1]
    issue = _issue(finding)
    assert not _plan(_matrix(*cells), issue)
    passed = missing | {"unrun": [], "runtime": "vulkan-lavapipe"}
    done = [_runtime_cell(target, passed, source="wgsl") for target in ("glsl", "hlsl")]
    assert not _plan(_matrix(done[0]), issue)
    assert _plan(_matrix(*done), issue)[0].kind == "close"


def test_invalid_reference_requires_the_same_host_and_an_unreported_direct_source():
    reason = INVALID.replace("invalid layout", "error: line 17: invalid pointer")
    missing = _supported("copy", unrun=[reason])
    pair = _runtime_cell("glsl", missing, source="rust")
    (finding,) = _matrix(pair).findings
    assert finding.key == "pair-check/rust/runtime/vulkan-lavapipe"
    for language in ("rust", "glsl"):
        diagnosed = set()
        row = coverage_report(_row(missing, language=language))
        probes.rows(row, "o/r", diagnosed=diagnosed)
        scan = probes.matrix(row | {"pairs": [pair]}, "o/r", diagnosed=diagnosed)
        assert bool(scan.findings) == (language != "rust")
        assert not _plan(scan, _issue(finding))
    for source, reason_text in (
        ("cuda", reason),  # A stand-in is not the source.
        ("wgsl", reason.replace("vulkan-lavapipe", "webgpu-vulkan")),
        ("wgsl", reason.replace("invalid)", "driver-rejected)")),
        ("wgsl", reason.replace("17: invalid pointer", "0: ")),
        ("wgsl", reason.splitlines()[0]),
    ):
        cell = _runtime_cell("glsl", missing | {"unrun": [reason_text]}, source=source)
        assert not _matrix(cell).findings
    assert not _matrix(pair | {"executes": False}).findings
    assert not _matrix(
        _runtime_cell("glsl", missing | {"runtime": "vulkan-lavapipe"}, source="rust")
    ).findings


def test_a_missing_webgpu_stand_in_readback_needs_the_original_comparison():
    device = "webgpu-vulkan"
    reason = f"on {device}, invalid native readback at lane 63"
    missing = _supported("shared-memory", category="compute", unrun=[reason])
    cells = [_runtime_cell("wgsl", missing, source=s) for s in ("cuda", "opencl")]
    scan = _matrix(*cells)
    (finding,) = scan.findings
    assert finding.key == "pair-check/wgsl/runtime/webgpu-vulkan"
    assert "--runtimes webgpu-vulkan" in finding.body
    assert "WGSL reference" in finding.body
    assert items_of(finding.body) == {
        f"runtime/{device}/{s}/wgsl/compute/shared-memory" for s in ("cuda", "opencl")
    }
    diagnosed = set()
    row = coverage_report(_row(missing, language="wgsl"))
    assert probes.rows(row, "o/r", diagnosed=diagnosed).findings
    data = row | {"pairs": cells}
    duplicate = probes.matrix(data, "o/r", diagnosed=diagnosed)
    assert not duplicate.findings
    issue = _issue(finding)
    assert not _plan(duplicate, issue)
    assert not _plan(scan, issue)

    def checked(source, runtime):
        feature = _supported("shared-memory", category="compute", runtime=runtime)
        return _runtime_cell("wgsl", feature, source=source)

    first = checked("cuda", device)
    assert not _plan(_matrix(first, checked("opencl", "vulkan-lavapipe")), issue)
    assert not _plan(_matrix(first, checked("metal", device)), issue)
    assert _plan(_matrix(first, checked("opencl", device)), issue)[0].kind == "close"


def test_webgpu_stand_in_requires_a_measured_compute_reference_on_the_right_host():
    def cell(message, source="cuda", **fields):
        feature = _supported("shared-memory", category="compute", unrun=[message])
        return _runtime_cell("wgsl", feature | fields, source=source)

    invalid = "on webgpu-vulkan, invalid native readback at lane 64"
    assert _matrix(cell(invalid)).findings
    for other in (
        cell(invalid, source="glsl"),
        cell(invalid, category="function"),
        cell(invalid, runtime="webgpu-vulkan"),
        cell(invalid, runtime_failures={"webgpu-vulkan": "timeout"}),
        cell(invalid) | {"executes": False},
        cell(invalid.replace("64", "65")),
        cell(invalid.replace("webgpu-vulkan", "vulkan-lavapipe")),
        cell("on webgpu-vulkan, Dawn is unavailable"),
        cell("on webgpu-vulkan, invalid native readback"),
    ):
        assert not _matrix(other).findings


@pytest.mark.parametrize(
    "target,compiler,diagnostic",
    [
        ("hlsl", "dxc", "fatal error: generated SPIR-V is invalid: AtomicExchange"),
        ("hlsl", "dxc", "Internal Compiler error: incompatible type"),
        (
            "slang",
            "slangc",
            "error[E99997]: Slang compilation aborted due to an exception",
        ),
        (
            "wgsl",
            "naga",
            "Entry point main at Compute is invalid:\n    Expression [14] can't be introduced - it's already in scope",
        ),
    ],
)
def test_translated_emission_failure_shares_the_device_checker_report(
    target, compiler, diagnostic
):
    failure = f"on vulkan-lavapipe, {compiler} writes no SPIR-V for the translation\n{diagnostic}"
    emitted = _runtime_cell(target, _supported("switch", unrun=[failure]))
    invalid = _runtime_cell(
        target, _supported("cross", unrun=[TRANSLATED]), source="glsl"
    )
    (finding,) = _matrix(emitted, invalid).findings
    assert finding.key == f"pair-check/{target}/runtime/vulkan-lavapipe"
    assert finding.weight == 2 and "reference compiled" in finding.body
    assert diagnostic.splitlines()[0] in finding.body
    assert "reference ran" not in finding.body
    issue = _issue(finding)
    restored = _runtime_cell(
        target, _supported("cross", runtime="vulkan-lavapipe"), source="glsl"
    )
    assert _plan(_matrix(restored), issue) == []
    complete = _runtime_cell(target, _supported("switch", runtime="vulkan-lavapipe"))
    assert _plan(_matrix(restored, complete), issue)[0].kind == "close"


def test_ambiguous_or_unsupported_emission_does_not_imply_a_translation_failure():
    reasons = [
        "dxc writes no SPIR-V for it",
        "dxc writes no SPIR-V for the translation\nInternal compiler error: wrong tool",
        "naga writes no SPIR-V for it\nInternal compiler error: reference failed",
        "naga writes no SPIR-V for the translation\n",
        "naga writes no SPIR-V for the translation\nspirv-dis timed out after 60 s",
        "naga writes no SPIR-V for the translation\nEntry point main at Compute is invalid:\nUnsupported capability",
    ]
    features = [
        _supported(str(i), unrun=[f"on vulkan-lavapipe, {message}"])
        for i, message in enumerate(reasons)
    ]
    assert not _matrix(_runtime_cell("wgsl", *features)).findings


@pytest.mark.parametrize(
    "path",
    [
        "/tmp/crosstl-coverage-{token}/probe.slang:6:6",
        r"C:\Temp\crosstl-coverage-execution-{token}\probe.hlsl:6:6",
    ],
)
def test_scratch_directory_changes_do_not_edit_the_report(path):
    def scan(token, location=path, message="invalid layout"):
        detail = f"{message} at {location.format(token=token)}"
        reason = INVALID.replace("invalid layout", detail)
        return _rows(_row(_supported("size", unrun=[reason]), language="slang"))

    (finding,) = scan("ab0_q123").findings
    issue = _issue(finding)
    assert "ab0_q123" not in finding.body and ":6:6" in finding.body
    assert path.split("crosstl-coverage")[0] not in finding.body
    assert _plan(scan("xyz98765"), issue) == []
    other = path.replace("/tmp/", "/home/runner/tmp/").replace(
        "C:\\Temp\\", "D:\\Users\\RUNNER~1\\AppData\\Local\\Temp\\"
    )
    assert _plan(scan("xyz98765", other), issue) == []
    for updated in (
        scan("xyz98765", path.replace("probe.", "other.")),
        scan("xyz98765", path.replace(":6:6", ":7:6")),
        scan("xyz98765", message="invalid stride"),
    ):
        assert _plan(updated, issue)[0].kind == "edit"


def test_reordered_execution_batches_keep_the_route_role_and_location():
    def scan(path):
        message = f"{path}:7:15: error: invalid layout"
        reason = INVALID.replace("invalid layout", message)
        return _rows(_row(_supported("asfloat16", unrun=[reason]), language="hlsl"))

    first = (
        r"C:\Users\RUNNER~1\AppData\Local\Temp\crosstl-coverage-execution-2_px8_t5"
        r"\hlsl\3\00954-native\hlsl\reference\shader.hlsl"
    )
    next_run = (
        r"D:\Temp\crosstl-coverage-execution-abc34567"
        r"\hlsl\1\00112-native\hlsl\reference\shader.hlsl"
    )
    (finding,) = scan(first).findings
    issue = _issue(finding)
    assert r"hlsl\native\hlsl\reference\shader.hlsl:7:15" in finding.body
    assert "RUNNER" not in finding.body and "00954" not in finding.body
    assert _plan(scan(next_run), issue) == []
    for part, change in (
        ("native", "translated"),
        ("hlsl", "slang"),
        ("reference", "other"),
    ):
        assert _plan(scan(next_run.replace(part, change)), issue)[0].kind == "edit"


def test_other_paths_and_diagnostics_keep_their_meaning():
    source = "at crosstl-coverage-execution/inputs/3/00400-native/a.slang:3:14, unrelated /tmp/file"
    assert probes._stable(source) == source
    message = (
        f"{source}\n  --> /tmp/crosstl-coverage-abc12345/probe.slang:9:5\n"
        "note: /private/var/tmp/crosstl-coverage-linking-xyz54321/probe.glsl:2"
    )
    assert probes._stable(message) == (
        f"{source}\n  --> crosstl-coverage/probe.slang:9:5\n"
        "note: crosstl-coverage-linking/probe.glsl:2"
    )


def test_stable_paths_are_used_for_matrix_summaries_and_matching_row_diagnostics():
    def failure(token, template, root="/tmp"):
        reason = f"{template} {root}/crosstl-coverage-{token}/probe.slang:7:2"
        return _supported("size", unrun=[reason])

    row = _row(failure("aaa12345", INVALID), language="slang")
    first = _runtime_cell(
        "slang", failure("bbb12345", TRANSLATED, "/home/runner/build")
    )
    again = _runtime_cell("slang", failure("ccc12345", TRANSLATED))
    (finding,) = _matrix(first).findings
    assert _plan(_matrix(again), _issue(finding)) == []
    data = {
        "backends": [row],
        "pairs": [first],
        "commit": "a" * 40,
        "matrix": {"commit": "a" * 40},
    }
    rows, pairs = probes.scan(data, "o/r", published=True)
    assert rows.findings and not pairs.findings
    # Ordinary shader names that resemble scratch directories must survive.
    name = "crosstl-coverage-abcdefgh.slang"
    (native,) = _rows(_row(_untested("x", REJECTED + " " + name))).findings
    assert name in native.body


def test_matrix_validation_needs_a_comparison_on_each_original_route_and_device():
    failing = _supported("shared-memory", unrun=[TRANSLATED, TRANSLATED])
    one = _runtime_cell("wgsl", failing)
    two = _runtime_cell("wgsl", failing, source="slang")
    (finding,) = _matrix(two, one).findings
    assert finding.key == "pair-check/wgsl/runtime/vulkan-lavapipe"
    assert finding.weight == 2
    assert items_of(finding.body) == {
        f"runtime/vulkan-lavapipe/{source}/wgsl/function/shared-memory"
        for source in ("spirv", "slang")
    }
    assert "invalid layout" in finding.body
    assert "--backend wgsl --pairs published/coverage.json" in finding.body
    assert (
        "--feature shared-memory --execute --runtimes vulkan-lavapipe" in finding.body
    )
    issue = _issue(finding)
    assert _plan(_matrix(one, two), issue) == []
    good = _supported("shared-memory", runtime="vulkan-lavapipe")
    restored = _runtime_cell("wgsl", good)
    other = _runtime_cell("wgsl", good, source="slang")
    for unmeasured in (
        _runtime_cell("wgsl", _supported("shared-memory")),
        _runtime_cell("wgsl", _supported("shared-memory", runtime="webgpu-dawn")),
        _runtime_cell("slang", good),
        restored | {"executed": 2},
        restored | {"executions": {}},
        _runtime_cell("wgsl", good | {"unrun": [TRANSLATED]}),
    ):
        assert _plan(_matrix(unmeasured, other), issue) == []
    # A wrong value belongs to the wrong-result report. It proves the checker ran.
    wrong = _runtime_cell("wgsl", good | {"outcome": "wrong"})
    assert _plan(_matrix(wrong, other), issue)[0].kind == "close"


def test_matrix_ignores_native_failures_unsupported_devices_and_conflicting_evidence():
    def translated(status):
        return TRANSLATED.replace("invalid)", status + ")")

    missing = _supported("cross", unrun=[translated("harness-error")])
    cell = _runtime_cell(
        "slang",
        _supported("native", unrun=[INVALID]),
        _supported("no-message", unrun=[TRANSLATED.splitlines()[0]]),
        _supported("unavailable", unrun=[translated("driver-rejected")]),
        _supported("timeout", unrun=[translated("timeout")]),
        _supported(
            "unrepeatable", unrun=[TRANSLATED + " No second run repeats the kernel"]
        ),
        _supported("malformed", unrun=[TRANSLATED, None]),
        _supported(
            "conflicting",
            unrun=[TRANSLATED],
            runtime_failures={"vulkan-lavapipe": "runtime-error"},
        ),
        missing | {"outcome": "refused"},
    )
    assert not _matrix(cell).findings
    failed = _runtime_cell("slang", missing)
    for fields in ({"executes": False}, {"executed": True}, {"executed": -1}):
        assert not _matrix(failed | fields).findings
    (finding,) = _matrix(failed).findings
    assert "harness-error" in finding.body


@pytest.mark.parametrize(
    "message",
    [
        "its native probe diverged from the expected output\nunexpected native queue, counter or output",
        "its native probe changed an input or the output guard",
    ],
)
def test_failed_reference_checks_share_a_row_issue_and_need_proof_of_recovery(message):
    feature = _supported("size", unrun=[f"on vulkan-lavapipe, {message}"])
    row = _row(feature, language="hlsl")
    cell = _runtime_cell("wgsl", feature, source="hlsl")
    diagnosed = set()
    rows = probes.rows(coverage_report(row), "o/r", diagnosed=diagnosed)
    (failure,) = rows.findings
    assert failure.key == "probe/hlsl/runtime/vulkan-lavapipe"
    assert "native reference shader ran" in failure.body
    assert "--runtimes vulkan-lavapipe" in failure.body
    assert _plan(rows, _issue(failure)) == []
    # HLSL is the native source, even though WGSL is the matrix target.
    pairs = coverage_report() | {"pairs": [cell]}
    assert not probes.matrix(pairs, "o/r", diagnosed=diagnosed).findings
    (matrix_failure,) = _matrix(cell).findings
    assert matrix_failure.key == "pair-check/wgsl/runtime/vulkan-lavapipe"
    assert "native reference shader ran" in matrix_failure.body
    assert "checker could not compare the translated shader" not in matrix_failure.body
    assert (
        _plan(_rows(_row(_supported("size"), language="hlsl")), _issue(failure)) == []
    )
    measured = _supported("size", runtime="vulkan-lavapipe")
    fixed = _rows(_row(measured, language="hlsl"))
    assert _plan(fixed, _issue(failure))[0].kind == "close"
    other = _runtime_cell("wgsl", measured, source="slang")
    assert not _plan(_matrix(other), _issue(matrix_failure))
    restored = _runtime_cell("wgsl", measured, source="hlsl")
    assert _plan(_matrix(restored), _issue(matrix_failure))[0].kind == "close"


@pytest.mark.parametrize(
    "source,name,targets",
    [
        ("glsl", "imageStore", ("gles", "spirv", "wgsl")),
        ("gles", "imageStore", ("glsl", "spirv", "wgsl")),
        ("wgsl", "textureStore", ("glsl", "gles", "spirv")),
    ],
)
def test_one_native_image_store_failure_keeps_every_vulkan_comparison(
    source, name, targets
):
    host = "vulkan-lavapipe"

    def scan(*features):
        return _matrix(
            *(
                _runtime_cell(target, feature, source=source)
                for target, feature in zip(targets, features)
            )
        )

    # Different first bad texels should not split one source issue by target.
    reason = f"on {host}, its native probe diverged from the expected output"
    failed = scan(
        *(_supported(name, unrun=[f"{reason}\nincorrect pixel {i}"]) for i in range(3))
    )
    (finding,) = failed.findings
    assert finding.key == f"pair-check/{source}/runtime/{host}"
    assert items_of(finding.body) == {
        f"runtime/{host}/{source}/{target}/function/{name}" for target in targets
    }
    issue = _issue(finding)
    assert not _plan(failed, issue)
    passed = _supported(name, runtime=host)
    assert not _plan(scan(passed, passed), issue)
    assert not _plan(scan(passed, passed, _supported(name)), issue)
    assert not _plan(
        scan(passed, passed, _supported(name, runtime="opengl-llvmpipe")), issue
    )
    (closed,) = _plan(scan(passed, passed, passed), issue)
    assert closed.kind == "close"


def test_image_store_attribution_requires_a_direct_vulkan_output_check():
    host = "vulkan-lavapipe"
    reason = f"on {host}, its native probe diverged from the expected output"
    failed = _supported("imageStore", unrun=[f"{reason}\nincorrect pixel"])

    def scan(feature, source="glsl"):
        return _matrix(_runtime_cell("wgsl", feature, source=source))

    assert not scan(failed | {"unrun": [reason]}).findings
    assert not scan(failed | {"runtime": host}).findings
    for fault in (
        scan(failed, "cuda"),
        scan(failed | {"name": "textureStore"}),
        scan(failed | {"category": "type"}),
        scan(
            failed | {
                "unrun": [
                    f"on {host}, its native probe changed an input or the output guard"
                ]
            }
        ),
        scan(failed | {"unrun": [TRANSLATED]}),
    ):
        (finding,) = fault.findings
        assert finding.key == f"pair-check/wgsl/runtime/{host}"
    other = "opengl-llvmpipe"
    (finding,) = scan(
        failed | {"unrun": [failed["unrun"][0].replace(host, other)]}
    ).findings
    assert finding.key == f"pair-check/wgsl/runtime/{other}"


@pytest.mark.parametrize(
    "name,category,word",
    [
        ("discard", "control-flow", "0x3f800000"),
        ("fragment-depth", "graphics", "0x3ea00000"),
    ],
)
def test_the_complete_vulkan_reference_keeps_separate_target_histories(
    name, category, word
):
    runtime = "vulkan-lavapipe"
    header = f"on {runtime}, its native probe diverged from the expected output"
    damage = f"{header}\ndepth pixel (0, 0): expected {word}, observed 0x3ec00000"
    reason = f"{damage} (Vulkan fragment reference gles {name} {'a'*64})"

    def case(text):
        return _supported(name, category=category, unrun=[text])

    def check(*features):
        return _matrix(
            *[
                _runtime_cell(target, feature, source="gles")
                for target, feature in zip(("glsl", "hlsl", "wgsl", "slang"), features)
            ]
        )

    failed = case(reason)
    initial = check(*[failed] * 4)
    (finding,) = initial.findings
    assert finding.key == f"pair-check/gles/runtime/{runtime}"
    assert items_of(finding.body) == {
        f"runtime/{runtime}/gles/{target}/{category}/{name}"
        for target in ("glsl", "hlsl", "wgsl", "slang")
    }
    issue = _issue(finding)
    assert not _plan(initial, issue)
    good = _supported(name, category=category, runtime=runtime)
    assert not _plan(check(good, good, good), issue)
    assert not _plan(check(good, good, good, good | {"runtime": ""}), issue)
    assert not _plan(check(good, good, good, good | {"runtime": "d3d12-warp"}), issue)
    (edit,) = _plan(check(good, good, good, failed), issue)
    assert edit.kind == "edit" and items_of(edit.body) == {
        f"runtime/{runtime}/gles/slang/{category}/{name}"
    }
    (close,) = _plan(check(good, good, good, good), issue)
    assert close.kind == "close"
    for other in (
        reason.replace("a" * 64, "b" * 64),
        reason.replace("(0, 0)", "(0, 1)"),
        reason.replace("0x3ec00000", "0x3ec00001"),
    ):
        assert {f.key for f in check(failed, case(other)).findings} == {
            f"pair-check/{t}/runtime/{runtime}" for t in ("glsl", "hlsl")
        }
    for missing in (
        damage,
        reason[:-1],
        reason.replace("(0, 0)", "(4, 0)"),
        reason.replace(word, "0x00000000"),
        reason.replace(word, "0x3ec00000"),
        reason.replace("gles", "wgsl"),
        reason + " extra",
        TRANSLATED,
    ):
        result = check(failed, case(missing))
        assert {f.key for f in result.findings} == {
            f"pair-check/{t}/runtime/{runtime}" for t in ("gles", "hlsl")
        }


def test_just_the_pixel_cannot_tie_a_vulkan_pair_to_a_direct_reference():
    damage = (
        "on vulkan-lavapipe, its native probe diverged from the expected output\n"
        "depth pixel (3, 3): expected 0x3f300000, observed 0x3f300001"
    )
    complete = (
        f"{damage} (Vulkan fragment reference glsl conservative-depth {'a' * 64})"
    )

    def feature(reason):
        return _supported("conservative-depth", category="graphics", unrun=[reason])

    def compare(direct, paired):
        diagnosed = set()
        probes.rows(
            coverage_report(_row(feature(direct), language="glsl")),
            "o/r",
            diagnosed=diagnosed,
        )
        assert diagnosed
        cell = _runtime_cell("hlsl", feature(paired), source="glsl")
        return probes.matrix(
            coverage_report() | {"pairs": [cell]}, "o/r", diagnosed=diagnosed
        ).findings

    assert not compare(complete, complete)
    other = complete.replace("a" * 64, "b" * 64)
    assert compare(complete, other)[0].key == "pair-check/glsl/runtime/vulkan-lavapipe"
    for missing in (damage, complete[:-1], complete.replace("glsl", "hlsl")):
        assert (
            compare(missing, missing)[0].key
            == "pair-check/hlsl/runtime/vulkan-lavapipe"
        )
        assert (
            compare(complete, missing)[0].key
            == "pair-check/hlsl/runtime/vulkan-lavapipe"
        )


def _mesh_failure(name="mesh-output-lines"):
    return _supported(
        name,
        category="graphics",
        rust_profile="vulkan1.2-mesh-points-lines",
        unrun=[
            "on vulkan-lavapipe, its native probe diverged from the expected output\n"
            "color 0 pixel (1, 1) component 0: expected 0x3fc00000, observed 0xc1300000"
            f" (mesh reference {'a' * 64})"
        ],
    )


@pytest.mark.parametrize(
    "name,targets",
    [
        ("mesh-output-lines", ("glsl", "hlsl", "slang", "spirv")),
        ("mesh-output-points", ("glsl", "slang", "spirv")),
    ],
)
def test_a_verified_rust_mesh_reference_retains_each_pair_until_it_runs(name, targets):
    failed = _mesh_failure(name)
    host = "vulkan-lavapipe"

    def scan(*features):
        return _matrix(
            *(_runtime_cell(t, f, source="rust") for t, f in zip(targets, features))
        )

    initial = scan(*[failed] * len(targets))
    (finding,) = initial.findings
    assert finding.key == "pair-check/rust/runtime/vulkan-lavapipe"
    assert items_of(finding.body) == {
        f"runtime/{host}/rust/{target}/graphics/{name}" for target in targets
    }
    assert "color 0 pixel (1, 1)" in finding.body
    issue = _issue(finding)
    assert not _plan(initial, issue)
    passed = failed | {"unrun": [], "runtime": host}
    partial = [passed] * (len(targets) - 1)
    (edit,) = _plan(scan(*partial, failed), issue)
    assert edit.kind == "edit" and edit.key == finding.key
    assert items_of(edit.body) == {f"runtime/{host}/rust/spirv/graphics/{name}"}
    assert not _plan(scan(*partial), issue)
    for incomplete in (
        passed | {"runtime": ""},
        passed | {"runtime": "d3d12-warp"},
        failed | {"runtime": host},
    ):
        assert not _plan(scan(*partial, incomplete), issue)
    (closed,) = _plan(scan(*partial, passed), issue)
    assert closed.kind == "close"


def _carried_mesh(*cells, direct=(), stamp="b" * 40, matrix="a" * 40):
    class Checkout:
        repository = "o/r"

        def changed_paths(self, *args):
            return ["tools/coverage/templates/meshes.py"]

    data = coverage_report(*direct) | {
        "commit": stamp,
        "pairs": cells,
        "matrix": {"commit": matrix},
    }
    scan = probes.matrix(data, "o/r")
    (historical,) = coverage_revisions.for_checkout([scan], Checkout(), "b" * 40)
    assert historical.create_only == (matrix != "b" * 40)
    return historical


@pytest.mark.parametrize("name", ["mesh-output-lines", "mesh-output-points"])
def test_carried_matrix_does_not_refile_an_open_direct_mesh_failure(name):
    failed = _mesh_failure(name)
    direct = _rows(_row(failed), _row(failed, direction="input"))
    (report,) = direct.findings
    issue = _issue(report)
    targets = ["glsl", "slang", "spirv"]
    if name == "mesh-output-lines":
        targets.append("hlsl")
    cells = [_runtime_cell(t, failed, source="rust") for t in targets]
    carried = _carried_mesh(*cells)
    (pair,) = carried.findings
    assert pair.key == "pair-check/rust/runtime/vulkan-lavapipe"
    assert items_of(pair.body) == {
        f"runtime/vulkan-lavapipe/rust/{target}/graphics/{name}" for target in targets
    }
    assert not _plan(carried, issue)
    assert not _plan(carried, replace(issue, body=issue.body.replace("\n", "\r\n")))
    assert engine.plan([carried], [issue], new=0) == ([], 0)

    # A fresh matrix still owns all its comparisons. A successful row
    # cannot prove the pair ran, even if both referenced the same shader.
    (fresh,) = _plan(_matrix(*cells), issue)
    assert fresh.kind == "create" and pair.body.endswith(fresh.body)
    passed = failed | {"runtime": "vulkan-lavapipe", "unrun": []}
    good = _rows(_row(passed), _row(passed, direction="input"))
    (close,), pending = engine.plan([good, carried], [issue])
    assert not pending and close.kind == "close" and close.key == issue.key
    assert not _plan(carried, _issue(pair))


@pytest.mark.parametrize("name", ["mesh-output-lines", "mesh-output-points"])
def test_completed_mesh_needs_both_current_draws_to_skip_a_carried_duplicate(name):
    failed = _mesh_failure(name)
    (report,) = _rows(_row(failed), _row(failed, direction="input")).findings
    closed = replace(_issue(report), state="closed", reason="completed")
    passed = failed | {"runtime": "vulkan-lavapipe", "unrun": []}
    output = dict(_row(passed), validator="rust-gpu")
    source = dict(_row(passed, direction="input"), validator="rust-gpu")
    cells = [_runtime_cell(t, failed, source="rust") for t in ("glsl", "spirv")]

    def carried(*rows, stamp="b" * 40):
        return _carried_mesh(*cells, direct=rows, stamp=stamp)

    recovered = carried(output, source)
    assert not _plan(recovered, closed)
    assert not _plan(recovered, replace(closed, body=closed.body.replace("\n", "\r\n")))
    assert engine.plan([recovered], [closed], new=0) == ([], 0)
    (expected,) = _plan(carried(), closed)
    for incomplete in (
        carried(source),
        carried(output),
        carried(output, output),
        carried(output, source, source),
        carried(output, source, stamp="a" * 40),
        carried(output, source, stamp="c" * 40),
        carried(output, source, stamp=""),
        carried(output, source | {"offered": False}),
        carried(output, source | {"validator": "other"}),
        carried(output, source | {"executions": {}}),
    ):
        assert _plan(incomplete, closed) == [expected]
    for change in (
        {"category": "function"},
        {"outcome": "wrong"},
        {"rejected": True},
        {"validation_timeout": True},
        {"rust_profile": "vulkan1.2"},
        {"runtime": "d3d12-warp"},
        {"unrun": failed["unrun"]},
        {"runtime_failures": {"vulkan-lavapipe": "timeout"}},
    ):
        other = dict(_row(passed | change), validator="rust-gpu")
        assert _plan(carried(other, source), closed) == [expected]
    for issue in (
        replace(closed, reason="not_planned"),
        replace(closed, reason="duplicate"),
        replace(closed, labels=(*closed.labels, "limitation")),
        replace(closed, body=closed.body.replace("a" * 64, "b" * 64)),
    ):
        assert _plan(recovered, issue) == [expected]

    # The exact same shader and receipt on a fresh matrix is new evidence.
    fresh = _carried_mesh(*cells, direct=(output, source), matrix="b" * 40)
    (created,) = _plan(fresh, closed)
    assert not fresh.create_only and created.kind == "create"
    assert created.key == "pair-check/rust/runtime/vulkan-lavapipe"
    assert items_of(created.body) == items_of(expected.body)
    assert not _plan(fresh, _issue(fresh.findings[0]))

    # A different draw in a historical matrix has not been reported by this issue either.
    changed = failed | {"unrun": [failed["unrun"][0].replace("a" * 64, "f" * 64)]}
    other = _carried_mesh(
        _runtime_cell("glsl", changed, source="rust"), direct=(output, source)
    )
    (distinct,) = _plan(other, closed)
    assert distinct.kind == "create" and "f" * 64 in distinct.body


def test_carried_mesh_only_matches_an_intact_report_of_the_same_draw():
    failed = _mesh_failure()
    (report,) = _rows(_row(failed), _row(failed, direction="input")).findings
    issue = _issue(report)
    cell = _runtime_cell("glsl", failed, source="rust")
    carried = _carried_mesh(cell)
    (expected,), _ = engine.plan([carried], [])
    assert expected.kind == "create" and expected.body.startswith("Measured at ")
    for other in (
        replace(issue, state="closed", reason="completed"),
        replace(issue, labels=()),
        replace(issue, title="different title"),
        replace(issue, body=issue.body.replace("a" * 64, "b" * 64)),
        replace(issue, body=issue.body.replace("c1300000", "c1300001")),
        replace(issue, body=issue.body.replace("3fc00000", "3fc00001")),
        replace(issue, body=issue.body.replace("(1, 1)", "(2, 1)")),
        replace(issue, body=issue.body.replace("vulkan-lavapipe", "d3d12-warp")),
        replace(issue, body=issue.body.replace("/input/", "/output/")),
        _issue(_rows(_row(failed)).findings[0]),
    ):
        assert _plan(carried, other) == [expected]

    target = failed | {"unrun": [TRANSLATED]}
    (separate,) = _plan(
        _carried_mesh(cell, _runtime_cell("hlsl", target, source="rust")), issue
    )
    assert separate.key == "pair-check/hlsl/runtime/vulkan-lavapipe"
    assert "the translation did not run" in separate.body
    # Another failure using the same issue key keeps the whole group visible.
    (mixed,) = _plan(
        _carried_mesh(cell, _runtime_cell("rust", target, source="glsl")), issue
    )
    assert mixed.key == expected.key
    assert items_of(mixed.body) == {
        "runtime/vulkan-lavapipe/rust/glsl/graphics/mesh-output-lines",
        "runtime/vulkan-lavapipe/glsl/rust/graphics/mesh-output-lines",
    }


def test_matrix_only_groups_the_same_verified_rust_draw():
    failed = _mesh_failure()
    reason = failed["unrun"][0]
    diagnosed = set()
    direct = coverage_report(_row(failed), _row(failed, direction="input"))
    (row,) = probes.rows(direct, "o/r", diagnosed=diagnosed).findings
    assert row.key == "probe/rust/runtime/vulkan-lavapipe" and row.weight == 2

    def blocked(*features, known=None):
        cells = [
            _runtime_cell(target, feature, source="rust")
            for target, feature in zip(("glsl", "slang", "spirv"), features)
        ]
        report = coverage_report() | {"pairs": cells}
        return {f.key for f in probes.matrix(report, "o/r", diagnosed=known).findings}

    assert not blocked(failed, failed, known=diagnosed)
    for changed in (
        reason.replace("a" * 64, "b" * 64),
        reason.replace("pixel (1, 1)", "pixel (1, 2)"),
        reason.replace("c1300000", "c1300001"),
        reason.replace("3fc00000", "3fc00001"),
    ):
        other = failed | {"unrun": [changed]}
        assert blocked(failed, other) == {
            "pair-check/glsl/runtime/vulkan-lavapipe",
            "pair-check/slang/runtime/vulkan-lavapipe",
        }
        assert blocked(failed, other, known=diagnosed) == {
            "pair-check/rust/runtime/vulkan-lavapipe"
        }
    assert blocked(failed, failed, failed | {"unrun": [TRANSLATED]}) == {
        "pair-check/rust/runtime/vulkan-lavapipe",
        "pair-check/spirv/runtime/vulkan-lavapipe",
    }


def test_mesh_receipts_do_not_guess_from_partial_legacy_or_unsupported_evidence():
    failed = _mesh_failure()
    reason = failed["unrun"][0]

    def finding(feature, target="glsl", source="rust"):
        (result,) = _matrix(_runtime_cell(target, feature, source=source)).findings
        return result

    legacy = failed | {"unrun": [reason.partition(" (mesh reference ")[0]]}
    for variant in (
        legacy,
        failed | {"rust_profile": "vulkan1.2-mesh-triangles"},
        failed | {"rust_profile": ""},
        failed | {"name": "mesh-primitive-id"},
        failed | {"category": "stage"},
        failed | {"unrun": [reason, TRANSLATED]},
        failed | {"unrun": [reason[:-1]]},
        failed | {"unrun": [reason + "\nmore"]},
        failed | {"unrun": [reason.replace("(1, 1)", "(1, 4)")]},
        failed | {"unrun": [reason.replace("c1300000", "3fc00000")]},
    ):
        assert finding(variant).key == "pair-check/glsl/runtime/vulkan-lavapipe"
    assert (
        finding(failed, source="slang").key == "pair-check/glsl/runtime/vulkan-lavapipe"
    )
    assert (
        finding(failed, target="wgsl").key == "pair-check/wgsl/runtime/vulkan-lavapipe"
    )
    assert (
        finding(_mesh_failure("mesh-output-points"), target="hlsl").key
        == "pair-check/hlsl/runtime/vulkan-lavapipe"
    )
    other = failed | {"unrun": [reason.replace("vulkan-lavapipe", "d3d12-warp")]}
    assert finding(other).key == "pair-check/glsl/runtime/d3d12-warp"


def _operator_failure(name="unsigned-comparison"):
    products = {
        "matrix-negation": ("c99498b0", "4a800000", "negated matrix components"),
        "vector-scalar-product": ("405242a7", "42000000", "vector-scalar products"),
        "vector-array": ("45332b9c", "4b800000", "vector array components"),
        "vector-unary-operators": ("499118f8", "4b800000", "vector unary components"),
        "vector-scalar-arithmetic": (
            "4a7371ff",
            "4b800000",
            "vector-scalar arithmetic",
        ),
        "matrix-product": ("43300000", "45000000", "matrix products"),
        "vector-matrix-product": ("42500000", "45000000", "vector-matrix products"),
        "matrix-compound-assignment": (
            "4b2f54d3",
            "4b800000",
            "compound matrix assignments",
        ),
    }
    if name in products:
        expected, actual, rule = products[name]
        return _supported(
            name,
            category="type" if name == "vector-array" else "operator",
            unrun=[
                "on vulkan-lavapipe, its native probe diverged from the expected output\n"
                f"the native {name} wrote 0x{actual} at word 63, "
                f"expected 0x{expected} ({rule}, reference {'a' * 64})"
            ],
        )
    if name == "matrix-resize":
        return _supported(
            name,
            category="type",
            unrun=[
                "on vulkan-lavapipe, its native probe diverged from the expected output\n"
                "the native matrix-resize wrote 0x48800000 at word 63, "
                f"expected 0x4808aba9 (resized matrix components, reference {'a' * 64})"
            ],
        )
    if name == "vector-conditional":
        return _supported(
            name,
            category="control-flow",
            unrun=[
                "on vulkan-lavapipe, its native probe diverged from the expected output\n"
                "the native vector-conditional wrote 0x43000000 at word 63, "
                f"expected 0x420a4855 (selected vector components, reference {'a' * 64})"
            ],
        )
    if name == "swizzle":
        return _supported(
            name,
            category="type",
            unrun=[
                "on vulkan-lavapipe, its native probe diverged from the expected output\n"
                "the native swizzle wrote 0x43800000 at word 255, "
                f"expected 0xbf24854e (swizzled vector components, reference {'a' * 64})"
            ],
        )
    if name == "unsigned-division":
        expected, rule = "0x41a00000", "unsigned quotient and remainder"
    elif name == "unsigned-shift":
        expected, rule = "0x41200000", "unsigned shifts"
    elif name == "integer-to-float":
        expected, rule = "0x4f7ffffd", "signed and unsigned integer conversions"
    elif name == "signed-to-unsigned":
        expected, rule = "0x43080000", "signed and unsigned integer casts"
    elif name == "chained-assignment":
        expected, rule = "0x4a1524a0", "chained assignments"
    elif name == "integer-literal-limits":
        expected, rule = "0xc9b0bc08", "integer literal boundaries"
    elif name == "array-copy":
        expected, rule = "0x42600000", "array copies"
    elif name == "vector-dynamic-index":
        expected, rule = "0xc3b952a5", "dynamically indexed components"
    elif name == "array-of-arrays":
        expected, rule = "0x43e8293e", "nested-array elements"
    elif name == "matrix-vector-product":
        expected, rule = "0xc129a745", "matrix-vector products"
    elif name == "diagonal-matrix":
        expected, rule = "0x48c80080", "diagonal matrix sums"
    elif name == "vector-compound-assignment":
        expected, rule = "0x48481280", "vector compound assignments"
    elif name == "matrix-array":
        expected, rule = "0x490ab480", "matrix array elements"
    elif name == "matrix-from-vectors":
        expected, rule = "0x42f80000", "matrix columns"
    elif name == "matrix-indexing":
        expected, rule = "0x43568000", "indexed matrix columns"
    elif name == "non-square-matrix":
        expected, rule = "0x48c33940", "rectangular matrix products"
    elif name == "bool-vector-conversion":
        expected, rule = "0x42140000", "boolean vector conversions"
    elif name == "bool-vector-logic":
        expected, rule = "0x41400000", "boolean vector logic"
    elif name == "vector-truncation":
        expected, rule = "0x49e8a9a1", "truncated vector components"
    elif name == "vector-conversion":
        expected, rule = "0x4a7b42d0", "numeric vector conversions"
    elif name == "vector-comparison":
        expected, rule = "0x41700000", "floating vector comparisons"
    elif name == "integer-vector-comparison":
        expected, rule = "0x424c0000", "integer vector comparisons"
    elif name == "vector-shift":
        expected, rule = "0x4aac4430", "shifted vector components"
    elif name == "vector-bitwise":
        expected, rule = "0x4affb77a", "bitwise vector components"
    elif name == "unsigned-vector-arithmetic":
        expected, rule = "0x4a103f18", "unsigned vector arithmetic"
    elif name == "bitwise-logic":
        expected, rule = "0x40000000", "bitwise intermediates"
    elif name == "unsigned-negation":
        expected, rule = "0x43878000", "unsigned negations"
    elif name == "unsigned-float-conversion":
        expected, rule = "0x49178400", "float and unsigned conversions"
    elif name == "unsigned-wraparound":
        expected, rule = "0x4b512dfd", "wrapped sum, product and difference"
    else:
        expected, rule = "0x40c00000", "comparison mask"
    return _supported(
        name,
        category=(
            "type"
            if name in (
                "array-copy",
                "array-of-arrays",
                "vector-dynamic-index",
                "bool-vector-conversion",
                "vector-conversion",
                "vector-truncation",
                "diagonal-matrix",
                "integer-literal-limits",
                "non-square-matrix",
                "matrix-array",
                "matrix-from-vectors",
                "matrix-indexing",
            )
            else "operator"
        ),
        unrun=[
            "on vulkan-lavapipe, its native probe diverged from the expected output\n"
            f"the native {name} wrote 0x40800000 at word 3, "
            f"expected {expected} ({rule}, reference {'a' * 64})"
        ],
    )


@pytest.mark.parametrize(
    "name",
    [
        "unsigned-comparison",
        "unsigned-division",
        "unsigned-shift",
        "integer-to-float",
        "signed-to-unsigned",
        "chained-assignment",
        "integer-literal-limits",
        "non-square-matrix",
        "array-copy",
        "array-of-arrays",
        "vector-dynamic-index",
        "diagonal-matrix",
        "matrix-array",
        "matrix-from-vectors",
        "matrix-indexing",
        "matrix-vector-product",
        "vector-compound-assignment",
        "bool-vector-conversion",
        "bool-vector-logic",
        "vector-comparison",
        "vector-conversion",
        "vector-truncation",
        "integer-vector-comparison",
        "vector-shift",
        "vector-bitwise",
        "unsigned-vector-arithmetic",
        "bitwise-logic",
        "unsigned-negation",
        "unsigned-float-conversion",
        "unsigned-wraparound",
        "swizzle",
        "vector-conditional",
        "matrix-resize",
        "matrix-product",
        "vector-matrix-product",
        "matrix-compound-assignment",
        "matrix-negation",
        "vector-scalar-product",
        "vector-scalar-arithmetic",
        "vector-array",
        "vector-unary-operators",
    ],
)
def test_one_hlsl_reference_preserves_each_blocked_operator_until_measured(name):
    host = "vulkan-lavapipe"
    targets = ("gles", "glsl", "rust", "slang", "spirv", "wgsl")

    def scan(*features):
        return _matrix(
            *(
                _runtime_cell(target, feature, source="hlsl")
                for target, feature in zip(targets, features)
            )
        )

    failed = _operator_failure(name)
    category = failed["category"]
    initial = scan(*[failed] * len(targets))
    (finding,) = initial.findings
    assert finding.key == f"pair-check/hlsl/runtime/{host}"
    assert items_of(finding.body) == {
        f"runtime/{host}/hlsl/{target}/{category}/{name}" for target in targets
    }
    issue = _issue(finding)
    assert not _plan(initial, issue)
    (unseen,) = _plan(scan(failed), issue)
    assert unseen.kind == "edit" and unseen.key == finding.key
    assert items_of(unseen.body) == items_of(issue.body)
    # The only remaining failing target retains the original report key.
    passed = _supported(name, category=category, runtime=host)
    partial = [passed] * (len(targets) - 1)
    (edited,) = _plan(scan(*partial, failed), issue)
    assert edited.kind == "edit" and edited.key == finding.key
    assert items_of(edited.body) == {f"runtime/{host}/hlsl/wgsl/{category}/{name}"}
    assert not _plan(scan(*partial), issue)
    assert not _plan(scan(*partial, passed | {"runtime": ""}), issue)
    assert not _plan(scan(*partial, passed | {"runtime": "d3d12-warp"}), issue)
    (closed,) = _plan(scan(*partial, passed), issue)
    assert closed.kind == "close"


@pytest.mark.parametrize(
    "name",
    [
        "unsigned-comparison",
        "unsigned-division",
        "unsigned-shift",
        "integer-to-float",
        "signed-to-unsigned",
        "chained-assignment",
        "integer-literal-limits",
        "non-square-matrix",
        "array-copy",
        "array-of-arrays",
        "vector-dynamic-index",
        "diagonal-matrix",
        "matrix-array",
        "matrix-from-vectors",
        "matrix-indexing",
        "matrix-vector-product",
        "vector-compound-assignment",
        "bool-vector-conversion",
        "bool-vector-logic",
        "vector-comparison",
        "vector-conversion",
        "vector-truncation",
        "integer-vector-comparison",
        "vector-shift",
        "vector-bitwise",
        "unsigned-vector-arithmetic",
        "bitwise-logic",
        "unsigned-negation",
        "unsigned-float-conversion",
        "unsigned-wraparound",
    ],
)
def test_operator_causes_and_compiler_errors_stay_separate(name):
    failed = _operator_failure(name)
    reason = failed["unrun"][0]

    def keys(*features):
        return {
            f.key
            for f in _matrix(
                *(
                    _runtime_cell(target, feature, source="hlsl")
                    for target, feature in zip(("gles", "glsl", "wgsl"), features)
                )
            ).findings
        }

    other_category = "operator" if failed["category"] == "type" else "type"
    assert keys(failed | {"category": other_category}) == {
        "pair-check/gles/runtime/vulkan-lavapipe"
    }
    expected = reason.partition("expected 0x")[2][:8]
    for changed in (
        reason.replace("a" * 64, "b" * 64),
        reason.replace("word 3", "word 4"),
        reason.replace("40800000", "40800001"),
        reason.replace(expected, "3f800000"),
    ):
        assert keys(failed, failed | {"unrun": [changed]}) == {
            "pair-check/gles/runtime/vulkan-lavapipe",
            "pair-check/glsl/runtime/vulkan-lavapipe",
        }
    assert keys(failed, failed, failed | {"unrun": [TRANSLATED]}) == {
        "pair-check/hlsl/runtime/vulkan-lavapipe",
        "pair-check/wgsl/runtime/vulkan-lavapipe",
    }
    other = (
        "unsigned-comparison" if name == "unsigned-division" else "unsigned-division"
    )
    wrong_rule = _operator_failure(other)["unrun"][0].replace(other, name)
    assert keys(failed | {"unrun": [wrong_rule]}) == {
        "pair-check/gles/runtime/vulkan-lavapipe"
    }
    # The last written word is part of the reference. A write into the
    # output guard does not prove that the same operation failed.
    length = (
        256
        if name in (
            "unsigned-wraparound",
            "bitwise-logic",
            "unsigned-negation",
            "unsigned-float-conversion",
        )
        else 64
    )
    last = failed | {"unrun": [reason.replace("word 3", f"word {length - 1}")]}
    guard = failed | {"unrun": [reason.replace("word 3", f"word {length}")]}
    assert keys(last, last) == {"pair-check/hlsl/runtime/vulkan-lavapipe"}
    assert keys(guard, guard) == {
        "pair-check/gles/runtime/vulkan-lavapipe",
        "pair-check/glsl/runtime/vulkan-lavapipe",
    }


def test_only_rounded_sums_can_report_two_distinct_roundings():
    def keys(feature, expected, word=56):
        failed = _operator_failure(feature)
        why = failed["unrun"][0].replace("word 3", f"word {word}")
        before, _, after = why.rpartition("expected ")
        why = f'{before}expected {expected} ({after.partition("(")[2]}'
        item = failed | {"unrun": [why]}
        return {
            f.key
            for f in _matrix(
                _runtime_cell("gles", item, source="hlsl"),
                _runtime_cell("glsl", item, source="hlsl"),
            ).findings
        }

    both = "0xbe4475b2 or 0xbe4475b0"
    assert keys("matrix-vector-product", both) == {
        "pair-check/hlsl/runtime/vulkan-lavapipe"
    }
    assert keys("vector-dynamic-index", "0x431691c1 or 0x431691c0", word=0) == {
        "pair-check/hlsl/runtime/vulkan-lavapipe"
    }
    assert keys("array-of-arrays", "0x430491c1 or 0x430491c0", word=0) == {
        "pair-check/hlsl/runtime/vulkan-lavapipe"
    }
    separate = {
        "pair-check/gles/runtime/vulkan-lavapipe",
        "pair-check/glsl/runtime/vulkan-lavapipe",
    }
    assert keys("unsigned-division", both) == separate
    for other in ("0xbe4475b0", "0x40800000", "unknown"):
        assert keys("matrix-vector-product", f"0xbe4475b0 or {other}") == separate
        assert keys("array-of-arrays", f"0xbe4475b0 or {other}") == separate
        assert keys("vector-dynamic-index", f"0xbe4475b0 or {other}") == separate


def test_identical_source_text_with_different_vulkan_layouts_needs_two_checks():
    failed = _operator_failure()
    diagnosed = set()
    probes.rows(
        coverage_report(_row(failed, language="hlsl")), "o/r", diagnosed=diagnosed
    )

    def blocked(feature):
        cell = _runtime_cell("wgsl", feature, source="hlsl")
        report = coverage_report() | {"pairs": [cell]}
        return probes.matrix(report, "o/r", diagnosed=diagnosed).findings

    assert not blocked(failed)
    other = failed["unrun"][0].replace("a" * 64, "b" * 64)
    (finding,) = blocked(failed | {"unrun": [other]})
    assert finding.key == "pair-check/hlsl/runtime/vulkan-lavapipe"


@pytest.mark.parametrize(
    "name, extent, expected, actual",
    [
        ("swizzle", 256, "bf24854e", "43800000"),
        ("vector-conditional", 64, "420a4855", "43000000"),
        ("matrix-resize", 64, "4808aba9", "48800000"),
        ("matrix-negation", 64, "c99498b0", "4a800000"),
        ("vector-scalar-product", 64, "405242a7", "42000000"),
        ("vector-scalar-arithmetic", 64, "4a7371ff", "4b800000"),
        ("vector-array", 64, "45332b9c", "4b800000"),
        ("vector-unary-operators", 64, "499118f8", "4b800000"),
        ("matrix-compound-assignment", 64, "4b2f54d3", "4b800000"),
        ("matrix-product", 64, "43300000", "45000000"),
        ("vector-matrix-product", 64, "42500000", "45000000"),
    ],
)
def test_vector_reference_needs_a_checked_source_and_an_active_word(
    name, extent, expected, actual
):
    failed = _operator_failure(name)
    reason = failed["unrun"][0]

    def checker(source, why):
        cell = _runtime_cell("wgsl", failed | {"unrun": [why]}, source=source)
        (finding,) = _matrix(cell).findings
        return finding.key

    target = "pair-check/wgsl/runtime/vulkan-lavapipe"
    assert checker("hlsl", reason) == "pair-check/hlsl/runtime/vulkan-lavapipe"
    assert checker("glsl", reason) == target
    if name == "vector-matrix-product":
        assert checker("rust", reason) == target
    assert (
        checker("hlsl", reason.replace(f"word {extent-1}", f"word {extent}")) == target
    )
    assert checker("hlsl", reason.replace(expected, actual)) == target


def test_comparison_group_needs_a_direct_vulkan_source_and_a_complete_proof():
    failed = _operator_failure()
    reason = failed["unrun"][0]

    def checker(feature, source="hlsl"):
        (finding,) = _matrix(_runtime_cell("wgsl", feature, source=source)).findings
        return finding.key

    target_key = "pair-check/wgsl/runtime/vulkan-lavapipe"
    for changed in (
        reason.replace(", reference " + "a" * 64, ""),
        reason[:-1],
        reason.replace("word 3", "word 64"),
        reason.replace("40800000", "40c00000"),
        reason.replace("unsigned-comparison", "signed-comparison"),
    ):
        assert checker(failed | {"unrun": [changed]}) == target_key
    assert checker(failed, source="cuda") == target_key
    assert checker(failed | {"category": "function"}) == target_key
    other = reason.replace("vulkan-lavapipe", "opengl-llvmpipe")
    assert (
        checker(failed | {"unrun": [other]})
        == "pair-check/wgsl/runtime/opengl-llvmpipe"
    )


def test_reference_reports_distinguish_sources_and_require_consistent_evidence():
    fault = "on vulkan-lavapipe, its native probe changed an input or the output guard"
    feature = _supported("size", unrun=[fault])
    diagnosed = set()
    probes.rows(
        coverage_report(_row(feature, language="wgsl")), "o/r", diagnosed=diagnosed
    )
    # A native Slang reference is independent of the WGSL row. A CUDA comparison
    # uses a WGSL stand-in and can share the matching WGSL checker report.
    direct = _runtime_cell("wgsl", feature, source="slang")
    stand_in = _runtime_cell("wgsl", feature, source="cuda")
    data = coverage_report() | {"pairs": [direct, stand_in]}
    (failure,) = probes.matrix(data, "o/r", diagnosed=diagnosed).findings
    assert items_of(failure.body) == {
        "runtime/vulkan-lavapipe/slang/wgsl/function/size"
    }
    for row in (
        _row(feature) | {"executes": False},
        _row(feature) | {"executed": False},
        _row(feature | {"runtime": "vulkan-lavapipe"}),
        _row(feature | {"runtime_failures": {"vulkan-lavapipe": "timeout"}}),
        _row(
            _supported(
                "size",
                unrun=[
                    "on vulkan-lavapipe, its native probe diverged from the expected output"
                ],
            )
        ),
    ):
        assert not _rows(row).findings


def test_only_an_active_row_with_the_same_target_and_diagnostic_covers_a_matrix_gap(
    monkeypatch,
):
    old, current = "1" * 40, "2" * 40
    matrix = _runtime_cell(
        "slang", _supported("size", unrun=[TRANSLATED + "\nOpExecutionModeId %new"])
    )
    native = _row(
        _supported("size", unrun=[INVALID + "\nOpExecutionModeId %old"]),
        language="slang",
    )
    data = {
        "commit": current,
        "backends": [native],
        "matrix": {"commit": old},
        "pairs": [matrix],
    }
    monkeypatch.setenv("GITHUB_SHA", old)
    (alone,) = probes.scan(data, "o/r")
    (finding,) = alone.findings
    rows, pairs = probes.scan(data, "o/r", published=True)
    assert rows.findings and not pairs.findings
    assert _plan(pairs, _issue(finding)) == []
    for row in (
        native | {"language": "spirv"},
        native | {"offered": False},
        _row(_supported("size", unrun=[INVALID + " changed"]), language="slang"),
        _row(
            _supported("size", unrun=[INVALID.replace("vulkan-lavapipe", "another")]),
            language="slang",
        ),
    ):
        _, pairs = probes.scan(dict(data, backends=[row]), "o/r", published=True)
        assert pairs.findings == [finding]


def test_matrix_excludes_dependent_row_failures_and_groups_setup_by_checker():
    a = _cell(
        "metal",
        _untested("sqrt", MISSING),
        _untested("max", "untested in the spirv input row"),
    )
    b = _cell(
        "cuda",
        _untested("abs", MISSING),
        _untested("min", "the target's own probe is rejected: unknown"),
    )
    scan = _matrix(a, b)
    assert scan.commit == "m"
    (finding,) = scan.findings
    assert items_of(finding.body) == {
        "spirv/metal/function/sqrt",
        "spirv/cuda/function/abs",
    }
    assert "--pairs published/coverage.json" in finding.body
    assert {"backend:cuda", "backend:metal", "backend:spirv"} <= set(finding.labels)
    issue = _issue(finding)
    good = _cell("cuda", _supported("abs"))
    assert _plan(_matrix(good), issue) == []
    assert (
        _plan(_matrix(good, _cell("metal", _supported("sqrt"))), issue)[0].kind
        == "close"
    )


def test_missing_uniform_probes_require_a_new_measurement_of_the_same_cell(monkeypatch):
    from tools.coverage import pairs, uniform_probes
    from tools.coverage.model import Feature

    monkeypatch.delitem(uniform_probes.DIALECTS, "rust", raising=False)
    partner = Feature("webgl", "function", "dFdx", None, stage="fragment")
    entries = []
    for name in ("Derivative::dfdx", "Derivative::dfdy"):
        feature = Feature("rust", "function", name, None, stage="fragment")
        result = pairs.run_pair(feature, "rust", "webgl", partner)
        assert result.outcome == "untested"
        entries.append(_untested(name, result.detail))

    def cell(*features, source="rust", target="webgl"):
        return dict(_cell(target, *features), source=source)

    scan = _matrix(cell(*entries))
    (finding,) = scan.findings
    assert finding.key == "pair-check/rust/uniform" and finding.weight == 2
    assert {"backend:rust", "backend:webgl"} <= set(finding.labels)
    assert "tools/coverage/uniform_probes.py" in finding.body
    assert (
        "--backend webgl --pairs published/coverage.json --feature Derivative::dfdx"
        in finding.body
    )
    assert finding.recheck_after == ("tools/coverage/",) and finding.independent is None
    issue = _issue(finding)
    fixed = [_supported(f["name"]) for f in entries]
    assert _plan(scan, issue) == []
    assert _plan(_matrix(cell(fixed[0])), issue) == []
    assert _plan(_matrix(cell(*fixed, source="wgsl")), issue) == []
    assert _plan(_matrix(cell(*fixed, target="glsl")), issue) == []
    assert _plan(_matrix(cell(*fixed)), issue)[0].kind == "close"
    assert not _matrix(cell(*entries, source="wgsl")).findings
    assert not _matrix(cell(*entries, target="glsl")).findings


def test_uniform_source_rejections_do_not_duplicate_missing_tools_or_row_checks():
    rejected = "the uniform-shaped glsl probe is rejected: "
    features = [
        _untested("dFdx", rejected + "ERROR: 0:3: 'B0'"),
        _untested("dFdy", rejected),
        _untested("fwidth", "the target's own probe is rejected: unsupported"),
        _untested("sqrt", "untested in the glsl input row: " + REJECTED),
        _untested(
            "cos",
            "glslangValidator is not installed to check the uniform-shaped glsl probe",
        ),
    ]
    scan = _matrix(dict(_cell("webgl", *features), source="glsl"))
    assert {f.key: items_of(f.body) for f in scan.findings} == {
        "pair-check/glsl/uniform": {"glsl/webgl/function/dFdx"},
        "pair-check/glslangValidator": {"glsl/webgl/function/cos"},
    }


def test_device_diagnostics_are_bounded_and_cannot_escape_code_fences():
    reason = INVALID + "\n```\n@someone " + "x" * 50000
    (finding,) = _rows(_row(_supported("dot", unrun=[reason]))).findings
    assert finding.body.count("```") == 4
    assert len(finding.body) < text.BODY_LIMIT


@pytest.mark.parametrize(
    "reason",
    [
        "its native probe did not run (driver-rejected)\nunsupported shader model",
        "its native probe did not run (harness-error)\nNo second run repeats the kernel: atomics",
        "its native probe is rejected by the OpenGL driver\nerror: extension GL_X unsupported in compute shader",
        "the translation did not run (timeout)",
        "the translation did not run (runtime-error)",
        "its native probe did not run (unavailable)",
        "translation refused",
    ],
)
def test_expected_exclusions_and_translated_faults_do_not_open_probe_reports(reason):
    row = _row(_supported("sqrt", unrun=[f"on vulkan-lavapipe, {reason}"]))
    assert _rows(row).findings == []


_PIPELINE = (
    "on metal-apple, its native probe did not run (driver-rejected)\n"
    'Metal pipeline: Error Domain=CompilerError Code=2 "Compilation failed" '
    "UserInfo={NSLocalizedDescription=Compilation failed}"
)


def _metal(*features, direction="input"):
    return dict(
        _row(
            _supported("sin", runtime="metal-apple"),
            *features,
            language="metal",
            direction=direction,
        ),
        runtime="metal-apple",
        validator="metal",
    )


def test_metal_pipeline_rejections_form_one_reference_issue_until_both_directions_run():
    failed = _supported("interleave", unrun=[_PIPELINE])
    scan = _rows(_metal(failed), _metal(failed, direction="output"))
    (finding,) = scan.findings
    assert finding.key == "probe/metal/runtime/metal-apple"
    assert "enhancement" in finding.labels and "bug" not in finding.labels
    assert "native Metal compute pipeline" in finding.title
    assert "native reference source" in finding.body
    assert _PIPELINE in finding.body
    assert "--feature interleave --execute --runtimes metal-apple" in finding.body
    assert items_of(finding.body) == {
        f"runtime/metal-apple/metal/{direction}/function/interleave"
        for direction in ("input", "output")
    }
    issue = _issue(finding)
    passed = _supported("interleave", runtime="metal-apple")
    assert not _plan(scan, issue)
    assert not _plan(_rows(_metal(passed)), issue)
    for other in (
        _supported("interleave"),
        _supported("interleave", runtime="vulkan-lavapipe"),
        _supported("interleave", runtime="metal-apple", unrun=[_PIPELINE]),
        _supported("interleave", unrun=["on metal-apple, unsupported pipeline"]),
    ):
        assert not _plan(
            _rows(_metal(passed), _metal(other, direction="output")), issue
        )
    fixed = _rows(_metal(passed), _metal(passed, direction="output"))
    assert [a.kind for a in _plan(fixed, issue)] == ["close"]


def test_shared_pipeline_replays_cover_only_the_named_failures_in_each_direction():
    from tools.coverage.__main__ import _parser

    common = [
        "atomic_min",
        "atomic_max",
        "atomic_min_explicit",
        "atomic_max_explicit",
        "interleave",
        "deinterleave",
    ]
    failed = [_supported(name, unrun=[_PIPELINE]) for name in common]
    new = _supported("simd_min", unrun=[_PIPELINE])
    measured = _supported("simd_min", runtime="metal-apple")
    source = _metal(new, *failed)
    target = _metal(*failed, measured, direction="output")
    (finding,) = _rows(source, target).findings
    assert len(items_of(finding.body)) == 13 and finding.weight == 13
    section = finding.body.partition("### Affected checks")[2]
    assert "more" not in section.split("###")[0]
    commands = finding.body.partition("```bash\n")[2].partition("```")[0].splitlines()
    assert len(commands) == 2
    for command, direction in zip(commands, ("input", "output")):
        argv = shlex.split(command)
        assert argv[:3] == ["python", "-m", "tools.coverage"]
        request = _parser().parse_args(argv[3:])
        assert request.backend == ["metal"] and request.direction == direction
        assert request.feature == sorted(
            common + (["simd_min"] if direction == "input" else [])
        )
        assert request.execute and request.runtimes == "metal-apple"
        assert (
            str(request.keep) == direction + "-probes"
            and str(request.output) == direction + "-check.json"
        )
        for name in request.feature:
            assert f"{direction} `{name}`" in section
    assert "output `simd_min`" not in section
    reordered = _metal(*reversed(failed), new)
    assert not _plan(_rows(target, reordered), _issue(finding))


def test_large_or_mixed_pipeline_groups_keep_the_bounded_example():
    failed = [_supported(f"case_{n}", unrun=[_PIPELINE]) for n in range(11)]
    other = _supported(
        "other",
        unrun=["on metal-apple, its native probe changed an input or the output guard"],
    )
    for source, target, omitted in (
        (failed, failed[:1], 2),
        (failed[:6], failed[:5] + [other], 1),
        (failed[:6], failed[:5] + [_supported("not a symbol", unrun=[_PIPELINE])], 2),
    ):
        (finding,) = _rows(
            _metal(*source), _metal(*target, direction="output")
        ).findings
        assert finding.body.count("python -m tools.coverage run ") == 1
        assert finding.body.count("--feature ") == 1
        assert f"and {omitted} more" in finding.body


def test_metal_pipeline_failures_need_a_live_apple_row_and_exact_stage_diagnostic():
    failed = _supported("atomic_max", unrun=[_PIPELINE])
    row = _metal(failed)
    for other in (
        dict(row, validator="dxc"),
        dict(row, language="hlsl"),
        dict(row, offered=False),
        dict(row, executes=False),
        dict(row, executed=2),
        dict(row, executions={}),
        dict(row, runtime="vulkan-lavapipe"),
        dict(_row(failed, language="metal"), validator="metal"),
        _metal(dict(failed, runtime_failures={"metal-apple": "timeout"})),
        _metal(dict(failed, outcome="untested")),
        _metal(dict(failed, outcome="wrong")),
    ):
        assert not _rows(other).findings
    assert not _matrix(_runtime_cell("metal", failed)).findings
    for reason in (
        _PIPELINE.replace("native probe", "translation"),
        _PIPELINE.replace("metal-apple", "vulkan-lavapipe"),
        _PIPELINE.replace("Metal pipeline", "Metal driver compile"),
        _PIPELINE.replace("CompilerError", "UnsupportedFeature"),
        _PIPELINE.replace("Code=2", "Code=3"),
        _PIPELINE + "\nunsupported on this GPU family",
        _PIPELINE.partition("\n")[0],
    ):
        assert not _rows(_metal(dict(failed, unrun=[reason]))).findings


def test_missing_native_and_translated_execution_are_distinct_reports():
    device = "vulkan-lavapipe"
    (finding,) = _rows(_row(_supported("sqrt", unrun=[INVALID]))).findings
    issue = _issue(finding)
    # The separate execution tracker owns a positive translated runtime failure.
    result = _supported(
        "sqrt", unrun=[INVALID], runtime_failures={device: "runtime-error"}
    )
    assert _plan(_rows(_row(result)), issue) == []
    # A successful comparison on the same feature name in a different category is also insufficient.
    other = _row(_supported("sqrt", category="construct", runtime=device))
    assert _plan(_rows(other), issue) == []
    contradictory = _row(
        _supported("sqrt", runtime=device, unrun=[INVALID, INVALID + " again"])
    )
    assert _plan(_rows(contradictory), issue) == []


@pytest.mark.parametrize(
    "fields",
    [
        {"executes": False},
        {"executed": 0},
        {"executed": True},
        {"executions": {}},
        {"executions": {"vulkan-lavapipe": True}},
        {"executions": {"vulkan-lavapipe": 2}},
    ],
)
def test_absent_or_inconsistent_execution_totals_cannot_close_a_gap(fields):
    (finding,) = _rows(_row(_supported("sqrt", unrun=[INVALID]))).findings
    row = _row(_supported("sqrt", runtime="vulkan-lavapipe"))
    assert _plan(_rows(row | fields), _issue(finding)) == []


@pytest.mark.parametrize(
    "field,device,reason,passing",
    [
        ("runtime", "vulkan-lavapipe", INVALID, report.successful_executions),
        (
            "linked",
            "opengl-llvmpipe",
            "on opengl-llvmpipe, the driver stopped while linking it",
            report.successful_links,
        ),
    ],
)
def test_probe_recovery_requires_consistent_feature_files(
    tmp_path, field, device, reason, passing
):
    (finding,) = _rows(_row(_supported("sqrt", unrun=[reason]))).findings
    issue = _issue(finding)
    checked = _supported("sqrt", **{field: device})
    row = _row(checked, _supported("cos", **{field: device}))
    # A shorter feature file can still name the missing probe and its device.
    partial = coverage_report(row | {"features": [checked]})
    for name, data in report.site(partial).items():
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(data, encoding="utf-8")
    loaded = report.load(tmp_path / "coverage.json")
    assert _plan(probes.rows(loaded, "o/r"), issue) == []
    assert _plan(_rows(row), issue)[0].kind == "close"
    # A wrong translation proves the checker works, but cannot resolve a translation bug.
    wrong = _row(checked | {"outcome": "wrong"})
    assert _plan(_rows(wrong), issue)[0].kind == "close"
    assert not list(passing(wrong))


def test_probe_recovery_requires_an_exact_count_per_device():
    (finding,) = _rows(_row(_supported("sqrt", unrun=[INVALID]))).findings
    row = _row(
        _supported("sqrt", runtime="vulkan-lavapipe, d3d12-warp"),
        _supported("cos", runtime="d3d12-warp"),
    )
    row["executions"]["vulkan-lavapipe"] = 2
    assert _plan(_rows(row), _issue(finding)) == []


def test_link_and_execution_checks_on_one_driver_have_separate_verdicts():
    device = "opengles-llvmpipe"
    reason = f"on {device}, the driver stopped while linking it"
    name = "short-circuit-logic"
    (finding,) = _rows(_row(_supported(name, unrun=[reason]), language="gles")).findings
    skipped = f"on {device}, its native probe leaves output lanes unwritten"
    row = _row(_supported(name, linked=device, unrun=[skipped]), language="gles")
    assert _plan(_rows(row), _issue(finding))[0].kind == "close"
    assert not list(report.execution_verdicts(row))
    row["features"][0]["unrun"] = [reason]
    assert not _plan(_rows(row), _issue(finding))


def test_missing_link_evidence_and_unknown_verdict_are_not_recoveries():
    device = "opengl-llvmpipe"
    failure = f"on {device}, the driver stopped while linking it"
    (finding,) = _rows(_row(_supported("sqrt", unrun=[failure]))).findings
    row = _row(_supported("sqrt", linked=device))
    for fields in ({"linker": "unrelated"}, {"linked": False}, {"linked": 0}):
        assert _plan(_rows(row | fields), _issue(finding)) == []
    (validator,) = _rows(_row(_untested("sqrt"))).findings
    row["features"][0]["outcome"] = "unknown"
    assert _plan(_rows(row), _issue(validator)) == []
    assert _plan(_rows(row), _issue(finding)) == []


def test_rows_and_matrix_use_their_own_commit_for_new_and_existing_reports(monkeypatch):
    old, current = "1" * 40, "2" * 40
    data = {
        "commit": current,
        "backends": [_row(_untested("sqrt"))],
        "matrix": {"commit": old},
        "pairs": [_cell("metal", _untested("abs", MISSING))],
    }
    monkeypatch.delenv("GITHUB_SHA", raising=False)
    rows, pairs = probes.scan(data, "o/r")
    assert len(rows.findings) == len(pairs.findings) == 1
    monkeypatch.setenv("GITHUB_SHA", current)
    assert probes.scan(data, "o/r") == [rows]
    data["pairs"] = [_cell("metal", _supported("abs"))]
    issue = _issue(pairs.findings[0])
    assert not any(scan.owns(issue.key) for scan in probes.scan(data, "o/r"))
    for stamp in ({}, None, {"commit": "not a revision"}):
        assert probes.scan({**data, "matrix": stamp}, "o/r") == [rows]
    monkeypatch.setenv("GITHUB_SHA", old)
    (measured,) = probes.scan(data, "o/r")
    assert _plan(measured, issue)[0].kind == "close"


def test_a_large_native_outage_requires_every_measured_probe_before_closure():
    names = [f"long-storage-buffer-workgroup-intrinsic-{i}" for i in range(1800)]
    failure = _row(*(_supported(name, unrun=[INVALID]) for name in names))
    (finding,) = _rows(failure).findings
    assert len(items_of(finding.body)) == len(names)
    assert len(finding.body) < text.BODY_LIMIT and "### Reproduce" in finding.body
    issue = _issue(finding)
    ok = [_supported(name, runtime="vulkan-lavapipe") for name in names]
    assert _plan(_rows(_row(*ok[:-1])), issue) == []
    assert _plan(_rows(_row(*ok)), issue)[0].kind == "close"


def test_matrix_outage_recovers_only_with_the_same_complete_route_inventory():
    names = [text.digest(str(i)) for i in range(6000)]
    missing = [_untested(name, MISSING) for name in names]
    observed = _supported("existing")
    (finding,) = _matrix(_cell("metal", *missing, observed)).findings
    assert len(finding.body) < text.BODY_LIMIT and "### Reproduce" in finding.body
    issue = _issue(finding)
    restored = [_supported(name) for name in names]
    partial = _cell("metal", *restored[:-1], observed)
    assert _plan(_matrix(partial), issue) == []
    unrelated = _cell("hlsl", restored[-1])
    assert _plan(_matrix(partial, unrelated), issue) == []
    full = _cell("metal", *reversed(restored), observed)
    assert _plan(_matrix(full), issue)[0].kind == "close"


@pytest.mark.parametrize("field", ["runtime", "linked", "runtime_failures", "unrun"])
def test_corrupt_device_metadata_cannot_drop_other_issues_or_confirm_recovery(field):
    (finding,) = _rows(_row(_supported("sqrt", unrun=[INVALID]))).findings
    row = _row(_supported("sqrt", unrun=[INVALID]), _supported("cos", unrun=[INVALID]))
    row["features"][0][field] = None
    [edit] = _plan(_rows(row), _issue(finding))
    assert edit.kind == "edit"
    assert items_of(edit.body) == {
        f"runtime/vulkan-lavapipe/rust/output/function/{name}"
        for name in ("sqrt", "cos")
    }
