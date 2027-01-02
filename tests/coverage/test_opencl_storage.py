"""Complete, fixed-stride OpenCL C storage records in the two direct directions."""

import os
from dataclasses import replace

import pytest

from tools.coverage import execution
from tools.coverage import gles_opencl_buffers as records
from tools.coverage import opencl_compute, probes, runner, validators
from tools.coverage.model import DirectCompute, Feature, Result

_FIELDS = {
    "read-only-buffer": ("",),
    "vector-buffer": (".x", ".y", ".z", ".w"),
    "struct-buffer": (".a", ".b"),
    "struct-buffer-copy": (".a", ".b"),
    "nested-struct-buffer": (".p.a", ".p.b", ".w"),
    "struct-array-buffer": (".v[0]", ".v[1]", ".v[2]", ".n"),
}


def _feature(name):
    return Feature("opencl", "resource", name, None, group=records.GROUPS[name])


def _changed(text, field):
    if not field:
        # Check the sign of both zeros and the smallest normal value too.
        return text.replace("= fin[i];", "= -fin[i];")
    step = "1" if field == ".n" else "1.0f"
    return text.rstrip()[:-1] + f"    outp[i]{field} += {step};\n}}\n"


def test_only_checked_direct_records_get_storage_readbacks():
    f = _feature("read-only-buffer")
    raw = probes.build(f, "opencl").source
    text = raw.replace("get_global_id(0)", "((uint)(get_global_id(0)))")
    row = Result(
        f,
        "input",
        "supported",
        validator="clang",
        sources=(raw, text),
        direct=DirectCompute(f, raw),
    )
    assert execution.executable(row)
    for bad in (
        replace(row, feature=replace(f, category="compute")),
        replace(row, feature=replace(f, group="other")),
        replace(row, feature=replace(f, stage="vertex")),
        replace(row, direct=None),
        replace(row, direct=replace(row.direct, source=text)),
        replace(row, direct=replace(row.direct, companion=(raw, text))),
        replace(row, direction="output"),
        replace(row, validator="dxc"),
        replace(row, validation_timeout="clang"),
        replace(row, partner_target="opencl"),
        replace(row, storage_offset=1),
    ):
        assert not execution.executable(bad)
        (missing,), used = execution.run(
            [replace(bad, runtime=opencl_compute.RUNTIME)], opencl_compute.RUNTIME
        )
        assert not used and not missing.runtime
    for old, new in (
        ("const ", ""),
        ("restrict ", ""),
        ("fin[i]", "fin[i+1]"),
        ("outp[i]", "outp[0]"),
        ("outp[i]", "outp[i + 2u]"),
        ("size(1,", "size(2,"),
    ):
        changed = text.replace(old, new)
        assert changed != text
        assert not execution.executable(replace(row, sources=(raw, changed)))
    assert set(records.DIRECT) == set(_FIELDS)
    for name in records.triples.NAMES:
        assert opencl_compute.exact_words(name, records.GROUPS[name]) is None


def test_storage_array_indices_and_record_alignment_are_bounded():
    name = "struct-array-buffer"
    f = _feature(name)
    raw = probes.build(f, "opencl").source
    assert records.kernel(raw, name, native=True)
    for old, new in (
        ("iin[i] & 1", "iin[i] & 3"),
        ("float v[3]", "float v[4]"),
        ("v[k]", "v[3]"),
        ("v[2 - k]", "v[3 - k]"),
        ("v[2 - k]", "v[k + 1]"),
        ("outp[i].v[1]", "outp[i + 1u].v[1]"),
    ):
        changed = raw.replace(old, new, 1)
        assert changed != raw and not records.kernel(changed, name, native=True)


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PyOpenCL and PoCL"
)
def test_pocl_compares_every_direct_storage_field_and_checks_native_output():
    checks = []
    for name, fields in _FIELDS.items():
        assert records.LAYOUTS[name].words == len(fields)
        for run in (runner.run_input, runner.run_output):
            row = run(_feature(name), "opencl")
            assert execution.executable(row) and row.direct
            native, target = row.sources
            assert (
                native
                == row.direct.source
                == probes.build(row.feature, "opencl").source
            )
            assert not records.kernel(
                target, name, native=False
            )  # The ES binding convention stays separate.
            checks.append((row, "good", 0))
            for index, field in enumerate(fields):
                damaged = _changed(target, field)
                assert (
                    damaged != target
                    and validators.validate("opencl", damaged, "compute").accepted
                )
                checks.append((replace(row, sources=(native, damaged)), "field", index))
            # An identical mutation in the native program cannot justify a match.
            invalid = _changed(native, fields[-1])
            assert (
                invalid != native
                and validators.validate("opencl", invalid, "compute").accepted
            )
            both = replace(
                row,
                sources=(invalid, damaged),
                direct=DirectCompute(row.feature, invalid),
            )
            checks.append((both, "native", len(fields) - 1))
            # One complete record fits into the eight-word output guard.
            shifted = target.replace("outp[i]", "outp[i + 1u]")
            assert (
                shifted != target
                and validators.validate("opencl", shifted, "compute").accepted
            )
            checks.append((replace(row, sources=(native, shifted)), "guard", 0))
    results, used = execution.run(
        [r for r, _, _ in checks], opencl_compute.RUNTIME, workers=1
    )
    assert used == [opencl_compute.RUNTIME] and len(results) == len(checks) == 68
    for (source, kind, word), row in zip(checks, results):
        assert source.sources == row.sources and source.direct == row.direct
        label = f"Work-item 0, record word {word}."
        if kind == "native":
            assert not row.runtime and row.outcome == "supported"
            assert (
                "native OpenCL storage-buffer result differs" in row.unrun
                and label in row.unrun
            )
            continue
        assert row.runtime == opencl_compute.RUNTIME and not row.unrun
        assert row.outcome == ("supported" if kind == "good" else "wrong")
        if kind == "field":
            assert "64 output words differ." in row.detail and label in row.detail
        if kind == "guard":
            assert "writes outside its output buffer" in row.detail
