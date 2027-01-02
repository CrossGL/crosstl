"""A single invocation cannot distinguish every workgroup query."""

import os
import re
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tools.coverage import execution
from tools.coverage import gles_opencl_ids as ids
from tools.coverage import opencl_compute, probes, runner, validators
from tools.coverage.model import DirectCompute, Feature, Result

_SWAPS = {
    "local-invocation-id-in-helper": ("get_local_linear_id()", 32),
    "local-invocation-index-in-helper": ("get_local_id(0)", 32),
    "workgroup-id-in-helper": ("get_global_id(0)", 62),
    "num-workgroups-in-helper": ("get_global_size(0)", 64),
    "workgroup-size-in-helper": ("get_local_size(1)", 64),
}


def _feature(name):
    return Feature("opencl", "compute", name, None, group=ids.BUILTINS[name])


def _swap(source, query):
    if "builtin_value(" not in source:
        changed, count = re.subn(
            r"outp\[i\] = [^;]+;", f"outp[i] = fin[i] + (float){query};", source
        )
        assert count == 1 and changed != source
        return changed
    changed, count = re.subn(
        r"    return \(float\)[^;]+;", f"    return (float)(((uint)({query})));", source
    )
    assert count == 1 and changed != source
    return changed


@pytest.mark.parametrize("suffix", ("-in-helper", ""), ids=("helper", "standalone"))
def test_both_grids_need_their_exact_size_and_addresses(suffix):
    feature = _feature("local-invocation-id" + suffix)
    p = probes.build(feature, "opencl")
    wide = ids.larger_group(p, "opencl")
    direct = DirectCompute(feature, p.source, (wide, wide))
    row = Result(
        feature,
        "input",
        "supported",
        validator="clang",
        sources=(p.source, p.source),
        direct=direct,
    )
    assert execution.executable(row)
    stale = replace(row, runtime=opencl_compute.RUNTIME)
    for bad in (
        replace(stale, direct=None),
        replace(stale, direction="output"),
        replace(stale, direct=replace(direct, companion=())),
        replace(stale, direct=replace(direct, companion=(wide, p.source))),
        replace(stale, direct=replace(direct, companion=(p.source, wide))),
        replace(stale, sources=(p.source, wide)),
        replace(stale, sources=(wide, wide)),
        replace(stale, feature=replace(feature, group="other")),
        replace(stale, feature=replace(feature, category="function")),
        replace(stale, validator="dxc"),
        replace(stale, validation_timeout="clang"),
        replace(stale, storage_offset=4),
        replace(stale, partner_target="opencl"),
    ):
        assert not execution.executable(bad)
        (missing,), used = execution.run([bad], opencl_compute.RUNTIME)
        assert not used and not missing.runtime
    changes = (
        ("32u", "31u"),
        ("4, 2", "2, 4"),
        ("outp[i]", "outp[0]"),
        ("fin[i]", "fin[i+1]"),
        ("outp[i] =", "barrier(1); outp[i] ="),
    )
    if suffix:
        changes += (("return ", "barrier(1); return "), ("get_local_id(0)", "other()"))
    for old, new in changes:
        changed = wide.replace(old, new)
        assert changed != wide
        bad = replace(row, direct=replace(direct, companion=(wide, changed)))
        assert not execution.executable(bad)


@pytest.mark.parametrize("failed", (0, 1))
@pytest.mark.parametrize("direction", ("input", "output"))
@pytest.mark.parametrize("suffix", ("-in-helper", ""), ids=("helper", "standalone"))
def test_companion_requires_both_compiler_verdicts(
    monkeypatch, failed, direction, suffix
):
    feature = _feature("workgroup-size" + suffix)
    raw = probes.build(feature, "opencl").source
    row = Result(feature, direction, "supported", validator="clang")
    checked = []

    def validate(language, source, stage, *args):
        checked.append(source)
        return validators.Verdict(len(checked) != failed + 1, "rejected workgroup")

    monkeypatch.setattr(runner, "_validated", validate)
    monkeypatch.setattr(runner, "translate", lambda *a, **k: "target")
    monkeypatch.setattr(runner, "_checked_translation", lambda p, b: "target")
    good = validators.Verdict(True)
    result = runner._with_sources(row, raw, raw, good, good)
    assert result.direct is not None
    assert (
        checked == [ids.larger_group(result.direct, "opencl"), "target"][: failed + 1]
    )
    assert result.sources == (raw, raw)
    assert not execution.executable(result)
    assert result.direct and "rejected workgroup" in result.direct.error
    assert not result.direct.companion
    (unrun,), used = execution.run([result], opencl_compute.RUNTIME)
    assert not used and not unrun.runtime and "rejected workgroup" in unrun.unrun
    (disabled,), used = execution.run([unrun], "none")
    assert not used and not disabled.runtime and not disabled.unrun


@pytest.mark.parametrize("failed", (0, 1, 2, 3))
@pytest.mark.parametrize("suffix", ("-in-helper", ""), ids=("helper", "standalone"))
def test_one_missing_or_damaged_launch_prevents_a_match(monkeypatch, failed, suffix):
    import numpy as np

    monkeypatch.setitem(sys.modules, "pyopencl", SimpleNamespace())
    f = _feature("local-invocation-id" + suffix)
    if suffix:
        original, wide = (ids.samples(f.name, larger)[1] for larger in (False, True))
    else:
        # Standalone probes retain the full, original input including its unused tail.
        operand = execution.direct_inputs(f.name, "fin")
        original = operand[:64].view(np.uint32)
        wide = (operand[:64] + np.arange(64, dtype=np.float32) % 4).view(np.uint32)
    for short in (False, True):
        values = [original.copy(), wide.copy(), original.copy(), wide.copy()]
        if short:
            values[failed] = values[failed][:-1]
        else:
            values[failed][-1] ^= 1
        dispatched = []

        def dispatch(queue, source, inputs, initial, *args, grid=None):
            if not suffix:
                assert len(inputs) == 1 and inputs[0].tobytes() == operand.tobytes()
            assert len(initial) == 72
            assert grid == (ids.GRID if "wide" in source else None)
            dispatched.append(source)
            return values[len(dispatched) - 1]

        monkeypatch.setattr(opencl_compute, "_dispatch", dispatch)
        started = []
        verdict = opencl_compute._compare(
            None,
            f.name,
            f.group,
            ("native", "target"),
            lambda: started.append(True),
            companion=("native-wide", "target-wide"),
        )
        assert dispatched == ["native", "native-wide"] + (
            ["target", "target-wide"] if failed >= 2 else []
        )
        assert started == ([True] if failed >= 2 else [])
        if short:
            assert set(verdict) == {"unrun"}
        elif failed < 2:
            label = "helper" if suffix else "workgroup"
            assert f"native OpenCL {label} result differs" in verdict["unrun"]
        else:
            assert "1 output words differ" in verdict["wrong"]
        if not short:
            assert ("4 by 2" if failed % 2 else "1 by 1") in next(
                iter(verdict.values())
            )


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PyOpenCL and PoCL"
)
@pytest.mark.parametrize("suffix", ("-in-helper", ""), ids=("helper", "standalone"))
def test_pocl_disambiguates_helper_queries_on_a_second_grid(suffix):
    cases = []
    primary = []
    for helper, (query, count) in _SWAPS.items():
        name = helper.removesuffix("-in-helper") + suffix
        for build in (runner.run_input, runner.run_output):
            row = build(_feature(name), "opencl")
            assert execution.executable(row) and row.direct
            raw, translated = row.sources
            native, wide = row.direct.companion
            assert native == ids.larger_group(row.direct, "opencl")
            if name == "workgroup-size":
                # Even when the companion matches, keep catching failures
                # on the original input and its unwritten output marker.
                for text in (
                    translated.replace("fin[i]", "0.0f"),
                    re.sub(r"    outp\[i\] = [^;]+;", "    ;", translated),
                ):
                    assert text != translated
                    assert validators.validate("opencl", text, "compute").accepted
                    primary.append((replace(row, sources=(raw, text)), 64))
            original_swap = _swap(translated, query)
            wide_swap = _swap(wide, query)
            assert validators.validate("opencl", original_swap, "compute").accepted
            assert validators.validate("opencl", wide_swap, "compute").accepted
            changed = replace(row, sources=(raw, original_swap))
            cases.append((row, 0))
            cases.append(
                (changed, 0)
            )  # The swap on its own still gives the original values.
            cases.append(
                (
                    replace(
                        changed,
                        direct=replace(row.direct, companion=(native, wide_swap)),
                    ),
                    count,
                )
            )
            # Applying the same query swap to the reference is a host
            # discrepancy, even when the original and companion pairs agree.
            bad_source = _swap(raw, query)
            bad_wide = _swap(native, query)
            for program in (bad_source, bad_wide):
                assert validators.validate("opencl", program, "compute").accepted
            same = replace(
                row.direct, source=bad_source, companion=(bad_wide, wide_swap)
            )
            cases.append(
                (
                    replace(changed, sources=(bad_source, original_swap), direct=same),
                    None,
                )
            )

    assert len(cases) == 40 and len(primary) == (0 if suffix else 4)
    checks = cases + primary
    results, used = execution.run(
        [row for row, _ in checks], opencl_compute.RUNTIME, workers=1
    )
    assert used == [opencl_compute.RUNTIME] and len(results) == len(checks)
    for index, ((source, count), row) in enumerate(zip(checks, results)):
        assert source.sources == row.sources and source.direct == row.direct
        if count is None:
            assert row.outcome == "supported" and not row.runtime
            label = "helper" if suffix else "workgroup"
            assert (
                f"native OpenCL {label} result differs" in row.unrun
                and "4 by 2 workgroup" in row.unrun
            )
            continue
        assert row.runtime == opencl_compute.RUNTIME and not row.unrun
        assert row.outcome == ("wrong" if count else "supported")
        if count:
            assert f"{count} output words differ." in row.detail
            if index >= len(cases):
                assert "1 by 1 workgroup" in row.detail
                assert "second dispatch starts at" not in row.detail
                continue
            assert (
                "4 by 2 workgroup" in row.detail
                and "second dispatch starts at word 64" in row.detail
            )
