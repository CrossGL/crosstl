"""Only run synchronized GLSL ES exchanges with a known two-lane schedule."""

from dataclasses import replace

import pytest

from tests.coverage.test_gles_feedback import _feedback_row
from tests.coverage.test_gles_images import _run
from tools.coverage import (
    execution,
    gles_compute,
    gles_fences,
    gles_qualifiers,
    glsl_fences,
    probes,
    report,
    runner,
    validators,
)
from tools.coverage.model import VOID, Feature, Signature
from tools.tracker import engine
from tools.tracker.model import Issue
from tools.tracker.sources import probes as tracker


def _feature(name):
    return Feature(
        "gles",
        "function",
        name,
        Signature(VOID, ()),
        group=glsl_fences.GROUP,
        crossgl=name,
    )


@pytest.mark.parametrize("name", sorted(gles_fences.PROBES))
def test_original_stays_single_lane_and_requires_the_independent_exchange(name):
    feature = _feature(name)
    for language in ("gles", "crossgl"):
        direct = runner._row_probe(feature, language)
        original = probes.build(feature, language)
        assert direct.source == original.source
        assert "local_size_x = 1" in original.source and f"{name}();" in original.source
        witness = gles_fences.source(name, probes.DIALECTS[language])
        assert "local_size_x = 2" in witness and f"{name}();" in witness
        assert witness.index(f"{name}();") < witness.index("barrier();")
    raw = _feedback_row(feature, "input")
    assert not execution.executable(raw)
    row = runner._es_fence_exchange(raw)
    assert row.sources == raw.sources and execution.executable(row)
    for invalid in (
        replace(row, into="opencl"),
        replace(row, reference="glsl"),
        replace(row, direction="pair"),
        replace(row, sources=row.companion_sources),
        replace(row, companion_sources=row.sources),
        replace(row, companion_sources=row.companion_sources[:1]),
    ):
        assert not execution.executable(invalid)
    for change in (
        dict(language="glsl"),
        dict(target="vulkan"),
        dict(stage="fragment"),
        dict(category="compute"),
        dict(crossgl=""),
        dict(signature=None),
        dict(extension="GL_OTHER"),
        dict(group=""),
    ):
        assert not gles_fences.accepts(replace(row, feature=replace(feature, **change)))


@pytest.mark.parametrize("name", sorted(gles_fences.PROBES))
def test_incomplete_or_unsafe_fence_schedules_cannot_dispatch(name):
    source = gles_fences.source(name, probes.DIALECTS["gles"])
    assert gles_fences.safe(source, name, native=True)
    for before, after in (
        ("local_size_x = 2", "local_size_x = 4"),
        ("binding = 0", "binding = 1"),
        ("void main()", "#define barrier()\nvoid main()"),
        (f"{name}();", ""),
        ("barrier();", "if (i == 0u) barrier();"),
        ("barrier();", "outp[i] = 0u; barrier();"),
        (
            ("atomicCounterIncrement(u0);", "")
            if name == "memoryBarrierAtomicCounter"
            else ("^ 1u", "^ 2u")
        ),
        ("uin[i]", "uin[i+64u]"),
    ):
        broken = source.replace(before, after)
        assert broken != source and not gles_fences.safe(broken, name, native=True)
    if "coherent buffer" in source:
        for before, after in (
            ("coherent ", ""),
            ("(2u * i)", "(2u * other)"),
            ("((2u * i) + 1u)", "(2u * i)"),
            (f"{name}();\n    barrier();", f"barrier();\n    {name}();"),
        ):
            changed = source.replace(before, after)
            assert changed != source and not gles_fences.safe(
                changed, name, native=True
            )


def test_an_absent_or_reordered_compiled_fence_never_counts(monkeypatch):
    for tree in (
        "",
        "0:17      Barrier ( global void)",
        "0:17      Barrier ( global void)\n0:18      MemoryBarrierShared ( global void)",
    ):
        monkeypatch.setattr(
            gles_qualifiers,
            "intermediate_tree",
            lambda *_: "local_size = (2, 1, 1)\n" + tree,
        )
        with pytest.raises(RuntimeError, match="synchronization sequence"):
            gles_fences._compiled(
                "shader", "memoryBarrierShared", native=True, output=False, raw=False
            )


def test_incomplete_or_stale_exchange_readbacks_never_count():
    row = runner._es_fence_exchange(_feedback_row(_feature("memoryBarrier"), "input"))
    linked = replace(row, linked=gles_compute.RUNTIME)
    for partial in (
        {},
        {"original": True},
        {"exchange": True},
        {"matched": True},
        {"original": True, "exchange": False},
    ):
        assert not gles_compute.judge(linked, partial).runtime
    original, target = linked.companion_sources
    unsafe = replace(
        linked, companion_sources=(original, target.replace("barrier();", ""))
    )
    for unverified in (
        row,
        replace(linked, linked="other"),
        replace(linked, companion_sources=()),
        unsafe,
    ):
        assert not gles_compute.judge(
            unverified, {"original": True, "exchange": True}
        ).runtime


def test_synchronized_dispatch_checks_both_sources_and_rejects_missing_barriers():
    if not validators.available("gles"):
        pytest.skip("needs glslang for the compiled fence sequence")
    cases = []
    for name in sorted(gles_fences.PROBES):
        for direction in ("input", "output"):
            run = runner.run_input if direction == "input" else runner.run_output
            row = run(_feature(name), "gles")
            assert execution.executable(row), row
            assert row.sources == _feedback_row(_feature(name), direction).sources
            native, generated = row.companion_sources
            mutation = (
                ("+ 7u", "+ 5u")
                if name == "memoryBarrierAtomicCounter"
                else ("^ 1u", "^ 0u")
            )
            assert mutation[0] in native and mutation[0] in generated
            original, translated = row.sources
            assert "= 0u;" in original and "= 0u;" in translated
            bad_literal = translated.replace("= 0u;", "= 1u;")
            changed = generated.replace(*mutation)
            cases.extend(
                [
                    row,
                    replace(row, companion_sources=(native, changed)),
                    replace(
                        row, companion_sources=(native.replace(*mutation), changed)
                    ),
                    replace(
                        row,
                        companion_sources=(native, generated.replace("barrier();", "")),
                    ),
                    replace(row, sources=(original, bad_literal)),
                    replace(
                        row, sources=(original.replace("= 0u;", "= 1u;"), bad_literal)
                    ),
                ]
            )
    results = _run(cases)
    assert len(results) == len(cases) == 72
    # The runtime tracker should see faults on both native paths. Wrong translations,
    # unsafe dispatches and successful comparisons are separate outcomes.
    scans = [
        tracker.rows(
            report.build(results[i::6], ["gles"], ["input", "output"], execute=True),
            "o/r",
        )
        for i in range(6)
    ]
    for i in (2, 5):
        (failure,) = scans[i].findings
        assert (
            failure.key == f"probe/gles/runtime/{gles_compute.RUNTIME}"
            and failure.weight == 12
        )
        issue = Issue(
            1, failure.key, "open", failure.title, failure.body, failure.labels
        )
        assert not engine.plan([scans[3]], [issue])[0]
        (recovery,) = engine.plan([scans[0]], [issue])[0]
        assert recovery.kind == "close"
    assert all(not scans[i].findings for i in (0, 1, 3, 4))
    for ok, wrong, invalid, unsafe, raw_wrong, raw_invalid in zip(
        *(results[i::6] for i in range(6))
    ):
        assert ok.outcome == "supported" and ok.runtime == gles_compute.RUNTIME, ok
        if ok.feature.name == "memoryBarrierAtomicCounter" and ok.direction == "input":
            assert "memoryBarrierAtomicCounter() to memoryBarrier()" in ok.detail
        for result, marker in (
            (wrong, gles_fences.MISMATCH),
            (raw_wrong, gles_fences.RAW_MISMATCH),
        ):
            assert (
                result.outcome == "wrong" and result.runtime == gles_compute.RUNTIME
            ), result
            assert execution.DIVERGED in result.detail and marker in result.detail
        assert not invalid.runtime and gles_fences.MISMATCH in invalid.unrun, invalid
        assert (
            not raw_invalid.runtime and gles_fences.RAW_MISMATCH in raw_invalid.unrun
        ), raw_invalid
        assert (
            not unsafe.runtime and "different synchronization" in unsafe.unrun
        ), unsafe


@pytest.mark.parametrize("fault", ["input", "guard"])
def test_the_input_and_trailing_guard_are_checked(monkeypatch, fault):
    np = pytest.importorskip("numpy")

    class Shader:
        def release(self):
            pass

    class Context:
        error = "GL_NO_ERROR"

        def compute_shader(self, _):
            return Shader()

    def damaged(context, shader, inputs, initial, constants, *, groups=None):
        word = np.frombuffer(inputs[0], np.uint32)[0]
        assert word == 0 and (groups is None or groups * 2 == execution.THREADS)
        return (
            initial[:-4] + bytes(4) if fault == "guard" else initial
        ), fault == "input"

    monkeypatch.setattr(gles_compute, "_dispatch", damaged)
    assert (
        gles_fences._raw_difference(Context(), "")
        == execution._BROKEN["memory-corruption"]
    )
    assert (
        gles_fences._difference(Context(), "", "memoryBarrierShared")
        == execution._BROKEN["memory-corruption"]
    )


def test_a_counter_fence_can_only_widen_on_import():
    name = "memoryBarrierAtomicCounter"
    for direction in ("input", "output"):
        row = runner._es_fence_exchange(_feedback_row(_feature(name), direction))
        native, emitted = row.companion_sources
        assert "memoryBarrierAtomicCounter();" in native
        assert not gles_fences.safe(
            native.replace("memoryBarrierAtomicCounter();", "memoryBarrier();"),
            name,
            native=True,
        )
        output = direction == "output"
        op = "memoryBarrierAtomicCounter();" if output else "memoryBarrier();"
        assert op in emitted
        assert gles_fences.safe(emitted, name, native=False, output=output)
        for before, after in (
            (op, "memoryBarrierBuffer();"),
            ("binding = 0) uniform", "binding = 1) uniform"),
            ("atomicCounterIncrement(u0);", ""),
        ):
            invalid = emitted.replace(before, after)
            assert invalid != emitted and not gles_fences.safe(
                invalid, name, native=False, output=output
            )


def test_image_exchange_requires_coherent_r32ui_and_the_effective_gl_binding():
    name = "memoryBarrierImage"
    for direction in ("input", "output"):
        row = runner._es_fence_exchange(_feedback_row(_feature(name), direction))
        native, source = row.companion_sources
        output = direction == "output"
        assert gles_fences.safe(source, name, native=False, output=output)
        binding = "binding = opengl" if output else "binding = 8"
        for before, after in (
            ("coherent ", ""),
            ("r32ui", "rgba32ui"),
            ("ivec2(int(i), 0)", "ivec2(0, 0)"),
            ("int(other)", "int(i + 128u)"),
            (binding, "binding = 1"),
        ):
            invalid = source.replace(before, after)
            assert source != invalid and not gles_fences.safe(
                invalid, name, native=False, output=output
            )
        pytest.importorskip("moderngl")
        response = gles_fences.compare(
            row.sources, ["fin"], name, row.companion_sources, output=output
        )
        assert "resource context" in response["unrun"]


@pytest.mark.parametrize("name", ["memoryBarrierImage", "memoryBarrierAtomicCounter"])
@pytest.mark.parametrize("guard", [False, True])
def test_resource_and_guard_are_checked_even_when_shader_words_agree(
    monkeypatch, name, guard
):
    np = pytest.importorskip("numpy")

    class Shader:
        def release(self):
            pass

    class Context:
        error = "GL_NO_ERROR"

        def compute_shader(self, _):
            return Shader()

    def dispatch(context, shader, inputs, initial, constants, *, groups):
        n = groups * 2
        written = np.frombuffer(inputs[0], np.uint32)[:n] * 3 + 7
        if name == "memoryBarrierImage":
            result = written[np.arange(n) ^ 1]
        else:
            assert n == 2
            result = written + 2
        return result.tobytes() + initial[result.nbytes :], False

    def changed(*_):
        modified = bytes(4)
        intact = bytes([2]) * 4
        observed = intact + modified if guard else modified + intact
        return lambda: observed, intact + intact, len(intact)

    monkeypatch.setattr(gles_compute, "_dispatch", dispatch)
    monkeypatch.setattr(gles_fences, "_image", changed)
    monkeypatch.setattr(gles_fences, "_counter", changed)
    actual = gles_fences._difference(Context(), "", name)
    if guard:
        assert actual == execution._BROKEN["memory-corruption"]
    else:
        assert actual == f"{execution.DIVERGED}\n{gles_fences.MISMATCH}"
