"""Compare Chromium WebGL 2 and Mesa programs on their native APIs."""

import itertools
import os
from dataclasses import replace
from functools import lru_cache

import pytest

from tests.coverage.webgl_compilers import check_partners
from tools.coverage import execution, features, pairs, runner, webgl, webgl_textures

pytestmark = pytest.mark.skipif(
    not os.environ.get(webgl.PACKAGE), reason="WebGL 2 browser worker is not configured"
)


@lru_cache(maxsize=3)
def _catalog(language):
    return {f.name: f for f in features.load(language, offline=True)}


def _partners(target, names):
    catalog = _catalog(target)
    check_partners(target, (catalog[name] for name in names))
    return catalog


@pytest.fixture(autouse=True)
def _fresh_compiler_cache(monkeypatch, tmp_path, isolated_webgl):
    # Both GL targets compile the same native WebGL originals and projections.
    # Use the normal source, compiler, stage and profile key for this test only.
    # Every browser or Mesa batch still starts with a fresh context.
    monkeypatch.setattr(runner, "_verdicts", str(tmp_path))


def test_projected_fragments_on_the_real_browser_and_both_egl_contexts():
    catalog = _catalog("webgl")
    cases = []
    expected = []
    for target in ("glsl", "gles"):

        def add(row, expect):
            cases.append(row)
            expected.append((target, expect))

        changes = (
            ("integer-arithmetic", "iin[i]", "iin[1]"),
            ("matrix-product", "m * n", "n * m"),
            # Both vectors start with y = 0 at input zero. Selecting the
            # wrong one for the write and the read preserves the scalar.
            ("vector-array", "pts[j].y =", "if (iin[i] == 0) j = 2; pts[j].y ="),
            ("conditional-side-effect", "float(k), r, s", "float(k), r, s + 1.0"),
            ("struct-conditional", "iin[i] > 7", "iin[i] > 8"),
            ("early-return", "outp[i] = 0.0;", "outp[i] = 5.0;"),
            ("short-circuit-logic", "(-99.0)", "(-98.0)"),
            ("modf", "dot(a1,", "dot(a1.yxz,"),
            ("vector-matrix-product", "outp[i] =", "v += vec2(2.0, -1.0); outp[i] ="),
            ("vector-scalar-product", "outp[i] =", "w = w.yx; outp[i] ="),
            (
                "matrix-negation",
                "outp[i] =",
                "n[0][0] += 16.0; n[0][1] -= 1.0; outp[i] =",
            ),
            (
                "matrix-compound-assignment",
                "outp[i] =",
                "v.x += 16.0; v.y -= 1.0; outp[i] =",
            ),
            (
                "matrix-arithmetic",
                "outp[i] =",
                "r[1][0] += 10.0; r[1][1] -= 1.0; outp[i] =",
            ),
            (
                "vector-compound-assignment",
                "outp[i] =",
                "v.x += 64.0; v.y -= 1.0; outp[i] =",
            ),
            (
                "indexed-compound-assignment",
                "outp[i] =",
                "a[1] += 16.0; a[2] -= 1.0; outp[i] =",
            ),
            (
                "chained-assignment",
                "outp[i] =",
                "a += 32.0; b -= 1.0; outp[i] =",
            ),
            ("outerProduct", "outp[0], r[1]", "outp[0], r[0]"),
            ("isnan", "float(r.y)", "float(r.z)"),
            ("unpackHalf2x16", "unpackHalf2x16(a0)", "unpackHalf2x16(a0).yx"),
            # Destroy only the negative zero in the first lane.
            (
                "uintBitsToFloat",
                "uintBitsToFloat(a0)",
                "vec3(a0.x == 2147483648u ? 0.0 : uintBitsToFloat(a0.x), uintBitsToFloat(a0.yz))",
            ),
        )
        partners = _partners(target, (name for name, _, _ in changes))
        for name, old, changed in changes:
            f = catalog[name]
            row = pairs.run_pair(f, "webgl", target, partners[name])
            assert execution.executable(row), row
            add(row, "pass")
            native, shader = row.sources
            assert old in shader
            add(
                replace(row, sources=(native, shader.replace(old, changed))),
                execution.DIVERGED,
            )
            if name == "struct-conditional":
                # Corrupt the other selection in both shaders. Matching each
                # other is insufficient when the native witness is wrong.
                both = tuple(
                    src.replace("iin[i] & 1", "iin[i] & 0") for src in row.sources
                )
                assert all("iin[i] & 0" in src for src in both)
                add(replace(row, sources=(native, both[1])), execution.DIVERGED)
                add(replace(row, sources=both), "native")
            if name == "matrix-product":
                # Keep the reversed multiplication above and also corrupt
                # both lanes without changing their weighted sum.
                same_sum = shader.replace(
                    "outp[i] =", "v += vec2(2.0, -1.0); outp[i] ="
                )
                add(replace(row, sources=(native, same_sum)), execution.DIVERGED)
            matrices = {
                "matrix-negation": "np",
                "matrix-compound-assignment": "m",
                "matrix-arithmetic": "r",
            }.get(name)
            if matrices:
                # At sample eight, the sum alone loses seven of eight negation
                # flips, all four matrix update flips and three arithmetic flips.
                for matrix, column, row_index in itertools.product(
                    matrices, range(2), range(2)
                ):
                    field = f"{matrix}[{column}][{row_index}]"
                    flip = f"if (iin[i] == 8) {field} = uintBitsToFloat(floatBitsToUint({field}) ^ 1u); "
                    altered = shader.replace(old, flip + old)
                    add(replace(row, sources=(native, altered)), execution.DIVERGED)
                    if name == "matrix-arithmetic":
                        bad = native.replace(old, flip + old)
                        add(replace(row, sources=(bad, shader)), "native")
                if name == "matrix-arithmetic":
                    both = tuple(src.replace(old, changed) for src in row.sources)
                    add(replace(row, sources=both), "native")
            if name in {"vector-compound-assignment", "indexed-compound-assignment"}:
                # A change in just the intermediate flag or index and the
                # final write can cancel too. Check the native role separately.
                damage = (
                    "added = false; v.w -= 8.0; "
                    if name == "vector-compound-assignment"
                    else "a[3] += 16.0; k -= 1; "
                )
                both = tuple(src.replace(old, damage + old) for src in row.sources)
                add(replace(row, sources=(native, both[1])), execution.DIVERGED)
                add(replace(row, sources=both), "native")
            if name == "chained-assignment":
                # Breaking just the integer copy clears the flag. Compensate
                # with c so that the original scalar still agrees.
                place = "bool stored = "
                assert place in native and place in shader
                both = tuple(
                    src.replace(place, "j += 1; c += 2048.0; " + place)
                    for src in row.sources
                )
                add(replace(row, sources=(native, both[1])), execution.DIVERGED)
                add(replace(row, sources=both), "native")
                late = shader.replace(old, "if (iin[i] == 15) w.x += 1.0; " + old)
                add(replace(row, sources=(native, late)), execution.DIVERGED)
            if name == "integer-arithmetic":
                for needle, value in (
                    ("iin[32]", "iin[31]"),
                    ("location = 0", "location = 1"),
                ):
                    assert needle in shader
                    add(
                        replace(row, sources=(native, shader.replace(needle, value))),
                        execution.REBOUND,
                    )
                add(
                    replace(row, sources=(native, shader + "invalid;")),
                    execution.REJECTED,
                )
            if name in {"integer-arithmetic", "vector-array"}:
                assert old in native
                add(
                    replace(
                        row,
                        sources=(
                            native.replace(old, changed),
                            shader.replace(old, changed),
                        ),
                    ),
                    "native",
                )
    _assert_draws(cases, expected)


def test_highp_math_draws_the_original_on_both_devices():
    cases, expected = [], []
    for target in ("glsl", "gles"):
        for name in ("acos", "pow"):
            row = pairs.run_pair(
                _catalog("webgl")[name], "webgl", target, _catalog(target)[name]
            )
            assert execution.executable(row), row
            native, shader = row.sources
            store = "outp[i] = r;"
            assert store in shader and store in native
            # Rotate all three lanes in just the translation, then in both
            # programs. Agreement between bad shaders cannot establish a pass.
            bad = "outp[i] = r.zxy;"
            changed = shader.replace(store, bad)
            # A one-bit difference on only one component must also fail,
            # even though it fits within the native reference bounds.
            adjacent = shader.replace(
                store, "r.x = uintBitsToFloat(floatBitsToUint(r.x) + 1u); " + store
            )
            cases.extend(
                (
                    row,
                    replace(row, sources=(native, changed)),
                    replace(row, sources=(native, adjacent)),
                    replace(row, sources=(native.replace(store, bad), changed)),
                )
            )
            expected.extend(
                (
                    (target, "pass"),
                    (target, execution.DIVERGED),
                    (target, execution.DIVERGED),
                    (target, "native"),
                )
            )
    _assert_draws(cases, expected)


def test_projected_parameter_blocks_on_the_real_browser_and_both_egl_contexts():
    changes = (
        ("uniform-buffer", "fin[i] * scale", "fin[i] + scale", execution.DIVERGED),
        ("uniform-bool-vector", "!g.x", "g.x", execution.DIVERGED),
        ("uniform-array", "w[k]", "w[0]", execution.DIVERGED),
        (
            "uniform-row-major-array",
            "[crossgl_index * 2].x",
            "[crossgl_index * 2].z",
            execution.DIVERGED,
        ),
        ("uniform-struct-array", "lights[2]", "lights[3]", execution.REBOUND),
        (
            "uniform-row-major-matrix",
            "layout(row_major) mat3 m",
            "mat3 m",
            execution.REBOUND,
        ),
        (
            "uniform-cbuffer-vector",
            "float b0;\n    float b1;",
            "float b1;\n    float b0;",
            execution.REBOUND,
        ),
        ("uniform-std140-array", "e[2]", "e[3]", execution.REBOUND),
    )
    _check_bindings(changes, "uniform-buffer")


def test_projected_samplers_on_the_real_browser_and_both_egl_contexts():
    changes = (
        ("texture", "outp[i] = r;", "outp[i] = r.rgbb;", execution.DIVERGED),
        ("textureGrad", "a2, a3", "a2, vec2(0.0)", execution.DIVERGED),
        ("textureProjGrad", "a2, a3", "vec2(0.0), a3", execution.DIVERGED),
        (
            "textureProjLod",
            "u0, a1, a2",
            "u0, vec3(a1.xy * 0.5, a1.z), a2",
            execution.DIVERGED,
        ),
        ("textureSize", "u0, a1", "u0, 3 - a1", execution.DIVERGED),
        ("array-of-textures", ").y", ").x", execution.DIVERGED),
        ("texture-2d-array", "0.5, 1.0", "0.5, 2.0", execution.DIVERGED),
        ("texture-3d", "0.5, 0.5", "0.5, 0.125", execution.DIVERGED),
        ("texture-cube", "0.5, 1.0", "0.5, -1.0", execution.DIVERGED),
        ("texelFetch", "u0", "other", execution.REBOUND),
    )
    _check_bindings(changes, "array-of-textures")


def test_projected_texture_offsets_require_both_draws_on_the_real_contexts():
    cases, expected = [], []
    for target in ("glsl", "gles"):
        selected = {
            name: feature
            for name, feature in _catalog("webgl").items()
            if name in webgl_textures.NAMES and name.endswith("Offset")
        }
        partners = _partners(target, selected)
        for name, feature in selected.items():
            row = pairs.run_pair(feature, "webgl", target, partners[name])
            assert execution.executable(row), row
            native, shader = row.sources
            extra, shifted = row.companion_sources
            assert "ivec2(0, 0)" in shader
            assert "ivec2(1, (-1))" in shifted
            cases.extend(
                (
                    row,
                    replace(row, sources=(native, shifted)),
                    replace(row, companion_sources=(extra, shader)),
                )
            )
            expected.extend(
                (
                    (target, "pass"),
                    (target, execution.DIVERGED),
                    (target, execution.DIVERGED),
                )
            )
            if name == "texelFetchOffset":

                def change(shader):
                    assert "outp[i] = r;" in shader
                    return shader.replace("outp[i] = r;", "outp[i] = r.bgra;")

                cases.append(
                    replace(
                        row,
                        sources=(change(native), change(shader)),
                        companion_sources=(change(extra), change(shifted)),
                    )
                )
                expected.append((target, "native"))
    assert len(cases) == 44
    _assert_draws(cases, expected)


def test_projected_derivatives_on_the_real_browser_and_both_egl_contexts():
    catalog = _catalog("webgl")
    cases, expected = [], []
    for target in ("glsl", "gles"):
        changes = (("dFdx", "dFdy"), ("dFdy", "dFdx"), ("fwidth", "dFdx"))
        partners = _partners(target, (name for name, _ in changes))
        for name, wrong in changes:
            row = pairs.run_pair(catalog[name], "webgl", target, partners[name])
            assert execution.executable(row), row
            native, shader = row.sources
            extra, varying = row.companion_sources
            assert f"{name}(a0)" in shader and "gl_FragCoord" in varying
            assert "outp[0], a0.x" in shader
            cases.extend(
                (
                    row,
                    replace(row, sources=(native, shader.replace(f"{name}(a0)", "a0"))),
                    replace(row, sources=(native, shader.replace("a0.x", "a0.y"))),
                    replace(row, companion_sources=(extra, shader)),
                    replace(
                        row, companion_sources=(extra, varying.replace(name, wrong))
                    ),
                )
            )
            expected.append((target, "pass"))
            expected.extend([(target, execution.DIVERGED)] * 4)

            # The same fault in both programs agrees on zero derivatives
            # but must fail the independent gradient check.
            def swap(text):
                assert "outp[i] = r;" in text
                return text.replace("outp[i] = r;", "outp[i] = r.bgr;")

            cases.append(
                replace(
                    row,
                    sources=(swap(native), swap(shader)),
                    companion_sources=(swap(extra), swap(varying)),
                )
            )
            expected.append((target, "native"))
    assert len(cases) == 36
    _assert_draws(cases, expected)


def test_unmodified_webgl_fragments_on_the_real_browser_and_both_egl_contexts():
    catalog = _catalog("webgl")
    mutations = {
        "fragment": ("vec4(uv,", "vec4(uv.yx,"),
        "fragment-coordinate": (
            "gl_FragCoord.xy",
            "vec2(gl_FragCoord.x, 4.0 - gl_FragCoord.y)",
        ),
        "front-facing": ("gl_FrontFacing", "true"),
        "flat-interpolation": ("vec4(uv,", "vec4(uv.yx,"),
        "discard": ("discard;", ";"),
        "fragment-depth": ("0.25", "0.375"),
        "multiple-render-targets": ("uv.y, uv.x", "uv.x, uv.y"),
        "point-coordinate": ("gl_PointCoord", "gl_PointCoord.yx"),
    }
    more = {
        "discard": [
            (
                "discard;",
                "fragColor = vec4(-1.0, -2.0, -3.0, -4.0); return;",
                execution.DIVERGED,
            )
        ],
        "flat-interpolation": [("flat in", "in", execution.REJECTED)],
        "fragment": [("location = 0", "location = 1", execution.REBOUND)],
        "point-coordinate": [
            (
                "gl_PointCoord",
                "vec2(gl_PointCoord.x, 1.0 - gl_PointCoord.y)",
                execution.DIVERGED,
            ),
            ("uv.x", "uv.y", execution.DIVERGED),
        ],
        "fragment-depth": [
            ("uv.x", "uv.y", execution.DIVERGED),
            ("vec4(uv,", "vec4(uv.yx,", execution.DIVERGED),
            ("gl_FragDepth =", "float removed =", execution.REBOUND),
        ],
        "multiple-render-targets": [
            ("vec4(uv,", "vec4(uv.yx,", execution.DIVERGED),
            ("uv.x, 1.0, 1.0", "uv.x, 1.0, 0.0", execution.DIVERGED),
            ("location = 1", "location = 2", execution.REBOUND),
        ],
    }
    cases, expected = [], []
    for target in ("glsl", "gles"):
        partners = _partners(target, mutations)
        for name, (before, after) in mutations.items():
            row = pairs.run_pair(catalog[name], "webgl", target, partners[name])
            assert execution.executable(row), row
            native, shader = row.sources
            assert before in native and before in shader
            bad = shader.replace(before, after)
            cases.extend(
                (
                    row,
                    replace(row, sources=(native, bad)),
                    replace(row, sources=(native.replace(before, after), bad)),
                )
            )
            expected.extend(
                (
                    (target, "pass"),
                    (target, execution.DIVERGED),
                    (target, "native"),
                )
            )
            for original, changed, verdict in more.get(name, ()):
                assert original in shader
                cases.append(
                    replace(row, sources=(native, shader.replace(original, changed)))
                )
                expected.append((target, verdict))
    assert len(cases) == 70
    # These original fragments already store both views. Keep them in
    # the same two browser batches as the single-view fragments.
    name = "view-index"
    faults = []
    for target in ("glsl", "gles"):
        row = pairs.run_pair(catalog[name], "webgl", target, _catalog(target)[name])
        assert execution.executable(row), row
        native, shader = row.sources
        first, second = "float(gl_ViewID_OVR)", "float(uint(CROSSGL_VIEW_INDEX))"
        assert native.count(first) == shader.count(second) == 1
        cases.append(row)
        expected.append((target, "pass"))
        faults.append(None)
        for value, component in (("0.0", 66), ("1.0", 2), ("1.0 - {}", 2)):
            # Fixing the index at zero affects only the second view.
            faults.extend([component] * 3)
            left = native.replace(first, value.format(first))
            right = shader.replace(second, value.format(second))
            cases.extend(
                (
                    replace(row, sources=(left, shader)),
                    replace(row, sources=(native, right)),
                    replace(row, sources=(left, right)),
                )
            )
            expected.extend(
                ((target, "native"), (target, execution.DIVERGED), (target, "native"))
            )
    assert len(cases) == 90
    results = _assert_draws(cases, expected)
    for row, component in zip(results[70:], faults, strict=True):
        if component is None:
            assert "Two views verified on layers 1 and 2" in row.detail
        else:
            assert f"Component {component} " in (row.unrun or row.detail), row


def test_webgl_vertex_feedback_on_the_real_browser_and_both_egl_contexts():
    catalog = _catalog("webgl")
    changes = {
        "vertex": [
            ("position * 2.0", "position * 1.0"),
            ("position * 2.0", "position.zwxy * 2.0"),
            ("position * 2.0", "vec4(position.xyz * 2.0, position.w)"),
        ],
        "point-size": [
            ("gl_PointSize = 2.0", "gl_PointSize = 1.0"),
            ("position * 2.0", "position * 1.0"),
            ("gl_PointSize = 2.0", "gl_PointSize = 2.0 + float(gl_InstanceID)"),
        ],
        "vertex-index": [
            ("gl_VertexID", x) for x in ("gl_InstanceID", "0", "gl_VertexID % 2")
        ],
        "instance-index": [
            ("gl_InstanceID", x) for x in ("gl_VertexID", "0", "1 - gl_InstanceID")
        ],
    }
    cases, expected = [], []
    for target in ("glsl", "gles"):
        partners = _partners(target, changes)
        for name, mutations in changes.items():
            row = pairs.run_pair(catalog[name], "webgl", target, partners[name])
            assert execution.executable(row), row
            native, shader = row.sources
            cases.append(row)
            expected.append((target, "pass"))
            for before, after in mutations:
                assert before in shader
                cases.append(
                    replace(row, sources=(native, shader.replace(before, after)))
                )
                expected.append((target, execution.DIVERGED))
            moved = shader.replace("location = 0", "location = 1")
            cases.append(replace(row, sources=(native, moved)))
            expected.append((target, execution.REBOUND))
            before, after = mutations[0]
            assert before in native
            cases.append(
                replace(
                    row,
                    sources=(
                        native.replace(before, after),
                        shader.replace(before, after),
                    ),
                )
            )
            expected.append((target, "native"))
    assert len(cases) == 48
    _assert_draws(cases, expected)


def _check_bindings(changes, bad_reference):
    catalog = _catalog("webgl")
    cases, expected = [], []
    for target in ("glsl", "gles"):
        partners = _partners(target, (change[0] for change in changes))
        for name, old, changed, failure in changes:
            row = pairs.run_pair(catalog[name], "webgl", target, partners[name])
            assert execution.executable(row), row
            native, shader = row.sources
            assert old in shader
            other = shader.replace(old, changed)
            cases.extend((row, replace(row, sources=(native, other))))
            expected.extend(((target, "pass"), (target, failure)))
            if name == bad_reference:
                assert old in native
                cases.append(
                    replace(row, sources=(native.replace(old, changed), other))
                )
                expected.append((target, "native"))
    _assert_draws(cases, expected)


def _assert_draws(cases, expected):
    from tools.coverage import issues, webgl_pairs

    results, used = execution.run(cases)
    assert set(used) == {webgl.RUNTIME, *webgl_pairs.DEVICES.values()}
    for row, (target, expect) in zip(results, expected, strict=True):
        if expect == "native":
            assert not row.runtime and "native probe diverged" in row.unrun, row
            continue
        assert row.runtime == webgl_pairs.device(target) and not row.linked, row
        assert (
            "Chromium" in row.detail
            and "SwiftShader" in row.detail
            and "Mesa" in row.detail
        )
        if expect == "pass":
            assert row.outcome == "supported", row
            if row.feature.name in {"acos", "pow"}:
                assert "unchanged WebGL shader" in row.detail
                assert "of 64 components" in row.detail
            elif row.feature.name in {"dFdx", "dFdy", "fwidth"}:
                assert "uniform derivative" in row.detail
                assert "varying derivative" in row.detail
            elif row.companion_sources:
                assert "offset (0, 0)" in row.detail and "offset (1, -1)" in row.detail
        else:
            assert row.outcome == "wrong" and expect in row.detail, row
            assert issues.device_check(row.detail) == ("runtime", row.runtime)
    return results


def test_invariant_position_on_the_browser_and_both_egl_contexts(monkeypatch):
    from tools.coverage import issues, webgl_pairs

    name = "invariant-position"
    original = _catalog("webgl")[name]
    qualifier = "invariant gl_Position;"
    cases, expected = [], []
    for target in ("glsl", "gles"):
        row = pairs.run_pair(original, "webgl", target, _catalog(target)[name])
        assert execution.executable(row), row
        native, shader = row.sources
        assert qualifier in native and qualifier in shader
        reference = native.replace(qualifier, "")
        dropped = shader.replace(qualifier, "")
        assert "position * 2.0" in native and "position * 2.0" in shader
        for source, translated, verdict in (
            (native, shader, "pass"),
            (native, dropped, execution.LOST_INVARIANCE),
            (
                native,
                shader.replace(qualifier, f"/* {qualifier} */"),
                execution.LOST_INVARIANCE,
            ),
            (
                native,
                shader.replace(qualifier, f"#if 0\n{qualifier}\n#endif"),
                execution.LOST_INVARIANCE,
            ),
            (
                native,
                shader.replace(qualifier, "invariant out vec4 decoy;"),
                execution.LOST_INVARIANCE,
            ),
            (reference, shader, "native"),
            (reference, dropped, "native"),
            (
                native,
                shader.replace("position * 2.0", "position * 1.0"),
                execution.DIVERGED,
            ),
            (native, shader.replace("location = 0", "location = 1"), execution.REBOUND),
        ):
            cases.append(replace(row, sources=(source, translated)))
            expected.append((target, verdict))
    # Prove dropping only the guarantee is numerically invisible on both drivers.
    judge = webgl._judge
    records = {}

    def observe(row, identity, pair, **kwargs):
        records[row.into, row.sources] = pair
        return judge(row, identity, pair, **kwargs)

    monkeypatch.setattr(webgl, "_judge", observe)
    results, used = execution.run(cases)
    assert set(used) == {webgl.RUNTIME, *webgl_pairs.DEVICES.values()}
    for row, (target, verdict) in zip(results, expected, strict=True):
        if verdict not in (execution.DIVERGED, execution.REBOUND):
            before, after = records[target, row.sources]
            assert before["values"] == after["values"] == list(webgl._positions(name))
        if verdict == "native":
            assert (
                not row.runtime
                and "native probe has no verified invariant position" in row.unrun
            ), row
            continue
        assert row.runtime == webgl_pairs.device(target) and not row.linked, row
        assert "SwiftShader" in row.detail and "Mesa" in row.detail
        if verdict == "pass":
            assert row.outcome == "supported", row
        else:
            assert (
                row.outcome == "wrong" and execution.failure(row.detail) == verdict
            ), row
            assert issues.device_check(row.detail) == ("runtime", row.runtime)


def test_centroid_at_partial_pixels_on_the_browser_and_both_egl_contexts(monkeypatch):
    from tools.coverage import webgl_pairs

    name = "centroid-interpolation"
    original = _catalog("webgl")[name]
    cases, expected = [], []
    qualifier = "centroid in vec2 uv;"

    def altered(text):
        assert "vec4(uv," in text
        # Only the four partial pixels have u + v above 0.8.
        return text.replace(
            "vec4(uv,", "vec4(uv.x + (uv.x + uv.y > 0.8 ? 1.0 : 0.0), uv.y,"
        )

    def dropped(text):
        assert qualifier in text
        return text.replace(qualifier, "/* centroid in vec2 uv; */ in vec2 uv;")

    def compensated(text):
        # The pixel center plus this offset reproduces all 64 values on
        # the reference and on both targets, even without the qualifier.
        return dropped(text).replace(
            "vec4(uv,",
            "vec4(uv - (gl_FragCoord.x + gl_FragCoord.y == 4.0"
            " ? vec2(0.03125, 0.09375) : vec2(0.0)),",
        )

    for target in ("glsl", "gles"):
        row = pairs.run_pair(original, "webgl", target, _catalog(target)[name])
        assert execution.executable(row), row
        native, shader = row.sources
        for a, b, verdict in (
            (native, shader, "pass"),
            (altered(native), shader, "native"),
            (native, altered(shader), "wrong"),
            (altered(native), altered(shader), "both"),
            (dropped(native), shader, "reference qualifier"),
            (native, dropped(shader), "translation qualifier"),
            (native, compensated(shader), "compensated target qualifier"),
            (compensated(native), shader, "compensated native qualifier"),
        ):
            cases.append(replace(row, sources=(a, b)))
            expected.append((target, verdict))

    judge = webgl._judge
    records = {}

    def observe(row, identity, pair, **kwargs):
        records[row.into, row.sources] = pair
        return judge(row, identity, pair, **kwargs)

    monkeypatch.setattr(webgl, "_judge", observe)
    results, used = execution.run(cases)
    assert set(used) == {webgl.RUNTIME, *webgl_pairs.DEVICES.values()}
    clean = list(webgl._pixels(name))
    for row, (target, verdict) in zip(results, expected, strict=True):
        source, translated = records[target, row.sources]
        if verdict.endswith("qualifier"):
            if verdict.startswith("compensated"):
                assert source["values"] == translated["values"] == clean
            assert (
                not row.runtime and "cannot verify the centroid input" in row.unrun
            ), row
            continue
        assert translated["centroid"] is True
        for reply, damaged in (
            (source, verdict in ("native", "both")),
            (translated, verdict in ("wrong", "both")),
        ):
            changed = [
                i
                for i, (pixel, want) in enumerate(
                    zip(reply["values"], clean, strict=True)
                )
                if pixel != want
            ]
            assert changed == ([12, 24, 36, 48] if damaged else []), row
        if verdict in ("native", "both"):
            assert not row.runtime and "native probe diverged" in row.unrun, row
        else:
            assert row.runtime == webgl_pairs.device(target), row
            assert row.outcome == ("wrong" if verdict == "wrong" else "supported"), row
            if verdict == "wrong":
                assert execution.failure(row.detail) == execution.DIVERGED
                assert "Component 12 " in row.detail


def test_glsl_es_fragments_and_their_webgl_translations():
    from tools.coverage import webgl_from_gles

    # Damage the input and output identically as well as independently.
    # Even when the resulting images agree, neither satisfies the host.
    changes = {
        "centroid-interpolation": ("vec4(uv,", "vec4(uv.yx,", 4),
        "discard": ("discard;", ";", 0),
        "flat-interpolation": ("vec4(uv,", "vec4(uv.yx,", 0),
        "fragment": ("vec4(uv,", "vec4(uv.yx,", 4),
        "fragment-coordinate": ("gl_FragCoord.z", "0.75", 2),
        "fragment-depth": ("0.25", "0.375", 0),
        "front-facing": ("gl_FrontFacing", "true", 66),
        "multiple-render-targets": ("uv.x, 1.0, 1.0", "uv.x, 0.0, 1.0", 66),
        "point-coordinate": ("uv.x, 1.0", "uv.y, 1.0", 2),
    }
    assert changes.keys() | {"view-index"} == webgl_from_gles.FRAGMENTS
    cases = []
    for name, (before, after, _) in changes.items():
        row = pairs.run_pair(
            _catalog("gles")[name], "gles", "webgl", _catalog("webgl")[name]
        )
        assert execution.executable(row), row
        native, shader = row.sources
        old = before.replace("uv", "cgl_location_0")
        new = after.replace("uv", "cgl_location_0")
        assert native.count(before) == shader.count(old) == 1
        bad_native = native.replace(before, after)
        bad_shader = shader.replace(old, new)
        cases.extend(
            (
                row,
                replace(row, sources=(native, bad_shader)),
                replace(row, sources=(bad_native, shader)),
                replace(row, sources=(bad_native, bad_shader)),
            )
        )
    # A constant can pass all sixteen pixels of one layer. Check both
    # layers, reversed indices, and both shaders damaged in the same way.
    name = "view-index"
    view = pairs.run_pair(
        _catalog("gles")[name], "gles", "webgl", _catalog("webgl")[name]
    )
    assert execution.executable(view)
    native, shader = view.sources
    first, second = "float(gl_ViewID_OVR)", "float(uint(int(gl_ViewID_OVR)))"
    assert native.count(first) == shader.count(second) == 1
    view_start = len(cases)
    cases.append(view)
    for value in ("0.0", "1.0", "1.0 - {}"):
        left = native.replace(first, value.format(first))
        right = shader.replace(second, value.format(second))
        cases.extend(
            (
                replace(view, sources=(native, right)),
                replace(view, sources=(left, shader)),
                replace(view, sources=(left, right)),
            )
        )
    centroid = next(r for r in cases if r.feature.name == "centroid-interpolation")
    native, shader = centroid.sources
    assert "centroid in" in shader
    cases.append(
        replace(
            centroid,
            sources=(native, shader.replace("centroid in", "/* centroid */ in")),
        )
    )
    # The companion binds location zero only, regardless of translated names.
    row = next(r for r in cases if r.feature.name == "fragment")
    native, shader = row.sources
    cases.append(
        replace(
            row, sources=(native, shader.replace("cgl_location_0", "cgl_location_1"))
        )
    )
    assert len(cases) == 48
    results, used = execution.run(cases)
    assert set(used) == set(webgl_from_gles.DEVICES)
    assert len(results) == len(cases)
    assert [r.sources for r in results] == [r.sources for r in cases]
    for index, (name, (_, _, slot)) in enumerate(changes.items()):
        good, bad, source, both = results[4 * index : 4 * index + 4]
        assert good.feature.name == name
        assert good.runtime == bad.runtime == webgl_from_gles.RUNTIME
        assert good.outcome == "supported" and not good.unrun
        assert "OpenGL ES 3.2" in good.detail and "SwiftShader" in good.detail
        assert bad.outcome == "wrong" and execution.DIVERGED in bad.detail
        assert f"Component {slot} is " in bad.detail
        assert source.unrun == both.unrun
        for changed in (source, both):
            assert changed.outcome == "supported" and not changed.runtime
            assert (
                f"native probe diverged from the expected output\nComponent {slot} is "
                in changed.unrun
            )
    good = results[view_start]
    assert good.outcome == "supported" and good.runtime == webgl_from_gles.RUNTIME
    assert "Two views verified" in good.detail
    for index, slot in enumerate((66, 2, 2)):
        start = view_start + 1 + 3 * index
        bad, source, both = results[start : start + 3]
        assert bad.runtime == webgl_from_gles.RUNTIME and bad.outcome == "wrong"
        assert (
            execution.DIVERGED in bad.detail and f"Component {slot} is " in bad.detail
        )
        assert not source.runtime and not both.runtime
        assert (
            source.unrun == both.unrun
            and f"native probe diverged from the expected output\nComponent {slot} is "
            in source.unrun
        )
    assert (
        not results[-2].runtime
        and "cannot verify the centroid input of the translation" in results[-2].unrun
    )
    assert results[-1].outcome == "wrong"
    assert results[-1].runtime == webgl_from_gles.RUNTIME
    assert execution.REJECTED in results[-1].detail


def test_glsl_es_vertex_feedback_and_compiled_invariance(monkeypatch):
    from tools.coverage import webgl_from_gles as host

    faults = {
        "vertex": ("position *", "position.yxzw *", 0),
        "vertex-index": ("gl_VertexID", "gl_InstanceID", 4),
        "instance-index": ("gl_InstanceID", "gl_VertexID", 4),
        "point-size": (
            "gl_PointSize = 2.0",
            "gl_PointSize = 2.0 + float(gl_InstanceID)",
            19,
        ),
        "invariant-position": ("position *", "position.yxzw *", 0),
    }
    assert faults.keys() == host.VERTICES
    cases, expected = [], []

    def check(sources, verdict):
        cases.append(replace(row, sources=sources))
        expected.append(verdict)

    for name, (old, change, _) in faults.items():
        row = pairs.run_pair(
            _catalog("gles")[name], "gles", "webgl", _catalog("webgl")[name]
        )
        assert execution.executable(row), row
        native, target = row.sources
        assert native.count(old) == target.count(old) == 1
        left, right = native.replace(old, change), target.replace(old, change)
        check((native, target), "pass")
        check((native, right), execution.DIVERGED)
        check((left, target), "native")
        check((left, right), "native")
        check(
            (native, target.replace("location = 0", "location = 1")), execution.REBOUND
        )
        check((native.replace("location = 0", "location = 1"), target), "binding")
        if name == "vertex":
            check((native, target.replace("position", "other")), execution.REBOUND)
            alias = target.replace(
                "void main()", "layout(location = 0) in vec4 second;\nvoid main()"
            )
            check(
                (native, alias.replace("position *", "(position + second) *")),
                execution.REJECTED,
            )
            extra = target.replace("void main()", "uniform float bias; void main()")
            check(
                (native, extra.replace("position *", "(position + bias) *")),
                execution.REBOUND,
            )
        if name == "invariant-position":
            qualifier = "invariant gl_Position;"
            assert qualifier in native and qualifier in target
            for replacement in (
                "",
                f"/* {qualifier} */",
                f"#if 0\n{qualifier}\n#endif",
                "invariant out vec4 decoy;",
            ):
                check(
                    (native, target.replace(qualifier, replacement)),
                    execution.LOST_INVARIANCE,
                )
                check((native.replace(qualifier, replacement), target), "unverified")
    # Removing only Invariant cannot be detected from any numeric difference.
    judge = webgl._judge
    records = {}

    def observe(row, identity, pair, **kwargs):
        records[row.feature.name, row.sources] = pair
        return judge(row, identity, pair, **kwargs)

    monkeypatch.setattr(webgl, "_judge", observe)
    results, used = execution.run(cases)
    assert set(used) == set(host.DEVICES)
    for case, result, verdict in zip(cases, results, expected, strict=True):
        assert case.sources == result.sources
        name = result.feature.name
        if verdict in ("pass", "unverified", execution.LOST_INVARIANCE):
            before, after = records[name, result.sources]
            assert before["values"] == after["values"] == list(webgl._positions(name))
        component = f"Component {faults[name][2]} is "
        if verdict in {"native", "binding", "unverified"}:
            assert result.outcome == "supported" and not result.runtime, result
            assert "its native probe" in result.unrun
            if verdict == "native":
                assert "diverged" in result.unrun and component in result.unrun
            elif verdict == "binding":
                assert "position at location 0" in result.unrun
            else:
                assert "no verified invariant position" in result.unrun
            continue
        assert result.runtime == host.RUNTIME and not result.unrun, result
        assert "OpenGL ES 3.2" in result.detail and "SwiftShader" in result.detail
        if verdict == "pass":
            assert result.outcome == "supported"
            if name == "invariant-position":
                assert "ANGLE module and glslang vertex tree" in result.detail
        else:
            assert (
                result.outcome == "wrong"
                and execution.failure(result.detail) == verdict
            ), result
            if verdict == execution.DIVERGED:
                assert component in result.detail


def test_glsl_es_fragment_functions_and_their_original_colors(tmp_path):
    from tools.coverage import webgl_es_functions as functions
    from tools.coverage import webgl_from_gles as host

    cases, faults = [], []
    for name in sorted(functions.NAMES):
        row = pairs.run_pair(
            _catalog("gles")[name], "gles", "webgl", _catalog("webgl")[name]
        )
        assert execution.executable(row), row
        cases.append(row)
        for program, role in host._passes(row):
            if role == "original":
                before, after = "color = vec4(0.0);", "color = vec4(1.0);"
            elif role == "gradient":
                before, after = "gl_FragCoord.x", "gl_FragCoord.y"
            elif role == "offset":
                before, after = "ivec2(1,", "ivec2(0,"
            elif name.startswith("texture"):
                before, after = "outp[i] = r;", "outp[i] = r.yxzw;"
            else:
                before, after = "outp[0], a0.x", "outp[0], a0.y"
            left, right = program.sources
            assert left.count(before) == right.count(before) == 1
            a, b = left.replace(before, after), right.replace(before, after)
            for bad in ((left, b), (a, right), (a, b)):
                # At the eligibility boundary, changed source text cannot
                # earn credit. Exercise the drivers below that boundary too.
                field = {"original": "sources", "projected": "projected_colors"}.get(
                    role, "companion_sources"
                )
                assert not execution.executable(replace(row, **{field: bad}))
                faults.append((len(faults), replace(program, sources=bad), role))
    results, used = execution.run(cases)
    assert set(used) == set(host.DEVICES)
    for before, after in zip(cases, results, strict=True):
        assert after.runtime == host.RUNTIME and after.outcome == "supported", after
        assert before.sources == after.sources
        assert before.projected_colors == after.projected_colors
        assert before.companion_sources == after.companion_sources
        for _, role in host._passes(before):
            assert f"{before.feature.name} {role} draw." in after.detail
    assert len(faults) == 57
    sample = next(r for r in cases if r.feature.name == "texture")
    left, right = sample.projected_colors
    for sources in (
        (left.replace("binding = 8", "binding = 7"), right),
        (left.replace("binding = 0", "binding = 1"), right),
        (left, right.replace("u0", "u1")),
        (left, right.replace("uniform B0", "uniform other")),
        (left, right.replace("location = 0", "location = 1")),
    ):
        assert not host.accepts(replace(sample, projected_colors=sources))
        faults.append((len(faults), replace(sample, sources=sources), "projected"))
    checked = dict(host._draws(faults, tmp_path / "damaged"))
    assert len(checked) == len(faults) == 62
    for i in range(0, 57, 3):
        target, native, both = (checked[i + j] for j in range(3))
        assert target.outcome == "wrong" and target.runtime == host.RUNTIME
        assert execution.failure(target.detail) == execution.DIVERGED
        assert (
            native.unrun == both.unrun and "its native probe diverged" in native.unrun
        )
        assert not native.runtime and not both.runtime

    for i in (57, 58):
        assert not checked[i].runtime and "native probe did not run" in checked[i].unrun
    for i in (59, 60, 61):
        assert checked[i].runtime == host.RUNTIME and checked[i].outcome == "wrong"
        assert execution.failure(checked[i].detail) == execution.REBOUND


def test_unmodified_vulkan_fragments_and_their_webgl_translations():
    runtime = "vulkan-lavapipe-to-webgl2-swiftshader"
    rows = []
    clean, faults, broken_links, zero_signs = [], [], [], []

    def change(row, before, after):
        original, translated = row.sources
        assert original.count(before) == translated.count(before) == 1
        a, b = original.replace(before, after), translated.replace(before, after)
        faults.append(len(rows))
        for texts in ((original, b), (a, translated), (a, b)):
            rows.append(replace(row, sources=texts))

    for source in ("glsl", "hlsl", "slang", "wgsl"):
        catalog = _catalog(source)
        varying = "cgl_location_0" if source == "glsl" else "uv"
        for name in ("fragment", "multiple-render-targets"):
            row = pairs.run_pair(
                catalog[name], source, "webgl", _catalog("webgl")[name]
            )
            assert execution.executable(row), row
            original, translated = row.sources
            clean.append(len(rows))
            rows.append(row)
            change(row, ", 0.0, 1.0)", ", 0.5, 1.0)")
            if name == "multiple-render-targets":
                change(row, ".x, 1.0, 1.0)", ".x, 0.25, 1.0)")
            else:
                # Numeric JSON would fold the changed sign back to zero.
                signed = translated.replace(
                    ", 0.0, 1.0)", ", uintBitsToFloat(0x80000000u), 1.0)"
                )
                zero_signs.append(len(rows))
                rows.append(replace(row, sources=(original, signed)))
                broken_links.append(len(rows))
                rows.append(
                    replace(
                        row, sources=(original, translated.replace(varying, "other"))
                    )
                )

    results, used = execution.run(rows, runtime)
    assert set(used) == {"vulkan-lavapipe", webgl.RUNTIME}
    for i in clean:
        good = results[i]
        assert good.runtime == runtime and good.outcome == "supported"
        assert good.sources == rows[i].sources
        assert "llvmpipe" in good.detail and "SwiftShader" in good.detail
    for i in faults:
        target, native, both = results[i : i + 3]
        assert target.outcome == "wrong" and target.runtime == runtime
        assert execution.failure(target.detail) == execution.DIVERGED
        assert native.unrun == both.unrun
        assert "its native probe diverged" in native.unrun
        assert not native.runtime and not both.runtime
    for i in zero_signs:
        assert results[i].runtime == runtime and results[i].outcome == "wrong"
        assert execution.failure(results[i].detail) == execution.DIVERGED
        assert "Component 2 is 0x80000000, expected 0x00000000." in results[i].detail
    for i in broken_links:
        assert results[i].runtime == runtime and results[i].outcome == "wrong"
        assert execution.failure(results[i].detail) == execution.REJECTED


def test_webgl_uses_the_vulkan_winding_depth_and_provoking_vertices():
    runtime = "vulkan-lavapipe-to-webgl2-swiftshader"
    rows = []
    groups = []
    extra = []

    def change(shader, old, new):
        assert shader.count(old) == 1, shader
        return shader.replace(old, new)

    for source in ("glsl", "hlsl", "slang", "wgsl"):
        catalog = _catalog(source)
        varying = "cgl_location_0" if source == "glsl" else "uv"
        for name in (
            "discard",
            "front-facing",
            "flat-interpolation",
            "fragment-coordinate",
        ):
            row = pairs.run_pair(
                catalog[name], source, "webgl", _catalog("webgl")[name]
            )
            assert execution.executable(row), row
            original, translated = row.sources
            if name == "discard":
                original_edit = webgl_edit = (".x < 0.5", ".x >= 0.5")
                # This store is invisible against just the Vulkan background.
                hidden = change(
                    translated,
                    "discard;",
                    "fragColor = vec4(-11., -12., -13., -14.); return;",
                )
                extra.append((len(rows), False))
                rows.append(replace(row, sources=(original, hidden)))
            elif name == "front-facing":
                webgl_edit = ("gl_FrontFacing", "!gl_FrontFacing")
                original_edit = {
                    "glsl": webgl_edit,
                    "wgsl": (", front);", ", !front);"),
                }.get(source, ("front ?", "!front ?"))
            elif name == "flat-interpolation":
                original_edit = ("(uv, 0.0, 1.0)", "(uv.yx, 0.0, 1.0)")
                webgl_edit = tuple(s.replace("uv", varying) for s in original_edit)
                # The ordinary browser triangle has a zero flat x component.
                hidden = change(
                    translated,
                    webgl_edit[0],
                    f"({varying}.x * 2.0, {varying}.y, 0.0, 1.0)",
                )
                extra.append((len(rows), True))
                rows.append(replace(row, sources=(original, hidden)))
            else:
                webgl_edit = ("gl_FragCoord.xy", "gl_FragCoord.yx")
                original_edit = (
                    webgl_edit if source == "glsl" else ("position.xy", "position.yx")
                )
                hidden = change(translated, "gl_FragCoord.z", "0.5")
                extra.append((len(rows), True))
                rows.append(replace(row, sources=(original, hidden)))

            a = change(original, *original_edit)
            b = change(translated, *webgl_edit)
            groups.append(len(rows))
            rows.extend(
                (
                    row,
                    replace(row, sources=(original, b)),
                    replace(row, sources=(a, translated)),
                    replace(row, sources=(a, b)),
                )
            )

    results, used = execution.run(rows, runtime)
    assert set(used) == {"vulkan-lavapipe", webgl.RUNTIME}
    assert len(results) == len(rows) == 76
    for i in groups:
        good, translated, native, both = results[i : i + 4]
        assert good.runtime == runtime and good.outcome == "supported"
        assert good.sources == rows[i].sources
        assert "llvmpipe" in good.detail and "SwiftShader" in good.detail
        assert translated.runtime == runtime and translated.outcome == "wrong"
        assert execution.failure(translated.detail) == execution.DIVERGED
        assert "its native probe diverged" in native.unrun
        assert not native.runtime and not both.runtime and native.unrun == both.unrun
    for i, quad in extra:
        assert results[i].runtime == runtime and results[i].outcome == "wrong"
        assert execution.failure(results[i].detail) == execution.DIVERGED
        assert ("Vulkan geometry" in results[i].detail) == quad
