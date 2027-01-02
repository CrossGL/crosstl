"""Trace the actual triangle stages. The fixed partner cannot write the payload."""

import os
from dataclasses import replace
from itertools import permutations

import pytest

from tests.conformance import vulkan_hit
from tools.coverage import execution, vulkan_draws
from tools.coverage.model import PAIR, Result

from .construct_grammar import construct_feature
from .hit_queries import hit_rows


@pytest.mark.parametrize(
    "language,other", tuple(permutations(("glsl", "hlsl", "slang", "spirv"), 2))
)
@pytest.mark.parametrize("name", ["any-hit", "closest-hit"])
def test_triangle_checks_require_the_selected_stage(language, other, name):
    feature = construct_feature(language, name)
    row = Result(feature, "input", "supported", sources=("native", "translated"))
    pair = replace(row, direction=PAIR, into=other)
    assert execution.executable(row) and execution.executable(pair)
    assert vulkan_draws.accepts(replace(row, direction="output"))
    opposite = "any-hit" if name == "closest-hit" else "closest-hit"
    for change in (
        dict(stage=opposite),
        dict(group=construct_feature(language, opposite).group),
        dict(category="graphics"),
        dict(name=opposite),
        dict(language="rust"),
        dict(language="wgsl"),
        dict(extension="other"),
        dict(target="other"),
    ):
        assert not vulkan_draws.accepts(
            replace(row, feature=replace(feature, **change))
        )
    for invalid in (
        replace(pair, into="rust"),
        replace(pair, into="wgsl"),
        replace(pair, into=language),
        replace(pair, reference=other),
        replace(pair, partner_target="other"),
    ):
        assert not vulkan_draws.accepts(invalid)


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_triangle_stages_return_both_barycentrics_on_both_faces(tmp_path, monkeypatch):
    runtime, rows = hit_rows(
        tmp_path,
        ("any-hit", "closest-hit"),
        lambda name, language: construct_feature(language, name),
    )
    assert len(rows) == 12
    for row in rows:
        language = row.feature.language
        route = "to-" + row.into if row.direction == PAIR else row.direction
        folder = tmp_path / (language + "-" + route) / row.feature.name
        native = "native" if row.direction == "output" else "probe"
        assert row.sources == (
            (folder / f"{native}.{language}").read_text(),
            (folder / f"translated.{row.into or language}").read_text(),
        )

    def swapped(row, *, both=False):
        def swap(source):
            assert source.count("attributes.barycentrics") == 1
            return source.replace(
                "attributes.barycentrics", "attributes.barycentrics.yx"
            )

        native, translated = row.sources
        return replace(
            row, sources=(swap(native) if both else native, swap(translated))
        )

    checks, used = execution.run(
        [*rows, swapped(rows[2]), swapped(rows[11]), swapped(rows[0], both=True)],
        runtime.id,
        workers=1,
    )
    assert used == [runtime.id] and len(checks) == 15
    for row in checks[:12]:
        assert row.runtime == runtime.id and row.outcome == "supported"
    for row in checks[12:14]:
        assert row.runtime == runtime.id and row.outcome == "wrong"
        assert execution.failure(row.detail) == execution.DIVERGED
        assert "caller word 0" in row.detail
    assert not checks[14].runtime and "native probe diverged" in checks[14].unrun

    # A fixed closest-hit observer sees the wrong face even though both payloads agree.
    changed = vulkan_hit.TRIANGLE_OBSERVER.replace("gl_HitKindEXT", "0xfeu")
    assert changed != vulkan_hit.TRIANGLE_OBSERVER
    monkeypatch.setattr(vulkan_hit, "TRIANGLE_OBSERVER", changed)
    checks, _ = execution.run([rows[0]], runtime.id, workers=1)
    assert len(checks) == 1
    assert not checks[0].runtime and "native probe diverged" in checks[0].unrun
