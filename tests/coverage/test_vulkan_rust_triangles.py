"""Preserve the original Rust triangle hit programs in both translation directions."""

import os
from dataclasses import replace

import pytest

from tools.coverage import execution, lowering, rustgpu, vulkan_callables
from tools.coverage.model import PAIR

from .construct_grammar import construct_feature
from .hit_queries import checked_hit_rows


def _jobs():
    for name in ("any-hit", "closest-hit"):
        rust = construct_feature("rust", name)
        yield rust, "input", "rust"
        yield rust, "output", "rust"
        for language in vulkan_callables.LANGUAGES:
            other = construct_feature(language, name)
            yield rust, PAIR, language, other
            yield other, PAIR, "rust", rust


def _swap(source, vector):
    xy = f"{vector}.x, {vector}.y"
    assert source.count(xy) == 1
    return source.replace(xy, f"{vector}.y, {vector}.x")


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_rust_triangle_stages_use_the_checked_binaries(tmp_path):
    if not lowering.can_lower("rust"):
        pytest.skip("requires rust-gpu and spirv-dis")
    runtime, rows = checked_hit_rows(tmp_path, list(_jobs()))
    assert len(rows) == 20
    routes = {}
    for row in rows:
        language, name = row.feature.language, row.feature.name
        profile = row.feature.target if language == "rust" else row.partner_target
        assert profile == rustgpu.RAY_PROFILES[name]
        route = "to-" + row.into if row.direction == PAIR else row.direction
        folder = tmp_path / (language + "-" + route) / name
        stem = "native" if row.direction == "output" else "probe"
        (original,) = folder.glob(stem + ".*")
        (translated,) = folder.glob("translated.*")
        assert row.sources == (original.read_text(), translated.read_text())
        routes[language, route, name] = row

    def swapped(row, vector, *, both=False):
        original, translated = row.sources
        if both:
            original = _swap(original, "attributes")
        return replace(row, sources=(original, _swap(translated, vector)))

    controls = [
        swapped(routes["rust", "to-slang", "any-hit"], "attributes.barycentrics"),
        swapped(routes["glsl", "to-rust", "closest-hit"], "(*attributes)"),
        swapped(routes["rust", "input", "any-hit"], "(*attributes)", both=True),
    ]
    checks, used = execution.run([*rows, *controls], runtime.id, workers=1)
    assert used == [runtime.id] and len(checks) == 23
    for row in checks[:20]:
        assert row.runtime == runtime.id and row.outcome == "supported"
    for row in checks[20:22]:
        assert row.runtime == runtime.id and row.outcome == "wrong"
        assert execution.failure(row.detail) == execution.DIVERGED
        assert "caller word 0" in row.detail
    assert not checks[22].runtime and "native probe diverged" in checks[22].unrun
