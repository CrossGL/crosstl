"""Trace the original GLSL and SPIR-V triangle shaders and their translations."""

import os
import re
from dataclasses import replace

import pytest

from tools.coverage import execution, spirv_input
from tools.coverage.model import PAIR

from .construct_grammar import construct_feature
from .hit_queries import checked_hit_rows


def _triangle_jobs():
    # HLSL and Slang alone are covered by test_vulkan_triangle_hits.
    languages = ("glsl", "hlsl", "slang", "spirv")
    for name in ("any-hit", "closest-hit"):
        for language in languages:
            feature = construct_feature(language, name)
            if language in ("glsl", "spirv"):
                for direction in ("input", "output"):
                    yield feature, direction, language
            for other in languages:
                if language != other and {language, other} & {"glsl", "spirv"}:
                    yield feature, PAIR, other, construct_feature(other, name)


def _check_sources(tmp_path, row):
    language = row.feature.language
    route = "to-" + row.into if row.direction == PAIR else row.direction
    folder = tmp_path / (language + "-" + route) / row.feature.name
    if language == "spirv" and row.direction == "output":
        native = spirv_input.build(row.feature).source
    else:
        stem = "native" if row.direction == "output" else "probe"
        (probe,) = folder.glob(stem + ".*")
        native = probe.read_text()
    (translated,) = folder.glob("translated.*")
    assert row.sources == (native, translated.read_text())


def _swapped(side, language):
    if language == "glsl":
        assert side.count("attributes[0], attributes[1]") == 1
        return side.replace(
            "attributes[0], attributes[1]", "attributes[1], attributes[0]"
        )
    assert language == "spirv"
    changed, count = re.subn(
        r"(OpCompositeConstruct %\w+) (%\w+) (%\w+) (%\w+ %\w+)",
        r"\1 \3 \2 \4",
        side,
    )
    assert count == 1 and changed != side
    return changed


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_glsl_and_spirv_triangle_translations_preserve_both_coordinates(tmp_path):
    runtime, rows = checked_hit_rows(tmp_path, list(_triangle_jobs()))
    assert len(rows) == 28
    controls = []
    both = None
    for row in rows:
        _check_sources(tmp_path, row)
        if (row.feature.language, row.into, row.feature.name) in (
            ("spirv", "glsl", "any-hit"),
            ("glsl", "spirv", "closest-hit"),
        ):
            native, translated = row.sources
            swapped = _swapped(translated, row.into)
            controls.append(replace(row, sources=(native, swapped)))
            if row.into == "glsl":
                # Agreement alone cannot validate two identical mistakes.
                both = replace(row, sources=(_swapped(native, "spirv"), swapped))
    assert len(controls) == 2 and both is not None
    checks, used = execution.run([*rows, *controls, both], runtime.id, workers=1)
    assert used == [runtime.id] and len(checks) == 31
    for row in checks[:28]:
        assert row.runtime == runtime.id and row.outcome == "supported"
    for row in checks[28:30]:
        assert row.runtime == runtime.id and row.outcome == "wrong"
        assert execution.failure(row.detail) == execution.DIVERGED
        assert "caller word 0" in row.detail
    assert not checks[30].runtime and "native probe diverged" in checks[30].unrun
