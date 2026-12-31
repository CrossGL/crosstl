"""Specialization ids keep their spelling and location in the original unit."""

from types import SimpleNamespace

import pytest

from crosstl.project import pipeline


def _declarations(tmp_path, source, *attributes):
    unit = pipeline.ProjectTranslationUnit(
        path=tmp_path / "kernel.metal",
        relative_path="kernel.metal",
        source_backend="metal",
        extension=".metal",
        source_hash={},
        source_size_bytes=len(source.encode()),
    )
    ast = SimpleNamespace(
        constants=[
            SimpleNamespace(
                name=name,
                attributes=[SimpleNamespace(name=kind, arguments=[value])],
            )
            for name, kind, value in attributes
        ]
    )
    declarations, diagnostics = pipeline._project_specialization_declarations(
        unit, ast, source
    )
    assert not diagnostics
    return declarations


def test_specializations_reuse_the_source_scan_and_consume_each_offset_once(
    tmp_path, monkeypatch
):
    source = (
        "int tile_size [[function_constant(0)]];\n"
        "int tile [[FUNCTION_CONSTANT(\n  0x1u)]];\n"
        "int tile [[function_constant(2)]];\n"
        "layout(set = 2, constant_id = 3u) const int stride = 1;"
    )
    scan = pipeline._specialization_source_statements
    scans = []

    def record_scan(text):
        scans.append(text)
        return scan(text)

    monkeypatch.setattr(pipeline, "_specialization_source_statements", record_scan)
    declarations = _declarations(
        tmp_path,
        source,
        ("stride", "constant_id", 3),
        ("tile", "function_constant", 1),
        ("tile", "function_constant", 2),
        ("tile", "function_constant", 4),
    )
    assert scans == [source]
    assert [d.constant_id for d in declarations] == [3, 1, 2, 4]
    assert [d.id_spelling for d in declarations[:3]] == ["3u", "0x1u", "2"]
    assert [d.location.offset for d in declarations] == [
        source.index("constant_id"),
        source.index("FUNCTION_CONSTANT"),
        source.index("function_constant(2)"),
        0,
    ]
    assert declarations[3].location == pipeline.SourceLocation(file="kernel.metal")
    assert declarations[1].location.length == len("FUNCTION_CONSTANT(\n  0x1u)")


@pytest.mark.parametrize("distance", [4096, 4097])
def test_specialization_source_window_is_measured_back_from_semicolon(
    tmp_path, distance
):
    prefix = "int tile [[function_constant(0)]] { other; }\n"
    statement = "tile [[function_constant(0xBu)]]"
    source = prefix + statement.ljust(distance) + ";"
    (declaration,) = _declarations(tmp_path, source, ("tile", "function_constant", 11))
    assert declaration.constant_id == 11
    expected = source.index("function_constant(0xBu)") if distance == 4096 else 0
    assert declaration.location.offset == expected
    if distance == 4097:
        assert declaration.location == pipeline.SourceLocation(file="kernel.metal")


def test_specializations_from_an_include_can_lack_source_statements(tmp_path):
    source = '#include "fft.h"\n' + "INSTANTIATE(float)\n" * 400
    declarations = _declarations(
        tmp_path,
        source,
        ("inv", "function_constant", 0),
        ("size", "function_constant", 1),
    )
    assert [d.constant_id for d in declarations] == [0, 1]
    assert all(
        d.location == pipeline.SourceLocation(file="kernel.metal") for d in declarations
    )
