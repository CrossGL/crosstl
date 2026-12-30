"""Leading artifact contracts compose without weakening their boundaries."""

import itertools

import pytest

from crosstl.formatter import CodeFormatter, ShaderLanguage
from crosstl.translator.artifact_contracts import (
    ARTIFACT_CONTRACT_PREFIXES,
    MAX_ARTIFACT_CONTRACT_HEADER_BYTES,
    RESOURCE_STORAGE_PREFIX,
    artifact_contract_headers,
    with_artifact_contract_header,
)
from crosstl.translator.frozen_specializations import (
    frozen_specialization_header,
    parse_frozen_specializations,
)
from crosstl.translator.metadata_preconditions import (
    metadata_precondition_header,
    parse_metadata_precondition_header,
)
from crosstl.translator.resource_storage import (
    BINARY16_STORAGE,
    MAX_RESOURCE_STORAGE_HEADER_BYTES,
    parse_resource_storage_header,
    resource_storage_header,
)

FROZEN = [dict(id=0, name="enabled", dtype="bool", value=True, frozen=True)]
STORAGE = {"values": BINARY16_STORAGE}
METADATA = [
    dict(
        sourceResource=dict(
            schemaVersion=1,
            backend="metal",
            entryPoint="copy_values",
            parameter="count",
            parameterIndex=0,
        ),
        dtype="uint32",
        minimum=1,
        maximum=4,
    )
]
HEADERS = (
    frozen_specialization_header(FROZEN),
    resource_storage_header(STORAGE),
    metadata_precondition_header(METADATA),
)
PARSERS = (
    parse_frozen_specializations,
    parse_resource_storage_header,
    parse_metadata_precondition_header,
)
RECORDS = (FROZEN, STORAGE, METADATA)
ORDERS = [
    order for size in (1, 2, 3) for order in itertools.permutations(range(3), size)
]
BODY = "// ordinary source comment\nvoid main() {}\n"


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_distinct_contracts_in_any_leading_order(order, newline):
    source = ("".join(HEADERS[index] for index in order) + BODY).replace("\n", newline)
    assert len(artifact_contract_headers(source)) == len(order)
    for index, parser in enumerate(PARSERS):
        assert parser(source) == (
            RECORDS[index] if index in order else type(RECORDS[index])()
        )


@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
def test_incremental_emission_uses_canonical_order(order):
    source = BODY
    for index in order:
        source = with_artifact_contract_header(source, HEADERS[index])
    assert source == "".join(HEADERS) + BODY
    assert with_artifact_contract_header(source, "") == source


@pytest.mark.parametrize("index", range(3))
@pytest.mark.parametrize("prefix", ["\n", " ", "// comment\n", "/*\n", "void f() {}\n"])
def test_no_contract_can_be_moved_past_source(index, prefix):
    source = "".join(HEADERS[:index]) + prefix + "".join(HEADERS[index:]) + BODY
    for parser in PARSERS:
        with pytest.raises(ValueError, match="first line"):
            parser(source)


@pytest.mark.parametrize("version", ["#version 310 es\n", "#version 300 es\n"])
@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
def test_records_follow_a_leading_glsl_es_version(version, order):
    # GLSL ES admits nothing before #version, not even a comment (GLSL ES 3.10, 3.4).
    source = version + BODY
    for index in order:
        source = with_artifact_contract_header(source, HEADERS[index])
    assert source == version + "".join(HEADERS) + BODY
    for index, parser in enumerate(PARSERS):
        assert parser(source) == RECORDS[index]
    crlf = source.replace("\n", "\r\n")
    assert len(artifact_contract_headers(crlf)) == len(HEADERS)


def test_records_lead_a_desktop_glsl_version():
    # Desktop GLSL allows comments before #version (GLSL 4.60, 3.3).
    source = with_artifact_contract_header("#version 450 core\n" + BODY, HEADERS[0])
    assert source == HEADERS[0] + "#version 450 core\n" + BODY


@pytest.mark.parametrize("index", range(1, 3))
def test_a_version_directive_inside_the_block_ends_it(index):
    version = "#version 310 es\n"
    source = "".join(HEADERS[:index]) + version + "".join(HEADERS[index:]) + BODY
    for parser in PARSERS:
        with pytest.raises(ValueError, match="first line"):
            parser(source)
    with pytest.raises(ValueError, match="one artifact contract header"):
        with_artifact_contract_header(BODY, version + HEADERS[0])


@pytest.mark.parametrize("index", range(3))
@pytest.mark.parametrize("location", ["block", "body", "comment"])
def test_duplicates_rejected_even_outside_the_leading_block(index, location):
    extra = HEADERS[index]
    source = "".join(HEADERS)
    source += extra + BODY if location == "block" else BODY + extra
    if location == "comment":
        source = "".join(HEADERS) + BODY + "/*\n" + extra + "*/\n"
    for parser in PARSERS:
        with pytest.raises(ValueError, match="once"):
            parser(source)
    with pytest.raises(ValueError, match="once"):
        with_artifact_contract_header("".join(HEADERS) + BODY, extra)


@pytest.mark.parametrize("prefix", ARTIFACT_CONTRACT_PREFIXES)
def test_only_resource_storage_allows_large_headers(prefix):
    limit = (1 << 20) if prefix == RESOURCE_STORAGE_PREFIX else 65536
    # One non-ASCII character makes the byte limit distinct from a character limit.
    line = prefix + "é" + "x" * (limit - len(prefix) - 2)
    assert artifact_contract_headers(line + "\n" + BODY) == {prefix: line}
    with pytest.raises(ValueError, match="exceeds the byte limit"):
        artifact_contract_headers(line + "x\n" + BODY)


@pytest.mark.parametrize("index", range(3))
@pytest.mark.parametrize("fault", ["json", "version", "duplicate-key", "oversize"])
def test_combined_records_retain_individual_validation(index, fault):
    lines = list(HEADERS)
    if fault == "json":
        lines[index] = ARTIFACT_CONTRACT_PREFIXES[index] + "{\n"
    elif fault == "version":
        lines[index] = lines[index].replace(
            '"schemaVersion":1', '"schemaVersion":false', 1
        )
    elif fault == "duplicate-key":
        lines[index] = lines[index].replace(
            '"schemaVersion":1', '"schemaVersion":1,"schemaVersion":1', 1
        )
    else:
        lines[index] = (
            ARTIFACT_CONTRACT_PREFIXES[index]
            + " "
            * (
                MAX_RESOURCE_STORAGE_HEADER_BYTES
                if index == 1
                else MAX_ARTIFACT_CONTRACT_HEADER_BYTES
            )
            + "\n"
        )
    with pytest.raises(ValueError):
        PARSERS[index]("".join(lines) + BODY)


@pytest.mark.parametrize("header", [BODY, "".join(HEADERS), HEADERS[0] + BODY])
def test_composer_accepts_one_header_only(header):
    with pytest.raises(ValueError):
        with_artifact_contract_header(BODY, header)


@pytest.mark.parametrize("order", ORDERS)
def test_formatter_preserves_each_contract(order):
    source = "".join(HEADERS[index] for index in order) + BODY
    formatter = CodeFormatter()
    if not formatter.has_clang:
        pytest.skip("clang-format is not installed")
    formatted = formatter.format_code(source, ShaderLanguage.HLSL)
    assert artifact_contract_headers(formatted) == artifact_contract_headers(source)
