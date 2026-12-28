"""Discarded reads in imported Metal kernels remain valid under DXC -WX."""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.ast import (
    ExpressionStatementNode,
    IdentifierNode,
    PrimitiveType,
)
from crosstl.translator.codegen.directx_codegen import HLSLCodeGen


@pytest.fixture
def discarded_read(tmp_path):
    source = tmp_path / "discard.metal"
    source.write_text("""
#include <metal_stdlib>
using namespace metal;
kernel void probe(device int* output [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    volatile int marker;
    (void)marker;
    int value = int(i);
    (void)++value;
    output[i] = value;
}
""")
    return crosstl.translate(str(source), backend="directx", format_output=False)


def test_discarded_identifier_stays_an_evaluation(discarded_read):
    assert discarded_read.count("(void)(marker);") == 1
    assert discarded_read.count("++value;") == 1
    assert "output[i] = value;" in discarded_read


def test_discarded_read_compiles_with_warnings_as_errors(tmp_path, discarded_read):
    compiler = shutil.which("dxc")
    if compiler is None:
        pytest.skip("DXC is required")
    source = tmp_path / "discard.hlsl"
    source.write_text(discarded_read)
    command = [
        compiler,
        "-T",
        "cs_6_6",
        "-E",
        "CSMain",
        "-HV",
        "2021",
        "-WX",
        str(source),
        "-Fo",
        str(tmp_path / "discard.dxil"),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_discard_statement_is_not_a_value_use():
    # Imported fragment termination uses a bare discard identifier.
    statement = ExpressionStatementNode(IdentifierNode("discard"))
    assert HLSLCodeGen().generate_statement(statement).strip() == "discard;"


def test_implicit_return_is_a_value_use():
    generator = HLSLCodeGen()
    generator.current_function_return_type = PrimitiveType("int")
    generator.local_variable_types = {"source": "int"}
    statement = ExpressionStatementNode(
        IdentifierNode("source"), is_tail_expression=True
    )
    assert generator.generate_statement(statement).strip() == "return source;"


def test_discarded_increment_runs_once(tmp_path, discarded_read):
    from tests.kernel_value_helpers import run_code

    (values,) = run_code(
        tmp_path, "hlsl", discarded_read, [("i", [17, 17, 17, -31])], 3, dx_layout=True
    )
    assert values == [1, 2, 3, -31]
