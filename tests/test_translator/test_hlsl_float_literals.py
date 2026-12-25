"""HLSL floating literals keep their value and their type in every target."""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl

SOURCE = """RWStructuredBuffer<float> o : register(u0);
RWStructuredBuffer<double> d : register(u1);
[numthreads(1, 1, 1)]
void main() {{
  {body}
}}
"""


def _translate(tmp_path, body, target):
    path = tmp_path / "literals.hlsl"
    path.write_text(SOURCE.format(body=body))
    return crosstl.translate(str(path), backend=target, format_output=False)


def _compact(text):
    return "".join(text.split())


@pytest.mark.parametrize("target", ["directx", "opengl", "metal", "webgl"])
def test_a_small_literal_does_not_become_zero(tmp_path, target):
    path = tmp_path / "literals.hlsl"
    path.write_text("""float4 main() : SV_Target {
  return float4(1e-12, 1.17549435e-38f, 3.14159265358979, 1e20);
}
""")
    text = crosstl.translate(str(path), backend=target, format_output=False)
    for digits in ("1e-12", "1.17549435e-38", "3.14159265358979", "1e+20"):
        assert digits in text


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("d[0] = 0.1L * 3.0L;", "d[0]=double(0.1)*double(3.0);"),
        ("d[0] = 0.1;", "d[0]=0.1;"),
        ("d[0] = 0.1f;", "d[0]=0.1f;"),
        ("d[0] = d[1] * 0.5f;", "d[0]=d[1]*0.5;"),
        ("o[0] = 1.#INF;", "o[0]=INFINITY;"),
        ("o[0] = 1e40f;", "o[0]=INFINITY;"),
    ],
)
def test_the_type_of_a_literal_is_imported(tmp_path, body, expected):
    assert expected in _compact(_translate(tmp_path, body, "cgl"))


def test_a_program_without_doubles_needs_no_suffixes(tmp_path):
    path = tmp_path / "floats.hlsl"
    path.write_text("float4 main() : SV_Target { return 0.1f; }\n")
    text = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert "0.1f" not in text


@pytest.mark.parametrize(
    "body",
    [
        "d[0] = 0.1f;",
        "d[0] = d[1] * 0.1f;",
        "d[0] = -0.1f;",
        "double x = 0.1f; d[0] = x;",
    ],
)
def test_hlsl_output_writes_the_binary32_value_in_a_double(tmp_path, body):
    text = _translate(tmp_path, body, "directx")
    assert "0.10000000149011612" in text


@pytest.mark.skipif(shutil.which("dxc") is None, reason="needs dxc")
def test_doubles_are_computed_as_hlsl_computes_them(tmp_path):
    body = "d[0] = 0.1L * 3.0L; d[1] = 0.1f; d[2] = 0.1; o[0] = 1e-12;"

    def constants(name, text, entry):
        path = tmp_path / name
        path.write_text(text)
        result = subprocess.run(
            ["dxc", "-T", "cs_6_2", "-E", entry, str(path)],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        return [
            line.split("(", 1)[1]
            for line in result.stdout.splitlines()
            if "@dx.op.rawBufferStore" in line and "call" in line
        ]

    source = constants("source.hlsl", SOURCE.format(body=body), "main")
    output = constants("output.hlsl", _translate(tmp_path, body, "directx"), "CSMain")
    values = [[part.strip() for part in line.split(",")[4:6]] for line in source]
    assert values == [
        [part.strip() for part in line.split(",")[4:6]] for line in output
    ]
