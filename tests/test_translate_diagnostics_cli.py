"""``crosstl translate`` reports importer parse errors with a location, and ``--diagnostics-format json`` renders them as JSON."""

import json

from crosstl._crosstl import main

BAD_CL = "__kernel void k(__global float* x) {\n" "  x[0] = 1.0f\n" "}\n"


def test_translate_parse_error_reports_location_and_excerpt(tmp_path, capsys):
    source = tmp_path / "bad.cl"
    source.write_text(BAD_CL)

    assert main(["translate", str(source), "--backend", "cgl", "--output", "-"]) == 1

    out = capsys.readouterr()
    assert f"{source}:2:14: Parse error: Expected SEMICOLON, got RBRACE" in out.out
    assert "  x[0] = 1.0f" in out.out


def test_translate_diagnostics_format_json(tmp_path, capsys):
    source = tmp_path / "bad.cl"
    source.write_text(BAD_CL)

    assert (
        main(
            [
                "translate",
                str(source),
                "--backend",
                "cgl",
                "--output",
                "-",
                "--diagnostics-format",
                "json",
            ]
        )
        == 1
    )

    out = capsys.readouterr()
    diagnostic = json.loads(out.err)
    assert diagnostic["code"] == "project.translate.opencl-syntax-error"
    assert diagnostic["span"] == {"file": str(source), "line": 2, "column": 14}
    assert "Expected SEMICOLON, got RBRACE" in diagnostic["reason"]
