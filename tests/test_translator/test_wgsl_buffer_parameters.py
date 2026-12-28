"""A helper's ``buffer T*`` parameter is bound to the module-scope buffer each call passes.

WGSL output used to write such a parameter as ``ptr<storage, array<T>, read_write>``. Core WGSL allows pointer
parameters only in the ``function`` and ``private`` address spaces (WGSL section 11.3.1), so naga rejected the
helper. The helper is now written once per buffer it is called with and names that buffer directly, as the GLSL
generator does. A buffer argument that is not a whole module-scope buffer,
and an overloaded or generic helper are refused (#5252).
"""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic

PROGRAM = """shader BufParam {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* x;
        buffer float* y;
        buffer float* o;
        HELPERS
        void main() {
            BODY
        }
    }
}
"""


def _translate(tmp_path, helpers, body):
    path = tmp_path / "bufparam.cgl"
    path.write_text(
        PROGRAM.replace("HELPERS", helpers).replace("BODY", body), encoding="utf-8"
    )
    return crosstl.translate(str(path), backend="wgsl")


def _validate(tmp_path, output):
    naga = shutil.which("naga")
    if naga is None:
        pytest.skip("naga is not installed")
    path = tmp_path / "out.wgsl"
    path.write_text(output, encoding="utf-8")
    result = subprocess.run(
        [naga, str(path)], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr + output


def test_issue_probe_names_the_buffer(tmp_path):
    output = _translate(
        tmp_path,
        "float first(buffer float* values, uint k) { return values[0] + values[k]; }",
        "o[0] = first(x, 1u);",
    )
    assert "ptr<storage" not in output
    assert "fn first_x(k: u32) -> f32 {" in output
    assert "return (x[0] + x[k]);" in output
    assert "o[0] = first_x(1u);" in output
    _validate(tmp_path, output)


def test_one_copy_per_buffer_and_through_helpers(tmp_path):
    output = _translate(
        tmp_path,
        "float first(buffer float* values, uint k) { return values[k]; }\n"
        "        float second(buffer float* v, buffer float* w) {\n"
        "            w[0] = 1.0;\n"
        "            return first(v, 2u) + float(v.length());\n"
        "        }",
        "o[0] = second(x, o);\n"
        "            o[1] = first(y, uint(first(x, 0u)));\n"
        "            o[2] = second(x, o);",
    )
    assert "ptr<storage" not in output
    assert output.count("fn first_x(k: u32) -> f32 {") == 1
    assert "fn first_y(k: u32) -> f32 {" in output
    assert output.count("fn second_x_o() -> f32 {") == 1
    assert "return (first_x(2u) + f32(i32(arrayLength(&x))));" in output
    assert "o[1] = first_y(u32(first_x(0u)));" in output
    _validate(tmp_path, output)


def test_prototype_is_replaced_by_the_copies(tmp_path):
    output = _translate(
        tmp_path,
        "float first(buffer float* values, uint k);",
        "o[0] = first(x, 1u);\n        }\n"
        "        float first(buffer float* values, uint k) { return values[k];",
    )
    assert "ptr<storage" not in output
    assert "fn first_x(k: u32) -> f32 {" in output
    assert "o[0] = first_x(1u);" in output
    _validate(tmp_path, output)


@pytest.mark.parametrize(
    ("helper", "body", "reason"),
    [
        (
            "float first(buffer float* values) { return values[0]; }",
            "o[0] = first(x + 1);",
            "not a whole module-scope buffer",
        ),
        (
            "float first(buffer int* values) { return float(values[0]); }",
            "o[0] = first(x);",
            "another element type",
        ),
        (
            "float first(buffer float* values) { return values[0]; }\n"
            "        float first(buffer float* values, int i) { return values[i]; }",
            "o[0] = first(x);",
            "overloaded or generic helper",
        ),
    ],
)
def test_argument_that_is_not_a_matching_buffer_is_refused(
    tmp_path, helper, body, reason
):
    with pytest.raises(TranslationDiagnostic, match=f"'values' of 'first'.*{reason}"):
        _translate(tmp_path, helper, body)


def test_a_local_with_the_name_of_the_buffer_is_renamed(tmp_path):
    output = _translate(
        tmp_path,
        "float first(buffer float* values, int x) { return values[x]; }",
        "o[0] = first(x, 1);",
    )
    assert "fn first_x(x_local: i32) -> f32 {" in output
    assert "return x[x_local];" in output
    _validate(tmp_path, output)


def test_exchanged_buffers_keep_their_places(tmp_path):
    """The copy for ``(x, o)`` of a helper with parameters ``(o, x)`` renames both at once."""
    output = _translate(
        tmp_path,
        "void store(buffer float* o, buffer float* x) { o[0] = x[1]; }",
        "store(x, o);",
    )
    assert "x[0] = o[1];" in output
    _validate(tmp_path, output)
