"""``#include_next`` reads the next header of that name on the include path, as GCC and Clang do (#6348)."""

import pytest

import crosstl
from crosstl.translator.preprocessor.engine import PreprocessorError

from .test_unresolved_includes import PROGRAMS, translate

C_FAMILY = ["k.cu", "k.hip", "k.cl", "k.metal"]


@pytest.fixture
def folders(tmp_path):
    paths = [tmp_path / name for name in ("first", "second", "third")]
    for path in paths:
        path.mkdir()
    return paths


def program(tmp_path, folders, name, operand="<config.h>"):
    return translate(
        tmp_path,
        name,
        f"#include {operand}",
        "SCALE",
        include_paths=[str(folder) for folder in folders],
    )


@pytest.mark.parametrize("operand", ["<config.h>", '"config.h"'])
@pytest.mark.parametrize("name", C_FAMILY)
def test_next_header_is_read(tmp_path, folders, name, operand):
    first, second, third = folders
    (first / "config.h").write_text(f"#include_next {operand}\n#define SCALE BASE\n")
    (second / "config.h").write_text(f"#include_next {operand}\n")
    (third / "config.h").write_text("#define BASE 7.0f\n")
    output = program(tmp_path, folders, name, operand)
    assert "SCALE" not in output and "BASE" not in output
    assert "_next" not in output


def test_next_header_follows_a_macro_and_pragma_once(tmp_path, folders):
    first, second, _third = folders
    (first / "config.h").write_text(
        "#define HEADER <config.h>\n#include_next HEADER\n#include_next HEADER\n"
    )
    (second / "config.h").write_text("#pragma once\n#define SCALE 7.0f\n")
    assert "SCALE" not in program(tmp_path, folders, "k.cu")


@pytest.mark.parametrize("name", C_FAMILY)
def test_missing_next_header_is_refused(tmp_path, folders, name):
    header = folders[1] / "config.h"
    header.write_text('\n#include_next "config.h"\n')
    with pytest.raises(PreprocessorError) as refusal:
        program(tmp_path, folders, name)
    error = refusal.value
    assert error.reason == "'config.h' file not found"
    assert (error.span.file, error.span.line) == (str(header), 2)


@pytest.mark.parametrize(
    "name, header", [("k.cu", "math.h"), ("k.metal", "simd/simd.h")]
)
def test_wrapper_of_a_toolkit_header_is_read_once(tmp_path, folders, name, header):
    wrapper = folders[0] / header
    wrapper.parent.mkdir(exist_ok=True)
    wrapper.write_text(f"#include_next <{header}>\n#define SCALE 7.0f\n")
    assert "SCALE" not in program(tmp_path, folders, name, f"<{header}>")


@pytest.mark.parametrize("name", ["k.hlsl", "k.slang", "k.comp"])
def test_languages_without_the_directive_refuse_it(tmp_path, name):
    source = "#include_next <config.h>"
    with pytest.raises(PreprocessorError, match="#include_next is not supported"):
        if name in PROGRAMS:
            translate(tmp_path, name, source)
        else:
            path = tmp_path / name
            path.write_text(f"#version 450\n{source}\nvoid main() {{}}\n")
            crosstl.translate(str(path), backend="cgl", format_output=False)


@pytest.mark.parametrize("name", PROGRAMS)
def test_directive_in_a_skipped_group_is_ignored(tmp_path, name):
    translate(tmp_path, name, "#if 0\n#include_next <config.h>\n#endif")
