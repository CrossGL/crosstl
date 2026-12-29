"""Headers that include each other without end are refused like in the CrossGL preprocessor (#6346)."""

import pytest

import crosstl
from crosstl.translator.preprocessor.engine import MAX_INCLUDE_DEPTH, PreprocessorError

from .test_unresolved_includes import PROGRAMS, translate

GLSL = """#version 450
#extension GL_GOOGLE_include_directive : require
#include "a.h"
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Data { float o[]; };
void main() { o[0] = 1.0; }
"""


def refused(translate_program):
    with pytest.raises(PreprocessorError) as refusal:
        translate_program()
    error = refusal.value
    assert error.reason == f"#include nested deeper than {MAX_INCLUDE_DEPTH} levels"
    assert error.code == "project.translate.preprocessor-include-depth"
    return error.span


@pytest.mark.parametrize("name", PROGRAMS)
def test_header_that_includes_itself_is_refused(tmp_path, name):
    header = tmp_path / "a.h"
    header.write_text('// no include guard\n#include "a.h"\n')
    span = refused(lambda: translate(tmp_path, name, '#include "a.h"'))
    assert (span.file, span.line) == (str(header), 2)


def test_glsl_headers_that_include_each_other_are_refused(tmp_path):
    (tmp_path / "a.h").write_text('#include "b.h"\n')
    (tmp_path / "b.h").write_text('#include "a.h"\n')
    path = tmp_path / "k.comp"
    path.write_text(GLSL)
    refused(lambda: crosstl.translate(str(path), backend="cgl", format_output=False))


@pytest.mark.parametrize("name", PROGRAMS)
def test_guarded_header_that_includes_itself_is_read(tmp_path, name):
    (tmp_path / "a.h").write_text(
        '#ifndef A_H\n#define A_H\n#include "a.h"\n#define SCALE 3.0f\n#endif\n'
    )
    assert "SCALE" not in translate(tmp_path, name, '#include "a.h"', "SCALE")


def chain(folder, headers, last="#define SCALE 3.0f\n"):
    """``h1.h`` includes ``h2.h`` and so on; ``last`` is the text of the last one."""
    for level in range(1, headers):
        text = f'#pragma once\n#include "h{level + 1}.h"\n'
        (folder / f"h{level}.h").write_text(text)
    (folder / f"h{headers}.h").write_text(last)


@pytest.mark.parametrize("last", ["#define SCALE 3.0f\n", ""])
@pytest.mark.parametrize("name", PROGRAMS)
def test_main_file_counts_as_a_level(tmp_path, name, last):
    value = "SCALE" if last else "1.0f"
    chain(tmp_path, MAX_INCLUDE_DEPTH - 1, last)
    assert "SCALE" not in translate(tmp_path, name, '#include "h1.h"', value)
    chain(tmp_path, MAX_INCLUDE_DEPTH, last)
    span = refused(lambda: translate(tmp_path, name, '#include "h1.h"', value))
    assert span.file == str(tmp_path / f"h{MAX_INCLUDE_DEPTH - 1}.h")


@pytest.mark.parametrize("name", PROGRAMS)
def test_header_read_once_may_be_named_at_the_limit(tmp_path, name):
    chain(tmp_path, MAX_INCLUDE_DEPTH - 1, '#include "h1.h"\n#define SCALE 3.0f\n')
    assert "SCALE" not in translate(tmp_path, name, '#include "h1.h"', "SCALE")


def test_metal_import_of_a_header_that_was_read_is_accepted_at_the_limit(tmp_path):
    (tmp_path / "scale.h").write_text("#define SCALE 3.0f\n")
    chain(tmp_path, MAX_INCLUDE_DEPTH - 1, '#import "scale.h"\n')
    directives = '#include "scale.h"\n#include "h1.h"'
    assert "SCALE" not in translate(tmp_path, "k.metal", directives, "SCALE")


@pytest.mark.parametrize(
    "name, header", [("k.cu", "<cuda.h>"), ("k.metal", "<metal_stdlib>")]
)
def test_toolkit_header_may_be_named_at_the_limit(tmp_path, name, header):
    chain(tmp_path, MAX_INCLUDE_DEPTH - 1, f"#include {header}\n#define SCALE 3.0f\n")
    assert "SCALE" not in translate(tmp_path, name, '#include "h1.h"', "SCALE")
