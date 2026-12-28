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


@pytest.mark.parametrize("levels", [MAX_INCLUDE_DEPTH, MAX_INCLUDE_DEPTH + 1])
def test_limit_is_the_number_of_nested_headers(tmp_path, levels):
    for level in range(1, levels):
        (tmp_path / f"h{level}.h").write_text(f'#include "h{level + 1}.h"\n')
    (tmp_path / f"h{levels}.h").write_text("#define SCALE 3.0f\n")

    def program():
        return translate(tmp_path, "k.cu", '#include "h1.h"', "SCALE")

    if levels > MAX_INCLUDE_DEPTH:
        assert refused(program).file == str(tmp_path / f"h{levels - 1}.h")
    else:
        assert "SCALE" not in program()
