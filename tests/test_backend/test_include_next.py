"""``#include_next`` reads the next header of that name on the include path, as GCC and Clang do (#6348)."""

import re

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


def write(folder, files):
    for name, text in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def scale(value):
    return f"#define SCALE {value}f\n"


NEXT = "#include_next <values.h>\n"
CLANG = ["k.hip", "k.cl", "k.metal"]
# Each expected value is what GCC gives for CUDA (NVCC agrees) and Clang for the other three.
SEARCHES = {
    "found_in_the_nested_entry": (
        ["inc", "inc/wrap", "tail"],
        "#include <config.h>",
        {
            "inc/wrap/config.h": NEXT,
            "inc/wrap/values.h": scale("1.0"),
            "tail/values.h": scale("7.0"),
        },
        "7.0",
    ),
    "found_through_the_outer_entry": (
        ["inc", "inc/wrap", "tail"],
        "#include <wrap/config.h>",
        {
            "inc/wrap/config.h": NEXT,
            "inc/wrap/values.h": scale("1.0"),
            "tail/values.h": scale("7.0"),
        },
        "1.0",
    ),
    "position_restored_on_return": (
        ["a", "b", "c"],
        "#include <config.h>",
        {
            "a/config.h": "#include <deep.h>\n" + NEXT,
            "c/deep.h": "\n",
            "b/values.h": scale("2.0"),
            "c/values.h": scale("3.0"),
        },
        "2.0",
    ),
    "found_next_to_its_includer": (
        ["a", "b"],
        "#include <sub/config.h>",
        {
            "a/sub/config.h": '#include "near.h"\n',
            "a/sub/near.h": NEXT,
            "a/values.h": scale("1.0"),
            "b/values.h": scale("2.0"),
        },
        {"k.cu": "1.0", **dict.fromkeys(CLANG, "2.0")},
    ),
    "sibling_of_a_sibling_in_the_second_entry": (
        ["a", "b", "c"],
        "#include <config.h>",
        {
            "b/config.h": '#include "sub/near.h"\n',
            "b/sub/near.h": '#include "nearer.h"\n',
            "b/sub/nearer.h": NEXT,
            "a/values.h": scale("1.0"),
            "b/values.h": scale("2.0"),
            "c/values.h": scale("3.0"),
        },
        {"k.cu": "1.0", **dict.fromkeys(CLANG, "3.0")},
    ),
    "in_the_main_file": (
        ["a"],
        '#include_next "values.h"',
        {"values.h": scale("5.0"), "a/values.h": scale("1.0")},
        "5.0",
    ),
    "main_file_in_an_entry": (
        [".", "tail"],
        "#include_next <values.h>",
        {"values.h": scale("1.0"), "tail/values.h": scale("2.0")},
        "1.0",
    ),
    "quoted_header_next_to_a_main_file_in_an_entry": (
        [".", "tail"],
        '#include "near.h"',
        {
            "near.h": NEXT,
            "values.h": scale("1.0"),
            "tail/values.h": scale("2.0"),
        },
        "1.0",
    ),
    "angled_header_next_to_a_main_file_in_an_entry": (
        [".", "tail"],
        "#include <near.h>",
        {
            "near.h": NEXT,
            "values.h": scale("1.0"),
            "tail/values.h": scale("2.0"),
        },
        "2.0",
    ),
    "directory_listed_twice": (
        ["a", "a/../a", "b"],
        "#include <values.h>",
        {"a/values.h": NEXT, "b/values.h": scale("2.0")},
        "2.0",
    ),
}


def guarded(text):
    """``text`` that asks ``__has_include_next`` before each ``#include_next``."""
    guard = r"#if __has_include_next(\1)\n#include_next \1\n#endif"
    return re.sub(r"#include_next (\S+)", guard, text)


@pytest.mark.parametrize("wrap", [str, guarded])
@pytest.mark.parametrize("search", SEARCHES)
@pytest.mark.parametrize("name", C_FAMILY)
def test_search_goes_on_after_the_entry_that_found_the_header(
    tmp_path, name, search, wrap
):
    paths, directive, files, expected = SEARCHES[search]
    if isinstance(expected, dict):
        expected = expected[name]
    directive = wrap(directive)
    write(tmp_path, {path: wrap(text) for path, text in files.items()})
    include_paths = [str(tmp_path / path) for path in paths]
    output = translate(tmp_path, name, directive, "SCALE", include_paths=include_paths)
    assert re.findall(r"\b[1-9]\.0f", output) == [f"{expected}f"]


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
