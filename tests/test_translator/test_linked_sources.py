"""Functions that a Metal file declares and another file of its library defines (source option ``linked_sources``)."""

import pytest

import crosstl
from crosstl.project import load_project_config, translate_project
from crosstl.project.linked_sources import linked_source_hashes
from crosstl.translator.semantics.external_functions import (
    ExternalFunctionUnsupportedError,
)
from crosstl.translator.semantics.linked_programs import RepeatedDefinitionError
from tests.kernel_value_helpers import kernel_values

HEADER = """
#include <metal_stdlib>
using namespace metal;
struct Pair { int a; int b; };
enum Mode { Plain = 1, Doubled = 2 };
constant int shared_offset = 100;
int weigh(Pair pair, int by);
int weigh(int value, int by);
int chain(int value);
int finish(int value);
"""

KERNEL = """
#include "common.h"
struct Extra { int only_here; };
static int helper(int x) { return x + 1; }
constant int table[2] = {5, 6};
int finish(int value) { return helper(value) * 2; }
kernel void k(device int* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    Pair pair = {int(i), 3};
    Extra extra = {table[i]};
    o[4 * i] = weigh(pair, 2);
    o[4 * i + 1] = weigh(int(i), 7);
    o[4 * i + 2] = chain(int(i) + 2);
    o[4 * i + 3] = helper(extra.only_here) + shared_offset;
}
"""

WEIGH = """
#include "common.h"
struct Extra { float other; int value; };
enum { Limit = 1000 };
static int helper(int x) { return x * 10; }
constant int table[3] = {1, 2, 3};
int weigh(Pair pair, int by) {
    Extra extra = {0.5, helper(pair.a) + pair.b};
    return min(extra.value * by, int(Limit)) + table[2] + shared_offset;
}
int weigh(int value, int by) { return helper(value) + by * Doubled; }
"""

CHAIN = """
#include "common.h"
static int helper(int x) { return x - 1; }
int chain(int value) { return finish(helper(value)) + weigh(value, 1); }
kernel void unrelated(device float* o [[buffer(0)]]) { o[0] = 1.0; }
"""


def _files(tmp_path, **changed):
    texts = {"common.h": HEADER, "weigh.metal": WEIGH, "chain.metal": CHAIN}
    texts.update(changed)
    for name, text in texts.items():
        (tmp_path / name).write_text(text)
    return [str(tmp_path / "weigh.metal"), str(tmp_path / "chain.metal")]


def _expected(i):
    weighed = min((i * 10 + 3) * 2, 1000) + 3 + 100
    chained = (i + 2) * 2 + (i + 2) * 10 + 2
    return [weighed, i * 10 + 14, chained, [5, 6][i] + 1 + 100]


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
def test_linked_functions_compute_the_values_of_the_library(tmp_path, target):
    values = kernel_values(
        tmp_path,
        KERNEL,
        target,
        [("i", [0] * 8)],
        2,
        source_options={"linked_sources": _files(tmp_path)},
    )
    assert values[0] == _expected(0) + _expected(1)


def _error(tmp_path, linked, source=KERNEL, target="directx"):
    path = tmp_path / "kernel.metal"
    path.write_text(source)
    with pytest.raises(Exception) as caught:
        crosstl.translate(
            str(path),
            target,
            format_output=False,
            source_options={"linked_sources": linked},
        )
    return caught.value


def test_a_function_that_no_linked_source_defines_stays_refused(tmp_path):
    weigh, _ = _files(tmp_path)
    error = _error(tmp_path, [weigh])
    assert isinstance(error, ExternalFunctionUnsupportedError)
    assert "'chain'" in str(error) and "linked_sources" in str(error)


def test_two_definitions_of_a_function_are_refused(tmp_path):
    linked = _files(tmp_path)
    second = tmp_path / "second.metal"
    second.write_text(WEIGH)
    error = _error(tmp_path, [*linked, str(second)])
    assert isinstance(error, RepeatedDefinitionError)
    assert "weigh.metal" in str(error) and "second.metal" in str(error)


def test_a_definition_in_an_included_file_is_found(tmp_path):
    """The linked file does not name the function: the file it includes does."""
    linked = _files(tmp_path)
    (tmp_path / "chain.inl").write_text(CHAIN)
    (tmp_path / "all.metal").write_text('#include "chain.inl"\n')
    path = tmp_path / "kernel.metal"
    path.write_text(KERNEL)
    code = crosstl.translate(
        str(path),
        "directx",
        format_output=False,
        source_options={"linked_sources": [linked[0], str(tmp_path / "all.metal")]},
    )
    assert "helper_all(int x)" in code


def test_metal_output_calls_the_function_of_the_other_translation(tmp_path):
    path = tmp_path / "kernel.metal"
    linked = _files(tmp_path)
    path.write_text(KERNEL)
    code = crosstl.translate(
        str(path),
        "metal",
        format_output=False,
        source_options={"linked_sources": linked},
    )
    assert "helper_weigh" not in code and "int chain(int value);" in code


def _project(tmp_path, linked, target="directx"):
    root = tmp_path / "project"
    root.mkdir(exist_ok=True)
    _files(root)
    (root / "kernel.metal").write_text(KERNEL)
    (root / "crosstl.toml").write_text(
        "[project]\n"
        'source_roots = ["."]\n'
        'include = ["*.metal"]\n'
        f'targets = ["{target}"]\n'
        'output_dir = "out"\n'
        "[project.source_options.metal.source_patterns]\n"
        f'"kernel.metal" = {{ linked_sources = {linked} }}\n'
    )
    report = translate_project(load_project_config(root))
    payload = report.to_json()
    return root, payload, {item["source"]: item for item in payload["artifacts"]}


@pytest.mark.parametrize("target", ["directx", "opengl"])
def test_a_project_links_the_files_its_options_name(tmp_path, target):
    root, _, artifacts = _project(tmp_path, '["*.metal"]', target)
    kernel = artifacts["kernel.metal"]
    assert kernel["status"] == "translated", kernel
    code = (root / kernel["path"]).read_text()
    assert "helper_weigh" in code and "helper_chain" in code


def test_a_pattern_without_files_is_reported(tmp_path):
    _, payload, artifacts = _project(tmp_path, '["missing/*.metal"]')
    assert artifacts["kernel.metal"]["status"] == "failed"
    codes = {item["code"]: item["message"] for item in payload["diagnostics"]}
    assert "missing/*.metal" in codes["project.translate.linked-source-missing"]


def test_a_changed_linked_file_ends_a_checkpoint(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    library = tmp_path / "lib"
    library.mkdir()
    linked = _files(library)
    options = [{"linked_sources": ["../lib/*.metal"]}]
    before = linked_source_hashes(root, options)
    assert sorted(before) == sorted(
        str(root / "../lib" / name) for name in ("chain.metal", "weigh.metal")
    )
    with open(linked[0], "a") as file:
        file.write("// changed")
    assert linked_source_hashes(root, options) != before
