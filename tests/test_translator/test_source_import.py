"""A source file is imported once for all who read it with the same includes, macros and options."""

import pytest

import crosstl
from crosstl.backend.Metal.MetalCrossGLCodeGen import MetalToCrossGLConverter
from crosstl.project import source_closure_memo, translate_project
from crosstl.project.pipeline import load_project_config
from crosstl.translator.source_import import imported_crossgl
from crosstl.translator.source_registry import (
    SOURCE_REGISTRY,
    register_default_sources,
)

KERNEL = """#include <metal_stdlib>
#include "bias.h"
using namespace metal;
constant bool doubled [[function_constant(3)]];
constant bool elsewhere [[function_constant(4)]];
template <typename T>
[[kernel]] void scale(device T* out [[buffer(0)]], const device T* in [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    out[i] = (doubled ? in[i] * T(2) : in[i]) + T(BIAS);
}
template [[host_name("scale_float")]] [[kernel]] void scale<float>(
    device float*, const device float*, uint);
template [[host_name("scale_int")]] [[kernel]] void scale<int>(
    device int*, const device int*, uint);
[[kernel]] void other(device int* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[i] = elsewhere ? 1 : 0;
}
"""


@pytest.fixture
def imports(monkeypatch):
    """The names of the entry points of every program that the Metal importer wrote."""
    source_closure_memo.CROSSGL_IMPORT_MEMO.clear()
    generate = MetalToCrossGLConverter.generate
    texts = []

    def counted(self, ast):
        texts.append(generate(self, ast))
        return texts[-1]

    monkeypatch.setattr(MetalToCrossGLConverter, "generate", counted)
    yield texts
    source_closure_memo.CROSSGL_IMPORT_MEMO.clear()


@pytest.fixture
def kernel(tmp_path):
    (tmp_path / "bias.h").write_text("#define BIAS 1\n", encoding="utf-8")
    path = tmp_path / "scale.metal"
    path.write_text(KERNEL, encoding="utf-8")
    return path


def test_a_project_imports_a_kernel_once_for_its_constants_and_its_artifact(
    kernel, imports
):
    root = kernel.parent
    (root / "crosstl.toml").write_text(
        "[project]\n"
        'source_roots = ["."]\n'
        'include = ["*.metal"]\n'
        'targets = ["opengl"]\n'
        'output_dir = "out"\n'
        "[project.entry_points]\n"
        '"scale.metal" = ["scale_float", "scale_int"]\n',
        encoding="utf-8",
    )
    report = translate_project(load_project_config(root), format_output=False).to_json()
    artifacts = {item["path"]: item for item in report["artifacts"]}
    assert [item["status"] for item in artifacts.values()] == ["translated"] * 2
    for item in artifacts.values():
        assert [constant["name"] for constant in item["specializationConstants"]] == [
            "doubled"
        ]
    assert len(imports) == 2


def test_an_import_is_reused_until_a_file_or_an_option_changes(kernel, imports):
    register_default_sources()
    source_spec = SOURCE_REGISTRY.get("metal")

    def read(**changes):
        request = {"file_path": str(kernel), "source_options": {}, **changes}
        return imported_crossgl(source_spec, kernel.read_text(), **request)

    first = read()
    assert read() == first
    # The option belongs to a target, so the importer never sees it.
    assert read(source_options={"index_ranges": "assumed"}) == first
    assert len(imports) == 1
    read(source_options={"preserve_resource_origins": True})
    read(defines={"OTHER": "1"})
    assert len(imports) == 3
    (kernel.parent / "bias.h").write_text("#define BIAS 5\n", encoding="utf-8")
    assert read() != first
    assert len(imports) == 4


def test_two_targets_of_a_file_share_its_import(tmp_path, imports):
    path = tmp_path / "plain.metal"
    path.write_text(
        "#include <metal_stdlib>\nusing namespace metal;\n"
        "kernel void fill(device float* out [[buffer(0)]],\n"
        "                 uint i [[thread_position_in_grid]]) { out[i] = float(i); }\n",
        encoding="utf-8",
    )
    outputs = [
        crosstl.translate(str(path), backend=target, format_output=False)
        for target in ("directx", "opengl", "metal")
    ]
    assert len(set(outputs)) == 3
    assert len(imports) == 1


@pytest.mark.parametrize("first", ["opencl", "opengl"])
def test_opencl_native_grid_has_a_distinct_import_cache_key(tmp_path, first):
    register_default_sources()
    path = tmp_path / "grid.cl"
    source = "kernel void k(global ulong* o) { o[0] = get_global_offset(0); }"
    path.write_text(source, encoding="utf-8")

    def read(target):
        return imported_crossgl(
            SOURCE_REGISTRY.get("opencl"), source, file_path=str(path), target=target
        )

    read(first)
    assert "get_global_offset(0)" in read("opencl")
    for target in ("opengl", "directx", "metal"):
        assert "get_global_offset" not in read(target)
        assert "o[0] = 0u;" in read(target)
