"""An artifact of one entry point holds the functions that entry runs, on every target (#1781)."""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl._crosstl import EntryPointSelectionUnsupportedError
from crosstl.translator.codegen.directx_codegen import HLSLCodeGen
from crosstl.translator.codegen.entry_selection import (
    EntryPointSelectionError,
    scope_to_entry,
)
from crosstl.translator.codegen.GLSL_codegen import GLSLCodeGen
from crosstl.translator.codegen.metal_codegen import MetalCodeGen

# A header's helpers next to two entries: "broken" calls a function no file declares.
SOURCE = """
float broken(float x) { return missing_function(x); }
float spare(float x) { return x * 2.0; }
float otherOnly(float x) { return x - 1.0; }
float inner(float x) { return x + 1.0; }
float outer(float x) { return inner(x); }
float pick(int x) { return x; }
float pick(float x) { return x * 3.0; }
RWStructuredBuffer<float> values : register(u0);
[numthreads(1, 1, 1)]
void First(uint3 id : SV_DispatchThreadID) { values[id.x] = outer(pick(values[id.x])); }
[numthreads(1, 1, 1)]
void Second(uint3 id : SV_DispatchThreadID) { values[id.x] = otherOnly(values[id.x]); }
"""
TARGETS = [
    "directx",
    "opengl",
    "metal",
    "vulkan",
    "wgsl",
    "slang",
    "cuda",
    "hip",
    "opencl",
    "rust",
    "mojo",
]
COMPILERS = {
    "directx": ("out.hlsl", ["dxc", "-T", "cs_6_0", "-E", "CSMain"]),
    "opengl": ("out.comp", ["glslangValidator"]),
    "wgsl": ("out.wgsl", ["naga"]),
}


def _translate(tmp_path, source, target, entry):
    path = tmp_path / "shader.hlsl"
    path.write_text(source)
    return crosstl.translate(
        str(path), backend=target, format_output=False, entry_point=entry
    )


def _written(code, *names):
    return [name for name in names if re.search(rf"\b{name}\w*", code)]


@pytest.mark.parametrize("target", TARGETS)
def test_an_entry_keeps_the_functions_it_runs(tmp_path, target):
    source = SOURCE
    if target == "opencl":
        # OpenCL C has no overloads.
        source = source.replace("float pick(int x) { return x; }", "")
    code = _translate(tmp_path, source, target, "First")
    if target == "vulkan":
        assert code.count("OpEntryPoint") == 1
        # The entry, inner, outer and the overload it calls, with any other overload of that name.
        assert 4 <= len(re.findall(r"= OpFunction ", code)) <= 5
        return
    assert not _written(code, "broken", "spare", "otherOnly", "missing_function")
    assert _written(code, "inner", "outer", "pick") == ["inner", "outer", "pick"]
    if target in COMPILERS and shutil.which(COMPILERS[target][1][0]):
        name, command = COMPILERS[target]
        path = tmp_path / name
        path.write_text(code)
        ran = subprocess.run([*command, str(path)], capture_output=True, text=True)
        assert ran.returncode == 0, ran.stdout + ran.stderr + code


@pytest.mark.parametrize("target", ["directx", "opengl", "metal", "wgsl", "slang"])
def test_a_function_that_sets_a_global_is_kept(tmp_path, target):
    source = SOURCE.replace(
        "RWStructuredBuffer", "static float scale = outer(2.0);\nRWStructuredBuffer", 1
    ).replace("= otherOnly(", "= scale * otherOnly(")
    code = _translate(tmp_path, source, target, "Second")
    assert _written(code, "inner", "outer", "otherOnly") == [
        "inner",
        "outer",
        "otherOnly",
    ]
    assert not _written(code, "broken", "spare", "pick")


@pytest.mark.parametrize("target", ["wgsl", "slang", "cuda", "rust"])
def test_an_unknown_entry_is_reported(tmp_path, target):
    with pytest.raises(EntryPointSelectionError, match="'Third' was not found") as told:
        _translate(tmp_path, SOURCE, target, "Third")
    assert told.value.available_entry_points == ("First", "Second")
    assert (
        told.value.project_diagnostic_code
        == "project.translate.entry-point-unavailable"
    )


def test_crossgl_output_carries_the_whole_program(tmp_path):
    with pytest.raises(EntryPointSelectionUnsupportedError):
        _translate(tmp_path, SOURCE, "cgl", "First")


def test_each_entry_becomes_an_artifact(tmp_path):
    path = tmp_path / "shader.hlsl"
    path.write_text(SOURCE)
    artifacts = crosstl.translate_entries(str(path), "wgsl", ["First", "Second"])
    assert _written(artifacts["First"], "outer", "otherOnly") == ["outer"]
    assert _written(artifacts["Second"], "outer", "otherOnly") == ["otherOnly"]


class _Uncopied:
    def __deepcopy__(self, memo):
        raise AssertionError("a function of another entry was copied")


@pytest.mark.parametrize(
    "scope",
    [
        lambda program, name: GLSLCodeGen().entry_scoped_ast(program, name),
        lambda program, name: HLSLCodeGen().entry_scoped_ast(program, name),
        lambda program, name: MetalCodeGen().entry_scoped_ast(program, name),
        scope_to_entry,
    ],
    ids=["glsl", "hlsl", "metal", "others"],
)
def test_the_functions_of_other_entries_are_not_copied(scope):
    """MLX's gemv.metal has 144 kernels: copying all of them for each one took most of the time."""
    kernels = [
        f"compute k{n} {{ RWStructuredBuffer<int> values @binding({n});"
        f" int own{n}(int x) {{ return shared(x) + {n}; }}"
        f" void main() {{ values[0] = own{n}(1); }} }}"
        for n in range(2)
    ]
    program = crosstl.translator.parse(
        "shader S { int shared(int x) { return x * 2; } " + " ".join(kernels) + " }"
    )
    stages = [stage for _type, stage in program.stages.items()]
    for stage, name in zip(stages, ("first", "second")):
        stage.entry_point.name = name
    for function in stages[1].local_functions:
        function.mark = _Uncopied()
    scoped = scope(program, "first")
    ((_type, stage),) = scoped.stages.items()
    assert stage.entry_point.name == "first"
    assert [f.name for f in stage.local_functions] == ["own0"]
    assert [f.name for f in scoped.functions] == ["shared"]
    assert stage is not stages[0]
    assert len(list(program.stages.items())) == 2
