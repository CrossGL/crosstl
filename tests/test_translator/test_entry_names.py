"""Entry points whose names CrossGL reserves keep them in the output, and are chosen by them."""

import re

import pytest

import crosstl
from crosstl.project import load_project_config, translate_project
from crosstl.translator import ast as A
from crosstl.translator import entry_names
from crosstl.translator.entry_names import SOURCE_NAME, restore_entry_names
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from tools.coverage import validators

# The declarations of a file and one kernel, which writes VALUE.
KERNELS = {
    ".metal": (
        "",
        "kernel void NAME(device float* o [[buffer(0)]]) { o[0] = VALUE; }\n",
    ),
    ".hlsl": (
        "RWStructuredBuffer<float> o : register(u0);\n",
        '[shader("compute")] [numthreads(1, 1, 1)] void NAME() { o[0] = VALUE; }\n',
    ),
    ".slang": (
        "RWStructuredBuffer<float> o;\n",
        '[shader("compute")] [numthreads(1, 1, 1)] void NAME() { o[0] = VALUE; }\n',
    ),
    ".cu": ("", "__global__ void NAME(float* o) { o[0] = VALUEf; }\n"),
    ".hip": ("", "__global__ void NAME(float* o) { o[0] = VALUEf; }\n"),
    ".cl": ("", "__kernel void NAME(__global float* o) { o[0] = VALUEf; }\n"),
    ".wgsl": (
        "@group(0) @binding(0) var<storage, read_write> o: array<f32>;\n",
        "@compute @workgroup_size(1) fn NAME() { o[0] = VALUE; }\n",
    ),
}
# How each language declares an entry point.
DECLARATIONS = {
    "metal": r"kernel void (\w+)\(",
    "slang": r"^void (\w+)\(",
    "vulkan": r'OpEntryPoint GLCompute %\w+ "(\w+)"',
    "cuda": r"__global__ void (\w+)\(",
    "opencl": r"__kernel\b.* void (\w+)\(",
}
LANGUAGES = {"directx": "hlsl", "opengl": "glsl", "vulkan": "spirv"}


def _kernels(tmp_path, suffix, *names):
    """A file with the kernels ``names``, which write 1.5, 2.5 and so on."""
    declarations, kernel = KERNELS[suffix]
    path = tmp_path / f"kernels{suffix}"
    path.write_text(
        declarations
        + "".join(
            kernel.replace("NAME", name).replace("VALUE", f"{index}.5")
            for index, name in enumerate(names, 1)
        )
    )
    return str(path)


def _entries(target, code):
    return re.findall(DECLARATIONS[target], code, re.MULTILINE)


def _translate(path, target, **options):
    code = crosstl.translate(path, target, format_output=False, **options)
    language = LANGUAGES.get(target, target)
    if validators.available(language):
        verdict = validators.validate(language, code, "compute")
        assert verdict.accepted, verdict.log
    return code


@pytest.mark.parametrize("target", DECLARATIONS)
@pytest.mark.parametrize("suffix", KERNELS)
def test_a_kernel_keeps_a_name_that_crossgl_reserves(tmp_path, suffix, target):
    path = _kernels(tmp_path, suffix, "compute")
    # Metal gives the kernels of CUDA and OpenCL C a prefix, whatever their names are.
    prefix = "kernel_" if target == "metal" and suffix in {".cu", ".cl"} else ""
    assert _entries(target, _translate(path, target)) == [f"{prefix}compute"]


@pytest.mark.parametrize("name", ["buffer", "compute", "sampler", "select"])
@pytest.mark.parametrize("suffix", KERNELS)
def test_a_kernel_is_chosen_by_its_name_in_the_source(tmp_path, suffix, name):
    path = _kernels(tmp_path, suffix, "first", name, "last")
    for target in ("directx", "opengl", "vulkan"):
        code = _translate(path, target, entry_point=name)
        assert "2.5" in code
        assert "1.5" not in code and "3.5" not in code


def test_an_entry_point_of_spirv_keeps_its_name(tmp_path):
    module = crosstl.translate(
        _kernels(tmp_path, ".metal", "compute"), "vulkan", format_output=False
    )
    path = tmp_path / "kernels.spvasm"
    path.write_text(module)
    for target in ("metal", "opencl", "vulkan"):
        code = _translate(str(path), target, entry_point="compute")
        assert _entries(target, code) == ["compute"]


RUST = """
use spirv_std::spirv;
#[spirv(compute(threads(1)))]
pub fn NAME(#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] o: &mut [f32]) { o[0] = 1.5; }
"""
MOJO = """
from gpu.host import DeviceContext
fn NAME(o: UnsafePointer[Float32]):
    o[0] = 1.5

fn main() raises:
    var ctx = DeviceContext()
    ctx.enqueue_function[NAME](grid_dim=1, block_dim=1)
"""


@pytest.mark.parametrize("name", ["buffer", "compute", "sampler", "scale"])
@pytest.mark.parametrize(
    "suffix, source", [(".rs", RUST), (".mojo", MOJO)], ids=["rust", "mojo"]
)
def test_a_kernel_of_rust_or_mojo_keeps_its_name(tmp_path, suffix, source, name):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(source.replace("NAME", name))
    for target in ("opencl", "vulkan"):
        code = _translate(str(path), target, entry_point=name)
        assert _entries(target, code) == [name]


def test_an_only_kernel_of_wgsl_is_chosen_by_its_name(tmp_path):
    path = _kernels(tmp_path, ".wgsl", "scale")
    for target in ("metal", "vulkan"):
        assert _entries(target, _translate(path, target, entry_point="scale")) == [
            "scale"
        ]


def test_the_stages_of_wgsl_keep_their_names(tmp_path):
    path = tmp_path / "triangle.wgsl"
    path.write_text(
        "@vertex fn vs_main(@location(0) p: vec4<f32>) -> @builtin(position) vec4<f32> { return p; }\n"
        "@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }\n"
    )
    code = crosstl.translate(str(path), "metal", format_output=False)
    assert re.search(r"\bvertex \w+ vs_main\(", code)
    assert re.search(r"\bfragment \w+ fs_main\(", code)
    module = crosstl.translate(str(path), "vulkan", format_output=False)
    assert re.findall(r'OpEntryPoint (\w+) %\w+ "(\w+)"', module) == [
        ("Vertex", "vs_main"),
        ("Fragment", "fs_main"),
    ]


BUILT_INS = """
#include <metal_stdlib>
using namespace metal;
kernel void step(device float* o [[buffer(0)]]) { o[0] = step(0.5, o[0]) + 1.5; }
kernel void plain(device float* o [[buffer(0)]]) { o[0] = 2.5; }
"""


@pytest.mark.parametrize(
    "target", ["metal", "vulkan", "directx", "opengl", "slang", "wgsl", "cuda"]
)
def test_a_kernel_named_like_the_built_in_function_that_it_calls(tmp_path, target):
    path = tmp_path / "kernels.metal"
    path.write_text(BUILT_INS)
    code = _translate(str(path), target, entry_point="step")
    assert "1.5" in code and "2.5" not in code
    if target in {"metal", "vulkan"}:
        assert _entries(target, code) == ["step"]


def test_a_project_writes_each_reserved_kernel(tmp_path):
    _kernels(tmp_path, ".metal", "compute", "sampler")
    (tmp_path / "crosstl.toml").write_text(
        '[project]\ntargets = ["vulkan", "directx", "opengl"]\nworkgroup_size = [1, 1, 1]\n'
        'translate_discovered_entry_points = ["*.metal"]\n'
    )
    report = translate_project(
        load_project_config(tmp_path), format_output=False
    ).to_json()
    artifacts = report["artifacts"]
    assert {item["status"] for item in artifacts} == {"translated"}
    assert sorted(
        (item["entryPoint"]["source"], item["target"]) for item in artifacts
    ) == [
        (name, target)
        for name in ("compute", "sampler")
        for target in ("directx", "opengl", "vulkan")
    ]


def _entry(text):
    program = Parser(Lexer(text).tokens).parse()
    (stage,) = program.stages.values()
    return stage.entry_point


def test_crossgl_gives_an_entry_the_name_of_the_attribute():
    entry = _entry(
        'shader S { compute { @stage_entry("sampler") void sampler_() {} } }'
    )
    assert entry.name == "sampler"
    assert entry.preserve_stage_entry_name


def test_an_entry_keeps_its_name_beside_a_declaration_of_the_other():
    entry = _entry(
        'shader S { struct scale { float x; } compute { @stage_entry("scale") void scale_1() {} } }'
    )
    assert entry.name == "scale_1"


def test_only_unique_source_names_can_be_restored_in_a_module():
    entries = [
        A.FunctionNode(f"job_{i}", A.PrimitiveType("void"), []) for i in range(3)
    ]
    for function, source in zip(entries, ("compute", "buffer", "compute")):
        function.annotations[SOURCE_NAME] = source

    program = A.ShaderNode("Jobs", A.ExecutionModel.COMPUTE_KERNEL, functions=entries)
    restore_entry_names(program)
    assert [function.name for function in entries] == ["job_0", "buffer", "job_2"]
    assert SOURCE_NAME not in entries[1].annotations
    assert (
        entries[0].annotations[SOURCE_NAME]
        == entries[2].annotations[SOURCE_NAME]
        == "compute"
    )


def test_a_selection_reads_source_names_once_in_declaration_order(monkeypatch):
    functions = [
        A.FunctionNode(name, A.PrimitiveType("void"), [])
        for name in ("first", "other", "last")
    ]
    for function, source in zip(functions, ("compute", "buffer", "compute")):
        function.annotations[SOURCE_NAME] = source
    program = A.ShaderNode("Jobs", A.ExecutionModel.COMPUTE_KERNEL, functions=functions)
    read = entry_names._entries
    calls = []

    def count(tree):
        calls.append(tree)
        return read(tree)

    monkeypatch.setattr(entry_names, "_entries", count)
    assert entry_names.entry_name(program, ()) == []
    assert calls == []
    selection = ("buffer", ["compute", "first"], "unknown", "buffer")
    assert entry_names.entry_name(program, selection) == [
        "other",
        ["first", "first"],
        "unknown",
        "other",
    ]
    assert calls == [program]

    # The next selection may run on a program with fewer entries.
    program.functions = functions[1:]
    assert entry_names.entry_name(program, ["compute", "buffer"]) == ["last", "other"]
    assert calls == [program, program]
