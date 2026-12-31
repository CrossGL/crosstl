"""WGSL subgroup operations require SPIR-V 1.3 in the Vulkan coverage runner."""

import pytest

from tools.coverage import lowering, validators


@pytest.mark.parametrize(
    "directive, version",
    [
        ("  enable subgroups ;  ", ["--spirv-version", "1.3"]),
        ("// enable subgroups;", []),
    ],
)
def test_only_subgroup_modules_request_spirv_1_3(monkeypatch, directive, version):
    commands = []

    def compile_module(args, scratch):
        commands.append(args)
        return validators.Verdict(False, "stopped before disassembly")

    monkeypatch.setattr(validators, "command", lambda tool: (tool,))
    monkeypatch.setattr(validators, "run", compile_module)
    wgsl = directive + "\n@id(7) override crossgl_workgroup_size_x: u32;\n"
    assert lowering.lower("wgsl", wgsl) == ("", "stopped before disassembly")
    assert commands == [
        ["naga", "probe.wgsl", "probe.spv", *version, "--override", "7=1"]
    ]


@pytest.mark.skipif(
    not lowering.can_lower("wgsl")
    or not all(validators.command(tool) for tool in ("spirv-as", "spirv-val")),
    reason="needs naga and SPIR-V Tools",
)
def test_naga_subgroup_instructions_validate_for_the_declared_version():
    source = """enable subgroups;
@group(0) @binding(0) var<storage, read_write> votes: array<vec4<u32>>;
@compute @workgroup_size(32)
fn main(@builtin(local_invocation_index) i: u32) {
    votes[i] = subgroupBallot(i % 2u == 0u);
}
"""
    assembly, log = lowering.lower("wgsl", source)
    assert assembly, log
    assert "OpGroupNonUniformBallot" in assembly
    checked = validators.validate("spirv", assembly)
    assert checked.accepted, checked.log
    assert "; Version: 1.3" in assembly
