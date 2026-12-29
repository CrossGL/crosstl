"""The HLSL corpus validates every entry emitted from a multi-entry program."""

import pytest

from .corpus import checks, run

GRAPHICS = """// Vertex Shader
float4 VSMain(uint i : SV_VertexID) : SV_Position { return i; }
// Vertex Shader
float4 VSMain_2(uint id : SV_VertexID) : SV_Position { return id; }
// Fragment Shader
float4 PSMain() : SV_Target { return 1.0; }
// Fragment Shader
[earlydepthstencil]
float4 PSMain_2(float4 position : SV_Position) : SV_Target { return position; }
"""
STAGES = ("vertex", "fragment")


def test_numbered_entries_are_checked_alongside_the_originals():
    assert checks.hlsl_entries(GRAPHICS, STAGES) == [
        ("PSMain", "fragment"),
        ("PSMain_2", "fragment"),
        ("VSMain", "vertex"),
        ("VSMain_2", "vertex"),
    ]
    assert checks.count_entries(GRAPHICS, "hlsl") == 4


def test_a_helper_owning_the_conventional_name_stays_a_helper():
    shader = """float4 PSMain(float4 p) { return p; }
float4 PSMain_3(float4 p) { return p; }
// Fragment Shader
float4 PSMain_2(float4 p : SV_Position) : SV_Target { return PSMain(p); }
/*
// Vertex Shader
float4 VSMain_2() : SV_Position { return 1; }
*/
"""
    assert checks.hlsl_entries(shader, ("fragment",)) == [("PSMain_2", "fragment")]
    assert checks.count_entries(shader, "hlsl") == 1


def test_numbered_graphics_entries_keep_explicit_stages_and_ignore_overloads():
    shader = GRAPHICS + """// Fragment Shader
float4 PSMain_3(float4 p) { return p; }
float PSMain_3(float p) { return p; }
[numthreads(1, 1, 1)] void prepare() {}
[shader("pixel")] float4 shade() : SV_Target { return 1; }
"""
    entries = checks.hlsl_entries(shader, (*STAGES, "compute"))
    assert entries == checks.hlsl_entries(GRAPHICS, STAGES) + [
        ("prepare", "compute"),
        ("shade", "fragment"),
    ]
    assert checks.count_entries(shader, "hlsl") == len(entries)


@pytest.mark.parametrize(
    "entry,semantic",
    [("VSMain_2", "id : SV_VertexID"), ("PSMain_2", "position : SV_Position")],
)
def test_dxc_rejects_a_missing_semantic_only_on_the_second_entry(
    tmp_path, entry, semantic
):
    if not checks.tool("dxc").available:
        pytest.skip("DXC is required to compile an HLSL library of graphics entries")
    artifact = tmp_path / "program.hlsl"
    artifact.write_text(GRAPHICS)
    good = checks.check(artifact, "hlsl", STAGES)
    assert good["verdict"] == "accepted", good["log"]
    assert len(good["commands"]) == 4

    # DXC accepts this function as a helper when compiling its sibling.
    artifact.write_text(GRAPHICS.replace(semantic, semantic.split()[0]))
    bad = checks.check(artifact, "hlsl", STAGES)
    assert run.classify({"status": "translated"}, bad, artifact, "hlsl") == "invalid"
    assert f" -E {entry} " in bad["commands"][-1]
    assert "semantic" in bad["log"].lower()
