"""``Load`` of a structured buffer whose element is an array reads the wrapped array."""

import shutil
import subprocess

import pytest

import crosstl

SOURCE = """
StructuredBuffer<float[2]> pairs : register(t0);
StructuredBuffer<float[2]> tables[3] : register(t1);
RWStructuredBuffer<float> result : register(u0);
RWStructuredBuffer<int[2][3]> grids : register(u1);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    float copy[2] = pairs.Load(1);
    result[0] = pairs.Load(2)[1] + copy[0] + tables[2].Load(1)[1];
    result[1] = grids.Load(0)[1][2];
}
"""


@pytest.mark.parametrize(
    "backend, tool, options",
    [
        ("directx", "dxc", ["-T", "cs_6_0", "-E", "CSMain"]),
        ("slang", "slangc", ["-target", "hlsl", "-entry", "main"]),
    ],
)
def test_loads_read_the_wrapped_array(tmp_path, backend, tool, options):
    source = tmp_path / "loads.hlsl"
    source.write_text(SOURCE)
    code = crosstl.translate(str(source), backend=backend, format_output=False)
    if backend == "directx":
        assert "float copy[2] = pairs[1].v;" in code
        assert "pairs[2].v[1]" in code
        assert "tables[2][1].v[1]" in code
        assert "grids[0].v[1][2]" in code
    else:
        assert "float copy[2] = pairs.Load(1).v;" in code
        assert "pairs.Load(2).v[1]" in code
        assert "tables[2].Load(1).v[1]" in code
        assert "grids.Load(0).v[1][2]" in code
    if shutil.which(tool) is None:
        pytest.skip(f"{tool} is not installed")
    output = tmp_path / ("out.hlsl" if backend == "directx" else "out.slang")
    output.write_text(code)
    compiled = subprocess.run(
        [tool, *options, str(output)], capture_output=True, text=True
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
