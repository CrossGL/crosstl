"""Slang output reads ``gl_WorkGroupSize`` and ``gl_NumWorkGroups`` in helper functions through Slang's intrinsics.

Slang declares neither built-in. The generator spelled them ``uint3(WorkgroupSize())`` and ``WorkgroupCount()`` in a
compute entry point only, and refused a read in a helper function ("lowered to WorkgroupSize() only in a compute
entry point, not in a helper function"). Both intrinsics are callable from any function: slangc evaluates
``WorkgroupSize()`` from the ``numthreads`` of each compute entry point that calls the helper, and reads
``WorkgroupCount()`` from the dispatch, so a helper's read is spelled the same way. (The shared built-in pass
already threads ``gl_NumWorkGroups`` through helper parameters; ``gl_WorkGroupSize`` has no Slang system value to
thread.)
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl

HELPER_READS = """shader Probe {
    compute {
        layout(local_size_x = 4, local_size_y = 2, local_size_z = 1) in;
        buffer float* outp;
        float group_size() {
            return float(gl_WorkGroupSize.x * gl_WorkGroupSize.y);
        }
        float group_count() {
            return float(gl_NumWorkGroups.x);
        }
        void main() {
            uint i = gl_GlobalInvocationID.x;
            outp[i] = group_size() + group_count();
        }
    }
}
"""

# A Slang source whose helper reads WorkgroupSize(); the Slang importer writes gl_WorkGroupSize there.
SLANG_HELPER = """RWStructuredBuffer<float> outp;
float builtin_value() {
    return float(WorkgroupSize().x);
}
[shader("compute")]
[numthreads(8, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    outp[id.x] = builtin_value();
}
"""


def translate(tmp_path, source, suffix, backend):
    path = tmp_path / f"probe.{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend)


def test_helper_reads_workgroup_size_and_count_through_intrinsics(tmp_path):
    code = translate(tmp_path, HELPER_READS, "cgl", "slang")

    assert (
        "return float(uint3(WorkgroupSize()).x * uint3(WorkgroupSize()).y);" in code
    ), code
    # The shared built-in pass threads gl_NumWorkGroups into the helper as an argument the entry point reads.
    assert "= WorkgroupCount();" in code, code
    assert not re.search(r"\bgl_(WorkGroupSize|NumWorkGroups)\b", code), code


def test_slang_helper_workgroup_size_round_trips(tmp_path):
    crossgl = translate(tmp_path, SLANG_HELPER, "slang", "cgl")
    assert "gl_WorkGroupSize" in crossgl, crossgl
    (tmp_path / "imported.cgl").write_text(crossgl)

    code = crosstl.translate(str(tmp_path / "imported.cgl"), backend="slang")

    assert "WorkgroupSize()" in code, code


def test_helper_workgroup_reads_compile_with_slangc(tmp_path):
    slangc = shutil.which("slangc")
    if slangc is None:
        pytest.skip("slangc is not installed")
    (tmp_path / "out.slang").write_text(
        translate(tmp_path, HELPER_READS, "cgl", "slang")
    )
    result = subprocess.run(
        [
            slangc,
            "out.slang",
            "-target",
            "spirv",
            "-stage",
            "compute",
            "-entry",
            "main",
            "-o",
            "out.spv",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    if shutil.which("spirv-dis"):
        disassembly = subprocess.run(
            ["spirv-dis", "out.spv"], cwd=tmp_path, capture_output=True, text=True
        ).stdout
        # The helper's WorkgroupSize() is the entry's numthreads, folded to constants.
        assert "LocalSize 4 2 1" in disassembly
        assert "BuiltIn NumWorkgroups" in disassembly
