"""SPIR-V output of by-value parameters that the function body writes.

SPIR-V output kept such a parameter as its ``OpFunctionParameter`` value until the first write, which then stored
into a new variable. A loop condition had already read the constant value by then, so ``while (n > 0) { n = n - 1; }``
never ended, and a write inside one branch was lost after the branch (#2282). The parameter now lives in one
``Function`` variable from the entry of the function on. Helpers with a buffer parameter are written into their
caller and had the same fault.
"""

from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess

import pytest

import crosstl

SOURCE = """shader WrittenParameters {
    struct S { float a; vec2 b; int c[3]; };
    RWStructuredBuffer<int> values;

    int countdown(int n) {
        int steps = 0;
        while (n > 0) { n = n - 1; steps = steps + 1; }
        return steps;
    }
    int branch(int n, bool up) {
        if (up) { n += 10; } else { n = -n; }
        return n;
    }
    int post(int n) {
        for (int i = 0; i < 3; i++) { n++; }
        return n;
    }
    float member(S s) {
        for (int i = 0; i < 2; i++) { s.a = s.a * 2.0; s.b.y += 1.0; s.c[i] = 5; }
        return s.a + s.b.y + float(s.c[1]);
    }
    void bump(inout int v) { v = v + 1; }
    int through(int n) {
        while (n < 5) { bump(n); }
        return n;
    }
    int inlined(RWStructuredBuffer<int> data, int n) {
        int total = 0;
        while (n > 0) { n = n - 1; total += data[0]; }
        return total + n;
    }
    int sized(RWStructuredBuffer<int> data, uint count) {
        while (count < 1u) { data.GetDimensions(count); }
        return int(count);
    }
    int untouched(int n) { return n * 2; }

    compute {
        [numthreads(1, 1, 1)]
        void main() {
            int two = values[0];
            values[1] = countdown(two + 2);
            values[2] = branch(two + 1, two > 1);
            values[3] = branch(two + 1, two > 5);
            values[4] = post(two + 5);
            S s;
            s.a = 1.5;
            s.b = vec2(1.0, 2.0);
            s.c[0] = 0;
            s.c[1] = 1;
            s.c[2] = 2;
            values[5] = int(member(s));
            values[6] = through(two - 1);
            values[7] = inlined(values, two + 1);
            values[8] = untouched(two);
            values[9] = two;
            values[10] = sized(values, uint(two - 2));
        }
    }
}
"""
EXPECTED = [2, 4, 13, -3, 10, 15, 5, 6, 4, 2, 11]


def _translate(tmp_path):
    path = tmp_path / "written.cgl"
    path.write_text(SOURCE, encoding="utf-8")
    return crosstl.translate(str(path), backend="vulkan", format_output=False)


def _function(assembly, name):
    """The text of a helper; functions with parameters are emitted in source order, and those with a buffer in ``main``."""
    helpers = ["countdown", "branch", "post", "member", "bump", "through", "untouched"]
    functions = [
        text
        for text in re.findall(
            r"%\w+ = OpFunction .*?OpFunctionEnd", assembly, re.DOTALL
        )
        if "OpFunctionParameter" in text
    ]
    assert len(functions) == len(helpers)
    return functions[helpers.index(name)]


def _parameter_uses(function):
    """The instructions that read the first ``OpFunctionParameter`` result."""
    parameter = re.search(r"%(\w+) = OpFunctionParameter", function).group(1)
    return [
        line.strip()
        for line in function.splitlines()
        if re.search(rf"%{parameter}\b", line) and "OpFunctionParameter" not in line
    ]


@pytest.mark.parametrize("name", ["countdown", "branch", "post", "member", "through"])
def test_written_parameter_is_stored_once_at_function_entry(tmp_path, name):
    function = _function(_translate(tmp_path), name)

    uses = _parameter_uses(function)
    assert len(uses) == 1 and uses[0].startswith("OpStore"), uses
    before = function[: function.index(uses[0])]
    assert before.count("OpLabel") == 1 and "OpBranch" not in before


def test_parameter_that_is_only_read_keeps_its_value(tmp_path):
    function = _function(_translate(tmp_path), "untouched")

    assert "OpVariable" not in function and "OpStore" not in function


def _vulkan_runtime():
    try:
        from tests.conformance.runtimes import provision
    except ImportError:
        return None
    for runtime in ("vulkan-lavapipe", "vulkan-moltenvk"):
        try:
            provisioned = provision(runtime)
        except Exception:
            continue
        if provisioned.available and provisioned.mode == "host":
            env = dict(provisioned.env)
            if env.get("CROSSTL_CONFORMANCE_VKRUN"):
                return env
    return None


def test_written_parameters_compute_the_crossgl_result(tmp_path):
    assembler, validator = shutil.which("spirv-as"), shutil.which("spirv-val")
    if not (assembler and validator):
        pytest.skip("SPIRV-Tools is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    assembly = _translate(tmp_path)
    source, binary = tmp_path / "written.spvasm", tmp_path / "written.spv"
    source.write_text(assembly, encoding="utf-8")
    for command in (
        [assembler, "--target-env", "vulkan1.1", str(source), "-o", str(binary)],
        [validator, "--target-env", "vulkan1.1", str(binary)],
    ):
        result = subprocess.run(command, capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, result.stderr or result.stdout
    entry = re.search(r'OpEntryPoint GLCompute %\w+ "(\w+)"', assembly).group(1)
    data = tmp_path / "values.bin"
    data.write_bytes(struct.pack("<11i", 2, *([-7] * 10)))

    run = subprocess.run(
        [
            env["CROSSTL_CONFORMANCE_VKRUN"],
            str(binary),
            entry,
            "1",
            "1",
            "1",
            f"0:inout:{data}:44",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, **env},
    )

    assert run.returncode == 0 and run.stdout.startswith("ok"), run.stdout + run.stderr
    assert list(struct.unpack("<11i", data.read_bytes())) == EXPECTED
