"""Module variables initialized from other variables or from calls, in WGSL and SPIR-V output."""

import shutil
import subprocess

import pytest

import crosstl

PROGRAM = """shader main {
    buffer float data[];
    float unused = 1.0;
    float base = 2.0;
    float scale = base * 3.0;
    float root = sqrt(2.0);
    vec2 pair = vec2(scale, base);
    float start(float x) { return x + scale; }
    float seed = start(1.0);
    float idle = base + 1.0;
    float helper() { return seed; }
    compute {
        layout(local_size_x = 1) in;
        void main() { base = 5.0; data[0] = helper() + pair.y + root + unused; }
    }
}
"""


def _translate(tmp_path, target, text=PROGRAM):
    source = tmp_path / "probe.cgl"
    source.write_text(text, encoding="utf-8")
    return crosstl.translate(str(source), backend=target)


def _run(*command):
    if shutil.which(command[0]):
        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr


def test_wgsl_assigns_runtime_initializers_first(tmp_path):
    output = _translate(tmp_path, "wgsl")
    path = tmp_path / "probe.wgsl"
    path.write_text(output, encoding="utf-8")
    _run("naga", str(path))
    assert "var<private> base: f32 = 2.0;" in output
    assert "var<private> root: f32 = sqrt(2.0);" in output
    assert "var<private> scale: f32;" in output
    entry = output[output.index("fn compute_main") :]
    steps = ["scale = (base * 3.0);", "pair = ", "seed = start(1.0);", "base = 5.0;"]
    positions = [entry.index(step) for step in steps]
    assert positions == sorted(positions)
    # No function reads ``idle``, so no entry point computes it.
    assert "idle =" not in entry


def test_spirv_initializers_run_in_the_entry_point(tmp_path):
    output = _translate(tmp_path, "vulkan")
    path = tmp_path / "probe.spvasm"
    path.write_text(output, encoding="utf-8")
    binary = str(tmp_path / "probe.spv")
    _run("spirv-as", str(path), "-o", binary)
    if shutil.which("spirv-as"):
        _run("spirv-val", binary)
    declarations = output[: output.index("OpFunction ")]
    for instruction in ("OpLoad", "OpFMul", "OpExtInst "):
        assert instruction not in declarations


@pytest.mark.parametrize("target", ["wgsl", "vulkan"])
def test_constant_initializers_stay_on_the_declaration(tmp_path, target):
    text = """shader main {
        const float K = 2.0;
        buffer float data[];
        float a = K * 3.0 + 1.0;
        compute { layout(local_size_x = 1) in; void main() { data[0] = a; } }
    }
    """
    output = _translate(tmp_path, target, text)
    if target == "wgsl":
        assert "var<private> a: f32 = ((K * 3.0) + 1.0);" in output
    else:
        assert output.count("OpStore") == 1


@pytest.mark.parametrize("target", ["wgsl", "vulkan"])
def test_stage_scope_variables_are_assigned_too(tmp_path, target):
    text = """shader main {
        buffer float data[];
        compute {
            float base = 2.0;
            float scale = base * 3.0;
            float helper() { return scale; }
            layout(local_size_x = 1) in;
            void main() { data[0] = helper(); }
        }
    }
    """
    output = _translate(tmp_path, target, text)
    if target == "wgsl":
        assert "var<private> scale: f32;" in output
        assert "    scale = (base * 3.0);" in output
    else:
        assert "OpFMul" not in output[: output.index("OpFunction ")]
