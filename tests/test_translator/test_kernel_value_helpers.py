"""Keep compiler failures visible before the Vulkan runner starts."""

import pytest

from tests.kernel_value_helpers import run_code
from tests.test_translator import test_memory_pointers as runtime
from tools.coverage import execution, validators


@pytest.fixture
def runner(monkeypatch):
    calls = []
    monkeypatch.setattr("tests.kernel_value_helpers.shutil.which", lambda tool: tool)
    monkeypatch.setattr(validators, "available", lambda language: True)
    monkeypatch.setattr(runtime, "_vulkan_runtime", lambda: {"driver": "test"})
    monkeypatch.setattr(runtime, "_run", lambda *args: calls.append(args))
    return calls


@pytest.mark.parametrize(
    "log, expected",
    [
        ("error[E0277]: cannot combine these operands", "error[E0277]"),
        ("", "no compiler diagnostics"),
    ],
)
def test_compiler_failure_stops_before_assembly(
    tmp_path, monkeypatch, runner, log, expected
):
    monkeypatch.setattr(execution.lowering, "lower", lambda *a, **kw: ("", log))
    with pytest.raises(pytest.fail.Exception) as failure:
        run_code(tmp_path, "rust", "fn main() {}", [], 1)
    assert "rust produced no SPIR-V" in str(failure.value)
    assert expected in str(failure.value)
    assert not runner


def test_success_passes_assembly_and_launch_arguments_to_the_runner(
    tmp_path, monkeypatch, runner
):
    def compile_shader(language, source, *, dx_layout, diagnostics):
        assert (language, source, dx_layout) == ("hlsl", "kernel", True)
        assert diagnostics == []
        return "assembly"

    monkeypatch.setattr(execution, "as_spirv", compile_shader)
    buffers = [("I", [1, 2])]
    run_code(tmp_path, "hlsl", "kernel", buffers, 2, dx_layout=True)
    assert runner == [(tmp_path, {"driver": "test"}, "assembly", buffers, 2)]
