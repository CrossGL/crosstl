"""What a Rust kernel's translation computes on a Vulkan device, for tests that compare values."""

from __future__ import annotations

import re
import shutil
import struct
import subprocess

import pytest

from tests.conformance.runtimes import provision
from tests.test_backend.test_rust.test_rust_input_round_trip import translate
from tools.coverage import execution, lowering


def vulkan_runtime():
    """The environment that runs ``vkrun`` on this host, or ``None``."""
    for runtime in ("vulkan-lavapipe", "vulkan-moltenvk"):
        provisioned = provision(runtime)
        if provisioned.available and provisioned.mode == "host":
            env = dict(provisioned.env)
            if env.get("CROSSTL_CONFORMANCE_VKRUN"):
                return env
    return None


def run_assembly(tmp_path, env, assembly, inputs, count):
    """The ``count`` words that ``assembly`` writes to binding 1 from the floats ``inputs`` at binding 0."""
    source, binary = tmp_path / "out.spvasm", tmp_path / "out.spv"
    source.write_text(assembly)
    subprocess.run(["spirv-as", str(source), "-o", str(binary)], check=True)
    given, computed = tmp_path / "in.bin", tmp_path / "out.bin"
    given.write_bytes(struct.pack(f"<{len(inputs)}f", *inputs))
    computed.write_bytes(bytes(4 * count))
    entry = re.search(r'OpEntryPoint GLCompute %\S+ "([^"]+)"', assembly).group(1)
    command = [env["CROSSTL_CONFORMANCE_VKRUN"], str(binary), entry, "1", "1", "1"]
    command += [f"0:inout:{given}", f"1:inout:{computed}"]
    ran = subprocess.run(command, capture_output=True, text=True, env=env)
    assert ran.returncode == 0, ran.stderr
    return struct.unpack(f"<{count}I", computed.read_bytes())


def computed_words(tmp_path, program, inputs, count):
    """Translate the Rust ``program`` to GLSL and run it; skips where that needs tools this host lacks."""
    glsl = translate(program, "opengl")
    if not shutil.which("spirv-as") or not lowering.can_lower("glsl"):
        pytest.skip("glslang or spirv-as is not installed")
    env = vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    return run_assembly(tmp_path, env, execution.as_spirv("glsl", glsl), inputs, count)
