"""OpenGL software subgroups resolve subgroup-prefixed names through the program's declarations (issue #2014).

Software-subgroup lowering refuses raw hardware subgroup built-ins. A parameter, local or function that the
program itself declares under a ``subgroup`` name is a source name, so it translates; a call that only a local of
the same spelling shadows, and the hardware ``gl_Subgroup*`` values, stay refused.
"""

import json
import os
import shutil
import subprocess
import sys

import pytest

import crosstl
from crosstl.project.native_runtime_drivers import OpenGLComputeRuntime
from crosstl.project.runtime_verification import (
    NativeRuntimeBufferBinding,
    NativeRuntimeDispatchRequest,
    RuntimeArtifactSelector,
    RuntimeDispatchGeometry,
    RuntimeExecutionRequest,
    RuntimeFixture,
    RuntimeResourceBinding,
)
from crosstl.translator import parse
from crosstl.translator.codegen.GLSL_codegen import GLSLCodeGen
from crosstl.translator.codegen.opengl_values import OpenGLSoftwareSubgroupError

REQUIRE_RUNTIME_ENV = "CROSTL_REQUIRE_OPENGL_SOFTWARE_SUBGROUP_NAMES"

# The reproducer of #2014: a Metal parameter named ``subgroup`` that carries simdgroup_index_in_threadgroup.
METAL = """#include <metal_stdlib>
using namespace metal;
kernel void test_kernel(device uint* output [[buffer(0)]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint subgroup [[simdgroup_index_in_threadgroup]]) {
    uint total = simd_sum(tid);
    output[tid] = total + subgroup;
}
"""

CROSSGL = """
shader Names {
    buffer uint* results;
    const uint subgroupBias = 3u;
    uint subgroupScale(uint value) {
        return value * 2u;
    }
    compute {
        layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
        void main(uint lane @ gl_SubgroupInvocationID, uint subgroup @ gl_SubgroupID) {
            uint subgroupTotal = WaveActiveSum(lane);
            results[gl_LocalInvocationIndex] = subgroupScale(subgroupTotal) + subgroup * 1000u + subgroupBias;
        }
    }
}
"""


def _software(source):
    return GLSLCodeGen(software_subgroup_width=32).generate(parse(source))


def _glslang(tmp_path, code):
    if shutil.which("glslangValidator") is None:
        assert os.environ.get(REQUIRE_RUNTIME_ENV) != "1", "glslangValidator required"
        return None, None
    artifact = tmp_path / "names.comp"
    module = tmp_path / "names.spv"
    artifact.write_text(code, encoding="utf-8")
    result = subprocess.run(
        [
            "glslangValidator",
            "-G",
            "--target-env",
            "opengl",
            "-S",
            "comp",
            str(artifact),
            "-o",
            str(module),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return artifact, module


def _metal_software_glsl():
    crossgl = crosstl.translate(
        _metal_path(), backend="cgl", source_options={"threadgroup_size": (32, 1, 1)}
    )
    return _software(crossgl)


def _metal_path():
    path = _metal_path.directory / "subgroup_parameter.metal"
    path.write_text(METAL, encoding="utf-8")
    return str(path)


@pytest.fixture(autouse=True)
def _scratch(tmp_path):
    _metal_path.directory = tmp_path


def test_metal_parameter_named_subgroup_translates(tmp_path):
    code = _metal_software_glsl()
    assert "#define CROSSTL_SOFTWARE_SUBGROUP_WIDTH 32u" in code
    assert "gl_Subgroup" not in code
    assert "GL_KHR_shader_subgroup" not in code
    _glslang(tmp_path, code)


def test_declared_subgroup_names_are_source_names(tmp_path):
    code = _software(CROSSGL)
    assert "uint subgroupScale(uint value)" in code
    assert "subgroupScale(subgroupTotal)" in code
    assert "gl_Subgroup" not in code
    _glslang(tmp_path, code)


@pytest.mark.parametrize(
    "body",
    [
        # A local of the same spelling does not make the call a source call.
        "uint subgroupRotate = 1u; results[0] = subgroupRotate(lane, 1u);",
        # Declared in another function only, so not in scope here.
        "results[0] = subgroupOnlyInHelper;",
        "results[0] = gl_SubgroupSize;",
    ],
)
def test_undeclared_subgroup_names_stay_refused(body):
    source = f"""
    shader Names {{
        buffer uint* results;
        uint helper() {{
            uint subgroupOnlyInHelper = 1u;
            return subgroupOnlyInHelper;
        }}
        compute {{
            layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
            void main(uint lane @ gl_SubgroupInvocationID) {{
                results[1] = WaveActiveSum(lane);
                {body}
            }}
        }}
    }}
    """
    with pytest.raises(OpenGLSoftwareSubgroupError) as caught:
        _software(source)
    assert caught.value.reason in {
        "subgroup-builtin-unsupported",
        "operation-unsupported",
    }


def _dispatch(tmp_path, code, artifact, module, count, workgroup):
    binding = RuntimeResourceBinding(
        name="results",
        kind="buffer",
        type_name="RWStructuredBuffer<uint>",
        set=0,
        binding=0,
        access="read_write",
    )
    request = NativeRuntimeDispatchRequest(
        target="opengl",
        artifact={"target": "opengl"},
        artifact_path=artifact,
        module_path=module,
        loaded_artifact=code,
        buffers={
            "results": NativeRuntimeBufferBinding(
                name="results",
                binding=binding,
                source="expectedOutput",
                dtype="uint32",
                shape=(count,),
                value=None,
            )
        },
        constants={},
        entry_point="main",
        dispatch=RuntimeDispatchGeometry(
            entry_point="main", workgroup_size=workgroup, workgroup_count=(1, 1, 1)
        ),
    )
    runtime = OpenGLComputeRuntime(context_backends=("egl",))
    availability = runtime.is_available(
        None,
        RuntimeExecutionRequest(
            fixture=RuntimeFixture(
                id="opengl-software-subgroup-names",
                selector=RuntimeArtifactSelector(target="opengl"),
                entry_point="main",
            ),
            artifact=request.artifact,
            artifact_path=artifact,
            project_root=tmp_path,
        ),
    )
    assert availability.available, availability.reason
    outputs = runtime.dispatch(None, None, request)
    (tmp_path / "outputs.json").write_text(json.dumps(outputs), encoding="utf-8")
    return [int(value) for value in outputs["results"]["values"]]


def test_declared_subgroup_names_execute(tmp_path):
    if os.environ.get(REQUIRE_RUNTIME_ENV) != "1":
        pytest.skip(f"set {REQUIRE_RUNTIME_ENV}=1 to require native OpenGL execution")
    assert sys.platform.startswith("linux"), "Native EGL checks require Linux"
    code = _software(CROSSGL)
    artifact, module = _glslang(tmp_path, code)
    observed = _dispatch(tmp_path, code, artifact, module, 64, (64, 1, 1))
    # Two software subgroups of 32 lanes: each sums its lane indices 0..31 to 496.
    expected = [496 * 2 + (index // 32) * 1000 + 3 for index in range(64)]
    assert observed == expected
    metal = _metal_software_glsl()
    artifact, module = _glslang(tmp_path, metal)
    observed = _dispatch(tmp_path, metal, artifact, module, 32, (32, 1, 1))
    # One subgroup: the sum of the thread indices 0..31 plus subgroup index 0.
    assert observed == [496] * 32
