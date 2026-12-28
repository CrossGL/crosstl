"""Host sizes are a property of the entry in the complete translation unit."""

import pytest

from crosstl.translator.host_workgroup_size import HOST_WORKGROUP_SIZE_KEY
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

LOCAL_ID = {
    HOST_WORKGROUP_SIZE_KEY: {"entry": "work", "reason": "reads gl_LocalInvocationID"}
}


@pytest.mark.parametrize(
    "method", ["parse", "parse_program", "parse_global", "parse_shader_declaration"]
)
@pytest.mark.parametrize(
    "mark, config",
    [
        ("@host_workgroup_size", LOCAL_ID),
        ("@host_workgroup_size(4, 1, 1)", {"numthreads": ("4", "1", "1")}),
        (
            "@host_workgroup_size(4, 1, 1) @workgroup_size(8, 1, 1)",
            {"numthreads": ("8", "1", "1")},
        ),
    ],
)
def test_named_shader_keeps_function_entry_size(method, mark, config):
    source = f"""shader Library {{
        @compute {mark}
        fn work() {{ uint lane = gl_LocalInvocationID.x; }}
    }}"""
    shader = getattr(Parser(Lexer(source).tokens), method)()
    (entry,) = shader.functions
    assert entry.execution_config == config
    assert all(a.name != "host_workgroup_size" for a in entry.attributes)


@pytest.mark.parametrize("method", ["parse", "parse_program"])
@pytest.mark.parametrize(
    "result, config", [("gl_LocalInvocationID.x", LOCAL_ID), ("18u", {})]
)
def test_stage_sees_helper_declared_after_named_shader(method, result, config):
    source = f"""shader Library {{
        compute {{
            @host_workgroup_size @stage_entry
            void work() {{ uint lane = helper(); }}
        }}
    }}
    uint helper() {{ return {result}; }}"""
    shader = getattr(Parser(Lexer(source).tokens), method)()
    (stage,) = shader.stages.values()
    assert stage.execution_config == config


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_two_host_sized_workgroups_write_eight_lanes(tmp_path, target):
    source = """shader Library {
        @compute @host_workgroup_size(4, 1, 1)
        fn work(@group(0) @binding(0) var<storage, read_write> data: array<u32>) {
            data[gl_GlobalInvocationID.x] = gl_LocalInvocationID.x;
        }
    }"""
    (out,) = kernel_values(
        tmp_path, source, target, [("I", [9012] * 10)], 2, suffix=".cgl"
    )
    assert out == [0, 1, 2, 3] * 2 + [9012] * 2
