"""Propagate the input bounds of private pointer helpers to a fixed point."""

from collections import Counter

from crosstl.translator import parse
from crosstl.translator.codegen.GLSL_codegen import GLSLCodeGen


def _functions():
    program = parse("""shader Chain {
        float read_at(thread float* data, int j) { return data[j]; }
        float forward(thread float* values, int i) { return read_at(values, i + 1); }
        float run() { float values[8]; return forward(values, 2); }
        float other() { float t = 0.0; return t; }
    }""")
    return {function.name: function for function in program.functions}


def _propagate(functions):
    calls = Counter()

    class Recorder(GLSLCodeGen):
        def annotate_glsl_control_flow_intervals(self, function, **options):
            calls[function.name] += 1
            return super().annotate_glsl_control_flow_intervals(function, **options)

    generator = Recorder()
    generator.function_definitions.update(functions)
    pointers = {name: functions[name].parameters[:1] for name in ("forward", "read_at")}
    generator.function_private_pointer_parameters = pointers
    candidates = {name: [name] for name in functions}
    result = generator.glsl_private_pointer_propagated_parameter_intervals(
        functions, candidates, pointers
    )
    return result, calls


def test_only_helpers_with_new_input_bounds_need_new_annotations():
    functions = _functions()
    bounds, calls = _propagate(functions)
    assert bounds == {"forward": {"i": (2, 2)}, "read_at": {"j": (3, 3)}}
    assert calls == {"run": 1, "other": 1, "forward": 2, "read_at": 2}
    assert all(
        not hasattr(function, "_glsl_workgroup_proof_parameter_intervals")
        for function in functions.values()
    )


def test_shared_nodes_keep_the_last_writers_annotations():
    functions = _functions()
    other = functions["other"]
    other.body = functions["read_at"].body
    other._glsl_workgroup_proof_parameter_intervals = {"j": (6, 6)}
    bounds, calls = _propagate(functions)
    assert bounds["read_at"]["j"] == (3, 3)
    assert calls["other"] == calls["read_at"]
    subscript = other.body.statements[0].value
    assert subscript._glsl_control_flow_intervals["j"] == (6, 6)
    assert other._glsl_workgroup_proof_parameter_intervals == {"j": (6, 6)}


def test_new_bounds_can_invalidate_an_earlier_argument_proof():
    functions = _functions()
    forward = functions["forward"]
    inherited = {"i": (4, 4)}
    forward._glsl_workgroup_proof_parameter_intervals = inherited
    functions["run"] = parse("""shader Overflow {
        float run() { float values[8]; return forward(values, 2147483647); }
    }""").functions[0]
    bounds, calls = _propagate(functions)
    # The first visit sees 4 + 1. Adding one to INT_MAX has no valid bound.
    assert bounds == {"forward": {"i": (2147483647, 2147483647)}}
    assert calls["read_at"] == 3
    access = functions["read_at"].body.statements[0].value
    assert "j" not in access._glsl_control_flow_intervals
    assert forward._glsl_workgroup_proof_parameter_intervals is inherited


def test_two_caller_ranges_reach_both_private_array_reads(tmp_path):
    from tests.test_translator.test_memory_views import _results

    source = """
    uint read_at(thread uint* data, int j) { return data[j]; }
    uint forward(thread uint* values, int i) { return read_at(values, i + 1); }
    kernel void run(device uint* outp [[buffer(0)]]) {
        uint a[4] = {21u, 34u, 55u, 89u};
        outp[0] = forward(a, 0);
        outp[1] = forward(a, 2);
    }
    """
    assert _results(tmp_path, "opengl", source, ".metal", [[0, 0, 73]]) == [
        [34, 89, 73]
    ]
