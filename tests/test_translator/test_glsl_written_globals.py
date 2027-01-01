"""Unqualified module-scope variables that the program writes are private GLSL globals, not uniforms.

CrossGL's unqualified module-scope variable of a plain value type has one copy per invocation (a WGSL
``var<private>``, an HLSL ``static`` global). The GLSL generator wrote it as a ``uniform``, so a store to it was an
assignment glslang refuses (``can't modify a uniform``), and GLSL ES also refused the uniform's initializer. A
global the program writes is now declared without a storage qualifier; one it only reads stays a uniform.
"""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator import parse
from crosstl.translator.codegen.glsl_written_globals import (
    written_unqualified_global_ids,
)

GLSLANG = shutil.which("glslangValidator")


def translate(tmp_path, source, backend="opengl", name="shader.cgl"):
    path = tmp_path / name
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend)


def assert_compiles(code, stage="comp"):
    if GLSLANG is None:
        return
    result = subprocess.run(
        [GLSLANG, "--stdin", "-S", stage],
        input=code,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def written_names(program):
    """The names :func:`written_unqualified_global_ids` selects; the generator leaves resources among them alone."""
    ids = written_unqualified_global_ids(program)
    return {
        variable.name for variable in program.global_variables if id(variable) in ids
    }


WRITTEN_SCALAR = """
shader WrittenScalar {
    RWStructuredBuffer<float> fin @set(0) @binding(0);
    RWStructuredBuffer<float> outp @set(0) @binding(1);
    float counter = 1.0;
    void bump() {
        counter = ((counter * 2.0) + 1.0);
    }
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main(uvec3 id @ gl_GlobalInvocationID) {
            uint i = id.x;
            float before = counter;
            counter = fin[i];
            bump();
            outp[i] = ((counter * 10.0) + before);
        }
    }
}
"""

WRITTEN_ARRAY = """
shader WrittenArray {
    RWStructuredBuffer<float> fin @set(0) @binding(0);
    RWStructuredBuffer<float> outp @set(0) @binding(1);
    float table[4];
    void stash(int k, float v) {
        table[k] = v;
    }
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main(uvec3 id @ gl_GlobalInvocationID) {
            uint i = id.x;
            stash(int(i % 4u), fin[i]);
            outp[i] = table[int(i % 4u)];
        }
    }
}
"""


@pytest.mark.parametrize("backend", ["opengl", "gles"])
def test_written_global_is_private(tmp_path, backend):
    code = translate(tmp_path, WRITTEN_SCALAR, backend)

    assert "uniform float counter" not in code
    assert "\nfloat counter = 1.0;" in code
    assert_compiles(code)


@pytest.mark.parametrize("backend", ["opengl", "gles"])
def test_global_array_written_through_element_is_private(tmp_path, backend):
    code = translate(tmp_path, WRITTEN_ARRAY, backend)

    assert "uniform float table" not in code
    assert "\nfloat table[4];" in code
    assert_compiles(code)


@pytest.mark.parametrize(
    "statement",
    [
        "counter++;",
        "--counter;",
        "counter += 1.0;",
        "set_value(counter);",
        "float fraction = modf(fin[0], counter);",
    ],
)
def test_each_write_form_makes_the_global_private(statement):
    program = parse(f"""
        shader WriteForms {{
            RWStructuredBuffer<float> fin @set(0) @binding(0);
            float counter;
            float untouched;
            void set_value(out float value) {{
                value = 2.0;
            }}
            compute {{
                layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
                void main() {{
                    {statement}
                    fin[0] = counter + untouched;
                }}
            }}
        }}
        """)
    names = written_names(program)

    assert "counter" in names
    assert "untouched" not in names


def test_read_only_global_stays_uniform(tmp_path):
    code = translate(
        tmp_path,
        """
        shader ReadOnly {
            RWStructuredBuffer<float> outp @set(0) @binding(0);
            float gain;
            compute {
                layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
                void main(uvec3 id @ gl_GlobalInvocationID) {
                    outp[id.x] = gain;
                }
            }
        }
        """,
    )

    assert "uniform float gain;" in code


def test_write_to_a_shadowing_local_leaves_the_global_uniform():
    program = parse("""
        shader Shadowed {
            RWStructuredBuffer<float> outp @set(0) @binding(0);
            float gain;
            float scaled(float gain) {
                gain = gain * 2.0;
                return gain;
            }
            compute {
                layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
                void main() {
                    float local = gain;
                    outp[0] = scaled(local);
                }
            }
        }
        """)

    assert "gain" not in written_names(program)


def test_qualified_globals_are_not_candidates():
    program = parse("""
        shader Qualified {
            RWStructuredBuffer<float> outp @set(0) @binding(0);
            shared float tile[4];
            compute {
                layout(local_size_x = 4, local_size_y = 1, local_size_z = 1) in;
                void main(uvec3 lid @ gl_LocalInvocationID) {
                    tile[lid.x] = 1.0;
                    outp[lid.x] = tile[lid.x];
                }
            }
        }
        """)

    assert "tile" not in written_names(program)


@pytest.mark.parametrize(
    "store",
    [
        "gain += 1.0;",
        "gain++;",
        "--gain;",
        "replaceGain(gain);",
        "float fraction = modf(1.75, gain);",
    ],
)
@pytest.mark.parametrize("visible", [True, False])
def test_only_stores_in_the_globals_scope_make_it_private(store, visible):
    hidden = "float gain = 2.0;"
    program = parse(f"""shader Writes {{
        float gain;
        void replaceGain(out float value) {{ value = 1.0; }}
        @compute void chosen() {{
            float copy = gain;
            if (copy > 0.0) {{
                {store + hidden if visible else hidden + store}
            }}
        }}
    }}""")
    assert ("gain" in written_names(program)) == visible


def test_a_store_in_a_shadowing_initializer_uses_the_outer_name():
    program = parse("""shader Writes {
        int gain;
        @compute void chosen() { int gain = ++gain; }
    }""")
    assert "gain" in written_names(program)


def test_unrelated_local_stores_do_not_require_another_scope_check(monkeypatch):
    from crosstl.translator.codegen import glsl_written_globals

    def unexpected(*_args):
        pytest.fail("no write could bind both a local and a global")

    monkeypatch.setattr(glsl_written_globals, "_VisibleWrites", unexpected)
    program = parse("""shader Writes {
        int gain;
        int helper(int gain) { ++gain; return gain; }
        @compute void chosen() { int copy = 5; ++copy; gain = helper(copy); }
    }""")
    assert written_names(program) == {"gain"}


_WRITTEN_SHADOW = """shader Private {
    RWStructuredBuffer<int> results @set(0) @binding(0);
    int gain;
    int helper(int value) {
        gain = value;
        int copy = 0;
        if (value > 0) { int gain = value + 1; copy = gain; }
        return copy + gain;
    }
    @compute void afterBlock() {
        if (results[1] > 0) { int gain = 3; results[2] = gain; }
        gain = results[1];
        results[2] += gain * 10;
    }
    @compute void initializer() {
        gain = results[1];
        int gain = gain + 2;
        results[2] = gain;
    }
    @compute void forInit() {
        gain = results[1];
        for (int gain = gain; gain < 8; ++gain) { results[2] += gain; }
        results[2] += gain;
    }
    @compute void called() { results[2] = helper(results[1]); }
}"""


@pytest.mark.parametrize(
    "entry,expected",
    [("afterBlock", 53), ("initializer", 7), ("forInit", 23), ("called", 11)],
)
def test_selected_entry_writes_the_visible_gain(tmp_path, entry, expected):
    from tests.kernel_value_helpers import kernel_values

    (output,) = kernel_values(
        tmp_path,
        _WRITTEN_SHADOW,
        "opengl",
        [("i", [-81, 5, 0, 91])],
        1,
        suffix=".cgl",
        entry_point=entry,
    )
    assert output == [-81, 5, expected, 91]


def test_shared_identifier_can_read_a_global_and_write_a_local():
    from crosstl.translator.ast import AssignmentNode

    program = parse("""shader Shared {
        int gain;
        @compute void chosen() { int copy = gain; int gain = 4; }
    }""")
    statements = program.functions[0].body.statements
    outer_read, local = statements
    statements.append(AssignmentNode(outer_read.initial_value, local.initial_value))
    assert written_names(program) == set()
    assert outer_read.initial_value.name == "gain"


@pytest.mark.parametrize("backend", ["opengl", "gles"])
def test_global_written_after_a_loop_binding_compiles(tmp_path, backend):
    code = translate(
        tmp_path,
        """shader Store {
        RWStructuredBuffer<float> values @set(0) @binding(0);
        float gain;
        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
            void main() {
                for (int gain = 0; gain < 3; ++gain) { values[gain] += 1.0; }
                gain = values[2];
                values[3] = gain * 2.0;
            }
        }
    }""",
        backend,
    )
    assert "uniform float gain" not in code
    assert_compiles(code)
