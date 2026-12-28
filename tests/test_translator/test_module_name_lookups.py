"""Keep module names visible without copying their sets per helper or kernel."""

from crosstl.translator import parse
from crosstl.translator.semantics import written_stage_inputs
from crosstl.translator.semantics.uniform_functions import uniform_functions
from tests.test_translator.test_memory_pointers import _compile, _lines, _translate


def test_pointer_locals_reserve_both_global_and_local_names(tmp_path):
    source = """shader S {
        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
            buffer float* data;
            buffer float* data_value;
            void store(float* p, float data, int data_value_1) { p[data_value_1] = data; }
            void main() { store(data, data_value[0], 1); }
        }
    }"""
    code = _translate(tmp_path, source)
    lines = _lines(code)
    assert "void store(float data_value_2, int data_value_1)" in lines
    assert "data[data_value_1] = data_value_2;" in lines
    _compile(tmp_path, code)


def test_pointer_slots_do_not_shadow_a_global_buffer_or_parameter(tmp_path):
    source = """shader S {
        compute {
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
            buffer float* a_offset;
            buffer float* outp;
            void fill(float* a, int a_offset_1) { a[a_offset_1] = 1.0; }
            void main() {
                float a[8];
                fill(a + 1, 1);
                outp[0] = a[2] + a_offset[0];
            }
        }
    }"""
    code = _translate(tmp_path, source)
    lines = _lines(code)
    assert "void fill(inout float a[8], int a_offset_2, int a_offset_1)" in lines
    assert "a[uint(a_offset_2 + a_offset_1)] = 1.0;" in lines
    assert "outp[0] = a[2] + a_offset[0];" in lines
    _compile(tmp_path, code)


def test_global_overloads_are_shared_until_a_stage_adds_a_local_function(monkeypatch):
    program = parse("""shader Inputs {
        void use(int x) {}
        compute { @stage_entry void first(int value) { use(value); } }
        compute { @stage_entry void second(int value) { use(value); } }
        compute {
            void use(inout float x) { ++x; }
            @stage_entry void writer(float value) { use(value); }
        }
        compute { @stage_entry void last(int value) { use(value); } }
    }""")
    views = {}
    copy = written_stage_inputs._copy_entry

    def record(function, functions_by_name, *args):
        views[function.name] = functions_by_name
        return copy(function, functions_by_name, *args)

    monkeypatch.setattr(written_stage_inputs, "_copy_entry", record)
    written_stage_inputs.copy_written_kernel_arguments(program)
    assert views["first"] is views["second"]
    assert len(views["writer"]["use"]) == 2
    assert len(views["last"]["use"]) == 1
    assert [
        len(stage.entry_point.body.statements) for stage in program.stages.values()
    ] == [1, 1, 2, 1]


def test_uniformity_follows_calls_to_overloaded_helpers():
    program = parse("""shader Group {
        int lane;
        float twice(float x) { return x + x; }
        float pick(float x) { return twice(x); }
        int pick(int x) { return x + lane; }
        float relay(float x) { return pick(x); }
    }""")
    assert uniform_functions(program, set()) == {"twice"}
    assert uniform_functions(program, {"lane"}) == {"twice", "pick", "relay"}
