"""Inspect optional GLSL features only where the program can use them."""

import crosstl
from crosstl.translator.codegen import opengl_workgroup_pointers
from crosstl.translator.codegen.GLSL_codegen import GLSLCodeGen


def test_only_functions_with_shared_locals_need_a_task_payload_search(monkeypatch):
    searched = []
    payload_names = opengl_workgroup_pointers.dispatch_mesh_payload_names

    def record(body):
        names = payload_names(body)
        searched.append(names)
        return names

    monkeypatch.setattr(
        opengl_workgroup_pointers, "dispatch_mesh_payload_names", record
    )
    generator = GLSLCodeGen()
    no_storage = crosstl.translator.parse("""shader NoStorage {
            uint twice(uint x) { return 2u * x; }
            compute { void main() @numthreads(1, 1, 1) { uint n = twice(3u); } }
        }""")
    assert "uint n = twice(3u);" in generator.generate(no_storage)
    assert not searched

    task = crosstl.translator.parse("""shader SharedTask {
            struct Job { uint count; }
            task {
                void main() @numthreads(1, 1, 1) @max_total_threadgroups_per_mesh_grid(4) {
                    groupshared uint x;
                    groupshared Job payload;
                    x = 1u;
                    payload.count = x;
                    DispatchMesh(1u, 1u, 1u, payload);
                }
            }
        }""")
    code = generator.generate(task)
    assert searched == [{"payload"}]
    assert "shared uint main_x;" in code
    assert "taskPayloadSharedEXT Job main_payload;" in code
    assert "EmitMeshTasksEXT(1u, 1u, 1u);" in code

    compute = crosstl.translator.parse("""shader Shared {
            uint twice(uint x) { return 2u * x; }
            compute {
                void main() @numthreads(1, 1, 1) {
                    groupshared uint payload;
                    groupshared uint n;
                    payload = twice(3u);
                    n = twice(payload);
                }
            }
        }""")
    code = generator.generate(compute)
    assert searched == [{"payload"}, set()]
    assert "shared uint main_payload;" in code
    assert "shared uint main_n;" in code
    assert "taskPayloadSharedEXT" not in code


def test_option_detection_checks_present_types_and_helper_names(monkeypatch):
    generator = GLSLCodeGen()
    checked = []
    uses_option = generator.glsl_type_uses_builtin_option

    def record(value):
        checked.append(value)
        return uses_option(value)

    monkeypatch.setattr(generator, "glsl_type_uses_builtin_option", record)
    plain = crosstl.translator.parse(
        """shader Plain { int identity(int n) { return n; } }"""
    )
    assert not generator.glsl_ast_needs_builtin_option(plain)
    assert checked and all(value is not None for value in checked)
    helper = crosstl.translator.parse(
        """shader Helper { bool some() { return is_Some(Option::Some(1)); } }"""
    )
    assert generator.glsl_ast_needs_builtin_option(helper)
    option = crosstl.translator.parse(
        """shader Optional { Option<int> one(int n) { return Option::Some(n); } }"""
    )
    assert "return Option_int_Some_make(n);" in generator.generate(option)
    assert "Option_int" not in generator.generate(plain)
    assert uses_option("Container<ns::Option <int>>")
    assert not uses_option("MyOption<int>")
