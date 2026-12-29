"""A module shares declarations while each entry has its own size dependencies."""

from crosstl.translator import host_workgroup_size as sizes
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser


def test_module_index_keeps_local_scopes_and_diagnostic_order(monkeypatch):
    source = """shader Library {
        uint read() { return gl_LocalInvocationIndex; }
        uint ordinary() { return 18u; }
        uint next(uint x) { return gl_WorkGroupID.x; }
        compute { @host_workgroup_size @stage_entry void first() { uint x = read(); } }
        compute {
            threadgroup uint scratch;
            @host_workgroup_size @stage_entry void second() { uint x = scratch; }
        }
        compute {
            uint ordinary(float a) { return gl_LocalInvocationID.x; }
            @host_workgroup_size @stage_entry void third() { uint x = ordinary(1.0); }
        }
        compute { @host_workgroup_size @stage_entry void fourth() { uint x = ordinary(); } }
        compute { @host_workgroup_size @stage_entry void order() { uint x = next(gl_SubgroupID); } }
        @compute @host_workgroup_size fn last() { uint x = next(1u); }
    }"""
    indexes = []
    declarations = sizes._declarations

    def count(*args):
        result = declarations(*args)
        indexes.append(result)
        return result

    monkeypatch.setattr(sizes, "_declarations", count)
    shader = Parser(Lexer(source).tokens).parse_shader_declaration()
    first, second, third, fourth, order = shader.stages.values()
    last = shader.functions[-1]
    key = sizes.HOST_WORKGROUP_SIZE_KEY
    # One index for the module, one per stage with its own declarations.
    assert len(indexes) == 3
    assert first.execution_config[key]["reason"] == "reads gl_LocalInvocationIndex"
    assert (
        second.execution_config[key]["reason"]
        == "uses the threadgroup variable scratch"
    )
    assert third.execution_config[key]["reason"] == "reads gl_LocalInvocationID"
    assert fourth.execution_config == {}
    assert order.execution_config[key]["reason"] == "reads gl_SubgroupID"
    assert last.execution_config[key]["reason"] == "reads gl_WorkGroupID"

    # A later resolution must see the new set of functions, even on the same AST.
    replacement = Parser(Lexer("uint read() { return 1u; }").tokens).parse()
    shader.functions[0] = replacement.functions[0]
    first.execution_config[key] = {"size": None}
    sizes.resolve_host_workgroup_sizes(shader)
    assert first.execution_config == {}


def test_explicit_size_needs_no_module_index(monkeypatch):
    def unexpected(*args):
        raise AssertionError("indexed helpers without a host-size query")

    monkeypatch.setattr(sizes, "_declarations", unexpected)
    source = """@compute @host_workgroup_size @workgroup_size(8)
        fn fixed() { workgroupBarrier(); }"""
    (entry,) = Parser(Lexer(source).tokens).parse().functions
    assert entry.execution_config == {"numthreads": ("8", "1", "1")}
