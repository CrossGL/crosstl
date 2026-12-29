"""Name reservation for declarations that would shadow another scope."""

from crosstl.translator import parse
from crosstl.translator.ast import IdentifierNode, PrimitiveType, VariableNode
from crosstl.translator.semantics import declaration_scopes as scopes
from crosstl.translator.semantics.resource_shadows import rename_resource_shadows


def test_declarations_and_reads_reserve_only_value_names():
    program = parse("""shader Values {
        float scale(float factor) { return factor; }
        compute { @stage_entry void first() { float local = scale(source); } }
        compute { @stage_entry void second() { float result = sample(input_value); } }
    }""")
    program.bind_parent_links()
    program.add_annotation("metadata", IdentifierNode("outside"))
    assert scopes.read_names(program) == {"factor", "source", "input_value"}
    assert scopes.declared_names(program) == {"factor", "local", "result"}
    reserved = scopes.declared_names(program, include_reads=True)
    assert reserved == scopes.declared_names(program) | scopes.read_names(program)
    assert scopes.FreshNames(program).taken == reserved


def test_identifier_reads_stop_before_attached_declarations():
    use = IdentifierNode("value")
    use.declaration = VariableNode(
        "attached", PrimitiveType("int"), IdentifierNode("other")
    )
    assert scopes.read_names(use) == {"value"}
    assert scopes.declared_names(use) == {"attached"}
    assert scopes.declared_names(use, include_reads=True) == {"value", "attached"}


def test_shadows_reserve_declarations_uses_and_helpers_in_one_walk(monkeypatch):
    program = parse("""shader Shadows {
        Texture2D image;
        float image_3() { return 0.0; }
        float shadow(float image) { float image_2 = image; return image + image_1; }
    }""")
    visits = []
    children = scopes._children

    def trace(node):
        if node is program:
            visits.append(node)
        return children(node)

    monkeypatch.setattr(scopes, "_children", trace)
    rename_resource_shadows(program, "opengl")
    assert len(visits) == 1
    shadow = program.functions[1]
    assert shadow.parameters[0].name == "image_4"
    assert scopes.read_names(shadow) == {"image_4", "image_1"}


def test_name_walk_distinguishes_equal_lists_and_skips_late_aliases():
    class Arguments(list):
        pass

    use = IdentifierNode("read")
    root = IdentifierNode("value")
    root.first = []
    root.second = [use]
    root.third = Arguments([use])
    root.fourth = Arguments()
    root.third_alias = root.third
    root.first_alias = root.first
    root.fourth_alias = root.fourth
    root.second_alias = root.second
    root.annotation_alias = root.annotations
    actual = list(scopes._children(root))
    expected = [root.first, root.second, root.third, root.fourth]
    assert list(map(id, actual)) == list(map(id, expected))


def test_name_walk_rereads_changed_fields_and_excludes_callees():
    from crosstl.translator.ast import FunctionCallNode, StageMap

    call = FunctionCallNode(IdentifierNode("excluded"), [IdentifierNode("payload")])
    call.extension = "placeholder"
    call.parent = IdentifierNode("owner")
    assert scopes.read_names(call) == {"payload"}
    call.extension = StageMap()
    call.extension.append("compute", IdentifierNode("first"))
    call.extension.append("compute", IdentifierNode("second"))
    call.extension_alias = call.extension
    assert scopes.read_names(call) == {"payload", "first", "second"}
    expected = [call.arguments, call.generic_args, call.extension]
    assert list(map(id, scopes._children(call))) == list(map(id, expected))
