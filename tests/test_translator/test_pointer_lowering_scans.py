"""Name lookup and generated helpers remain local to one pointer lowering attempt."""

from crosstl.translator import ast as A
from crosstl.translator import parse
from crosstl.translator.semantics import memory_pointers as pointers


def test_promoted_buffers_reserve_their_names_without_rescanning_the_module(
    monkeypatch,
):
    program = parse("""shader Buffers {
        const int count = 4;
        void first(RWStructuredBuffer<float> data) { data[0] = 1.0; }
        void second(RWStructuredBuffer<float> data) { data[0] = 2.0; }
    }""")
    for function in program.functions:
        function.qualifiers = ["compute"]
    program.annotations[pointers.EXTENT_MACROS] = {"LENGTH": 8}
    original = pointers._global_names
    scans = []

    def counted(shader):
        scans.append(shader)
        return original(shader)

    monkeypatch.setattr(pointers, "_global_names", counted)
    attempt = pointers.PointerLowering(program, "opengl", False)

    def array(bound):
        return A.ArrayType(A.PrimitiveType("float"), A.IdentifierNode(bound))

    assert attempt.has_constant_size(array("LENGTH"))
    assert not attempt.has_constant_size(array("local_count"))
    assert attempt.has_constant_size(array("count"))
    assert "data" not in attempt.module_names
    for info in attempt.functions:
        pointers._declare_globally(attempt, info, "data")
    assert [variable.name for variable in program.global_variables] == [
        "data",
        "second_data",
    ]
    assert "second_data" in attempt.module_names
    assert scans == [program]
    assert attempt.module_names == original(program)


def test_declaring_word_views_parses_each_helper_once(monkeypatch):
    program = parse("""shader Buffers { void run() { } }""")
    attempt = pointers.PointerLowering(program, "opengl", False)
    original = attempt.views.functions
    shape = attempt.views.shape(A.PrimitiveType("uint16"))
    load = attempt.views.helper("load", "words", "u", shape)
    store = attempt.views.helper("store", "words", "u", shape)
    reads = []

    def counted():
        reads.append(True)
        return original()

    monkeypatch.setattr(attempt.views, "functions", counted)
    pointers._declare_words(attempt)
    assert [function.name for function in program.functions] == [load, store, "run"]
    assert len(reads) == 1
