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


def test_array_bound_does_not_keep_the_lowering_attempt_alive():
    import gc
    import sys
    import weakref

    program = parse("shader Buffers { const int lanes = 4; void run() { } }")
    program.annotations[pointers.EXTENT_MACROS] = {"COUNT": 12}
    number = A.PrimitiveType("uint")
    bound = A.TernaryOpNode(
        A.IdentifierNode("lanes"),
        A.BinaryOpNode(A.IdentifierNode("COUNT"), "+", A.LiteralNode(1, number)),
        A.FunctionCallNode("uint", [A.IdentifierNode("lanes")]),
    )
    array = A.ArrayType(number, bound)
    attempt = pointers.PointerLowering(program, "opengl", False)
    previous = weakref.ref(attempt)
    enabled = gc.isenabled()
    try:
        gc.disable()
        assert attempt.has_constant_size(array)
        bound.false_expr.arguments[0] = A.IdentifierNode("local_count")
        assert not attempt.has_constant_size(array)
        del attempt
        if sys.implementation.name == "cpython":
            assert previous() is None
    finally:
        if enabled:
            gc.enable()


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


def test_word_helpers_parse_in_batches_with_their_original_owners(monkeypatch):
    from crosstl.translator.semantics import memory_views

    program = parse("shader Buffers { void run() { } }")
    views = pointers.PointerLowering(program, "opengl", False).views
    shape = views.shape(A.PrimitiveType("uint16"))
    parse_helpers = memory_views._parse_helpers
    batches = []

    def counted(texts):
        texts = list(texts)
        batches.append(len(texts))
        return parse_helpers(texts)

    monkeypatch.setattr(memory_views, "_parse_helpers", counted)
    assert views.functions() == []
    assert not batches

    expected = []
    for index in range(41):
        a, b = f"left{index}", f"right{index}"
        left = views.helper("load", a, "u", shape)
        right = views.helper("load", b, "u", shape)
        choice = views.choosing_helper(
            "load", f"choice{index}", [(a, 1, "u"), (b, 2, "u")], shape
        )
        expected.extend(((a, left), (b, right), (a, choice)))
    actual = views.functions()
    assert [(root, function.name) for root, function in actual] == expected
    assert sum(batches) == len(expected)
    assert 1 < len(batches) < len(expected)
    assert max(batches) <= 32


def _rewrite_views(first, change="*p += 1u;"):
    source = """shader Views {
        void change(uint* p) { BODY }
        @compute void first(RWStructuredBuffer<uint> words) {
            uint16_t* halves = (uint16_t*)words;
            uint x = 3u;
            FIRST
            change(&x);
        }
        @compute void second(RWStructuredBuffer<uint> words) {
            uint16_t* halves = (uint16_t*)words;
            uint x = 9u;
            change(&x);
            halves[2] = uint16_t(x);
        }
    }"""
    program = parse(source.replace("BODY", change).replace("FIRST", first))
    return pointers.lowered_program(program, "opengl", "cuda")


def test_entry_stores_promote_together_before_rewriting_the_whole_program(monkeypatch):
    writes = []
    original = pointers._write

    def counted(lowering):
        writes.append(list(lowering.globals))
        return original(lowering)

    monkeypatch.setattr(pointers, "_write", counted)
    result = _rewrite_views("halves[1] = uint16_t(x);")
    assert writes == [["words", "second_words"]]
    assert [f.name for f in result.functions] == [
        "cgl_store_uint16_words",
        "cgl_store_uint16_second_words",
        "change",
        "first",
        "second",
    ]


def test_an_earlier_load_still_claims_the_first_buffer_name():
    result = _rewrite_views("x = uint(halves[3]);")
    assert [buffer.name for buffer in result.global_variables] == [
        "words",
        "second_words",
    ]
    assert [f.name for f in result.functions[:2]] == [
        "cgl_load_uint16_words",
        "cgl_store_uint16_second_words",
    ]


def test_an_unused_view_does_not_promote_its_buffer():
    result = _rewrite_views("")
    assert [buffer.name for buffer in result.global_variables] == ["words"]
    first, second = result.functions[-2:]
    assert len(first.parameters) == 1
    assert not second.parameters


def test_deferred_helper_still_refuses_indexing_past_its_one_object():
    assert _rewrite_views("halves[1] = uint16_t(x);", "uint k = p[2];") is None


def test_an_additional_view_before_a_store_can_delay_a_buffer_promotion():
    program = parse("""shader Views {
        void change(uint* p) { *p += 1u; }
        @compute void first(RWStructuredBuffer<uint> words, RWStructuredBuffer<uint> other) {
            uint16_t* halves = (uint16_t*)words;
            uint x = uint(((uint16_t*)other)[3]);
            change(&x);
            halves[2] = uint16_t(x);
        }
        @compute void second(RWStructuredBuffer<uint> words) {
            uint16_t* halves = (uint16_t*)words;
            halves[2] = uint16_t(9u);
        }
    }""")
    result = pointers.lowered_program(program, "opengl", "cuda")
    # The first entry needs the view of other before it can store anything.
    assert [b.name for b in result.global_variables] == [
        "words",
        "first_words",
        "other",
    ]
    assert [f.name for f in result.functions[:3]] == [
        "cgl_load_uint16_other",
        "cgl_store_uint16_first_words",
        "cgl_store_uint16_words",
    ]


def test_pointer_retries_keep_requests_without_retaining_failed_frames(monkeypatch):
    tracebacks = []
    original = pointers._Attempts.meet

    def meet(attempts, lowering, needs):
        tracebacks.extend(need.__traceback__ is not None for need in needs)
        return original(attempts, lowering, needs)

    monkeypatch.setattr(pointers._Attempts, "meet", meet)
    # One kernel promotes its buffer during the full write. Two kernels
    # that both use their views can request promotion during the probe.
    for first, names in (
        ("", ["words"]),
        ("halves[1] = uint16_t(x);", ["words", "second_words"]),
    ):
        tracebacks.clear()
        result = _rewrite_views(first)
        assert [buffer.name for buffer in result.global_variables] == names
        assert tracebacks and not any(tracebacks)
