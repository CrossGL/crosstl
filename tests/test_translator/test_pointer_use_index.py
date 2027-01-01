"""Queries about one pointer should not rescan every statement in its function."""

from crosstl.translator import parse
from crosstl.translator.semantics import memory_pointers as pointers


def test_pointer_uses_are_local_to_the_function():
    program = parse("""shader Views {
        float head(float* p) { return p[0]; }
        float tail(float* p) { return p[0] + p[2]; }
        void advance(inout float* p) { p++; }
        void relay(inout float* left, inout float* right) {
            float value = *left;
            advance(right);
        }
        void run(float* first, float* second) {
            float* base = first;
            float* offset = second;
            float x = head(base) + tail(offset);
        }
    }""")
    lowering = pointers.PointerLowering(program, "directx", False)
    head, tail, _, relay, run = lowering.functions

    scans = []

    class Counted(list):
        def __iter__(self):
            scans.append(len(self))
            return super().__iter__()

    for info in lowering.functions:
        info.nodes = Counted(info.nodes)

    assert not lowering.moves(run, "first")
    assert lowering.moves(run, "second")
    assert not lowering.moves(head, "p")
    assert lowering.moves(tail, "p")
    assert not lowering.moves(run, "unused")
    assert not lowering.changes(relay, "left")
    assert lowering.changes(relay, "right")
    assert not scans


def test_wgsl_only_keeps_a_unique_local_address_as_a_native_pointer():
    program = parse("""shader Addresses {
        void run() {
            float x = 1.0;
            float y = 2.0;
            float* direct = &x;
            float value = *direct;
            { float* sharedName = &x; value = *sharedName; }
            { float* sharedName = &y; value = *sharedName; }
            float* indexed = &x;
            value = indexed[0];
        }
    }""")
    wgsl = pointers.PointerLowering(program, "wgsl", False)
    (info,) = wgsl.functions
    assert "direct" not in info.pointers
    assert "sharedName" in info.pointers
    assert "indexed" in info.pointers


def test_retry_reads_the_new_buffer_name_after_promotion():
    program = parse("""shader Buffers {
        @compute void first(RWStructuredBuffer<float> data) { data[1] = 1.0; }
        @compute void second(RWStructuredBuffer<float> data) { data[2] = 2.0; }
    }""")
    attempts = pointers._Attempts(program, "opengl", "metal", frozenset())
    initial = attempts.lowering()
    assert attempts.meet(
        initial, [pointers._NeedsGlobal(info, "data") for info in initial.functions]
    )

    retry = attempts.lowering()
    first, second = retry.functions
    assert retry.moves(first, "data")
    assert not retry.moves(first, "second_data")
    assert not retry.moves(second, "data")
    assert retry.moves(second, "second_data")
